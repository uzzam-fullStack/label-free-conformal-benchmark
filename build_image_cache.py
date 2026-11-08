"""build_image_cache.py - run R2: ImageNet-family predictions of four image models.

Every image is decoded once and passed to all models in the same batch:
    resnet50       torchvision ResNet-50, IMAGENET1K_V1 weights (the model of earlier papers)
    vit_b_16       torchvision ViT-B/16, IMAGENET1K_V1
    convnext_tiny  torchvision ConvNeXt-T, IMAGENET1K_V1
    clip_vit_b16   OpenAI CLIP ViT-B/16 (QuickGELU, as trained), zero-shot with the 80 OpenAI
                   ImageNet prompt templates
Each model uses its own official preprocessing. Logits are stored as float16.

Outputs
    <out>/raw_logits/<dataset>__<model>.npz   1000-class logits, labels, image ids (one per dataset)
    <out>/caches/<task>__<model>.npz           cpshift caches (logits; probabilities are computed on load)
        imagenet     holdout = ImageNet val (1000 classes); targets v2, sketch
        imagenet-r   holdout = ImageNet val images of the 200 ImageNet-R classes; target = ImageNet-R
        imagenet-a   holdout = ImageNet val images of the 200 ImageNet-A classes; target = ImageNet-A
        (200-class tasks restrict the logits to the 200 classes before the softmax)

Finished datasets are skipped on re-runs; a time budget stops the run cleanly before the
session limit.

    python build_image_cache.py --out-dir .
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

import cpshift as cp
import data_images as di

MODELS = ("resnet50", "vit_b_16", "convnext_tiny", "clip_vit_b16")
REF_VAL_TOP1 = {"resnet50": 76.13, "vit_b_16": 81.07, "convnext_tiny": 82.52, "clip_vit_b16": 68.3}
VAL_TOL = {"clip_vit_b16": 1.5}                     # percentage points; default 1.0
GFLOPS = {"resnet50": 4.1, "vit_b_16": 17.6, "convnext_tiny": 4.5, "clip_vit_b16": 17.6}   # per image
TASKS = {"imagenet": ("imagenet_val", {"v2": "imagenet_v2", "sketch": "imagenet_sketch"}),
         "imagenet-r": ("imagenet_val", {"target": "imagenet_r"}),
         "imagenet-a": ("imagenet_val", {"target": "imagenet_a"})}


class TimeBudgetExceeded(Exception):
    pass


# --------------------------------------------------------------------------- models
class Model:
    def __init__(self, name, module, transform, forward, device, info):
        self.name, self.module, self.transform, self.forward = name, module, transform, forward
        self.device, self.info = device, info
        self.group = repr(transform)                 # models with identical preprocessing share inputs


def load_model(name: str, device, pretrained: bool = True) -> Model:
    import torch
    import torchvision
    tvm = torchvision.models
    if name in ("resnet50", "vit_b_16", "convnext_tiny"):
        ctor, weights = {"resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V1),
                         "vit_b_16": (tvm.vit_b_16, tvm.ViT_B_16_Weights.IMAGENET1K_V1),
                         "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)}[name]
        module = ctor(weights=weights if pretrained else None).eval().to(device)
        conv = name != "vit_b_16" and device.type == "cuda"
        if conv:
            module = module.to(memory_format=torch.channels_last)

        def forward(x, m=module, conv=conv):
            return m(x.contiguous(memory_format=torch.channels_last) if conv else x)
        return Model(name, module, weights.transforms(), forward, device,
                     {"weights": f"torchvision {weights}" if pretrained else "random init (test)"})
    if name == "clip_vit_b16":
        import open_clip
        from open_clip import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
        # OpenAI weights were trained with QuickGELU; open_clip only warns on a mismatch, so force it
        module, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained="openai" if pretrained else None, force_quick_gelu=True)
        module = module.eval().to(device)
        tokenizer = open_clip.get_tokenizer("ViT-B-16")
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            W = open_clip.build_zero_shot_classifier(module, tokenizer, IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES,
                                                     num_classes_per_batch=10, device=device).float()
        scale = float(module.logit_scale.detach().exp())

        def forward(x, m=module, W=W, scale=scale):
            f = m.encode_image(x)
            with torch.autocast(x.device.type, enabled=False):      # similarity head in float32
                f = f.float()
                return scale * (f / f.norm(dim=-1, keepdim=True)) @ W
        return Model(name, module, preprocess, forward, device,
                     {"weights": "open_clip ViT-B-16 openai" if pretrained else "random init (test)",
                      "templates": len(OPENAI_IMAGENET_TEMPLATES), "logit_scale": scale})
    if name.startswith("tiny"):                        # test-only model, random weights
        import torchvision.transforms as T
        torch.manual_seed(len(name))
        size = 40 if name.endswith("a") else 36
        module = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.ReLU(),
                                     torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1000))
        module = module.eval().to(device)
        tf = T.Compose([T.Resize(size), T.CenterCrop(32), T.ToTensor()])
        return Model(name, module, tf, module, device, {"weights": "random (test)"})
    raise ValueError(f"unknown model {name!r}")


# --------------------------------------------------------------------------- data
class ImageDataset:
    """Decodes each image once and applies every distinct preprocessing pipeline."""

    def __init__(self, items, transforms: dict, zip_path=None):
        self.items, self.transforms, self.zip_path, self._zf = items, transforms, zip_path, None

    def __len__(self):
        return len(self.items)

    def _open(self, key):
        from PIL import Image
        if self.zip_path is None:
            return Image.open(key)
        if self._zf is None:                        # one handle per worker process
            self._zf = zipfile.ZipFile(self.zip_path)
        return Image.open(io.BytesIO(self._zf.read(key)))

    def __getitem__(self, i):
        from PIL import Image
        key, label = self.items[i]
        try:
            img, ok = self._open(key).convert("RGB"), True
        except Exception:  # noqa: BLE001 - counted and reported
            img, ok = Image.new("RGB", (256, 256)), False
        return {g: t(img) for g, t in self.transforms.items()}, label, i, ok


def run_inference(prep: dict, models: list, args, t0: float) -> tuple[dict, int]:
    import torch
    from torch.utils.data import DataLoader
    groups = {}
    for m in models:
        groups.setdefault(m.group, m.transform)
    ds = ImageDataset(prep["items"], groups, prep["zip"])
    workers = args.workers
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=workers,
                    pin_memory=any(m.device.type == "cuda" for m in models),
                    prefetch_factor=4 if workers > 0 else None)
    N = len(ds)
    logits = {m.name: np.empty((N, 1000), dtype=np.float16) for m in models}
    failed, done, next_log, t1 = 0, 0, 0.1, time.time()
    with torch.inference_mode():
        for xs, _, idx, ok in dl:
            outs = []
            for m in models:                           # launches are asynchronous across GPUs
                x = xs[m.group].to(m.device, non_blocking=True)
                with torch.autocast(m.device.type, dtype=torch.float16, enabled=m.device.type == "cuda"):
                    outs.append((m.name, m.forward(x)))
            ii = idx.numpy()
            for name, out in outs:
                logits[name][ii] = out.float().cpu().numpy().astype(np.float16)
            failed += int((~ok).sum())
            done += len(ii)
            if done / N >= next_log:
                rate = done / (time.time() - t1)
                print(f"    {done}/{N} images  {rate:.0f} img/s", flush=True)
                next_log += 0.1
            if (time.time() - t0) / 3600 > args.time_budget_h:
                raise TimeBudgetExceeded
    if failed > 0.001 * N:
        raise RuntimeError(f"{failed} of {N} images could not be decoded")
    return logits, failed


def top1(logits: np.ndarray, labels: np.ndarray, subset) -> float:
    sub = np.asarray(subset)
    pred = sub[np.argmax(logits[:, sub].astype(np.float32), axis=1)]
    return float(np.mean(pred == labels) * 100)


# --------------------------------------------------------------------------- caches
def build_task_caches(raw_dir: Path, cache_dir: Path, models) -> list[str]:
    written = []
    for model in models:
        hold_path = raw_dir / f"imagenet_val__{model}.npz"
        if not hold_path.exists():
            continue
        h = np.load(hold_path)
        for task, (_, targets) in TASKS.items():
            have = {t: raw_dir / f"{ds}__{model}.npz" for t, ds in targets.items()}
            have = {t: p for t, p in have.items() if p.exists()}
            if not have:
                continue
            arrays, info = {}, {}
            if task == "imagenet":
                subset = np.arange(1000)
            else:
                subset = np.load(next(iter(have.values())))["subset"].astype(np.int64)
            remap = np.full(1000, -1)
            remap[subset] = np.arange(len(subset))
            keep = remap[h["labels"].astype(np.int64)] >= 0
            arrays["logits_holdout"] = h["logits"][keep][:, subset]
            arrays["y_holdout"] = remap[h["labels"].astype(np.int64)[keep]]
            arrays["ids_holdout"] = h["ids"][keep]
            for t, p in have.items():
                z = np.load(p)
                suffix = "target" if t == "target" else f"target_{t}"
                lab = remap[z["labels"].astype(np.int64)]
                if (lab < 0).any():
                    raise ValueError(f"{p.name}: labels outside the task's class subset")
                arrays[f"logits_{suffix}"] = z["logits"][:, subset]
                arrays[f"y_{suffix}"] = lab
                arrays[f"ids_{suffix}"] = z["ids"]
                info[t] = json.loads(str(z["meta"]))
            meta = {"dataset": task, "model": model, "class_wnids": [str(w) for w in np.asarray(h["wnids"])[subset]],
                    "n_classes": int(len(subset)), "holdout": json.loads(str(h["meta"])), "targets": info}
            out = cache_dir / f"{task}__{model}.npz"
            cp.save_cache(out, meta, **arrays)
            written.append(out.name)
    return written


# --------------------------------------------------------------------------- main
def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "torch", "torchvision", "open_clip", "PIL"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", None)
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        out["gpus"] = []
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--imagenet-root", default=None, help="folder with LOC_val_solution.csv (default: search)")
    ap.add_argument("--search-roots", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--datasets", nargs="+", default=list(di.DATASETS), choices=di.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 8))
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--url", action="append", default=[], help="override a source URL: name=url")
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--limit", type=int, default=None, help=argparse.SUPPRESS)       # tests only
    ap.add_argument("--expect", action="append", default=[], help=argparse.SUPPRESS)  # tests only: name=count
    args = ap.parse_args(argv)

    import torch
    t0 = time.time()
    out = Path(args.out_dir)
    raw_dir, cache_dir = out / "raw_logits", out / "caches"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kv in args.url:
        k, v = kv.split("=", 1)
        di.SOURCES[k]["url"] = v
    for kv in args.expect:
        k, v = kv.split("=", 1)
        if k == "imagenet_val":
            di.VAL_EXPECTED = int(v)
        else:
            di.SOURCES[k]["expected"] = int(v)
    vers = versions()
    print("versions:", json.dumps(vers), flush=True)
    root = Path(args.imagenet_root) if args.imagenet_root else di.find_imagenet_root(args.search_roots)
    wnids = di.imagenet_wnids(root)
    print("ImageNet root:", root, flush=True)

    todo = [d for d in args.datasets if not all((raw_dir / f"{d}__{m}.npz").exists() for m in args.models)]
    if todo:
        gpus = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
        torch.backends.cudnn.benchmark = True
        models, load = [], {g: 0.0 for g in gpus}
        for name in sorted(args.models, key=lambda n: -GFLOPS.get(n, 1.0)):   # balance work across GPUs
            dev = min(gpus, key=lambda g: load[g])
            load[dev] += GFLOPS.get(name, 1.0)
            t1 = time.time()
            models.append(load_model(name, dev, pretrained=not args.no_pretrained))
            print(f"  loaded {name} on {dev} ({time.time() - t1:.0f}s)", flush=True)
        models.sort(key=lambda m: args.models.index(m.name))
        need_gb = max([di.SOURCES[d].get("size_gb", 3.0) for d in todo if d in di.SOURCES] + [1.0]) + 1.0
        scratch = Path(args.scratch) if args.scratch else di.pick_scratch(need_gb)
        print("scratch:", scratch, flush=True)
    for d in args.datasets:
        if d not in todo:
            print(f"[{d}] done already - skipping", flush=True)
            continue
        if (time.time() - t0) / 3600 > args.time_budget_h - 0.25:
            print(f"time budget nearly used - stopping before {d}; re-run to continue")
            break
        t1 = time.time()
        print(f"[{d}] preparing data", flush=True)
        prep = di.prepare(d, wnids, scratch, root)
        if args.limit:
            prep["items"], prep["ids"] = prep["items"][:args.limit], prep["ids"][:args.limit]
        labels = np.array([lab for _, lab in prep["items"]], dtype=np.int16)
        print(f"[{d}] {len(labels)} images, {len(prep['subset'])} classes; data ready in {time.time() - t1:.0f}s",
              flush=True)
        try:
            logits, failed = run_inference(prep, models, args, t0)
        except TimeBudgetExceeded:
            di.cleanup(prep["cleanup"])
            print(f"time budget reached during {d}; nothing saved for it - re-run to continue")
            break
        secs = time.time() - t1
        for m in models:
            acc = top1(logits[m.name], labels, prep["subset"])
            meta = {"dataset": d, "model": m.name, "n": int(len(labels)), "top1": acc, "failed_decodes": failed,
                    "seconds": round(secs, 1), "source": di.SOURCES.get(d, {}).get("url", str(root)),
                    "model_info": m.info, "versions": vers, "limit": args.limit}
            if d == "imagenet_val" and m.name in REF_VAL_TOP1:
                meta["reference_top1"] = REF_VAL_TOP1[m.name]
                meta["top1_check"] = "ok" if abs(acc - REF_VAL_TOP1[m.name]) <= VAL_TOL.get(m.name, 1.0) else "CHECK"
            cp.save_cache(raw_dir / f"{d}__{m.name}.npz", meta, logits=logits[m.name], labels=labels,
                          ids=np.array(prep["ids"]), subset=np.array(prep["subset"], dtype=np.int16),
                          wnids=np.array(wnids))
            flag = f"  [{meta.get('top1_check')} vs {REF_VAL_TOP1[m.name]}]" if "top1_check" in meta else ""
            print(f"[{d}/{m.name}] top-1 {acc:.2f}%{flag}", flush=True)
        di.cleanup(prep["cleanup"])
        print(f"[{d}] finished in {secs / 60:.1f} min (total {(time.time() - t0) / 60:.1f} min)", flush=True)

    written = build_task_caches(raw_dir, cache_dir, args.models)
    print("caches:", ", ".join(written) if written else "none yet", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
