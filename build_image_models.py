"""build_image_models.py - run G7: ImageNet-family predictions of 18 more image models.

The same five image sets as run R2 (ImageNet val, ImageNet-V2, ImageNet-Sketch, ImageNet-R, ImageNet-A; about
148,000 images), read the same way and checked to be the same images, in the same order, with the same labels:
the ids and labels of every set must equal those of R2's verified prediction files, image by image, and R2's
ResNet-50 is run again as a control whose predictions must agree with R2's.

Models (18; with R2's four, 22 vision models from 56% to 85% ImageNet top-1, for N2 and N3):
    16 torchvision ImageNet models, each with the official weights of one torchvision release: AlexNet,
       ShuffleNetV2, ResNet-18, VGG-16-BN, MobileNetV3-L, DenseNet-121, ViT-B/32, Inception-v3, EfficientNet-B0,
       ResNet-50 (modern recipe), Swin-T, MaxViT-T, RegNetY-16GF (SWAG pretraining, linear head), ConvNeXt-B,
       EfficientNetV2-S and ViT-B/16 (SWAG pretraining, fine-tuned at 384 px)
     2 OpenAI CLIP models, zero-shot with the 80 OpenAI ImageNet prompt templates (as R2's CLIP ViT-B/16):
       RN50 and ViT-B/32, weights pinned to one Hugging Face revision and checked by SHA-256
Each model uses its own official preprocessing; every image is decoded once for all models. Logits are stored as
float16, in the R2 file layout.

Checks
    data       ImageNet-V2 and ImageNet-Sketch archives pinned to one Hugging Face revision, SHA-256 and size must
               match; ImageNet-R and -A (authors' server) are hashed and recorded; ids and labels equal R2's;
               no image fails to decode
    weights    torchvision checks each file's hash prefix; the full SHA-256 of every weight file is recorded;
               CLIP files must match their pinned SHA-256
    accuracy   ImageNet val top-1 within 0.5 points of the published torchvision value (1.0 for CLIP, against
               the OpenCLIP results table)
    control    R2's ResNet-50 run again: top-1 predictions agree with R2's on at least 99.5% of the images of
               every set, top-1 accuracy within 0.2 points

Outputs
    <out>/raw_logits/<dataset>__<model>.npz   1000-class logits, labels, ids (as in R2)
    <out>/caches/<task>__<model>.npz           cpshift caches (as in R2: imagenet, imagenet-r, imagenet-a)
    <report-dir>/ accuracy.csv, accuracy.png, models.csv, sources.csv, identity.csv, control.csv, checks.csv,
                  manifest.csv, config.json, summary.txt

    python build_image_models.py --out-dir . --imagenet-root <ImageNet data> --r2-dir <R2 raw_logits>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

import build_image_cache as bic
import cpshift as cp
import data_images as di

# name: (torchvision builder, weights, weight file, published ImageNet top-1, GFLOPS, channels_last, family)
TORCHVISION = {
    "alexnet": ("alexnet", "IMAGENET1K_V1", "alexnet-owt-7be5be79.pth", 56.522, 0.714, True, "AlexNet"),
    "shufflenet_v2_x1_0": ("shufflenet_v2_x1_0", "IMAGENET1K_V1", "shufflenetv2_x1-5666bf0f80.pth", 69.362, 0.145,
                           True, "ShuffleNetV2"),
    "resnet18": ("resnet18", "IMAGENET1K_V1", "resnet18-f37072fd.pth", 69.758, 1.814, True, "ResNet"),
    "vgg16_bn": ("vgg16_bn", "IMAGENET1K_V1", "vgg16_bn-6c64b313.pth", 73.36, 15.47, True, "VGG"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "IMAGENET1K_V1", "mobilenet_v3_large-8738ca79.pth", 74.042, 0.217,
                           True, "MobileNetV3"),
    "densenet121": ("densenet121", "IMAGENET1K_V1", "densenet121-a639ec97.pth", 74.434, 2.834, True, "DenseNet"),
    "vit_b_32": ("vit_b_32", "IMAGENET1K_V1", "vit_b_32-d86f8d99.pth", 75.912, 4.409, False, "ViT"),
    "inception_v3": ("inception_v3", "IMAGENET1K_V1", "inception_v3_google-0cc3c7bd.pth", 77.294, 5.713, True,
                     "Inception"),
    "efficientnet_b0": ("efficientnet_b0", "IMAGENET1K_V1", "efficientnet_b0_rwightman-7f5810bc.pth", 77.692, 0.386,
                        True, "EfficientNet"),
    "resnet50_v2": ("resnet50", "IMAGENET1K_V2", "resnet50-11ad3fa6.pth", 80.858, 4.089, True,
                    "ResNet (modern recipe)"),
    "swin_t": ("swin_t", "IMAGENET1K_V1", "swin_t-704ceda3.pth", 81.474, 4.491, False, "Swin"),
    "maxvit_t": ("maxvit_t", "IMAGENET1K_V1", "maxvit_t-bc5ab103.pth", 83.7, 5.558, False, "MaxViT"),
    "regnet_y_16gf_swag_lin": ("regnet_y_16gf", "IMAGENET1K_SWAG_LINEAR_V1", "regnet_y_16gf_lc_swag-f3ec0043.pth",
                               83.976, 15.912, True, "RegNet (SWAG pretraining, linear head)"),
    "convnext_base": ("convnext_base", "IMAGENET1K_V1", "convnext_base-6075fbad.pth", 84.062, 15.355, True,
                      "ConvNeXt"),
    "efficientnet_v2_s": ("efficientnet_v2_s", "IMAGENET1K_V1", "efficientnet_v2_s-dd5fe13b.pth", 84.228, 8.366,
                          True, "EfficientNetV2"),
    "vit_b_16_swag_e2e": ("vit_b_16", "IMAGENET1K_SWAG_E2E_V1", "vit_b_16_swag-9ac1b537.pth", 85.304, 55.484, False,
                          "ViT (SWAG pretraining, fine-tuned)"),
}
# name: (open_clip architecture, Hugging Face repo, revision, file, SHA-256, bytes, OpenCLIP top-1, approx. GFLOPS)
CLIP = {
    "clip_rn50": ("RN50", "timm/resnet50_clip.openai", "ec3d92cf63a5f9d591f0d611b736895966c73076",
                  "open_clip_model.safetensors", "da0baa37fb2211eee5729ab69ed587eb10d48f5b7076ceeed01552fc3d4cb4ee",
                  408291932, 59.82, 5.4),
    "clip_vit_b32": ("ViT-B-32", "timm/vit_base_patch32_clip_224.openai", "a6f597a30f7b82c51704746581f9a4e41421e878",
                     "open_clip_model.safetensors", "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31",
                     605143284, 63.32, 4.4),
}
MODELS = tuple(TORCHVISION) + tuple(CLIP)
CONTROL = "resnet50"                              # R2's ResNet-50 (IMAGENET1K_V1), run again, not saved
CONTROL_SPEC = ("resnet50", "IMAGENET1K_V1", "resnet50-0676ba61.pth", 76.13, 4.089, True, "ResNet (R2 control)")
TOL = {"torchvision": 0.5, "clip": 1.0}           # ImageNet val top-1, percentage points
MIN_CONTROL_AGREEMENT, CONTROL_TOP1_TOL = 0.995, 0.2

# R2's verified prediction files of its ResNet-50 (manifest of "Predictions of runs R1 and R2")
R2_REFERENCE = {
    "imagenet_val": ("ef80af00ca59f9082b20e2af400d4f307adbb36ed1d6b925180e11ce57e36def", 104741718),
    "imagenet_v2": ("3e01939c22771eca77a55e8daa4aa787346afd6d5ae4735473c4ac8fadd29eaf", 22021666),
    "imagenet_a": ("7ef88c7b9c7f95fca55706c8be016ed013940952ccdbd91adedfe584094b5a0c", 17664946),
    "imagenet_r": ("f44c7a8f50086f0f765ccc5fca05a5176618efe32dde1e7ef6ca5f9b8398dc1c", 63339898),
    "imagenet_sketch": ("0a9b466b9f87d349a45414ec5776fb01c9c1c547c2e007ea978e7968ef1df10a", 106806836),
}
# R2's verified top-1 (%), for the summary plot
R2_TOP1 = {"resnet50": (76.144, 63.20, 24.086, 36.160, 0.027), "vit_b_16": (81.066, 69.57, 29.405, 44.070, 20.760),
           "convnext_tiny": (82.514, 71.48, 30.773, 45.067, 22.787),
           "clip_vit_b16": (68.340, 61.97, 48.242, 77.683, 49.907)}
# Archives: ImageNet-V2 and -Sketch at the Hugging Face revision R2 read (pinned; SHA-256 = Git LFS object id);
# ImageNet-R and -A from the authors' server, which publishes no checksum (hashed and recorded)
SOURCES = {
    "imagenet_v2": {"url": "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/"
                           "d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz",
                    "sha256": "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c",
                    "bytes": 1264079360},
    "imagenet_sketch": {"url": "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/"
                               "0d8b8b5380efe50baae075842505918ad43c88fe/data/ImageNet-Sketch.zip",
                        "sha256": "4d3ce6b82a7c48aabf14aeac105eb533e75707f152cc858f55bfc022031a72ed",
                        "bytes": 7593573012},
    "imagenet_a": {"url": di.SOURCES["imagenet_a"]["url"], "sha256": None, "bytes": None},
    "imagenet_r": {"url": di.SOURCES["imagenet_r"]["url"], "sha256": None, "bytes": None},
}
TARGETS = ("imagenet_v2", "imagenet_sketch", "imagenet_r", "imagenet_a")


class TimeBudgetExceeded(Exception):
    pass


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def hash_prefix(filename: str) -> str | None:
    """The SHA-256 prefix torch.hub reads from a weight file name (name-<hex>.ext)."""
    m = re.search(r"-([a-f0-9]+)\.", filename)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- models
def tv_weights(builder: str, weights: str):
    import torchvision
    return torchvision.models.get_model_weights(builder)[weights]


def registry_problems() -> list[str]:
    """The pinned torchvision values must equal the installed torchvision's published metadata."""
    out = []
    for name, (b, w, f, ref, gflops, _, _) in {**TORCHVISION, CONTROL: CONTROL_SPEC}.items():
        W = tv_weights(b, w)
        meta = W.meta
        if Path(W.url).name != f:
            out.append(f"{name}: weight file {Path(W.url).name}, pinned {f}")
        if abs(meta["_metrics"]["ImageNet-1K"]["acc@1"] - ref) > 1e-9:
            out.append(f"{name}: published top-1 {meta['_metrics']['ImageNet-1K']['acc@1']}, pinned {ref}")
        if abs(meta["_ops"] - gflops) > 1e-9:
            out.append(f"{name}: GFLOPS {meta['_ops']}, pinned {gflops}")
    return out


def clip_head(module, tokenizer, classnames, templates, device):
    """Zero-shot classifier: mean normalized text embedding of the templates, per class (as in R2)."""
    import open_clip
    import torch
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        W = open_clip.build_zero_shot_classifier(module, tokenizer, classnames, templates, num_classes_per_batch=10,
                                                 device=device).float()
    return W


def load_model(name: str, device, pretrained: bool = True, templates_limit: int | None = None,
               classes_limit: int | None = None) -> bic.Model:
    """One G7 model (or the control); templates_limit and classes_limit shrink the CLIP head (tests only)."""
    import torch
    import torchvision
    if name.startswith("tiny"):                                  # tests: R2's tiny random models
        return bic.load_model(name, device, pretrained=False)
    spec = TORCHVISION.get(name) or (CONTROL_SPEC if name == CONTROL else None)
    if spec is not None:
        builder, wname, wfile, ref, gflops, chl, family = spec
        W = tv_weights(builder, wname)
        info = {"source": "torchvision", "builder": builder, "weights": f"{builder} {wname}", "file": wfile,
                "url": W.url, "reference_top1": ref, "gflops": gflops, "family": family,
                "params": int(W.meta["num_params"]), "license": W.meta.get("license", "BSD-3-Clause (torchvision)"),
                "transform": " ".join(repr(W.transforms()).split())}
        if pretrained:
            module = torchvision.models.get_model(builder, weights=W)          # torch.hub checks the hash prefix
            path = Path(torch.hub.get_dir()) / "checkpoints" / wfile
            info.update(sha256=sha256_file(path), bytes=path.stat().st_size)
            info["hash_prefix_ok"] = info["sha256"].startswith(hash_prefix(wfile) or "-")
        else:
            kw = {"image_size": W.meta["min_size"][0]} if builder.startswith("vit") else {}
            module = torchvision.models.get_model(builder, weights=None, **kw)
            info.update(sha256=None, bytes=None, hash_prefix_ok=None, weights_loaded="random init (test)")
        module = module.eval().to(device)
        conv = chl and device.type == "cuda"
        if conv:
            module = module.to(memory_format=torch.channels_last)

        def forward(x, m=module, conv=conv):
            return m(x.contiguous(memory_format=torch.channels_last) if conv else x)
        return bic.Model(name, module, W.transforms(), forward, device, info)
    if name in CLIP:
        import open_clip
        from open_clip import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
        arch, repo, rev, fname, sha, nbytes, ref, gflops = CLIP[name]
        info = {"source": "open_clip", "builder": arch, "weights": f"{repo}@{rev[:12]}/{fname}", "file": fname,
                "url": f"https://huggingface.co/{repo}/resolve/{rev}/{fname}", "reference_top1": ref,
                "gflops": gflops, "family": "CLIP (zero-shot)", "license": "MIT (OpenAI CLIP)"}
        if pretrained:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(repo_id=repo, filename=fname, revision=rev))
            got = sha256_file(path)
            info.update(sha256=got, bytes=path.stat().st_size)
            if got != sha or path.stat().st_size != nbytes:
                raise ValueError(f"{name}: weight file SHA-256 {got} ({path.stat().st_size} bytes), pinned {sha} "
                                 f"({nbytes} bytes)")
            ckpt = str(path)
        else:
            ckpt = None
            info.update(sha256=None, bytes=None, weights_loaded="random init (test)")
        # OpenAI weights were trained with QuickGELU; force it, as for R2's CLIP
        module, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=ckpt, force_quick_gelu=True)
        module = module.eval().to(device)
        info["params"] = int(sum(p.numel() for p in module.visual.parameters()))
        info["transform"] = " ".join(repr(preprocess).split())
        templates = OPENAI_IMAGENET_TEMPLATES[:templates_limit] if templates_limit else OPENAI_IMAGENET_TEMPLATES
        classnames = IMAGENET_CLASSNAMES[:classes_limit] if classes_limit else IMAGENET_CLASSNAMES
        W = clip_head(module, open_clip.get_tokenizer(arch), classnames, templates, device)
        scale = float(module.logit_scale.detach().exp())
        info.update(templates=len(templates), logit_scale=scale)

        def forward(x, m=module, W=W, scale=scale):
            f = m.encode_image(x)
            with torch.autocast(x.device.type, enabled=False):        # similarity head in float32
                f = f.float()
                return scale * (f / f.norm(dim=-1, keepdim=True)) @ W
        return bic.Model(name, module, preprocess, forward, device, info)
    raise ValueError(f"unknown model {name!r}")


def gflops_of(name: str) -> float:
    if name in TORCHVISION:
        return TORCHVISION[name][4]
    if name in CLIP:
        return CLIP[name][7]
    return CONTROL_SPEC[4] if name == CONTROL else 1.0


# --------------------------------------------------------------------------- data
class HashingReader:
    """File-like wrapper that hashes and counts every byte read."""

    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def drain(self):
        while self.read(1 << 22):
            pass


def stream_extract_tar_hashed(url: str, dest: Path, retries: int = 3) -> tuple[int, str, int]:
    """di.stream_extract_tar, also hashing the whole archive (trailing bytes included)."""
    dest = Path(dest)
    last = None
    for attempt in range(1, retries + 1):
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        n = 0
        try:
            with di._open(url, timeout=300) as r:
                hr = HashingReader(r)
                with tarfile.open(fileobj=hr, mode="r|*") as tf:
                    for m in tf:
                        rel = di._safe_relpath(m.name) if m.isfile() else None
                        if rel is None:
                            continue
                        out = dest / rel
                        out.parent.mkdir(exist_ok=True)
                        with tf.extractfile(m) as src, open(out, "wb") as f:
                            shutil.copyfileobj(src, f)
                        n += 1
                        if n % 10000 == 0:
                            print(f"    extracted {n} images", flush=True)
                hr.drain()
            return n, hr.h.hexdigest(), hr.n
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    streaming attempt {attempt} failed after {n} files: {e!r}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"streaming extraction failed: {url} ({last!r})")


def prepare(name: str, wnids, scratch: Path, root: Path, sources: dict | None = None) -> dict:
    """di.prepare with pinned sources and hashing: {'items', 'ids', 'subset', 'zip', 'cleanup', 'source'}."""
    sources = SOURCES if sources is None else sources
    if name == "imagenet_val":
        items, ids = di.imagenet_val_items(root, wnids)
        di.check_count(name, len(items), di.VAL_EXPECTED, tol=0.0)
        sol = Path(root) / "LOC_val_solution.csv"
        source = {"url": f"attached ImageNet data ({root})", "file": sol.name, "sha256": sha256_file(sol),
                  "bytes": sol.stat().st_size, "pinned": False, "ok": True}
        return {"items": items, "ids": ids, "subset": list(range(1000)), "zip": None, "cleanup": [], "source": source}
    src, kind = sources[name], di.SOURCES[name]
    if kind["kind"] == "tar":
        dest = Path(scratch) / name
        print(f"  streaming {src['url']}", flush=True)
        _, sha, nbytes = stream_extract_tar_hashed(src["url"], dest)
        items, ids, subset = di.folder_items(dest, kind["labels"], wnids)
        cleanup, zpath = [dest], None
    else:
        zpath = Path(scratch) / f"{name}.zip"
        print(f"  downloading {src['url']}", flush=True)
        di.download_file(src["url"], zpath)
        sha, nbytes = sha256_file(zpath), zpath.stat().st_size
        items, ids, subset = di.zip_items(zpath, kind["labels"], wnids)
        cleanup = [zpath]
    pinned = src["sha256"] is not None
    ok = (sha == src["sha256"] and nbytes == src["bytes"]) if pinned else True
    source = {"url": src["url"], "file": Path(src["url"]).name, "sha256": sha, "bytes": nbytes, "pinned": pinned,
              "pinned_sha256": src["sha256"], "pinned_bytes": src["bytes"], "ok": ok}
    di.check_count(name, len(items), kind["expected"], tol=0.02)
    if name in di.SUBSET_DATASETS and len(subset) != 200:
        raise ValueError(f"{name}: expected 200 classes, found {len(subset)}")
    return {"items": items, "ids": ids, "subset": subset, "zip": zpath, "cleanup": cleanup, "source": source}


def run_inference(prep: dict, models: list, batch_size: int, workers: int, prefetch: int, t0: float,
                  budget_h: float) -> tuple[dict, int]:
    """bic.run_inference with a smaller prefetch (many preprocessing pipelines per image); returns the number of
    images that failed to decode instead of stopping."""
    import torch
    from torch.utils.data import DataLoader
    groups = {}
    for m in models:
        groups.setdefault(m.group, m.transform)
    ds = bic.ImageDataset(prep["items"], groups, prep["zip"])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=any(m.device.type == "cuda" for m in models),
                    prefetch_factor=prefetch if workers > 0 else None)
    N = len(ds)
    logits = {m.name: np.empty((N, 1000), dtype=np.float16) for m in models}
    failed, done, next_log, t1 = 0, 0, 0.1, time.time()
    with torch.inference_mode():
        for xs, _, idx, ok in dl:
            outs = []
            for m in models:                                     # launches are asynchronous across GPUs
                x = xs[m.group].to(m.device, non_blocking=True)
                with torch.autocast(m.device.type, dtype=torch.float16, enabled=m.device.type == "cuda"):
                    outs.append((m.name, m.forward(x)))
            ii = idx.numpy()
            for name, out in outs:
                logits[name][ii] = out.float().cpu().numpy().astype(np.float16)
            failed += int((~ok).sum())
            done += len(ii)
            if done / N >= next_log:
                print(f"    {done}/{N} images  {done / (time.time() - t1):.0f} img/s", flush=True)
                next_log += 0.1
            if (time.time() - t0) / 3600 > budget_h:
                raise TimeBudgetExceeded
    return logits, failed


def predictions(logits: np.ndarray, subset) -> tuple[np.ndarray, np.ndarray]:
    """Top-1 class (1000-class index) and its softmax probability, within the set's label space."""
    sub = np.asarray(subset)
    z = logits[:, sub].astype(np.float32)
    k = np.argmax(z, axis=1)
    z = z - z.max(axis=1, keepdims=True)
    conf = 1.0 / np.exp(z).sum(axis=1)
    return sub[k], conf


# --------------------------------------------------------------------------- report
def accuracy_plot(acc, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    def pr(a):
        return norm.ppf(np.clip(np.asarray(a, dtype=float) / 100, 1e-4, 1 - 1e-4))
    ticks = np.array([0.1, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    val = acc[acc.dataset == "imagenet_val"].set_index("model").top1
    for ax, t in zip(axes, TARGETS):
        tgt = acc[acc.dataset == t].set_index("model").top1
        names = [m for m in tgt.index if m in val.index]
        std = [m for m in names if m in TORCHVISION and "swag" not in m]
        if len(std) >= 3:
            b = np.polyfit(pr(val[std]), pr(tgt[std]), 1)
            xs = np.linspace(pr(50), pr(90), 50)
            ax.plot(xs, np.polyval(b, xs), color="0.6", lw=1, label="fit, ImageNet-trained (G7)")
        for group, mk, col in (("G7 torchvision", "o", "#2b6cb0"), ("G7 SWAG", "s", "#b7791f"),
                               ("G7 CLIP", "^", "#c53030")):
            sel = [m for m in names if (m in CLIP) == (group == "G7 CLIP") and
                   (("swag" in m) == (group == "G7 SWAG")) and (m in TORCHVISION or m in CLIP)]
            if sel:
                ax.scatter(pr(val[sel]), pr(tgt[sel]), marker=mk, color=col, s=28, label=group, zorder=3)
        i = TARGETS.index(t) + 1
        r2x = [v[0] for v in R2_TOP1.values()]
        r2y = [v[i] for v in R2_TOP1.values()]
        ax.scatter(pr(r2x), pr(r2y), marker="D", facecolors="none", edgecolors="0.2", s=34, label="R2", zorder=3)
        ax.plot([pr(1), pr(99)], [pr(1), pr(99)], ls=":", color="0.75", lw=1)
        ax.set_xlim(pr(50), pr(90))
        ax.set_ylim(pr(0.02), pr(95))                       # R2's ResNet-50 scores 0.03% on ImageNet-A
        xt = ticks[(ticks >= 50) & (ticks <= 90)]
        ax.set_xticks(pr(xt), [f"{v:g}" for v in xt])
        ax.set_yticks(pr(ticks), [f"{v:g}" for v in ticks])
        ax.set_title(t.replace("imagenet_", "ImageNet-").replace("-v2", "-V2").replace("-r", "-R").replace(
            "-a", "-A").replace("-sketch", "-Sketch"))
        ax.set_xlabel("ImageNet val top-1 (%, probit scale)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("shifted-set top-1 (%, probit scale)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("G7: accuracy of 22 vision models on the four shifted sets against ImageNet val", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(report_dir: Path, out: Path, info: dict, rows, identity, control, sources, model_info, problems,
           vers, args, t0) -> int:
    import pandas as pd
    report_dir.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame(rows)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})

    for p in info.get("registry", []):
        problems.append("registry: " + p)
    check("pinned torchvision weights and published top-1 equal the installed torchvision metadata",
          not info.get("registry"), "; ".join(info.get("registry", [])) or f"{len(TORCHVISION) + 1} entries")
    check("R2 reference files equal R2's verified prediction files (SHA-256 and size)",
          all(r["ok"] for r in info["reference"]), "; ".join(f"{r['dataset']} {r['detail']}" for r in info["reference"]))
    for s in sources:
        if s["dataset"] == "imagenet_val":
            what = "attached ImageNet data; labels file SHA-256 recorded"
        else:
            what = "pinned SHA-256 and size match" if s["pinned"] else "no published checksum; SHA-256 recorded"
        check(f"{s['dataset']}: source ({what})", s["ok"],
              f"{s['sha256']}; {s['bytes']} bytes" + ("" if s["ok"] else f"; pinned {s.get('pinned_sha256')} "
                                                       f"({s.get('pinned_bytes')} bytes)"))
    for r in identity:
        check(f"{r['dataset']}: same images, order and labels as R2", r["ok"], r["detail"])
    for m in model_info:
        if m.get("source") == "torchvision" and m.get("sha256"):
            check(f"{m['model']}: weight file matches the hash in its name (torchvision)", bool(m["hash_prefix_ok"]),
                  f"{m['file']}: {m['sha256']}")
    if not acc.empty:
        val = acc[acc.dataset == "imagenet_val"]
        for _, r in val.iterrows():
            if pd.notna(r.reference_top1):
                check(f"{r.model}: ImageNet val top-1 within {r.tol} points of the published value",
                      abs(r.top1 - r.reference_top1) <= r.tol,
                      f"{r.top1:.3f} vs {r.reference_top1:.3f} ({r.top1 - r.reference_top1:+.3f})")
        fails = acc.groupby("dataset").failed_decodes.max()
        check("no image failed to decode", int(fails.sum()) == 0, ", ".join(f"{d} {n}" for d, n in fails.items()))
    for c in control:
        check(f"{c['dataset']}: control (R2's ResNet-50 run again) agrees with R2",
              c["agreement"] >= MIN_CONTROL_AGREEMENT and abs(c["top1_diff"]) <= CONTROL_TOP1_TOL,
              f"agreement {c['agreement']:.4%}, top-1 {c['top1']:.3f} vs R2 {c['top1_r2']:.3f}, "
              f"max |logit diff| {c['max_abs_logit_diff']:.4f}")
    done = {(r["dataset"], r["model"]) for r in rows}
    want = {(d, m) for d in args.datasets for m in args.models}
    missing = sorted(want - done)
    check("every set x model prediction file written", not missing,
          f"{len(done)} of {len(want)}" + (f"; missing {missing[:6]}" if missing else ""))
    for p in problems:
        check("run problem", False, p)

    # manifest of every output file
    man = []
    for sub in ("raw_logits", "caches"):
        for p in sorted((out / sub).glob("*.npz")):
            if any(p.name.endswith(f"__{m}.npz") for m in args.models):
                man.append({"path": f"{sub}/{p.name}", "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(report_dir / "manifest.csv", index=False)
    acc.to_csv(report_dir / "accuracy.csv", index=False)
    pd.DataFrame(model_info).to_csv(report_dir / "models.csv", index=False)
    pd.DataFrame(sources).to_csv(report_dir / "sources.csv", index=False)
    pd.DataFrame(identity).to_csv(report_dir / "identity.csv", index=False)
    pd.DataFrame(control).to_csv(report_dir / "control.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(report_dir / "checks.csv", index=False)
    cfg = {"models": list(args.models), "control": args.control, "datasets": list(args.datasets),
           "batch_size": args.batch_size, "workers": args.workers, "prefetch": args.prefetch,
           "time_budget_h": args.time_budget_h, "tolerances": TOL, "min_control_agreement": MIN_CONTROL_AGREEMENT,
           "control_top1_tol": CONTROL_TOP1_TOL, "sources": args.sources_pin, "r2_reference": args.r2_pin,
           "versions": vers, "runtime_min": round((time.time() - t0) / 60, 1)}
    (report_dir / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    if not acc.empty and (acc.dataset == "imagenet_val").any():
        try:
            accuracy_plot(acc, report_dir / "accuracy.png")
        except Exception as e:  # noqa: BLE001 - the plot is a convenience
            print("plot failed:", repr(e))

    lines = ["===== IMAGE MODELS RESULTS =====",
             f"G7 | runtime {(time.time() - t0) / 60:.0f} min | GPUs {vers.get('gpus')} | torch {vers.get('torch')} | "
             f"torchvision {vers.get('torchvision')} | open_clip {vers.get('open_clip')}"]
    for s in sources:
        lines.append(f"{s['dataset']}: {s['n']} images, {s['classes']} classes; {s['file']} "
                     f"{(s['bytes'] or 0) / 1e9:.2f} GB, SHA-256 {str(s['sha256'])[:16]}... "
                     f"({'pinned, ' + ('matches' if s['ok'] else 'DIFFERS') if s['pinned'] else 'recorded'})")
    if not acc.empty:
        pd.set_option("display.width", 200)
        t = acc.pivot(index="model", columns="dataset", values="top1")
        t = t[[d for d in args.datasets if d in t.columns]].reindex([m for m in args.models if m in t.index])
        lines += ["", "TOP-1 ACCURACY (%; ImageNet-R and -A within their 200 classes)", t.round(2).to_string()]
        c = acc.pivot(index="model", columns="dataset", values="mean_conf")
        c = c[[d for d in args.datasets if d in c.columns]].reindex([m for m in args.models if m in c.index])
        lines += ["", "MEAN TOP-1 CONFIDENCE", c.round(3).to_string()]
    if model_info:
        mi = pd.DataFrame(model_info).reindex(columns=["model", "family", "params", "gflops", "reference_top1", "file"])
        lines += ["", "MODELS", mi.to_string(index=False)]
    if control:
        lines += ["", "CONTROL: R2's ResNet-50 run again", pd.DataFrame(control).round(5).to_string(index=False)]
    lines += ["", "CHECKS"] + [f"  {r['result']:<5} {r['check']}: {r['detail']}" for r in checks]
    lines += [f"files written: {len(man)} ({sum(m['bytes'] for m in man) / 1e9:.2f} GB), SHA-256 in manifest.csv",
              "===== END IMAGE MODELS RESULTS ====="]
    text = "\n".join(lines)
    (report_dir / "summary.txt").write_text(text + "\n")
    print(text, flush=True)
    bad = [r["check"] for r in checks if r["result"] != "ok"]
    if bad:
        print("RUN NOT COMPLETE: " + "; ".join(bad[:8]), flush=True)
        return 1
    return 0


# --------------------------------------------------------------------------- main
def versions() -> dict:
    out = bic.versions()
    for mod in ("huggingface_hub", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default="results/image_models")
    ap.add_argument("--imagenet-root", default=None, help="folder with LOC_val_solution.csv (default: search)")
    ap.add_argument("--r2-dir", required=True, help="folder with R2's raw_logits/<dataset>__resnet50.npz files")
    ap.add_argument("--search-roots", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--datasets", nargs="+", default=list(di.DATASETS), choices=di.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--control", default=CONTROL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 8))
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)        # tests only
    ap.add_argument("--expect", action="append", default=[], help=argparse.SUPPRESS)       # tests: name=count
    ap.add_argument("--sources-json", default=None, help=argparse.SUPPRESS)                # tests: source pins
    ap.add_argument("--reference-json", default=None, help=argparse.SUPPRESS)              # tests: R2 file pins
    ap.add_argument("--reference-top1-json", default=None, help=argparse.SUPPRESS)         # tests: model refs
    args = ap.parse_args(argv)

    import torch
    t0 = time.time()
    out = Path(args.out_dir)
    raw_dir, cache_dir = out / "raw_logits", out / "caches"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kv in args.expect:
        k, v = kv.split("=", 1)
        if k == "imagenet_val":
            di.VAL_EXPECTED = int(v)
        else:
            di.SOURCES[k]["expected"] = int(v)
    sources_pin = {k: dict(v) for k, v in SOURCES.items()}          # module constants stay as pinned
    if args.sources_json:
        for k, v in json.loads(Path(args.sources_json).read_text()).items():
            sources_pin[k].update(v)
    r2_pin = dict(R2_REFERENCE)
    if args.reference_json:
        r2_pin.update({k: tuple(v) for k, v in json.loads(Path(args.reference_json).read_text()).items()})
    args.sources_pin, args.r2_pin = sources_pin, r2_pin
    ref_override = json.loads(Path(args.reference_top1_json).read_text()) if args.reference_top1_json else {}
    vers = versions()
    print("versions:", json.dumps(vers), flush=True)
    info, problems = {"registry": registry_problems()}, []
    if info["registry"]:
        problems.append("pinned torchvision entries differ from the installed metadata")

    # R2's reference files: verified before anything else
    r2 = Path(args.r2_dir)
    info["reference"] = []
    for d in args.datasets:
        p = r2 / f"{d}__resnet50.npz"
        sha, nbytes = r2_pin[d]
        if not p.exists():
            info["reference"].append({"dataset": d, "ok": False, "detail": f"{p} not found"})
            continue
        got = sha256_file(p)
        ok = got == sha and p.stat().st_size == nbytes
        info["reference"].append({"dataset": d, "ok": ok, "detail": f"{got[:16]}... {'matches' if ok else 'DIFFERS'}"})
    ref_ok = {r["dataset"]: r["ok"] for r in info["reference"]}
    if not all(ref_ok.values()):
        problems.append("R2 reference files missing or different: nothing was run")
        return report(Path(args.report_dir), out, info, [], [], [], [], [], problems, vers, args, t0)

    root = Path(args.imagenet_root) if args.imagenet_root else di.find_imagenet_root(args.search_roots)
    wnids = di.imagenet_wnids(root)
    print("ImageNet root:", root, flush=True)
    gpus = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    torch.backends.cudnn.benchmark = True
    names = list(args.models) + [args.control]
    models, load, model_info = [], {g: 0.0 for g in gpus}, []
    for name in sorted(names, key=lambda n: -gflops_of(n)):           # balance the work across GPUs
        dev = min(gpus, key=lambda g: load[g])
        load[dev] += gflops_of(name)
        t1 = time.time()
        m = load_model(name, dev, pretrained=not args.no_pretrained)
        models.append(m)
        if name != args.control:
            model_info.append({"model": name, **{k: v for k, v in m.info.items()}})
        print(f"  loaded {name} on {dev} ({time.time() - t1:.0f}s)", flush=True)
    models.sort(key=lambda m: names.index(m.name))
    model_info.sort(key=lambda r: names.index(r["model"]))
    for r in model_info:
        if r["model"] in ref_override:
            r["reference_top1"] = ref_override[r["model"]]
    print(f"  {len({m.group for m in models})} preprocessing pipelines for {len(models)} models", flush=True)
    need_gb = 9.0 if "imagenet_sketch" in args.datasets else 4.0
    scratch = Path(args.scratch) if args.scratch else di.pick_scratch(need_gb)
    print("scratch:", scratch, flush=True)

    rows, identity, control, sources = [], [], [], []
    refs = {r["model"]: (r.get("reference_top1"), TOL["clip" if r.get("source") == "open_clip" else "torchvision"])
            for r in model_info}
    parts = Path(args.report_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for d in args.datasets:
        part = parts / f"{d}.json"
        if part.exists() and all((raw_dir / f"{d}__{m}.npz").exists() for m in args.models):
            saved = json.loads(part.read_text())             # finished in an earlier session: keep its checks
            if sorted(r["model"] for r in saved["rows"]) == sorted(args.models):
                rows += saved["rows"]
                identity += saved["identity"]
                control += saved["control"]
                sources += saved["sources"]
                print(f"[{d}] done already - skipping (re-run: delete its files)", flush=True)
                continue
        if (time.time() - t0) / 3600 > args.time_budget_h - 0.25:
            problems.append(f"time budget nearly used: stopped before {d}")
            break
        t1 = time.time()
        print(f"[{d}] preparing data", flush=True)
        try:
            prep = prepare(d, wnids, scratch, root, sources_pin)
        except Exception as e:  # noqa: BLE001 - reported, the other sets still run
            problems.append(f"{d}: data not prepared: {e!r}")
            continue
        labels = np.array([lab for _, lab in prep["items"]], dtype=np.int16)
        sources.append({"dataset": d, "n": len(labels), "classes": len(prep["subset"]), **prep["source"]})
        z = np.load(r2 / f"{d}__resnet50.npz")
        same_ids = len(z["ids"]) == len(prep["ids"]) and bool(np.all(z["ids"].astype(str) == np.array(prep["ids"])))
        same_labels = len(z["labels"]) == len(labels) and bool(np.all(z["labels"] == labels))
        same_subset = bool(np.array_equal(z["subset"].astype(np.int64), np.asarray(prep["subset"], dtype=np.int64)))
        id_ok = same_ids and same_labels and same_subset
        identity.append({"dataset": d, "n": len(labels), "n_r2": len(z["ids"]), "ids_equal": same_ids,
                         "labels_equal": same_labels, "classes_equal": same_subset, "ok": id_ok,
                         "detail": f"{len(labels)} images (R2 {len(z['ids'])}); ids {'equal' if same_ids else 'DIFFER'}"
                                   f", labels {'equal' if same_labels else 'DIFFER'}, classes "
                                   f"{'equal' if same_subset else 'DIFFER'}"})
        if not (id_ok and prep["source"]["ok"]):
            problems.append(f"{d}: data differ from R2 or from the pinned archive: not run")
            di.cleanup(prep["cleanup"])
            continue
        print(f"[{d}] {len(labels)} images, {len(prep['subset'])} classes, same as R2; data ready in "
              f"{time.time() - t1:.0f}s", flush=True)
        try:
            logits, failed = run_inference(prep, models, args.batch_size, args.workers, args.prefetch, t0,
                                           args.time_budget_h)
        except TimeBudgetExceeded:
            di.cleanup(prep["cleanup"])
            problems.append(f"time budget reached during {d}: nothing saved for it")
            break
        secs = time.time() - t1
        subset = prep["subset"]
        for m in models:
            pred, conf = predictions(logits[m.name], subset)
            acc = float(np.mean(pred == labels) * 100)
            if m.name == args.control:
                rpred, _ = predictions(z["logits"], subset)
                racc = float(np.mean(rpred == labels) * 100)
                diff = np.abs(logits[m.name].astype(np.float32) - z["logits"].astype(np.float32))
                control.append({"dataset": d, "n": len(labels), "agreement": float(np.mean(pred == rpred)),
                                "top1": acc, "top1_r2": racc, "top1_diff": acc - racc,
                                "max_abs_logit_diff": float(diff.max()), "mean_abs_logit_diff": float(diff.mean())})
                print(f"[{d}/control] agreement with R2 {np.mean(pred == rpred):.4%}, top-1 {acc:.2f} vs {racc:.2f}",
                      flush=True)
                continue
            ref, tol = refs[m.name] if d == "imagenet_val" else (None, None)
            meta = {"dataset": d, "model": m.name, "n": int(len(labels)), "top1": acc, "failed_decodes": failed,
                    "seconds": round(secs, 1), "source": prep["source"]["url"], "source_sha256": prep["source"]["sha256"],
                    "model_info": m.info, "versions": vers, "run": "G7"}
            if ref is not None:
                meta.update(reference_top1=ref, top1_check="ok" if abs(acc - ref) <= tol else "CHECK")
            cp.save_cache(raw_dir / f"{d}__{m.name}.npz", meta, logits=logits[m.name], labels=labels,
                          ids=np.array(prep["ids"]), subset=np.array(subset, dtype=np.int16), wnids=np.array(wnids))
            rows.append({"dataset": d, "model": m.name, "n": len(labels), "top1": acc,
                         "mean_conf": float(conf.mean()), "reference_top1": ref, "tol": tol,
                         "failed_decodes": failed})
            print(f"[{d}/{m.name}] top-1 {acc:.2f}%" + (f" (published {ref:.2f})" if ref is not None else ""),
                  flush=True)
        del logits
        part.write_text(json.dumps({"rows": [r for r in rows if r["dataset"] == d],
                                    "identity": [r for r in identity if r["dataset"] == d],
                                    "control": [r for r in control if r["dataset"] == d],
                                    "sources": [r for r in sources if r["dataset"] == d]}, default=str))
        di.cleanup(prep["cleanup"])
        print(f"[{d}] finished in {secs / 60:.1f} min (total {(time.time() - t0) / 60:.1f} min)", flush=True)

    written = bic.build_task_caches(raw_dir, cache_dir, args.models)
    print("caches:", len(written), "files", flush=True)
    return report(Path(args.report_dir), out, info, rows, identity, control, sources, model_info, problems, vers,
                  args, t0)


if __name__ == "__main__":
    sys.exit(main())
