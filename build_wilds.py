"""build_wilds.py - run G5: predictions of the official WILDS models on iWildCam and RxRx1.

Data. The official WILDS archives, hosted on Hugging Face by the WILDS authors and pinned to one revision:
    iWildCam v2.0   camera-trap photos, 182 species; shift = new camera locations       (CDLA-Permissive-1.0)
    RxRx1 v1.0      fluorescent cell images, 1,139 siRNA treatments; shift = new experiments   (CC BY-NC-SA 4.0)
Each archive is read while it downloads; only predictions are stored. Its SHA-256 and size must match the
published ones (Hugging Face LFS record and SHA256SUMS), and every image listed in metadata.csv must be read once.

Models. The official WILDS training runs (CodaLab worksheet "WILDS", seed 0): ERM, deepCORAL, IRM and groupDRO, a
ResNet-50 each, with the checkpoint WILDS selected ("best_model"). Preprocessing is that of the WILDS code:
    iWildCam   resize to 448 x 448 (no crop), ImageNet mean/std normalization
    RxRx1      no resize (256 x 256), each image standardized per channel by its own mean and (unbiased) std
Inference in fp16 autocast, as in G1-G4 (fp32 changes ResNet-50 predictions by 0.2%, protocol check of G2-G4).

Reproduction gate. Each official run also saved its metrics on every split at every epoch ({split}_eval.csv) and,
for RxRx1, the best model's prediction for every image. We recompute accuracy (and macro F1 and macro recall
for iWildCam, as WILDS computes them) with the same checkpoint and compare with the row of the checkpoint's epoch,
and for RxRx1 compare the predicted class image by image.

Outputs
    <out>/raw_logits/<dataset>_<split>__<model>.npz   logits (float16), labels, ids, in WILDS metadata order
    <out>/raw_logits/<dataset>_metadata.csv            metadata rows with split names (groups for later analyses)
    <report-dir>/  accuracy.csv, reproduction.csv, agreement.csv, checkpoints.csv, checks.csv, manifest.csv,
                   stream_<dataset>.json, official/ (the official eval and prediction files), summary.txt

    python build_wilds.py --out-dir . --report-dir results/wilds
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

import numpy as np

import build_image_cache as bic
import build_imagenet_c as bc
import cpshift as cp

CODALAB = "https://worksheets.codalab.org/rest/bundles/{}/contents/blob/{}"
DATASETS = {
    "rxrx1": {
        "url": "https://huggingface.co/datasets/pangwei/wilds-rxrx1/resolve/"
               "017ef63deb7ef69acef18df0ad3eff4d82e7c173/rxrx1_v1.0.tar.gz",
        "sha256": "56917c89524634dacc0b483c6318a4b9ef6818a184cfd1c92fe8d4d0311e5eaa", "bytes": 7407885783,
        "image_root": "images/", "size": None, "stored_size": 256, "label": "sirna_id",
        "splits": ("train", "val", "test", "id_test"), "eval_splits": ("val", "test", "id_test"),
        "metrics": ("acc_avg",),
        "models": {   # algorithm: (bundle, checkpoint file, bytes)
            "erm": ("0x7d33860545b64acca5047396d42c0ea0", "rxrx1_seed:0_epoch:best_model.pth", 103694703),
            "deepcoral": ("0x62ff9b5f4074426984f55a9296b29b1e", "rxrx1_seed:0_epoch:best_model.pth", 103748719),
            "irm": ("0xb0213fc41cbe447dbd831421c7b08d06", "rxrx1_seed:0_epoch:best_model.pth", 103694703),
            "groupdro": ("0x604d77dde3794ae2b6666b006101f91e", "rxrx1_seed:0_epoch:best_model.pth", 103694703)},
        "pred_file": "rxrx1_split:{split}_seed:0_epoch:best_pred.csv",
    },
    "iwildcam": {
        "url": "https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/"
               "78b5e7d858adb01cb5661c7b5f8666a4e91be2cb/iwildcam_v2.0.tar.gz",
        "sha256": "05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2", "bytes": 11957415473,
        "image_root": "train/", "size": 448, "label": "y",
        "splits": ("train", "val", "test", "id_val", "id_test"), "eval_splits": ("val", "test", "id_val", "id_test"),
        "metrics": ("acc_avg", "F1-macro_all", "recall-macro_all"),
        "models": {
            "erm": ("0xc006392d35404899bf248d8f3dc8a8f2", "best_model.pth", 95851119),
            "deepcoral": ("0xc2c4a715a1854dc8b6a8818588afa267", "best_model.pth", 95905135),
            "irm": ("0x466af6d839d64982bbe4271098b358c4", "best_model.pth", 95851119),
            "groupdro": ("0xdbc4fb15438644148285e10ec0abb0a6", "best_model.pth", 95851119)},
        "pred_file": None,
    },
}
MODELS = ("erm", "deepcoral", "irm", "groupdro")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TOL = {"acc_avg": 0.5, "F1-macro_all": 1.0, "recall-macro_all": 1.0}      # points
MIN_AGREEMENT = 0.99
CHUNK = 32


# --------------------------------------------------------------------------- metadata and splits (as in WILDS)
def split_names(dataset: str, df) -> np.ndarray:
    if dataset == "iwildcam":
        return df["split"].astype(str).to_numpy()
    s = df["dataset"].astype(str).to_numpy().copy()                     # rxrx1, split_scheme "official"
    s[(df["dataset"] == "train").to_numpy() & (df["site"] == 2).to_numpy()] = "id_test"
    return s


def image_key(dataset: str, df) -> np.ndarray:
    """Path of each metadata row's image, relative to the dataset folder, as WILDS builds it."""
    if dataset == "iwildcam":
        return ("train/" + df["filename"].astype(str)).to_numpy()
    return np.array([f"images/{r.experiment}/Plate{r.plate}/{r.well}_s{r.site}.png" for r in df.itertuples()])


def member_key(name: str, image_root: str) -> str | None:
    """'iwildcam_v2.0/train/x.jpg' -> 'train/x.jpg'; None for files outside the image folder."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    root = image_root.rstrip("/")
    for i, p in enumerate(parts[:-1]):
        if p == root:
            return "/".join(parts[i:])
    return None


# --------------------------------------------------------------------------- decoding (worker processes)
def decode_chunk(dataset: str, size: int | None, datas: list) -> tuple[list, list, list]:
    """PIL decoding as in WILDS: iWildCam resized to size x size (bilinear), RxRx1 as stored."""
    from PIL import Image
    out, modes, ok = [], [], []
    for b in datas:
        try:
            img = Image.open(io.BytesIO(b))
            img.load()
            modes.append(f"{img.mode} {img.size[0]}x{img.size[1]}")
            if img.mode != "RGB":
                img = img.convert("RGB")
            if size is not None:
                img = img.resize((size, size), Image.BILINEAR)
            out.append(np.asarray(img, dtype=np.uint8))
            ok.append(True)
        except Exception:  # noqa: BLE001 - counted and reported
            modes.append("failed")
            out.append(None)
            ok.append(False)
    return out, modes, ok


def decoded_chunks(files, dataset, size, workers, stop):
    """(keys, arrays, modes, ok) chunks in archive order; decoding runs in `workers` processes, a bounded
    number of chunks in flight."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    pending, keys, datas = deque(), [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        def flush():
            pending.append((list(keys), ex.submit(decode_chunk, dataset, size, list(datas))))
            keys.clear(), datas.clear()
        for key, data in files:
            if stop.is_set():
                return
            keys.append(key), datas.append(data)
            if len(keys) == CHUNK:
                flush()
            while len(pending) >= 3 * workers:
                k, f = pending.popleft()
                yield (k, *f.result())
        if keys:
            flush()
        while pending:
            k, f = pending.popleft()
            yield (k, *f.result())


# --------------------------------------------------------------------------- models
def wilds_state_dict(sd: dict) -> dict:
    """WILDS algorithm state dict -> torchvision ResNet state dict. ERM, IRM, groupDRO: 'model.<resnet keys>';
    deepCORAL: 'model.0.<featurizer>' + 'model.1.<linear>'; DataParallel adds 'module.'."""
    out = {}
    for k, v in sd.items():
        if not k.startswith("model."):
            continue
        k = k[len("model."):]
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("0."):
            k = k[2:]
        elif k.startswith("1."):
            k = "fc." + k[2:]
        out[k] = v
    return out


def load_checkpoint(path: Path):
    """torch.load with weights_only=True; numpy scalars (as in WILDS' saved metrics) are the only extra types
    allowed, under their numpy 1.x and 2.x names."""
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - retried with numpy scalar types allowed, nothing else
        try:
            from numpy._core import multiarray as ma
        except ImportError:                                           # numpy 1.x
            from numpy.core import multiarray as ma
        dtypes = [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32")]
        safe = [ma.scalar, np.dtype, *dtypes,
                (ma.scalar, "numpy.core.multiarray.scalar"), (ma.scalar, "numpy._core.multiarray.scalar")]
        with torch.serialization.safe_globals(safe):
            return torch.load(path, map_location="cpu", weights_only=True)


class WildsModel:
    def __init__(self, name, ckpt_path: Path, device, arch="resnet50"):
        import torch
        import torchvision
        ck = load_checkpoint(ckpt_path)
        sd = wilds_state_dict(ck["algorithm"])
        n_classes = int(sd["fc.weight"].shape[0])
        net = getattr(torchvision.models, arch)(weights=None, num_classes=n_classes)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"{name}: checkpoint does not fit {arch}: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.net = net.eval().to(device).to(memory_format=torch.channels_last)
        self.name, self.device, self.n_classes = name, device, n_classes
        self.epoch = int(ck.get("epoch", -1))
        bvm = ck.get("best_val_metric")
        self.best_val_metric = float(bvm) if bvm is not None else None

    def forward(self, x):
        return self.net(x.contiguous(memory_format=__import__("torch").channels_last))


def preprocess(dataset: str, u8, device):
    """uint8 NHWC -> the WILDS model input (float32 NCHW)."""
    import torch
    x = u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    if dataset == "iwildcam":
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        return (x - mean) / std
    mean = x.mean(dim=(2, 3), keepdim=True)                       # rxrx1: per image and channel
    std = x.std(dim=(2, 3), keepdim=True)                         # unbiased, as torch.Tensor.std in WILDS
    std = torch.where(std == 0, torch.ones_like(std), std)
    return (x - mean) / std


# --------------------------------------------------------------------------- metrics (as in WILDS)
def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import f1_score, recall_score
    labels = np.unique(y_true)
    return {"acc_avg": float(np.mean(y_pred == y_true)),
            "F1-macro_all": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
            "recall-macro_all": float(recall_score(y_true, y_pred, average="macro", labels=labels))}


# --------------------------------------------------------------------------- downloads of the official runs
def fetch(url: str, dest: Path, expect_bytes: int | None = None, retries: int = 5) -> str:
    """Download to dest; returns SHA-256. Size checked when given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        try:
            h = hashlib.sha256()
            with bc.open_url(url, timeout=120) as r, open(dest, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
                    h.update(b)
            if expect_bytes is not None and dest.stat().st_size != expect_bytes:
                raise OSError(f"{url}: {dest.stat().st_size} bytes, expected {expect_bytes}")
            return h.hexdigest()
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            print(f"    download failed ({e!r}); retrying", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
    raise AssertionError


def bundle_url(base: str, bundle: str, fname: str) -> str:
    return base.format(bundle, urllib.parse.quote(fname, safe=""))


# --------------------------------------------------------------------------- one dataset
def run_dataset(dataset, args, raw: Path, report_dir: Path, log=print) -> dict:
    import pandas as pd
    import torch
    spec = DATASETS[dataset]
    t0 = time.time()
    devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    official = report_dir / "official"
    ck_dir = Path(args.scratch) / "checkpoints"
    info = {"dataset": dataset, "problems": [], "checkpoints": [], "reproduction": [], "agreement": [],
            "accuracy": []}

    # 1. official checkpoints and their saved metrics
    models = []
    for i, name in enumerate(args.models):
        bundle, fname, nbytes = spec["models"][name]
        path = ck_dir / f"{dataset}_{name}.pth"
        digest = fetch(bundle_url(args.codalab, bundle, fname), path, nbytes)
        for split in spec["eval_splits"]:
            fetch(bundle_url(args.codalab, bundle, f"{split}_eval.csv"), official / f"{dataset}_{name}_{split}_eval.csv")
            if spec["pred_file"]:
                pf = spec["pred_file"].format(split=split)
                fetch(bundle_url(args.codalab, bundle, pf), official / f"{dataset}_{name}_{split}_best_pred.csv")
        dev = devices[i % len(devices)]
        m = WildsModel(name, path, dev, arch=args.arch)
        models.append(m)
        info["checkpoints"].append({"dataset": dataset, "model": name, "bundle": bundle, "file": fname,
                                    "bytes": nbytes, "sha256": digest, "epoch": m.epoch,
                                    "best_val_metric": m.best_val_metric, "n_classes": m.n_classes})
        log(f"  [{dataset}] {name}: bundle {bundle}, epoch {m.epoch}, {m.n_classes} classes, on {dev}", flush=True)

    # 2. archive: stream, decode, predict every image; keep metadata.csv
    log(f"  [{dataset}] checking the archive source", flush=True)
    source, probes = bc.select_source(args.source.get(dataset, [spec["url"]]), spec["bytes"])
    fmt = probes[-1]["format"]
    stream = {"source": source, "format": fmt, "probes": probes, "members": 0, "images": 0, "other_files": 0,
              "headers": 0, "bad_blocks": 0, "skipped_bytes": 0, "examples_bad": [], "modes": {}, "failed": 0}
    hs = bc.HashingStream(source, algo="sha256")
    buf = io.BufferedReader(hs, buffer_size=1 << 22)
    stop, extra_files = threading.Event(), {}

    def want(name):
        stream["members"] += 1
        key = member_key(name, spec["image_root"])
        if key is not None and key.lower().endswith((".jpg", ".jpeg", ".png")):
            return True
        base = name.rsplit("/", 1)[-1]
        if base in ("metadata.csv", "categories.csv") or base.startswith("RELEASE"):
            extra_files[base] = None                                # read below
            return True
        stream["other_files"] += 1
        return False

    def files():
        for name, data in bc.iter_tar(bc.open_archive(buf, fmt), want, stream):
            base = name.rsplit("/", 1)[-1]
            if base in extra_files and member_key(name, spec["image_root"]) is None:
                extra_files[base] = data
                continue
            yield member_key(name, spec["image_root"]), data
        while buf.read(1 << 22):                                    # rest of the archive, for the checksum
            pass

    keys, outs = [], {m.name: [] for m in models}
    t_s, done, next_log, pending_k, pending_x = time.time(), 0, 10000, [], []

    def run_batch():
        nonlocal done, next_log
        x8 = torch.from_numpy(np.stack(pending_x))
        if devices[0].type == "cuda":
            x8 = x8.pin_memory()
        inputs = {d: preprocess(dataset, x8, d) for d in devices}
        res = []
        with torch.inference_mode():
            for m in models:
                with torch.autocast(m.device.type, dtype=torch.float16, enabled=m.device.type == "cuda"):
                    res.append((m.name, m.forward(inputs[m.device])))
            for name, out in res:
                outs[name].append(out.float().cpu().numpy().astype(np.float16))
        keys.extend(pending_k)
        done += len(pending_k)
        pending_k.clear(), pending_x.clear()
        if done >= next_log:
            el = time.time() - t_s
            log(f"    {done} images  {done / el:.0f} img/s | archive {hs.pos / 1e9:.1f} of {spec['bytes'] / 1e9:.1f} GB",
                flush=True)
            next_log += 10000

    try:
        for ks, arrs, modes, oks in bc.threaded(decoded_chunks(files(), dataset, spec["size"], args.workers, stop)):
            for k, a, md, ok in zip(ks, arrs, modes, oks):
                stream["modes"][md] = stream["modes"].get(md, 0) + 1
                if not ok:
                    stream["failed"] += 1
                    continue
                pending_k.append(k), pending_x.append(a)
                if len(pending_k) == args.batch_size:
                    run_batch()
            if (time.time() - args.t_start) / 3600 > args.time_budget_h:
                raise bc.TimeBudgetExceeded
        if pending_k:
            run_batch()
    except bc.TimeBudgetExceeded:
        info["problems"].append(f"{dataset}: time budget reached")
    finally:
        stop.set()
        stream.update({"bytes": hs.pos, "total_bytes": hs.total, "seconds": round(time.time() - t_s, 1),
                       "reconnects": hs.reconnects, "sha256": hs.md5.hexdigest(), "response": hs.headers,
                       "images": done})
    ok_hash = hs.pos == (hs.total or hs.pos) == spec["bytes"] and stream["sha256"] == spec["sha256"]
    stream["hash_ok"] = ok_hash
    log(f"  [{dataset}] archive read: {hs.pos / 1e9:.2f} GB in {stream['seconds'] / 60:.1f} min, SHA-256 "
        f"{stream['sha256']} ({'matches' if ok_hash else 'DOES NOT MATCH'} the published value)", flush=True)
    if not ok_hash:
        info["problems"].append(f"{dataset}: archive SHA-256 or size does not match")
    if extra_files.get("metadata.csv") is None:
        info["problems"].append(f"{dataset}: metadata.csv not found in the archive")
        info["stream"] = stream
        return info

    # 3. metadata order, splits, labels; one file per split and model
    df = pd.read_csv(io.BytesIO(extra_files["metadata.csv"]))
    df["wilds_split"] = split_names(dataset, df)
    df["image"] = image_key(dataset, df)
    pos = {k: i for i, k in enumerate(keys)}
    stream["duplicates"] = len(keys) - len(pos)
    missing = [k for k in df["image"] if k not in pos]
    stream["missing"], stream["extra_images"] = len(missing), len(set(pos) - set(df["image"]))
    if missing or stream["duplicates"] or stream["failed"]:
        info["problems"].append(f"{dataset}: {len(missing)} metadata images missing, {stream['duplicates']} "
                                f"duplicates, {stream['failed']} decoding failures")
        info["stream"] = stream
        return info
    order = np.array([pos[k] for k in df["image"]])
    df.to_csv(raw / f"{dataset}_metadata.csv", index_label="row")         # all columns + split + image path
    logits = {name: np.concatenate(v)[order] for name, v in outs.items()}
    y_all = df[spec["label"]].to_numpy()
    counts = {}
    for split in spec["splits"]:
        sel = np.flatnonzero(df["wilds_split"].to_numpy() == split)
        counts[split] = int(len(sel))
        for m in models:
            L = logits[m.name][sel]
            pred = L.astype(np.float32).argmax(1)
            met = metrics(y_all[sel], pred)
            meta = {"dataset": dataset, "split": split, "model": m.name, "n": int(len(sel)),
                    "n_classes": m.n_classes, "top1": 100 * met["acc_avg"], "macro_f1": 100 * met["F1-macro_all"],
                    "checkpoint": next(c for c in info["checkpoints"] if c["model"] == m.name),
                    "source": spec["url"], "sha256": spec["sha256"],
                    "preprocessing": "WILDS: iwildcam resize 448x448 + ImageNet normalization; rxrx1 per-image "
                                     "standardization", "precision": "fp16 autocast"}
            cp.save_cache(raw / f"{dataset}_{split}__{m.name}.npz", meta, logits=L,
                          labels=y_all[sel].astype(np.int16), ids=df["image"].to_numpy()[sel].astype(str),
                          subset=np.arange(m.n_classes, dtype=np.int16))
            info["accuracy"].append({"dataset": dataset, "split": split, "model": m.name, "n": int(len(sel)),
                                     "top1": 100 * met["acc_avg"], "macro_f1": 100 * met["F1-macro_all"],
                                     "macro_recall": 100 * met["recall-macro_all"],
                                     "mean_conf": float(cp.softmax(L).max(1).mean())})
            if split not in spec["eval_splits"]:
                continue
            ev = pd.read_csv(official / f"{dataset}_{m.name}_{split}_eval.csv")
            row = ev[ev.epoch == m.epoch]
            for metric in spec["metrics"]:
                off = float(row[metric].iloc[0]) if len(row) and metric in row else float("nan")
                info["reproduction"].append({"dataset": dataset, "model": m.name, "split": split, "epoch": m.epoch,
                                             "metric": metric, "ours": 100 * met[metric], "official": 100 * off,
                                             "diff": 100 * (met[metric] - off), "tol": TOL[metric]})
            if spec["pred_file"]:
                op = pd.read_csv(official / f"{dataset}_{m.name}_{split}_best_pred.csv", header=None)[0].to_numpy()
                info["agreement"].append({"dataset": dataset, "model": m.name, "split": split, "n_official": len(op),
                                          "n": len(sel), "agreement": float(np.mean(op == pred))
                                          if len(op) == len(sel) else float("nan")})
    stream["split_counts"] = counts
    info["stream"] = stream
    log(f"  [{dataset}] done in {(time.time() - t0) / 60:.1f} min; splits {counts}", flush=True)
    return info


# --------------------------------------------------------------------------- report
def report(infos, report_dir: Path, raw: Path, args, versions, minutes) -> tuple[str, list]:
    import pandas as pd
    report_dir.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame([r for i in infos for r in i["accuracy"]])
    rep = pd.DataFrame([r for i in infos for r in i["reproduction"]])
    agr = pd.DataFrame([r for i in infos for r in i["agreement"]])
    cks = pd.DataFrame([r for i in infos for r in i["checkpoints"]])
    for df, name in ((acc, "accuracy"), (rep, "reproduction"), (agr, "agreement"), (cks, "checkpoints")):
        df.to_csv(report_dir / f"{name}.csv", index=False)
    for i in infos:
        (report_dir / f"stream_{i['dataset']}.json").write_text(json.dumps(i.get("stream", {}), indent=1, default=str))
    problems = [p for i in infos for p in i["problems"]]
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})
    for i in infos:
        d, st = i["dataset"], i.get("stream", {})
        check(f"{d}: archive SHA-256 and size equal the published values", bool(st.get("hash_ok")),
              f"{st.get('sha256')}; {st.get('bytes')} bytes")
        check(f"{d}: every metadata image read once", st.get("missing", 1) == 0 and st.get("duplicates", 1) == 0,
              f"missing {st.get('missing')}, duplicates {st.get('duplicates')}, extra images {st.get('extra_images')}")
        check(f"{d}: no decoding failures", st.get("failed", 1) == 0, f"{st.get('failed')} images")
        modes = st.get("modes", {})
        not_rgb = sum(n for m, n in modes.items() if not m.startswith("RGB "))
        check(f"{d}: every image stored as RGB", not_rgb == 0, f"{not_rgb} images converted")
        if DATASETS[d]["size"] is None and DATASETS[d].get("stored_size"):
            want = f"RGB {DATASETS[d]['stored_size']}x{DATASETS[d]['stored_size']}"
            other = sum(n for m, n in modes.items() if m != want)
            check(f"{d}: every image {DATASETS[d]['stored_size']} x {DATASETS[d]['stored_size']}", other == 0,
                  f"{other} images of another size")
        check(f"{d}: every tar header valid", st.get("bad_blocks", 0) == 0, f"{st.get('skipped_bytes', 0)} bytes skipped")
    if len(rep):
        bad = rep[~(rep["diff"].abs() <= rep["tol"])]
        check("reproduction of the official metrics (accuracy within 0.5, macro F1 and recall within 1.0 points)",
              len(bad) == 0, f"{len(rep) - len(bad)} of {len(rep)} within tolerance; largest |diff| "
              f"{rep['diff'].abs().max():.3f} points")
    if len(agr):
        lo = agr.agreement.min()
        check(f"RxRx1: predictions equal the official ones image by image (at least {MIN_AGREEMENT:.0%})",
              bool(lo >= MIN_AGREEMENT), f"lowest agreement {lo:.4f}, mean {agr.agreement.mean():.4f}")
    for p in problems:
        check("run problem", False, p)
    pd.DataFrame(checks).to_csv(report_dir / "checks.csv", index=False)
    man = [{"path": f"raw_logits/{p.name}", "bytes": p.stat().st_size, "sha256": bc.sha256_file(p)}
           for p in sorted(raw.glob("*")) if p.is_file() and p.name.split("_")[0] in DATASETS]
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(report_dir / "manifest.csv", index=False)
    (report_dir / "config.json").write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "t_start"},
                                                        "datasets": DATASETS, "versions": versions}, indent=1, default=str))
    L = ["===== WILDS RESULTS =====",
         f"G5 | runtime {minutes:.0f} min | GPUs {versions.get('gpus')} | torch {versions.get('torch')} | "
         f"torchvision {versions.get('torchvision')} | PIL {versions.get('PIL')}"]
    for i in infos:
        st = i.get("stream", {})
        L.append(f"{i['dataset']}: {st.get('bytes', 0) / 1e9:.2f} GB in {st.get('seconds', 0) / 60:.0f} min, "
                 f"{st.get('images')} images, format {st.get('format')}, reconnects {st.get('reconnects')}, SHA-256 "
                 f"{'matches' if st.get('hash_ok') else 'DOES NOT MATCH'}; split sizes {st.get('split_counts')}")
    if len(cks):
        L += ["", "CHECKPOINTS (official WILDS runs, seed 0)",
              cks[["dataset", "model", "bundle", "epoch", "n_classes", "sha256"]].to_string(index=False)]
    if len(acc):
        p = acc.pivot_table(index=["dataset", "split"], columns="model", values="top1", sort=False).round(2)
        L += ["", "TOP-1 ACCURACY (%)", p.to_string()]
        f = acc[acc.dataset == "iwildcam"]
        if len(f):
            L += ["", "iWildCam MACRO F1 (%)",
                  f.pivot_table(index="split", columns="model", values="macro_f1", sort=False).round(2).to_string()]
        c = acc.pivot_table(index=["dataset", "split"], columns="model", values="mean_conf", sort=False).round(3)
        L += ["", "MEAN TOP-1 CONFIDENCE", c.to_string()]
    if len(rep):
        r = rep.copy()
        r["key"] = r.dataset + " " + r.split + " " + r.metric
        L += ["", "REPRODUCTION: ours minus official, points (checkpoint epoch row of the official eval csv)",
              r.pivot_table(index="key", columns="model", values="diff", sort=False).round(3).to_string()]
    if len(agr):
        L += ["", "RxRx1 AGREEMENT WITH THE OFFICIAL PREDICTIONS (share of images with the same class)",
              agr.pivot_table(index="split", columns="model", values="agreement", sort=False).round(4).to_string()]
    L += ["", "CHECKS"] + [f"  {c['result']:5s} {c['check']}: {c['detail']}" for c in checks]
    L.append("===== END WILDS RESULTS =====")
    text = "\n".join(L)
    (report_dir / "summary.txt").write_text(text + "\n")
    return text, [c for c in checks if c["result"] != "ok"]


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["rxrx1", "iwildcam"], choices=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default="results/wilds")
    ap.add_argument("--scratch", default="/tmp/cpshift_wilds")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 2) - 1, 8)))
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--codalab", default=CODALAB, help=argparse.SUPPRESS)                  # tests only
    ap.add_argument("--source-json", default=None, help=argparse.SUPPRESS)                # tests only
    ap.add_argument("--spec-json", default=None, help=argparse.SUPPRESS)                  # tests only
    ap.add_argument("--arch", default="resnet50", help=argparse.SUPPRESS)                 # tests only
    args = ap.parse_args(argv)
    args.t_start = time.time()
    args.source = json.loads(Path(args.source_json).read_text()) if args.source_json else {}
    if args.spec_json:                                       # tests: other sizes, hashes, bundles
        for d, upd in json.loads(Path(args.spec_json).read_text()).items():
            DATASETS[d] = {**DATASETS[d], **upd}
    import torch
    torch.backends.cudnn.benchmark = True
    vers = bic.versions()
    try:
        import sklearn
        vers["sklearn"] = sklearn.__version__
    except ImportError:
        vers["sklearn"] = None
    print("versions:", json.dumps(vers), flush=True)
    raw, report_dir = Path(args.out_dir) / "raw_logits", Path(args.report_dir)
    raw.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    infos = []
    for d in args.datasets:
        print(f"[{d}] {DATASETS[d]['url']}", flush=True)
        try:
            infos.append(run_dataset(d, args, raw, report_dir))
        except Exception as e:  # noqa: BLE001 - reported; the other dataset still runs
            import traceback
            traceback.print_exc()
            infos.append({"dataset": d, "problems": [f"{d}: {e!r}"], "checkpoints": [], "reproduction": [],
                          "agreement": [], "accuracy": []})
    text, failed = report(infos, report_dir, raw, args, vers, (time.time() - args.t_start) / 60)
    print(text, flush=True)
    if failed:
        print("RUN NOT COMPLETE: " + "; ".join(c["detail"] if c["check"] == "run problem" else c["check"]
                                               for c in failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
