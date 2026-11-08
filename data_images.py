"""data_images.py - ImageNet-family data for run R2: locating, downloading and labelling.

  imagenet_val     ImageNet-1k validation set (50,000 images; source / calibration pool).
                   Read from the ImageNet Object Localization Challenge files attached as
                   input (LOC_val_solution.csv, LOC_synset_mapping.txt, ILSVRC/Data/CLS-LOC/val).
  imagenet_v2      ImageNet-V2 matched-frequency (10,000; re-collected test set), Hugging Face.
  imagenet_sketch  ImageNet-Sketch (~50,900; sketches), Hugging Face; read from the zip.
  imagenet_r       ImageNet-R (30,000; renditions, 200 classes), authors' server.
  imagenet_a       ImageNet-A (7,500; natural adversarial photos, 200 classes), authors' server.

All datasets were collected by university research groups. Labels use the standard
ImageNet-1k index order (sorted WordNet IDs). Tar archives are extracted while streaming,
so the archive itself never touches the disk; the Sketch zip is read without extraction.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import pandas as pd

IMAGE_EXTS = (".jpeg", ".jpg", ".png")
SOURCES = {
    "imagenet_v2": {"url": "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
                           "imagenetv2-matched-frequency.tar.gz",
                    "kind": "tar", "expected": 10000, "labels": "index_folder"},
    "imagenet_a": {"url": "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar",
                   "kind": "tar", "expected": 7500, "labels": "wnid_folder"},
    "imagenet_r": {"url": "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar",
                   "kind": "tar", "expected": 30000, "labels": "wnid_folder"},
    "imagenet_sketch": {"url": "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/"
                               "data/ImageNet-Sketch.zip",
                        "kind": "zip", "expected": 50889, "labels": "wnid_folder", "size_gb": 7.6},
}
VAL_EXPECTED = 50000
DATASETS = ("imagenet_val", "imagenet_v2", "imagenet_a", "imagenet_r", "imagenet_sketch")
SUBSET_DATASETS = ("imagenet_r", "imagenet_a")          # 200-class label spaces
USER_AGENT = "Mozilla/5.0 (cpshift research script)"


# ------------------------------------------------------------------------ locating
def find_dirs_with(filename: str, roots, max_depth: int = 6, prune=("ILSVRC", "train", "test")) -> list[Path]:
    """Directories (depth <= max_depth below any root) that contain `filename`.
    Huge folders such as ILSVRC/ are pruned so the search stays fast."""
    found = []
    for root in map(Path, roots):
        if not root.exists():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if filename in filenames:
                found.append(Path(dirpath))
            if len(Path(dirpath).parts) - base >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [d for d in dirnames if d not in prune]
    return sorted(set(found))


def find_imagenet_root(roots=("/kaggle/input",)) -> Path:
    for d in find_dirs_with("LOC_val_solution.csv", roots):
        if (d / "LOC_synset_mapping.txt").exists() and (d / "ILSVRC" / "Data" / "CLS-LOC" / "val").is_dir():
            return d
    raise FileNotFoundError("ImageNet validation data not found: expected LOC_val_solution.csv, "
                            "LOC_synset_mapping.txt and ILSVRC/Data/CLS-LOC/val under " + ", ".join(map(str, roots)))


def imagenet_wnids(root: Path) -> list[str]:
    wnids = [line.split()[0] for line in (Path(root) / "LOC_synset_mapping.txt").read_text().splitlines() if line.strip()]
    if len(wnids) != 1000 or len(set(wnids)) != 1000:
        raise ValueError(f"LOC_synset_mapping.txt: expected 1000 unique WordNet IDs, got {len(wnids)}")
    if wnids != sorted(wnids):
        raise ValueError("LOC_synset_mapping.txt is not in sorted WordNet-ID order")
    return wnids


def imagenet_val_items(root: Path, wnids: list[str]):
    """[(path, label)], ids for the 50,000 validation images."""
    idx = {w: i for i, w in enumerate(wnids)}
    sol = pd.read_csv(Path(root) / "LOC_val_solution.csv")
    sol = sol.sort_values("ImageId").reset_index(drop=True)
    labels = sol["PredictionString"].str.split().str[0].map(idx)
    if labels.isna().any():
        raise ValueError("LOC_val_solution.csv contains unknown WordNet IDs")
    val_dir = Path(root) / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    items = [(str(val_dir / f"{i}.JPEG"), int(l)) for i, l in zip(sol["ImageId"], labels)]
    missing = [p for p, _ in items[:: max(len(items) // 200, 1)] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} sampled validation images missing, e.g. {missing[0]}")
    return items, sol["ImageId"].astype(str).tolist()


# ---------------------------------------------------------------------- scratch space
def pick_scratch(need_gb: float, candidates=("/tmp", "/kaggle/temp", ".")) -> Path:
    best = None
    for c in candidates:
        p = Path(c)
        try:
            p.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(p).free / 1e9
        except OSError:
            continue
        if free >= need_gb:
            return p / "cpshift_scratch"
        best = max(best or (0, p), (free, p))
    raise OSError(f"no scratch location with {need_gb:.1f} GB free (best: {best})")


# ------------------------------------------------------------------------ download
def _open(url: str, start: int = 0, timeout: int = 120):
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def download_file(url: str, dest: Path, retries: int = 5, log_every_gb: float = 1.0) -> Path:
    """Download with resume on interruption."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            start = part.stat().st_size if part.exists() else 0
            with _open(url, start) as r:
                if start and r.status != 206:              # server ignored the range request
                    start = 0
                mode = "ab" if start else "wb"
                total = int(r.headers.get("Content-Length", 0)) + start
                done, next_log = start, start + log_every_gb * 1e9
                with open(part, mode) as f:
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
                        done += len(chunk)
                        if done >= next_log:
                            print(f"    {done / 1e9:.1f} / {total / 1e9:.1f} GB", flush=True)
                            next_log += log_every_gb * 1e9
            if total and part.stat().st_size != total:
                raise OSError(f"incomplete download ({part.stat().st_size} of {total} bytes)")
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    download attempt {attempt} failed: {e!r}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url} ({last!r})")


def _safe_relpath(name: str) -> str | None:
    """Keep '<class folder>/<file>' of an archive member; None for anything else."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if len(parts) < 2 or not parts[-1].lower().endswith(IMAGE_EXTS) or parts[-1].startswith("._"):
        return None
    return f"{parts[-2]}/{parts[-1]}"


def stream_extract_tar(url: str, dest: Path, retries: int = 3) -> int:
    """Extract image files of a (possibly gzipped) tar while downloading it."""
    dest = Path(dest)
    last = None
    for attempt in range(1, retries + 1):
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        n = 0
        try:
            with _open(url, timeout=300) as r, tarfile.open(fileobj=r, mode="r|*") as tf:
                for m in tf:
                    rel = _safe_relpath(m.name) if m.isfile() else None
                    if rel is None:
                        continue
                    out = dest / rel
                    out.parent.mkdir(exist_ok=True)
                    with tf.extractfile(m) as src, open(out, "wb") as f:
                        shutil.copyfileobj(src, f)
                    n += 1
                    if n % 10000 == 0:
                        print(f"    extracted {n} images", flush=True)
            return n
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    streaming attempt {attempt} failed after {n} files: {e!r}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"streaming extraction failed: {url} ({last!r})")


# ------------------------------------------------------------------------- labelling
def label_of(folder: str, mode: str, wnid_index: dict) -> int:
    if mode == "index_folder":
        k = int(folder)
        if not 0 <= k < 1000:
            raise ValueError(f"class folder {folder} outside 0..999")
        return k
    if folder not in wnid_index:
        raise ValueError(f"unknown WordNet ID folder {folder!r}")
    return wnid_index[folder]


def folder_items(root: Path, mode: str, wnids: list[str]):
    """[(path, label)], ids, class_subset for images stored as <root>/<class>/<file>."""
    idx = {w: i for i, w in enumerate(wnids)}
    items, ids = [], []
    folders = sorted(d.name for d in Path(root).iterdir() if d.is_dir())
    for folder in folders:
        lab = label_of(folder, mode, idx)
        for f in sorted(Path(root, folder).iterdir()):
            if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("._"):
                items.append((str(f), lab))
                ids.append(f"{folder}/{f.name}")
    subset = sorted({lab for _, lab in items})
    return items, ids, subset


def zip_items(zip_path: Path, mode: str, wnids: list[str]):
    """[(member name, label)], ids, class_subset for images inside a zip (read in place)."""
    idx = {w: i for i, w in enumerate(wnids)}
    items, ids = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            rel = _safe_relpath(name)
            if rel is None or "__MACOSX" in name:
                continue
            folder = rel.split("/")[0]
            items.append((name, label_of(folder, mode, idx)))
            ids.append(rel)
    subset = sorted({lab for _, lab in items})
    return items, ids, subset


def check_count(name: str, n: int, expected: int, tol: float = 0.01) -> None:
    if n < (1 - tol) * expected:
        raise ValueError(f"{name}: only {n} images found, expected about {expected}")
    if n != expected:
        warnings.warn(f"{name}: {n} images (reference count {expected})")


def prepare(name: str, wnids: list[str], scratch: Path, imagenet_root: Path | None = None) -> dict:
    """Return {'items', 'ids', 'subset', 'zip', 'cleanup'} for one dataset."""
    if name == "imagenet_val":
        items, ids = imagenet_val_items(imagenet_root, wnids)
        check_count(name, len(items), VAL_EXPECTED, tol=0.0)
        return {"items": items, "ids": ids, "subset": list(range(1000)), "zip": None, "cleanup": []}
    src = SOURCES[name]
    if src["kind"] == "tar":
        dest = Path(scratch) / name
        print(f"  streaming {src['url']}", flush=True)
        stream_extract_tar(src["url"], dest)
        items, ids, subset = folder_items(dest, src["labels"], wnids)
        cleanup, zpath = [dest], None
    else:
        zpath = Path(scratch) / f"{name}.zip"
        print(f"  downloading {src['url']}", flush=True)
        download_file(src["url"], zpath)
        items, ids, subset = zip_items(zpath, src["labels"], wnids)
        cleanup = [zpath]
    check_count(name, len(items), src["expected"], tol=0.02)
    if name in SUBSET_DATASETS and len(subset) != 200:
        raise ValueError(f"{name}: expected 200 classes, found {len(subset)}")
    return {"items": items, "ids": ids, "subset": subset, "zip": zpath, "cleanup": cleanup}


def cleanup(paths) -> None:
    for p in paths:
        p = Path(p)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
