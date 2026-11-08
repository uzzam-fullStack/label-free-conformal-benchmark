"""data_tabular.py - download, parse and split the three tabular datasets (run R1).

All three come from the UCI Machine Learning Repository (CC BY 4.0) and were
collected by university research groups - no government data:

  isolet    617 acoustic features of spoken letters A-Z (26 classes).
            source = isolet1-4 (120 speakers)  ->  target = isolet5 (30 new speakers)
  har       561 smartphone-sensor features, 6 activities.
            source = 21 'train' subjects       ->  target = 9 new 'test' subjects
  shoppers  online-shop sessions, binary label "did the visit end in a purchase".
            source = sessions from Feb-Oct     ->  target = Nov + Dec (holiday season)
            The Month column is dropped so models cannot see the shift variable.

Source data are split three ways:
  train    fits the model
  val      early stopping only
  holdout  the conformal calibration pool; never used for fitting or model selection
HAR windows overlap by 50 %, so its source split uses contiguous blocks of windows per
subject, and any window touching a block of another part is dropped ("purged").

Archives already present as <raw_dir>/<name>.zip are used without downloading.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import time
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASETS = ("isolet", "har", "shoppers")
UCI_URLS = {
    "isolet": "https://archive.ics.uci.edu/static/public/54/isolet.zip",
    "har": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "shoppers": "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
}
HOLD_FRAC, VAL_FRAC = 0.30, 0.15        # holdout share of source; val share of the rest
HAR_BLOCK = 25                          # windows per block (~32 s of activity)


@dataclass
class TabularSplit:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_hold: np.ndarray
    y_hold: np.ndarray
    X_target: np.ndarray
    y_target: np.ndarray
    idx_train: np.ndarray               # row numbers in the source table
    idx_val: np.ndarray
    idx_hold: np.ndarray
    idx_target: np.ndarray              # row numbers in the target table
    class_names: list
    feature_names: list
    info: dict = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


# ------------------------------------------------------------------------- download
def fetch(name: str, raw_dir) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{name}.zip"
    if path.exists() and zipfile.is_zipfile(path):
        return path
    url, tmp, last = UCI_URLS[name], path.with_suffix(".part"), None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (cpshift research script)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            if not zipfile.is_zipfile(tmp):
                raise OSError("downloaded file is not a zip archive")
            os.replace(tmp, path)
            print(f"  downloaded {name}: {path.stat().st_size / 1e6:.1f} MB")
            return path
        except Exception as e:  # noqa: BLE001 - report the last error after retries
            last = e
            time.sleep(5 * attempt)
    raise RuntimeError(f"Download of {name} failed after 3 attempts ({url}): {last!r}. "
                       f"Expected archive location: {path}")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expect(actual, expected, what: str, strict: bool) -> None:
    if actual != expected:
        msg = f"{what}: expected {expected}, got {actual} - is this the official UCI file?"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg)


def _members(zf: zipfile.ZipFile) -> list[str]:
    return [n for n in zf.namelist() if "__MACOSX" not in n and not n.endswith("/")]


def _decompress_Z(data: bytes) -> bytes:
    """Unix `compress` (.Z, LZW) files. Uses unlzw3 if installed, else the gzip CLI."""
    try:
        import unlzw3  # type: ignore
        return unlzw3.unlzw(data)
    except ImportError:
        pass
    res = subprocess.run(["gzip", "-dc"], input=data, capture_output=True, check=True)
    return res.stdout


# --------------------------------------------------------------------------- splits
def random_split(y: np.ndarray, seed: int, hold_frac=HOLD_FRAC, val_frac=VAL_FRAC):
    """Stratified train / val / holdout row indices."""
    idx = np.arange(len(y))
    rest, hold = train_test_split(idx, test_size=hold_frac, stratify=y, random_state=seed)
    tr, va = train_test_split(rest, test_size=val_frac, stratify=y[rest], random_state=seed + 1)
    return np.sort(tr), np.sort(va), np.sort(hold)


def blocked_split(groups: np.ndarray, labels: np.ndarray, seed: int, block=HAR_BLOCK,
                  hold_frac=HOLD_FRAC, val_frac=VAL_FRAC):
    """Train / val / holdout split for time-ordered windows (rows in file order).

    1. Cut each run of consecutive rows with the same (group, label) into contiguous
       blocks of at most `block` rows.
    2. Allocate blocks to the three parts, stratified by label (every class in every part).
    3. Purge: drop any row whose time neighbour (same group, next/previous row) is in a
       different part. Holdout rows are always kept; val beats train.
    Returns (train_idx, val_idx, holdout_idx, n_purged)."""
    groups, labels = np.asarray(groups), np.asarray(labels)
    rng = np.random.default_rng(seed)
    n = len(groups)
    cut = np.flatnonzero((groups[1:] != groups[:-1]) | (labels[1:] != labels[:-1])) + 1
    blocks = []
    for run in np.split(np.arange(n), cut):
        blocks += np.array_split(run, int(np.ceil(len(run) / block)))
    block_label = np.array([labels[b[0]] for b in blocks])
    part = np.full(n, -1)                               # 0 train, 1 val, 2 holdout
    for c in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(block_label == c))
        sizes = np.array([len(blocks[b]) for b in ids], dtype=float)
        mid = np.cumsum(sizes) - sizes / 2              # row position of each block's centre
        hold_rows = hold_frac * sizes.sum()
        val_rows = val_frac * (sizes.sum() - hold_rows)
        assign = np.where(mid < hold_rows, 2, np.where(mid < hold_rows + val_rows, 1, 0))
        if len(ids) >= 3:                               # every class in every part
            assign[0] = 2 if not np.any(assign == 2) else assign[0]
            if not np.any(assign == 1):
                assign[np.flatnonzero(assign == 0)[0]] = 1
        for b, a in zip(ids, assign):
            part[blocks[b]] = a
    drop = np.zeros(n, dtype=bool)
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        for a, b in zip(rows[:-1], rows[1:]):
            if part[a] != part[b]:
                drop[a if part[a] < part[b] else b] = True
    pick = lambda k: np.flatnonzero((part == k) & ~drop)  # noqa: E731
    return pick(0), pick(1), pick(2), int(drop.sum())


def _make_split(name, X_src, y_src, X_tgt, y_tgt, tr, va, ho, class_names, feature_names, info):
    X_src = np.ascontiguousarray(X_src, dtype=np.float32)
    X_tgt = np.ascontiguousarray(X_tgt, dtype=np.float32)
    y_src, y_tgt = np.asarray(y_src, np.int64), np.asarray(y_tgt, np.int64)
    K = len(class_names)
    counts = lambda y: np.bincount(y, minlength=K).tolist()  # noqa: E731
    info = dict(info)
    info.update(n_train=len(tr), n_val=len(va), n_hold=len(ho), n_target=len(y_tgt),
                n_features=X_src.shape[1], n_classes=K,
                class_counts={"train": counts(y_src[tr]), "val": counts(y_src[va]),
                              "hold": counts(y_src[ho]), "target": counts(y_tgt)})
    for part, ids in (("train", tr), ("val", va), ("hold", ho)):
        missing = [class_names[k] for k in range(K) if not np.any(y_src[ids] == k)]
        if missing:
            raise ValueError(f"{name}: classes {missing} missing from the {part} split")
    return TabularSplit(name, X_src[tr], y_src[tr], X_src[va], y_src[va], X_src[ho], y_src[ho],
                        X_tgt, y_tgt, tr, va, ho, np.arange(len(y_tgt)), list(class_names),
                        list(feature_names), info)


# ------------------------------------------------------------------------- datasets
def _read_isolet(zf: zipfile.ZipFile, prefix: str) -> np.ndarray:
    names = [n for n in _members(zf) if Path(n).name.startswith(prefix) and ".data" in Path(n).name]
    if not names:
        raise FileNotFoundError(f"no {prefix}.data[.Z] inside isolet.zip (found {_members(zf)})")
    raw = zf.read(names[0])
    if names[0].endswith(".Z"):
        raw = _decompress_Z(raw)
    df = pd.read_csv(io.BytesIO(raw), header=None, skipinitialspace=True)
    df = df.dropna(axis=1, how="all")                   # tolerate a trailing comma
    return df.to_numpy(dtype=np.float64)


def load_isolet(raw_dir, seed=0, strict=True) -> TabularSplit:
    path = fetch("isolet", raw_dir)
    with zipfile.ZipFile(path) as zf:
        src, tgt = _read_isolet(zf, "isolet1+2+3+4"), _read_isolet(zf, "isolet5")
    for arr, what, n in ((src, "isolet1-4", 6238), (tgt, "isolet5", 1559)):
        if arr.shape[1] != 618:
            raise ValueError(f"{what}: expected 617 features + label, got {arr.shape[1]} columns")
        _expect(arr.shape[0], n, f"{what} rows", strict)
    y_src, y_tgt = src[:, -1].astype(int) - 1, tgt[:, -1].astype(int) - 1
    for y in (y_src, y_tgt):
        if y.min() < 0 or y.max() > 25:
            raise ValueError("ISOLET labels must be 1..26")
    tr, va, ho = random_split(y_src, seed)
    info = {"source": "isolet1-4 (120 speakers)", "target": "isolet5 (30 unseen speakers)",
            "split": "stratified random rows", "url": UCI_URLS["isolet"], "sha256": sha256(path)}
    return _make_split("isolet", src[:, :-1], y_src, tgt[:, :-1], y_tgt, tr, va, ho,
                       [chr(65 + k) for k in range(26)], [f"f{j}" for j in range(617)], info)


def _har_zip(zf: zipfile.ZipFile) -> zipfile.ZipFile:
    """The UCI download wraps 'UCI HAR Dataset.zip' inside another zip; handle both layouts."""
    if any(n.endswith("X_train.txt") for n in _members(zf)):
        return zf
    for n in _members(zf):
        if n.lower().endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(zf.read(n)))
            if any(m.endswith("X_train.txt") for m in _members(inner)):
                return inner
    raise FileNotFoundError("X_train.txt not found in the HAR archive")


def _har_read(zf: zipfile.ZipFile, suffix: str) -> np.ndarray:
    names = [n for n in _members(zf) if n.endswith(suffix) and "Inertial" not in n]
    if len(names) != 1:
        raise FileNotFoundError(f"expected one file ending in {suffix}, found {names}")
    return pd.read_csv(io.BytesIO(zf.read(names[0])), sep=r"\s+", header=None).to_numpy()


def load_har(raw_dir, seed=0, strict=True) -> TabularSplit:
    path = fetch("har", raw_dir)
    with zipfile.ZipFile(path) as outer:
        zf = _har_zip(outer)
        X_tr, X_te = _har_read(zf, "train/X_train.txt"), _har_read(zf, "test/X_test.txt")
        y_tr, y_te = _har_read(zf, "train/y_train.txt")[:, 0], _har_read(zf, "test/y_test.txt")[:, 0]
        s_tr, s_te = _har_read(zf, "train/subject_train.txt")[:, 0], _har_read(zf, "test/subject_test.txt")[:, 0]
        labels = pd.read_csv(io.BytesIO(zf.read([n for n in _members(zf) if n.endswith("activity_labels.txt")][0])),
                             sep=r"\s+", header=None)
    for X, y, s, what in ((X_tr, y_tr, s_tr, "train"), (X_te, y_te, s_te, "test")):
        if X.shape[1] != 561:
            raise ValueError(f"HAR {what}: expected 561 features, got {X.shape[1]}")
        if not len(X) == len(y) == len(s):
            raise ValueError(f"HAR {what}: X, y and subject files have different lengths")
    _expect(len(X_tr), 7352, "HAR train rows", strict)
    _expect(len(X_te), 2947, "HAR test rows", strict)
    _expect(len(np.unique(s_tr)), 21, "HAR train subjects", strict)
    _expect(len(np.unique(s_te)), 9, "HAR test subjects", strict)
    if set(s_tr) & set(s_te):
        raise ValueError("HAR train and test subjects overlap")
    # Rows should be in time order within each subject: then activity labels come in long runs.
    changes = sum(int(np.sum(np.diff(y_tr[s_tr == s]) != 0)) for s in np.unique(s_tr))
    run_len = len(y_tr) / max(changes + len(np.unique(s_tr)), 1)
    # Time-ordered rows give runs of tens of windows (each protocol is recorded twice, so ~25-30);
    # shuffled rows would give runs of about 1.2 windows with 6 balanced classes.
    if run_len < 5:
        warnings.warn(f"HAR rows look shuffled (mean activity run {run_len:.1f} windows); "
                      "blocked splitting may not prevent overlap leakage")
    tr, va, ho, n_purged = blocked_split(s_tr, y_tr, seed)
    class_names = [str(v) for v in labels.sort_values(0)[1].tolist()]
    info = {"source": "21 train subjects (held-out blocks of their windows)", "target": "9 unseen test subjects",
            "split": f"contiguous blocks of <= {HAR_BLOCK} windows, stratified by activity; "
                     f"{n_purged} boundary windows purged",
            "mean_activity_run": round(run_len, 1), "url": UCI_URLS["har"], "sha256": sha256(path)}
    return _make_split("har", X_tr, y_tr - 1, X_te, y_te - 1, tr, va, ho, class_names,
                       [f"f{j}" for j in range(561)], info)


SHOPPERS_CATEGORICAL = ["VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
SHOPPERS_TARGET_MONTHS = ["Nov", "Dec"]


def load_shoppers(raw_dir, seed=0, strict=True) -> TabularSplit:
    path = fetch("shoppers", raw_dir)
    with zipfile.ZipFile(path) as zf:
        names = [n for n in _members(zf) if n.endswith(".csv")]
        if len(names) != 1:
            raise FileNotFoundError(f"expected one csv in the shoppers zip, found {names}")
        df = pd.read_csv(io.BytesIO(zf.read(names[0])))
    _expect(df.shape, (12330, 18), "shoppers table shape", strict)
    month = df["Month"].astype(str).str.strip()
    as01 = lambda s: s.astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0})  # noqa: E731
    y = as01(df["Revenue"])
    if y.isna().any():
        raise ValueError("Revenue column must be TRUE/FALSE")
    X = df.drop(columns=["Month", "Revenue"]).copy()
    X["Weekend"] = as01(X["Weekend"])
    X = pd.get_dummies(X, columns=SHOPPERS_CATEGORICAL, dtype=np.float32)   # schema from all rows, no labels
    is_tgt = month.isin(SHOPPERS_TARGET_MONTHS).to_numpy()
    X_src, y_src = X[~is_tgt].to_numpy(np.float32), y[~is_tgt].to_numpy()
    X_tgt, y_tgt = X[is_tgt].to_numpy(np.float32), y[is_tgt].to_numpy()
    tr, va, ho = random_split(y_src, seed)
    rate = lambda m: float(y[month.isin(m)].mean())  # noqa: E731
    src_months = sorted(set(month[~is_tgt]), key=lambda m: pd.to_datetime(m[:3], format="%b").month)
    info = {"source": f"sessions from {', '.join(src_months)}", "target": "sessions from Nov and Dec",
            "split": "stratified random rows", "purchase_rate_source": round(rate(src_months), 4),
            "purchase_rate_target": round(rate(SHOPPERS_TARGET_MONTHS), 4),
            "url": UCI_URLS["shoppers"], "sha256": sha256(path)}
    return _make_split("shoppers", X_src, y_src, X_tgt, y_tgt, tr, va, ho, ["no_purchase", "purchase"],
                       list(X.columns), info)


LOADERS = {"isolet": load_isolet, "har": load_har, "shoppers": load_shoppers}


def load(name: str, raw_dir, seed: int = 0, strict: bool = True) -> TabularSplit:
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return LOADERS[name](raw_dir, seed=seed, strict=strict)
