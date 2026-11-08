"""End-to-end smoke test on FAKE data written in the exact UCI file formats.

It checks the parsers (ISOLET .Z files, HAR nested zip, shoppers csv), the splits, the
cache builder and E1, without internet. Run: `python test_pipeline_synthetic.py`.
"""
import io
import re
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import build_tabular_cache
import cpshift as cp
import data_tabular as dt
import e1_sanity


# ------------------------------------------------------------------ fake raw files
def _lzw_compress(data: bytes) -> bytes:
    import ncompress  # pip install ncompress (test-only dependency)
    return ncompress.compress(data)


def fake_isolet(path: Path, rng):
    mus = rng.normal(size=(26, 617))
    def block(n_per_class, shift):
        y = np.repeat(np.arange(26), n_per_class)
        X = mus[y] + shift + rng.normal(scale=2.5, size=(len(y), 617))
        X = np.clip(X / 6, -1, 1)
        return "".join(", ".join(f"{v:.4f}" for v in row) + f", {lab + 1}.\n" for row, lab in zip(X, y)).encode()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("isolet1+2+3+4.data.Z", _lzw_compress(block(40, 0.0)))
        zf.writestr("isolet5.data.Z", _lzw_compress(block(12, 0.4)))
        zf.writestr("isolet.names", "fake")


def _har_fmt(X):
    s = "\n".join(" ".join(f"{v: .7e}" for v in row) for row in X) + "\n"
    return re.sub(r"e([+-])(\d\d)\b", r"e\g<1>0\2", s).encode()      # 3-digit exponents like UCI


def fake_har(path: Path, rng):
    mus = rng.normal(size=(6, 561))
    def subjects(ids):
        X, y, s = [], [], []
        for sid in ids:
            offset = rng.normal(scale=0.5, size=561)
            for act in rng.permutation(6):                 # time-ordered runs of one activity
                n = 60
                X.append(mus[act] + offset + rng.normal(scale=1.5, size=(n, 561)))
                y += [act + 1] * n
                s += [sid] * n
        return np.clip(np.vstack(X) / 5, -1, 1), np.array(y), np.array(s)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for part, ids in (("train", [1, 3, 5, 6, 7, 8]), ("test", [2, 4, 9])):
            X, y, s = subjects(ids)
            z.writestr(f"UCI HAR Dataset/{part}/X_{part}.txt", _har_fmt(X))
            z.writestr(f"UCI HAR Dataset/{part}/y_{part}.txt", "\n".join(map(str, y)) + "\n")
            z.writestr(f"UCI HAR Dataset/{part}/subject_{part}.txt", "\n".join(map(str, s)) + "\n")
            z.writestr(f"UCI HAR Dataset/{part}/Inertial Signals/body_acc_x_{part}.txt", "0 0\n")
        z.writestr("UCI HAR Dataset/activity_labels.txt",
                   "1 WALKING\n2 WALKING_UPSTAIRS\n3 WALKING_DOWNSTAIRS\n4 SITTING\n5 STANDING\n6 LAYING\n")
        z.writestr("__MACOSX/UCI HAR Dataset/._X_train.txt", "junk")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("UCI HAR Dataset.zip", inner.getvalue())
        zf.writestr("UCI HAR Dataset.names", "fake")


def fake_shoppers(path: Path, rng, n=2400):
    months = rng.choice(["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], size=n)
    page_values = rng.exponential(5, size=n) * (rng.uniform(size=n) < 0.3)
    df = pd.DataFrame({
        "Administrative": rng.poisson(2, n), "Administrative_Duration": rng.exponential(60, n),
        "Informational": rng.poisson(0.5, n), "Informational_Duration": rng.exponential(20, n),
        "ProductRelated": rng.poisson(30, n), "ProductRelated_Duration": rng.exponential(900, n),
        "BounceRates": rng.uniform(0, 0.2, n), "ExitRates": rng.uniform(0, 0.2, n), "PageValues": page_values,
        "SpecialDay": np.where(np.isin(months, ["Feb", "May"]), rng.choice([0, 0.2, 0.6, 1.0], n), 0.0),
        "Month": months, "OperatingSystems": rng.integers(1, 9, n), "Browser": rng.integers(1, 14, n),
        "Region": rng.integers(1, 10, n), "TrafficType": rng.integers(1, 21, n),
        "VisitorType": rng.choice(["Returning_Visitor", "New_Visitor", "Other"], n, p=[0.85, 0.13, 0.02]),
        "Weekend": np.where(rng.uniform(size=n) < 0.23, "TRUE", "FALSE"),
    })
    logit = -2.2 + 0.25 * page_values + 0.8 * np.isin(months, ["Nov", "Dec"])
    df["Revenue"] = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logit)), "TRUE", "FALSE")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("online_shoppers_intention.csv", df.to_csv(index=False))


# ------------------------------------------------------------------------- tests
def test_decompress_Z_both_routes():
    data = b"-0.4394, -0.0930, 1.\n" * 500
    z = _lzw_compress(data)
    assert z[:2] == b"\x1f\x9d"
    assert dt._decompress_Z(z) == data                         # unlzw3 route (if installed)
    saved = sys.modules.get("unlzw3")
    sys.modules["unlzw3"] = None                               # force the gzip-CLI route
    try:
        assert dt._decompress_Z(z) == data
    finally:
        if saved is None:
            sys.modules.pop("unlzw3", None)
        else:
            sys.modules["unlzw3"] = saved


def test_blocked_split_has_no_leaky_neighbours():
    rng = np.random.default_rng(0)
    groups = np.repeat([1, 2, 3], [337, 412, 290])
    labels = np.concatenate([np.repeat(rng.permutation(6), int(np.ceil(k / 6)))[:k] for k in (337, 412, 290)])
    tr, va, ho, n_purged = dt.blocked_split(groups, labels, seed=0)
    for ids in (tr, va, ho):
        assert set(labels[ids]) == set(range(6)), "every class must appear in every part"
    part = np.full(len(groups), -1)
    part[tr], part[va], part[ho] = 0, 1, 2
    assert len(set(tr) | set(va) | set(ho)) == len(tr) + len(va) + len(ho)
    for i in range(len(groups) - 1):
        if groups[i] == groups[i + 1] and part[i] >= 0 and part[i + 1] >= 0:
            assert part[i] == part[i + 1], "adjacent windows ended up in different parts"
    assert 0.25 < len(ho) / len(groups) < 0.36 and n_purged > 0


def test_end_to_end():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw, caches, out = d / "raw", d / "caches", d / "e1"
        raw.mkdir()
        fake_isolet(raw / "isolet.zip", rng)
        fake_har(raw / "har.zip", rng)
        fake_shoppers(raw / "shoppers.zip", rng)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # row-count warnings expected on fake data
            s = dt.load("har", raw, seed=0, strict=False)
            assert s.class_names[0] == "WALKING" and s.X_train.shape[1] == 561
            assert not (set(s.idx_hold) & set(s.idx_train))
            sh = dt.load("shoppers", raw, seed=0, strict=False)
            assert "Month" not in sh.feature_names and "VisitorType_New_Visitor" in sh.feature_names
            assert sh.info["purchase_rate_target"] > sh.info["purchase_rate_source"]
            iso = dt.load("isolet", raw, seed=0, strict=False)
            assert iso.n_classes == 26 and iso.X_target.shape == (312, 617)
            try:
                dt.load("isolet", raw, seed=0, strict=True)
                raise AssertionError("strict mode should reject the fake row counts")
            except ValueError:
                pass

            t = time.time()
            assert build_tabular_cache.main(["--raw-dir", str(raw), "--cache-dir", str(caches),
                                             "--fast", "--no-strict"]) == 0
            print(f"    cache build {time.time() - t:.0f}s")
        files = sorted(p.name for p in caches.glob("*.npz"))
        assert len(files) == 12, files                       # 9 model caches + 3 feature files
        c = cp.load_cache(caches / "har__mlp.npz")
        assert c["probs_target"].shape[1] == 6 and c["meta"]["metrics"]["holdout"]["acc"] > 0.5
        assert build_tabular_cache.main(["--raw-dir", str(raw), "--cache-dir", str(caches),
                                         "--fast", "--no-strict"]) == 0    # second run: skips

        assert e1_sanity.main(["--cache-dir", str(caches), "--out-dir", str(out), "--null-sims", "4000"]) == 0
        df = pd.read_csv(out / "e1_summary.csv")
        assert len(df) == 3 * 3 * 3 * 3
        assert (df["status"] != "FAIL").all(), df[df["status"] == "FAIL"]
        assert (df.loc[df.score != "lac", "mean_ties_at_q"] == 0).all()
        for f in ("e1_trials.csv", "e1_coverage.png", "e1_report.md", "splits_har.npy"):
            assert (out / f).exists(), f
        # paired design: identical splits for every model of a dataset
        tr = pd.read_csv(out / "e1_trials.csv")
        a = tr[(tr.dataset == "isolet") & (tr.score == "aps") & (tr.alpha == 0.1)]
        assert a.groupby("model").size().nunique() == 1


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
