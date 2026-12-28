"""Tests for build_tabular_seeds.py (run R1b) on FAKE data in the exact UCI file formats, with R1's reference caches
made by R1's own code (build_tabular_cache.py). No internet needed. Run: `python test_tabular_seeds.py`."""
import io
import json
import re
import shutil
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import build_tabular_cache as btc
import build_tabular_seeds as bts
import cpshift as cp
import data_tabular as dt


# ------------------------------------------------------------------ fake raw files (as in test_pipeline_synthetic.py)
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



def sha(p) -> str:
    return bts.sha256_file(p)


def make_world(d: Path):
    rng = np.random.default_rng(0)
    raw = d / "raw"
    raw.mkdir()
    fake_isolet(raw / "isolet.zip", rng)
    fake_har(raw / "har.zip", rng)
    fake_shoppers(raw / "shoppers.zip", rng)
    r1 = d / "r1"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert btc.main(["--raw-dir", str(raw), "--cache-dir", str(r1), "--fast", "--no-strict"]) == 0
    return raw, r1


def args_for(d: Path, raw: Path, r1: Path, out: str, pins=None, vers=None):
    pins = pins or {p.name: [sha(p), p.stat().st_size] for p in sorted(r1.glob("*.npz"))}
    (d / f"{out}_pins.json").write_text(json.dumps(pins))
    v = {k: bts.versions().get(k) for k in bts.R1_VERSIONS}
    v.update(vers or {})
    (d / f"{out}_vers.json").write_text(json.dumps(v))
    return ["--raw-dir", str(raw), "--r1-dir", str(r1), "--cache-dir", str(d / out / "caches"),
            "--report-dir", str(d / out / "report"), "--fast", "--no-strict", "--threads", "2",
            "--reference-json", str(d / f"{out}_pins.json"), "--versions-json", str(d / f"{out}_vers.json")]


def run(args):
    saved = dict(bts.R1_VERSIONS)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bts.main(args)
    finally:
        bts.R1_VERSIONS.clear()
        bts.R1_VERSIONS.update(saved)


# ------------------------------------------------------------------------- tests
def test_constants():
    assert bts.SEEDS == (0, 1, 2) and bts.SPLIT_SEED == 0 and bts.BASE_MODELS[-1] == "catboost"
    assert len(bts.R1_FILES) == 12 and all(len(h) == 64 and n > 1e5 for h, n in bts.R1_FILES.values())
    assert set(bts.R1_FILES) == {f"{d}__{m}.npz" for d in dt.DATASETS for m in btc.MODELS} | \
        {f"features_{d}.npz" for d in dt.DATASETS}
    assert bts.cache_name("xgb", 0) == "xgb" and bts.cache_name("catboost", 2) == "catboost_s2"
    assert bts.CATBOOST["learning_rate"] == btc.HPARAMS["xgb"]["learning_rate"]       # same budget as the trees
    assert bts.CATBOOST["depth"] == btc.HPARAMS["xgb"]["max_depth"] and bts.CATBOOST["od_wait"] == 50


def test_end_to_end_same_data_as_r1():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw, r1 = make_world(d)
        assert run(args_for(d, raw, r1, "r1b")) == 0
        rep = d / "r1b" / "report"
        ck = pd.read_csv(rep / "checks.csv")
        assert (ck.result == "ok").all(), ck[ck.result != "ok"]
        refs = pd.read_csv(rep / "r1_reference.csv")                 # all 9 caches and all 3 feature files
        assert len(refs) == 12 and refs.ok.all() and refs.file.str.startswith("features_").sum() == 3
        files = sorted(p.name for p in (d / "r1b" / "caches").glob("*.npz"))
        want = sorted(f"{ds}__{bts.cache_name(m, s)}.npz" for ds in dt.DATASETS for m in bts.BASE_MODELS
                      for s in bts.SEEDS if not (s == 0 and m != "catboost"))
        assert files == want and len(files) == 27, files
        ctrl = pd.read_csv(rep / "control.csv")
        assert len(ctrl) == 9 and ctrl.identical.all()                # same code and data: R1 reproduced exactly
        rep_cb = pd.read_csv(rep / "catboost_repeat.csv")
        assert len(rep_cb) == 3 and rep_cb.identical.all()
        for f in files:                                              # R1's cache layout; same labels as R1
            c = cp.load_cache(d / "r1b" / "caches" / f)
            ds = f.split("__")[0]
            r = cp.load_cache(r1 / f"{ds}__xgb.npz")
            for k in ("y_val", "y_holdout", "y_target"):
                assert np.array_equal(c[k], r[k]), (f, k)
            assert c["probs_target"].shape == r["probs_target"].shape and c["meta"]["run"] == "R1b"
            assert c["meta"]["split_seed"] == 0 and c["meta"]["seed"] in (0, 1, 2)
        acc = pd.read_csv(rep / "accuracy.csv")
        assert len(acc) == 36 and set(acc.source) == {"R1", "R1b"} and (acc.source == "R1").sum() == 9
        man = pd.read_csv(rep / "manifest.csv")
        assert len(man) == 27 and all(sha(d / "r1b" / p) == h for p, h in zip(man.path, man.sha256))
        assert (rep / "seeds.png").stat().st_size > 5000
        assert "===== TABULAR SEEDS RESULTS =====" in (rep / "summary.txt").read_text()
        assert run(args_for(d, raw, r1, "r1b")) == 0                  # second session: skips, keeps checks
        assert len(pd.read_csv(rep / "checks.csv")) == len(ck)


def test_failures_are_reported():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw, r1 = make_world(d)
        # 1. a reference file differs from its pin: nothing is trained
        pins = {p.name: [sha(p), p.stat().st_size] for p in sorted(r1.glob("*.npz"))}
        pins["har__xgb.npz"][0] = "0" * 64
        assert run(args_for(d, raw, r1, "c1", pins=pins)) == 1
        assert not (d / "c1" / "caches").exists()
        pins = {p.name: [sha(p), p.stat().st_size] for p in sorted(r1.glob("*.npz"))}
        pins["features_isolet.npz"][0] = "0" * 64                     # a feature file is checked too
        assert run(args_for(d, raw, r1, "c1f", pins=pins)) == 1
        assert not (d / "c1f" / "caches").exists()
        refs = pd.read_csv(d / "c1f" / "report" / "r1_reference.csv").set_index("file")
        assert not refs.loc["features_isolet.npz", "ok"] and refs.ok.sum() == 11
        # 2. R1's holdout labels differ; 3. R1's predictions differ (control); 4. other library versions
        bad = d / "r1_bad"
        shutil.copytree(r1, bad)
        f = dict(np.load(bad / "features_har.npz"))
        f["y_holdout"] = f["y_holdout"].copy()
        f["y_holdout"][0] = (f["y_holdout"][0] + 1) % 6
        np.savez(bad / "features_har.npz", **f)
        z = dict(np.load(bad / "shoppers__lgbm.npz"))
        z["probs_target"] = z["probs_target"][:, ::-1].copy()
        np.savez(bad / "shoppers__lgbm.npz", **z)
        assert run(args_for(d, raw, bad, "c2", vers={"xgboost": "0.0"})) == 1
        ck = pd.read_csv(d / "c2" / "report" / "checks.csv").set_index("check")
        assert ck.loc["har: same archive, splits and data as R1", "result"] == "CHECK"
        assert "y_holdout DIFFERS" in ck.loc["har: same archive, splits and data as R1", "detail"]
        assert not list((d / "c2" / "caches").glob("har__*.npz"))
        assert ck.loc["shoppers/lgbm: seed 0 trained again agrees with R1", "result"] == "CHECK"
        assert ck.loc["shoppers/xgb: seed 0 trained again agrees with R1", "result"] == "ok"
        assert ck.loc["library versions equal R1's (numpy, scikit-learn, XGBoost, LightGBM)", "result"] == "CHECK"
        assert ck.loc["every new cache written (probabilities valid)", "result"] == "CHECK"   # har missing
        assert len(list((d / "c2" / "caches").glob("isolet__*.npz"))) == 9


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)", flush=True)
    print(f"all {len(tests)} tests passed")
