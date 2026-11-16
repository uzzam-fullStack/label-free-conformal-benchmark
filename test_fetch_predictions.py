"""Tests for fetch_predictions.py with fake notebook versions. Run: `python test_fetch_predictions.py`."""
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

import build_image_cache as bic
import cpshift as cp
import fetch_predictions as fp


def _fake_r1(d: Path, rng):
    exp = {}
    for ds, m in fp.R1_ACC:
        k = 3
        def probs(n):
            p = rng.dirichlet(np.ones(k), size=n)
            return p, rng.integers(0, k, size=n)
        ph, yh = probs(300)
        pt, yt = probs(200)
        cp.save_cache(d / "caches" / f"{ds}__{m}.npz", {"dataset": ds, "model": m},
                      probs_holdout=ph, y_holdout=yh, probs_target=pt, y_target=yt)
        exp[(ds, m)] = (float(np.mean(ph.argmax(1) == yh)), float(np.mean(pt.argmax(1) == yt)))
    for ds in fp.TABULAR_SETS:
        cp.save_cache(d / "caches" / f"features_{ds}.npz", {"dataset": ds}, X_holdout=rng.normal(size=(5, 2)))
    (d / "results" / "e1").mkdir(parents=True)
    (d / "results" / "e1" / "e1_summary.csv").write_text("dataset,model\nhar,xgb\n")
    return exp


def _fake_raw(raw: Path, rng, model):
    """Raw logits in the R2 format (1000 classes; ImageNet-R/-A on a 200-class subset)."""
    wnids = np.array([f"n{10000000 + 7 * i:08d}" for i in range(1000)])
    sub_r, sub_a = (np.sort(rng.choice(1000, 200, replace=False)) for _ in range(2))
    for name, n, subset in (("imagenet_val", 3000, np.arange(1000)), ("imagenet_v2", 800, np.arange(1000)),
                            ("imagenet_sketch", 900, np.arange(1000)), ("imagenet_r", 700, sub_r),
                            ("imagenet_a", 500, sub_a)):
        y = rng.choice(subset, n)
        L = rng.normal(scale=1.5, size=(n, 1000)).astype(np.float32)
        L[np.arange(n), y] += 3.0
        cp.save_cache(raw / f"{name}__{model}.npz", {"dataset": name, "model": model}, logits=L.astype(np.float16),
                      labels=y.astype(np.int16), ids=np.array([f"{name}_{i}" for i in range(n)]),
                      subset=subset.astype(np.int16), wnids=wnids)


def _fake_r2(d: Path, rng):
    (d / "raw_logits").mkdir(parents=True)
    for m in fp.IMAGE_MODELS:
        _fake_raw(d / "raw_logits", rng, m)
    exp = {}
    for ds, m in fp.R2_TOP1:
        z = np.load(d / "raw_logits" / f"{ds}__{m}.npz")
        exp[(ds, m)] = fp.top1(z["logits"], z["labels"], z["subset"])
        assert exp[(ds, m)] == bic.top1(z["logits"], z["labels"], z["subset"])   # same formula as run R2
    (d / "results" / "e1_images").mkdir(parents=True)
    (d / "results" / "e1_images" / "e1_summary.csv").write_text("dataset,model\nimagenet,resnet50\n")
    return exp


def _versions(root: Path):
    rng = np.random.default_rng(0)
    v = {n: root / f"v{n}" for n in range(2, 6)}
    for p in v.values():
        p.mkdir(parents=True)
    r1 = _fake_r1(v[2], rng)                                          # v2 = R1
    (v[3] / "results" / "e3").mkdir(parents=True)                     # v3 = E3 (no predictions)
    r2 = _fake_r2(v[4], rng)                                          # v4 = R2 (raw logits, caches/ absent)
    (v[5] / "results" / "e2").mkdir(parents=True)                     # v5 = E2

    def attach(n):
        if n not in v:
            raise FileNotFoundError(f"version {n} has no output")
        return v[n]
    return attach, r1, r2


def _expected_file(d: Path, r1, r2) -> str:
    import json
    (d / "expected.json").write_text(json.dumps({"r1": [[a, m, h, t] for (a, m), (h, t) in r1.items()],
                                                 "r2": [[a, m, x] for (a, m), x in r2.items()]}))
    return str(d / "expected.json")


def test_fetch_finds_runs_by_content_and_copies():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        attach, r1, r2 = _versions(d / "versions")
        old = fp.R1_ACC, fp.R2_TOP1
        try:
            assert fp.main(["--source", "someone/nb", "--out-dir", str(d / "out"), "--report-dir", str(d / "rep"),
                            "--expected-json", _expected_file(d, r1, r2)], src=fp.FolderSource(attach)) == 0
        finally:
            fp.R1_ACC, fp.R2_TOP1 = old
        text = (d / "rep" / "predictions_summary.txt").read_text()
        assert "R1 = version 2" in text and "R2 = version 4" in text, text
        scanned = pd.read_csv(d / "rep" / "versions_scanned.csv")
        assert scanned.version.tolist() == [1, 2, 3, 4]              # stops once both runs are found
        out = d / "out"
        assert len(list((out / "r1" / "caches").glob("*.npz"))) == 12
        assert len(list((out / "r2" / "raw_logits").glob("*.npz"))) == 20
        caches = sorted(p.name for p in (out / "r2" / "caches").glob("*.npz"))
        assert len(caches) == 12 and "imagenet-a__clip_vit_b16.npz" in caches      # rebuilt from raw logits
        assert (out / "r2" / "results" / "e1_images" / "e1_summary.csv").exists()
        man = pd.read_csv(d / "rep" / "manifest.csv")
        assert len(man) == 12 + 1 + 20 + 12 + 1
        for r in man.sample(8, random_state=0).itertuples():
            assert fp.sha256(out / r.path) == r.sha256


def test_wrong_accuracy_is_not_accepted():
    with tempfile.TemporaryDirectory() as d:
        attach, r1, r2 = _versions(Path(d))
        r1_bad = dict(r1)
        k = next(iter(r1_bad))
        r1_bad[k] = (r1_bad[k][0] + 1 / 300, r1_bad[k][1])           # one holdout prediction off
        found, rows = fp.scan(fp.FolderSource(attach), max_version=8, expected={"r1": r1_bad, "r2": r2},
                              log=lambda *_: None)
        assert found["r1"] is None and found["r2"] == 4 and len(rows) == 8
        assert rows[1]["r1"].startswith("different")


def test_http_source_downloads_single_files_with_time_limit():
    calls = []
    fake = types.ModuleType("kagglehub")

    def download(handle, path=None):
        calls.append((handle, path))
        if "versions/9" in handle:
            time.sleep(5)
        return f"/cache/{handle}/{path}"
    fake.notebook_output_download = download
    sys.modules["kagglehub"] = fake
    try:
        src = fp.HttpSource("someone/nb", timeout_s=1)
        assert src.get(3, "caches/har__xgb.npz") == Path("/cache/someone/nb/versions/3/caches/har__xgb.npz")
        assert calls[-1] == ("someone/nb/versions/3", "caches/har__xgb.npz")
        import os
        assert os.environ.get("DISABLE_KAGGLE_CACHE") == "1"
        t = time.time()
        try:
            src.get(9, "x")
            raise AssertionError("no timeout")
        except TimeoutError:
            pass
        assert time.time() - t < 3
    finally:
        del sys.modules["kagglehub"]


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
