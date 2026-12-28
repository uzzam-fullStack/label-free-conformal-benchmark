"""End-to-end tests of C1 (c1_analyses.py, c_data.py) on fake prediction files in the real formats of runs
R1, R1b, R2, G5, G6, G6b and G8, with known answers. Run: `python test_c1.py`."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c1_analyses as C1
import c_data as D
import cpshift as cp
import e4_label_free as E4

RNG = np.random.default_rng(11)


def fake_logits(y, K, strength, rng):
    """Logits whose softmax is roughly calibrated, with accuracy rising with `strength`."""
    L = rng.normal(0, 1, size=(len(y), K))
    L[np.arange(len(y)), y] += strength
    return L


def write_npz(path, meta=None, **arrays):
    cp.save_cache(path, meta or {"fake": True}, **arrays)


def build_fake_inputs(root: Path, small=True):
    rng = np.random.default_rng(5)
    n_h = {"isolet": 260, "har": 300, "shoppers": 320}
    K_tab = {"isolet": 26, "har": 6, "shoppers": 2}
    r1 = root / "predictions-r1-r2" / "r1" / "caches"
    r1b = root / "r1b-out" / "caches"
    r2 = root / "predictions-r1-r2" / "r2" / "caches"
    g5 = root / "g5-out" / "raw_logits"
    g6 = root / "g6-out" / "raw_logits"
    g6b = root / "g6b-out" / "raw_logits"
    g8 = root / "g8-out" / "raw_logits"
    for d in D.TABULAR:
        K, N, M = K_tab[d], n_h[d], n_h[d] + 40
        yh, yt = rng.integers(0, K, N), rng.integers(0, K, M)
        Xh, Xt = rng.normal(size=(N, 7)) + yh[:, None] * 0.1, rng.normal(0.3, 1, size=(M, 7)) + yt[:, None] * 0.1
        write_npz(r1 / f"features_{d}.npz", X_holdout=Xh, y_holdout=yh, X_target=Xt, y_target=yt)
        for j, m in enumerate(D.TABULAR_MODELS):
            Ph = cp.softmax(fake_logits(yh, K, 2.5 + 0.2 * j, rng))
            Pt = cp.softmax(fake_logits(yt, K, 1.6 + 0.2 * j, rng))
            where = r1b if m == "catboost" else r1
            write_npz(where / f"{d}__{m}.npz", probs_holdout=Ph.astype(np.float32), y_holdout=yh,
                      probs_target=Pt.astype(np.float32), y_target=yt)
            for sd in (1, 2):                                   # R1b training seeds 1 and 2
                Ph = cp.softmax(fake_logits(yh, K, 2.5 + 0.2 * j, rng))
                Pt = cp.softmax(fake_logits(yt, K, 1.6 + 0.2 * j, rng))
                write_npz(r1b / f"{d}__{m}_s{sd}.npz", probs_holdout=Ph.astype(np.float32), y_holdout=yh,
                          probs_target=Pt.astype(np.float32), y_target=yt)
    K_img, N_img = 40, 900
    yv = np.repeat(np.arange(K_img), N_img // K_img)
    for j, m in enumerate(D.IMAGE_MODELS):
        write_npz(r2 / f"imagenet__{m}.npz", logits_holdout=fake_logits(yv, K_img, 2.0 + 0.3 * j, rng).astype(np.float16),
                  y_holdout=yv, logits_target_v2=fake_logits(yv[:100], K_img, 1.0, rng).astype(np.float16),
                  y_target_v2=yv[:100])
    specs = {"iwildcam": (("id_val", 150), ("id_test", 170), 12), "rxrx1": (("id_test", 400),), "amazon": (("id_val", 300), ("id_test", 300), 5)}
    for ds, (*splits, K) in {"iwildcam": ((("id_val", 150), ("id_test", 170)), 12), "rxrx1": ((("id_test", 400),), 30),
                             "amazon": ((("id_val", 300), ("id_test", 300)), 5)}.items():
        for split, n in splits[0]:
            y = rng.integers(0, K, n)
            for j, m in enumerate(D.WILDS_MODELS):
                where = g6 if ds == "amazon" else g5
                write_npz(where / f"{ds}_{split}__{m}.npz", logits=fake_logits(y, K, 1.8 + 0.2 * j, rng).astype(np.float16),
                          labels=y.astype(np.int16), ids=np.arange(n).astype(str), subset=np.arange(K, dtype=np.int16))
    y = rng.integers(0, 2, 500)
    for j, m in enumerate(D.WILDS_MODELS):
        write_npz(g6b / f"civilcomments_val__{m}.npz", logits=fake_logits(y, 2, 1.5 + 0.2 * j, rng).astype(np.float16),
                  labels=y.astype(np.int16), ids=np.arange(500), subset=np.arange(2, dtype=np.int16))
    cats = list(D.MMLU_CATEGORIES)
    n = 1000
    cat = np.array([cats[i % 4] for i in range(n)])
    split = np.where(np.arange(n) % 10 == 0, "validation", "test")
    y = rng.integers(0, 4, n).astype(np.int8)
    for j, m in enumerate(D.LLM_MODELS):
        g8.mkdir(parents=True, exist_ok=True)
        np.savez(g8 / f"mmlu__{m}.npz", meta=np.array("{}"), logits=fake_logits(y, 4, 1.2 + 0.3 * j, rng).astype(np.float32),
                 labels=y, ids=np.arange(n).astype(str), subject=cat, category=cat, subcategory=cat, split=split)
    reg = {}
    for p in root.rglob("*.npz"):
        reg[p.name] = ("fake", D.sha256_file(p), p.stat().st_size)
    return reg


def small_args(**kw):
    a = argparse.Namespace(n_trials=5, seed=0, raps_lambda=0.01, raps_kreg=1, alphas=[0.1, 0.2], n_perm=2000,
                           experiments=["E5", "E6", "E9"], workers=1)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_manifests_and_locate():
    reg = D.verify_manifests()
    assert len(reg) > 400 and reg["imagenet__resnet50.npz"][0] == "R1, R2"
    assert reg["har__catboost.npz"][0] == "R1b" and reg["mmlu__qwen3_4b_base.npz"][0] == "G8"
    missing = set(D.needed_files()) - set(reg)
    assert not missing, missing                       # every file C1 needs is in a registered manifest
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        reg_fake = build_fake_inputs(root)
        found = D.locate(D.needed_files(), [root], registry=reg_fake, log=lambda *a: None)
        assert len(found) == len(D.needed_files())
        p = found["har__xgb.npz"]                       # a changed file stops the run
        b = bytearray(p.read_bytes()); b[-10] ^= 1; p.write_bytes(bytes(b))
        try:
            D.locate(D.needed_files(), [root], registry=reg_fake, log=lambda *a: None)
            raise AssertionError("tampered file accepted")
        except FileNotFoundError as e:
            assert "har__xgb.npz" in str(e)


def test_noshift_parts_and_hard_classes():
    N = 1001
    perms = cp.make_splits(N, 3, 123)
    for r in range(3):
        cal, fit, tgt = C1.noshift_parts("x", N, r, perms, 0)
        assert np.array_equal(cal, perms[r, :N // 2])                     # calibration half = E1 split r
        allidx = np.concatenate([cal, fit, tgt])
        assert len(np.unique(allidx)) == N and abs(len(fit) - len(tgt)) <= 1
        ad, ev = C1.halves(tgt, 0, "x", "noshift", "c-target-halves", r)
        assert len(np.intersect1d(ad, ev)) == 0 and len(ad) + len(ev) == len(tgt)
        cal2, _, _ = C1.noshift_parts("x", N, r, None, 0)                 # no E1 splits: own seeds
        assert len(cal2) == N // 2
    # hard classes = brute-force ranking of per-class coverage on the fitting half
    rng = np.random.default_rng(3)
    K = 7
    y = rng.integers(0, K, 600)
    P = cp.softmax(fake_logits(y, K, 1.0, rng))
    args = small_args()
    src = C1.prepare(P, y, rng.uniform(size=600), args)
    cal, fit = np.arange(300), np.arange(300, 600)
    hard = C1.hard_classes(src, cal, fit, K)
    q = cp.conformal_quantile(src["s"]["lac"][cal], 0.1)
    cov = [np.mean(src["s"]["lac"][fit][y[fit] == k] <= q) for k in range(K)]
    ref = sorted(range(K), key=lambda k: (cov[k], k))[:4]
    assert set(np.flatnonzero(hard)) == set(ref)


def test_end_to_end_and_e4_identity():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "input"
        reg = build_fake_inputs(root)
        out = Path(td) / "out"
        rc = C1.main(["--input-root", str(root), "--out-dir", str(out), "--n-trials", "5", "--alphas", "0.1", "0.2",
                      "--n-perm", "2000", "--workers", "2"], registry=reg)
        assert rc == 0, rc
        for f in ("c1_summary.csv", "c1_settings.csv", "c1_hypotheses.csv", "c1_secondary.csv", "c1_checks.csv",
                  "c1_results_summary.txt", "c1_trials_E5.csv.gz", "c1_trials_E6.csv.gz", "c1_trials_E9.csv.gz",
                  "c1_e9_temperature.png", "c1_e6_label_shift.png"):
            assert (out / f).exists(), f
        st = pd.read_csv(out / "c1_settings.csv")
        assert (st.exp == "E5").sum() == 48 and (st.exp == "E6").sum() == 64 and (st.exp == "E9").sum() == 160
        assert (st["exp"] == "E5-seeds").sum() == 24 and (st["exp"] == "E6-seeds").sum() == 72 + 8
        assert (st["exp"] == "E9-seeds").sum() == 80
        sec = pd.read_csv(out / "c1_secondary.csv")
        assert sec.analysis.str.contains("seeds 1-2").any()
        ch = pd.read_csv(out / "c1_checks.csv")
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            assert ch[k].sum() == 0, k
        assert ch["trial_alpha_pairs"].sum() > 0
        hyp = pd.read_csv(out / "c1_hypotheses.csv")
        assert set(hyp.hypothesis) >= {"E5-H1", "E5-H2", "E5-H3", "E6-H1", "E6-H2", "E6-H3", "E9-H1"}
        assert (hyp.hypothesis == "E9-H1").sum() == 4 and hyp[hyp.hypothesis == "E9-H1"].p_holm.notna().all()
        # E9 at T = 1 equals E5 exactly for every method E9 runs (same splits and random draws)
        t5 = pd.read_csv(out / "c1_trials_E5.csv.gz")
        t9 = pd.read_csv(out / "c1_trials_E9.csv.gz")
        t9 = t9[t9.variant == "T=1"].drop(columns=["exp", "variant"])
        k = ["dataset", "model", "trial", "alpha", "method", "score"]
        mrg = t9.merge(t5.drop(columns=["exp", "variant"]), on=k, suffixes=("_9", "_5"))
        assert len(mrg) == len(t9) and len(t9) > 0
        for c in ("coverage", "size", "thr"):
            a, b = mrg[f"{c}_9"].values, mrg[f"{c}_5"].values
            assert np.all((a == b) | (np.isnan(a) & np.isnan(b))), c
        # natural Online Shoppers = E4's own code on the same cache, for every E4 method
        t6 = pd.read_csv(out / "c1_trials_E6.csv.gz")
        nat = t6[t6.variant == "natural"]
        paths = {p.name: p for p in root.rglob("*.npz")}
        for m in ("xgb", "lgbm"):
            c = cp.load_cache(paths[f"shoppers__{m}.npz"])
            f = cp.load_cache(paths["features_shoppers.npz"], check=False)
            feats = (np.asarray(f["X_holdout"], np.float64), np.asarray(f["X_target"], np.float64))
            e4args = argparse.Namespace(n_trials=5, seed=0, raps_lambda=0.01, raps_kreg=1, alphas=[0.1, 0.2])
            ref, _ = E4.run_setting(c, "shoppers", m, feats, e4args, log=lambda *a, **k: None)
            ref = ref[ref.method != "wcp_pred"]
            mine = nat[nat.model == m]
            j = ref.merge(mine, on=["model", "trial", "alpha", "method", "score"], suffixes=("_e4", "_c1"))
            assert len(j) == len(ref), (len(j), len(ref))
            # the trial files keep 10 significant digits; run_job itself matches E4 to the last bit
            assert np.allclose(j.coverage_e4, j.coverage_c1, rtol=1e-9, atol=1e-12)
            assert np.allclose(j.size_e4, j.size_c1, rtol=1e-9, atol=1e-12)
        text = (out / "c1_results_summary.txt").read_text()
        assert "===== END C1 RESULTS =====" in text


def test_natural_shoppers_equals_e4_bit_for_bit():
    """run_job on Online Shoppers reproduces E4's own run_setting exactly (no rounding) for E4's methods."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_inputs(root)
        paths = {p.name: p for p in root.rglob("*.npz")}
        args = small_args(n_trials=4, alphas=[0.1, 0.05, 0.2])
        for m in ("mlp", "catboost"):
            job = {"key": "shoppers", "model": m, "spec": None, "paths": paths, "exp": "E6", "variant": "natural",
                   "label": m}
            mine = C1.run_job(job, args)["trials"]
            c = cp.load_cache(paths[f"shoppers__{m}.npz"])
            f = cp.load_cache(paths["features_shoppers.npz"], check=False)
            feats = (np.asarray(f["X_holdout"], np.float64), np.asarray(f["X_target"], np.float64))
            e4args = argparse.Namespace(n_trials=4, seed=0, raps_lambda=0.01, raps_kreg=1, alphas=[0.1, 0.05, 0.2])
            ref, _ = E4.run_setting(c, "shoppers", m, feats, e4args, log=lambda *a, **k: None)
            ref = ref[ref.method != "wcp_pred"]
            j = ref.merge(mine, on=["model", "trial", "alpha", "method", "score"], suffixes=("_e4", "_c1"))
            assert len(j) == len(ref)
            for c_ in ("coverage", "size", "inf_share", "extra"):
                a, b = j[f"{c_}_e4"].values, j[f"{c_}_c1"].values
                assert np.all((a == b) | (np.isnan(a) & np.isnan(b))), (m, c_)


def test_no_shift_coverage_is_exact():
    """Without shift split CP and the oracle average 1 - alpha (exact beta-binomial mean), on a big fake pool."""
    rng = np.random.default_rng(9)
    K, N = 10, 8000
    y = rng.integers(0, K, N)
    P = cp.softmax(fake_logits(y, K, 1.5, rng))
    args = small_args(n_trials=60, alphas=[0.1])
    src = C1.prepare(P, y, rng.uniform(size=N), args)
    job = {"exp": "E5", "key": "fake", "model": "m", "variant": "noshift", "label": "fake"}

    def parts(r):
        cal, fit, tp = C1.noshift_parts("fake", N, r, None, 0)
        ad, ev = C1.halves(tp, 0, "fake", "noshift", "c-target-halves", r)
        return cal, fit, ad, ev
    df, checks, sizes = C1.run_trials(job, src, src, C1.E4.pred_features(P), C1.E4.pred_features(P), parts, K,
                                      args, C1.METHODS_FULL, ("fake", "noshift", "c1-pc"))
    th = cp.coverage_theory(4000, 1000, 0.1)
    for m in ("split", "oracle"):
        c = df[(df.method == m) & (df.score == "lac")].coverage
        assert abs(c.mean() - th["mean"]) < 4 * c.std() / np.sqrt(len(c)) + 1e-3, (m, c.mean())
    mond = df[(df.method == "mondrian") & (df.score == "lac")].coverage.mean()
    assert mond > 0.88, mond
    assert checks["sfcp_outside_oracle"] == 0 and checks["pc_hard_above_accuracy"] == 0


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} C1 tests passed in {time.time() - t0:.1f}s")
