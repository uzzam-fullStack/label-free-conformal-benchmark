"""Tests of C2 (c2_analyses.py, c_data.py's C2 loaders) on fake prediction files in the real formats, with
known answers: bit-exact identity with E4's and C1's code, brute-force FUC, damage rule and loaders.
Run: `python test_c2.py`."""
import argparse
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import c1_analyses as C1
import c2_analyses as C2
import c_data as D
import cpshift as cp
import e4_label_free as E4
import test_c1 as T1


def build_fake_c2(root: Path) -> dict:
    """C1's fake inputs plus the C2 files: ImageNet v2/sketch targets, ImageNet-R/-A caches, WILDS OOD splits,
    CivilComments test split and metadata."""
    T1.build_fake_inputs(root)
    rng = np.random.default_rng(21)
    r2 = root / "predictions-r1-r2" / "r2" / "caches"
    K = 40
    yv = np.repeat(np.arange(K), 900 // K)
    for j, m in enumerate(D.IMAGE_MODELS):
        ys, y2 = rng.integers(0, K, 500), rng.integers(0, K, 200)
        T1.write_npz(r2 / f"imagenet__{m}.npz", logits_holdout=T1.fake_logits(yv, K, 2.0 + 0.3 * j, rng).astype(np.float16),
                     y_holdout=yv, logits_target_v2=T1.fake_logits(y2, K, 1.4, rng).astype(np.float16), y_target_v2=y2,
                     logits_target_sketch=T1.fake_logits(ys, K, 0.8, rng).astype(np.float16), y_target_sketch=ys)
        for ds, n_t, st in (("imagenet-r", 400, 0.9), ("imagenet-a", 150, 0.3)):
            yh, yt = rng.integers(0, 20, 300), rng.integers(0, 20, n_t)
            T1.write_npz(r2 / f"{ds}__{m}.npz", logits_holdout=T1.fake_logits(yh, 20, 2.0, rng).astype(np.float16),
                         y_holdout=yh, logits_target=T1.fake_logits(yt, 20, st, rng).astype(np.float16), y_target=yt)
    g5, g6, g6b = root / "g5-out" / "raw_logits", root / "g6-out" / "raw_logits", root / "g6b-out" / "raw_logits"
    for ds, splits, K_ in (("iwildcam", (("val", 160), ("test", 200)), 12), ("rxrx1", (("val", 150), ("test", 260)), 30),
                           ("amazon", (("val", 300), ("test", 320)), 5)):
        for split, n in splits:
            y = rng.integers(0, K_, n)
            for j, m in enumerate(D.WILDS_MODELS):
                where = g6 if ds == "amazon" else g5
                T1.write_npz(where / f"{ds}_{split}__{m}.npz", logits=T1.fake_logits(y, K_, 0.9 + 0.2 * j, rng).astype(np.float16),
                             labels=y.astype(np.int16), ids=np.arange(n).astype(str), subset=np.arange(K_, dtype=np.int16))
    n_val, n_test = 500, 700
    y_test = rng.integers(0, 2, n_test)
    ids_test = rng.permutation(np.arange(n_val, n_val + n_test))           # ids not in row order
    for j, m in enumerate(D.WILDS_MODELS):
        T1.write_npz(g6b / f"civilcomments_test__{m}.npz", logits=T1.fake_logits(y_test, 2, 0.8 + 0.2 * j, rng).astype(np.float16),
                     labels=y_test.astype(np.int16), ids=ids_test, subset=np.arange(2, dtype=np.int16))
    with np.load(g6b / "civilcomments_val__erm.npz") as f:
        y_val = f["labels"].astype(np.int64)
    rows = np.arange(n_val + n_test)
    y_all = np.zeros(len(rows), dtype=np.int64)
    y_all[:n_val] = y_val
    y_all[ids_test] = y_test
    md = pd.DataFrame({"row": rows, "y": y_all, "wilds_split": ["val"] * n_val + ["test"] * n_test})
    for v in D.CIVIL_IDENTITY:
        md[v] = np.round(rng.random(len(rows)) * rng.choice([0.0, 1.0], len(rows), p=[0.7, 0.3]), 3)
    md.to_csv(g6b / "civilcomments_metadata.csv", index=False)
    reg = {}
    for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv")):
        reg[p.name] = ("fake", D.sha256_file(p), p.stat().st_size)
    return reg


def args_(**kw):
    a = argparse.Namespace(n_trials=4, seed=0, raps_lambda=0.01, raps_kreg=1, alphas=[0.1, 0.05, 0.2], n_perm=2000,
                           part="all", workers=1)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def job_for(spec, paths):
    return {"spec": spec, "paths": paths, "label": f"{spec['group']}/{spec['dataset']}/{spec['target']}/{spec['model']}"}


def test_bit_exact_with_e4():
    """Group A through C2 = E4's own run_setting, bit for bit, for every E4 method (tabular and image caches)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c2(root)
        paths = {p.name: p for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv"))}
        a = args_()
        for spec in [s for s in D.c2_specs() if s["group"] == "A" and
                     (s["dataset"], s["model"]) in {("har", "mlp"), ("isolet", "xgb"), ("imagenet", "resnet50"),
                                                    ("imagenet-r", "vit_b_16")}]:
            mine = C2.run_job(job_for(spec, paths), a)["trials"]
            c = cp.load_cache(paths[spec["files"][0]])
            feats = None
            if len(spec["files"]) > 1:
                f = cp.load_cache(paths[spec["files"][1]], check=False)
                feats = (np.asarray(f["X_holdout"], np.float64), np.asarray(f["X_target"], np.float64))
            ref, _ = E4.run_setting(c, spec["dataset"], spec["model"], feats, a, log=lambda *x, **k: None)
            ref = ref[(ref.target == spec["target"]) & (ref.method != "wcp_pred")]
            j = ref.merge(mine, on=["dataset", "target", "model", "trial", "alpha", "method", "score"], suffixes=("_e4", "_c2"))
            assert len(j) == len(ref) and len(ref) > 0, (spec["dataset"], len(j), len(ref))
            for col in ("coverage", "size", "inf_share", "worst_class", "extra"):
                x, y = j[f"{col}_e4"].values, j[f"{col}_c2"].values
                assert np.all((x == y) | (np.isnan(x) & np.isnan(y))), (spec["dataset"], spec["target"], col)


def test_identity_with_c1_new_methods():
    """Online Shoppers in C2 (group A design) = C1's natural Online Shoppers rows, for every method incl. SFCP,
    LS-CP and Mondrian (the same design, seeds and code)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c2(root)
        paths = {p.name: p for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv"))}
        a = args_()
        spec = next(s for s in D.c2_specs() if s["group"] == "A" and s["dataset"] == "shoppers" and s["model"] == "lgbm")
        mine = C2.run_job(job_for(spec, paths), a)["trials"]
        c1 = C1.run_job({"key": "shoppers", "model": "lgbm", "spec": None, "paths": paths, "exp": "E6",
                         "variant": "natural", "label": "x"}, a)["trials"]
        j = c1.merge(mine, on=["model", "trial", "alpha", "method", "score"], suffixes=("_c1", "_c2"))
        assert len(j) == len(c1) == len(mine), (len(j), len(c1), len(mine))
        for col in ("coverage", "size", "inf_share", "worst_class", "extra", "thr"):
            x, y = j[f"{col}_c1"].values, j[f"{col}_c2"].values
            assert np.all((x == y) | (np.isnan(x) & np.isnan(y))), col


def test_fuc_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(200):
        K = int(rng.integers(2, 30))
        n = int(rng.integers(5, 600))
        y = rng.integers(0, K, n)
        cov = rng.random(n) < rng.uniform(0.5, 1)
        a = float(rng.choice([0.05, 0.1, 0.2]))
        f, ne = C2.fuc(cov, y, K, a)
        under, elig = 0, 0
        for k in range(K):
            nk = int(np.sum(y == k))
            if nk >= 10:
                elig += 1
                q = stats.binom.ppf(0.05, nk, 1 - a)
                under += int(np.sum(cov[y == k]) < q)
        assert ne == elig and ((elig == 0 and np.isnan(f)) or abs(f - under / max(elig, 1)) < 1e-12)
        G = rng.random((n, 6)) < 0.3                                          # overlapping groups
        fg, ng = C2.fuc(cov, y, K, a, G)
        under, elig = 0, 0
        for g in range(6):
            m = G[:, g]
            if m.sum() >= 10:
                elig += 1
                under += int(np.sum(cov[m]) < stats.binom.ppf(0.05, m.sum(), 1 - a))
        assert ng == elig and ((elig == 0 and np.isnan(fg)) or abs(fg - under / max(elig, 1)) < 1e-12)
    # an exactly valid class-conditional predictor flags about 5% of classes or fewer
    y = np.repeat(np.arange(200), 50)
    vals = [C2.fuc(rng.random(len(y)) < 0.9, y, 200, 0.1)[0] for _ in range(50)]
    assert np.mean(vals) <= 0.05 + 0.01, np.mean(vals)


def test_damage_rule():
    st = pd.DataFrame({"group": ["A", "A", "D", "D", "D", "F"], "dataset": ["isolet", "har", "a", "b", "c", "m"],
                       "target": "t", "model": "x", "p_two": [0.5, 0.5, 0.001, 0.02, 0.0001, 0.04],
                       "cov_full": [0.9, 0.9, 0.80, 0.80, 0.95, 0.8], "theory_mean_full": 0.9})
    out = C2.classify(st)
    assert list(out.damaged) == [False, True, True, True, False, True]
    # A keeps E4's flags (ISOLET undamaged). D: Holm of (0.001, 0.02, 0.0001) = (0.002, 0.02, 0.0003), all < 0.05;
    # c is significant but over-covers -> not damaged. F alone: 0.04 < 0.05 and under-covers -> damaged.
    assert np.allclose(out.p_holm_group.values[2:5], [0.002, 0.02, 0.0003])


def test_loaders():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c2(root)
        paths = {p.name: p for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv"))}
        sp = {(s["dataset"], s["model"]): s for s in D.c2_specs()}
        d = D.load_shift(sp[("iwildcam", "erm")], paths)
        a = np.load(paths["iwildcam_val__erm.npz"])["labels"]
        b = np.load(paths["iwildcam_test__erm.npz"])["labels"]
        assert np.array_equal(d["y_t"], np.concatenate([a, b]))                 # OOD val then OOD test
        assert len(d["y_h"]) == 150 + 170                                        # ID val + ID test
        mm = D.load_shift(sp[("mmlu-without-stem", "qwen3_4b_base")], paths)
        with np.load(paths["mmlu__qwen3_4b_base.npz"]) as f:
            test = f["split"] == "test"
            assert len(mm["y_t"]) == int(np.sum(test & (f["category"] == "STEM")))
            assert len(mm["y_h"]) == int(np.sum(test & (f["category"] != "STEM")))
        cc = D.load_shift(sp[("civilcomments", "erm")], paths)
        md = pd.read_csv(paths["civilcomments_metadata.csv"]).set_index("row")
        ids = np.load(paths["civilcomments_test__erm.npz"])["ids"].astype(int)
        assert cc["G_t"].shape == (len(ids), 16)
        for gi, v in enumerate(D.CIVIL_IDENTITY):
            for yi, yv in enumerate((0, 1)):
                ref = (md.loc[ids, v].to_numpy() >= 0.5) & (cc["y_t"] == yv)
                assert np.array_equal(cc["G_t"][:, 2 * gi + yi], ref)


def test_end_to_end():
    """Part a, part b and --combine give exactly the result of a single run of all of C2."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "input"
        reg = build_fake_c2(root)
        common = ["--input-root", str(root), "--n-trials", "4", "--alphas", "0.1", "0.2", "--n-perm", "2000"]
        outs = {p: Path(td) / p for p in ("c2a", "c2b", "c2", "all")}
        assert C2.main(["--part", "a", "--out-dir", str(outs["c2a"]), "--workers", "2"] + common, registry=reg) == 0
        assert C2.main(["--part", "b", "--out-dir", str(outs["c2b"]), "--workers", "2"] + common, registry=reg) == 0
        assert C2.main(["--part", "all", "--out-dir", str(outs["all"]), "--workers", "1"] + common, registry=reg) == 0
        assert C2.main(["--combine", str(outs["c2a"]), str(outs["c2b"]), "--out-dir", str(outs["c2"])]) == 0
        assert C2.main(["--part", "b", "--check-inputs"] + common[:2], registry=reg) == 0
        for tag, groups in (("c2a", ("A", "A-seeds")), ("c2b", ("Aplus", "D", "E", "F"))):
            for f in ("summary.csv", "settings.csv", "hypotheses.csv", "secondary.csv", "checks.csv", "config.json",
                      "results_summary.txt", "failures.txt"):
                assert (outs[tag] / f"{tag}_{f}").exists(), (tag, f)
            for g in groups:
                assert (outs[tag] / f"{tag}_trials_{g}.csv.gz").exists(), (tag, g)
        assert (outs["c2a"] / "c2a_e4b_h1_group_a.png").exists() and (outs["c2b"] / "c2b_e4b_coverage.png").exists()
        assert (outs["c2"] / "c2_e4b_h1_group_a.png").exists() and (outs["c2"] / "c2_e4b_h4_qtc.png").exists()
        # the combined report is exactly the single run's
        for f in ("summary.csv", "settings.csv", "hypotheses.csv", "secondary.csv", "checks.csv"):
            rt = {"float_precision": "round_trip"}
            x, y = pd.read_csv(outs["c2"] / f"c2_{f}", **rt), pd.read_csv(outs["all"] / f"c2_{f}", **rt)
            if f == "checks.csv" or f == "settings.csv":
                x, y = x.drop(columns=["seconds"], errors="ignore"), y.drop(columns=["seconds"], errors="ignore")
            pd.testing.assert_frame_equal(x, y, check_exact=True, obj=f)
        a, b = (outs["c2"] / "c2_results_summary.txt").read_text(), (outs["all"] / "c2_results_summary.txt").read_text()
        assert a.splitlines()[3:] == b.splitlines()[3:]                 # all but the header (runtime) lines
        st = pd.read_csv(outs["c2"] / "c2_settings.csv")
        assert dict(st.group.value_counts()) == {"A": 25, "A-seeds": 24, "F": 16, "D": 8, "E": 8, "A+": 3}
        assert int(st[st.group == "A"].damaged.sum()) == 22
        hyp = pd.read_csv(outs["c2"] / "c2_hypotheses.csv")
        assert set(hyp.hypothesis) == {"E4b-H1", "E4b-H2", "E4b-H3", "E4b-H4", "E4b-H5"}
        assert set(pd.read_csv(outs["c2a"] / "c2a_hypotheses.csv").hypothesis) == {"E4b-H1"}
        assert set(pd.read_csv(outs["c2b"] / "c2b_hypotheses.csv").hypothesis) == {"E4b-H2", "E4b-H3", "E4b-H4", "E4b-H5"}
        sec = pd.read_csv(outs["c2a"] / "c2a_secondary.csv")                # seeds: same models for every seed
        assert sec.analysis.str.contains(r"seed 0 \(lgbm\+mlp\+xgb\)").any()
        assert pd.read_csv(outs["c2"] / "c2_secondary.csv").analysis.str.contains(r"catboost\+lgbm\+mlp\+xgb").any()
        ch = pd.read_csv(outs["c2"] / "c2_checks.csv")
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            assert ch[k].sum() == 0, k
        tr = pd.read_csv(outs["c2b"] / "c2b_trials_E.csv.gz")
        civ = tr[tr.dataset == "civilcomments"]
        assert civ.n_eligible_groups.max() > 0 and civ.fuc_groups.notna().any()
        assert tr[tr.dataset == "amazon"].fuc_groups.isna().all()
        assert "===== END C2a RESULTS =====" in (outs["c2a"] / "c2a_results_summary.txt").read_text()
        assert "===== END C2 RESULTS =====" in (outs["c2"] / "c2_results_summary.txt").read_text()


def test_registered_files():
    reg = D.verify_manifests()
    missing = set(D.c2_needed_files()) - set(reg)
    assert not missing, missing
    assert reg["civilcomments_metadata.csv"][0] == "G6b" and reg["imagenet-r__resnet50.npz"][0] == "R1, R2"


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} C2 tests passed in {time.time() - t0:.1f}s")
