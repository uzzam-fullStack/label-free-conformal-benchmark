"""Tests of C3 (c3_analyses.py) with known answers: E8 at m = all equals C2 bit for bit; the one-pass size count equals
C2's evaluation; nested subsamples; the exact law of the oracle against simulation; n*_L by brute force; E12's tilt
sampler against importance weighting; E12's checks on a short run; an end-to-end run on fake files.
Run: `python test_c3.py`."""
import argparse
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import c2_analyses as C2
import c3_analyses as C3
import c_data as D
import cpshift as cp
import test_c2 as T2


def args_(**kw):
    a = argparse.Namespace(n_trials=3, seed=0, raps_lambda=0.01, raps_kreg=1, alphas=[0.1, 0.05, 0.2], n_perm=2000,
                           part="all", workers=1, e12_reps=40, e12_chunk=20, seed_models=True, exps=("e8", "e12"))
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_scalar_eval_equals_c2():
    rng = np.random.default_rng(3)
    for _ in range(30):
        n, K = int(rng.integers(20, 300)), int(rng.integers(2, 40))
        S = np.round(rng.random((n, K)), int(rng.integers(1, 4)))          # ties on purpose
        y = rng.integers(0, K, n)
        s = S[np.arange(n), y]
        thr = list(rng.choice(S.reshape(-1), 12)) + list(rng.random(6)) + [math.inf, -math.inf, 0.0, 1.0]
        counts = np.bincount(y, minlength=K)
        fast = C3.scalar_eval(S, s, y, thr, K, counts)
        for t, (out, cov) in zip(thr, fast):
            ref, cov_ref = C2.evaluate(S, s, y, t, K, False)
            assert np.array_equal(cov, cov_ref)
            assert all((a == b) or (np.isnan(a) and np.isnan(b)) for a, b in zip(out, ref)), (out, ref)


def test_e8_all_equals_c2():
    """At m = all, every method, score, alpha and trial equals C2's run_job exactly (group A design)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        T2.build_fake_c2(root)
        paths = {p.name: p for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv"))}
        a = args_()
        compared = 0
        for key in [("har", "mlp"), ("shoppers", "lgbm"), ("imagenet", "resnet50"), ("imagenet-r", "vit_b_16")]:
            for spec in [s for s in C3.e8_specs() if s["group"] == "E8" and (s["dataset"], s["model"]) == key]:
                mine = C3.e8_job({"spec": spec, "paths": paths, "label": "x"}, a)["trials"]
                c2spec = next(s for s in D.c2_specs() if s["group"] == "A" and s["dataset"] == spec["dataset"]
                              and s["target"] == spec["target"] and s["model"] == spec["model"])
                ref = C2.run_job({"spec": c2spec, "paths": paths, "label": "x"}, a)["trials"]
                mine = mine[mine.level == "all"]
                j = ref.merge(mine, on=["trial", "alpha", "method", "score"], suffixes=("_c2", "_c3"))
                assert len(j) == len(ref) == len(mine) > 0, (key, len(j), len(ref), len(mine))
                for col in ("coverage", "size", "inf_share", "worst_class", "extra", "thr", "fuc", "n_eligible"):
                    x, y = j[f"{col}_c2"].values, j[f"{col}_c3"].values
                    assert np.all((x == y) | (np.isnan(x) & np.isnan(y))), (key, spec["target"], col)
                compared += 1
        assert compared == 5, compared                                   # HAR, Shoppers, ImageNet x2 targets, -R


def test_e8_levels_nested_and_oracle():
    """The oracle at level m is the conformal quantile of the first m points of one random order of the adaptation
    half (nested levels); split CP and Mondrian appear once (they do not use the adaptation half)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        T2.build_fake_c2(root)
        paths = {p.name: p for p in list(root.rglob("*.npz")) + list(root.rglob("*.csv"))}
        a = args_(alphas=[0.1])
        spec = next(s for s in C3.e8_specs() if s["group"] == "E8" and s["dataset"] == "imagenet"
                    and s["target"] == "sketch" and s["model"] == "resnet50")
        res = C3.e8_job({"spec": spec, "paths": paths, "label": "x"}, a)
        tr = res["trials"]
        n_adapt = res["meta"]["n_adapt"]
        assert set(tr.level) == {str(m) for m in C3.E8_LEVELS if m < n_adapt} | {"all"}
        assert set(tr[tr.method.isin(["split", "mondrian"])].level) == {"all"}
        d = D.load_shift(spec, paths)
        P_t, y_t = d["P_t"], d["y_t"]
        u_t = np.random.default_rng(cp.stable_seed(0, "imagenet", "u", "sketch")).uniform(size=len(y_t))
        s_lac = cp.true_label_scores(cp.score_matrix(P_t, "lac"), y_t)
        import e4_label_free as E4
        for r in range(a.n_trials):
            ad, ev = E4.target_halves(0, "imagenet", "sketch", r, len(y_t))
            order = np.random.default_rng(cp.stable_seed(0, "imagenet", "sketch", "e8-sub", r)).permutation(len(ad))
            for m in [x for x in C3.E8_LEVELS if x < n_adapt]:
                q = cp.conformal_quantile(s_lac[ad[order[:m]]], 0.1)
                row = tr[(tr.trial == r) & (tr.level == str(m)) & (tr.method == "oracle") & (tr.score == "lac")]
                assert len(row) == 1 and row.thr.iloc[0] == q and row.m.iloc[0] == m


def test_oracle_law_against_simulation():
    rng = np.random.default_rng(11)
    for n, n_ev, alpha in ((10, 50, 0.1), (40, 200, 0.1), (100, 300, 0.2), (19, 80, 0.05), (10, 60, 0.05)):
        mean, sd, mae = C3.oracle_mae(n, n_ev, alpha)
        R = 40_000
        cal = rng.random((R, n))
        k = cp.k_index(n, alpha)
        q = np.sort(cal, axis=1)[:, k - 1] if k <= n else np.full(R, np.inf)
        cov = np.mean(rng.random((R, n_ev)) <= q[:, None], axis=1)
        assert abs(cov.mean() - mean) < 4 * sd / math.sqrt(R) + 1e-12, (n, n_ev, alpha, cov.mean(), mean)
        assert abs(np.mean(np.abs(cov - (1 - alpha))) - mae) < 0.002, (n, n_ev, alpha)
    assert C3.oracle_mae(10, 100, 0.05) == (1.0, 0.0, 0.05)                 # k = 11 > 10: infinite threshold


def test_n_star_brute_force():
    for n_ev, n_adapt, alpha in ((500, 400, 0.1), (300, 250, 0.2), (800, 300, 0.05)):
        grid = list(range(10, n_adapt + 1, 10))
        maes = [C3.oracle_mae(n, n_ev, alpha)[2] for n in grid]
        for target in (maes[0] * 1.01, maes[5], maes[-1], maes[-1] * 0.5, 0.0):
            want = next((n for n, v in zip(grid, maes) if v <= target + 1e-15), None)
            assert C3.n_star(target, n_adapt, n_ev, alpha) == want


def test_e12_covariate_tilt():
    """The tilt sampler draws from q(x, y) = p(x, y) exp(beta'x) / Z: its mean of x, and its class shares, equal
    the importance-weighted source values; and its density ratio integrates to 1 under the source."""
    for K in (2, 10):
        big = [C3.e12_data(K, "covariate", rep, 0) for rep in range(30)]
        xs = np.vstack([b["x_s"] for b in big])
        ys = np.concatenate([b["y_s"] for b in big])
        xt = np.vstack([b["x_t"] for b in big])
        yt = np.concatenate([b["y_t"] for b in big])
        w = big[0]["ratio"](xs)
        assert abs(w.mean() - 1) < 0.03, w.mean()
        np.testing.assert_allclose(xt.mean(0), (xs * w[:, None]).sum(0) / w.sum(), atol=0.06)
        share_t = np.bincount(yt, minlength=K) / len(yt)
        share_w = np.bincount(ys, weights=w, minlength=K) / w.sum()
        np.testing.assert_allclose(share_t, share_w, atol=0.02)
        # p(y|x) unchanged: the Bayes posterior is calibrated on the target
        P = softmax(C3.e12_logits(xt, big[0]["mu"]), axis=1)
        conf = P.max(1)
        assert abs(np.mean(P.argmax(1) == yt) - conf.mean()) < 0.01


def test_e12_checks_short_run():
    a = args_(e12_reps=60)
    parts = []
    idents = []
    for K in (2, 10):
        for shift in C3.E12_SHIFTS:
            r = C3.e12_job({"K": K, "shift": shift, "rep0": 0, "rep1": 60, "label": "x"}, a)
            parts.append(r["reps"])
            idents.append(r["twin_identity"])
    reps = pd.concat(parts, ignore_index=True)
    s, checks = C3.e12_analyze(reps, pd.concat(idents, ignore_index=True))
    ok = dict(zip(checks.check, checks.passed))
    for name, passed in ok.items():
        if name.startswith("restored"):                                # only 4 of the 6 settings here: n != 6
            assert not passed and checks[checks.check == name].detail.iloc[0].count("K=") == 4, name
            continue
        assert passed, (name, checks[checks.check == name].detail.iloc[0])
    lf = checks[checks.check.str.startswith("concept twins: every")].detail.iloc[0]
    assert lf.startswith("0 differences in ") and int(lf.split(" in ")[1].split()[0].replace(",", "")) > 0, lf
    for meth, shift in (("wcp_true", "covariate"), ("lscp_true", "label"), ("mondrian", "label")):
        x = s[(s.method == meth) & (s["shift"] == shift)]
        assert len(x) == 4 and x.restored.all(), (meth, x[["K", "classifier", "cov_mean", "mc_se"]])
    # sanity: split CP is valid on twin A (= the source) and fails on twin B
    sp = s[(s["shift"] == "concept_twins") & (s.method == "split")].set_index(["K", "classifier", "twin"]).cov_mean
    assert (sp.xs("A", level="twin") > 0.88).all() and (sp.xs("B", level="twin") < 0.5).all()


def test_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "input"
        reg = T2.build_fake_c2(root)
        out = Path(td) / "out"
        common = ["--input-root", str(root), "--n-trials", "3", "--alphas", "0.1", "0.2", "--e12-reps", "40",
                  "--e12-chunk", "20", "--workers", "2"]
        assert C3.main(["--part", "all", "--out-dir", str(out)] + common, registry=reg) == 0
        for f in ("c3_e8_summary.csv", "c3_e8_settings.csv", "c3_e8_hypotheses.csv", "c3_e8_secondary.csv",
                  "c3_e8_by_m.csv", "c3_e8_n_star.csv", "c3_e8_oracle_theory.csv", "c3_e8_checks.csv",
                  "c3_e12_replications.csv.gz", "c3_e12_summary.csv", "c3_e12_checks.csv", "c3_results_summary.txt",
                  "c3_config.json", "c3_failures.txt", "c3_e8_m.png"):
            assert (out / f).exists(), f
        st = pd.read_csv(out / "c3_e8_settings.csv")
        assert dict(st.group.value_counts()) == {"E8": 22, "E8-seeds": 12}
        hyp = pd.read_csv(out / "c3_e8_hypotheses.csv")
        assert set(hyp.hypothesis) == {"E8-H1", "E8-H2"} and len(hyp) == 9 + 8
        ch = pd.read_csv(out / "c3_e8_checks.csv")
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            assert ch[k].sum() == 0, k
        e12 = pd.read_csv(out / "c3_e12_checks.csv")
        assert len(e12) == 7 and e12.passed.all(), e12
        text = (out / "c3_results_summary.txt").read_text()
        assert "===== END C3 RESULTS =====" in text and "E8-H1" in text and "E12 CHECKS" in text
        # parts a and b give the same E8 and E12 results as the single run
        assert C3.main(["--part", "a", "--out-dir", str(Path(td) / "a")] + common, registry=reg) == 0
        assert C3.main(["--part", "b", "--out-dir", str(Path(td) / "b")] + common, registry=reg) == 0
        rt = {"float_precision": "round_trip"}
        pd.testing.assert_frame_equal(pd.read_csv(out / "c3_e8_summary.csv", **rt),
                                      pd.read_csv(Path(td) / "a" / "c3a_e8_summary.csv", **rt))
        pd.testing.assert_frame_equal(pd.read_csv(out / "c3_e12_summary.csv", **rt),
                                      pd.read_csv(Path(td) / "b" / "c3b_e12_summary.csv", **rt))
        assert C3.main(["--part", "a", "--check-inputs"] + common[:2], registry=reg) == 0


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} C3 tests passed in {time.time() - t0:.1f}s")
