"""Tests of E7 / group C (c4_analyses.py, c_data's group C loader) on fake ImageNet-C files in the real format, with
known answers. Run: `python test_c4.py`."""
import argparse
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import c4_analyses as C4
import c_data as D
import cpshift as cp
import methods as M
import methods_c as MC

N_FAKE, K_FAKE = 800, 20


def write_c(path, logits, labels, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, logits=logits.astype(np.float16), labels=labels.astype(np.int16), ids=ids,
             subset=np.arange(K_FAKE, dtype=np.int16))


def build_fake_c(root: Path, categories=("noise", "blur", "weather", "digital"), identical=False) -> dict:
    """Clean control and every distortion x severity for the 4 models. Severity s adds noise to the logits
    (accuracy falls with s); identical=True writes the clean logits as every target (no shift)."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, K_FAKE, N_FAKE)
    ids = np.array([f"ILSVRC2012_val_{i + 1:08d}" for i in range(N_FAKE)])
    for j, m in enumerate(D.IMAGE_MODELS):
        base = rng.normal(0, 1, (N_FAKE, K_FAKE))
        base[np.arange(N_FAKE), y] += 2.5 + 0.3 * j
        write_c(root / "g1-out" / "raw_logits" / f"imagenet_c_clean__{m}.npz", base, y, ids)
        for cat in categories:
            run = D.IMAGENET_C_RUN[cat].lower()
            for ci, dist in enumerate(D.IMAGENET_C[cat]):
                for sev in range(1, 6):
                    if identical:
                        L = base
                    else:
                        L = base * (1 - 0.12 * sev) + rng.normal(0, 0.25 * sev + 0.05 * ci, (N_FAKE, K_FAKE))
                    write_c(root / f"{run}-out" / "raw_logits" / f"imagenet_c_{dist}_{sev}__{m}.npz", L, y, ids)
    return {p.name: ("fake", D.sha256_file(p), p.stat().st_size) for p in root.rglob("*.npz")}


def args_(**kw):
    a = argparse.Namespace(n_trials=3, seed=0, raps_lambda=0.01, raps_kreg=1, n_perm=2000, workers=1,
                           categories=["noise", "blur"], tag="c4a")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_image_parts():
    for r in range(5):
        cal, fit, ad, ev = C4.image_parts(0, r)
        allp = np.concatenate([cal, fit, ad, ev])
        assert len(cal) == len(fit) == len(ad) == len(ev) == 12_500
        assert len(np.unique(allp)) == 50_000                              # disjoint, cover every image
        assert set(cal) | set(fit) == set(C4.image_parts(0, r)[0]) | set(C4.image_parts(0, r)[1])  # same every call
    a, b = C4.image_parts(0, 0), C4.image_parts(0, 1)
    assert not np.array_equal(a[0], b[0])


def test_loader_checks_alignment():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c(root, categories=("noise",))
        paths = {p.name: p for p in root.rglob("*.npz")}
        spec = next(s for s in D.group_c_specs(("noise",)) if s["model"] == "resnet50")
        d = D.load_group_c(spec, paths)
        assert d["P_h"].shape == d["P_t"].shape == (N_FAKE, K_FAKE) and np.array_equal(d["y_h"], d["y_t"])
        f = np.load(paths[spec["files"][1]])
        bad = dict(f)
        bad["ids"] = bad["ids"][::-1]
        np.savez(paths[spec["files"][1]], **bad)
        try:
            D.load_group_c(spec, paths)
            raise AssertionError("misaligned ids not detected")
        except ValueError:
            pass


def test_thresholds_known_answers():
    """One setting, every threshold of trial 0 recomputed directly from the functions on the same halves."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c(root, categories=("blur",))
        paths = {p.name: p for p in root.rglob("*.npz")}
        spec = next(s for s in D.group_c_specs(("blur",)) if s["model"] == "vit_b_16" and s["severity"] == 3)
        a = args_(n_trials=2)
        res = C4.run_job({"spec": spec, "paths": paths, "label": "x"}, a)
        tr = res["trials"]
        assert len(tr) == 2 * 17 and tr.coverage.between(0, 1).all()
        d = D.load_group_c(spec, paths)
        cal, fit, ad, ev = C4.image_parts(0, 0, N_FAKE)
        s_h = cp.true_label_scores(cp.score_matrix(d["P_h"], "lac"), d["y_h"])
        s_t = cp.true_label_scores(cp.score_matrix(d["P_t"], "lac"), d["y_t"])
        t0 = tr[tr.trial == 0].set_index(["method", "score"]).thr
        assert t0[("split", "lac")] == cp.conformal_quantile(s_h[cal], 0.1)
        assert t0[("oracle", "lac")] == cp.conformal_quantile(s_t[ad], 0.1)
        q, _ = M.qtc_thresholds(s_h[cal], M.confidence(d["P_h"])[cal], M.confidence(d["P_t"])[ad], 0.1)
        assert t0[("qtc", "lac")] == q["qtc"]
        top = np.argmax(d["P_t"], axis=1)
        assert t0[("sfcp", "lac")] == MC.sfcp_threshold(cp.score_matrix(d["P_t"], "lac")[ad], top[ad], 0.1)
        assert res["meta"]["n_cal"] == res["meta"]["n_adapt"] == res["meta"]["n_eval"] == N_FAKE // 4
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            assert res["checks"][k] == 0, k


def test_no_shift_is_exact():
    """Target = the clean predictions: with disjoint image halves, split CP's coverage over trials follows the exact
    beta-binomial law (mean k/(n+1)); so the design keeps calibration and test exchangeable."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_c(root, categories=("noise",), identical=True)
        paths = {p.name: p for p in root.rglob("*.npz")}
        spec = next(s for s in D.group_c_specs(("noise",)) if s["model"] == "resnet50" and s["severity"] == 1)
        a = args_(n_trials=300)
        tr = C4.run_job({"spec": spec, "paths": paths, "label": "x"}, a)["trials"]
        n = N_FAKE // 4
        k = cp.k_index(n, 0.1)
        x = np.arange(n + 1)
        pmf = stats.betabinom(n, k, n + 1 - k).pmf(x)
        mu, sd = float(pmf @ (x / n)), math.sqrt(float(pmf @ (x / n) ** 2) - float(pmf @ (x / n)) ** 2)
        for meth in ("split", "oracle"):
            c = tr[(tr.method == meth) & (tr.score == "lac")].coverage
            assert abs(c.mean() - mu) < 3.5 * sd / math.sqrt(len(c)), (meth, c.mean(), mu)


def test_rho_series_rules():
    s = pd.DataFrame({"distortion": "c", "model": ["m"] * 5 + ["n"] * 5 + ["o"] * 5, "method": "split",
                      "score": "lac", "severity": list(range(1, 6)) * 3,
                      "size_mean": [5, 4, 3, 2, 1] + [1, 1, 1, 1, 1] + [1, 3, 2, 5, 4]})
    rho = C4.rho_series(s, "split", "lac", "size_mean")
    assert abs(rho[("c", "m")] + 1.0) < 1e-12 and rho[("c", "n")] == 0.0
    assert abs(rho[("c", "o")] - stats.spearmanr([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]).statistic) < 1e-12


def test_end_to_end_and_combine():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "input"
        reg = build_fake_c(root)
        common = ["--input-root", str(root), "--n-trials", "3", "--n-perm", "2000", "--workers", "2"]
        o1, o2, oc = Path(td) / "c4a", Path(td) / "c5x", Path(td) / "e7"
        assert C4.main(["--categories", "noise", "blur", "--tag", "c4a", "--out-dir", str(o1)] + common, registry=reg) == 0
        assert C4.main(["--categories", "weather", "digital", "--tag", "c5x", "--out-dir", str(o2)] + common,
                       registry=reg) == 0
        assert C4.main(["--categories", "noise", "blur", "--check-inputs"] + common[:2], registry=reg) == 0
        for f in ("summary.csv", "settings.csv", "e7.csv", "checks.csv", "config.json", "results_summary.txt",
                  "failures.txt", "trials_noise.csv.gz", "trials_blur.csv.gz", "e7_severity.png"):
            assert (o1 / f"c4a_{f}").exists(), f
        st = pd.read_csv(o1 / "c4a_settings.csv")
        assert len(st) == 140 and st.damaged.isna().all()
        e7 = pd.read_csv(o1 / "c4a_e7.csv")
        assert len(e7) == 8 and e7.p.isna().all() and set(e7.n[:7]) == {28}
        assert "PROVISIONAL" in (o1 / "c4a_results_summary.txt").read_text()
        assert C4.main(["--combine", str(o1), str(o2), "--out-dir", str(oc), "--n-perm", "2000"]) == 0
        e = pd.read_csv(oc / "e7_e7.csv")
        assert len(e) == 8 and set(e.n[:7]) == {60} and e.n.iloc[7] == 300 and e.p.notna().all()
        assert np.allclose(e.p_holm, cp.holm(e.p.values))
        st = pd.read_csv(oc / "e7_settings.csv")
        assert len(st) == 300 and st.damaged.notna().all()
        sen = pd.read_csv(oc / "e7_e7_sensitivity.csv")
        assert set(sen.analysis) == {"dose = drop in accuracy", "without snow and elastic transform"}
        assert set(sen[sen.analysis.str.startswith("without")].n) == {52}
        # the fake shift lowers accuracy with severity: split CP's coverage must fall with severity
        s = pd.read_csv(oc / "e7_summary.csv")
        cov = s[(s.method == "split") & (s.score == "lac")].groupby("severity").cov_mean.mean()
        assert cov.is_monotonic_decreasing, cov
        ch = pd.read_csv(oc / "e7_checks.csv")
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            assert ch[k].sum() == 0, k
        assert "CONFIRMATORY TESTS" in (oc / "e7_results_summary.txt").read_text()


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} C4 tests passed in {time.time() - t0:.1f}s")
