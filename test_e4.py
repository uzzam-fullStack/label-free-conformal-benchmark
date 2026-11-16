"""Tests for E4 on synthetic prediction caches with known answers. Run: `python test_e4.py`."""
import itertools
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cpshift as cp
import e4_label_free as e4

MUS = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]])


def _posterior(X, mus, temp=1.0):
    logp = -0.5 * ((X[:, None, :] - mus[None]) ** 2).sum(-1) / temp
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _tabular(d: Path, name: str, rng, shift: bool, n=1400, m=1200):
    y = rng.integers(0, 4, n)
    X = MUS[y] + rng.normal(size=(n, 2))
    yt = rng.integers(0, 4, m)
    Xt = (MUS[yt] * (0.6 if shift else 1.0) + (0.44 if shift else 0.0)) + rng.normal(size=(m, 2))   # harder target
    cp.save_cache(d / f"{name}__m1.npz", {"dataset": name, "model": "m1"}, probs_holdout=_posterior(X, MUS),
                  y_holdout=y, probs_target=_posterior(Xt, MUS), y_target=yt)
    cp.save_cache(d / f"features_{name}.npz", {"dataset": name}, X_holdout=X, y_holdout=y, X_target=Xt, y_target=yt)


def _image_like(d: Path, rng, K=20, n=1600, m=1000):
    y = rng.integers(0, K, n)
    L = rng.normal(scale=1.0, size=(n, K))
    L[np.arange(n), y] += 3.0
    yt = rng.integers(0, K, m)
    Lt = rng.normal(scale=1.0, size=(m, K))
    Lt[np.arange(m), yt] += 1.2                                                             # severe shift
    cp.save_cache(d / "imagenet-a__m1.npz", {"dataset": "imagenet-a", "model": "m1"},
                  logits_holdout=L.astype(np.float16), y_holdout=y, logits_target=Lt.astype(np.float16), y_target=yt)


def _run(d: Path, trials=20):
    rng = np.random.default_rng(0)
    caches = d / "caches"
    caches.mkdir()
    _tabular(caches, "isolet", rng, shift=False)
    _tabular(caches, "har", rng, shift=True)
    _image_like(caches, rng)
    assert e4.main(["--cache-dir", str(caches), "--features-dir", str(caches), "--out-dir", str(d / "e4"),
                    "--n-trials", str(trials), "--alphas", "0.1", "0.2", "--n-perm", "2000",
                    "--expect-settings", "3"]) == 0
    return d / "e4"


def test_e4_end_to_end_properties():
    with tempfile.TemporaryDirectory() as d:
        out = _run(Path(d))
        t = pd.read_csv(out / "e4_trials.csv")
        s = pd.read_csv(out / "e4_summary.csv")
        st = pd.read_csv(out / "e4_settings.csv")
        assert len(st) == 3 and st.set_index("shift").loc["isolet", "damaged"] == False     # noqa: E712
        assert set(t.method) == {"split", "oracle", "qtc", "qtc_t", "qtc_s", "ecp1", "ecp2", "pc_hard", "pc_st",
                                 "wcp", "wcp_pred"}
        assert set(t[t.method == "wcp_pred"].dataset) == {"isolet", "har"}                     # exploratory: tabular only
        p = s[np.isclose(s.alpha, 0.1)].set_index(["dataset", "method", "score"])
        # no shift: split CP and the oracle sit at 0.9; shift: split CP under-covers, the oracle does not
        assert abs(p.loc[("isolet", "split", "lac"), "cov_mean"] - 0.9) < 0.03
        assert p.loc[("har", "split", "lac"), "cov_mean"] < 0.86
        assert p.loc[("imagenet-a", "split", "lac"), "cov_mean"] < 0.6
        for ds in ("isolet", "har", "imagenet-a"):
            assert abs(p.loc[(ds, "oracle", "lac"), "cov_mean"] - 0.9) < 0.03
        # per trial: ECP sets contain split sets; PC-hard sets hold at most one label
        w = t.pivot_table(index=["dataset", "trial", "alpha"], columns=["method", "score"], values=["coverage", "size"])
        assert (w[("coverage", "ecp1", "lac")] >= w[("coverage", "split", "lac")] - 1e-12).all()
        assert (w[("coverage", "ecp2", "lac")] >= w[("coverage", "ecp1", "lac")] - 1e-12).all()
        assert (t[t.method == "pc_hard"]["size"] <= 1 + 1e-12).all()
        # one curve: LAC threshold methods ordered by coverage are ordered by set size too
        lac = ["split", "qtc", "qtc_t", "qtc_s", "ecp1", "ecp2", "oracle"]
        for _, row in w.iterrows():
            cov = [row[("coverage", m, "lac")] for m in lac]
            size = [row[("size", m, "lac")] for m in lac]
            for i, j in itertools.permutations(range(len(lac)), 2):
                if cov[i] < cov[j] - 1e-12:
                    assert size[i] <= size[j] + 1e-9
        # hypothesis table: 5 H1 + 1 H3 tests (Holm), 6 H2 + 6 H4 predictions; values match the summary
        h = pd.read_csv(out / "e4_hypotheses.csv")
        assert sorted(h.hypothesis.value_counts().items()) == [("H1", 5), ("H2", 6), ("H3", 1), ("H4", 6)]
        dmg = p.reset_index()
        dq = dmg[(dmg.method == "qtc") & (dmg.score == "lac") & dmg.dataset.isin(["har", "imagenet-a"])]
        assert math.isclose(h[(h.hypothesis == "H1") & (h.method == "qtc")]["value"].iloc[0], dq.delta_cov.mean(),
                            abs_tol=1e-12)
        h2 = h[(h.hypothesis == "H2") & (h.method == "qtc")].iloc[0]
        assert h2["value"] == int(p.loc[("imagenet-a", "qtc", "lac"), "restored"]) and h2["n"] == 1
        text = (out / "e4_results_summary.txt").read_text()
        assert "===== E4 RESULTS =====" in text and "H3" in text
        assert (out / "e4_coverage.png").exists() and (out / "e4_h3_qtc.png").exists()


def test_target_halves_partition():
    for m in (7, 10, 1001):
        a, b = e4.target_halves(0, "x", "t", 3, m)
        assert len(a) == m // 2 and len(np.intersect1d(a, b)) == 0 and len(np.union1d(a, b)) == m
        a2, _ = e4.target_halves(0, "x", "t", 3, m)
        assert np.array_equal(a, a2)
    assert not np.array_equal(e4.target_halves(0, "x", "t", 3, 50)[0], e4.target_halves(0, "x", "t", 4, 50)[0])


def test_sign_flip_exact_matches_brute_force():
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 8, 9):
        for d in (rng.normal(size=n), rng.integers(-2, 3, size=n).astype(float)):
            obs = d.sum()
            brute = np.mean([np.dot(s, d) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=n)])
            assert math.isclose(e4.sign_flip_exact(d), brute, abs_tol=1e-12), (d, brute)
    assert e4.sign_flip_exact(np.ones(22)) == 2.0 ** -22


def test_spearman_perm_and_clopper_pearson():
    x = np.arange(12.0)
    rho, p = e4.spearman_perm(x, x ** 2, n_perm=20000, seed=0)
    assert rho == 1.0 and p < 0.001
    rho, p = e4.spearman_perm(x, -x, n_perm=20000, seed=0)
    assert rho == -1.0 and p > 0.99
    lo, hi = e4.clopper_pearson(0, 12)
    assert lo == 0.0 and math.isclose(hi, 1 - 0.025 ** (1 / 12), rel_tol=1e-9)


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
