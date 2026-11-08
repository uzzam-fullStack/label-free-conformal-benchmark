"""Unit tests for cpshift.py. Run with `python test_cpshift.py` (pytest also works)."""
import math
import time

import numpy as np
from scipy import stats

import cpshift as cp


def _rand_probs(rng, n, K, ties=False):
    p = rng.dirichlet(np.full(K, 0.5), size=n)
    if ties:                                    # force many exact ties
        p = np.round(p * 10) + 1e-12
        p = p / p.sum(1, keepdims=True)
        p[: n // 4] = 1.0 / K                   # some fully tied rows
    return p


def _bruteforce_scores(p, score, u=None, lam=0.01, k_reg=1):
    n, K = p.shape
    S = np.empty((n, K))
    for i in range(n):
        order = sorted(range(K), key=lambda k: (-p[i, k], k))   # ties -> label index
        for rank, k in enumerate(order):
            if score == "lac":
                S[i, k] = 1 - p[i, k]
                continue
            above = sum(p[i, j] for j in order[:rank])
            ui = 1.0 if u is None else u[i]
            S[i, k] = above + ui * p[i, k]
            if score == "raps":
                S[i, k] += lam * max(0, rank + 1 - k_reg)
    return S


def test_scores_match_bruteforce():
    rng = np.random.default_rng(1)
    for ties in (False, True):
        for K in (2, 3, 7):
            p = _rand_probs(rng, 60, K, ties)
            u = rng.uniform(size=60)
            for score in cp.SCORES:
                for uu in (None, u):
                    for lam, kreg in ((0.01, 1), (0.3, 2)):
                        got = cp.score_matrix(p, score, uu, lam, kreg)
                        ref = _bruteforce_scores(p, score, uu, lam, kreg)
                        assert np.allclose(got, ref, atol=1e-12), (score, K, ties)


def test_quantile_matches_bruteforce():
    rng = np.random.default_rng(2)
    for n in (1, 5, 9, 10, 19, 99, 100, 101, 999, 1000):
        s = rng.normal(size=n)
        for alpha in (0.01, 0.05, 0.1, 0.2, 0.5):
            k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
            ref = math.inf if k > n else np.sort(s)[k - 1]
            assert cp.conformal_quantile(s, alpha) == ref, (n, alpha)
    # known round-off traps: (n+1)(1-alpha) mathematically an integer
    assert cp.k_index(99, 0.05) == 95
    assert cp.k_index(999, 0.1) == 900
    assert cp.k_index(19, 0.05) == 19
    assert cp.k_index(9, 0.1) == 9


def test_set_membership_and_aps_monotone():
    rng = np.random.default_rng(3)
    p = _rand_probs(rng, 500, 10)
    y = np.array([rng.choice(10, p=row) for row in p])
    u = rng.uniform(size=500)
    for score in cp.SCORES:
        S = cp.score_matrix(p, score, None if score == "lac" else u)
        q = cp.conformal_quantile(cp.true_label_scores(S, y)[:250], 0.1)
        sets = cp.prediction_sets(S, q)
        assert np.array_equal(sets[np.arange(500), y], cp.true_label_scores(S, y) <= q)
        if score != "lac":
            # APS/RAPS sets are "top-k" sets: membership never skips a more likely label
            order = np.argsort(-p, axis=1, kind="stable")
            ms = np.take_along_axis(sets, order, axis=1)
            assert np.all(np.diff(ms.astype(int), axis=1) <= 0)


def test_theory_matches_simulation():
    """Random splits of one fixed pool: coverage must follow BetaBinomial exactly."""
    rng = np.random.default_rng(4)
    N, n, alpha, R = 400, 150, 0.1, 40000
    s = rng.normal(size=N)
    S = np.stack([s, np.zeros(N)], 1)           # label 0 carries the score
    y = np.zeros(N, dtype=int)
    perms = cp.make_splits(N, R, seed=5)
    res = cp.split_conformal_trials(S, y, alpha, n, perms)
    th = cp.coverage_theory(n, N - n, alpha)
    se = th["sd"] / math.sqrt(R)
    assert abs(res["coverage"].mean() - th["mean"]) < 4 * se
    assert abs(res["coverage"].std(ddof=1) / th["sd"] - 1) < 0.03
    assert np.all(res["ties_at_q"] == 0)
    # whole distribution, chi-square goodness of fit on the covered counts
    m = N - n
    counts = np.rint(res["coverage"] * m).astype(int)
    lo, hi = np.quantile(counts, [0.001, 0.999]).astype(int)
    bins = np.arange(lo, hi + 1)
    obs = np.array([np.sum(counts == b) for b in bins])
    exp = stats.betabinom.pmf(bins, m, th["a"], th["b"]) * R
    keep = exp > 20
    chi2 = np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep])
    pval = stats.chi2.sf(chi2, keep.sum() - 1)
    assert pval > 1e-4, pval


def test_synthetic_bayes_classifier():
    """Gaussian mixture with exact Bayes posteriors: every score hits theory coverage,
    and LAC gives the smallest sets (it is size-optimal for correct probabilities)."""
    rng = np.random.default_rng(6)
    K, d, N = 5, 2, 6000
    mus = rng.normal(scale=1.6, size=(K, d))
    y = rng.integers(0, K, size=N)
    X = mus[y] + rng.normal(size=(N, d))
    logp = -0.5 * ((X[:, None, :] - mus[None]) ** 2).sum(-1)
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    u = rng.uniform(size=N)
    perms = cp.make_splits(N, 300, seed=7)
    th = cp.coverage_theory(N // 2, N - N // 2, 0.1)
    sizes = {}
    for score in cp.SCORES:
        S = cp.score_matrix(p, score, None if score == "lac" else u)
        res = cp.split_conformal_trials(S, y, 0.1, N // 2, perms)
        z = (res["coverage"].mean() - th["mean"]) / (th["sd"] / math.sqrt(300))
        assert abs(z) < 4, (score, z)
        sizes[score] = res["mean_size"].mean()
    assert sizes["lac"] <= sizes["aps"] + 1e-9 and sizes["lac"] <= sizes["raps"] + 1e-9, sizes


def test_ties_make_lac_conservative_and_randomization_fixes_it():
    rng = np.random.default_rng(8)
    N, K = 4000, 3
    p = np.round(rng.dirichlet(np.ones(K) * 0.3, size=N), 1)
    p = np.clip(p, 0.0, None) + 1e-12
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=row) for row in p])
    perms = cp.make_splits(N, 300, seed=9)
    th = cp.coverage_theory(N // 2, N // 2, 0.1)
    lac = cp.split_conformal_trials(cp.score_matrix(p, "lac"), y, 0.1, N // 2, perms)
    assert lac["ties_at_q"].mean() > 0
    assert lac["coverage"].mean() >= th["mean"] - 3 * th["sd"] / math.sqrt(300)
    aps = cp.split_conformal_trials(cp.score_matrix(p, "aps", rng.uniform(size=N)), y, 0.1, N // 2, perms)
    assert np.all(aps["ties_at_q"] == 0)
    z = (aps["coverage"].mean() - th["mean"]) / (th["sd"] / math.sqrt(300))
    assert abs(z) < 4


def test_check_probs_and_cache_roundtrip(tmp_dir=None):
    import tempfile
    from pathlib import Path
    rng = np.random.default_rng(10)
    p32 = rng.dirichlet(np.ones(4), size=50).astype(np.float32)
    p = cp.check_probs(p32)
    assert p.dtype == np.float64 and np.allclose(p.sum(1), 1, atol=1e-12)
    for bad in (np.full((3, 4), 0.5), np.array([[0.5, np.nan]]), np.array([[1.2, -0.2]])):
        try:
            cp.check_probs(bad)
            raise AssertionError("bad probs accepted")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x__y.npz"
        cp.save_cache(path, {"dataset": "x", "model": "y"}, probs_holdout=p32,
                      y_holdout=np.arange(50) % 4, probs_target=p32, y_target=np.arange(50) % 4)
        c = cp.load_cache(path)
        assert c["meta"]["dataset"] == "x" and c["probs_holdout"].shape == (50, 4)
        assert not list(Path(d).glob("*.tmp.npz"))


def test_large_pool_speed():
    """ImageNet-sized pool (50k x 1000) stays within the per-run compute budget."""
    rng = np.random.default_rng(11)
    N, K = 50000, 1000
    logits = rng.normal(size=(N, K)).astype(np.float32) * 2
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = rng.integers(0, K, size=N)
    t = time.time()
    S = cp.score_matrix(p, "aps", rng.uniform(size=N))
    t_score = time.time() - t
    perms = cp.make_splits(N, 5, seed=0)
    t = time.time()
    cp.split_conformal_trials(S, y, 0.1, N // 2, perms)
    t_trial = (time.time() - t) / 5
    print(f"    50k x 1000: score matrix {t_score:.1f}s, {t_trial:.2f}s per split")
    assert t_score < 60 and t_trial < 2


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
    print(f"all {len(tests)} tests passed")
