"""Tests of aline.py (ALine-CP) and e11_signals.py against brute force and known answers."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

import aline as A
import cpshift as cp
import e11_signals as S


def test_grid():
    g = A.grid("lac")
    assert len(g) == 400 and np.isclose(g[0], 1e-5) and g[-1] == 1.0 and np.all(np.diff(g) > 0)
    g = A.grid("aps")
    assert len(g) == 400 and g[0] == 0.0 and g[-1] == 1.0 and np.allclose(np.diff(g), 1 / 399)


def test_counts_brute_force():
    rng = np.random.default_rng(1)
    for score in ("lac", "aps"):
        t = A.grid(score)
        v = rng.random((300, 3))
        v[:20, 0] = t[57]                                             # exact ties at a grid value
        got = A.in_set_counts(v, t, score)
        for c in range(3):
            want = [(v[:, c] >= tt).sum() if score == "lac" else (v[:, c] <= tt).sum() for tt in t]
            assert np.array_equal(got[c], want)
        assert np.array_equal(A.in_set_counts(v[:, 1], t, score), got[1])


def test_fit_lines():
    rng = np.random.default_rng(2)
    gs = rng.uniform(0.05, 0.95, size=(272, 5))
    gt = norm.cdf(0.7 * norm.ppf(gs) - 0.3 + rng.normal(0, 0.05, size=gs.shape))
    a, b, r2, flat = A.fit_lines(gs, gt)
    for k in range(5):
        x, y = norm.ppf(gs[:, k]), norm.ppf(gt[:, k])
        slope, icpt = np.polyfit(x, y, 1)
        assert np.isclose(a[k], slope) and np.isclose(b[k], icpt)
        assert np.isclose(r2[k], np.corrcoef(x, y)[0, 1] ** 2)
    assert not flat.any() and abs(a.mean() - 0.7) < 0.05
    # no spread: every pair clipped to the same value -> slope 1, intercept = mean difference
    gs2 = np.ones((10, 2)); gt2 = np.column_stack([np.full(10, 0.8), np.linspace(0.6, 0.9, 10)])
    a, b, r2, flat = A.fit_lines(gs2, gt2)
    assert flat.all() and np.allclose(a, 1.0)
    assert np.allclose(b, norm.ppf(gt2).mean(axis=0) - norm.ppf(1 - 1e-4))
    assert np.isnan(r2[0])                                            # no spread in g_T either


def test_choose():
    c = np.array([0.99, 0.95, 0.91, 0.89, 0.93, 0.5])                 # need not be monotone
    assert A.choose(c, "lac", 0.1) == 4                               # largest t with c >= 0.9
    assert A.choose(c[::-1], "aps", 0.1) == 1                         # smallest t with c >= 0.9
    assert A.choose(np.full(6, 0.5), "lac", 0.1) == 0                 # none: smallest t (largest LAC sets)
    assert A.choose(np.full(6, 0.5), "aps", 0.1) == 5                 # none: largest t (largest APS sets)


def test_pair_shares_brute_force():
    rng = np.random.default_rng(3)
    pool = ["m0", "m1", "m2"]
    agree = {j: rng.random((50, 3)) for j in pool}
    idx = rng.permutation(50)[:20]
    t = A.grid("lac")[::40]
    g, pairs = A.pair_shares(agree, pool, idx, t, "lac")
    assert len(pairs) == 6 and ("m0", "m0") not in pairs
    for row, (j, k) in zip(g, pairs):
        v = agree[j][idx, pool.index(k)]
        assert np.allclose(row, [(v >= tt).mean() for tt in t])


def _models(n, K, quality, rng, shift=0.0, base=None):
    """Synthetic classifiers: logits = q * onehot(y) + noise; the target adds 'shift' noise (harder data)."""
    y = rng.integers(0, K, n) if base is None else base
    out = {}
    for name, q in quality.items():
        L = rng.normal(size=(n, K)) * (1.0 + shift) + q * np.eye(K)[y]
        P = np.exp(L - L.max(1, keepdims=True))
        out[name] = P / P.sum(1, keepdims=True)
    return y, out


def _setup(shift, seed=4, K=20, n=4000):
    rng = np.random.default_rng(seed)
    quality = {f"m{i}": q for i, q in enumerate(np.linspace(1.5, 4.0, 8))}
    ys, Ps = _models(n, K, quality, rng)
    yt, Pt = _models(n, K, quality, rng, shift=shift)
    pool = list(quality)
    tops, topt = {m: Ps[m].argmax(1) for m in pool}, {m: Pt[m].argmax(1) for m in pool}
    agree_s = {j: np.column_stack([Ps[j][np.arange(n), tops[k]] for k in pool]) for j in pool}
    agree_t = {j: np.column_stack([Pt[j][np.arange(n), topt[k]] for k in pool]) for j in pool}
    true_s = {i: Ps[i][np.arange(n), ys] for i in pool}
    return pool, Ps, Pt, ys, yt, agree_s, agree_t, true_s


def _coverage(P, y, t):
    return float(np.mean(P[np.arange(len(y)), y] >= t))


def test_no_shift_and_shift():
    """Without shift the lines are near the identity and ALine-CP covers near 1 - alpha. Under shift, coverage
    is printed against split CP (no direction is asserted: ALine-CP's accuracy is what N3 tests)."""
    for shift in (0.0, 0.6):
        pool, Ps, Pt, ys, yt, ag_s, ag_t, tr_s = _setup(shift)
        n = len(ys)
        cal, ad = np.arange(n // 2), np.arange(n // 2)
        ev = np.arange(n // 2, n)
        lines, out = A.aline_trial(ag_s, ag_t, tr_s, pool, pool, cal, ad, "lac", 0.1)
        mid = (lines["t"] > 1e-3) & (lines["t"] < 0.5)
        cov_al = np.array([_coverage(Pt[m][ev], yt[ev], out[m][1]) for m in pool])
        cov_sp = np.array([_coverage(Pt[m][ev], yt[ev], 1 - cp.conformal_quantile(1 - tr_s[m][cal], 0.1))
                           for m in pool])
        if shift == 0.0:
            assert abs(np.median(lines["a"][mid]) - 1) < 0.1 and abs(np.median(lines["b"][mid])) < 0.1
            assert np.all(np.abs(cov_al - 0.9) < 0.03), cov_al
        print(f"shift {shift}: split CP {cov_sp.mean():.3f}, ALine-CP {cov_al.mean():.3f}")
        lines2, out2 = A.aline_trial(ag_s, ag_t, tr_s, pool, pool, cal, ad, "aps", 0.1)
        assert all(0 <= out2[m][0] < 400 for m in pool)


def test_models_outside_pool_use_pool_lines():
    pool, Ps, Pt, ys, yt, ag_s, ag_t, tr_s = _setup(0.3)
    n = len(ys)
    tr_s["extra"] = tr_s["m3"].copy()                                 # an outside model with m3's values
    lines, out = A.aline_trial(ag_s, ag_t, tr_s, pool, pool + ["extra"], np.arange(n // 2), np.arange(n // 2), "lac", 0.1)
    assert out["extra"][:4] == out["m3"][:4]
    again = A.aline_trial(ag_s, ag_t, tr_s, pool, pool + ["extra"], np.arange(n // 2), np.arange(n // 2), "lac", 0.1)
    assert np.array_equal(again[0]["a"], lines["a"])


# ------------------------------------------------------------------------------------------------ E11
def test_signals():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 3))
    assert abs(S.cv_auc(X[:1000], X[1000:], 7) - 0.5) < 0.05
    assert S.cv_auc(X[:1000], X[1000:] + 2.0, 7) > 0.9
    assert S.cv_auc(X[:1000], X[1000:] + 2.0, 7) == S.cv_auc(X[:1000], X[1000:] + 2.0, 7)
    Sm = rng.random((100, 10))
    assert S.mean_size(Sm, 0.3) == float(np.mean([(r <= 0.3).sum() for r in Sm]))
    sig = S.trial_signals(np.full(5, 0.8), np.full(5, 0.6), np.full(5, 1.0), np.full(5, 1.5), X[:500], X[500:1000],
                          {"lac": (2.0, 1.5), "aps": (4.0, 6.0)}, 3)
    assert np.isclose(sig["S1"], 0.2) and np.isclose(sig["S2"], 0.5)
    assert np.isclose(sig["S4"], -0.25) and np.isclose(sig["S5"], 0.5) and 0.4 < sig["S3"] < 0.6


def test_disagreement():
    rng = np.random.default_rng(6)
    ts = {m: rng.integers(0, 5, 200) for m in "abc"}
    tt = {m: rng.integers(0, 5, 300) for m in "abc"}
    fit, ad = np.arange(50, 150), np.arange(0, 120)
    want = np.mean([np.mean(tt["a"][ad] != tt[k][ad]) - np.mean(ts["a"][fit] != ts[k][fit]) for k in "bc"])
    assert np.isclose(S.disagreement_rise(ts, tt, "a", ["b", "c"], fit, ad), want)
    same = {m: ts["a"] for m in "abc"}
    assert S.disagreement_rise(same, {m: tt["a"] for m in "abc"}, "a", ["b", "c"], fit, ad) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all aline / e11 tests passed")
