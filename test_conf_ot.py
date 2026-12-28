"""Tests of conf_ot.py (Conf-OT, our implementation of Correia & Louizos 2025) against brute-force reference code,
finite differences and synthetic data with known answers. Run with `python test_conf_ot.py`."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats

import conf_ot as O
import cpshift as cp

RESULTS = []


def run(fn):
    t0 = time.time()
    fn()
    RESULTS.append(fn.__name__)
    print(f"PASS {fn.__name__} ({time.time() - t0:.1f}s)")


def _toy(n=60, m=50, seed=0):
    rng = np.random.default_rng(seed)
    s = np.clip(rng.beta(1.0, 4.0, n), 0, 1)
    lo = np.clip(rng.beta(1.0, 3.0, m), 0, 1)
    hi = np.clip(rng.beta(3.0, 1.5, m), 0, 1)
    theta = np.log(rng.random(n))
    return s, lo, hi, theta


def brute_bound(s, w, lo, hi, K, h):
    """(26) written out with loops and scipy's normal density: 1/(2K) sum_k p_w(g_k) T_k."""
    grid = np.linspace(0.0, 1.0, K)
    total = 0.0
    for g in grid:
        p = sum(wi * (stats.norm.pdf(g, si, h) + stats.norm.pdf(g, -si, h) + stats.norm.pdf(g, 2.0 - si, h))
                for si, wi in zip(s, w))
        Fw = sum(wi for si, wi in zip(s, w) if si <= g)
        Flo = np.mean(lo <= g)
        Fhi = np.mean(hi <= g)
        total += p * (abs(Fw - Fhi) + abs(Fw - Flo) + Flo - Fhi)
    return total / (2.0 * K)


def test_objective_matches_brute_force():
    s, lo, hi, theta = _toy()
    w = O.softmax(theta)
    K = 200
    obj = O.Objective(s, lo, hi, grid_size=K)
    h = 0.1 * np.std(s, ddof=1) * s.size ** (-0.2)
    assert abs(obj.h - h) < 1e-15
    v = obj.value_grad(w)[0]
    ref = brute_bound(s, w, lo, hi, K, h)
    assert abs(v - ref) < 1e-12 * max(1.0, abs(ref)), (v, ref)
    # the weighted-bandwidth reading: scipy's gaussian_kde with weights gives the same bandwidth
    objw = O.Objective(s, lo, hi, grid_size=K, bandwidth="weighted")
    kde = stats.gaussian_kde(s, bw_method="scott", weights=w)
    hw = 0.1 * math.sqrt(kde.covariance[0, 0])
    assert abs(O.weighted_scott_bandwidth(s, w) - hw) < 1e-12
    vw = objw.value_grad(w)[0]
    assert abs(vw - brute_bound(s, w, lo, hi, K, hw)) < 1e-12 * max(1.0, abs(vw))


def _fd_check(bandwidth):
    s, lo, hi, theta = _toy(seed=3)
    obj = O.Objective(s, lo, hi, grid_size=300, bandwidth=bandwidth)
    # the detached reading's gradient is the full gradient without the density terms
    det = O.Objective(s, lo, hi, grid_size=300, bandwidth=bandwidth, density_grad=False)
    w0 = O.softmax(theta)
    full, part = obj.value_grad(w0)[1], det.value_grad(w0)[1]
    if bandwidth == "fixed":
        a = obj.A @ w0
        T = np.abs(a - obj.F_hi) + np.abs(a - obj.F_lo) + obj.F_lo - obj.F_hi
        assert np.allclose(full - part, 0.5 / obj.K * (obj.Phi.T @ T), rtol=0, atol=1e-14)
    assert det.value_grad(w0)[0] == obj.value_grad(w0)[0]

    def f(th):
        return obj.value_grad(O.softmax(th))[0]

    w = O.softmax(theta)
    gw = obj.value_grad(w)[1]
    g = w * (gw - np.dot(w, gw))
    eps = 1e-6
    fd = np.array([(f(theta + eps * e) - f(theta - eps * e)) / (2 * eps) for e in np.eye(theta.size)])
    # |.| has kinks where a CDF difference is exactly 0; only weights whose score is not at such a kink are compared
    err = np.abs(fd - g)
    scale = np.abs(fd).max()
    assert np.median(err) < 1e-7 * scale and np.mean(err < 1e-5 * scale) > 0.95, (np.median(err), scale)


def test_gradient_matches_finite_differences_fixed_bandwidth():
    _fd_check("fixed")


def test_gradient_matches_finite_differences_weighted_bandwidth():
    _fd_check("weighted")


def test_kernel_integrates_to_one():
    grid = np.linspace(0, 1, 20001)
    for si in (0.0, 0.003, 0.3, 0.999, 1.0):
        Phi, _ = O._reflected_kernel(grid, np.array([si]), 0.01)
        assert abs(np.trapezoid(Phi[:, 0], grid) - 1.0) < 1e-6


def test_aux_scores():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(5), size=4)
    lo, hi = O.aux_scores(P, "minmax", rng)
    assert np.allclose(lo, 1 - P.max(1)) and np.allclose(hi, 1 - P.min(1))
    # (f, U): f draws follow each row's probabilities, U draws are uniform over labels
    P = np.tile(np.array([[0.7, 0.2, 0.1]]), (200_000, 1))
    lo, hi = O.aux_scores(P, "fU", np.random.default_rng(2))
    for vals, probs in ((lo, [0.7, 0.2, 0.1]), (hi, [1 / 3] * 3)):
        counts = np.array([np.sum(np.isclose(vals, 1 - p)) for p in (0.7, 0.2, 0.1)])
        assert counts.sum() == P.shape[0]
        assert stats.chisquare(counts, np.array(probs) * P.shape[0]).pvalue > 1e-4
    # the draws are reproducible from the rng
    a = O.aux_scores(P[:50], "fU", np.random.default_rng(9))
    b = O.aux_scores(P[:50], "fU", np.random.default_rng(9))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_ecdf_on_grid():
    F = O.ecdf_on_grid([0.2, 0.2, 0.5, 1.0], np.array([0.0, 0.2, 0.3, 0.5, 0.99, 1.0]))
    assert np.allclose(F, [0, 0.5, 0.5, 0.75, 0.75, 1.0])


def test_unit_weights_give_split_cp():
    """With w~ = 1 for every calibration point and 1 for the test point, the threshold is split CP's."""
    rng = np.random.default_rng(4)
    for n in (10, 99, 300):
        s = rng.random(n)
        for a in (0.05, 0.1, 0.2):
            assert O.threshold(s, np.zeros(n), a) == cp.conformal_quantile(s, a)
    # and the normalization w_i = w~_i / (1 + sum w~): a huge weight on the largest score covers it
    s = np.array([0.1, 0.2, 0.3, 0.9])
    th = np.array([0.0, 0.0, 0.0, 10.0])
    assert O.threshold(s, th, 0.1) == 0.9


def test_adam_matches_pytorch_formula():
    """One optimization with a recorded gradient sequence, against Adam written from PyTorch's documentation."""
    s, lo, hi, _ = _toy(seed=5)
    steps = 7
    fit = O.fit_log_weights(s, lo, hi, steps, np.random.default_rng(11), grid_size=100)
    rng = np.random.default_rng(11)
    theta = np.log(rng.random(s.size))
    obj = O.Objective(s, lo, hi, grid_size=100)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    for t in range(1, steps + 1):
        w = O.softmax(theta)
        gw = obj.value_grad(w)[1]
        g = w * (gw - w @ gw)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mhat = m / (1 - 0.9 ** t)
        vhat = v / (1 - 0.999 ** t)
        theta = theta - 1e-3 * mhat / (np.sqrt(vhat) + 1e-8)
    assert np.allclose(fit["theta"], theta, rtol=0, atol=1e-12)


def _synthetic_task(n, m, n_test, K, seed, conf_src=3.0, conf_tgt=1.0):
    rng = np.random.default_rng(seed)

    def draw(N, strength):
        y = rng.integers(0, K, N)
        logits = rng.normal(0, 1, (N, K))
        logits[np.arange(N), y] += strength
        return cp.softmax(logits), y

    return draw(n, conf_src), draw(m, conf_tgt), draw(n_test, conf_tgt)


def test_bound_falls_under_shift():
    """A target where the model is less confident: split CP under-covers, and Conf-OT lowers the bound with both
    auxiliary constructions. (Coverage changes are printed, not asserted: no answer is known for them.)"""
    gains = {"fU": [], "minmax": []}
    for seed in range(6):
        (Ps, ys), (Pa, _), (Pt, yt) = _synthetic_task(300, 300, 20_000, 10, seed)
        s_cal = 1.0 - Ps[np.arange(300), ys]
        s_test = 1.0 - Pt[np.arange(yt.size), yt]
        q0 = cp.conformal_quantile(s_cal, 0.1)
        cov0 = np.mean(s_test <= q0)
        for kind in gains:
            fit = O.conf_ot_threshold(s_cal, Pa, 0.1, 1000, np.random.default_rng(100 + seed), kind=kind)
            assert fit["bound_end"] < fit["bound_start"]
            gains[kind].append(np.mean(s_test <= fit["threshold"]) - cov0)
    assert cov0 < 0.85
    for kind, g in gains.items():
        print(f"    mean coverage change, {kind}: {np.mean(g):+.3f}")


def test_no_shift_stays_near_split_cp():
    """Without shift the weights stay close to their start and coverage stays near the target."""
    covs = []
    for seed in range(8):
        (Ps, ys), (Pa, _), (Pt, yt) = _synthetic_task(300, 300, 20_000, 10, seed, conf_src=2.0, conf_tgt=2.0)
        s_cal = 1.0 - Ps[np.arange(300), ys]
        s_test = 1.0 - Pt[np.arange(yt.size), yt]
        fit = O.conf_ot_threshold(s_cal, Pa, 0.1, 1000, np.random.default_rng(seed), kind="fU")
        covs.append(np.mean(s_test <= fit["threshold"]))
    assert 0.84 < np.mean(covs) < 0.97, covs


def test_variants_run_and_are_reproducible():
    (Ps, ys), (Pa, _), _ = _synthetic_task(120, 100, 10, 6, 7)
    s_cal = 1.0 - Ps[np.arange(120), ys]
    for kw in ({"bandwidth": "weighted"}, {"redraw": True}, {"kind": "minmax"}, {"density_grad": False},
               {"bandwidth": "weighted", "density_grad": False}):
        a = O.conf_ot_threshold(s_cal, Pa, 0.1, 50, np.random.default_rng(3), **kw)
        b = O.conf_ot_threshold(s_cal, Pa, 0.1, 50, np.random.default_rng(3), **kw)
        assert np.array_equal(a["theta"], b["theta"]) and a["threshold"] == b["threshold"]
        assert np.isfinite(a["bound_end"]) and 0 < a["test_weight"] < 1


def test_speed():
    s, lo, hi, _ = _toy(n=300, m=300, seed=8)
    t0 = time.time()
    O.fit_log_weights(s, lo, hi, 500, np.random.default_rng(0))
    per = (time.time() - t0) / 500
    print(f"    n = 300, K = 1000: {per * 1e3:.2f} ms per step (fixed bandwidth)")
    t0 = time.time()
    O.fit_log_weights(s, lo, hi, 50, np.random.default_rng(0), bandwidth="weighted")
    print(f"    weighted bandwidth: {(time.time() - t0) / 50 * 1e3:.2f} ms per step")


if __name__ == "__main__":
    for fn in [test_objective_matches_brute_force, test_gradient_matches_finite_differences_fixed_bandwidth,
               test_gradient_matches_finite_differences_weighted_bandwidth, test_kernel_integrates_to_one,
               test_aux_scores, test_ecdf_on_grid, test_unit_weights_give_split_cp, test_adam_matches_pytorch_formula,
               test_bound_falls_under_shift, test_no_shift_stays_near_split_cp,
               test_variants_run_and_are_reproducible, test_speed]:
        run(fn)
    print(f"all {len(RESULTS)} tests passed")
