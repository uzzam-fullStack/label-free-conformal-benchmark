"""Tests for methods_c.py against brute-force reference code and simulations with known answers.
Run: `python test_methods_c.py`."""
import math
import time

import numpy as np

import cpshift as cp
import methods_c as MC


def brute_weighted_label_threshold(cal_scores, y_cal, w, y, alpha):
    """Definition: smallest s with sum_{i: s_i <= s} w(y_i) >= (1-alpha)(sum_i w(y_i) + w(y)); else +inf."""
    s = np.asarray(cal_scores, float)
    wi = np.asarray(w, float)[y_cal]
    need = (1 - alpha) * (wi.sum() + w[y])
    for v in np.sort(np.unique(s)):
        if wi[s <= v].sum() >= need * (1 - 1e-12):
            return v
    return math.inf


def test_mondrian_brute_force():
    rng = np.random.default_rng(1)
    for trial in range(30):
        K = int(rng.integers(2, 9))
        n = int(rng.integers(0, 60))
        y = rng.integers(0, K, n)
        s = rng.random(n).round(2)                                      # ties included
        alpha = float(rng.choice([0.05, 0.1, 0.2, 0.5]))
        q = MC.mondrian_thresholds(s, y, K, alpha)
        for k in range(K):
            sk = s[y == k]
            ref = math.inf if sk.size == 0 else cp.conformal_quantile(sk, alpha)
            assert q[k] == ref, (trial, k, q[k], ref)


def test_lscp_brute_force():
    rng = np.random.default_rng(2)
    for trial in range(40):
        K = int(rng.integers(2, 7))
        n = int(rng.integers(5, 80))
        y = rng.integers(0, K, n)
        s = rng.random(n).round(2)
        w = np.exp(rng.normal(0, 1, K))
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        q = MC.lscp_thresholds(s, y, w, alpha)
        for k in range(K):
            ref = brute_weighted_label_threshold(s, y, w, k, alpha)
            assert q[k] == ref, (trial, k, q[k], ref)
    # equal weights: every label threshold equals the split-conformal quantile
    s, y = rng.random(99), rng.integers(0, 3, 99)
    q = MC.lscp_thresholds(s, y, np.ones(3), 0.1)
    assert np.all(q == cp.conformal_quantile(s, 0.1))


def gaussian_world(K, n, priors, rng, d=4, sep=1.6):
    """Classes N(mu_k, I); returns calibrated source posteriors (source priors = uniform) and labels."""
    mu = rng.normal(0, sep, size=(K, d))
    y = rng.choice(K, size=n, p=priors)
    X = mu[y] + rng.normal(size=(n, d))
    logit = X @ mu.T - 0.5 * np.sum(mu ** 2, axis=1)[None, :]          # log N(x; mu_k, I) + const
    P = cp.softmax(logit)                                              # Bayes posterior under uniform priors
    return P, y, mu


def test_em_recovers_priors():
    rng = np.random.default_rng(3)
    K = 5
    pi_s = np.full(K, 1 / K)
    pi_t = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    P, y, _ = gaussian_world(K, 40000, pi_t, rng)
    est, it, ok = MC.em_label_shift(P, pi_s)
    assert ok and it < 1000, (it, ok)
    assert np.max(np.abs(est - pi_t)) < 0.015, (est, pi_t)
    # no shift: stays near the source shares
    P0, _, _ = gaussian_world(K, 40000, pi_s, np.random.default_rng(4))
    est0, _, _ = MC.em_label_shift(P0, pi_s)
    assert np.max(np.abs(est0 - pi_s)) < 0.015, est0
    # absent class: ratio fixed at 1, estimate 0, weight 1
    pi_s2 = np.array([0.5, 0.5, 0.0])
    P2 = np.column_stack([P0[:, :2], P0[:, 2:].sum(1)])
    est2, _, _ = MC.em_label_shift(P2, pi_s2)
    assert est2[2] == 0 and abs(est2.sum() - 1) < 1e-12
    w = MC.label_shift_weights(est2, pi_s2)
    assert w[2] == 1.0


def test_label_shift_coverage_simulation():
    """With the true weights LS-CP covers at 1-alpha under label shift; Mondrian too; plain split CP does not."""
    rng = np.random.default_rng(5)
    K, alpha, reps = 4, 0.1, 300
    pi_s, pi_t = np.full(K, 0.25), np.array([0.55, 0.25, 0.15, 0.05])
    mu = np.zeros((K, 4))
    mu[1:, :3] = 2.5 * np.eye(3)                     # classes 1-3 apart; class 0 at their centre: the hard class
    cov = {"split": [], "lscp": [], "mondrian": []}
    w = pi_t / pi_s
    for _ in range(reps):
        def draw(p, n):
            yy = rng.choice(K, size=n, p=p)
            X = mu[yy] + rng.normal(size=(n, 4))
            lg = X @ mu.T - 0.5 * np.sum(mu ** 2, axis=1)[None, :]
            return cp.softmax(lg), yy
        Pc, yc = draw(pi_s, 400)
        Pt, yt = draw(pi_t, 400)
        sc, st = cp.true_label_scores(1 - Pc, yc), cp.true_label_scores(1 - Pt, yt)
        cov["split"].append(np.mean(st <= cp.conformal_quantile(sc, alpha)))
        cov["lscp"].append(np.mean(st <= MC.lscp_thresholds(sc, yc, w, alpha)[yt]))
        cov["mondrian"].append(np.mean(st <= MC.mondrian_thresholds(sc, yc, K, alpha)[yt]))
    m = {k: float(np.mean(v)) for k, v in cov.items()}
    assert abs(m["lscp"] - 0.9) < 0.01, m
    assert m["mondrian"] > 0.9 - 0.01, m
    assert m["split"] < 0.88, m          # the shift toward the hard class 0 damages split CP


def test_sfcp_inside_oracle():
    rng = np.random.default_rng(6)
    for _ in range(50):
        P = rng.dirichlet(np.full(7, 0.4), size=200)
        y = rng.integers(0, 7, 200)
        S = cp.score_matrix(P, "lac")
        t_sf = MC.sfcp_threshold(S, P.argmax(1), 0.1)
        t_or = cp.conformal_quantile(cp.true_label_scores(S, y), 0.1)
        assert t_sf <= t_or


def test_temper():
    rng = np.random.default_rng(7)
    L = rng.normal(0, 3, size=(500, 9))
    P = cp.softmax(L)
    assert np.array_equal(MC.temper(P, 1.0), P)
    ent = []
    for T in (0.5, 0.71, 1.0, 1.41, 2.0):
        PT = MC.temper(P, T)
        assert np.allclose(PT, cp.softmax(L / T), atol=1e-12)          # same as dividing the logits by T
        assert np.array_equal(PT.argmax(1), P.argmax(1))
        assert np.allclose(PT.sum(1), 1)
        e = -np.sum(PT * np.log(PT), axis=1)
        ent.append(e)
    for a, b in zip(ent, ent[1:]):
        assert np.all(b >= a - 1e-9)                                     # entropy rises with T
    Pz = np.array([[0.7, 0.3, 0.0], [0.2, 0.0, 0.8]])                   # exact zeros stay zero
    assert np.all(MC.temper(Pz, 0.5)[Pz == 0] == 0)


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok   {t.__name__}")
    print(f"all {len(tests)} methods_c tests passed in {time.time() - t0:.1f}s")
