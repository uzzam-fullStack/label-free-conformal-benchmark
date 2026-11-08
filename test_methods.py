"""Tests for methods.py on synthetic data with known answers. Run: `python test_methods.py`."""
import math
import time

import numpy as np

import cpshift as cp
import methods as M


def _gauss_world(rng, n, mus, prior, noise=1.0, shift=0.0):
    y = rng.choice(len(prior), size=n, p=prior)
    X = mus[y] + noise * rng.normal(size=(n, mus.shape[1])) + shift
    return X, y


def _posterior(X, mus, prior, temp=1.0):
    logp = (-0.5 * ((X[:, None, :] - mus[None]) ** 2).sum(-1)) / temp + np.log(prior)[None]
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def test_qtc_quantile_matches_definition():
    rng = np.random.default_rng(0)
    for _ in range(300):
        v = np.round(rng.normal(size=rng.integers(1, 40)), 1)      # many ties
        c = rng.uniform(0.01, 0.99)
        q = M.qtc_quantile(v, c)
        cands = np.unique(np.r_[v, v + 1e-9])
        ok = [p for p in cands if np.mean(v < p) >= c]
        assert math.isclose(q, min(ok) if np.mean(v < min(ok) - 1e-12) < c else min(ok), abs_tol=1e-8)
        assert np.mean(v < q + 1e-9) >= c and np.mean(v < q - 1e-9) < c


def test_weighted_unit_weights_equal_split_cp():
    rng = np.random.default_rng(1)
    for n in (5, 19, 100, 999):
        s = rng.normal(size=n)
        for alpha in (0.05, 0.1, 0.2, 0.5):
            thr = M.weighted_thresholds(s, np.ones(n), np.ones(3), alpha)
            assert np.all(thr == cp.conformal_quantile(s, alpha)), (n, alpha)


def test_weighted_cp_true_weights_restore_coverage():
    """Covariate shift with a known likelihood ratio: weighted CP recovers 1 - alpha."""
    rng = np.random.default_rng(2)
    mus, prior = np.array([[0.0], [1.5], [3.0]]), np.ones(3) / 3
    alpha, reps, n_cal, n_test = 0.1, 300, 500, 500
    cov_w, cov_u = [], []
    for _ in range(reps):
        # source x ~ mixture; target = same p(y|x), x reweighted by a known w(x) (resampling =
        # exact covariate shift). w favours inputs where plain LAC sets tend to miss: it is a
        # function of x only, c(x) = P(y in plain set | x) under the Bayes posterior.
        Xs, ys = _gauss_world(rng, 6000, mus, prior)
        p = _posterior(Xs, mus, prior)
        S = cp.score_matrix(p, "lac")
        q0 = cp.conformal_quantile(S[np.arange(len(ys)), ys], alpha)
        c_x = np.sum(p * (S <= q0), axis=1)
        w_all = np.exp(-6.0 * c_x)
        idx_t = rng.choice(len(Xs), size=n_test, p=w_all / w_all.sum())     # exact tilt by resampling
        idx_c = rng.choice(len(Xs), size=n_cal, replace=False)
        s_cal, s_tgt = S[idx_c, ys[idx_c]], S[idx_t, ys[idx_t]]
        thr = M.weighted_thresholds(s_cal, w_all[idx_c], w_all[idx_t], alpha)
        cov_w.append(np.mean(s_tgt <= thr))
        cov_u.append(np.mean(s_tgt <= cp.conformal_quantile(s_cal, alpha)))
    se = np.std(cov_w) / math.sqrt(reps)
    assert abs(np.mean(cov_w) - (1 - alpha)) < max(4 * se, 0.01), np.mean(cov_w)
    assert np.mean(cov_u) < 1 - alpha - 0.02, np.mean(cov_u)        # the shift does hurt plain CP


def test_domain_classifier_recovers_ratio():
    rng = np.random.default_rng(3)
    Xs = rng.normal(size=(20000, 1))
    Xt = rng.normal(loc=0.5, size=(20000, 1))
    (w,) = M.domain_classifier_weights(Xs, Xt, [np.array([[-1.0], [0.0], [1.0]])])
    true = np.exp(0.5 * np.array([-1.0, 0.0, 1.0]) - 0.125)             # N(0.5,1)/N(0,1)
    assert np.allclose(w, true, rtol=0.1), (w, true)


def test_qtc_no_shift_and_shift():
    rng = np.random.default_rng(4)
    mus, prior, alpha = np.array([[0.0, 0.0], [1.6, 0.0], [0.0, 1.6], [1.6, 1.6]]), np.ones(4) / 4, 0.1
    betas, cov_q, cov_s = [], [], []
    for _ in range(60):
        Xs, ys = _gauss_world(rng, 6000, mus, prior)
        Xt, yt = _gauss_world(rng, 3000, mus, prior)                      # no shift
        ps, pt = _posterior(Xs, mus, prior), _posterior(Xt, mus, prior)
        S, St = cp.score_matrix(ps, "lac"), cp.score_matrix(pt, "lac")
        thr, b = M.qtc_thresholds(cp.true_label_scores(S, ys), M.confidence(ps), M.confidence(pt), alpha)
        betas.append(b["qtc"])
        cov_q.append(np.mean(cp.true_label_scores(St, yt) <= thr["qtc"]))
    assert abs(np.mean(betas) - alpha) < 0.015, np.mean(betas)          # min() of two estimates: slightly < alpha
    assert np.mean(cov_q) >= 1 - alpha - 0.005
    # Harder target with LOWER confidence: classes pulled together, so points sit nearer the
    # decision boundaries. (With noisier inputs instead, this Gaussian model becomes MORE
    # confident on the target and QTC shrinks the sets - the overconfidence failure E9 studies.)
    for _ in range(30):
        Xs, ys = _gauss_world(rng, 6000, mus, prior)
        Xt, yt = _gauss_world(rng, 3000, mus * 0.6 + 0.32, prior)
        ps, pt = _posterior(Xs, mus, prior), _posterior(Xt, mus, prior)
        S, St = cp.score_matrix(ps, "lac"), cp.score_matrix(pt, "lac")
        thr, _ = M.qtc_thresholds(cp.true_label_scores(S, ys), M.confidence(ps), M.confidence(pt), alpha)
        st = cp.true_label_scores(St, yt)
        cov_q.append(np.mean(st <= thr["qtc"]))
        cov_s.append(np.mean(st <= cp.conformal_quantile(cp.true_label_scores(S, ys), alpha)))
    assert np.mean(cov_q[-30:]) > np.mean(cov_s) + 0.05, (np.mean(cov_q[-30:]), np.mean(cov_s))


def test_ecp_matches_paper_rule_and_contains_split_sets():
    rng = np.random.default_rng(5)
    p_cal = rng.dirichlet(np.ones(10) * 0.3, size=2000)
    y_cal = np.array([rng.choice(10, p=r) for r in p_cal])
    p_t = rng.dirichlet(np.ones(10) * 0.6, size=1500)
    alpha = 0.1
    q = cp.conformal_quantile(cp.true_label_scores(cp.score_matrix(p_cal, "lac"), y_cal), alpha)
    tau = 1 - q
    ent = -np.sum(p_t * np.log(p_t), axis=1)
    for power in (1, 2):
        f = max(1.0, np.quantile(ent, 0.9)) ** power
        assert math.isclose(M.ecp_factor(p_t, alpha, power), f)
        sets_paper = p_t * f >= tau - 1e-15
        sets_ours = cp.score_matrix(p_t, "lac") <= M.ecp_lac_threshold(q, f) + 1e-15
        assert np.array_equal(sets_paper, sets_ours)
        assert np.all(sets_ours >= (cp.score_matrix(p_t, "lac") <= q))     # never smaller than split CP
    assert M.ecp_factor(np.tile([[0.999, 0.001]], (50, 1)), 0.1) == 1.0  # max(1, u)


def test_margin_scores_and_hard_pseudo_calibration():
    rng = np.random.default_rng(6)
    p = rng.dirichlet(np.ones(6), size=300)
    S = M.margin_scores(p)
    L = np.log(p)
    for i in range(20):
        for k in range(6):
            assert math.isclose(S[i, k], np.max(np.delete(L[i], k)) - L[i, k], abs_tol=1e-12)
    q = M.pseudo_threshold(S, np.argmax(p, 1), 0.2)
    sizes = np.count_nonzero(S <= q, axis=1)
    assert sizes.max() <= 1                                             # hard pseudo-calibration: top-1 or empty


def test_source_tuned_reaches_target_level_without_shift():
    rng = np.random.default_rng(7)
    mus, prior, alpha = np.array([[0.0, 0.0], [1.2, 0.0], [0.0, 1.2], [1.2, 1.2]]), np.ones(4) / 4, 0.2
    covs = []
    for r in range(20):
        Xs, ys = _gauss_world(rng, 3000, mus, prior)
        Xt, yt = _gauss_world(rng, 3000, mus, prior)
        ps, pt = _posterior(Xs, mus, prior), _posterior(Xt, mus, prior)
        Ss, St = M.margin_scores(ps), M.margin_scores(pt)
        u, cov_src = M.source_tuned_u(Ss, ys, ps, alpha, np.random.default_rng(r))
        assert cov_src >= 1 - alpha
        rand = np.random.default_rng(100 + r).integers(0, 4, size=len(yt))
        q = M.pseudo_threshold(St, M.pseudo_labels(pt, M.entropy(pt), u, rand), alpha)
        covs.append(np.mean(cp.true_label_scores(St, yt) <= q))
    assert np.mean(covs) >= 1 - alpha - 0.02, np.mean(covs)


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
