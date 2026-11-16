"""methods.py - label-free recalibration of split conformal prediction under distribution shift.

Each method uses labelled source calibration data plus unlabelled target data. Everything
works on predicted probabilities (n, K); nonconformity scores and quantiles follow
cpshift.py (label k is in the set iff S[i, k] <= threshold).

QTC   Yilmaz & Heckel, "Test-time recalibration of conformal predictors under distribution
      shift based on unlabeled examples", arXiv:2210.04166 (eqs. 5-9).
      Confidence c(x) = max_k p_k(x) and q(D, c) = inf{p : mean_D 1{c(x) < p} >= c}.
        QTC-T  beta_T = mean_{x in D_P} 1{c(x) < q(D_Q, alpha)}
        QTC-S  beta_S = 1 - mean_{x in D_Q} 1{c(x) < q(D_P, 1 - alpha)}
        QTC    beta   = min(beta_T, beta_S)
      Split conformal on the source calibration scores is then run at miscoverage beta.

ECP   Kasa, Zhang, Yang & Taylor, "Adapting prediction sets to distribution shifts without
      labels", arXiv:2406.01416 (eqs. 2-4). Score = softmax probability of a label.
        tau = split-conformal threshold on source probabilities (LAC)
        u   = (1 - alpha)-quantile of the predictive entropies of the unlabelled target set
        C(x) = {y : p_y(x) * f(u) >= tau},  f(u) = max(1, u) ** power
      power 1 = ECP_1 (the paper's eq. 4); power 2 = ECP_2, the paper's "quadratic" variant,
      whose exact formula is not stated in the paper (max(1, u)^2 is our reading).

Pseudo-calibration  Siahkali, Verma & Gupta, "Coverage guarantees for pseudo-calibrated
      conformal prediction under distribution shift", arXiv:2602.14913.
      Score = negative logit margin s(x, y) = -(M_y - max_{k != y} M_k); log-probabilities
      give the same margins as logits. The threshold is the split-conformal quantile of the
      scores of the target points at pseudo-labels:
        hard          pseudo-label = argmax
        source-tuned  pseudo-label = argmax if entropy H(x) <= u, else uniform over the K
                      classes; u = the largest grid value whose coverage on labelled source
                      data is >= 1 - alpha (Algorithm 1).

Weighted CP  Tibshirani, Barber, Candes & Ramdas, "Conformal prediction under covariate
      shift", NeurIPS 2019. Threshold for a test point x = the (1 - alpha)-quantile of
      sum_i p_i delta(s_i) + p_x delta(+inf), p_i = w(x_i) / (sum_j w(x_j) + w(x)),
      p_x = w(x) / (...), with likelihood ratio w = dQ/dP from an oracle or a classifier.
"""
from __future__ import annotations

import math

import numpy as np

import cpshift as cp


# ----------------------------------------------------------------------------- shared
def confidence(probs) -> np.ndarray:
    return np.asarray(probs, dtype=np.float64).max(axis=1)


def entropy(probs) -> np.ndarray:
    """Predictive entropy in nats; 0 * log 0 = 0."""
    p = np.asarray(probs, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)


# -------------------------------------------------------------------------------- QTC
def qtc_quantile(values, c: float) -> float:
    """q(D, c) = inf{p : mean(values < p) >= c} (QTC eq. 5) = the ceil(c n)-th smallest value."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    k = int(math.ceil(c * v.size - 1e-9))
    if k <= 0:
        return -math.inf
    if k > v.size:
        return math.inf
    return float(v[k - 1])


def qtc_betas(conf_src, conf_tgt, alpha: float) -> dict:
    """Estimated target miscoverage levels of QTC-T, QTC-S and QTC (eqs. 6-8)."""
    conf_src, conf_tgt = np.asarray(conf_src), np.asarray(conf_tgt)
    b_t = float(np.mean(conf_src < qtc_quantile(conf_tgt, alpha)))
    b_s = float(1.0 - np.mean(conf_tgt < qtc_quantile(conf_src, 1.0 - alpha)))
    return {"qtc_t": b_t, "qtc_s": b_s, "qtc": min(b_t, b_s)}


def qtc_thresholds(cal_scores, conf_src, conf_tgt, alpha: float) -> dict:
    """Thresholds (in the score's own units) for QTC-T, QTC-S and QTC (eq. 9)."""
    betas = qtc_betas(conf_src, conf_tgt, alpha)
    return {name: cp.conformal_quantile(cal_scores, beta) for name, beta in betas.items()}, betas


# -------------------------------------------------------------------------------- ECP
def ecp_factor(probs_tgt, alpha: float, power: int = 1, ent=None) -> float:
    """ent: the target entropies, if already computed (same result, faster)."""
    u = float(np.quantile(entropy(probs_tgt) if ent is None else ent, 1.0 - alpha))
    return max(1.0, u) ** power


def ecp_lac_threshold(qhat_lac: float, factor: float) -> float:
    """ECP rule p * f >= tau, tau = 1 - qhat_lac, written as a LAC threshold on 1 - p."""
    if not np.isfinite(qhat_lac):
        return qhat_lac
    tau = 1.0 - qhat_lac
    return 1.0 - tau / factor


# ------------------------------------------------------------------ pseudo-calibration
def margin_scores(probs, eps: float = 1e-12) -> np.ndarray:
    """All-label negative-margin scores S[i, k] = max_{j != k} M_ij - M_ik, M = log p."""
    M = np.log(np.clip(np.asarray(probs, dtype=np.float64), eps, None))
    n = M.shape[0]
    top = np.argmax(M, axis=1)
    part = -np.partition(-M, 1, axis=1)
    other = np.repeat(part[:, :1], M.shape[1], axis=1)            # max over others = top value ...
    other[np.arange(n), top] = part[:, 1]                          # ... except for the top label
    return other - M


def pseudo_labels(probs, ent, u: float, rand_labels, top=None) -> np.ndarray:
    """Argmax where entropy <= u, else the pre-drawn uniform random label.
    top: the argmax labels, if already computed (same result, faster)."""
    return np.where(ent <= u, np.argmax(probs, axis=1) if top is None else top, rand_labels)


def pseudo_threshold(S, labels, alpha: float) -> float:
    return cp.conformal_quantile(cp.true_label_scores(S, labels), alpha)


def source_tuned_u(S_src, y_src, probs_src, alpha: float, rng, grid_size: int = 101, ent=None,
                   top=None) -> tuple[float, float]:
    """Algorithm 1: largest u on a grid whose pseudo-calibrated coverage on labelled source data
    is >= 1 - alpha. Returns (u, source coverage at u). ent, top: source entropies and argmax
    labels, if already computed (same result, faster)."""
    ent = entropy(probs_src) if ent is None else ent
    top = np.argmax(probs_src, axis=1) if top is None else top
    rand = rng.integers(0, probs_src.shape[1], size=len(ent))
    s_true = cp.true_label_scores(S_src, y_src)
    grid = np.unique(np.quantile(ent, np.linspace(0.0, 1.0, grid_size)))
    best_u, best_cov = float(grid[0]), None
    for u in grid:                                                 # increasing u = fewer random labels
        q = pseudo_threshold(S_src, pseudo_labels(probs_src, ent, u, rand, top), alpha)
        cov = float(np.mean(s_true <= q))
        if cov >= 1.0 - alpha:
            best_u, best_cov = float(u), cov
    if best_cov is None:
        q = pseudo_threshold(S_src, pseudo_labels(probs_src, ent, best_u, rand, top), alpha)
        best_cov = float(np.mean(s_true <= q))
    return best_u, best_cov


# --------------------------------------------------------------------------- weighted CP
def weighted_thresholds(cal_scores, w_cal, w_test, alpha: float) -> np.ndarray:
    """Per-test-point thresholds of weighted split conformal prediction."""
    s = np.asarray(cal_scores, dtype=np.float64)
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    cw = np.cumsum(np.asarray(w_cal, dtype=np.float64)[order])
    W = cw[-1]
    w_test = np.asarray(w_test, dtype=np.float64)
    need = (1.0 - alpha) * (W + w_test) * (1.0 - 1e-12)               # guard against round-off
    idx = np.searchsorted(cw, need, side="left")
    return np.where(idx < s_sorted.size, s_sorted[np.minimum(idx, s_sorted.size - 1)], np.inf)


def domain_classifier_weights(X_src, X_tgt, X_eval_list, C: float = 1.0, clip=(1e-3, 1e3), seed: int = 0):
    """Likelihood ratios w = dQ/dP from a logistic-regression domain classifier trained on
    (X_src -> 0, X_tgt -> 1): w(x) = [P(1|x) / P(0|x)] * (n_src / n_tgt), clipped."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([X_src, X_tgt])
    d = np.r_[np.zeros(len(X_src)), np.ones(len(X_tgt))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
    clf.fit(X, d)
    ratio = len(X_src) / len(X_tgt)
    out = []
    for Xe in X_eval_list:
        pr = np.clip(clf.predict_proba(Xe)[:, 1], 1e-12, 1 - 1e-12)
        out.append(np.clip(pr / (1 - pr) * ratio, *clip))
    return out
