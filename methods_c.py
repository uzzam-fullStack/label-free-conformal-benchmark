"""methods_c.py - the methods added by pre-registration 2 (section 5), next to methods.py (E4, unchanged).

SFCP      Angelman et al., COPA 2025 (PMLR 266): split conformal prediction calibrated on the unlabelled
          target adaptation half, with the model's top-1 prediction as the label; no filtering.
LS-CP     Podkopaev & Ramdas, UAI 2021: weighted conformal prediction for label shift. Calibration point i
          has weight w(y_i) and candidate label y has weight w(y), w(k) = pi_T(k) / pi_S(k).
          pi_S = class shares of the calibration half; pi_T = the EM estimate of Saerens, Latinne & Decaestecker
          (2002) on the adaptation half, started at pi_S, stopped when the largest change is below 1e-8 or
          after 1,000 iterations; w clipped to [1e-3, 1e3].
Mondrian  Vovk (2013): one conformal quantile per class from the calibration half (E4's quantile rule
          within each class; +inf when a class has too few points). Not adaptive: the label-shift reference.

Thresholds of LS-CP and Mondrian depend only on the candidate label: label y is in the set of x iff
S[x, y] <= q[y]. Everything follows the conventions of cpshift.py.
"""
from __future__ import annotations

import math

import numpy as np

import cpshift as cp
import methods as M

EM_TOL = 1e-8
EM_MAX_ITER = 1000
W_CLIP = (1e-3, 1e3)


# --------------------------------------------------------------------------------- SFCP
def sfcp_threshold(S_adapt, top_adapt, alpha: float) -> float:
    """Conformal quantile of the adaptation-half scores at the top-1 labels (same rule as split CP)."""
    return cp.conformal_quantile(cp.true_label_scores(S_adapt, top_adapt), alpha)


# ----------------------------------------------------------------------------- Mondrian
def mondrian_thresholds(cal_scores, y_cal, K: int, alpha: float) -> np.ndarray:
    """Per-class conformal quantiles q[k]: the ceil((n_k+1)(1-alpha))-th smallest calibration score of class k,
    +inf when that index exceeds n_k (cpshift.conformal_quantile's rule within each class, vectorized)."""
    s = np.asarray(cal_scores, dtype=np.float64)
    y = np.asarray(y_cal, dtype=np.int64)
    order = np.lexsort((s, y))                            # by class, then score
    ss = s[order]
    n = np.bincount(y, minlength=K)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    kidx = np.array([cp.k_index(int(nk), alpha) for nk in n]) if K <= 64 else \
        np.ceil((n + 1) * (1.0 - alpha) - 1e-9).astype(np.int64)        # = cp.k_index, vectorized
    q = np.full(K, math.inf)
    ok = (n > 0) & (kidx >= 1) & (kidx <= n)
    q[ok] = ss[start[ok] + kidx[ok] - 1]
    q[(n > 0) & (kidx < 1)] = -math.inf
    return q


# -------------------------------------------------------------------------------- LS-CP
def class_shares(y, K: int) -> np.ndarray:
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=K).astype(np.float64) / len(y)


def em_label_shift(P_adapt, pi_s, tol: float = EM_TOL, max_iter: int = EM_MAX_ITER):
    """EM estimate of the target class shares (Saerens et al. 2002) from unlabelled predictions.

    One step: pi_new(k) = mean_i [ P_ik r_k / sum_j P_ij r_j ],  r = pi / pi_s, started at pi = pi_s.
    Classes absent from the calibration half (pi_s = 0) cannot be re-weighted: their ratio is fixed at 1
    and their estimate at 0. Returns (pi_t, iterations, converged)."""
    P = np.asarray(P_adapt, dtype=np.float64)
    pi_s = np.asarray(pi_s, dtype=np.float64)
    act = pi_s > 0
    pi = pi_s.copy()
    r = np.ones_like(pi)
    for it in range(1, max_iter + 1):
        r[act] = pi[act] / pi_s[act]
        d = P @ r                                          # sum_j P_ij r_j
        d = np.where(d > 0, d, np.finfo(float).tiny)
        new = r * (P.T @ (1.0 / d)) / P.shape[0]
        new[~act] = 0.0
        tot = new.sum()
        if tot > 0:
            new /= tot
        change = float(np.max(np.abs(new - pi)))
        pi = new
        if change < tol:
            return pi, it, True
    return pi, max_iter, False


def label_shift_weights(pi_t, pi_s, clip=W_CLIP) -> np.ndarray:
    """w(k) = pi_T(k) / pi_S(k), clipped; 1 for classes absent from the calibration half."""
    pi_t, pi_s = np.asarray(pi_t, dtype=np.float64), np.asarray(pi_s, dtype=np.float64)
    w = np.ones_like(pi_s)
    act = pi_s > 0
    w[act] = pi_t[act] / pi_s[act]
    return np.clip(w, *clip)


def lscp_thresholds(cal_scores, y_cal, w, alpha: float) -> np.ndarray:
    """Per-label thresholds q[y] of weighted split CP with label weights (Podkopaev & Ramdas 2021):
    the (1-alpha)-quantile of sum_i w(y_i) delta(s_i) + w(y) delta(+inf), normalized."""
    w = np.asarray(w, dtype=np.float64)
    return M.weighted_thresholds(cal_scores, w[np.asarray(y_cal, dtype=np.int64)], w, alpha)


# ------------------------------------------------------------------------- temperature
def temper(P, T: float) -> np.ndarray:
    """softmax(log P / T): the predictions with the logits divided by T (log-probabilities give the same
    result as logits). Top-1 labels do not change; zero probabilities stay zero."""
    P = np.asarray(P, dtype=np.float64)
    if T == 1:
        return P.copy()
    with np.errstate(divide="ignore"):
        L = np.log(P) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)
