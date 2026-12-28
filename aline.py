"""aline.py - ALine-CP (pre-registration 2, section 5; N3): agreement on the line (Baek et al. 2022) applied to
prediction sets. Set coverage plays the role of accuracy, and set agreement the role of agreement.

Sets at threshold t: C_i(x; t) = {y : p_i(y|x) >= t} for LAC, {y : APS score <= t} for APS (E4's random draws).
Grid: 400 values of t, log-spaced in [1e-5, 1] for LAC, evenly spaced in [0, 1] for APS.
For model i:
  1. c_S(i, t): the share of calibration-half points whose true label lies in C_i(x; t).
  2. g(j, k, t): for every ordered pair of distinct pool models, the share of points whose top-1 label under model
     k lies in C_j(x; t); on the calibration half (g_S) and on the adaptation half (g_T, no labels).
  3. At each t, the least-squares line probit(g_T) = a_t probit(g_S) + b_t over all pairs; shares clipped to
     [1e-4, 1 - 1e-4] first.
  4. c_hat_T(i, t) = Phi(a_t probit(c_S(i, t)) + b_t).
  5. The smallest sets whose predicted coverage reaches 1 - alpha: for LAC, where sets shrink as t grows, the largest
     t with c_hat_T >= 1 - alpha (the smallest t if none qualifies); for APS, where sets grow with t, the smallest
     such t (the largest t if none qualifies).
Choices fixed before run C5c (pre-registration 2, section 13): c_S is clipped like the other shares; where the
clipped probit(g_S) values of all pairs are equal (no spread), the line is a_t = 1, b_t = mean(probit g_T) -
mean(probit g_S).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

GRID_SIZE = 400
CLIP = 1e-4
SCORES = ("lac", "aps")


def grid(score: str) -> np.ndarray:
    if score == "lac":
        return np.logspace(-5.0, 0.0, GRID_SIZE)
    if score == "aps":
        return np.linspace(0.0, 1.0, GRID_SIZE)
    raise ValueError(score)


def in_set_counts(values, t, score: str) -> np.ndarray:
    """Number of points whose value puts the label in the set, at each t: p >= t (LAC) or APS score <= t.
    values (n,) -> (G,); values (n, c) -> (c, G), one row per column."""
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    one = v.ndim == 1
    v = np.sort(v.reshape(len(v), -1), axis=0)
    n = v.shape[0]
    out = np.empty((v.shape[1], len(t)), dtype=np.int64)
    for c in range(v.shape[1]):
        if score == "lac":
            out[c] = n - np.searchsorted(v[:, c], t, side="left")       # #(p >= t)
        elif score == "aps":
            out[c] = np.searchsorted(v[:, c], t, side="right")          # #(score <= t)
        else:
            raise ValueError(score)
    return out[0] if one else out


def shares(values, t, score: str) -> np.ndarray:
    v = np.asarray(values)
    return in_set_counts(v, t, score) / v.shape[0]


def probit(share) -> np.ndarray:
    return ndtri(np.clip(np.asarray(share, dtype=np.float64), CLIP, 1.0 - CLIP))


def fit_lines(g_src, g_tgt):
    """Least squares of probit(g_T) on probit(g_S) at each t, over the rows (pairs) of g_src, g_tgt (pairs, G).
    Returns a (G,), b (G,), r2 (G,; NaN where probit(g_T) has no spread) and flat (G,; no spread in probit(g_S))."""
    x, y = probit(g_src), probit(g_tgt)
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    dx, dy = x - xm, y - ym
    sxx, sxy, syy = (dx * dx).sum(axis=0), (dx * dy).sum(axis=0), (dy * dy).sum(axis=0)
    flat = np.ptp(x, axis=0) == 0
    a = np.where(flat, 1.0, sxy / np.where(flat, 1.0, sxx))
    b = np.where(flat, ym - xm, ym - a * xm)
    res = y - (a * x + b)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(np.ptp(y, axis=0) > 0, 1.0 - (res * res).sum(axis=0) / syy, np.nan)
    return a, b, r2, flat


def predict(c_src, a, b) -> np.ndarray:
    """c_hat_T = Phi(a probit(c_S) + b), elementwise over t (c_src (..., G))."""
    return ndtr(a * probit(c_src) + b)


def choose(c_hat, score: str, alpha: float) -> int:
    """Grid index of ALine-CP's threshold (step 5)."""
    ok = np.flatnonzero(np.asarray(c_hat) >= 1.0 - alpha)
    if score == "lac":
        return int(ok[-1]) if ok.size else 0
    if score == "aps":
        return int(ok[0]) if ok.size else len(c_hat) - 1
    raise ValueError(score)


def pair_shares(agree: dict, pool: list, idx, t, score: str):
    """g(j, k, t) for every ordered pair (j, k) of distinct pool models, on the points idx.
    agree[j]: (n, len(pool)) values of model j at the top-1 labels of the pool models (column = pool position).
    Returns (pairs, G) shares and the list of pairs (j, k)."""
    rows, pairs = [], []
    for j in pool:
        cnt = in_set_counts(agree[j][idx], t, score)                     # (len(pool), G)
        for kpos, k in enumerate(pool):
            if k != j:
                rows.append(cnt[kpos] / len(idx))
                pairs.append((j, k))
    return np.vstack(rows), pairs


def aline_trial(agree_src: dict, agree_tgt: dict, true_src: dict, pool: list, models: list, cal, ad, score: str,
                alpha: float):
    """One trial of ALine-CP for every model. agree_src[j] / agree_tgt[j]: source / target values of pool model j at
    the pool models' top-1 labels; true_src[i]: source values of model i at the true labels.
    Returns the lines {'a','b','r2','flat','t'} and, per model, (grid index, t, c_hat at t, c_S at t, c_S (G,))."""
    t = grid(score)
    g_src, _ = pair_shares(agree_src, pool, cal, t, score)
    g_tgt, _ = pair_shares(agree_tgt, pool, ad, t, score)
    a, b, r2, flat = fit_lines(g_src, g_tgt)
    out = {}
    for i in models:
        c_src = shares(true_src[i][cal], t, score)
        c_hat = predict(c_src, a, b)
        k = choose(c_hat, score, alpha)
        out[i] = (k, float(t[k]), float(c_hat[k]), float(c_src[k]), c_src)
    return {"a": a, "b": b, "r2": r2, "flat": flat, "t": t}, out
