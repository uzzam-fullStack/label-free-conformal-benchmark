"""cpshift.py - split conformal prediction core for the label-free recalibration stress test.

Every experiment (E1-E14) imports this file, so it is small, depends only on
numpy + scipy, and is unit-tested against brute-force reference code
(test_cpshift.py).

Conventions
-----------
probs  (n, K) predicted class probabilities; rows sum to 1.
S      (n, K) nonconformity scores. S[i, k] is the score of label k for example i;
       larger = less plausible. Label k is in the prediction set iff S[i, k] <= qhat.
qhat   the ceil((n+1)(1-alpha))-th smallest calibration score, or +inf when that
       index exceeds n (standard split conformal prediction).

Scores
------
lac    S = 1 - p_k                                         (Sadinle et al., 2019)
aps    S = (sum of probs ranked above k) + u * p_k         (Romano et al., 2020)
raps   S = aps + lam * max(0, rank_k - k_reg), rank 1-based (Angelopoulos et al., 2021)
u ~ Uniform(0, 1), one draw per example shared by all its labels. u=None gives the
non-randomized versions (u = 1). Ties in probs are broken by label index.

Finite-sample theory used by E1
-------------------------------
For a fixed pool of N = n + m examples with distinct scores, split at random into n
calibration and m test points, the number of covered test points is exactly
BetaBinomial(m, a=k, b=n+1-k) with k = ceil((n+1)(1-alpha)). Hence
    E[coverage]  = k / (n+1)
    SD[coverage] = sqrt(k (n+1-k) (N+1) / ((n+1)^2 (n+2) m)).
This holds whatever the model or data, so E1 checks the code, the cache files and the
effect of tied scores (ties can only push coverage up).

Cache schema (one .npz per dataset x model, written by the R-runs)
------------------------------------------------------------------
probs_holdout (N_h, K)  source holdout = calibration pool (same distribution as training)
y_holdout     (N_h,)
probs_target  (N_t, K)  shifted target data; several targets as probs_target_<name>
y_target      (N_t,)
meta          JSON string: dataset, model, class_names, seed, accuracies, versions ...
Image caches store logits_<split> (float16) instead of probs_<split>; load_cache turns
them into probabilities with a float64 softmax.
"""
from __future__ import annotations

import json
import math
import os
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

SCORES = ("lac", "aps", "raps")
RANDOMIZED = {"lac": False, "aps": True, "raps": True}


# ----------------------------------------------------------------------------- utils
def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from strings/ints (does not depend on PYTHONHASHSEED)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0xFFFFFFFF


def check_probs(probs, tol: float = 1e-3) -> np.ndarray:
    """Validate a probability matrix and return it as float64 with rows renormalized.

    Renormalizing removes float32 round-off (row sums like 0.9999999) so that APS
    cumulative sums are exact; it is applied identically to every row and split.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f"probs must be (n, K>=2), got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs contain NaN or inf")
    if p.min() < -1e-7:
        raise ValueError(f"probs contain negative values (min {p.min():.3g})")
    p = np.clip(p, 0.0, None)
    s = p.sum(axis=1)
    worst = float(np.max(np.abs(s - 1.0)))
    if worst > tol:
        raise ValueError(f"rows of probs do not sum to 1 (max deviation {worst:.3g}); "
                         "did you save logits instead of probabilities?")
    return p / s[:, None]


# ---------------------------------------------------------------------------- scores
def score_matrix(probs, score: str = "aps", u=None, lam: float = 0.01, k_reg: int = 1) -> np.ndarray:
    """All-label nonconformity score matrix S (n, K) in the original label order."""
    p = np.asarray(probs, dtype=np.float64)
    n, K = p.shape
    if score == "lac":
        return 1.0 - p
    if score not in ("aps", "raps"):
        raise ValueError(f"unknown score {score!r}; choose from {SCORES}")
    order = np.argsort(-p, axis=1, kind="stable")              # rank 0 = most likely label
    p_sorted = np.take_along_axis(p, order, axis=1)
    above = np.zeros_like(p_sorted)                            # mass of labels ranked above
    np.cumsum(p_sorted[:, :-1], axis=1, out=above[:, 1:])
    if u is None:
        s_sorted = above + p_sorted
    else:
        u = np.asarray(u, dtype=np.float64).reshape(-1)
        if u.shape[0] != n:
            raise ValueError("u must have one entry per example")
        s_sorted = above + u[:, None] * p_sorted
    if score == "raps":
        rank1 = np.arange(1, K + 1, dtype=np.float64)
        s_sorted = s_sorted + lam * np.maximum(rank1 - k_reg, 0.0)[None, :]
    S = np.empty_like(s_sorted)
    np.put_along_axis(S, order, s_sorted, axis=1)
    return S


def true_label_scores(S, y) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    return np.asarray(S)[np.arange(len(y)), y]


# ------------------------------------------------------------------------- calibrate
def k_index(n: int, alpha: float) -> int:
    """1-based order-statistic index ceil((n+1)(1-alpha)); the tiny epsilon guards
    against float round-off such as 100 * 0.95 = 94.99999999999999."""
    return int(math.ceil((n + 1) * (1.0 - alpha) - 1e-9))


def conformal_quantile(cal_scores, alpha: float) -> float:
    s = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    n = s.size
    k = k_index(n, alpha)
    if k > n:
        return math.inf
    if k < 1:                        # alpha >= 1 (possible for estimated levels): empty sets
        return -math.inf
    return float(np.partition(s, k - 1)[k - 1])


def prediction_sets(S, qhat: float) -> np.ndarray:
    """Boolean (n, K) membership matrix."""
    return np.asarray(S) <= qhat


# ---------------------------------------------------------------------------- theory
def coverage_theory(n_cal: int, n_test: int, alpha: float) -> dict:
    """Exact mean / SD of split-conformal test coverage for random splits of a pool with
    distinct scores (see module docstring). a, b are the beta-binomial parameters."""
    k = k_index(n_cal, alpha)
    if k > n_cal:
        return {"mean": 1.0, "sd": 0.0, "a": None, "b": None}
    a, b = k, n_cal + 1 - k
    var = a * b * (n_cal + 1 + n_test) / ((n_cal + 1) ** 2 * (n_cal + 2) * n_test)
    return {"mean": a / (n_cal + 1), "sd": math.sqrt(var), "a": a, "b": b}


def coverage_theory_quantiles(n_cal: int, n_test: int, alpha: float, qs=(0.05, 0.95)) -> np.ndarray:
    th = coverage_theory(n_cal, n_test, alpha)
    if th["a"] is None:
        return np.ones(len(qs))
    return stats.betabinom.ppf(np.asarray(qs), n_test, th["a"], th["b"]) / n_test


def null_sd_band(n_cal: int, n_test: int, alpha: float, n_trials: int,
                 sims: int = 20000, seed: int = 0, probs=(0.0005, 0.9995)) -> np.ndarray:
    """Monte Carlo band for the SD of `n_trials` split coverages under the exact null."""
    th = coverage_theory(n_cal, n_test, alpha)
    if th["a"] is None:
        return np.zeros(len(probs))
    rng = np.random.default_rng(seed)
    cov = stats.betabinom.rvs(n_test, th["a"], th["b"], size=(sims, n_trials), random_state=rng) / n_test
    return np.quantile(cov.std(axis=1, ddof=1), probs)


# ---------------------------------------------------------------------------- trials
def make_splits(N: int, n_trials: int, seed: int) -> np.ndarray:
    """(n_trials, N) array of random permutations; first n_cal entries of a row = calibration."""
    rng = np.random.default_rng(seed)
    dtype = np.int32 if N < 2**31 else np.int64
    return np.stack([rng.permutation(N).astype(dtype) for _ in range(n_trials)])


def split_conformal_trials(S, y, alpha: float, n_cal: int, perms) -> dict:
    """Run split conformal on many random cal/test splits of one pool.

    Returns per-trial arrays: coverage, mean_size, empty_frac, qhat and ties_at_q
    (number of *other* pool points whose true-label score equals qhat; 0 means the
    exact beta-binomial theory applies).
    """
    S = np.asarray(S, dtype=np.float64)
    N = S.shape[0]
    s_true = true_label_scores(S, y)
    perms = np.asarray(perms)
    if not 0 < n_cal < N:
        raise ValueError("need 0 < n_cal < N")
    R = perms.shape[0]
    out = {k: np.empty(R) for k in ("coverage", "mean_size", "empty_frac", "qhat", "ties_at_q")}
    for r in range(R):
        cal, test = perms[r, :n_cal], perms[r, n_cal:]
        q = conformal_quantile(s_true[cal], alpha)
        sizes = np.count_nonzero(S <= q, axis=1)            # whole pool: avoids copying S[test]
        st = sizes[test]
        out["coverage"][r] = np.mean(s_true[test] <= q)
        out["mean_size"][r] = st.mean()
        out["empty_frac"][r] = np.mean(st == 0)
        out["qhat"][r] = q
        out["ties_at_q"][r] = np.count_nonzero(s_true == q) - 1 if np.isfinite(q) else 0
    return out


# ---------------------------------------------------------------------------- caches
def save_cache(path, meta: dict, **arrays) -> None:
    """Atomic .npz write (a crash mid-write never leaves a half file that looks finished)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), **arrays)
    os.replace(tmp, path)


def softmax(logits) -> np.ndarray:
    """Row-wise softmax in float64 (logits may be stored as float16)."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=1, keepdims=True)
    return x


def load_cache(path, check: bool = True) -> dict:
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d["meta"])) if "meta" in d else {}
    for lk in [k for k in d if k.startswith("logits_")]:   # image caches store float16 logits
        pk = "probs_" + lk[len("logits_"):]
        if pk not in d:
            d[pk] = softmax(d[lk])
    for pk in [k for k in d if k.startswith("probs_")]:     # holdout, val, target, target_<name>
        yk = "y_" + pk[len("probs_"):]
        if yk not in d:
            raise ValueError(f"{path}: {pk} has no matching {yk}")
        if check:
            d[pk] = check_probs(d[pk])
        d[yk] = d[yk].astype(np.int64)
        if d[pk].shape[0] != d[yk].shape[0]:
            raise ValueError(f"{path}: {pk} and {yk} have different lengths")
        if d[yk].min() < 0 or d[yk].max() >= d[pk].shape[1]:
            raise ValueError(f"{path}: labels in {yk} outside 0..K-1")
    return d


def target_names(cache: dict) -> list[str]:
    """Target sets stored in a cache: 'probs_target' -> 'target', 'probs_target_sketch' -> 'sketch'."""
    names = [k[len("probs_"):] for k in cache if k.startswith("probs_target")]
    return sorted(n if n == "target" else n[len("target_"):] for n in names)


def target_arrays(cache: dict, name: str):
    key = "target" if name == "target" else f"target_{name}"
    return cache[f"probs_{key}"], cache[f"y_{key}"]


def class_coverage(covered, y, K: int) -> np.ndarray:
    """Per-class coverage (NaN for classes absent from y)."""
    y = np.asarray(y, dtype=np.int64)
    n = np.bincount(y, minlength=K).astype(float)
    hits = np.bincount(y, weights=np.asarray(covered, dtype=float), minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, hits / np.maximum(n, 1), np.nan)


def holm(pvals) -> np.ndarray:
    """Holm-adjusted p-values (valid under any dependence)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    M = len(p)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (M - np.arange(M)) * p[order]))
    out = np.empty(M)
    out[order] = adj_sorted
    return out


def exact_shift_test(n_cal: int, n_target: int, n_covered: int, alpha: float) -> dict:
    """Exact test of 'target exchangeable with calibration data' from the number of covered
    target points, calibrating on all n_cal points: under the null it is
    BetaBinomial(n_target, k, n_cal+1-k)."""
    th = coverage_theory(n_cal, n_target, alpha)
    if th["a"] is None:
        return {"p_under": 1.0, "p_over": 1.0, "p_two": 1.0, "null_lo": 1.0, "null_hi": 1.0,
                "theory_mean": 1.0}
    a, b = th["a"], th["b"]
    p_under = float(stats.betabinom.cdf(n_covered, n_target, a, b))
    p_over = float(stats.betabinom.sf(n_covered - 1, n_target, a, b))
    lo, hi = stats.betabinom.ppf([0.025, 0.975], n_target, a, b) / n_target
    return {"p_under": p_under, "p_over": p_over, "p_two": min(1.0, 2 * min(p_under, p_over)),
            "null_lo": float(lo), "null_hi": float(hi), "theory_mean": th["mean"]}
