"""conf_ot.py - Conf-OT: Correia & Louizos, "Non-exchangeable conformal prediction with optimal transport: tackling
distribution shifts with unlabeled data", NeurIPS 2025 (arXiv:2507.10425 v2). No public code exists, so this is our
implementation of the paper, as pre-registration 2 allows; it enters confirmatory tests only if it passes its
reproduction gate (run C4c).

What the paper fixes (section and equation numbers of v2):
  * score: LAC, s(x, y) = 1 - p(y | x) (appendix C.1);
  * free-form weights: one unnormalized weight per calibration point, drawn from U(0, 1) and kept in log space
    (C.2); during optimization the weights are a softmax of the log-weights (section 4, Algorithm 1);
  * objective: the weighted-CDF bound (7), evaluated by numerical integration on K equally spaced points of [0, 1]
    (26), with the calibration CDF and the KDE weighted by w (Remark A.1, "we can replace s#P_n with s#P_n^w");
  * (7) = 1/2 * int p_w(s) ( |F_w(s) - F_up(s)| + |F_w(s) - F_down(s)| + F_down(s) - F_up(s) ) ds; the last term
    has no absolute value in (7);
  * density: Gaussian KDE on the n calibration scores, reflected at 0 and 1 [20], bandwidth by Scott's rule times
    0.1 (C, "Computing the bounds");
  * auxiliary distributions from the m unlabelled target points: (min, max), eq. (9): the smallest and the largest
    score of each point; (f, U), eq. (10): the score of one label drawn from the model's own probabilities (f, the
    lower one) and of one label drawn uniformly (U, the upper one);
  * Adam, learning rate 1e-3, betas (0.9, 0.999), all weights in every step; 1,000 / 3,000 / 5,000 steps for
    ImageNet-C severity 1 / 3 / 5 (C.4.2); 1,000 steps on iWildCam (C.4.2-C.4.3);
  * the test point gets unnormalized weight 1: w_i = w~_i / (1 + sum_j w~_j), and the threshold is the 1 - alpha
    quantile of sum_i w_i delta_{s_i} + w_{n+1} delta_{+inf} (C.1.1, Algorithm 2).

What the paper leaves open, fixed here before any Conf-OT result (pre-registration 2, section 13):
  * K = 1,000 grid points, np.linspace(0, 1, K);
  * Scott's rule as h = 0.1 * sd(s, ddof=1) * n^(-1/5) on the n calibration scores, computed once; the KDE's
    mixture weights are the current w in every step;
  * the auxiliary samples are drawn once per optimization (the paper sorts them "only once during optimization");
  * Adam's epsilon 1e-8 (PyTorch's default; the paper used PyTorch);
  * steps for ImageNet-C severities 2 and 4: 2,000 and 4,000; 1,000 for every other dataset;
  * the derivative of |.| at 0 is 0, as in PyTorch.
Three other readings are kept as exploratory variants: the bandwidth from Scott's rule on the weighted sample
(weighted SD, effective sample size 1 / sum w^2, as scipy.stats.gaussian_kde with weights), recomputed in every step
and differentiated; the auxiliary samples redrawn in every step; and the weighted density used in the bound but not
differentiated (the weights then move only through the CDF terms).

Gradients are analytic (float64) and are checked against finite differences and a brute-force objective in
test_conf_ot.py.
"""
from __future__ import annotations

import math

import numpy as np

import methods as M

GRID = 1000
BW_FACTOR = 0.1
LR = 1e-3
BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
STEPS_IMAGENET_C = {1: 1000, 2: 2000, 3: 3000, 4: 4000, 5: 5000}
STEPS_OTHER = 1000
_SQRT2PI = math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------------------------ auxiliary target distributions
def aux_scores(P_adapt, kind: str, rng) -> tuple[np.ndarray, np.ndarray]:
    """LAC scores of the two auxiliary distributions (lower, upper) from unlabelled target probabilities (m, K).

    "minmax": lower = smallest score of each point (1 - max p), upper = largest (1 - min p)          (eq. 9)
    "fU":     lower = score of a label drawn from the point's own probabilities, upper = score of a uniformly
              drawn label (eq. 10). Draws: rng.integers for the uniform labels first, then rng.random for f."""
    P = np.asarray(P_adapt, dtype=np.float64)
    m, K = P.shape
    if kind == "minmax":
        return 1.0 - P.max(axis=1), 1.0 - P.min(axis=1)
    if kind != "fU":
        raise ValueError(f"unknown auxiliary construction {kind!r}")
    j_u = rng.integers(0, K, size=m)
    u = rng.random(m)
    cdf = np.cumsum(P, axis=1)
    j_f = np.minimum((cdf < (u * cdf[:, -1])[:, None]).sum(axis=1), K - 1)   # inverse CDF of the row
    rows = np.arange(m)
    return 1.0 - P[rows, j_f], 1.0 - P[rows, j_u]


def ecdf_on_grid(samples, grid) -> np.ndarray:
    """F(g) = share of samples <= g at every grid point."""
    s = np.sort(np.asarray(samples, dtype=np.float64))
    return np.searchsorted(s, grid, side="right") / s.size


# ------------------------------------------------------------------------------------------------------- KDE
def scott_bandwidth(s) -> float:
    s = np.asarray(s, dtype=np.float64)
    sd = float(np.std(s, ddof=1))
    if not sd > 0:
        raise ValueError("calibration scores are all equal: the KDE bandwidth is 0")
    return BW_FACTOR * sd * s.size ** (-0.2)


def weighted_scott_bandwidth(s, w) -> float:
    """Scott's rule on a weighted sample, as scipy.stats.gaussian_kde: n_eff = 1 / sum w^2, weighted variance
    sum w (s - mu)^2 / (1 - sum w^2); times BW_FACTOR."""
    S2 = float(np.dot(w, w))
    mu = float(np.dot(w, s))
    var = float(np.dot(w, (s - mu) ** 2)) / (1.0 - S2)
    return BW_FACTOR * math.sqrt(var) * S2 ** 0.2


def _reflected_kernel(grid, s, h):
    """Phi[k, i] = KDE kernel of point i at grid point k, reflected at 0 and 1; also d Phi / d h."""
    g = grid[:, None]
    Phi = np.zeros((grid.size, s.size))
    dPhi = np.zeros_like(Phi)
    for d in (g - s[None, :], g + s[None, :], 2.0 - g - s[None, :]):
        z = d / h
        phi = np.exp(-0.5 * z * z) / (h * _SQRT2PI)
        Phi += phi
        dPhi += phi * (z * z - 1.0) / h
    return Phi, dPhi


# -------------------------------------------------------------------------------------------------- objective
class Objective:
    """The weighted-CDF bound (7) as estimated by (26), as a function of the normalized weights w."""

    def __init__(self, cal_scores, lo, hi, grid_size: int = GRID, bandwidth: str = "fixed",
                 density_grad: bool = True):
        self.s = np.asarray(cal_scores, dtype=np.float64)
        self.density_grad = density_grad
        self.grid = np.linspace(0.0, 1.0, grid_size)
        self.K = grid_size
        self.A = (self.s[None, :] <= self.grid[:, None]).astype(np.float64)    # F_w = A @ w
        self.bandwidth = bandwidth
        if bandwidth == "fixed":
            self.h = scott_bandwidth(self.s)
            self.Phi, _ = _reflected_kernel(self.grid, self.s, self.h)
        elif bandwidth != "weighted":
            raise ValueError(f"unknown bandwidth rule {bandwidth!r}")
        self.set_aux(lo, hi)

    def set_aux(self, lo, hi) -> None:
        self.F_lo = ecdf_on_grid(lo, self.grid)
        self.F_hi = ecdf_on_grid(hi, self.grid)

    def value_grad(self, w):
        """Bound value and its gradient with respect to w (w treated as a free vector)."""
        w = np.asarray(w, dtype=np.float64)
        if self.bandwidth == "fixed":
            Phi, dPhi, h = self.Phi, None, self.h
        else:
            h = weighted_scott_bandwidth(self.s, w)
            Phi, dPhi = _reflected_kernel(self.grid, self.s, h)
        p = Phi @ w
        F = self.A @ w
        a, b = F - self.F_hi, F - self.F_lo
        T = np.abs(a) + np.abs(b) + (self.F_lo - self.F_hi)
        c = 0.5 / self.K
        val = c * float(np.dot(p, T))
        grad = c * (self.A.T @ (p * (np.sign(a) + np.sign(b))))
        if self.density_grad:
            grad = grad + c * (Phi.T @ T)
        if dPhi is not None and self.density_grad:                                               # through the weighted bandwidth
            dL_dh = c * float(T @ (dPhi @ w))
            S2 = float(np.dot(w, w))
            mu = float(np.dot(w, self.s))
            V = float(np.dot(w, (self.s - mu) ** 2))
            var = V / (1.0 - S2)
            sd = math.sqrt(var)
            dvar = (self.s - mu) ** 2 / (1.0 - S2) + V * 2.0 * w / (1.0 - S2) ** 2
            dh = BW_FACTOR * (0.5 / sd * dvar * S2 ** 0.2 + sd * 0.2 * S2 ** (-0.8) * 2.0 * w)
            grad = grad + dL_dh * dh
        return val, grad


def softmax(theta) -> np.ndarray:
    z = np.exp(theta - theta.max())
    return z / z.sum()


# ------------------------------------------------------------------------------------------------ optimization
def fit_log_weights(cal_scores, lo, hi, steps: int, rng, *, grid_size: int = GRID, bandwidth: str = "fixed",
                    redraw=None, density_grad: bool = True, lr: float = LR) -> dict:
    """Free-form Conf-OT weights. Starts at log(u), u ~ U(0, 1) from rng; Adam on the bound of the softmax weights.
    redraw: None, or a function () -> (lo, hi) called before every step (the exploratory 'redraw' reading)."""
    s = np.asarray(cal_scores, dtype=np.float64)
    theta = np.log(rng.random(s.size))
    obj = Objective(s, lo, hi, grid_size=grid_size, bandwidth=bandwidth, density_grad=density_grad)
    b1, b2 = BETAS
    mom = np.zeros_like(theta)
    vel = np.zeros_like(theta)
    val0 = obj.value_grad(softmax(theta))[0]
    val = val0
    for t in range(1, steps + 1):
        if redraw is not None:
            obj.set_aux(*redraw())
        w = softmax(theta)
        val, gw = obj.value_grad(w)
        g = w * (gw - float(np.dot(w, gw)))                                   # back through the softmax
        mom = b1 * mom + (1.0 - b1) * g
        vel = b2 * vel + (1.0 - b2) * g * g
        denom = np.sqrt(vel) / math.sqrt(1.0 - b2 ** t) + ADAM_EPS             # PyTorch's Adam
        theta = theta - (lr / (1.0 - b1 ** t)) * mom / denom
    final = obj.value_grad(softmax(theta))[0]
    return {"theta": theta, "bound_start": val0, "bound_end": final, "bound_last_step": val,
            "bandwidth": obj.h if bandwidth == "fixed" else weighted_scott_bandwidth(s, softmax(theta))}


def threshold(cal_scores, theta, alpha: float) -> float:
    """Weighted split-CP threshold with unnormalized weights exp(theta) and test weight 1 (C.1.1)."""
    w_tilde = np.exp(np.asarray(theta, dtype=np.float64))
    return float(M.weighted_thresholds(cal_scores, w_tilde, 1.0, alpha))


def conf_ot_threshold(cal_scores, P_adapt, alpha: float, steps: int, rng, kind: str = "fU",
                      bandwidth: str = "fixed", redraw: bool = False, density_grad: bool = True) -> dict:
    """Everything for one calibration set and one unlabelled target sample: auxiliary scores, weights, threshold.
    Random draws, in order: the auxiliary labels (fU), then the initial weights."""
    lo, hi = aux_scores(P_adapt, kind, rng)
    rd = (lambda: aux_scores(P_adapt, kind, rng)) if redraw else None
    fit = fit_log_weights(cal_scores, lo, hi, steps, rng, bandwidth=bandwidth, redraw=rd, density_grad=density_grad)
    fit["threshold"] = threshold(cal_scores, fit["theta"], alpha)
    w_tilde = np.exp(fit["theta"])
    fit["test_weight"] = 1.0 / (1.0 + float(w_tilde.sum()))
    fit["ess"] = float(w_tilde.sum() ** 2 / np.dot(w_tilde, w_tilde))
    return fit
