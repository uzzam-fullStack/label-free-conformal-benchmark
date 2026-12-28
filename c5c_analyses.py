"""c5c_analyses.py - run C5c of pre-registration 2 (osf.io/584gf): group B, 22 image models on ImageNet's natural
shifts. N2 (coverage on the line) and N3 (ALine-CP against QTC), with every method of group C, E11's warning signals
for group B and the N1 identities in every trial.

Group B (section 3): ImageNet val -> ImageNet-V2 and -Sketch; ImageNet val (200 classes) -> ImageNet-R and -A.
17 models trained on ImageNet-1k only (the pool P of ALine-CP) and 5 trained with extra data (RegNetY-16GF and
ViT-B/16 with SWAG pretraining; zero-shot CLIP RN50, ViT-B/32 and ViT-B/16): 88 settings. R2's four models and G7's
eighteen were run on the same images, with the same ids (checked here across all 22 models).
Trial (section 4): E4's splits and seeds, so trial r splits identical images for all 22 models; 25 trials (r = 0-24,
the first 25 of E4's); alpha 0.1; LAC and APS, and the margin score for PC. Damage: E3's exact test with the whole
source holdout as calibration set, Holm over the 88 settings of group B.
Methods: split CP, the oracle (LAC, APS, margin), QTC (-T, -S), ECP-1, ECP-2, WCP, SFCP, LS-CP, Mondrian split CP
(LAC), PC-hard and PC-ST (margin), as in group C; and ALine-CP (LAC, primary; APS), aline.py.
N2-H1: R^2 >= 0.80 of probit(C_T) = a probit(acc_ID) + b across the 17 pool models (split CP, LAC) on V2, Sketch
and R. N2-H2: R^2 >= 0.80 of log S_T on log S_ID (split CP, APS; S_ID on the fitting half). N2-H3: the 3 CLIP
models above the N2-H1 line in >= 7 of their 9 model-shift pairs on Sketch, R and A. ImageNet-A without prediction.
N3-H1: over the damaged settings of the 17 pool models, mean |C(QTC) - 0.9| - |C(ALine-CP) - 0.9| > 0 (sign-flip).
N3-H2: ALine-CP efficiently restored more often than QTC (exact one-sided McNemar). Holm over N3-H1 and N3-H2.
N3-H3: ALine-CP efficiently restored in at least half of those settings. N3-H4: ALine-CP over-covers for the 3
CLIP models in >= 7 of 9 model-shift pairs on Sketch, R and A.

The run has four stages: (1) each model's top-1 labels; (2) each model's values at the pool models' top-1 labels
(set agreement) and at the true labels; (3) ALine-CP's lines and thresholds, per shift and trial; (4) every method
in every setting. Stages 1-3 write scratch files to --work-dir.

    python c5c_analyses.py --check-inputs --input-root /kaggle/input
    python c5c_analyses.py --input-root /kaggle/input --out-dir results/c5c
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import aline as AL
import c1_analyses as C1
import c2_analyses as C2
import c_data as D
import cpshift as cp
import e11_signals as E11
import e4_label_free as E4
import methods as M
import methods_c as MC

TAG = "c5c"
ALPHA = 0.1
KEY = ["group", "dataset", "target", "model"]
SCORES = ("lac", "aps", "margin")
POOL, EXTRA, CLIP, MODELS = D.GROUP_B_POOL, D.GROUP_B_EXTRA, D.GROUP_B_CLIP, D.GROUP_B_MODELS
SHIFTS = D.GROUP_B_SHIFTS
SHIFT_NAME = {("imagenet", "v2"): "V2", ("imagenet", "sketch"): "Sketch", ("imagenet-r", "target"): "R",
              ("imagenet-a", "target"): "A"}
PREDICTED = ("V2", "Sketch", "R")                       # N2-H1 and N2-H2 (ImageNet-A without prediction)
CLIP_SHIFTS = ("Sketch", "R", "A")                      # N2-H3 and N3-H4
COST = {("imagenet", "sketch"): 40, ("imagenet", "v2"): 10, ("imagenet-r", "target"): 4, ("imagenet-a", "target"): 2}
LABEL = {**C1.LABEL, "aline": "ALine-CP"}
R2_THRESHOLD = 0.80


# ------------------------------------------------------------------------------------------------ shared
def draws(seed: int, ds: str, part: str, n: int) -> np.ndarray:
    """E4's APS draws: stable_seed(seed, dataset, 'u') for the holdout, (seed, dataset, 'u', target) for a target."""
    s = cp.stable_seed(seed, ds, "u") if part == "holdout" else cp.stable_seed(seed, ds, "u", part)
    return np.random.default_rng(s).uniform(size=n)


def load_part(path, part: str):
    return D.load_cache_parts(path, ())["holdout"] if part == "holdout" else _load_target(path, part)


def _load_target(path, part):
    key = "target" if part == "target" else f"target_{part}"
    d = D.load_npz(path, [f"logits_{key}", f"y_{key}", f"ids_{key}"])
    P, y = D._probs_from_logits(d[f"logits_{key}"]), d[f"y_{key}"].astype(np.int64)
    D._check(P, y, path)
    return P, y, d[f"ids_{key}"]


def digest(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def e4_parts(seed: int, ds: str, tname: str, N: int, m: int, n_trials: int):
    """E4's trial splits: calibration and fitting halves of the holdout; adaptation and evaluation halves of the target."""
    perms = cp.make_splits(N, n_trials, cp.stable_seed(seed, ds, "splits"))
    n_cal = N // 2

    def parts(r):
        ad, ev = E4.target_halves(seed, ds, tname, r, m)
        return perms[r, :n_cal], perms[r, n_cal:], ad, ev
    return parts


def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _worker(payload):
    """One job of one stage, in a worker process (one BLAS thread); an error is returned, not raised."""
    stage, args, job = payload
    _limit_threads()
    try:
        return STAGES[stage](job, args)
    except Exception as e:
        import traceback
        return {"error": f"{job['label']}: {type(e).__name__}: {e}\n{traceback.format_exc()}", "job": job["label"]}


# ---------------------------------------------------------------------------------- stage 1: top-1 labels
def stage_labels(job, args) -> dict:
    t0 = time.time()
    ds, m, work = job["dataset"], job["model"], Path(args.work_dir)
    out, ident = {}, {}
    for part in ("holdout",) + D.GROUP_B_FILES[ds]:
        P, y, ids = load_part(job["path"], part)
        out[f"{part}_top"] = np.argmax(P, axis=1).astype(np.int32)
        ident[part] = {"n": int(len(y)), "K": int(P.shape[1]), "ids": digest(ids), "labels": digest(y)}
        del P
    np.savez(work / f"top__{ds}__{m}.npz", **out)
    return {"label": job["label"], "dataset": ds, "model": m, "ident": ident, "seconds": time.time() - t0}


# --------------------------------------------------------------- stage 2: values at pool top-1 and true labels
def stage_agree(job, args) -> dict:
    t0 = time.time()
    ds, m, work = job["dataset"], job["model"], Path(args.work_dir)
    with np.load(work / f"top__{ds}__{m}.npz") as f:
        parts = [k[:-4] for k in f.files]
    tops = {}
    for k in POOL:
        with np.load(work / f"top__{ds}__{k}.npz") as f:
            tops[k] = {p: f[f"{p}_top"].astype(np.int64) for p in parts}
    out = {}
    for part in ("holdout",) + D.GROUP_B_FILES[ds]:
        P, y, _ = load_part(job["path"], part)
        n = len(y)
        S_aps = cp.score_matrix(P, "aps", draws(args.seed, ds, part, n))
        rows = np.arange(n)
        out[f"{part}_lac_true"] = P[rows, y]
        out[f"{part}_aps_true"] = S_aps[rows, y]
        if m in POOL:
            T = np.column_stack([tops[k][part] for k in POOL])
            out[f"{part}_lac_agree"] = np.take_along_axis(P, T, axis=1)
            out[f"{part}_aps_agree"] = np.take_along_axis(S_aps, T, axis=1)
        del P, S_aps
    np.savez(work / f"agree__{ds}__{m}.npz", **out)
    return {"label": job["label"], "seconds": time.time() - t0}


# --------------------------------------------------------------------- stage 3: ALine-CP lines and thresholds
def stage_lines(job, args) -> dict:
    t0 = time.time()
    ds, tname, work = job["dataset"], job["target"], Path(args.work_dir)
    V = {}
    for m in MODELS:
        with np.load(work / f"agree__{ds}__{m}.npz") as f:
            V[m] = {k: f[k] for k in f.files if k.startswith(("holdout_", f"{tname}_"))}
    N, n_t = len(V[MODELS[0]]["holdout_lac_true"]), len(V[MODELS[0]][f"{tname}_lac_true"])
    parts = e4_parts(args.seed, ds, tname, N, n_t, args.n_trials)
    thr_rows, line_rows = [], []
    for r in range(args.n_trials):
        cal, fit, ad, ev = parts(r)
        for sc in AL.SCORES:
            ag_s = {j: V[j][f"holdout_{sc}_agree"] for j in POOL}
            ag_t = {j: V[j][f"{tname}_{sc}_agree"] for j in POOL}
            tr_s = {i: V[i][f"holdout_{sc}_true"] for i in MODELS}
            lines, out = AL.aline_trial(ag_s, ag_t, tr_s, list(POOL), list(MODELS), cal, ad, sc, ALPHA)
            t = lines["t"]
            for i in MODELS:
                k, tk, c_hat, c_src, _ = out[i]
                thr_rows.append((ds, tname, i, r, sc, k, tk, c_hat, c_src, lines["a"][k], lines["b"][k]))
            # reported without a prediction: the coverage line across the pool at each t (target labels, evaluation half)
            c_src_pool = np.vstack([out[i][4] for i in POOL])
            c_tgt_pool = np.vstack([AL.shares(V[i][f"{tname}_{sc}_true"][ev], t, sc) for i in POOL])
            A, B, r2c, flatc = AL.fit_lines(c_src_pool, c_tgt_pool)
            for g in range(len(t)):
                line_rows.append((ds, tname, sc, r, g, t[g], lines["a"][g], lines["b"][g], lines["r2"][g],
                                  bool(lines["flat"][g]), A[g], B[g], r2c[g], bool(flatc[g])))
    thr = pd.DataFrame(thr_rows, columns=["dataset", "target", "model", "trial", "score", "t_index", "t", "c_hat",
                                          "c_source", "a", "b"])
    lines = pd.DataFrame(line_rows, columns=["dataset", "target", "score", "trial", "t_index", "t", "a", "b",
                                             "r2_agree", "flat_agree", "a_cov", "b_cov", "r2_cov", "flat_cov"])
    return {"label": job["label"], "thresholds": thr, "lines": lines, "seconds": time.time() - t0}


# ------------------------------------------------------------------------------- stage 4: every method
def prepare(P, y, u) -> dict:
    """Score matrices (LAC, APS, margin; E4's conventions) and per-point summaries."""
    S = {"lac": cp.score_matrix(P, "lac"), "aps": cp.score_matrix(P, "aps", u), "margin": M.margin_scores(P)}
    return {"P": P, "y": y, "S": S, "s": {sc: cp.true_label_scores(S[sc], y) for sc in SCORES},
            "conf": M.confidence(P), "ent": M.entropy(P), "top": np.argmax(P, axis=1)}


def run_trials(spec, src, tgt, X_src, X_tgt, K, parts, aline_thr, args):
    """C4's methods (same calls and order), with E4's splits and PC seeds; then ALine-CP; then E11's S1-S5."""
    ds, tname = spec["dataset"], spec["target"]
    rows, sig_rows = [], []
    checks = {"pc_hard_above_accuracy": 0, "pc_hard_infinite_threshold": 0, "sfcp_outside_oracle": 0,
              "ecp_below_split": 0, "ecp_not_split_at_u_le_1": 0, "lscp_em_not_converged": 0, "trials": 0}
    a = ALPHA
    for r in range(args.n_trials):
        cal, fit, ad, ev = parts(r)
        y_ev = tgt["y"][ev]
        acc_ev = float(np.mean(tgt["top"][ev] == y_ev))
        thr, extra, label_thr = {}, {}, {}
        for s in SCORES:
            thr[("split", s)] = cp.conformal_quantile(src["s"][s][cal], a)
            thr[("oracle", s)] = cp.conformal_quantile(tgt["s"][s][ad], a)
        q, betas = M.qtc_thresholds(src["s"]["lac"][cal], src["conf"][cal], tgt["conf"][ad], a)
        for v in ("qtc", "qtc_t", "qtc_s"):
            thr[(v, "lac")], extra[(v, "lac")] = q[v], betas[v]
        for v, power in (("ecp1", 1), ("ecp2", 2)):
            f = M.ecp_factor(tgt["P"][ad], a, power, ent=tgt["ent"][ad])
            thr[(v, "lac")], extra[(v, "lac")] = M.ecp_lac_threshold(thr[("split", "lac")], f), f
        thr[("pc_hard", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], tgt["top"][ad], a)
        rng_pc = np.random.default_rng(cp.stable_seed(args.seed, ds, tname, "e4-pc", r, a))         # = E4
        u, _ = M.source_tuned_u(src["S"]["margin"][fit], src["y"][fit], src["P"][fit], a, rng_pc,
                                ent=src["ent"][fit], top=src["top"][fit])
        rand = rng_pc.integers(0, K, size=len(ad))
        pl = M.pseudo_labels(tgt["P"][ad], tgt["ent"][ad], u, rand, tgt["top"][ad])
        thr[("pc_st", "margin")], extra[("pc_st", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], pl, a), u
        w_cal, w_ev = M.domain_classifier_weights(X_src[fit], X_tgt[ad], [X_src[cal], X_tgt[ev]])
        thr[("wcp", "lac")] = M.weighted_thresholds(src["s"]["lac"][cal], w_cal, w_ev, a)
        extra[("wcp", "lac")] = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
        thr[("sfcp", "lac")] = MC.sfcp_threshold(tgt["S"]["lac"][ad], tgt["top"][ad], a)
        pi_s = MC.class_shares(src["y"][cal], K)
        pi_t, em_iter, em_ok = MC.em_label_shift(tgt["P"][ad], pi_s)
        checks["lscp_em_not_converged"] += int(not em_ok)
        label_thr[("lscp", "lac")] = MC.lscp_thresholds(src["s"]["lac"][cal], src["y"][cal],
                                                        MC.label_shift_weights(pi_t, pi_s), a)
        extra[("lscp", "lac")] = em_iter
        label_thr[("mondrian", "lac")] = MC.mondrian_thresholds(src["s"]["lac"][cal], src["y"][cal], K, a)
        res = {}
        for per_label, table in ((False, thr), (True, label_thr)):
            for (meth, s), t in table.items():
                out, covered = C2.evaluate(tgt["S"][s][ev], tgt["s"][s][ev], y_ev, t, K, per_label)
                res[(meth, s)] = out
                fc, ne = C2.fuc(covered, y_ev, K, a)
                scal = float(t) if np.ndim(t) == 0 else np.nan
                rows.append((r, meth, s, *out, extra.get((meth, s), np.nan), scal, fc, ne))
        # ALine-CP: sets {y : p >= t} (LAC; evaluated as -p <= -t, exact) and {y : APS score <= t}; thr = t
        for s in AL.SCORES:
            t, c_hat = aline_thr[(r, s)]
            if s == "lac":
                out, covered = C2.evaluate(-tgt["P"][ev], -tgt["P"][ev, y_ev], y_ev, -t, K, False)
            else:
                out, covered = C2.evaluate(tgt["S"]["aps"][ev], tgt["s"]["aps"][ev], y_ev, t, K, False)
            fc, ne = C2.fuc(covered, y_ev, K, a)
            rows.append((r, "aline", s, *out, c_hat, t, fc, ne))
        # E11: S1-S5 (fitting half against adaptation half; split CP's thresholds from the calibration half)
        sizes = {s: (E11.mean_size(src["S"][s][fit], thr[("split", s)]), E11.mean_size(tgt["S"][s][ad], thr[("split", s)]))
                 for s in ("lac", "aps")}
        sig = E11.trial_signals(src["conf"][fit], tgt["conf"][ad], src["ent"][fit], tgt["ent"][ad], X_src[fit],
                                X_tgt[ad], sizes, cp.stable_seed(args.seed, ds, tname, "e11-folds", r))
        sig_rows.append((r, *[sig[k] for k in ("S1", "S2", "S3", "S4", "S5")], *sizes["lac"], *sizes["aps"]))
        checks["trials"] += 1
        if not np.isfinite(thr[("pc_hard", "margin")]):
            checks["pc_hard_infinite_threshold"] += 1
        elif res[("pc_hard", "margin")][0] > acc_ev + 1e-12:
            checks["pc_hard_above_accuracy"] += 1
        if thr[("sfcp", "lac")] > thr[("oracle", "lac")]:
            checks["sfcp_outside_oracle"] += 1
        for v in ("ecp1", "ecp2"):
            if thr[(v, "lac")] < thr[("split", "lac")] - 1e-12:
                checks["ecp_below_split"] += 1
            if extra[(v, "lac")] == 1.0 and abs(thr[(v, "lac")] - thr[("split", "lac")]) > 1e-12:
                checks["ecp_not_split_at_u_le_1"] += 1
    df = pd.DataFrame(rows, columns=["trial", "method", "score", "coverage", "size", "inf_share", "worst_class",
                                     "extra", "thr", "fuc", "n_eligible"])
    sg = pd.DataFrame(sig_rows, columns=["trial", "S1", "S2", "S3", "S4", "S5", "size_lac_fit", "size_lac_adapt",
                                         "size_aps_fit", "size_aps_adapt"])
    for d in (df, sg):
        d.insert(0, "alpha", ALPHA)
        for i, k in enumerate(KEY):
            d.insert(i, k, spec[k])
    return df, sg, checks


def stage_methods(job, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = D.load_shift(spec, job["paths"])
    P_h, y_h, P_t, y_t = d["P_h"], d["y_h"], d["P_t"], d["y_t"]
    N, K = P_h.shape
    m = len(y_t)
    ds, tname = spec["dataset"], spec["target"]
    src = prepare(P_h, y_h, draws(args.seed, ds, "holdout", N))
    tgt = prepare(P_t, y_t, draws(args.seed, ds, tname, m))
    X_src, X_tgt = E4.pred_features(P_h), E4.pred_features(P_t)
    parts = e4_parts(args.seed, ds, tname, N, m, args.n_trials)
    df, sg, checks = run_trials(spec, src, tgt, X_src, X_tgt, K, parts, job["aline"], args)
    q_full = cp.conformal_quantile(src["s"]["lac"], ALPHA)                     # damage: E3's analysis A
    n_cov = int(np.sum(tgt["s"]["lac"] <= q_full))
    test = cp.exact_shift_test(N, m, n_cov, ALPHA)
    acc_s, conf_s = float(np.mean(src["top"] == y_h)), float(src["conf"].mean())
    acc_t, conf_t = float(np.mean(tgt["top"] == y_t)), float(tgt["conf"].mean())
    meta = {**{k: spec[k] for k in KEY}, "shift": SHIFT_NAME[(ds, tname)], "pool": spec["model"] in POOL,
            "clip": spec["model"] in CLIP, "n_classes": K, "n_holdout": N, "n_cal": N // 2, "n_target": m,
            "n_adapt": m // 2, "n_eval": m - m // 2, "acc_source": acc_s, "conf_source": conf_s, "acc_target": acc_t,
            "conf_target": conf_t, "delta_cal": (acc_t - conf_t) - (acc_s - conf_s), "cov_full": n_cov / m,
            "theory_mean_full": test["theory_mean"], "p_under": test["p_under"], "p_two": test["p_two"],
            "seconds": time.time() - t0}
    return {"trials": df, "signals": sg, "meta": meta, "checks": {"label": job["label"], **checks}}


STAGES = {"1": stage_labels, "2": stage_agree, "3": stage_lines, "4": stage_methods}


# ------------------------------------------------------------------------------------------------ analysis
def damage(settings: pd.DataFrame) -> pd.DataFrame:
    st = settings.copy()
    st["p_holm_group"] = cp.holm(st.p_two.values)
    st["damaged"] = (st.p_holm_group < 0.05) & (st.cov_full < st.theory_mean_full)
    return st


def summarize(trials: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    g = trials.groupby(KEY + ["method", "score"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), size_mean=("size", "mean"),
              inf_share=("inf_share", "mean"), worst_class_mean=("worst_class", "mean"), extra_mean=("extra", "mean"),
              n_trials=("coverage", "size")).reset_index()
    orc = s[s.method == "oracle"][KEY + ["score", "size_mean"]].rename(columns={"size_mean": "oracle_size"})
    s = s.merge(orc, on=KEY + ["score"], how="left")
    s["R"] = s.size_mean / s.oracle_size
    s["abs_error"] = (s.cov_mean - (1 - ALPHA)).abs()
    s["restored"] = s.cov_mean >= 1 - ALPHA - 0.02
    s["over_covering"] = s.cov_mean > 1 - ALPHA + 0.02
    s["efficient"] = s.restored & (s.R <= 1.5)
    return s.merge(settings[KEY + ["shift", "pool", "clip", "damaged", "acc_source", "acc_target", "delta_cal"]],
                   on=KEY, how="left")


def disagreement(work: Path, args) -> pd.DataFrame:
    """E11's S6 for every setting and trial, from stage 1's top-1 labels (the other 21 models of group B)."""
    rows = []
    for ds, tname in SHIFTS:
        tops_s, tops_t = {}, {}
        for m in MODELS:
            with np.load(work / f"top__{ds}__{m}.npz") as f:
                tops_s[m], tops_t[m] = f["holdout_top"], f[f"{tname}_top"]
        parts = e4_parts(args.seed, ds, tname, len(tops_s[MODELS[0]]), len(tops_t[MODELS[0]]), args.n_trials)
        for r in range(args.n_trials):
            cal, fit, ad, ev = parts(r)
            for m in MODELS:
                rows.append(("B", ds, tname, m, r, E11.disagreement_rise(tops_s, tops_t, m, [k for k in MODELS if k != m],
                                                                         fit, ad)))
    return pd.DataFrame(rows, columns=KEY + ["trial", "S6"])


def ols(x, y):
    """Slope, intercept and R^2 of the least-squares line y = a x + b (NaN without spread in x or y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, np.nan
    a, b = np.polyfit(x, y, 1)
    res = y - (a * x + b)
    return float(a), float(b), float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))


def bootstrap(x, y, n_boot: int, seed: int):
    """95% percentile intervals of slope, intercept and R^2 over models resampled with replacement; resamples
    without spread in x or y are skipped (counted)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    X, Y = x[idx], y[idx]
    ok = (np.ptp(X, axis=1) > 0) & (np.ptp(Y, axis=1) > 0)
    X, Y = X[ok], Y[ok]
    dx, dy = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    a = (dx * dy).sum(1) / (dx * dx).sum(1)
    b = Y.mean(1) - a * X.mean(1)
    r2 = (dx * dy).sum(1) ** 2 / ((dx * dx).sum(1) * (dy * dy).sum(1))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    return {"a": q(a), "b": q(b), "r2": q(r2), "n_skipped": int((~ok).sum())}


def n2(summary: pd.DataFrame, sig: pd.DataFrame, args):
    """N2's lines per shift over the 17 pool models; the points of all 22 models with residuals."""
    sp = summary[summary.method == "split"].set_index(KEY + ["score"])
    s_id = sig.groupby(KEY).size_aps_fit.mean()
    line_rows, pts = [], []
    for ds, tname in SHIFTS:
        sh = SHIFT_NAME[(ds, tname)]
        rows = []
        for m in MODELS:
            k = ("B", ds, tname, m)
            if k + ("lac",) not in sp.index or k + ("aps",) not in sp.index or k not in s_id.index:
                continue                                          # a failed setting (reported as a failure)
            lac, aps = sp.loc[k + ("lac",)], sp.loc[k + ("aps",)]
            rows.append({"dataset": ds, "target": tname, "model": m, "shift": sh, "pool": m in POOL, "clip": m in CLIP,
                         "acc_id": lac.acc_source, "cov_t": lac.cov_mean, "x_cov": float(AL.probit(lac.acc_source)),
                         "y_cov": float(AL.probit(lac.cov_mean)), "size_id": float(s_id.loc[k]),
                         "size_t": aps.size_mean, "x_size": float(np.log(s_id.loc[k])),
                         "y_size": float(np.log(aps.size_mean))})
        p = pd.DataFrame(rows)
        pool = p[p.pool]
        for line, xc, yc in (("coverage", "x_cov", "y_cov"), ("set size", "x_size", "y_size")):
            a, b, r2 = ols(pool[xc], pool[yc])
            bs = bootstrap(pool[xc].values, pool[yc].values, args.n_boot, cp.stable_seed(args.seed, "n2-boot", line, sh))
            p[f"resid_{'cov' if line == 'coverage' else 'size'}"] = p[yc] - (a * p[xc] + b)
            line_rows.append({"line": line, "shift": sh, "n_models": len(pool), "slope": a, "intercept": b, "r2": r2,
                              "slope_lo": bs["a"][0], "slope_hi": bs["a"][1], "intercept_lo": bs["b"][0],
                              "intercept_hi": bs["b"][1], "r2_lo": bs["r2"][0], "r2_hi": bs["r2"][1],
                              "boot_skipped": bs["n_skipped"], "predicted": sh in PREDICTED})
        pts.append(p)
    lines, pts = pd.DataFrame(line_rows), pd.concat(pts, ignore_index=True)
    hyp = []
    for h, line in (("N2-H1", "coverage"), ("N2-H2", "set size")):
        x = lines[(lines.line == line) & lines.predicted]
        n_ok = int((x.r2 >= R2_THRESHOLD).sum())
        hyp.append({"hypothesis": h, "prediction": f"R^2 >= {R2_THRESHOLD} on {', '.join(PREDICTED)} ({line} line)",
                    "result": "; ".join(f"{r.shift} {r.r2:.3f}" for r in x.itertuples()), "count": n_ok,
                    "needed": len(PREDICTED), "supported": n_ok == len(PREDICTED)})
    c = pts[pts["clip"] & pts["shift"].isin(CLIP_SHIFTS)]
    above = int((c.resid_cov > 0).sum())
    hyp.append({"hypothesis": "N2-H3", "prediction": "zero-shot CLIP above the N2-H1 line in >= 7 of 9 pairs",
                "result": f"{above} of {len(c)} above", "count": above, "needed": 7, "supported": above >= 7})
    return lines, pts, pd.DataFrame(hyp)


def n3(summary: pd.DataFrame, args):
    """N3's tests over the damaged settings of the 17 pool models (LAC, the primary configuration)."""
    s = summary.set_index(KEY + ["method", "score"])
    al = s.xs(("aline", "lac"), level=("method", "score"))
    qt = s.xs(("qtc", "lac"), level=("method", "score"))
    dmg = al[al.pool & al.damaged.astype(bool)].index
    per = pd.DataFrame({"shift": al.loc[dmg, "shift"], "cov_aline": al.loc[dmg, "cov_mean"],
                        "cov_qtc": qt.loc[dmg, "cov_mean"], "R_aline": al.loc[dmg, "R"], "R_qtc": qt.loc[dmg, "R"],
                        "eff_aline": al.loc[dmg, "efficient"].astype(bool), "eff_qtc": qt.loc[dmg, "efficient"].astype(bool)})
    per["diff"] = (per.cov_qtc - 0.9).abs() - (per.cov_aline - 0.9).abs()
    n = len(per)
    rows = []
    run = n >= 6
    p1 = C1.sign_flip(per["diff"].values, args.n_perm, args.seed) if run else np.nan
    rows.append({"hypothesis": "N3-H1", "test": "sign-flip", "n": n, "value": float(per["diff"].mean()) if n else np.nan,
                 "detail": f"{int((per['diff'] > 0).sum())} of {n} settings with a smaller error for ALine-CP",
                 "p": p1, "run": run})
    b, c = int((per.eff_aline & ~per.eff_qtc).sum()), int((per.eff_qtc & ~per.eff_aline).sum())
    p2 = (float(stats.binom.sf(b - 1, b + c, 0.5)) if b + c > 0 else 1.0) if run else np.nan
    rows.append({"hypothesis": "N3-H2", "test": "exact one-sided McNemar", "n": n, "value": b - c,
                 "detail": f"ALine-CP only {b}, QTC only {c} (efficiently restored)", "p": p2, "run": run})
    hyp = pd.DataFrame(rows)
    ran = hyp.run.values
    hyp["p_holm"] = np.nan
    if ran.any():
        hyp.loc[ran, "p_holm"] = cp.holm(hyp.loc[ran, "p"].values)
    hyp["supported"] = ran & (hyp.p_holm < 0.05) & (hyp.value > 0)
    eff = int(per.eff_aline.sum())
    cl = al[al["clip"] & al["shift"].isin(CLIP_SHIFTS)]
    over = int((cl.cov_mean > 1 - ALPHA + 0.02).sum())
    counts = pd.DataFrame([
        {"hypothesis": "N3-H3", "prediction": "ALine-CP efficiently restored in at least half of the damaged pool "
         "settings", "count": eff, "of": n, "supported": n > 0 and eff >= n / 2},
        {"hypothesis": "N3-H4", "prediction": "ALine-CP over-covers for the 3 CLIP models in >= 7 of 9 pairs",
         "count": over, "of": len(cl), "supported": over >= 7}])
    sec = []
    if n:
        d_shift = per.groupby("shift")["diff"].mean()
        k = int((d_shift > 0).sum())
        sec.append({"analysis": "N3-H1 dataset level (exact sign test over shifts)", "n": len(d_shift),
                    "value": float(d_shift.mean()), "p": float(stats.binom.sf(k - 1, len(d_shift), 0.5)),
                    "detail": "; ".join(f"{i} {v:+.3f}" for i, v in d_shift.items())})
    return hyp, counts, pd.DataFrame(sec), per.reset_index()


METHODS = [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_hard", "margin"),
           ("pc_st", "margin"), ("wcp", "lac"), ("sfcp", "lac"), ("lscp", "lac"), ("mondrian", "lac"),
           ("aline", "lac"), ("split", "aps"), ("aline", "aps"), ("oracle", "lac")]


def method_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every method on the damaged settings (descriptive): all 22 models, and the 17 pool models."""
    rows = []
    for subset, sel in (("all damaged", summary.damaged.astype(bool)),
                        ("damaged, pool", summary.damaged.astype(bool) & summary.pool.astype(bool))):
        for m, sc in METHODS:
            x = summary[sel & (summary.method == m) & (summary.score == sc)]
            rows.append({"settings": subset, "method": m, "score": sc, "n": len(x), "mean_cov": x.cov_mean.mean(),
                         "mean_abs_error": x.abs_error.mean(), "median_R": x.R.median(),
                         "restored": int(x.restored.sum()), "efficient": int(x.efficient.sum()),
                         "over_covering": int(x.over_covering.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ report
def report(settings, summary, n2_lines, n2_hyp, n3_hyp, n3_counts, n3_sec, methods, line_means, checks, failures,
           ident_ok, header) -> str:
    L = [f"===== C5c RESULTS =====", "C5c (pre-registration 2, osf.io/584gf): group B, N2 and N3 | " + header,
         f"Images: the 22 models' prediction files hold the same images, ids and labels in every set: "
         f"{'yes' if ident_ok else 'NO'}"]
    if failures:
        L += ["", f"FAILED SETTINGS ({len(failures)}), reported as failures:"] + [f"  {f.splitlines()[0]}" for f in failures]
    tot = checks.drop(columns=["label"]).sum()
    L += ["", "BUILT-IN LIMITS (N1 identities; every trial; must all be 0)"]
    for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
        L.append(f"  {k:28s} {int(tot.get(k, 0))} of {int(tot.get('trials', 0))} trials")
    L.append(f"  PC-hard thresholds that were infinite: {int(tot.get('pc_hard_infinite_threshold', 0))}")
    L.append(f"  LS-CP EM runs stopped at 1,000 iterations without reaching 1e-8: {int(tot.get('lscp_em_not_converged', 0))}")
    L.append(f"\nDAMAGE (E3's exact test, Holm over the {len(settings)} settings of group B): "
             f"{int(settings.damaged.sum())} damaged; pool models {int(settings[settings.pool].damaged.sum())} of "
             f"{int(settings.pool.sum())}")
    und = settings[~settings.damaged.astype(bool)]
    if len(und):
        L.append("  not damaged: " + ", ".join(f"{r.shift}/{r.model}" for r in und.itertuples()))
    L += ["", "N2: COVERAGE ON THE LINE (17 ImageNet-1k models; split CP; probit scale; 95% bootstrap intervals)"]
    for r in n2_lines.itertuples():
        L.append(f"  {r.line:9s} {r.shift:7s} slope {r.slope:+.3f} [{r.slope_lo:+.3f}, {r.slope_hi:+.3f}]  intercept "
                 f"{r.intercept:+.3f} [{r.intercept_lo:+.3f}, {r.intercept_hi:+.3f}]  R^2 {r.r2:.3f} "
                 f"[{r.r2_lo:.3f}, {r.r2_hi:.3f}]{'' if r.predicted else '  (no prediction)'}")
    for r in n2_hyp.itertuples():
        L.append(f"{r.hypothesis}: {r.prediction} | {r.result} | {'SUPPORTED' if r.supported else 'NOT supported'}")
    L += ["", "N3: ALINE-CP AGAINST QTC (LAC; damaged settings of the 17 ImageNet-1k models; Holm over 2)"]
    for r in n3_hyp.itertuples():
        if r.run:
            L.append(f"{r.hypothesis} ({r.test}): n {r.n} | statistic {r.value:+.4g} | {r.detail} | p {r.p:.3g} | "
                     f"Holm {r.p_holm:.3g} | {'SUPPORTED' if r.supported else 'NOT supported'}")
        else:
            L.append(f"{r.hypothesis}: not run (fewer than 6 settings qualify: {r.n})")
    for r in n3_counts.itertuples():
        L.append(f"{r.hypothesis}: {r.prediction} | {r.count} of {r.of} | {'SUPPORTED' if r.supported else 'NOT supported'}")
    for r in n3_sec.itertuples():
        L.append(f"  sensitivity, {r.analysis}: n {r.n} | mean {r.value:+.4f} | p {r.p:.3g} | {r.detail}")
    L += ["", "EVERY METHOD ON THE DAMAGED SETTINGS (descriptive; alpha 0.1)",
          f"  {'settings':14s} {'method':9s} {'score':6s} {'n':>3s} {'mean C':>7s} {'|err|':>6s} {'med R':>7s} "
          f"{'restored':>8s} {'effic.':>6s} {'over':>5s}"]
    for r in methods.itertuples():
        L.append(f"  {r.settings:14s} {LABEL[r.method]:9s} {r.score:6s} {r.n:3d} {r.mean_cov:7.3f} {r.mean_abs_error:6.3f} "
                 f"{r.median_R:7.2f} {r.restored:8d} {r.efficient:6d} {r.over_covering:5d}")
    L += ["", "MEAN COVERAGE BY SHIFT (mean over models; LAC unless marked)",
          f"  {'shift':7s} {'models':6s} " + " ".join(f"{LABEL[m][:8] + ('/APS' if s == 'aps' else ''):>11s}"
                                                       for m, s in METHODS)]
    for (sh, pool), g in summary.groupby(["shift", "pool"]):
        cells = [f"{g[(g.method == m) & (g.score == s)].cov_mean.mean():11.3f}" for m, s in METHODS]
        L.append(f"  {sh:7s} {'pool' if pool else 'extra':6s} " + " ".join(cells))
    L += ["", "ALINE-CP'S AGREEMENT LINE AGAINST THE COVERAGE LINE (reported without a prediction; mean over trials of "
          "slope / intercept at the median of the 17 pool models' ALine-CP thresholds)"]
    for r in line_means.itertuples():
        L.append(f"  {r.shift:7s} {r.score:4s} t {r.t:.3g}: agreement line {r.a:+.3f} / {r.b:+.3f} (R^2 {r.r2_agree:.3f}); "
                 f"coverage line {r.a_cov:+.3f} / {r.b_cov:+.3f} (R^2 {r.r2_cov:.3f})")
    L.append("===== END C5c RESULTS =====")
    return "\n".join(L)


def line_summary(lines: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Mean over trials of both lines at each t, and the row where the pool's mean source coverage is nearest 0.9."""
    m = lines.groupby(["dataset", "target", "score", "t_index"]).agg(
        t=("t", "first"), a=("a", "mean"), b=("b", "mean"), r2_agree=("r2_agree", "mean"), a_cov=("a_cov", "mean"),
        b_cov=("b_cov", "mean"), r2_cov=("r2_cov", "mean")).reset_index()
    m["shift"] = [SHIFT_NAME[(d, t)] for d, t in zip(m.dataset, m.target)]
    th = thresholds[thresholds.model.isin(POOL)].groupby(["dataset", "target", "score"]).t_index.median()
    rows = []
    for (d, t, s), g in m.groupby(["dataset", "target", "score"]):
        k = int(round(th.loc[(d, t, s)]))
        rows.append(g[g.t_index == k].iloc[0])
    return m, pd.DataFrame(rows).reset_index(drop=True)


def plots(n2_pts, n2_lines, n3_per, line_mean, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for j, (ds, tname) in enumerate(SHIFTS):
        sh = SHIFT_NAME[(ds, tname)]
        p = n2_pts[n2_pts["shift"] == sh]
        for row, (line, xc, yc) in enumerate((("coverage", "x_cov", "y_cov"), ("set size", "x_size", "y_size"))):
            ax = axes[row, j]
            for sel, col, lab in ((p.pool, "#1f6fb2", "ImageNet-1k"), (~p.pool & ~p["clip"], "#e76f51", "extra data"),
                                  (p["clip"], "#2a9d8f", "zero-shot CLIP")):
                ax.scatter(p[sel][xc], p[sel][yc], s=14, color=col, label=lab)
            ln = n2_lines[(n2_lines.line == line) & (n2_lines["shift"] == sh)].iloc[0]
            xs = np.linspace(p[xc].min(), p[xc].max(), 10)
            ax.plot(xs, ln.slope * xs + ln.intercept, color="black", lw=0.8)
            ax.set_title(f"{sh}: {line}, R^2 {ln.r2:.2f}", fontsize=9)
            ax.set_xlabel("probit(ImageNet accuracy)" if row == 0 else "log mean APS set size (ID)", fontsize=8)
            ax.set_ylabel("probit(split CP coverage)" if row == 0 else "log mean APS set size (target)", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{TAG}_n2.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for sh, g in n3_per.groupby("shift"):
        ax.scatter((g.cov_qtc - 0.9).abs(), (g.cov_aline - 0.9).abs(), s=14, label=sh)
    lim = max(0.01, float(np.nanmax([(n3_per.cov_qtc - 0.9).abs().max(), (n3_per.cov_aline - 0.9).abs().max()]))) \
        if len(n3_per) else 1
    ax.plot([0, lim], [0, lim], color="black", lw=0.6)
    ax.set_xlabel("|coverage - 0.9|, QTC")
    ax.set_ylabel("|coverage - 0.9|, ALine-CP")
    ax.set_title("N3-H1: damaged settings of the 17 ImageNet-1k models", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    colors = {"V2": "#1f6fb2", "Sketch": "#e76f51", "R": "#2a9d8f", "A": "#7b3fa0"}
    for sh, g in line_mean[line_mean.score == "lac"].groupby("shift"):
        ax.plot(g.t, g.a, color=colors.get(sh), label=f"{sh}: agreement slope")
        ax.plot(g.t, g.a_cov, color=colors.get(sh), ls="--", label=f"{sh}: coverage slope")
    ax.set_xscale("log")
    ax.set_xlabel("probability threshold t (LAC)")
    ax.set_title("slopes of the agreement and coverage lines (mean over trials)", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"{TAG}_n3.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def run_stage(stage, jobs, args, t0):
    results, failures = [], []
    payload = [(stage, args, j) for j in jobs]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, payload), 1):
                _note(res, results, failures, i, len(jobs), t0, stage)
    else:
        for i, pj in enumerate(payload, 1):
            _note(_worker(pj), results, failures, i, len(jobs), t0, stage)
    return results, failures


def _note(res, results, failures, i, n, t0, what):
    if "error" in res:
        failures.append(res["error"])
        print(f"[{what} {i}/{n}] FAILED {res['error'].splitlines()[0]}", flush=True)
        return
    results.append(res)
    lab = res.get("label") or res["checks"]["label"]
    sec = res.get("seconds", res.get("meta", {}).get("seconds", 0.0))
    print(f"[{what} {i}/{n}] {lab}: {sec:.0f}s | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=f"results/{TAG}")
    ap.add_argument("--work-dir", default=f"{TAG}_work")
    ap.add_argument("--n-trials", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    paths = D.locate(D.group_b_files(), args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{TAG}: all {len(paths)} input files found and match the registered manifests")
        return 0
    out, work = Path(args.out_dir), Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    print(f"{TAG}: 88 settings (4 shifts x 22 models), {args.n_trials} trials, {args.workers} workers", flush=True)

    # stage 1: top-1 labels, and the check that every model's files hold the same images and labels
    jobs = [{"dataset": ds, "model": m, "path": paths[f"{ds}__{m}.npz"], "label": f"labels {ds}/{m}"}
            for ds in D.GROUP_B_FILES for m in MODELS]
    res1, fail = run_stage("1", jobs, args, t0)
    if fail:
        print("stage 1 failed; stopping:\n" + "\n".join(fail))
        return 1
    ident = pd.DataFrame([{"dataset": r["dataset"], "model": r["model"], "part": p, **v}
                          for r in res1 for p, v in r["ident"].items()]).sort_values(["dataset", "part", "model"])
    ident_ok = bool((ident.groupby(["dataset", "part"])[["n", "K", "ids", "labels"]].nunique() == 1).all().all())
    ident.to_csv(out / f"{TAG}_identity.csv", index=False)
    if not ident_ok:
        print("the models' prediction files do not hold the same images and labels; stopping")
        return 1
    # stage 2: values at the pool models' top-1 labels and at the true labels
    res2, fail = run_stage("2", [dict(j, label=f"agreement {j['dataset']}/{j['model']}") for j in jobs], args, t0)
    if fail:
        print("stage 2 failed; stopping:\n" + "\n".join(fail))
        return 1
    # stage 3: ALine-CP's lines and thresholds, per shift
    res3, fail = run_stage("3", [{"dataset": ds, "target": t, "label": f"lines {SHIFT_NAME[(ds, t)]}"}
                                   for ds, t in SHIFTS], args, t0)
    if fail:
        print("stage 3 failed; stopping:\n" + "\n".join(fail))
        return 1
    thresholds = pd.concat([r["thresholds"] for r in res3], ignore_index=True)
    lines = pd.concat([r["lines"] for r in res3], ignore_index=True)
    al = {}
    for r in thresholds.itertuples():
        al.setdefault((r.dataset, r.target, r.model), {})[(r.trial, r.score)] = (r.t, r.c_hat)
    # stage 4: every method in every setting
    jobs4 = [{"spec": s, "paths": paths, "aline": al[(s["dataset"], s["target"], s["model"])],
              "label": f"B/{SHIFT_NAME[(s['dataset'], s['target'])]}/{s['model']}",
              "cost": COST[(s["dataset"], s["target"])]} for s in D.group_b_specs()]
    jobs4.sort(key=lambda j: -j["cost"])
    res4, failures = run_stage("4", jobs4, args, t0)
    if not res4:
        print("no setting finished")
        return 1
    trials = pd.concat([r["trials"] for r in res4], ignore_index=True).sort_values(
        KEY + ["trial", "method", "score"], kind="stable").reset_index(drop=True)
    sig_t = pd.concat([r["signals"] for r in res4], ignore_index=True)
    sig_t = sig_t.merge(disagreement(work, args), on=KEY + ["trial"], how="left").sort_values(
        KEY + ["trial"], kind="stable").reset_index(drop=True)
    settings = damage(pd.DataFrame([r["meta"] for r in res4]).sort_values(KEY).reset_index(drop=True))
    checks = pd.DataFrame([r["checks"] for r in res4]).sort_values("label").reset_index(drop=True)
    trials.to_csv(out / f"{TAG}_trials.csv.gz", index=False, float_format="%.10g", compression="gzip")
    sig_t.to_csv(out / f"{TAG}_signals_trials.csv.gz", index=False, float_format="%.10g", compression="gzip")
    lines.to_csv(out / f"{TAG}_aline_lines.csv.gz", index=False, float_format="%.10g", compression="gzip")
    thresholds.to_csv(out / f"{TAG}_aline_thresholds.csv", index=False)
    settings.to_csv(out / f"{TAG}_settings.csv", index=False)
    checks.to_csv(out / f"{TAG}_checks.csv", index=False)
    (out / f"{TAG}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    summary = summarize(trials, settings)
    sig = sig_t.groupby(KEY).agg({c: "mean" for c in ("S1", "S2", "S3", "S4", "S5", "S6", "size_lac_fit",
                                                      "size_lac_adapt", "size_aps_fit", "size_aps_adapt")}).reset_index()
    sig = sig.merge(settings[KEY + ["shift", "pool", "n_classes", "damaged"]], on=KEY)
    sp = summary[summary.method == "split"].pivot_table(index=KEY, columns="score", values="cov_mean")
    sig = sig.merge(sp.rename(columns={"lac": "split_cov_lac", "aps": "split_cov_aps", "margin": "split_cov_margin"})
                    .reset_index(), on=KEY, how="left")
    sig["fail_lac"] = sig.split_cov_lac < 1 - ALPHA - 0.02
    sig["fail_aps"] = sig.split_cov_aps < 1 - ALPHA - 0.02
    n2_lines, n2_pts, n2_hyp = n2(summary, sig_t, args)
    n3_hyp, n3_counts, n3_sec, n3_per = n3(summary, args)
    methods = method_table(summary)
    line_mean, line_at = line_summary(lines, thresholds)
    runtime = time.time() - t0
    header = (f"{len(settings)} settings | {args.n_trials} trials | alpha 0.1 | runtime {runtime / 60:.0f} min | "
              f"{args.workers} workers | numpy {np.__version__}")
    text = report(settings, summary, n2_lines, n2_hyp, n3_hyp, n3_counts, n3_sec, methods, line_at, checks, failures,
                  ident_ok, header)
    summary.to_csv(out / f"{TAG}_summary.csv", index=False)
    sig.to_csv(out / f"{TAG}_signals.csv", index=False)
    n2_lines.to_csv(out / f"{TAG}_n2_lines.csv", index=False)
    n2_pts.to_csv(out / f"{TAG}_n2_points.csv", index=False)
    pd.concat([n2_hyp, n3_counts], ignore_index=True).to_csv(
        out / f"{TAG}_counts.csv", index=False)
    n3_hyp.to_csv(out / f"{TAG}_n3_tests.csv", index=False)
    n3_sec.to_csv(out / f"{TAG}_n3_sensitivity.csv", index=False)
    n3_per.to_csv(out / f"{TAG}_n3_settings.csv", index=False)
    methods.to_csv(out / f"{TAG}_methods.csv", index=False)
    line_mean.to_csv(out / f"{TAG}_aline_lines_mean.csv", index=False)
    plots(n2_pts, n2_lines, n3_per, line_mean, out)
    (out / f"{TAG}_results_summary.txt").write_text(text + "\n")
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(runtime_seconds=runtime, numpy=np.__version__, pool=list(POOL), extra=list(EXTRA),
               stage_seconds={"labels": sum(r["seconds"] for r in res1), "agreement": sum(r["seconds"] for r in res2),
                              "lines": sum(r["seconds"] for r in res3),
                              "methods": sum(r["meta"]["seconds"] for r in res4)},
               input_files={n: str(p) for n, p in sorted(paths.items())})
    (out / f"{TAG}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(text)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
