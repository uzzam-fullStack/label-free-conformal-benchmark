"""c1_analyses.py - run C1 of pre-registration 2 (osf.io/584gf): E5 (the cost of recalibration without shift), E6 (label shift)
and E9 (a change in confidence alone). Section numbers below refer to the registered document.

Settings (section 3): group G, one in-distribution pool per dataset and model (48); for E6 also Online
Shoppers with E4's source and target (groups A and A+, 4 models).
Trial (section 4): the pool's calibration half is E1 split r where it exists (else from
stable_seed(0, key, "c-source-halves", r)); the other half is split at random into equal fitting and target
parts, the target part into adaptation and evaluation halves. 100 trials per setting.
E6 (section 7): before halving, the target part keeps every point of the hard classes (the half of the
classes, rounded up, with the lowest coverage of split CP on the fitting half; LAC, alpha 0.1, ties by class
index) and each other point with probability 1/r, r in {2, 5, 10}.
E9 (section 7): the target's logits are divided by T in {0.5, 0.71, 1, 1.41, 2}; the source is unchanged.
Methods (section 5): E4's methods exactly (e4_label_free.py, methods.py) plus SFCP, LS-CP and Mondrian split CP
(methods_c.py). Conf-OT enters after its reproduction gate (section 10), in a later run.

    python c1_analyses.py --input-root /kaggle/input --out-dir results/c1 --workers 4
Outputs: c1_trials_<exp>.csv.gz, c1_summary.csv, c1_settings.csv, c1_hypotheses.csv, c1_secondary.csv,
c1_checks.csv, c1_results_summary.txt, c1_config.json, figures.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import c_data as D
import cpshift as cp
import e4_label_free as E4
import methods as M
import methods_c as MC

ALPHAS = (0.1, 0.05, 0.2)
PRIMARY_ALPHA = 0.1
TOL = 0.02
TEMPERATURES = (0.5, 0.71, 1.0, 1.41, 2.0)          # section 7, E9 (as registered)
SHIFT_STRENGTHS = (2, 5, 10)                       # section 7, E6
SCORES = ("lac", "aps", "raps", "margin")
PRIMARY_SCORE = {"qtc": "lac", "ecp1": "lac", "ecp2": "lac", "wcp": "lac", "pc_hard": "margin", "pc_st": "margin",
                 "sfcp": "lac", "lscp": "lac", "mondrian": "lac", "split": "lac", "oracle": "lac"}
E9_METHODS_TESTED = ("qtc", "ecp1", "ecp2", "pc_st")
KEY = ["exp", "dataset", "model", "variant"]
E6_DATASETS = ("imagenet", "isolet", "har", "shoppers", "amazon_id")
E9_DATASETS = ("imagenet", "isolet", "har", "amazon_id", "mmlu_stem", "mmlu_humanities", "mmlu_social_sciences",
               "mmlu_other")
COST = {"imagenet": 10.0, "rxrx1_id": 8.0, "isolet": 3.0, "har": 3.0, "iwildcam_id": 1.5, "amazon_id": 1.5,
        "civilcomments_val": 0.8, "shoppers": 0.3}


# ----------------------------------------------------------------------------- arrays
def prepare(P, y, u, args) -> dict:
    """Score matrices and per-point summaries of one probability array (cpshift / E4 conventions)."""
    S = E4.score_matrices(P, u, args.raps_lambda, args.raps_kreg)
    return {"P": P, "y": y, "S": S, "s": {sc: cp.true_label_scores(S[sc], y) for sc in SCORES},
            "conf": M.confidence(P), "ent": M.entropy(P), "top": np.argmax(P, axis=1)}


def e1_perms(key: str, N: int, args):
    return cp.make_splits(N, args.n_trials, cp.stable_seed(args.seed, key, "splits"))           # = E1, E3, E4


def source_perm(key: str, N: int, r: int, perms, seed: int) -> np.ndarray:
    if perms is not None:
        return perms[r]
    return np.random.default_rng(cp.stable_seed(seed, key, "c-source-halves", r)).permutation(N)


def halves(idx: np.ndarray, seed: int, *tag) -> tuple[np.ndarray, np.ndarray]:
    """(first, second) halves of idx in a random order; the first gets floor(len/2)."""
    p = np.random.default_rng(cp.stable_seed(seed, *tag)).permutation(len(idx))
    return idx[p[: len(idx) // 2]], idx[p[len(idx) // 2:]]


def noshift_parts(key: str, N: int, r: int, perms, seed: int):
    """Section 4, group G: calibration half; the rest into fitting and target parts; target into halves."""
    perm = source_perm(key, N, r, perms, seed)
    n_cal = N // 2
    cal, rest = perm[:n_cal], perm[n_cal:]
    fit, tgt = halves(rest, seed, key, "c-g-parts", r)
    return cal, fit, tgt


def hard_classes(src: dict, cal, fit, K: int, seed_alpha: float = PRIMARY_ALPHA) -> np.ndarray:
    """E6: the ceil(K/2) classes with the lowest coverage of split CP (LAC, alpha 0.1, calibration half)
    on the fitting half; ties broken by class index; classes absent from the fitting half count as easiest."""
    q = cp.conformal_quantile(src["s"]["lac"][cal], seed_alpha)
    cov = cp.class_coverage(src["s"]["lac"][fit] <= q, src["y"][fit], K)
    cov = np.where(np.isnan(cov), np.inf, cov)
    order = np.lexsort((np.arange(K), cov))                     # by coverage, then class index
    hard = np.zeros(K, dtype=bool)
    hard[order[: int(math.ceil(K / 2))]] = True
    return hard


# ----------------------------------------------------------------------------- evaluation
def evaluate_label(S_ev, s_ev, y_ev, q, K: int):
    """Like E4.evaluate, for thresholds that depend on the candidate label (LS-CP, Mondrian)."""
    q = np.asarray(q, dtype=np.float64)
    covered = s_ev <= q[y_ev]
    sizes = np.count_nonzero(S_ev <= q[None, :], axis=1)
    counts = np.bincount(y_ev, minlength=K)
    cc = cp.class_coverage(covered, y_ev, K)
    ok = counts >= 10
    return (float(covered.mean()), float(sizes.mean()), float(np.mean(np.isinf(q))),
            float(np.nanmin(cc[ok])) if ok.any() else np.nan)


def run_trials(job: dict, src: dict, tgt: dict, X_src, X_tgt, parts, K: int, args, methods, pc_tag, log_every=0):
    """All trials of one setting. parts(r) -> (cal, fit, ad, ev): indices into src (cal, fit) and tgt (ad, ev).
    Thresholds follow E4.run_setting exactly for E4's methods (same calls, same order, same seeds)."""
    rows, checks = [], {"pc_hard_above_accuracy": 0, "sfcp_outside_oracle": 0, "ecp_below_split": 0,
                        "ecp_not_split_at_u_le_1": 0, "lscp_em_not_converged": 0, "pc_hard_infinite_threshold": 0,
                        "trial_alpha_pairs": 0}
    n_sizes = []
    for r in range(args.n_trials):
        cal, fit, ad, ev = parts(r)
        n_sizes.append((len(cal), len(fit), len(ad), len(ev)))
        S_ev = {s: tgt["S"][s][ev] for s in SCORES}
        s_ev = {s: tgt["s"][s][ev] for s in SCORES}
        y_ev = tgt["y"][ev]
        acc_ev = float(np.mean(tgt["top"][ev] == y_ev))
        w_cal = w_ev = ess = None
        if "wcp" in methods:
            w_cal, w_ev = M.domain_classifier_weights(X_src[fit], X_tgt[ad], [X_src[cal], X_tgt[ev]])
            ess = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
        if "lscp" in methods:
            pi_s = MC.class_shares(src["y"][cal], K)
            pi_t, em_iter, em_ok = MC.em_label_shift(tgt["P"][ad], pi_s)
            w_lab = MC.label_shift_weights(pi_t, pi_s)
            checks["lscp_em_not_converged"] += int(not em_ok)
        for alpha in args.alphas:
            thr, extra = {}, {}
            for s in SCORES:
                thr[("split", s)] = cp.conformal_quantile(src["s"][s][cal], alpha)
                thr[("oracle", s)] = cp.conformal_quantile(tgt["s"][s][ad], alpha)
            if "qtc" in methods:
                for s in ("lac", "aps", "raps"):
                    q, betas = M.qtc_thresholds(src["s"][s][cal], src["conf"][cal], tgt["conf"][ad], alpha)
                    for v in ("qtc", "qtc_t", "qtc_s"):
                        thr[(v, s)], extra[(v, s)] = q[v], betas[v]
            if "ecp" in methods:
                for v, power in (("ecp1", 1), ("ecp2", 2)):
                    f = M.ecp_factor(tgt["P"][ad], alpha, power, ent=tgt["ent"][ad])
                    thr[(v, "lac")], extra[(v, "lac")] = M.ecp_lac_threshold(thr[("split", "lac")], f), f
            if "pc" in methods:
                thr[("pc_hard", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], tgt["top"][ad], alpha)
                rng_pc = np.random.default_rng(cp.stable_seed(args.seed, *pc_tag, r, alpha))
                u, _ = M.source_tuned_u(src["S"]["margin"][fit], src["y"][fit], src["P"][fit], alpha, rng_pc,
                                        ent=src["ent"][fit], top=src["top"][fit])
                rand = rng_pc.integers(0, K, size=len(ad))
                pl = M.pseudo_labels(tgt["P"][ad], tgt["ent"][ad], u, rand, tgt["top"][ad])
                thr[("pc_st", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], pl, alpha)
                extra[("pc_st", "margin")] = u
            if "wcp" in methods:
                for s in ("lac", "aps", "raps"):
                    thr[("wcp", s)] = M.weighted_thresholds(src["s"][s][cal], w_cal, w_ev, alpha)
                    extra[("wcp", s)] = ess
            if "sfcp" in methods:
                for s in ("lac", "aps", "raps"):
                    thr[("sfcp", s)] = MC.sfcp_threshold(tgt["S"][s][ad], tgt["top"][ad], alpha)
            label_thr = {}
            if "lscp" in methods:
                for s in ("lac", "aps", "raps"):
                    label_thr[("lscp", s)] = MC.lscp_thresholds(src["s"][s][cal], src["y"][cal], w_lab, alpha)
                    extra[("lscp", s)] = em_iter
            if "mondrian" in methods:
                for s in ("lac", "aps", "raps"):
                    label_thr[("mondrian", s)] = MC.mondrian_thresholds(src["s"][s][cal], src["y"][cal], K, alpha)
            res = {}
            for (meth, s), t in thr.items():
                res[(meth, s)] = E4.evaluate(S_ev[s], s_ev[s], y_ev, t, K)
                scal = float(t) if np.ndim(t) == 0 else np.nan
                rows.append((r, alpha, meth, s, *res[(meth, s)], extra.get((meth, s), np.nan), scal))
            for (meth, s), q in label_thr.items():
                res[(meth, s)] = evaluate_label(S_ev[s], s_ev[s], y_ev, q, K)
                rows.append((r, alpha, meth, s, *res[(meth, s)], extra.get((meth, s), np.nan), np.nan))
            # ---- built-in limits (N1 identities), checked in every trial
            checks["trial_alpha_pairs"] += 1
            if "pc" in methods:
                if not np.isfinite(thr[("pc_hard", "margin")]):      # too few adaptation points: the full label set
                    checks["pc_hard_infinite_threshold"] += 1
                elif res[("pc_hard", "margin")][0] > acc_ev + 1e-12:
                    checks["pc_hard_above_accuracy"] += 1
            if "sfcp" in methods and thr[("sfcp", "lac")] > thr[("oracle", "lac")]:
                checks["sfcp_outside_oracle"] += 1
            if "ecp" in methods:
                for v in ("ecp1", "ecp2"):
                    # 1 - (1 - q) / f can differ from q in the last digit (E4's formula): tolerance 1e-12
                    if thr[(v, "lac")] < thr[("split", "lac")] - 1e-12:
                        checks["ecp_below_split"] += 1
                    if extra[(v, "lac")] == 1.0 and abs(thr[(v, "lac")] - thr[("split", "lac")]) > 1e-12:
                        checks["ecp_not_split_at_u_le_1"] += 1
        if log_every and (r + 1) % log_every == 0:
            print(f"    {job['label']}: trial {r + 1}/{args.n_trials}", flush=True)
    cols = ["trial", "alpha", "method", "score", "coverage", "size", "inf_share", "worst_class", "extra", "thr"]
    df = pd.DataFrame(rows, columns=cols)
    for k, v in zip(KEY, (job["exp"], job["key"], job["model"], job["variant"])):
        df.insert(KEY.index(k), k, v)
    n = np.asarray(n_sizes, dtype=float).mean(axis=0)
    return df, checks, {"n_cal": n[0], "n_fit": n[1], "n_adapt": n[2], "n_eval": n[3]}


# ----------------------------------------------------------------------------- jobs
METHODS_FULL = ("qtc", "ecp", "pc", "wcp", "sfcp", "lscp", "mondrian")
METHODS_E9 = ("qtc", "ecp", "pc", "wcp", "sfcp")


def make_jobs(paths: dict, args) -> list[dict]:
    jobs = []
    for spec in D.pool_specs():
        base = {"key": spec["key"], "model": spec["model"], "spec": spec, "paths": paths}
        if "E5" in args.experiments:
            jobs.append({**base, "exp": "E5", "variant": "noshift"})
        if "E6" in args.experiments and spec["key"] in E6_DATASETS:
            for rs in SHIFT_STRENGTHS:
                jobs.append({**base, "exp": "E6", "variant": f"r={rs}", "r_shift": rs})
        if "E9" in args.experiments and spec["key"] in E9_DATASETS:
            for T in TEMPERATURES:
                jobs.append({**base, "exp": "E9", "variant": f"T={T:g}", "T": T})
    if "E6" in args.experiments:
        for m in D.TABULAR_MODELS:
            jobs.append({"key": "shoppers", "model": m, "spec": None, "paths": paths, "exp": "E6",
                         "variant": "natural"})
    if args.seed_models:                     # section 8: tabular results again with training seeds 1 and 2
        for spec in D.seed_specs():
            base = {"key": spec["key"], "model": spec["model"], "spec": spec, "paths": paths}
            if "E5" in args.experiments:
                jobs.append({**base, "exp": "E5-seeds", "variant": "noshift"})
            if "E6" in args.experiments and spec["key"] in E6_DATASETS:
                for rs in SHIFT_STRENGTHS:
                    jobs.append({**base, "exp": "E6-seeds", "variant": f"r={rs}", "r_shift": rs})
            if "E9" in args.experiments and spec["key"] in E9_DATASETS:
                for T in TEMPERATURES:
                    jobs.append({**base, "exp": "E9-seeds", "variant": f"T={T:g}", "T": T})
        if "E6" in args.experiments:
            for m in D.TABULAR_MODELS:
                for sd in (1, 2):
                    jobs.append({"key": "shoppers", "model": f"{m}_s{sd}", "spec": None, "paths": paths,
                                 "exp": "E6-seeds", "variant": "natural"})
    for j in jobs:
        j["label"] = f"{j['exp']}/{j['key']}/{j['model']}/{j['variant']}"
        j["cost"] = COST.get(j["key"], 0.3) * (1.4 if j["exp"] == "E9" else 1.0)
    return sorted(jobs, key=lambda j: -j["cost"])


def run_job(job: dict, args) -> dict:
    t0 = time.time()
    if job["variant"] == "natural":                                 # E6: Online Shoppers, E4's design exactly
        d = D.load_natural_shoppers(job["model"], job["paths"])
        N, K, m = len(d["y_h"]), d["P_h"].shape[1], len(d["y_t"])
        u_h = np.random.default_rng(cp.stable_seed(args.seed, "shoppers", "u")).uniform(size=N)       # = E4
        u_t = np.random.default_rng(cp.stable_seed(args.seed, "shoppers", "u", "target")).uniform(size=m)
        src, tgt = prepare(d["P_h"], d["y_h"], u_h, args), prepare(d["P_t"], d["y_t"], u_t, args)
        perms = e1_perms("shoppers", N, args)
        n_cal = N // 2

        def parts(r):
            ad, ev = E4.target_halves(args.seed, "shoppers", "target", r, m)
            return perms[r, :n_cal], perms[r, n_cal:], ad, ev
        df, checks, sizes = run_trials(job, src, tgt, d["X_h"], d["X_t"], parts, K, args, METHODS_FULL,
                                       ("shoppers", "target", "e4-pc"))
        meta_extra = {"n_pool": N, "n_target_total": m}
    else:
        spec = job["spec"]
        pool = D.load_pool(spec, job["paths"])
        P, y = pool["P"], pool["y"]
        N, K = P.shape
        key = spec["key"]
        u = np.random.default_rng(cp.stable_seed(args.seed, key, "u")).uniform(size=N)               # = E1, E3
        src = prepare(P, y, u, args)
        perms = e1_perms(key, N, args) if spec["e1"] else None
        T = job.get("T", 1.0)
        tgt = src if T == 1.0 else prepare(MC.temper(P, T), y, u, args)
        X_src = pool["X"] if pool["X"] is not None else E4.pred_features(P)
        X_tgt = pool["X"] if pool["X"] is not None else (X_src if T == 1.0 else E4.pred_features(tgt["P"]))
        if job["exp"].startswith("E6"):
            rs = job["r_shift"]

            def parts(r):
                cal, fit, tp = noshift_parts(key, N, r, perms, args.seed)
                hard = hard_classes(src, cal, fit, K)
                keep_p = np.where(hard[y[tp]], 1.0, 1.0 / rs)
                keep = np.random.default_rng(cp.stable_seed(args.seed, key, "e6-keep", rs, r)).random(len(tp)) < keep_p
                ad, ev = halves(tp[keep], args.seed, key, f"e6-r{rs}", "c-target-halves", r)
                return cal, fit, ad, ev
            pc_tag, methods = (key, f"e6-r{rs}", "c1-pc"), METHODS_FULL
        else:
            def parts(r):
                cal, fit, tp = noshift_parts(key, N, r, perms, args.seed)
                ad, ev = halves(tp, args.seed, key, "noshift", "c-target-halves", r)
                return cal, fit, ad, ev
            pc_tag = (key, "noshift", "c1-pc")                    # E9 shares E5's random draws at every T
            methods = METHODS_FULL if job["exp"].startswith("E5") else METHODS_E9
        df, checks, sizes = run_trials(job, src, tgt, X_src, X_tgt, parts, K, args, methods, pc_tag)
        meta_extra = {"n_pool": N}
    acc_s, conf_s = float(np.mean(src["top"] == src["y"])), float(src["conf"].mean())
    acc_t, conf_t = float(np.mean(tgt["top"] == tgt["y"])), float(tgt["conf"].mean())
    meta = {"exp": job["exp"], "dataset": job["key"], "model": job["model"], "variant": job["variant"],
            "family": job["spec"]["family"] if job["spec"] else "tabular", "n_classes": K,
            "T": job.get("T", np.nan), "r_shift": job.get("r_shift", np.nan), **meta_extra, **sizes,
            "acc_source": acc_s, "conf_source": conf_s, "acc_target": acc_t, "conf_target": conf_t,
            "delta_cal": (acc_t - conf_t) - (acc_s - conf_s), "seconds": time.time() - t0}
    return {"trials": df, "meta": meta, "checks": {"label": job["label"], **checks}}


def _worker(args_job):
    args, job = args_job
    try:
        from threadpoolctl import threadpool_limits            # one BLAS thread per worker process
        threadpool_limits(1)
    except Exception:
        pass
    try:
        return run_job(job, args)
    except Exception as e:                                          # reported as a failure, not dropped
        import traceback
        return {"error": f"{job['label']}: {type(e).__name__}: {e}\n{traceback.format_exc()}", "job": job["label"]}


# ----------------------------------------------------------------------------- summaries
def summarize(trials: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    g = trials.groupby(KEY + ["method", "score", "alpha"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_q025=("coverage", lambda x: np.quantile(x, 0.025)),
              cov_q975=("coverage", lambda x: np.quantile(x, 0.975)), size_mean=("size", "mean"),
              inf_share=("inf_share", "mean"), worst_class_mean=("worst_class", "mean"),
              extra_mean=("extra", "mean"), n_trials=("coverage", "size")).reset_index()
    orc = s[s.method == "oracle"][KEY + ["score", "alpha", "size_mean"]].rename(columns={"size_mean": "oracle_size"})
    base = s[s.method == "split"][KEY + ["score", "alpha", "cov_mean", "size_mean"]].rename(
        columns={"cov_mean": "split_cov", "size_mean": "split_size"})
    s = s.merge(orc, on=KEY + ["score", "alpha"], how="left").merge(base, on=KEY + ["score", "alpha"], how="left")
    s["size_ratio_oracle"] = s["size_mean"] / s["oracle_size"]
    s["size_ratio_split"] = s["size_mean"] / s["split_size"]
    s["delta_cov"] = s["cov_mean"] - s["split_cov"]
    s["restored"] = s["cov_mean"] >= 1 - s["alpha"] - TOL
    s["over_covering"] = s["cov_mean"] > 1 - s["alpha"] + TOL
    return s.merge(settings[KEY + ["family", "acc_source", "T", "r_shift"]], on=KEY, how="left")


def pick(summary, exp, method, alpha=PRIMARY_ALPHA, score=None, variant=None) -> pd.DataFrame:
    score = score or PRIMARY_SCORE[method]
    sel = summary[(summary.exp == exp) & (summary.method == method) & (summary.score == score)
                  & np.isclose(summary.alpha, alpha)]
    if variant is not None:
        sel = sel[sel.variant.isin(variant) if isinstance(variant, (list, tuple, set)) else sel.variant == variant]
    return sel


def sign_flip(d, n_perm=100_000, seed=0) -> float:
    """One-sided sign-flip p-value for mean(d) > 0: exact for up to 22 units, else n_perm random patterns."""
    d = np.asarray(d, dtype=np.float64)
    if len(d) <= 22:
        return E4.sign_flip_exact(d)
    rng = np.random.default_rng(seed)
    obs, hits, done = d.sum(), 0, 0
    while done < n_perm:
        k = min(10_000, n_perm - done)
        signs = rng.integers(0, 2, size=(k, len(d))) * 2 - 1
        hits += int(np.sum(signs @ d >= obs - 1e-12 * max(1.0, abs(obs))))
        done += k
    return (1 + hits) / (1 + n_perm)


def spearman0(x, y) -> float:
    """Spearman rho; 0 when either variable is constant (no trend)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    return float(stats.spearmanr(x, y).statistic)


def e9_rhos(summary, method, alpha=PRIMARY_ALPHA, score=None) -> pd.Series:
    x = pick(summary, "E9", method, alpha, score)
    out = {}
    for (d, m), g in x.groupby(["dataset", "model"]):
        g = g.sort_values("T")
        out[(d, m)] = spearman0(g["T"].values, g["cov_mean"].values) if len(g) == len(TEMPERATURES) else np.nan
    return pd.Series(out)


def analyze(summary: pd.DataFrame, settings: pd.DataFrame, args):
    """Confirmatory hypotheses of C1 (section 7: E5-H1..H3, E6-H1..H3, E9-H1) and secondary analyses."""
    hyp, sec = [], []
    # ---------------------------------------------------------------- E5 (counts)
    if "E5" in args.experiments:
        for m in ("qtc", "pc_st", "wcp"):
            x = pick(summary, "E5", m)
            ok = (x.cov_mean >= 1 - PRIMARY_ALPHA - TOL) & (x.size_ratio_split <= 1.25)
            hyp.append({"hypothesis": "E5-H1", "method": m, "score": PRIMARY_SCORE[m], "n": len(x),
                        "statistic": "no cost without shift: settings with coverage >= 0.88 and size <= 1.25 x split",
                        "value": int(ok.sum()), "detail": f"min coverage {x.cov_mean.min():.3f}; max size ratio "
                        f"{x.size_ratio_split.max():.2f}", "supported": bool(ok.all()) and len(x) > 0, "p": np.nan})
        for m in ("ecp1", "ecp2"):
            x = pick(summary, "E5", m)
            q = x[x.extra_mean >= 2]
            k = int((q.size_ratio_split > 1.25).sum())
            hyp.append({"hypothesis": "E5-H2", "method": m, "score": "lac", "n": len(q),
                        "statistic": "settings with f(u) >= 2 whose size > 1.25 x split", "value": k,
                        "detail": "no setting has f(u) >= 2: not judged" if len(q) == 0 else
                        f"{k} of {len(q)} ({k / len(q):.0%})", "supported": (k >= 0.9 * len(q)) if len(q) else None,
                        "p": np.nan})
        x = pick(summary, "E5", "sfcp")
        q = x[x.acc_source < 0.85]
        k = int((q.cov_mean < 1 - PRIMARY_ALPHA - TOL).sum())
        hyp.append({"hypothesis": "E5-H3", "method": "sfcp", "score": "lac", "n": len(q),
                    "statistic": "settings with accuracy < 0.85 where SFCP coverage < 0.88", "value": k,
                    "detail": f"{k} of {len(q)}", "supported": (k == len(q)) if len(q) else None, "p": np.nan})
    # ---------------------------------------------------------------- E6 (counts)
    if "E6" in args.experiments:
        synth = [f"r={r}" for r in SHIFT_STRENGTHS]
        for hname, m, need in (("E6-H1", "mondrian", 1.0), ("E6-H2", "lscp", 0.75)):
            x = pick(summary, "E6", m, variant=synth)
            k = int(x.restored.sum())
            hyp.append({"hypothesis": hname, "method": m, "score": "lac", "n": len(x),
                        "statistic": "synthetic label-shift settings restored", "value": k,
                        "detail": f"{k} of {len(x)} (needed {'all' if need == 1 else f'>= {need:.0%}'})",
                        "supported": (k >= need * len(x)) and len(x) > 0, "p": np.nan})
        x = pick(summary, "E6", "lscp", variant="natural")
        k = int(x.restored.sum())
        hyp.append({"hypothesis": "E6-H3", "method": "lscp", "score": "lac", "n": len(x),
                    "statistic": "Online Shoppers models restored", "value": k, "detail": f"{k} of {len(x)}",
                    "supported": k >= 3, "p": np.nan})
    # ---------------------------------------------------------------- E9 (Holm over 4)
    if "E9" in args.experiments:
        tested = []
        for m in E9_METHODS_TESTED:
            rho = e9_rhos(summary, m).dropna()
            tested.append({"hypothesis": "E9-H1", "method": m, "score": PRIMARY_SCORE[m], "n": len(rho),
                           "statistic": "mean over settings of Spearman rho(T, coverage)", "value": float(rho.mean()),
                           "detail": f"rho > 0 in {int((rho > 0).sum())} of {len(rho)}",
                           "p": sign_flip(rho.values, args.n_perm, args.seed)})
        t = pd.DataFrame(tested)
        t["p_holm"] = cp.holm(t["p"].values)
        t["supported"] = (t["p_holm"] < 0.05) & (t["value"] > 0)
        hyp += t.to_dict("records")
        x = pick(summary, "E9", "oracle")
        k = int(x.restored.sum())
        hyp.append({"hypothesis": "E9 positive control", "method": "oracle", "score": "lac", "n": len(x),
                    "statistic": "setting-temperature pairs where the oracle is restored", "value": k,
                    "detail": f"{k} of {len(x)}", "supported": k == len(x), "p": np.nan})
    hyp = pd.DataFrame(hyp)
    # ---------------------------------------------------------------- secondary (labelled as such)
    for alpha in args.alphas:
        for score in ("lac", "aps", "raps"):
            if np.isclose(alpha, PRIMARY_ALPHA) and score == "lac":
                continue
            if "E5" in args.experiments:
                for m in ("qtc", "wcp"):
                    x = pick(summary, "E5", m, alpha, score)
                    ok = (x.cov_mean >= 1 - alpha - TOL) & (x.size_ratio_split <= 1.25)
                    sec.append({"analysis": "E5-H1 rule", "method": m, "score": score, "alpha": alpha, "n": len(x),
                                "value": int(ok.sum()), "p": np.nan})
            if "E6" in args.experiments:
                for m in ("mondrian", "lscp"):
                    x = pick(summary, "E6", m, alpha, score, variant=[f"r={r}" for r in SHIFT_STRENGTHS])
                    sec.append({"analysis": "E6 restored (synthetic)", "method": m, "score": score, "alpha": alpha,
                                "n": len(x), "value": int(x.restored.sum()), "p": np.nan})
            if "E9" in args.experiments:
                for m in ("qtc",):
                    rho = e9_rhos(summary, m, alpha, score).dropna()
                    sec.append({"analysis": "E9-H1 mean rho", "method": m, "score": score, "alpha": alpha,
                                "n": len(rho), "value": float(rho.mean()), "p": sign_flip(rho.values, args.n_perm, args.seed)})
        if "E9" in args.experiments and not np.isclose(alpha, PRIMARY_ALPHA):
            for m in E9_METHODS_TESTED[1:]:
                rho = e9_rhos(summary, m, alpha).dropna()
                sec.append({"analysis": "E9-H1 mean rho", "method": m, "score": PRIMARY_SCORE[m], "alpha": alpha,
                            "n": len(rho), "value": float(rho.mean()), "p": sign_flip(rho.values, args.n_perm, args.seed)})
    if getattr(args, "seed_models", False):                      # training seeds (section 8), tabular only
        for seed_tag, exp_suffix in (("seed 0", ""), ("seeds 1-2", "-seeds")):
            def tab(x):
                return x[x.family == "tabular"]
            if "E5" in args.experiments:
                for m in ("qtc", "pc_st", "wcp"):
                    x = tab(pick(summary, "E5" + exp_suffix, m))
                    ok = (x.cov_mean >= 1 - PRIMARY_ALPHA - TOL) & (x.size_ratio_split <= 1.25)
                    sec.append({"analysis": f"E5-H1 rule, tabular, {seed_tag}", "method": m, "score": PRIMARY_SCORE[m],
                                "alpha": PRIMARY_ALPHA, "n": len(x), "value": int(ok.sum()), "p": np.nan})
            if "E6" in args.experiments:
                for m, var in (("mondrian", [f"r={r}" for r in SHIFT_STRENGTHS]), ("lscp", [f"r={r}" for r in SHIFT_STRENGTHS]),
                               ("lscp", "natural")):
                    x = tab(pick(summary, "E6" + exp_suffix, m, variant=var))
                    sec.append({"analysis": f"E6 restored, tabular {'natural' if var == 'natural' else 'synthetic'}, {seed_tag}",
                                "method": m, "score": "lac", "alpha": PRIMARY_ALPHA, "n": len(x),
                                "value": int(x.restored.sum()), "p": np.nan})
            if "E9" in args.experiments:
                for m in E9_METHODS_TESTED:
                    x = pick(summary, "E9" + exp_suffix, m)
                    x = x[x.family == "tabular"]
                    rho = pd.Series({k: spearman0(g.sort_values("T")["T"], g.sort_values("T")["cov_mean"])
                                     for k, g in x.groupby(["dataset", "model"])})
                    sec.append({"analysis": f"E9-H1 mean rho, tabular, {seed_tag}", "method": m, "score": PRIMARY_SCORE[m],
                                "alpha": PRIMARY_ALPHA, "n": len(rho), "value": float(rho.mean()) if len(rho) else np.nan,
                                "p": sign_flip(rho.values, args.n_perm, args.seed) if len(rho) else np.nan})
    if "E9" in args.experiments:                                  # dataset level (section 8)
        for m in E9_METHODS_TESTED:
            rho = e9_rhos(summary, m).dropna()
            per = rho.groupby(level=0).mean()
            k = int((per > 0).sum())
            sec.append({"analysis": "E9-H1 dataset level (sign test)", "method": m, "score": PRIMARY_SCORE[m],
                        "alpha": PRIMARY_ALPHA, "n": len(per), "value": float(per.mean()),
                        "p": float(stats.binom.sf(k - 1, len(per), 0.5))})
    return hyp, pd.DataFrame(sec)


# ----------------------------------------------------------------------------- report
LABEL = {"split": "split CP", "qtc": "QTC", "qtc_t": "QTC-T", "qtc_s": "QTC-S", "ecp1": "ECP-1", "ecp2": "ECP-2",
         "pc_hard": "PC-hard", "pc_st": "PC-ST", "wcp": "WCP", "sfcp": "SFCP", "lscp": "LS-CP",
         "mondrian": "Mondrian", "oracle": "oracle"}
TABLE_COLS = [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_hard", "margin"),
              ("pc_st", "margin"), ("wcp", "lac"), ("sfcp", "lac"), ("lscp", "lac"), ("mondrian", "lac"),
              ("oracle", "lac")]


def coverage_table(summary, exp, settings, sort_cols, title) -> list[str]:
    st = settings[settings.exp == exp].sort_values(sort_cols)
    short = {"split": "split", "qtc": "QTC", "ecp1": "ECP-1", "ecp2": "ECP-2", "pc_hard": "PC-hard", "pc_st": "PC-ST",
             "wcp": "WCP", "sfcp": "SFCP", "lscp": "LS-CP", "mondrian": "Mondr.", "oracle": "oracle"}
    L = ["", title, "setting                              " + " ".join(f"{short[m]:>7s}" for m, _ in TABLE_COLS)]
    tab = {c: pick(summary, exp, c[0], score=c[1]).set_index(KEY) for c in TABLE_COLS}
    for r in st.itertuples():
        k = (r.exp, r.dataset, r.model, r.variant)
        cells = []
        for c in TABLE_COLS:
            v = tab[c]["cov_mean"].get(k, np.nan)
            cells.append("      -" if not np.isfinite(v) else f"{v:6.3f}{'*' if v >= 1 - PRIMARY_ALPHA - TOL else ' '}")
        name = f"{r.dataset}/{r.model}" + ("" if r.variant == "noshift" else f"/{r.variant}")
        L.append(f"{name[:36]:36s} " + " ".join(cells))
    return L


def report(summary, settings, hyp, sec, checks, args, runtime, failures) -> str:
    L = ["===== C1 RESULTS =====",
         f"C1 (pre-registration 2, osf.io/584gf): {', '.join(args.experiments)} | {len(settings)} setting runs | "
         f"{args.n_trials} trials | alphas {list(args.alphas)} | runtime {runtime / 60:.0f} min | "
         f"{args.workers} workers | numpy {np.__version__}",
         "Conf-OT is not in C1: it enters only after its reproduction gate (section 10); its E5 and E9 numbers come "
         "from the run that passes the gate.",
         "E6 hard classes: lowest coverage of split CP with LAC at alpha 0.1 on the fitting part (primary configuration)."]
    if failures:
        L += ["", f"FAILED SETTING RUNS ({len(failures)}), reported as failures:"] + [f"  {f.splitlines()[0]}" for f in failures]
    tot = checks.drop(columns=["label"]).sum()
    L += ["", "BUILT-IN LIMITS (N1 identities; every trial and alpha; must all be 0)"]
    for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
        L.append(f"  {k:28s} {int(tot.get(k, 0))} of {int(tot.get('trial_alpha_pairs', 0))} trial-alpha pairs")
    L.append(f"  PC-hard thresholds that were infinite (too few adaptation points; identity not applicable): "
             f"{int(tot.get('pc_hard_infinite_threshold', 0))}")
    L.append(f"  LS-CP EM runs stopped at 1,000 iterations without reaching 1e-8: {int(tot.get('lscp_em_not_converged', 0))}")
    if "E5" in args.experiments:
        L += coverage_table(summary, "E5", settings, ["family", "dataset", "model"],
                            "E5 THE COST OF RECALIBRATION WITHOUT SHIFT: COVERAGE AT 90% (mean over trials; * = restored, >= 0.88)")
    if "E6" in args.experiments:
        L += coverage_table(summary, "E6", settings, ["dataset", "variant", "model"],
                            "E6 COVERAGE UNDER LABEL SHIFT AT 90% (r = 1/keep-rate of the easy classes)")
    if "E9" in args.experiments:
        L += ["", "E9 MEAN COVERAGE AT 90% BY TEMPERATURE (mean over the 32 settings)",
              "method      " + " ".join(f"T={T:<5g}" for T in TEMPERATURES)]
        for m, s in [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_st", "margin"),
                     ("wcp", "lac"), ("sfcp", "lac"), ("oracle", "lac")]:
            x = pick(summary, "E9", m, score=s).groupby("T")["cov_mean"].mean()
            L.append(f"{LABEL[m]:11s} " + " ".join(f"{x.get(T, np.nan):7.3f}" for T in TEMPERATURES))
    L += ["", "CONFIRMATORY PREDICTIONS (pre-registration 2, section 7)"]
    for r in hyp.itertuples():
        verdict = {True: "SUPPORTED", False: "NOT supported", None: "not judged"}[None if r.supported is None or
                                                                                (isinstance(r.supported, float) and np.isnan(r.supported)) else bool(r.supported)]
        ptxt = "" if not np.isfinite(r.p) else f" | p {r.p:.2g} | Holm {r.p_holm:.2g}"
        val = f"{int(r.value)}" if float(r.value).is_integer() and r.hypothesis != "E9-H1" else f"{r.value:+.3f}"
        L.append(f"{r.hypothesis:20s} {LABEL.get(r.method, r.method):8s} ({r.score:6s}) n={r.n:3d} {r.statistic}: "
                 f"{val} [{r.detail}]{ptxt} | {verdict}")
    L += ["", "SECONDARY AND SENSITIVITY (not confirmatory)"]
    for r in sec.itertuples():
        val = f"{r.value:+.3f}" if ("rho" in r.analysis or "dataset level" in r.analysis) else f"{int(r.value)}"
        ptxt = "" if not np.isfinite(r.p) else f" | p {r.p:.2g}"
        L.append(f"{r.analysis:32s} {LABEL.get(r.method, r.method):8s} {r.score:6s} alpha {r.alpha:<4} n={r.n:3d}: {val}{ptxt}")
    L.append("===== END C1 RESULTS =====")
    return "\n".join(L)


def plots(summary, settings, args, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = {"split": "#9aa5b1", "qtc": "#1f6fb2", "ecp1": "#2a9d8f", "ecp2": "#8ab17d", "pc_st": "#e76f51",
              "wcp": "#7b3fa0", "sfcp": "#c9a227", "lscp": "#d1495b", "mondrian": "#00798c", "oracle": "black"}
    if "E9" in args.experiments:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
        fams = [("imagenet", "ImageNet (4 models)"), ("tabular", "ISOLET + HAR (8)"), ("text", "Amazon (4)"),
                ("llm", "MMLU (16)")]
        for ax, (fam, title) in zip(axes, fams):
            for m in ("split", "qtc", "ecp1", "ecp2", "pc_st", "wcp", "sfcp", "oracle"):
                x = pick(summary, "E9", m)
                x = x[x.family == fam].groupby("T")["cov_mean"].mean()
                ax.plot(x.index, x.values, marker="o", ms=3, color=colors[m], label=LABEL[m])
            ax.axhline(1 - PRIMARY_ALPHA, color="black", lw=0.6)
            ax.set_xscale("log", base=2)
            ax.set_xticks(TEMPERATURES, [f"{t:g}" for t in TEMPERATURES])
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("target temperature T")
        axes[0].set_ylabel("mean coverage (90% target)")
        axes[-1].legend(fontsize=7, loc="lower right")
        fig.suptitle("E9: coverage when only the model's confidence on the target changes", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "c1_e9_temperature.png", dpi=150)
        plt.close(fig)
    if "E6" in args.experiments:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for m in ("split", "qtc", "pc_st", "wcp", "lscp", "mondrian", "oracle"):
            x = pick(summary, "E6", m, variant=[f"r={r}" for r in SHIFT_STRENGTHS])
            x = x.assign(r=x.variant.str[2:].astype(int)).groupby("r")["cov_mean"].mean()
            ax.plot(x.index, x.values, marker="o", color=colors[m], label=LABEL[m])
        ax.axhline(1 - PRIMARY_ALPHA, color="black", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks(SHIFT_STRENGTHS, [str(r) for r in SHIFT_STRENGTHS])
        ax.set_xlabel("label-shift strength r (easy classes kept with probability 1/r)")
        ax.set_ylabel("mean coverage over 20 settings")
        ax.legend(fontsize=7, ncol=2)
        ax.set_title("E6: coverage under label shift toward the hard classes", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "c1_e6_label_shift.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default="results/c1")
    ap.add_argument("--experiments", nargs="+", default=["E5", "E6", "E9"])
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--no-seed-models", dest="seed_models", action="store_false",
                    help="skip the training-seed sensitivity (section 8)")
    ap.add_argument("--workers", type=int, default=0, help="0 = one per CPU, at most one per 6 GB of free memory")
    args = ap.parse_args(argv)
    if args.workers <= 0:
        args.workers = default_workers()
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = D.locate(D.needed_files("E6" in args.experiments, args.seed_models), args.input_root, registry=registry)
    jobs = make_jobs(paths, args)
    print(f"C1: {len(jobs)} setting runs ({', '.join(args.experiments)}), {args.n_trials} trials each, "
          f"{args.workers} workers", flush=True)
    results, failures = [], []
    payload = [(args, j) for j in jobs]
    if args.workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
            it = pool.imap_unordered(_worker, payload)
            for i, res in enumerate(it, 1):
                _collect(res, results, failures, i, len(jobs), t0)
    else:
        for i, pj in enumerate(payload, 1):
            _collect(_worker(pj), results, failures, i, len(jobs), t0)
    if not results:
        print("no setting run finished")
        return 1
    trials = pd.concat([r["trials"] for r in results], ignore_index=True).sort_values(
        KEY + ["trial", "alpha", "method", "score"], kind="stable").reset_index(drop=True)
    settings = pd.DataFrame([r["meta"] for r in results]).sort_values(KEY).reset_index(drop=True)
    checks = pd.DataFrame([r["checks"] for r in results]).sort_values("label").reset_index(drop=True)
    bad = trials[~np.isfinite(trials["coverage"]) | ~np.isfinite(trials["size"])]
    if len(bad):
        print(f"warning: {len(bad)} trial rows with non-finite coverage or size (reported as failures)")
    summary = summarize(trials, settings)
    hyp, sec = analyze(summary, settings, args)
    for exp, g in trials.groupby("exp"):
        g.to_csv(out / f"c1_trials_{exp}.csv.gz", index=False, float_format="%.10g", compression="gzip")
    summary.to_csv(out / "c1_summary.csv", index=False)
    settings.to_csv(out / "c1_settings.csv", index=False)
    hyp.to_csv(out / "c1_hypotheses.csv", index=False)
    sec.to_csv(out / "c1_secondary.csv", index=False)
    checks.to_csv(out / "c1_checks.csv", index=False)
    (out / "c1_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    cfg = {k: v for k, v in vars(args).items()}
    cfg["input_files"] = {n: str(p) for n, p in sorted(paths.items())}
    (out / "c1_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    plots(summary, settings, args, out)
    text = report(summary, settings, hyp, sec, checks, args, time.time() - t0, failures)
    (out / "c1_results_summary.txt").write_text(text + "\n")
    print(text)
    return 0 if not failures else 2


def default_workers(gb_per_worker: float = 6.0) -> int:
    """One worker per CPU, but at most one per 6 GB of available memory (an ImageNet setting peaks near 5.3 GB)."""
    cpus = os.cpu_count() or 1
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return max(1, min(cpus, int(int(line.split()[1]) / 1e6 // gb_per_worker)))
    except OSError:
        pass
    return cpus


def _collect(res, results, failures, i, n, t0):
    if "error" in res:
        failures.append(res["error"])
        print(f"[{i}/{n}] FAILED {res['error'].splitlines()[0]}", flush=True)
        return
    results.append(res)
    el = time.time() - t0
    print(f"[{i}/{n}] {res['checks']['label']}: {res['meta']['seconds']:.0f}s | elapsed {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
