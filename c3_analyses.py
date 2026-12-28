"""c3_analyses.py - run C3 of pre-registration 2 (osf.io/584gf): E8 (sample size) and E12 (simulated mechanisms).

E8 (section 7). The 22 damaged E4 settings, E4's design and seeds exactly. In every trial the adaptation half is
subsampled to m in {50, 100, 200, 500, 1,000, 2,000, all} points; the subsamples are nested (the first m points of
one random order of the adaptation half, a seed per trial); the evaluation half does not change. Levels with m at
least the adaptation-half size are not run (they equal "all"). At m = all every method is computed exactly as in C2.
The methods whose sets depend on the adaptation half are QTC (-T, -S), ECP-1, ECP-2, PC-hard, PC-ST, WCP, SFCP,
LS-CP and the oracle (calibrated on the m labelled adaptation points); split CP and Mondrian split CP do not use it.
  E8-H1 (count): for each method, |C(m = 500) - C(all)| <= 0.01 in at least 90% of the 22 settings.
  E8-H2 (count): for each label-free method, the median n*_L over the 22 settings is at most 200, where n*_L is the
  smallest n in {10, 20, ...} (up to the adaptation-half size) for which split CP calibrated on n labelled target
  points has an MAE no larger than the method's MAE at m = all; the MAE of that split CP comes from E1's exact
  beta-binomial law with the same evaluation-half size.
  Also reported: the trial-to-trial SD of coverage against m; the oracle at every m against the exact law; the
  analyses at alpha 0.05 and 0.2 and with APS and RAPS (secondary); the tabular settings with training seeds 1-2.
E12 (section 7). Group H: K Gaussian classes in 10 dimensions with identity covariance, K in {2, 10, 100}; class
means s_K z_k with z_k ~ N(0, I) drawn once per K and s_K giving the source Bayes classifier 80% accuracy; uniform
source class shares. Per replication: 2,000 source points each for the calibration and fitting halves, and 2,000
target points each for the adaptation and evaluation halves; 1,000 replications. Classifiers: the source Bayes
posterior and the same posterior at temperature 0.5. Shifts: covariate (exponential tilt exp(beta'x), |beta| = 1,
p(y|x) fixed, density ratio known); label (target class shares from Dirichlet(1), redrawn per replication); concept
twins (the same target points labelled y and (y + 1) mod K: the same p(x), different p(y|x)); confidence only (the
target predictions at temperature 0.5). Alpha 0.1, LAC (margin for PC). Every method, plus WCP with the true
density ratio and LS-CP with the true weights. "Restored": C >= 1 - alpha - 3 Monte Carlo standard errors.

    python c3_analyses.py --input-root /kaggle/input --out-dir results/c3
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax

import c1_analyses as C1
import c2_analyses as C2
import c_data as D
import cpshift as cp
import e4_label_free as E4
import methods as M
import methods_c as MC

ALPHAS = (0.1, 0.05, 0.2)
PRIMARY_ALPHA = 0.1
SCORES = ("lac", "aps", "raps", "margin")
PRIMARY_SCORE = C1.PRIMARY_SCORE
LABEL = {**C1.LABEL, "wcp_true": "WCP (true ratio)", "lscp_true": "LS-CP (true weights)"}
KEY = ["group", "dataset", "target", "model"]
PARTS = {"a": ("e8",), "b": ("e12",), "all": ("e8", "e12")}

# ------------------------------------------------------------------------------------------------- E8
E8_LEVELS = (50, 100, 200, 500, 1000, 2000)                       # and "all"
E8_H1_METHODS = ("qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp", "lscp", "oracle")   # + Conf-OT (C4)
E8_H2_METHODS = ("qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp", "lscp")             # + Conf-OT (C4)
E8_COST = {"sketch": 40, "v2": 9, "imagenet-r": 6}


def e8_specs() -> list[dict]:
    """The 22 damaged E4 settings (group A without ISOLET) and, for the training seeds, the same tabular models
    with seeds 1 and 2."""
    out = []
    for s in D.c2_specs(True):
        if s["dataset"] == "isolet":
            continue
        if s["group"] == "A":
            out.append({**s, "group": "E8"})
        elif s["group"] == "A-seeds" and s["model"].rsplit("_s", 1)[0] in ("lgbm", "mlp", "xgb"):
            out.append({**s, "group": "E8-seeds"})
    return out


def scalar_eval(S_ev, s_ev, y_ev, thresholds, K, counts):
    """C2.evaluate for many scalar thresholds of one score matrix in one pass: the set sizes come from one
    search of every matrix entry among the sorted thresholds (exact integer counts, so the same numbers)."""
    t = np.asarray(thresholds, dtype=np.float64)
    uniq = np.unique(t)
    idx = np.searchsorted(uniq, S_ev.reshape(-1), side="left")          # entry v <= uniq[j]  <=>  idx(v) <= j
    le = np.cumsum(np.bincount(idx, minlength=len(uniq) + 1))[: len(uniq)]
    pos = np.searchsorted(uniq, t)
    n = S_ev.shape[0]
    ok = counts >= 10
    out = []
    for ti, pi in zip(t, pos):
        covered = s_ev <= ti
        cc = cp.class_coverage(covered, y_ev, K)
        out.append(((float(covered.mean()), float(le[pi]) / n, float(np.isinf(ti)),
                     float(np.nanmin(cc[ok])) if ok.any() else np.nan), covered))
    return out


def e8_trials(job, src, tgt, X_src, X_tgt, parts, K, args, pc_seed, n_adapt):
    """All trials of one E8 setting. At m = all the thresholds are computed exactly as C2.run_trials does."""
    spec = job["spec"]
    ds, tname = spec["dataset"], spec["target"]
    levels = [m for m in E8_LEVELS if m < n_adapt] + ["all"]
    rows = []
    checks = {"pc_hard_above_accuracy": 0, "pc_hard_infinite_threshold": 0, "sfcp_outside_oracle": 0,
              "ecp_below_split": 0, "ecp_not_split_at_u_le_1": 0, "lscp_em_not_converged": 0, "trial_alpha_pairs": 0}
    for r in range(args.n_trials):
        cal, fit, ad, ev = parts(r)
        order = np.random.default_rng(cp.stable_seed(args.seed, ds, tname, "e8-sub", r)).permutation(len(ad))
        y_ev = tgt["y"][ev]
        acc_ev = float(np.mean(tgt["top"][ev] == y_ev))
        counts = np.bincount(y_ev, minlength=K)
        # PC-ST's source tuning does not depend on the target: once per alpha, keeping the generator's state
        tuned = {}
        for alpha in args.alphas:
            rng_pc = np.random.default_rng(pc_seed(r, alpha))
            u, _ = M.source_tuned_u(src["S"]["margin"][fit], src["y"][fit], src["P"][fit], alpha, rng_pc,
                                    ent=src["ent"][fit], top=src["top"][fit])
            tuned[alpha] = (u, rng_pc)
        thr, extra, label_thr = {}, {}, {}                    # key: (level, alpha, method, score)
        pi_s = MC.class_shares(src["y"][cal], K)
        for lev in levels:
            a = ad if lev == "all" else ad[order[:lev]]
            w_cal, w_ev = M.domain_classifier_weights(X_src[fit], X_tgt[a], [X_src[cal], X_tgt[ev]])
            ess = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
            pi_t, em_iter, em_ok = MC.em_label_shift(tgt["P"][a], pi_s)
            w_lab = MC.label_shift_weights(pi_t, pi_s)
            checks["lscp_em_not_converged"] += int(not em_ok)
            for alpha in args.alphas:
                L = (lev, alpha)
                for s in SCORES:
                    if lev == "all":
                        thr[L + ("split", s)] = cp.conformal_quantile(src["s"][s][cal], alpha)
                    thr[L + ("oracle", s)] = cp.conformal_quantile(tgt["s"][s][a], alpha)
                for s in ("lac", "aps", "raps"):
                    q, betas = M.qtc_thresholds(src["s"][s][cal], src["conf"][cal], tgt["conf"][a], alpha)
                    for v in ("qtc", "qtc_t", "qtc_s"):
                        thr[L + (v, s)], extra[L + (v, s)] = q[v], betas[v]
                q_split = cp.conformal_quantile(src["s"]["lac"][cal], alpha)
                for v, power in (("ecp1", 1), ("ecp2", 2)):
                    f = M.ecp_factor(tgt["P"][a], alpha, power, ent=tgt["ent"][a])
                    thr[L + (v, "lac")], extra[L + (v, "lac")] = M.ecp_lac_threshold(q_split, f), f
                thr[L + ("pc_hard", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][a], tgt["top"][a], alpha)
                u, rng_state = tuned[alpha]
                rng_pc = copy.deepcopy(rng_state)
                rand = rng_pc.integers(0, K, size=len(a))
                pl = M.pseudo_labels(tgt["P"][a], tgt["ent"][a], u, rand, tgt["top"][a])
                thr[L + ("pc_st", "margin")], extra[L + ("pc_st", "margin")] = \
                    M.pseudo_threshold(tgt["S"]["margin"][a], pl, alpha), u
                for s in ("lac", "aps", "raps"):
                    thr[L + ("wcp", s)] = M.weighted_thresholds(src["s"][s][cal], w_cal, w_ev, alpha)
                    extra[L + ("wcp", s)] = ess
                    thr[L + ("sfcp", s)] = MC.sfcp_threshold(tgt["S"][s][a], tgt["top"][a], alpha)
                    label_thr[L + ("lscp", s)] = MC.lscp_thresholds(src["s"][s][cal], src["y"][cal], w_lab, alpha)
                    extra[L + ("lscp", s)] = em_iter
                    if lev == "all":
                        label_thr[L + ("mondrian", s)] = MC.mondrian_thresholds(src["s"][s][cal], src["y"][cal],
                                                                                K, alpha)
                checks["trial_alpha_pairs"] += 1
                t_pc = thr[L + ("pc_hard", "margin")]
                if thr[L + ("sfcp", "lac")] > thr[L + ("oracle", "lac")]:
                    checks["sfcp_outside_oracle"] += 1
                for v in ("ecp1", "ecp2"):
                    if thr[L + (v, "lac")] < q_split - 1e-12:
                        checks["ecp_below_split"] += 1
                    if extra[L + (v, "lac")] == 1.0 and abs(thr[L + (v, "lac")] - q_split) > 1e-12:
                        checks["ecp_not_split_at_u_le_1"] += 1
                if not np.isfinite(t_pc):
                    checks["pc_hard_infinite_threshold"] += 1
        # evaluation: one score at a time (scalar thresholds in one pass; per-point and per-label as in C2)
        res = {}
        for s in SCORES:
            S_ev, s_ev = tgt["S"][s][ev], tgt["s"][s][ev]
            keys = [k for k, v in thr.items() if k[3] == s and np.ndim(v) == 0]
            for k, (out, covered) in zip(keys, scalar_eval(S_ev, s_ev, y_ev, [thr[k] for k in keys], K, counts)):
                res[k] = (out, covered, float(thr[k]))
            for k in [k for k, v in thr.items() if k[3] == s and np.ndim(v) == 1]:
                out, covered = C2.evaluate(S_ev, s_ev, y_ev, thr[k], K, False)
                res[k] = (out, covered, np.nan)
            for k in [k for k in label_thr if k[3] == s]:
                out, covered = C2.evaluate(S_ev, s_ev, y_ev, label_thr[k], K, True)
                res[k] = (out, covered, np.nan)
            del S_ev
        for k, (out, covered, scal) in res.items():
            lev, alpha, meth, s = k
            fc, ne = C2.fuc(covered, y_ev, K, alpha)
            m_used = n_adapt if lev == "all" else lev
            rows.append((r, alpha, str(lev), m_used, meth, s, *out, extra.get(k, np.nan), scal, fc, ne))
            if meth == "pc_hard" and np.isfinite(scal) and out[0] > acc_ev + 1e-12:
                checks["pc_hard_above_accuracy"] += 1
    cols = ["trial", "alpha", "level", "m", "method", "score", "coverage", "size", "inf_share", "worst_class",
            "extra", "thr", "fuc", "n_eligible"]
    df = pd.DataFrame(rows, columns=cols)
    for i, k in enumerate(KEY):
        df.insert(i, k, spec[k])
    return df.sort_values(["trial", "alpha", "level", "method", "score"], kind="stable").reset_index(drop=True), checks


def e8_job(job: dict, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = D.load_shift(spec, job["paths"])
    P_h, y_h, P_t, y_t = d["P_h"], d["y_h"], d["P_t"], d["y_t"]
    N, K = P_h.shape
    m = len(y_t)
    ds, tname, seed = spec["dataset"], spec["target"], args.seed
    u_h = np.random.default_rng(cp.stable_seed(seed, ds, "u")).uniform(size=N)                       # = E1, E3, E4
    u_t = np.random.default_rng(cp.stable_seed(seed, ds, "u", tname)).uniform(size=m)                  # = E3, E4
    src = C2.prepare_source(P_h, y_h, u_h, args)
    tgt = C1.prepare(P_t, y_t, u_t, args)
    X_src = d["X_h"] if d["X_h"] is not None else E4.pred_features(P_h)
    X_tgt = d["X_t"] if d["X_t"] is not None else E4.pred_features(P_t)
    n_cal = N // 2
    perms = cp.make_splits(N, args.n_trials, cp.stable_seed(seed, ds, "splits"))                       # = E1, E3, E4

    def parts(r):
        ad, ev = E4.target_halves(seed, ds, tname, r, m)
        return perms[r, :n_cal], perms[r, n_cal:], ad, ev

    def pc_seed(r, alpha):
        return cp.stable_seed(seed, ds, tname, "e4-pc", r, alpha)                                      # = E4
    n_adapt = m // 2
    df, checks = e8_trials(job, src, tgt, X_src, X_tgt, parts, K, args, pc_seed, n_adapt)
    meta = {**{k: spec[k] for k in KEY}, "n_classes": K, "n_holdout": N, "n_cal": n_cal, "n_target": m,
            "n_adapt": n_adapt, "n_eval": m - n_adapt, "damaged": True,
            "levels": "+".join(str(x) for x in E8_LEVELS if x < n_adapt) + "+all", "seconds": time.time() - t0}
    return {"exp": "e8", "trials": df, "meta": meta, "checks": {"label": job["label"], **checks}}


# ------------------------------------------------------------------------------------------------ E12
E12_K = (2, 10, 100)
E12_CLASSIFIERS = {"bayes": 1.0, "overconfident": 0.5}                 # temperature of the classifier
E12_SHIFTS = ("covariate", "label", "concept_twins", "confidence")
E12_DIM = 10
E12_SCALE = {2: 0.644, 10: 0.876, 100: 1.45}                         # source Bayes accuracy 0.80 (fixed seeds)
E12_N = 2000
E12_TILT = 1.0
E12_T_TARGET = 0.5
E12_ALPHA = 0.1
E12_LABEL_FREE = ("qtc", "qtc_t", "qtc_s", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp", "lscp")


def e12_means(K: int, seed: int) -> np.ndarray:
    return E12_SCALE[K] * np.random.default_rng(cp.stable_seed(seed, "e12-means", K)).normal(size=(K, E12_DIM))


def e12_tilt(seed: int) -> np.ndarray:
    v = np.random.default_rng(cp.stable_seed(seed, "e12-tilt")).normal(size=E12_DIM)
    return E12_TILT * v / np.linalg.norm(v)


def e12_logits(x, mu):
    return x @ mu.T - 0.5 * np.sum(mu ** 2, axis=1)                    # uniform source prior: log pi cancels


def e12_data(K: int, shift: str, rep: int, seed: int) -> dict:
    """One replication's data (shared by both classifiers): source 4,000 points, target 4,000 points (twins: the
    same points with two labellings), the true weights where the shift has them."""
    mu, beta = e12_means(K, seed), e12_tilt(seed)
    rs = np.random.default_rng(cp.stable_seed(seed, "e12-source", K, rep))
    y_s = rs.integers(0, K, 2 * E12_N)
    x_s = mu[y_s] + rs.normal(size=(2 * E12_N, E12_DIM))
    rt = np.random.default_rng(cp.stable_seed(seed, "e12-target", K, shift, rep))
    out = {"mu": mu, "beta": beta, "x_s": x_s, "y_s": y_s}
    if shift == "covariate":                                         # q(x, y) = p(x, y) exp(beta'x) / Z
        q = np.exp(mu @ beta)
        q = q / q.sum()
        y_t = rt.choice(K, size=2 * E12_N, p=q)
        x_t = mu[y_t] + beta + rt.normal(size=(2 * E12_N, E12_DIM))
        Z = np.mean(np.exp(mu @ beta)) * math.exp(0.5 * float(beta @ beta))     # E_p[exp(beta'x)]
        out["ratio"] = lambda x: np.exp(x @ beta) / Z
    elif shift == "label":
        q = rt.dirichlet(np.ones(K))
        y_t = rt.choice(K, size=2 * E12_N, p=q)
        x_t = mu[y_t] + rt.normal(size=(2 * E12_N, E12_DIM))
        out["q"] = q
    else:                                                            # twins and confidence: source distribution
        y_t = rt.integers(0, K, 2 * E12_N)
        x_t = mu[y_t] + rt.normal(size=(2 * E12_N, E12_DIM))
    out["x_t"], out["y_t"] = x_t, y_t
    if shift == "concept_twins":
        out["y_t_twin"] = (y_t + 1) % K
    return out


def e12_methods(P_s, y_s, P_t, y_t, x_s, x_t, K, rng_pc, ratio=None, q_true=None) -> tuple[dict, dict, dict]:
    """Thresholds of every method for one replication (LAC; margin for PC), alpha 0.1, with E4's halves:
    source calibration = first 2,000, fitting = last 2,000; target adaptation = first 2,000, evaluation = last."""
    a = E12_ALPHA
    cal, fit = np.arange(E12_N), np.arange(E12_N, 2 * E12_N)
    ad, ev = np.arange(E12_N), np.arange(E12_N, 2 * E12_N)
    Ss = {"lac": 1.0 - P_s, "margin": M.margin_scores(P_s)}
    St = {"lac": 1.0 - P_t, "margin": M.margin_scores(P_t)}
    ss = {k: cp.true_label_scores(v, y_s) for k, v in Ss.items()}
    st = {k: cp.true_label_scores(v, y_t) for k, v in St.items()}
    conf_s, conf_t = M.confidence(P_s), M.confidence(P_t)
    ent_s, ent_t = M.entropy(P_s), M.entropy(P_t)
    top_s, top_t = np.argmax(P_s, axis=1), np.argmax(P_t, axis=1)
    thr, extra, label_thr = {}, {}, {}
    thr["split"] = cp.conformal_quantile(ss["lac"][cal], a)
    thr["oracle"] = cp.conformal_quantile(st["lac"][ad], a)
    q, betas = M.qtc_thresholds(ss["lac"][cal], conf_s[cal], conf_t[ad], a)
    for v in ("qtc", "qtc_t", "qtc_s"):
        thr[v], extra[v] = q[v], betas[v]
    for v, power in (("ecp1", 1), ("ecp2", 2)):
        f = M.ecp_factor(P_t[ad], a, power, ent=ent_t[ad])
        thr[v], extra[v] = M.ecp_lac_threshold(thr["split"], f), f
    thr["oracle_margin"] = cp.conformal_quantile(st["margin"][ad], a)
    thr["pc_hard"] = M.pseudo_threshold(St["margin"][ad], top_t[ad], a)
    u, _ = M.source_tuned_u(Ss["margin"][fit], y_s[fit], P_s[fit], a, rng_pc, ent=ent_s[fit], top=top_s[fit])
    rand = rng_pc.integers(0, K, size=len(ad))
    pl = M.pseudo_labels(P_t[ad], ent_t[ad], u, rand, top_t[ad])
    thr["pc_st"], extra["pc_st"] = M.pseudo_threshold(St["margin"][ad], pl, a), u
    w_cal, w_ev = M.domain_classifier_weights(x_s[fit], x_t[ad], [x_s[cal], x_t[ev]])
    thr["wcp"] = M.weighted_thresholds(ss["lac"][cal], w_cal, w_ev, a)
    extra["wcp"] = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
    if ratio is not None:
        rc, re = ratio(x_s[cal]), ratio(x_t[ev])
        thr["wcp_true"] = M.weighted_thresholds(ss["lac"][cal], rc, re, a)
        extra["wcp_true"] = float(rc.sum() ** 2 / np.sum(rc ** 2) / len(rc))
    thr["sfcp"] = MC.sfcp_threshold(St["lac"][ad], top_t[ad], a)
    pi_s = MC.class_shares(y_s[cal], K)
    pi_t, em_iter, em_ok = MC.em_label_shift(P_t[ad], pi_s)
    label_thr["lscp"] = MC.lscp_thresholds(ss["lac"][cal], y_s[cal], MC.label_shift_weights(pi_t, pi_s), a)
    extra["lscp"] = em_iter
    if q_true is not None:
        w_true = MC.label_shift_weights(q_true, np.full(K, 1.0 / K))
        label_thr["lscp_true"] = MC.lscp_thresholds(ss["lac"][cal], y_s[cal], w_true, a)
    label_thr["mondrian"] = MC.mondrian_thresholds(ss["lac"][cal], y_s[cal], K, a)
    return thr, extra, label_thr, {"St": St, "st": st, "top_t": top_t, "em_ok": em_ok}


def e12_evaluate(thr, label_thr, ctx, y_t):
    ev = np.arange(E12_N, 2 * E12_N)
    y_ev = y_t[ev]
    acc = float(np.mean(ctx["top_t"][ev] == y_ev))
    out = {}
    for meth, t in list(thr.items()) + list(label_thr.items()):
        sc = "margin" if meth in ("pc_hard", "pc_st", "oracle_margin") else "lac"
        S_ev, s_ev = ctx["St"][sc][ev], ctx["st"][sc][ev]
        t = np.asarray(t, dtype=np.float64)
        if meth in label_thr:
            covered = s_ev <= t[y_ev]
            size = np.count_nonzero(S_ev <= t[None, :], axis=1).mean()
        else:
            covered = s_ev <= t
            size = np.count_nonzero(S_ev <= (t[:, None] if t.ndim else t), axis=1).mean()
        out[meth] = (float(covered.mean()), float(size), float(t) if t.ndim == 0 else np.nan)
    return out, acc


def e12_job(job: dict, args) -> dict:
    """Replications rep0 .. rep1 - 1 of one (K, shift), both classifiers."""
    t0 = time.time()
    K, shift, rep0, rep1 = job["K"], job["shift"], job["rep0"], job["rep1"]
    rows, ident = [], []
    for rep in range(rep0, rep1):
        dat = e12_data(K, shift, rep, args.seed)
        Ls, Lt = e12_logits(dat["x_s"], dat["mu"]), e12_logits(dat["x_t"], dat["mu"])
        for clf, T in E12_CLASSIFIERS.items():
            P_s = softmax(Ls / T, axis=1)
            T_t = T * (E12_T_TARGET if shift == "confidence" else 1.0)
            P_t = softmax(Lt / T_t, axis=1)
            twins = [("-", dat["y_t"])] if shift != "concept_twins" else [("A", dat["y_t"]), ("B", dat["y_t_twin"])]
            first = None
            for twin, y_t in twins:
                rng_pc = np.random.default_rng(cp.stable_seed(args.seed, "e12-pc", K, clf, shift, rep))
                thr, extra, label_thr, ctx = e12_methods(P_s, dat["y_s"], P_t, y_t, dat["x_s"], dat["x_t"], K, rng_pc,
                                                         dat.get("ratio"), dat.get("q"))
                res, acc = e12_evaluate(thr, label_thr, ctx, y_t)
                for meth, (c, s, t) in res.items():
                    rows.append((K, clf, shift, rep, twin, meth, c, s, t, extra.get(meth, np.nan), acc,
                                 int(ctx["em_ok"])))
                if first is None:
                    first = (thr, label_thr)
                else:                                                # twins: every method but the oracle identical
                    for meth in E12_LABEL_FREE + ("split", "mondrian"):
                        a = first[0].get(meth, first[1].get(meth))
                        b = thr.get(meth, label_thr.get(meth))
                        ident.append((K, clf, rep, meth, bool(np.array_equal(np.asarray(a), np.asarray(b)))))
                    ident.append((K, clf, rep, "oracle", bool(np.array_equal(first[0]["oracle"], thr["oracle"]))))
    cols = ["K", "classifier", "shift", "rep", "twin", "method", "coverage", "size", "thr", "extra", "acc", "em_ok"]
    return {"exp": "e12", "reps": pd.DataFrame(rows, columns=cols),
            "twin_identity": pd.DataFrame(ident, columns=["K", "classifier", "rep", "method", "identical"]),
            "checks": {"label": job["label"]}, "meta": {"seconds": time.time() - t0}}


# ---------------------------------------------------------------------------------------------- jobs
def _worker(args_job):
    args, job = args_job
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    try:
        return e8_job(job, args) if job["exp"] == "e8" else e12_job(job, args)
    except Exception as e:
        import traceback
        return {"error": f"{job['label']}: {type(e).__name__}: {e}\n{traceback.format_exc()}", "job": job["label"]}


def make_jobs(paths, args) -> list[dict]:
    jobs = []
    if "e8" in args.exps:
        for spec in e8_specs():
            if spec["group"] == "E8-seeds" and not args.seed_models:
                continue
            label = f"E8/{spec['group']}/{spec['dataset']}/{spec['target']}/{spec['model']}"
            cost = E8_COST.get(spec["target"], E8_COST.get(spec["dataset"], 1.5 if spec["kind"] == "cache" else 0.3))
            jobs.append({"exp": "e8", "spec": spec, "paths": paths, "label": label, "cost": cost})
    if "e12" in args.exps:
        chunk = args.e12_chunk
        for K in E12_K:
            for shift in E12_SHIFTS:
                for rep0 in range(0, args.e12_reps, chunk):
                    rep1 = min(args.e12_reps, rep0 + chunk)
                    cost = (rep1 - rep0) / 250 * {2: 0.5, 10: 0.7, 100: 1.2}[K] * (2 if shift == "concept_twins" else 1)
                    jobs.append({"exp": "e12", "K": K, "shift": shift, "rep0": rep0, "rep1": rep1, "cost": cost,
                                 "label": f"E12/K={K}/{shift}/reps {rep0}-{rep1 - 1}"})
    return sorted(jobs, key=lambda j: -j["cost"])


# ------------------------------------------------------------------------------------- E8 analysis
def oracle_mae(n: int, n_ev: int, alpha: float, _cache={}) -> tuple[float, float, float]:
    """Exact (mean coverage, SD of coverage, MAE) of split CP calibrated on n exchangeable labelled points and
    evaluated on n_ev points: coverage = X / n_ev, X ~ BetaBinomial(n_ev, k, n + 1 - k), k = ceil((n+1)(1-alpha));
    coverage 1 when k > n (infinite threshold)."""
    key = (n, n_ev, alpha)
    if key in _cache:
        return _cache[key]
    k = cp.k_index(n, alpha)
    if k > n:
        res = (1.0, 0.0, alpha)
    else:
        x = np.arange(n_ev + 1)
        pmf = stats.betabinom(n_ev, k, n + 1 - k).pmf(x)
        c = x / n_ev
        mean = float(np.sum(pmf * c))
        res = (mean, float(np.sqrt(max(0.0, np.sum(pmf * c * c) - mean * mean))),
               float(np.sum(pmf * np.abs(c - (1 - alpha)))))
    _cache[key] = res
    return res


def n_star(mae_method: float, n_adapt: int, n_ev: int, alpha: float):
    """Smallest n in {10, 20, ...} <= n_adapt with oracle MAE(n) <= the method's MAE; None = more than available."""
    for n in range(10, n_adapt + 1, 10):
        if oracle_mae(n, n_ev, alpha)[2] <= mae_method + 1e-15:
            return n
    return None


def e8_summary(trials: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    tr = trials.assign(abs_err=(trials.coverage - (1 - trials.alpha)).abs())
    g = tr.groupby(KEY + ["level", "m", "method", "score", "alpha"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), mae=("abs_err", "mean"),
              size_mean=("size", "mean"), inf_share=("inf_share", "mean"), fuc_mean=("fuc", "mean"),
              extra_mean=("extra", "mean"), n_trials=("coverage", "size")).reset_index()
    return s.merge(settings[KEY + ["n_adapt", "n_eval"]], on=KEY, how="left")


def e8_analyze(summary: pd.DataFrame, settings: pd.DataFrame, args):
    hyp, sec, nst = [], [], []

    def h1(group, alpha, score_of, label):
        out = []
        for meth in E8_H1_METHODS:
            sc = score_of(meth)
            if sc is None:
                continue
            x = summary[(summary.group == group) & (summary.method == meth) & (summary.score == sc)
                        & np.isclose(summary.alpha, alpha)]
            a = x[x.level == "500"].set_index(KEY)["cov_mean"]
            b = x[x.level == "all"].set_index(KEY)["cov_mean"]
            diff = (a - b.loc[a.index]).abs()
            k, n = int((diff <= 0.01 + 1e-12).sum()), len(diff)
            out.append({"hypothesis": "E8-H1", "analysis": label, "method": meth, "score": sc, "alpha": alpha,
                        "n": n, "value": k, "detail": f"{k} of {n}; largest |difference| {diff.max():.4f}",
                        "supported": bool(k >= 0.9 * n) if n else None})
        return out

    def h2(group, alpha, score_of, label):
        out = []
        for meth in E8_H2_METHODS:
            sc = score_of(meth)
            if sc is None:
                continue
            x = summary[(summary.group == group) & (summary.method == meth) & (summary.score == sc)
                        & np.isclose(summary.alpha, alpha)]
            vals = []
            for r in x[x.level == "all"].itertuples():
                ns = n_star(r.mae, int(r.n_adapt), int(r.n_eval), alpha)
                vals.append(math.inf if ns is None else ns)
                nst.append({"analysis": label, "group": group, "dataset": r.dataset, "target": r.target,
                            "model": r.model, "method": meth, "score": sc, "alpha": alpha, "level": "all",
                            "mae": r.mae, "n_star": ns if ns is not None else "more than available"})
            med = float(np.median(vals)) if vals else np.nan
            n_more = int(sum(np.isinf(vals)))
            out.append({"hypothesis": "E8-H2", "analysis": label, "method": meth, "score": sc, "alpha": alpha,
                        "n": len(vals), "value": med, "detail": f"median n*_L {med:g}; more than available in "
                        f"{n_more} of {len(vals)}", "supported": bool(med <= 200) if vals else None})
        return out

    prim = lambda m: PRIMARY_SCORE.get(m, "lac")
    hyp += h1("E8", PRIMARY_ALPHA, prim, "primary") + h2("E8", PRIMARY_ALPHA, prim, "primary")
    for alpha in args.alphas:                                          # secondary: other alphas and scores
        for score in ("lac", "aps", "raps"):
            if np.isclose(alpha, PRIMARY_ALPHA) and score == "lac":
                continue
            if score == "lac":
                f = prim
            else:
                f = lambda m, s=score: s if m in ("qtc", "wcp", "sfcp", "lscp", "oracle") else None
            lab = f"alpha {alpha}, {score.upper()}"
            sec += h1("E8", alpha, f, lab) + h2("E8", alpha, f, lab)
    if (settings.group == "E8-seeds").any():
        lab = "training seeds 1-2 (HAR, Online Shoppers)"
        sec += h1("E8-seeds", PRIMARY_ALPHA, prim, lab) + h2("E8-seeds", PRIMARY_ALPHA, prim, lab)
    # descriptive: SD of coverage, mean coverage and n*_L against m (primary alpha and scores)
    desc = []
    x = summary[(summary.group == "E8") & np.isclose(summary.alpha, PRIMARY_ALPHA)]
    for meth in E8_H1_METHODS + ("split", "mondrian"):
        xm = x[(x.method == meth) & (x.score == prim(meth))]
        for lev in [str(v) for v in E8_LEVELS] + ["all"]:
            xl = xm[xm.level == lev]
            if not len(xl):
                continue
            row = {"method": meth, "score": prim(meth), "level": lev, "n_settings": len(xl),
                   "median_cov": float(xl.cov_mean.median()), "median_sd": float(xl.cov_sd.median()),
                   "max_sd": float(xl.cov_sd.max()), "median_mae": float(xl.mae.median())}
            if meth in E8_H2_METHODS:
                ns = [n_star(r.mae, int(r.n_adapt), int(r.n_eval), PRIMARY_ALPHA) for r in xl.itertuples()]
                ns = [math.inf if v is None else v for v in ns]
                row["median_n_star"] = float(np.median(ns))
            desc.append(row)
    # oracle at every m against the exact law (a check, like E1)
    th = []
    xo = summary[(summary.method == "oracle")]
    for r in xo.itertuples():
        mean, sd, mae = oracle_mae(int(r.m), int(r.n_eval), float(r.alpha))
        se = sd / math.sqrt(r.n_trials)
        th.append({**{k: getattr(r, k) for k in KEY}, "level": r.level, "m": r.m, "score": r.score, "alpha": r.alpha,
                   "cov_mean": r.cov_mean, "theory_mean": mean, "z": (r.cov_mean - mean) / se if se > 0 else 0.0,
                   "mae": r.mae, "theory_mae": mae})
    return pd.DataFrame(hyp), pd.DataFrame(sec), pd.DataFrame(desc), pd.DataFrame(nst), pd.DataFrame(th)


# ------------------------------------------------------------------------------------ E12 analysis
def e12_analyze(reps: pd.DataFrame, ident: pd.DataFrame):
    g = reps.groupby(["K", "classifier", "shift", "twin", "method"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), size_mean=("size", "mean"),
              extra_mean=("extra", "mean"), n_reps=("coverage", "size")).reset_index()
    s["mc_se"] = s.cov_sd / np.sqrt(s.n_reps)
    s["restored"] = s.cov_mean >= 1 - E12_ALPHA - 3 * s.mc_se
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    for meth, shift, what in (("wcp_true", "covariate", "WCP with the true density ratio, covariate shift"),
                              ("lscp_true", "label", "LS-CP with the true weights, label shift"),
                              ("mondrian", "label", "Mondrian split CP, label shift")):
        x = s[(s.method == meth) & (s["shift"] == shift)]
        add(f"restored: {what}", len(x) == 6 and x.restored.all(),
            "; ".join(f"K={r.K} {r.classifier}: {r.cov_mean:.4f} (3 SE {3 * r.mc_se:.4f})" for r in x.itertuples()))
    # ECP = split CP when K = 2: same threshold (to 1e-12) and the same coverage and size in every replication
    k2 = reps[reps.K == 2]
    piv = k2.pivot_table(index=["classifier", "shift", "rep", "twin"], columns="method",
                         values=["thr", "coverage", "size"])
    bad = 0
    for v in ("ecp1", "ecp2"):
        bad += int(((piv["thr"][v] - piv["thr"]["split"]).abs() > 1e-12).sum())
        bad += int((piv["coverage"][v] != piv["coverage"]["split"]).sum() + (piv["size"][v] != piv["size"]["split"]).sum())
    add("ECP equals split CP when K = 2 (every replication)", bad == 0,
        f"{bad} differences in {len(piv):,} replication-targets x 2 methods")
    pc = reps[reps.method == "pc_hard"]
    fin = np.isfinite(pc.thr)
    above = int(((pc.coverage > pc.acc + 1e-12) & fin).sum())
    add("PC-hard coverage <= top-1 accuracy (every replication)", above == 0,
        f"{above} violations in {int(fin.sum()):,} replication-targets; {int((~fin).sum())} infinite thresholds")
    tw = ident.assign(identical=ident["identical"].astype(bool))
    lf = tw[tw.method != "oracle"]
    add("concept twins: every method but the oracle gives the same sets on both twins (every replication)",
        lf.identical.all(), f"{int((~lf.identical).sum())} differences in {len(lf):,} method-replications")
    orc_diff = 1 - tw[tw.method == "oracle"].identical.mean() if (tw.method == "oracle").any() else np.nan
    st = s[s["shift"] == "concept_twins"]
    both = []
    for (K, clf), x in st.groupby(["K", "classifier"]):
        for meth in E12_LABEL_FREE:
            a = x[(x.method == meth) & (x.twin == "A")]
            b = x[(x.method == meth) & (x.twin == "B")]
            if len(a) and len(b) and bool(a.restored.iloc[0]) and bool(b.restored.iloc[0]):
                both.append(f"K={K} {clf} {meth}")
    add("concept twins: no label-free method restored on both twins (oracle thresholds differ)", not both,
        f"oracle thresholds differ in {100 * orc_diff:.1f}% of replications; restored on both: "
        + (", ".join(both) if both else "none"))
    return s, pd.DataFrame(checks)


# ------------------------------------------------------------------------------------------ report
def verdict(v, yes, no) -> str:
    return "not judged (no settings)" if v is None or (isinstance(v, float) and np.isnan(v)) else (yes if v else no)


def report(e8, e12, checks, failures, header) -> str:
    L = ["===== C3 RESULTS =====", "C3 (pre-registration 2, osf.io/584gf): E8 and E12 | " + header,
         "Conf-OT is not in C3: its E8 numbers come with C4, after its reproduction gate (section 10)."]
    if failures:
        L += ["", f"FAILED JOBS ({len(failures)}), reported as failures:"] + [f"  {f.splitlines()[0]}" for f in failures]
    if e8 is not None:
        hyp, sec, desc, nst, th, settings, ch = e8
        tot = ch.drop(columns=["label"]).sum()
        L += ["", "E8 BUILT-IN LIMITS (N1 identities; every trial, alpha and m; must all be 0)"]
        for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
            L.append(f"  {k:28s} {int(tot.get(k, 0))} of {int(tot.get('trial_alpha_pairs', 0))} trial-alpha-m triples")
        L.append(f"  PC-hard thresholds that were infinite: {int(tot.get('pc_hard_infinite_threshold', 0))}")
        L.append(f"  LS-CP EM runs stopped at 1,000 iterations without reaching 1e-8: {int(tot.get('lscp_em_not_converged', 0))}")
        e8s = settings[settings.group == "E8"]
        L += ["", f"E8 SETTINGS: {len(e8s)} damaged E4 settings; adaptation halves {int(e8s.n_adapt.min()):,}-"
                  f"{int(e8s.n_adapt.max()):,} points; evaluation halves unchanged"]
        z = th
        L.append(f"  oracle against the exact law (check): |z| > 3 in {int((z.z.abs() > 3).sum())} of {len(z)} "
                 f"setting-m-alpha-score cells (about {0.0027 * len(z):.1f} expected by chance); largest |z| "
                 f"{z.z.abs().max():.2f}")
        L += ["", "E8 CONFIRMATORY PREDICTIONS (pre-registration 2, section 7; counts)"]
        for r in hyp.itertuples():
            L.append(f"{r.hypothesis:6s} {LABEL[r.method]:8s} ({r.score:6s}) {r.detail} | "
                     f"{verdict(r.supported, 'SUPPORTED', 'NOT supported')}")
        L += ["", "E8 MEAN COVERAGE, SD OF COVERAGE AND n*_L AGAINST m (medians over the 22 settings; alpha 0.1)",
              f"{'method':9s} " + " ".join(f"{lev:>17s}" for lev in [str(v) for v in E8_LEVELS] + ["all"])]
        for meth in E8_H1_METHODS + ("split", "mondrian"):
            dm = desc[desc.method == meth].set_index("level")
            cells = []
            for lev in [str(v) for v in E8_LEVELS] + ["all"]:
                if lev in dm.index:
                    r = dm.loc[lev]
                    ns = r.get("median_n_star", np.nan)
                    nss = "" if not np.isfinite(ns) and np.isnan(ns) else (" >avail" if np.isinf(ns) else f" n*{int(ns)}")
                    cells.append(f"{r.median_cov:.3f}/{r.median_sd:.3f}{nss}"[:17].rjust(17))
                else:
                    cells.append(" " * 17)
            L.append(f"{LABEL[meth][:9]:9s} " + " ".join(cells))
        L += ["", "E8 SECONDARY (not confirmatory)"]
        for r in sec.itertuples():
            L.append(f"{r.analysis[:38]:38s} {r.hypothesis:6s} {LABEL[r.method]:8s} ({r.score:6s}) {r.detail} | "
                     f"{verdict(r.supported, 'holds', 'does not hold')}")
    if e12 is not None:
        s, ch = e12
        L += ["", "E12 CHECKS (section 7; a failed check is reported as a bug or a wrong derivation)"]
        for r in ch.itertuples():
            L.append(f"  {'PASS' if r.passed else 'FAIL'}  {r.check}: {r.detail}")
        L += ["", "E12 EVERY METHOD UNDER EVERY SHIFT (mean coverage over 1,000 replications, alpha 0.1; * = restored)"]
        meths = ["split", "oracle", "qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "wcp_true", "sfcp", "lscp",
                 "lscp_true", "mondrian"]
        L.append(f"{'K':>3s} {'classifier':13s} {'shift':16s} " + " ".join(f"{LABEL[m][:8]:>8s}" for m in meths))
        for (K, clf, shift, twin), x in s.groupby(["K", "classifier", "shift", "twin"], sort=False):
            xs = x.set_index("method")
            cells = []
            for m in meths:
                if m in xs.index:
                    cells.append(f"{xs.loc[m, 'cov_mean']:7.3f}{'*' if xs.loc[m, 'restored'] else ' '}")
                else:
                    cells.append("       -")
            name = shift + ("" if twin == "-" else f" ({twin})")
            L.append(f"{K:3d} {clf:13s} {name:16s} " + " ".join(cells))
    L.append("===== END C3 RESULTS =====")
    return "\n".join(L)


def plots(e8, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if e8 is None:
        return
    desc = e8[2]
    levels = [str(v) for v in E8_LEVELS] + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for meth in ("qtc", "ecp1", "ecp2", "pc_st", "wcp", "sfcp", "lscp", "oracle"):
        d = desc[desc.method == meth].set_index("level").reindex(levels)
        x = np.arange(len(levels))
        axes[0].plot(x, d.median_cov.values, marker="o", ms=3, label=LABEL[meth])
        axes[1].plot(x, d.median_sd.values, marker="o", ms=3, label=LABEL[meth])
    for ax, t in zip(axes, ("median mean coverage", "median SD of coverage over trials")):
        ax.set_xticks(np.arange(len(levels)), levels)
        ax.set_xlabel("unlabelled adaptation points m")
        ax.set_title(t, fontsize=10)
    axes[0].axhline(0.9, color="black", lw=0.6)
    axes[1].legend(fontsize=7)
    fig.suptitle("E8: the 22 damaged E4 settings, alpha 0.1", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "c3_e8_m.png", dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------------------------------- main
def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=sorted(PARTS), default="all")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--e12-reps", type=int, default=1000)
    ap.add_argument("--e12-chunk", type=int, default=250)
    ap.add_argument("--no-seed-models", dest="seed_models", action="store_false")
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    args.exps = PARTS[args.part]
    tag = "c3" if args.part == "all" else f"c3{args.part}"
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    paths = {}
    if "e8" in args.exps:
        names = sorted({n for s in e8_specs() for n in s["files"]
                        if args.seed_models or s["group"] == "E8"})
        paths = D.locate(names, args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{tag}: all {len(paths)} input files found and match the registered manifests")
        return 0
    out = Path(args.out_dir or f"results/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(paths, args)
    print(f"{tag}: {len(jobs)} jobs ({', '.join(args.exps)}), {args.workers} workers", flush=True)
    results, failures = [], []
    payload = [(args, j) for j in jobs]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, payload), 1):
                C1._collect(res, results, failures, i, len(jobs), t0)
    else:
        for i, pj in enumerate(payload, 1):
            C1._collect(_worker(pj), results, failures, i, len(jobs), t0)
    e8 = e12 = None
    r8 = [r for r in results if r["exp"] == "e8"]
    if r8:
        trials = pd.concat([r["trials"] for r in r8], ignore_index=True).sort_values(
            KEY + ["trial", "alpha", "level", "method", "score"], kind="stable").reset_index(drop=True)
        settings = pd.DataFrame([r["meta"] for r in r8]).sort_values(KEY).reset_index(drop=True)
        ch = pd.DataFrame([r["checks"] for r in r8]).sort_values("label").reset_index(drop=True)
        summary = e8_summary(trials, settings)
        hyp, sec, desc, nst, th = e8_analyze(summary, settings, args)
        e8 = (hyp, sec, desc, nst, th, settings, ch)
        for (grp, ds), x in trials.groupby(["group", "dataset"]):
            x.to_csv(out / f"{tag}_e8_trials_{grp}_{ds}.csv.gz", index=False, float_format="%.10g", compression="gzip")
        summary.to_csv(out / f"{tag}_e8_summary.csv", index=False)
        settings.to_csv(out / f"{tag}_e8_settings.csv", index=False)
        hyp.to_csv(out / f"{tag}_e8_hypotheses.csv", index=False)
        sec.to_csv(out / f"{tag}_e8_secondary.csv", index=False)
        desc.to_csv(out / f"{tag}_e8_by_m.csv", index=False)
        nst.to_csv(out / f"{tag}_e8_n_star.csv", index=False)
        th.to_csv(out / f"{tag}_e8_oracle_theory.csv", index=False)
        ch.to_csv(out / f"{tag}_e8_checks.csv", index=False)
    r12 = [r for r in results if r["exp"] == "e12"]
    if r12:
        reps = pd.concat([r["reps"] for r in r12], ignore_index=True).sort_values(
            ["K", "classifier", "shift", "rep", "twin", "method"], kind="stable").reset_index(drop=True)
        ident = pd.concat([r["twin_identity"] for r in r12], ignore_index=True)
        s12, c12 = e12_analyze(reps, ident)
        e12 = (s12, c12)
        reps.to_csv(out / f"{tag}_e12_replications.csv.gz", index=False, float_format="%.10g", compression="gzip")
        s12.to_csv(out / f"{tag}_e12_summary.csv", index=False)
        c12.to_csv(out / f"{tag}_e12_checks.csv", index=False)
    (out / f"{tag}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    runtime = time.time() - t0
    header = (f"{args.n_trials} trials (E8) | {args.e12_reps} replications (E12) | alphas {list(args.alphas)} | "
              f"runtime {runtime / 60:.0f} min | {args.workers} workers | numpy {np.__version__}")
    text = report(e8, e12, None, failures, header)
    plots(e8, out)
    (out / f"{tag}_results_summary.txt").write_text(text + "\n")
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(tag=tag, runtime_seconds=runtime, numpy=np.__version__,
               input_files={n: str(p) for n, p in sorted(paths.items())},
               e12_fixed={"dim": E12_DIM, "scale": E12_SCALE, "n": E12_N, "tilt_norm": E12_TILT,
                          "target_temperature": E12_T_TARGET, "classifier_temperatures": E12_CLASSIFIERS})
    (out / f"{tag}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(text)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
