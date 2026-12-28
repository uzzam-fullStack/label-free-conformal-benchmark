"""c2_analyses.py - run C2 of pre-registration 2 (osf.io/584gf): E4b, more methods and natural shifts.

Settings (section 3): group A, E4's 25 settings; A+, CatBoost on E4's three tabular shifts; D, WILDS images
(iWildCam: ID val + ID test -> OOD val + OOD test; RxRx1: ID test -> OOD val + OOD test); E, WILDS text (Amazon:
ID val + ID test -> OOD val + OOD test; CivilComments: validation -> test); F, MMLU, leave one category out.
Section 8: the tabular settings again with R1b's training seeds 1 and 2 ("A-seeds").
Trial (section 4): E4's design. Groups A, A+ and A-seeds use E4's splits and seeds exactly, so E4's methods
reproduce E4. New datasets: source halves from stable_seed(0, dataset, "c-source-halves", r), target halves from
stable_seed(0, dataset, target, "c-target-halves", r). 100 trials, alpha 0.1 (primary), 0.05, 0.2.
Damage (section 3): E3's exact test, LAC, alpha 0.1, the whole source holdout as calibration set; two-sided,
Holm within each group; damaged = significant and below the exchangeable mean. Group A keeps E4's flags.
Methods (section 5): E4's methods exactly plus SFCP, LS-CP and Mondrian split CP. Conf-OT enters after its
reproduction gate (section 10), in C4; the E4b Holm family is final once its test is in.
For E10 (run C5), every trial row also stores the share of under-covered classes (FUC, section 6) and, for
CivilComments, the share of under-covered groups (the 16 WILDS groups).

C2 runs as two parts of about 3-4 hours each, so that each fits one Kaggle session; every hypothesis lies wholly
in one part. Part a: group A and the training seeds (E4b-H1). Part b: groups A+, D, E and F (E4b-H2 to H5).
--combine joins the parts' saved summaries (full precision) into the C2 report, identical to a single run.

    python c2_analyses.py --part a --input-root /kaggle/input --out-dir results/c2a
    python c2_analyses.py --part b --input-root /kaggle/input --out-dir results/c2b
    python c2_analyses.py --combine results/c2a results/c2b --out-dir results/c2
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

import c1_analyses as C1
import c_data as D
import cpshift as cp
import e4_label_free as E4
import methods as M
import methods_c as MC

ALPHAS = (0.1, 0.05, 0.2)
PRIMARY_ALPHA = 0.1
TOL = 0.02
SCORES = ("lac", "aps", "raps", "margin")
PRIMARY_SCORE = C1.PRIMARY_SCORE
KEY = ["group", "dataset", "target", "model"]
NEW_GROUPS = ("A+", "D", "E", "F")                            # E4b-H2 to H5
H2_METHODS = ("qtc", "ecp1", "ecp2", "pc_st", "wcp")
H3_METHODS = ("qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp")       # + Conf-OT after its gate
H5_METHODS = ("qtc", "ecp1", "ecp2", "pc_st", "wcp")                         # + Conf-OT after its gate
MIN_ELIGIBLE = 10                                                            # FUC: classes with >= 10 points
PARTS = {"a": (("A",), True), "b": (("A+", "D", "E", "F"), False), "all": (("A", "A+", "D", "E", "F"), True)}
COST = {("imagenet", "sketch"): 40, ("rxrx1", "ood"): 38, ("imagenet", "v2"): 9, ("iwildcam", "ood"): 7,
        ("imagenet-r", "target"): 5, ("amazon", "ood"): 3, ("civilcomments", "test"): 2, ("imagenet-a", "target"): 1}


# ----------------------------------------------------------------------------- arrays
def prepare_source(P, y, u, args) -> dict:
    """Source holdout: true-label scores of every score, the margin matrix (PC-ST tuning) and summaries.
    The full LAC/APS/RAPS matrices of the source are not needed and are dropped to save memory."""
    S = E4.score_matrices(P, u, args.raps_lambda, args.raps_kreg)
    s = {sc: cp.true_label_scores(S[sc], y) for sc in SCORES}
    return {"P": P, "y": y, "S": {"margin": S["margin"]}, "s": s, "conf": M.confidence(P), "ent": M.entropy(P),
            "top": np.argmax(P, axis=1)}


def fuc(covered, y, n_classes: int, alpha: float, G=None):
    """Share of under-covered classes (or groups G, n x g boolean): coverage below the 5% quantile of
    Binomial(n_c, 1-alpha)/n_c among those with >= 10 points; and the number of eligible ones."""
    if G is None:
        n = np.bincount(y, minlength=n_classes)
        k = np.bincount(y, weights=covered.astype(np.float64), minlength=n_classes)
    else:
        n = G.sum(axis=0)
        k = G.T.astype(np.float64) @ covered.astype(np.float64)
    ok = n >= MIN_ELIGIBLE
    if not ok.any():
        return np.nan, 0
    q05 = stats.binom.ppf(0.05, n[ok], 1 - alpha)
    return float(np.mean(k[ok] < q05)), int(ok.sum())


def evaluate(S_ev, s_ev, y_ev, thr, K: int, per_label: bool):
    """E4.evaluate (scalar or per-point threshold) or C1.evaluate_label (per-label), plus the covered vector."""
    t = np.asarray(thr, dtype=np.float64)
    if per_label:
        covered = s_ev <= t[y_ev]
        sizes = np.count_nonzero(S_ev <= t[None, :], axis=1)
    else:
        covered = s_ev <= t
        sizes = np.count_nonzero(S_ev <= (t[:, None] if t.ndim else t), axis=1)
    counts = np.bincount(y_ev, minlength=K)
    cc = cp.class_coverage(covered, y_ev, K)
    ok = counts >= 10
    return (float(covered.mean()), float(sizes.mean()), float(np.mean(np.isinf(t))),
            float(np.nanmin(cc[ok])) if ok.any() else np.nan), covered


def run_trials(job, src, tgt, X_src, X_tgt, parts, K, args, pc_seed, G_t=None):
    """All trials of one shifted setting: E4's methods exactly as E4.run_setting (same calls, order and seeds),
    then SFCP, LS-CP and Mondrian as in C1. pc_seed(r, alpha) gives PC-ST's random-number seed."""
    rows = []
    checks = {"pc_hard_above_accuracy": 0, "pc_hard_infinite_threshold": 0, "sfcp_outside_oracle": 0,
              "ecp_below_split": 0, "ecp_not_split_at_u_le_1": 0, "lscp_em_not_converged": 0, "trial_alpha_pairs": 0}
    for r in range(args.n_trials):
        cal, fit, ad, ev = parts(r)
        S_ev = {s: tgt["S"][s][ev] for s in SCORES}
        s_ev = {s: tgt["s"][s][ev] for s in SCORES}
        y_ev = tgt["y"][ev]
        G_ev = G_t[ev] if G_t is not None else None
        acc_ev = float(np.mean(tgt["top"][ev] == y_ev))
        w_cal, w_ev = M.domain_classifier_weights(X_src[fit], X_tgt[ad], [X_src[cal], X_tgt[ev]])
        ess = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
        pi_s = MC.class_shares(src["y"][cal], K)
        pi_t, em_iter, em_ok = MC.em_label_shift(tgt["P"][ad], pi_s)
        w_lab = MC.label_shift_weights(pi_t, pi_s)
        checks["lscp_em_not_converged"] += int(not em_ok)
        for alpha in args.alphas:
            thr, extra, label_thr = {}, {}, {}
            for s in SCORES:
                thr[("split", s)] = cp.conformal_quantile(src["s"][s][cal], alpha)
                thr[("oracle", s)] = cp.conformal_quantile(tgt["s"][s][ad], alpha)
            for s in ("lac", "aps", "raps"):
                q, betas = M.qtc_thresholds(src["s"][s][cal], src["conf"][cal], tgt["conf"][ad], alpha)
                for v in ("qtc", "qtc_t", "qtc_s"):
                    thr[(v, s)], extra[(v, s)] = q[v], betas[v]
            for v, power in (("ecp1", 1), ("ecp2", 2)):
                f = M.ecp_factor(tgt["P"][ad], alpha, power, ent=tgt["ent"][ad])
                thr[(v, "lac")], extra[(v, "lac")] = M.ecp_lac_threshold(thr[("split", "lac")], f), f
            thr[("pc_hard", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], tgt["top"][ad], alpha)
            rng_pc = np.random.default_rng(pc_seed(r, alpha))
            u, _ = M.source_tuned_u(src["S"]["margin"][fit], src["y"][fit], src["P"][fit], alpha, rng_pc,
                                    ent=src["ent"][fit], top=src["top"][fit])
            rand = rng_pc.integers(0, K, size=len(ad))
            pl = M.pseudo_labels(tgt["P"][ad], tgt["ent"][ad], u, rand, tgt["top"][ad])
            thr[("pc_st", "margin")], extra[("pc_st", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], pl, alpha), u
            for s in ("lac", "aps", "raps"):
                thr[("wcp", s)] = M.weighted_thresholds(src["s"][s][cal], w_cal, w_ev, alpha)
                extra[("wcp", s)] = ess
                thr[("sfcp", s)] = MC.sfcp_threshold(tgt["S"][s][ad], tgt["top"][ad], alpha)
                label_thr[("lscp", s)] = MC.lscp_thresholds(src["s"][s][cal], src["y"][cal], w_lab, alpha)
                extra[("lscp", s)] = em_iter
                label_thr[("mondrian", s)] = MC.mondrian_thresholds(src["s"][s][cal], src["y"][cal], K, alpha)
            res = {}
            for kind, table in ((False, thr), (True, label_thr)):
                for (meth, s), t in table.items():
                    out, covered = evaluate(S_ev[s], s_ev[s], y_ev, t, K, kind)
                    res[(meth, s)] = out
                    fc, ne = fuc(covered, y_ev, K, alpha)
                    fg, ng = fuc(covered, y_ev, K, alpha, G_ev) if G_ev is not None else (np.nan, 0)
                    scal = float(t) if np.ndim(t) == 0 else np.nan
                    rows.append((r, alpha, meth, s, *out, extra.get((meth, s), np.nan), scal, fc, ne, fg, ng))
            checks["trial_alpha_pairs"] += 1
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
    cols = ["trial", "alpha", "method", "score", "coverage", "size", "inf_share", "worst_class", "extra", "thr",
            "fuc", "n_eligible", "fuc_groups", "n_eligible_groups"]
    df = pd.DataFrame(rows, columns=cols)
    for i, k in enumerate(KEY):
        df.insert(i, k, job["spec"][k])
    return df, checks


# ----------------------------------------------------------------------------- one setting
def run_job(job: dict, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = D.load_shift(spec, job["paths"])
    P_h, y_h, P_t, y_t = d["P_h"], d["y_h"], d["P_t"], d["y_t"]
    N, K = P_h.shape
    m = len(y_t)
    ds, tname = spec["dataset"], spec["target"]
    seed = args.seed
    u_h = np.random.default_rng(cp.stable_seed(seed, ds, "u")).uniform(size=N)                       # = E1, E3, E4
    u_t = np.random.default_rng(cp.stable_seed(seed, ds, "u", tname)).uniform(size=m)                  # = E3, E4
    src = prepare_source(P_h, y_h, u_h, args)
    tgt = C1.prepare(P_t, y_t, u_t, args)
    X_src = d["X_h"] if d["X_h"] is not None else E4.pred_features(P_h)
    X_tgt = d["X_t"] if d["X_t"] is not None else E4.pred_features(P_t)
    n_cal = N // 2                                                                                     # = floor(0.5 N)
    if spec["e4_design"]:
        perms = cp.make_splits(N, args.n_trials, cp.stable_seed(seed, ds, "splits"))                   # = E1, E3, E4

        def parts(r):
            ad, ev = E4.target_halves(seed, ds, tname, r, m)
            return perms[r, :n_cal], perms[r, n_cal:], ad, ev

        def pc_seed(r, alpha):
            return cp.stable_seed(seed, ds, tname, "e4-pc", r, alpha)                                  # = E4
    else:
        def parts(r):
            perm = np.random.default_rng(cp.stable_seed(seed, ds, "c-source-halves", r)).permutation(N)
            tp = np.random.default_rng(cp.stable_seed(seed, ds, tname, "c-target-halves", r)).permutation(m)
            return perm[:n_cal], perm[n_cal:], tp[: m // 2], tp[m // 2:]

        def pc_seed(r, alpha):
            return cp.stable_seed(seed, ds, tname, "c2-pc", r, alpha)
    df, checks = run_trials(job, src, tgt, X_src, X_tgt, parts, K, args, pc_seed, d["G_t"])
    # damage (section 3): E3's analysis A, LAC at alpha 0.1, whole source holdout as calibration set
    q_full = cp.conformal_quantile(src["s"]["lac"], PRIMARY_ALPHA)
    n_cov = int(np.sum(tgt["s"]["lac"] <= q_full))
    test = cp.exact_shift_test(N, m, n_cov, PRIMARY_ALPHA)
    acc_s, conf_s = float(np.mean(src["top"] == y_h)), float(src["conf"].mean())
    acc_t, conf_t = float(np.mean(tgt["top"] == y_t)), float(tgt["conf"].mean())
    meta = {**{k: spec[k] for k in KEY}, "n_classes": K, "n_holdout": N, "n_cal": n_cal, "n_target": m,
            "n_adapt": m // 2, "n_eval": m - m // 2, "acc_source": acc_s, "conf_source": conf_s,
            "acc_target": acc_t, "conf_target": conf_t, "delta_cal": (acc_t - conf_t) - (acc_s - conf_s),
            "cov_full": n_cov / m, "theory_mean_full": test["theory_mean"], "p_under": test["p_under"],
            "p_two": test["p_two"], "n_groups": 0 if d["G_t"] is None else d["G_t"].shape[1],
            "seconds": time.time() - t0}
    return {"trials": df, "meta": meta, "checks": {"label": job["label"], **checks}}


def _worker(args_job):
    args, job = args_job
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    try:
        return run_job(job, args)
    except Exception as e:
        import traceback
        return {"error": f"{job['label']}: {type(e).__name__}: {e}\n{traceback.format_exc()}", "job": job["label"]}


def part_specs(args) -> list[dict]:
    groups, seeds = PARTS[args.part]
    return [s for s in D.c2_specs(seeds) if s["group"] in groups or s["group"] == "A-seeds"]


def make_jobs(paths, args) -> list[dict]:
    jobs = []
    for spec in part_specs(args):
        label = f"{spec['group']}/{spec['dataset']}/{spec['target']}/{spec['model']}"
        cost = COST.get((spec["dataset"], spec["target"]), 2 if spec["kind"] == "cache" else 0.3)
        jobs.append({"spec": spec, "paths": paths, "label": label, "cost": cost})
    return sorted(jobs, key=lambda j: -j["cost"])


# ----------------------------------------------------------------------------- analysis
def classify(settings: pd.DataFrame) -> pd.DataFrame:
    """Damaged flags: group A (and A-seeds) keep E4's (every shift but ISOLET); new groups by E3's test,
    Holm within the group, under-coverage only."""
    st = settings.copy()
    st["p_holm_group"] = np.nan
    st["damaged"] = False
    for g, idx in st.groupby("group").groups.items():
        if g in ("A", "A-seeds"):
            st.loc[idx, "damaged"] = st.loc[idx, "dataset"] != "isolet"
            continue
        ph = cp.holm(st.loc[idx, "p_two"].to_numpy())
        st.loc[idx, "p_holm_group"] = ph
        st.loc[idx, "damaged"] = (ph < 0.05) & (st.loc[idx, "cov_full"].to_numpy() < st.loc[idx, "theory_mean_full"].to_numpy())
    return st


def summarize(trials, settings) -> pd.DataFrame:
    g = trials.groupby(KEY + ["method", "score", "alpha"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_q025=("coverage", lambda x: np.quantile(x, 0.025)),
              cov_q975=("coverage", lambda x: np.quantile(x, 0.975)), size_mean=("size", "mean"),
              inf_share=("inf_share", "mean"), worst_class_mean=("worst_class", "mean"), extra_mean=("extra", "mean"),
              fuc_mean=("fuc", "mean"), n_eligible=("n_eligible", "mean"), fuc_groups_mean=("fuc_groups", "mean"),
              n_trials=("coverage", "size")).reset_index()
    orc = s[s.method == "oracle"][KEY + ["score", "alpha", "size_mean"]].rename(columns={"size_mean": "oracle_size"})
    base = s[s.method == "split"][KEY + ["score", "alpha", "cov_mean", "size_mean"]].rename(
        columns={"cov_mean": "split_cov", "size_mean": "split_size"})
    s = s.merge(orc, on=KEY + ["score", "alpha"], how="left").merge(base, on=KEY + ["score", "alpha"], how="left")
    s["size_ratio_oracle"] = s["size_mean"] / s["oracle_size"]
    s["size_ratio_split"] = s["size_mean"] / s["split_size"]
    s["delta_cov"] = s["cov_mean"] - s["split_cov"]
    s["restored"] = s["cov_mean"] >= 1 - s["alpha"] - TOL
    s["efficient"] = s["restored"] & (s["size_ratio_oracle"] <= 1.5)
    s["over_covering"] = s["cov_mean"] > 1 - s["alpha"] + TOL
    return s.merge(settings[KEY + ["damaged", "delta_cal"]], on=KEY, how="left")


def pick(summary, method, groups, alpha=PRIMARY_ALPHA, score=None, damaged=None) -> pd.DataFrame:
    score = score or PRIMARY_SCORE[method]
    x = summary[(summary.method == method) & (summary.score == score) & np.isclose(summary.alpha, alpha)
                & summary.group.isin(groups)]
    if damaged is not None:
        x = x[x.damaged == damaged]
    return x.set_index(KEY).sort_index()


def two_sided_sign_flip(d) -> float:
    return float(min(1.0, 2 * min(E4.sign_flip_exact(d), E4.sign_flip_exact(-np.asarray(d)))))


def h2_tests(summary, groups, args, alpha=PRIMARY_ALPHA, score_of=None):
    out = []
    for m in H2_METHODS:
        sc = (score_of or {}).get(m)
        d = pick(summary, m, groups, alpha, sc, damaged=True)["delta_cov"]
        p = C1.sign_flip(d.values, args.n_perm, args.seed) if len(d) >= 6 else np.nan
        out.append((m, sc or PRIMARY_SCORE[m], len(d), float(d.mean()) if len(d) else np.nan, p))
    return out


def analyze(summary, settings, args):
    hyp, sec = [], []
    groups_present = set(settings.group)
    new = [g for g in NEW_GROUPS if g in groups_present]
    if "A" in groups_present:                                        # E4b-H1: SFCP on E4's 22 damaged settings
        d = pick(summary, "sfcp", ["A"], damaged=True)["delta_cov"]
        hyp.append({"hypothesis": "E4b-H1", "method": "sfcp", "score": "lac", "n": len(d),
                    "statistic": "mean delta coverage vs split CP (two-sided, no predicted direction)",
                    "value": float(d.mean()), "p": two_sided_sign_flip(d.values), "kind": "test", "two_sided": True})
    if new:
        for m, sc, n, v, p in h2_tests(summary, new, args):          # E4b-H2
            hyp.append({"hypothesis": "E4b-H2", "method": m, "score": sc, "n": n, "statistic":
                        "mean delta coverage vs split CP, damaged settings of " + ", ".join(new),
                        "value": v, "p": p, "kind": "test" if n >= 6 else "descriptive (fewer than 6 settings)",
                        "two_sided": False})
        allset = settings[settings.group.isin(new)].set_index(KEY).sort_index()   # E4b-H4
        q = pick(summary, "qtc", new)
        err = q.loc[allset.index, "cov_mean"] - (1 - PRIMARY_ALPHA)
        rho, p4 = E4.spearman_perm(allset["delta_cal"].values, err.values, args.n_perm, args.seed)
        hyp.append({"hypothesis": "E4b-H4", "method": "qtc", "score": "lac", "n": len(allset),
                    "statistic": "Spearman rho (QTC coverage error vs delta_cal), all settings of " + ", ".join(new),
                    "value": rho, "p": p4, "kind": "test", "two_sided": False})
    tests = [h for h in hyp if h["kind"] == "test"]
    ph = cp.holm([h["p"] for h in tests]) if tests else []
    for h, p in zip(tests, ph):
        h["p_holm_provisional"] = p
        h["supported"] = bool(p < 0.05) if h["two_sided"] else bool(p < 0.05 and h["value"] > 0)
    if new:
        for m in H3_METHODS:                                         # E4b-H3 (count)
            x = pick(summary, m, new, damaged=True)
            k = int(x["efficient"].sum())
            lo, hi = E4.clopper_pearson(k, len(x)) if len(x) else (np.nan, np.nan)
            hyp.append({"hypothesis": "E4b-H3", "method": m, "score": PRIMARY_SCORE[m], "n": len(x),
                        "statistic": "damaged settings efficiently restored (restored, R <= 1.5)", "value": k,
                        "detail": f"{k} of {len(x)}; 95% CI {lo:.2f}-{hi:.2f}", "kind": "count",
                        "supported": (k < len(x) / 2) if len(x) else None})
        for m in H5_METHODS:                                         # E4b-H5 (count)
            x = pick(summary, m, new, damaged=False)
            ok = (x.cov_mean >= 1 - PRIMARY_ALPHA - TOL) & (x.size_ratio_split <= 1.25)
            hyp.append({"hypothesis": "E4b-H5", "method": m, "score": PRIMARY_SCORE[m], "n": len(x),
                        "statistic": "undamaged settings with coverage >= 0.88 and size <= 1.25 x split",
                        "value": int(ok.sum()), "detail": (f"min coverage {x.cov_mean.min():.3f}; max size ratio "
                                                           f"{x.size_ratio_split.max():.2f}") if len(x) else "none",
                        "kind": "count", "supported": bool(ok.all()) if len(x) else None})
    hyp = pd.DataFrame(hyp)
    # ---------------------------------------------------------- sensitivity and secondary (not confirmatory)
    if new:
        for alpha in args.alphas:
            for score in ("lac", "aps", "raps"):
                if np.isclose(alpha, PRIMARY_ALPHA) and score == "lac":
                    continue
                score_of = {m: score for m in ("qtc", "wcp")}
                for m, sc, n, v, p in h2_tests(summary, new, args, alpha, score_of):
                    if m in ("qtc", "wcp") or score == "lac":
                        sec.append({"analysis": "E4b-H2 at other alpha/score", "method": m, "score": sc, "alpha": alpha,
                                    "n": n, "value": v, "p": p})
        for left in new:                                             # leave one group out
            rest = [g for g in new if g != left]
            for m, sc, n, v, p in h2_tests(summary, rest, args):
                sec.append({"analysis": f"E4b-H2 without group {left}", "method": m, "score": sc,
                            "alpha": PRIMARY_ALPHA, "n": n, "value": v, "p": p})
            allset = settings[settings.group.isin(rest)].set_index(KEY).sort_index()
            q = pick(summary, "qtc", rest)
            if len(allset) >= 6:
                rho, p4 = E4.spearman_perm(allset["delta_cal"].values,
                                           (q.loc[allset.index, "cov_mean"] - 0.9).values, args.n_perm, args.seed)
                sec.append({"analysis": f"E4b-H4 without group {left}", "method": "qtc", "score": "lac",
                            "alpha": PRIMARY_ALPHA, "n": len(allset), "value": rho, "p": p4})
        for m in H2_METHODS:                                         # dataset level (sign test)
            x = pick(summary, m, new, damaged=True).reset_index()
            if len(x):
                per = x.groupby(["dataset", "target"])["delta_cov"].mean()
                k = int((per > 0).sum())
                sec.append({"analysis": "E4b-H2 dataset level (sign test)", "method": m, "score": PRIMARY_SCORE[m],
                            "alpha": PRIMARY_ALPHA, "n": len(per), "value": float(per.mean()),
                            "p": float(stats.binom.sf(k - 1, len(per), 0.5))})
    if "A" in groups_present:
        for alpha in args.alphas:
            for score in ("lac", "aps", "raps"):
                if np.isclose(alpha, PRIMARY_ALPHA) and score == "lac":
                    continue
                d = pick(summary, "sfcp", ["A"], alpha, score, damaged=True)["delta_cov"]
                sec.append({"analysis": "E4b-H1 SFCP at other alpha/score", "method": "sfcp", "score": score,
                            "alpha": alpha, "n": len(d), "value": float(d.mean()), "p": two_sided_sign_flip(d.values)})
    if "A-seeds" in groups_present:                                  # training seeds (section 8), tabular
        seed0 = settings[settings.group.isin(["A", "A+"]) & settings.dataset.isin(D.TABULAR)]
        models0 = sorted(set(seed0.model))                           # the same models for every seed
        mods = "+".join(models0)
        for tag, grp in (("seed 0", ["A", "A+"]), ("seeds 1-2", ["A-seeds"])):
            for m in ("sfcp",) + H2_METHODS:
                x = pick(summary, m, grp, damaged=True).reset_index()
                x = x[x.dataset.isin(D.TABULAR) & x.model.str.replace(r"_s\d+$", "", regex=True).isin(models0)]
                sec.append({"analysis": f"tabular damaged, {tag} ({mods}): mean delta coverage", "method": m,
                            "score": PRIMARY_SCORE[m], "alpha": PRIMARY_ALPHA, "n": len(x),
                            "value": float(x.delta_cov.mean()) if len(x) else np.nan,
                            "p": two_sided_sign_flip(x.delta_cov.values) if m == "sfcp" and len(x)
                            else (E4.sign_flip_exact(x.delta_cov.values) if len(x) else np.nan)})
    return hyp, pd.DataFrame(sec)


# ----------------------------------------------------------------------------- report
LABEL = C1.LABEL
COLS = [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_hard", "margin"), ("pc_st", "margin"),
        ("wcp", "lac"), ("sfcp", "lac"), ("lscp", "lac"), ("mondrian", "lac"), ("oracle", "lac")]
SHORT = {"split": "split", "qtc": "QTC", "ecp1": "ECP-1", "ecp2": "ECP-2", "pc_hard": "PC-hard", "pc_st": "PC-ST",
         "wcp": "WCP", "sfcp": "SFCP", "lscp": "LS-CP", "mondrian": "Mondr.", "oracle": "oracle"}


def short_name(r) -> str:
    """group:dataset[/target]/model, without a target that only repeats the dataset."""
    ds = r.dataset.replace("mmlu-without-", "mmlu-")
    tg = "" if r.target == "target" or r.dataset.endswith(r.target) else f"/{r.target}"
    return f"{r.group}:{ds}{tg}/{r.model}"


def report(summary, settings, hyp, sec, checks, failures, tag, header) -> str:
    T = tag.upper().replace("C2A", "C2a").replace("C2B", "C2b")
    holm = ("over the tests of this part only; the combined C2 report gives it over all of C2's tests"
            if tag != "c2" else "over C2's tests")
    L = [f"===== {T} RESULTS =====", f"{T} (pre-registration 2, osf.io/584gf): E4b | {len(settings)} settings | " + header,
         "Conf-OT is not in C2: it enters after its reproduction gate (section 10), in C4. The Holm adjustment below is "
         f"provisional, {holm}; the E4b family is final when Conf-OT's E4b-H1 test is added (8 tests, or 7 if the "
         "gate fails)."]
    if failures:
        L += ["", f"FAILED SETTINGS ({len(failures)}), reported as failures:"] + [f"  {f.splitlines()[0]}" for f in failures]
    tot = checks.drop(columns=["label"]).sum()
    L += ["", "BUILT-IN LIMITS (N1 identities; every trial and alpha; must all be 0)"]
    for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
        L.append(f"  {k:28s} {int(tot.get(k, 0))} of {int(tot.get('trial_alpha_pairs', 0))} trial-alpha pairs")
    L.append(f"  PC-hard thresholds that were infinite (identity not applicable): {int(tot.get('pc_hard_infinite_threshold', 0))}")
    L.append(f"  LS-CP EM runs stopped at 1,000 iterations without reaching 1e-8: {int(tot.get('lscp_em_not_converged', 0))}")
    L += ["", "DAMAGE (E3's exact test, LAC, alpha 0.1, whole source holdout; Holm within group; group A keeps E4's flags)"]
    for g, x in settings.groupby("group"):
        L.append(f"  group {g:8s}: {int(x.damaged.sum())} damaged of {len(x)}")
    tab = {c: summary[(summary.method == c[0]) & (summary.score == c[1]) & np.isclose(summary.alpha, PRIMARY_ALPHA)]
           .set_index(KEY) for c in COLS}
    L += ["", "COVERAGE AT 90% (mean over trials; * = restored, >= 0.88; d = damaged)",
          f"{'setting':45s} " + " ".join(f"{SHORT[m]:>7s}" for m, _ in COLS)]
    for r in settings.sort_values(["group", "dataset", "target", "model"]).itertuples():
        k = (r.group, r.dataset, r.target, r.model)
        cells = []
        for c in COLS:
            v = tab[c]["cov_mean"].get(k, np.nan)
            cells.append("      -" if not np.isfinite(v) else f"{v:6.3f}{'*' if v >= 0.88 else ' '}")
        L.append(f"{short_name(r)[:44]:44s}{'d' if r.damaged else ' '} " + " ".join(cells))
    L += ["", "CONFIRMATORY PREDICTIONS (pre-registration 2, section 7; E4b)"]
    for r in hyp.itertuples():
        sup = getattr(r, "supported", None)
        verdict = "not judged" if sup is None or (isinstance(sup, float) and np.isnan(sup)) else \
            ("SUPPORTED" if bool(sup) else "NOT supported")
        if r.kind == "test":
            if r.two_sided is True:                       # SFCP: no predicted direction
                verdict = ("SIGNIFICANT (" + ("raises" if r.value > 0 else "lowers") + " coverage)") if sup else "not significant"
            L.append(f"{r.hypothesis:7s} {LABEL[r.method]:8s} ({r.score:6s}) n={r.n:3d} {r.statistic}: {r.value:+.4f} | "
                     f"p {r.p:.2g} | provisional Holm {r.p_holm_provisional:.2g} | {verdict}")
        elif r.kind == "count":
            L.append(f"{r.hypothesis:7s} {LABEL[r.method]:8s} ({r.score:6s}) n={r.n:3d} {r.statistic}: {int(r.value)} "
                     f"[{r.detail}] | {verdict}")
        else:
            L.append(f"{r.hypothesis:7s} {LABEL[r.method]:8s} ({r.score:6s}) n={r.n:3d} {r.statistic}: "
                     f"{r.value:+.4f} | {r.kind}")
    L += ["", "SECONDARY AND SENSITIVITY (not confirmatory)"]
    for r in sec.itertuples():
        ptxt = "" if not np.isfinite(r.p) else f" | p {r.p:.2g}"
        L.append(f"{r.analysis[:52]:52s} {LABEL.get(r.method, r.method):8s} {r.score:6s} alpha {r.alpha:<4} "
                 f"n={r.n:3d}: {r.value:+.4f}{ptxt}")
    L.append(f"===== END {T} RESULTS =====")
    return "\n".join(L)


def plots(summary, settings, out: Path, tag: str = "c2"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    new = settings[settings.group.isin(NEW_GROUPS)].sort_values(["group", "dataset", "target", "model"])
    if len(new):
        colors = {"split": "#9aa5b1", "qtc": "#1f6fb2", "ecp1": "#2a9d8f", "pc_st": "#e76f51", "wcp": "#7b3fa0",
                  "sfcp": "#c9a227", "lscp": "#d1495b", "oracle": "black"}
        fig, ax = plt.subplots(figsize=(14, 4.6))
        idx = list(new.set_index(KEY).index)
        x = np.arange(len(idx))
        for i, (m, s) in enumerate([("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("pc_st", "margin"),
                                    ("wcp", "lac"), ("sfcp", "lac"), ("lscp", "lac"), ("oracle", "lac")]):
            v = summary[(summary.method == m) & (summary.score == s) & np.isclose(summary.alpha, 0.1)].set_index(KEY)
            ax.scatter(x + (i - 3.5) * 0.08, v.loc[idx, "cov_mean"].values, s=10, color=colors[m], label=LABEL[m])
        ax.axhline(0.9, color="black", lw=0.6)
        ax.set_xticks(x, [short_name(r).split(":", 1)[1] for r in new.itertuples()], rotation=90, fontsize=6)
        ax.set_ylabel("mean coverage (90% target)")
        ax.set_title("E4b: coverage on the natural shifts (groups A+, D, E, F)", fontsize=10)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_e4b_coverage.png", dpi=150)
        plt.close(fig)
        q = summary[(summary.method == "qtc") & (summary.score == "lac") & np.isclose(summary.alpha, 0.1)
                    & summary.group.isin(NEW_GROUPS)]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for g, gg in q.groupby("group"):
            ax.scatter(gg["delta_cal"], gg["cov_mean"] - 0.9, s=20, label=f"group {g}")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("change in calibration (acc - conf, target minus source)")
        ax.set_ylabel("QTC coverage error")
        ax.set_title("E4b-H4: QTC's error and the calibration change", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_e4b_h4_qtc.png", dpi=150)
        plt.close(fig)
    a = summary[(summary.group == "A") & np.isclose(summary.alpha, 0.1) & summary.damaged]
    if len(a):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        meths = [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("pc_st", "margin"), ("wcp", "lac"),
                 ("sfcp", "lac"), ("lscp", "lac"), ("mondrian", "lac")]
        vals = [a[(a.method == m) & (a.score == s)]["cov_mean"].values for m, s in meths]
        names = [LABEL[m] for m, _ in meths]
        try:
            ax.boxplot(vals, tick_labels=names)                      # matplotlib >= 3.9
        except TypeError:
            ax.boxplot(vals, labels=names)
        ax.axhline(0.9, color="black", lw=0.6)
        ax.set_ylabel("mean coverage (90% target)")
        ax.set_title("E4b-H1: E4's 22 damaged settings, the new methods beside E4's", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_e4b_h1_group_a.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def write_outputs(out, tag, summary, settings, hyp, sec, checks, failures, text):
    summary.to_csv(out / f"{tag}_summary.csv", index=False)            # full precision: --combine reads it back
    settings.to_csv(out / f"{tag}_settings.csv", index=False)
    hyp.to_csv(out / f"{tag}_hypotheses.csv", index=False)
    sec.to_csv(out / f"{tag}_secondary.csv", index=False)
    checks.to_csv(out / f"{tag}_checks.csv", index=False)
    (out / f"{tag}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    plots(summary, settings, out, tag)
    (out / f"{tag}_results_summary.txt").write_text(text + "\n")
    print(text)


def combine(dirs, out: Path) -> int:
    """C2's report from the parts' saved outputs: the union of the part summaries is the summary of a single run
    (summaries are grouped by setting, and each group lies wholly in one part)."""
    summ, sett, chk, fails, cfgs = [], [], [], [], []
    for d in map(Path, dirs):
        cfg = json.loads(next(d.glob("c2*_config.json")).read_text())
        t = cfg["tag"]
        cfgs.append(cfg)
        rt = {"float_precision": "round_trip"}                         # exact: no last-digit drift
        summ.append(pd.read_csv(d / f"{t}_summary.csv", **rt))
        sett.append(pd.read_csv(d / f"{t}_settings.csv", **rt))
        chk.append(pd.read_csv(d / f"{t}_checks.csv", **rt))
        f = (d / f"{t}_failures.txt").read_text().strip()
        fails += [] if f == "none" else f.split("\n\n")
    for k in ("n_trials", "alphas", "seed", "n_perm", "raps_lambda", "raps_kreg"):
        assert all(c[k] == cfgs[0][k] for c in cfgs), f"parts differ in {k}"
    groups = [g for c in cfgs for g in c["groups"]]
    assert len(groups) == len(set(groups)), "a group is in more than one part"
    args = argparse.Namespace(**{k: cfgs[0][k] for k in ("n_trials", "alphas", "seed", "n_perm")})
    raw = pd.concat(sett, ignore_index=True)
    settings = classify(raw.drop(columns=["p_holm_group", "damaged"])).sort_values(KEY).reset_index(drop=True)
    chk_flags = raw.set_index(KEY).loc[settings.set_index(KEY).index, "damaged"].to_numpy()
    assert np.array_equal(chk_flags, settings["damaged"].to_numpy()), "damage flags differ from the parts'"
    summary = pd.concat(summ, ignore_index=True).sort_values(KEY + ["method", "score", "alpha"]).reset_index(drop=True)
    checks = pd.concat(chk, ignore_index=True).sort_values("label").reset_index(drop=True)
    hyp, sec = analyze(summary, settings, args)
    header = (f"{args.n_trials} trials | alphas {list(args.alphas)} | combined from "
              + ", ".join(f"{c['tag']} ({c['runtime_seconds'] / 60:.0f} min, {c['workers']} workers)" for c in cfgs))
    out.mkdir(parents=True, exist_ok=True)
    text = report(summary, settings, hyp, sec, checks, fails, "c2", header)
    write_outputs(out, "c2", summary, settings, hyp, sec, checks, fails, text)
    (out / "c2_config.json").write_text(json.dumps({"tag": "c2", "combined_from": [str(d) for d in dirs],
                                                    "parts": cfgs}, indent=2, default=str))
    return 0 if not fails else 2


def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=sorted(PARTS), default="all")
    ap.add_argument("--combine", nargs="+", metavar="DIR", help="join the outputs of the parts")
    ap.add_argument("--check-inputs", action="store_true", help="only locate and check the part's input files")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    if args.combine:
        return combine(args.combine, Path(args.out_dir or "results/c2"))
    tag = "c2" if args.part == "all" else f"c2{args.part}"
    args.groups = list(PARTS[args.part][0]) + (["A-seeds"] if PARTS[args.part][1] else [])
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    specs = part_specs(args)
    paths = D.locate(sorted({n for s in specs for n in s["files"]}), args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{tag}: all {len(paths)} input files found and match the registered manifests")
        return 0
    out = Path(args.out_dir or f"results/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(paths, args)
    print(f"{tag}: {len(jobs)} settings (groups {', '.join(args.groups)}), {args.n_trials} trials each, "
          f"{args.workers} workers", flush=True)
    results, failures = [], []
    payload = [(args, j) for j in jobs]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, payload), 1):
                C1._collect(res, results, failures, i, len(jobs), t0)
    else:
        for i, pj in enumerate(payload, 1):
            C1._collect(_worker(pj), results, failures, i, len(jobs), t0)
    if not results:
        print("no setting finished")
        return 1
    trials = pd.concat([r["trials"] for r in results], ignore_index=True).sort_values(
        KEY + ["trial", "alpha", "method", "score"], kind="stable").reset_index(drop=True)
    settings = classify(pd.DataFrame([r["meta"] for r in results]).sort_values(KEY).reset_index(drop=True))
    checks = pd.DataFrame([r["checks"] for r in results]).sort_values("label").reset_index(drop=True)
    summary = summarize(trials, settings)
    hyp, sec = analyze(summary, settings, args)
    for g, x in trials.groupby("group"):
        x.to_csv(out / f"{tag}_trials_{g.replace('+', 'plus')}.csv.gz", index=False, float_format="%.10g",
                 compression="gzip")
    runtime = time.time() - t0
    header = (f"{args.n_trials} trials | alphas {list(args.alphas)} | runtime {runtime / 60:.0f} min | "
              f"{args.workers} workers | numpy {np.__version__}")
    text = report(summary, settings, hyp, sec, checks, failures, tag, header)
    write_outputs(out, tag, summary, settings, hyp, sec, checks, failures, text)
    cfg = {k: v for k, v in vars(args).items() if k != "combine"}
    cfg.update(tag=tag, runtime_seconds=runtime, numpy=np.__version__,
               input_files={n: str(p) for n, p in sorted(paths.items())})
    (out / f"{tag}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
