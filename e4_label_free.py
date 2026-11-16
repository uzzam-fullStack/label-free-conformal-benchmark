"""e4_label_free.py - E4: head-to-head comparison of label-free conformal recalibration.

Implements the pre-registered plan in PREREGISTRATION_E4.md (section numbers below refer to it).

Settings (section 3): every (dataset, target, model) found in the prediction caches; 25 expected.
Trial (section 4): source holdout split by E1 split r into a calibration half and a fitting half;
target split at random into an unlabelled adaptation half and a labelled evaluation half.
Methods (section 5): split CP, QTC (+T, +S), ECP-1/2, PC-hard, PC-ST, WCP, labelled-target oracle;
exploratory: WCP with predictive-summary features on tabular data (wcp_pred).
Outcomes (section 6), hypotheses H1-H4 (section 7), sensitivity (section 8): see analyze().

    python e4_label_free.py --cache-dir r1/caches r2/caches --features-dir r1/caches --out-dir results/e4
Outputs: e4_trials.csv, e4_summary.csv, e4_settings.csv, e4_hypotheses.csv, e4_secondary.csv,
e4_coverage.png, e4_h3_qtc.png, e4_results_summary.txt, e4_config.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import cpshift as cp
import methods as M

ALPHAS = (0.1, 0.05, 0.2)
PRIMARY_ALPHA = 0.1
TOL = 0.02                                        # restored: C >= 1 - alpha - TOL
UNDAMAGED_SHIFTS = {"isolet"}                     # section 3 (E3: no damage with LAC at alpha 0.1)
SEVERE_SHIFTS = {"sketch", "r", "a"}
PRIMARY_SCORE = {"qtc": "lac", "ecp1": "lac", "ecp2": "lac", "wcp": "lac", "pc_hard": "margin", "pc_st": "margin"}
H1_METHODS = ("qtc", "ecp1", "ecp2", "pc_st", "wcp")
H2_METHODS = ("qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp")
SCORES = ("lac", "aps", "raps", "margin")
KEY = ["dataset", "target", "model"]


def shift_name(dataset: str, target: str) -> str:
    if target != "target":
        return target                                            # imagenet -> v2, sketch
    return {"imagenet-r": "r", "imagenet-a": "a"}.get(dataset, dataset)


def pred_features(P) -> np.ndarray:
    """Predictive-summary features: the 10 largest probabilities (sorted) and the entropy."""
    P = np.asarray(P, dtype=np.float64)
    k = min(10, P.shape[1])
    top = -np.sort(-P, axis=1)[:, :k]
    return np.column_stack([top, M.entropy(P)])


def target_halves(seed: int, dataset: str, target: str, trial: int, m: int):
    """(adaptation, evaluation) index halves of the target for one trial (section 4)."""
    perm = np.random.default_rng(cp.stable_seed(seed, dataset, target, "e4-halves", trial)).permutation(m)
    return perm[: m // 2], perm[m // 2:]


def score_matrices(P, u, lam, k_reg) -> dict:
    out = {s: cp.score_matrix(P, s, u if s in ("aps", "raps") else None, lam=lam, k_reg=k_reg)
           for s in ("lac", "aps", "raps")}
    out["margin"] = M.margin_scores(P)
    return out


def evaluate(S_ev, s_ev, y_ev, thr, K: int):
    """Coverage, mean set size, share of infinite thresholds and worst-class coverage on the
    evaluation half for a scalar or per-point threshold."""
    t = np.asarray(thr, dtype=np.float64)
    covered = s_ev <= t
    sizes = np.count_nonzero(S_ev <= (t[:, None] if t.ndim else t), axis=1)
    counts = np.bincount(y_ev, minlength=K)
    cc = cp.class_coverage(covered, y_ev, K)
    ok = counts >= 10
    return (float(covered.mean()), float(sizes.mean()), float(np.mean(np.isinf(t))),
            float(np.nanmin(cc[ok])) if ok.any() else np.nan)


# ------------------------------------------------------------------------- one setting
def run_setting(c: dict, dataset: str, model: str, feats, args, log=print):
    """All trials of every target in one cache. feats: (X_holdout, X_target) for tabular, else None."""
    P_h, y_h = c["probs_holdout"], np.asarray(c["y_holdout"], dtype=np.int64)
    N, K = P_h.shape
    n_cal = int(math.floor(0.5 * N))
    perms = cp.make_splits(N, args.n_trials, cp.stable_seed(args.seed, dataset, "splits"))           # = E1/E3
    u_h = np.random.default_rng(cp.stable_seed(args.seed, dataset, "u")).uniform(size=N)                # = E1/E3
    S_h = score_matrices(P_h, u_h, args.raps_lambda, args.raps_kreg)
    s_h = {s: cp.true_label_scores(S_h[s], y_h) for s in SCORES}
    conf_h, ent_h, top_h = M.confidence(P_h), M.entropy(P_h), np.argmax(P_h, axis=1)
    X_feat_h = {"wcp": feats[0] if feats is not None else pred_features(P_h)}
    if feats is not None:
        X_feat_h["wcp_pred"] = pred_features(P_h)                                                        # exploratory
    rows, metas = [], []
    for tname in cp.target_names(c):
        t0 = time.time()
        P_t, y_t = cp.target_arrays(c, tname)
        y_t = np.asarray(y_t, dtype=np.int64)
        m = len(y_t)
        u_t = np.random.default_rng(cp.stable_seed(args.seed, dataset, "u", tname)).uniform(size=m)      # = E3
        S_t = score_matrices(P_t, u_t, args.raps_lambda, args.raps_kreg)
        s_t = {s: cp.true_label_scores(S_t[s], y_t) for s in SCORES}
        conf_t, ent_t, top_t = M.confidence(P_t), M.entropy(P_t), np.argmax(P_t, axis=1)
        X_feat_t = {"wcp": feats[1] if feats is not None else pred_features(P_t)}
        if feats is not None:
            X_feat_t["wcp_pred"] = pred_features(P_t)
        shift = shift_name(dataset, tname)
        acc_s, acc_t = float(np.mean(P_h.argmax(1) == y_h)), float(np.mean(P_t.argmax(1) == y_t))
        meta = {"dataset": dataset, "target": tname, "model": model, "shift": shift, "n_classes": K,
                "n_holdout": N, "n_cal": n_cal, "n_target": m, "n_adapt": m // 2, "n_eval": m - m // 2,
                "damaged": shift not in UNDAMAGED_SHIFTS, "severe": shift in SEVERE_SHIFTS,
                "acc_source": acc_s, "conf_source": float(conf_h.mean()), "acc_target": acc_t,
                "conf_target": float(conf_t.mean())}
        meta["delta_cal"] = (acc_t - meta["conf_target"]) - (acc_s - meta["conf_source"])
        metas.append(meta)
        for r in range(args.n_trials):
            cal, fit = perms[r, :n_cal], perms[r, n_cal:]
            ad, ev = target_halves(args.seed, dataset, tname, r, m)
            S_ev = {s: S_t[s][ev] for s in SCORES}
            s_ev = {s: s_t[s][ev] for s in SCORES}
            y_ev = y_t[ev]
            weights = {}
            for wname in X_feat_h:
                w_cal, w_ev = M.domain_classifier_weights(X_feat_h[wname][fit], X_feat_t[wname][ad],
                                                          [X_feat_h[wname][cal], X_feat_t[wname][ev]])
                weights[wname] = (w_cal, w_ev, float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal)))
            pl_hard = top_t[ad]
            for alpha in args.alphas:
                thr, extra = {}, {}
                for s in SCORES:
                    thr[("split", s)] = cp.conformal_quantile(s_h[s][cal], alpha)
                    thr[("oracle", s)] = cp.conformal_quantile(s_t[s][ad], alpha)
                for s in ("lac", "aps", "raps"):
                    q, betas = M.qtc_thresholds(s_h[s][cal], conf_h[cal], conf_t[ad], alpha)
                    for v in ("qtc", "qtc_t", "qtc_s"):
                        thr[(v, s)], extra[(v, s)] = q[v], betas[v]
                for v, power in (("ecp1", 1), ("ecp2", 2)):
                    f = M.ecp_factor(P_t[ad], alpha, power, ent=ent_t[ad])
                    thr[(v, "lac")], extra[(v, "lac")] = M.ecp_lac_threshold(thr[("split", "lac")], f), f
                thr[("pc_hard", "margin")] = M.pseudo_threshold(S_t["margin"][ad], pl_hard, alpha)
                rng_pc = np.random.default_rng(cp.stable_seed(args.seed, dataset, tname, "e4-pc", r, alpha))
                u, _ = M.source_tuned_u(S_h["margin"][fit], y_h[fit], P_h[fit], alpha, rng_pc,
                                        ent=ent_h[fit], top=top_h[fit])
                rand = rng_pc.integers(0, K, size=len(ad))
                pl = M.pseudo_labels(P_t[ad], ent_t[ad], u, rand, top_t[ad])
                thr[("pc_st", "margin")], extra[("pc_st", "margin")] = M.pseudo_threshold(S_t["margin"][ad], pl, alpha), u
                for wname, (w_cal, w_ev, ess) in weights.items():
                    for s in (("lac", "aps", "raps") if wname == "wcp" else ("lac",)):
                        thr[(wname, s)] = M.weighted_thresholds(s_h[s][cal], w_cal, w_ev, alpha)
                        extra[(wname, s)] = ess
                for (meth, s), t in thr.items():
                    cov, size, inf, worst = evaluate(S_ev[s], s_ev[s], y_ev, t, K)
                    rows.append((dataset, tname, model, r, alpha, meth, s, cov, size, inf, worst,
                                 extra.get((meth, s), np.nan)))
        log(f"  {dataset}/{tname}/{model}: {args.n_trials} trials | split LAC {np.mean([x[7] for x in rows if x[1] == tname and x[5] == 'split' and x[6] == 'lac' and x[4] == PRIMARY_ALPHA]):.3f} "
            f"| oracle LAC {np.mean([x[7] for x in rows if x[1] == tname and x[5] == 'oracle' and x[6] == 'lac' and x[4] == PRIMARY_ALPHA]):.3f} | {time.time() - t0:.0f}s", flush=True)
    cols = KEY + ["trial", "alpha", "method", "score", "coverage", "size", "inf_share", "worst_class", "extra"]
    return pd.DataFrame(rows, columns=cols), metas


# ------------------------------------------------------------------------- summaries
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
    s["delta_cov"] = s["cov_mean"] - s["split_cov"]
    s["restored"] = s["cov_mean"] >= 1 - s["alpha"] - TOL
    s["over_covering"] = s["cov_mean"] > 1 - s["alpha"] + TOL
    return s.merge(settings[KEY + ["shift", "damaged", "severe"]], on=KEY, how="left")


# ------------------------------------------------------------------------- tests
def sign_flip_exact(d) -> float:
    """One-sided exact sign-flip p-value for mean(d) > 0 (all 2^n sign patterns)."""
    d = np.asarray(d, dtype=np.float64)
    obs = d.sum()
    half = len(d) // 2

    def sums(x):
        out = np.zeros(1)
        for v in x:
            out = np.concatenate([out + v, out - v])
        return out
    a, b = sums(d[:half]), np.sort(sums(d[half:]))
    # count pairs with a_i + b_j >= obs - tiny
    need = obs - a - 1e-12 * max(1.0, abs(obs))
    count = np.sum(len(b) - np.searchsorted(b, need, side="left"))
    return float(count / (len(a) * len(b)))


def spearman_perm(x, y, n_perm=100_000, seed=0):
    """Spearman rho and one-sided permutation p-value for rho > 0."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    rxc = (rx - rx.mean()) / rx.std()
    ryc = (ry - ry.mean()) / ry.std()
    hits, done, chunk = 0, 0, 10_000
    while done < n_perm:
        k = min(chunk, n_perm - done)
        perm = np.argsort(rng.random((k, len(ry))), axis=1)
        r = (rxc[None, :] * ryc[perm]).mean(axis=1)
        hits += int(np.sum(r >= rho - 1e-12))
        done += k
    return rho, (1 + hits) / (1 + n_perm)


def clopper_pearson(k: int, n: int, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def primary(summary: pd.DataFrame, method: str, alpha=PRIMARY_ALPHA, score=None) -> pd.DataFrame:
    score = score or PRIMARY_SCORE[method]
    sel = summary[(summary.method == method) & (summary.score == score) & np.isclose(summary.alpha, alpha)]
    return sel.set_index(KEY)


def analyze(summary: pd.DataFrame, settings: pd.DataFrame, n_perm=100_000, seed=0):
    """Confirmatory H1-H4 (section 7), sensitivity (section 8), secondary analyses."""
    rows = []
    st = settings.set_index(KEY)
    damaged = st[st.damaged].index
    severe = st[st.severe].index
    undamaged = st[~st.damaged].index
    for m in H1_METHODS:                                                               # H1
        d = primary(summary, m).loc[damaged, "delta_cov"]
        rows.append({"hypothesis": "H1", "method": m, "score": PRIMARY_SCORE[m], "n": len(d),
                     "statistic": "mean delta coverage", "value": float(d.mean()), "p": sign_flip_exact(d.values)})
    qtc = primary(summary, "qtc")                                                       # H3
    err = qtc.loc[st.index, "cov_mean"] - (1 - PRIMARY_ALPHA)
    rho, p3 = spearman_perm(st["delta_cal"].values, err.values, n_perm, seed)
    rows.append({"hypothesis": "H3", "method": "qtc", "score": "lac", "n": len(st),
                 "statistic": "Spearman rho (QTC coverage error vs delta_cal)", "value": rho, "p": p3})
    hyp = pd.DataFrame(rows)
    hyp["p_holm"] = cp.holm(hyp["p"].values)
    hyp["supported"] = (hyp["p_holm"] < 0.05) & (hyp["value"] > 0)
    pred = []
    for m in H2_METHODS:                                                               # H2
        k = int(primary(summary, m).loc[severe, "restored"].sum())
        lo, hi = clopper_pearson(k, len(severe))
        pred.append({"hypothesis": "H2", "method": m, "score": PRIMARY_SCORE[m], "n": len(severe),
                     "statistic": "settings restored", "value": k, "ci_low": lo, "ci_high": hi, "supported": k <= 5})
    for m in H2_METHODS:                                                               # H4
        x = primary(summary, m).loc[undamaged]
        ok_cov = bool((x["cov_mean"] >= 1 - PRIMARY_ALPHA - TOL).all())
        ok_size = bool((x["size_mean"] <= 1.25 * x["split_size"]).all())
        pred.append({"hypothesis": "H4", "method": m, "score": PRIMARY_SCORE[m], "n": len(x),
                     "statistic": "min coverage / max size ratio vs split",
                     "value": float(x["cov_mean"].min()), "ci_low": np.nan,
                     "ci_high": float((x["size_mean"] / x["split_size"]).max()), "supported": ok_cov and ok_size})
    hyp = pd.concat([hyp, pd.DataFrame(pred)], ignore_index=True)

    sec = []                                                                           # section 8 + secondary
    rn50_img = [i for i in damaged if i[2] == "resnet50" and i[0].startswith("imagenet")]
    for m in H1_METHODS:
        d = primary(summary, m).loc[damaged].drop(index=rn50_img)["delta_cov"]
        sec.append({"analysis": "H1 without ResNet-50 image settings", "method": m, "score": PRIMARY_SCORE[m],
                    "alpha": PRIMARY_ALPHA, "n": len(d), "value": float(d.mean()), "p": sign_flip_exact(d.values)})
        x = primary(summary, m).loc[damaged]
        per_shift = x.groupby("shift")["delta_cov"].mean()
        k_pos = int((per_shift > 0).sum())
        sec.append({"analysis": "H1 dataset level (sign test)", "method": m, "score": PRIMARY_SCORE[m],
                    "alpha": PRIMARY_ALPHA, "n": len(per_shift), "value": float(per_shift.mean()),
                    "p": float(stats.binom.sf(k_pos - 1, len(per_shift), 0.5))})
    sev_wo = [i for i in severe if i[2] != "resnet50"]
    for m in H2_METHODS:
        sec.append({"analysis": "H2 without ResNet-50 image settings", "method": m, "score": PRIMARY_SCORE[m],
                    "alpha": PRIMARY_ALPHA, "n": len(sev_wo),
                    "value": int(primary(summary, m).loc[sev_wo, "restored"].sum()), "p": np.nan})
    for alpha in sorted(a for a in summary.alpha.unique() if not np.isclose(a, PRIMARY_ALPHA)):
        for m in H1_METHODS:
            d = primary(summary, m, alpha).loc[damaged, "delta_cov"]
            sec.append({"analysis": "H1 at secondary alpha", "method": m, "score": PRIMARY_SCORE[m], "alpha": alpha,
                        "n": len(d), "value": float(d.mean()), "p": sign_flip_exact(d.values)})
        for m in H2_METHODS:
            sec.append({"analysis": "H2 at secondary alpha", "method": m, "score": PRIMARY_SCORE[m], "alpha": alpha,
                        "n": len(severe), "value": int(primary(summary, m, alpha).loc[severe, "restored"].sum()),
                        "p": np.nan})
    for score in ("aps", "raps"):
        for m in ("qtc", "wcp"):
            d = primary(summary, m, score=score).loc[damaged, "delta_cov"]
            sec.append({"analysis": "H1 with secondary score", "method": m, "score": score, "alpha": PRIMARY_ALPHA,
                        "n": len(d), "value": float(d.mean()), "p": sign_flip_exact(d.values)})
            sec.append({"analysis": "H2 with secondary score", "method": m, "score": score, "alpha": PRIMARY_ALPHA,
                        "n": len(severe),
                        "value": int(primary(summary, m, score=score).loc[severe, "restored"].sum()), "p": np.nan})
    return hyp, pd.DataFrame(sec)


# ------------------------------------------------------------------------- report
SHORT = {"resnet50": "RN50", "vit_b_16": "ViT", "convnext_tiny": "CNX", "clip_vit_b16": "CLIP",
         "xgb": "XGB", "lgbm": "LGBM", "mlp": "MLP"}
LABEL = {"split": "split CP", "qtc": "QTC", "ecp1": "ECP-1", "ecp2": "ECP-2", "pc_hard": "PC-hard",
         "pc_st": "PC-ST", "wcp": "WCP", "oracle": "oracle"}


def plots(summary, settings, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    order = settings.sort_values(["damaged", "severe", "shift", "model"]).set_index(KEY).index
    lab = [f"{st}\n{SHORT.get(mo, mo)}" for st, mo in zip(settings.set_index(KEY).loc[order, "shift"], order.get_level_values(2))]
    meths = [("split", "lac", "o", "#9aa5b1"), ("qtc", "lac", "s", "#1f6fb2"), ("ecp1", "lac", "^", "#2a9d8f"),
             ("ecp2", "lac", "v", "#8ab17d"), ("pc_st", "margin", "D", "#e76f51"), ("wcp", "lac", "P", "#7b3fa0"),
             ("oracle", "lac", "*", "black")]
    fig, ax = plt.subplots(figsize=(15, 4.6))
    x = np.arange(len(order))
    for j, (m, s, mk, col) in enumerate(meths):
        sel = summary[(summary.method == m) & (summary.score == s) & np.isclose(summary.alpha, PRIMARY_ALPHA)].set_index(KEY)
        ax.scatter(x + (j - 3) * 0.08, sel.loc[order, "cov_mean"], marker=mk, s=22, color=col, label=f"{LABEL[m]} ({s})", zorder=3)
    ax.axhline(1 - PRIMARY_ALPHA, color="black", lw=0.8)
    ax.axhspan(1 - PRIMARY_ALPHA - TOL, 1 - PRIMARY_ALPHA + TOL, color="#9aa5b1", alpha=0.25, lw=0)
    ax.set_xticks(x, lab, fontsize=6.5)
    ax.set_ylabel("mean coverage (evaluation half)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("E4: coverage at the 90% target per setting (band: restored within 0.02)", fontsize=10)
    ax.legend(fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "e4_coverage.png", dpi=150)
    plt.close(fig)

    q = primary(summary, "qtc")
    st = settings.set_index(KEY)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for shift, g in st.groupby("shift"):
        ax.scatter(g["delta_cal"], q.loc[g.index, "cov_mean"] - (1 - PRIMARY_ALPHA), s=24, label=shift)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.5, ls=":")
    ax.set_xlabel("change in calibration gap  (acc - conf)_target - (acc - conf)_source")
    ax.set_ylabel("QTC coverage - 0.9")
    ax.set_title("H3: QTC coverage error vs calibration change", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "e4_h3_qtc.png", dpi=150)
    plt.close(fig)


def report(summary, settings, hyp, sec, args, runtime) -> str:
    L = ["===== E4 RESULTS =====",
         f"E4 label-free recalibration | {len(settings)} settings ({int(settings.damaged.sum())} damaged, "
         f"{int(settings.severe.sum())} severe) | {args.n_trials} trials | alphas {list(args.alphas)} | "
         f"runtime {runtime / 60:.0f} min | numpy {np.__version__}", "",
         "COVERAGE AT 90% (mean over trials; * = restored, i.e. >= 0.88)",
         "setting                  split  QTC    ECP-1  ECP-2  PC-hd  PC-ST  WCP    oracle"]
    order = settings.sort_values(["damaged", "severe", "shift", "model"])
    cols = [("split", "lac"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_hard", "margin"),
            ("pc_st", "margin"), ("wcp", "lac"), ("oracle", "lac")]
    tab = {c: summary[(summary.method == c[0]) & (summary.score == c[1]) & np.isclose(summary.alpha, PRIMARY_ALPHA)].set_index(KEY)
           for c in cols}
    for r in order.itertuples():
        k = (r.dataset, r.target, r.model)
        cells = []
        for c in cols:
            v = tab[c].loc[k, "cov_mean"]
            cells.append(f"{v:.3f}{'*' if v >= 1 - PRIMARY_ALPHA - TOL else ' '}")
        L.append(f"{r.shift + '/' + SHORT.get(r.model, r.model):24s} " + " ".join(cells))
    L += ["", "SET SIZE AT 90%: mean size and ratio to the labelled-target oracle (same score)",
          "setting                  split          QTC            WCP            PC-ST(margin)  oracle"]
    for r in order.itertuples():
        k = (r.dataset, r.target, r.model)
        cells = []
        for c in [("split", "lac"), ("qtc", "lac"), ("wcp", "lac"), ("pc_st", "margin")]:
            cells.append(f"{tab[c].loc[k, 'size_mean']:7.1f} ({tab[c].loc[k, 'size_ratio_oracle']:4.2f})")
        cells.append(f"{tab[('oracle', 'lac')].loc[k, 'size_mean']:7.1f}")
        L.append(f"{r.shift + '/' + SHORT.get(r.model, r.model):24s} " + " ".join(cells))
    L += ["", "CONFIRMATORY HYPOTHESES (H1 and H3: Holm over 6 tests; H2 and H4: stated counts)"]
    for r in hyp.itertuples():
        if r.hypothesis in ("H1", "H3"):
            L.append(f"{r.hypothesis} {LABEL.get(r.method, r.method):8s} ({r.score:6s}) n={r.n:2d} {r.statistic}: "
                     f"{r.value:+.4f} | p {r.p:.2g} | Holm {r.p_holm:.2g} | {'SUPPORTED' if r.supported else 'not supported'}")
        elif r.hypothesis == "H2":
            L.append(f"H2 {LABEL[r.method]:8s} ({r.score:6s}) restored in {int(r.value)} of {r.n} severe settings "
                     f"(95% CI {r.ci_low:.2f}-{r.ci_high:.2f}) | {'consistent' if r.supported else 'NOT consistent'} with H2")
        else:
            L.append(f"H4 {LABEL[r.method]:8s} ({r.score:6s}) undamaged: min coverage {r.value:.3f}, max size ratio vs "
                     f"split {r.ci_high:.2f} | {'consistent' if r.supported else 'NOT consistent'} with H4")
    for hname, what in (("H2", "every method restores at most 5 of the 12 severe settings"),
                        ("H4", "no method harms the undamaged settings")):
        ok = bool(hyp[hyp.hypothesis == hname]["supported"].astype(bool).all())
        L.append(f"{hname} overall ({what}): {'SUPPORTED' if ok else 'NOT supported'}")
    L += ["", "SENSITIVITY AND SECONDARY (not confirmatory)"]
    for r in sec.itertuples():
        head = f"{r.analysis:38s} {LABEL.get(r.method, r.method):8s} {r.score:6s} alpha {r.alpha:<4} n={r.n:2d}: "
        if r.analysis.startswith("H1"):
            L.append(head + f"mean delta coverage {r.value:+.4f} | p {r.p:.2g}")
        else:
            L.append(head + f"restored in {int(r.value)}")
    L.append("===== END E4 RESULTS =====")
    return "\n".join(L)


# ------------------------------------------------------------------------- main
def find_caches(cache_dirs) -> list[Path]:
    paths = []
    for d in cache_dirs:
        paths += [p for p in sorted(Path(d).glob("*__*.npz"))]
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", nargs="+", required=True)
    ap.add_argument("--features-dir", default="", help="folder with features_<dataset>.npz (tabular inputs)")
    ap.add_argument("--out-dir", default="results/e4")
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--expect-settings", type=int, default=25)
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = find_caches(args.cache_dir)
    if not paths:
        print("no prediction caches found in", args.cache_dir)
        return 1
    trials, metas = [], []
    for path in paths:
        c = cp.load_cache(path)
        dataset, model = path.stem.split("__")
        feats = None
        fpath = Path(args.features_dir) / f"features_{dataset}.npz" if args.features_dir else None
        if fpath is not None and fpath.exists():
            f = cp.load_cache(fpath, check=False)
            if not (np.array_equal(f["y_holdout"], c["y_holdout"]) and np.array_equal(f["y_target"], c["y_target"])):
                raise ValueError(f"{fpath.name}: labels do not match {path.name}")
            feats = (np.asarray(f["X_holdout"], dtype=np.float64), np.asarray(f["X_target"], dtype=np.float64))
            if not (np.isfinite(feats[0]).all() and np.isfinite(feats[1]).all()):
                raise ValueError(f"{fpath.name}: non-finite features")
        elif not dataset.startswith("imagenet"):
            raise FileNotFoundError(f"features_{dataset}.npz not found for tabular cache {path.name}")
        tr, me = run_setting(c, dataset, model, feats, args)
        trials.append(tr)
        metas += me
        del c
    trials = pd.concat(trials, ignore_index=True)
    settings = pd.DataFrame(metas)
    if args.expect_settings and len(settings) != args.expect_settings:
        print(f"expected {args.expect_settings} settings, found {len(settings)}")
        return 1
    bad = trials[~np.isfinite(trials["coverage"]) | ~np.isfinite(trials["size"])]
    if len(bad):
        print(f"warning: {len(bad)} trial rows with non-finite coverage or size (reported as failures)")
    summary = summarize(trials, settings)
    hyp, sec = analyze(summary, settings, args.n_perm, args.seed)
    trials.to_csv(out / "e4_trials.csv", index=False)
    summary.to_csv(out / "e4_summary.csv", index=False)
    settings.to_csv(out / "e4_settings.csv", index=False)
    hyp.to_csv(out / "e4_hypotheses.csv", index=False)
    sec.to_csv(out / "e4_secondary.csv", index=False)
    (out / "e4_config.json").write_text(json.dumps(vars(args), indent=2))
    plots(summary, settings, out)
    text = report(summary, settings, hyp, sec, args, time.time() - t0)
    (out / "e4_results_summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
