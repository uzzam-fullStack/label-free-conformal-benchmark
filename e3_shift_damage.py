"""e3_shift_damage.py - Experiment E3: how much does distribution shift damage standard
split conformal prediction?

Standard split conformal prediction is calibrated on labelled source-holdout data and
evaluated on the shifted target data, with no correction. This is the baseline that the
label-free methods (E4) try to repair. Scores (LAC, APS, RAPS), alpha levels, seeds and
calibration splits are identical to E1.

Analysis A - full calibration (one exact test per configuration)
    Calibration = the whole source holdout (n points), test = the whole target set (m).
    If source and target were exchangeable, the number of covered target points would be
    exactly BetaBinomial(m, k, n+1-k), k = ceil((n+1)(1-alpha)). Two-sided exact p-values,
    Holm-corrected over all configurations (family-wise 5%), classify each configuration as
    'under-coverage', 'over-coverage' or 'no significant change'.

Analysis B - 100 calibration subsets (variability, paired design, decomposition)
    The same calibration halves as E1. Per split: coverage and set size on the source test
    half and on the target, and class-conditional coverage. Source coverage reproduces E1.
    The coverage gap (source - target) splits exactly into
        class-mix part    = sum_y (pi_s(y) - pi_t(y)) cov_s(y)     (label shift)
        within-class part = sum_y pi_t(y) (cov_s(y) - cov_t(y))   (change inside classes)
    where pi are class proportions and cov class-conditional coverage on each side.

    python e3_shift_damage.py --cache-dir caches --out-dir results/e3
Outputs: e3_summary.csv, e3_trials.csv, e3_class_coverage.csv, e3_coverage.png,
e3_gap_decomposition.png, e3_report.md, e3_results_summary.txt, e3_config.json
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

import cpshift as cp

FAMILY_ALPHA = 0.05


SHORT_MODEL = {"clip_vit_b16": "CLIP", "convnext_tiny": "CNX", "resnet50": "RN50", "vit_b_16": "ViT",
               "lgbm": "lgbm", "xgb": "xgb", "mlp": "mlp"}


def tick_labels(models, scores) -> list[str]:
    """Short two-line tick labels such as 'RN50\\nlac' (full names stay in the CSV files)."""
    return [f"{SHORT_MODEL.get(m, m)}\n{s}" for m, s in zip(models, scores)]
MIN_CLASS_N = 10          # worst-class coverage only over classes with >= 10 target points


def _nanmean(x) -> float:
    """Mean over non-NaN entries; NaN (without a warning) when there are none."""
    x = np.asarray(x, dtype=float)
    return float(np.mean(x[~np.isnan(x)])) if np.any(~np.isnan(x)) else float("nan")


def _panel(dataset: str, target: str) -> str:
    return dataset if target == "target" else f"{dataset}/{target}"


def analyse_cache(path: Path, args) -> tuple[list, list, list]:
    c = cp.load_cache(path)
    dataset = c["meta"].get("dataset", path.stem.split("__")[0])
    model = c["meta"].get("model", path.stem.split("__")[-1])
    p_h, y_h = c["probs_holdout"], c["y_holdout"]
    N, K = p_h.shape
    n_cal = int(math.floor(args.cal_frac * N))
    perms = cp.make_splits(N, args.n_trials, cp.stable_seed(args.seed, dataset, "splits"))   # = E1
    u_h = np.random.default_rng(cp.stable_seed(args.seed, dataset, "u")).uniform(size=N)      # = E1
    pi_hold = np.bincount(y_h, minlength=K) / N
    rows, trials, classrows = [], [], []
    names = c["meta"].get("class_names") or c["meta"].get("class_wnids") or [str(k) for k in range(K)]
    holdout_scores = {}                                  # score matrices reused across targets
    for tname in cp.target_names(c):
        p_t, y_t = cp.target_arrays(c, tname)
        M = len(y_t)
        if p_t.shape[1] != K:
            raise ValueError(f"{path}: target {tname} has {p_t.shape[1]} classes, holdout has {K}")
        u_t = np.random.default_rng(cp.stable_seed(args.seed, dataset, "u", tname)).uniform(size=M)
        pi_t = np.bincount(y_t, minlength=K) / M
        acc_h, acc_t = float(np.mean(p_h.argmax(1) == y_h)), float(np.mean(p_t.argmax(1) == y_t))
        big = np.bincount(y_t, minlength=K) >= MIN_CLASS_N
        for score in args.scores:
            rand = cp.RANDOMIZED[score]
            if score not in holdout_scores:
                S = cp.score_matrix(p_h, score, u_h if rand else None, lam=args.raps_lambda, k_reg=args.raps_kreg)
                holdout_scores[score] = (S, cp.true_label_scores(S, y_h))
            S_h, st_h = holdout_scores[score]
            S_t = cp.score_matrix(p_t, score, u_t if rand else None, lam=args.raps_lambda, k_reg=args.raps_kreg)
            st_t = cp.true_label_scores(S_t, y_t)
            for alpha in args.alphas:
                # ---------------- Analysis A: whole holdout as calibration, exact test
                q_full = cp.conformal_quantile(st_h, alpha)
                cov_full_vec = st_t <= q_full
                test = cp.exact_shift_test(N, M, int(cov_full_vec.sum()), alpha)
                ccov_full = cp.class_coverage(cov_full_vec, y_t, K)
                wc = np.where(big, ccov_full, np.inf)
                # ---------------- Analysis B: the 100 E1 calibration halves
                R = perms.shape[0]
                cs, ct = np.empty(R), np.empty(R)
                zs, zt, et = np.empty(R), np.empty(R), np.empty(R)
                cls_s, cls_t = np.empty((R, K)), np.empty((R, K))
                mix, within, wct = np.empty(R), np.empty(R), np.empty(R)
                for r in range(R):
                    cal, tst = perms[r, :n_cal], perms[r, n_cal:]
                    q = cp.conformal_quantile(st_h[cal], alpha)
                    cov_s_vec, cov_t_vec = st_h[tst] <= q, st_t <= q
                    size_s = np.count_nonzero(S_h <= q, axis=1)[tst]      # whole pool: avoids copying S_h[tst]
                    size_t = np.count_nonzero(S_t <= q, axis=1)
                    cs[r], ct[r] = cov_s_vec.mean(), cov_t_vec.mean()
                    zs[r], zt[r], et[r] = size_s.mean(), size_t.mean(), np.mean(size_t == 0)
                    cls_s[r] = cp.class_coverage(cov_s_vec, y_h[tst], K)
                    cls_t[r] = cp.class_coverage(cov_t_vec, y_t, K)
                    pi_s = np.bincount(y_h[tst], minlength=K) / len(tst)
                    ok = ~np.isnan(cls_s[r]) | (pi_t == 0)
                    if ok.all():
                        s_cov = np.nan_to_num(cls_s[r])
                        t_cov = np.nan_to_num(cls_t[r])
                        mix[r] = np.sum((pi_s - pi_t) * s_cov)
                        within[r] = np.sum(pi_t * (s_cov - t_cov))
                    else:
                        mix[r] = within[r] = np.nan
                    wct[r] = np.min(np.where(big, cls_t[r], np.inf))
                    trials.append({"dataset": dataset, "model": model, "target": tname, "score": score,
                                   "alpha": alpha, "split": r, "qhat": q, "cov_source": cs[r], "cov_target": ct[r],
                                   "size_source": zs[r], "size_target": zt[r], "worst_class_cov_target": wct[r]})
                gap = cs - ct
                th = cp.coverage_theory(N, M, alpha)
                rows.append({
                    "dataset": dataset, "model": model, "target": tname, "score": score, "alpha": alpha,
                    "n_holdout": N, "n_target": M, "n_classes": K, "acc_holdout": acc_h, "acc_target": acc_t,
                    # A
                    "cov_target_full": float(cov_full_vec.mean()), "theory_mean_full": th["mean"],
                    "null_lo": test["null_lo"], "null_hi": test["null_hi"],
                    "drop_full": th["mean"] - float(cov_full_vec.mean()),
                    "p_under": test["p_under"], "p_over": test["p_over"], "p_two": test["p_two"],
                    "size_target_full": float(np.count_nonzero(S_t <= q_full, axis=1).mean()),
                    "worst_class_cov_full": float(wc.min()) if np.isfinite(wc.min()) else np.nan,
                    "worst_class_full": names[int(np.argmin(wc))] if np.isfinite(wc.min()) else None,
                    # B
                    "n_cal_split": n_cal, "cov_source_mean": float(cs.mean()), "cov_target_mean": float(ct.mean()),
                    "cov_target_sd": float(ct.std(ddof=1)), "cov_target_q05": float(np.quantile(ct, 0.05)),
                    "cov_target_q95": float(np.quantile(ct, 0.95)), "gap_mean": float(gap.mean()),
                    "gap_q025": float(np.quantile(gap, 0.025)), "gap_q975": float(np.quantile(gap, 0.975)),
                    "size_source_mean": float(zs.mean()), "size_target_mean": float(zt.mean()),
                    "empty_frac_target": float(et.mean()), "worst_class_cov_target_mean": float(np.nanmean(wct)),
                    "classmix_part": _nanmean(mix), "within_class_part": _nanmean(within),
                    "decomposition_splits": int(np.sum(~np.isnan(mix))),
                })
                for k in range(K):
                    classrows.append({"dataset": dataset, "model": model, "target": tname, "score": score,
                                      "alpha": alpha, "class": names[k], "pi_holdout": pi_hold[k], "pi_target": pi_t[k],
                                      "cov_source": float(np.nanmean(cls_s[:, k])) if np.any(~np.isnan(cls_s[:, k])) else np.nan,
                                      "cov_target": float(np.nanmean(cls_t[:, k])) if np.any(~np.isnan(cls_t[:, k])) else np.nan,
                                      "cov_target_full": ccov_full[k]})
    return rows, trials, classrows


def classify(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = cp.holm(df["p_two"].to_numpy())
    sig = df["p_holm"] < FAMILY_ALPHA
    df["effect"] = np.where(~sig, "no significant change",
                            np.where(df["cov_target_full"] < df["theory_mean_full"], "under-coverage", "over-coverage"))
    return df


def plot_coverage(df: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    df = df.assign(panel=[_panel(d, t) for d, t in zip(df["dataset"], df["target"])])
    panels, alphas = list(dict.fromkeys(df["panel"])), sorted(df["alpha"].unique())
    fig, axes = plt.subplots(len(alphas), len(panels), figsize=(4.4 * len(panels), 3.1 * len(alphas)), squeeze=False)
    col = {"under-coverage": "#b3261e", "over-coverage": "#1d4ed8", "no significant change": "#1f6f5c"}
    for i, a in enumerate(alphas):
        for j, pnl in enumerate(panels):
            ax, sub = axes[i, j], df[(df["alpha"] == a) & (df["panel"] == pnl)].reset_index(drop=True)
            if sub.empty:
                ax.axis("off")
                continue
            ax.axhspan(sub["null_lo"].iloc[0], sub["null_hi"].iloc[0], color="#9aa5b1", alpha=0.35, lw=0,
                       label="no-shift 95% range")
            ax.axhline(1 - a, color="black", lw=0.8, ls="--", label=f"target {1 - a:.2f}")
            x = np.arange(len(sub))
            for k, r in sub.iterrows():
                ax.vlines(x[k] + 0.18, r["cov_target_q05"], r["cov_target_q95"], color="#9aa5b1", lw=2)
                ax.plot(x[k] - 0.18, r["cov_source_mean"], "o", mfc="white", mec="#52606d", ms=5,
                        label="source (no shift)" if k == 0 else None)
                ax.plot(x[k] + 0.18, r["cov_target_full"], "o", color=col[r["effect"]], ms=5,
                        label="target (shifted)" if k == 0 else None)
            ax.set_xticks(x, tick_labels(sub["model"], sub["score"]), fontsize=7)
            ax.set_title(f"{pnl}  (alpha={a})", fontsize=9)
            ax.tick_params(axis="y", labelsize=8)
            if j == 0:
                ax.set_ylabel("coverage", fontsize=8)
            if i == 0 and j == 0:
                ax.legend(fontsize=6.5, loc="lower left")
    fig.suptitle("E3: coverage of standard split conformal on source vs shifted target "
                 "(red = significant under-coverage)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_decomposition(df: pd.DataFrame, path: Path, alpha: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    df = df[df["alpha"] == alpha]
    if df.empty:
        return
    df = df.assign(panel=[_panel(d, t) for d, t in zip(df["dataset"], df["target"])])
    panels = list(dict.fromkeys(df["panel"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.2), squeeze=False)
    for j, pnl in enumerate(panels):
        ax, sub = axes[0, j], df[df["panel"] == pnl].reset_index(drop=True)
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["classmix_part"], 0.4, color="#c07a00", label="class-mix part (label shift)")
        ax.bar(x + 0.2, sub["within_class_part"], 0.4, color="#4c6ef5", label="within-class part")
        ax.plot(x, sub["gap_mean"], "k_", ms=14, mew=2, label="total gap")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, tick_labels(sub["model"], sub["score"]), fontsize=7)
        ax.set_title(f"{pnl}  (alpha={alpha})", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        if j == 0:
            ax.set_ylabel("coverage gap (source - target)", fontsize=8)
            ax.legend(fontsize=6.5)
    fig.suptitle("E3: where the coverage loss comes from", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_text(df: pd.DataFrame, args, runtime_s: float, e1_check: str) -> str:
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    counts = df["effect"].value_counts().to_dict()
    L = ["===== E3 RESULTS =====",
         f"E3 shift damage | {len(df)} configurations | {args.n_trials} calibration splits | runtime {runtime_s:.0f}s",
         "Effects (exact test, Holm 5%): " + "  ".join(f"{k} {v}" for k, v in counts.items()),
         f"E1 consistency: {e1_check}", ""]
    for a in dict.fromkeys(df["alpha"]):                 # order as run: 0.1 first
        sub = df[df["alpha"] == a]
        if a == 0.1:
            L.append("alpha=0.1 | source cov -> target cov (full cal) [no-shift 95% range] | drop | p_holm | effect | "
                     "set size src->tgt | worst-class cov tgt | class-mix / within-class part of gap")
            for _, r in sub.iterrows():
                L.append(f"{_panel(r.dataset, r.target):9s} {r.model:5s} {r.score:4s} {f4(r.cov_source_mean)} -> "
                         f"{f4(r.cov_target_full)} [{r.null_lo:.3f},{r.null_hi:.3f}] | {r.drop_full:+.4f} | "
                         f"{r.p_holm:.2g} | {r.effect} | {r.size_source_mean:.2f}->{r.size_target_mean:.2f} | "
                         f"{r.worst_class_cov_target_mean:.3f} | {r.classmix_part:+.4f} / {r.within_class_part:+.4f}")
        else:
            L.append(f"alpha={a} | target cov (full cal) | drop | effect")
            for _, r in sub.iterrows():
                L.append(f"{_panel(r.dataset, r.target):9s} {r.model:5s} {r.score:4s} {f4(r.cov_target_full)} | "
                         f"{r.drop_full:+.4f} | {r.effect}")
        L.append("")
    acc = df.drop_duplicates(["dataset", "model", "target"])
    L.append("ACCURACY holdout -> target")
    for _, r in acc.iterrows():
        L.append(f"{_panel(r.dataset, r.target):9s} {r.model:5s} {r.acc_holdout:.4f} -> {r.acc_target:.4f}")
    L.append("===== END E3 RESULTS =====")
    return "\n".join(L)


def report_md(df: pd.DataFrame, path: Path) -> None:
    lines = ["# E3 - damage of distribution shift to standard split conformal prediction", "",
             "| dataset | model | score | alpha | source cov | target cov | no-shift 95% | drop | Holm p | effect | "
             "size src -> tgt | worst-class tgt | class-mix | within-class |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {_panel(r.dataset, r.target)} | {r.model} | {r.score} | {r.alpha} | {r.cov_source_mean:.4f} | "
                     f"{r.cov_target_full:.4f} | {r.null_lo:.3f}-{r.null_hi:.3f} | {r.drop_full:+.4f} | {r.p_holm:.2g} | "
                     f"{r.effect} | {r.size_source_mean:.2f} -> {r.size_target_mean:.2f} | "
                     f"{r.worst_class_cov_target_mean:.3f} | {r.classmix_part:+.4f} | {r.within_class_part:+.4f} |")
    path.write_text("\n".join(lines) + "\n")


def e1_consistency(df: pd.DataFrame, e1_summary: str | None) -> str:
    if not e1_summary or not Path(e1_summary).exists():
        return "E1 summary not provided"
    e1 = pd.read_csv(e1_summary)
    m = df.drop_duplicates(["dataset", "model", "score", "alpha"]).merge(
        e1, on=["dataset", "model", "score", "alpha"], how="inner")
    if m.empty:
        return "no overlapping configurations with E1"
    diff = float(np.max(np.abs(m["cov_source_mean"] - m["mean_cov"])))
    status = "identical" if diff < 1e-9 else "DIFFERENT"
    return f"source coverage vs E1 over {len(m)} configurations: max |diff| = {diff:.2g} ({status})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", default="results/e3")
    ap.add_argument("--pattern", default="*__*.npz")
    ap.add_argument("--e1-summary", default=None, help="e1_summary.csv, for the consistency check")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05, 0.2])
    ap.add_argument("--scores", nargs="+", default=list(cp.SCORES), choices=cp.SCORES)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.cache_dir).glob(args.pattern) if not p.name.startswith("features_"))
    if not paths:
        print(f"no cache files matching {args.pattern} in {args.cache_dir}")
        return 1
    rows, trials, classrows = [], [], []
    for path in paths:
        r, t, c = analyse_cache(path, args)
        rows, trials, classrows = rows + r, trials + t, classrows + c
        print(f"  {path.name}: {len(r)} configurations", flush=True)
    df = classify(pd.DataFrame(rows))
    df.to_csv(out / "e3_summary.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "e3_trials.csv", index=False)
    pd.DataFrame(classrows).to_csv(out / "e3_class_coverage.csv", index=False)
    (out / "e3_config.json").write_text(json.dumps(vars(args), indent=2))
    plot_coverage(df, out / "e3_coverage.png")
    plot_decomposition(df, out / "e3_gap_decomposition.png", 0.1)
    report_md(df, out / "e3_report.md")
    text = summary_text(df, args, time.time() - t0, e1_consistency(df, args.e1_summary))
    (out / "e3_results_summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
