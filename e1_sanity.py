"""e1_sanity.py - Experiment E1: no-shift sanity check.

For every cached dataset x model, the source holdout is split at random into a
calibration half and a test half (100 times by default). Split conformal prediction is
run with three scores (LAC, APS, RAPS) and three error levels (alpha = 0.1, 0.05, 0.2).
With no shift, coverage over random splits must follow the exact finite-sample law
(cpshift module docstring), so each configuration is checked against it:

  mean     z-test of the mean coverage over splits vs. theory, Bonferroni-corrected
           over all configurations (family-wise 1%).
           Significant under-coverage                 -> FAIL (implementation error)
           Significant over-coverage with tied scores -> WARN (expected; ties are conservative)
           Significant over-coverage without ties     -> FAIL
  spread   SD of coverage over splits vs. a 99.9% Monte Carlo band under the exact law
           -> WARN if outside.

The splits (and the APS/RAPS random draws) are shared by all models and scores of a
dataset, so later comparisons are paired. Works on any cache that follows the schema
in cpshift.py, so the image caches from runs R2/R5 can be checked the same way.

    python e1_sanity.py --cache-dir caches --out-dir results/e1
Outputs: e1_summary.csv, e1_trials.csv, e1_coverage.png, e1_report.md, splits_<dataset>.npy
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

FAMILY_ALPHA = 0.01


SHORT_MODEL = {"clip_vit_b16": "CLIP", "convnext_tiny": "CNX", "resnet50": "RN50", "vit_b_16": "ViT",
               "lgbm": "lgbm", "xgb": "xgb", "mlp": "mlp"}


def tick_labels(models, scores) -> list[str]:
    """Short two-line tick labels such as 'RN50\\nlac' (full names stay in the CSV files)."""
    return [f"{SHORT_MODEL.get(m, m)}\n{s}" for m, s in zip(models, scores)]


def evaluate_cache(path: Path, args, band_cache: dict) -> tuple[list, list]:
    c = cp.load_cache(path)
    dataset = c["meta"].get("dataset", path.stem.split("__")[0])
    model = c["meta"].get("model", path.stem.split("__")[-1])
    p, y = c["probs_holdout"], c["y_holdout"]
    N, K = p.shape
    n_cal = int(math.floor(args.cal_frac * N))
    n_test = N - n_cal
    perms = cp.make_splits(N, args.n_trials, cp.stable_seed(args.seed, dataset, "splits"))
    u = np.random.default_rng(cp.stable_seed(args.seed, dataset, "u")).uniform(size=N)
    np.save(Path(args.out_dir) / f"splits_{dataset}.npy", perms[:, :n_cal])
    acc = float(np.mean(p.argmax(1) == y))
    rows, trials = [], []
    s_true_distinct = {}
    for score in args.scores:
        S = cp.score_matrix(p, score, u if cp.RANDOMIZED[score] else None,
                            lam=args.raps_lambda, k_reg=args.raps_kreg)
        st = cp.true_label_scores(S, y)
        s_true_distinct[score] = len(np.unique(st)) / N
        for alpha in args.alphas:
            res = cp.split_conformal_trials(S, y, alpha, n_cal, perms)
            th = cp.coverage_theory(n_cal, n_test, alpha)
            q05, q95 = cp.coverage_theory_quantiles(n_cal, n_test, alpha, (0.05, 0.95))
            key = (n_cal, n_test, alpha, args.n_trials)
            if key not in band_cache:
                band_cache[key] = cp.null_sd_band(n_cal, n_test, alpha, args.n_trials, sims=args.null_sims,
                                                  seed=cp.stable_seed(args.seed, *key))
            lo, hi = band_cache[key]
            cov = res["coverage"]
            mean, sd = float(cov.mean()), float(cov.std(ddof=1))
            z = (mean - th["mean"]) / (th["sd"] / math.sqrt(len(cov))) if th["sd"] > 0 else 0.0
            rows.append({
                "dataset": dataset, "model": model, "score": score, "alpha": alpha,
                "n_cal": n_cal, "n_test": n_test, "n_classes": K, "holdout_acc": round(acc, 4),
                "mean_cov": mean, "sd_cov": sd, "theory_mean": th["mean"], "theory_sd": th["sd"],
                "emp_q05": float(np.quantile(cov, 0.05)), "emp_q95": float(np.quantile(cov, 0.95)),
                "theory_q05": float(q05), "theory_q95": float(q95),
                "z_mean": z, "p_mean": float(2 * stats.norm.sf(abs(z))),
                "sd_ratio": sd / th["sd"] if th["sd"] > 0 else float("nan"),
                "sd_band_lo": float(lo / th["sd"]) if th["sd"] > 0 else float("nan"),
                "sd_band_hi": float(hi / th["sd"]) if th["sd"] > 0 else float("nan"),
                "mean_size": float(res["mean_size"].mean()), "sd_size": float(res["mean_size"].std(ddof=1)),
                "empty_frac": float(res["empty_frac"].mean()),
                "mean_ties_at_q": float(res["ties_at_q"].mean()),
                "distinct_score_frac": round(s_true_distinct[score], 4),
                "raps_lambda": args.raps_lambda if score == "raps" else None,
                "raps_kreg": args.raps_kreg if score == "raps" else None,
            })
            for r in range(len(cov)):
                trials.append({"dataset": dataset, "model": model, "score": score, "alpha": alpha, "split": r,
                               "coverage": cov[r], "mean_size": res["mean_size"][r], "qhat": res["qhat"][r],
                               "ties_at_q": int(res["ties_at_q"][r])})
    return rows, trials


def judge(df: pd.DataFrame) -> pd.DataFrame:
    thr = FAMILY_ALPHA / max(len(df), 1)
    status, reason = [], []
    for _, r in df.iterrows():
        st, why, ties = "PASS", [], r["mean_ties_at_q"] > 0
        if r["p_mean"] < thr:
            if r["z_mean"] < 0:
                st, why = "FAIL", ["under-coverage vs theory"]
            elif ties:
                st, why = "WARN", ["over-coverage explained by tied scores (conservative)"]
            else:
                st, why = "FAIL", ["over-coverage without ties"]
        if not (r["sd_band_lo"] <= r["sd_ratio"] <= r["sd_band_hi"]):
            if st == "PASS":
                st = "WARN"
            why.append("spread outside 99.9% null band" + (" (ties present)" if ties else ""))
        status.append(st)
        reason.append("; ".join(why))
    df = df.copy()
    df["bonferroni_threshold"] = thr
    df["status"], df["reason"] = status, reason
    return df


def plot(df: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available - skipping figure")
        return
    datasets, alphas = list(dict.fromkeys(df["dataset"])), sorted(df["alpha"].unique())
    fig, axes = plt.subplots(len(alphas), len(datasets), figsize=(4.2 * len(datasets), 3.0 * len(alphas)),
                             squeeze=False)
    colors = {"PASS": "#1f6f5c", "WARN": "#c07a00", "FAIL": "#b3261e"}
    for i, a in enumerate(alphas):
        for j, d in enumerate(datasets):
            ax, sub = axes[i, j], df[(df["alpha"] == a) & (df["dataset"] == d)].reset_index(drop=True)
            if sub.empty:
                ax.axis("off")
                continue
            t = sub.iloc[0]
            ax.axhspan(t["theory_q05"], t["theory_q95"], color="#9aa5b1", alpha=0.35, lw=0,
                       label="theory 5-95%")
            ax.axhline(t["theory_mean"], color="#52606d", lw=1)
            ax.axhline(1 - a, color="black", lw=0.8, ls="--", label=f"1-alpha = {1 - a:.2f}")
            x = np.arange(len(sub))
            for k, r in sub.iterrows():
                ax.errorbar(x[k], r["mean_cov"], yerr=[[r["mean_cov"] - r["emp_q05"]], [r["emp_q95"] - r["mean_cov"]]],
                            fmt="o", ms=4, color=colors[r["status"]], capsize=2)
            ax.set_xticks(x, tick_labels(sub["model"], sub["score"]), fontsize=7)
            ax.set_title(f"{d}  (alpha={a}, n_cal={int(t['n_cal'])})", fontsize=9)
            ax.tick_params(axis="y", labelsize=8)
            if j == 0:
                ax.set_ylabel("coverage over splits", fontsize=8)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("E1: split-conformal coverage with no shift (dots: mean, bars: 5-95% over splits)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(df: pd.DataFrame, args, path: Path) -> None:
    counts = df["status"].value_counts().to_dict()
    lines = [
        "# E1 - no-shift sanity check", "",
        f"Configurations: {len(df)}  |  PASS {counts.get('PASS', 0)}  WARN {counts.get('WARN', 0)}  "
        f"FAIL {counts.get('FAIL', 0)}",
        f"Splits per configuration: {args.n_trials}; calibration share {args.cal_frac}; "
        f"Bonferroni threshold {FAMILY_ALPHA}/{len(df)}.", "",
        "| dataset | model | score | alpha | mean cov | theory | SD (theory) | mean size | ties at q | status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(f"| {r['dataset']} | {r['model']} | {r['score']} | {r['alpha']} | {r['mean_cov']:.4f} | "
                     f"{r['theory_mean']:.4f} | {r['sd_cov']:.4f} ({r['theory_sd']:.4f}) | {r['mean_size']:.2f} | "
                     f"{r['mean_ties_at_q']:.1f} | {r['status']} |")
    bad = df[df["status"] != "PASS"]
    if len(bad):
        lines += ["", "## Notes"] + [f"- {r['dataset']}/{r['model']}/{r['score']}/alpha={r['alpha']}: "
                                     f"{r['status']} - {r['reason']}" for _, r in bad.iterrows()]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", default="results/e1")
    ap.add_argument("--pattern", default="*__*.npz", help="glob for cache files inside --cache-dir")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05, 0.2])
    ap.add_argument("--scores", nargs="+", default=list(cp.SCORES), choices=cp.SCORES)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--null-sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true", help="exit with code 1 if any configuration FAILs")
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.cache_dir).glob(args.pattern) if not p.name.startswith("features_"))
    if not paths:
        print(f"no cache files matching {args.pattern} in {args.cache_dir}")
        return 1
    rows, trials, band_cache = [], [], {}
    for path in paths:
        r, t = evaluate_cache(path, args, band_cache)
        rows += r
        trials += t
        print(f"  {path.name}: {len(r)} configurations")
    df = judge(pd.DataFrame(rows))
    df.to_csv(out / "e1_summary.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "e1_trials.csv", index=False)
    (out / "e1_config.json").write_text(json.dumps(vars(args), indent=2))
    plot(df, out / "e1_coverage.png")
    report(df, args, out / "e1_report.md")

    show = df[["dataset", "model", "score", "alpha", "mean_cov", "theory_mean", "sd_cov", "theory_sd",
               "mean_size", "status"]]
    with pd.option_context("display.width", 140, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(show.to_string(index=False))
    counts = df["status"].value_counts().to_dict()
    print(f"\nE1 finished in {time.time() - t0:.0f}s: PASS {counts.get('PASS', 0)}  WARN {counts.get('WARN', 0)}  "
          f"FAIL {counts.get('FAIL', 0)}  -> {out}")
    for _, r in df[df["status"] != "PASS"].iterrows():
        print(f"  {r['status']}: {r['dataset']}/{r['model']}/{r['score']}/alpha={r['alpha']} - {r['reason']}")
    return 1 if args.strict and counts.get("FAIL", 0) else 0


if __name__ == "__main__":
    sys.exit(main())
