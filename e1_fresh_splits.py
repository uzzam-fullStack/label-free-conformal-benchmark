"""e1_fresh_splits.py - Check E1b: E1 repeated with fresh random splits.

E1 compares coverage over 100 random calibration/test splits of each source holdout with the
exact finite-sample law. All models and scores of a dataset share those 100 splits (paired
design), so one unusual set of splits moves every model of that dataset in the same direction.
In the image E1 (seed 0), APS and RAPS on ImageNet-A sat below theory for all four models
(largest deviation 3.34 standard errors, inside the 3.91 Bonferroni limit). This check repeats
E1 with new seeds - new splits and new APS/RAPS random draws - to tell a fluctuation of those
particular splits apart from a systematic error.

Fixed before any fresh-seed result was seen:
  seed 0     re-run of the original E1; must reproduce it exactly (same caches, same code)
  seeds 1-5  fresh splits and draws; each seed gets the unchanged E1 tests
             (Bonferroni over the settings of that seed, family-wise 1%)
  pooled     the 500 fresh splits of each setting together: z-test of the mean coverage
             against the exact law, Bonferroni over settings, family-wise 1%
  groups     group z = mean of the per-setting z over the models, scores and alphas of one
             dataset and one score family (LAC; APS+RAPS). A group whose group z, averaged
             over the fresh seeds, lies beyond +/-1.0 is called systematic; otherwise the
             seed-0 value was a fluctuation of the seed-0 splits. (The seed-0 ImageNet-A
             APS+RAPS group z is -1.95.)

    python e1_fresh_splits.py --cache-dir caches --out-dir results/e1_fresh \\
        --seed0-summary results/e1_images/e1_summary.csv
Outputs: seed_<s>/ (the E1 outputs of each seed), e1_fresh_groups.csv, e1_fresh_pooled.csv,
e1_fresh_seeds.csv, e1_fresh_groups.png, e1_fresh_results_summary.txt
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import e1_sanity

GROUP_LIMIT = 1.0
FAMILY_ALPHA = 0.01
FAMILY = {"lac": "LAC", "aps": "APS+RAPS", "raps": "APS+RAPS"}
KEY = ["dataset", "model", "score", "alpha"]


def run_seed(cache_dir, out_dir: Path, seed: int, pattern: str, n_trials: int, null_sims: int):
    """Run the unchanged E1 for one seed; its printed table goes to seed_<s>/e1_stdout.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--cache-dir", str(cache_dir), "--out-dir", str(out_dir), "--pattern", pattern,
            "--seed", str(seed), "--n-trials", str(n_trials), "--null-sims", str(null_sims)]
    with open(out_dir / "e1_stdout.txt", "w") as f, contextlib.redirect_stdout(f):
        code = e1_sanity.main(argv)
    if code != 0:
        raise RuntimeError(f"E1 failed for seed {seed} (exit code {code}); see {out_dir / 'e1_stdout.txt'}")
    return pd.read_csv(out_dir / "e1_summary.csv"), pd.read_csv(out_dir / "e1_trials.csv")


def seed_table(summaries: dict) -> pd.DataFrame:
    rows = []
    for s, df in summaries.items():
        worst = df.loc[df["z_mean"].abs().idxmax()]
        counts = df["status"].value_counts()
        rows.append({"seed": s, "settings": len(df), "pass": int(counts.get("PASS", 0)),
                     "warn": int(counts.get("WARN", 0)), "fail": int(counts.get("FAIL", 0)),
                     "max_abs_z": float(abs(worst["z_mean"])),
                     "worst_setting": f"{worst['dataset']}/{worst['model']}/{worst['score']}/alpha={worst['alpha']}",
                     "bonferroni_z": float(stats.norm.isf(FAMILY_ALPHA / (2 * len(df))))})
    return pd.DataFrame(rows)


def group_z(summaries: dict) -> pd.DataFrame:
    """Long table: one row per seed x dataset x score family, the mean of the per-setting z."""
    rows = []
    for s, df in summaries.items():
        d = df.assign(family=df["score"].map(FAMILY))
        for (ds, fam), g in d.groupby(["dataset", "family"], sort=True):
            rows.append({"seed": s, "dataset": ds, "family": fam, "group_z": float(g["z_mean"].mean()),
                         "n_settings": len(g)})
    return pd.DataFrame(rows)


def decide(groups: pd.DataFrame, fresh_seeds) -> pd.DataFrame:
    """Wide table per group: seed-0 value, fresh seeds, their mean and SD, and the verdict."""
    wide = groups.pivot_table(index=["dataset", "family"], columns="seed", values="group_z")
    fresh = wide[[s for s in fresh_seeds if s in wide.columns]]
    out = wide.copy()
    out.columns = [f"seed_{c}" for c in out.columns]
    out["fresh_mean"] = fresh.mean(axis=1)
    out["fresh_sd"] = fresh.std(axis=1, ddof=1) if fresh.shape[1] > 1 else np.nan
    out["verdict"] = np.where(out["fresh_mean"].abs() > GROUP_LIMIT, "systematic", "no systematic shift")
    return out.reset_index()


def pooled(trials: dict, summary: pd.DataFrame) -> pd.DataFrame:
    """All fresh splits of each setting together, tested against the exact law."""
    t = pd.concat(trials.values(), ignore_index=True)
    g = t.groupby(KEY).agg(n_splits=("coverage", "size"), mean_cov=("coverage", "mean")).reset_index()
    th = summary[KEY + ["theory_mean", "theory_sd", "n_cal", "n_test"]]
    g = g.merge(th, on=KEY, validate="1:1")
    g["z"] = (g["mean_cov"] - g["theory_mean"]) / (g["theory_sd"] / np.sqrt(g["n_splits"]))
    g["p"] = 2 * stats.norm.sf(g["z"].abs())
    thr = FAMILY_ALPHA / len(g)
    g["status"] = np.where(g["p"] >= thr, "PASS", np.where(g["z"] < 0, "FAIL (under-coverage)", "FAIL (over-coverage)"))
    g["bonferroni_threshold"] = thr
    return g


def seed0_check(rerun: pd.DataFrame, original_path) -> str:
    if not original_path or not Path(original_path).exists():
        return "original seed-0 E1 summary not provided"
    orig = pd.read_csv(original_path)
    m = rerun.merge(orig, on=KEY, suffixes=("", "_orig"))
    if len(m) == 0:
        return "no settings in common with the original E1 summary"
    d = max((m["mean_cov"] - m["mean_cov_orig"]).abs().max(), (m["sd_cov"] - m["sd_cov_orig"]).abs().max(),
            (m["mean_size"] - m["mean_size_orig"]).abs().max())
    same_status = bool((m["status"] == m["status_orig"]).all())
    verdict = "identical" if d < 1e-12 and same_status else "DIFFERENT"
    return (f"seed-0 re-run vs original E1 over {len(m)} of {len(rerun)} settings: max |diff| = {d:.2g}, "
            f"status {'unchanged' if same_status else 'CHANGED'} ({verdict})")


def plot(groups: pd.DataFrame, decision: pd.DataFrame, fresh_seeds, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [f"{r.dataset}\n{r.family}" for r in decision.itertuples()]
    x = np.arange(len(decision))
    fig, ax = plt.subplots(figsize=(1.5 * len(x) + 2.5, 3.8))
    ax.axhspan(-GROUP_LIMIT, GROUP_LIMIT, color="#9aa5b1", alpha=0.3, lw=0, label=f"limit for the fresh mean (+/-{GROUP_LIMIT})")
    ax.axhline(0, color="black", lw=0.8)
    for i, r in enumerate(decision.itertuples()):
        g = groups[(groups.dataset == r.dataset) & (groups.family == r.family)]
        f = g[g.seed.isin(fresh_seeds)]
        ax.scatter(np.full(len(f), i) + np.linspace(-0.12, 0.12, len(f)), f.group_z, s=18, color="#52606d",
                   label="fresh seed" if i == 0 else None, zorder=3)
        ax.hlines(r.fresh_mean, i - 0.25, i + 0.25, color="black", lw=2, label="mean of fresh seeds" if i == 0 else None,
                  zorder=4)
        s0 = g[g.seed == 0]
        if len(s0):
            ax.scatter([i + 0.3], s0.group_z, marker="D", s=30, color="#b3261e", label="seed 0 (original E1)" if i == 0 else None,
                       zorder=5)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("group z (mean over models, scores, alphas)")
    ax.set_title("E1 with fresh splits: mean deviation from the exact law per dataset and score family", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_text(seeds_df, decision, pool, s0_line, fresh_seeds, args, runtime) -> str:
    L = ["===== E1-FRESH RESULTS =====",
         f"E1 with fresh splits | seeds {sorted(seeds_df.seed.tolist())} (fresh: {list(fresh_seeds)}) | "
         f"{args.n_trials} splits per seed | runtime {runtime / 60:.0f} min | numpy {np.__version__}",
         f"Seed 0: {s0_line}", "", "PER SEED (unchanged E1 tests, Bonferroni within the seed; the spread band is 99.9%, "
         f"so about {0.001 * seeds_df.settings.max():.1f} spread WARN per seed is expected by chance)"]
    for r in seeds_df.itertuples():
        L.append(f"seed {r.seed}: PASS {r.pass_} WARN {r.warn} FAIL {r.fail} of {r.settings} | max |z| {r.max_abs_z:.2f} "
                 f"(limit {r.bonferroni_z:.2f}) at {r.worst_setting}")
    c = pool["status"].value_counts().to_dict()
    w = pool.loc[pool["z"].abs().idxmax()]
    lim = stats.norm.isf(FAMILY_ALPHA / (2 * len(pool)))
    L += ["", f"POOLED FRESH SPLITS ({int(pool.n_splits.min())} per setting): " + "  ".join(f"{k} {v}" for k, v in c.items())
          + f" | max |z| {abs(w.z):.2f} (limit {lim:.2f}) at {w.dataset}/{w.model}/{w.score}/alpha={w.alpha}",
          "", f"GROUP Z (mean of per-setting z; systematic if |mean of fresh seeds| > {GROUP_LIMIT})",
          "dataset     family    | seed 0 | fresh seeds | fresh mean (SD) | verdict"]
    for r in decision.itertuples():
        s0 = f"{getattr(r, 'seed_0'):+.2f}" if hasattr(r, "seed_0") and pd.notna(getattr(r, "seed_0")) else "  -  "
        fr = " ".join(f"{getattr(r, f'seed_{s}'):+.2f}" for s in fresh_seeds)
        L.append(f"{r.dataset:11s} {r.family:9s} | {s0} | {fr} | {r.fresh_mean:+.2f} ({r.fresh_sd:.2f}) | {r.verdict}")
    L.append("===== END E1-FRESH RESULTS =====")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", default="results/e1_fresh")
    ap.add_argument("--pattern", default="*__*.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5],
                    help="seed 0 = the original E1 splits; the others are fresh")
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--null-sims", type=int, default=20000)
    ap.add_argument("--seed0-summary", default="", help="e1_summary.csv of the original E1 run (seed 0)")
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fresh_seeds = [s for s in args.seeds if s != 0]
    if not fresh_seeds:
        print("no fresh seeds given")
        return 1
    summaries, trials = {}, {}
    for s in args.seeds:
        ts = time.time()
        summaries[s], trials[s] = run_seed(args.cache_dir, out / f"seed_{s}", s, args.pattern, args.n_trials,
                                           args.null_sims)
        c = summaries[s]["status"].value_counts().to_dict()
        print(f"  seed {s}: {len(summaries[s])} settings | " + "  ".join(f"{k} {v}" for k, v in c.items())
              + f" | max |z| {summaries[s]['z_mean'].abs().max():.2f} | {time.time() - ts:.0f}s", flush=True)

    seeds_df = seed_table(summaries).rename(columns={"pass": "pass_"})
    groups = group_z(summaries)
    decision = decide(groups, fresh_seeds)
    pool = pooled({s: trials[s] for s in fresh_seeds}, summaries[fresh_seeds[0]])
    s0_line = seed0_check(summaries[0], args.seed0_summary) if 0 in summaries else "not run"

    seeds_df.rename(columns={"pass_": "pass"}).to_csv(out / "e1_fresh_seeds.csv", index=False)
    decision.to_csv(out / "e1_fresh_groups.csv", index=False)
    pool.to_csv(out / "e1_fresh_pooled.csv", index=False)
    (out / "e1_fresh_config.json").write_text(json.dumps(vars(args), indent=2))
    plot(groups, decision, fresh_seeds, out / "e1_fresh_groups.png")
    text = summary_text(seeds_df, decision, pool, s0_line, fresh_seeds, args, time.time() - t0)
    (out / "e1_fresh_results_summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
