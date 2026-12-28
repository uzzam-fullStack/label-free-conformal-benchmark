"""c4c_analyses.py - run C4c of pre-registration 2 (osf.io/584gf): Conf-OT's reproduction gate (section 10).

Conf-OT (Correia & Louizos, NeurIPS 2025, arXiv:2507.10425 v2) has no public code, so the registered fallback
applies: our implementation of the paper (conf_ot.py). Before Conf-OT is used, it must reproduce the paper's reported
coverage within 0.02, on every reported configuration our predictions can match: the same model and the same
distortion. These are the paper's Table 6 rows without label shift: torchvision's pretrained ResNet-50 on the 15
ImageNet-C distortions at severities 1, 3 and 5 (45 configurations). The rows with label shift are not matched (the
paper does not give its resampling procedure in full), nor iWildCam (the paper trains its own ResNet-50).
The confirmatory variant is the paper's main one for images: free-form weights, the weighted-CDF bound (7), and the
(f, U) auxiliary distributions. Gate: PASS if |our mean coverage - paper's| <= 0.02 in all 45 configurations.

Protocol (the paper's appendix C.4.2): calibration on 300 clean images, Conf-OT's weights learned from 300 unlabelled
distorted images, coverage measured on 30,000 distorted images; no calibration image appears in either distorted
set; alpha = 0.1; LAC. Trial r draws one random order of the 50,000 images, seeded by
("imagenet-c", "c4c-split", r), the same for every distortion and severity: calibration = its first 300 images (clean
copies), adaptation = the next 300, test = the next 30,000 (distorted copies). 100 trials (the paper: 10).
Methods in every trial: split CP on the 300 clean images ("uncorrected"); the oracle (split CP on the 300
adaptation images with their labels); Conf-OT (f, U) [gate]; Conf-OT (min, max) [exploratory]. Conf-OT's draws in
trial r are seeded by ("imagenet-c", target, "c4c-confot", kind, r). Exploratory readings of open details, in trials
0-9 with the same draws as the main variant of the same kind (so each difference is paired): the weighted Scott
bandwidth recomputed and differentiated in every step; the (f, U) labels redrawn in every step; the weighted density
not differentiated, for (f, U) and (min, max).
Exploratory comparisons (no decision): our uncorrected and oracle coverage against the paper's; our Conf-OT gain
over uncorrected against the paper's gain; (min, max) against the paper's.

    python c4c_analyses.py --input-root /kaggle/input --out-dir results/c4c
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c1_analyses as C1
import c_data as D
import conf_ot as O
import cpshift as cp

ALPHA = 0.1
DS = "imagenet-c"
MODEL = "resnet50"
SEVERITIES = (1, 3, 5)
N_IMAGES = 50_000
N_CAL, N_ADAPT, N_TEST = 300, 300, 30_000
TOL = 0.02
DISTORTIONS = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
               "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
               "jpeg_compression")
SHORT = dict(zip(DISTORTIONS, ("Gauss", "Shot", "Impul", "Defoc", "Glass", "Motion", "Zoom", "Snow", "Frost", "Fog",
                               "Bright", "Contr", "Elastic", "Pixel", "Jpeg")))    # the paper's column names
MAIN = {"confot_fU": {"kind": "fU"}, "confot_minmax": {"kind": "minmax"}}
SENSITIVITY = {"confot_fU_wbw": {"kind": "fU", "bandwidth": "weighted"},
               "confot_fU_redraw": {"kind": "fU", "redraw": True},
               "confot_fU_nodensgrad": {"kind": "fU", "density_grad": False},
               "confot_minmax_nodensgrad": {"kind": "minmax", "density_grad": False}}

# Paper, Table 6, no label shift: coverage in % as "mean, SD over 10 seeds"; columns in the order of DISTORTIONS.
PAPER = {
    ("uncorrected", 1): "78.0 3.1 76.8 3.2 68.2 3.8 78.4 3.5 73.2 3.6 82.2 2.8 71.8 3.7 73.2 3.3 78.8 3.0 80.3 3.2 "
                        "88.5 1.8 82.6 2.9 83.5 2.6 81.7 2.7 83.4 2.6",
    ("oracle", 1): "89.7 1.7 89.2 1.9 89.7 1.6 89.7 2.1 89.8 1.5 90.5 1.6 90.1 1.4 89.2 0.8 89.7 2.1 89.4 1.6 "
                   "90.1 1.2 90.6 1.5 90.4 1.3 89.5 1.3 89.7 1.7",
    ("confot_minmax", 1): "91.1 3.8 89.5 5.1 88.0 3.6 92.9 3.0 89.0 4.6 92.9 2.9 89.5 4.0 88.9 3.4 91.2 3.9 "
                          "92.8 3.7 93.9 2.9 93.5 2.3 92.8 4.0 91.7 3.4 93.0 2.6",
    ("confot_fU", 1): "93.1 2.5 91.1 3.0 88.6 3.8 94.2 2.2 91.4 1.7 94.5 2.6 91.7 3.1 90.6 3.2 93.4 2.7 94.3 2.1 "
                      "95.6 1.4 94.4 1.6 95.0 1.9 93.6 2.0 93.9 2.2",
    ("uncorrected", 3): "50.3 4.6 46.7 4.4 46.9 4.7 57.3 5.4 30.3 4.2 56.6 4.7 54.2 4.6 53.0 4.1 48.9 4.3 67.0 4.2 "
                        "85.7 2.3 66.3 4.3 73.4 3.2 66.1 3.9 78.3 3.1",
    ("oracle", 3): "89.5 1.4 89.5 2.4 90.0 2.0 90.0 1.8 89.5 2.3 90.7 1.7 90.4 1.6 89.3 0.9 89.5 2.1 89.6 1.3 "
                   "90.0 1.6 89.8 1.5 90.4 1.7 89.7 1.3 89.9 1.4",
    ("confot_minmax", 3): "85.1 5.7 83.3 6.7 84.2 6.3 92.5 4.3 73.5 9.9 89.3 4.5 86.6 4.7 83.6 4.8 83.1 6.2 "
                          "92.3 3.2 96.8 1.2 92.9 3.2 93.4 2.6 91.2 3.6 95.1 2.0",
    ("confot_fU", 3): "87.9 4.3 86.1 4.9 86.9 4.6 95.0 2.6 80.0 6.3 91.3 3.3 89.0 3.8 86.0 4.1 85.6 4.8 93.4 2.7 "
                      "97.0 1.2 94.1 2.7 94.2 2.5 92.1 3.1 95.6 1.9",
    ("uncorrected", 5): "6.9 1.8 8.3 1.9 6.5 1.8 30.2 5.4 18.4 3.7 26.8 4.3 38.0 4.5 29.4 3.7 37.6 4.1 40.5 4.3 "
                        "78.0 3.2 9.6 2.6 30.3 3.8 36.2 4.4 50.9 4.7",
    ("oracle", 5): "89.5 2.3 89.2 2.1 89.5 2.6 89.9 2.0 89.6 2.5 90.4 1.0 89.9 1.7 89.3 1.6 89.2 1.5 90.3 2.4 "
                   "89.7 1.5 89.0 1.4 90.4 2.4 89.9 1.6 90.3 1.5",
    ("confot_minmax", 5): "48.7 15.2 46.9 13.5 48.2 15.1 84.3 9.7 68.5 12.8 73.9 10.1 78.8 7.8 70.1 9.6 76.2 7.9 "
                          "79.1 7.9 95.6 1.9 69.0 13.6 67.2 8.4 76.8 8.6 86.1 6.0",
    ("confot_fU", 5): "66.2 10.8 61.7 11.2 65.8 10.8 92.9 4.5 81.2 8.1 79.9 5.6 81.8 5.7 74.9 6.6 80.3 5.4 81.5 6.1 "
                      "96.0 1.9 88.5 10.9 69.8 6.7 83.0 4.9 88.2 4.3",
}


def paper_table() -> pd.DataFrame:
    rows = []
    for (method, sev), text in PAPER.items():
        v = [float(x) for x in text.split()]
        assert len(v) == 2 * len(DISTORTIONS), (method, sev)
        for i, d in enumerate(DISTORTIONS):
            rows.append({"method": method, "distortion": d, "severity": sev, "paper_mean": v[2 * i] / 100,
                         "paper_sd": v[2 * i + 1] / 100})
    return pd.DataFrame(rows)


def gate_specs() -> list[dict]:
    specs = [s for s in D.group_c_specs(tuple(D.IMAGENET_C)) if s["model"] == MODEL and s["severity"] in SEVERITIES]
    assert len(specs) == 45 and {s["distortion"] for s in specs} == set(DISTORTIONS)
    return specs


def image_parts(seed: int, r: int, n: int = N_IMAGES):
    perm = np.random.default_rng(cp.stable_seed(seed, DS, "c4c-split", r)).permutation(n)
    cal, adapt, test = perm[:N_CAL], perm[N_CAL:N_CAL + N_ADAPT], perm[N_CAL + N_ADAPT:N_CAL + N_ADAPT + N_TEST]
    return cal, adapt, test


def _eval(S_test, s_true_test, q):
    """Coverage and mean set size of the LAC sets {y : S[x, y] <= q} on the test images."""
    if not np.isfinite(q):
        return 1.0, float(S_test.shape[1])
    return float(np.mean(s_true_test <= q)), float(np.count_nonzero(S_test <= q) / S_test.shape[0])


def run_job(job: dict, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = D.load_group_c(spec, job["paths"])
    P_h, P_t, y = d["P_h"], d["P_t"], d["y_h"]
    n = P_h.shape[0]
    assert n == N_IMAGES
    rows = np.arange(n)
    s_clean = 1.0 - P_h[rows, y]                                  # LAC score of the true label, clean images
    s_dist = 1.0 - P_t[rows, y]                                   # ... distorted images
    steps = O.STEPS_IMAGENET_C[spec["severity"]]
    out, info = [], []
    for r in range(args.n_trials):
        cal, adapt, test = image_parts(args.seed, r, n)
        assert not (set(cal) & set(adapt)) and not (set(cal) & set(test)) and not (set(adapt) & set(test))
        s_cal = s_clean[cal]
        S_test = 1.0 - P_t[test]
        st = s_dist[test]
        base = {"target": spec["target"], "distortion": spec["distortion"], "category": spec["category"],
                "severity": spec["severity"], "trial": r}
        q = cp.conformal_quantile(s_cal, ALPHA)
        cov, size = _eval(S_test, st, q)
        out.append({**base, "method": "uncorrected", "coverage": cov, "size": size, "threshold": q})
        q = cp.conformal_quantile(s_dist[adapt], ALPHA)
        cov, size = _eval(S_test, st, q)
        out.append({**base, "method": "oracle", "coverage": cov, "size": size, "threshold": q})
        variants = dict(MAIN)
        if r < args.n_sens:
            variants.update(SENSITIVITY)
        for name, kw in variants.items():
            rng = np.random.default_rng(cp.stable_seed(args.seed, DS, spec["target"], "c4c-confot", kw["kind"], r))
            fit = O.conf_ot_threshold(s_cal, P_t[adapt], ALPHA, steps, rng, **kw)
            cov, size = _eval(S_test, st, fit["threshold"])
            out.append({**base, "method": name, "coverage": cov, "size": size, "threshold": fit["threshold"],
                        "bound_start": fit["bound_start"], "bound_end": fit["bound_end"], "ess": fit["ess"],
                        "test_weight": fit["test_weight"], "bandwidth": fit["bandwidth"], "steps": steps})
    df = pd.DataFrame(out)
    meta = {"target": spec["target"], "distortion": spec["distortion"], "category": spec["category"],
            "severity": spec["severity"], "model": MODEL, "acc_clean": float(np.mean(P_h.argmax(1) == y)),
            "acc_target": float(np.mean(P_t.argmax(1) == y)), "steps": steps, "seconds": time.time() - t0}
    checks = {"label": job["label"], "trials": args.n_trials}
    return {"trials": df, "meta": meta, "checks": checks}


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


# ---------------------------------------------------------------------------------------------------- analysis
def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    t = trials.assign(fell=(trials["bound_end"] < trials["bound_start"]).astype(float),
                      inf=(~np.isfinite(trials["threshold"])).astype(int))
    t.loc[t["bound_start"].isna(), "fell"] = np.nan
    s = t.groupby(["target", "distortion", "category", "severity", "method"], sort=True).agg(
        cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), size_mean=("size", "mean"),
        n_trials=("coverage", "size"), inf_thresholds=("inf", "sum"), bound_start=("bound_start", "median"),
        bound_end=("bound_end", "median"), bound_fell=("fell", "sum"), ess=("ess", "median")).reset_index()
    s.loc[~s["method"].str.startswith("confot"), ["bound_start", "bound_end", "bound_fell", "ess"]] = np.nan
    return s


def compare(summary: pd.DataFrame, paper: pd.DataFrame, method: str) -> pd.DataFrame:
    ours = summary[summary["method"] == method][["distortion", "severity", "cov_mean", "cov_sd", "n_trials"]]
    t = paper[paper["method"] == method].merge(ours, on=["distortion", "severity"], how="left")
    t["diff"] = t["cov_mean"] - t["paper_mean"]
    t["within"] = t["diff"].abs() <= TOL + 1e-12
    t["order"] = t["distortion"].map({d: i for i, d in enumerate(DISTORTIONS)})
    return t.sort_values(["severity", "order"]).drop(columns="order").reset_index(drop=True)


def gains(summary: pd.DataFrame, paper: pd.DataFrame, method: str = "confot_fU") -> pd.DataFrame:
    piv = summary.pivot_table(index=["distortion", "severity"], columns="method", values="cov_mean")
    pp = paper.pivot_table(index=["distortion", "severity"], columns="method", values="paper_mean")
    t = pd.DataFrame({"our_gain": piv[method] - piv["uncorrected"], "paper_gain": pp[method] - pp["uncorrected"]})
    t["diff"] = t["our_gain"] - t["paper_gain"]
    t["within"] = t["diff"].abs() <= TOL + 1e-12
    t = t.reset_index()
    t["order"] = t["distortion"].map({d: i for i, d in enumerate(DISTORTIONS)})
    return t.sort_values(["severity", "order"]).drop(columns="order").reset_index(drop=True)


def sensitivity(trials: pd.DataFrame, n_sens: int) -> pd.DataFrame:
    """Paired differences (variant - main variant of the same kind) over trials 0..n_sens-1."""
    t = trials[trials["trial"] < n_sens]
    piv = t.pivot_table(index=["distortion", "severity", "trial"], columns="method", values="coverage")
    rows = []
    for name, kw in SENSITIVITY.items():
        if name not in piv:
            continue
        main = "confot_" + kw["kind"]
        dif = (piv[name] - piv[main]).groupby(level=["distortion", "severity"]).mean()
        for (dd, sev), v in dif.items():
            rows.append({"variant": name, "versus": main, "distortion": dd, "severity": sev, "mean_diff": v,
                         "variant_mean": piv[name].xs((dd, sev), level=["distortion", "severity"]).mean()})
    return pd.DataFrame(rows)


def oracle_check(summary: pd.DataFrame) -> dict:
    th = cp.coverage_theory(N_ADAPT, N_TEST, ALPHA)
    o = summary[summary["method"] == "oracle"]
    z = (o["cov_mean"] - th["mean"]) / (th["sd"] / np.sqrt(o["n_trials"]))
    return {"theory_mean": th["mean"], "mean": float(o["cov_mean"].mean()), "max_abs_z": float(z.abs().max()),
            "n_abs_z_gt_3": int((z.abs() > 3).sum()), "cells": int(len(o))}


def report(summary, settings, gate, unc, orc, mm, gn, sens, oc, failures, header, n_trials, n_sens) -> str:
    L = ["===== C4C RESULTS =====", header, ""]
    n_ok = int(gate["within"].sum())
    passed = n_ok == len(gate) == 45 and not failures
    L.append(f"CONF-OT REPRODUCTION GATE (registered, section 10): {'PASS' if passed else 'FAIL'}")
    L.append(f"  FF (f, U), weighted-CDF bound: {n_ok} of {len(gate)} configurations within 0.02 of the paper's "
             f"Table 6 (no label shift); mean |difference| {gate['diff'].abs().mean():.3f}, largest "
             f"{gate['diff'].abs().max():.3f}")
    if not passed:
        L.append("  -> Conf-OT is reported as not reproduced and enters no confirmatory test.")
    L.append("")
    L.append(f"PER CONFIGURATION, FF (f, U): coverage in %, paper / ours ({n_trials} trials)  [* = within 0.02]")
    for sev in SEVERITIES:
        g = gate[gate["severity"] == sev]
        L.append(f"  severity {sev}: " + "  ".join(
            f"{SHORT[r.distortion]} {100 * r.paper_mean:.1f}/{100 * r.cov_mean:.1f}{'*' if r.within else ''}"
            for r in g.itertuples()))
    L.append("")
    L.append("EXPLORATORY (no decision)")
    for name, t in (("uncorrected (split CP, 300 clean)", unc), ("oracle (300 labelled distorted)", orc),
                    ("FF (min, max)", mm)):
        L.append(f"  {name}: {int(t['within'].sum())} of {len(t)} within 0.02; mean difference "
                 f"{t['diff'].mean():+.3f}, mean |difference| {t['diff'].abs().mean():.3f}")
    L.append(f"  gain of FF (f, U) over uncorrected, ours against the paper's: {int(gn['within'].sum())} of "
             f"{len(gn)} within 0.02; mean difference {gn['diff'].mean():+.3f}, mean |difference| "
             f"{gn['diff'].abs().mean():.3f}")
    if len(sens):
        L.append(f"  readings of open details (trials 0-{n_sens - 1}, paired with the main variant): mean coverage "
                 "change")
        for v, x in sens.groupby("variant", sort=False):
            L.append(f"    {v:26s} vs {x['versus'].iloc[0]:14s} {x['mean_diff'].mean():+.4f} "
                     f"(range {x['mean_diff'].min():+.3f} to {x['mean_diff'].max():+.3f})")
    L.append("")
    L.append("CHECKS")
    L.append(f"  oracle against the exact law (n = {N_ADAPT}, {N_TEST:,} test images): mean {oc['mean']:.5f} vs "
             f"{oc['theory_mean']:.5f}; |z| > 3 in {oc['n_abs_z_gt_3']} of {oc['cells']}; largest {oc['max_abs_z']:.2f}")
    c = summary[summary["method"].str.startswith("confot")]
    L.append(f"  Conf-OT: bound lower at the end than at the start in {int(c['bound_fell'].sum())} of "
             f"{int(c['n_trials'].sum())} optimizations; infinite thresholds {int(c['inf_thresholds'].sum())}")
    L.append(f"  clean accuracy {settings['acc_clean'].iloc[0]:.4f} (the same file for every setting)")
    L.append("===== END C4C RESULTS =====")
    return "\n".join(L)


def plots(gate, unc, out: Path, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, t, title in ((axes[0], gate, "Conf-OT FF (f, U)"), (axes[1], unc, "uncorrected split CP")):
        for sev, mk in zip(SEVERITIES, ("o", "s", "^")):
            x = t[t["severity"] == sev]
            ax.scatter(x["paper_mean"], x["cov_mean"], marker=mk, s=22, label=f"severity {sev}")
        ax.plot([0, 1], [0, 1], color="black", lw=0.8)
        ax.fill_between([0, 1], [-TOL, 1 - TOL], [TOL, 1 + TOL], color="grey", alpha=0.2, lw=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("paper (Table 6, 10 seeds)")
        ax.set_ylabel("ours (100 trials)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("ImageNet-C, ResNet-50, alpha 0.1: mean coverage (band: +-0.02)")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_gate.png", dpi=130)
    plt.close(fig)


def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default="c4c")
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--n-sens", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    specs = gate_specs()
    paths = D.locate(sorted({f for s in specs for f in s["files"]}), args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{args.tag}: all {len(paths)} input files found and match the registered manifests")
        return 0
    out = Path(args.out_dir or f"results/{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    specs = sorted(specs, key=lambda s: (-s["severity"], DISTORTIONS.index(s["distortion"])))   # longest first
    jobs = [{"spec": s, "paths": paths, "label": f"C/{s['target']}/{MODEL}"} for s in specs]
    print(f"{args.tag}: {len(jobs)} settings, {args.n_trials} trials each ({args.n_sens} with the exploratory "
          f"readings), {args.workers} workers", flush=True)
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
    trials = pd.concat([r["trials"] for r in results], ignore_index=True)
    trials["order"] = trials["distortion"].map({d: i for i, d in enumerate(DISTORTIONS)})
    trials = trials.sort_values(["severity", "order", "trial", "method"], kind="stable").drop(
        columns="order").reset_index(drop=True)
    settings = pd.DataFrame([r["meta"] for r in results]).sort_values(["severity", "target"]).reset_index(drop=True)
    summary = summarize(trials)
    paper = paper_table()
    gate = compare(summary, paper, "confot_fU")
    unc, orc, mm = (compare(summary, paper, m) for m in ("uncorrected", "oracle", "confot_minmax"))
    gn = gains(summary, paper)
    sens = sensitivity(trials, args.n_sens)
    oc = oracle_check(summary)
    runtime = time.time() - t0
    header = (f"C4C (pre-registration 2, osf.io/584gf): Conf-OT reproduction gate | ResNet-50, 15 distortions x "
              f"severities 1, 3, 5 | {args.n_trials} trials | alpha 0.1 | runtime {runtime / 60:.0f} min | "
              f"{args.workers} workers | numpy {np.__version__}")
    text = report(summary, settings, gate, unc, orc, mm, gn, sens, oc, failures, header, args.n_trials, args.n_sens)
    trials.to_csv(out / f"{args.tag}_trials.csv.gz", index=False)
    summary.to_csv(out / f"{args.tag}_summary.csv", index=False)
    settings.to_csv(out / f"{args.tag}_settings.csv", index=False)
    gate.to_csv(out / f"{args.tag}_gate.csv", index=False)
    pd.concat([unc.assign(comparison="uncorrected"), orc.assign(comparison="oracle"),
               mm.assign(comparison="confot_minmax")]).to_csv(out / f"{args.tag}_exploratory_vs_paper.csv", index=False)
    gn.to_csv(out / f"{args.tag}_gain_vs_paper.csv", index=False)
    sens.to_csv(out / f"{args.tag}_readings.csv", index=False)
    paper.to_csv(out / f"{args.tag}_paper_table6.csv", index=False)
    (out / f"{args.tag}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    plots(gate, unc, out, args.tag)
    (out / f"{args.tag}_results_summary.txt").write_text(text + "\n")
    cfg = {**vars(args), "runtime_seconds": runtime, "numpy": np.__version__,
           "conf_ot": {"grid": O.GRID, "bw_factor": O.BW_FACTOR, "lr": O.LR, "betas": O.BETAS, "eps": O.ADAM_EPS,
                       "steps": O.STEPS_IMAGENET_C},
           "input_files": {k: str(v) for k, v in paths.items()}}
    (out / f"{args.tag}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(text)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
