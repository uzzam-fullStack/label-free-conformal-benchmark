"""e2_reproduction.py - Experiment E2: reproduction gates for the label-free methods.

Before any new result counts, our implementations must reproduce published numbers.
ResNet-50 (torchvision IMAGENET1K_V1) only, 90% target, calibration = random halves of the
ImageNet validation set (25,000 images, the same 100 splits as E1/E3), target = the whole
shifted set (unlabelled for the methods, labelled only for scoring), as in both papers.

Published values checked (pre-specified; tolerance 0.02 coverage, 15% relative set size):
  QTC paper (Yilmaz & Heckel, arXiv:2210.04166), Fig. 2, TPS (= LAC), 1 - alpha = 0.9:
      uncalibrated / QTC-T / QTC-S / QTC   V2 .81/.89/.88/.89  Sketch .38/.84/.80/.84
                                           R  .34/.73/.75/.75
      (values read from the figure's text layer: QTC equals the larger of QTC-T and QTC-S
      in all three panels, as its min() rule implies, which confirms the reading)
  QTC paper, Section 3: APS on Sketch, uncalibrated, 0.64.
  ECP paper (Kasa et al., arXiv:2406.01416), Table 1, ResNet-50, coverage / set size:
      SplitCP  V2 .81/2.5   R .50/3.4    A .03/3.4
      ECP_1    V2 .86/4.2   R .61/9.1    A .10/7.4
      ECP_2    V2 .91/7.6   R .72/23.3   A .27/15.1
ImageNet-R and -A have 200 classes; papers differ in how they handle this, so three label
protocols are computed for them:
  1000        1000-class softmax for calibration and target
  200         both restricted to the 200 classes before the softmax (our E3 protocol)
  1000cal     1000-class calibration, target softmax over the 200 classes
Pre-specified rule: for each paper and dataset, the protocol is the one whose UNCORRECTED
split-CP coverage is closest to that paper's uncorrected value; the methods are then judged
under that protocol. All protocols are reported.

    python e2_reproduction.py --raw-dir raw_logits --out-dir results/e2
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
import methods as M

COV_TOL, SIZE_RTOL = 0.02, 0.15
GATES = [  # (paper, source, target, score, method, published coverage, published size or None)
    *[("QTC", "Fig. 2", t, "lac", m, v, None)
      for t, vals in (("v2", (.81, .89, .88, .89)), ("sketch", (.38, .84, .80, .84)), ("r", (.34, .73, .75, .75)))
      for m, v in zip(("split", "qtc_t", "qtc_s", "qtc"), vals)],
    ("QTC", "Sec. 3", "sketch", "aps", "split", .64, None),
    *[("ECP", "Table 1", t, "lac", m, c, s)
      for t, vals in (("v2", ((.81, 2.5), (.86, 4.2), (.91, 7.6))), ("r", ((.50, 3.4), (.61, 9.1), (.72, 23.3))),
                      ("a", ((.03, 3.4), (.10, 7.4), (.27, 15.1))))
      for m, (c, s) in zip(("split", "ecp1", "ecp2"), vals)],
]
TARGETS = {"v2": "imagenet_v2", "sketch": "imagenet_sketch", "r": "imagenet_r", "a": "imagenet_a"}


def load_raw(raw_dir: Path, dataset: str, model: str) -> dict:
    with np.load(raw_dir / f"{dataset}__{model}.npz") as z:
        return {"logits": z["logits"], "labels": z["labels"].astype(np.int64), "subset": z["subset"].astype(np.int64)}


def protocol_arrays(val: dict, tgt: dict, protocol: str):
    """(probs_pool, y_pool, probs_tgt, y_tgt, pool_key) for one label protocol."""
    if protocol == "1000":
        return cp.softmax(val["logits"]), val["labels"], cp.softmax(tgt["logits"]), tgt["labels"], "imagenet"
    sub = tgt["subset"]
    remap = np.full(1000, -1)
    remap[sub] = np.arange(len(sub))
    p_t, y_t = cp.softmax(tgt["logits"][:, sub]), remap[tgt["labels"]]
    if protocol == "1000cal":
        return cp.softmax(val["logits"]), val["labels"], p_t, y_t, "imagenet"
    keep = remap[val["labels"]] >= 0
    return cp.softmax(val["logits"][keep][:, sub]), remap[val["labels"][keep]], p_t, y_t, None


def run_target(name: str, protocol: str, val: dict, tgt: dict, args) -> list[dict]:
    p_pool, y_pool, p_t, y_t, pool_key = protocol_arrays(val, tgt, protocol)
    pool_key = pool_key or ("imagenet-r" if name == "r" else "imagenet-a")   # E1/E3 task names
    N = len(y_pool)
    n_cal = int(math.floor(args.cal_frac * N))
    perms = cp.make_splits(N, args.n_trials, cp.stable_seed(args.seed, pool_key, "splits"))      # = E1/E3
    u_pool = np.random.default_rng(cp.stable_seed(args.seed, pool_key, "u")).uniform(size=N)     # = E1/E3
    if pool_key == "imagenet" and name in ("v2", "sketch"):
        tname = name                                   # = E3 target names
    elif protocol == "200":
        tname = "target"                               # = E3 for the 200-class tasks
    else:
        tname = f"{name}-{protocol}"
    u_t = np.random.default_rng(cp.stable_seed(args.seed, pool_key, "u", tname)).uniform(size=len(y_t))
    conf_pool, conf_t = M.confidence(p_pool), M.confidence(p_t)
    rows = []
    for score in args.scores:
        rand = cp.RANDOMIZED[score]
        S_pool = cp.score_matrix(p_pool, score, u_pool if rand else None, lam=args.raps_lambda, k_reg=args.raps_kreg)
        S_t = cp.score_matrix(p_t, score, u_t if rand else None, lam=args.raps_lambda, k_reg=args.raps_kreg)
        st_pool, st_t = cp.true_label_scores(S_pool, y_pool), cp.true_label_scores(S_t, y_t)
        factors = {p: M.ecp_factor(p_t, args.alpha, p) for p in (1, 2)} if score == "lac" else {}
        for r in range(perms.shape[0]):
            cal = perms[r, :n_cal]
            q = cp.conformal_quantile(st_pool[cal], args.alpha)
            thr, betas = M.qtc_thresholds(st_pool[cal], conf_pool[cal], conf_t, args.alpha)
            thr = {"split": q, **thr}
            for p, f in factors.items():
                thr[f"ecp{p}"] = M.ecp_lac_threshold(q, f)
            for method, t in thr.items():
                rows.append({"target": name, "protocol": protocol, "score": score, "method": method, "split": r,
                             "coverage": float(np.mean(st_t <= t)),
                             "set_size": float(np.count_nonzero(S_t <= t, axis=1).mean()),
                             "beta": betas.get(method, args.alpha), "threshold": float(t),
                             "ecp_factor": factors.get(int(method[-1])) if method.startswith("ecp") else None})
        print(f"  {name:6s} {protocol:7s} {score:4s} done", flush=True)
    return rows


def judge(summary: pd.DataFrame) -> pd.DataFrame:
    out = []
    for paper, src, target, score, method, pub_cov, pub_size in GATES:
        cand = summary[(summary.target == target) & (summary.score == score)]
        base = [g for g in GATES if g[0] == paper and g[2] == target and g[4] == "split" and g[3] == "lac"]
        base_cov = base[0][5] if base else pub_cov
        sp = cand[cand.method == "split"].copy()
        sp["d"] = (sp.coverage_mean - base_cov).abs() if score == "lac" else 0.0
        protocol = sp.sort_values(["d", "protocol"]).iloc[0]["protocol"] if len(sp) else None
        r = cand[(cand.method == method) & (cand.protocol == protocol)]
        if r.empty:
            continue
        r = r.iloc[0]
        ok_cov = abs(r.coverage_mean - pub_cov) <= COV_TOL + 1e-12
        ok_size = True if pub_size is None else abs(r.set_size_mean - pub_size) <= SIZE_RTOL * pub_size
        out.append({"paper": paper, "location": src, "target": target, "score": score, "method": method,
                    "protocol": protocol, "published_coverage": pub_cov, "our_coverage": r.coverage_mean,
                    "our_coverage_sd": r.coverage_sd, "coverage_diff": r.coverage_mean - pub_cov,
                    "published_size": pub_size, "our_size": r.set_size_mean,
                    "status": "PASS" if ok_cov and ok_size else "FAIL",
                    "why": "" if ok_cov and ok_size else ("coverage" if not ok_cov else "") +
                    (" set size" if not ok_size else "")})
    return pd.DataFrame(out)


def e3_consistency(summary: pd.DataFrame, e3_summary: str | None, model: str, alpha: float) -> str:
    """Uncorrected split CP here must equal E3's analysis-B target coverage (same splits and draws)."""
    if not e3_summary or not Path(e3_summary).exists():
        return "E3 summary not provided"
    e3 = pd.read_csv(e3_summary)
    e3 = e3[(e3.model == model) & np.isclose(e3.alpha, alpha)]
    pairs = {("imagenet", "v2"): ("v2", "1000"), ("imagenet", "sketch"): ("sketch", "1000"),
             ("imagenet-r", "target"): ("r", "200"), ("imagenet-a", "target"): ("a", "200")}
    diffs = []
    for _, r in e3.iterrows():
        key = pairs.get((r.dataset, r.target))
        m = summary[(summary.target == key[0]) & (summary.protocol == key[1]) & (summary.score == r.score)
                    & (summary.method == "split")] if key else summary.iloc[0:0]
        if len(m):
            diffs.append(abs(float(m.coverage_mean.iloc[0]) - r.cov_target_mean))
    if not diffs:
        return "no overlapping settings with E3"
    d = max(diffs)
    return f"uncorrected coverage vs E3 over {len(diffs)} settings: max |diff| = {d:.2g} ({'identical' if d < 1e-9 else 'DIFFERENT'})"


def summary_text(gates: pd.DataFrame, summary: pd.DataFrame, args, runtime: float, e3_check: str = "") -> str:
    counts = gates["status"].value_counts().to_dict()
    L = ["===== E2 RESULTS =====",
         f"E2 reproduction gates | ResNet-50 | alpha {args.alpha} | {args.n_trials} calibration splits of "
         f"{args.cal_frac:.0%} of ImageNet val | runtime {runtime:.0f}s",
         "Gates: " + "  ".join(f"{k} {v}" for k, v in counts.items()) + f"  (tolerance: coverage +/-{COV_TOL}, "
         f"set size +/-{SIZE_RTOL:.0%})", f"E3 consistency: {e3_check}", "",
         "paper  location target  score method protocol | published -> ours (sd) | size published -> ours | status"]
    for _, g in gates.iterrows():
        size = f"{g.published_size} -> {g.our_size:.1f}" if pd.notna(g.published_size) else f"- -> {g.our_size:.1f}"
        L.append(f"{g.paper:6s} {g.location:8s} {g.target:7s} {g.score:5s} {g.method:6s} {g.protocol:8s} | "
                 f"{g.published_coverage:.2f} -> {g.our_coverage:.3f} ({g.our_coverage_sd:.3f}) | {size} | {g.status}"
                 + (f" ({g.why.strip()})" if g.why else ""))
    L += ["", "ALL PROTOCOLS (LAC, mean coverage / mean set size over splits)"]
    piv = summary[summary.score == "lac"].pivot_table(index=["target", "protocol"], columns="method",
                                                      values=["coverage_mean", "set_size_mean"])
    for (t, p), row in piv.iterrows():
        cells = "  ".join(f"{m} {row[('coverage_mean', m)]:.3f}/{row[('set_size_mean', m)]:.1f}"
                          for m in ("split", "qtc_t", "qtc_s", "qtc", "ecp1", "ecp2") if ("coverage_mean", m) in row)
        L.append(f"{t:7s} {p:8s} {cells}")
    aps = summary[(summary.score != "lac")]
    if len(aps):
        L += ["", "APS / RAPS (mean coverage / set size): split and QTC"]
        for (t, p, s), g in aps.groupby(["target", "protocol", "score"]):
            L.append(f"{t:7s} {p:8s} {s:4s} " + "  ".join(f"{r.method} {r.coverage_mean:.3f}/{r.set_size_mean:.1f}"
                                                         for _, r in g.iterrows()))
    L.append("===== END E2 RESULTS =====")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True, help="raw_logits folder of run R2")
    ap.add_argument("--out-dir", default="results/e2")
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--scores", nargs="+", default=["lac", "aps"], choices=cp.SCORES)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--e3-summary", default=None, help="e3_summary.csv of the images, for the consistency check")
    args = ap.parse_args(argv)

    t0 = time.time()
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    val = load_raw(raw, "imagenet_val", args.model)
    rows = []
    for name, ds in TARGETS.items():
        tgt = load_raw(raw, ds, args.model)
        for protocol in (("1000",) if name in ("v2", "sketch") else ("1000", "200", "1000cal")):
            rows += run_target(name, protocol, val, tgt, args)
    trials = pd.DataFrame(rows)
    summary = (trials.groupby(["target", "protocol", "score", "method"])
               .agg(coverage_mean=("coverage", "mean"), coverage_sd=("coverage", "std"),
                    set_size_mean=("set_size", "mean"), set_size_sd=("set_size", "std"),
                    beta_mean=("beta", "mean"), ecp_factor=("ecp_factor", "first"))
               .reset_index())
    gates = judge(summary)
    trials.to_csv(out / "e2_trials.csv", index=False)
    summary.to_csv(out / "e2_summary.csv", index=False)
    gates.to_csv(out / "e2_gates.csv", index=False)
    (out / "e2_config.json").write_text(json.dumps(vars(args) | {"cov_tol": COV_TOL, "size_rtol": SIZE_RTOL}, indent=2))
    text = summary_text(gates, summary, args, time.time() - t0,
                        e3_consistency(summary, args.e3_summary, args.model, args.alpha))
    (out / "e2_results_summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
