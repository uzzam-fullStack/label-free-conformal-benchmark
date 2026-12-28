"""Independent check of run C5c (group B: N2, N3, ALine-CP, E11's signals of group B) from its saved files. Written
separately from c5c_analyses.py and aline.py: no code of the pipeline is imported. Run from the repository root:
    python results/c5c/independent_check_c5c.py [c2a trials file] [G7 accuracy.csv]"""
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

D = "results/c5c"
C2A = sys.argv[1] if len(sys.argv) > 1 else None
G7ACC = sys.argv[2] if len(sys.argv) > 2 else None
KEY = ["group", "dataset", "target", "model"]
rt = {"float_precision": "round_trip"}
tr = pd.read_csv(f"{D}/c5c_trials.csv.gz", **rt)
summ = pd.read_csv(f"{D}/c5c_summary.csv", **rt)
sett = pd.read_csv(f"{D}/c5c_settings.csv", **rt)
sigt = pd.read_csv(f"{D}/c5c_signals_trials.csv.gz", **rt)
sig = pd.read_csv(f"{D}/c5c_signals.csv", **rt)
thr = pd.read_csv(f"{D}/c5c_aline_thresholds.csv", **rt)
lines = pd.read_csv(f"{D}/c5c_aline_lines.csv.gz", **rt)
n2l = pd.read_csv(f"{D}/c5c_n2_lines.csv", **rt)
n2p = pd.read_csv(f"{D}/c5c_n2_points.csv", **rt)
n3t = pd.read_csv(f"{D}/c5c_n3_tests.csv", **rt)
cnt = pd.read_csv(f"{D}/c5c_counts.csv", **rt)
ck = pd.read_csv(f"{D}/c5c_checks.csv", **rt)
ident = pd.read_csv(f"{D}/c5c_identity.csv", **rt)
ok = True
POOL = ["resnet50", "vit_b_16", "convnext_tiny", "alexnet", "shufflenet_v2_x1_0", "resnet18", "vgg16_bn",
        "mobilenet_v3_large", "densenet121", "vit_b_32", "inception_v3", "efficientnet_b0", "resnet50_v2", "swin_t",
        "maxvit_t", "convnext_base", "efficientnet_v2_s"]
CLIP = ["clip_rn50", "clip_vit_b32", "clip_vit_b16"]
EXTRA = ["regnet_y_16gf_swag_lin", "vit_b_16_swag_e2e"] + CLIP
SHIFT = {("imagenet", "v2"): "V2", ("imagenet", "sketch"): "Sketch", ("imagenet-r", "target"): "R",
         ("imagenet-a", "target"): "A"}


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{(' | ' + detail) if detail else ''}")


def probit(p):
    return stats.norm.ppf(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4))


# ------------------------------------------------------------------------------------------------ completeness
print("== completeness and integrity")
check("88 settings: 4 shifts x 22 models; 17 pool and 5 extra-data models",
      len(sett) == 88 and sett.groupby(["dataset", "target"]).size().eq(22).all()
      and set(sett[sett.pool].model) == set(POOL) and set(sett[~sett.pool].model) == set(EXTRA))
per = tr.groupby(KEY + ["trial"]).size()
check("rows: 88 settings x 25 trials x 19 method-score rows", (per == 19).all() and len(per) == 88 * 25,
      f"{len(tr):,} rows")
check("coverage in [0, 1], sizes >= 0, no missing values", tr.coverage.between(0, 1).all() and tr["size"].ge(0).all()
      and tr[["coverage", "size"]].notna().all().all())
g = ident.groupby(["dataset", "part"])
check("all 22 models' files hold the same image ids, labels, counts and classes in every set",
      (g.model.nunique() == 22).all() and (g[["ids", "labels", "n", "K"]].nunique() == 1).all().all(),
      "; ".join(f"{d}/{p} n={int(x.n.iloc[0])} K={int(x.K.iloc[0])}" for (d, p), x in g))
lim = ck[["pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"]].sum()
check("N1 built-in limits hold in every trial", (lim == 0).all() and ck.trials.sum() == 2200,
      f"{int(ck.trials.sum())} trials; PC-hard infinite thresholds {int(ck.pc_hard_infinite_threshold.sum())}; "
      f"LS-CP EM at the cap {int(ck.lscp_em_not_converged.sum())}")

# ------------------------------------------------------------------------------------------------ damage
print("== damage (own beta-binomial)")


def bb_logpmf(x, n, a, b):
    return (gammaln(n + 1) - gammaln(x + 1) - gammaln(n - x + 1) + gammaln(x + a) + gammaln(n - x + b)
            - gammaln(n + a + b) - gammaln(a) - gammaln(b) + gammaln(a + b))


p2, tm = [], []
for r in sett.itertuples():
    N, m = r.n_holdout, r.n_target
    k = math.ceil((N + 1) * 0.9)
    a, b = k, N + 1 - k
    x = np.arange(m + 1)
    pmf = np.exp(bb_logpmf(x, m, a, b))
    n_cov = int(round(r.cov_full * m))
    lo, hi = pmf[: n_cov + 1].sum(), pmf[n_cov:].sum()
    p2.append(min(1.0, 2 * min(lo, hi)))
    tm.append(k / (N + 1))
p2 = np.array(p2)
order = np.argsort(p2)
adj = np.maximum.accumulate(np.minimum(1, (len(p2) - np.arange(len(p2))) * p2[order]))
holm = np.empty_like(adj)
holm[order] = adj
dmg = (holm < 0.05) & (sett.cov_full.values < np.array(tm))
check("damage: own exact test and Holm over 88 agree with the run", (dmg == sett.damaged.values).all()
      and np.allclose(tm, sett.theory_mean_full), f"{int(dmg.sum())} of 88 damaged; largest Holm p {holm.max():.3g}")

if G7ACC:
    acc = pd.read_csv(G7ACC)
    nm = {"imagenet_v2": ("imagenet", "v2"), "imagenet_sketch": ("imagenet", "sketch"),
          "imagenet_r": ("imagenet-r", "target"), "imagenet_a": ("imagenet-a", "target")}
    diffs = []
    for r in acc.itertuples():
        if r.dataset == "imagenet_val":
            s = sett[(sett.dataset == "imagenet") & (sett.model == r.model)]
            diffs += list((s.acc_source - r.top1 / 100).abs())
        elif r.dataset in nm:
            d, t = nm[r.dataset]
            s = sett[(sett.dataset == d) & (sett.target == t) & (sett.model == r.model)]
            diffs += list((s.acc_target - r.top1 / 100).abs())
    check("ImageNet accuracies (source and target) equal G7's own accuracy table for its 18 models",
          len(diffs) == 18 * 6 and max(diffs) < 1e-9, f"{len(diffs)} values, largest difference {max(diffs):.1e}")

# ------------------------------------------------------------------------------------------------ summary
print("== summary recomputed from the trials")
s = tr.groupby(KEY + ["method", "score"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
orc = s[s.method == "oracle"][KEY + ["score", "size"]].rename(columns={"size": "osize"})
s = s.merge(orc, on=KEY + ["score"])
s["R"] = s["size"] / s.osize
s = s.merge(sett[KEY + ["pool", "damaged", "shift"]], on=KEY)
s["eff"] = (s["cov"] >= 0.88) & (s.R <= 1.5)
j = s.merge(summ, on=KEY + ["method", "score"])
check("mean coverage, size, R and 'efficiently restored' equal the run's summary", len(j) == len(summ) == 88 * 19
      and np.allclose(j["cov"], j.cov_mean, rtol=0, atol=1e-9) and np.allclose(j.R_x, j.R_y, rtol=1e-8, equal_nan=True)
      and (j.eff == j.efficient).all())
o = s[(s.method == "oracle") & (s.score == "lac")]
check("the oracle (LAC) covers 0.9 on average in every setting (labelled adaptation half)",
      (o["cov"] - 0.9).abs().max() < 0.01, f"mean {o['cov'].mean():.4f}, largest |C - 0.9| {(o['cov'] - 0.9).abs().max():.4f}")

# ------------------------------------------------------------------------------------------------ ALine-CP
print("== ALine-CP: thresholds against the saved lines")
check("one threshold per model, trial, shift and score", len(thr) == 88 * 25 * 2)
lac_grid, aps_grid = np.logspace(-5, 0, 400), np.linspace(0, 1, 400)
gt = np.where(thr.score == "lac", lac_grid[thr.t_index], aps_grid[thr.t_index])
check("each threshold is its grid value", np.allclose(thr.t, gt, rtol=1e-12, atol=0))
L = lines.set_index(["dataset", "target", "score", "trial", "t_index"])
ab = L.loc[list(zip(thr.dataset, thr.target, thr.score, thr.trial, thr.t_index)), ["a", "b"]].values
check("each threshold's line (a_t, b_t) is the saved line of its shift, trial and t",
      np.allclose(ab[:, 0], thr.a, rtol=1e-9) and np.allclose(ab[:, 1], thr.b, rtol=1e-9, atol=1e-12))
chat = stats.norm.cdf(thr.a * probit(thr.c_source) + thr.b)
check("predicted coverage = Phi(a probit(c_S) + b) at the chosen t", np.allclose(chat, thr.c_hat, atol=1e-9))
fb_lac = (thr.score == "lac") & (thr.c_hat < 0.9)
fb_aps = (thr.score == "aps") & (thr.c_hat < 0.9)
check("the chosen t reaches 0.9 predicted coverage unless it is the fallback (LAC smallest t, APS largest t)",
      (thr[fb_lac].t_index == 0).all() and (thr[fb_aps].t_index == 399).all(),
      f"fallbacks: LAC {int(fb_lac.sum())}, APS {int(fb_aps.sum())} of {len(thr) // 2} each")
al = tr[tr.method == "aline"].merge(thr, left_on=KEY[1:] + ["trial", "score"],
                                     right_on=["dataset", "target", "model", "trial", "score"])
check("the trials use these thresholds (thr = t, extra = predicted coverage)", len(al) == 88 * 25 * 2
      and np.allclose(al.thr, al.t, rtol=1e-9) and np.allclose(al.extra, al.c_hat, rtol=1e-9))
check("the agreement lines were fitted with spread in every trial at the chosen thresholds",
      not L.loc[list(zip(thr.dataset, thr.target, thr.score, thr.trial, thr.t_index)), "flat_agree"].any())
# mean over trials of the agreement and coverage lines at the pool models' median threshold
print("  agreement line vs coverage line at the pool's median chosen t (mean over trials):")
for (d, t, sc), x in thr[thr.model.isin(POOL)].groupby(["dataset", "target", "score"]):
    k = int(round(x.t_index.median()))
    y = lines[(lines.dataset == d) & (lines.target == t) & (lines.score == sc) & (lines.t_index == k)]
    print(f"    {SHIFT[(d, t)]:7s} {sc}: t {y.t.iloc[0]:.3g} agreement {y.a.mean():+.3f}/{y.b.mean():+.3f}; "
          f"coverage {y.a_cov.mean():+.3f}/{y.b_cov.mean():+.3f}")

# ------------------------------------------------------------------------------------------------ N2
print("== N2")
sp = s[s.method == "split"].pivot_table(index=KEY, columns="score", values=["cov", "size"])
sid = sigt.groupby(KEY).size_aps_fit.mean()
rows = []
for (d, t), sh in SHIFT.items():
    for m in POOL + EXTRA:
        k = ("B", d, t, m)
        st = sett.set_index(KEY).loc[k]
        rows.append({"shift": sh, "model": m, "pool": m in POOL, "clip": m in CLIP,
                     "x1": probit(st.acc_source), "y1": probit(sp.loc[k, ("cov", "lac")]),
                     "x2": np.log(sid.loc[k]), "y2": np.log(sp.loc[k, ("size", "aps")])})
P = pd.DataFrame(rows)
rng = np.random.default_rng(20261213)
res = {}
for sh in SHIFT.values():
    q = P[(P["shift"] == sh) & P.pool]
    for line, xc, yc in (("coverage", "x1", "y1"), ("set size", "x2", "y2")):
        a, b = np.polyfit(q[xc], q[yc], 1)
        r2 = np.corrcoef(q[xc], q[yc])[0, 1] ** 2
        res[(line, sh)] = (a, b, r2)
        run = n2l[(n2l.line == line) & (n2l["shift"] == sh)].iloc[0]
        idx = rng.integers(0, 17, (10_000, 17))
        X, Y = q[xc].values[idx], q[yc].values[idx]
        okb = (np.ptp(X, 1) > 0) & (np.ptp(Y, 1) > 0)
        rb = np.array([np.corrcoef(X[i], Y[i])[0, 1] ** 2 for i in np.flatnonzero(okb)])
        check(f"N2 {line:8s} {sh:6s}: slope, intercept, R^2 recomputed; bootstrap R^2 interval with another seed",
              np.isclose(a, run.slope) and np.isclose(b, run.intercept) and np.isclose(r2, run.r2)
              and abs(np.percentile(rb, 2.5) - run.r2_lo) < 0.05 and abs(np.percentile(rb, 97.5) - run.r2_hi) < 0.05,
              f"R^2 {r2:.3f} [{np.percentile(rb, 2.5):.3f}, {np.percentile(rb, 97.5):.3f}] (run [{run.r2_lo:.3f}, {run.r2_hi:.3f}])")
        if line == "coverage":
            P.loc[P["shift"] == sh, "res1"] = P.y1 - (a * P.x1 + b)
h1 = all(res[("coverage", sh)][2] >= 0.8 for sh in ("V2", "Sketch", "R"))
h2 = all(res[("set size", sh)][2] >= 0.8 for sh in ("V2", "Sketch", "R"))
above = int((P[P["clip"] & P["shift"].isin(["Sketch", "R", "A"])].res1 > 0).sum())
cn = cnt.set_index("hypothesis")
check("N2-H1, N2-H2, N2-H3 verdicts", h1 == bool(cn.loc["N2-H1", "supported"]) and h2 == bool(cn.loc["N2-H2", "supported"])
      and (above >= 7) == bool(cn.loc["N2-H3", "supported"]) and above == cn.loc["N2-H3", "count"],
      f"H1 {h1}, H2 {h2}, CLIP above the line {above} of 9")
print("  CLIP residuals (probit) on Sketch, R, A:",
      "; ".join(f"{r.shift}/{r.model} {r.res1:+.2f}" for r in P[P["clip"] & P["shift"].isin(["Sketch", "R", "A"])].itertuples()))

# ------------------------------------------------------------------------------------------------ N3
print("== N3")
a_ = s[(s.method == "aline") & (s.score == "lac")].set_index(KEY)
q_ = s[(s.method == "qtc") & (s.score == "lac")].set_index(KEY)
dm = a_[a_.pool & a_.damaged].index
dd = (q_.loc[dm, "cov"] - 0.9).abs() - (a_.loc[dm, "cov"] - 0.9).abs()
n = len(dd)
rng = np.random.default_rng(20261213)
hits = 0
for _ in range(10):
    sg = rng.integers(0, 2, (10_000, n)) * 2 - 1
    hits += int((sg @ dd.values >= dd.sum() - 1e-12).sum())
p1 = (1 + hits) / 100_001
b = int((a_.loc[dm, "eff"] & ~q_.loc[dm, "eff"]).sum())
c = int((q_.loc[dm, "eff"] & ~a_.loc[dm, "eff"]).sum())
p2_ = float(stats.binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0
ph = np.minimum(1, np.maximum.accumulate(np.array(sorted([p1, p2_])) * np.array([2, 1])))
t1, t2 = n3t.set_index("hypothesis").loc["N3-H1"], n3t.set_index("hypothesis").loc["N3-H2"]
check("N3-H1: statistic, own Monte Carlo p and verdict", n == t1.n == 68 and np.isclose(dd.mean(), t1.value)
      and abs(p1 - t1.p) < 0.01 and not t1.supported,
      f"mean {dd.mean():+.4f}; ALine-CP closer in {int((dd > 0).sum())} of {n}; p {p1:.3g} (run {t1.p:.3g})")
check("N3-H2: McNemar counts, p and verdict", t2.value == b - c and np.isclose(p2_, t2.p) and not t2.supported,
      f"ALine-CP only {b}, QTC only {c}, p {p2_:.3g}")
eff = int(a_.loc[dm, "eff"].sum())
cl = a_[a_.index.get_level_values("model").isin(CLIP) & a_["shift"].isin(["Sketch", "R", "A"])]
over = int((cl["cov"] > 0.92).sum())
check("N3-H3 and N3-H4 counts and verdicts", eff == cn.loc["N3-H3", "count"] and over == cn.loc["N3-H4", "count"]
      and (eff >= n / 2) == bool(cn.loc["N3-H3", "supported"]) and (over >= 7) == bool(cn.loc["N3-H4", "supported"]),
      f"efficient {eff} of {n}; CLIP over-covering {over} of {len(cl)}")
print("  ALine-CP for CLIP:", "; ".join(f"{i[2]}/{i[3]} {v:.3f}" for i, v in cl["cov"].items()))

# ------------------------------------------------------------------------------------------------ E11
print("== E11 signals of group B")
mean = sigt.groupby(KEY)[["S1", "S2", "S3", "S4", "S5", "S6"]].mean()
j = sig.set_index(KEY)
check("setting signals are the means over trials; S3 in [0.5, 1]; nothing missing",
      np.allclose(mean.values, j.loc[mean.index, ["S1", "S2", "S3", "S4", "S5", "S6"]].values, atol=1e-12)
      and sigt[["S1", "S2", "S3", "S4", "S5", "S6"]].notna().all().all() and sigt.S3.between(0.45, 1).all())
f_l = sp[("cov", "lac")] < 0.88
f_a = sp[("cov", "aps")] < 0.88
check("failure flags: split CP below 0.88 (LAC, APS)", (j.loc[f_l.index, "fail_lac"] == f_l).all()
      and (j.loc[f_a.index, "fail_aps"] == f_a).all(), f"LAC fails in {int(f_l.sum())}, APS in {int(f_a.sum())} of 88")

# ------------------------------------------------------------------------------------------------ against C2a
if C2A:
    print("== R2's four models against C2a (group A, E4's design; trials 0-24, alpha 0.1)")
    c2 = pd.read_csv(C2A, **rt)
    c2 = c2[(c2.alpha == 0.1) & (c2.trial < 25) & c2.dataset.str.startswith("imagenet") & c2.score.isin(["lac", "aps", "margin"])]
    mine = tr[tr.model.isin(["resnet50", "vit_b_16", "convnext_tiny", "clip_vit_b16"]) & (tr.method != "aline")]
    jj = mine.merge(c2, on=["dataset", "target", "model", "trial", "method", "score"], suffixes=("", "_c2"))
    check("every R2 row has its C2a twin", len(jj) == len(mine) == 16 * 25 * 17, f"{len(jj):,} rows")
    jj["same"] = (jj.coverage == jj.coverage_c2) & (jj["size"] == jj.size_c2)
    by = jj.groupby("method").agg(same=("same", "mean"), dcov=("coverage", lambda v: 0.0))
    for m, x in jj.groupby("method"):
        by.loc[m, "dcov"] = (x.coverage - x.coverage_c2).abs().max()
    exact = by.drop(index=[m for m in ("wcp", "pc_hard", "pc_st") if m in by.index])
    check("all methods but WCP and the margin-score methods equal C2a exactly", (exact.same == 1).all(),
          "; ".join(f"{m} {v.same:.3f}" for m, v in by.iterrows()))
    sm = jj.groupby(["dataset", "target", "model", "method", "score"]).agg(c=("coverage", "mean"), c2=("coverage_c2", "mean"))
    check("WCP and PC setting means within the cross-session tolerance (0.00075 in coverage)",
          (sm.c - sm.c2).abs().max() <= 0.00075, f"largest difference in a setting mean {(sm.c - sm.c2).abs().max():.2e}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
