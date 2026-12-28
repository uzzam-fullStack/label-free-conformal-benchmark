"""Independent check of run C5d from its saved files and the earlier runs' saved results. No pipeline code is imported.
From the repository root (needs gcc):
    python results/c5d/independent_check_c5d.py results/c5d results/c5d/c5d_signals_trials.csv.gz results"""
import ctypes, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
R, TR, PREV = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
K = ["group", "dataset", "target", "model"]
rd = lambda p: pd.read_csv(p, float_precision="round_trip")
prev = lambda n: rd(next(PREV.rglob(n)))
res = lambda n: rd(R / f"c5d_{n}.csv")
allok = True
def check(name, c, d=""):
    global allok; allok &= bool(c); print(("PASS  " if c else "FAIL  ") + name + (f" | {d}" if d else ""))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); out[i] = run
    return out
M = ["qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp"]
SC = {"pc_hard": "margin", "pc_st": "margin"}
E11G = list("ABCDEF") + ["A+"]
# ---- earlier results, one long table
c2 = pd.concat([prev("c2a_summary.csv"), prev("c2b_summary.csv")])
c2s = pd.concat([prev("c2a_settings.csv"), prev("c2b_settings.csv")])
e7, e7s = prev("e7_summary.csv").assign(alpha=.1), prev("e7_settings.csv")
c5, c5s = prev("c5c_summary.csv").assign(alpha=.1), prev("c5c_settings.csv")
c1 = prev("c1_summary.csv"); c1 = c1[(c1.exp == "E5") & (c1.variant == "noshift")].assign(group="G", target="noshift")
L = pd.concat([x.reindex(columns=K + ["method", "score", "alpha", "cov_mean", "size_mean", "extra_mean", "fuc_mean", "n_eligible", "fuc_groups_mean"]) for x in (c2, e7, c5, c1)])
o = L[L.method == "oracle"][K + ["score", "alpha", "size_mean"]].rename(columns={"size_mean": "os"})
L = L.merge(o, on=K + ["score", "alpha"], how="left")
L["rest"] = L.cov_mean >= 1 - L.alpha - .02; L["eff"] = L.rest & (L.size_mean / L.os <= 1.5)
get = lambda m, a=.1, s=None: L[(L.method == m) & (L.score == (s or SC.get(m, "lac"))) & np.isclose(L.alpha, a)].set_index(K)
# ---- units: damage from the saved p-values, own Holm within each registered family
st = pd.concat([c2s, e7s, c5s])
st["sub"] = st.cov_full < st.theory_mean_full
U = res("units"); u = U.set_index(K)
d = {}
for g, x in st.groupby("group"):
    for k, h, s in zip(x[K].itertuples(index=False, name=None), holm(x.p_two), x["sub"]): d[k] = h < .05 and s
fl = pd.concat([c2s, e7s, c5s]).set_index(K).damaged.astype(bool)
check("units: 520 settings; group sizes", len(U) == 520 and U.groupby("group").size().to_dict() == {"A": 25, "A+": 3, "A-seeds": 24, "B": 88, "C": 300, "D": 8, "E": 8, "F": 16, "G": 48})
check("damage flags equal the earlier runs' flags; G has none", (u.damaged[fl.index] == fl).all() and not U[U.group == "G"].damaged.any(), str(U[U.damaged].groupby("group").size().to_dict()))
new = [k for k in d if k[0] in ("C", "B", "A+", "D", "E", "F")]
bad = [k for k in new if d[k] != fl[k]]
check("own Holm over each group's settings gives the same flags (B, C, A+, D, E, F)", not bad, f"{len(new)} settings, {len(bad)} differ {bad[:3]}")
# ---- signals
t = rd(TR); t["alpha"] = t.alpha.round(4)
n = t.groupby(K + ["alpha"]).size()
check("trial file: 432 settings; 100 trials at 3 levels (group C: 25 at 0.1)", t.groupby(K).ngroups == 432 and all(v == (25 if k[0] == "C" else 100) for k, v in n.items()), f"{len(t):,} rows")
for s in ("lac", "aps"): assert np.allclose(t[f"rel_{s}"], (t[f"size_{s}_adapt"] - t[f"size_{s}_fit"]) / t[f"size_{s}_fit"], atol=1e-7, equal_nan=True)
m = t[t.alpha == .1].groupby(K)[["S1", "S2", "S3", "rel_lac", "rel_aps", "S6"]].mean()
sg = ["S1", "S2", "S3", "S4", "S5", "S6"]
check("setting signals are the trial means (432 settings)", np.allclose(m.values, u.loc[m.index, sg].values, atol=1e-8))
cs = prev("c5c_signals.csv").set_index(K)
check("group B's signals are C5c's (88 settings)", np.allclose(cs[sg].values, u.loc[cs.index, sg].values, atol=1e-12))
ct = prev("c5c_signals_trials.csv.gz").set_index(["dataset", "target", "model", "trial"])
a = t[(t.group == "A") & (t.alpha == .1) & (t.trial < 25) & t.dataset.str.startswith("imagenet")].set_index(["dataset", "target", "model", "trial"])
df = np.abs(a[["S1", "S2", "S3", "size_lac_fit", "size_lac_adapt", "size_aps_fit", "size_aps_adapt"]] - ct.loc[a.index, ["S1", "S2", "S3", "size_lac_fit", "size_lac_adapt", "size_aps_fit", "size_aps_adapt"]])
check("group A's ImageNet trials 0-24 equal C5c's for the same four models (S1-S3 and set sizes)", df.values.max() < 1e-6, f"{len(a)} trials, largest difference {df.values.max():.1e}")
f = t.groupby(K + ["alpha"])[["f1", "f2"]].mean(); worst = 0
for v, c in (("ecp1", "f1"), ("ecp2", "f2")):
    s = L[(L.method == v) & (L.score == "lac")].assign(alpha=lambda x: x.alpha.round(4)).set_index(K + ["alpha"]).extra_mean
    worst = max(worst, (f[c] / s.reindex(f.index) - 1).abs().max())
check("ECP's mean f(u) equals the earlier runs' in every setting and level", worst < 1e-8, f"{2 * len(f)} values, largest relative difference {worst:.1e}")
fam = res("s6_families"); check("all S6 families aligned", fam.aligned.all(), f"{len(fam)}")
# ---- E10
q = get("split"); q = q[q.index.isin(U[U.damaged & U.group.isin(["A", "A+", "D", "E"])].set_index(K).index)]
q = q[q.n_eligible >= 5]; h = res("e10_h1").set_index("method"); ok = True; line = []
for me in M:
    x = get(me).loc[q.index]; r = x[x.rest]; k = int((r.fuc_mean >= .1).sum()); ok &= (h.loc[me, "restored"], h.loc[me, "fuc_ge_010"]) == (len(r), k); line.append(f"{me} {k}/{len(r)}")
check("E10-H1 counts", ok and len(q) == 26, f"n {len(q)}; " + ", ".join(line))
dd = (q.fuc_mean - get("mondrian").loc[q.index].fuc_mean).values
hs = lambda v: (np.array(np.meshgrid(*[[-1, 1]] * len(v), indexing="ij")).reshape(len(v), -1) * v[:, None]).sum(0)
l, r = np.sort(hs(dd[:13])), hs(dd[13:]); cntp = (len(l) - np.searchsorted(l, dd.sum() - 1e-12 - r)).sum()
pe = cntp / 2 ** len(dd); e = res("e10").iloc[0]
check("E10-H2: mean difference; exact p over all 2^26 sign patterns", np.isclose(dd.mean(), e.h2_mean_delta) and pe < 1e-4 and (dd > 0).sum() == 24, f"mean {dd.mean():+.4f}, exact p {pe:.2g} (run {e.h2_p:.2g})")
# ---- E11
B = U[U.group.isin(E11G)].copy()
for s in ("lac", "aps"): B[f"F{s}"] = get("split", s=s).cov_mean.reindex(pd.MultiIndex.from_frame(B[K])).values < .88
T = res("e11_auroc"); mxd = 0; ci = 0
B["cl"] = np.where(B.group == "F", "mmlu", B.dataset) + "|" + B.model
cl, ci_ = np.unique(B.cl, return_inverse=True); rng = np.random.default_rng(777); W = rng.multinomial(len(cl), np.ones(len(cl)) / len(cl), 4000)[:, ci_]
def bo(sig, y):
    A = (sig[y][:, None] > sig[~y][None]) + .5 * (sig[y][:, None] == sig[~y][None]); w1, w0 = W[:, y], W[:, ~y]
    with np.errstate(all="ignore"): return ((w1 @ A) * w0).sum(1) / (w1.sum(1) * w0.sum(1))
keep = {}
for r in T.itertuples():
    y = B[f"F{r.failure.lower()}"].values; s = B[r.signal].values
    mxd = max(mxd, abs(roc_auc_score(y, s) - r.auroc)); b = bo(s, y); keep[r.failure, r.signal] = b
    ci = max(ci, abs(np.nanpercentile(b, 2.5) - r.lo), abs(np.nanpercentile(b, 97.5) - r.hi))
check("E11: 12 AUROCs (scikit-learn) and their intervals (own bootstrap, another seed)", mxd < 1e-12 and ci < .03 and len(B) == 448, f"LAC fails {B.Flac.sum()}, APS {B.Faps.sum()} of {len(B)}; largest interval-end difference {ci:.3f}; {len(cl)} clusters")
D = keep["LAC", "S6"] - keep["LAC", "S1"]; D = D[np.isfinite(D)]; p3 = (1 + (D <= 0).sum()) / (1 + len(D)); h3 = res("e11_h3").iloc[0]
check("E11-H3 p and verdict", abs(p3 - h3.p) < .03 and p3 > .05, f"p {p3:.3f} (run {h3.p:.3f})")
nof = B[~B.Flac].groupby("group").size().to_dict(); print("      settings without LAC failure:", nof)
# ---- N1
bt = prev("c5c_trials.csv.gz"); bt = bt[(bt.score == "lac")]; pv = bt[bt.method.isin(["split", "oracle", "ecp1", "ecp2"])].set_index(K + ["trial", "method"])[["thr", "extra"]].unstack()
P = pd.concat([t[t.alpha == .1].set_index(K + ["trial"])[["tau_s", "tau_o", "f1", "f2"]], pd.DataFrame({"tau_s": 1 - pv["thr", "split"], "tau_o": 1 - pv["thr", "oracle"], "f1": pv["extra", "ecp1"], "f2": pv["extra", "ecp2"]})])
dm = U[U.damaged & U.group.isin(E11G)].set_index(K).index; n1 = res("n1_p1"); ok = True; line = []
for v, c in (("ecp1", "f1"), ("ecp2", "f2")):
    con = (P[c] * P.tau_o >= P.tau_s).groupby(level=K).mean().loc[dm] >= .5; ag = con == get(v).rest.loc[dm]
    ok &= ag.sum() == n1[n1.method == v].agree.sum(); line.append(f"{v} {ag.sum()}/{len(ag)} = {ag.mean():.1%}")
    print("     ", v, "disagreements by group", ag[~ag].groupby(level="group").size().to_dict(), "| limit reached but not restored", int((con & ~get(v).rest.loc[dm]).sum()), "| restored without it", int((~con & get(v).rest.loc[dm]).sum()))
check("N1-P1 counts", ok, "; ".join(line))
x = U[U.group.isin(E11G + ["G"]) & (U.S3 <= .6)].set_index(K); w = (get("wcp").cov_mean - get("split").cov_mean).loc[x.index]
check("N1-P2 counts", len(w) == 135 and (w.abs() <= .01).sum() == 72, f"{(w.abs() <= .01).sum()} of {len(w)}")
print("      WCP minus split where AUC <= 0.6, by group (mean, min, max):", {g: tuple(round(z, 3) for z in (v.mean(), v.min(), v.max())) for g, v in w.groupby(level="group")})
print("      by AUC <= 0.55:", int((w[x.S3 <= .55].abs() <= .01).sum()), "of", int((x.S3 <= .55).sum()))
# ---- N5
HERE = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(tempfile.mkdtemp(), "tree.so")
subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "independent_check_c5d_tree.c"), "-lm"], check=True)
lib = ctypes.CDLL(so)
FE = ["n_classes", "modality", "f1"] + sg
X = U[U.damaged & U.group.isin(E11G)].reset_index(drop=True); ix = pd.MultiIndex.from_frame(X[K])
X["f1"] = get("ecp1").extra_mean.reindex(ix).values
mod = lambda z: 2 if z.startswith(("amazon", "civil", "mmlu")) else 1 if z in ("har", "isolet", "shoppers") else 0
X["modality"] = [mod(z) for z in X.dataset]
XX = X[FE].astype(float).values; EE = np.column_stack([get(me).eff.reindex(ix).values for me in M]).astype(np.uint8); assert np.isfinite(XX).all()
def fit(tr):
    x, e_ = np.ascontiguousarray(XX[tr]), np.ascontiguousarray(EE[tr]); od = np.argsort(x, axis=0, kind="stable").T.astype(np.int32).copy(); out = np.zeros(12)
    lib.fit(len(x), x.ctypes.data_as(ctypes.c_void_p), e_.ctypes.data_as(ctypes.c_void_p), od.ctypes.data_as(ctypes.c_void_p), 10, out.ctypes.data_as(ctypes.c_void_p)); return out
def app(o_, x):
    go = lambda f, t_, v: v[1] == t_ if f == 1 else v[int(f)] <= t_
    r = []
    for v in x:
        n_ = o_[4:8] if o_[2] < 0 or go(o_[2], o_[3], v) else o_[8:12]
        r.append(int(n_[2] if n_[0] < 0 or go(n_[0], n_[1], v) else n_[3]))
    return np.array(r)
F5 = res("n5_folds").set_index("held_out"); G = S = 0; ok = True; al = 0
for g in F5.index:
    te = (X.group == g).values; o_ = fit(~te); pr = app(o_, XX[te]); gu = int(EE[te][np.arange(te.sum()), pr].sum()); b1 = int(EE[~te].sum(0).argmax()); s1 = int(EE[te][:, b1].sum())
    ok &= (gu, s1, M[b1]) == (F5.guide[g], F5.single_best[g], F5.single_method[g]); G += gu; S += s1
    print(f"      held out {g:2s} n {te.sum():3d}: guide {gu}, single best {M[b1]} {s1}, best possible per setting {int(EE[te].any(1).sum())}")
o_ = fit(np.ones(len(X), bool)); n5 = res("n5").iloc[0]
check("N5: brute-force trees (C) give the same held-out counts and the same full guide value", ok and (G, S) == (n5.guide_total, n5.single_total) and o_[0] == n5.full_value, f"{G} vs {S}; full guide {int(o_[0])} of {len(X)}")
print("      efficiently restored by method, all 420:", dict(zip(M, EE.sum(0).tolist())), "| some method works in", int(EE.any(1).sum()))
# ---- one correction
oc = res("one_correction"); pp = list(prev("c2a_hypotheses.csv").p.dropna()) + list(prev("c2b_hypotheses.csv").p.dropna()) + list(prev("e7_e7.csv").p) + list(prev("c1_hypotheses.csv").p.dropna()) + [e.h2_p, h3.p] + list(prev("c5c_n3_tests.csv").p)
check("one correction: the 23 raw p-values are the earlier runs'; Holm recomputed", len(oc) == 23 and np.allclose(oc.p, pp, atol=1e-12) and np.allclose(oc.p_holm_all, holm(pp)), "changed: " + ", ".join(oc[oc.changed].test))
# ---- E4b leaving one group out: H2 and H3 with own exact sign flip
lg = res("e4b_leave_one_group_out"); ok = True
for g in ["A+", "D", "E", "F"]:
    ids = U[U.damaged & U.group.isin([z for z in ["A+", "D", "E", "F"] if z != g])].set_index(K).index
    for me in ["qtc", "ecp1", "ecp2", "pc_st", "wcp"]:
        v = (get(me).cov_mean - get("split", s=SC.get(me, "lac")).cov_mean).loc[ids].values; z = lg[(lg.left_out == g) & (lg.hypothesis == "E4b-H2") & (lg.method == me)].iloc[0]
        s_ = hs(v); ok &= np.isclose(v.mean(), z.value) and np.isclose((s_ >= v.sum() - 1e-12).mean(), z.p)
check("E4b-H2 leaving one group out: means and exact p-values", ok)
print("\nALL CHECKS PASSED" if allok else "\nSOME CHECKS FAILED")
