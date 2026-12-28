"""c4_analyses.py - E7 of pre-registration 2 (osf.io/584gf): dose-response on ImageNet-C, group C.

Run C4a runs the noise and blur categories; run C5 runs weather and digital and then E7's registered tests over all
60 series (15 distortions x 4 models, severities 1-5), with --combine.

Group C (section 3): clean ImageNet val -> the same task under each distortion and severity; R2's four models;
25 trials; alpha 0.1, the primary configuration (section 8's other levels and scores apply to the groups with 100
trials). Trial design (E4's, with these choices, fixed before the run): in trial r the 50,000 validation images are
split at random into two halves of 25,000, the same split for every model, distortion and severity (seed
("imagenet-c", "c-image-split", r)); the source takes the clean copies of the first half (calibration half: its first
12,500; fitting half: the rest) and the target the distorted copies of the second half (adaptation half: its first
12,500; evaluation half: the rest). So no image's clean copy calibrates its own distorted copy, and each
dose-response series is paired.
Methods: split CP (LAC, APS, margin), the oracle (LAC, APS, margin), QTC (-T, -S), ECP-1, ECP-2, WCP, SFCP, LS-CP,
Mondrian split CP (LAC), PC-hard and PC-ST (margin). Damage (section 3): E3's exact test with the whole clean set as
calibration set and the whole distorted set as target; its Holm family (the 300 settings) is applied in C5.
E7 (section 7): H1, rho(severity, mean set size) of split CP, LAC (< 0) and APS (> 0); H2, rho(severity, shortfall)
> 0 for QTC, ECP-1, ECP-2 and WCP, and rho(severity, R) > 0 for PC-ST; sign-flip tests over the 60 series. H3,
rho(delta_cal, QTC coverage - 0.9) > 0 over the 300 settings, permutation test. Holm over the 8 tests. A series whose
values do not change with severity gets rho = 0 (as in E9).

    python c4_analyses.py --categories noise blur --input-root /kaggle/input --out-dir results/c4a
    python c4_analyses.py --categories weather digital --input-root /kaggle/input --out-dir results/c5_e7
    python c4_analyses.py --combine results/c4a results/c5_e7 --out-dir results/e7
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
from scipy import stats

import c1_analyses as C1
import c2_analyses as C2
import c_data as D
import cpshift as cp
import e4_label_free as E4
import methods as M
import methods_c as MC

ALPHA = 0.1
KEY = ["group", "dataset", "target", "model"]
DS = "imagenet-c"
N_IMAGES = 50_000
H2_SHORTFALL = ("qtc", "ecp1", "ecp2", "wcp")
LABEL = C1.LABEL
PRIMARY_SCORE = C1.PRIMARY_SCORE


def image_parts(seed: int, r: int, n: int = N_IMAGES):
    """Trial r: (calibration, fitting) indices of the clean images and (adaptation, evaluation) indices of the
    distorted images; the two halves of the images are disjoint."""
    perm = np.random.default_rng(cp.stable_seed(seed, DS, "c-image-split", r)).permutation(n)
    src, tgt = perm[: n // 2], perm[n // 2:]
    return src[: len(src) // 2], src[len(src) // 2:], tgt[: len(tgt) // 2], tgt[len(tgt) // 2:]


def run_trials(spec, src, tgt, X_src, X_tgt, K, args):
    rows = []
    checks = {"pc_hard_above_accuracy": 0, "pc_hard_infinite_threshold": 0, "sfcp_outside_oracle": 0,
              "ecp_below_split": 0, "ecp_not_split_at_u_le_1": 0, "lscp_em_not_converged": 0, "trials": 0}
    a = ALPHA
    for r in range(args.n_trials):
        cal, fit, ad, ev = image_parts(args.seed, r, len(src["y"]))
        y_ev = tgt["y"][ev]
        acc_ev = float(np.mean(tgt["top"][ev] == y_ev))
        thr, extra, label_thr = {}, {}, {}
        for s in ("lac", "aps", "margin"):
            thr[("split", s)] = cp.conformal_quantile(src["s"][s][cal], a)
            thr[("oracle", s)] = cp.conformal_quantile(tgt["s"][s][ad], a)
        q, betas = M.qtc_thresholds(src["s"]["lac"][cal], src["conf"][cal], tgt["conf"][ad], a)
        for v in ("qtc", "qtc_t", "qtc_s"):
            thr[(v, "lac")], extra[(v, "lac")] = q[v], betas[v]
        for v, power in (("ecp1", 1), ("ecp2", 2)):
            f = M.ecp_factor(tgt["P"][ad], a, power, ent=tgt["ent"][ad])
            thr[(v, "lac")], extra[(v, "lac")] = M.ecp_lac_threshold(thr[("split", "lac")], f), f
        thr[("pc_hard", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], tgt["top"][ad], a)
        rng_pc = np.random.default_rng(cp.stable_seed(args.seed, DS, spec["target"], "c4-pc", r, a))
        u, _ = M.source_tuned_u(src["S"]["margin"][fit], src["y"][fit], src["P"][fit], a, rng_pc,
                                ent=src["ent"][fit], top=src["top"][fit])
        rand = rng_pc.integers(0, K, size=len(ad))
        pl = M.pseudo_labels(tgt["P"][ad], tgt["ent"][ad], u, rand, tgt["top"][ad])
        thr[("pc_st", "margin")], extra[("pc_st", "margin")] = M.pseudo_threshold(tgt["S"]["margin"][ad], pl, a), u
        w_cal, w_ev = M.domain_classifier_weights(X_src[fit], X_tgt[ad], [X_src[cal], X_tgt[ev]])
        thr[("wcp", "lac")] = M.weighted_thresholds(src["s"]["lac"][cal], w_cal, w_ev, a)
        extra[("wcp", "lac")] = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2) / len(w_cal))
        thr[("sfcp", "lac")] = MC.sfcp_threshold(tgt["S"]["lac"][ad], tgt["top"][ad], a)
        pi_s = MC.class_shares(src["y"][cal], K)
        pi_t, em_iter, em_ok = MC.em_label_shift(tgt["P"][ad], pi_s)
        checks["lscp_em_not_converged"] += int(not em_ok)
        label_thr[("lscp", "lac")] = MC.lscp_thresholds(src["s"]["lac"][cal], src["y"][cal],
                                                        MC.label_shift_weights(pi_t, pi_s), a)
        extra[("lscp", "lac")] = em_iter
        label_thr[("mondrian", "lac")] = MC.mondrian_thresholds(src["s"]["lac"][cal], src["y"][cal], K, a)
        res = {}
        for per_label, table in ((False, thr), (True, label_thr)):
            for (meth, s), t in table.items():
                out, covered = C2.evaluate(tgt["S"][s][ev], tgt["s"][s][ev], y_ev, t, K, per_label)
                res[(meth, s)] = out
                fc, ne = C2.fuc(covered, y_ev, K, a)
                scal = float(t) if np.ndim(t) == 0 else np.nan
                rows.append((r, meth, s, *out, extra.get((meth, s), np.nan), scal, fc, ne))
        checks["trials"] += 1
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
    cols = ["trial", "method", "score", "coverage", "size", "inf_share", "worst_class", "extra", "thr", "fuc",
            "n_eligible"]
    df = pd.DataFrame(rows, columns=cols)
    df.insert(0, "alpha", ALPHA)
    for i, k in enumerate(KEY + ["category", "distortion", "severity"]):
        df.insert(i, k, spec[k])
    return df, checks


def run_job(job: dict, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = D.load_group_c(spec, job["paths"])
    P_h, y_h, P_t, y_t = d["P_h"], d["y_h"], d["P_t"], d["y_t"]
    N, K = P_h.shape
    u_h = np.random.default_rng(cp.stable_seed(args.seed, DS, "u")).uniform(size=N)
    u_t = np.random.default_rng(cp.stable_seed(args.seed, DS, "u", spec["target"])).uniform(size=N)
    src = C2.prepare_source(P_h, y_h, u_h, args)
    tgt = C1.prepare(P_t, y_t, u_t, args)
    X_src, X_tgt = E4.pred_features(P_h), E4.pred_features(P_t)
    df, checks = run_trials(spec, src, tgt, X_src, X_tgt, K, args)
    q_full = cp.conformal_quantile(src["s"]["lac"], ALPHA)                 # damage: E3's analysis A
    n_cov = int(np.sum(tgt["s"]["lac"] <= q_full))
    test = cp.exact_shift_test(N, N, n_cov, ALPHA)
    acc_s, conf_s = float(np.mean(src["top"] == y_h)), float(src["conf"].mean())
    acc_t, conf_t = float(np.mean(tgt["top"] == y_t)), float(tgt["conf"].mean())
    meta = {**{k: spec[k] for k in KEY + ["category", "distortion", "severity"]}, "n_classes": K, "n_images": N,
            "n_cal": N // 4, "n_adapt": N // 4, "n_eval": N - 3 * (N // 4), "acc_source": acc_s,
            "conf_source": conf_s, "acc_target": acc_t, "conf_target": conf_t,
            "delta_cal": (acc_t - conf_t) - (acc_s - conf_s), "acc_drop": acc_s - acc_t, "cov_full": n_cov / N,
            "theory_mean_full": test["theory_mean"], "p_under": test["p_under"], "p_two": test["p_two"],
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


# ---------------------------------------------------------------------------------------- analysis
def summarize(trials: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    g = trials.groupby(KEY + ["category", "distortion", "severity", "method", "score"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), size_mean=("size", "mean"),
              inf_share=("inf_share", "mean"), worst_class_mean=("worst_class", "mean"), fuc_mean=("fuc", "mean"),
              extra_mean=("extra", "mean"), n_trials=("coverage", "size")).reset_index()
    orc = s[s.method == "oracle"][KEY + ["score", "size_mean"]].rename(columns={"size_mean": "oracle_size"})
    s = s.merge(orc, on=KEY + ["score"], how="left")
    s["shortfall"] = (1 - ALPHA) - s.cov_mean
    s["R"] = s.size_mean / s.oracle_size
    s["restored"] = s.cov_mean >= 1 - ALPHA - 0.02
    s["efficient"] = s.restored & (s.R <= 1.5)
    return s.merge(settings[KEY + ["delta_cal", "acc_drop", "p_two", "cov_full", "theory_mean_full"]], on=KEY,
                   how="left")


def rho_series(summary: pd.DataFrame, method: str, score: str, value: str, dose: str = "severity") -> pd.Series:
    """Spearman rho(dose, value) for each series (distortion, model); 0 when the value does not change."""
    x = summary[(summary.method == method) & (summary.score == score)]
    out = {}
    for (c, m), g in x.groupby(["distortion", "model"]):
        g = g.sort_values("severity")
        if g[value].nunique() < 2 or g[dose].nunique() < 2:
            out[(c, m)] = 0.0
        else:
            out[(c, m)] = float(stats.spearmanr(g[dose], g[value]).statistic)
    return pd.Series(out).sort_index()


E7_TESTS = [("E7-H1", "split", "lac", "size_mean", -1), ("E7-H1", "split", "aps", "size_mean", +1),
            ("E7-H2", "qtc", "lac", "shortfall", +1), ("E7-H2", "ecp1", "lac", "shortfall", +1),
            ("E7-H2", "ecp2", "lac", "shortfall", +1), ("E7-H2", "wcp", "lac", "shortfall", +1),
            ("E7-H2", "pc_st", "margin", "R", +1)]


def e7_analyze(summary: pd.DataFrame, settings: pd.DataFrame, args, final: bool):
    """E7's tests. final=False (a part of the 60 series): the statistics only, labelled provisional."""
    rows, sec = [], []
    n_series = summary.groupby(["distortion", "model"]).ngroups
    for hyp, meth, sc, val, sign in E7_TESTS:
        rho = rho_series(summary, meth, sc, val)
        d = sign * rho.values
        p = C1.sign_flip(d, args.n_perm, args.seed) if final else np.nan
        rows.append({"hypothesis": hyp, "method": meth, "score": sc, "value": val, "n": len(rho),
                     "mean_rho": float(rho.mean()), "predicted": "< 0" if sign < 0 else "> 0",
                     "in_direction": int((d > 0).sum()), "p": p})
    x = summary[(summary.method == "qtc") & (summary.score == "lac")]
    rho3, p3 = E4.spearman_perm(x.delta_cal.values, (x.cov_mean - (1 - ALPHA)).values, args.n_perm, args.seed) \
        if final else (float(stats.spearmanr(x.delta_cal, x.cov_mean - (1 - ALPHA)).statistic), np.nan)
    rows.append({"hypothesis": "E7-H3", "method": "qtc", "score": "lac", "value": "coverage - 0.9 vs delta_cal",
                 "n": len(x), "mean_rho": rho3, "predicted": "> 0", "in_direction": np.nan, "p": p3})
    hyp = pd.DataFrame(rows)
    if final:
        hyp["p_holm"] = cp.holm(hyp.p.values)
        hyp["supported"] = (hyp.p_holm < 0.05) & (np.sign(hyp.mean_rho) == np.where(hyp.predicted == "< 0", -1, 1))
        # sensitivity: the drop in accuracy as the dose; without snow and elastic transform
        for label, sub, dose in (("dose = drop in accuracy", summary, "acc_drop"),
                                 ("without snow and elastic transform",
                                  summary[~summary.distortion.isin(["snow", "elastic_transform"])], "severity")):
            for h, meth, sc, val, sign in E7_TESTS:
                rho = rho_series(sub, meth, sc, val, dose)
                sec.append({"analysis": label, "hypothesis": h, "method": meth, "score": sc, "n": len(rho),
                            "mean_rho": float(rho.mean()), "p": C1.sign_flip(sign * rho.values, args.n_perm, args.seed)})
    return hyp, pd.DataFrame(sec), n_series


def damage(settings: pd.DataFrame, final: bool) -> pd.DataFrame:
    st = settings.copy()
    if final:
        st["p_holm_group"] = cp.holm(st.p_two.values)
        st["damaged"] = (st.p_holm_group < 0.05) & (st.cov_full < st.theory_mean_full)
    else:
        st["p_holm_group"] = np.nan
        st["damaged"] = np.nan
    return st


# ------------------------------------------------------------------------------------------- report
SHORT = {"split": "split", "qtc": "QTC", "ecp1": "ECP-1", "ecp2": "ECP-2", "pc_st": "PC-ST", "wcp": "WCP",
         "sfcp": "SFCP", "lscp": "LS-CP", "oracle": "oracle"}
SHOW = [("split", "lac"), ("split", "aps"), ("qtc", "lac"), ("ecp1", "lac"), ("ecp2", "lac"), ("pc_st", "margin"),
        ("wcp", "lac"), ("sfcp", "lac"), ("lscp", "lac"), ("oracle", "lac")]


def report(summary, settings, hyp, sec, checks, failures, header, final, tag) -> str:
    T = tag.upper().replace("C4A", "C4a")
    L = [f"===== {T} RESULTS =====", f"{T} (pre-registration 2, osf.io/584gf): E7, group C | " + header]
    if not final:
        L.append("E7's registered tests run over all 60 series (15 distortions x 4 models), so in run C5, after weather and "
                 "digital. This part reports the statistics of its own series only, labelled provisional, without "
                 "p-values; damage is judged in C5 with the Holm family of all 300 settings.")
    if failures:
        L += ["", f"FAILED SETTINGS ({len(failures)}), reported as failures:"] + [f"  {f.splitlines()[0]}" for f in failures]
    tot = checks.drop(columns=["label"]).sum()
    L += ["", "BUILT-IN LIMITS (N1 identities; every trial; must all be 0)"]
    for k in ("pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1"):
        L.append(f"  {k:28s} {int(tot.get(k, 0))} of {int(tot.get('trials', 0))} trials")
    L.append(f"  PC-hard thresholds that were infinite: {int(tot.get('pc_hard_infinite_threshold', 0))}")
    L.append(f"  LS-CP EM runs stopped at 1,000 iterations without reaching 1e-8: {int(tot.get('lscp_em_not_converged', 0))}")
    if final:
        L.append(f"\nDAMAGE (E3's exact test, Holm over the {len(settings)} settings): "
                 f"{int(settings.damaged.sum())} damaged")
    else:
        L.append(f"\nDAMAGE (raw p < 0.05 and under-covered, before the Holm family of C5): "
                 f"{int(((settings.p_two < 0.05) & (settings.cov_full < settings.theory_mean_full)).sum())} of {len(settings)}")
    L += ["", "MEAN COVERAGE BY SEVERITY (mean over the models; alpha 0.1)",
          f"{'distortion':18s} {'sev':>3s} " + " ".join(f"{SHORT[m] + ('/APS' if s == 'aps' else ''):>9s}"
                                                 for m, s in SHOW) + f" {'acc':>6s}"]
    for (c, sev), g in summary.groupby(["distortion", "severity"]):
        cells = []
        for m, s in SHOW:
            v = g[(g.method == m) & (g.score == s)].cov_mean.mean()
            cells.append(f"{v:9.3f}")
        acc = settings[(settings.distortion == c) & (settings.severity == sev)].acc_target.mean()
        L.append(f"{c:18s} {sev:3d} " + " ".join(cells) + f" {acc:6.3f}")
    L += ["", "E7 " + ("CONFIRMATORY TESTS (sign-flip over the 60 series; Holm over 8)" if final else
                       "STATISTICS, PROVISIONAL (this part's series only; the tests run in C5)")]
    for r in hyp.itertuples():
        tail = (f" | p {r.p:.2g} | Holm {r.p_holm:.2g} | {'SUPPORTED' if r.supported else 'NOT supported'}"
                if final else "")
        inside = "" if not np.isfinite(r.in_direction) else f", {int(r.in_direction)} of {r.n} series in direction"
        L.append(f"{r.hypothesis:6s} {LABEL[r.method]:8s} ({r.score:6s}) {r.value:28s} mean rho {r.mean_rho:+.3f} "
                 f"(predicted {r.predicted}{inside}){tail}")
    if final and len(sec):
        L += ["", "E7 SENSITIVITY (not confirmatory)"]
        for r in sec.itertuples():
            L.append(f"{r.analysis[:36]:36s} {r.hypothesis:6s} {LABEL[r.method]:8s} ({r.score:6s}) mean rho "
                     f"{r.mean_rho:+.3f} | p {r.p:.2g}")
    L.append(f"===== END {T} RESULTS =====")
    return "\n".join(L)


def plots(summary, out: Path, tag: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cats = sorted(summary.category.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for meth, sc, col in (("split", "lac", "#9aa5b1"), ("qtc", "lac", "#1f6fb2"), ("ecp1", "lac", "#2a9d8f"),
                          ("ecp2", "lac", "#8ab17d"), ("pc_st", "margin", "#e76f51"), ("wcp", "lac", "#7b3fa0"),
                          ("oracle", "lac", "black")):
        x = summary[(summary.method == meth) & (summary.score == sc)].groupby("severity")
        axes[0].plot(x.cov_mean.mean(), marker="o", ms=3, color=col, label=LABEL[meth])
        axes[1].plot(x.R.median(), marker="o", ms=3, color=col, label=LABEL[meth])
    for sc, col in (("lac", "#1f6fb2"), ("aps", "#e76f51")):
        x = summary[(summary.method == "split") & (summary.score == sc)].groupby("severity")
        axes[2].plot(x.size_mean.median(), marker="o", ms=3, color=col, label=f"split CP, {sc.upper()}")
    axes[0].axhline(0.9, color="black", lw=0.6)
    axes[0].set_title("mean coverage", fontsize=10)
    axes[1].set_title("median size ratio to the oracle (R)", fontsize=10)
    axes[2].set_title("split CP: median mean set size (E7-H1)", fontsize=10)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("severity")
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    fig.suptitle(f"E7 on ImageNet-C ({', '.join(cats)}), alpha 0.1", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_e7_severity.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def write(out, tag, summary, settings, hyp, sec, checks, failures, text):
    summary.to_csv(out / f"{tag}_summary.csv", index=False)
    settings.to_csv(out / f"{tag}_settings.csv", index=False)
    hyp.to_csv(out / f"{tag}_e7.csv", index=False)
    sec.to_csv(out / f"{tag}_e7_sensitivity.csv", index=False)
    checks.to_csv(out / f"{tag}_checks.csv", index=False)
    (out / f"{tag}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    plots(summary, out, tag)
    (out / f"{tag}_results_summary.txt").write_text(text + "\n")
    print(text)


def combine(dirs, out: Path, args) -> int:
    """E7's registered tests over all 60 series, from the parts' saved summaries (full precision)."""
    rt = {"float_precision": "round_trip"}
    summ, sett, chk, fails, cfgs = [], [], [], [], []
    for d in map(Path, dirs):
        cfg = json.loads(next(d.glob("*_config.json")).read_text())
        t = cfg["tag"]
        cfgs.append(cfg)
        summ.append(pd.read_csv(d / f"{t}_summary.csv", **rt))
        sett.append(pd.read_csv(d / f"{t}_settings.csv", **rt))
        chk.append(pd.read_csv(d / f"{t}_checks.csv", **rt))
        f = (d / f"{t}_failures.txt").read_text().strip()
        fails += [] if f == "none" else f.split("\n\n")
    for k in ("n_trials", "seed"):
        assert all(c[k] == cfgs[0][k] for c in cfgs), f"parts differ in {k}"
    cats = [f for c in cfgs for f in c["categories"]]
    assert sorted(cats) == sorted(D.IMAGENET_C), f"the parts must cover the four categories once: {cats}"
    settings = damage(pd.concat(sett, ignore_index=True).drop(columns=["p_holm_group", "damaged"], errors="ignore")
                      .sort_values(KEY).reset_index(drop=True), final=True)
    summary = pd.concat(summ, ignore_index=True).sort_values(KEY + ["method", "score"]).reset_index(drop=True)
    checks = pd.concat(chk, ignore_index=True).sort_values("label").reset_index(drop=True)
    hyp, sec, n = e7_analyze(summary, settings, args, final=True)
    assert n == 60 and len(settings) == 300, (n, len(settings))
    out.mkdir(parents=True, exist_ok=True)
    header = (f"{cfgs[0]['n_trials']} trials | alpha 0.1 | combined from "
              + ", ".join(f"{c['tag']} ({'+'.join(c['categories'])}, {c['runtime_seconds'] / 60:.0f} min)" for c in cfgs))
    text = report(summary, settings, hyp, sec, checks, fails, header, True, "e7")
    write(out, "e7", summary, settings, hyp, sec, checks, fails, text)
    (out / "e7_config.json").write_text(json.dumps({"tag": "e7", "combined_from": [str(d) for d in dirs],
                                                    "parts": cfgs, "n_perm": args.n_perm}, indent=2, default=str))
    return 0 if not fails else 2


def main(argv=None, registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", choices=sorted(D.IMAGENET_C), default=["noise", "blur"])
    ap.add_argument("--combine", nargs="+", metavar="DIR")
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default="c4a")
    ap.add_argument("--n-trials", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    if args.combine:
        return combine(args.combine, Path(args.out_dir or "results/e7"), args)
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    specs = D.group_c_specs(tuple(args.categories))
    paths = D.locate(sorted({f for s in specs for f in s["files"]}), args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{args.tag}: all {len(paths)} input files found and match the registered manifests")
        return 0
    out = Path(args.out_dir or f"results/{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"spec": s, "paths": paths, "label": f"C/{s['target']}/{s['model']}"} for s in specs]
    print(f"{args.tag}: {len(jobs)} settings ({', '.join(args.categories)}), {args.n_trials} trials each, "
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
        KEY + ["trial", "method", "score"], kind="stable").reset_index(drop=True)
    settings = damage(pd.DataFrame([r["meta"] for r in results]).sort_values(KEY).reset_index(drop=True), final=False)
    checks = pd.DataFrame([r["checks"] for r in results]).sort_values("label").reset_index(drop=True)
    summary = summarize(trials, settings)
    hyp, sec, _ = e7_analyze(summary, settings, args, final=False)
    for cat, x in trials.groupby("category"):
        x.to_csv(out / f"{args.tag}_trials_{cat}.csv.gz", index=False, float_format="%.10g", compression="gzip")
    runtime = time.time() - t0
    header = (f"{len(settings)} settings | {args.n_trials} trials | alpha 0.1 | runtime {runtime / 60:.0f} min | "
              f"{args.workers} workers | numpy {np.__version__}")
    text = report(summary, settings, hyp, sec, checks, failures, header, False, args.tag)
    write(out, args.tag, summary, settings, hyp, sec, checks, failures, text)
    cfg = {k: v for k, v in vars(args).items() if k != "combine"}
    cfg.update(runtime_seconds=runtime, numpy=np.__version__, input_files={n: str(p) for n, p in sorted(paths.items())})
    (out / f"{args.tag}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
