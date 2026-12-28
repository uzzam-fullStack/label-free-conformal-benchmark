"""c5d_analyses.py - run C5d of pre-registration 2 (osf.io/584gf): E10, E11, N1 and N5, N2's description of the
LLMs and tabular models, and the closing sensitivity analyses (one correction over all tests, leave one group out,
training seeds, dataset level) and secondary analyses (other levels and scores, groups with 100 trials).

Sources:
  - the prediction files of every group, for E11's warning signals and N1's per-trial ECP quantities, on each run's
    own trial splits (c5d_signals.py); group B's come from run C5c;
  - the saved results of the earlier runs (summaries, settings, tests, checks), each checked against the SHA-256 of
    the copy verified when its run ran (SAVED).
Built-in check: the pass recomputes ECP's f(u) in every trial; its mean must equal the saved summaries' mean, which
confirms that the pass used the same data and splits as the runs that measured the methods.

    python c5d_analyses.py --check-inputs --input-root /kaggle/input --saved-root /kaggle/input
    python c5d_analyses.py --input-root /kaggle/input --saved-root /kaggle/input --out-dir results/c5d
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import c1_analyses as C1
import c2_analyses as C2
import c5d_signals as SG
import c_data as D
import cpshift as cp

TAG = "c5d"
PRIMARY = 0.1
TOL = 0.02
KEY = ["group", "dataset", "target", "model"]
LABEL_FREE = ("qtc", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp", "sfcp")    # E4b-H3's list; Conf-OT not reproduced
PSCORE = {"pc_hard": "margin", "pc_st": "margin"}
E11_GROUPS = ("A", "A+", "B", "C", "D", "E", "F")
N1P2_GROUPS = E11_GROUPS + ("G",)
GROUPS_100 = ("A", "A+", "D", "E", "F")                                   # groups with 100 trials (secondary)
SIGNALS = ("S1", "S2", "S3", "S4", "S5", "S6")
FEATURES = ("n_classes", "modality", "f1", "S1", "S2", "S3", "S4", "S5", "S6")
MIN_LEAF = 10
LABEL = {**C1.LABEL}

# the earlier runs' saved results: SHA-256 of the copies verified when each run ran (GitHub batches 6-9)
SAVED = {
    "c1_summary.csv": "b87011f65e1fc2899176bf23706ab1eb4be38b616152cf2192d99fb22b9371d6",
    "c1_settings.csv": "eafef33d6368b7fdc0950526e6515d400192e6b7ed8294cd388992447be08e88",
    "c1_hypotheses.csv": "87dae1358e2c57e52cd5fea73e58965a9b3a93b869e268d797c9dbac4508c78f",
    "c1_checks.csv": "ad6e4dbd1592481d1828fbd2669ff1ddb2528f4082491aefea259657aabdaa51",
    "c2_summary.csv": "5cd20bbd1774f94122c7671440cab06ff4e377288e20cbc2efe01eae14ff1efc",
    "c2_settings.csv": "4e73d1d34337f8e959aa5c508158b9a53e3528a90ecde3cf66b817389caec903",
    "c2_hypotheses.csv": "6dd6ea3c1e7568d62d6292b5502e71d39598ef3b2c1f628e3ed8216d9a1dda2d",
    "c2_checks.csv": "78196eb8a2aae7488d070be4eba084dfc45c0772e1a121ee3ebba6ab3a8ead00",
    "c3_e8_checks.csv": "62edd24b19abb6aad523bc75184b10912855b26b8b92b09ea649bc4b3c1f00d9",
    "c3_e12_checks.csv": "842a625ee902aaaf3e0e1fb37617a4eeec5a954394da561d765825253aee9d0d",
    "e7_summary.csv": "b8ec109cbea63148a7f996dc5ecddaf19ccc74747afde25b57463f61fc62540a",
    "e7_settings.csv": "a349df2498c231485628f76472e9e0d77fd49861a1ebf20665a90ff9783b8c63",
    "e7_e7.csv": "f017f3cb2b79090ff6e821e9b7ef01c9feddfb380bb23129d071a241b8cd2766",
    "e7_checks.csv": "177fa38f8d7cf4c4f2157525d186d332e29d1266431877d0369c23f23c465abd",
    "c5c_summary.csv": "80de6e8c652f4f9bd774a63f8629120db6bedf9d11d3e84ebefc8b00948140d0",
    "c5c_settings.csv": "ba71c0dc3d54e3cbbc9d73ff5d7f69c41bc2b3749459c2c89504080415ddb1f1",
    "c5c_signals.csv": "6246ae93c203bb24723aeb00e18a40291f1c4f1f30a139ccdfcdb7000d697da6",
    "c5c_trials.csv.gz": "51091a4d7fc099393dbb8bb57ca1a6a88aaab8a056725930773d006b63e694cc",
    "c5c_n3_tests.csv": "82ef79add14bee72c38c3527f7857861cf55243bfe63682e7785cf9dc8c80911",
    "c5c_checks.csv": "8b6e39777b2ca2b9fe30663b9ea8eb1451567475019eb292cf5f1149bbd79f03",
}
SAVED_FILES = ("c1_summary.csv", "c1_settings.csv", "c1_hypotheses.csv", "c1_checks.csv",
               "c2_summary.csv", "c2_settings.csv", "c2_hypotheses.csv", "c2_checks.csv",
               "c3_e8_checks.csv", "c3_e12_checks.csv",
               "e7_summary.csv", "e7_settings.csv", "e7_e7.csv", "e7_checks.csv",
               "c5c_summary.csv", "c5c_settings.csv", "c5c_signals.csv", "c5c_trials.csv.gz", "c5c_n3_tests.csv",
               "c5c_checks.csv")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# if the input dataset holds c5c_trials.csv.gz decompressed, its content must match the verified copy's
SAVED_ALT = {"c5c_trials.csv.gz": ("c5c_trials.csv", "01e9550b15f12c58926a1364b63c9cea80c3ec56cbc27fb168d0bd3a78316679")}


def locate_saved(roots, registered: dict, alt: dict | None = None, extract_dir="c5d_saved_extracted") -> dict:
    """Each registered file: the first copy under the roots whose SHA-256 matches; then, for any still missing, a
    member of a zip archive under the roots (extracted to extract_dir and checked the same way)."""
    alt = SAVED_ALT if alt is None else alt
    out = {}
    for name in SAVED_FILES:
        cands = [(name, registered[name])] + ([alt[name]] if name in alt else [])
        for root in roots:
            for fname, h in cands:
                for p in sorted(Path(root).rglob(fname)):
                    if p.is_file() and sha256(p) == h:
                        out[name] = p
                        break
                if name in out:
                    break
            if name in out:
                break
    missing = [n for n in SAVED_FILES if n not in out]
    if missing:
        import zipfile
        for root in roots:
            for z in sorted(Path(root).rglob("*.zip")):
                if z.stat().st_size > 200_000_000:
                    continue
                with zipfile.ZipFile(z) as zf:
                    for info in zf.infolist():
                        base = Path(info.filename).name
                        for name in [n for n in missing if n not in out]:
                            cands = [(name, registered[name])] + ([alt[name]] if name in alt else [])
                            for fname, h in cands:
                                if base == fname:
                                    data = zf.read(info)
                                    if hashlib.sha256(data).hexdigest() == h:
                                        dst = Path(extract_dir) / fname
                                        dst.parent.mkdir(parents=True, exist_ok=True)
                                        dst.write_bytes(data)
                                        out[name] = dst
    bad = [n for n in SAVED_FILES if n not in out]
    if bad:
        raise FileNotFoundError("saved results not found with their registered SHA-256: " + ", ".join(bad))
    return out


def read_saved(paths: dict) -> dict:
    rt = {"float_precision": "round_trip"}
    return {n.split(".")[0]: pd.read_csv(p, **rt) for n, p in paths.items()}


# ------------------------------------------------------------------------------------------------ tables
def modality(dataset: str) -> str:
    if dataset in D.TABULAR:
        return "tabular"
    if dataset.startswith(("amazon", "civilcomments", "mmlu")):
        return "text"
    return "image"


def long_summary(sv: dict) -> pd.DataFrame:
    """One row per setting, method, score and alpha, for groups A, A+, A-seeds, B, C, D, E, F and G."""
    cols = ["group", "dataset", "target", "model", "method", "score", "alpha", "cov_mean", "size_mean", "R",
            "restored", "efficient", "extra_mean", "fuc_mean", "n_eligible", "fuc_groups_mean"]
    c2 = sv["c2_summary"].rename(columns={"size_ratio_oracle": "R"})
    e7 = sv["e7_summary"].assign(alpha=PRIMARY, n_eligible=np.nan, fuc_groups_mean=np.nan)
    c5 = sv["c5c_summary"].assign(alpha=PRIMARY, fuc_mean=np.nan, n_eligible=np.nan, fuc_groups_mean=np.nan)
    c1 = sv["c1_summary"]
    c1 = c1[(c1.exp == "E5") & (c1.variant == "noshift")].copy()
    c1 = c1.assign(group="G", target="noshift", R=c1.size_ratio_oracle, fuc_mean=np.nan, n_eligible=np.nan,
                   fuc_groups_mean=np.nan)
    c1["restored"] = c1.cov_mean >= 1 - c1.alpha - TOL
    c1["efficient"] = c1.restored & (c1.R <= 1.5)
    out = pd.concat([x[cols] for x in (c2, e7, c5, c1)], ignore_index=True)
    out["alpha"] = out.alpha.round(4)
    out[["restored", "efficient"]] = out[["restored", "efficient"]].astype(bool)
    return out


def unit_table(sv: dict) -> pd.DataFrame:
    """The settings of groups A, A+, A-seeds, B, C, D, E, F and G with their number of classes, modality, damage
    flag and bootstrap cluster (dataset x model; group F's four category settings share the MMLU questions)."""
    c2 = sv["c2_settings"][KEY + ["n_classes", "damaged", "acc_source"]]
    e7 = sv["e7_settings"][KEY + ["n_classes", "damaged", "acc_source"]]
    c5 = sv["c5c_settings"][KEY + ["n_classes", "damaged", "acc_source"]]
    c1 = sv["c1_settings"]
    c1 = c1[(c1.exp == "E5") & (c1.variant == "noshift")]
    g = pd.DataFrame({"group": "G", "dataset": c1.dataset, "target": "noshift", "model": c1.model,
                      "n_classes": c1.n_classes, "damaged": False, "acc_source": c1.acc_source})
    u = pd.concat([c2, e7, c5, g], ignore_index=True)
    u["damaged"] = u.damaged.astype(bool)
    u["modality"] = [modality(d) for d in u.dataset]
    u["cluster"] = [f"{'mmlu' if gr == 'F' else ds}|{m}" for gr, ds, m in zip(u.group, u.dataset, u.model)]
    return u.sort_values(KEY).reset_index(drop=True)


def pick(ls: pd.DataFrame, method: str, score: str | None = None, alpha: float = PRIMARY) -> pd.DataFrame:
    score = score or PSCORE.get(method, "lac")
    x = ls[(ls.method == method) & (ls.score == score) & np.isclose(ls.alpha, alpha)]
    return x.set_index(KEY)


# ------------------------------------------------------------------------------------------------ E11
def comparison(f, o) -> np.ndarray:
    return (f[:, None] > o[None, :]) + 0.5 * (f[:, None] == o[None, :])


def auroc(sig, fail) -> float:
    sig, fail = np.asarray(sig, float), np.asarray(fail, bool)
    if fail.all() or not fail.any():
        return np.nan
    return float(comparison(sig[fail], sig[~fail]).mean())


def cluster_weights(clusters, n_boot: int, seed: int) -> np.ndarray:
    """Unit weights of n_boot cluster-bootstrap resamples (each cluster drawn with replacement)."""
    uniq, idx = np.unique(np.asarray(clusters), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.zeros((n_boot, len(uniq)))
    np.add.at(counts, (np.repeat(np.arange(n_boot), len(uniq)), draws.ravel()), 1.0)
    return counts[:, idx]


def boot_auroc(sig, fail, W) -> np.ndarray:
    """AUROC in every resample (NaN where a resample has no failure or no non-failure)."""
    sig, fail = np.asarray(sig, float), np.asarray(fail, bool)
    C = comparison(sig[fail], sig[~fail])
    wf, wo = W[:, fail], W[:, ~fail]
    num = ((wf @ C) * wo).sum(axis=1)
    den = wf.sum(axis=1) * wo.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def e11_table(units: pd.DataFrame, fails: dict, signals: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """AUROC with cluster-bootstrap 95% intervals for each signal and failure type. signals: name -> column."""
    rows = []
    for fname, fcol in fails.items():
        for sname, scol in signals.items():
            x = units[units[scol].notna() & units[fcol].notna()]
            fail = x[fcol].astype(bool).values
            W = cluster_weights(x.cluster.values, n_boot, seed)
            b = boot_auroc(x[scol].values, fail, W)
            ok = np.isfinite(b)
            rows.append({"failure": fname, "signal": sname, "n": len(x), "n_fail": int(fail.sum()),
                         "n_ok": int((~fail).sum()), "auroc": auroc(x[scol].values, fail),
                         "lo": float(np.percentile(b[ok], 2.5)) if ok.any() else np.nan,
                         "hi": float(np.percentile(b[ok], 97.5)) if ok.any() else np.nan,
                         "boot_skipped": int((~ok).sum()), "precision_warning": int((~fail).sum()) < 10})
    return pd.DataFrame(rows)


def e11_h3(units: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """AUROC(S6) - AUROC(S1) for LAC failure; one-sided cluster-bootstrap p = (1 + #{delta_b <= 0}) / (1 + valid)."""
    x = units[units.S6.notna() & units.S1.notna() & units.fail_lac.notna()]
    fail = x.fail_lac.astype(bool).values
    W = cluster_weights(x.cluster.values, n_boot, seed)
    b6, b1 = boot_auroc(x.S6.values, fail, W), boot_auroc(x.S1.values, fail, W)
    d = b6 - b1
    ok = np.isfinite(d)
    delta = auroc(x.S6.values, fail) - auroc(x.S1.values, fail)
    p = (1 + int((d[ok] <= 0).sum())) / (1 + int(ok.sum()))
    return {"n": len(x), "n_fail": int(fail.sum()), "n_ok": int((~fail).sum()), "auroc_S6": auroc(x.S6.values, fail),
            "auroc_S1": auroc(x.S1.values, fail), "delta": delta, "p": p, "lo": float(np.percentile(d[ok], 2.5)),
            "hi": float(np.percentile(d[ok], 97.5)), "boot_valid": int(ok.sum())}


def e11(units: pd.DataFrame, args) -> dict:
    sig = {s: s for s in SIGNALS}
    base = units[units.group.isin(E11_GROUPS)]
    seed = cp.stable_seed(args.seed, "e11-boot")
    tab = e11_table(base, {"LAC": "fail_lac", "APS": "fail_aps"}, sig, args.n_boot, seed)
    h3 = e11_h3(base, args.n_boot, seed)
    get = lambda f, s: float(tab[(tab.failure == f) & (tab.signal == s)].auroc.iloc[0])
    hyp = [{"hypothesis": "E11-H1", "prediction": "AUROC(S4, LAC failure) <= 0.60 and AUROC(S5, APS failure) >= 0.75",
            "result": f"S4 {get('LAC', 'S4'):.3f}; S5 {get('APS', 'S5'):.3f}",
            "supported": get("LAC", "S4") <= 0.60 and get("APS", "S5") >= 0.75},
           {"hypothesis": "E11-H2", "prediction": "AUROC(S1, LAC failure) >= 0.80", "result": f"S1 {get('LAC', 'S1'):.3f}",
            "supported": get("LAC", "S1") >= 0.80},
           {"hypothesis": "E11-H3", "prediction": "AUROC(S6) > AUROC(S1), LAC failure (cluster bootstrap, 1 test)",
            "result": f"S6 {h3['auroc_S6']:.3f} vs S1 {h3['auroc_S1']:.3f}; delta {h3['delta']:+.3f} "
                      f"[{h3['lo']:+.3f}, {h3['hi']:+.3f}]; p {h3['p']:.3g}",
            "supported": bool(h3["p"] < 0.05 and h3["delta"] > 0)}]
    logo = []
    for g in E11_GROUPS:                                                  # leave one group out (section 8)
        x = base[base.group != g]
        t = e11_table(x, {"LAC": "fail_lac", "APS": "fail_aps"}, {s: s for s in ("S1", "S4", "S5", "S6")},
                      args.n_boot, seed)
        h = e11_h3(x, args.n_boot, seed)
        logo.append({"left_out": g, "n": len(x), "S4_LAC": float(t[(t.failure == "LAC") & (t.signal == "S4")].auroc.iloc[0]),
                     "S5_APS": float(t[(t.failure == "APS") & (t.signal == "S5")].auroc.iloc[0]),
                     "S1_LAC": float(t[(t.failure == "LAC") & (t.signal == "S1")].auroc.iloc[0]),
                     "S6_LAC": h["auroc_S6"], "h3_delta": h["delta"], "h3_p": h["p"]})
    seeds = units[(units.group.isin(E11_GROUPS) & ~(units.group.isin(["A", "A+"]) & units.dataset.isin(D.TABULAR)))
                  | (units.group == "A-seeds")]
    tab_seeds = e11_table(seeds, {"LAC": "fail_lac", "APS": "fail_aps"}, sig, args.n_boot, seed)
    return {"table": tab, "h3": h3, "hyp": pd.DataFrame(hyp), "logo": pd.DataFrame(logo), "seeds": tab_seeds}


def e11_secondary(units_alpha: dict, args) -> pd.DataFrame:
    """Groups with 100 trials, at alpha 0.05, 0.1 and 0.2, failure with LAC, APS and RAPS; each score's own size signal."""
    rows = []
    seed = cp.stable_seed(args.seed, "e11-boot")
    for a, u in units_alpha.items():
        x = u[u.group.isin(GROUPS_100)]
        for sc, size_sig in (("lac", "S4"), ("aps", "S5"), ("raps", "S5r")):
            if np.isclose(a, PRIMARY) and sc != "raps":
                continue
            t = e11_table(x, {sc.upper(): f"fail_{sc}"}, {s: s for s in ("S1", "S2", "S3", "S6")} | {size_sig: size_sig},
                          args.n_boot, seed)
            rows.append(t.assign(alpha=a))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ------------------------------------------------------------------------------------------------ E10
def e10(ls: pd.DataFrame, units: pd.DataFrame, args, alpha=PRIMARY, score="lac", groups=("A", "A+", "D", "E"),
        tag="primary") -> dict:
    """FUC on the damaged settings of groups A, A+, D, E with >= 5 eligible classes (CivilComments: its 16 groups)."""
    dmg = units[units.group.isin(groups) & units.damaged].set_index(KEY).index
    sp = pick(ls, "split", score, alpha)
    sp = sp.loc[sp.index.intersection(dmg)]
    civil = sp.index.get_level_values("dataset") == "civilcomments"
    fuc_col = lambda x: np.where(x.index.get_level_values("dataset") == "civilcomments", x.fuc_groups_mean, x.fuc_mean)
    elig = np.where(civil, 16.0, sp.n_eligible)                          # CivilComments: the 16 WILDS groups
    q = sp.index[elig >= 5]
    rows = []
    methods = [m for m in LABEL_FREE if score == "lac" or m in ("qtc", "wcp", "sfcp")]
    for m in methods:
        sc = PSCORE.get(m, "lac") if score == "lac" else score
        x = pick(ls, m, sc, alpha)
        x = x.loc[x.index.intersection(q)]
        f = pd.Series(fuc_col(x), index=x.index)
        rest = x.restored.astype(bool)
        k = int((f[rest] >= 0.10).sum())
        n = int(rest.sum())
        rows.append({"method": m, "score": sc, "qualifying": len(x), "restored": n, "fuc_ge_010": k,
                     "share": k / n if n else np.nan, "meets_75": (k / n >= 0.75) if n else None})
    h1 = pd.DataFrame(rows)
    judged = h1[h1.restored > 0]
    sp_q = pick(ls, "split", score, alpha).loc[q]
    mo_q = pick(ls, "mondrian", score, alpha).loc[q]
    d = pd.Series(fuc_col(sp_q), index=q) - pd.Series(fuc_col(mo_q), index=q)     # predicted > 0 (Mondrian lower)
    n = len(d)
    p = C1.sign_flip(d.values, args.n_perm, args.seed) if n >= 6 else np.nan
    per = d.groupby(level=["dataset", "target"]).mean()
    k = int((per > 0).sum())
    return {"tag": tag, "alpha": alpha, "score": score, "n_qualifying": len(q), "settings": list(q), "h1": h1,
            "h1_supported": bool(len(judged) and judged.meets_75.all()), "h2_n": n,
            "h2_mean_fuc_split": float(pd.Series(fuc_col(sp_q)).mean()) if n else np.nan,
            "h2_mean_fuc_mondrian": float(pd.Series(fuc_col(mo_q)).mean()) if n else np.nan,
            "h2_mean_delta": float(d.mean()) if n else np.nan, "h2_p": p, "h2_in_direction": int((d > 0).sum()),
            "dataset_level": {"n": len(per), "positive": k, "p": float(stats.binom.sf(k - 1, len(per), 0.5)) if len(per) else np.nan}}


# ------------------------------------------------------------------------------------------------ N1
def n1_identities(sv: dict) -> pd.DataFrame:
    cols = ["pc_hard_above_accuracy", "sfcp_outside_oracle", "ecp_below_split", "ecp_not_split_at_u_le_1",
            "pc_hard_infinite_threshold", "lscp_em_not_converged"]
    rows = []
    for run, name, ncol in (("C1 (E5, E6, E9)", "c1_checks", "trial_alpha_pairs"),
                            ("C2 (E4b)", "c2_checks", "trial_alpha_pairs"),
                            ("C3 (E8)", "c3_e8_checks", "trial_alpha_pairs"),
                            ("C4a-C5b (E7)", "e7_checks", "trials"), ("C5c (group B)", "c5c_checks", "trials")):
        x = sv[name]
        rows.append({"run": run, "settings": len(x), "trials": int(x[ncol].sum()), **{c: int(x[c].sum()) for c in cols}})
    e12 = sv["c3_e12_checks"]
    rows.append({"run": "C3 (E12, simulated)", "settings": np.nan, "trials": np.nan,
                 "checks_passed": f"{int(e12.passed.sum())} of {len(e12)}"})
    return pd.DataFrame(rows)


def n1_p1(per_trial: pd.DataFrame, ls: pd.DataFrame, units: pd.DataFrame, alpha=PRIMARY, groups=E11_GROUPS) -> dict:
    """Whether ECP is restored agrees with whether f(u) tau_O >= tau_S in at least half of the trials."""
    dmg = units[units.group.isin(groups) & units.damaged].set_index(KEY).index
    t = per_trial[np.isclose(per_trial.alpha, alpha)]
    out, rows = {}, []
    for v, fcol in (("ecp1", "f1"), ("ecp2", "f2")):
        c = (t[fcol] * t.tau_o >= t.tau_s)
        g = c.groupby([t[k] for k in KEY]).agg(["sum", "size"])
        contain = (g["sum"] >= g["size"] / 2).rename("contain")
        rest = pick(ls, v, "lac", alpha).restored.astype(bool)
        idx = dmg.intersection(contain.index).intersection(rest.index)
        agree = contain.loc[idx] == rest.loc[idx]
        out[v] = {"n": len(idx), "agree": int(agree.sum()), "share": float(agree.mean()) if len(idx) else np.nan,
                  "restored": int(rest.loc[idx].sum()), "contain": int(contain.loc[idx].sum())}
        rows.append(pd.DataFrame({"method": v, "contain_trials": g.loc[idx, "sum"], "trials": g.loc[idx, "size"],
                                  "contain": contain.loc[idx], "restored": rest.loc[idx], "agree": agree}))
    out["supported"] = all(out[v]["share"] >= 0.9 for v in ("ecp1", "ecp2") if out[v]["n"])
    out["per_setting"] = pd.concat(rows).reset_index()
    return out


def n1_p2(units: pd.DataFrame, ls: pd.DataFrame, alpha=PRIMARY, groups=N1P2_GROUPS) -> dict:
    """Where the domain classifier's mean AUC (S3) is at most 0.6: |C(WCP) - C(split CP)| <= 0.01 in >= 90%."""
    u = units[units.group.isin(groups)].set_index(KEY)
    w, s = pick(ls, "wcp", "lac", alpha).cov_mean, pick(ls, "split", "lac", alpha).cov_mean
    idx = u.index[u.S3 <= 0.6].intersection(w.index).intersection(s.index)
    d = (w.loc[idx] - s.loc[idx]).abs()
    k = int((d <= 0.01).sum())
    by = pd.DataFrame({"group": idx.get_level_values("group"), "ok": (d <= 0.01).values}).groupby("group").ok.agg(["sum", "size"])
    return {"n": len(idx), "within": k, "share": k / len(idx) if len(idx) else np.nan,
            "supported": (k / len(idx) >= 0.9) if len(idx) else None, "by_group": by,
            "per_setting": pd.DataFrame({"S3": u.loc[idx, "S3"], "abs_delta": d}).reset_index()}


# ------------------------------------------------------------------------------------------------ N5
def _matrix(X: pd.DataFrame):
    """Numeric feature matrix (the modality column left NaN) and the modality labels."""
    Xn = np.full((len(X), len(FEATURES)), np.nan)
    for fi, f in enumerate(FEATURES):
        if f != "modality":
            Xn[:, fi] = X[f].values.astype(float)
    return Xn, X["modality"].values.astype(str)


def _cuts(Xn, cats, Ei, idx, min_leaf):
    """Every candidate split of the units idx, in feature order and ascending thresholds:
    (feature index, threshold, positions in idx of the left child, left counts per method)."""
    n = len(idx)
    for fi, f in enumerate(FEATURES):
        if f == "modality":
            v = cats[idx]
            for c in sorted(set(v)):
                left = np.flatnonzero(v == c)
                if min_leaf <= len(left) <= n - min_leaf:
                    yield fi, f"== {c}", left, Ei[left].sum(axis=0)
            continue
        v = Xn[idx, fi]
        fin = np.isfinite(v)
        order = np.argsort(np.where(fin, v, np.inf), kind="stable")    # missing values sort last: they go right
        vs, cum = v[order], np.cumsum(Ei[order], axis=0)
        nf = int(fin.sum())
        for k in range(min_leaf - 1, min(nf - 1, n - min_leaf)):
            if vs[k] < vs[k + 1]:
                yield fi, (vs[k] + vs[k + 1]) / 2, order[: k + 1], cum[k]


def _depth1(Xn, cats, E, idx, min_leaf):
    """Best tree of depth <= 1 on the units idx: (value, n_leaves, tree). Vectorized over thresholds."""
    Ei = E[idx].astype(np.int64)
    n, tot = len(idx), Ei.sum(axis=0)
    best = (int(tot.max()), 1, {"leaf": int(np.argmax(tot))})
    for fi, f in enumerate(FEATURES):
        if f == "modality":
            v = cats[idx]
            for c in sorted(set(v)):
                left = v == c
                if min_leaf <= left.sum() <= n - min_leaf:
                    L = Ei[left].sum(axis=0)
                    R = tot - L
                    if L.max() + R.max() > best[0]:
                        best = (int(L.max() + R.max()), 2, {"feature": f, "fi": fi, "thr": f"== {c}",
                                                             "left": {"leaf": int(np.argmax(L))},
                                                             "right": {"leaf": int(np.argmax(R))}})
            continue
        v = Xn[idx, fi]
        fin = np.isfinite(v)
        nf = int(fin.sum())
        if nf < 2:
            continue
        order = np.argsort(np.where(fin, v, np.inf), kind="stable")
        vs, cum = v[order], np.cumsum(Ei[order], axis=0)
        k = np.arange(n - 1)
        valid = (k < nf - 1) & (k + 1 >= min_leaf) & (n - k - 1 >= min_leaf)
        valid[valid] &= vs[k[valid]] < vs[k[valid] + 1]
        if not valid.any():
            continue
        L = cum[:-1]
        R = tot[None, :] - L
        val = np.where(valid, L.max(axis=1) + R.max(axis=1), -1)
        j = int(np.argmax(val))                                          # first maximum: the lowest threshold
        if val[j] > best[0]:
            best = (int(val[j]), 2, {"feature": f, "fi": fi, "thr": float((vs[j] + vs[j + 1]) / 2),
                                     "left": {"leaf": int(np.argmax(L[j]))}, "right": {"leaf": int(np.argmax(R[j]))}})
    return best


def fit_tree(X: pd.DataFrame, E: np.ndarray, min_leaf: int = MIN_LEAF) -> dict:
    """The depth-<=2 tree with the most efficiently restored training settings (exhaustive search); each leaf picks
    the method with the most efficiently restored settings in it (ties: the order of LABEL_FREE). A split is kept
    only if it strictly raises the count; ties between trees go to fewer leaves, then feature order, then the lower
    threshold. A unit with a missing value goes right."""
    Xn, cats = _matrix(X)
    idx = np.arange(len(X))
    best = _depth1(Xn, cats, E, idx, min_leaf)
    mask = np.zeros(len(X), dtype=bool)
    for fi, thr, left, _ in _cuts(Xn, cats, E[idx].astype(np.int64), idx, min_leaf):
        mask[:] = False
        mask[left] = True
        lv = _depth1(Xn, cats, E, idx[mask], min_leaf)
        rv = _depth1(Xn, cats, E, idx[~mask], min_leaf)
        val, leaves = lv[0] + rv[0], lv[1] + rv[1]
        if val > best[0] or (val == best[0] and leaves < best[1]):
            best = (val, leaves, {"feature": FEATURES[fi], "fi": fi, "thr": thr, "left": lv[2], "right": rv[2]})
    tree = best[2]
    tree["train_value"], tree["train_n"] = int(best[0]), len(X)
    return tree


def predict(tree: dict, X: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        node = tree
        while "leaf" not in node:
            v = X[node["feature"]].iloc[i]
            if node["feature"] == "modality":
                go = v == node["thr"][3:]
            else:
                go = bool(np.isfinite(float(v)) and float(v) <= node["thr"])
            node = node["left"] if go else node["right"]
        out[i] = node["leaf"]
    return out


def describe(tree: dict, methods=LABEL_FREE) -> str:
    def rec(node, depth):
        pad = "  " * depth
        if "leaf" in node:
            return [f"{pad}-> {LABEL.get(methods[node['leaf']], methods[node['leaf']])}"]
        thr = node["thr"] if isinstance(node["thr"], str) else f"<= {node['thr']:.4g}"
        return ([f"{pad}if {node['feature']} {thr}:"] + rec(node["left"], depth + 1) + [f"{pad}else:"]
                + rec(node["right"], depth + 1))
    return "\n".join(rec(tree, 0))


def n5_data(units: pd.DataFrame, ls: pd.DataFrame, alpha=PRIMARY, score=None, groups=E11_GROUPS, methods=LABEL_FREE):
    u = units[units.group.isin(groups) & units.damaged].set_index(KEY)
    eff = []
    for m in methods:
        sc = score or PSCORE.get(m, "lac")
        eff.append(pick(ls, m, sc, alpha).efficient.reindex(u.index))
    E = pd.concat(eff, axis=1)
    keep = E.notna().all(axis=1)
    u, E = u[keep], E[keep].astype(bool).values
    f1 = pick(ls, "ecp1", "lac", alpha).extra_mean.reindex(u.index)
    X = u.assign(f1=f1.values)[list(FEATURES)].reset_index(drop=True)
    return u.reset_index(), X, E


def n5(units, ls, alpha=PRIMARY, score=None, groups=E11_GROUPS, methods=LABEL_FREE) -> dict:
    u, X, E = n5_data(units, ls, alpha, score, groups, methods)
    folds, rows = [g for g in groups if (u.group == g).any()], []
    tot_guide = tot_single = 0
    for g in folds:
        tr, te = (u.group != g).values, (u.group == g).values
        tree = fit_tree(X[tr].reset_index(drop=True), E[tr])
        single = int(np.argmax(E[tr].sum(axis=0)))
        pg = predict(tree, X[te].reset_index(drop=True))
        guide = int(E[te][np.arange(te.sum()), pg].sum())
        one = int(E[te][:, single].sum())
        tot_guide += guide
        tot_single += one
        rows.append({"held_out": g, "n": int(te.sum()), "guide": guide, "single_best": one,
                     "single_method": methods[single], "tree": describe(tree, methods).replace("\n", " | ")})
    full = fit_tree(X, E)
    return {"alpha": alpha, "score": score or "primary", "n": len(u), "folds": pd.DataFrame(rows),
            "guide_total": tot_guide, "single_total": tot_single, "supported": tot_guide >= tot_single,
            "full_tree": describe(full, methods), "full_value": full["train_value"],
            "single_full": methods[int(np.argmax(E.sum(axis=0)))], "single_full_value": int(E.sum(axis=0).max()),
            "methods": methods}


# ------------------------------------------------------------------------------------------------ N2, sensitivity
def n2_description(ls: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Split CP's target coverage (LAC, alpha 0.1) against source accuracy: the LLMs (group F) and the 12 tabular
    models per dataset (groups A, A+ and the training seeds)."""
    sp = pick(ls, "split").cov_mean
    u = units[units.group.isin(["F", "A", "A+", "A-seeds"])].set_index(KEY)
    u = u[(u.index.get_level_values("group") == "F") | u.index.get_level_values("dataset").isin(D.TABULAR)]
    return u.assign(coverage=sp.reindex(u.index))[["acc_source", "coverage"]].reset_index()


def one_correction(sv: dict, e10_p: float, e10_supported: bool, e11_p: float, e11_supported: bool) -> pd.DataFrame:
    """The registered tests that ran (23 of 24: Conf-OT's E4b-H1 did not run) corrected together with Holm's method.
    A test holds under one correction if it held in its own family and its all-test Holm p is below 0.05 (Holm's
    adjusted p only grows when tests are added, so no test can newly hold)."""
    rows = []
    h = sv["c2_hypotheses"]
    for r in h[h.kind == "test"].itertuples():
        rows.append({"family": "E4b", "test": f"{r.hypothesis} {LABEL.get(r.method, r.method)}", "p": float(r.p),
                     "family_verdict": bool(r.supported)})
    for r in sv["e7_e7"].itertuples():
        rows.append({"family": "E7", "test": f"{r.hypothesis} {LABEL.get(r.method, r.method)} ({r.score})",
                     "p": float(r.p), "family_verdict": bool(r.supported)})
    c1h = sv["c1_hypotheses"]
    for r in c1h[c1h.hypothesis.eq("E9-H1") & c1h.p.notna()].itertuples():
        rows.append({"family": "E9", "test": f"E9-H1 {LABEL.get(r.method, r.method)}", "p": float(r.p),
                     "family_verdict": bool(r.supported)})
    rows.append({"family": "E10", "test": "E10-H2", "p": e10_p, "family_verdict": e10_supported})
    rows.append({"family": "E11", "test": "E11-H3", "p": e11_p, "family_verdict": e11_supported})
    n3 = sv["c5c_n3_tests"]
    for r in n3[n3.run.astype(bool)].itertuples():
        rows.append({"family": "N3", "test": r.hypothesis, "p": float(r.p), "family_verdict": bool(r.supported)})
    t = pd.DataFrame(rows)
    ok = t.p.notna()
    t["p_holm_all"] = np.nan
    t.loc[ok, "p_holm_all"] = cp.holm(t.loc[ok, "p"].values)
    t["verdict_all"] = t.family_verdict & (t.p_holm_all < 0.05)
    t["changed"] = t.verdict_all != t.family_verdict
    return t


def e4b_logo(sv: dict, args) -> pd.DataFrame:
    """E4b repeated leaving out each of groups A+, D, E and F (section 8), with C2's own analysis code."""
    summ, sett = sv["c2_summary"], sv["c2_settings"]
    rows = []
    a = argparse.Namespace(n_perm=args.n_perm, seed=args.seed, alphas=[PRIMARY])
    for g in C2.NEW_GROUPS:
        keep = [x for x in ("A",) + tuple(C2.NEW_GROUPS) if x != g]
        st = sett[sett.group.isin(keep)]
        hyp, _ = C2.analyze(summ[summ.group.isin(keep)], st, a)
        for r in hyp.itertuples():
            rows.append({"left_out": g, "hypothesis": r.hypothesis, "method": r.method, "n": r.n, "value": r.value,
                         "p": getattr(r, "p", np.nan), "p_holm": getattr(r, "p_holm_provisional", np.nan),
                         "supported": r.supported})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ assembling
def b_trials(sv: dict) -> pd.DataFrame:
    """Group B's per-trial ECP quantities from C5c's trial file (split CP's and the oracle's LAC thresholds, f(u))."""
    t = sv["c5c_trials"]
    t = t[t.score.eq("lac") & t.method.isin(["split", "oracle", "ecp1", "ecp2"])]
    w = t.pivot_table(index=KEY + ["trial"], columns="method", values=["thr", "extra"], aggfunc="first")
    out = pd.DataFrame({"tau_s": 1.0 - w[("thr", "split")], "tau_o": 1.0 - w[("thr", "oracle")],
                        "f1": w[("extra", "ecp1")], "f2": w[("extra", "ecp2")]}).reset_index()
    return out.assign(alpha=PRIMARY)


def build_units(U: pd.DataFrame, ls: pd.DataFrame, sig: pd.DataFrame, b_sig: pd.DataFrame | None, alpha: float):
    """Units with their signals and failure flags (split CP below 1 - alpha - 0.02) at one alpha."""
    cols = ["S1", "S2", "S3", "S4", "S5", "S5r", "S6"]
    s = sig.copy()
    if b_sig is not None:
        s = pd.concat([s, b_sig.assign(S5r=np.nan)[KEY + ["S1", "S2", "S3", "S4", "S5", "S5r", "S6"]]], ignore_index=True)
    u = U.merge(s[KEY + [c for c in cols if c in s]], on=KEY, how="left")
    for sc in ("lac", "aps", "raps"):
        cov = pick(ls, "split", sc, alpha).cov_mean
        c = cov.reindex(u.set_index(KEY).index).values
        u[f"cov_{sc}"] = c
        u[f"fail_{sc}"] = np.where(np.isnan(c), np.nan, c < 1 - alpha - TOL)
    return u


def fu_check(trials: pd.DataFrame, ls: pd.DataFrame) -> pd.DataFrame:
    """The pass's mean f(u) per setting and alpha against the saved summaries' (ECP-1 and ECP-2)."""
    m = trials.groupby(KEY + ["alpha"])[["f1", "f2"]].mean().reset_index()
    m["alpha"] = m.alpha.round(4)
    rows = []
    for v, c in (("ecp1", "f1"), ("ecp2", "f2")):
        s = ls[(ls.method == v) & (ls.score == "lac")][KEY + ["alpha", "extra_mean"]]
        j = m.merge(s, on=KEY + ["alpha"], how="left")
        rel = (j[c] - j.extra_mean).abs() / j.extra_mean.abs().clip(lower=1e-12)
        rows.append(pd.DataFrame({**{k: j[k] for k in KEY + ["alpha"]}, "method": v, "pass": j[c],
                                  "saved": j.extra_mean, "rel_diff": rel}))
    out = pd.concat(rows, ignore_index=True)
    out["match"] = out.rel_diff <= 1e-9
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt_p(p):
    return "n/a" if p is None or (isinstance(p, float) and np.isnan(p)) else f"{p:.3g}"


def report(res: dict, header: str) -> str:
    L = ["===== C5d RESULTS =====", "C5d (pre-registration 2, osf.io/584gf): E10, E11, N1, N5 | " + header]
    if res["failures"]:
        L += ["", f"FAILED SETTINGS ({len(res['failures'])}):"] + [f"  {f.splitlines()[0]}" for f in res["failures"]]
    fu = res["fu"]
    L += ["", "BUILT-IN CHECK: the pass's ECP f(u) equals the saved runs' in every setting and alpha: "
          f"{'yes' if fu.match.all() else 'NO'} ({int(fu.match.sum())} of {len(fu)}; largest relative difference "
          f"{fu.rel_diff.max():.1e})"]
    fam = res["families"]
    L.append(f"S6 families with the same labels in every model: {int(fam.aligned.sum())} of {len(fam)}")
    # E10
    e = res["e10"]
    L += ["", f"E10: CLASSES (damaged settings of A, A+, D, E with >= 5 eligible classes: {e['n_qualifying']})"]
    for r in e["h1"].itertuples():
        L.append(f"  {LABEL[r.method]:9s} restored in {r.restored:3d}; FUC >= 0.10 in {r.fuc_ge_010:3d}"
                 + (f" ({r.share:.0%})" if r.restored else " (nothing to judge)"))
    L.append(f"E10-H1 (count): every label-free method has FUC >= 0.10 in >= 75% of its restored settings | "
             f"{'SUPPORTED' if e['h1_supported'] else 'NOT supported'}")
    L.append(f"E10-H2 (sign-flip, 1 test): mean FUC split CP {e['h2_mean_fuc_split']:.3f}, Mondrian "
             f"{e['h2_mean_fuc_mondrian']:.3f}; Mondrian lower in {e['h2_in_direction']} of {e['h2_n']}; p "
             f"{fmt_p(e['h2_p'])} | {'SUPPORTED' if res['e10_h2_supported'] else 'NOT supported'}")
    dl = e["dataset_level"]
    L.append(f"  sensitivity, dataset level (exact sign test): {dl['positive']} of {dl['n']} shifts; p {fmt_p(dl['p'])}")
    for x in res["e10_sec"]:
        L.append(f"  secondary/sensitivity {x['tag']}: n {x['n_qualifying']}; H1 "
                 f"{'held' if x['h1_supported'] else 'not'}; H2 mean delta {x['h2_mean_delta']:+.3f}, p {fmt_p(x['h2_p'])}")
    # E11
    e = res["e11"]
    L += ["", f"E11: WARNING SIGNALS (every setting of groups A, A+, B, C, D, E, F; AUROC with 95% cluster-bootstrap intervals)"]
    for r in e["table"].itertuples():
        L.append(f"  {r.failure} failure ({r.n_fail} of {r.n}) {r.signal}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
                 + ("  PRECISION WARNING: fewer than 10 settings do not fail" if r.precision_warning else ""))
    for r in e["hyp"].itertuples():
        L.append(f"{r.hypothesis}: {r.prediction} | {r.result} | {'SUPPORTED' if r.supported else 'NOT supported'}")
    L.append("  sensitivity, leave one group out (AUROC for LAC failure unless marked; E11-H3 p):")
    for r in e["logo"].itertuples():
        L.append(f"    without {r.left_out:3s}: S4 {r.S4_LAC:.3f}, S5 (APS) {r.S5_APS:.3f}, S1 {r.S1_LAC:.3f}, "
                 f"S6 {r.S6_LAC:.3f}; delta {r.h3_delta:+.3f}, p {fmt_p(r.h3_p)}")
    t = e["seeds"]
    L.append("  sensitivity, training seeds 1-2 for the tabular settings: " + "; ".join(
        f"{r.failure} {r.signal} {r.auroc:.3f}" for r in t[t.signal.isin(["S1", "S4", "S5", "S6"])].itertuples()))
    # N1
    L += ["", "N1: BUILT-IN LIMITS"]
    for r in res["n1_id"].itertuples():
        if isinstance(getattr(r, "checks_passed", None), str):
            L.append(f"  {r.run}: checks passed {r.checks_passed}")
        else:
            L.append(f"  {r.run}: {int(r.settings)} settings, {int(r.trials):,} trial-levels | PC-hard above accuracy "
                     f"{int(r.pc_hard_above_accuracy)}, SFCP outside the oracle {int(r.sfcp_outside_oracle)}, ECP below "
                     f"split {int(r.ecp_below_split)}, ECP not split at u <= 1 {int(r.ecp_not_split_at_u_le_1)}")
    p1 = res["n1p1"]
    L.append(f"N1-P1 (count): ECP restored agrees with f(u) >= tau_S / tau_O in its median trial, >= 90% of damaged "
             f"settings | ECP-1 {p1['ecp1']['agree']} of {p1['ecp1']['n']} ({p1['ecp1']['share']:.1%}); ECP-2 "
             f"{p1['ecp2']['agree']} of {p1['ecp2']['n']} ({p1['ecp2']['share']:.1%}) | "
             f"{'SUPPORTED' if p1['supported'] else 'NOT supported'}")
    p2 = res["n1p2"]
    L.append(f"N1-P2 (count): where the domain classifier's mean AUC <= 0.6, |C(WCP) - C(split CP)| <= 0.01 in >= 90% | "
             f"{p2['within']} of {p2['n']} ({p2['share']:.1%}) | {'SUPPORTED' if p2['supported'] else 'NOT supported'}")
    L.append("  by group: " + "; ".join(f"{g} {int(r['sum'])}/{int(r['size'])}" for g, r in p2["by_group"].iterrows()))
    for x in res["n1_sec"]:
        L.append(f"  secondary alpha {x['alpha']}: N1-P1 ECP-1 {x['p1']['ecp1']['share']:.1%} of {x['p1']['ecp1']['n']}, "
                 f"ECP-2 {x['p1']['ecp2']['share']:.1%}; N1-P2 {x['p2']['within']} of {x['p2']['n']}")
    # N5
    n = res["n5"]
    L += ["", f"N5: DECISION GUIDE (damaged settings of A to F: {n['n']}; depth <= 2; leaves >= {MIN_LEAF} settings)"]
    for r in n["folds"].itertuples():
        L.append(f"  held out {r.held_out:3s} ({r.n:3d}): guide {r.guide:3d}, single best ({LABEL[r.single_method]}) "
                 f"{r.single_best:3d} | {r.tree}")
    L.append(f"N5-P (count): guide efficiently restored at least as often as the single best method on the held-out "
             f"groups | {n['guide_total']} vs {n['single_total']} | {'SUPPORTED' if n['supported'] else 'NOT supported'}")
    L.append("  the guide fitted on all groups (efficiently restored in "
             f"{n['full_value']} of {n['n']}; single best {LABEL[n['single_full']]} {n['single_full_value']}):")
    L += ["    " + x for x in n["full_tree"].splitlines()]
    for x in res["n5_sec"]:
        L.append(f"  secondary alpha {x['alpha']} {x['score']}: guide {x['guide_total']} vs single best "
                 f"{x['single_total']} ({'held' if x['supported'] else 'not'})")
    # N2 description
    d = res["n2"]
    L += ["", "N2, DESCRIBED ONLY: split CP's target coverage against source accuracy"]
    f = d[d.group == "F"]
    for ds, g in f.groupby("dataset"):
        L.append(f"  LLMs, {ds}: accuracy {g.acc_source.min():.3f}-{g.acc_source.max():.3f}; coverage "
                 f"{g.coverage.min():.3f}-{g.coverage.max():.3f}")
    t = d[d.group != "F"]
    for ds, g in t.groupby("dataset"):
        L.append(f"  tabular, {ds} ({len(g)} models): accuracy {g.acc_source.min():.3f}-{g.acc_source.max():.3f}; "
                 f"coverage {g.coverage.min():.3f}-{g.coverage.max():.3f}")
    # sensitivity
    oc = res["one"]
    L += ["", f"SENSITIVITY, ONE CORRECTION: the {len(oc)} tests that ran, Holm together"]
    for r in oc.itertuples():
        L.append(f"  {r.family:4s} {r.test:32s} p {fmt_p(r.p)} | Holm (all) {fmt_p(r.p_holm_all)} | in family "
                 f"{'held' if r.family_verdict else 'not'} | together {'held' if r.verdict_all else 'not'}"
                 + ("  CHANGED" if r.changed else ""))
    lg = res["e4b_logo"]
    L += ["", "SENSITIVITY, E4b LEAVING OUT ONE GROUP (C2's code)"]
    for g, x in lg.groupby("left_out"):
        held = ", ".join(f"{r.hypothesis} {LABEL.get(r.method, r.method)}" for r in x.itertuples() if r.supported is True)
        L.append(f"  without {g}: held {held or 'none'}")
    L.append("===== END C5d RESULTS =====")
    return "\n".join(L)


def plots(res: dict, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = res["e11"]["table"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, f in zip(axes, ("LAC", "APS")):
        x = t[t.failure == f].reset_index(drop=True)
        ax.errorbar(x.auroc, np.arange(len(x)), xerr=[x.auroc - x.lo, x.hi - x.auroc], fmt="o", color="#1f6fb2")
        ax.axvline(0.5, color="grey", lw=0.6)
        ax.set_yticks(np.arange(len(x)))
        ax.set_yticklabels(x.signal)
        ax.set_xlim(0, 1)
        ax.set_title(f"E11: AUROC for {f} failure ({int(x.n_fail.iloc[0])} of {int(x.n.iloc[0])} settings fail)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{TAG}_e11.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ps = res["n1p1"]["per_setting"]
    for v, c in (("ecp1", "#1f6fb2"), ("ecp2", "#e76f51")):
        x = ps[ps.method == v]
        axes[0].scatter(x.contain_trials / x.trials, x.restored.astype(int) + (0.04 if v == "ecp2" else -0.04),
                        s=8, alpha=0.5, color=c, label=LABEL[v])
    axes[0].axvline(0.5, color="grey", lw=0.6)
    axes[0].set_xlabel("share of trials with f(u) tau_O >= tau_S")
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["not restored", "restored"])
    axes[0].set_title("N1-P1: ECP's limit against its coverage (damaged settings)", fontsize=9)
    axes[0].legend(fontsize=7)
    p = res["n1p2_all"]
    axes[1].scatter(p.S3, p.abs_delta, s=8, alpha=0.5)
    axes[1].axvline(0.6, color="grey", lw=0.6)
    axes[1].axhline(0.01, color="grey", lw=0.6)
    axes[1].set_xlabel("domain classifier's mean AUC (S3)")
    axes[1].set_ylabel("|C(WCP) - C(split CP)|")
    axes[1].set_title("N1-P2: WCP against split CP", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{TAG}_n1.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def _worker(payload):
    args, job = payload
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    try:
        return SG.signal_job(job, args)
    except Exception as e:
        import traceback
        return {"error": f"{job['label']}: {type(e).__name__}: {e}\n{traceback.format_exc()}", "job": job["label"]}


def run_pass(jobs, args, t0):
    results, failures = [], []
    payload = [(args, j) for j in jobs]

    def note(i, res):
        if "error" in res:
            failures.append(res["error"])
            print(f"[{i}/{len(jobs)}] FAILED {res['error'].splitlines()[0]}", flush=True)
        else:
            results.append(res)
            print(f"[{i}/{len(jobs)}] {res['label']}: {res['seconds']:.0f}s | elapsed {(time.time() - t0) / 60:.1f} min",
                  flush=True)
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, payload), 1):
                note(i, res)
    else:
        for i, pj in enumerate(payload, 1):
            note(i, _worker(pj))
    return results, failures


def main(argv=None, registry=None, saved_registry=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--saved-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--out-dir", default=f"results/{TAG}")
    ap.add_argument("--work-dir", default=f"{TAG}_work")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--raps-lambda", type=float, default=0.01)
    ap.add_argument("--raps-kreg", type=int, default=1)
    ap.add_argument("--n-trials-cap", type=int, default=0, help="testing only: fewer trials per setting")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    if args.workers <= 0:
        args.workers = C1.default_workers()
    t0 = time.time()
    saved_paths = locate_saved(args.saved_root, saved_registry or SAVED)
    paths = D.locate(SG.needed_files(), args.input_root, registry=registry)
    if args.check_inputs:
        print(f"{TAG}: all {len(paths)} prediction files found and match the registered manifests; all "
              f"{len(saved_paths)} saved result files of the earlier runs match their registered SHA-256")
        return 0
    out, work = Path(args.out_dir), Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    specs = SG.specs()
    jobs, spec_of = [], {}
    for s in specs:
        if args.n_trials_cap:
            s["n_trials"] = min(s["n_trials"], args.n_trials_cap)
        tag = s["label"].replace("/", "__").replace("+", "plus")
        spec_of[tag] = s
        cost = sum(os.path.getsize(paths[n]) for n in s["files"] if n in paths)
        jobs.append({"spec": s, "paths": paths, "label": s["label"], "file_tag": tag, "cost": cost})
    jobs.sort(key=lambda j: -j["cost"])
    print(f"{TAG}: pass over {len(jobs)} settings, {args.workers} workers", flush=True)
    res_pass, failures = run_pass(jobs, args, t0)
    trials = pd.concat([r["trials"] for r in res_pass], ignore_index=True).sort_values(
        KEY + ["trial", "alpha"], kind="stable").reset_index(drop=True)
    meta = pd.DataFrame([r["meta"] for r in res_pass]).sort_values(KEY).reset_index(drop=True)
    s6, families = SG.disagreement(meta, spec_of, args)
    trials = trials.merge(s6, on=KEY + ["trial"], how="left")
    trials.to_csv(out / f"{TAG}_signals_trials.csv.gz", index=False, float_format="%.10g", compression="gzip")
    meta.to_csv(out / f"{TAG}_pass_settings.csv", index=False)
    families.to_csv(out / f"{TAG}_s6_families.csv", index=False)
    (out / f"{TAG}_failures.txt").write_text("\n\n".join(failures) + "\n" if failures else "none\n")
    # saved results and the tables
    sv = read_saved(saved_paths)
    ls = long_summary(sv)
    U = unit_table(sv)
    fu = fu_check(trials, ls)
    fu.to_csv(out / f"{TAG}_fu_check.csv", index=False)
    b_sig = sv["c5c_signals"][KEY + ["S1", "S2", "S3", "S4", "S5", "S6"]]
    units_a = {}
    for a in SG.ALPHAS:
        sig = SG.setting_signals(trials, s6, a)
        units_a[a] = build_units(U, ls, sig, b_sig if np.isclose(a, PRIMARY) else None, a)
    units = units_a[PRIMARY]
    units.to_csv(out / f"{TAG}_units.csv", index=False)
    r = {"failures": failures, "fu": fu, "families": families}
    # E10
    r["e10"] = e10(ls, units, args)
    r["e10_h2_supported"] = bool(r["e10"]["h2_p"] < 0.05 and r["e10"]["h2_mean_delta"] > 0)
    sec = []
    for a in SG.ALPHAS:
        for sc in ("lac", "aps", "raps"):
            if np.isclose(a, PRIMARY) and sc == "lac":
                continue
            sec.append(e10(ls, units, args, a, sc, tag=f"alpha {a} {sc.upper()}"))
    seeds_units = units[~(units.group.isin(["A", "A+"]) & units.dataset.isin(D.TABULAR))]
    sec.append(e10(ls, pd.concat([seeds_units, units[units.group == "A-seeds"].assign(group="A")]), args,
                   tag="training seeds 1-2 (tabular)"))
    r["e10_sec"] = sec
    # E11
    r["e11"] = e11(units, args)
    r["e11_sec"] = e11_secondary(units_a, args)
    # N1
    r["n1_id"] = n1_identities(sv)
    per_trial = pd.concat([trials[KEY + ["trial", "alpha", "tau_s", "tau_o", "f1", "f2"]], b_trials(sv)],
                          ignore_index=True)
    per_trial["alpha"] = per_trial.alpha.round(4)
    r["n1p1"] = n1_p1(per_trial, ls, units)
    r["n1p2"] = n1_p2(units, ls)
    r["n1p2_all"] = r["n1p2"]["per_setting"]
    all_p2 = units[units.group.isin(N1P2_GROUPS)].set_index(KEY)
    w, s = pick(ls, "wcp").cov_mean, pick(ls, "split").cov_mean
    idx = all_p2.index.intersection(w.index).intersection(s.index)
    r["n1p2_all"] = pd.DataFrame({"S3": all_p2.loc[idx, "S3"], "abs_delta": (w.loc[idx] - s.loc[idx]).abs()}).reset_index()
    r["n1_sec"] = [{"alpha": a, "p1": n1_p1(per_trial, ls, units_a[a], a, GROUPS_100),
                    "p2": n1_p2(units_a[a], ls, a, GROUPS_100 + ("G",))} for a in (0.05, 0.2)]
    # N5
    r["n5"] = n5(units, ls)
    r["n5_sec"] = []
    for a in (0.05, 0.2):
        r["n5_sec"].append(n5(units_a[a], ls, a, None, GROUPS_100))
    for sc in ("aps", "raps"):
        for a in SG.ALPHAS:
            r["n5_sec"].append(n5(units_a[a], ls, a, sc, GROUPS_100, ("qtc", "wcp", "sfcp")))
    # N2, sensitivity
    r["n2"] = n2_description(ls, units)
    r["one"] = one_correction(sv, r["e10"]["h2_p"], r["e10_h2_supported"], r["e11"]["h3"]["p"],
                              bool(r["e11"]["hyp"].set_index("hypothesis").loc["E11-H3", "supported"]))
    r["e4b_logo"] = e4b_logo(sv, args)
    runtime = time.time() - t0
    header = (f"{len(meta)} settings in the pass + group B from C5c | runtime {runtime / 60:.0f} min | {args.workers} "
              f"workers | numpy {np.__version__}")
    text = report(r, header)
    # outputs
    r["e10"]["h1"].to_csv(out / f"{TAG}_e10_h1.csv", index=False)
    pd.DataFrame([{k: v for k, v in x.items() if k not in ("h1", "settings", "dataset_level")} | x["dataset_level"]
                  for x in [r["e10"]] + sec]).to_csv(out / f"{TAG}_e10.csv", index=False)
    r["e11"]["table"].to_csv(out / f"{TAG}_e11_auroc.csv", index=False)
    r["e11"]["hyp"].to_csv(out / f"{TAG}_e11_hypotheses.csv", index=False)
    pd.DataFrame([r["e11"]["h3"]]).to_csv(out / f"{TAG}_e11_h3.csv", index=False)
    r["e11"]["logo"].to_csv(out / f"{TAG}_e11_leave_one_group_out.csv", index=False)
    r["e11"]["seeds"].to_csv(out / f"{TAG}_e11_training_seeds.csv", index=False)
    r["e11_sec"].to_csv(out / f"{TAG}_e11_secondary.csv", index=False)
    r["n1_id"].to_csv(out / f"{TAG}_n1_identities.csv", index=False)
    r["n1p1"]["per_setting"].to_csv(out / f"{TAG}_n1_p1.csv", index=False)
    r["n1p2_all"].to_csv(out / f"{TAG}_n1_p2.csv", index=False)
    r["n5"]["folds"].to_csv(out / f"{TAG}_n5_folds.csv", index=False)
    (out / f"{TAG}_n5_guide.txt").write_text(r["n5"]["full_tree"] + "\n")
    pd.DataFrame([{k: v for k, v in x.items() if k not in ("folds", "methods")} for x in [r["n5"]] + r["n5_sec"]]).to_csv(
        out / f"{TAG}_n5.csv", index=False)
    r["n2"].to_csv(out / f"{TAG}_n2_description.csv", index=False)
    r["one"].to_csv(out / f"{TAG}_one_correction.csv", index=False)
    r["e4b_logo"].to_csv(out / f"{TAG}_e4b_leave_one_group_out.csv", index=False)
    plots(r, out)
    (out / f"{TAG}_results_summary.txt").write_text(text + "\n")
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(runtime_seconds=runtime, numpy=np.__version__, pass_seconds=float(meta.seconds.sum()),
               input_files={n: str(p) for n, p in sorted(paths.items())},
               saved_files={n: str(p) for n, p in sorted(saved_paths.items())})
    (out / f"{TAG}_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(text)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
