"""c5d_signals.py - run C5d's pass over the prediction files: E11's warning signals (e11_signals.py) and N1's
per-trial ECP quantities for every setting of groups A, A+, C, D, E, F and G (and the training-seed settings), on
each run's own trial splits. Group B's come from run C5c.

Designs (pre-registration 2, sections 3-4; the same code paths as the runs that produced the methods' results):
  "c2"  groups A, A+, A-seeds, D, E, F (run C2): E4's splits for A, A+, A-seeds; the new-dataset seeds otherwise;
        100 trials; alpha 0.05, 0.1, 0.2; LAC, APS and RAPS.
  "c4"  group C (runs C4a-C5b): the image split ("imagenet-c", "c-image-split", r); 25 trials; alpha 0.1; LAC, APS.
  "g"   group G (run C1's E5): calibration half, then fitting and target parts, target into halves; 100 trials;
        alpha 0.05, 0.1, 0.2; LAC, APS and RAPS.
Per trial and alpha it records S1-S3 (alpha-free), the mean set sizes of split CP on the fitting and adaptation
halves for each score (S4, S5 and the RAPS analogue), split CP's and the oracle's LAC probability thresholds
tau_S = 1 - q_S and tau_O = 1 - q_O, and ECP's factors f(u) for p = 1 and 2. Each setting's top-1 labels on the source
and the target are saved for S6, computed afterwards across the models of a family.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c1_analyses as C1
import c4_analyses as C4
import c_data as D
import cpshift as cp
import e11_signals as E11
import e4_label_free as E4
import methods as M

KEY = ["group", "dataset", "target", "model"]
ALPHAS = (0.05, 0.1, 0.2)


def specs() -> list[dict]:
    """Every setting of the pass: C2's groups (with the training seeds), group C and group G."""
    out = []
    for s in D.c2_specs(True):
        out.append({**s, "design": "c2", "n_trials": 100, "alphas": ALPHAS, "scores": ("lac", "aps", "raps")})
    for s in D.group_c_specs():
        out.append({**s, "design": "c4", "n_trials": 25, "alphas": (0.1,), "scores": ("lac", "aps")})
    for s in D.pool_specs():
        out.append({**s, "group": "G", "dataset": s["key"], "target": "noshift", "design": "g", "n_trials": 100,
                    "alphas": ALPHAS, "scores": ("lac", "aps", "raps")})
    for s in out:
        s["label"] = "/".join(str(s[k]) for k in KEY)
    return out


def needed_files() -> list[str]:
    return sorted({n for s in specs() for n in s["files"]})


def digest(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ designs
def make_parts(spec: dict, N: int, m: int, seed: int):
    """parts(r) -> (calibration, fitting, adaptation, evaluation) indices, exactly as the run that used the setting."""
    ds, tname = spec["dataset"], spec["target"]
    if spec["design"] == "c4":
        return lambda r: C4.image_parts(seed, r, N)
    if spec["design"] == "g":
        key = spec["key"]
        perms = cp.make_splits(N, spec["n_trials"], cp.stable_seed(seed, key, "splits")) if spec["e1"] else None

        def parts(r):
            cal, fit, tp = C1.noshift_parts(key, N, r, perms, seed)
            ad, ev = C1.halves(tp, seed, key, "noshift", "c-target-halves", r)
            return cal, fit, ad, ev
        return parts
    n_cal = N // 2
    if spec["e4_design"]:
        perms = cp.make_splits(N, spec["n_trials"], cp.stable_seed(seed, ds, "splits"))

        def parts(r):
            ad, ev = E4.target_halves(seed, ds, tname, r, m)
            return perms[r, :n_cal], perms[r, n_cal:], ad, ev
        return parts

    def parts(r):
        perm = np.random.default_rng(cp.stable_seed(seed, ds, "c-source-halves", r)).permutation(N)
        tp = np.random.default_rng(cp.stable_seed(seed, ds, tname, "c-target-halves", r)).permutation(m)
        return perm[:n_cal], perm[n_cal:], tp[: m // 2], tp[m // 2:]
    return parts


def load(spec: dict, paths: dict, seed: int) -> dict:
    """Source and target probabilities, labels, WCP's features and APS draws, as the setting's run had them."""
    if spec["design"] == "c2":
        d = D.load_shift(spec, paths)
        N, m = len(d["y_h"]), len(d["y_t"])
        ds, tname = spec["dataset"], spec["target"]
        u_h = np.random.default_rng(cp.stable_seed(seed, ds, "u")).uniform(size=N)
        u_t = np.random.default_rng(cp.stable_seed(seed, ds, "u", tname)).uniform(size=m)
        return {"P_h": d["P_h"], "y_h": d["y_h"], "P_t": d["P_t"], "y_t": d["y_t"], "X_h": d["X_h"], "X_t": d["X_t"],
                "u_h": u_h, "u_t": u_t, "same": False}
    if spec["design"] == "c4":
        d = D.load_group_c(spec, paths)
        N = len(d["y_h"])
        u_h = np.random.default_rng(cp.stable_seed(seed, C4.DS, "u")).uniform(size=N)
        u_t = np.random.default_rng(cp.stable_seed(seed, C4.DS, "u", spec["target"])).uniform(size=N)
        return {"P_h": d["P_h"], "y_h": d["y_h"], "P_t": d["P_t"], "y_t": d["y_t"], "X_h": None, "X_t": None,
                "u_h": u_h, "u_t": u_t, "same": False}
    pool = D.load_pool(spec, paths)                                               # group G: one pool
    N = len(pool["y"])
    u = np.random.default_rng(cp.stable_seed(seed, spec["key"], "u")).uniform(size=N)
    return {"P_h": pool["P"], "y_h": pool["y"], "P_t": pool["P"], "y_t": pool["y"], "X_h": pool["X"], "X_t": pool["X"],
            "u_h": u, "u_t": u, "same": True}


def prepare(P, u, scores, args) -> dict:
    S = {}
    for s in scores:
        S[s] = cp.score_matrix(P, s, u if s in ("aps", "raps") else None, lam=args.raps_lambda, k_reg=args.raps_kreg)
    return {"P": P, "S": S, "conf": M.confidence(P), "ent": M.entropy(P), "top": np.argmax(P, axis=1)}


# ------------------------------------------------------------------------------------------------ one setting
def signal_job(job: dict, args) -> dict:
    t0 = time.time()
    spec = job["spec"]
    d = load(spec, job["paths"], args.seed)
    N, m = len(d["y_h"]), len(d["y_t"])
    scores = spec["scores"]
    src = prepare(d["P_h"], d["u_h"], scores, args)
    tgt = src if d["same"] else prepare(d["P_t"], d["u_t"], scores, args)
    s_lac_h = cp.true_label_scores(src["S"]["lac"], d["y_h"])
    s_lac_t = s_lac_h if d["same"] else cp.true_label_scores(tgt["S"]["lac"], d["y_t"])
    s_h = {sc: cp.true_label_scores(src["S"][sc], d["y_h"]) for sc in scores}
    X_h = d["X_h"] if d["X_h"] is not None else E4.pred_features(d["P_h"])
    X_t = d["X_t"] if d["X_t"] is not None else (X_h if d["same"] else E4.pred_features(d["P_t"]))
    parts = make_parts(spec, N, m, args.seed)
    rows = []
    for r in range(spec["n_trials"]):
        cal, fit, ad, ev = parts(r)
        sig = {"S1": float(np.mean(src["conf"][fit]) - np.mean(tgt["conf"][ad])),
               "S2": float(np.mean(tgt["ent"][ad]) - np.mean(src["ent"][fit])),
               "S3": E11.cv_auc(X_h[fit], X_t[ad], cp.stable_seed(args.seed, spec["dataset"], spec["target"],
                                                                  "e11-folds", r))}
        Sf = {sc: src["S"][sc][fit] for sc in scores}
        Sa = {sc: tgt["S"][sc][ad] for sc in scores}
        ent_ad = tgt["ent"][ad]
        for a in spec["alphas"]:
            row = {"trial": r, "alpha": a, **sig}
            for sc in scores:
                q = cp.conformal_quantile(s_h[sc][cal], a)
                row[f"size_{sc}_fit"] = E11.mean_size(Sf[sc], q)
                row[f"size_{sc}_adapt"] = E11.mean_size(Sa[sc], q)
            row["tau_s"] = 1.0 - cp.conformal_quantile(s_lac_h[cal], a)
            row["tau_o"] = 1.0 - cp.conformal_quantile(s_lac_t[ad], a)
            row["f1"] = M.ecp_factor(tgt["P"][ad], a, 1, ent=ent_ad)
            row["f2"] = M.ecp_factor(tgt["P"][ad], a, 2, ent=ent_ad)
            rows.append(row)
    df = pd.DataFrame(rows)
    for sc in scores:
        f, ad_ = df[f"size_{sc}_fit"], df[f"size_{sc}_adapt"]
        df[f"rel_{sc}"] = np.where(f > 0, (ad_ - f) / f.where(f > 0, 1.0), np.nan)
    for i, k in enumerate(KEY):
        df.insert(i, k, spec[k])
    work = Path(args.work_dir)
    np.savez(work / f"top__{job['file_tag']}.npz", src=src["top"].astype(np.int32), tgt=tgt["top"].astype(np.int32))
    meta = {**{k: spec[k] for k in KEY}, "design": spec["design"], "n_classes": int(d["P_h"].shape[1]),
            "n_source": N, "n_target": m, "labels_source": digest(d["y_h"]), "labels_target": digest(d["y_t"]),
            "file_tag": job["file_tag"], "seconds": time.time() - t0}
    return {"label": job["label"], "trials": df, "meta": meta, "seconds": meta["seconds"]}


# ------------------------------------------------------------------------------------------------ S6
def family(meta_row) -> tuple:
    g, ds, t, m = meta_row.group, meta_row.dataset, meta_row.target, meta_row.model
    if g in ("A", "A+") and ds in D.TABULAR:
        return ("tabular", ds, "s0")
    if g == "A-seeds":
        return ("tabular", ds, m.rsplit("_s", 1)[1])
    if g == "C":
        return ("C", t)
    if g == "G":
        return ("G", ds)
    return (g, ds, t)


def others(meta: pd.DataFrame, i: int) -> list[int]:
    """The other models of the group with the same source and target; group A+ (one model per dataset) uses group A's
    three models on the same data."""
    row = meta.loc[i]
    fam = meta[meta.family == row.family]
    if row.group == "A+":
        return list(fam[fam.group == "A"].index)
    return [j for j in fam[fam.group == row.group].index if j != i]


def disagreement(meta: pd.DataFrame, spec_of: dict, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S6 per setting and trial; and per family whether every member holds the same labels (else S6 is missing)."""
    meta = meta.copy()
    meta["family"] = [family(r) for r in meta.itertuples()]
    rows, fam_rows = [], []
    work = Path(args.work_dir)
    for fam, idx in meta.groupby("family").groups.items():
        sub = meta.loc[idx]
        aligned = (sub.labels_source.nunique() == 1 and sub.labels_target.nunique() == 1
                   and sub.n_source.nunique() == 1 and sub.n_target.nunique() == 1)
        fam_rows.append({"family": "/".join(map(str, fam)), "members": len(sub), "aligned": aligned})
    ok = {r["family"]: r["aligned"] for r in fam_rows}
    tops = {}
    for i in meta.index:
        with np.load(work / f"top__{meta.at[i, 'file_tag']}.npz") as f:
            tops[i] = (f["src"], f["tgt"])
    for i in meta.index:
        row = meta.loc[i]
        spec = spec_of[row.file_tag]
        oth = others(meta, i)
        fam_ok = ok["/".join(map(str, row.family))]
        if row.group == "A+":                                    # A's family members must hold A+'s labels too
            fam_ok = fam_ok and all(meta.at[j, "labels_target"] == row.labels_target for j in oth)
        parts = make_parts(spec, int(row.n_source), int(row.n_target), args.seed)
        for r in range(spec["n_trials"]):
            cal, fit, ad, ev = parts(r)
            if not oth or not fam_ok:
                s6 = np.nan
            else:
                s6 = float(np.mean([np.mean(tops[i][1][ad] != tops[j][1][ad]) - np.mean(tops[i][0][fit] != tops[j][0][fit])
                                    for j in oth]))
            rows.append((row.group, row.dataset, row.target, row.model, r, s6))
    return pd.DataFrame(rows, columns=KEY + ["trial", "S6"]), pd.DataFrame(fam_rows)


def setting_signals(trials: pd.DataFrame, s6: pd.DataFrame, alpha: float = 0.1) -> pd.DataFrame:
    """Setting means at one alpha: S1-S3, S4 (LAC), S5 (APS), S5r (RAPS) and S6."""
    t = trials[np.isclose(trials.alpha, alpha)]
    agg = {"S1": "mean", "S2": "mean", "S3": "mean", "rel_lac": "mean", "rel_aps": "mean", "f1": "mean", "f2": "mean"}
    if "rel_raps" in t:
        agg["rel_raps"] = "mean"
    out = t.groupby(KEY).agg(agg).rename(columns={"rel_lac": "S4", "rel_aps": "S5", "rel_raps": "S5r"}).reset_index()
    return out.merge(s6.groupby(KEY).S6.mean().reset_index(), on=KEY, how="left")
