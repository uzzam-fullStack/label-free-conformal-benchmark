"""Tests of run C5c (c5c_analyses.py: group B, N2, N3, ALine-CP, E11's signals) on fake prediction caches in R2's
layout, with known answers. Run: `python test_c5c.py`."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

import aline as AL
import c2_analyses as C2
import c5c_analyses as C5
import c_data as D
import cpshift as cp
import e4_label_free as E4

SIZES = {"imagenet": (30, 600, {"v2": 300, "sketch": 500}), "imagenet-r": (12, 400, {"target": 500}),
         "imagenet-a": (12, 400, {"target": 300})}
SHIFT = {"v2": 0.3, "sketch": 1.0, "target": 0.7}


def write_cache(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array("{}"), **arrays)


def build_fake_b(root: Path, seed=11) -> dict:
    """Caches for the 22 group-B models: the same images (ids, labels) for every model; accuracy rises with the
    model's index; the zero-shot CLIP models lose less under shift."""
    rng = np.random.default_rng(seed)
    data = {}
    for ds, (K, N, targets) in SIZES.items():
        y = {"holdout": rng.integers(0, K, N), **{t: rng.integers(0, K, n) for t, n in targets.items()}}
        ids = {p: np.array([f"{ds}_{p}_{i:06d}" for i in range(len(v))]) for p, v in y.items()}
        data[ds] = (K, y, ids)
    for j, m in enumerate(D.GROUP_B_MODELS):
        q = 1.0 + 0.12 * j
        robust = 0.35 if m in D.GROUP_B_CLIP else 1.0
        sub = "r2-out/r2/caches" if m in D.IMAGE_MODELS else "g7-out/results/image_models/caches"
        for ds, (K, y, ids) in data.items():
            arr = {}
            for part, yy in y.items():
                n = len(yy)
                s = 0.0 if part == "holdout" else SHIFT[part] * robust
                L = rng.normal(0, 1 + s, (n, K))
                L[np.arange(n), yy] += q * (1 - 0.4 * s)
                key = "holdout" if part == "holdout" else ("target" if part == "target" else f"target_{part}")
                arr[f"logits_{key}"] = L.astype(np.float16)
                arr[f"y_{key}"] = yy.astype(np.int64)
                arr[f"ids_{key}"] = ids[part]
            write_cache(root / sub / f"{ds}__{m}.npz", arr)
    return {p.name: ("fake", D.sha256_file(p), p.stat().st_size) for p in root.rglob("*.npz")}


def args_(**kw):
    a = argparse.Namespace(n_trials=3, seed=0, n_perm=2000, n_boot=500, workers=1, raps_lambda=0.01, raps_kreg=1,
                           alphas=(0.1,))
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_specs():
    s = D.group_b_specs()
    assert len(s) == 88 and sum(x["pool"] for x in s) == 68 and len(D.GROUP_B_POOL) == 17
    assert set(D.GROUP_B_CLIP) <= set(D.GROUP_B_EXTRA) and len(D.GROUP_B_EXTRA) == 5
    assert len(D.group_b_files()) == 66 and set(C5.SHIFT_NAME) == set(D.GROUP_B_SHIFTS)
    reg = D.verify_manifests()
    assert all(f in reg for f in D.group_b_files())
    assert {reg[f][0] for f in D.group_b_files()} == {"R1, R2", "G7"}


def test_e4_parts_are_e4s():
    """Trial r splits are E4's (and C2's for group A): the first 25 of E4's 100."""
    N, m = 1000, 400
    parts = C5.e4_parts(0, "imagenet", "v2", N, m, 25)
    perms = cp.make_splits(N, 100, cp.stable_seed(0, "imagenet", "splits"))
    for r in (0, 7, 24):
        cal, fit, ad, ev = parts(r)
        assert np.array_equal(cal, perms[r, :500]) and np.array_equal(fit, perms[r, 500:])
        a2, e2 = E4.target_halves(0, "imagenet", "v2", r, m)
        assert np.array_equal(ad, a2) and np.array_equal(ev, e2)


def test_pipeline_and_known_answers():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        reg = build_fake_b(root / "in")
        out, work = root / "out", root / "work"
        argv = ["--input-root", str(root / "in"), "--out-dir", str(out), "--work-dir", str(work), "--n-trials", "3",
                "--n-perm", "2000", "--n-boot", "500", "--workers", "2"]
        assert C5.main(["--check-inputs"] + argv, registry=reg) == 0
        assert C5.main(argv, registry=reg) == 0
        tr = pd.read_csv(out / "c5c_trials.csv.gz")
        st = pd.read_csv(out / "c5c_settings.csv")
        sm = pd.read_csv(out / "c5c_summary.csv")
        sig = pd.read_csv(out / "c5c_signals_trials.csv.gz")
        th = pd.read_csv(out / "c5c_aline_thresholds.csv")
        ck = pd.read_csv(out / "c5c_checks.csv")
        assert len(st) == 88 and st.groupby("shift").size().eq(22).all()
        assert (ck.drop(columns=["label", "trials", "pc_hard_infinite_threshold", "lscp_em_not_converged"]).sum() == 0).all()
        assert set(tr.method) == {"split", "oracle", "qtc", "qtc_t", "qtc_s", "ecp1", "ecp2", "pc_hard", "pc_st", "wcp",
                                  "sfcp", "lscp", "mondrian", "aline"}
        assert len(tr) == 88 * 3 * 19 and sig.S6.notna().all() and len(sig) == 88 * 3
        assert (pd.read_csv(out / "c5c_identity.csv").groupby(["dataset", "part"]).ids.nunique() == 1).all()
        assert (out / "c5c_n2.png").exists() and (out / "c5c_results_summary.txt").exists()

        # ALine-CP's thresholds: brute force from the caches for one model and trial
        ds, tname, model, r, sc = "imagenet", "sketch", "clip_vit_b16", 1, "lac"
        paths = {p.name: p for p in (root / "in").rglob("*.npz")}
        Ph, Pt, yh = {}, {}, None
        for m in D.GROUP_B_MODELS:
            d = D.load_shift({"kind": "cache", "logits": True, "target": tname, "dataset": ds, "model": m,
                              "files": [f"{ds}__{m}.npz"]}, paths)
            Ph[m], Pt[m], yh = d["P_h"], d["P_t"], d["y_h"]
        cal, fit, ad, ev = C5.e4_parts(0, ds, tname, len(yh), Pt[model].shape[0], 3)(r)
        t = AL.grid(sc)
        pool = list(D.GROUP_B_POOL)
        gs, gt = [], []
        for j in pool:
            for k in pool:
                if j != k:
                    gs.append([np.mean(Ph[j][cal, Ph[k][cal].argmax(1)] >= tt) for tt in t])
                    gt.append([np.mean(Pt[j][ad, Pt[k][ad].argmax(1)] >= tt) for tt in t])
        a, b, _, _ = AL.fit_lines(np.array(gs), np.array(gt))
        cS = np.array([np.mean(Ph[model][cal, yh[cal]] >= tt) for tt in t])
        k = AL.choose(AL.predict(cS, a, b), sc, 0.1)
        row = th[(th.dataset == ds) & (th.target == tname) & (th.model == model) & (th.trial == r) & (th.score == sc)]
        assert int(row.t_index.iloc[0]) == k and np.isclose(row.t.iloc[0], t[k])
        # its evaluation: coverage and mean size of {y : p >= t} on the evaluation half
        yt = D.load_shift({"kind": "cache", "logits": True, "target": tname, "dataset": ds, "model": model,
                           "files": [f"{ds}__{model}.npz"]}, paths)["y_t"]
        got = tr[(tr.dataset == ds) & (tr.target == tname) & (tr.model == model) & (tr.trial == r) &
                 (tr.method == "aline") & (tr.score == sc)].iloc[0]
        P = Pt[model][ev]
        assert np.isclose(got.coverage, np.mean(P[np.arange(len(ev)), yt[ev]] >= t[k]))
        assert np.isclose(got["size"], np.mean((P >= t[k]).sum(1)))

        # E11's S6 by brute force
        s6 = sig[(sig.dataset == ds) & (sig.target == tname) & (sig.model == model) & (sig.trial == r)].S6.iloc[0]
        others = [m for m in D.GROUP_B_MODELS if m != model]
        want = np.mean([np.mean(Pt[model][ad].argmax(1) != Pt[o][ad].argmax(1)) -
                        np.mean(Ph[model][fit].argmax(1) != Ph[o][fit].argmax(1)) for o in others])
        assert np.isclose(s6, want)

        # group B's R2 models reproduce C2 (group A, E4's design) exactly in the shared trials
        spec = next(s for s in D.c2_specs(False) if s["dataset"] == "imagenet" and s["target"] == "v2"
                    and s["model"] == "resnet50")
        c2 = C2.run_job({"spec": spec, "paths": paths, "label": "x"}, args_())["trials"]
        c2 = c2[(c2.alpha == 0.1) & c2.score.isin(["lac", "aps", "margin"])]
        b_spec = next(s for s in D.group_b_specs() if s["dataset"] == "imagenet" and s["target"] == "v2"
                      and s["model"] == "resnet50")
        dummy = {(r, s): (0.01, 0.9) for r in range(3) for s in ("lac", "aps")}
        mine = C5.stage_methods({"spec": b_spec, "paths": paths, "aline": dummy, "label": "x"}, args_())["trials"]
        mine = mine[mine.method != "aline"]
        j = mine.merge(c2, on=["trial", "method", "score"], suffixes=("", "_c2"))
        assert len(j) == len(mine) == 3 * 17
        for c in ("coverage", "size", "inf_share", "extra", "thr"):
            assert np.allclose(j[c], j[c + "_c2"], equal_nan=True, rtol=0, atol=0), c

        # N2 and N3 tables
        n2 = pd.read_csv(out / "c5c_n2_lines.csv")
        assert len(n2) == 8 and n2.r2.between(0, 1).all() and (n2.slope_lo <= n2.slope_hi).all()
        n3 = pd.read_csv(out / "c5c_n3_tests.csv")
        assert list(n3.hypothesis) == ["N3-H1", "N3-H2"]
        dmg = st[st.pool & st.damaged]
        assert (n3.n == len(dmg)).all()


def test_n2_known_answer():
    """A coverage line that holds exactly: R^2 = 1, slope recovered, CLIP placed above it."""
    rows, sig = [], []
    for ds, tname in D.GROUP_B_SHIFTS:
        for j, m in enumerate(D.GROUP_B_MODELS):
            acc = 0.5 + 0.02 * j
            x = AL.probit(acc)
            cov = float(norm.cdf(0.8 * x - 0.6 + (0.4 if m in D.GROUP_B_CLIP else 0.0)))
            for sc, size in (("lac", 2.0), ("aps", np.exp(1.5 * np.log(3 + j) + 0.2))):
                rows.append({"group": "B", "dataset": ds, "target": tname, "model": m, "method": "split", "score": sc,
                             "cov_mean": cov, "size_mean": size, "acc_source": acc})
            sig.append({"group": "B", "dataset": ds, "target": tname, "model": m, "trial": 0, "size_aps_fit": 3 + j})
    lines, pts, hyp = C5.n2(pd.DataFrame(rows), pd.DataFrame(sig), args_(n_boot=300))
    for r in lines.itertuples():
        want = (0.8, -0.6) if r.line == "coverage" else (1.5, 0.2)
        assert np.isclose(r.slope, want[0]) and np.isclose(r.intercept, want[1]) and np.isclose(r.r2, 1.0)
        assert r.slope_lo <= want[0] + 1e-9 <= r.slope_hi + 2e-9
    assert hyp.supported.all()
    assert (pts[pts["clip"]].resid_cov > 0.3).all() and np.allclose(pts[pts.pool].resid_cov, 0, atol=1e-9)


def test_n3_known_answer():
    """ALine-CP closer to 0.9 than QTC in 8 of 10 damaged pool settings; McNemar from the discordant settings."""
    rows = []
    rng = np.random.default_rng(3)
    for i in range(12):
        key = {"group": "B", "dataset": "imagenet", "target": "sketch", "model": f"m{i}"}
        dmg = i < 10
        al_cov = 0.9 + (0.01 if i < 8 else 0.08)
        q_cov = 0.9 - (0.06 if i < 8 else 0.0)
        for meth, cov, eff in (("aline", al_cov, i < 6), ("qtc", q_cov, i in (6, 7, 9))):
            rows.append({**key, "method": meth, "score": "lac", "cov_mean": cov, "R": 1.0, "efficient": eff,
                         "pool": i != 11, "clip": False, "damaged": dmg, "shift": "Sketch"})
    hyp, counts, sec, per = C5.n3(pd.DataFrame(rows), args_(n_perm=5000))
    h1, h2 = hyp.iloc[0], hyp.iloc[1]
    assert h1.n == 10 and np.isclose(h1.value, (8 * 0.05 + 2 * (0.0 - 0.08)) / 10)
    assert h2.value == 6 - 3 and np.isclose(h2.p, 1 - binom.cdf(5, 9, 0.5))
    assert counts.iloc[0]["count"] == 6 and bool(counts.iloc[0].supported)


def test_identity_mismatch_stops():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        build_fake_b(root / "in")
        p = next((root / "in").rglob("imagenet-a__alexnet.npz"))
        f = dict(np.load(p))
        f["ids_target"] = f["ids_target"][::-1].copy()
        np.savez(p, **f)
        reg = {q.name: ("fake", D.sha256_file(q), q.stat().st_size) for q in (root / "in").rglob("*.npz")}
        rc = C5.main(["--input-root", str(root / "in"), "--out-dir", str(root / "out"), "--work-dir",
                      str(root / "work"), "--n-trials", "2", "--workers", "1"], registry=reg)
        assert rc == 1
        ident = pd.read_csv(root / "out" / "c5c_identity.csv")
        assert ident[(ident.dataset == "imagenet-a") & (ident.part == "target")].ids.nunique() == 2


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok {name} ({time.time() - t0:.1f}s)")
    print("all C5c tests passed")
