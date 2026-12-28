"""build_tabular_seeds.py - run R1b: CatBoost and three training seeds for the tabular models of run R1.

Run R1 trained XGBoost, LightGBM and an MLP once (seed 0) on ISOLET, HAR and Online Shoppers. R1b adds CatBoost and
trains every model with training seeds 0, 1 and 2, on exactly R1's data and splits (split seed 0), so that results
can be shown not to hinge on one training run or one model family.

    new files   <dataset>__catboost (seed 0), <dataset>__<model>_s1 and _s2 for xgb, lgbm, mlp and catboost:
                9 caches per dataset, 27 in all, in R1's cache layout (cpshift.py)
    control     xgb, lgbm and mlp are trained again with seed 0 and compared with R1's verified caches
                (not saved: R1's files stay the seed-0 caches)

Hyperparameters are R1's for xgb, lgbm and mlp (build_tabular_cache.py) and fixed in advance for CatBoost (depth 6,
learning rate 0.05, up to 2000 trees with early stopping on the validation split, row and feature subsampling 0.8,
plain boosting, as for the other boosted trees). The holdout and target sets are never used for fitting or stopping.

Checks: R1's caches and feature files equal their verified SHA-256; the UCI archives equal R1's (SHA-256) and the
holdout, target and validation data equal R1's element by element; library versions equal R1's; the seed-0 control
agrees with R1 (top-1 on at least 99% of holdout and target rows, accuracy within 0.5 points); CatBoost trained twice
with the same seed gives the same predictions; different seeds give different models; every probability valid.

    python build_tabular_seeds.py --raw-dir data/raw --r1-dir <R1 caches> --cache-dir caches
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import build_tabular_cache as btc
import cpshift as cp
import data_tabular as dt

SEEDS = (0, 1, 2)
SPLIT_SEED = 0
BASE_MODELS = ("xgb", "lgbm", "mlp", "catboost")
CATBOOST = dict(iterations=2000, learning_rate=0.05, depth=6, boosting_type="Plain", bootstrap_type="Bernoulli",
                subsample=0.8, rsm=0.8, od_type="Iter", od_wait=50, use_best_model=True)
FAST_CATBOOST = dict(iterations=40, border_count=32)          # tests only (smoke-test speed)
R1_VERSIONS = {"numpy": "2.1.3", "sklearn": "1.6.1", "xgboost": "3.4.1", "lightgbm": "4.6.0"}
MIN_AGREEMENT, ACC_TOL, REPEAT_TOL = 0.99, 0.005, 1e-6
# R1's verified files (manifest of "Predictions of runs R1 and R2", r1/caches/)
R1_FILES = {
    "har__lgbm.npz": ("90cc305341da7506e4e1d9b1db41101cfb08ce6dbf6675254c1b410f02318906", 337614),
    "har__mlp.npz": ("201faa7b4cd94c7ceab63b4ad1720c5314ff9b146cb75d91b21c8801913eb856", 337474),
    "har__xgb.npz": ("0a1c1a6759195b9082729a2669e3a2eb014eeef40a0449ed592d27a281496854", 337434),
    "isolet__lgbm.npz": ("a7d41cbf86c8acb23744823f2267f67ef90a0e7a2d71a8ed8100a35b79a38346", 891446),
    "isolet__mlp.npz": ("577b7e1e14d7e9c88e157a1f3309a3063cde9678f19a482f984f58ad43f9b31d", 891306),
    "isolet__xgb.npz": ("e5e38ee5a7691039367272d5fac64446771decc82d01a0edc4e2debe06f2ea1d", 891266),
    "shoppers__lgbm.npz": ("00756a39d6e9fe63d84d094c6022b8d700f604f3d6cab5446bb90820a9f81d47", 194714),
    "shoppers__mlp.npz": ("33a94a031c22e822afa6d2422c35f519292b31f451c7f9dc6bb95cd4e7a2198f", 194574),
    "shoppers__xgb.npz": ("7cf772270da1c5c63da2691c9059fec6ef793123e4aece5f6d467f15814f36ca", 194518),
    "features_har.npz": ("b5fe3c32eb48e0c20c0436eed81e66d84d1487de3e8eecb784ec6a6314ea32e8", 11700128),
    "features_isolet.npz": ("78f593d55f24ad0f83820885e5cd1c257af5f3336fba7662d5419414153ca6ed", 8547972),
    "features_shoppers.npz": ("c7e64dfd4661957b7a46230b7ad402fdaf9d79bc02035e5e6266624f6acf4e15", 1914828),
}


def cache_name(model: str, seed: int) -> str:
    """R1's names stay the seed-0 caches; R1b's are catboost (seed 0) and <model>_s<seed>."""
    return model if seed == 0 else f"{model}_s{seed}"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def versions() -> dict:
    out = btc.versions()
    try:
        out["catboost"] = __import__("catboost").__version__
    except Exception:  # noqa: BLE001
        out["catboost"] = None
    out["cpus"] = os.cpu_count()
    return out


def fit_catboost(s: dt.TabularSplit, seed: int, threads: int, fast: bool):
    from catboost import CatBoostClassifier
    hp = {**CATBOOST, **(FAST_CATBOOST if fast else {})}
    clf = CatBoostClassifier(**hp, loss_function="MultiClass" if s.n_classes > 2 else "Logloss", random_seed=seed,
                             thread_count=threads, verbose=False, allow_writing_files=False)
    clf.fit(s.X_train, s.y_train, eval_set=(s.X_val, s.y_val))
    return clf.predict_proba, {"hparams": hp, "best_iteration": int(clf.get_best_iteration()),
                               "tree_count": int(clf.tree_count_), "thread_count": threads}


def train(model: str, s: dt.TabularSplit, seed: int, threads: int, fast: bool) -> tuple[dict, dict, float]:
    t = time.time()
    if model == "catboost":
        predict, info = fit_catboost(s, seed, threads, fast)
    else:
        predict, info = btc.fit_predict(model, s, seed, -1, fast)          # R1's code and hyperparameters
    probs = {k: np.asarray(predict(X), dtype=np.float64)
             for k, X in (("val", s.X_val), ("holdout", s.X_hold), ("target", s.X_target))}
    return probs, info, round(time.time() - t, 1)


def compare(p: dict, q: dict, ys: dict) -> dict:
    """Agreement of two models' predictions on holdout and target."""
    out = {}
    for k in ("holdout", "target"):
        a, b = p[k].argmax(1), q[k].argmax(1)
        out[f"agreement_{k}"] = float(np.mean(a == b))
        out[f"acc_diff_{k}"] = float(np.mean(a == ys[k]) - np.mean(b == ys[k]))
        out[f"max_abs_prob_diff_{k}"] = float(np.abs(p[k] - q[k]).max())
    out["identical"] = all(np.array_equal(p[k], q[k]) for k in ("val", "holdout", "target"))
    return out


def same_data(s: dt.TabularSplit, feat: dict, r1: dict) -> dict:
    """R1b's data versus R1's feature file and caches, element by element."""
    eq = {"X_holdout": np.array_equal(s.X_hold, feat["X_holdout"]), "y_holdout": np.array_equal(s.y_hold, feat["y_holdout"]),
          "X_target": np.array_equal(s.X_target, feat["X_target"]), "y_target": np.array_equal(s.y_target, feat["y_target"]),
          "idx_holdout": np.array_equal(s.idx_hold, feat["idx_holdout"]),
          "idx_target": np.array_equal(s.idx_target, feat["idx_target"]),
          "y_val": all(np.array_equal(s.y_val, z["y_val"]) for z in r1.values())}
    info = {m: json.loads(str(z["meta"])).get("data_info", {}) for m, z in r1.items()}
    archive = {m: i.get("sha256") for m, i in info.items()}
    counts = {m: tuple(i.get(k) for k in ("n_train", "n_val", "n_hold", "n_target")) for m, i in info.items()}
    eq["archive_sha256"] = all(v == s.info.get("sha256") for v in archive.values())
    eq["split_sizes"] = all(v == tuple(s.info.get(k) for k in ("n_train", "n_val", "n_hold", "n_target"))
                            for v in counts.values())
    return eq


def seeds_plot(acc, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = list(dict.fromkeys(acc.dataset))
    fig, axes = plt.subplots(1, len(ds), figsize=(5 * len(ds), 3.8), squeeze=False)
    cols = {"xgb": "#2b6cb0", "lgbm": "#2f855a", "mlp": "#b7791f", "catboost": "#c53030"}
    for ax, d in zip(axes[0], ds):
        g = acc[acc.dataset == d]
        for j, m in enumerate(BASE_MODELS):
            gm = g[g.base_model == m]
            x = np.full(len(gm), j) + (gm.seed.to_numpy() - 1) * 0.12
            ax.scatter(x, gm.holdout_acc * 100, color=cols[m], marker="o", s=30)
            ax.scatter(x, gm.target_acc * 100, color=cols[m], marker="v", s=30)
        ax.set_xticks(range(len(BASE_MODELS)), BASE_MODELS)
        ax.set_title(f"{d}: holdout (circles) and target (triangles)")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.25)
    fig.suptitle("R1b: accuracy of each model for training seeds 0, 1, 2 (left to right)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(args, rows, controls, repeats, distinct, identity, ref_rows, problems, vers, t0) -> int:
    import pandas as pd
    rep = Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})
    check("R1's caches and feature files equal their verified SHA-256", all(r["ok"] for r in ref_rows),
          f"{sum(r['ok'] for r in ref_rows)} of {len(ref_rows)} files" +
          "".join(f"; {r['file']} {r['detail']}" for r in ref_rows if not r["ok"]))
    want = {k: vers.get(k) for k in R1_VERSIONS}
    check("library versions equal R1's (numpy, scikit-learn, XGBoost, LightGBM)", want == R1_VERSIONS,
          f"{want}; R1 {R1_VERSIONS}; CatBoost {vers.get('catboost')}")
    for d, eq in identity.items():
        check(f"{d}: same archive, splits and data as R1", all(eq.values()),
              ", ".join(f"{k} {'equal' if v else 'DIFFERS'}" for k, v in eq.items()))
    for c in controls:
        ok = all(c[f"agreement_{k}"] >= MIN_AGREEMENT and abs(c[f"acc_diff_{k}"]) <= ACC_TOL for k in ("holdout", "target"))
        check(f"{c['dataset']}/{c['model']}: seed 0 trained again agrees with R1", ok,
              f"agreement {c['agreement_holdout']:.4f} / {c['agreement_target']:.4f} (holdout / target), accuracy "
              f"{c['acc_diff_holdout'] * 100:+.2f} / {c['acc_diff_target'] * 100:+.2f} points, max |prob diff| "
              f"{max(c['max_abs_prob_diff_holdout'], c['max_abs_prob_diff_target']):.2e}, "
              f"{'identical' if c['identical'] else 'not identical'}")
    for r in repeats:
        mx = max(r["max_abs_prob_diff_holdout"], r["max_abs_prob_diff_target"])
        check(f"{r['dataset']}/catboost: the same seed twice gives the same predictions", mx <= REPEAT_TOL,
              f"max |prob diff| {mx:.2e}, {'identical' if r['identical'] else 'not identical'}")
    for r in distinct:
        check(f"{r['dataset']}/{r['model']}: seeds 0, 1 and 2 give different models", r["distinct"],
              f"min max |prob diff| between seeds {r['min_diff']:.2e}")
    done = {(r["dataset"], r["model"]) for r in rows}
    want_files = {(d, cache_name(m, s)) for d in args.datasets for m in BASE_MODELS for s in SEEDS
                  if not (s == 0 and m != "catboost")}
    missing = sorted(want_files - done)
    check("every new cache written (probabilities valid)", not missing,
          f"{len(done & want_files)} of {len(want_files)}" + (f"; missing {missing[:6]}" if missing else ""))
    for p in problems:
        check("run problem", False, p)

    acc = pd.DataFrame(rows)
    acc.to_csv(rep / "accuracy.csv", index=False)
    pd.DataFrame(controls).to_csv(rep / "control.csv", index=False)
    pd.DataFrame(repeats).to_csv(rep / "catboost_repeat.csv", index=False)
    pd.DataFrame(checks).to_csv(rep / "checks.csv", index=False)
    pd.DataFrame(ref_rows).to_csv(rep / "r1_reference.csv", index=False)
    cache_dir = Path(args.cache_dir)
    man = [{"path": f"caches/{d}__{m}.npz", "bytes": (cache_dir / f"{d}__{m}.npz").stat().st_size,
            "sha256": sha256_file(cache_dir / f"{d}__{m}.npz")} for d, m in sorted(done & want_files)]
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(rep / "manifest.csv", index=False)
    (rep / "config.json").write_text(json.dumps({
        "datasets": list(args.datasets), "seeds": SEEDS, "split_seed": SPLIT_SEED, "base_models": BASE_MODELS,
        "hparams": {**btc.HPARAMS, "catboost": CATBOOST}, "r1_versions": R1_VERSIONS, "versions": vers,
        "min_agreement": MIN_AGREEMENT, "acc_tol": ACC_TOL, "repeat_tol": REPEAT_TOL, "fast": args.fast,
        "runtime_min": round((time.time() - t0) / 60, 1)}, indent=1, default=str))
    if not acc.empty:
        try:
            seeds_plot(acc, rep / "seeds.png")
        except Exception as e:  # noqa: BLE001 - a convenience
            print("plot failed:", repr(e))

    import pandas as pd  # noqa: F811
    pd.set_option("display.width", 200)
    lines = ["===== TABULAR SEEDS RESULTS =====",
             f"R1b | runtime {(time.time() - t0) / 60:.0f} min | CPUs {vers.get('cpus')} | " +
             " | ".join(f"{k} {vers.get(k)}" for k in ("numpy", "sklearn", "xgboost", "lightgbm", "catboost"))]
    if not acc.empty:
        t = acc.pivot_table(index=["dataset", "base_model"], columns="seed", values=["holdout_acc", "target_acc"])
        lines += ["", "ACCURACY (seed 0 of xgb, lgbm and mlp is R1's own cache)", (t * 100).round(2).to_string()]
    if controls:
        c = pd.DataFrame(controls)[["dataset", "model", "agreement_holdout", "agreement_target", "acc_diff_holdout",
                                    "acc_diff_target", "max_abs_prob_diff_holdout", "max_abs_prob_diff_target",
                                    "identical"]]
        lines += ["", "CONTROL: R1's models trained again with seed 0", c.to_string(index=False)]
    lines += ["", "CHECKS"] + [f"  {r['result']:<5} {r['check']}: {r['detail']}" for r in checks]
    lines += [f"files written: {len(man)} ({sum(r['bytes'] for r in man) / 1e6:.1f} MB), SHA-256 in manifest.csv",
              "===== END TABULAR SEEDS RESULTS ====="]
    text = "\n".join(lines)
    (rep / "summary.txt").write_text(text + "\n")
    print(text, flush=True)
    bad = [r["check"] for r in checks if r["result"] != "ok"]
    if bad:
        print("RUN NOT COMPLETE: " + "; ".join(bad[:8]), flush=True)
        return 1
    return 0


def metric_row(d, name, base, seed, probs, ys, info, secs, source):
    m = {k: btc.summarize(probs[k], ys[k]) for k in probs}
    return {"dataset": d, "model": name, "base_model": base, "seed": seed, "source": source,
            "val_acc": m["val"]["acc"], "holdout_acc": m["holdout"]["acc"], "target_acc": m["target"]["acc"],
            "holdout_nll": m["holdout"]["nll"], "target_nll": m["target"]["nll"],
            "best_iteration": info.get("best_iteration", info.get("epochs_run")), "fit_seconds": secs}, m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--r1-dir", required=True, help="folder with R1's caches (r1/caches)")
    ap.add_argument("--cache-dir", default="caches")
    ap.add_argument("--report-dir", default="results/tabular_seeds")
    ap.add_argument("--datasets", nargs="+", default=list(dt.DATASETS), choices=dt.DATASETS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)                 # tests only
    ap.add_argument("--no-strict", action="store_true", help=argparse.SUPPRESS)            # tests only
    ap.add_argument("--reference-json", default=None, help=argparse.SUPPRESS)              # tests: R1 pins
    ap.add_argument("--versions-json", default=None, help=argparse.SUPPRESS)               # tests: R1 versions
    args = ap.parse_args(argv)
    t0 = time.time()
    vers = versions()
    print("versions:", json.dumps(vers), flush=True)
    pins = dict(R1_FILES)
    if args.reference_json:
        pins = {k: tuple(v) for k, v in json.loads(Path(args.reference_json).read_text()).items()}
    if args.versions_json:
        R1_VERSIONS.update(json.loads(Path(args.versions_json).read_text()))
    r1 = Path(args.r1_dir)
    ref_rows = []
    for f, (sha, nbytes) in pins.items():
        ds = f[len("features_"):-len(".npz")] if f.startswith("features_") else f.split("__")[0]
        if ds not in args.datasets:                     # caches and feature files of the chosen datasets
            continue
        p = r1 / f
        if not p.exists():
            ref_rows.append({"file": f, "ok": False, "detail": "not found"})
            continue
        got = sha256_file(p)
        ok = got == sha and p.stat().st_size == nbytes
        ref_rows.append({"file": f, "ok": ok, "detail": f"{got[:16]}... {'matches' if ok else 'DIFFERS'}"})
    if not all(r["ok"] for r in ref_rows):
        return report(args, [], [], [], [], {}, ref_rows, ["R1 reference files missing or different: nothing was "
                                                           "trained"], vers, t0)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = Path(args.report_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    rows, controls, repeats, distinct, identity, problems = [], [], [], [], {}, []
    for d in args.datasets:
        part = parts / f"{d}.json"
        names = [cache_name(m, s) for m in BASE_MODELS for s in SEEDS if not (s == 0 and m != "catboost")]
        if part.exists() and all((cache_dir / f"{d}__{n}.npz").exists() for n in names):
            saved = json.loads(part.read_text())
            rows += saved["rows"]
            controls += saved["controls"]
            repeats += saved["repeats"]
            distinct += saved["distinct"]
            identity[d] = saved["identity"]
            print(f"[{d}] done already - skipping", flush=True)
            continue
        print(f"[{d}] loading data (split seed {SPLIT_SEED}) ...", flush=True)
        s = dt.load(d, args.raw_dir, seed=SPLIT_SEED, strict=not args.no_strict)
        print(f"[{d}] train {s.info['n_train']}  val {s.info['n_val']}  holdout {s.info['n_hold']}  "
              f"target {s.info['n_target']}  features {s.info['n_features']}  classes {s.n_classes}", flush=True)
        feat = dict(np.load(r1 / f"features_{d}.npz"))
        r1c = {m: np.load(r1 / f"{d}__{m}.npz") for m in ("xgb", "lgbm", "mlp")}
        identity[d] = same_data(s, feat, r1c)
        if not all(identity[d].values()):
            problems.append(f"{d}: data differ from R1: not trained")
            continue
        ys = {"val": s.y_val, "holdout": s.y_hold, "target": s.y_target}
        d_rows, d_controls, d_repeats, d_distinct = [], [], [], []
        by_seed = {}
        for m in BASE_MODELS:
            for seed in SEEDS:
                if (time.time() - t0) / 3600 > args.time_budget_h:
                    problems.append(f"time budget reached before {d}/{m} seed {seed}")
                    return report(args, rows + d_rows, controls + d_controls, repeats + d_repeats,
                                  distinct + d_distinct, identity, ref_rows, problems, vers, t0)
                probs, info, secs = train(m, s, seed, args.threads, args.fast)
                by_seed[(m, seed)] = probs
                name = cache_name(m, seed)
                if seed == 0 and m != "catboost":                  # control against R1's own cache
                    z = r1c[m]
                    ref = {k: z[f"probs_{k}"] for k in ("val", "holdout", "target")}
                    d_controls.append({"dataset": d, "model": m, **compare(probs, ref, ys), "fit_seconds": secs})
                    row, _ = metric_row(d, name, m, seed, ref, ys, json.loads(str(z["meta"]))["fit"],
                                        json.loads(str(z["meta"]))["fit_seconds"], "R1")
                    d_rows.append(row)
                    print(f"[{d}/{m} seed 0] control vs R1: agreement {d_controls[-1]['agreement_holdout']:.4f} / "
                          f"{d_controls[-1]['agreement_target']:.4f}, identical {d_controls[-1]['identical']} "
                          f"({secs}s)", flush=True)
                    continue
                if m == "catboost" and seed == 0:                  # repeatability: the same seed again
                    again, _, _ = train(m, s, seed, args.threads, args.fast)
                    d_repeats.append({"dataset": d, **compare(probs, again, ys)})
                row, metrics = metric_row(d, name, m, seed, probs, ys, info, secs, "R1b")
                meta = {"dataset": d, "model": name, "base_model": m, "seed": seed, "split_seed": SPLIT_SEED,
                        "run": "R1b", "class_names": s.class_names, "metrics": metrics, "fit": info,
                        "fit_seconds": secs, "data_info": s.info, "versions": vers, "fast_mode": args.fast}
                cp.save_cache(cache_dir / f"{d}__{name}.npz", meta, probs_val=probs["val"], y_val=ys["val"],
                              probs_holdout=probs["holdout"], y_holdout=ys["holdout"],
                              probs_target=probs["target"], y_target=ys["target"])
                d_rows.append(row)
                print(f"[{d}/{name}] holdout acc {row['holdout_acc']:.3f}  target acc {row['target_acc']:.3f}  "
                      f"({secs}s)", flush=True)
            diffs = [float(np.abs(by_seed[(m, a)]["target"] - by_seed[(m, b)]["target"]).max())
                     for a, b in ((0, 1), (0, 2), (1, 2))]
            d_distinct.append({"dataset": d, "model": m, "min_diff": min(diffs), "distinct": min(diffs) > 0})
        part.write_text(json.dumps({"rows": d_rows, "controls": d_controls, "repeats": d_repeats,
                                    "distinct": d_distinct, "identity": identity[d]}, default=bool))
        rows, controls, repeats, distinct = rows + d_rows, controls + d_controls, repeats + d_repeats, distinct + d_distinct
    return report(args, rows, controls, repeats, distinct, identity, ref_rows, problems, vers, t0)


if __name__ == "__main__":
    sys.exit(main())
