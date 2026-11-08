"""build_tabular_cache.py - run R1: train the tabular models once and cache their predictions.

For every dataset x model this writes  <cache_dir>/<dataset>__<model>.npz  following the
cache schema in cpshift.py (probs/labels for val, holdout and target, plus a JSON meta
block), and once per dataset  <cache_dir>/features_<dataset>.npz  with the holdout and
target features that the weighting-based methods need later.

Models use fixed hyperparameters chosen before seeing any results; the holdout and
target sets are never used for fitting, early stopping or tuning.

    python build_tabular_cache.py --raw-dir data/raw --cache-dir caches
Existing cache files are skipped, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

# LightGBM >= 4.6 with scikit-learn >= 1.6 warns on every predict with numpy input although
# fit also used numpy input; the warning does not affect predictions.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import cpshift as cp
import data_tabular as dt

MODELS = ("xgb", "lgbm", "mlp")
HPARAMS = {
    "xgb": dict(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", early_stopping_rounds=50),
    "lgbm": dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, deterministic=True, force_row_wise=True, early_stopping_rounds=50),
    "mlp": dict(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
                max_epochs=200, patience=10),
}
FAST = {"xgb": dict(n_estimators=40), "lgbm": dict(n_estimators=40), "mlp": dict(max_epochs=15)}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "xgboost", "lightgbm"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def fit_predict(model: str, s: dt.TabularSplit, seed: int, n_jobs: int, fast: bool):
    """Returns (predict_proba function, info dict)."""
    hp = {**HPARAMS[model], **(FAST[model] if fast else {})}
    K = s.n_classes
    if model == "xgb":
        import xgboost as xgb
        clf = xgb.XGBClassifier(**hp, eval_metric="mlogloss" if K > 2 else "logloss",
                                random_state=seed, n_jobs=n_jobs)
        clf.fit(s.X_train, s.y_train, eval_set=[(s.X_val, s.y_val)], verbose=False)
        return clf.predict_proba, {"hparams": hp, "best_iteration": int(clf.best_iteration)}
    if model == "lgbm":
        import lightgbm as lgb
        hp = dict(hp)
        es = hp.pop("early_stopping_rounds")
        clf = lgb.LGBMClassifier(**hp, random_state=seed, n_jobs=n_jobs, verbose=-1)
        clf.fit(s.X_train, s.y_train, eval_set=[(s.X_val, s.y_val)],
                callbacks=[lgb.early_stopping(es, verbose=False)])
        return clf.predict_proba, {"hparams": hp | {"early_stopping_rounds": es},
                                   "best_iteration": int(clf.best_iteration_ or hp["n_estimators"])}
    if model == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(s.X_train)
        Xtr, Xva = scaler.transform(s.X_train), scaler.transform(s.X_val)
        clf = MLPClassifier(hidden_layer_sizes=hp["hidden_layer_sizes"], alpha=hp["alpha"],
                            batch_size=hp["batch_size"], learning_rate_init=hp["learning_rate_init"],
                            random_state=seed)
        classes = np.arange(K)
        best, best_loss, bad, epoch = None, np.inf, 0, 0
        for epoch in range(1, hp["max_epochs"] + 1):        # one partial_fit call = one epoch
            clf.partial_fit(Xtr, s.y_train, classes=classes)
            loss = log_loss(s.y_val, clf.predict_proba(Xva), labels=classes)
            if loss < best_loss - 1e-4:
                best, best_loss, bad = copy.deepcopy(clf), loss, 0
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
        return (lambda X: best.predict_proba(scaler.transform(X))), \
            {"hparams": hp, "epochs_run": epoch, "best_val_logloss": float(best_loss)}
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def summarize(p: np.ndarray, y: np.ndarray) -> dict:
    p = cp.check_probs(p)
    return {"acc": float(np.mean(p.argmax(1) == y)),
            "nll": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--cache-dir", default="caches")
    ap.add_argument("--datasets", nargs="+", default=list(dt.DATASETS), choices=dt.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-budget-h", type=float, default=7.5, help="stop starting new jobs after this")
    ap.add_argument("--fast", action="store_true", help="tiny models; smoke tests only")
    ap.add_argument("--no-strict", action="store_true", help=argparse.SUPPRESS)  # synthetic tests only
    args = ap.parse_args(argv)

    t0, cache_dir = time.time(), Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    vers = versions()
    print("versions:", json.dumps(vers))
    for name in args.datasets:
        todo = [m for m in args.models if args.overwrite or not (cache_dir / f"{name}__{m}.npz").exists()]
        feat_path = cache_dir / f"features_{name}.npz"
        if not todo and feat_path.exists():
            print(f"[{name}] all caches present - skipping")
            continue
        print(f"[{name}] loading data ...")
        s = dt.load(name, args.raw_dir, seed=args.seed, strict=not args.no_strict)
        print(f"[{name}] train {s.info['n_train']}  val {s.info['n_val']}  holdout {s.info['n_hold']}  "
              f"target {s.info['n_target']}  features {s.info['n_features']}  classes {s.n_classes}")
        if args.overwrite or not feat_path.exists():
            cp.save_cache(feat_path, {"dataset": name, "seed": args.seed, "data_info": s.info,
                                      "feature_names": s.feature_names, "class_names": s.class_names},
                          X_holdout=s.X_hold, y_holdout=s.y_hold, X_target=s.X_target, y_target=s.y_target,
                          idx_holdout=s.idx_hold, idx_target=s.idx_target)
        for model in todo:
            if (time.time() - t0) / 3600 > args.time_budget_h:
                print(f"time budget reached - stopping before {name}/{model}; re-run to continue")
                return 0
            t1 = time.time()
            predict, fit_info = fit_predict(model, s, args.seed, args.n_jobs, args.fast)
            probs = {k: np.asarray(predict(X), dtype=np.float64)
                     for k, X in (("val", s.X_val), ("holdout", s.X_hold), ("target", s.X_target))}
            ys = {"val": s.y_val, "holdout": s.y_hold, "target": s.y_target}
            metrics = {k: summarize(probs[k], ys[k]) for k in probs}
            meta = {"dataset": name, "model": model, "seed": args.seed, "class_names": s.class_names,
                    "metrics": metrics, "fit": fit_info, "fit_seconds": round(time.time() - t1, 1),
                    "data_info": s.info, "versions": vers, "fast_mode": args.fast}
            cp.save_cache(cache_dir / f"{name}__{model}.npz", meta,
                          probs_val=probs["val"], y_val=ys["val"],
                          probs_holdout=probs["holdout"], y_holdout=ys["holdout"],
                          probs_target=probs["target"], y_target=ys["target"])
            print(f"[{name}/{model}] holdout acc {metrics['holdout']['acc']:.3f}  "
                  f"target acc {metrics['target']['acc']:.3f}  ({meta['fit_seconds']}s)")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
