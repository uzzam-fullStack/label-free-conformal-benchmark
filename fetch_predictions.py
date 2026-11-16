"""fetch_predictions.py - Copy the verified predictions of runs R1 and R2 into one place.

Runs R1 (tabular models) and R2 (image models) ran as versions of one notebook, so the newest
version of that notebook no longer carries their prediction files. This script reads files from
the earlier versions of that notebook and keeps, for each run, the version whose predictions
reproduce the verified accuracies exactly:
  R1: holdout and target accuracy of the 9 tabular models (results/e1/model_accuracy.csv)
  R2: top-1 accuracy of the 4 image models on the 5 image sets (results/r2_accuracy.csv)
It copies the prediction files to
    <out>/r1/caches/       tabular prediction caches and features
    <out>/r1/results/      E1 tabular summary and model accuracy of run R1
    <out>/r2/caches/       image prediction caches (rebuilt from the raw logits if absent)
    <out>/r2/raw_logits/   1000-class image logits
    <out>/r2/results/      E1/E3 image summaries and top-1 accuracy of run R2
and writes a SHA-256 manifest of every copied file.

Two ways to read a version (--mode):
  http    Kaggle API download of single files of any version (kagglehub; needs a Kaggle API
          token in the environment: KAGGLE_API_TOKEN, or KAGGLE_USERNAME + KAGGLE_KEY)
  attach  attach each version to the running Kaggle notebook (interactive sessions only; one
          version of a notebook at a time)

    python fetch_predictions.py --source <owner>/<notebook> --mode http --out-dir . --report-dir results/predictions
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cpshift as cp

# verified values: R1 from results/e1/model_accuracy.csv, R2 from results/r2_accuracy.csv
R1_ACC = {("har", "lgbm"): (0.940990990990991, 0.9009161859518154),
          ("har", "mlp"): (0.9333333333333333, 0.9161859518154055),
          ("har", "xgb"): (0.9445945945945946, 0.9110960298608755),
          ("isolet", "lgbm"): (0.9401709401709402, 0.9422706863373957),
          ("isolet", "mlp"): (0.9428418803418803, 0.9486850545221296),
          ("isolet", "xgb"): (0.9465811965811965, 0.9422706863373957),
          ("shoppers", "lgbm"): (0.9219982471516214, 0.8438095238095238),
          ("shoppers", "mlp"): (0.9163014899211218, 0.8378835978835979),
          ("shoppers", "xgb"): (0.9202453987730062, 0.8429629629629629)}
R2_TOP1 = {("imagenet_a", "clip_vit_b16"): 49.906666666666666, ("imagenet_a", "convnext_tiny"): 22.786666666666665,
           ("imagenet_a", "resnet50"): 0.02666666666666667, ("imagenet_a", "vit_b_16"): 20.76,
           ("imagenet_r", "clip_vit_b16"): 77.68333333333334, ("imagenet_r", "convnext_tiny"): 45.06666666666666,
           ("imagenet_r", "resnet50"): 36.16, ("imagenet_r", "vit_b_16"): 44.07,
           ("imagenet_sketch", "clip_vit_b16"): 48.242252746173044,
           ("imagenet_sketch", "convnext_tiny"): 30.7728585745446,
           ("imagenet_sketch", "resnet50"): 24.085755271276703, ("imagenet_sketch", "vit_b_16"): 29.405175971231508,
           ("imagenet_v2", "clip_vit_b16"): 61.970000000000006, ("imagenet_v2", "convnext_tiny"): 71.48,
           ("imagenet_v2", "resnet50"): 63.2, ("imagenet_v2", "vit_b_16"): 69.57,
           ("imagenet_val", "clip_vit_b16"): 68.34, ("imagenet_val", "convnext_tiny"): 82.514,
           ("imagenet_val", "resnet50"): 76.144, ("imagenet_val", "vit_b_16"): 81.066}
IMAGE_MODELS = ("resnet50", "vit_b_16", "convnext_tiny", "clip_vit_b16")
IMAGE_TASKS = ("imagenet", "imagenet-r", "imagenet-a")
TABULAR_SETS = ("har", "isolet", "shoppers")
TOL = {"r1": 1e-12, "r2": 1e-9}
PROBE = {"r1": "caches/har__xgb.npz", "r2": "raw_logits/imagenet_a__resnet50.npz"}


def files_needed(run: str):
    """(required, optional) relative paths copied for a run."""
    if run == "r1":
        req = [f"caches/{d}__{m}.npz" for d, m in R1_ACC] + [f"caches/features_{d}.npz" for d in TABULAR_SETS]
        return req, ["results/e1/e1_summary.csv", "results/e1/model_accuracy.csv"]
    req = [f"raw_logits/{d}__{m}.npz" for d, m in R2_TOP1]
    opt = [f"caches/{t}__{m}.npz" for t in IMAGE_TASKS for m in IMAGE_MODELS]
    return req, opt + ["results/e1_images/e1_summary.csv", "results/e3_images/e3_summary.csv", "results/r2_accuracy.csv"]


# ------------------------------------------------------------------------- sources
@contextlib.contextmanager
def time_limit(seconds: int, what: str):
    def _alarm(*_):
        raise TimeoutError(f"{what} took longer than {seconds}s")
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


class FolderSource:
    """Versions as folders: attach(version) -> folder (Kaggle attach, or test folders)."""
    temporary = False

    def __init__(self, attach):
        self.attach, self.dirs = attach, {}

    def get(self, version: int, rel: str) -> Path:
        if version not in self.dirs:
            self.dirs[version] = Path(self.attach(version))
        p = self.dirs[version] / rel
        if not p.exists():
            raise FileNotFoundError(f"no {rel}")
        return p


def kaggle_attach(source: str, version: int, timeout_s: int = 900) -> Path:
    """Attach one version of a notebook's output in the running (interactive) Kaggle notebook."""
    import kagglehub
    with time_limit(timeout_s, f"attaching version {version}"):
        return Path(kagglehub.notebook_output_download(f"{source}/versions/{version}"))


class HttpSource:
    """Single files of any version through the Kaggle API (kagglehub, Kaggle cache bypassed)."""
    temporary = True                                         # downloads may be deleted once copied

    def __init__(self, source: str, timeout_s: int = 1800):
        self.source, self.timeout_s = source, timeout_s
        os.environ["DISABLE_KAGGLE_CACHE"] = "1"             # use the API, not the notebook attach

    def get(self, version: int, rel: str) -> Path:
        import kagglehub
        with time_limit(self.timeout_s, f"downloading {rel} of version {version}"):
            return Path(kagglehub.notebook_output_download(f"{self.source}/versions/{version}", path=rel))


# ------------------------------------------------------------------------- matching
def top1(logits, labels, subset) -> float:
    """Top-1 accuracy (%) exactly as run R2 computed it (build_image_cache.top1)."""
    sub = np.asarray(subset)
    pred = sub[np.argmax(logits[:, sub].astype(np.float32), axis=1)]
    return float(np.mean(pred == labels) * 100)


def check_run(src, version: int, run: str, expected: dict):
    """(ok, max |diff|) of the version's predictions against the verified accuracies."""
    worst = 0.0
    if run == "r1":
        for (d, m), (acc_h, acc_t) in expected.items():
            c = cp.load_cache(src.get(version, f"caches/{d}__{m}.npz"))
            worst = max(worst, abs(float(np.mean(c["probs_holdout"].argmax(1) == c["y_holdout"])) - acc_h),
                        abs(float(np.mean(c["probs_target"].argmax(1) == c["y_target"])) - acc_t))
    else:
        for (d, m), acc in expected.items():
            z = np.load(src.get(version, f"raw_logits/{d}__{m}.npz"))
            worst = max(worst, abs(top1(z["logits"], z["labels"], z["subset"]) - acc))
    return worst <= TOL[run], worst


def short(e: Exception) -> str:
    return f"{type(e).__name__}: {' '.join(str(e).split())[:300]}"


def scan(src, max_version=25, expected=None, log=print):
    """Look at versions 1, 2, ... until both runs are found. Returns ({run: version}, rows)."""
    expected = expected or {"r1": R1_ACC, "r2": R2_TOP1}
    found, rows, reasons = {"r1": None, "r2": None}, [], set()
    for v in range(1, max_version + 1):
        if found["r1"] and found["r2"]:
            break
        row = {"version": v}
        for run in ("r1", "r2"):
            if found[run]:
                row[run] = "-"
                continue
            try:
                src.get(v, PROBE[run])
            except Exception as e:                           # no such version, or no such file in it
                row[run] = "absent"
                msg = short(e)
                if msg not in reasons and len(reasons) < 5:
                    reasons.add(msg)
                    log(f"    (version {v}, {run.upper()}: {msg})")
                continue
            try:
                ok, diff = check_run(src, v, run, expected[run])
            except Exception as e:
                row[run] = f"incomplete ({short(e)})"
                continue
            row[run] = f"{'MATCH' if ok else 'different'} (max |diff| {diff:.2g})"
            if ok:
                found[run] = v
        rows.append(row)
        log(f"  version {v}: R1 {row['r1']} | R2 {row['r2']}")
    return found, rows


# ------------------------------------------------------------------------- copying
def sha256(path: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def copy_run(src, version: int, run: str, out: Path, manifest: list, log=print) -> list:
    """Copy a run's files; returns the optional files that were not found."""
    req, opt = files_needed(run)
    missing = []
    for rel in req + opt:
        try:
            p = src.get(version, rel)
        except Exception as e:
            if rel in req:
                raise FileNotFoundError(f"{run.upper()} version {version}: required file {rel} missing ({short(e)})")
            missing.append(rel)
            continue
        q = out / run / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, q)
        digest = sha256(q)
        if digest != sha256(p):
            raise OSError(f"copy of {rel} does not match its source")
        manifest.append({"run": run.upper(), "source_version": version, "path": f"{run}/{rel}",
                         "bytes": q.stat().st_size, "sha256": digest})
        if src.temporary:
            with contextlib.suppress(OSError):
                p.unlink()
    log(f"  {run.upper()}: copied {len(req) + len(opt) - len(missing)} files from version {version}"
        + (f"; not in that version: {missing}" if missing else ""))
    return missing


def main(argv=None, src=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="<owner>/<notebook> whose versions ran R1 and R2")
    ap.add_argument("--mode", choices=["http", "attach"], default="http")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default="results/predictions")
    ap.add_argument("--max-version", type=int, default=25)
    ap.add_argument("--expected-json", default="", help=argparse.SUPPRESS)   # synthetic tests only
    args = ap.parse_args(argv)
    global R1_ACC, R2_TOP1
    if args.expected_json:
        e = json.loads(Path(args.expected_json).read_text())
        R1_ACC = {(d, m): (h, t) for d, m, h, t in e["r1"]}
        R2_TOP1 = {(d, m): a for d, m, a in e["r2"]}

    t0 = time.time()
    out, rep = Path(args.out_dir), Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    if src is None:
        src = HttpSource(args.source) if args.mode == "http" else FolderSource(lambda v: kaggle_attach(args.source, v))
    print(f"scanning versions of {args.source} (mode {args.mode}) ...", flush=True)
    found, rows = scan(src, args.max_version, {"r1": R1_ACC, "r2": R2_TOP1})
    pd.DataFrame(rows).to_csv(rep / "versions_scanned.csv", index=False)
    if not (found["r1"] and found["r2"]):
        print("not found:", [k.upper() for k, v in found.items() if not v])
        return 1

    manifest, missing = [], {}
    for run in ("r1", "r2"):
        missing[run] = copy_run(src, found[run], run, out, manifest)
    have = {f"{t}__{m}.npz" for t in IMAGE_TASKS for m in IMAGE_MODELS}
    if not have <= {p.name for p in (out / "r2" / "caches").glob("*.npz")}:
        import build_image_cache as bic
        print("  image caches incomplete in the R2 version; rebuilding them from the raw logits")
        manifest = [r for r in manifest if not r["path"].startswith("r2/caches/")]
        bic.build_task_caches(out / "r2" / "raw_logits", out / "r2" / "caches", IMAGE_MODELS)
        for p in sorted((out / "r2" / "caches").glob("*.npz")):
            manifest.append({"run": "R2 (rebuilt from raw logits)", "source_version": found["r2"],
                             "path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    # the copies themselves must reproduce the verified accuracies
    ok1, diff1 = check_run(FolderSource(lambda v: out / "r1"), 0, "r1", R1_ACC)
    ok2, diff2 = check_run(FolderSource(lambda v: out / "r2"), 0, "r2", R2_TOP1)
    if not (ok1 and ok2):
        print("copied predictions do not reproduce the verified accuracies")
        return 1
    man = pd.DataFrame(manifest)
    man.to_csv(rep / "manifest.csv", index=False)
    (rep / "fetch_config.json").write_text(json.dumps({**{k: v for k, v in vars(args).items() if k != "expected_json"},
                                                       "r1_version": found["r1"], "r2_version": found["r2"]}, indent=2))
    L = ["===== PREDICTIONS RESULTS =====",
         f"source notebook {args.source} | mode {args.mode} | versions looked at {len(rows)} | {time.time() - t0:.0f}s",
         f"R1 = version {found['r1']}: 9 tabular models reproduce the verified holdout and target accuracy "
         f"(max |diff| {diff1:.1g})",
         f"R2 = version {found['r2']}: 4 image models x 5 image sets reproduce the verified top-1 accuracy "
         f"(max |diff| {diff2:.1g})",
         "copied (every file re-hashed after copying; SHA-256 in manifest.csv):"]
    for folder in ("r1/caches", "r1/results", "r2/raw_logits", "r2/caches", "r2/results"):
        sel = man[man.path.str.startswith(folder + "/")]
        L.append(f"  {folder:14s} {len(sel):3d} files  {sel.bytes.sum() / 1e6:8.1f} MB")
    for run, m in missing.items():
        if m:
            L.append(f"  not in the {run.upper()} version: {', '.join(m)}")
    L.append("===== END PREDICTIONS RESULTS =====")
    text = "\n".join(L)
    (rep / "predictions_summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
