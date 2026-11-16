"""make_notebooks.py - build the experiment notebooks from the tested source files, so every
notebook contains exactly the code in this repository.

    python make_notebooks.py            # writes every experiment notebook (BUILDERS at the end)
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

SRC = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

COMMON_SETUP = '''import os, sys, platform, subprocess, time, base64, shlex, zipfile
from pathlib import Path
from IPython.display import FileLink, HTML, Image, Markdown, display

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
os.chdir(WORK)
os.makedirs("results", exist_ok=True)
LOG = "results/run_log.txt"
T_START = time.time()

def run(cmd):
    """Run a shell command, stream and log its output; raise on failure."""
    with open(LOG, "a") as log:
        print("$", cmd, flush=True); log.write(f"$ {cmd}\\n")
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})   # live progress
        for line in p.stdout:
            print(line, end="", flush=True); log.write(line)
        if p.wait() != 0:
            log.write(f"FAILED with exit code {p.returncode}\\n")
            raise RuntimeError(f"command failed with exit code {p.returncode}: {cmd}")

def download_links(path, max_embed_mb=25):
    """Download links for a file in the working directory: a regular file link and, for small
    files, a self-contained link with the file embedded (works without access to the session files)."""
    size_mb = os.path.getsize(path) / 1e6
    display(FileLink(path, result_html_prefix=f"Download ({size_mb:.2f} MB): "))
    if size_mb <= max_embed_mb:
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        name = os.path.basename(path)
        display(HTML(f'<a download="{name}" href="data:application/zip;base64,{b64}">'
                     f'Download {name} (embedded copy)</a>'))

def zip_results(zip_path, folder="results", skip_suffixes=(".npy",)):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(folder).rglob("*")):
            if p.is_file() and p.suffix not in skip_suffixes:
                z.write(p)

def find_paths(pattern, roots=("/kaggle/input", "."), max_depth=6, prune=("ILSVRC",)):
    """Files matching `pattern` at most `max_depth` levels below the roots (large data folders pruned)."""
    import fnmatch
    hits = []
    for root in map(Path, roots):
        if not root.exists():
            continue
        base = len(root.resolve().parts)
        for dirpath, dirnames, filenames in os.walk(root.resolve()):
            hits += [Path(dirpath) / f for f in fnmatch.filter(filenames, pattern)]
            depth = len(Path(dirpath).parts) - base
            dirnames[:] = [] if depth >= max_depth else [d for d in dirnames if d not in prune]
    return sorted(set(hits))

print("working dir:", WORK, "| python", platform.python_version(), "| CPUs:", os.cpu_count())'''

FIND_CACHES = '''# Prediction caches from earlier runs (notebook outputs attached as input)
cache_dirs = sorted({p.parent for p in find_paths("*__*.npz") if p.parent.name == "caches"})
if not cache_dirs:
    raise FileNotFoundError("no prediction caches (caches/*__*.npz) under /kaggle/input or the working directory")
CACHE_DIR = str(cache_dirs[0])
e1_summaries = find_paths("e1_summary.csv")
E1_SUMMARY = str(e1_summaries[0]) if e1_summaries else ""
print("cache dir:", CACHE_DIR, "|", len(list(Path(CACHE_DIR).glob("*__*.npz"))), "cache files")
if len(cache_dirs) > 1:
    print("other cache dirs found (not used):", [str(c) for c in cache_dirs[1:]])
print("E1 summary:", E1_SUMMARY or "not found")'''


def writefiles(names):
    return [code(f"%%writefile {n}\n" + (SRC / n).read_text()) for n in names]


def notebook(cells):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.validate(nb)
    return nb


# ----------------------------------------------------------------------------------- E1
E1_SUMMARY_CELL = '''# Compact text summary (also saved as results/e1/e1_results_summary.txt) and results archive
fmt = lambda x: f"{x:.4f}"
L = ["===== E1 RESULTS =====",
     f"E1 results | runtime {(time.time() - T_START) / 60:.0f} min | " + ", ".join(f"{k} {v}" for k, v in VERSIONS.items() if k != "platform"),
     "Status: " + "  ".join(f"{k} {v}" for k, v in df["status"].value_counts().items()),
     "", "DATA (rows: train / val / holdout / target)"]
for d, i in data_info.items():
    L.append(f"{d}: {i['n_train']} / {i['n_val']} / {i['n_hold']} / {i['n_target']} | features {i['n_features']} | "
             f"classes {i['n_classes']} | sha256 {i['sha256'][:12]} | {i['split']}")
L += ["", "MODEL ACCURACY (holdout -> target, drop)"]
for _, r in acc.iterrows():
    L.append(f"{r.dataset:9s} {r.model:5s} {fmt(r.holdout_acc)} -> {fmt(r.target_acc)}  drop {r.acc_drop:+.4f}  ({r.fit_seconds:.0f}s)")
L += ["", "E1 COVERAGE, alpha=0.1 (mean over splits | theory | SD | theory SD | mean set size | empty sets | ties | status)"]
for _, r in df[df["alpha"] == 0.1].iterrows():
    L.append(f"{r.dataset:9s} {r.model:5s} {r.score:4s} {fmt(r.mean_cov)} | {fmt(r.theory_mean)} | {fmt(r.sd_cov)} | "
             f"{fmt(r.theory_sd)} | {r.mean_size:.3f} | {r.empty_frac:.3f} | {r.mean_ties_at_q:.1f} | {r.status}")
L += ["", "E1 alpha=0.05 and 0.2: mean coverage minus theory, in SDs of the mean (|z| > 3.8 is significant)"]
for (d, mo), g in df[df["alpha"] != 0.1].groupby(["dataset", "model"], sort=False):
    L.append(f"{d:9s} {mo:5s} " + "  ".join(f"{r.score}@{r.alpha}:{r.z_mean:+.1f}" for _, r in g.iterrows()))
bad = df[df["status"] != "PASS"]
L += ["", f"NOT PASS ({len(bad)})"] + [f"{r.dataset}/{r.model}/{r.score}/alpha={r.alpha}: {r.status} - {r.reason}"
                                      for _, r in bad.iterrows()]
L.append("===== END E1 RESULTS =====")
text = "\\n".join(L)
Path("results/e1/e1_results_summary.txt").write_text(text + "\\n")
zip_results("e1_results.zip")        # split indices (.npy) are re-creatable from the seed
print(text)
download_links("e1_results.zip")'''


def build_e1():
    cells = [
        md("""# E1: no-shift sanity check (run R1, tabular part)

Split conformal prediction on the source holdout only (no distribution shift), compared with the exact
finite-sample coverage distribution.

1. Project code and unit tests
2. Run R1: data download (ISOLET, HAR, Online Shoppers; UCI), training of XGBoost, LightGBM and an MLP, cached predictions
3. Experiment E1: 100 random calibration/test splits x 3 scores x 3 alpha levels
4. Results
5. Results summary and archive (`e1_results.zip`)

Requirements: internet access, CPU only, about 5-90 minutes. Existing cache files are skipped."""),
        code(COMMON_SETUP + '\nRAW_DIR = "/tmp/cpshift_raw"   # raw archives, kept out of the outputs\nBUILD_ARGS = ""'),
        *writefiles(["cpshift.py", "data_tabular.py", "build_tabular_cache.py", "e1_sanity.py", "test_cpshift.py"]),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")'),
        md("## 2. Run R1: download data, train models, cache predictions"),
        code('run(f"python build_tabular_cache.py --raw-dir {RAW_DIR} --cache-dir caches {BUILD_ARGS}")'),
        md("## 3. Run E1"),
        code('run("python e1_sanity.py --cache-dir caches --out-dir results/e1")'),
        md("## 4. Results"),
        code('''import pandas as pd
df = pd.read_csv("results/e1/e1_summary.csv")
print(df["status"].value_counts().to_string())
display(Markdown(open("results/e1/e1_report.md").read()))
display(Image("results/e1/e1_coverage.png"))'''),
        code('''# Model accuracy on the source holdout vs the shifted target
import json, glob, numpy as np
rows, data_info = [], {}
for f in sorted(glob.glob("caches/*__*.npz")):
    with np.load(f) as z:
        m = json.loads(str(z["meta"]))
    data_info[m["dataset"]] = m["data_info"]
    rows.append({"dataset": m["dataset"], "model": m["model"],
                 "holdout_acc": m["metrics"]["holdout"]["acc"], "target_acc": m["metrics"]["target"]["acc"],
                 "holdout_nll": m["metrics"]["holdout"]["nll"], "target_nll": m["metrics"]["target"]["nll"],
                 "fit_seconds": m["fit_seconds"]})
acc = pd.DataFrame(rows)
acc["acc_drop"] = acc["holdout_acc"] - acc["target_acc"]
acc.to_csv("results/e1/model_accuracy.csv", index=False)
VERSIONS = m["versions"]
acc.round(4)'''),
        md("## 5. Results summary and archive"),
        code(E1_SUMMARY_CELL),
    ]
    return notebook(cells)


# ----------------------------------------------------------------------------------- E3
def build_e3():
    cells = [
        md("""# E3: damage of distribution shift to standard split conformal prediction (tabular part)

Standard split conformal prediction, calibrated on the labelled source holdout and evaluated on the shifted
target data without any correction. Uses the prediction caches of run R1 (E1 notebook output); no training.

1. Project code and unit tests
2. Experiment E3
   - A: whole holdout as calibration set; exact beta-binomial test of the target coverage, Holm-corrected
   - B: the 100 calibration subsets of E1; coverage gap split into class-mix and within-class parts
3. Results
4. Results summary and archive (`e3_results.zip`)

Requirements: the E1 notebook output as input data, CPU only, about 1-2 minutes."""),
        code(COMMON_SETUP + "\n\n" + FIND_CACHES),
        *writefiles(["cpshift.py", "e1_sanity.py", "e3_shift_damage.py", "test_cpshift.py", "test_e3.py"]),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_e3.py")'),
        md("## 2. Run E3"),
        code('cmd = f"python e3_shift_damage.py --cache-dir {shlex.quote(CACHE_DIR)} --out-dir results/e3"\n'
             'if E1_SUMMARY:\n    cmd += f" --e1-summary {shlex.quote(E1_SUMMARY)}"\nrun(cmd)'),
        md("## 3. Results"),
        code('''import pandas as pd
df = pd.read_csv("results/e3/e3_summary.csv")
print(df["effect"].value_counts().to_string())
display(Image("results/e3/e3_coverage.png"))
display(Image("results/e3/e3_gap_decomposition.png"))'''),
        md("## 4. Results summary and archive"),
        code('''zip_results("e3_results.zip")
print(Path("results/e3/e3_results_summary.txt").read_text())
download_links("e3_results.zip")'''),
    ]
    return notebook(cells)


# ----------------------------------------------------------------------------------- R2
R2_SUMMARY_CELL = '''# Compact text summary (also saved as results/r2_results_summary.txt) and results archive
import json, glob
import numpy as np, pandas as pd
rows = []
for f in sorted(glob.glob("raw_logits/*__*.npz")):
    with np.load(f) as z:
        m = json.loads(str(z["meta"]))
    rows.append({"dataset": m["dataset"], "model": m["model"], "n": m["n"], "top1": m["top1"],
                 "reference_top1": m.get("reference_top1"), "check": m.get("top1_check", ""),
                 "failed_decodes": m["failed_decodes"], "minutes": round(m["seconds"] / 60, 1)})
    VERSIONS = m["versions"]
acc = pd.DataFrame(rows)
acc.to_csv("results/r2_accuracy.csv", index=False)
order = [d for d in ("imagenet_val", "imagenet_v2", "imagenet_sketch", "imagenet_r", "imagenet_a") if d in set(acc.dataset)]
pivot = acc.pivot(index="dataset", columns="model", values="top1").reindex(order).round(2)
val = acc[acc.dataset == "imagenet_val"]
e1 = pd.read_csv("results/e1_images/e1_summary.csv")
L = ["===== R2 RESULTS =====",
     f"runtime {(time.time() - T_START) / 60:.0f} min | GPUs {VERSIONS.get('gpus')} | torch {VERSIONS.get('torch')} | "
     f"torchvision {VERSIONS.get('torchvision')} | open_clip {VERSIONS.get('open_clip')}",
     "", "TOP-1 ACCURACY (%)  (ImageNet-R/-A: within their 200 classes)", pivot.to_string(), "",
     "ImageNet val vs published: " + "; ".join(f"{r.model} {r.top1:.2f} vs {r.reference_top1} ({r.check})"
                                               for _, r in val.iterrows()),
     "Images per dataset: " + ", ".join(f"{d} {int(n)}" for d, n in acc.groupby("dataset")["n"].first().reindex(order).items()),
     "", "E1 IMAGES: " + "  ".join(f"{k} {v}" for k, v in e1["status"].value_counts().items())]
L += [f"  {r.status}: {r.dataset}/{r.model}/{r.score}/alpha={r.alpha} - {r.reason}" for _, r in e1[e1.status != "PASS"].iterrows()]
L += [f"  {r.dataset:10s} {r.model:13s} {r.score:4s} alpha={r.alpha}: mean cov {r.mean_cov:.4f} (theory {r.theory_mean:.4f}), "
      f"size {r.mean_size:.2f}" for _, r in e1[e1.alpha == 0.1].iterrows()]
L += ["", Path("results/e3_images/e3_results_summary.txt").read_text().strip(), "===== END R2 RESULTS ====="]
text = "\\n".join(L)
Path("results/r2_results_summary.txt").write_text(text + "\\n")
zip_results("r2_results.zip")
print(text)
download_links("r2_results.zip")'''


def build_r2():
    cells = [
        md("""# Run R2: ImageNet-family predictions, then E1 and E3 for images

Four image models - ResNet-50, ViT-B/16, ConvNeXt-T (torchvision ImageNet weights) and CLIP ViT-B/16 (zero-shot) -
on ImageNet val (source) and four shifted test sets: ImageNet-V2, ImageNet-Sketch, ImageNet-R and ImageNet-A
(about 148,000 images). Each image is decoded once for all models; logits are stored in float16.

1. Project code and unit tests (fake data, no downloads)
2. Run R2: downloads ImageNet-V2, -Sketch, -R and -A; inference; prediction caches
3. Experiment E1 (no-shift sanity check) on the image caches
4. Experiment E3 (shift damage) on the image caches
5. Results summary and archive (`r2_results.zip`)

Requirements: GPU, internet access, and the ImageNet Object Localization Challenge data attached as input
(validation images and labels). About 1-2 hours. Finished datasets are skipped on a re-run."""),
        code(COMMON_SETUP + '''

run("pip install -q open_clip_torch")
import torch
GPUS = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("GPUs:", GPUS or "none")
if not GPUS:
    raise RuntimeError("run R2 needs a GPU")
imagenet = [p.parent for p in find_paths("LOC_val_solution.csv", roots=("/kaggle/input",))]
if not imagenet:
    raise FileNotFoundError("ImageNet validation labels (LOC_val_solution.csv) not found under /kaggle/input")
IMAGENET_ROOT = str(imagenet[0])
print("ImageNet:", IMAGENET_ROOT)'''),
        *writefiles(["cpshift.py", "data_images.py", "build_image_cache.py", "e1_sanity.py", "e3_shift_damage.py",
                     "test_cpshift.py", "test_e3.py", "test_images.py"]),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_e3.py")\nrun("python test_images.py")'),
        md("## 2. Run R2: data, inference, caches"),
        code('run(f"python build_image_cache.py --out-dir . --imagenet-root {shlex.quote(IMAGENET_ROOT)} --batch-size 128")'),
        md("## 3. E1 on the image caches"),
        code('''run("python e1_sanity.py --cache-dir caches --out-dir results/e1_images")
display(Image("results/e1_images/e1_coverage.png"))'''),
        md("## 4. E3 on the image caches"),
        code('''run("python e3_shift_damage.py --cache-dir caches --out-dir results/e3_images "
    "--e1-summary results/e1_images/e1_summary.csv")
display(Image("results/e3_images/e3_coverage.png"))
display(Image("results/e3_images/e3_gap_decomposition.png"))'''),
        md("## 5. Results summary and archive"),
        code(R2_SUMMARY_CELL),
    ]
    return notebook(cells)


# ----------------------------------------------------------------------------------- E2
FIND_R2 = '''# Raw logits and image E3 results of run R2 (output of the R2 notebook, attached as input)
raw = find_paths("imagenet_val__resnet50.npz")
if not raw:
    raise FileNotFoundError("raw_logits/imagenet_val__resnet50.npz (run R2 output) not found under /kaggle/input")
RAW_DIR = str(raw[0].parent)
e3s = [p for p in find_paths("e3_summary.csv") if p.parent.name == "e3_images"]
E3_IMAGES = str(e3s[0]) if e3s else ""
print("raw logits:", RAW_DIR, "|", sorted(p.name for p in Path(RAW_DIR).glob("*__resnet50.npz")))
print("image E3 summary:", E3_IMAGES or "not found")'''


def build_e2():
    cells = [
        md("""# E2: reproduction gates for the label-free methods

Our implementations of QTC (Yilmaz & Heckel, arXiv:2210.04166) and ECP (Kasa et al., arXiv:2406.01416) are run
in each paper's own setting - ResNet-50, 90% target, calibration on 25,000 ImageNet validation images, the whole
shifted set as unlabelled target - and compared with the published numbers (tolerance 0.02 coverage, 15% set size).
Uses the raw logits of run R2; no training, no GPU.

1. Project code and unit tests (method tests against brute force and known-answer simulations)
2. Experiment E2
3. Results summary and archive (`e2_results.zip`)

Requirements: the R2 notebook output as input data, CPU only, about 10-20 minutes."""),
        code(COMMON_SETUP + "\n\n" + FIND_R2),
        *writefiles(["cpshift.py", "methods.py", "e2_reproduction.py", "data_images.py", "build_image_cache.py",
                     "e3_shift_damage.py", "test_cpshift.py", "test_methods.py", "test_e2.py"]),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_methods.py")\nrun("python test_e2.py")'),
        md("## 2. Run E2"),
        code('cmd = f"python e2_reproduction.py --raw-dir {shlex.quote(RAW_DIR)} --out-dir results/e2"\n'
             'if E3_IMAGES:\n    cmd += f" --e3-summary {shlex.quote(E3_IMAGES)}"\nrun(cmd)'),
        md("## 3. Results summary and archive"),
        code('''zip_results("e2_results.zip")
print(Path("results/e2/e2_results_summary.txt").read_text())
download_links("e2_results.zip")'''),
    ]
    return notebook(cells)


# --------------------------------------------------------------------- E1b fresh splits
FIND_IMAGE_CACHES = '''# Image prediction caches and the original image E1 results of run R2 (attached input: the notebook
# "Predictions of runs R1 and R2", or the output of run R2 itself)
MODELS = ("resnet50", "vit_b_16", "convnext_tiny", "clip_vit_b16")
expected = {f"{d}__{m}.npz" for d in ("imagenet", "imagenet-r", "imagenet-a") for m in MODELS}


def input_tree(root="/kaggle/input", depth=4, limit=60):
    """Folders under the input root (large data folders pruned), shown when an input is missing."""
    root = Path(root)
    if not root.exists():
        return f"{root} does not exist"
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        dirnames[:] = [] if len(rel.parts) >= depth else sorted(d for d in dirnames if d != "ILSVRC")
        lines.append("  " * len(rel.parts) + f"{rel.name or str(root)}/ ({len(filenames)} files)")
    return "\\n".join(lines[:limit])


hits = find_paths("imagenet-a__resnet50.npz")
if hits:
    CACHE_DIR = str(hits[0].parent)
else:
    raw = find_paths("imagenet_val__resnet50.npz")
    if not raw:
        print("Inputs found:\\n" + input_tree())
        raise FileNotFoundError("run R2 output not found under /kaggle/input: neither caches/imagenet-a__resnet50.npz "
                                "nor raw_logits/imagenet_val__resnet50.npz")
    import build_image_cache as bic
    CACHE_DIR = "caches"
    print("caches/ is not in the attached R2 output; rebuilding it from the raw logits in", raw[0].parent)
    print("written:", bic.build_task_caches(raw[0].parent, Path(CACHE_DIR), MODELS))
missing = sorted(expected - {p.name for p in Path(CACHE_DIR).glob("*.npz")})
if missing:
    raise FileNotFoundError(f"image caches missing from {CACHE_DIR}: {missing}")
e1s = [p for p in find_paths("e1_summary.csv") if p.parent.name == "e1_images"]
E1_IMAGES = str(e1s[0]) if e1s else ""
print("image caches:", CACHE_DIR, "|", len(expected), "files")
print("original image E1 summary:", E1_IMAGES or "not found")'''


def build_e1_fresh():
    cells = [
        md("""# E1b: E1 repeated with fresh random splits (image models)

In the image E1, APS and RAPS on ImageNet-A sat slightly below the exact theory for all four models (largest
deviation 3.34 standard errors, limit 3.91). All models share the same 100 calibration splits, so one unusual set
of splits moves them together. This check re-runs E1 on the R2 prediction caches with seed 0, which must reproduce
the original exactly, and with five fresh seeds (1-5), each with new splits and new APS/RAPS random draws.

Decision rule, fixed before the run: for each dataset and score family (LAC; APS+RAPS) the group z is the mean
deviation from theory over models, scores and alphas. A group is systematic if its group z, averaged over the five
fresh seeds, lies beyond +/-1.0; otherwise the seed-0 value was a fluctuation of the seed-0 splits. The 500 fresh
splits of each setting are also tested together against the exact law (Bonferroni, family-wise 1%).

1. Project code and unit tests
2. E1 with seeds 0-5
3. Results
4. Results summary and archive (`e1_fresh_results.zip`)

Requirements: the output of the notebook "Predictions of runs R1 and R2" (or of run R2) as input data, CPU
only, about 40 minutes."""),
        code(COMMON_SETUP),
        *writefiles(["cpshift.py", "data_images.py", "build_image_cache.py", "e1_sanity.py", "e1_fresh_splits.py",
                     "test_cpshift.py", "test_e1_fresh.py"]),
        code(FIND_IMAGE_CACHES),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_e1_fresh.py")'),
        md("## 2. E1 with seeds 0-5"),
        code('cmd = (f"python e1_fresh_splits.py --cache-dir {shlex.quote(CACHE_DIR)} --out-dir results/e1_fresh "\n'
             '       f"--pattern {shlex.quote(\'imagenet*__*.npz\')} --seeds 0 1 2 3 4 5")\n'
             'if E1_IMAGES:\n    cmd += f" --seed0-summary {shlex.quote(E1_IMAGES)}"\nrun(cmd)'),
        md("## 3. Results"),
        code('''import pandas as pd
display(Image("results/e1_fresh/e1_fresh_groups.png"))
pd.read_csv("results/e1_fresh/e1_fresh_groups.csv").round(3)'''),
        md("## 4. Results summary and archive"),
        code('''zip_results("e1_fresh_results.zip")        # split indices (.npy) are re-creatable from the seeds
print(Path("results/e1_fresh/e1_fresh_results_summary.txt").read_text())
download_links("e1_fresh_results.zip")'''),
    ]
    return notebook(cells)


# --------------------------------------------------------------------- predictions of R1 and R2
def build_predictions():
    cells = [
        md("""# Predictions of runs R1 and R2

Runs R1 (tabular models) and R2 (image models) ran as versions of the notebook `e1-sanity-check`; later versions
of that notebook no longer carry their prediction files. This notebook reads the earlier versions one by one and
copies the prediction files of both runs into its own output, so that later experiments read them from one stable
place. Earlier versions are read through the Kaggle API. Each run's version is identified by content, not by date: its predictions must reproduce the verified
accuracies exactly (R1: holdout and target accuracy of the 9 tabular models; R2: top-1 accuracy of the 4 image
models on 5 image sets). Every copied file is re-hashed (SHA-256) and listed in a manifest.

1. Project code and unit tests
2. Find runs R1 and R2 and copy their predictions (`r1/`, `r2/`)
3. Results summary and archive (`predictions_results.zip`)

Requirements: CPU, internet access, a Kaggle API token in the notebook secrets (`KAGGLE_API_TOKEN`), about 20 minutes."""),
        code(COMMON_SETUP),
        *writefiles(["cpshift.py", "data_images.py", "build_image_cache.py", "fetch_predictions.py",
                     "test_cpshift.py", "test_fetch_predictions.py"]),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_fetch_predictions.py")'),
        md("## 2. Find runs R1 and R2 and copy their predictions"),
        code('''SOURCE = "muhammaduzzam6/e1-sanity-check"     # the notebook whose versions ran R1 and R2
# Kaggle API token from the notebook secrets (needed to read earlier versions of a private notebook)
try:
    from kaggle_secrets import UserSecretsClient
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            os.environ[name] = UserSecretsClient().get_secret(name).strip()
        except Exception:
            pass
except ImportError:
    pass
if not (os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))):
    raise RuntimeError("no Kaggle API token found: secret KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) is not set")
try:
    import kagglehub
    ready = hasattr(kagglehub, "notebook_output_download")
except ImportError:
    ready = False
if not ready:
    run("pip install -q -U kagglehub")
run(f"python fetch_predictions.py --source {shlex.quote(SOURCE)} --mode http --out-dir . --report-dir results/predictions")'''),
        md("## 3. Results summary and archive"),
        code('''zip_results("predictions_results.zip")     # manifest and summary; the prediction files stay in r1/ and r2/
print(Path("results/predictions/predictions_summary.txt").read_text())
download_links("predictions_results.zip")'''),
    ]
    return notebook(cells)


# --------------------------------------------------------------------- E4
FIND_PREDICTIONS = '''# Prediction caches of runs R1 and R2 (attached input: the notebook "Predictions of runs R1 and R2")
def run_dir(probe, run):
    hits = find_paths(probe)
    pref = [p for p in hits if p.parent.parent.name == run]
    if not (pref or hits):
        raise FileNotFoundError(f"{run}/caches/{probe} not found under /kaggle/input")
    return (pref or hits)[0].parent

R1_CACHES, R2_CACHES = run_dir("har__xgb.npz", "r1"), run_dir("imagenet-a__resnet50.npz", "r2")
tab = sorted(p.name for p in R1_CACHES.glob("*__*.npz"))
img = sorted(p.name for p in R2_CACHES.glob("*__*.npz"))
feat = sorted(p.name for p in R1_CACHES.glob("features_*.npz"))
if (len(tab), len(img), len(feat)) != (9, 12, 3):
    raise FileNotFoundError(f"expected 9 tabular caches, 12 image caches and 3 feature files; found {len(tab)}, {len(img)}, {len(feat)}")
print("tabular caches:", R1_CACHES, "|", len(tab), "files +", len(feat), "feature files")
print("image caches:  ", R2_CACHES, "|", len(img), "files")'''


def build_e4():
    cells = [
        md("""# E4: head-to-head comparison of label-free conformal recalibration

E4 tests whether four published label-free methods (QTC, ECP, pseudo-calibration and weighted conformal prediction)
restore the coverage of split conformal prediction under distribution shift, using only unlabelled target data. It
follows the pre-registered plan in `PREREGISTRATION_E4.md` exactly: 25 model-shift settings (3 tabular datasets x 3
models, 4 ImageNet shifts x 4 models), 100 paired trials per setting, each with a source calibration half and fitting
half and a target adaptation half (unlabelled, given to the methods) and evaluation half (labelled, used only to
measure). A labelled-target oracle is the reference. Hypotheses H1-H4 and their tests are computed at the end.

1. Project code and unit tests
2. E4 on all 25 settings
3. Results
4. Results summary and archive (`e4_results.zip`)

Requirements: the output of the notebook "Predictions of runs R1 and R2" as input data, CPU only, about 1-1.5 hours."""),
        code(COMMON_SETUP),
        *writefiles(["cpshift.py", "methods.py", "e4_label_free.py", "test_cpshift.py", "test_methods.py", "test_e4.py"]),
        code(FIND_PREDICTIONS),
        md("## 1. Unit tests"),
        code('run("python test_cpshift.py")\nrun("python test_methods.py")\nrun("python test_e4.py")'),
        md("## 2. E4 on all 25 settings"),
        code('run(f"python e4_label_free.py --cache-dir {shlex.quote(str(R1_CACHES))} {shlex.quote(str(R2_CACHES))} "\n'
             '    f"--features-dir {shlex.quote(str(R1_CACHES))} --out-dir results/e4")'),
        md("## 3. Results"),
        code('''import pandas as pd
display(Image("results/e4/e4_coverage.png"))
display(Image("results/e4/e4_h3_qtc.png"))
pd.read_csv("results/e4/e4_hypotheses.csv").round(4)'''),
        md("## 4. Results summary and archive"),
        code('''zip_results("e4_results.zip")
print(Path("results/e4/e4_results_summary.txt").read_text())
download_links("e4_results.zip")'''),
    ]
    return notebook(cells)


BUILDERS = {"e1_sanity_check.ipynb": build_e1, "e3_shift_damage.ipynb": build_e3,
            "r2_image_models.ipynb": build_r2, "e2_reproduction.ipynb": build_e2,
            "e1_fresh_splits.ipynb": build_e1_fresh, "predictions_r1_r2.ipynb": build_predictions,
            "e4_label_free.ipynb": build_e4}

if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    for name, build in BUILDERS.items():
        nbf.write(build(), out_dir / name)
        print("wrote", out_dir / name)
