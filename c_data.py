"""c_data.py - inputs of the confirmatory runs C1-C5 (pre-registration 2): find the prediction files of the
earlier runs, check each against its registered manifest, and load them as source pools in cpshift's layout.

Every prediction file is identified by its SHA-256 in a manifest whose own SHA-256 is registered in
pre-registration 2 (section 11, c_manifests.py). A missing file or a hash mismatch stops the run.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

import cpshift as cp
from c_manifests import MANIFESTS

TABULAR = ("isolet", "har", "shoppers")
TABULAR_MODELS = ("xgb", "lgbm", "mlp", "catboost")             # R1 (seed 0) and R1b's CatBoost (seed 0)
IMAGE_MODELS = ("resnet50", "vit_b_16", "convnext_tiny", "clip_vit_b16")   # run R2
WILDS_MODELS = ("erm", "deepcoral", "irm", "groupdro")
LLM_MODELS = ("qwen3_4b_base", "qwen3_1p7b_base", "phi4_mini_instruct", "falcon3_3b_base")
MMLU_CATEGORIES = {"STEM": "stem", "humanities": "humanities", "social sciences": "social_sciences",
                   "other (business, health, misc.)": "other"}


# --------------------------------------------------------------------------- manifests
def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifests() -> dict:
    """{basename: (run, sha256, bytes)} from the registered manifests; stops if a manifest text has changed."""
    files = {}
    for run, (rel, registered, text) in MANIFESTS.items():
        got = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if got != registered:
            raise ValueError(f"manifest of {run} ({rel}) does not match its registered SHA-256")
        for row in csv.DictReader(io.StringIO(text)):
            name = os.path.basename(row["path"])
            files.setdefault(name, (run, row["sha256"], int(row["bytes"])))
    return files


def locate(names, roots=("/kaggle/input",), registry=None, log=print) -> dict:
    """{name: Path} for every needed prediction file: the first file of that name under the roots whose
    size and SHA-256 equal the registered manifest entry. Stops if any file is missing or differs."""
    registry = registry or verify_manifests()
    wanted = set(names)
    unknown = wanted - set(registry)
    if unknown:
        raise KeyError(f"not in any registered manifest: {sorted(unknown)}")
    cands = {n: [] for n in wanted}
    for root in map(Path, roots):
        if root.exists():
            for dirpath, _, filenames in os.walk(root):
                for f in filenames:
                    if f in cands:
                        cands[f].append(Path(dirpath) / f)
    found, problems = {}, []
    for n in sorted(wanted):
        run, sha, size = registry[n]
        for p in sorted(cands[n]):
            if p.stat().st_size == size and sha256_file(p) == sha:
                found[n] = p
                break
        else:
            problems.append(f"{n} ({run}): " + ("not found" if not cands[n] else
                                               f"{len(cands[n])} file(s) found, none with the registered SHA-256"))
    if problems:
        raise FileNotFoundError("prediction files missing or not matching their registered manifests:\n  "
                                + "\n  ".join(problems))
    log(f"{len(found)} prediction files found and verified against the registered manifests (SHA-256)")
    return found


# ------------------------------------------------------------------------------ loading
def _probs_from_logits(logits) -> np.ndarray:
    """Exactly cpshift.load_cache's conversion: float64 softmax, then check_probs (renormalized rows)."""
    return cp.check_probs(cp.softmax(logits))


def load_npz(path, keys) -> dict:
    with np.load(path, allow_pickle=False) as f:
        missing = [k for k in keys if k not in f.files]
        if missing:
            raise KeyError(f"{Path(path).name}: missing arrays {missing}")
        return {k: f[k] for k in keys}


def load_holdout(path, logits: bool) -> tuple[np.ndarray, np.ndarray]:
    """Source holdout of an R1/R1b/R2 cache (probabilities, labels), as cpshift.load_cache gives them."""
    d = load_npz(path, ["logits_holdout" if logits else "probs_holdout", "y_holdout"])
    P = _probs_from_logits(d["logits_holdout"]) if logits else cp.check_probs(d["probs_holdout"])
    y = d["y_holdout"].astype(np.int64)
    _check(P, y, path)
    return P, y


def load_split_files(paths) -> tuple[np.ndarray, np.ndarray]:
    """WILDS split files (logits, labels), concatenated in the given order."""
    Ps, ys = [], []
    for p in paths:
        d = load_npz(p, ["logits", "labels"])
        Ps.append(_probs_from_logits(d["logits"]))
        ys.append(d["labels"].astype(np.int64))
    P, y = np.vstack(Ps), np.concatenate(ys)
    _check(P, y, paths[0])
    return P, y


def load_mmlu(path, category: str) -> tuple[np.ndarray, np.ndarray]:
    """Test questions of one MMLU category (answer-letter logits A-D)."""
    with np.load(path, allow_pickle=False) as f:
        sel = (f["split"] == "test") & (f["category"] == category)
        if not sel.any():
            raise ValueError(f"{Path(path).name}: no test questions in category {category!r}")
        P = _probs_from_logits(f["logits"][sel])
        y = f["labels"][sel].astype(np.int64)
    _check(P, y, path)
    return P, y


def load_features(path, y_holdout) -> np.ndarray:
    """R1's input features of the tabular source holdout (WCP's features, as in E4)."""
    d = load_npz(path, ["X_holdout", "y_holdout"])
    if not np.array_equal(d["y_holdout"].astype(np.int64), y_holdout):
        raise ValueError(f"{Path(path).name}: labels do not match the cache")
    X = np.asarray(d["X_holdout"], dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"{Path(path).name}: non-finite features")
    return X


def _check(P, y, path):
    if P.shape[0] != y.shape[0] or y.min() < 0 or y.max() >= P.shape[1]:
        raise ValueError(f"{Path(path).name}: labels and predictions do not match")


# ------------------------------------------------------------------------------ settings
def pool_specs() -> list[dict]:
    """Group G of pre-registration 2 (section 3): one in-distribution pool per dataset and model (48).
    key = the dataset name used in seeds; e1 = True where E1's splits of the pool exist."""
    specs = []
    for m in IMAGE_MODELS:
        specs.append({"key": "imagenet", "model": m, "family": "imagenet", "e1": True,
                      "files": [f"imagenet__{m}.npz"]})
    for d in TABULAR:
        for m in TABULAR_MODELS:
            specs.append({"key": d, "model": m, "family": "tabular", "e1": True,
                          "files": [f"{d}__{m}.npz", f"features_{d}.npz"]})
    for m in WILDS_MODELS:
        specs.append({"key": "iwildcam_id", "model": m, "family": "wilds", "e1": False,
                      "files": [f"iwildcam_id_val__{m}.npz", f"iwildcam_id_test__{m}.npz"]})
    for m in WILDS_MODELS:
        specs.append({"key": "rxrx1_id", "model": m, "family": "wilds", "e1": False,
                      "files": [f"rxrx1_id_test__{m}.npz"]})
    for m in WILDS_MODELS:
        specs.append({"key": "amazon_id", "model": m, "family": "text", "e1": False,
                      "files": [f"amazon_id_val__{m}.npz", f"amazon_id_test__{m}.npz"]})
    for m in WILDS_MODELS:
        specs.append({"key": "civilcomments_val", "model": m, "family": "text", "e1": False,
                      "files": [f"civilcomments_val__{m}.npz"]})
    for cat, short in MMLU_CATEGORIES.items():
        for m in LLM_MODELS:
            specs.append({"key": f"mmlu_{short}", "model": m, "family": "llm", "e1": False, "category": cat,
                          "files": [f"mmlu__{m}.npz"]})
    return specs


def seed_specs(seeds=(1, 2)) -> list[dict]:
    """Section 8 sensitivity: the tabular pools with R1b's training seeds 1 and 2 (same data and splits)."""
    return [{"key": d, "model": f"{m}_s{sd}", "family": "tabular", "e1": True, "seed_model": sd,
             "files": [f"{d}__{m}_s{sd}.npz", f"features_{d}.npz"]}
            for sd in seeds for d in TABULAR for m in TABULAR_MODELS]


def load_pool(spec: dict, paths: dict) -> dict:
    """Probabilities, labels and WCP features (tabular only) of one group-G pool."""
    f = [paths[n] for n in spec["files"]]
    X = None
    if spec["family"] == "imagenet":
        P, y = load_holdout(f[0], logits=True)
    elif spec["family"] == "tabular":
        P, y = load_holdout(f[0], logits=False)
        X = load_features(f[1], y)
    elif spec["family"] == "llm":
        P, y = load_mmlu(f[0], spec["category"])
    else:
        P, y = load_split_files(f)
    return {"P": P, "y": y, "X": X}


def load_natural_shoppers(model: str, paths: dict) -> dict:
    """Online Shoppers with E4's source holdout and target (groups A and A+), with R1's input features."""
    d = load_npz(paths[f"shoppers__{model}.npz"], ["probs_holdout", "y_holdout", "probs_target", "y_target"])
    f = load_npz(paths["features_shoppers.npz"], ["X_holdout", "X_target", "y_holdout", "y_target"])
    out = {"P_h": cp.check_probs(d["probs_holdout"]), "y_h": d["y_holdout"].astype(np.int64),
           "P_t": cp.check_probs(d["probs_target"]), "y_t": d["y_target"].astype(np.int64)}
    if not (np.array_equal(f["y_holdout"].astype(np.int64), out["y_h"])
            and np.array_equal(f["y_target"].astype(np.int64), out["y_t"])):
        raise ValueError("features_shoppers.npz: labels do not match the cache")
    out["X_h"], out["X_t"] = np.asarray(f["X_holdout"], np.float64), np.asarray(f["X_target"], np.float64)
    return out


def needed_files(include_natural: bool = True, include_seeds: bool = True) -> list[str]:
    names = {n for s in pool_specs() for n in s["files"]}
    if include_natural:
        names |= {f"shoppers__{m}.npz" for m in TABULAR_MODELS} | {"features_shoppers.npz"}
    if include_seeds:
        names |= {n for s in seed_specs() for n in s["files"]}
        if include_natural:
            names |= {f"shoppers__{m}_s{sd}.npz" for m in TABULAR_MODELS for sd in (1, 2)}
    return sorted(names)


# ================================================================ C2 (E4b): shifted settings
# Pre-registration 2, section 3. Group A: E4's 25 settings; A+: CatBoost on E4's tabular shifts;
# D: WILDS images; E: WILDS text; F: MMLU, leave one category out. "A-seeds": section 8 sensitivity.
WILDS_SHIFTS = {            # source split files -> target split files (target name)
    "iwildcam": (("id_val", "id_test"), ("val", "test"), "ood"),
    "rxrx1": (("id_test",), ("val", "test"), "ood"),
    "amazon": (("id_val", "id_test"), ("val", "test"), "ood"),
    "civilcomments": (("val",), ("test",), "test"),
}
IMAGE_TARGETS = {"imagenet": ("sketch", "v2"), "imagenet-r": ("target",), "imagenet-a": ("target",)}
CIVIL_IDENTITY = ("male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white")


def c2_specs(include_seeds: bool = True) -> list[dict]:
    specs = []
    for d in TABULAR:
        for m in ("xgb", "lgbm", "mlp"):
            specs.append({"group": "A", "dataset": d, "target": "target", "model": m, "kind": "cache", "logits": False,
                          "e4_design": True, "files": [f"{d}__{m}.npz", f"features_{d}.npz"]})
    for ds, targets in IMAGE_TARGETS.items():
        for t in targets:
            for m in IMAGE_MODELS:
                specs.append({"group": "A", "dataset": ds, "target": t, "model": m, "kind": "cache", "logits": True,
                              "e4_design": True, "files": [f"{ds}__{m}.npz"]})
    for d in TABULAR:
        specs.append({"group": "A+", "dataset": d, "target": "target", "model": "catboost", "kind": "cache",
                      "logits": False, "e4_design": True, "files": [f"{d}__catboost.npz", f"features_{d}.npz"]})
    for ds, (src, tgt, tname) in WILDS_SHIFTS.items():
        for m in WILDS_MODELS:
            files = [f"{ds}_{s}__{m}.npz" for s in src + tgt]
            if ds == "civilcomments":
                files.append("civilcomments_metadata.csv")
            specs.append({"group": "D" if ds in ("iwildcam", "rxrx1") else "E", "dataset": ds, "target": tname,
                          "model": m, "kind": "wilds", "e4_design": False, "files": files,
                          "src_files": [f"{ds}_{s}__{m}.npz" for s in src],
                          "tgt_files": [f"{ds}_{s}__{m}.npz" for s in tgt]})
    for cat, short in MMLU_CATEGORIES.items():
        for m in LLM_MODELS:
            specs.append({"group": "F", "dataset": f"mmlu-without-{short}", "target": short, "model": m,
                          "kind": "mmlu", "category": cat, "e4_design": False, "files": [f"mmlu__{m}.npz"]})
    if include_seeds:
        for sd in (1, 2):
            for d in TABULAR:
                for m in TABULAR_MODELS:
                    specs.append({"group": "A-seeds", "dataset": d, "target": "target", "model": f"{m}_s{sd}",
                                  "kind": "cache", "logits": False, "e4_design": True,
                                  "files": [f"{d}__{m}_s{sd}.npz", f"features_{d}.npz"]})
    return specs


def c2_needed_files(include_seeds: bool = True) -> list[str]:
    return sorted({n for s in c2_specs(include_seeds) for n in s["files"]})


def load_civil_groups(meta_path, ids, y) -> tuple[np.ndarray, list[str]]:
    """The 16 WILDS CivilComments groups (label x identity mentioned, >= 0.5) of the given comments,
    from G6b's metadata file (row = WILDS dataset index = the 'ids' of the prediction files)."""
    import pandas as pd
    md = pd.read_csv(meta_path, usecols=["row", "y", *CIVIL_IDENTITY]).set_index("row")
    ids = np.asarray(ids).astype(np.int64)
    if not np.isin(ids, md.index.to_numpy()).all():
        raise ValueError("civilcomments_metadata.csv: some prediction ids are missing")
    sub = md.loc[ids]
    if not np.array_equal(sub["y"].to_numpy().astype(np.int64), np.asarray(y, dtype=np.int64)):
        raise ValueError("civilcomments_metadata.csv: labels do not match the prediction files")
    cols, names = [], []
    for v in CIVIL_IDENTITY:
        ment = sub[v].to_numpy(dtype=np.float64) >= 0.5
        for yv in (0, 1):
            cols.append(ment & (np.asarray(y) == yv))
            names.append(f"y:{yv}_{v}:1")
    return np.column_stack(cols), names


def load_shift(spec: dict, paths: dict) -> dict:
    """Source holdout and target of one shifted setting: P_h, y_h, P_t, y_t, X_h, X_t (input features for
    tabular WCP, else None), G_t (CivilComments groups of the target, else None), group_names."""
    out = {"X_h": None, "X_t": None, "G_t": None, "group_names": None}
    if spec["kind"] == "cache":
        t = spec["target"]
        tk = "target" if t == "target" else f"target_{t}"
        if spec["logits"]:
            d = load_npz(paths[spec["files"][0]], ["logits_holdout", "y_holdout", f"logits_{tk}", f"y_{tk}"])
            out["P_h"], out["P_t"] = _probs_from_logits(d["logits_holdout"]), _probs_from_logits(d[f"logits_{tk}"])
        else:
            d = load_npz(paths[spec["files"][0]], ["probs_holdout", "y_holdout", f"probs_{tk}", f"y_{tk}"])
            out["P_h"], out["P_t"] = cp.check_probs(d["probs_holdout"]), cp.check_probs(d[f"probs_{tk}"])
        out["y_h"], out["y_t"] = d["y_holdout"].astype(np.int64), d[f"y_{tk}"].astype(np.int64)
        if len(spec["files"]) > 1:                                   # tabular: R1's input features (as in E4)
            f = load_npz(paths[spec["files"][1]], ["X_holdout", "X_target", "y_holdout", "y_target"])
            if not (np.array_equal(f["y_holdout"].astype(np.int64), out["y_h"])
                    and np.array_equal(f["y_target"].astype(np.int64), out["y_t"])):
                raise ValueError(f"{spec['files'][1]}: labels do not match {spec['files'][0]}")
            out["X_h"], out["X_t"] = np.asarray(f["X_holdout"], np.float64), np.asarray(f["X_target"], np.float64)
    elif spec["kind"] == "wilds":
        out["P_h"], out["y_h"] = load_split_files([paths[n] for n in spec["src_files"]])
        out["P_t"], out["y_t"] = load_split_files([paths[n] for n in spec["tgt_files"]])
        if spec["dataset"] == "civilcomments":
            ids = np.concatenate([load_npz(paths[n], ["ids"])["ids"] for n in spec["tgt_files"]])
            out["G_t"], out["group_names"] = load_civil_groups(paths["civilcomments_metadata.csv"], ids, out["y_t"])
    elif spec["kind"] == "mmlu":
        with np.load(paths[spec["files"][0]], allow_pickle=False) as f:
            test = f["split"] == "test"
            src, tgt = test & (f["category"] != spec["category"]), test & (f["category"] == spec["category"])
            out["P_h"], out["y_h"] = _probs_from_logits(f["logits"][src]), f["labels"][src].astype(np.int64)
            out["P_t"], out["y_t"] = _probs_from_logits(f["logits"][tgt]), f["labels"][tgt].astype(np.int64)
    else:
        raise ValueError(spec["kind"])
    if out["P_h"].shape[1] != out["P_t"].shape[1]:
        raise ValueError(f"{spec['dataset']}/{spec['target']}/{spec['model']}: source and target class counts differ")
    _check(out["P_h"], out["y_h"], spec["files"][0])
    _check(out["P_t"], out["y_t"], spec["files"][0])
    return out


# ------------------------------------------------------------------------- group C: ImageNet-C (runs C4 and C5)
IMAGENET_C = {"noise": ("gaussian_noise", "shot_noise", "impulse_noise"),
              "blur": ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur"),
              "weather": ("snow", "frost", "fog", "brightness"),
              "digital": ("contrast", "elastic_transform", "pixelate", "jpeg_compression")}
IMAGENET_C_RUN = {"noise": "G1", "blur": "G2", "weather": "G3", "digital": "G4"}


def group_c_specs(categories=("noise", "blur", "weather", "digital")) -> list[dict]:
    """Group C: clean ImageNet val (the clean control of G1, through the ImageNet-C pipeline) -> each of the 15
    distortions at severities 1-5, for R2's four models."""
    out = []
    for cat in categories:
        for dist in IMAGENET_C[cat]:
            for sev in range(1, 6):
                for m in IMAGE_MODELS:
                    out.append({"group": "C", "dataset": "imagenet-c", "target": f"{dist}_{sev}", "model": m,
                                "category": cat, "distortion": dist, "severity": sev, "kind": "imagenet-c",
                                "files": [f"imagenet_c_clean__{m}.npz", f"imagenet_c_{dist}_{sev}__{m}.npz"]})
    return out


def load_group_c(spec: dict, paths: dict) -> dict:
    """Clean and distorted predictions of one model, in the same image order (checked: ids and labels equal)."""
    a = load_npz(paths[spec["files"][0]], ["logits", "labels", "ids"])
    b = load_npz(paths[spec["files"][1]], ["logits", "labels", "ids"])
    if not (np.array_equal(a["ids"], b["ids"]) and np.array_equal(a["labels"], b["labels"])):
        raise ValueError(f"{spec['files'][1]}: images or labels differ from the clean control")
    y = a["labels"].astype(np.int64)
    P_h, P_t = _probs_from_logits(a["logits"]), _probs_from_logits(b["logits"])
    _check(P_h, y, paths[spec["files"][0]])
    _check(P_t, y, paths[spec["files"][1]])
    return {"P_h": P_h, "y_h": y, "P_t": P_t, "y_t": y.copy(), "ids": a["ids"]}


# ------------------------------------------------------------------------------------ group B: 22 models (run C5)
# Pre-registration 2, section 3: ImageNet val -> V2, Sketch; ImageNet val (200 classes) -> R, A. 17 models trained on
# ImageNet-1k only (R2's three and 14 of G7's) and 5 trained with extra data. G7's caches have R2's layout and images.
G7_1K = ("alexnet", "shufflenet_v2_x1_0", "resnet18", "vgg16_bn", "mobilenet_v3_large", "densenet121", "vit_b_32",
         "inception_v3", "efficientnet_b0", "resnet50_v2", "swin_t", "maxvit_t", "convnext_base", "efficientnet_v2_s")
GROUP_B_POOL = ("resnet50", "vit_b_16", "convnext_tiny") + G7_1K                               # ImageNet-1k only (17)
GROUP_B_EXTRA = ("regnet_y_16gf_swag_lin", "vit_b_16_swag_e2e", "clip_rn50", "clip_vit_b32", "clip_vit_b16")
GROUP_B_CLIP = ("clip_rn50", "clip_vit_b32", "clip_vit_b16")                                  # zero-shot CLIP
GROUP_B_MODELS = GROUP_B_POOL + GROUP_B_EXTRA
GROUP_B_SHIFTS = (("imagenet", "v2"), ("imagenet", "sketch"), ("imagenet-r", "target"), ("imagenet-a", "target"))
GROUP_B_FILES = {"imagenet": ("v2", "sketch"), "imagenet-r": ("target",), "imagenet-a": ("target",)}


def group_b_specs() -> list[dict]:
    return [{"group": "B", "dataset": ds, "target": t, "model": m, "kind": "cache", "logits": True,
             "e4_design": True, "pool": m in GROUP_B_POOL, "files": [f"{ds}__{m}.npz"]}
            for ds, t in GROUP_B_SHIFTS for m in GROUP_B_MODELS]


def group_b_files() -> list[str]:
    return sorted({f"{ds}__{m}.npz" for ds in GROUP_B_FILES for m in GROUP_B_MODELS})


def load_cache_parts(path, targets) -> dict:
    """Every part of one image cache: {'holdout': (P, y, ids), target: (P, y, ids), ...}, probabilities exactly as
    load_shift gives them (float64 softmax of the stored logits, renormalized)."""
    out = {}
    for part in ("holdout",) + tuple(targets):
        key = "holdout" if part == "holdout" else ("target" if part == "target" else f"target_{part}")
        d = load_npz(path, [f"logits_{key}", f"y_{key}", f"ids_{key}"])
        P, y = _probs_from_logits(d[f"logits_{key}"]), d[f"y_{key}"].astype(np.int64)
        _check(P, y, path)
        out[part] = (P, y, d[f"ids_{key}"])
    return out
