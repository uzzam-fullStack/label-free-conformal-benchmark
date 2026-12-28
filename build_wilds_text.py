"""build_wilds_text.py - run G6: predictions of the official WILDS models on Amazon and CivilComments.

Data. The official WILDS archives, hosted on Hugging Face by the WILDS authors and pinned to one revision:
    Amazon v2.1          product reviews, 1-5 stars; shift = new reviewers (split "user")
    CivilComments v1.0   online comments, toxic or not; shift = subpopulations defined by identity mentions (CC0)
Each archive is read while it downloads (SHA-256 and size must equal the published values). Only predictions and
the non-text metadata are stored: no review or comment text is kept. The official Amazon models were trained on
v2.0; v2.1 only added unlabeled data (release note). That the labeled data are the same is checked, not assumed:
per-reviewer counts of every evaluation split equal those in the official evaluation files, and the predicted
star rating equals the official one review by review. CivilComments is read with pandas 1.x's missing-value words,
as the official runs read it (pandas 2.0 added "None": a comment whose whole text is "None" stays text); split
sizes must equal the published ones and the 16 group sizes those in the official evaluation files.

Models. The official WILDS training runs (CodaLab worksheet "WILDS", seed 0): ERM, deepCORAL, IRM and groupDRO,
each a fine-tuned DistilBERT-base-uncased, with the checkpoint WILDS selected ("best_model"). CivilComments' robust
runs use the default WILDS groups (label x mentions of Black identity). The tokenizer is distilbert-base-uncased's
tokenizer.json at a pinned Hugging Face revision (git blob SHA-1 of every file checked), truncation to 512
(Amazon) and 300 (CivilComments) tokens as in the WILDS configs. Inference in fp32 with eager attention; texts are
sorted by length and padded per batch, which the attention mask makes equal to WILDS' padding to the full length.

Reproduction gate. Each official run saved its metrics on every split at every epoch ({split}_eval.csv) and, for
Amazon, the best model's prediction for every review. We recompute them with the same checkpoints and compare with
the row of the checkpoint's epoch: average accuracy within 0.5 points; Amazon 10th-percentile reviewer accuracy and
CivilComments worst-group accuracy within 1.5 points (one review of a 75-review reviewer is 1.33 points; two
comments of the smallest group, 162 comments, are 1.23); the same Amazon prediction for at least 99% of reviews.

Outputs
    <out>/raw_logits/<dataset>_<split>__<model>.npz   logits (float16), labels, ids (row of the source file)
    <out>/raw_logits/<dataset>_metadata.csv            labeled rows without text: split, label, groups, token count
    <report-dir>/  accuracy.csv, reproduction.csv, agreement.csv, groups.csv, checkpoints.csv, checks.csv,
                   manifest.csv, stream_<dataset>.json, tokens.csv, civilcomments_text.json, official/,
                   summary.txt

    python build_wilds_text.py --out-dir . --report-dir results/wilds_text
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import build_image_cache as bic
import build_imagenet_c as bc
import build_wilds as bw
import cpshift as cp

CODALAB = bw.CODALAB
HF_BASE = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
TOKENIZER = {   # distilbert-base-uncased, as WILDS loads it; file: (git blob SHA-1, bytes)
    "repo": "distilbert/distilbert-base-uncased", "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "files": {"config.json": ("150367d8744161cd17b3f6462a14f3a9648752da", 483),
              "tokenizer.json": ("949a6f013d67eb8a5b4b5b46026217b888021b88", 466062),
              "tokenizer_config.json": ("e5c73d8a50df1f56fb5b0b8002d7cf4010afdccb", 48),
              "vocab.txt": ("fb140275c155a9c7c5a3b3e0e77a9e839594a938", 231508)},
}
IDENTITY = ("male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white")
AMAZON_DTYPES = {"reviewerID": str, "asin": str, "reviewTime": str, "unixReviewTime": int, "reviewText": str,
                 "summary": str, "verified": bool, "category": str, "reviewYear": int}
# pandas' default missing-value words before pandas 2.0, which the official WILDS runs (2020-21) used; pandas 2.0
# added "None". CivilComments is read with this list, so a comment whose whole text is "None" stays text, as it did
# in the official runs (and every other comment and column is read exactly as before).
PANDAS1_NA = ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
              "N/A", "NA", "NULL", "NaN", "n/a", "nan", "null")
NA_WORDS = PANDAS1_NA + ("None",)
DATASETS = {
    "civilcomments": {
        "url": "https://huggingface.co/datasets/pangwei/wilds-civilcomments/resolve/"
               "9f6125cf264d61ea1ea19937f430900077b6bdfb/civilcomments_v1.0.tar.gz",
        "sha256": "cfc65ff0cfc9e91f9afd2856d2212076ebb94deebfb6c5a1b2a32ccd97149b5f", "bytes": 90910086,
        "files": ("all_data_with_identities.csv",), "max_len": 300,
        "splits": ("train", "val", "test"), "eval_splits": ("val", "test"), "metrics": ("acc_avg", "acc_wg"),
        "split_sizes": {"train": 269038, "val": 45180, "test": 133782},           # WILDS paper, appendix
        "models": {   # algorithm: (bundle, checkpoint file, bytes)
            "erm": ("0x17807ae09e364ec3b2680d71ca3d9623", "best_model.pth", 267864471),
            "deepcoral": ("0x272bffce865c42c5aad565c84fbaefdc", "best_model.pth", 265521733),
            "irm": ("0x107e65f8c89642bcabe7628221dfa108", "best_model.pth", 267864471),
            "groupdro": ("0x3aeeb77983a444878cb75d7f642d6159", "best_model.pth", 267864471)},
        "pred_file": None,
    },
    "amazon": {
        "url": "https://huggingface.co/datasets/pangwei/wilds-amazon/resolve/"
               "1a633d80a44b1fb11d8a3e319064b86e814eb010/amazon_v2.1.tar.gz",
        "sha256": "5572290bc1182b63f6ece638ea50b222dd820bbb9d51e16f5491ffb43a627e08", "bytes": 1988270939,
        "files": ("reviews.csv", "splits/user.csv"), "max_len": 512,
        "splits": ("train", "val", "id_val", "test", "id_test"), "eval_splits": ("val", "test", "id_val", "id_test"),
        "split_codes": {"train": 0, "val": 1, "id_val": 2, "test": 3, "id_test": 4},
        "split_sizes": {"train": 245502, "val": 100050, "id_val": 46950, "test": 100050, "id_test": 46950},
        "metrics": ("acc_avg", "10th_percentile_acc"),
        "models": {
            "erm": ("0xe9fe4a12856f461193018504f8f65977", "amazon_seed:0_epoch:best_model.pth", 267873879),
            "deepcoral": ("0x83232062e07046a999350bfa3d1ad90f", "amazon_seed:0_epoch:best_model.pth", 265531141),
            "irm": ("0x9dd41bedfca6410880f84d857303203d", "amazon_seed:0_epoch:best_model.pth", 267873879),
            "groupdro": ("0x55e1f00c8c084c07884459331cbc1f3d", "amazon_seed:0_epoch:best_model.pth", 267873879)},
        "pred_file": "amazon_split:{split}_seed:0_epoch:best_pred.csv",
    },
}
MODELS = ("erm", "deepcoral", "irm", "groupdro")
TOL = {"acc_avg": 0.5, "10th_percentile_acc": 1.5, "acc_wg": 1.5}          # points
MIN_AGREEMENT = 0.99


# --------------------------------------------------------------------------- tokenizer (pinned files)
def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch_tokenizer(dest: Path, hf_base: str, spec: dict = TOKENIZER) -> list[dict]:
    """Download the tokenizer and config files at the pinned revision; each must have the published git blob
    SHA-1 and size."""
    rows = []
    for fname, (sha1, nbytes) in spec["files"].items():
        url = hf_base.format(repo=spec["repo"], revision=spec["revision"], file=fname)
        bw.fetch(url, dest / fname, nbytes)
        got = git_blob_sha1((dest / fname).read_bytes())
        rows.append({"file": fname, "bytes": (dest / fname).stat().st_size, "git_sha1": got, "ok": got == sha1})
    return rows


def load_tokenizer(tok_dir: Path, max_len: int):
    """The fast tokenizer of tokenizer.json with WILDS' call: truncation to max_len tokens including [CLS] and
    [SEP]; no padding (added per batch)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=max_len)
    return tok


def tokenize(tok, texts, chunk: int = 20000):
    """Token ids of every text as (flat int32 ids, offsets, lengths, truncated flags)."""
    parts, lengths, trunc = [], [], []
    for i in range(0, len(texts), chunk):
        for e in tok.encode_batch(list(texts[i:i + chunk])):
            ids = e.ids
            parts.append(np.asarray(ids, dtype=np.int32))
            lengths.append(len(ids))
            trunc.append(len(e.overflowing) > 0)
    lengths = np.asarray(lengths, dtype=np.int64)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    return flat, offsets, lengths, np.asarray(trunc, dtype=bool)


# --------------------------------------------------------------------------- models
def text_state_dict(sd: dict) -> tuple[dict, str]:
    """WILDS algorithm state dict -> (transformers state dict, layout). ERM, IRM, groupDRO keep the whole
    DistilBertForSequenceClassification under 'model.'; deepCORAL keeps 'model.0.' (DistilBertModel, [CLS] vector)
    and 'model.1.' (linear head). 'module.' (DataParallel) and the position_ids buffer of older transformers
    versions are dropped."""
    out, layout = {}, "classifier"
    for k, v in sd.items():
        if not k.startswith("model."):
            continue
        k = k[len("model."):]
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("0."):
            layout, k = "featurizer", "distilbert." + k[2:]
        elif k.startswith("1."):
            layout, k = "featurizer", "head." + k[2:]
        if k.endswith("position_ids"):
            continue
        out[k] = v
    return out, layout


def make_config(tok_dir: Path, n_classes: int):
    from transformers import DistilBertConfig
    cfg = DistilBertConfig.from_dict(json.loads((tok_dir / "config.json").read_text()))
    cfg.num_labels = n_classes
    try:
        cfg._attn_implementation = "eager"                       # the original attention arithmetic
    except Exception:  # noqa: BLE001 - older transformers: eager is the only implementation
        pass
    return cfg


def build_net(sd: dict, layout: str, tok_dir: Path):
    import torch
    from transformers import DistilBertForSequenceClassification, DistilBertModel
    n_classes = int(sd["classifier.weight" if layout == "classifier" else "head.weight"].shape[0])
    cfg = make_config(tok_dir, n_classes)
    if layout == "classifier":
        net = DistilBertForSequenceClassification(cfg)
    else:
        class Featurized(torch.nn.Module):                       # WILDS DistilBertFeaturizer + nn.Linear
            def __init__(self):
                super().__init__()
                self.distilbert = DistilBertModel(cfg)
                self.head = torch.nn.Linear(cfg.dim, n_classes)
        net = Featurized()
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    return net, n_classes, missing, list(unexpected)


class TextModel:
    def __init__(self, name, ckpt_path: Path, device, tok_dir: Path):
        ck = bw.load_checkpoint(ckpt_path)
        sd, self.layout = text_state_dict(ck["algorithm"])
        net, self.n_classes, missing, unexpected = build_net(sd, self.layout, tok_dir)
        if missing or unexpected:
            raise ValueError(f"{name}: checkpoint does not fit DistilBERT ({self.layout}): missing {missing[:5]}, "
                             f"unexpected {unexpected[:5]}")
        self.net = net.eval().to(device)
        self.name, self.device = name, device
        self.epoch = int(ck.get("epoch", -1))
        bvm = ck.get("best_val_metric")
        self.best_val_metric = float(bvm) if bvm is not None else None
        self.attn = getattr(getattr(net, "config", None) or net.distilbert.config, "_attn_implementation", None)

    def forward(self, ids, mask):
        if self.layout == "classifier":
            return self.net(input_ids=ids, attention_mask=mask).logits
        h = self.net.distilbert(input_ids=ids, attention_mask=mask)[0]
        return self.net.head(h[:, 0])


def predict(models, flat, offsets, lengths, devices, max_tokens: int, max_batch: int, deadline: float, log=print):
    """Logits (float16) of every text for every model; texts sorted by length (longest first), padded per batch."""
    import torch
    n = len(lengths)
    outs = {m.name: np.empty((n, m.n_classes), dtype=np.float16) for m in models}
    order = np.argsort(-lengths, kind="stable")
    i, t0, next_log = 0, time.time(), 20000
    while i < n:
        L = max(1, int(lengths[order[i]]))
        idx = order[i:i + max(1, min(max_batch, max_tokens // L))]
        ids = np.zeros((len(idx), L), dtype=np.int64)
        mask = np.zeros((len(idx), L), dtype=np.int64)
        for r, j in enumerate(idx):
            a = flat[offsets[j]:offsets[j + 1]]
            ids[r, :len(a)] = a
            mask[r, :len(a)] = 1
        ids_t, mask_t = torch.from_numpy(ids), torch.from_numpy(mask)
        if devices[0].type == "cuda":
            ids_t, mask_t = ids_t.pin_memory(), mask_t.pin_memory()
        on = {d: (ids_t.to(d, non_blocking=True), mask_t.to(d, non_blocking=True)) for d in devices}
        with torch.inference_mode():
            res = [(m, m.forward(*on[m.device])) for m in models]             # devices run in parallel
            for m, out in res:
                outs[m.name][idx] = out.float().cpu().numpy().astype(np.float16)
        i += len(idx)
        if i >= next_log or i == n:
            el = time.time() - t0
            log(f"    {i} of {n} texts  {i / max(el, 1e-9):.0f} texts/s", flush=True)
            next_log += 20000
        if time.time() > deadline:
            raise bc.TimeBudgetExceeded
    return outs


# --------------------------------------------------------------------------- data (as WILDS reads it)
class MemReader(io.RawIOBase):
    """Read-only file over a bytes-like object without copying it."""

    def __init__(self, data):
        self.mv, self.pos = memoryview(data), 0

    def readable(self):
        return True

    def readinto(self, b):
        n = min(len(b), len(self.mv) - self.pos)
        b[:n] = self.mv[self.pos:self.pos + n]
        self.pos += n
        return n


def mem_file(data):
    return io.BufferedReader(MemReader(data), buffer_size=1 << 22)


def read_civilcomments(files: dict):
    """CivilCommentsDataset: index_col=0, y = toxicity >= 0.5, identities binarized at 0.5 (in the metrics); read
    with pandas 1.x's missing-value words (PANDAS1_NA). The comment column is also read raw, to record every comment
    whose whole text is a missing-value word and what a missing comment holds."""
    import pandas as pd
    data = files["all_data_with_identities.csv"]
    df = pd.read_csv(mem_file(data), index_col=0, keep_default_na=False, na_values=list(PANDAS1_NA))
    texts = df["comment_text"].tolist()
    raw = pd.read_csv(mem_file(data), usecols=["comment_text"], dtype=str, keep_default_na=False,
                      na_values=[])["comment_text"].tolist()
    words = {}
    for t in raw:
        if t in NA_WORDS:
            words[t] = words.get(t, 0) + 1
    rinfo = {"rows_raw": len(raw), "na_words": words,
             "kept_as_text": [i for i, (t, r) in enumerate(zip(texts, raw)) if r in NA_WORDS and isinstance(t, str)],
             "missing": [{"row": i, "raw": r[:40]} for i, (t, r) in enumerate(zip(texts, raw))
                         if not isinstance(t, str)][:20]}
    df = df.drop(columns=["comment_text"])
    df.insert(0, "source_index", df.index.to_numpy())
    df.insert(0, "row", np.arange(len(df)))                     # position in the file = WILDS dataset index
    df = df.reset_index(drop=True)
    df["y"] = (df["toxicity"].to_numpy() >= 0.5).astype(np.int64)
    df["wilds_split"] = df["split"].astype(str)
    return df, texts, rinfo


def read_amazon(files: dict, codes: dict, chunksize: int = 500000):
    """AmazonDataset (split 'user'): reviews.csv read as WILDS reads it, rows of splits/user.csv with a labeled split
    code kept in file order; y = rating - 1."""
    import pandas as pd
    split = pd.read_csv(mem_file(files["splits/user.csv"]))["split"].to_numpy()
    names = {v: k for k, v in codes.items()}
    keep = np.isin(split, list(codes.values()))
    frames, texts, start = [], [], 0
    reader = pd.read_csv(mem_file(files["reviews.csv"]), dtype=AMAZON_DTYPES, keep_default_na=False, na_values=[],
                         quoting=csv.QUOTE_NONNUMERIC, chunksize=chunksize)
    for ch in reader:
        k = keep[start:start + len(ch)] if start + len(ch) <= len(keep) else np.zeros(len(ch), bool)
        sub = ch[k]
        texts += sub["reviewText"].tolist()
        sub = sub.drop(columns=[c for c in ("reviewText", "summary") if c in sub]).copy()
        sub.insert(0, "row", np.arange(start, start + len(ch))[k])
        frames.append(sub)
        start += len(ch)
    df = pd.concat(frames, ignore_index=True)
    df["wilds_split"] = [names[c] for c in split[df["row"].to_numpy()]] if len(df) else []
    rating = df["overall"].to_numpy(dtype=np.float64)
    df["y"] = (rating - 1).astype(np.int64)
    info = {"rows_reviews": start, "rows_split_file": int(len(split)), "ratings_valid":
            bool(np.all(np.isin(rating, [1, 2, 3, 4, 5])))}
    return df, texts, info


# --------------------------------------------------------------------------- metrics (as in WILDS)
def amazon_metrics(y, pred, users) -> dict:
    import pandas as pd
    correct = (np.asarray(pred) == np.asarray(y)).astype(np.float64)
    per_user = pd.Series(correct).groupby(np.asarray(users)).mean().to_numpy()
    return {"acc_avg": float(correct.mean()), "10th_percentile_acc": float(np.percentile(per_user, 10)),
            "acc_wg": float(per_user.min())}


def civil_groups(y, ident) -> list[tuple[str, np.ndarray]]:
    """The 16 WILDS evaluation groups: (label, identity) with the identity mentioned (>= 0.5)."""
    y = np.asarray(y)
    return [(f"y:{yv}_{v}:1", (np.asarray(ident[v]) >= 0.5) & (y == yv)) for v in IDENTITY for yv in (0, 1)]


def civil_metrics(y, pred, ident) -> dict:
    correct = np.asarray(pred) == np.asarray(y)
    groups = []
    for g, m in civil_groups(y, ident):
        groups.append({"group": g, "count": int(m.sum()), "acc": float(correct[m].mean()) if m.any() else float("nan")})
    accs = [g["acc"] for g in groups if g["count"] > 0]
    return {"acc_avg": float(correct.mean()), "acc_wg": float(min(accs)) if accs else float("nan"), "groups": groups}


# --------------------------------------------------------------------------- one dataset
def stream_files(spec, args, log=print) -> tuple[dict, dict]:
    """Stream the archive; returns ({file: bytes} for spec['files'] found exactly once, stream info)."""
    source, probes = bc.select_source(args.source.get(spec["name"], [spec["url"]]), spec["bytes"])
    fmt = probes[-1]["format"]
    st = {"source": source, "format": fmt, "probes": probes, "members": 0, "headers": 0, "bad_blocks": 0,
          "skipped_bytes": 0, "examples_bad": [], "seen": {}}
    hs = bc.HashingStream(source, algo="sha256")
    buf = io.BufferedReader(hs, buffer_size=1 << 22)
    wanted = {f: tuple(f.split("/")) for f in spec["files"]}

    def rel(name):
        parts = tuple(p for p in name.replace("\\", "/").split("/") if p not in ("", "."))
        for f, fp in wanted.items():
            if parts[-len(fp):] == fp and len(parts) <= len(fp) + 1:
                return f
        return None

    def want(name):
        st["members"] += 1
        if rel(name) is not None:
            return "bytearray"                                     # reviews.csv is 5.5 GB: one copy only
        return name.rsplit("/", 1)[-1].startswith("RELEASE")

    found, t0 = {}, time.time()
    for name, data in bc.iter_tar(bc.open_archive(buf, fmt), want, st):
        f = rel(name)
        if f is None:
            st["release_note"] = data[:500].decode("utf-8", "replace")
            continue
        st["seen"][f] = st["seen"].get(f, 0) + 1
        found[f] = data
        log(f"    {f}: {len(data) / 1e6:.1f} MB", flush=True)
    while buf.read(1 << 22):                                         # rest of the archive, for the checksum
        pass
    st.update({"bytes": hs.pos, "total_bytes": hs.total, "seconds": round(time.time() - t0, 1),
               "reconnects": hs.reconnects, "sha256": hs.md5.hexdigest(), "response": hs.headers})
    st["hash_ok"] = hs.pos == (hs.total or hs.pos) == spec["bytes"] and st["sha256"] == spec["sha256"]
    st["files_ok"] = all(st["seen"].get(f) == 1 for f in spec["files"])
    return found, st


def run_dataset(dataset, args, raw: Path, report_dir: Path, tok_dir: Path, log=print) -> dict:
    import pandas as pd
    import torch
    spec = {**DATASETS[dataset], "name": dataset}
    t0 = time.time()
    devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    official, ck_dir = report_dir / "official", Path(args.scratch) / "checkpoints"
    info = {"dataset": dataset, "problems": [], "checkpoints": [], "reproduction": [], "agreement": [],
            "accuracy": [], "groups": [], "data_checks": [], "tokens": {}}

    # 1. official checkpoints and their saved metrics and predictions
    models = []
    for i, name in enumerate(args.models):
        bundle, fname, nbytes = spec["models"][name]
        path = ck_dir / f"{dataset}_{name}.pth"
        digest = bw.fetch(bw.bundle_url(args.codalab, bundle, fname), path, nbytes)
        for split in spec["eval_splits"]:
            bw.fetch(bw.bundle_url(args.codalab, bundle, f"{split}_eval.csv"), official / f"{dataset}_{name}_{split}_eval.csv")
            if spec["pred_file"]:
                bw.fetch(bw.bundle_url(args.codalab, bundle, spec["pred_file"].format(split=split)),
                         official / f"{dataset}_{name}_{split}_best_pred.csv")
        dev = devices[i % len(devices)]
        m = TextModel(name, path, dev, tok_dir)
        path.unlink()                                                # 270 MB each; the SHA-256 is kept
        models.append(m)
        info["checkpoints"].append({"dataset": dataset, "model": name, "bundle": bundle, "file": fname,
                                    "bytes": nbytes, "sha256": digest, "epoch": m.epoch, "layout": m.layout,
                                    "best_val_metric": m.best_val_metric, "n_classes": m.n_classes,
                                    "attention": m.attn})
        log(f"  [{dataset}] {name}: bundle {bundle}, epoch {m.epoch}, {m.layout}, {m.n_classes} classes, on {dev}",
            flush=True)

    # 2. archive
    log(f"  [{dataset}] reading the archive", flush=True)
    files, st = stream_files(spec, args, log)
    info["stream"] = st
    log(f"  [{dataset}] archive read: {st['bytes'] / 1e9:.2f} GB in {st['seconds'] / 60:.1f} min, SHA-256 "
        f"{'matches' if st['hash_ok'] else 'DOES NOT MATCH'} the published value", flush=True)
    if not st["hash_ok"]:
        info["problems"].append(f"{dataset}: archive SHA-256 or size does not match")
    if not st["files_ok"]:
        info["problems"].append(f"{dataset}: files found {st['seen']}, expected each of {list(spec['files'])} once")
        return info

    # 3. labeled rows, texts, labels, groups
    if dataset == "amazon":
        df, texts, rinfo = read_amazon(files, spec["split_codes"])
        info["data_checks"].append(("split file has one row per review", rinfo["rows_reviews"] == rinfo["rows_split_file"],
                                    f"{rinfo['rows_reviews']} reviews, {rinfo['rows_split_file']} split rows"))
        info["data_checks"].append(("every rating is 1-5 stars", rinfo["ratings_valid"], f"{len(df)} labeled reviews"))
        group_col = "reviewerID"
    else:
        df, texts, rinfo = read_civilcomments(files)
        tox = df["toxicity"].to_numpy(dtype=np.float64)
        info["data_checks"].append(("every toxicity score in [0, 1]", bool(np.all((tox >= 0) & (tox <= 1))),
                                    f"{len(df)} comments"))
        info["data_checks"].append(("comments that are a missing-value word read as in pandas 1.x (official runs)",
                                    rinfo["rows_raw"] == len(df), f"whole-text missing-value words {rinfo['na_words']}; "
                                    f"kept as text: {len(rinfo['kept_as_text'])} (rows {rinfo['kept_as_text'][:10]})"))
        info["civil_text"] = rinfo
        group_col = None
    del files
    if spec.get("split_sizes"):
        have = {s: int(np.sum(df["wilds_split"].to_numpy() == s)) for s in spec["split_sizes"]}
        info["data_checks"].append(("split sizes equal the published WILDS sizes", have == spec["split_sizes"] and
                                    sum(have.values()) == len(df), f"{have}; published {spec['split_sizes']}; "
                                    f"{len(df)} labeled rows"))
    bad_text = sum(not isinstance(t, str) for t in texts)
    missing = info.get("civil_text", {}).get("missing", [])
    info["data_checks"].append(("every text is a string", bad_text == 0, f"{bad_text} missing or not text" +
                                (f"; raw values {missing}" if missing else "")))
    if bad_text:
        info["problems"].append(f"{dataset}: {bad_text} texts missing")
        return info

    # 4. tokens and predictions
    tok = load_tokenizer(tok_dir, spec["max_len"])
    tt = time.time()
    flat, offsets, lengths, trunc = tokenize(tok, texts)
    del texts
    df["n_tokens"], df["truncated"] = lengths, trunc
    info["tokens"] = {"dataset": dataset, "texts": int(len(lengths)), "max_len": spec["max_len"],
                      "mean": float(lengths.mean()), "median": float(np.median(lengths)),
                      "p95": float(np.percentile(lengths, 95)), "truncated_share": float(trunc.mean()),
                      "seconds": round(time.time() - tt, 1)}
    log(f"  [{dataset}] {len(lengths)} texts, mean {lengths.mean():.0f} tokens, {100 * trunc.mean():.1f}% truncated "
        f"at {spec['max_len']}", flush=True)
    deadline = args.t_start + 3600 * args.time_budget_h
    try:
        logits = predict(models, flat, offsets, lengths, devices, args.max_tokens, args.max_batch, deadline, log)
    except bc.TimeBudgetExceeded:
        info["problems"].append(f"{dataset}: time budget reached")
        return info

    # 5. files per split and model; reproduction against the official runs
    df.to_csv(raw / f"{dataset}_metadata.csv", index=False)
    ids_all = df["row"].to_numpy()
    y_all, split_all = df["y"].to_numpy(), df["wilds_split"].to_numpy()
    counts = {}
    for split in spec["splits"]:
        sel = np.flatnonzero(split_all == split)
        counts[split] = int(len(sel))
        sub = df.iloc[sel]
        for m in models:
            L = logits[m.name][sel]
            pred = L.astype(np.float32).argmax(1)
            if dataset == "amazon":
                met = amazon_metrics(y_all[sel], pred, sub[group_col].to_numpy())
            else:
                met = civil_metrics(y_all[sel], pred, sub)
            meta = {"dataset": dataset, "split": split, "model": m.name, "n": int(len(sel)), "n_classes": m.n_classes,
                    "top1": 100 * met["acc_avg"], "checkpoint": next(c for c in info["checkpoints"] if c["model"] == m.name),
                    "source": spec["url"], "sha256": spec["sha256"], "tokenizer": TOKENIZER["repo"] + "@" +
                    TOKENIZER["revision"], "max_len": spec["max_len"], "precision": "fp32, eager attention"}
            cp.save_cache(raw / f"{dataset}_{split}__{m.name}.npz", meta, logits=L,
                          labels=y_all[sel].astype(np.int16), ids=ids_all[sel].astype(np.int64),
                          subset=np.arange(m.n_classes, dtype=np.int16))
            row = {"dataset": dataset, "split": split, "model": m.name, "n": int(len(sel)), "top1": 100 * met["acc_avg"],
                   "mean_conf": float(cp.softmax(L).max(1).mean())}
            row["10th_percentile_acc" if dataset == "amazon" else "acc_wg"] = \
                100 * met["10th_percentile_acc" if dataset == "amazon" else "acc_wg"]
            info["accuracy"].append(row)
            if split not in spec["eval_splits"]:
                continue
            ev = pd.read_csv(official / f"{dataset}_{m.name}_{split}_eval.csv")
            orow = ev[ev.epoch == m.epoch]
            for metric in spec["metrics"]:
                off = float(orow[metric].iloc[0]) if len(orow) and metric in orow else float("nan")
                info["reproduction"].append({"dataset": dataset, "model": m.name, "split": split, "epoch": m.epoch,
                                             "metric": metric, "ours": 100 * met[metric], "official": 100 * off,
                                             "diff": 100 * (met[metric] - off), "tol": TOL[metric]})
            if dataset == "amazon":                                   # data identity: reviews per reviewer
                ours = sub[group_col].value_counts()
                cols = [c for c in ev.columns if c.startswith("count_user:")]
                offc = orow[cols].iloc[0] if len(orow) else pd.Series(dtype=float)
                offc = {c[len("count_user:"):]: int(v) for c, v in offc.items() if v > 0}
                same = len(orow) == 1 and offc == {k: int(v) for k, v in ours.items()}
                info["data_checks"].append((f"{split} reviewers and reviews per reviewer equal the official run "
                                            f"({m.name})", same, f"{len(ours)} reviewers, {len(sel)} reviews; "
                                            f"official {len(offc)} reviewers, {sum(offc.values())} reviews"))
                op = pd.read_csv(official / f"{dataset}_{m.name}_{split}_best_pred.csv", header=None)[0].to_numpy()
                info["agreement"].append({"dataset": dataset, "model": m.name, "split": split, "n_official": len(op),
                                          "n": len(sel), "agreement": float(np.mean(op == pred))
                                          if len(op) == len(sel) else float("nan")})
            else:                                                     # data identity: the 16 group sizes
                bad = []
                for g in met["groups"]:
                    oc = float(orow[f"count_{g['group']}"].iloc[0]) if len(orow) else float("nan")
                    oa = float(orow[f"acc_{g['group']}"].iloc[0]) if len(orow) else float("nan")
                    if oc != g["count"]:
                        bad.append(g["group"])
                    info["groups"].append({"dataset": dataset, "split": split, "model": m.name, "group": g["group"],
                                           "count": g["count"], "count_official": oc, "acc": 100 * g["acc"],
                                           "acc_official": 100 * oa, "diff": 100 * (g["acc"] - oa),
                                           "flips": abs(g["acc"] - oa) * g["count"]})
                info["data_checks"].append((f"{split} size and the 16 group sizes equal the official run ({m.name})",
                                            not bad and len(orow) == 1, f"{len(sel)} comments; groups differing: "
                                            f"{bad or 'none'}"))
    st["split_counts"] = counts
    log(f"  [{dataset}] done in {(time.time() - t0) / 60:.1f} min; splits {counts}", flush=True)
    return info


# --------------------------------------------------------------------------- report
def report(infos, tok_rows, report_dir: Path, raw: Path, args, versions, minutes) -> tuple[str, list]:
    import pandas as pd
    report_dir.mkdir(parents=True, exist_ok=True)
    tables = {k: pd.DataFrame([r for i in infos for r in i[k]]) for k in
              ("accuracy", "reproduction", "agreement", "groups", "checkpoints")}
    for k, df in tables.items():
        df.to_csv(report_dir / f"{k}.csv", index=False)
    acc, rep, agr, grp, cks = (tables[k] for k in ("accuracy", "reproduction", "agreement", "groups", "checkpoints"))
    tok = pd.DataFrame([i["tokens"] for i in infos if i.get("tokens")])
    tok.to_csv(report_dir / "tokens.csv", index=False)
    for i in infos:
        (report_dir / f"stream_{i['dataset']}.json").write_text(json.dumps(i.get("stream", {}), indent=1, default=str))
        if "civil_text" in i:
            (report_dir / "civilcomments_text.json").write_text(json.dumps(i["civil_text"], indent=1))
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})
    check("tokenizer and model config equal the pinned Hugging Face revision (git blob SHA-1 and size)",
          bool(tok_rows) and all(r["ok"] for r in tok_rows),
          f"{TOKENIZER['repo']}@{TOKENIZER['revision'][:12]}: " + ", ".join(f"{r['file']} {r['git_sha1'][:12]}"
                                                                            for r in tok_rows))
    for i in infos:
        d, st = i["dataset"], i.get("stream")
        if d not in DATASETS:
            continue
        st = st or {}
        check(f"{d}: archive SHA-256 and size equal the published values", bool(st.get("hash_ok")),
              f"{st.get('sha256')}; {st.get('bytes')} bytes")
        check(f"{d}: every needed file found once", bool(st.get("files_ok")), f"{st.get('seen')}")
        check(f"{d}: every tar header valid", st.get("bad_blocks", 0) == 0, f"{st.get('skipped_bytes', 0)} bytes skipped")
        for name, ok, detail in i.get("data_checks", []):
            check(f"{d}: {name}", bool(ok), detail)
    if len(cks):
        per = cks.groupby("dataset").size()
        check("every checkpoint loads exactly (no missing or unexpected weights)",
              bool((per == len(args.models)).all()), f"{len(cks)} checkpoints; layouts {sorted(set(cks.layout))}; "
              f"attention {sorted(set(map(str, cks.attention)))}")
    if len(rep):
        bad = rep[~(rep["diff"].abs() <= rep["tol"])]
        check("reproduction of the official metrics (average accuracy within 0.5 points, 10th-percentile and "
              "worst-group accuracy within 1.5)", len(bad) == 0, f"{len(rep) - len(bad)} of {len(rep)} within tolerance; "
              f"largest |diff| {rep['diff'].abs().max():.3f} points")
    if len(agr):
        lo = agr.agreement.min()
        check(f"Amazon: predictions equal the official ones review by review (at least {MIN_AGREEMENT:.0%})",
              bool(lo >= MIN_AGREEMENT), f"lowest agreement {lo:.4f}, mean {agr.agreement.mean():.4f}")
    for p in [p for i in infos for p in i["problems"]]:
        check("run problem", False, p)
    pd.DataFrame(checks).to_csv(report_dir / "checks.csv", index=False)
    man = [{"path": f"raw_logits/{p.name}", "bytes": p.stat().st_size, "sha256": bc.sha256_file(p)}
           for p in sorted(raw.glob("*")) if p.is_file() and p.name.split("_")[0] in DATASETS]
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(report_dir / "manifest.csv", index=False)
    (report_dir / "config.json").write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "t_start"},
                                                        "datasets": DATASETS, "tokenizer": TOKENIZER,
                                                        "tokenizer_files": tok_rows, "versions": versions},
                                                       indent=1, default=str))
    L = ["===== WILDS TEXT RESULTS =====",
         f"G6 | runtime {minutes:.0f} min | GPUs {versions.get('gpus')} | torch {versions.get('torch')} | "
         f"transformers {versions.get('transformers')} | tokenizers {versions.get('tokenizers')}"]
    for i in infos:
        st = i.get("stream", {})
        L.append(f"{i['dataset']}: {st.get('bytes', 0) / 1e9:.2f} GB in {st.get('seconds', 0) / 60:.0f} min, format "
                 f"{st.get('format')}, reconnects {st.get('reconnects')}, SHA-256 "
                 f"{'matches' if st.get('hash_ok') else 'DOES NOT MATCH'}; split sizes {st.get('split_counts')}")
    if len(tok):
        L += ["", "TOKENS PER TEXT (after truncation)", tok.round(3).to_string(index=False)]
    if len(cks):
        L += ["", "CHECKPOINTS (official WILDS runs, seed 0)",
              cks[["dataset", "model", "bundle", "epoch", "layout", "n_classes", "sha256"]].to_string(index=False)]
    if len(acc):
        L += ["", "AVERAGE ACCURACY (%)",
              acc.pivot_table(index=["dataset", "split"], columns="model", values="top1", sort=False).round(2).to_string()]
        for col, title in (("10th_percentile_acc", "Amazon 10TH-PERCENTILE REVIEWER ACCURACY (%)"),
                           ("acc_wg", "CivilComments WORST-GROUP ACCURACY (%)")):
            if col in acc:
                a = acc.dropna(subset=[col])
                L += ["", title, a.pivot_table(index="split", columns="model", values=col, sort=False).round(2).to_string()]
        L += ["", "MEAN TOP-1 CONFIDENCE", acc.pivot_table(index=["dataset", "split"], columns="model",
                                                           values="mean_conf", sort=False).round(3).to_string()]
    if len(rep):
        r = rep.copy()
        r["key"] = r.dataset + " " + r.split + " " + r.metric
        L += ["", "REPRODUCTION: ours minus official, points (checkpoint epoch row of the official eval csv)",
              r.pivot_table(index="key", columns="model", values="diff", sort=False).round(3).to_string()]
    if len(agr):
        L += ["", "Amazon AGREEMENT WITH THE OFFICIAL PREDICTIONS (share of reviews with the same rating)",
              agr.pivot_table(index="split", columns="model", values="agreement", sort=False).round(4).to_string()]
    if len(grp):
        g = grp.groupby(["split", "model"], sort=False).agg(max_abs_diff=("diff", lambda s: s.abs().max()),
                                                            max_flips=("flips", "max")).round(3)
        L += ["", "CivilComments 16 GROUPS: largest gap to the official group accuracies", g.to_string()]
    L += ["", "CHECKS"] + [f"  {c['result']:5s} {c['check']}: {c['detail']}" for c in checks]
    L.append("===== END WILDS TEXT RESULTS =====")
    text = "\n".join(L)
    (report_dir / "summary.txt").write_text(text + "\n")
    return text, [c for c in checks if c["result"] != "ok"]


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default="results/wilds_text")
    ap.add_argument("--scratch", default="/tmp/cpshift_wilds_text")
    ap.add_argument("--max-tokens", type=int, default=32768, help="tokens per batch (padded)")
    ap.add_argument("--max-batch", type=int, default=512)
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--codalab", default=CODALAB, help=argparse.SUPPRESS)                  # tests only
    ap.add_argument("--hf-base", default=HF_BASE, help=argparse.SUPPRESS)                  # tests only
    ap.add_argument("--source-json", default=None, help=argparse.SUPPRESS)                # tests only
    ap.add_argument("--spec-json", default=None, help=argparse.SUPPRESS)                  # tests only
    args = ap.parse_args(argv)
    args.t_start = time.time()
    args.source = json.loads(Path(args.source_json).read_text()) if args.source_json else {}
    if args.spec_json:                                       # tests: other sizes, hashes, bundles, tokenizer
        upd = json.loads(Path(args.spec_json).read_text())
        for d, u in upd.get("datasets", {}).items():
            DATASETS[d] = {**DATASETS[d], **u}
        if "tokenizer" in upd:
            TOKENIZER.update(upd["tokenizer"])
    import torch
    vers = bic.versions()
    for mod in ("transformers", "tokenizers", "pandas", "sklearn"):
        try:
            vers[mod] = __import__(mod).__version__
        except ImportError:
            vers[mod] = None
    print("versions:", json.dumps(vers), flush=True)
    raw, report_dir, scratch = Path(args.out_dir) / "raw_logits", Path(args.report_dir), Path(args.scratch)
    for p in (raw, report_dir, scratch):
        p.mkdir(parents=True, exist_ok=True)
    infos, tok_rows = [], []
    try:
        tok_rows = fetch_tokenizer(scratch / "tokenizer", args.hf_base)
        if not all(r["ok"] for r in tok_rows):
            raise ValueError(f"tokenizer files differ from the pinned revision: {tok_rows}")
    except Exception as e:  # noqa: BLE001 - no run without the pinned tokenizer
        infos.append({"dataset": "tokenizer", "problems": [f"tokenizer: {e!r}"], "checkpoints": [], "reproduction": [],
                      "agreement": [], "accuracy": [], "groups": [], "data_checks": [], "tokens": {}})
    else:
        for d in args.datasets:
            print(f"[{d}] {DATASETS[d]['url']}", flush=True)
            try:
                infos.append(run_dataset(d, args, raw, report_dir, scratch / "tokenizer"))
            except Exception as e:  # noqa: BLE001 - reported; the other dataset still runs
                import traceback
                traceback.print_exc()
                infos.append({"dataset": d, "problems": [f"{d}: {e!r}"], "checkpoints": [], "reproduction": [],
                              "agreement": [], "accuracy": [], "groups": [], "data_checks": [], "tokens": {}})
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    text, failed = report(infos, tok_rows, report_dir, raw, args, vers, (time.time() - args.t_start) / 60)
    print(text, flush=True)
    if failed:
        print("RUN NOT COMPLETE: " + "; ".join(c["detail"] if c["check"] == "run problem" else c["check"]
                                               for c in failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
