"""build_llm_mmlu.py - run G8: four open language models answering MMLU, 5-shot.

Data: MMLU (Hendrycks et al., ICLR 2021; MIT licence), the copy of its authors' release on Hugging Face (cais/mmlu)
pinned to one revision; each file's SHA-256 and size must match. 57 subjects; test 14,042 and validation 1,531
questions (both predicted), dev 285 (the 5 examples per subject used as shots). Every subject keeps its category
and subcategory from the authors' categories.py (STEM, humanities, social sciences, other), so shifts between
subjects or categories can be studied later.

Prompt: exactly the original evaluation (Hendrycks' evaluate.py): "The following are multiple choice questions
(with answers) about {subject}." then the subject's 5 dev examples with answers, then the question,
"\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer:". Scores: the next-token logits of " A", " B", " C", " D" (as in the original,
which read the log-probabilities of " A".." D"). Shots are dropped only if a prompt exceeds the model's context
(recorded). Every model gets the same prompt text.

Models (none gated; each fits one T4 in float16, the T4 having no bfloat16):
    Qwen3-4B-Base, Qwen3-1.7B-Base (Alibaba, Apache-2.0), Phi-4-mini-instruct (Microsoft, MIT; prompted as the
    base models, without a chat template), Falcon3-3B-Base (TII, Falcon-LLM licence 2.0); each pinned to one
    Hugging Face revision, every file checked (SHA-256 for weights, git blob SHA-1 for small files).

Checks: data and model files as pinned; MMLU counts (57 subjects, 5 shots each, 14,042 / 1,531 questions, 4
choices); each answer letter is one token and appending it adds exactly that token; every logit finite; the same
prompts for every model; test accuracy within 3 points of the developers' published 5-shot MMLU.

Outputs
    <out>/raw_logits/mmlu__<model>.npz   logits (N, 4) for A-D, labels, ids, subject, category, subcategory,
                                         split, shots, tokens, letter_mass (A-D share of the full next-token
                                         distribution), top_is_letter
    <report-dir>/ accuracy.csv, subjects.csv, models.csv, sources.csv, checks.csv, manifest.csv, config.json,
                  accuracy.png, summary.txt

    python build_llm_mmlu.py --out-dir . --report-dir results/llm_mmlu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HF_BASE = "https://huggingface.co"
LETTERS = ("A", "B", "C", "D")
MMLU = {"repo": "cais/mmlu", "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "files": {"dev": ("all/dev-00000-of-00001.parquet",
                          "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f", 76504),
                  "validation": ("all/validation-00000-of-00001.parquet",
                                 "66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef", 408449),
                  "test": ("all/test-00000-of-00001.parquet",
                           "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7", 3504718)},
        "counts": {"dev": 285, "validation": 1531, "test": 14042}, "subjects": 57, "shots": 5}
PREDICT_SPLITS = ("test", "validation")

# subject -> subcategory and subcategory -> category: the MMLU authors' categories.py (hendrycks/test)
SUBCATEGORIES = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics", "business_ethics": "business",
    "clinical_knowledge": "health", "college_biology": "biology", "college_chemistry": "chemistry",
    "college_computer_science": "computer science", "college_mathematics": "math", "college_medicine": "health",
    "college_physics": "physics", "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering", "elementary_mathematics": "math",
    "formal_logic": "philosophy", "global_facts": "other", "high_school_biology": "biology",
    "high_school_chemistry": "chemistry", "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics", "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math", "high_school_microeconomics": "economics", "high_school_physics": "physics",
    "high_school_psychology": "psychology", "high_school_statistics": "math", "high_school_us_history": "history",
    "high_school_world_history": "history", "human_aging": "health", "human_sexuality": "culture",
    "international_law": "law", "jurisprudence": "law", "logical_fallacies": "philosophy",
    "machine_learning": "computer science", "management": "business", "marketing": "business",
    "medical_genetics": "health", "miscellaneous": "other", "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy", "nutrition": "health", "philosophy": "philosophy", "prehistory": "history",
    "professional_accounting": "other", "professional_law": "law", "professional_medicine": "health",
    "professional_psychology": "psychology", "public_relations": "politics", "security_studies": "politics",
    "sociology": "culture", "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
CATEGORIES = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "humanities": ["history", "philosophy", "law"],
    "social sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "other (business, health, misc.)": ["other", "business", "health"],
}
CATEGORY_OF = {sub: cat for cat, subs in CATEGORIES.items() for sub in subs}


def _files(*rows):
    """(path, 'sha256' | 'git', hex digest, bytes) rows -> {path: (kind, digest, bytes)}."""
    return {p: (k, h, n) for p, k, h, n in rows}


QWEN_TOKENIZER = [("merges.txt", "git", "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7", 1671853),
                  ("tokenizer.json", "git", "443909a61d429dff23010e5bddd28ff530edda00", 7031645),
                  ("tokenizer_config.json", "git", "6a3829ee9491f36113e64df37573be81df0366f5", 9678),
                  ("vocab.json", "git", "4783fe10ac3adce15ac8f358ef5462739852c569", 2776833),
                  ("generation_config.json", "git", "cbbb3133034e192527e5321b4c679154e4819ab8", 138)]
MODELS = {
    "qwen3_4b_base": {
        "repo": "Qwen/Qwen3-4B-Base", "revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539", "family": "Qwen3",
        "developer": "Alibaba (Qwen team)", "license": "Apache-2.0", "reference": 72.99,
        "reference_source": "Qwen3 Technical Report (2025), Table 7: MMLU, 5-shot",
        "files": _files(("config.json", "git", "df6b6d9d0d1ce7d1456641adb64a5aefe1c4c9bc", 727),
                        ("model.safetensors.index.json", "git", "4747b0297d3109f14db49886972e3369c9a00b2a", 32819),
                        ("model-00001-of-00003.safetensors", "sha256",
                         "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241", 3957900840),
                        ("model-00002-of-00003.safetensors", "sha256",
                         "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826", 3987450520),
                        ("model-00003-of-00003.safetensors", "sha256",
                         "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965", 99630640),
                        *QWEN_TOKENIZER)},
    "phi4_mini_instruct": {
        "repo": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "family": "Phi-4", "developer": "Microsoft", "license": "MIT", "reference": 67.3,
        "reference_source": "Phi-4-mini-instruct model card: MMLU, 5-shot",
        "files": _files(("config.json", "git", "679e70defca5b399ae9e8ad53ff1176c9d7c6f93", 2504),
                        ("generation_config.json", "git", "43b32d0bc199571e0818489fa01c1002d7a40452", 168),
                        ("added_tokens.json", "git", "af52cde61cc39aca58f7b7f04116b317116e75dd", 249),
                        ("special_tokens_map.json", "git", "156262f7d61a27706bdcad9d117c579e88e2fa27", 587),
                        ("merges.txt", "git", "dcecc4524288b351bbd0da8028e74e9b5bcdb9b5", 2418348),
                        ("vocab.json", "git", "ea953a43348cdb3776cb7fd9ea02e3784febde34", 3910310),
                        ("tokenizer.json", "sha256",
                         "382cc235b56c725945e149cc25f191da667c836655efd0857b004320e90e91ea", 15524095),
                        ("tokenizer_config.json", "git", "f5958080514e266176052f86c80aa53f91ce4ba0", 2932),
                        ("model.safetensors.index.json", "git", "d87cc3650f8e8dec46fc6871826ef30b941d0c94", 16273),
                        ("model-00001-of-00002.safetensors", "sha256",
                         "bc703090b63eda16f639fa4de7ac54635c23105ab1da2f6ec4d3403151d38ee6", 4903637712),
                        ("model-00002-of-00002.safetensors", "sha256",
                         "7ff79b9d2d31076bac2663393451f6530f4fc8ca49b09002116c92c373dba983", 2768428504))},
    "falcon3_3b_base": {
        "repo": "tiiuae/Falcon3-3B-Base", "revision": "092c29e3114ff551bd06b93b85424cdb525d227c", "family": "Falcon3",
        "developer": "Technology Innovation Institute", "license": "TII Falcon-LLM License 2.0", "reference": 55.5,
        "reference_source": "Falcon3-3B-Base model card: MMLU, 5-shot (lm-evaluation-harness, raw)",
        "files": _files(("config.json", "git", "b48fbb6785f6ac538947d3456f16265f81d340f7", 655),
                        ("generation_config.json", "git", "e3244af1c441bc924b4582e121d81804e4903608", 91),
                        ("special_tokens_map.json", "git", "220f2d25715974c52c2d263f523ab419fad51a93", 826),
                        ("tokenizer.json", "git", "08c336b4b25e04ffba3c47693c880747cf010009", 9780754),
                        ("tokenizer_config.json", "git", "305b8ae56f74882288fe05b316fababe95226766", 362401),
                        ("model.safetensors.index.json", "git", "deb9a2c16306eb616f684217c4673d4a4b575d89", 16519),
                        ("model-00001-of-00002.safetensors", "sha256",
                         "8f8a63e9867330c7f211e00479c51d76ca2c24523d40571c651182f270e40363", 4989378032),
                        ("model-00002-of-00002.safetensors", "sha256",
                         "dea5f9d277c03a9f04d80b2c1d065763ffae625f13ceacc05d2429bbb59362ea", 1465955608))},
    "qwen3_1p7b_base": {
        "repo": "Qwen/Qwen3-1.7B-Base", "revision": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "family": "Qwen3",
        "developer": "Alibaba (Qwen team)", "license": "Apache-2.0", "reference": 62.63,
        "reference_source": "Qwen3 Technical Report (2025), Table 8: MMLU, 5-shot",
        "files": _files(("config.json", "git", "78f3deadbfd84408806f8f8c46abbc9647f673d2", 727),
                        ("model.safetensors", "sha256",
                         "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841", 3441185608),
                        *QWEN_TOKENIZER)},
}
TOL = 3.0                     # test accuracy vs the published 5-shot MMLU, points (harnesses differ slightly)


# --------------------------------------------------------------------------- hashing and downloads
def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_digest(path: Path, kind: str) -> str:
    if kind == "git":
        return git_blob_sha1(Path(path).read_bytes())
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 5) -> Path:
    """GET with resume (Range) and retries; the finished file is renamed into place."""
    import urllib.request
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "cpshift-g8"} |
                                         ({"Range": f"bytes={have}-"} if have else {}))
            with urllib.request.urlopen(req, timeout=300) as r:
                if have and r.status != 206:                       # server ignored the range: start again
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - retried, then reported
            last = e
            print(f"    download attempt {attempt} failed: {e!r}", flush=True)
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"download failed: {url} ({last!r})")


def fetch_pinned(repo: str, revision: str, files: dict, dest: Path, base: str, kind_of=None,
                 repo_type: str = "model") -> list[dict]:
    """Download every pinned file of one repository revision and check it; raises on any difference."""
    rows = []
    prefix = "datasets/" if repo_type == "dataset" else ""
    for path, spec in files.items():
        kind, digest, nbytes = spec if kind_of is None else (kind_of, spec[0], spec[1])
        p = Path(dest) / path
        if not (p.exists() and p.stat().st_size == nbytes and file_digest(p, kind) == digest):
            download(f"{base}/{prefix}{repo}/resolve/{revision}/{path}", p)
        got, size = file_digest(p, kind), p.stat().st_size
        rows.append({"file": path, "kind": kind, "digest": got, "bytes": size,
                     "ok": got == digest and size == nbytes})
        if not rows[-1]["ok"]:
            raise ValueError(f"{repo}@{revision[:12]} {path}: {kind} {got} ({size} bytes), pinned {digest} "
                             f"({nbytes} bytes)")
    return rows


# --------------------------------------------------------------------------- MMLU
def format_subject(subject: str) -> str:
    """As in the original code: ' abstract algebra' (each word preceded by a space)."""
    return "".join(" " + w for w in subject.split("_"))


def format_example(question: str, choices, answer=None) -> str:
    p = question
    for j, c in enumerate(choices):
        p += "\n{}. {}".format(LETTERS[j], c)
    p += "\nAnswer:"
    if answer is not None:
        p += " {}\n\n".format(LETTERS[int(answer)])
    return p


def gen_prompt(dev_rows, subject: str, k: int) -> str:
    p = "The following are multiple choice questions (with answers) about {}.\n\n".format(format_subject(subject))
    for q, ch, a in dev_rows[:k]:
        p += format_example(q, ch, a)
    return p


def load_mmlu(data_dir: Path, spec: dict = MMLU) -> dict:
    """{'dev': {subject: [(q, choices, answer)]}, 'questions': DataFrame of the predicted questions}."""
    import pandas as pd
    frames = {s: pd.read_parquet(Path(data_dir) / spec["files"][s][0]) for s in spec["files"]}
    dev = {}
    for q, ch, a, subj in zip(frames["dev"].question, frames["dev"].choices, frames["dev"].answer,
                              frames["dev"].subject):
        dev.setdefault(subj, []).append((str(q), [str(c) for c in ch], int(a)))
    rows = []
    for split in PREDICT_SPLITS:
        df = frames[split]
        seen = {}
        for q, ch, a, subj in zip(df.question, df.choices, df.answer, df.subject):
            i = seen.get(subj, 0)
            seen[subj] = i + 1
            rows.append({"id": f"{split}/{subj}/{i:04d}", "split": split, "subject": subj, "question": str(q),
                         "choices": [str(c) for c in ch], "answer": int(a)})
    qs = pd.DataFrame(rows)
    qs["subcategory"] = qs.subject.map(SUBCATEGORIES)
    qs["category"] = qs.subcategory.map(CATEGORY_OF)
    return {"dev": dev, "questions": qs, "frames": frames}


def mmlu_checks(m: dict, spec: dict = MMLU) -> list[tuple[str, bool, str]]:
    f, qs, dev = m["frames"], m["questions"], m["dev"]
    out = []
    counts = {s: len(f[s]) for s in f}
    out.append(("MMLU split sizes equal the published ones", counts == spec["counts"],
                f"{counts}; published {spec['counts']}"))
    subj = {s: f[s].subject.nunique() for s in f}
    out.append(("every split has all subjects, each with its 5 dev shots",
                all(v == spec["subjects"] for v in subj.values()) and
                all(len(v) == spec["shots"] for v in dev.values()) and set(dev) == set(qs.subject),
                f"subjects per split {subj}; dev shots per subject {sorted({len(v) for v in dev.values()})}"))
    known = set(qs.subject) <= set(SUBCATEGORIES) and qs.category.notna().all()
    out.append(("every subject has its category (MMLU categories.py)", bool(known),
                ", ".join(f"{c} {n}" for c, n in qs.drop_duplicates("subject").category.value_counts().items())))
    ok4 = all(len(c) == 4 for s in f for c in f[s].choices) and all(f[s].answer.between(0, 3).all() for s in f)
    out.append(("every question has 4 choices and an answer A-D", bool(ok4), f"{len(qs)} predicted questions"))
    return out


# --------------------------------------------------------------------------- models (worker side)
def letter_token_ids(tok) -> tuple[list[int], list[str]]:
    ids = []
    for L in LETTERS:
        t = tok(" " + L, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"' {L}' is {len(t)} tokens for this tokenizer")
        ids.append(t[0])
    if len(set(ids)) != 4:
        raise ValueError(f"answer letters share tokens: {ids}")
    return ids, [tok.convert_ids_to_tokens(i) for i in ids]


def appended_letter_ok(tok, prompts, ids) -> tuple[int, int]:
    """Appending ' A'..' D' to a prompt adds exactly that letter's token (the scores read the right token)."""
    good = 0
    for p in prompts:
        base = tok(p)["input_ids"]
        good += all(tok(p + " " + L)["input_ids"] == base + [i] for L, i in zip(LETTERS, ids))
    return good, len(prompts)


def build_prompts(m: dict, tok, max_len: int) -> tuple[list[str], list[list[int]], np.ndarray, np.ndarray]:
    """The prompt (text and tokens) of every predicted question, with shots dropped only if it exceeds the
    context."""
    prompts, tokens, shots, ntok = [], [], [], []
    cache = {}
    for subj, q, ch in zip(m["questions"].subject, m["questions"].question, m["questions"].choices):
        end = format_example(q, ch)
        k = MMLU["shots"]
        while True:
            if (subj, k) not in cache:
                cache[(subj, k)] = gen_prompt(m["dev"][subj], subj, k)
            p = cache[(subj, k)] + end
            t = tok(p)["input_ids"]
            if len(t) <= max_len or k == 0:
                break
            k -= 1
        prompts.append(p)
        tokens.append(t)
        shots.append(k)
        ntok.append(len(t))
    return prompts, tokens, np.array(shots, dtype=np.int8), np.array(ntok, dtype=np.int32)


def run_model(name: str, spec: dict, m: dict, model_dir: Path, device: str, raw_dir: Path, base: str,
              t0: float, budget_h: float) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    info = {"model": name, "repo": spec["repo"], "revision": spec["revision"], "device": device}
    t1 = time.time()
    info["files"] = fetch_pinned(spec["repo"], spec["revision"], spec["files"], model_dir, base)
    info["download_min"] = round((time.time() - t1) / 60, 1)
    tok = AutoTokenizer.from_pretrained(model_dir)
    dev = torch.device(device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    kw = {"attn_implementation": "sdpa"}
    if dev.type == "cuda":
        kw["device_map"] = {"": dev.index or 0}                   # weights go straight to the GPU (less host RAM)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **kw)
    except TypeError:                                              # transformers 4.x names the argument torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, **kw)
    except (ImportError, ValueError):                              # no accelerate: load, then move
        kw.pop("device_map", None)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **kw)
    model = model.to(dev).eval()
    cfg = model.config
    max_len = int(getattr(cfg, "max_position_embeddings", 4096) or 4096)
    ids, toks = letter_token_ids(tok)
    prompts, tokens, shots, ntok = build_prompts(m, tok, max_len)
    sample = [prompts[i] for i in m["questions"].drop_duplicates("subject").index]
    good, n_sample = appended_letter_ok(tok, sample, ids)
    info.update(dtype=str(dtype).replace("torch.", ""), architecture=type(model).__name__,
                params=int(sum(p.numel() for p in model.parameters())), max_len=max_len,
                letter_ids=ids, letter_tokens=toks, appended_ok=good, appended_n=n_sample,
                bos_added=bool(tok("x")["input_ids"][0] == tok.bos_token_id) if tok.bos_token_id is not None else False,
                prompts_sha256=hashlib.sha256("\x00".join(prompts).encode()).hexdigest(),
                shots_reduced=int((shots < MMLU["shots"]).sum()), tokens_mean=float(ntok.mean()),
                tokens_max=int(ntok.max()))
    print(f"  [{name}] {info['architecture']} {info['params'] / 1e9:.2f}B on {device} ({info['dtype']}); letters "
          f"{toks}; prompts: mean {ntok.mean():.0f} tokens, max {ntok.max()}, shots reduced {info['shots_reduced']}",
          flush=True)
    N = len(prompts)
    logits4 = np.zeros((N, 4), dtype=np.float32)
    mass = np.zeros(N, dtype=np.float32)
    top_letter = np.zeros(N, dtype=bool)
    finite = np.ones(N, dtype=bool)
    lid = torch.tensor(ids, device=dev)
    t2, next_log = time.time(), 0.1
    with torch.inference_mode():
        for i, t in enumerate(tokens):
            x = torch.tensor([t], device=dev)
            z = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            finite[i] = bool(torch.isfinite(z).all())
            zl = z[lid]
            logits4[i] = zl.cpu().numpy()
            mass[i] = float(torch.exp(torch.logsumexp(zl, 0) - torch.logsumexp(z, 0)))
            top_letter[i] = bool(torch.isin(torch.argmax(z), lid))
            if (i + 1) / N >= next_log:
                print(f"    [{name}] {i + 1}/{N} questions  {(i + 1) / (time.time() - t2):.1f} q/s", flush=True)
                next_log += 0.1
            if (time.time() - t0) / 3600 > budget_h:
                raise TimeoutError(f"{name}: time budget reached at question {i + 1} of {N}")
    qs = m["questions"]
    labels = qs.answer.to_numpy().astype(np.int8)
    pred = logits4.argmax(1)
    test = (qs.split == "test").to_numpy()
    info.update(minutes=round((time.time() - t2) / 60, 1), nonfinite=int((~finite).sum()),
                test_accuracy=float((pred[test] == labels[test]).mean() * 100),
                letter_mass_mean=float(mass.mean()), top_is_letter_share=float(top_letter.mean()), status="complete")
    meta = {"run": "G8", **{k: v for k, v in info.items() if k != "files"}, "reference": spec.get("reference"),
            "reference_source": spec.get("reference_source"), "mmlu": {k: MMLU[k] for k in ("repo", "revision")}}
    path = raw_dir / f"mmlu__{name}.npz"
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta, default=str)), logits=logits4, labels=labels,
             ids=qs.id.to_numpy().astype(str), subject=qs.subject.to_numpy().astype(str),
             category=qs.category.to_numpy().astype(str), subcategory=qs.subcategory.to_numpy().astype(str),
             split=qs.split.to_numpy().astype(str), shots=shots, tokens=ntok, letter_mass=mass,
             top_is_letter=top_letter, finite=finite)
    os.replace(tmp, path)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [{name}] test accuracy {info['test_accuracy']:.2f}% (published {spec.get('reference')}); "
          f"{info['minutes']:.0f} min", flush=True)
    return info


def worker(args) -> int:
    registry = load_registry(args)
    m = load_mmlu(Path(args.data_dir))
    raw_dir = Path(args.out_dir) / "raw_logits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    infos = Path(args.out_dir) / "llm_info"
    infos.mkdir(parents=True, exist_ok=True)
    t0 = float(args.t0)
    for name in args.models:
        out = infos / f"{name}.json"
        if (raw_dir / f"mmlu__{name}.npz").exists() and out.exists() and \
                json.loads(out.read_text()).get("status") == "complete":
            print(f"  [{name}] done already - skipping", flush=True)
            continue
        mdir = Path(args.models_dir) / name
        try:
            info = run_model(name, registry[name], m, mdir, args.device, raw_dir, args.hf_base, t0,
                             args.time_budget_h)
        except Exception as e:  # noqa: BLE001 - recorded and reported by the main process
            info = {"model": name, "status": "failed", "error": repr(e)[:2000]}
            print(f"  [{name}] FAILED: {e!r}", flush=True)
        out.write_text(json.dumps(info, indent=1, default=str))
        if not args.keep_models:
            shutil.rmtree(mdir, ignore_errors=True)
    return 0


# --------------------------------------------------------------------------- main process
def load_registry(args) -> dict:
    reg = {k: dict(v) for k, v in MODELS.items()}
    if getattr(args, "models_json", None):                      # tests only
        for k, v in json.loads(Path(args.models_json).read_text()).items():
            v["files"] = {p: tuple(s) for p, s in v["files"].items()}
            reg[k] = v
    return reg


def assign(names, registry, devices) -> dict:
    """Largest models first, each to the device with the least work so far (by weight bytes)."""
    load = {d: 0 for d in devices}
    out = {d: [] for d in devices}
    size = {n: sum(s[2] for s in registry[n]["files"].values()) for n in names}
    for n in sorted(names, key=lambda n: -size[n]):
        d = min(devices, key=lambda d: load[d])
        out[d].append(n)
        load[d] += size[n]
    return out


def launch_workers(args, plan: dict, data_dir: Path, t0: float) -> list[int]:
    procs = []
    for k, (device, names) in enumerate(plan.items()):
        if not names:
            continue
        env = dict(os.environ)
        dev = device
        if device.startswith("cuda"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":")[1]
            dev = "cuda:0"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", dev, "--models", *names,
               "--data-dir", str(data_dir), "--out-dir", args.out_dir, "--models-dir", str(Path(args.models_dir) / str(k)),
               "--hf-base", args.hf_base, "--t0", str(t0), "--time-budget-h", str(args.time_budget_h)]
        if args.models_json:
            cmd += ["--models-json", args.models_json]
        if args.mmlu_json:
            cmd += ["--mmlu-json", args.mmlu_json]
        if args.keep_models:
            cmd += ["--keep-models"]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        def pump(p=p, tag=f"[{device}]"):
            for line in p.stdout:
                print(tag, line, end="", flush=True)
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        procs.append((p, th))
    codes = []
    for p, th in procs:
        codes.append(p.wait())
        th.join()
    return codes


def accuracy_plot(acc, models, registry, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = list(CATEGORIES)
    t = acc[acc.split == "test"].set_index("model")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / (len(cats) + 1)
    cols = ["#2b6cb0", "#b7791f", "#2f855a", "#805ad5", "#4a5568"]
    x = np.arange(len(models))
    for j, c in enumerate(cats + ["all"]):
        col = "acc" if c == "all" else f"acc_{c}"
        ax.bar(x + (j - len(cats) / 2) * w, [t.loc[m, col] if m in t.index else np.nan for m in models], w,
               color=cols[j], label=c.split(" (")[0])
    ax.scatter(x + (len(cats) / 2) * w, [registry[m].get("reference", np.nan) for m in models], marker="_", s=300,
               color="k", zorder=3, label="published 5-shot MMLU")
    ax.axhline(25, ls=":", color="0.6", lw=1)
    ax.set_xticks(x, models)
    ax.set_ylabel("MMLU test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.set_title("G8: MMLU 5-shot accuracy by category (dotted line: chance)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(args, registry, data_rows, mmlu_rows, infos, t0, vers, problems) -> int:
    import pandas as pd
    out, rep = Path(args.out_dir), Path(args.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})
    check("MMLU files equal the pinned revision (SHA-256 and size)", all(r["ok"] for r in data_rows),
          f"{MMLU['repo']}@{MMLU['revision'][:12]}: " + ", ".join(f"{r['file'].split('/')[-1]} {r['digest'][:12]}"
                                                                for r in data_rows))
    for name, ok, detail in mmlu_rows:
        check(name, ok, detail)
    acc_rows, subj_rows, model_rows, prompt_hashes = [], [], [], {}
    for name in args.models:
        spec, info = registry[name], infos.get(name, {"status": "missing"})
        if info.get("status") != "complete":
            check(f"{name}: predictions written", False, info.get("error", info.get("status")))
            continue
        nfiles = len(info["files"])
        check(f"{name}: model files equal the pinned revision", all(f["ok"] for f in info["files"]),
              f"{spec['repo']}@{spec['revision'][:12]}: {nfiles} files, "
              f"{sum(f['bytes'] for f in info['files']) / 1e9:.2f} GB")
        check(f"{name}: each answer letter is one token, and appending it adds exactly that token",
              info["appended_ok"] == info["appended_n"],
              f"tokens {info['letter_tokens']}; {info['appended_ok']} of {info['appended_n']} prompts")
        check(f"{name}: every next-token logit finite ({info['dtype']})", info["nonfinite"] == 0,
              f"{info['nonfinite']} questions with a non-finite logit")
        ref = spec.get("reference")
        if ref is not None:
            check(f"{name}: test accuracy within {TOL:g} points of the published 5-shot MMLU",
                  abs(info["test_accuracy"] - ref) <= TOL,
                  f"{info['test_accuracy']:.2f} vs {ref:.2f} ({info['test_accuracy'] - ref:+.2f}; "
                  f"{spec.get('reference_source')})")
        prompt_hashes[name] = info["prompts_sha256"]
        z = np.load(out / "raw_logits" / f"mmlu__{name}.npz")
        df = pd.DataFrame({"split": z["split"], "subject": z["subject"], "category": z["category"],
                           "correct": z["logits"].argmax(1) == z["labels"],
                           "conf": np.exp(z["logits"] - np.logaddexp.reduce(z["logits"], axis=1, keepdims=True)).max(1),
                           "mass": z["letter_mass"], "top": z["top_is_letter"], "shots": z["shots"],
                           "tokens": z["tokens"]})
        for split, g in df.groupby("split", sort=False):
            r = {"model": name, "split": split, "n": len(g), "acc": g.correct.mean() * 100,
                 "acc_macro_subject": g.groupby("subject").correct.mean().mean() * 100,
                 "mean_conf": g.conf.mean(), "letter_mass": g.mass.mean(), "top_is_letter": g.top.mean(),
                 "shots_reduced": int((g.shots < MMLU["shots"]).sum()), "tokens_mean": g.tokens.mean()}
            for c in CATEGORIES:
                r[f"acc_{c}"] = g[g.category == c].correct.mean() * 100
            acc_rows.append(r)
            for s, gs in g.groupby("subject"):
                subj_rows.append({"model": name, "split": split, "subject": s, "category": gs.category.iloc[0],
                                  "n": len(gs), "acc": gs.correct.mean() * 100, "mean_conf": gs.conf.mean()})
        model_rows.append({"model": name, **{k: spec.get(k) for k in ("repo", "revision", "family", "developer",
                                                                     "license", "reference", "reference_source")},
                           **{k: info.get(k) for k in ("architecture", "params", "dtype", "max_len", "bos_added",
                                                       "letter_tokens", "letter_ids", "tokens_mean", "tokens_max",
                                                       "shots_reduced", "test_accuracy", "minutes", "download_min",
                                                       "device")},
                           "weights_gb": sum(f["bytes"] for f in info["files"]) / 1e9})
    if len(prompt_hashes) > 1:
        same = len(set(prompt_hashes.values())) == 1
        check("every model saw the same prompts (SHA-256 of all prompt texts)", same,
              ", ".join(f"{k} {v[:12]}" for k, v in prompt_hashes.items()))
    for p in problems:
        check("run problem", False, p)

    acc = pd.DataFrame(acc_rows)
    acc.to_csv(rep / "accuracy.csv", index=False)
    pd.DataFrame(subj_rows).to_csv(rep / "subjects.csv", index=False)
    pd.DataFrame(model_rows).to_csv(rep / "models.csv", index=False)
    pd.DataFrame(data_rows).to_csv(rep / "sources.csv", index=False)
    pd.DataFrame(checks).to_csv(rep / "checks.csv", index=False)
    man = [{"path": f"raw_logits/{p.name}", "bytes": p.stat().st_size, "sha256": file_digest(p, "sha256")}
           for p in sorted((out / "raw_logits").glob("mmlu__*.npz")) if p.stem.split("__")[1] in args.models]
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(rep / "manifest.csv", index=False)
    (rep / "config.json").write_text(json.dumps({"models": list(args.models), "mmlu": MMLU, "tolerance": TOL,
                                                "devices": args.devices, "time_budget_h": args.time_budget_h,
                                                "registry": {k: {kk: vv for kk, vv in registry[k].items()
                                                                 if kk != "files"} for k in args.models},
                                                "versions": vers, "runtime_min": round((time.time() - t0) / 60, 1)},
                                               indent=1, default=str))
    if not acc.empty:
        try:
            accuracy_plot(acc, [m for m in args.models if m in set(acc.model)], registry, rep / "accuracy.png")
        except Exception as e:  # noqa: BLE001 - a convenience
            print("plot failed:", repr(e))

    pd.set_option("display.width", 200)
    lines = ["===== LLM MMLU RESULTS =====",
             f"G8 | runtime {(time.time() - t0) / 60:.0f} min | GPUs {vers.get('gpus')} | torch {vers.get('torch')} | "
             f"transformers {vers.get('transformers')} | tokenizers {vers.get('tokenizers')}",
             f"MMLU {MMLU['repo']}@{MMLU['revision'][:12]}: " + ", ".join(f"{s} {n}" for s, n in MMLU["counts"].items())]
    if not acc.empty:
        cols = ["model", "split", "n", "acc", "acc_macro_subject"] + [f"acc_{c}" for c in CATEGORIES] + \
               ["mean_conf", "letter_mass", "top_is_letter", "tokens_mean"]
        t = acc[cols].copy()
        t.columns = [c.replace("acc_other (business, health, misc.)", "acc_other").replace("acc_social sciences",
                                                                                        "acc_social") for c in cols]
        lines += ["", "ACCURACY (%; MMLU 5-shot) AND CONFIDENCE", t.round(3).to_string(index=False)]
    if model_rows:
        mr = pd.DataFrame(model_rows)[["model", "architecture", "params", "dtype", "letter_tokens", "reference",
                                       "test_accuracy", "minutes"]]
        lines += ["", "MODELS", mr.round(2).to_string(index=False)]
    lines += ["", "CHECKS"] + [f"  {r['result']:<5} {r['check']}: {r['detail']}" for r in checks]
    lines += [f"files written: {len(man)} ({sum(r['bytes'] for r in man) / 1e6:.1f} MB), SHA-256 in manifest.csv",
              "===== END LLM MMLU RESULTS ====="]
    text = "\n".join(lines)
    (rep / "summary.txt").write_text(text + "\n")
    print(text, flush=True)
    bad = [r["check"] for r in checks if r["result"] != "ok"]
    if bad:
        print("RUN NOT COMPLETE: " + "; ".join(bad[:8]), flush=True)
        return 1
    return 0


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "torch", "transformers", "tokenizers", "pyarrow"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        out["gpus"] = []
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default="results/llm_mmlu")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--devices", default=None, help="comma-separated, e.g. cuda:0,cuda:1 (default: every GPU)")
    ap.add_argument("--models-dir", default=None, help="where weights are downloaded (default: scratch)")
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--device", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--data-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--hf-base", default=HF_BASE, help=argparse.SUPPRESS)                 # tests: local server
    ap.add_argument("--models-json", default=None, help=argparse.SUPPRESS)                # tests: tiny models
    ap.add_argument("--mmlu-json", default=None, help=argparse.SUPPRESS)                  # tests: fake MMLU
    args = ap.parse_args(argv)
    if args.mmlu_json:
        MMLU.update(json.loads(Path(args.mmlu_json).read_text()))
        MMLU["files"] = {k: tuple(v) for k, v in MMLU["files"].items()}
    if args.worker:
        return worker(args)

    t0 = time.time()
    vers = versions()
    print("versions:", json.dumps(vers), flush=True)
    registry = load_registry(args)
    unknown = [m for m in args.models if m not in registry]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    import torch
    devices = args.devices.split(",") if args.devices else \
        [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    args.devices = devices
    scratch = Path(args.models_dir or (Path("/tmp") / "cpshift_llm"))
    scratch.mkdir(parents=True, exist_ok=True)
    print(f"scratch: {scratch} ({shutil.disk_usage(scratch).free / 1e9:.0f} GB free)", flush=True)
    args.models_dir = str(scratch / "models")
    problems = []
    data_dir = scratch / "mmlu"
    try:
        pins = {v[0]: ("sha256", v[1], v[2]) for v in MMLU["files"].values()}
        data_rows = fetch_pinned(MMLU["repo"], MMLU["revision"], pins, data_dir, args.hf_base, repo_type="dataset")
    except Exception as e:  # noqa: BLE001
        problems.append(f"MMLU not read: {e!r}")
        return report(args, registry, [], [], {}, t0, vers, problems)
    m = load_mmlu(data_dir)
    mmlu_rows = mmlu_checks(m)
    if not all(ok for _, ok, _ in mmlu_rows):
        problems.append("MMLU differs from the published counts: no model was run")
        return report(args, registry, data_rows, mmlu_rows, {}, t0, vers, problems)
    print(f"MMLU: {len(m['questions'])} questions to predict ({', '.join(f'{s} {n}' for s, n in MMLU['counts'].items())})",
          flush=True)
    plan = assign(args.models, registry, devices)
    print("plan:", json.dumps(plan), flush=True)
    codes = launch_workers(args, plan, data_dir, t0)
    if any(codes):
        problems.append(f"a worker exited with code {codes}")
    infos = {}
    for name in args.models:
        p = Path(args.out_dir) / "llm_info" / f"{name}.json"
        infos[name] = json.loads(p.read_text()) if p.exists() else {"status": "missing"}
    return report(args, registry, data_rows, mmlu_rows, infos, t0, vers, problems)


if __name__ == "__main__":
    sys.exit(main())
