"""Tests for build_llm_mmlu.py (run G8) with tiny random language models, a tiny tokenizer and a fake MMLU, all
served over local HTTP in the Hugging Face URL layout. No internet or real weights needed.
Run: `python test_llm_mmlu.py`."""
import contextlib
import hashlib
import http.server
import json
import os
import random
import shutil
import tempfile
import threading
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import build_llm_mmlu as bl

# The MMLU authors' categories.py (github.com/hendrycks/test), verbatim; its SHA-256 is checked below
ORIGINAL_CATEGORIES_PY = 'subcategories = {\n    "abstract_algebra": ["math"],\n    "anatomy": ["health"],\n    "astronomy": ["physics"],\n    "business_ethics": ["business"],\n    "clinical_knowledge": ["health"],\n    "college_biology": ["biology"],\n    "college_chemistry": ["chemistry"],\n    "college_computer_science": ["computer science"],\n    "college_mathematics": ["math"],\n    "college_medicine": ["health"],\n    "college_physics": ["physics"],\n    "computer_security": ["computer science"],\n    "conceptual_physics": ["physics"],\n    "econometrics": ["economics"],\n    "electrical_engineering": ["engineering"],\n    "elementary_mathematics": ["math"],\n    "formal_logic": ["philosophy"],\n    "global_facts": ["other"],\n    "high_school_biology": ["biology"],\n    "high_school_chemistry": ["chemistry"],\n    "high_school_computer_science": ["computer science"],\n    "high_school_european_history": ["history"],\n    "high_school_geography": ["geography"],\n    "high_school_government_and_politics": ["politics"],\n    "high_school_macroeconomics": ["economics"],\n    "high_school_mathematics": ["math"],\n    "high_school_microeconomics": ["economics"],\n    "high_school_physics": ["physics"],\n    "high_school_psychology": ["psychology"],\n    "high_school_statistics": ["math"],\n    "high_school_us_history": ["history"],\n    "high_school_world_history": ["history"],\n    "human_aging": ["health"],\n    "human_sexuality": ["culture"],\n    "international_law": ["law"],\n    "jurisprudence": ["law"],\n    "logical_fallacies": ["philosophy"],\n    "machine_learning": ["computer science"],\n    "management": ["business"],\n    "marketing": ["business"],\n    "medical_genetics": ["health"],\n    "miscellaneous": ["other"],\n    "moral_disputes": ["philosophy"],\n    "moral_scenarios": ["philosophy"],\n    "nutrition": ["health"],\n    "philosophy": ["philosophy"],\n    "prehistory": ["history"],\n    "professional_accounting": ["other"],\n    "professional_law": ["law"],\n    "professional_medicine": ["health"],\n    "professional_psychology": ["psychology"],\n    "public_relations": ["politics"],\n    "security_studies": ["politics"],\n    "sociology": ["culture"],\n    "us_foreign_policy": ["politics"],\n    "virology": ["health"],\n    "world_religions": ["philosophy"],\n}\n\ncategories = {\n    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],\n    "humanities": ["history", "philosophy", "law"],\n    "social sciences": ["politics", "culture", "economics", "geography", "psychology"],\n    "other (business, health, misc.)": ["other", "business", "health"],\n}\n'
ORIGINAL_CATEGORIES_SHA256 = "e977fffa5356ab73c7da5e55003af48c2dcc6bf32155c787d0c0f42e76844f76"
SUBJECTS = ["abstract_algebra", "marketing", "philosophy"]
SIZES = {"dev": 5, "validation": 3, "test": 6}


# The original prompt code (hendrycks/test evaluate.py), verbatim except for its imports
choices = ["A", "B", "C", "D"]


def format_subject(subject):
    l = subject.split("_")
    s = ""
    for entry in l:
        s += " " + entry
    return s


def format_example(df, idx, include_answer=True):
    prompt = df.iloc[idx, 0]
    k = df.shape[1] - 2
    for j in range(k):
        prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j+1])
    prompt += "\nAnswer:"
    if include_answer:
        prompt += " {}\n\n".format(df.iloc[idx, k + 1])
    return prompt


def gen_prompt(train_df, subject, k=-1):
    prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(format_subject(subject))
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += format_example(train_df, i)
    return prompt


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@contextlib.contextmanager
def serve(directory):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(directory)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def words(rng, n):
    vocab = ["the", "of", "a", "value", "group", "ring", "market", "price", "virtue", "reason", "is", "which",
             "true", "false", "not", "all", "some", "x", "y", "2", "3", "5", "brand", "ethics", "ideal"]
    return " ".join(rng.choice(vocab) for _ in range(n))


def make_tokenizer(d: Path, with_letters=True):
    """Byte-level BPE trained on MMLU-like text: ' A'..' D' become single tokens (as in real tokenizers)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    rng = random.Random(0)
    corpus = []
    for _ in range(400):
        q = words(rng, 8)
        corpus.append(q + ("\nA. x\nB. y\nC. z\nD. w\nAnswer: " + rng.choice("ABCD") if with_letters else " Answer:"))
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=["<s>", "</s>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>")
    fast.save_pretrained(d)
    return fast


def make_model(d: Path, vocab: int, seed: int, broken=False):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      bos_token_id=0, eos_token_id=1, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg)
    if broken:                                                    # a weight that overflows: non-finite logits
        with torch.no_grad():
            m.lm_head.weight[3, 0] = float("inf")
    m.save_pretrained(d, safe_serialization=True)


def make_world(d: Path):
    """Fake Hugging Face host: tiny models and a fake MMLU at fixed revisions; returns the override files."""
    web = d / "web"
    rng = random.Random(1)
    rev = "0" * 40
    data = web / "datasets" / "cais" / "mmlu" / "resolve" / rev / "all"
    data.mkdir(parents=True)
    files = {}
    for split, n in SIZES.items():
        rows = []
        for s in SUBJECTS:
            for i in range(n):
                rows.append({"question": f"{words(rng, 6)}?", "subject": s,
                             "choices": [words(rng, 2), str(rng.randint(0, 9)), words(rng, 1), f"{i}.5"],
                             "answer": rng.randint(0, 3)})
        p = data / f"{split}-00000-of-00001.parquet"
        pd.DataFrame(rows).to_parquet(p, index=False)
        files[split] = [f"all/{p.name}", sha256(p), p.stat().st_size]
    mmlu = {"revision": rev, "files": files, "subjects": len(SUBJECTS), "shots": 5,
            "counts": {s: n * len(SUBJECTS) for s, n in SIZES.items()}}
    tokdir = d / "tok"
    tok = make_tokenizer(tokdir)
    reg = {}
    for name, seed, broken in (("tiny_a", 1, False), ("tiny_b", 2, False), ("tiny_nan", 3, True)):
        mrev = hashlib.sha1(name.encode()).hexdigest()
        md = web / "test" / name / "resolve" / mrev
        make_model(md, len(tok), seed, broken)
        for f in tokdir.iterdir():
            shutil.copy(f, md / f.name)
        reg[name] = {"repo": f"test/{name}", "revision": mrev, "family": "tiny", "license": "-", "reference": None,
                     "reference_source": "none (test)",
                     "files": {f.name: (["sha256", sha256(f), f.stat().st_size] if f.suffix == ".safetensors" else
                                        ["git", bl.git_blob_sha1(f.read_bytes()), f.stat().st_size])
                               for f in md.iterdir()}}
    return web, mmlu, reg


def args_for(d: Path, url: str, mmlu: dict, reg: dict, out: str, models=("tiny_a", "tiny_b"), devices="cpu,cpu"):
    (d / f"{out}_mmlu.json").write_text(json.dumps(mmlu))
    (d / f"{out}_models.json").write_text(json.dumps(reg))
    return ["--out-dir", str(d / out), "--report-dir", str(d / out / "report"), "--models", *models,
            "--devices", devices, "--models-dir", str(d / f"{out}_scratch"), "--hf-base", url,
            "--mmlu-json", str(d / f"{out}_mmlu.json"), "--models-json", str(d / f"{out}_models.json")]


@contextlib.contextmanager
def kept_mmlu():
    saved = json.loads(json.dumps(bl.MMLU))
    try:
        yield
    finally:
        bl.MMLU.clear()
        bl.MMLU.update(saved)
        bl.MMLU["files"] = {k: tuple(v) for k, v in bl.MMLU["files"].items()}


def run(args):
    with warnings.catch_warnings(), kept_mmlu():
        warnings.simplefilter("ignore")
        return bl.main(args)


# ---------------------------------------------------------------------------------------------------- tests
def test_categories_equal_the_original_file():
    assert hashlib.sha256(ORIGINAL_CATEGORIES_PY.encode()).hexdigest() == ORIGINAL_CATEGORIES_SHA256
    ns = {}
    exec(ORIGINAL_CATEGORIES_PY, ns)
    assert {k: v[0] for k, v in ns["subcategories"].items()} == bl.SUBCATEGORIES
    assert all(len(v) == 1 for v in ns["subcategories"].values()) and ns["categories"] == bl.CATEGORIES
    assert len(bl.SUBCATEGORIES) == 57 and set(bl.SUBCATEGORIES.values()) == set(bl.CATEGORY_OF)


def test_prompt_equals_the_original_code():
    rng = random.Random(3)
    for subject in ("abstract_algebra", "high_school_us_history", "virology"):
        dev = [(words(rng, 7) + "?", [words(rng, 2), "3", words(rng, 1), "0.5"], rng.randint(0, 3))
               for _ in range(5)]
        q, ch = words(rng, 9), [words(rng, 1), words(rng, 3), "12", "none of these"]
        df_dev = pd.DataFrame([[a, *c, "ABCD"[k]] for a, c, k in dev])
        df_test = pd.DataFrame([[q, *ch, "A"]])
        for k in (5, 3, 0):
            ours = bl.gen_prompt(dev, subject, k) + bl.format_example(q, ch)
            orig = gen_prompt(df_dev, subject, k) + format_example(df_test, 0, include_answer=False)
            assert ours == orig, (ours, orig)
    assert bl.gen_prompt([], "abstract_algebra", 0).startswith(
        "The following are multiple choice questions (with answers) about  abstract algebra.\n\n")


def test_registry_pins_are_well_formed():
    hexd = set("0123456789abcdef")
    assert len(bl.MODELS) == 4 and len({v["family"] for v in bl.MODELS.values()}) == 3
    for name, spec in bl.MODELS.items():
        assert "__" not in name and len(spec["revision"]) == 40 and set(spec["revision"]) <= hexd, name
        assert spec["reference"] and spec["reference_source"] and spec["license"], name
        assert "config.json" in spec["files"] and any(p.endswith(".safetensors") for p in spec["files"]), name
        for path, (kind, digest, nbytes) in spec["files"].items():
            assert set(digest) <= hexd and len(digest) == {"sha256": 64, "git": 40}[kind] and nbytes > 0, path
            assert kind == "sha256" or nbytes < 10_000_000, path          # large files are Git LFS (SHA-256)
        weights = sum(n for p, (_, _, n) in spec["files"].items() if p.endswith(".safetensors"))
        assert 3e9 < weights < 9e9, (name, weights)                       # float16 copy fits a 16 GB T4
    for split, (path, digest, nbytes) in bl.MMLU["files"].items():
        assert len(digest) == 64 and nbytes > 1e4 and path.startswith("all/" + split)
    assert sum(bl.MMLU["counts"][s] for s in bl.PREDICT_SPLITS) == 15573


def test_letter_tokens_and_appending():
    from transformers import AutoTokenizer
    with tempfile.TemporaryDirectory() as d:
        make_tokenizer(Path(d) / "ok")
        tok = AutoTokenizer.from_pretrained(Path(d) / "ok")
        ids, toks = bl.letter_token_ids(tok)
        assert len(set(ids)) == 4 and toks == ["ĠA", "ĠB", "ĠC", "ĠD"], toks
        prompts = [bl.gen_prompt([("q?", ["a", "b", "c", "d"], 1)], "marketing", 1) + bl.format_example("x?", list("wxyz"))]
        assert bl.appended_letter_ok(tok, prompts, ids) == (1, 1)
        make_tokenizer(Path(d) / "bad", with_letters=False)
        bad = AutoTokenizer.from_pretrained(Path(d) / "bad")
        try:
            bl.letter_token_ids(bad)
            raise AssertionError("a two-token letter was accepted")
        except ValueError as e:
            assert "tokens for this tokenizer" in str(e)


def test_end_to_end_tiny_models():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        web, mmlu, reg = make_world(d)
        with serve(web) as url:
            assert run(args_for(d, url, mmlu, reg, "g8")) == 0
            rep = d / "g8" / "report"
            ck = pd.read_csv(rep / "checks.csv")
            assert (ck.result == "ok").all(), ck[ck.result != "ok"]
            assert ck.check.str.contains("same prompts").any()
            n = sum(SIZES[s] for s in bl.PREDICT_SPLITS) * len(SUBJECTS)
            z = np.load(d / "g8" / "raw_logits" / "mmlu__tiny_a.npz")
            assert z["logits"].shape == (n, 4) and z["logits"].dtype == np.float32 and z["finite"].all()
            assert list(np.unique(z["split"])) == ["test", "validation"] and (z["shots"] == 5).all()
            assert set(z["category"]) == {"STEM", "humanities", "other (business, health, misc.)"}
            assert (z["letter_mass"] > 0).all() and (z["letter_mass"] <= 1 + 1e-6).all()
            meta = json.loads(str(z["meta"]))
            assert meta["run"] == "G8" and meta["status"] == "complete" and meta["dtype"] == "float32"
            # the saved logits are the model's next-token logits of ' A'..' D' after the original prompt
            mdir = web / "test" / "tiny_a" / "resolve" / reg["tiny_a"]["revision"]
            tok = AutoTokenizer.from_pretrained(mdir)
            model = AutoModelForCausalLM.from_pretrained(mdir).eval()
            frames = {s: pd.read_parquet(web / "datasets" / "cais" / "mmlu" / "resolve" / mmlu["revision"] /
                                         mmlu["files"][s][0]) for s in SIZES}
            dev = {s: [(r.question, list(r.choices), int(r.answer)) for r in g.itertuples()]
                   for s, g in frames["dev"].groupby("subject")}
            letters = [tok(" " + L, add_special_tokens=False)["input_ids"][0] for L in "ABCD"]
            for i in (0, 7, n - 1):
                split, subj, j = str(z["ids"][i]).split("/")
                row = frames[split][frames[split].subject == subj].iloc[int(j)]
                p = gen_prompt(pd.DataFrame([[q, *c, "ABCD"[a]] for q, c, a in dev[subj]]), subj, 5) + \
                    format_example(pd.DataFrame([[row.question, *row.choices, "A"]]), 0, include_answer=False)
                with torch.no_grad():
                    full = model(torch.tensor([tok(p)["input_ids"]])).logits[0, -1]
                assert np.allclose(z["logits"][i], full[letters].numpy(), atol=1e-5), i
                assert z["labels"][i] == row.answer
            acc = pd.read_csv(rep / "accuracy.csv")
            assert len(acc) == 4 and set(acc.split) == {"test", "validation"} and acc.n.sum() == 2 * n
            models = pd.read_csv(rep / "models.csv")
            assert set(models.model) == {"tiny_a", "tiny_b"} and set(models.device) == {"cpu"}
            man = pd.read_csv(rep / "manifest.csv")
            assert len(man) == 2 and all(sha256(d / "g8" / p) == h for p, h in zip(man.path, man.sha256))
            assert (rep / "accuracy.png").stat().st_size > 5000
            assert "===== LLM MMLU RESULTS =====" in (rep / "summary.txt").read_text()
            assert not any((d / "g8_scratch" / "models").rglob("*.safetensors"))   # weights removed after use
            # a second session keeps finished models
            assert run(args_for(d, url, mmlu, reg, "g8", devices="cpu")) == 0
            assert (pd.read_csv(rep / "checks.csv").result == "ok").all()


def test_failures_are_reported():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        web, mmlu, reg = make_world(d)
        with serve(web) as url:
            # 1. an MMLU file differs from its pin: nothing runs
            bad = json.loads(json.dumps(mmlu))
            bad["files"]["test"][1] = "f" * 64
            assert run(args_for(d, url, bad, reg, "c1")) == 1
            ck = pd.read_csv(d / "c1" / "report" / "checks.csv")
            assert ck.detail.str.contains("MMLU not read").any() and not (d / "c1" / "raw_logits").exists()
            # 2. MMLU counts differ from the published ones: nothing runs
            bad = json.loads(json.dumps(mmlu))
            bad["counts"]["test"] += 1
            assert run(args_for(d, url, bad, reg, "c2")) == 1
            ck = pd.read_csv(d / "c2" / "report" / "checks.csv").set_index("check")
            assert ck.loc["MMLU split sizes equal the published ones", "result"] == "CHECK"
            # 3. a model file differs from its pin; 4. accuracy far from the published value; 5. non-finite logits
            r = json.loads(json.dumps(reg))
            r["tiny_b"]["files"]["model.safetensors"][1] = "0" * 64
            r["tiny_a"]["reference"] = 99.0
            assert run(args_for(d, url, mmlu, r, "c3", models=("tiny_a", "tiny_b", "tiny_nan"))) == 1
            ck = pd.read_csv(d / "c3" / "report" / "checks.csv").set_index("check")
            assert ck.loc["tiny_b: predictions written", "result"] == "CHECK"
            assert "pinned" in ck.loc["tiny_b: predictions written", "detail"]
            assert ck.loc["tiny_a: test accuracy within 3 points of the published 5-shot MMLU", "result"] == "CHECK"
            assert ck.loc["tiny_nan: every next-token logit finite (float32)", "result"] == "CHECK"
            assert ck.loc["tiny_a: every next-token logit finite (float32)", "result"] == "ok"
            assert (d / "c3" / "raw_logits" / "mmlu__tiny_a.npz").exists()
            assert not (d / "c3" / "raw_logits" / "mmlu__tiny_b.npz").exists()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)", flush=True)
    print(f"all {len(tests)} tests passed")
