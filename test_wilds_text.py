"""Tests for build_wilds_text.py (run G6) on fake WILDS text archives, fake CodaLab bundles and a fake Hugging Face
tokenizer revision in the real formats, served over local HTTP, with small random DistilBERT checkpoints in the
four WILDS checkpoint layouts. The official files are made by an independent reference: the transformers fast
tokenizer called as WILDS calls it (padding to the full length) and plain loops for the WILDS metrics.
Run: `python test_wilds_text.py`."""
import csv
import gzip
import hashlib
import http.server
import io
import json
import tarfile
import tempfile
import threading
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import build_imagenet_c as bc
import build_wilds_text as bt

WORDS = ["the", "good", "bad", "movie", "book", "great", "not", "nice", "toxic", "idiot", "love", "hate", "is", "a",
         "this", "very", "cafe", "and", "you", "they", "black", "white", "muslim", "christian", "gay", "women", "men"]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, "##s", "##ly", "!", ",", ".", "?", "'"]
MAX_LEN = {"amazon": 24, "civilcomments": 16}
REPO, REV = "fake/distilbert", "0" * 40


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class serve:
    def __init__(self, directory):
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(directory)))
        self.srv.handle_error = lambda *a: None

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.srv.server_address[1]}"

    def __exit__(self, *a):
        self.srv.shutdown()


# --------------------------------------------------------------------------- fake tokenizer and models
def write_tokenizer(d: Path) -> dict:
    """tokenizer.json in the layout of distilbert-base-uncased (BERT normalizer, WordPiece, [CLS] $A [SEP])."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
    d.mkdir(parents=True, exist_ok=True)
    v = {w: i for i, w in enumerate(VOCAB)}
    tok = Tokenizer(models.WordPiece(v, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                       special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.decoder = decoders.WordPiece()
    tok.save(str(d / "tokenizer.json"))
    (d / "vocab.txt").write_text("\n".join(VOCAB) + "\n")
    (d / "tokenizer_config.json").write_text('{"do_lower_case": true}')
    (d / "config.json").write_text(json.dumps({"model_type": "distilbert", "vocab_size": len(VOCAB), "dim": 32,
                                               "n_layers": 2, "n_heads": 2, "hidden_dim": 64,
                                               "max_position_embeddings": 64, "pad_token_id": 0}))
    return {f: (bt.git_blob_sha1((d / f).read_bytes()), (d / f).stat().st_size) for f in bt.TOKENIZER["files"]}


def reference_tokenizer(d: Path):
    from transformers import PreTrainedTokenizerFast
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"), pad_token="[PAD]", unk_token="[UNK]",
                                       cls_token="[CLS]", sep_token="[SEP]")


def make_net(tok_dir: Path, n_classes: int, layout: str, seed: int):
    import torch
    from transformers import DistilBertForSequenceClassification, DistilBertModel
    torch.manual_seed(seed)
    cfg = bt.make_config(tok_dir, n_classes)
    if layout == "featurizer":
        return DistilBertModel(cfg).eval(), torch.nn.Linear(cfg.dim, n_classes).eval()
    return DistilBertForSequenceClassification(cfg).eval(), None


def wilds_checkpoint(net, head, algo: str, epoch: int, position_ids=False):
    """A checkpoint dict as WILDS saves it: {'algorithm': state_dict, 'epoch', 'best_val_metric'}."""
    import torch
    sd = net.state_dict()
    if algo == "deepcoral":
        hs = head.state_dict()
        alg = {f"featurizer.{k}": v for k, v in sd.items()}
        alg.update({f"classifier.{k}": v for k, v in hs.items()})
        alg.update({f"model.0.{k}": v for k, v in sd.items()})
        alg.update({f"model.1.{k}": v for k, v in hs.items()})
        if position_ids:
            alg["model.0.embeddings.position_ids"] = torch.arange(64).unsqueeze(0)
    elif algo == "irm":
        alg = {f"model.module.{k}": v for k, v in sd.items()}
    else:
        alg = {f"model.{k}": v for k, v in sd.items()}
        if position_ids:
            alg["model.distilbert.embeddings.position_ids"] = torch.arange(64).unsqueeze(0)
        if algo == "groupdro":
            alg["group_weights"] = torch.ones(4) / 4
    return {"algorithm": alg, "epoch": epoch, "best_val_metric": np.float64(0.5)}


def reference_logits(net, head, ref_tok, texts, max_len):
    """WILDS evaluation written independently: padding to max_length, the whole batch at once, fp32 CPU."""
    import torch
    enc = ref_tok(list(texts), padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    x = torch.stack((enc["input_ids"], enc["attention_mask"]), dim=2)
    with torch.inference_mode():
        if head is None:
            return net(input_ids=x[:, :, 0], attention_mask=x[:, :, 1])[0].numpy()
        return head(net(input_ids=x[:, :, 0], attention_mask=x[:, :, 1])[0][:, 0]).numpy()


# --------------------------------------------------------------------------- fake data
def fake_text(rng, long_share=0.2):
    n = int(rng.integers(30, 60)) if rng.random() < long_share else int(rng.integers(0, 12))
    words = [str(rng.choice(WORDS)) for _ in range(n)]
    if words and rng.random() < 0.3:
        words[0] = words[0].upper()
    if words and rng.random() < 0.2:
        words.insert(int(rng.integers(0, len(words))), 'He said "hi",\nthen left')
    if rng.random() < 0.1:
        words.append("Café ü 🙂")
    return " ".join(words) + ("!" if rng.random() < 0.5 else "")


def fake_amazon(rng):
    """reviews.csv + splits/user.csv; unlabeled (-1 and an unlabeled code) rows interleaved."""
    rows, split = [], []
    users = {"train": ["U1", "U2", "U3"], "val": ["V1", "V2"], "id_val": ["U1", "U2", "U3"], "test": ["T1", "T2"],
             "id_test": ["U1", "U2", "U3"]}
    codes = bt.DATASETS["amazon"]["split_codes"]
    for s, us in users.items():
        for u in us:
            for _ in range(int(rng.integers(4, 9))):
                rows.append((s, u))
    rows += [("unlabeled", "X9")] * 15
    order = rng.permutation(len(rows))
    recs = []
    for i in order:
        s, u = rows[i]
        split.append(codes.get(s, -1 if rng.random() < 0.5 else 13))
        recs.append({"reviewerID": u, "asin": f"P{int(rng.integers(0, 9))}", "overall": float(rng.integers(1, 6)),
                     "reviewText": fake_text(rng), "summary": "fine", "reviewTime": "01 1, 2015",
                     "unixReviewTime": 1420070400, "verified": bool(rng.random() < 0.5),
                     "category": str(rng.choice(["Books", "Toys"])), "reviewYear": 2015})
    reviews = pd.DataFrame(recs).to_csv(index=False, quoting=csv.QUOTE_NONNUMERIC).encode()
    user = pd.DataFrame({"split": split, "clean": 1}).to_csv(index=False).encode()
    return reviews, user


def fake_civil(rng, empty_text="ok"):
    """all_data_with_identities.csv: unnamed index column; every split has all 16 evaluation groups; one comment per
    split is the word "None" (text for pandas 1.x, missing for pandas >= 2.0)."""
    recs = []
    for s, reps in (("train", 2), ("val", 2), ("test", 3)):
        for _ in range(reps):
            for v in bt.IDENTITY:
                for y in (0, 1):
                    r = {"comment_text": fake_text(rng) or "ok", "split": s, "toxicity": (0.6 + 0.3 * rng.random()) if y
                         else 0.45 * rng.random()}
                    for w in bt.IDENTITY:
                        r[w] = float(rng.uniform(0.5, 1.0)) if w == v else (0.0 if rng.random() < 0.8 else 0.3)
                    for a in ("identity_any", "severe_toxicity", "obscene", "threat", "insult", "identity_attack",
                              "sexual_explicit"):
                        r[a] = float(rng.random())
                    recs.append(r)
        for k in range(5):                                         # comments without identity mentions
            recs.append({"comment_text": "None" if k == 0 else (empty_text if k == 1 and s == "test" else
                                                                (fake_text(rng) or "ok")),
                         "split": s, "toxicity": float(rng.random()), **{w: 0.0 for w in bt.IDENTITY}})
    df = pd.DataFrame(recs).sample(frac=1, random_state=4).reset_index(drop=True)
    df.index = df.index + 100                                        # the file index is not the row position
    return df.to_csv().encode()


def tar_gz(path: Path, top: str, members: list):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(f"{top}/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    path.write_bytes(gzip.compress(raw.getvalue()))


def official_files(dataset, df, texts, bdir: Path, net, head, ref_tok, epoch, offset=0.0, bad_count=False):
    """{split}_eval.csv (all epochs; the checkpoint epoch holds the reference metrics) and Amazon best_pred files."""
    spec = bt.DATASETS[dataset]
    for split in spec["eval_splits"]:
        sel = np.flatnonzero(df.wilds_split.to_numpy() == split)
        pred = reference_logits(net, head, ref_tok, [texts[i] for i in sel], MAX_LEN[dataset]).argmax(1)
        y = df.y.to_numpy()[sel]
        ok = (pred == y).astype(float)
        row = {"epoch": epoch, "acc_avg": ok.mean() + offset}
        if dataset == "amazon":
            accs = {}
            for u in sorted(set(df.reviewerID)):
                m = df.reviewerID.to_numpy()[sel] == u
                row[f"acc_user:{u}"] = ok[m].mean() if m.any() else 0.0
                row[f"count_user:{u}"] = float(m.sum()) + (1.0 if bad_count and m.any() and u == "T1" else 0.0)
                if m.any():
                    accs[u] = ok[m].mean()
            row["acc_wg"] = min(accs.values())
            row["10th_percentile_acc"] = float(np.percentile(list(accs.values()), 10))
            pd.DataFrame(pred).to_csv(bdir / spec["pred_file"].format(split=split), index=False, header=False)
        else:
            worst = 1.0
            for v in bt.IDENTITY:
                for yv in (0, 1):
                    m = (df[v].to_numpy()[sel] >= 0.5) & (y == yv)
                    row[f"acc_y:{yv}_{v}:1"], row[f"count_y:{yv}_{v}:1"] = ok[m].mean(), float(m.sum())
                    worst = min(worst, ok[m].mean())
            row["acc_wg"] = worst
        rows = [{k: (v if e == epoch else float(np.random.default_rng(e).random())) for k, v in row.items()}
                for e in range(3)]
        for e, r in enumerate(rows):
            r["epoch"] = e
        pd.DataFrame(rows).to_csv(bdir / f"{split}_eval.csv", index=False)


def wilds_view(dataset, files: dict):
    """The labeled rows as WILDS orders them, written independently of build_wilds_text."""
    if dataset == "amazon":
        rev = pd.read_csv(io.BytesIO(files["reviews.csv"]), dtype=bt.AMAZON_DTYPES, keep_default_na=False,
                          na_values=[], quoting=csv.QUOTE_NONNUMERIC)
        sp = pd.read_csv(io.BytesIO(files["splits/user.csv"]))["split"].to_numpy()
        rev = rev[sp != -1]
        sp = sp[sp != -1]
        names = {v: k for k, v in bt.DATASETS["amazon"]["split_codes"].items()}
        keep = np.isin(sp, list(names))
        rev = rev[keep].reset_index(drop=True)
        rev["wilds_split"] = [names[c] for c in sp[keep]]
        rev["y"] = rev.overall.astype(int) - 1
        return rev, rev.reviewText.tolist()
    pandas1_na = ["-1.#IND", "1.#QNAN", "1.#IND", "-1.#QNAN", "#N/A N/A", "#N/A", "N/A", "n/a", "NA", "<NA>", "#NA",
                  "NULL", "null", "NaN", "-NaN", "nan", "-nan", ""]          # pandas 1.5 STR_NA_VALUES
    df = pd.read_csv(io.BytesIO(files["all_data_with_identities.csv"]), index_col=0, keep_default_na=False,
                     na_values=pandas1_na)
    df["wilds_split"] = df.split
    df["y"] = (df.toxicity >= 0.5).astype(int)
    return df.reset_index(drop=True), df.comment_text.tolist()


def make_world(d: Path, rng, offsets=None, bad_hash=None, bad_arch=None, bad_token=False, bad_count=False,
               drop_file=None, bad_size=None, empty_text=False):
    import torch
    web = d / "web"
    tok_dir = d / "tok_src"
    tok_files = write_tokenizer(tok_dir)
    hf = web / REPO / "resolve" / REV
    hf.mkdir(parents=True, exist_ok=True)
    for f in bt.TOKENIZER["files"]:
        (hf / f).write_bytes((tok_dir / f).read_bytes())
    if bad_token:
        (hf / "vocab.txt").write_bytes((tok_dir / "vocab.txt").read_bytes().replace(b"movie", b"mooie"))
    ref_tok = reference_tokenizer(tok_dir)
    spec, sources = {"datasets": {}, "tokenizer": {"repo": REPO, "revision": REV, "files": tok_files}}, {}
    for dataset in ("civilcomments", "amazon"):
        if dataset == "amazon":
            reviews, user = fake_amazon(rng)
            files = {"reviews.csv": reviews, "splits/user.csv": user}
            members = [("RELEASE_v2.1.txt", b"v2.1: Added unlabeled sets."), ("reviews.csv", reviews),
                       ("splits/time.csv", b"split\n0\n"), ("splits/user.csv", user)]
            top, n_classes = "amazon_v2.1", 5
        else:
            files = {"all_data_with_identities.csv": fake_civil(rng, empty_text="" if empty_text else "ok")}
            members = [("RELEASE_v1.0.txt", b"v1.0"), ("all_data_with_identities.csv", files["all_data_with_identities.csv"])]
            top, n_classes = "civilcomments_v1.0", 2
        if drop_file == dataset:
            members = [m for m in members if m[0] != "splits/user.csv"]
        arc = web / f"{dataset}.tar.gz"
        tar_gz(arc, top, members)
        df, texts = wilds_view(dataset, files)
        texts = [t if isinstance(t, str) else "" for t in texts]          # the empty_text case stops before use
        sizes = {s: int((df.wilds_split == s).sum()) for s in bt.DATASETS[dataset]["splits"]}
        if bad_size == dataset:
            sizes["test"] += 1
        models = {}
        for j, (algo, (bundle, fname, _)) in enumerate(bt.DATASETS[dataset]["models"].items()):
            layout = "featurizer" if algo == "deepcoral" else "classifier"
            net, head = make_net(tok_dir, n_classes, layout, seed=10 * j + len(dataset))
            ck = wilds_checkpoint(net, head, algo, epoch=1, position_ids=(algo in ("erm", "deepcoral")))
            if bad_arch == (dataset, algo):
                k = next(k for k in ck["algorithm"] if k.endswith("q_lin.weight"))
                ck["algorithm"][k] = torch.zeros(8, 8)
            bdir = web / "rest" / "bundles" / bundle / "contents" / "blob"
            bdir.mkdir(parents=True, exist_ok=True)
            torch.save(ck, bdir / fname)
            models[algo] = (bundle, fname, (bdir / fname).stat().st_size)
            official_files(dataset, df, texts, bdir, net, head, ref_tok, epoch=1,
                           offset=(offsets or {}).get((dataset, algo), 0.0), bad_count=bad_count)
        spec["datasets"][dataset] = {"sha256": "0" * 64 if bad_hash == dataset else hashlib.sha256(arc.read_bytes()).hexdigest(),
                                     "bytes": arc.stat().st_size, "models": models, "max_len": MAX_LEN[dataset],
                                     "split_sizes": sizes}
        sources[dataset] = f"{dataset}.tar.gz"
    (d / "spec.json").write_text(json.dumps(spec))
    return sources


def _run(d: Path, url: str, sources: dict, extra=()):
    (d / "sources.json").write_text(json.dumps({k: [f"{url}/{v}"] for k, v in sources.items()}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bt.main(["--out-dir", str(d / "out"), "--report-dir", str(d / "rep"), "--scratch", str(d / "scratch"),
                        "--codalab", url + "/rest/bundles/{}/contents/blob/{}",
                        "--hf-base", url + "/{repo}/resolve/{revision}/{file}",
                        "--source-json", str(d / "sources.json"), "--spec-json", str(d / "spec.json"),
                        "--max-tokens", "64", "--max-batch", "8", *extra])


def _restore():
    import importlib
    importlib.reload(bt)


# --------------------------------------------------------------------------- unit tests
def test_tokenizer_equals_the_wilds_call():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_tokenizer(d)
        ref = reference_tokenizer(d)
        texts = [fake_text(rng, long_share=0.5) for _ in range(200)] + ["", "  ", "UPPER Café!", "x" * 50]
        flat, off, lengths, trunc = bt.tokenize(bt.load_tokenizer(d, 12), texts, chunk=37)
        enc = ref(texts, padding="max_length", truncation=True, max_length=12)
        for i, t in enumerate(texts):
            want = [a for a, m in zip(enc["input_ids"][i], enc["attention_mask"][i]) if m]
            assert list(flat[off[i]:off[i + 1]]) == want, (t, want)
            assert lengths[i] == len(want)
        assert trunc.any() and not trunc.all()
        assert all(flat[off[i + 1] - 1] == 3 for i in range(len(texts)))             # every text ends with [SEP]


def test_state_dict_layouts_load_exactly():
    import torch
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_tokenizer(d)
        ids = torch.tensor([[2, 5, 6, 7, 3, 0], [2, 9, 3, 0, 0, 0]])
        mask = (ids != 0).long()
        for algo in ("erm", "deepcoral", "irm", "groupdro"):
            layout = "featurizer" if algo == "deepcoral" else "classifier"
            net, head = make_net(d, 3, layout, seed=1)
            for pos in (False, True):
                torch.save(wilds_checkpoint(net, head, algo, 2, position_ids=pos), d / "c.pth")
                m = bt.TextModel(algo, d / "c.pth", torch.device("cpu"), d)
                with torch.inference_mode():
                    want = net(input_ids=ids, attention_mask=mask)[0]
                    want = head(want[:, 0]) if head is not None else want
                    got = m.forward(ids, mask)
                assert m.layout == layout and m.epoch == 2 and m.n_classes == 3
                assert torch.allclose(got, want, atol=1e-6), (algo, pos)


def test_dynamic_padding_equals_full_padding():
    import torch
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_tokenizer(d)
        texts = [fake_text(rng, long_share=0.4) for _ in range(60)]
        net, head = make_net(d, 5, "classifier", seed=2)
        torch.save(wilds_checkpoint(net, head, "erm", 0), d / "c.pth")
        m = bt.TextModel("erm", d / "c.pth", torch.device("cpu"), d)
        flat, off, lengths, _ = bt.tokenize(bt.load_tokenizer(d, 20), texts)
        got = bt.predict([m], flat, off, lengths, [torch.device("cpu")], max_tokens=50, max_batch=7,
                         deadline=time.time() + 600, log=lambda *a, **k: None)["erm"]
        want = reference_logits(net, None, reference_tokenizer(d), texts, 20)
        assert np.allclose(got.astype(np.float32), want, atol=2e-3), np.abs(got - want).max()  # float16 storage


def test_metrics_follow_wilds():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    p = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    users = np.array(["a", "a", "a", "b", "b", "c", "c", "c"])
    m = bt.amazon_metrics(y, p, users)
    accs = [2 / 3, 1.0, 2 / 3]
    assert abs(m["acc_avg"] - 6 / 8) < 1e-12 and abs(m["10th_percentile_acc"] - np.percentile(accs, 10)) < 1e-12
    ident = pd.DataFrame({v: np.zeros(8) for v in bt.IDENTITY})
    ident.loc[[0, 1, 2], "black"] = 0.7
    ident.loc[[3, 4], "female"] = 0.5
    ident.loc[[5], "female"] = 0.49                                                  # below 0.5: not mentioned
    c = bt.civil_metrics(y, p, ident)
    g = {r["group"]: r for r in c["groups"]}
    assert g["y:1_black:1"]["count"] == 2 and abs(g["y:1_black:1"]["acc"] - 0.5) < 1e-12
    assert g["y:0_female:1"]["count"] == 1 and g["y:0_male:1"]["count"] == 0
    assert abs(c["acc_wg"] - 0.5) < 1e-12                                            # empty groups are skipped


def test_readers_keep_wilds_rows_and_order():
    rng = np.random.default_rng(5)
    reviews, user = fake_amazon(rng)
    files = {"reviews.csv": bytearray(reviews), "splits/user.csv": bytearray(user)}
    df, texts, info = bt.read_amazon(files, bt.DATASETS["amazon"]["split_codes"], chunksize=7)
    want, wtexts = wilds_view("amazon", {"reviews.csv": reviews, "splits/user.csv": user})
    assert info["rows_reviews"] == info["rows_split_file"] and info["ratings_valid"]
    assert texts == wtexts and list(df.wilds_split) == list(want.wilds_split) and list(df.y) == list(want.y)
    assert "reviewText" not in df and "summary" not in df and (np.diff(df.row) > 0).all()
    civ = fake_civil(rng)
    dc, ct, ci = bt.read_civilcomments({"all_data_with_identities.csv": bytearray(civ)})
    wc, wct = wilds_view("civilcomments", {"all_data_with_identities.csv": civ})
    assert ct == wct and list(dc.y) == list(wc.y) and list(dc.row) == list(range(len(dc)))
    assert "comment_text" not in dc and dc.source_index.min() == 100
    assert ct.count("None") == 3 and ci["na_words"] == {"None": 3} and len(ci["kept_as_text"]) == 3
    assert all(ct[i] == "None" for i in ci["kept_as_text"]) and not ci["missing"] and ci["rows_raw"] == len(dc)
    default_missing = pd.read_csv(io.BytesIO(civ), index_col=0).comment_text.isna().sum()
    assert default_missing == (3 if int(pd.__version__.split(".")[0]) >= 2 else 0)
    for c in bt.IDENTITY + ("toxicity",):                              # numbers read as by default
        assert np.array_equal(dc[c].to_numpy(), pd.read_csv(io.BytesIO(civ), index_col=0)[c].to_numpy())
    dc, ct, ci = bt.read_civilcomments({"all_data_with_identities.csv": bytearray(fake_civil(rng, empty_text=""))})
    assert sum(not isinstance(t, str) for t in ct) == 1 and ci["missing"] == [{"row": ci["missing"][0]["row"], "raw": ""}]
    assert ci["na_words"] == {"None": 3, "": 1}


def test_tar_members_read_into_one_buffer():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.tar.gz"
        big = bytes(np.random.default_rng(0).integers(0, 255, 3 << 20, dtype=np.uint8))
        tar_gz(p, "top", [("small.txt", b"abc"), ("big.bin", big)])
        info = {"headers": 0, "bad_blocks": 0, "examples_bad": []}
        got = dict(bc.iter_tar(bc.open_archive(open(p, "rb"), "gzip"),
                               lambda n: "bytearray" if n.endswith("big.bin") else True, info))
        assert isinstance(got["top/big.bin"], bytearray) and bytes(got["top/big.bin"]) == big
        assert got["top/small.txt"] == b"abc"


# --------------------------------------------------------------------------- end to end
def test_end_to_end_reproduces_official_results():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            sources = make_world(d, rng)
            with serve(d / "web") as url:
                assert _run(d, url, sources) == 0
        finally:
            _restore()
        raw = d / "out" / "raw_logits"
        names = sorted(p.name for p in raw.glob("*.npz"))
        assert len(names) == (3 + 5) * 4, names
        rep = pd.read_csv(d / "rep" / "reproduction.csv")
        assert len(rep) == 2 * 4 * 2 + 4 * 4 * 2, len(rep)
        assert (rep["diff"].abs() <= rep["tol"]).all() and (rep["diff"].abs() < 1e-6).mean() >= 0.9, rep
        agr = pd.read_csv(d / "rep" / "agreement.csv")
        assert len(agr) == 16 and (agr.agreement >= 0.95).all(), agr
        checks = pd.read_csv(d / "rep" / "checks.csv")
        assert (checks.result == "ok").all(), checks[checks.result != "ok"]
        assert checks.check.str.contains("reviewers and reviews per reviewer").sum() == 16
        assert checks.check.str.contains("split sizes equal the published").sum() == 2
        ctext = json.loads((d / "rep" / "civilcomments_text.json").read_text())
        assert ctext["na_words"] == {"None": 3} and len(ctext["kept_as_text"]) == 3 and not ctext["missing"]
        meta = pd.read_csv(raw / "amazon_metadata.csv")
        z = np.load(raw / "amazon_id_test__deepcoral.npz")
        sel = meta[meta.wilds_split == "id_test"]
        assert list(z["ids"]) == list(sel.row) and np.array_equal(z["labels"], sel.y.to_numpy())
        assert z["logits"].shape == (len(sel), 5) and z["logits"].dtype == np.float16
        cmeta = pd.read_csv(raw / "civilcomments_metadata.csv")
        assert "comment_text" not in cmeta and "reviewText" not in meta and "n_tokens" in cmeta
        for p in raw.glob("*"):                                    # no text is stored anywhere
            assert b"He said" not in p.read_bytes(), p.name
        man = pd.read_csv(d / "rep" / "manifest.csv")
        assert len(man) == 32 + 2
        grp = pd.read_csv(d / "rep" / "groups.csv")
        assert len(grp) == 2 * 4 * 16 and (grp["count"] == grp["count_official"]).all()
        text = (d / "rep" / "summary.txt").read_text()
        assert "===== WILDS TEXT RESULTS =====" in text and "REPRODUCTION" in text and "TOKENS" in text


def test_failures_are_reported():
    cases = {"offset": {"offsets": {("amazon", "irm"): 0.03}}, "hash": {"bad_hash": "civilcomments"},
             "token": {"bad_token": True}, "count": {"bad_count": True}, "file": {"drop_file": "amazon"},
             "arch": {"bad_arch": ("civilcomments", "groupdro")}, "size": {"bad_size": "civilcomments"},
             "text": {"empty_text": True}}
    for case, kw in cases.items():
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            try:
                sources = make_world(d, rng, **kw)
                with serve(d / "web") as url:
                    assert _run(d, url, sources) == 1, case
            finally:
                _restore()
            checks = pd.read_csv(d / "rep" / "checks.csv")
            bad = checks[checks.result == "CHECK"]
            assert len(bad), case
            if case == "offset":
                rep = pd.read_csv(d / "rep" / "reproduction.csv")
                off = rep[rep["diff"].abs() > rep["tol"]]
                assert set(off.model) == {"irm"} and set(off.dataset) == {"amazon"} and set(off.metric) == {"acc_avg"}
            if case == "token":
                assert bad.check.str.contains("tokenizer").any() and bad.detail.str.contains("tokenizer").any()
                assert not list((d / "out" / "raw_logits").glob("*.npz"))
            if case == "count":
                assert bad.check.str.contains("reviewers and reviews per reviewer").all()
            if case == "file":
                assert bad.check.str.contains("needed file").any()
            if case == "size":
                assert list(bad.check) == ["civilcomments: split sizes equal the published WILDS sizes"], bad
            if case == "text":
                t = bad[bad.check == "civilcomments: every text is a string"]
                assert len(t) == 1 and "1 missing" in t.detail.iloc[0] and "'raw': ''" in t.detail.iloc[0], bad
                assert bad.detail.str.contains("civilcomments: 1 texts missing").any()
                assert not list((d / "out" / "raw_logits").glob("civilcomments_*.npz"))
                assert len(list((d / "out" / "raw_logits").glob("amazon_*.npz"))) == 20


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
