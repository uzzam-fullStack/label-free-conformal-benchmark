"""Tests for build_image_models.py (run G7) on fake archives in the real formats, served over local HTTP, with
tiny random models and R2 reference files made by R2's own code. No internet or model weights needed.
Run: `python test_image_models.py`."""
import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
import tarfile
import tempfile
import threading
import time
import warnings
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import build_image_cache as bic
import build_image_models as bm
import cpshift as cp
import data_images as di

WNIDS = [f"n{10000000 + 7 * i:08d}" for i in range(1000)]
COUNTS = {"imagenet_val": 600, "imagenet_v2": 300, "imagenet_a": 250, "imagenet_r": 250, "imagenet_sketch": 400}


def _jpeg(rng, size=48) -> bytes:
    from PIL import Image
    arr = rng.integers(0, 255, size=(size, size + 8, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG")
    return b.getvalue()


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with single 'bytes=N-' range support (like the real hosts)."""

    def log_message(self, *a):
        pass

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        start = int(rng.split("=")[1].split("-")[0])
        size = os.path.getsize(path)
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Length", str(size - start))
        self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.end_headers()
        return f


@contextlib.contextmanager
def serve(directory):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(directory)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()


def make_fake_world(d: Path, rng):
    """Fake ImageNet competition folder + V2/A/R tars + Sketch zip (as in R2's tests)."""
    root = d / "input" / "competitions" / "imagenet-object-localization-challenge"
    val = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val.mkdir(parents=True)
    (root / "LOC_synset_mapping.txt").write_text("".join(f"{w} class {i}\n" for i, w in enumerate(WNIDS)))
    sub_r, sub_a = sorted(rng.choice(1000, 200, replace=False)), sorted(rng.choice(1000, 200, replace=False))
    n_val = COUNTS["imagenet_val"]
    labels = np.concatenate([sub_r[:100], sub_a[:100], rng.integers(0, 1000, n_val - 200)])
    rows = []
    for i, lab in enumerate(labels):
        img_id = f"ILSVRC2012_val_{i + 1:08d}"
        (val / f"{img_id}.JPEG").write_bytes(_jpeg(rng))
        rows.append({"ImageId": img_id, "PredictionString": f"{WNIDS[lab]} 1 2 30 40"})
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(root / "LOC_val_solution.csv", index=False)
    web = d / "web"
    web.mkdir()
    with tarfile.open(web / "v2.tar.gz", "w:gz") as tf:
        for i in range(COUNTS["imagenet_v2"]):
            data = _jpeg(rng)
            ti = tarfile.TarInfo(f"imagenetv2-matched-frequency-format-val/{rng.integers(1000)}/{i:05x}.jpeg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    for name, sub in (("a", sub_a), ("r", sub_r)):
        with tarfile.open(web / f"{name}.tar", "w") as tf:
            ti = tarfile.TarInfo(f"imagenet-{name}/README.txt")
            ti.size = 5
            tf.addfile(ti, io.BytesIO(b"hello"))
            for i in range(COUNTS[f"imagenet_{name}"]):
                lab = sub[i] if i < 200 else rng.choice(sub)
                data = _jpeg(rng)
                ti = tarfile.TarInfo(f"imagenet-{name}/{WNIDS[lab]}/{name}_{i}.jpg")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    with zipfile.ZipFile(web / "sketch.zip", "w") as zf:
        for i in range(COUNTS["imagenet_sketch"]):
            zf.writestr(f"sketch/{WNIDS[rng.integers(1000)]}/s_{i}.JPEG", _jpeg(rng))
        zf.writestr("__MACOSX/sketch/._s_0.JPEG", b"junk")
    return root, web


FILES = {"imagenet_v2": "v2.tar.gz", "imagenet_a": "a.tar", "imagenet_r": "r.tar", "imagenet_sketch": "sketch.zip"}
EXPECT = [f"--expect={k}={v}" for k, v in COUNTS.items()]


def r2_references(d: Path, root: Path, web: Path, url: str) -> Path:
    """R2's code with a tiny model, its files renamed to R2's ResNet-50 names (the reference G7 checks against)."""
    out = d / "r2"
    args = ["--out-dir", str(out), "--imagenet-root", str(root), "--models", "tiny_c", "--no-pretrained",
            "--batch-size", "64", "--workers", "0", "--scratch", str(d / "scratch_r2"), *EXPECT]
    args += [f"--url={k}={url}/{f}" for k, f in FILES.items()]
    with warnings.catch_warnings(), kept_module_state():
        warnings.simplefilter("ignore")
        assert bic.main(args) == 0
    ref = d / "r2_raw"
    ref.mkdir()
    for p in (out / "raw_logits").glob("*__tiny_c.npz"):
        shutil.copy(p, ref / p.name.replace("__tiny_c", "__resnet50"))
    return ref


def g7_args(d: Path, root: Path, web: Path, url: str, ref: Path, out: str, workers=0, sources=None, refs=None,
            top1=None, models=("tiny_a", "tiny_b")):
    src = {k: {"url": f"{url}/{f}", "sha256": sha(web / f) if k in ("imagenet_v2", "imagenet_sketch") else None,
               "bytes": (web / f).stat().st_size if k in ("imagenet_v2", "imagenet_sketch") else None}
           for k, f in FILES.items()}
    for k, v in (sources or {}).items():
        src[k].update(v)
    (d / f"{out}_sources.json").write_text(json.dumps(src))
    pins = {p.name.split("__")[0]: [sha(p), p.stat().st_size] for p in ref.glob("*.npz")}
    pins.update(refs or {})
    (d / f"{out}_refs.json").write_text(json.dumps(pins))
    a = ["--out-dir", str(d / out), "--report-dir", str(d / out / "report"), "--imagenet-root", str(root),
         "--r2-dir", str(ref), "--models", *models, "--control", "tiny_c", "--no-pretrained", "--batch-size", "64",
         "--workers", str(workers), "--scratch", str(d / f"scratch_{out}"), *EXPECT,
         "--sources-json", str(d / f"{out}_sources.json"), "--reference-json", str(d / f"{out}_refs.json")]
    if top1:
        (d / f"{out}_top1.json").write_text(json.dumps(top1))
        a += ["--reference-top1-json", str(d / f"{out}_top1.json")]
    return a


@contextlib.contextmanager
def kept_module_state():
    """--url and --expect (tests only) change data_images' constants; restore them afterwards."""
    saved = ({k: dict(v) for k, v in di.SOURCES.items()}, di.VAL_EXPECTED)
    try:
        yield
    finally:
        for k, v in saved[0].items():
            di.SOURCES[k].clear()
            di.SOURCES[k].update(v)
        di.VAL_EXPECTED = saved[1]


def run_g7(args):
    with warnings.catch_warnings(), kept_module_state():
        warnings.simplefilter("ignore")
        return bm.main(args)


# ---------------------------------------------------------------------------------------------------- tests
def test_registry_matches_torchvision():
    assert bm.registry_problems() == []                         # pinned files, top-1 and GFLOPS = torchvision's
    assert len(bm.MODELS) == 18 and len(set(bm.MODELS)) == 18 and bm.CONTROL not in bm.MODELS
    assert not any("__" in m for m in bm.MODELS)                # file names use '__' as the separator
    for m, spec in bm.TORCHVISION.items():
        assert bm.hash_prefix(spec[2]) and len(bm.hash_prefix(spec[2])) >= 8, m
    assert bm.hash_prefix("alexnet-owt-7be5be79.pth") == "7be5be79"
    for m, spec in bm.CLIP.items():
        assert len(spec[2]) == 40 and len(spec[4]) == 64 and int(spec[4], 16) >= 0 and spec[5] > 1e8, m
    for k in ("imagenet_v2", "imagenet_sketch"):
        assert len(bm.SOURCES[k]["sha256"]) == 64 and bm.SOURCES[k]["bytes"] > 1e9
        assert "/resolve/main/" not in bm.SOURCES[k]["url"]          # pinned revision, not a moving branch
    assert set(bm.R2_REFERENCE) == set(di.DATASETS)


def test_every_model_builds_with_its_preprocessing():
    import torch
    from PIL import Image
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    dev, groups = torch.device("cpu"), set()
    for name in list(bm.MODELS) + [bm.CONTROL]:
        m = bm.load_model(name, dev, pretrained=False, templates_limit=2, classes_limit=3)
        x = m.transform(img).unsqueeze(0)
        with torch.inference_mode():
            y = m.forward(x)
        groups.add(m.group)
        if name in bm.CLIP:
            assert y.shape == (1, 3) and x.shape[-1] == 224 and "bicubic" in m.group.lower()
            assert "0.48145466" in m.group, m.group                    # CLIP normalisation, not ImageNet's
        else:
            spec = bm.TORCHVISION.get(name, bm.CONTROL_SPEC)
            W = bm.tv_weights(spec[0], spec[1])
            assert y.shape == (1, 1000) and m.group == repr(W.transforms()), name
            assert x.shape[-1] == W.transforms().crop_size[0], name
    assert len(groups) == 9, len(groups)


def test_hashed_tar_stream_matches_plain_stream():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        with tarfile.open(d / "x.tar.gz", "w:gz") as tf:
            for i in range(40):
                data = _jpeg(rng)
                ti = tarfile.TarInfo(f"top/{i % 4}/{i}.jpeg")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        with serve(d) as url:
            n, h, nbytes = bm.stream_extract_tar_hashed(f"{url}/x.tar.gz", d / "a")
            n0 = di.stream_extract_tar(f"{url}/x.tar.gz", d / "b")
        assert n == n0 == 40 and h == sha(d / "x.tar.gz") and nbytes == (d / "x.tar.gz").stat().st_size
        fa = sorted(p.relative_to(d / "a") for p in (d / "a").rglob("*") if p.is_file())
        fb = sorted(p.relative_to(d / "b") for p in (d / "b").rglob("*") if p.is_file())
        assert fa == fb and all((d / "a" / f).read_bytes() == (d / "b" / f).read_bytes() for f in fa)


def test_clip_weights_must_match_their_pinned_hash():
    import huggingface_hub
    import torch
    with tempfile.TemporaryDirectory() as d:
        fake = Path(d) / "open_clip_model.safetensors"
        fake.write_bytes(b"not the weights")
        orig = huggingface_hub.hf_hub_download
        seen = {}

        def fake_download(repo_id, filename, revision):
            seen.update(repo=repo_id, file=filename, rev=revision)
            return str(fake)
        huggingface_hub.hf_hub_download = fake_download
        try:
            try:
                bm.load_model("clip_rn50", torch.device("cpu"), pretrained=True)
                raise AssertionError("a wrong weight file was accepted")
            except ValueError as e:
                assert "SHA-256" in str(e) and bm.CLIP["clip_rn50"][4] in str(e)
        finally:
            huggingface_hub.hf_hub_download = orig
        assert seen == {"repo": bm.CLIP["clip_rn50"][1], "file": bm.CLIP["clip_rn50"][3],
                        "rev": bm.CLIP["clip_rn50"][2]}                  # the pinned revision is requested


def test_end_to_end_same_images_as_r2():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, web = make_fake_world(d, rng)
        with serve(web) as url:
            ref = r2_references(d, root, web, url)
            assert run_g7(g7_args(d, root, web, url, ref, "g7", workers=2)) == 0
            rep = d / "g7" / "report"
            checks = pd.read_csv(rep / "checks.csv")
            assert (checks.result == "ok").all(), checks[checks.result != "ok"]
            ctrl = pd.read_csv(rep / "control.csv")
            assert len(ctrl) == 5 and (ctrl.agreement == 1.0).all() and (ctrl.max_abs_logit_diff == 0).all()
            ident = pd.read_csv(rep / "identity.csv")
            assert ident.ok.all() and list(ident.n) == [COUNTS[k] for k in di.DATASETS]
            src = pd.read_csv(rep / "sources.csv").set_index("dataset")
            for k, f in FILES.items():                              # every archive hashed while it was read
                assert src.loc[k, "sha256"] == sha(web / f) and src.loc[k, "bytes"] == (web / f).stat().st_size
            assert src.loc["imagenet_v2", "pinned"] and not src.loc["imagenet_a", "pinned"]
            for ds in di.DATASETS:                                     # same layout, ids and labels as R2
                r = np.load(ref / f"{ds}__resnet50.npz")
                for m in ("tiny_a", "tiny_b"):
                    z = np.load(d / "g7" / "raw_logits" / f"{ds}__{m}.npz")
                    assert set(z.files) == set(r.files) and z["logits"].dtype == np.float16
                    assert np.array_equal(z["ids"], r["ids"]) and np.array_equal(z["labels"], r["labels"])
                    assert json.loads(str(z["meta"]))["run"] == "G7"
            # tiny_b has the same weights and preprocessing as the control: identical to R2's file
            zb = np.load(d / "g7" / "raw_logits" / "imagenet_val__tiny_b.npz")
            assert np.array_equal(zb["logits"], np.load(ref / "imagenet_val__resnet50.npz")["logits"])
            caches = sorted(p.name for p in (d / "g7" / "caches").glob("*.npz"))
            assert caches == sorted(f"{t}__{m}.npz" for t in bic.TASKS for m in ("tiny_a", "tiny_b")), caches
            c = cp.load_cache(d / "g7" / "caches" / "imagenet-r__tiny_a.npz")
            assert c["probs_holdout"].shape[1] == 200 and c["meta"]["n_classes"] == 200
            man = pd.read_csv(rep / "manifest.csv")
            assert len(man) == 10 + 6 and all(sha(d / "g7" / p) == h for p, h in zip(man.path, man.sha256))
            assert not man.path.str.contains("tiny_c").any()           # the control is checked, not saved
            acc = pd.read_csv(rep / "accuracy.csv")
            assert len(acc) == 10 and acc.mean_conf.between(0, 1).all()
            assert (rep / "accuracy.png").stat().st_size > 10000
            assert "===== IMAGE MODELS RESULTS =====" in (rep / "summary.txt").read_text()
            # a second session skips finished sets and keeps their checks
            assert run_g7(g7_args(d, root, web, url, ref, "g7")) == 0
            again = pd.read_csv(rep / "checks.csv")
            assert (again.result == "ok").all() and len(again) == len(checks)
            assert pd.read_csv(rep / "control.csv").equals(ctrl)


def test_failures_are_reported():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, web = make_fake_world(d, rng)
        with serve(web) as url:
            ref = r2_references(d, root, web, url)
            # 1. R2 reference file differs: nothing runs
            assert run_g7(g7_args(d, root, web, url, ref, "c1", refs={"imagenet_v2": ["0" * 64, 1]})) == 1
            ck = pd.read_csv(d / "c1" / "report" / "checks.csv")
            assert "CHECK" in set(ck[ck.check.str.startswith("R2 reference")].result)
            assert not list((d / "c1" / "raw_logits").glob("*.npz"))
            # 2. pinned archive differs; 3. accuracy gate; set skipped, others run
            assert run_g7(g7_args(d, root, web, url, ref, "c2", sources={"imagenet_v2": {"sha256": "f" * 64}},
                                  top1={"tiny_a": 99.0})) == 1
            ck = pd.read_csv(d / "c2" / "report" / "checks.csv").set_index("check")
            assert ck.loc["imagenet_v2: source (pinned SHA-256 and size match)", "result"] == "CHECK"
            assert ck.loc["tiny_a: ImageNet val top-1 within 0.5 points of the published value", "result"] == "CHECK"
            assert ck.loc["every set x model prediction file written", "result"] == "CHECK"
            assert not list((d / "c2" / "raw_logits").glob("imagenet_v2__*.npz"))
            assert len(list((d / "c2" / "raw_logits").glob("imagenet_sketch__*.npz"))) == 2
            # 4. a label differs from R2's; 5. the control disagrees with R2
            bad = d / "r2_bad"
            shutil.copytree(ref, bad)
            z = dict(np.load(bad / "imagenet_a__resnet50.npz"))
            z["labels"] = z["labels"].copy()
            z["labels"][3] = z["labels"][4] if z["labels"][4] != z["labels"][3] else z["labels"][0]
            np.savez(bad / "imagenet_a__resnet50.npz", **z)
            z = dict(np.load(bad / "imagenet_r__resnet50.npz"))
            z["logits"] = np.random.default_rng(0).normal(size=z["logits"].shape).astype(np.float16)
            np.savez(bad / "imagenet_r__resnet50.npz", **z)
            assert run_g7(g7_args(d, root, web, url, bad, "c3")) == 1
            ck = pd.read_csv(d / "c3" / "report" / "checks.csv").set_index("check")
            assert ck.loc["imagenet_a: same images, order and labels as R2", "result"] == "CHECK"
            assert "labels DIFFER" in ck.loc["imagenet_a: same images, order and labels as R2", "detail"]
            assert ck.loc["imagenet_r: control (R2's ResNet-50 run again) agrees with R2", "result"] == "CHECK"
            assert ck.loc["imagenet_val: control (R2's ResNet-50 run again) agrees with R2", "result"] == "ok"
            # 6. an image that no longer decodes
            first = sorted((root / "ILSVRC" / "Data" / "CLS-LOC" / "val").glob("*.JPEG"))[0]
            first.write_bytes(b"broken")
            assert run_g7(g7_args(d, root, web, url, ref, "c4", models=("tiny_a",))) == 1
            ck = pd.read_csv(d / "c4" / "report" / "checks.csv").set_index("check")
            assert ck.loc["no image failed to decode", "result"] == "CHECK"
            assert "imagenet_val 1" in ck.loc["no image failed to decode", "detail"]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)", flush=True)
    print(f"all {len(tests)} tests passed")
