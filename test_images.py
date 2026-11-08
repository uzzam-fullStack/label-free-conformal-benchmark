"""Tests for run R2 (image pipeline) on fake archives in the real formats, served over local
HTTP, with tiny random models. No internet or model weights needed.
Run: `python test_images.py`."""
import contextlib
import http.server
import io
import os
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
import cpshift as cp
import data_images as di
import e1_sanity
import e3_shift_damage as e3

WNIDS = [f"n{10000000 + 7 * i:08d}" for i in range(1000)]


def _jpeg(rng, size=48) -> bytes:
    from PIL import Image
    arr = rng.integers(0, 255, size=(size, size + 8, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG")
    return b.getvalue()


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


def make_fake_world(d: Path, rng, n_val=600):
    """Fake ImageNet competition folder + V2/A/R tars + Sketch zip."""
    root = d / "input" / "competitions" / "imagenet-object-localization-challenge"
    val = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val.mkdir(parents=True)
    (root / "LOC_synset_mapping.txt").write_text("".join(f"{w} class {i}\n" for i, w in enumerate(WNIDS)))
    sub_r, sub_a = sorted(rng.choice(1000, 200, replace=False)), sorted(rng.choice(1000, 200, replace=False))
    labels = np.concatenate([sub_r[:100], sub_a[:100], rng.integers(0, 1000, n_val - 200)])
    rows = []
    for i, lab in enumerate(labels):
        img_id = f"ILSVRC2012_val_{i + 1:08d}"
        (val / f"{img_id}.JPEG").write_bytes(_jpeg(rng))
        rows.append({"ImageId": img_id, "PredictionString": f"{WNIDS[lab]} 1 2 30 40 {WNIDS[lab]} 3 4 20 20"})
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(root / "LOC_val_solution.csv", index=False)

    web = d / "web"
    web.mkdir()
    with tarfile.open(web / "v2.tar.gz", "w:gz") as tf:
        for i in range(300):
            data = _jpeg(rng)
            ti = tarfile.TarInfo(f"imagenetv2-matched-frequency-format-val/{rng.integers(1000)}/{i:05x}.jpeg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    for name, sub in (("a", sub_a), ("r", sub_r)):
        with tarfile.open(web / f"{name}.tar", "w") as tf:
            ti = tarfile.TarInfo(f"imagenet-{name}/README.txt")
            ti.size = 5
            tf.addfile(ti, io.BytesIO(b"hello"))
            for i in range(250):
                lab = sub[i] if i < 200 else rng.choice(sub)
                data = _jpeg(rng)
                ti = tarfile.TarInfo(f"imagenet-{name}/{WNIDS[lab]}/{name}_{i}.jpg")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    with zipfile.ZipFile(web / "sketch.zip", "w") as zf:
        for i in range(400):
            zf.writestr(f"sketch/{WNIDS[rng.integers(1000)]}/s_{i}.JPEG", _jpeg(rng))
        zf.writestr("__MACOSX/sketch/._s_0.JPEG", b"junk")
    return root, web, sub_r, sub_a, labels


def _patch_counts():
    di.VAL_EXPECTED = 600
    for k, n in (("imagenet_v2", 300), ("imagenet_a", 250), ("imagenet_r", 250), ("imagenet_sketch", 400)):
        di.SOURCES[k]["expected"] = n


def test_download_resume_and_stream():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        blob = rng.integers(0, 255, 3_000_000, dtype=np.uint8).tobytes()
        (d / "blob.bin").write_bytes(blob)
        with serve(d) as url:
            part = d / "out" / "blob.bin.part"
            part.parent.mkdir()
            part.write_bytes(blob[:1_000_000])                   # interrupted earlier download
            got = di.download_file(f"{url}/blob.bin", d / "out" / "blob.bin")
            assert got.read_bytes() == blob
        # path traversal and junk entries are ignored when streaming a tar
        with tarfile.open(d / "evil.tar", "w") as tf:
            for name, data in (("../../etc/x.jpg", b"1"), ("imagenet-a/n1/._a.jpg", b"2"), ("imagenet-a/n1/ok.jpg", b"3")):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        with serve(d) as url:
            n = di.stream_extract_tar(f"{url}/evil.tar", d / "ex")
        files = sorted(str(p.relative_to(d / "ex")) for p in (d / "ex").rglob("*") if p.is_file())
        assert files == ["etc/x.jpg", "n1/ok.jpg"] and n == 2, files      # nothing escapes the target folder
        assert not (d.parent / "etc").exists()


def test_corrupt_image_is_counted():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "bad.jpg"
        bad.write_bytes(b"not an image")
        import torchvision.transforms as T
        ds = bic.ImageDataset([(str(bad), 3)], {"g": T.Compose([T.Resize(8), T.CenterCrop(8), T.ToTensor()])})
        x, label, i, ok = ds[0]
        assert not ok and x["g"].shape == (3, 8, 8) and label == 3


def test_real_model_wrappers_offline():
    """Architectures, official transforms and the CLIP head work (random weights, CPU)."""
    import torch
    import open_clip
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i in range(2):
            p = Path(d) / f"{i}.jpg"
            p.write_bytes(_jpeg(rng, 300))
            paths.append((str(p), i))
        real = open_clip.build_zero_shot_classifier
        open_clip.build_zero_shot_classifier = lambda model, tok, names, templates, **kw: torch.randn(512, len(names))
        try:
            for name in bic.MODELS:
                m = bic.load_model(name, torch.device("cpu"), pretrained=False)
                ds = bic.ImageDataset(paths, {m.group: m.transform})
                x = torch.stack([ds[i][0][m.group] for i in range(2)])
                with torch.inference_mode():
                    out = m.forward(x)
                assert out.shape == (2, 1000) and torch.isfinite(out).all(), name
                if name == "clip_vit_b16":                 # OpenAI weights need QuickGELU
                    assert "QuickGELU" in {type(x).__name__ for x in m.module.modules()}
        finally:
            open_clip.build_zero_shot_classifier = real
        g = {n: bic.load_model(n, torch.device("cpu"), pretrained=False).group for n in ("resnet50", "vit_b_16", "convnext_tiny")}
        assert g["resnet50"] == g["vit_b_16"] != g["convnext_tiny"]       # 256-crop shared, 236-crop separate


def test_end_to_end_pipeline():
    rng = np.random.default_rng(2)
    _patch_counts()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, web, sub_r, sub_a, val_labels = make_fake_world(d, rng)
        assert di.find_imagenet_root([d / "input"]) == root
        with serve(web) as url:
            urls = [f"--url=imagenet_v2={url}/v2.tar.gz", f"--url=imagenet_a={url}/a.tar",
                    f"--url=imagenet_r={url}/r.tar", f"--url=imagenet_sketch={url}/sketch.zip"]
            base = ["--out-dir", str(d / "out"), "--search-roots", str(d / "input"), "--models", "tiny_a", "tiny_b",
                    "--batch-size", "64", "--workers", "2", "--no-pretrained", "--scratch", str(d / "scratch")] + urls
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # a tiny time budget stops cleanly before any dataset
                assert bic.main(base + ["--time-budget-h", "0.00001"]) == 0
                assert not list((d / "out" / "raw_logits").glob("*.npz"))
                assert bic.main(base) == 0
                assert bic.main(base) == 0                    # second run: everything skipped
        raw = sorted(p.name for p in (d / "out" / "raw_logits").glob("*.npz"))
        assert len(raw) == 10, raw
        assert not (d / "scratch" / "imagenet_r").exists() and not (d / "scratch" / "imagenet_sketch.zip").exists()
        z = np.load(d / "out" / "raw_logits" / "imagenet_val__tiny_a.npz")
        order = np.argsort(z["ids"])
        assert np.array_equal(z["labels"][order], val_labels), "validation labels must follow LOC_val_solution.csv"
        # caches: 1000-class task with two targets, 200-class tasks restricted to their classes
        caches = d / "out" / "caches"
        c = cp.load_cache(caches / "imagenet__tiny_a.npz")
        assert cp.target_names(c) == ["sketch", "v2"] and c["probs_holdout"].shape == (600, 1000)
        r = cp.load_cache(caches / "imagenet-r__tiny_b.npz")
        assert r["probs_holdout"].shape[1] == 200 and r["probs_target"].shape == (250, 200)
        assert r["y_holdout"].max() < 200 and len(r["y_holdout"]) == int(np.isin(val_labels, sub_r).sum())
        zr = np.load(d / "out" / "raw_logits" / "imagenet_r__tiny_b.npz")
        assert np.allclose(r["probs_target"], cp.softmax(zr["logits"][:, sub_r]))
        # E1 and E3 run on the image caches
        assert e1_sanity.main(["--cache-dir", str(caches), "--out-dir", str(d / "e1"), "--null-sims", "2000"]) == 0
        s = pd.read_csv(d / "e1" / "e1_summary.csv")
        assert set(s["dataset"]) == {"imagenet", "imagenet-r", "imagenet-a"} and (s["status"] != "FAIL").all()
        assert e3.main(["--cache-dir", str(caches), "--out-dir", str(d / "e3"),
                        "--e1-summary", str(d / "e1" / "e1_summary.csv")]) == 0
        t = pd.read_csv(d / "e3" / "e3_summary.csv")
        assert set(zip(t["dataset"], t["target"])) == {("imagenet", "v2"), ("imagenet", "sketch"),
                                                       ("imagenet-r", "target"), ("imagenet-a", "target")}
        assert "(identical)" in (d / "e3" / "e3_results_summary.txt").read_text()


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
