"""Tests for build_imagenet_c.py (runs G1-G4) on a fake ImageNet-C archive in the real layout, served over
local HTTP (with a dropped connection), with tiny random models. No internet or model weights needed.
Run: `python test_imagenet_c.py`."""
import bz2
import gzip
import hashlib
import http.server
import io
import json
import lzma
import os
import tarfile
import tempfile
import threading
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import build_image_cache as bic
import build_imagenet_c as bc

WNIDS = [f"n{10000000 + 7 * i:08d}" for i in range(1000)]
N_VAL = 40


class Handler(http.server.SimpleHTTPRequestHandler):
    """Static files with 'bytes=N-' ranges; can drop the first connection or ignore ranges."""
    drop_after = None
    ignore_range = False

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        rng = None if type(self).ignore_range else self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            a, _, z = rng.split("=")[1].partition("-")
            start, end = int(a), min(int(z), size - 1) if z else size - 1
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "text/html" if path.endswith(".html") else "application/octet-stream")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        cut = type(self).drop_after
        if cut is not None and not self.headers.get("Range"):        # drops the first full download
            type(self).drop_after = None
            self.wfile.write(data[:cut])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(data)


class serve:
    def __init__(self, directory, drop_after=None, ignore_range=False):
        self.handler = type("H", (Handler,), {"drop_after": drop_after, "ignore_range": ignore_range})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(self.handler, directory=str(directory)))
        self.srv.handle_error = lambda *a: None                 # client went away (expected in some tests)

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.srv.server_address[1]}"

    def __exit__(self, *a):
        self.srv.shutdown()


def _jpeg(arr, quality=90) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG", quality=quality)
    return b.getvalue()


def make_val(d: Path, rng):
    root = d / "input" / "imagenet-object-localization-challenge"
    val = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val.mkdir(parents=True)
    (root / "LOC_synset_mapping.txt").write_text("".join(f"{w} class {i}\n" for i, w in enumerate(WNIDS)))
    labels = rng.integers(0, 1000, N_VAL)
    rows = []
    for i, lab in enumerate(labels):
        img_id = f"ILSVRC2012_val_{i + 1:08d}"
        h, w = (int(rng.integers(230, 300)), int(rng.integers(230, 300)))
        (val / f"{img_id}.JPEG").write_bytes(_jpeg(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)))
        rows.append({"ImageId": img_id, "PredictionString": f"{WNIDS[lab]} 1 2 30 40"})
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(root / "LOC_val_solution.csv", index=False)
    return root, labels


def make_tar(path: Path, rng, labels, corruptions, wrong_label=False, drop_one=False):
    """Fake family archive '<corruption>/<severity>/<wnid>/<id>.JPEG' in shuffled order, with junk entries.
    Returns {(corruption, severity, row): image bytes}."""
    members = {}
    for c in corruptions:
        for s in bc.SEVERITIES:
            for i, lab in enumerate(labels):
                members[(c, s, i)] = _jpeg(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    keys = list(members)
    order = rng.permutation(len(keys))
    if drop_one:
        order = order[1:]
    with tarfile.open(path, "w") as tf:
        for name in ("./", "./gaussian_noise/", "./README.txt"):
            ti = tarfile.TarInfo(name)
            if name.endswith("/"):
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti.size = 5
                tf.addfile(ti, io.BytesIO(b"hello"))
        for j, k in enumerate(order):
            c, s, i = keys[k]
            lab = labels[i]
            if wrong_label and j == 7:
                lab = (lab + 1) % 1000
            ti = tarfile.TarInfo(f"./{c}/{s}/{WNIDS[lab]}/ILSVRC2012_val_{i + 1:08d}.JPEG")
            data = members[keys[k]]
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        ti = tarfile.TarInfo(f"./{corruptions[0]}/1/{WNIDS[0]}/._junk.JPEG")
        ti.size = 3
        tf.addfile(ti, io.BytesIO(b"abc"))
    return members


def _tiny_logits(name, arrs):
    import torch
    m = bic.load_model(name, torch.device("cpu"), pretrained=False)
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255.0
    with torch.inference_mode():
        return m.forward(x).float().numpy()


def _decode(b):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def test_parse_member():
    C = bc.FAMILIES["noise"]["corruptions"]
    assert bc.parse_member("gaussian_noise/3/n01440764/ILSVRC2012_val_00000293.JPEG", C) == \
        ("gaussian_noise", 3, "n01440764", "ILSVRC2012_val_00000293")
    assert bc.parse_member("./JPEG/shot_noise/5/n1/ILSVRC2012_val_00000001.JPEG", C)[:2] == ("shot_noise", 5)
    for bad in ("gaussian_noise/6/n1/x.JPEG", "gaussian_noise/1/n1/._x.JPEG", "gaussian_noise/1/n1/x.txt",
                "snow/1/n1/x.JPEG", "gaussian_noise/1/x.JPEG", "../gaussian_noise/1/n1/x.JPEG", "README"):
        assert bc.parse_member(bad, C) is None, bad
    assert bc.set_name("clean", 0) == "imagenet_c_clean" and bc.set_name("fog", 2) == "imagenet_c_fog_2"


def test_stream_reconnects_and_hashes():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        blob = rng.integers(0, 255, 3_000_000, dtype=np.uint8).tobytes()
        (Path(d) / "b.tar").write_bytes(blob)
        want = hashlib.md5(blob).hexdigest()
        for ignore in (False, True):                    # range honoured / ignored on the resume
            with serve(d, drop_after=1_234_567, ignore_range=ignore) as url:
                hs = bc.HashingStream(f"{url}/b.tar", log=lambda *a, **k: None)
                buf = io.BufferedReader(hs, buffer_size=1 << 16)
                got = b"".join(iter(lambda: buf.read(100_000), b""))
            assert got == blob and hs.md5.hexdigest() == want and hs.reconnects >= 1 and hs.pos == len(blob), ignore
        hs = bc.HashingStream(str(Path(d) / "b.tar"))       # local file
        while hs.read(1 << 20):
            pass
        assert hs.md5.hexdigest() == want


def test_clean_pipeline_matches_plain_pil():
    """Resize 256 (short side) + centre crop 224 + JPEG 85, written with PIL alone."""
    from PIL import Image
    rng = np.random.default_rng(1)
    for h, w in ((375, 500), (500, 333), (301, 301), (56, 48)):
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        if w <= h:
            ow, oh = 256, int(256 * h / w)
        else:
            oh, ow = 256, int(256 * w / h)
        r = img.resize((ow, oh), Image.BILINEAR)
        top, left = int(round((oh - 224) / 2.0)), int(round((ow - 224) / 2.0))
        r = r.crop((left, top, left + 224, top + 224))
        b = io.BytesIO()
        r.save(b, format="JPEG", quality=85, optimize=True)
        ref = np.asarray(Image.open(io.BytesIO(b.getvalue())))
        got = bc.clean_pipeline(img)
        assert got.shape == (224, 224, 3) and np.array_equal(got, ref), (h, w)


def test_real_models_normalization_and_input_size():
    import torch
    import open_clip
    real = open_clip.build_zero_shot_classifier
    open_clip.build_zero_shot_classifier = lambda model, tok, names, templates, **kw: torch.randn(512, len(names))
    try:
        for name in bic.MODELS:
            m = bic.load_model(name, torch.device("cpu"), pretrained=False)
            mean, std = bc.norm_of(m)
            if name == "clip_vit_b16":
                assert np.allclose(mean, open_clip.OPENAI_DATASET_MEAN) and np.allclose(std, open_clip.OPENAI_DATASET_STD)
            else:
                assert np.allclose(mean, (0.485, 0.456, 0.406)) and np.allclose(std, (0.229, 0.224, 0.225)), name
            assert bc.crop_of(m) == 224, name
    finally:
        open_clip.build_zero_shot_classifier = real


def _run(d, root, source, tar: Path, md5=None, extra=()):
    """One run on the archive `tar` served at `source` (one URL or a list); md5 defaults to the true MD5."""
    sources = [source] if isinstance(source, str) else list(source)
    md5, size = md5 or hashlib.md5(tar.read_bytes()).hexdigest(), tar.stat().st_size
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bc.main(["--family", "noise", "--source", *sources, "--md5", md5, "--bytes", str(size),
                        "--expect-val", str(N_VAL),
                        "--imagenet-root", str(root), "--models", "tiny_a", "tiny_b", "--no-pretrained",
                        "--out-dir", str(d / "out"), "--report-dir", str(d / "rep"), "--batch-size", "64",
                        "--workers", "2", *extra])


def test_end_to_end():
    rng = np.random.default_rng(2)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        members = make_tar(web / "noise.tar", rng, labels, C)
        with serve(web, drop_after=200_000) as url:                     # first connection drops mid-archive
            assert _run(d, root, f"{url}/noise.tar", web / "noise.tar", extra=["--clean"]) == 0
        raw = d / "out" / "raw_logits"
        files = sorted(p.name for p in raw.glob("*.npz"))
        assert len(files) == (15 + 1) * 2 and not list((raw / "pending").glob("*")), files
        ids = [f"ILSVRC2012_val_{i + 1:08d}" for i in range(N_VAL)]
        for c, s in ((C[0], 1), (C[2], 5)):
            for model in ("tiny_a", "tiny_b"):
                z = np.load(raw / f"imagenet_c_{c}_{s}__{model}.npz")
                assert list(z["ids"]) == ids and np.array_equal(z["labels"], labels)
                want = _tiny_logits(model, [_decode(members[(c, s, i)]) for i in range(N_VAL)])
                assert np.allclose(z["logits"].astype(np.float32), want, rtol=1e-2, atol=1e-2), (c, s, model)
                meta = json.loads(str(z["meta"]))
                assert abs(meta["top1"] - bic.top1(z["logits"], labels, range(1000))) < 1e-9
                assert meta["corruption"] == c and meta["severity"] == s and meta["n"] == N_VAL
        from PIL import Image
        val = root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
        z = np.load(raw / "imagenet_c_clean__tiny_a.npz")
        want = _tiny_logits("tiny_a", [bc.clean_pipeline(Image.open(val / f"{i}.JPEG")) for i in ids])
        assert np.allclose(z["logits"].astype(np.float32), want, rtol=1e-2, atol=1e-2)
        acc = pd.read_csv(d / "rep" / "accuracy.csv")
        assert len(acc) == 32 and set(acc.severity) == {0, 1, 2, 3, 4, 5}
        checks = pd.read_csv(d / "rep" / "checks.csv").set_index("check")
        for k in ("archive MD5 and size equal Zenodo", "all corruption-severity sets complete",
                  "each set holds every validation image once", "class folders equal validation labels",
                  "every tar header valid", "no decoding failures", "all images 224 x 224"):
            assert checks.loc[k, "result"] == "ok", (k, checks.loc[k].to_dict())
        stream = json.loads((d / "rep" / "stream.json").read_text())
        assert stream["reconnects"] >= 1 and stream["images"] == 15 * N_VAL and stream["other_members"] == 2
        text = (d / "rep" / "summary.txt").read_text()
        assert "===== IMAGENET-C NOISE RESULTS =====" in text and "matches Zenodo" in text
        assert (d / "rep" / "accuracy.png").exists()
        man = pd.read_csv(d / "rep" / "manifest.csv")
        assert len(man) == 32 and all(bc.sha256_file(d / "out" / r.path) == r.sha256 for r in man.itertuples())
        # second run: nothing left to do
        assert _run(d, root, f"{url}/noise.tar", web / "noise.tar", extra=["--clean"]) == 0


def test_wrong_md5_label_mismatch_missing_image_and_time_budget():
    rng = np.random.default_rng(3)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        make_tar(web / "noise.tar", rng, labels, C)
        make_tar(web / "wrong_label.tar", rng, labels, C, wrong_label=True)
        make_tar(web / "missing.tar", rng, labels, C, drop_one=True)
        with serve(web) as url:
            cases = (("noise.tar", "0" * 32, ()), ("wrong_label.tar", None, ()), ("missing.tar", None, ()))
            for i, (name, md5, extra) in enumerate(cases):
                dd = d / f"case{i}"
                dd.mkdir()
                assert _run(dd, root, f"{url}/{name}", web / name, md5=md5, extra=extra) == 1, name
                raw = dd / "out" / "raw_logits"
                assert not list(raw.glob("*.npz")), name             # nothing unverified becomes final
                checks = pd.read_csv(dd / "rep" / "checks.csv")
                assert (checks.result == "CHECK").any(), name
            assert len(list((d / "case0" / "out" / "raw_logits" / "pending").glob("*.npz"))) == 30
            text = (d / "case0" / "rep" / "summary.txt").read_text()
            assert "DOES NOT MATCH" in text
            dd = d / "budget"
            dd.mkdir()
            assert _run(dd, root, f"{url}/noise.tar", web / "noise.tar", extra=["--time-budget-h", "0.0000001"]) == 1
            assert not list((dd / "out" / "raw_logits").glob("*.npz"))


def test_unknown_layout_stops_early():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        with tarfile.open(web / "noise.tar", "w") as tf:
            for i in range(bc.LAYOUT_CHECK_AFTER + 500):
                ti = tarfile.TarInfo(f"images/gaussian_noise_{i}.JPEG")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"abc"))
        with serve(web) as url:
            try:
                _run(d, root, f"{url}/noise.tar", web / "noise.tar")
                raise AssertionError("no error")
            except ValueError as e:
                assert "layout not recognised" in str(e) and "images/gaussian_noise_0.JPEG" in str(e), e


def test_protocol_check():
    rng = np.random.default_rng(9)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        make_tar(web / "noise.tar", rng, labels, C)
        with serve(web) as url:
            assert _run(d, root, f"{url}/noise.tar", web / "noise.tar",
                        extra=["--protocol-check", "10", "--protocol-model", "tiny_a"]) == 0
        pc = pd.read_csv(d / "rep" / "protocol_check.csv")
        text = (d / "rep" / "summary.txt").read_text()
        assert len(pc) == 15 and (pc.n == 10).all() and (pc.model == "tiny_a").all()
        try:
            import simplejpeg  # noqa: F401
            have_fast = True
        except ImportError:                            # the fast decoder variant needs simplejpeg
            have_fast = False
        for v in bc.PROTOCOL_VARIANTS:
            if v == "fast_decoder" and not have_fast:  # skipped and reported, never filled in
                assert f"top1_{v}" not in pc and "variant fast_decoder not run" in text
                continue
            assert f"top1_{v}" in pc and f"agree_{v}" in pc, v
        import torch
        if torch.cuda.is_available():
            # on a GPU: fp16 against fp32 differ slightly, and nvJPEG gives other pixels than PIL
            assert (pc.agree_fp32 >= 0.9).all() and (pc.max_abs_logit_diff_fp32 < 1e-2).all()
            assert np.isfinite(pc.mean_pixel_diff_gpu_decode).all() and (pc.mean_pixel_diff_gpu_decode >= 0).all()
        else:
            # on the CPU fp32 is the main run, and torchvision's CPU decoder gives PIL's pixels
            assert (pc.agree_fp32 == 1).all() and (pc.max_abs_logit_diff_fp32 < 1e-2).all()
            assert (pc.mean_pixel_diff_gpu_decode == 0).all() and (pc.agree_gpu_decode == 1).all()
        if have_fast:
            assert (pc.mean_pixel_diff_fast_decoder > 0).all()
        assert ((pc.filter(like="agree_") >= 0) & (pc.filter(like="agree_") <= 1)).all().all()
        assert "PROTOCOL CHECK (tiny_a, first 10 validation images" in text and "resize_crop" in text
        # the main predictions are those of a run without the check
        dd = d / "plain"
        dd.mkdir()
        with serve(web) as url:
            assert _run(dd, root, f"{url}/noise.tar", web / "noise.tar") == 0
        for f in sorted((d / "out" / "raw_logits").glob("*.npz")):
            a, b = np.load(f), np.load(dd / "out" / "raw_logits" / f.name)
            assert np.array_equal(a["ids"], b["ids"]) and np.array_equal(a["labels"], b["labels"]), f.name
            if torch.cuda.is_available():                     # GPU kernels need not be bit-for-bit repeatable
                assert np.allclose(a["logits"].astype(np.float32), b["logits"].astype(np.float32), atol=1e-2), f.name
            else:
                assert np.array_equal(a["logits"], b["logits"]), f.name
        assert not (dd / "rep" / "protocol_check.csv").exists()


def test_protocol_only_mode():
    rng = np.random.default_rng(10)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        make_tar(web / "noise.tar", rng, labels, C)
        make_tar(web / "missing.tar", rng, labels, C, drop_one=True)
        make_tar(web / "wrong_label.tar", rng, labels, C, wrong_label=True)
        args = ["--protocol-only", "--protocol-check", "10", "--protocol-model", "tiny_a"]
        with serve(web) as url:
            assert _run(d, root, f"{url}/noise.tar", web / "noise.tar", extra=args) == 0
            for name in ("missing.tar", "wrong_label.tar"):                 # checked by name, not decoded
                dd = d / name
                dd.mkdir()
                assert _run(dd, root, f"{url}/{name}", web / name, extra=args) == 1, name
                assert (pd.read_csv(dd / "rep" / "checks.csv").result == "CHECK").any(), name
        assert not list((d / "out" / "raw_logits").glob("*.npz"))                # no predictions saved
        pc = pd.read_csv(d / "rep" / "protocol_check.csv")
        assert len(pc) == 15 and (pc.n == 10).all() and "top1_resize_crop" in pc
        stream = json.loads((d / "rep" / "stream.json").read_text())
        assert stream["images"] == 15 * 10 and stream["parsed"] == 15 * N_VAL
        checks = pd.read_csv(d / "rep" / "checks.csv")
        assert (checks.result == "ok").all(), checks
        text = (d / "rep" / "summary.txt").read_text()
        assert "===== IMAGENET-C NOISE PROTOCOL CHECK =====" in text and "matches Zenodo" in text


def _tar_bytes(files: dict, fmt) -> bytes:
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=fmt) as tf:
        d = tarfile.TarInfo("short")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        link = tarfile.TarInfo("short/link")
        link.type, link.linkname = tarfile.SYMTYPE, "one.JPEG"
        tf.addfile(link)
        for n, data in files.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return b.getvalue()


def _read_all(data: bytes):
    info = {"bad_blocks": 0, "headers": 0, "examples_bad": []}
    f = bc.open_archive(io.BufferedReader(io.BytesIO(data)), bc.sniff(data))
    return dict(bc.iter_tar(f, lambda n: True, info)), info


def test_header_check_and_format_sniffing():
    raw = _tar_bytes({"a/b.JPEG": b"abc"}, tarfile.GNU_FORMAT)
    assert bc.header_ok(raw[:512]) and bc.sniff(raw) == "tar"
    bad = bytearray(raw[:512])
    bad[0] ^= 1
    assert not bc.header_ok(bytes(bad)) and bc.sniff(bytes(bad) + raw[512:]) == "tar (first header damaged)"
    assert bc.sniff(gzip.compress(raw)) == "gzip" and bc.sniff(bz2.compress(raw)) == "bzip2"
    assert bc.sniff(lzma.compress(raw)) == "xz" and bc.sniff(b"<!DOCTYPE html><html>" + b" " * 600) == "html/text"
    assert bc.sniff(bytes(range(256)) * 4) == "unknown" and not bc.header_ok(bytes(512))
    assert bc.tar_number(b"0000144\0") == 100 and bc.tar_number(b"\x80" + (100).to_bytes(7, "big")) == 100


def test_tar_reader_matches_tarfile_for_all_formats():
    rng = np.random.default_rng(6)
    long_dir = "./gaussian_noise/1/" + "d" * 120
    files = {f"{long_dir}/x{i}.JPEG": rng.bytes(int(rng.integers(1, 3000))) for i in range(3)}
    files.update({"short/one.JPEG": b"1" * 512, "short/empty.JPEG": b""})
    for fmt in (tarfile.USTAR_FORMAT, tarfile.GNU_FORMAT, tarfile.PAX_FORMAT):
        raw = _tar_bytes(files, fmt)
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            want = {m.name: tf.extractfile(m).read() for m in tf if m.isreg()}
        assert sorted(want.values()) == sorted(files.values())
        for compress in (lambda x: x, gzip.compress, bz2.compress, lzma.compress):
            got, info = _read_all(compress(raw))
            assert got == want and info["bad_blocks"] == 0 and info.get("end_marker"), fmt
        junk = bytearray(raw[:512])
        junk[0] ^= 1                                                  # damaged copy of the first header
        got, info = _read_all(bytes(junk) + rng.bytes(3 * 512) + raw)
        assert got == want and info["skipped_bytes"] == 4 * 512 and info["bad_blocks"] >= 1, (fmt, info)
        for prefix in (b"xyz", rng.bytes(700), b"\xef\xbb\xbf"):          # stray bytes at an odd offset
            got, info = _read_all(prefix + raw)
            assert got == want and info["skipped_bytes"] == len(prefix), (fmt, len(prefix), info)
    for junk_len, max_scan in ((3 << 20, 64 << 20), (8 << 20, 1 << 20)):     # no header at all / none in time
        info = {"bad_blocks": 0, "headers": 0, "examples_bad": []}
        try:
            list(bc.iter_tar(io.BytesIO(rng.bytes(junk_len)), lambda n: True, info, max_scan=max_scan))
            raise AssertionError("no error")
        except ValueError as e:
            assert "no valid tar header" in str(e)
            assert info["skipped_bytes"] <= max_scan + 512
    got, info = _read_all(b"")
    assert got == {}


def test_compressed_archive_damaged_header_and_source_fallback():
    rng = np.random.default_rng(7)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        make_tar(web / "plain.tar", rng, labels, C)
        raw = (web / "plain.tar").read_bytes()
        junk = bytearray(raw[:512])
        junk[0] ^= 1
        (web / "noise.bin").write_bytes(gzip.compress(bytes(junk) + raw))
        (web / "challenge.html").write_text("<!DOCTYPE html><html><body>please wait</body></html>")
        with serve(web) as url:
            srcs = [f"{url}/challenge.html", f"{url}/no_such_file.tar", f"{url}/noise.bin"]
            assert _run(d, root, srcs, web / "noise.bin") == 0
        stream = json.loads((d / "rep" / "stream.json").read_text())
        assert [p["ok"] for p in stream["probes"]] == [False, False, True], stream["probes"]
        assert stream["format"] == "gzip" and stream["skipped_bytes"] == 512 and stream["source"] == srcs[2]
        checks = pd.read_csv(d / "rep" / "checks.csv").set_index("check")
        assert checks.loc["every tar header valid", "result"] == "CHECK"
        assert checks.loc["archive MD5 and size equal Zenodo", "result"] == "ok"
        assert len(list((d / "out" / "raw_logits").glob("*.npz"))) == 30


def test_no_usable_source_fails_before_any_work():
    rng = np.random.default_rng(8)
    C = bc.FAMILIES["noise"]["corruptions"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root, labels = make_val(d, rng)
        web = d / "web"
        web.mkdir()
        make_tar(web / "noise.tar", rng, labels, C)
        (web / "challenge.html").write_text("<html><body>blocked</body></html>")
        t = time.time()
        with serve(web) as url:
            try:
                _run(d, root, [f"{url}/challenge.html", f"{url}/noise.tar"], web / "noise.tar",
                     extra=["--clean", "--bytes", "123"])
                raise AssertionError("no error")
            except RuntimeError as e:
                assert "no source served the archive" in str(e) and "challenge.html" in str(e), e
        assert time.time() - t < 20 and not list((d / "out" / "raw_logits").glob("*.npz"))


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
