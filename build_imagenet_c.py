"""build_imagenet_c.py - runs G1-G4: ImageNet-C predictions of the four image models.

ImageNet-C (Hendrycks & Dietterich, ICLR 2019; Zenodo record 2235448, CC BY 4.0) holds the 50,000 ImageNet
validation images under 15 corruptions at 5 severities, grouped in four archives (families):
    noise    gaussian_noise, shot_noise, impulse_noise                     (run G1)
    blur     defocus_blur, glass_blur, motion_blur, zoom_blur              (run G2)
    weather  snow, frost, fog, brightness                                  (run G3)
    digital  contrast, elastic_transform, pixelate, jpeg_compression       (run G4)
One run processes one family: the official archive is read while it downloads (nothing is written to disk but
the predictions), every image is decoded once and passed to all four models of run R2, and the MD5 checksum of
the whole archive is compared with the one published on Zenodo. Before anything slow starts, the download links
are checked in turn (size, headers, first bytes) and the first one serving the archive is used. The reader
handles plain and compressed tar archives (ustar, GNU and pax headers); like GNU tar, it skips and counts
blocks that are not valid headers.

The images are already 224 x 224 (resized to 256 and centre-cropped to 224 before corruption), so each model
gets them with its own normalization only, the standard ImageNet-C protocol.

`--clean` adds the clean control "imagenet_c_clean": the same 50,000 validation images through the same
ImageNet-C pipeline without corruption (resize 256, centre crop 224, JPEG quality 85), i.e. severity 0.

Checks: archive MD5; exactly the 50,000 validation image IDs in every corruption-severity set, each once; the
class folder of every image equals its validation label; decoding failures and image sizes; ResNet-50 accuracy
against the published per-corruption values (Rusak et al. 2020); accuracy falling with severity.

Outputs
    <out>/raw_logits/imagenet_c_<corruption>_<severity>__<model>.npz   1000-class logits (float16), labels, ids
    <out>/raw_logits/imagenet_c_clean__<model>.npz                       clean control (with --clean)
        rows are in the order of the sorted validation image IDs, the same order as run R2's
        imagenet_val__<model>.npz, so row i is the same photo in every file
    <report-dir>/  accuracy.csv, checks.csv, stream.json, accuracy.png, config.json, summary.txt,
                   manifest.csv (SHA-256 of every prediction file)
Files of the archive's sets are written to raw_logits/pending/ and moved to raw_logits/ only after the MD5 of the
whole archive has been verified, so every file in raw_logits/ comes from a verified archive.

    python build_imagenet_c.py --family noise --clean --out-dir . --report-dir results/imagenet_c_noise
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import io
import lzma
import json
import os
import queue
import sys
import struct
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

import build_image_cache as bic
import cpshift as cp
import data_images as di

ZENODO_URLS = ("https://zenodo.org/records/2235448/files/{}.tar?download=1",       # tried in this order
               "https://zenodo.org/api/records/2235448/files/{}.tar/content",
               "https://zenodo.org/record/2235448/files/{}.tar")
FAMILIES = {
    "noise": {"md5": "e80562d7f6c3f8834afb1ecf27252745", "bytes": 22565673785,
              "corruptions": ("gaussian_noise", "shot_noise", "impulse_noise")},
    "blur": {"md5": "2d8e81fdd8e07fef67b9334fa635e45c", "bytes": 7112704951,
             "corruptions": ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur")},
    "weather": {"md5": "33ffea4db4d93fe4a428c40a6ce0c25d", "bytes": 12797438995,
                "corruptions": ("snow", "frost", "fog", "brightness")},
    "digital": {"md5": "89157860d7b10d5797849337ca2e5c03", "bytes": 7757510705,
                "corruptions": ("contrast", "elastic_transform", "pixelate", "jpeg_compression")},
}
# MD5 and size in bytes as published on the Zenodo record
SEVERITIES = (1, 2, 3, 4, 5)
LAYOUT_CHECK_AFTER = 2000                         # files read before the archive layout must be recognised
SIZE = 224
# torchvision ResNet-50 (IMAGENET1K_V1), top-1 % averaged over the 5 severities, whole numbers:
# Rusak et al., "A simple way to make neural networks robust against diverse image corruptions", ECCV 2020, Table 9
REF_RN50_TOP1 = {"gaussian_noise": 29, "shot_noise": 27, "impulse_noise": 24, "defocus_blur": 39, "glass_blur": 27,
                 "motion_blur": 39, "zoom_blur": 36, "snow": 33, "frost": 38, "fog": 46, "brightness": 68,
                 "contrast": 39, "elastic_transform": 45, "pixelate": 45, "jpeg_compression": 53}
REF_TOL = 1.0                                       # percentage points (the reference is rounded to whole numbers)
R2_VAL_TOP1 = {"resnet50": 76.144, "vit_b_16": 81.066, "convnext_tiny": 82.514, "clip_vit_b16": 68.34}
MAX_FAILED_SHARE = 0.001


class TimeBudgetExceeded(Exception):
    pass


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def set_name(corruption: str, severity: int) -> str:
    return "imagenet_c_clean" if corruption == "clean" else f"imagenet_c_{corruption}_{severity}"


# --------------------------------------------------------------------------- archive source
def open_url(url: str, start: int = 0, end: int | None = None, timeout: int = 120):
    headers = {"User-Agent": di.USER_AGENT, "Accept-Encoding": "identity"}
    if start or end is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def response_info(r) -> dict:
    h = r.headers
    final = r.geturl().split("?", 1)[0]                     # signed download links: query string left out
    return {"status": r.status, "final_url": final, "content_type": h.get("Content-Type"),
            "content_length": h.get("Content-Length"), "content_range": h.get("Content-Range"),
            "content_encoding": h.get("Content-Encoding"), "content_disposition": h.get("Content-Disposition")}


ZERO_BLOCK = bytes(512)


def tar_number(field: bytes) -> int:
    """Octal or base-256 number field of a tar header."""
    if field[:1] and field[0] & 0x80:
        return int.from_bytes(field[1:], "big")
    return int(field.split(b"\0", 1)[0].strip() or b"0", 8)


def header_ok(h: bytes) -> bool:
    """True if the 512-byte block is a tar header with a valid checksum."""
    if len(h) != 512 or h == ZERO_BLOCK:
        return False
    try:
        stored = tar_number(h[148:156])
    except ValueError:
        return False
    unsigned = sum(h[:148]) + 256 + sum(h[156:])
    signed = sum(struct.unpack("148b", h[:148])) + 256 + sum(struct.unpack("356b", h[156:]))
    return stored in (unsigned, signed)


def sniff(head: bytes) -> str:
    """Format of an archive from its first bytes."""
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:3] == b"BZh":
        return "bzip2"
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz"
    if header_ok(head[:512]):
        return "tar"
    if head[257:262] == b"ustar":
        return "tar (first header damaged)"
    if head[:600].lstrip()[:1] in (b"<", b"{"):
        return "html/text"
    return "unknown"


def probe(source: str, expected_bytes: int, n: int = 65536) -> dict:
    """First bytes and headers of a candidate source, and whether it is the expected archive."""
    info = {"source": source}
    try:
        if source.startswith(("http://", "https://")):
            with open_url(source, 0, n - 1, timeout=60) as r:
                info.update(response_info(r))
                head = r.read(n)
            cr, cl = info.get("content_range"), info.get("content_length")
            total = int(cr.rsplit("/", 1)[1]) if cr and "/" in cr and cr.rsplit("/", 1)[1].isdigit() else None
            if total is None and info["status"] == 200 and cl:
                total = int(cl)
        else:
            with open(source, "rb") as f:
                head = f.read(n)
            total, info["status"] = os.path.getsize(source), 200
    except Exception as e:  # noqa: BLE001 - reported
        info.update({"ok": False, "error": repr(e)})
        return info
    fmt = sniff(head)
    enc = (info.get("content_encoding") or "identity").lower()
    info.update({"total_bytes": total, "format": fmt, "first_bytes_hex": head[:64].hex(),
                 "first_bytes_text": head[:300].decode("latin-1").encode("unicode_escape").decode()[:400]})
    archive_like = fmt in ("tar", "tar (first header damaged)", "gzip", "bzip2", "xz")
    size_ok = total == expected_bytes or (total is None and archive_like)     # no size given: checked at the end
    info["ok"] = info["status"] in (200, 206) and enc == "identity" and fmt != "html/text" and size_ok
    return info


def select_source(sources, expected_bytes: int, log=print) -> tuple[str, list[dict]]:
    """First source that serves the archive with the published size; all probes are logged."""
    probes = []
    for src in sources:
        info = probe(src, expected_bytes)
        probes.append(info)
        log(f"  source check: {src}\n    " + json.dumps({k: v for k, v in info.items() if k != "source"}), flush=True)
        if info["ok"]:
            return src, probes
    raise RuntimeError(f"no source served the archive with the published size of {expected_bytes} bytes; "
                       f"source checks: {json.dumps(probes)}")


def open_archive(buf, fmt: str):
    """Decompressing reader for a compressed archive (the MD5 is taken on the bytes as published)."""
    if fmt == "gzip":
        return gzip.GzipFile(fileobj=buf, mode="rb")
    if fmt == "bzip2":
        return bz2.BZ2File(buf, mode="rb")
    if fmt == "xz":
        return lzma.LZMAFile(buf, mode="rb")
    return buf


def read_exact(f, n: int) -> bytes:
    parts, got = [], 0
    while got < n:
        b = f.read(min(n - got, 1 << 22))
        if not b:
            break
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def read_into(f, mv) -> int:
    """Fill the memoryview mv from f; returns the bytes read (less than len(mv) only at the end of f)."""
    got = 0
    while got < len(mv):
        b = f.read(min(len(mv) - got, 1 << 22))
        if not b:
            break
        mv[got:got + len(b)] = b
        got += len(b)
    return got


class Pushback:
    """Reader with unread(), used to realign on a tar header after damaged bytes."""

    def __init__(self, f):
        self.f, self.buf = f, b""

    def read(self, n: int) -> bytes:
        if not self.buf:
            return self.f.read(n)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def unread(self, b: bytes):
        self.buf = b + self.buf


def next_header_at(win: bytes) -> int | None:
    """Smallest offset > 0 in win where a valid tar header starts (found by its 'ustar' magic)."""
    m = win.find(b"ustar", 258)
    while m != -1:
        start = m - 257
        if start + 512 <= len(win) and header_ok(win[start:start + 512]):
            return start
        m = win.find(b"ustar", m + 1)
    return None


def iter_tar(f, want, info, max_scan: int = 64 << 20):
    """Regular files of a tar stream as (name, data) when want(name) is true (data: bytes, or a bytearray filled
    in place when want returns "bytearray"); everything else is read past.
    Reads ustar, GNU (long names) and pax headers. Like GNU tar, bytes that are not a valid header are
    skipped (realigning on the next valid header, also at odd offsets) and counted in info['bad_blocks']
    (places) and info['skipped_bytes']; the MD5 of the whole archive is checked separately."""
    f = Pushback(f)
    info.setdefault("skipped_bytes", 0)
    longname, pax, pending = None, {}, None
    while True:
        h = pending if pending is not None else read_exact(f, 512)
        pending = None
        if len(h) < 512:
            info["truncated_end"] = len(h) > 0
            if not info["headers"] and info["bad_blocks"]:
                raise ValueError(f"no valid tar header in the archive; first blocks {info['examples_bad']}")
            return
        if h == ZERO_BLOCK:
            h2 = read_exact(f, 512)
            if len(h2) < 512 or h2 == ZERO_BLOCK:
                info["end_marker"] = True
                return
            pending = h2
            continue
        if not header_ok(h):
            win = h + read_exact(f, 1024)
            start = next_header_at(win)
            adv = start if start is not None else min(512, len(win))
            f.unread(win[adv:])
            info["bad_blocks"] += 1
            info["skipped_bytes"] += adv
            if len(info["examples_bad"]) < 3:
                info["examples_bad"].append(h[:64].hex())
            if not info["headers"] and info["skipped_bytes"] > max_scan:
                raise ValueError(f"no valid tar header in the first {max_scan >> 20} MB; first blocks "
                                 f"{info['examples_bad']}")
            continue
        info["headers"] += 1
        typ = h[156:157]
        size = tar_number(h[124:136])
        name = h[:100].split(b"\0", 1)[0]
        if h[257:263] == b"ustar\x00" and h[345:500].strip(b"\0"):            # POSIX ustar prefix
            name = h[345:500].split(b"\0", 1)[0] + b"/" + name
        name = name.decode("utf-8", "surrogateescape")
        if longname is not None:
            name, longname = longname, None
        if pax:
            name = pax.get("path", name)
            size = int(pax.get("size", size))
            pax = {}
        pad = (-size) % 512
        if typ == b"L":
            longname = read_exact(f, size).split(b"\0", 1)[0].decode("utf-8", "surrogateescape")
            read_exact(f, pad)
        elif typ == b"x":
            pax = parse_pax(read_exact(f, size))
            read_exact(f, pad)
        elif typ in (b"0", b"\0", b"7") and (w := want(name)):
            if w == "bytearray":              # one preallocated copy in memory, for members of several GB
                data = bytearray(size)
                got = read_into(f, memoryview(data))
            else:
                data = read_exact(f, size)
                got = len(data)
            read_exact(f, pad)
            if got < size:
                info["truncated_end"] = True
                return
            yield name, data
        else:
            skip_bytes(f, size + pad)


def parse_pax(data: bytes) -> dict:
    out, i = {}, 0
    while i < len(data):
        sp = data.find(b" ", i)
        if sp < 0:
            break
        n = int(data[i:sp])
        rec = data[sp + 1:i + n - 1]
        k, _, v = rec.partition(b"=")
        out[k.decode()] = v.decode("utf-8", "surrogateescape")
        i += n
    return out


def skip_bytes(f, n: int):
    while n > 0:
        b = f.read(min(n, 1 << 22))
        if not b:
            return
        n -= len(b)


# --------------------------------------------------------------------------- archive stream
class HashingStream(io.RawIOBase):
    """Read-only byte stream of a URL or local file that computes the MD5 of everything read.
    A dropped HTTP connection is reopened at the current byte with a range request, so the
    consumer (the tar reader) sees one continuous stream."""

    def __init__(self, source: str, retries: int = 10, timeout: int = 300, log=print, algo: str = "md5"):
        self.source, self.retries, self.timeout, self.log = source, retries, timeout, log
        self.http = source.startswith(("http://", "https://"))
        self.md5, self.pos, self.total, self.reconnects, self._r = hashlib.new(algo), 0, None, 0, None
        self.headers = None
        self._connect()

    def _connect(self):
        if self._r is not None:
            try:
                self._r.close()
            except Exception:  # noqa: BLE001
                pass
        if not self.http:
            self._r = open(self.source, "rb")
            self._r.seek(self.pos)
            self.total = os.path.getsize(self.source)
            return
        r = open_url(self.source, self.pos, timeout=self.timeout)
        enc = (r.headers.get("Content-Encoding") or "identity").lower()
        if enc != "identity":
            raise OSError(f"server applied Content-Encoding {enc}; the bytes would not match the published MD5")
        if self.headers is None:
            self.headers = response_info(r)
        if self.pos and r.status != 206:                    # range ignored: skip what was already read
            skip = self.pos
            while skip:
                chunk = r.read(min(skip, 1 << 22))
                if not chunk:
                    raise OSError("stream ended while skipping to the resume point")
                skip -= len(chunk)
        if self.total is None:
            n = int(r.headers.get("Content-Length") or 0)
            self.total = n or None
        self._r = r

    def readable(self):
        return True

    def readinto(self, b) -> int:
        for attempt in range(self.retries + 1):
            try:
                n = self._r.readinto(b)
                if not n and self.total is not None and self.pos < self.total:
                    raise OSError(f"connection closed at byte {self.pos} of {self.total}")
                break
            except Exception as e:  # noqa: BLE001
                if attempt == self.retries:
                    raise
                self.reconnects += 1
                self.log(f"    stream interrupted at {self.pos / 1e9:.2f} GB ({e!r}); reconnecting", flush=True)
                time.sleep(min(60, 5 * 2 ** attempt))
                self._connect()
        self.md5.update(memoryview(b)[:n])
        self.pos += n
        return n

    def close(self):
        if self._r is not None:
            self._r.close()
        super().close()


def parse_member(name: str, corruptions) -> tuple[str, int, str, str] | None:
    """'<...>/<corruption>/<severity>/<wnid>/<file>' -> (corruption, severity, wnid, image id)."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts:
        return None
    for i, p in enumerate(parts):
        if p in corruptions and len(parts) == i + 4:
            sev, wnid, fname = parts[i + 1:]
            if sev in {str(s) for s in SEVERITIES} and fname.lower().endswith(di.IMAGE_EXTS) and not fname.startswith("._"):
                return p, int(sev), wnid, fname.rsplit(".", 1)[0]
    return None


def decode_224(data: bytes) -> tuple[np.ndarray, bool, bool]:
    """uint8 (224, 224, 3), decoded ok, size was 224 x 224."""
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # noqa: BLE001 - counted and reported
        return np.zeros((SIZE, SIZE, 3), np.uint8), False, True
    right = img.size == (SIZE, SIZE)
    if not right:
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8), True, right


def clean_pipeline(img) -> np.ndarray:
    """The ImageNet-C pipeline without corruption: resize 256, centre crop 224, JPEG quality 85 (as in
    make_imagenet_c.py of the ImageNet-C authors), then decoded again."""
    import torchvision.transforms as T
    from PIL import Image
    x = T.CenterCrop(SIZE)(T.Resize(256)(img.convert("RGB")))
    b = io.BytesIO()
    Image.fromarray(np.uint8(np.asarray(x))).save(b, format="JPEG", quality=85, optimize=True)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"), dtype=np.uint8)


class CleanDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        path, label = self.items[i]
        try:
            x, ok = clean_pipeline(Image.open(path)), True
        except Exception:  # noqa: BLE001 - counted and reported
            x, ok = np.zeros((SIZE, SIZE, 3), np.uint8), False
        return x, label, i, ok


# --------------------------------------------------------------------------- storage of finished sets
class Store:
    """Logits of every set being filled; a set is written as soon as all its rows are in."""

    def __init__(self, ids, labels, wnids, models, out_dirs, meta_base, log=print):
        self.ids, self.labels, self.models = np.asarray(ids), np.asarray(labels, np.int16), models
        self.wnids = np.array(wnids)
        self.n = len(ids)
        self.out_dirs, self.meta_base, self.log = out_dirs, meta_base, log
        self.sets, self.done, self.issues = {}, {}, {"duplicates": 0, "label_mismatches": 0}
        self.t0 = time.time()

    def _buf(self, key):
        if key not in self.sets:
            self.sets[key] = {"logits": {m.name: np.zeros((self.n, 1000), np.float16) for m in self.models},
                              "seen": np.zeros(self.n, bool), "failed": 0, "bad_size": 0, "t": time.time(),
                              "failed_ids": []}
        return self.sets[key]

    def add(self, keys, rows, labels, ok, right_size, outs):
        """keys: (corruption, severity) per row; outs: model -> float16 logits for the batch."""
        finished = []
        for key in dict.fromkeys(keys):
            sel = np.array([k == key for k in keys])
            r = rows[sel]
            b = self._buf(key)
            dup = b["seen"][r]
            self.issues["duplicates"] += int(dup.sum())
            self.issues["label_mismatches"] += int((labels[sel] != self.labels[r]).sum())
            for name, arr in outs.items():
                b["logits"][name][r] = arr[sel]
            b["seen"][r] = True
            b["failed"] += int((~ok[sel]).sum())
            b["failed_ids"] += [str(self.ids[i]) for i in r[~ok[sel]]]
            b["bad_size"] += int((~right_size[sel]).sum())
            if b["seen"].all():
                finished.append(key)
        for key in finished:
            self.finish(key)

    def finish(self, key):
        b = self.sets.pop(key)
        corruption, severity = key
        name = set_name(corruption, severity)
        out_dir = self.out_dirs["clean" if corruption == "clean" else "pending"]
        rows = []
        for m in self.models:
            acc = bic.top1(b["logits"][m.name], self.labels, range(1000))
            p = cp.softmax(b["logits"][m.name])
            meta = {**self.meta_base, "dataset": name, "corruption": corruption, "severity": severity,
                    "model": m.name, "n": self.n, "top1": acc, "mean_conf": float(p.max(axis=1).mean()),
                    "failed_decodes": b["failed"], "failed_ids": b["failed_ids"], "not_224": b["bad_size"],
                    "seconds": round(time.time() - b["t"], 1), "model_info": m.info}
            cp.save_cache(out_dir / f"{name}__{m.name}.npz", meta, logits=b["logits"][m.name], labels=self.labels,
                          ids=self.ids, subset=np.arange(1000, dtype=np.int16), wnids=self.wnids)
            rows.append({"dataset": name, "corruption": corruption, "severity": severity, "model": m.name,
                         "n": self.n, "top1": acc, "mean_conf": meta["mean_conf"], "failed_decodes": b["failed"],
                         "not_224": b["bad_size"]})
        self.done[key] = rows
        self.log(f"[{name}] " + "  ".join(f"{r['model']} {r['top1']:.2f}%" for r in rows)
                 + f"  ({len(self.done)} sets, {(time.time() - self.t0) / 60:.1f} min)", flush=True)
        if b["failed"] > MAX_FAILED_SHARE * self.n:
            raise RuntimeError(f"{name}: {b['failed']} of {self.n} images could not be decoded")


# --------------------------------------------------------------------------- inference
def norm_of(model) -> tuple[tuple, tuple]:
    """Mean and std of a model's own preprocessing (torchvision weights or open_clip)."""
    t = model.transform
    if hasattr(t, "mean") and hasattr(t, "std"):
        return tuple(map(float, t.mean)), tuple(map(float, t.std))
    import torchvision.transforms as T
    for s in getattr(t, "transforms", []):
        if isinstance(s, T.Normalize):
            return tuple(map(float, s.mean)), tuple(map(float, s.std))
    return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)


def crop_of(model) -> int | None:
    t = model.transform
    if hasattr(t, "crop_size"):
        return int(t.crop_size[0])
    import torchvision.transforms as T
    for s in getattr(t, "transforms", []):
        if isinstance(s, T.CenterCrop):
            return int(s.size[0])
    return None


PROTOCOL_VARIANTS = {
    "fp32": "fp32 instead of fp16 autocast (same pixels)",
    "gpu_decode": "JPEG decoded on the GPU (nvJPEG via torchvision) instead of PIL",
    "resize_crop": "resized to 256 and centre-cropped to 224 before the model (standard ImageNet preprocessing)",
    "fast_decoder": "fast integer IDCT and simple chroma upsampling (libjpeg-turbo options, via simplejpeg)",
}


def protocol_inputs(data: bytes, x: np.ndarray):
    """CPU-side inputs of the protocol check for one image: the resize-crop version of the decoded image and the
    image decoded with the fast decoder options (None if simplejpeg is not available)."""
    import torchvision.transforms as T
    from PIL import Image
    rc = np.asarray(T.CenterCrop(SIZE)(T.Resize(256)(Image.fromarray(x))), dtype=np.uint8)
    try:
        import simplejpeg
        fast = simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=True, fastupsample=True)
        fast = fast if fast.shape == (SIZE, SIZE, 3) else None
    except Exception:  # noqa: BLE001 - variant reported as unavailable
        fast = None
    return rc, fast


class ProtocolCheck:
    """How much evaluation choices move one model's accuracy, on the same images as the main run.
    The main run (PIL decoding, normalization only, fp16 autocast) is the reference; each variant
    changes one thing (PROTOCOL_VARIANTS)."""

    def __init__(self, model):
        import torch
        self.model = model
        mean, std = norm_of(model)
        self.mean = torch.tensor(mean, device=model.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=model.device).view(1, 3, 1, 1)
        self.acc, self.errors = {}, {}

    def _run(self, u8, half=True):
        import torch
        dev = self.model.device
        x = torch.from_numpy(np.ascontiguousarray(u8)).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        with torch.autocast(dev.type, dtype=torch.float16, enabled=half and dev.type == "cuda"):
            return self.model.forward(x).float().cpu().numpy()

    def add(self, keys, labels, x8, extra, res):
        import torch
        pos = np.asarray(extra["pos"])
        lab = labels[pos]
        ref = res[self.model.name][pos].astype(np.float32)
        pred, pix = {"main": ref.argmax(1)}, {}
        with torch.inference_mode():
            out32 = self._run(x8[pos], half=False)
            pred["fp32"] = out32.argmax(1)
            maxdiff = float(np.abs(out32 - ref).max())
            try:
                from torchvision.io import ImageReadMode, decode_jpeg
                ims = decode_jpeg([torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in extra["bytes"]],
                                  mode=ImageReadMode.RGB, device=self.model.device)
                g = torch.stack(ims).permute(0, 2, 3, 1).cpu().numpy()
                pix["gpu_decode"] = np.abs(g.astype(np.int16) - x8[pos].astype(np.int16)).mean(axis=(1, 2, 3))
                pred["gpu_decode"] = self._run(g).argmax(1)
            except Exception as e:  # noqa: BLE001 - reported
                self.errors["gpu_decode"] = repr(e)
            pred["resize_crop"] = self._run(np.stack(extra["resized"])).argmax(1)
            if all(f is not None for f in extra["fast"]):
                fast = np.stack(extra["fast"])
                pix["fast_decoder"] = np.abs(fast.astype(np.int16) - x8[pos].astype(np.int16)).mean(axis=(1, 2, 3))
                pred["fast_decoder"] = self._run(fast).argmax(1)
            else:
                self.errors["fast_decoder"] = "simplejpeg not available or image not 224 x 224"
        kk = [keys[i] for i in pos]
        for key in dict.fromkeys(kk):
            sel = np.array([k == key for k in kk])
            a = self.acc.setdefault(key, {"n": 0, "correct": {}, "agree": {}, "pix": {}, "maxdiff_fp32": 0.0})
            a["n"] += int(sel.sum())
            a["maxdiff_fp32"] = max(a["maxdiff_fp32"], maxdiff)
            for v, pr in pred.items():
                a["correct"][v] = a["correct"].get(v, 0) + int((pr[sel] == lab[sel]).sum())
                a["agree"][v] = a["agree"].get(v, 0) + int((pr[sel] == pred["main"][sel]).sum())
            for v, d in pix.items():
                a["pix"][v] = a["pix"].get(v, 0.0) + float(d[sel].sum())

    def rows(self) -> list[dict]:
        out = []
        for (c, s), a in sorted(self.acc.items()):
            r = {"dataset": set_name(c, s), "corruption": c, "severity": s, "model": self.model.name, "n": a["n"],
                 "max_abs_logit_diff_fp32": round(a["maxdiff_fp32"], 4)}
            for v in ["main", *PROTOCOL_VARIANTS]:
                if v in a["correct"]:
                    r[f"top1_{v}"] = 100.0 * a["correct"][v] / a["n"]
                    if v != "main":
                        r[f"agree_{v}"] = a["agree"][v] / a["n"]
                if v in a["pix"]:
                    r[f"mean_pixel_diff_{v}"] = a["pix"][v] / a["n"]
            out.append(r)
        return out


def infer(batches, models, store, t0, budget_h, total, status=None, checker=None, log=print):
    """batches yield (keys, rows, labels, uint8 NHWC array, ok, right_size, extra)."""
    import torch
    devices = list(dict.fromkeys(m.device for m in models))
    stats = {}
    for m in models:
        mean, std = norm_of(m)
        stats[m.name] = (torch.tensor(mean, device=m.device).view(1, 3, 1, 1),
                         torch.tensor(std, device=m.device).view(1, 3, 1, 1), (m.device, mean, std))
    cuda = any(d.type == "cuda" for d in devices)
    done, next_log, t1 = 0, 0.05, time.time()
    with torch.inference_mode():
        for keys, rows, labels, x8, ok, right, extra in batches:
            xt = torch.from_numpy(np.ascontiguousarray(x8))
            if cuda:
                xt = xt.pin_memory()
            on_dev = {d: xt.to(d, non_blocking=True).permute(0, 3, 1, 2) for d in devices}
            normed, outs = {}, []
            for m in models:                                 # launches are asynchronous across GPUs
                mean, std, k = stats[m.name]
                if k not in normed:
                    normed[k] = (on_dev[m.device].float().div_(255.0) - mean) / std
                with torch.autocast(m.device.type, dtype=torch.float16, enabled=m.device.type == "cuda"):
                    outs.append((m.name, m.forward(normed[k])))
            res = {name: out.float().cpu().numpy().astype(np.float16) for name, out in outs}
            if checker is not None and extra is not None:
                checker.add(keys, labels, x8, extra, res)
            if store is not None:
                store.add(keys, rows, labels, ok, right, res)
            done += len(rows)
            if total and done / total >= next_log:
                el = time.time() - t1
                log(f"    {done}/{total} images  {done / el:.0f} img/s  ETA {(total - done) / max(done / el, 1e-9) / 60:.0f} min"
                    + (status() if status else ""), flush=True)
                next_log += 0.05
            if (time.time() - t0) / 3600 > budget_h:
                raise TimeBudgetExceeded
    return done


def tar_batches(raw, fmt, corruptions, index, wnid_index, skip, batch_size, stop, info, check_rows=0,
                audit=None, val_labels=None):
    """Generator over the archive: (keys, rows, labels, uint8 array, ok, right_size, extra) batches.
    raw = the buffered archive stream (as published); fmt = its format from sniff(). Images with
    row < check_rows also carry the inputs of the protocol check in `extra`. With `audit` (protocol check
    only), every image is checked by name (each once, label equal to val_labels) and only rows < check_rows
    are decoded."""
    wanted = {}

    class Stopped(Exception):
        pass

    def want(name):
        if stop.is_set():
            raise Stopped
        info["members"] += 1
        if info["members"] == LAYOUT_CHECK_AFTER and (info["parsed"] < 0.5 * LAYOUT_CHECK_AFTER or
                                                      info["unknown_images"] > 0.5 * info["parsed"]):
            raise ValueError(f"archive layout not recognised after {LAYOUT_CHECK_AFTER} files: "
                             f"{info['parsed']} image paths parsed, {info['unknown_images']} not in the validation "
                             f"set; examples {info['examples_other'] + info['examples_unknown']}")
        p = parse_member(name, corruptions)
        if p is None:
            info["other_members"] += 1
            if len(info["examples_other"]) < 5:
                info["examples_other"].append(name)
            return False
        corruption, severity, wnid, img_id = p
        info["parsed"] += 1
        if (corruption, severity) in skip:
            info["skipped_done"] += 1
            return False
        row = index.get(img_id)
        if row is None or wnid not in wnid_index:
            info["unknown_images"] += 1
            if len(info["examples_unknown"]) < 5:
                info["examples_unknown"].append(name)
            return False
        if audit is not None:
            seen = audit.setdefault((corruption, severity), np.zeros(len(val_labels), bool))
            info["duplicates"] += int(seen[row])
            info["label_mismatches"] += int(wnid_index[wnid] != val_labels[row])
            seen[row] = True
            if row >= check_rows:
                return False
        wanted[name] = ((corruption, severity), row, wnid_index[wnid])
        return True

    keys, rows, labels, xs, oks, rights = [], [], [], [], [], []
    extra = {"pos": [], "bytes": [], "resized": [], "fast": []}
    files = iter_tar(open_archive(raw, fmt), want, info)
    while True:
        try:
            name, data = next(files)
        except (StopIteration, Stopped):
            break
        if stop.is_set():
            return
        key, row, lab = wanted.pop(name)
        x, ok, right = decode_224(data)
        info["failed_decodes"] = info.get("failed_decodes", 0) + int(not ok)
        if row < check_rows and ok and right:
            rc, fast = protocol_inputs(data, x)
            extra["pos"].append(len(rows)), extra["bytes"].append(data), extra["resized"].append(rc)
            extra["fast"].append(fast)
        keys.append(key), rows.append(row), labels.append(lab), xs.append(x), oks.append(ok), rights.append(right)
        if len(rows) == batch_size:
            yield (keys, np.array(rows), np.array(labels), np.stack(xs), np.array(oks), np.array(rights),
                   extra if extra["pos"] else None)
            keys, rows, labels, xs, oks, rights = [], [], [], [], [], []
            extra = {"pos": [], "bytes": [], "resized": [], "fast": []}
    if stop.is_set():
        return
    if rows:
        yield (keys, np.array(rows), np.array(labels), np.stack(xs), np.array(oks), np.array(rights),
               extra if extra["pos"] else None)
    while raw.read(1 << 22):                                # rest of the archive (end blocks) for the MD5
        pass


def threaded(gen, maxsize=8):
    """Run a generator in a background thread (reading and decoding overlap the GPU work)."""
    q, sentinel = queue.Queue(maxsize=maxsize), object()

    def work():
        try:
            for item in gen:
                q.put(item)
            q.put(sentinel)
        except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
            q.put(e)
    th = threading.Thread(target=work, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is sentinel:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def clean_batches(items, batch_size, workers):
    from torch.utils.data import DataLoader
    dl = DataLoader(CleanDataset(items), batch_size=batch_size, shuffle=False, num_workers=workers,
                    prefetch_factor=4 if workers > 0 else None)
    for x, lab, idx, ok in dl:
        n = len(idx)
        yield [("clean", 0)] * n, idx.numpy(), lab.numpy(), x.numpy(), ok.numpy(), np.ones(n, bool), None


# --------------------------------------------------------------------------- report
def report(store_rows, stream_info, family, args, report_dir: Path, versions, minutes, ok_md5, problems,
           protocol=None) -> str:
    import pandas as pd
    report_dir.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame([r for rows in store_rows for r in rows],
                       columns=["dataset", "corruption", "severity", "model", "n", "top1", "mean_conf",
                                "failed_decodes", "not_224"])
    acc.to_csv(report_dir / "accuracy.csv", index=False)
    corrs = FAMILIES[family]["corruptions"]
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "ok" if ok else "CHECK", "detail": detail})

    n_sets = int(acc[acc.corruption != "clean"].dataset.nunique()) if len(acc) else 0
    check("archive MD5 and size equal Zenodo", ok_md5,
          f"{stream_info.get('md5')} vs {FAMILIES[family]['md5']}; {stream_info.get('bytes')} vs {FAMILIES[family]['bytes']} bytes")
    check("all corruption-severity sets complete", n_sets == len(corrs) * len(SEVERITIES),
          f"{n_sets} of {len(corrs) * len(SEVERITIES)}")
    check("each set holds every validation image once",
          stream_info["duplicates"] == 0 and stream_info["unknown_images"] == 0 and n_sets > 0,
          f"duplicates {stream_info['duplicates']}, images not in the validation set {stream_info['unknown_images']}")
    check("class folders equal validation labels", stream_info["label_mismatches"] == 0,
          f"{stream_info['label_mismatches']} mismatches")
    fails = int(acc.groupby("dataset").failed_decodes.first().sum()) if len(acc) else 0
    not224 = int(acc.groupby("dataset").not_224.first().sum()) if len(acc) else 0
    check("every tar header valid", stream_info.get("bad_blocks", 0) == 0,
          f"{stream_info.get('skipped_bytes', 0)} bytes skipped in {stream_info.get('bad_blocks', 0)} places "
          f"(first bytes there: {stream_info.get('examples_bad', [])})")
    check("no decoding failures", fails == 0, f"{fails} images")
    check("all images 224 x 224", not224 == 0, f"{not224} images resized")
    sub = acc[(acc.model == "resnet50") & (acc.corruption != "clean")]
    ref_rows = []
    for c in corrs:
        g = sub[sub.corruption == c]
        if len(g) == len(SEVERITIES) and c in REF_RN50_TOP1:
            m = float(g.top1.mean())
            ref_rows.append(f"{c} {m:.2f} vs {REF_RN50_TOP1[c]}")
            check(f"ResNet-50 {c} vs Rusak et al. 2020 (within {REF_TOL})", abs(m - REF_RN50_TOP1[c]) <= REF_TOL,
                  f"{m:.2f} vs {REF_RN50_TOP1[c]}")
    viol = 0
    for (c, mo), g in acc[acc.corruption != "clean"].groupby(["corruption", "model"]):
        t = g.sort_values("severity").top1.to_numpy()
        viol += int((np.diff(t) > 0).sum())
    check("accuracy falls with every severity step", viol == 0, f"{viol} increases")
    for p in problems:
        check("run problem", False, p)
    pd.DataFrame(checks).to_csv(report_dir / "checks.csv", index=False)
    (report_dir / "stream.json").write_text(json.dumps(stream_info, indent=1))
    (report_dir / "config.json").write_text(json.dumps({"family": family, "corruptions": corrs, "args": vars(args),
                                                        "versions": versions, "md5_expected": FAMILIES[family]["md5"],
                                                        "reference_rn50": REF_RN50_TOP1, "r2_val_top1": R2_VAL_TOP1},
                                                       indent=1, default=str))
    if len(acc):
        _plot(acc, corrs, report_dir / "accuracy.png")

    L = [f"===== IMAGENET-C {family.upper()} RESULTS =====",
         f"ImageNet-C {family} | {', '.join(corrs)} x severities 1-5 | runtime {minutes:.0f} min | GPUs {versions.get('gpus')} | "
         f"torch {versions.get('torch')} | torchvision {versions.get('torchvision')} | open_clip {versions.get('open_clip')}",
         f"archive: {stream_info.get('source')} | {stream_info.get('bytes', 0) / 1e9:.2f} GB in "
         f"{stream_info.get('seconds', 0) / 60:.0f} min | reconnects {stream_info.get('reconnects')} | "
         f"MD5 {stream_info.get('md5')} ({'matches Zenodo' if ok_md5 else 'DOES NOT MATCH ' + FAMILIES[family]['md5']})",
         f"archive format {stream_info.get('format')} | tar headers {stream_info.get('headers', 0)} | "
         f"files {stream_info['members']} | images used {stream_info['images']} | other files {stream_info['other_members']}"
         f" | unknown images {stream_info['unknown_images']}", ""]
    if len(acc):
        piv = acc.pivot_table(index=["corruption", "severity"], columns="model", values="top1", sort=False).round(2)
        L += ["TOP-1 ACCURACY (%)", piv.to_string(), ""]
        clean = acc[acc.corruption == "clean"]
        if len(clean):
            L.append("Clean control vs ImageNet val of run R2 (top-1 %): " + "; ".join(
                f"{r.model} {r.top1:.2f} vs {R2_VAL_TOP1.get(r.model, float('nan')):.2f} "
                f"({r.top1 - R2_VAL_TOP1.get(r.model, float('nan')):+.2f})" for r in clean.itertuples()))
        means = acc[acc.corruption != "clean"].groupby("model").top1.mean()
        L.append("Mean over this family's sets (top-1 %): " + "; ".join(f"{k} {v:.2f}" for k, v in means.items()))
        conf = acc.pivot_table(index=["corruption", "severity"], columns="model", values="mean_conf", sort=False).round(3)
        L += ["", "MEAN TOP-1 CONFIDENCE (mean largest softmax probability)", conf.to_string()]
    if protocol is not None and protocol[0]:
        L += [""] + protocol_text(protocol[0], protocol[1], report_dir)
    L += ["", "CHECKS"] + [f"  {c['result']:5s} {c['check']}: {c['detail']}" for c in checks]
    L.append(f"===== END IMAGENET-C {family.upper()} RESULTS =====")
    text = "\n".join(L)
    (report_dir / "summary.txt").write_text(text + "\n")
    return text


def protocol_text(rows, errors, report_dir: Path) -> list[str]:
    """Writes protocol_check.csv and returns the summary lines of the protocol check."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "protocol_check.csv", index=False)
    variants = [v for v in PROTOCOL_VARIANTS if f"top1_{v}" in df]
    n = int(df.n.min()) if len(df) else 0
    L = [f"PROTOCOL CHECK ({df.model.iloc[0]}, first {n} validation images of every set; top-1 %, and the change "
         f"against the main run in points)"]
    t = df.set_index(["corruption", "severity"])[["top1_main"] + [f"top1_{v}" for v in variants]].copy()
    for v in variants:
        t[f"top1_{v}"] = t[f"top1_{v}"] - t["top1_main"]
    t.columns = ["main"] + [f"{v} (change)" for v in variants]
    L.append(t.round(2).to_string())
    L.append("Mean change over all sets (points): " + "; ".join(
        f"{v} {(df[f'top1_{v}'] - df.top1_main).mean():+.2f} (agreement with main {df[f'agree_{v}'].mean():.4f})"
        for v in variants))
    for v in ("gpu_decode", "fast_decoder"):
        if f"mean_pixel_diff_{v}" in df:
            L.append(f"Mean absolute pixel difference, {v} against PIL: {df[f'mean_pixel_diff_{v}'].mean():.3f} (0-255 scale)")
    L.append(f"Largest |logit| difference fp32 against fp16 logits: {df.max_abs_logit_diff_fp32.max():.4f}")
    by = df.groupby("corruption")
    ref = [f"{c}: main {g.top1_main.mean():.2f}" + "".join(f", {v} {g[f'top1_{v}'].mean():.2f}" for v in variants)
           + (f" | reference {REF_RN50_TOP1[c]}" if c in REF_RN50_TOP1 and df.model.iloc[0] == "resnet50" else "")
           for c, g in by]
    L.append("Per corruption, mean over severities: " + " || ".join(ref))
    for v, e in errors.items():
        L.append(f"variant {v} not run: {e}")
    return L


def _plot(acc, corrs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(acc.model))
    short = {"resnet50": "RN50", "vit_b_16": "ViT", "convnext_tiny": "CNX", "clip_vit_b16": "CLIP"}
    fig, axes = plt.subplots(1, len(corrs), figsize=(3.6 * len(corrs), 3.4), sharey=True, squeeze=False)
    clean = acc[acc.corruption == "clean"].set_index("model").top1
    for ax, c in zip(axes[0], corrs):
        g = acc[acc.corruption == c]
        for m in models:
            gm = g[g.model == m].sort_values("severity")
            xs, ys = list(gm.severity), list(gm.top1)
            if m in clean.index:
                xs, ys = [0] + xs, [clean[m]] + ys
            ax.plot(xs, ys, marker="o", ms=3, label=short.get(m, m))
        ax.set_title(c.replace("_", " "))
        ax.set_xlabel("severity (0 = clean control)")
        ax.set_xticks(range(0, 6))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("top-1 accuracy (%)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- protocol check only
def run_protocol_only(args, fam, sources, ids, labels, index, wnid_index, report_dir: Path, vers, t0) -> int:
    """Streams a family archive (MD5 and size checked, every image checked by name) and runs only the protocol
    check on the first N validation images of every set. No prediction files are written."""
    import pandas as pd
    import torch
    corrs, n_sets = fam["corruptions"], len(fam["corruptions"]) * len(SEVERITIES)
    info = {"source": None, "members": 0, "parsed": 0, "images": 0, "other_members": 0, "unknown_images": 0,
            "skipped_done": 0, "duplicates": 0, "label_mismatches": 0, "failed_decodes": 0, "bytes": 0,
            "seconds": 0, "reconnects": 0, "md5": None, "examples_other": [], "examples_unknown": [], "headers": 0,
            "bad_blocks": 0, "skipped_bytes": 0, "examples_bad": [], "format": None, "probes": []}
    print(f"[{args.family}] protocol check only: {args.protocol_model} on the first {args.protocol_check} validation "
          f"images of every set; no predictions are saved", flush=True)
    source, info["probes"] = select_source(sources, fam["bytes"])
    info["source"], info["format"] = source, info["probes"][-1]["format"]
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cudnn.benchmark = True
    model = bic.load_model(args.protocol_model, dev, pretrained=not args.no_pretrained)
    checker, audit, problems = ProtocolCheck(model), {}, []
    print(f"  loaded {args.protocol_model} on {dev}; variants: "
          + "; ".join(f"{k} = {v}" for k, v in PROTOCOL_VARIANTS.items()), flush=True)
    t_s = time.time()
    hs = HashingStream(source)
    buf = io.BufferedReader(hs, buffer_size=1 << 22)
    stop = threading.Event()
    gen = tar_batches(buf, info["format"], corrs, index, wnid_index, set(), args.batch_size, stop, info,
                      check_rows=args.protocol_check, audit=audit, val_labels=labels)
    try:
        info["images"] = infer(threaded(gen), [model], None, t0, args.time_budget_h,
                               n_sets * min(args.protocol_check, len(ids)), checker=checker,
                               status=lambda: f" | archive {hs.pos / 1e9:.1f} of {fam['bytes'] / 1e9:.1f} GB, "
                                              f"{hs.pos / 1e6 / max(time.time() - t_s, 1e-9):.1f} MB/s")
    except TimeBudgetExceeded:
        problems.append("time budget reached")
    finally:
        stop.set()
        info.update({"bytes": hs.pos, "total_bytes": hs.total, "seconds": round(time.time() - t_s, 1),
                     "reconnects": hs.reconnects, "md5": hs.md5.hexdigest(), "response": hs.headers})
    print(f"[{args.family}] archive read: {hs.pos / 1e9:.2f} GB in {(time.time() - t_s) / 60:.1f} min, "
          f"MD5 {info['md5']}", flush=True)
    ok_md5 = hs.pos == (hs.total or hs.pos) == fam["bytes"] and info["md5"] == fam["md5"]
    complete = sum(int(a.all()) for a in audit.values())
    if not ok_md5:
        problems.append("archive MD5 or size does not match Zenodo")
    if complete != n_sets:
        problems.append(f"{complete} of {n_sets} sets complete")
    if info["duplicates"] or info["label_mismatches"] or info["unknown_images"]:
        problems.append(f"{info['duplicates']} duplicates, {info['label_mismatches']} label mismatches, "
                        f"{info['unknown_images']} unknown images")
    report_dir.mkdir(parents=True, exist_ok=True)
    checks = [("archive MD5 and size equal Zenodo", ok_md5, f"{info['md5']} vs {fam['md5']}; {hs.pos} vs {fam['bytes']} bytes"),
              ("all corruption-severity sets complete (checked by name)", complete == n_sets, f"{complete} of {n_sets}"),
              ("each set holds every validation image once", info["duplicates"] == 0 and info["unknown_images"] == 0,
               f"duplicates {info['duplicates']}, images not in the validation set {info['unknown_images']}"),
              ("class folders equal validation labels", info["label_mismatches"] == 0, f"{info['label_mismatches']} mismatches"),
              ("every tar header valid", info["bad_blocks"] == 0, f"{info['skipped_bytes']} bytes skipped"),
              ("no decoding failures (checked images)", info["failed_decodes"] == 0, f"{info['failed_decodes']} images")]
    pd.DataFrame([{"check": c, "result": "ok" if ok else "CHECK", "detail": d} for c, ok, d in checks]).to_csv(
        report_dir / "checks.csv", index=False)
    (report_dir / "stream.json").write_text(json.dumps(info, indent=1, default=str))
    (report_dir / "config.json").write_text(json.dumps({"family": args.family, "mode": "protocol check only",
                                                        "args": vars(args), "versions": vers}, indent=1, default=str))
    L = [f"===== IMAGENET-C {args.family.upper()} PROTOCOL CHECK =====",
         f"ImageNet-C {args.family} | protocol check only, no predictions saved | runtime {(time.time() - t0) / 60:.0f} min | "
         f"torch {vers.get('torch')} | torchvision {vers.get('torchvision')} | PIL {vers.get('PIL')}",
         f"archive: {source} | {hs.pos / 1e9:.2f} GB in {info['seconds'] / 60:.0f} min | reconnects {hs.reconnects} | "
         f"MD5 {info['md5']} ({'matches Zenodo' if ok_md5 else 'DOES NOT MATCH ' + fam['md5']})",
         f"archive format {info['format']} | files {info['members']} | images checked by name {info['parsed']} | "
         f"images decoded {info['images']}", ""]
    if checker.acc:
        L += protocol_text(checker.rows(), checker.errors, report_dir)
    L += ["", "CHECKS"] + [f"  {'ok' if ok else 'CHECK':5s} {c}: {d}" for c, ok, d in checks]
    L.append(f"===== END IMAGENET-C {args.family.upper()} PROTOCOL CHECK =====")
    text = "\n".join(L)
    (report_dir / "summary.txt").write_text(text + "\n")
    print(text, flush=True)
    if problems:
        print("RUN NOT COMPLETE: " + "; ".join(problems), flush=True)
        return 1
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--source", nargs="+", default=None,
                    help="archive URLs or local paths, tried in order (default: the Zenodo download links)")
    ap.add_argument("--clean", action="store_true", help="also the clean control (severity 0)")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--imagenet-root", default=None, help="folder with LOC_val_solution.csv (default: search)")
    ap.add_argument("--search-roots", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--models", nargs="+", default=list(bic.MODELS))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 8))
    ap.add_argument("--time-budget-h", type=float, default=7.5)
    ap.add_argument("--protocol-check", type=int, default=0, metavar="N",
                    help="protocol check on the first N validation images of every set (0 = off)")
    ap.add_argument("--protocol-model", default="resnet50")
    ap.add_argument("--protocol-only", action="store_true",
                    help="only the protocol check: stream the archive, save no predictions")
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--md5", default=None, help=argparse.SUPPRESS)                    # tests only
    ap.add_argument("--bytes", type=int, default=None, help=argparse.SUPPRESS)        # tests only
    ap.add_argument("--expect-val", type=int, default=None, help=argparse.SUPPRESS)   # tests only
    args = ap.parse_args(argv)

    import torch
    t0 = time.time()
    fam = FAMILIES[args.family]
    if args.md5 or args.bytes:
        fam = {**fam, "md5": args.md5 or fam["md5"], "bytes": args.bytes or fam["bytes"]}
        FAMILIES[args.family] = fam
    sources = args.source or [u.format(args.family) for u in ZENODO_URLS]
    source = sources[0]
    out = Path(args.out_dir)
    raw, pending = out / "raw_logits", out / "raw_logits" / "pending"
    raw.mkdir(parents=True, exist_ok=True)
    pending.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir or f"results/imagenet_c_{args.family}")
    if args.expect_val:
        di.VAL_EXPECTED = args.expect_val
    vers = bic.versions()
    print("versions:", json.dumps(vers), flush=True)
    root = Path(args.imagenet_root) if args.imagenet_root else di.find_imagenet_root(args.search_roots)
    wnids = di.imagenet_wnids(root)
    items, ids = di.imagenet_val_items(root, wnids)
    di.check_count("imagenet_val", len(items), di.VAL_EXPECTED, tol=0.0)
    labels = np.array([lab for _, lab in items], dtype=np.int16)
    index = {i: r for r, i in enumerate(ids)}
    wnid_index = {w: i for i, w in enumerate(wnids)}
    print(f"ImageNet root: {root} | {len(ids)} validation images", flush=True)
    if args.protocol_only:
        if args.protocol_check <= 0:
            raise ValueError("--protocol-only needs --protocol-check N > 0")
        return run_protocol_only(args, fam, sources, ids, labels, index, wnid_index, report_dir, vers, t0)

    def finished(corruption, severity):
        return all((raw / f"{set_name(corruption, severity)}__{m}.npz").exists() for m in args.models)
    todo_sets = [(c, s) for c in fam["corruptions"] for s in SEVERITIES if not finished(c, s)]
    need_clean = args.clean and not finished("clean", 0)

    stream_info = {"source": source, "members": 0, "parsed": 0, "images": 0, "other_members": 0,
                   "unknown_images": 0, "skipped_done": 0, "duplicates": 0, "label_mismatches": 0, "bytes": 0,
                   "seconds": 0, "reconnects": 0, "md5": None, "examples_other": [], "examples_unknown": [],
                   "headers": 0, "bad_blocks": 0, "skipped_bytes": 0, "examples_bad": [], "format": None,
                   "probes": []}
    problems, rows_done, ok_md5, checker = [], {}, False, None
    if todo_sets:                                           # before anything slow: is the archive reachable?
        print(f"[{args.family}] checking the archive source", flush=True)
        source, stream_info["probes"] = select_source(sources, fam["bytes"])
        stream_info["source"], stream_info["format"] = source, stream_info["probes"][-1]["format"]
        print(f"[{args.family}] using {source} (format: {stream_info['format']})", flush=True)
    if todo_sets or need_clean:
        gpus = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
        torch.backends.cudnn.benchmark = True
        models, load = [], {g: 0.0 for g in gpus}
        for name in sorted(args.models, key=lambda n: -bic.GFLOPS.get(n, 1.0)):     # balance work across GPUs
            dev = min(gpus, key=lambda g: load[g])
            load[dev] += bic.GFLOPS.get(name, 1.0)
            t1 = time.time()
            m = bic.load_model(name, dev, pretrained=not args.no_pretrained)
            if not name.startswith("tiny") and crop_of(m) != SIZE:
                raise ValueError(f"{name}: input size {crop_of(m)}, expected {SIZE}")
            models.append(m)
            print(f"  loaded {name} on {dev} ({time.time() - t1:.0f}s) | normalization {norm_of(m)}", flush=True)
        models.sort(key=lambda m: args.models.index(m.name))
        meta_base = {"family": args.family, "source": source, "md5_expected": fam["md5"], "versions": vers,
                     "protocol": "ImageNet-C images at 224 x 224, model normalization only"}
        store = Store(ids, labels, wnids, models, {"pending": pending, "clean": raw}, meta_base)
        checker = None
        if args.protocol_check and todo_sets:
            pm = [m for m in models if m.name == args.protocol_model]
            if not pm:
                raise ValueError(f"--protocol-model {args.protocol_model} is not among --models")
            checker = ProtocolCheck(pm[0])
            print(f"protocol check: {args.protocol_model} on the first {args.protocol_check} validation images of "
                  f"every set; variants: " + "; ".join(f"{k} = {v}" for k, v in PROTOCOL_VARIANTS.items()), flush=True)
        try:
            if need_clean:
                print("[imagenet_c_clean] clean control: resize 256, centre crop 224, JPEG quality 85", flush=True)
                infer(clean_batches(items, args.batch_size, args.workers), models, store, t0, args.time_budget_h,
                      len(items))
            if todo_sets:
                skip = {(c, s) for c in fam["corruptions"] for s in SEVERITIES} - set(todo_sets)
                print(f"[{args.family}] streaming {source} ({fam['bytes'] / 1e9:.1f} GB); {len(todo_sets)} sets to do",
                      flush=True)
                t_s = time.time()
                hs = HashingStream(source)
                buf = io.BufferedReader(hs, buffer_size=1 << 22)
                stop = threading.Event()
                gen = tar_batches(buf, stream_info["format"], fam["corruptions"], index, wnid_index, skip,
                                  args.batch_size, stop, stream_info, check_rows=args.protocol_check)
                try:
                    stream_info["images"] = infer(
                        threaded(gen), models, store, t0, args.time_budget_h, len(todo_sets) * len(ids),
                        status=lambda: f" | archive {hs.pos / 1e9:.1f} of {fam['bytes'] / 1e9:.1f} GB, "
                                       f"{hs.pos / 1e6 / max(time.time() - t_s, 1e-9):.1f} MB/s",
                        checker=checker)
                finally:
                    stop.set()
                    stream_info.update({"bytes": hs.pos, "total_bytes": hs.total, "seconds": round(time.time() - t_s, 1),
                                        "reconnects": hs.reconnects, "md5": hs.md5.hexdigest(),
                                        "response": hs.headers})
                    print(f"[{args.family}] archive read: {hs.pos / 1e9:.2f} GB in {(time.time() - t_s) / 60:.1f} min "
                          f"({hs.pos / 1e6 / max(time.time() - t_s, 1e-9):.1f} MB/s), MD5 {hs.md5.hexdigest()}",
                          flush=True)
                complete = hs.pos == (hs.total or hs.pos) == fam["bytes"]
                ok_md5 = complete and stream_info["md5"] == fam["md5"]
                if not complete:
                    problems.append(f"archive size: read {hs.pos} bytes (server {hs.total}, Zenodo {fam['bytes']})")
        except TimeBudgetExceeded:
            problems.append("time budget reached; unfinished sets not saved")
            print("time budget reached - stopping; re-run to continue", flush=True)
        stream_info.update(store.issues)
        rows_done = store.done
        missing = [k for k in todo_sets + [("clean", 0)] * need_clean if k not in store.done]
        if missing:
            problems.append("sets missing or incomplete: " + ", ".join(set_name(*k) for k in missing))
        if stream_info["label_mismatches"] or stream_info["duplicates"]:
            problems.append(f"{stream_info['label_mismatches']} label mismatches, {stream_info['duplicates']} duplicates")
        verified = ok_md5 and not problems
        moved = 0
        for p in sorted(pending.glob("*.npz")):
            if verified:
                os.replace(p, raw / p.name)
                moved += 1
        if todo_sets:
            print(f"[{args.family}] MD5 {'verified' if ok_md5 else 'NOT verified'}; "
                  f"{moved} files moved to {raw}" + ("" if verified else f"; files left in {pending}"), flush=True)
    else:
        ok_md5 = True
        print(f"[{args.family}] all sets done already - nothing to do", flush=True)

    # rows of every finished set (also those of earlier runs)
    all_rows = []
    for c, s in [("clean", 0)] * args.clean + [(c, s) for c in fam["corruptions"] for s in SEVERITIES]:
        key = (c, s)
        if key in rows_done:
            all_rows.append(rows_done[key])
        elif finished(c, s):
            rr = []
            for mname in args.models:
                with np.load(raw / f"{set_name(c, s)}__{mname}.npz") as z:
                    m = json.loads(str(z["meta"]))
                rr.append({k: m[k] for k in ("dataset", "corruption", "severity", "model", "n", "top1", "mean_conf",
                                             "failed_decodes", "not_224")})
            all_rows.append(rr)
    if not todo_sets and stream_info["md5"] is None:
        stream_info["md5"] = "verified in an earlier run" if not problems else None
    protocol = (checker.rows(), checker.errors) if (todo_sets or need_clean) and checker is not None else None
    text = report(all_rows, stream_info, args.family, args, report_dir, vers, (time.time() - t0) / 60,
                  ok_md5 or not todo_sets, problems, protocol)
    names = [set_name(c, s) for c, s in [("clean", 0)] * args.clean + [(c, s) for c in fam["corruptions"]
                                                                       for s in SEVERITIES]]
    man = [{"path": f"raw_logits/{p.name}", "bytes": p.stat().st_size, "sha256": sha256_file(p)}
           for p in sorted(raw.glob("imagenet_c_*.npz")) if p.name.split("__")[0] in names]
    import pandas as pd
    pd.DataFrame(man, columns=["path", "bytes", "sha256"]).to_csv(report_dir / "manifest.csv", index=False)
    print(f"manifest: {len(man)} prediction files, {sum(m['bytes'] for m in man) / 1e9:.2f} GB "
          f"-> {report_dir / 'manifest.csv'}", flush=True)
    print(text, flush=True)
    if problems or not (ok_md5 or not todo_sets):
        print("RUN NOT COMPLETE: " + "; ".join(problems or ["archive MD5 does not match"]), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
