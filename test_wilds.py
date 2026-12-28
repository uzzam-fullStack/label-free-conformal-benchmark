"""Tests for build_wilds.py (run G5) on fake WILDS archives and fake CodaLab bundles in the real formats,
served over local HTTP, with small random ResNet-18 checkpoints in the four WILDS checkpoint layouts.
The official metrics are computed by an independent reference implementation of the WILDS evaluation.
Run: `python test_wilds.py`."""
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

import build_wilds as bw

K = {"rxrx1": 7, "iwildcam": 6}
SMALL = {"rxrx1": 32, "iwildcam": 48}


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


# --------------------------------------------------------------------------- fake data
def fake_metadata(dataset, rng):
    rows = []
    if dataset == "rxrx1":
        for exp, ds, n in (("HEPG2-01", "train", 16), ("U2OS-01", "train", 14), ("HEPG2-08", "val", 10),
                           ("RPE-09", "test", 12), ("U2OS-05", "test", 8)):
            for i in range(n):
                rows.append({"site_id": f"{exp}_1_{i}", "well_id": f"{exp}_1_W{i:02d}", "cell_type": exp[:4],
                             "dataset": ds, "experiment": exp, "plate": 1 + i % 2, "well": f"B{i:02d}",
                             "site": 1 + i % 2, "well_type": "treatment", "sirna": f"s{i}",
                             "sirna_id": int(rng.integers(0, K[dataset]))})
    else:
        for split, n in (("train", 20), ("val", 10), ("test", 14), ("id_val", 8), ("id_test", 9)):
            for i in range(n):
                rows.append({"split": split, "location": int(rng.integers(0, 5)), "filename": f"{split}{i:03d}x.jpg",
                             "y": int(rng.integers(0, K[dataset])), "datetime": "2013-01-01 00:00:00"})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)          # metadata order is not split order
    return df


def fake_image(dataset, rng):
    from PIL import Image
    b = io.BytesIO()
    if dataset == "rxrx1":
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(b, format="PNG")
    else:
        h, w = int(rng.integers(30, 70)), int(rng.integers(30, 70))
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, format="JPEG", quality=90)
    return b.getvalue()


def fake_archive(dataset, df, rng, path: Path, drop_image=False):
    """tar.gz in the WILDS layout; metadata.csv placed last (the reader must not depend on its position)."""
    top = {"rxrx1": "rxrx1_v1.0", "iwildcam": "iwildcam_v2.0"}[dataset]
    keys = bw.image_key(dataset, df)
    images = {k: fake_image(dataset, rng) for k in keys}
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tf:
        def add(name, data):
            ti = tarfile.TarInfo(f"{top}/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        add("RELEASE_v1.0.txt", b"release")
        order = list(rng.permutation(len(keys)))
        if drop_image:
            order = order[1:]
        for i in order:
            add(keys[i], images[keys[i]])
        add("README.md", b"readme")
        add("metadata.csv", df.to_csv(index=False).encode())
    path.write_bytes(gzip.compress(raw.getvalue()))
    return images


def wilds_checkpoint(net, layout: str, epoch: int):
    """A checkpoint dict as WILDS saves it: {'algorithm': state_dict, 'epoch', 'best_val_metric'}."""
    import torch
    sd = net.state_dict()
    if layout == "erm":
        alg = {f"model.{k}": v for k, v in sd.items()}
    elif layout == "deepcoral":
        alg = {f"model.0.{k}": v for k, v in sd.items() if not k.startswith("fc.")}
        alg.update({"model.1.weight": sd["fc.weight"], "model.1.bias": sd["fc.bias"]})
        alg.update({f"featurizer.{k}": v for k, v in sd.items() if not k.startswith("fc.")})
        alg.update({"classifier.weight": sd["fc.weight"], "classifier.bias": sd["fc.bias"]})
    elif layout == "irm":
        alg = {f"model.module.{k}": v for k, v in sd.items()}
    else:
        alg = {f"model.{k}": v for k, v in sd.items()}
        alg["group_weights"] = torch.ones(3) / 3
    return {"algorithm": alg, "epoch": epoch, "best_val_metric": np.float64(0.4)}


def reference_predictions(dataset, net, images: dict, keys):
    """WILDS evaluation written independently: torchvision transforms on PIL images, fp32 on the CPU."""
    import torch
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    from PIL import Image
    if dataset == "iwildcam":
        tr = T.Compose([T.Resize((SMALL[dataset], SMALL[dataset])), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    else:
        def standardize(x):
            mean, std = x.mean(dim=(1, 2)), x.std(dim=(1, 2))
            std[std == 0.] = 1.
            return TF.normalize(x, mean, std)
        tr = T.Compose([T.ToTensor(), T.Lambda(standardize)])
    x = torch.stack([tr(Image.open(io.BytesIO(images[k]))) for k in keys])
    with torch.inference_mode():
        return net.eval()(x).numpy()


def make_world(d: Path, rng, offsets=None, drop_image=None, bad_hash=None, bad_arch=None):
    """Fake archives + fake CodaLab bundles; returns (main args, models by dataset)."""
    import torch
    import torchvision
    offsets, web = offsets or {}, d / "web"
    spec, sources = {}, {}
    for dataset in ("rxrx1", "iwildcam"):
        df = fake_metadata(dataset, rng)
        arc = web / f"{dataset}.tar.gz"
        arc.parent.mkdir(parents=True, exist_ok=True)
        images = fake_archive(dataset, df, rng, arc, drop_image=drop_image == dataset)
        digest = hashlib.sha256(arc.read_bytes()).hexdigest()
        models = {}
        for j, (name, (bundle, fname, _)) in enumerate(bw.DATASETS[dataset]["models"].items()):
            torch.manual_seed(100 * j + len(dataset))
            net = torchvision.models.resnet18(weights=None, num_classes=K[dataset])
            if bad_arch == (dataset, name):
                net = torchvision.models.resnet34(weights=None, num_classes=K[dataset])
            bdir = web / "rest" / "bundles" / bundle / "contents" / "blob"
            bdir.mkdir(parents=True, exist_ok=True)
            torch.save(wilds_checkpoint(net, name, epoch=3), bdir / fname)
            models[name] = (bundle, fname, (bdir / fname).stat().st_size)
            split_arr = bw.split_names(dataset, df)
            keys = bw.image_key(dataset, df)
            for split in bw.DATASETS[dataset]["eval_splits"]:
                sel = np.flatnonzero(split_arr == split)
                pred = reference_predictions(dataset, net, images, keys[sel]).argmax(1)
                m = bw.metrics(df[bw.DATASETS[dataset]["label"]].to_numpy()[sel], pred)
                m["acc_avg"] += offsets.get((dataset, name, split), 0.0)
                rows = [{"epoch": e, **({k: v for k, v in m.items()} if e == 3 else
                                        {k: float(rng.random()) for k in m})} for e in range(5)]
                pd.DataFrame(rows).to_csv(bdir / f"{split}_eval.csv", index=False)
                if bw.DATASETS[dataset]["pred_file"]:
                    pd.DataFrame(pred).to_csv(bdir / bw.DATASETS[dataset]["pred_file"].format(split=split),
                                              index=False, header=False)
        spec[dataset] = {"sha256": "0" * 64 if bad_hash == dataset else digest, "bytes": arc.stat().st_size,
                         "models": models, "size": None if dataset == "rxrx1" else SMALL[dataset],
                         "stored_size": SMALL[dataset] if dataset == "rxrx1" else None}
        sources[dataset] = f"{dataset}.tar.gz"
    (d / "spec.json").write_text(json.dumps(spec))
    return sources


def _run(d: Path, url: str, sources: dict, extra=()):
    (d / "sources.json").write_text(json.dumps({k: [f"{url}/{v}"] for k, v in sources.items()}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bw.main(["--out-dir", str(d / "out"), "--report-dir", str(d / "rep"), "--scratch", str(d / "scratch"),
                        "--codalab", url + "/rest/bundles/{}/contents/blob/{}", "--source-json", str(d / "sources.json"),
                        "--spec-json", str(d / "spec.json"), "--arch", "resnet18", "--batch-size", "16",
                        "--workers", "2", *extra])


def _restore():
    import importlib
    importlib.reload(bw)


# --------------------------------------------------------------------------- unit tests
def test_state_dict_layouts_load_exactly():
    import torch
    import torchvision
    torch.manual_seed(0)
    net = torchvision.models.resnet18(weights=None, num_classes=5).eval()
    x = torch.randn(2, 3, 40, 40)
    want = net(x)
    for layout in ("erm", "deepcoral", "irm", "groupdro"):
        sd = bw.wilds_state_dict(wilds_checkpoint(net, layout, 1)["algorithm"])
        other = torchvision.models.resnet18(weights=None, num_classes=5)
        missing, unexpected = other.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (layout, missing, unexpected)
        assert torch.allclose(other.eval()(x), want), layout


def test_checkpoint_with_numpy_scalar_loads_safely():
    import torch
    import torchvision
    with tempfile.TemporaryDirectory() as d:
        net = torchvision.models.resnet18(weights=None, num_classes=4)
        torch.save(wilds_checkpoint(net, "erm", 7), Path(d) / "c.pth")
        m = bw.WildsModel("erm", Path(d) / "c.pth", torch.device("cpu"), arch="resnet18")
        assert m.epoch == 7 and m.n_classes == 4 and abs(m.best_val_metric - 0.4) < 1e-12


def test_checkpoint_saved_with_numpy1_names_loads_safely():
    """WILDS saved its checkpoints with numpy 1.x, whose scalars pickle as numpy.core.multiarray.scalar."""
    import zipfile
    import torch
    import torchvision
    with tempfile.TemporaryDirectory() as d:
        net = torchvision.models.resnet18(weights=None, num_classes=4)
        src, dst = Path(d) / "new.pth", Path(d) / "old.pth"
        torch.save(wilds_checkpoint(net, "deepcoral", 5), src)
        with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
            n = 0
            for item in zi.infolist():
                data = zi.read(item.filename)
                if item.filename.endswith("data.pkl"):
                    n = data.count(b"numpy._core.multiarray")
                    data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
                zo.writestr(item, data)
        assert n >= 1
        m = bw.WildsModel("deepcoral", dst, torch.device("cpu"), arch="resnet18")
        assert m.epoch == 5 and abs(m.best_val_metric - 0.4) < 1e-12
        bad = Path(d) / "bad.pth"                       # any other object is still refused
        torch.save({"algorithm": {}, "epoch": 1, "x": object.__new__(tempfile.TemporaryDirectory)}, bad)
        try:
            bw.load_checkpoint(bad)
            raise AssertionError("unsafe object loaded")
        except Exception as e:  # noqa: BLE001
            assert "unsafe object loaded" not in str(e)


def test_splits_keys_and_member_paths():
    rng = np.random.default_rng(0)
    df = fake_metadata("rxrx1", rng)
    s = bw.split_names("rxrx1", df)
    assert set(s) == {"train", "val", "test", "id_test"}
    assert ((s == "id_test") == ((df.dataset == "train") & (df.site == 2))).all()
    k = bw.image_key("rxrx1", df.iloc[:1])[0]
    r = df.iloc[0]
    assert k == f"images/{r.experiment}/Plate{r.plate}/{r.well}_s{r.site}.png"
    assert bw.member_key("rxrx1_v1.0/images/HEPG2-01/Plate1/B02_s1.png", "images/") == "images/HEPG2-01/Plate1/B02_s1.png"
    assert bw.member_key("./iwildcam_v2.0/train/abc.jpg", "train/") == "train/abc.jpg"
    assert bw.member_key("iwildcam_v2.0/metadata.csv", "train/") is None
    di = fake_metadata("iwildcam", rng)
    assert (bw.split_names("iwildcam", di) == di.split.to_numpy()).all()


def test_preprocessing_equals_wilds_transforms():
    import torch
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    from PIL import Image
    rng = np.random.default_rng(1)
    for dataset in ("iwildcam", "rxrx1"):
        datas = [fake_image(dataset, rng) for _ in range(4)]
        size = 448 if dataset == "iwildcam" else None
        arrs, modes, ok = bw.decode_chunk(dataset, size, datas)
        assert all(ok)
        got = bw.preprocess(dataset, torch.from_numpy(np.stack(arrs)), torch.device("cpu"))
        if dataset == "iwildcam":
            tr = T.Compose([T.Resize((448, 448)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        else:
            def standardize(x):
                mean, std = x.mean(dim=(1, 2)), x.std(dim=(1, 2))
                std[std == 0.] = 1.
                return TF.normalize(x, mean, std)
            tr = T.Compose([T.ToTensor(), T.Lambda(standardize)])
        want = torch.stack([tr(Image.open(io.BytesIO(b))) for b in datas])
        assert got.shape == want.shape and torch.allclose(got, want, atol=1e-5), (dataset, (got - want).abs().max())
    blank = torch.zeros(1, 8, 8, 3, dtype=torch.uint8)                        # constant image: std 0 -> 1
    assert torch.isfinite(bw.preprocess("rxrx1", blank, torch.device("cpu"))).all()


def test_metrics_follow_wilds():
    from sklearn.metrics import f1_score
    y = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([0, 3, 1, 2, 0, 2])                                           # class 3 predicted, never true
    m = bw.metrics(y, p)
    assert abs(m["acc_avg"] - 4 / 6) < 1e-12
    assert abs(m["F1-macro_all"] - f1_score(y, p, average="macro", labels=[0, 1, 2])) < 1e-12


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
        assert len(names) == (4 + 5) * 4, names
        rep = pd.read_csv(d / "rep" / "reproduction.csv")
        # same checkpoints and preprocessing: equal up to near-tied logits of the random nets (batch-size
        # dependent CPU kernels), far inside the tolerances
        assert len(rep) == 4 * 3 + 4 * 4 * 3 and (rep["diff"].abs() <= rep["tol"]).all(), rep
        assert (rep["diff"].abs() < 1e-6).mean() >= 0.9, rep
        agr = pd.read_csv(d / "rep" / "agreement.csv")
        assert len(agr) == 12 and (agr.agreement >= 0.95).all(), agr
        checks = pd.read_csv(d / "rep" / "checks.csv")
        assert (checks.result == "ok").all(), checks
        meta = pd.read_csv(raw / "rxrx1_metadata.csv")
        z = np.load(raw / "rxrx1_id_test__deepcoral.npz")
        sel = meta[meta.wilds_split == "id_test"]
        assert list(z["ids"]) == list(sel.image) and np.array_equal(z["labels"], sel.sirna_id.to_numpy())
        man = pd.read_csv(d / "rep" / "manifest.csv")
        assert len(man) == 36 + 2
        text = (d / "rep" / "summary.txt").read_text()
        assert "===== WILDS RESULTS =====" in text and "REPRODUCTION" in text


def test_failures_are_reported():
    for case in ("offset", "hash", "missing", "arch"):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            try:
                kw = {"offset": {"offsets": {("iwildcam", "irm", "test"): 0.02}}, "hash": {"bad_hash": "rxrx1"},
                      "missing": {"drop_image": "iwildcam"}, "arch": {"bad_arch": ("rxrx1", "groupdro")}}[case]
                sources = make_world(d, rng, **kw)
                with serve(d / "web") as url:
                    assert _run(d, url, sources) == 1, case
            finally:
                _restore()
            checks = pd.read_csv(d / "rep" / "checks.csv")
            assert (checks.result == "CHECK").any(), case
            if case == "offset":
                rep = pd.read_csv(d / "rep" / "reproduction.csv")
                bad = rep[rep["diff"].abs() > rep["tol"]]
                assert len(bad) == 1 and bad.iloc[0][["dataset", "model", "split"]].tolist() == ["iwildcam", "irm", "test"]


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
