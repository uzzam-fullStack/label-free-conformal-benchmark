"""Unit tests of run C5d's analyses (c5d_analyses.py) with known answers: AUROC against scikit-learn, the cluster
bootstrap, the decision tree against brute force, N1-P1's rule, E10 and the one correction.
Run: `python test_c5d.py`. The end-to-end test on fake earlier runs is test_c5d_e2e.py."""
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import c5d_analyses as C
import cpshift as cp


def test_auroc():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=200), 1)                                # ties on purpose
    f = rng.random(200) < 0.3
    assert np.isclose(C.auroc(s, f), roc_auc_score(f, s))
    assert np.isnan(C.auroc(s, np.ones(200, bool)))


def test_cluster_bootstrap():
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(20), 5)
    W = C.cluster_weights(clusters, 400, 3)
    assert W.shape == (400, 100) and np.allclose(W.sum(axis=1), 100)     # 20 clusters x 5 units each draw
    assert all(len(set(W[b, clusters == c])) == 1 for b in range(5) for c in range(20))   # whole clusters
    s, f = rng.normal(size=100), rng.random(100) < 0.4
    one = C.boot_auroc(s, f, np.ones((1, 100)))
    assert np.isclose(one[0], C.auroc(s, f))
    b = C.boot_auroc(s, f, W)
    # a resample's AUROC equals the AUROC of the units repeated by their weights
    k = 7
    rep = np.repeat(np.arange(100), W[k].astype(int))
    assert np.isclose(b[k], C.auroc(s[rep], f[rep]))
    assert np.array_equal(C.cluster_weights(clusters, 50, 9), C.cluster_weights(clusters, 50, 9))


def _brute_tree(X, E, min_leaf):
    """Every tree of depth <= 2 by enumeration; its best value."""
    n = len(X)
    def splits(idx):
        out = []
        for fi, f in enumerate(C.FEATURES):
            v = X[f].values[idx]
            if f == "modality":
                for c in sorted(set(v)):
                    left = v == c
                    if min_leaf <= left.sum() <= len(idx) - min_leaf:
                        out.append(left)
            else:
                u = np.unique(v.astype(float))
                for a, b in zip(u[:-1], u[1:]):
                    left = v.astype(float) <= (a + b) / 2
                    if min_leaf <= left.sum() <= len(idx) - min_leaf:
                        out.append(left)
        return out
    leaf = lambda idx: E[idx].sum(axis=0).max()
    def d1(idx):
        return max([leaf(idx)] + [leaf(idx[l]) + leaf(idx[~l]) for l in splits(idx)])
    idx = np.arange(n)
    return max([d1(idx)] + [d1(idx[l]) + d1(idx[~l]) for l in splits(idx)])


def test_tree_is_optimal():
    rng = np.random.default_rng(2)
    for rep in range(3):
        n = 60
        X = pd.DataFrame({"n_classes": rng.choice([2, 5, 10, 100], n), "modality": rng.choice(["image", "text", "tabular"], n),
                          **{f: np.round(rng.normal(size=n), 1) for f in ("f1", "S1", "S2", "S3", "S4", "S5", "S6")}})
        E = rng.random((n, 7)) < np.where(X.S1.values[:, None] > 0, [0.8, 0.1, 0.1, 0, 0.3, 0.2, 0.1], [0.1, 0.7, 0.2, 0, 0.3, 0.2, 0.1])
        t = C.fit_tree(X, E, min_leaf=5)
        assert t["train_value"] == _brute_tree(X, E, 5)
        pred = C.predict(t, X)
        assert E[np.arange(n), pred].sum() == t["train_value"]


def test_tree_no_split_when_no_gain():
    X = pd.DataFrame({"n_classes": np.arange(30), "modality": ["image"] * 30, **{f: np.zeros(30) for f in
                                                                                 ("f1", "S1", "S2", "S3", "S4", "S5", "S6")}})
    E = np.zeros((30, 7), bool)
    E[:, 2] = True                                                       # one method always wins
    t = C.fit_tree(X, E, min_leaf=5)
    assert t["leaf"] == 2 and t["train_value"] == 30


def test_n1_p1_rule():
    rows = []
    for k, (n_contain, restored) in enumerate([(3, True), (2, True), (1, True), (0, False), (4, False)]):
        for r in range(4):
            c = r < n_contain
            rows.append({"group": "A", "dataset": f"d{k}", "target": "t", "model": "m", "trial": r, "alpha": 0.1,
                         "tau_s": 0.5, "tau_o": 0.5 if c else 0.2, "f1": 1.2, "f2": 1.2})
    pt = pd.DataFrame(rows)
    ls, units = [], []
    for k, (n_contain, restored) in enumerate([(3, True), (2, True), (1, True), (0, False), (4, False)]):
        for v in ("ecp1", "ecp2"):
            ls.append({"group": "A", "dataset": f"d{k}", "target": "t", "model": "m", "method": v, "score": "lac",
                       "alpha": 0.1, "restored": restored})
        units.append({"group": "A", "dataset": f"d{k}", "target": "t", "model": "m", "damaged": True})
    out = C.n1_p1(pt, pd.DataFrame(ls), pd.DataFrame(units))
    # contain (>= half of 4 trials): 3 yes, 2 yes, 1 no, 0 no, 4 yes; restored: T T T F F -> agree: T T F T F
    assert out["ecp1"]["agree"] == 3 and out["ecp1"]["n"] == 5 and not out["supported"]


def test_e10_and_one_correction():
    ls, units = [], []
    rng = np.random.default_rng(4)
    for k in range(8):
        key = {"group": "A", "dataset": f"d{k}", "target": "t", "model": "m"}
        units.append({**key, "damaged": True})
        for m in C.LABEL_FREE + ("split", "mondrian"):
            sc = C.PSCORE.get(m, "lac")
            ls.append({**key, "method": m, "score": sc, "alpha": 0.1, "cov_mean": 0.9, "restored": m != "sfcp",
                       "fuc_mean": 0.2 if m != "mondrian" else 0.05, "n_eligible": 6 if k else 3, "fuc_groups_mean": np.nan})
    a = argparse.Namespace(n_perm=1000, seed=0)
    e = C.e10(pd.DataFrame(ls), pd.DataFrame(units), a)
    assert e["n_qualifying"] == 7 and e["h1_supported"] and np.isclose(e["h2_mean_delta"], 0.15)
    assert np.isclose(e["h2_p"], 1 / 2 ** 7)                             # exact sign-flip, all 7 positive
    h1 = e["h1"].set_index("method")
    assert h1.loc["sfcp", "restored"] == 0 and h1.loc["qtc", "fuc_ge_010"] == 7
    p = np.array([0.001, 0.02, 0.04, 0.3])
    assert np.allclose(cp.holm(p), [0.004, 0.06, 0.08, 0.3])


def test_locate_saved(tmp=None):
    """Saved files are found as files, as members of a zip archive, and as a decompressed copy of a .csv.gz."""
    import gzip, hashlib, tempfile, zipfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        reg, alt = {}, {}
        for i, n in enumerate(C.SAVED_FILES):
            raw = f"x,y\n{i},{i}\n".encode()
            data = gzip.compress(raw, mtime=0) if n.endswith(".gz") else raw
            reg[n] = hashlib.sha256(data).hexdigest()
            if n.endswith(".gz"):
                alt[n] = (n[:-3], hashlib.sha256(raw).hexdigest())
            (td / "files").mkdir(exist_ok=True)
            (td / "files" / n).write_bytes(data)
        assert len(C.locate_saved([td / "files"], reg, alt)) == len(C.SAVED_FILES)
        (td / "z").mkdir()
        with zipfile.ZipFile(td / "z" / "saved.zip", "w") as z:          # an archive kept as a zip
            for n in C.SAVED_FILES:
                z.write(td / "files" / n, f"runs/{n}")
        found = C.locate_saved([td / "z"], reg, alt, extract_dir=td / "ex")
        assert len(found) == len(C.SAVED_FILES) and all(p.exists() for p in found.values())
        gz = next(n for n in C.SAVED_FILES if n.endswith(".gz"))
        (td / "dec").mkdir()
        for n in C.SAVED_FILES:                                            # a .gz stored decompressed
            src = td / "files" / n
            if n == gz:
                (td / "dec" / n[:-3]).write_bytes(gzip.decompress(src.read_bytes()))
            else:
                (td / "dec" / n).write_bytes(src.read_bytes())
        assert C.locate_saved([td / "dec"], reg, alt)[gz].name == gz[:-3]
        reg2 = dict(reg)
        reg2[C.SAVED_FILES[0]] = "0" * 64
        try:
            C.locate_saved([td / "files"], reg2, alt)
            raise AssertionError("a wrong SHA-256 must stop the run")
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all C5d unit tests passed")
