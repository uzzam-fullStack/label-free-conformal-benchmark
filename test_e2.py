"""Tests for E2 on fake raw logits in the R2 format. Run: `python test_e2.py`."""
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import build_image_cache as bic
import cpshift as cp
import e2_reproduction as e2
import e3_shift_damage as e3


def _fake_raw(raw: Path, rng, model="resnet50"):
    wnids = np.array([f"n{10000000 + 7 * i:08d}" for i in range(1000)])
    sub_r, sub_a = np.sort(rng.choice(1000, 200, replace=False)), np.sort(rng.choice(1000, 200, replace=False))
    def logits(y, signal, noise):
        L = rng.normal(scale=noise, size=(len(y), 1000)).astype(np.float32)
        L[np.arange(len(y)), y] += signal
        return L.astype(np.float16)
    specs = {"imagenet_val": (rng.integers(0, 1000, 4000), 6.0, 1.5, np.arange(1000)),
             "imagenet_v2": (rng.integers(0, 1000, 1500), 5.0, 1.5, np.arange(1000)),
             "imagenet_sketch": (rng.integers(0, 1000, 2000), 3.0, 1.5, np.arange(1000)),
             "imagenet_r": (rng.choice(sub_r, 1200), 3.5, 1.5, sub_r),
             "imagenet_a": (rng.choice(sub_a, 800), 2.0, 1.5, sub_a)}
    for name, (y, sig, noise, subset) in specs.items():
        cp.save_cache(raw / f"{name}__{model}.npz", {"dataset": name, "model": model},
                      logits=logits(y, sig, noise), labels=y.astype(np.int16),
                      ids=np.array([f"{name}_{i}" for i in range(len(y))]), subset=subset.astype(np.int16),
                      wnids=wnids)
    return sub_r, sub_a


def test_gate_list_is_complete():
    g = pd.DataFrame(e2.GATES, columns=["paper", "where", "target", "score", "method", "cov", "size"])
    assert len(g) == 22 and g.duplicated(["paper", "target", "score", "method"]).sum() == 0
    # QTC rule: QTC = min(beta_T, beta_S) -> its published coverage equals the larger of the two
    for t in ("v2", "sketch", "r"):
        sub = g[(g.paper == "QTC") & (g.target == t)].set_index("method")["cov"]
        assert sub["qtc"] == max(sub["qtc_t"], sub["qtc_s"])


def test_e2_runs_and_matches_e3():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw, caches = d / "raw_logits", d / "caches"
        raw.mkdir()
        _fake_raw(raw, rng)
        assert bic.build_task_caches(raw, caches, ["resnet50"])
        assert e3.main(["--cache-dir", str(caches), "--out-dir", str(d / "e3"), "--n-trials", "10"]) == 0
        assert e2.main(["--raw-dir", str(raw), "--out-dir", str(d / "e2"), "--n-trials", "10",
                        "--e3-summary", str(d / "e3" / "e3_summary.csv")]) == 0
        gates = pd.read_csv(d / "e2" / "e2_gates.csv")
        summ = pd.read_csv(d / "e2" / "e2_summary.csv")
        assert len(gates) == 22 and set(gates.status) <= {"PASS", "FAIL"}
        assert set(summ.protocol) == {"1000", "200", "1000cal"}
        text = (d / "e2" / "e2_results_summary.txt").read_text()
        assert "(identical)" in text, text[:600]
        # method sanity on the fake data: ECP sets contain split sets; QTC beta on V2 is a probability
        lac = summ[summ.score == "lac"].set_index(["target", "protocol", "method"])
        for t, p in (("v2", "1000"), ("sketch", "1000"), ("r", "1000")):
            assert lac.loc[(t, p, "ecp2"), "set_size_mean"] >= lac.loc[(t, p, "ecp1"), "set_size_mean"] \
                >= lac.loc[(t, p, "split"), "set_size_mean"] - 1e-9
        assert ((summ.beta_mean >= 0) & (summ.beta_mean <= 1)).all()


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
