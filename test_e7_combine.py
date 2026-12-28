"""Tests of e7_combine.py (E7's join of the four ImageNet-C parts, run in C5b) on fake parts in the real format.
Run: `python test_e7_combine.py`."""
import tempfile
import time
from pathlib import Path

import pandas as pd

import c4_analyses as C4
import e7_combine as E
import test_c4 as T4


def test_registered_hashes_cover_three_parts():
    assert set(E.REGISTERED) == {"c4a", "c4b", "c5a"}
    assert all(set(v) == set(E.FILES) and all(len(h) == 64 for h in v.values()) for v in E.REGISTERED.values())


def test_join_equals_direct_combine_and_rejects_other_files():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        root = td / "input"
        reg = T4.build_fake_c(root)
        common = ["--input-root", str(root), "--n-trials", "2", "--n-perm", "500", "--workers", "2"]
        parts = {"c4a": ["noise"], "c4b": ["blur"], "c5a": ["weather"], "c5b": ["digital"]}
        for tag, cats in parts.items():
            assert C4.main(["--categories", *cats, "--tag", tag, "--out-dir", str(td / "runs" / tag / "results" / tag)]
                           + common, registry=reg) == 0
        # the earlier parts as Kaggle shows notebook outputs: <input>/<notebook>/results/<tag>/
        fake_reg = {t: {f: E.sha256(td / "runs" / t / "results" / t / f"{t}_{f}") for f in E.FILES}
                    for t in ("c4a", "c4b", "c5a")}
        # a stale copy of c4a elsewhere under the root must be skipped, not used
        stale = td / "runs" / "aaa_old" / "results" / "c4a"
        stale.mkdir(parents=True)
        for f in E.FILES:
            src = td / "runs" / "c4a" / "results" / "c4a" / f"c4a_{f}"
            (stale / f"c4a_{f}").write_bytes(src.read_bytes() + (b" " if f == "summary.csv" else b""))
        assert E.locate_part("c4a", [td / "runs"], fake_reg) == td / "runs" / "c4a" / "results" / "c4a"
        work = td / "work"
        local = td / "runs" / "c5b" / "results" / "c5b"
        assert E.main(["--input-root", str(td / "runs"), "--check-inputs"], registered=fake_reg) == 0
        assert E.main(["--input-root", str(td / "runs"), "--local", str(local), "--results", str(work / "results"),
                       "--out-dir", str(work / "e7"), "--n-perm", "500"], registered=fake_reg) == 0
        direct = td / "direct"
        assert C4.main(["--combine", *[str(td / "runs" / t / "results" / t) for t in parts], "--out-dir", str(direct),
                        "--n-perm", "500"]) == 0
        for f in ("e7_e7.csv", "e7_settings.csv", "e7_summary.csv", "e7_e7_sensitivity.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(work / "e7" / f), pd.read_csv(direct / f))
        assert len(pd.read_csv(work / "e7" / "e7_settings.csv")) == 300
        # a part whose files do not match is refused
        bad = {t: dict(v) for t, v in fake_reg.items()}
        bad["c5a"]["settings.csv"] = "0" * 64
        try:
            E.locate_part("c5a", [td / "runs"], bad)
            raise AssertionError("a non-matching part was accepted")
        except FileNotFoundError as e:
            assert "not matching" in str(e)


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} E7 join tests passed in {time.time() - t0:.1f}s")
