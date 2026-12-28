"""Tests of run C4c (c4c_analyses.py: Conf-OT's reproduction gate) on fake ImageNet-C files in the real format, with
known answers. Run: `python test_c4c.py`."""
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c4c_analyses as C
import c_data as D
import conf_ot as O
import cpshift as cp
import test_c4 as T4


def small_protocol():
    """The fake files hold 800 images: shrink the protocol and Conf-OT's steps (restored by the caller)."""
    saved = (C.N_IMAGES, C.N_CAL, C.N_ADAPT, C.N_TEST, dict(O.STEPS_IMAGENET_C))
    C.N_IMAGES, C.N_CAL, C.N_ADAPT, C.N_TEST = T4.N_FAKE, 120, 100, 500
    O.STEPS_IMAGENET_C.update({1: 15, 2: 20, 3: 25, 4: 30, 5: 35})
    return saved


def restore(saved):
    C.N_IMAGES, C.N_CAL, C.N_ADAPT, C.N_TEST = saved[:4]
    O.STEPS_IMAGENET_C.clear()
    O.STEPS_IMAGENET_C.update(saved[4])


def test_image_parts():
    cal, adapt, test = C.image_parts(0, 3)
    assert (cal.size, adapt.size, test.size) == (300, 300, 30_000)
    allidx = np.concatenate([cal, adapt, test])
    assert np.unique(allidx).size == allidx.size and allidx.max() < 50_000
    again = C.image_parts(0, 3)
    assert all(np.array_equal(a, b) for a, b in zip((cal, adapt, test), again))
    assert not np.array_equal(cal, C.image_parts(0, 4)[0])


def test_paper_table():
    p = C.paper_table()
    assert len(p) == 4 * 3 * 15 and p.paper_mean.between(0, 1).all() and p.paper_sd.between(0, 0.2).all()
    get = lambda m, d, s: p[(p.method == m) & (p.distortion == d) & (p.severity == s)].iloc[0]
    assert np.isclose(get("confot_fU", "gaussian_noise", 5).paper_mean, 0.662)
    assert np.isclose(get("confot_fU", "gaussian_noise", 5).paper_sd, 0.108)
    assert np.isclose(get("uncorrected", "jpeg_compression", 3).paper_mean, 0.783)
    assert np.isclose(get("oracle", "fog", 1).paper_mean, 0.894)
    assert np.isclose(get("confot_minmax", "glass_blur", 3).paper_mean, 0.735)
    # the paper's own averages over the 15 distortions (Table 6, "Avg. Cov.")
    avg = p.groupby(["method", "severity"]).paper_mean.mean()
    for (m, s), v in {("uncorrected", 1): 0.787, ("confot_fU", 1): 0.930, ("confot_fU", 3): 0.903,
                      ("confot_fU", 5): 0.795, ("oracle", 5): 0.897, ("confot_minmax", 5): 0.713}.items():
        assert abs(avg[(m, s)] - v) < 0.0006, (m, s, avg[(m, s)])


def test_gate_specs():
    s = C.gate_specs()
    assert len(s) == 45 and {x["model"] for x in s} == {"resnet50"} and {x["severity"] for x in s} == {1, 3, 5}
    assert all(x["files"][0] == "imagenet_c_clean__resnet50.npz" for x in s)


def test_compare_and_gains_known_answers():
    p = C.paper_table()
    rows = []
    for r in p.itertuples():
        shift = {"confot_fU": 0.019, "uncorrected": -0.03, "oracle": 0.0, "confot_minmax": 0.05}[r.method]
        if r.method == "confot_fU" and r.distortion == "fog" and r.severity == 3:
            shift = 0.021
        rows.append({"distortion": r.distortion, "severity": r.severity, "method": r.method,
                     "cov_mean": r.paper_mean + shift, "cov_sd": 0.01, "n_trials": 100})
    summ = pd.DataFrame(rows)
    g = C.compare(summ, p, "confot_fU")
    assert len(g) == 45 and g.within.sum() == 44 and not g[(g.distortion == "fog") & (g.severity == 3)].within.iloc[0]
    assert list(g.distortion[:15]) == list(C.DISTORTIONS) and list(g.severity.unique()) == [1, 3, 5]
    gn = C.gains(summ, p)
    assert np.allclose(gn["diff"].drop(index=gn.index[(gn.distortion == "fog") & (gn.severity == 3)]), 0.049)
    assert gn.within.sum() == 0


def test_eval_known_answers():
    S = np.array([[0.1, 0.5, 0.9], [0.2, 0.3, 0.95]])
    st = np.array([0.5, 0.95])
    assert C._eval(S, st, 0.5) == (0.5, 2.0)
    assert C._eval(S, st, np.inf) == (1.0, 3.0)


def test_end_to_end():
    saved = small_protocol()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "input"
            reg = T4.build_fake_c(root)
            out = Path(td) / "c4c"
            common = ["--input-root", str(root), "--n-trials", "3", "--n-sens", "2", "--workers", "2"]
            assert C.main(common[:2] + ["--check-inputs"], registry=reg) == 0
            assert C.main(common + ["--out-dir", str(out)], registry=reg) == 0
            for f in ("trials.csv.gz", "summary.csv", "settings.csv", "gate.csv", "exploratory_vs_paper.csv",
                      "gain_vs_paper.csv", "readings.csv", "paper_table6.csv", "failures.txt", "gate.png",
                      "results_summary.txt", "config.json"):
                assert (out / f"c4c_{f}").exists(), f
            tr = pd.read_csv(out / "c4c_trials.csv.gz", float_precision="round_trip")
            n_methods = 2 + len(C.MAIN)
            assert len(tr) == 45 * (3 * n_methods + 2 * len(C.SENSITIVITY))
            # split CP calibrates on the clean copies only: the same threshold in every setting of a trial
            u = tr[tr.method == "uncorrected"]
            assert (u.groupby("trial").threshold.nunique() == 1).all()
            # recompute one setting's uncorrected and oracle coverage from the files
            d = D.load_group_c([s for s in C.gate_specs() if s["target"] == "fog_3"][0],
                               {p.name: p for p in root.rglob("*.npz")})
            y = d["y_h"]
            s_clean, s_dist = 1 - d["P_h"][np.arange(y.size), y], 1 - d["P_t"][np.arange(y.size), y]
            for r in range(3):
                cal, adapt, test = C.image_parts(0, r, y.size)
                for m, scal in (("uncorrected", s_clean[cal]), ("oracle", s_dist[adapt])):
                    q = cp.conformal_quantile(scal, 0.1)
                    row = tr[(tr.target == "fog_3") & (tr.trial == r) & (tr.method == m)].iloc[0]
                    assert row.threshold == q and row.coverage == np.mean(s_dist[test] <= q)
                    assert np.isclose(row["size"], np.mean(np.sum(1 - d["P_t"][test] <= q, axis=1)))
            g = pd.read_csv(out / "c4c_gate.csv")
            assert len(g) == 45 and g.cov_mean.notna().all()
            rd = pd.read_csv(out / "c4c_readings.csv")
            assert set(rd.variant) == set(C.SENSITIVITY) and len(rd) == 45 * len(C.SENSITIVITY)
            txt = (out / "c4c_results_summary.txt").read_text()
            assert "CONF-OT REPRODUCTION GATE" in txt and ("PASS" in txt or "FAIL" in txt)
            # Conf-OT rows of the same kind and trial share their draws: the main variant is reproducible
            again = Path(td) / "again"
            assert C.main(common + ["--out-dir", str(again), "--workers", "1"], registry=reg) == 0
            tr2 = pd.read_csv(again / "c4c_trials.csv.gz", float_precision="round_trip")
            pd.testing.assert_frame_equal(tr, tr2)
    finally:
        restore(saved)


if __name__ == "__main__":
    t0 = time.time()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t1 = time.time()
        t()
        print(f"ok   {t.__name__} ({time.time() - t1:.1f}s)", flush=True)
    print(f"all {len(tests)} C4c tests passed in {time.time() - t0:.1f}s")
