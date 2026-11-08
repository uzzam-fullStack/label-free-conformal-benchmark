"""Tests for E3 on synthetic data with known shifts. Run: `python test_e3.py`."""
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cpshift as cp
import e1_sanity
import e3_shift_damage as e3

MUS = np.array([[0.0, 0.0], [0.9, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])   # classes 0 and 1 overlap
PRIOR_S = np.full(5, 0.2)


def _sample(rng, n, prior, noise=1.0):
    y = rng.choice(len(prior), size=n, p=prior)
    return MUS[y] + noise * rng.normal(size=(n, 2)), y


def _bayes(X, prior=PRIOR_S):
    """Posterior of the source model (source prior, unit-variance classes)."""
    logp = -0.5 * ((X[:, None, :] - MUS[None]) ** 2).sum(-1) + np.log(prior)[None]
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _write(d: Path, name: str, rng, n_hold=3000, n_tgt=3000, tgt_prior=PRIOR_S, tgt_noise=1.0):
    Xh, yh = _sample(rng, n_hold, PRIOR_S)
    Xt, yt = _sample(rng, n_tgt, tgt_prior, tgt_noise)
    cp.save_cache(d / f"{name}__bayes.npz", {"dataset": name, "model": "bayes", "class_names": list("ABCDE")},
                  probs_holdout=_bayes(Xh), y_holdout=yh, probs_target=_bayes(Xt), y_target=yt)


def test_holm_and_exact_test():
    adj = cp.holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])
    # exact test is valid: under exchangeability P(p_under <= 0.05) <= 0.05
    rng = np.random.default_rng(0)
    n, m, alpha, reps = 300, 200, 0.1, 4000
    pv = []
    for _ in range(reps):
        s = rng.normal(size=n + m)
        q = cp.conformal_quantile(s[:n], alpha)
        pv.append(cp.exact_shift_test(n, m, int(np.sum(s[n:] <= q)), alpha)["p_under"])
    rate = np.mean(np.array(pv) <= 0.05)
    assert rate <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps), rate
    assert rate >= 0.03, rate                    # and not far below (discreteness only)


def test_e3_known_shifts():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _write(d, "noshift", rng)
        _write(d, "covshift", rng, tgt_noise=1.6)
        _write(d, "labelshift", rng, tgt_prior=np.array([0.4, 0.4, 0.1, 0.05, 0.05]))
        assert e1_sanity.main(["--cache-dir", str(d), "--out-dir", str(d / "e1"), "--null-sims", "2000"]) == 0
        assert e3.main(["--cache-dir", str(d), "--out-dir", str(d / "e3"),
                        "--e1-summary", str(d / "e1" / "e1_summary.csv")]) == 0
        df = pd.read_csv(d / "e3" / "e3_summary.csv")
        eff = df.groupby("dataset")["effect"].agg(set)
        assert eff["noshift"] == {"no significant change"}, eff["noshift"]
        assert eff["covshift"] == {"under-coverage"}, eff["covshift"]
        # label shift towards the hard classes: LAC (uneven class coverage) loses coverage,
        # and the loss is the class-mix part; APS has near-even class coverage and is barely hit
        ls = df[(df.dataset == "labelshift") & (df.score == "lac") & (df.alpha >= 0.1)]
        assert (ls["effect"] == "under-coverage").all(), ls["effect"]
        assert (ls["classmix_part"] > 0.02).all() and (ls["within_class_part"].abs() < 0.3 * ls["classmix_part"]).all()
        aps = df[(df.dataset == "labelshift") & (df.score == "aps")]
        assert (aps["classmix_part"].abs() < ls["classmix_part"].min()).all()
        cs = df[df.dataset == "covshift"]
        assert (cs["within_class_part"] > 3 * cs["classmix_part"].abs()).all()
        # parts add up to the gap
        assert np.allclose(df["classmix_part"] + df["within_class_part"], df["gap_mean"], atol=1e-12)
        # analysis B source coverage reproduces E1 exactly
        txt = (d / "e3" / "e3_results_summary.txt").read_text()
        assert "(identical)" in txt, txt
        for f in ("e3_trials.csv", "e3_class_coverage.csv", "e3_coverage.png", "e3_gap_decomposition.png",
                  "e3_report.md", "e3_config.json"):
            assert (d / "e3" / f).exists(), f


def test_multiple_targets_in_one_cache():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        Xh, yh = _sample(rng, 2000, PRIOR_S)
        Xa, ya = _sample(rng, 1000, PRIOR_S)
        Xb, yb = _sample(rng, 1000, PRIOR_S, noise=1.8)
        cp.save_cache(d / "img__m.npz", {"dataset": "img", "model": "m"}, probs_holdout=_bayes(Xh), y_holdout=yh,
                      probs_target_v2=_bayes(Xa), y_target_v2=ya, probs_target_c5=_bayes(Xb), y_target_c5=yb)
        c = cp.load_cache(d / "img__m.npz")
        assert cp.target_names(c) == ["c5", "v2"]
        assert e3.main(["--cache-dir", str(d), "--out-dir", str(d / "e3"), "--alphas", "0.1", "--n-trials", "20"]) == 0
        df = pd.read_csv(d / "e3" / "e3_summary.csv")
        assert set(df["target"]) == {"c5", "v2"} and len(df) == 6
        assert (df[df.target == "c5"]["effect"] == "under-coverage").all()


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
