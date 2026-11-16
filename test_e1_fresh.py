"""Tests for the E1 fresh-split check on synthetic caches. Run: `python test_e1_fresh.py`."""
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cpshift as cp
import e1_fresh_splits as ef
import e1_sanity

MUS = np.array([[0.0, 0.0], [0.9, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])


def _write(d: Path, dataset: str, model: str, rng, n=1500, temp=1.0):
    y = rng.integers(0, len(MUS), size=n)
    X = MUS[y] + rng.normal(size=(n, 2))
    logp = -0.5 * ((X[:, None, :] - MUS[None]) ** 2).sum(-1) / temp
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    cp.save_cache(d / f"{dataset}__{model}.npz", {"dataset": dataset, "model": model},
                  probs_holdout=p, y_holdout=y, probs_target=p[:10], y_target=y[:10])


def _caches(d: Path):
    rng = np.random.default_rng(0)
    for ds in ("alpha-set", "beta-set"):
        for mo, temp in (("m1", 1.0), ("m2", 2.0)):
            _write(d, ds, mo, rng, temp=temp)


def test_check_runs_and_matches_e1():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _caches(d / "caches")
        # the original E1 at seed 0, as in the earlier run
        assert e1_sanity.main(["--cache-dir", str(d / "caches"), "--out-dir", str(d / "e1"), "--n-trials", "30",
                               "--null-sims", "500"]) == 0
        assert ef.main(["--cache-dir", str(d / "caches"), "--out-dir", str(d / "fresh"), "--seeds", "0", "1", "2",
                        "--n-trials", "30", "--null-sims", "500",
                        "--seed0-summary", str(d / "e1" / "e1_summary.csv")]) == 0
        out = d / "fresh"
        text = (out / "e1_fresh_results_summary.txt").read_text()
        assert "(identical)" in text, text[:400]
        groups = pd.read_csv(out / "e1_fresh_groups.csv")
        assert len(groups) == 4 and set(groups.family) == {"LAC", "APS+RAPS"}
        # group z = mean of the per-setting z of that seed
        s1 = pd.read_csv(out / "seed_1" / "e1_summary.csv")
        g = s1[(s1.dataset == "beta-set") & s1.score.isin(["aps", "raps"])].z_mean.mean()
        row = groups[(groups.dataset == "beta-set") & (groups.family == "APS+RAPS")].iloc[0]
        assert math.isclose(row.seed_1, g, abs_tol=1e-12)
        assert math.isclose(row.fresh_mean, np.mean([row.seed_1, row.seed_2]), abs_tol=1e-12)
        # pooled test uses all fresh splits of a setting
        pool = pd.read_csv(out / "e1_fresh_pooled.csv")
        t = pd.concat([pd.read_csv(out / f"seed_{s}" / "e1_trials.csv") for s in (1, 2)])
        r = pool.iloc[3]
        sel = t[(t.dataset == r.dataset) & (t.model == r.model) & (t.score == r.score) & np.isclose(t.alpha, r.alpha)]
        assert r.n_splits == 60 and math.isclose(r.mean_cov, sel.coverage.mean(), abs_tol=1e-12)
        assert math.isclose(r.z, (r.mean_cov - r.theory_mean) / (r.theory_sd / math.sqrt(60)), rel_tol=1e-9)
        # fresh seeds really use new splits
        t0 = pd.read_csv(out / "seed_0" / "e1_trials.csv")
        assert not np.allclose(t0.coverage.to_numpy(), pd.read_csv(out / "seed_1" / "e1_trials.csv").coverage.to_numpy())
        assert (out / "e1_fresh_groups.png").exists()


def test_seed0_check_detects_a_difference():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _caches(d / "caches")
        summ, _ = ef.run_seed(d / "caches", d / "s0", 0, "*__*.npz", 20, 300)
        changed = summ.copy()
        changed.loc[0, "mean_cov"] += 0.01
        changed.to_csv(d / "orig.csv", index=False)
        assert "(DIFFERENT)" in ef.seed0_check(summ, d / "orig.csv")
        summ.to_csv(d / "same.csv", index=False)
        assert "(identical)" in ef.seed0_check(summ, d / "same.csv")


def test_decision_rule():
    rows = []
    for s, a, b in ((0, -1.95, 0.4), (1, -1.9, 0.2), (2, -2.2, -0.3), (3, -1.7, 0.1)):
        rows += [{"seed": s, "dataset": "x", "family": "APS+RAPS", "group_z": a, "n_settings": 6},
                 {"seed": s, "dataset": "x", "family": "LAC", "group_z": b, "n_settings": 3}]
    dec = ef.decide(pd.DataFrame(rows), [1, 2, 3]).set_index("family")
    assert dec.loc["APS+RAPS", "verdict"] == "systematic"            # the dip recurs with fresh splits
    assert dec.loc["LAC", "verdict"] == "no systematic shift"
    assert math.isclose(dec.loc["APS+RAPS", "fresh_mean"], np.mean([-1.9, -2.2, -1.7]))


def test_null_group_z_is_centred_and_rule_rarely_fires():
    """End to end under no shift: over many seeds the group z centres on 0, and its seed-to-seed
    spread is small enough that the +/-1.0 rule on a 5-seed mean almost never fires."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _caches(d / "caches")
        seeds = list(range(1, 31))
        summaries = {s: ef.run_seed(d / "caches", d / f"s{s}", s, "*__*.npz", 20, 200)[0] for s in seeds}
        g = ef.group_z(summaries)
        for (ds, fam), x in g.groupby(["dataset", "family"]):
            z = x.group_z.to_numpy()
            sd = z.std(ddof=1)
            assert abs(z.mean()) < 3 * sd / math.sqrt(len(z)) + 0.05, (ds, fam, z.mean(), sd)
            assert sd < 1.0, (ds, fam, sd)              # 5-seed mean: SD < 0.45, so |mean| > 1 is rare


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]:
        t = time.time()
        fn()
        print(f"PASS {name} ({time.time() - t:.1f}s)")
