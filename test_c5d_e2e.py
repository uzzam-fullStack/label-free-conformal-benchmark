"""End-to-end test of run C5d on fake data: fake prediction files of every group; the earlier runs (C1, C2, C4 + the
E7 join, C5c) run on them with 4 trials; then C5d. Checks that C5d's pass reproduces the earlier runs' ECP f(u) in
every setting and alpha (the same data and splits), S6 by brute force, and the analyses' tables.
Run: `python test_c5d_e2e.py` (several minutes)."""
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c1_analyses as C1
import c2_analyses as C2
import c4_analyses as C4
import c5c_analyses as C5C
import c5d_analyses as C5D
import c5d_signals as SG
import c_data as D
import test_c2 as T2
import test_c4 as T4
import test_c5c as T5

NT = "4"


def build_world(root: Path):
    t0 = time.time()
    inp, saved = root / "in", root / "saved"
    reg = T2.build_fake_c2(inp)
    reg.update(T4.build_fake_c(inp))
    common = ["--input-root", str(inp), "--n-trials", NT, "--n-perm", "500", "--workers", "2"]
    assert C1.main(common + ["--out-dir", str(saved / "c1")], registry=reg) == 0
    assert C2.main(common + ["--part", "all", "--out-dir", str(saved / "c2")], registry=reg) == 0
    assert C4.main(common + ["--categories", "noise", "blur", "weather", "digital", "--tag", "c4all",
                             "--out-dir", str(root / "c4all")], registry=reg) == 0
    assert C4.main(["--combine", str(root / "c4all"), "--out-dir", str(saved / "e7"), "--n-perm", "500"]) == 0
    regb = T5.build_fake_b(root / "inb")
    assert C5C.main(["--input-root", str(root / "inb"), "--out-dir", str(saved / "c5c"), "--work-dir",
                     str(root / "c5c_work"), "--n-trials", "3", "--n-perm", "500", "--n-boot", "200", "--workers", "2"],
                    registry=regb) == 0
    (saved / "c3").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": ["E8/x"], "pc_hard_above_accuracy": [0], "pc_hard_infinite_threshold": [0],
                  "sfcp_outside_oracle": [0], "ecp_below_split": [0], "ecp_not_split_at_u_le_1": [0],
                  "lscp_em_not_converged": [0], "trial_alpha_pairs": [12]}).to_csv(saved / "c3" / "c3_e8_checks.csv", index=False)
    pd.DataFrame({"check": ["a", "b"], "passed": [True, True], "detail": ["", ""]}).to_csv(
        saved / "c3" / "c3_e12_checks.csv", index=False)
    sreg = {}
    for name in C5D.SAVED_FILES:
        p = next(saved.rglob(name))
        sreg[name] = C5D.sha256(p)
    print(f"world built in {time.time() - t0:.0f}s")
    return inp, saved, reg, sreg


def test_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        inp, saved, reg, sreg = build_world(root)
        out, work = root / "out", root / "work"
        argv = ["--input-root", str(inp), "--saved-root", str(saved), "--out-dir", str(out), "--work-dir", str(work),
                "--n-trials-cap", NT, "--n-perm", "500", "--n-boot", "300", "--workers", "2"]
        assert C5D.main(["--check-inputs"] + argv, registry=reg, saved_registry=sreg) == 0
        assert C5D.main(argv, registry=reg, saved_registry=sreg) == 0
        fu = pd.read_csv(out / "c5d_fu_check.csv")
        groups = set(fu.group)
        assert groups == {"A", "A+", "A-seeds", "C", "D", "E", "F", "G"}, groups
        assert fu.match.all(), fu[~fu.match].head()
        u = pd.read_csv(out / "c5d_units.csv")
        assert u.groupby("group").size().to_dict() == {"A": 25, "A+": 3, "A-seeds": 24, "B": 88, "C": 300, "D": 8,
                                                         "E": 8, "F": 16, "G": 48}
        e11u = u[u.group.isin(C5D.E11_GROUPS)]
        assert e11u[list(C5D.SIGNALS)].notna().all().all()
        # S6 by brute force: a group C setting and a group A+ setting
        tr = pd.read_csv(out / "c5d_signals_trials.csv.gz")
        paths = {p.name: p for p in inp.rglob("*.npz")}
        paths.update({p.name: p for p in inp.rglob("*.csv")})
        spec = next(s for s in SG.specs() if s["group"] == "C" and s["target"] == "fog_3" and s["model"] == "vit_b_16")
        tops = {}
        for m in D.IMAGE_MODELS:
            sp = {**spec, "model": m, "files": [f"imagenet_c_clean__{m}.npz", f"imagenet_c_fog_3__{m}.npz"]}
            d = D.load_group_c(sp, paths)
            tops[m] = (d["P_h"].argmax(1), d["P_t"].argmax(1))
        cal, fit, ad, ev = C4.image_parts(0, 2, len(tops["vit_b_16"][0]))
        want = np.mean([np.mean(tops["vit_b_16"][1][ad] != tops[m][1][ad]) - np.mean(tops["vit_b_16"][0][fit] != tops[m][0][fit])
                        for m in D.IMAGE_MODELS if m != "vit_b_16"])
        got = tr[(tr.group == "C") & (tr.target == "fog_3") & (tr.model == "vit_b_16") & (tr.trial == 2)].S6.iloc[0]
        assert np.isclose(got, want)
        a = next(s for s in SG.specs() if s["group"] == "A+" and s["dataset"] == "har")
        da = D.load_shift(a, paths)
        others = [D.load_shift(next(s for s in SG.specs() if s["group"] == "A" and s["dataset"] == "har" and s["model"] == m),
                               paths) for m in ("xgb", "lgbm", "mlp")]
        parts = SG.make_parts(a, len(da["y_h"]), len(da["y_t"]), 0)
        cal, fit, ad, ev = parts(1)
        want = np.mean([np.mean(da["P_t"].argmax(1)[ad] != o["P_t"].argmax(1)[ad]) - np.mean(da["P_h"].argmax(1)[fit] != o["P_h"].argmax(1)[fit])
                        for o in others])
        got = tr[(tr.group == "A+") & (tr.dataset == "har") & (tr.trial == 1) & np.isclose(tr.alpha, 0.1)].S6.iloc[0]
        assert np.isclose(got, want)
        for f in ("c5d_e11_auroc.csv", "c5d_e11_hypotheses.csv", "c5d_n1_identities.csv", "c5d_n1_p1.csv", "c5d_n5_folds.csv",
                  "c5d_one_correction.csv", "c5d_e4b_leave_one_group_out.csv", "c5d_e10_h1.csv", "c5d_results_summary.txt",
                  "c5d_e11.png", "c5d_n1.png"):
            assert (out / f).exists(), f
        oc = pd.read_csv(out / "c5d_one_correction.csv")
        assert len(oc) == 7 + 8 + 4 + 1 + 1 + len(pd.read_csv(saved / "c5c" / "c5c_n3_tests.csv").query("run"))
        print((out / "c5d_results_summary.txt").read_text()[:3000])


if __name__ == "__main__":
    t0 = time.time()
    test_end_to_end()
    print(f"C5d end-to-end test passed in {time.time() - t0:.0f}s")
