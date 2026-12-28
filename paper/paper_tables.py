"""Rebuild the numbered result tables of the paper and its supplement from the saved results in ../results.

    python paper_tables.py            print every table as Markdown
    python paper_tables.py --out DIR  also write one CSV per table

No model is run and nothing is fitted again. A "setting" is one model on one change in the data. Sixteen
settings were run in two groups (A and B); they are counted once, with the copy that has 100 trials.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results"
KEY = ["group", "dataset", "target", "model"]
SET = ["dataset", "target", "model"]
NAME = {"split": "No repair", "qtc": "QTC", "ecp1": "ECP-1", "ecp2": "ECP-2", "pc_hard": "PC-hard", "pc_st": "PC-ST",
        "sfcp": "SFCP", "wcp": "WCP", "lscp": "LS-CP", "oracle": "Oracle (uses labels)"}
OTHER = {"amazon": "Amazon", "har": "HAR", "iwildcam": "iWildCam", "mmlu": "MMLU", "shoppers": "Online Shoppers",
         "rxrx1": "RxRx1"}


def read(path):
    return pd.read_csv(RES / path)


def primary(method):
    """The score each method is judged with: its own margin score for PC, LAC for every other method."""
    return "margin" if method.startswith("pc") else "lac"


def load():
    """One row per setting, method, score and promised rate, for the 432 different settings."""
    s = pd.concat([read("c2a/c2a_summary.csv"), read("c2b/c2b_summary.csv"),
                   read("e7/e7_summary.csv").assign(alpha=0.1), read("c5c/c5c_summary.csv").assign(alpha=0.1)],
                  ignore_index=True)
    units = read("c5d/c5d_units.csv")
    units = units[~units.group.isin(["A-seeds", "G"])]
    in_a = set(map(tuple, units[units.group == "A"][SET].values))
    twice = (units.group == "B") & np.array([tuple(r) in in_a for r in units[SET].values])
    units = units[~twice]
    s = s[KEY + ["score", "method", "alpha", "cov_mean", "size_mean"]].merge(units[KEY + ["damaged"]], on=KEY)
    oracle = s[s.method == "oracle"][KEY + ["score", "alpha", "size_mean"]].rename(columns={"size_mean": "oracle_size"})
    s = s.merge(oracle, on=KEY + ["score", "alpha"], how="left")
    s["ratio"] = s.size_mean / s.oracle_size
    s["restored"] = s.cov_mean >= 1 - s.alpha - 0.02
    s["high"] = s.cov_mean > 1 - s.alpha + 0.02
    s["good"] = s.restored & (s.ratio <= 1.5)
    s["image"] = s.dataset.str.startswith("imagenet")
    s["data"] = s.dataset.str.replace(r"^mmlu.*", "mmlu", regex=True)
    s["change"] = np.select([s.dataset == "imagenet-c", s.dataset == "imagenet-r", s.dataset == "imagenet-a",
                             (s.dataset == "imagenet") & (s.target == "v2"),
                             (s.dataset == "imagenet") & (s.target == "sketch")],
                            ["ImageNet-C", "ImageNet-R", "ImageNet-A", "ImageNet-V2", "ImageNet-Sketch"], "other")
    return s, units


def pick(s, method, alpha=0.1, score=None):
    return s[(s.method == method) & (s.score == (score or primary(method))) & np.isclose(s.alpha, alpha)]


pct = lambda v: f"{100 * v:.0f}%"


def table_3(s):
    rows = []
    for m in NAME:
        x = pick(s, m)
        x = x[x.damaged]
        r = [NAME[m]]
        for img in (True, False):
            y = x[x.image == img]
            r += [pct(y.cov_mean.mean()), int(y.restored.sum()), int(y.high.sum()), int(y.good.sum())]
        rows.append(r)
    c = ["average coverage", "restored", "too high", "good repair"]
    return pd.DataFrame(rows, columns=["Method"] + ["ImageNet: " + v for v in c] + ["Other data: " + v for v in c])


def good_by(s, column, values, methods):
    rows = []
    for v, label in values.items():
        x = pick(s, "split")
        x = x[(x[column] == v) if v else x.image]
        d = x[x.damaged]
        r = [label, f"{len(d)} of {len(x)}", pct(d.cov_mean.mean())]
        for m in methods:
            y = pick(s, m)
            y = y[((y[column] == v) if v else y.image) & y.damaged]
            r.append(int(y.good.sum()))
        rows.append(r)
    return pd.DataFrame(rows, columns=["Data", "Damaged settings", "Coverage without repair"] + [NAME[m] for m in methods])


def table_4(s):
    return good_by(s, "data", OTHER, ["split", "qtc", "ecp1", "ecp2", "pc_st", "wcp", "lscp"])


def table_s16(s):
    order = {k: k for k in ("ImageNet-V2", "ImageNet-Sketch", "ImageNet-R", "ImageNet-A", "ImageNet-C")}
    return good_by(s, "change", {**order, "": "All"}, ["split", "qtc", "ecp1", "ecp2", "pc_st", "wcp"])


def table_s17(s):
    rows = []
    for m in [k for k in NAME if k != "oracle"]:
        x = pick(s, m)
        x = x[x.damaged]
        rows.append([NAME[m]] + [f"{x[x.image == i].ratio.median():.2f}" for i in (True, False)])
    return pd.DataFrame(rows, columns=["Method", "ImageNet", "Other data"])


def table_s5(s):
    rows = []
    for m in ("split", "qtc", "ecp1", "ecp2", "pc_st", "wcp", "lscp"):
        x = pick(s, m)
        x = x[x.damaged]
        r = [NAME[m]]
        for lim in (1.1, 1.25, 1.5, 2, 3):
            g = x.restored & (x.ratio <= lim)
            r.append(f"{int(g.sum())} ({int((g & x.image).sum())}, {int((g & ~x.image).sum())})")
        rows.append(r)
    return pd.DataFrame(rows, columns=["Method", "1.1 times", "1.25 times", "1.5 times", "2 times", "3 times"])


def table_s6(s):
    x = s[s.group.isin(["A", "A+", "D", "E", "F"]) & s.damaged]
    rows = []
    for m in NAME:
        r = [NAME[m]]
        for a in (0.05, 0.1, 0.2):
            y = pick(x, m, a)
            r.append(f"{int(y.restored.sum())}, {int(y.high.sum())}, {int(y.good.sum())}")
        rows.append(r)
    return pd.DataFrame(rows, columns=["Method", "95%", "90%", "80%"])


def table_s7(s):
    x = s[s.group.isin(["A", "A+", "D", "E", "F"]) & s.damaged]
    rows = []
    for sc in ("lac", "aps", "raps"):
        for m in ("split", "qtc", "wcp", "sfcp", "lscp"):
            y = pick(x, m, score=sc)
            rows.append([sc.upper(), NAME[m], pct(y.cov_mean.mean()), int(y.restored.sum()), int(y.high.sum()), int(y.good.sum())])
    return pd.DataFrame(rows, columns=["Score", "Method", "Average coverage", "Restored", "Too high", "Good repair"])


def errors():
    """Average distance between coverage and 90% over the trials, per setting, method and score."""
    keep = KEY + ["trial", "alpha", "method", "score", "coverage"]
    files = ["c2a/c2a_trials_A.csv.gz"] + [f"c2b/c2b_trials_{g}.csv.gz" for g in ("Aplus", "D", "E", "F")] + \
            ["c4a/c4a_trials_noise.csv.gz", "c4b/c4b_trials_blur.csv.gz", "c5a/c5a_trials_weather.csv.gz",
             "c5b/c5b_trials_digital.csv.gz"]
    t = [pd.read_csv(RES / f, usecols=keep) for f in files]
    b = pd.read_csv(RES / "c5c/c5c_trials.csv.gz").rename(columns={"cov": "coverage"})
    b["alpha"], b["group"] = 0.1, "B"
    t = pd.concat(t + [b[keep]])
    t = t[np.isclose(t.alpha, 0.1)]
    t["error"] = (t.coverage - 0.9).abs()
    return t.groupby(KEY + ["method", "score"]).error.mean()


def label_error(n, m):
    """Expected error of split conformal prediction with n labelled new examples, scored on m others (exact law)."""
    k = int(np.ceil((n + 1) * 0.9))
    if m > 20000:
        return np.abs(stats.beta(k, n + 1 - k).ppf((np.arange(20000) + 0.5) / 20000) - 0.9).mean()
    v = np.arange(m + 1)
    return (stats.betabinom(m, k, n + 1 - k).pmf(v) * np.abs(v / m - 0.9)).sum()


def label_errors(units, index, sizes):
    n_eval = pd.concat([read(f)[KEY + ["n_eval"]] for f in ("c2a/c2a_settings.csv", "c2b/c2b_settings.csv",
                                                           "e7/e7_settings.csv", "c5c/c5c_settings.csv")]).set_index(KEY).n_eval
    return {n: pd.Series([label_error(n, int(n_eval[i])) for i in index], index=index) for n in sizes}


def table_5(err, units):
    ix = pd.MultiIndex.from_frame(units[units.damaged][KEY])
    img = ix.get_level_values("dataset").str.startswith("imagenet")
    lab = label_errors(units, ix, (50, 100, 200))
    rows = []
    for m in ("qtc", "ecp1", "ecp2", "pc_st", "wcp"):
        e = err.xs((m, primary(m)), level=("method", "score")).reindex(ix)
        w = lab[100] < e
        rows.append([NAME[m], f"{100 * e.median():.1f}"] + [int((lab[n] < e).sum()) for n in (50, 100, 200)] +
                    [int(w[img].sum()), int(w[~img].sum())])
    return pd.DataFrame(rows, columns=["Method", "Its error", "50 labels closer", "100 labels closer", "200 labels closer",
                                       "100 labels closer, ImageNet", "100 labels closer, other data"])


def table_s8(s, err, units):
    ix = pd.MultiIndex.from_frame(units[~units.damaged][KEY])
    lab = label_errors(units, ix, (100,))[100]
    c1 = read("c1/c1_summary.csv")
    c1 = c1[(c1.exp == "E5") & np.isclose(c1.alpha, 0.1)]
    rows = []
    for m in ("split", "qtc", "ecp1", "ecp2", "pc_st", "wcp", "lscp", "pc_hard", "sfcp"):
        x, ref = pick(s, m).set_index(KEY).reindex(ix), pick(s, "split", score=primary(m)).set_index(KEY).reindex(ix)
        failed, large = x.cov_mean < 0.88, x.size_mean / ref.size_mean > 1.25
        e = err.xs((m, primary(m)), level=("method", "score")).reindex(ix)
        k = ["dataset", "model", "variant"]
        q = c1[(c1.method == m) & (c1.score == primary(m))].set_index(k)
        r = c1[(c1.method == "split") & (c1.score == primary(m))].set_index(k).reindex(q.index)
        rows.append([NAME[m], int(failed.sum()), int((large & ~failed).sum()), int((~failed & ~large).sum()),
                     f"{100 * e.median():.1f}", int((lab < e).sum()),
                     int(((q.cov_mean >= 0.88) & (q.size_mean / r.size_mean <= 1.25)).sum())])
    return pd.DataFrame(rows, columns=["Method", "Coverage failed", "Sets too large", "No harm", "Median error",
                                       "100 labels closer", "No change in data: no harm"])


SIGNALS = {"S1": "Drop in average confidence", "S2": "Rise in average entropy",
           "S3": "How easily old and new examples can be told apart", "S4": "Growth of LAC sets",
           "S5": "Growth of APS sets", "S6": "Rise in disagreement between models"}


def auroc(fail, value):
    r = stats.rankdata(value)
    n1, n0 = int(fail.sum()), int((~fail).sum())
    return (r[fail.values].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def table_s9(units):
    reg = read("c5d/c5d_e11_auroc.csv").set_index(["failure", "signal"])
    img, fail = units.dataset.str.startswith("imagenet"), units.cov_lac < 0.88
    rows = []
    for k, label in SIGNALS.items():
        f = lambda c: f"{reg.loc[(c, k)].auroc:.2f} ({reg.loc[(c, k)].lo:.2f} to {reg.loc[(c, k)].hi:.2f})"
        rows.append([label, f("LAC"), f("APS")] + [f"{auroc(fail[w], units[k][w]):.3f}" for w in (img, ~img)])
    return pd.DataFrame(rows, columns=["Signal", "LAC, all settings", "APS, all settings", "LAC, ImageNet only", "LAC, other data only"])


def table_s10(units):
    img, fail = units.dataset.str.startswith("imagenet"), units.cov_lac < 0.88
    kind = pd.Series(np.select([img, units.dataset.isin(["iwildcam", "rxrx1"]), units.dataset.isin(["amazon", "civilcomments"]),
                                units.dataset.str.startswith("mmlu")],
                               ["ImageNet", "Wildlife photos and cell images", "Reviews and comments", "Exam questions"],
                               "Tabular data"), index=units.index)

    def level(v, f):                                                                 # best balanced accuracy
        u = np.unique(v)
        mid = (u[1:] + u[:-1]) / 2
        return mid[int(np.argmax([((v > t)[f].mean() + (v <= t)[~f].mean()) / 2 for t in mid]))]

    rows = []
    for k in ("ImageNet", "Wildlife photos and cell images", "Tabular data", "Reviews and comments", "Exam questions"):
        t = kind == k
        a = units.S1[t] > level(units.S1[~t].values, fail[~t].values)
        rows.append([k, f"{int((a & fail[t]).sum())} of {int(fail[t].sum())}", f"{int((a & ~fail[t]).sum())} of {int((~fail[t]).sum())}"])
    return pd.DataFrame(rows, columns=["Kind of data left out", "Failures caught", "False alarms"])


def table_s11():
    x = read("c5c/c5c_summary.csv")
    x = x[x.damaged & x.pool & (x.score == "lac")]
    rows = []
    for k, label in (("V2", "ImageNet-V2"), ("Sketch", "ImageNet-Sketch"), ("R", "ImageNet-R"), ("A", "ImageNet-A"), (None, "All four")):
        y = x if k is None else x[x["shift"] == k]
        rows.append([label] + [pct(y[y.method == m].cov_mean.mean()) for m in ("split", "aline", "qtc", "oracle")])
    return pd.DataFrame(rows, columns=["Change in the data", "No repair", "Our method", "QTC", "Oracle"])


def labels_in_first_round():
    """Good repairs in the 22 damaged settings of the first round, where labelled examples were really drawn."""
    e = read("c3/c3_e8_summary.csv")
    e = e[(e.group == "E8") & np.isclose(e.alpha, 0.1) & (e.score == "lac") & (e.method == "oracle")]
    full = e[e.level.astype(str) == "all"].set_index(SET).size_mean
    rows = []
    for n in (50, 100, 200):
        x = e[e.m == n].set_index(SET)
        r = x.size_mean / full
        rows.append([n, f"{int(((x.cov_mean >= 0.88) & (r <= 1.5)).sum())} of {len(x)}", f"{r.median():.2f}", f"{r.max():.2f}"])
    return pd.DataFrame(rows, columns=["Labels", "Good repairs", "Median size ratio", "Largest size ratio"])


def build():
    s, units = load()
    n = pick(s, "split")
    counts = pd.DataFrame([["Settings", len(n), int(n.image.sum()), int((~n.image).sum())],
                           ["Damaged", int(n.damaged.sum()), int((n.damaged & n.image).sum()), int((n.damaged & ~n.image).sum())]] +
                          [[f"Coverage failed without repair, {c.upper()}"] + [int((x.cov_mean < 0.88)[w].sum()) for w in (x.image | True, x.image, ~x.image)]
                           for c in ("lac", "aps") for x in [pick(s, "split", score=c)]],
                          columns=["Count", "All", "ImageNet", "Other data"])
    err = errors()
    return {"Counts": counts, "Table 3": table_3(s), "Table 4": table_4(s), "Table 5": table_5(err, units),
            "Section 5.3, labels drawn in the first round": labels_in_first_round(),
            "Table S5": table_s5(s), "Table S6": table_s6(s), "Table S7": table_s7(s), "Table S8": table_s8(s, err, units),
            "Table S9": table_s9(units), "Table S10": table_s10(units), "Table S11": table_s11(),
            "Table S16": table_s16(s), "Table S17": table_s17(s)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="folder for one CSV per table")
    args = ap.parse_args()
    for name, t in build().items():
        print(f"\n{name}\n")
        print("| " + " | ".join(t.columns) + " |\n|" + " --- |" * len(t.columns))
        for r in t.itertuples(index=False):
            print("| " + " | ".join(map(str, r)) + " |")
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            t.to_csv(Path(args.out) / (name.lower().replace(" ", "_").replace(",", "").replace(".", "_") + ".csv"), index=False)
