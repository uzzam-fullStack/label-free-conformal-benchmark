"""Draw the three figures of the paper as PDF files. Figures 2 and 3 are drawn from the saved results in ../results.

    python paper_figures.py --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

RES = Path(__file__).resolve().parent.parent / "results"
WIDTH = 11.4 / 2.54
INK, QUIET, BLUE, GREY, GRID = "#1a1a1a", "#4a4a4a", "#1f5fbf", "#6e6e6e", "#dddddd"


def coverage_by_strength():
    """Average coverage on ImageNet-C by method and strength (percent); 60 settings per point."""
    s = pd.read_csv(RES / "e7/e7_summary.csv")
    s = s[s.score == "lac"].groupby(["method", "severity"]).cov_mean.agg(["mean", "size"])
    assert (s["size"] == 60).all()
    return s["mean"].unstack() * 100


def coverage_by_temperature():
    """Average coverage by method and temperature (percent); 32 settings per point."""
    c = pd.read_csv(RES / "c1/c1_summary.csv")
    c = c[(c.exp == "E9") & np.isclose(c.alpha, 0.1)]
    c = c[c.score == np.where(c.method.str.startswith("pc"), "margin", "lac")]
    c = c.assign(T=c["T"].round(2)).groupby(["method", "T"]).cov_mean.agg(["mean", "size"])
    assert (c["size"] == 32).all()
    return c["mean"].unstack() * 100


def line(ax, x, y, color, marker, style, width, label, dy=0, bold=False):
    ax.plot(x, y, color=color, marker=marker, ls=style, lw=width, ms=4.2, mew=1, clip_on=False, zorder=3,
            mfc=color if bold or marker == "x" else "white")
    ax.annotate(f"{label} {y[-1]:.0f}%", (x[-1], y[-1]), xytext=(8, dy), textcoords="offset points", va="center",
                color=INK, weight="bold" if bold else "normal", annotation_clip=False)


def frame(ax, ticks, xlabel):
    ax.set_yticks(ticks, [f"{v}%" for v in ticks])
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_xlim(.92, 5.02)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#777777")
    ax.tick_params(length=0, colors=INK)
    ax.tick_params(axis="x", length=2.5, color="#777777")
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel("Average coverage", color=INK)


def figure_1():
    fig = plt.figure(figsize=(WIDTH, 1.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 760), ylim=(330, 0))
    ax.axis("off")

    def rect(x, y, w, h, fill, edge, lw):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fill, ec=edge, lw=lw))

    def text(x, y, t, **k):
        ax.text(x, y, t, va="center", **k)

    def box(x, y, title, lines):
        rect(x, y, 212, 116, "white", "#8a8a8a", .7)
        text(x + 10, y + 26, title, weight="bold", color=INK)
        for i, t in enumerate(lines):
            text(x + 10, y + 56 + i * 28, t, color=QUIET, size=7)

    for x, t in ((3, "Old data, with labels"), (525, "New data")):
        rect(x, 5, 232, 320, "#ededed", "#8a8a8a", .6)
        text(x + 11, 30, t, weight="bold", color=INK)
    box(13, 56, "Calibration half", ["Labels set the threshold"])
    box(13, 194, "Fitting half", ["Extra labelled data,", "used by PC-ST and WCP"])
    box(535, 56, "Unlabelled half", ["Only the oracle", "sees its labels"])
    box(535, 194, "Test half", ["Labels used only", "to score the sets"])
    rect(284, 56, 192, 116, "#e4edf9", BLUE, 1.3)
    text(380, 82, "Label-free method", weight="bold", color=INK, ha="center")
    for i, t in enumerate(["decides which classes", "enter each set"]):
        text(380, 112 + i * 28, t, color=QUIET, ha="center", size=7)
    arrow = dict(arrowstyle="-|>", color="#555555", lw=.9, shrinkA=0, shrinkB=0, mutation_scale=7)
    for a, b in (((284, 114), (225, 114)), ((476, 114), (535, 114)), ((340, 172), (340, 196)), ((535, 252), (510, 252))):
        ax.annotate("", a, b, arrowprops=arrow)
    for xs, ys in (([225, 340, 340], [252, 252, 184]), ([420, 420, 524], [172, 252, 252])):
        ax.plot(xs, ys, color="#555555", lw=.9, solid_joinstyle="miter")
    text(473, 238, "scored on", color=QUIET, ha="center", size=7)
    return fig


def figure_2():
    d, x = coverage_by_strength(), [1, 2, 3, 4, 5]
    fig = plt.figure(figsize=(WIDTH, 2.65))
    ax = fig.add_axes([.125, .155, .66, .80])
    frame(ax, [40, 60, 80, 100], "Strength of the degradation (1 = weakest, 5 = strongest)")
    ax.set_xticks(x)
    ax.axhline(90, color="#333333", lw=.9, ls=(0, (5, 3)), zorder=2)
    ax.annotate("Promised\nrate 90%", (5, 90), xytext=(8, 0), textcoords="offset points", va="center", color=QUIET,
                annotation_clip=False)
    line(ax, x, d.loc["split"].values, GREY, "x", (0, (1.5, 2)), 1.2, "No repair")
    line(ax, x, d.loc["ecp1"].values, GREY, "^", "-", 1.2, "ECP-1")
    line(ax, x, d.loc["wcp"].values, GREY, "D", "-", 1.2, "WCP")
    line(ax, x, d.loc["ecp2"].values, GREY, "s", "-", 1.2, "ECP-2")
    line(ax, x, d.loc["qtc"].values, BLUE, "o", "-", 1.9, "QTC", bold=True)
    return fig


def figure_3():
    d, x = coverage_by_temperature(), [1, 2, 3, 4, 5]
    fig = plt.figure(figsize=(WIDTH, 2.75))
    ax = fig.add_axes([.125, .215, .66, .745])
    frame(ax, [70, 80, 90, 100], "Temperature applied to the model on the new data")
    ax.set_xticks(x, ["0.5\nmore confident", "0.71", "1\nunchanged", "1.41", "2\nless confident"])
    line(ax, x, d.loc["split"].values, GREY, "x", (0, (1.5, 2)), 1.2, "No repair")
    line(ax, x, d.loc["oracle"].values, "#333333", "D", (0, (5, 3)), 1, "Oracle")
    line(ax, x, d.loc["pc_st"].values, GREY, "^", "-", 1.2, "PC-ST", dy=-6)
    line(ax, x, d.loc["qtc"].values, BLUE, "o", "-", 1.9, "QTC", dy=4, bold=True)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    for i, f in enumerate((figure_1, figure_2, figure_3), 1):
        fig = f()
        fig.savefig(out / f"Figure_{i}.pdf")
        plt.close(fig)
        print("wrote", out / f"Figure_{i}.pdf")
