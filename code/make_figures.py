"""Publication figures (Nature style) from the probe pipeline outputs.

Nature conventions applied: sans-serif ~7pt, despined axes, outward ticks, a
restrained colorblind-safe palette, bold lowercase panel labels, journal column
widths (single 89mm, double 183mm), and vector PDF + high-dpi PNG output.

Fig 1: complementary encoding (demographics vs persona, lift over per-class chance).
Fig 2: layer-resolved decodability for two attitudes and one demographic fact.
Fig 3: demographic leakage (D vs P decodability per attribute).

    uv run python make_figures.py --probe e2_results/<run>/probe --out <dir>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4  # mm -> inches
# Figure widths chosen so that, after the tight bounding box and LaTeX scaling to
# the column (3.3 in) or text width (7 in), every text prints at about 9 pt (AAAI kit).
SINGLE, DOUBLE = 3.5, 8.1

# Nature-like rcParams
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, never Type 3 (AAAI forbids Type 3)
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Custom palette: B gold (floor), D slate, P orange (persona signal), DP teal
COLORS = {"B": "#DEC484", "D": "#577E89", "P": "#E1A36F", "DP": "#6F9F9C"}
NICE = {"ideology": "ideology", "vote_choice": "vote\nchoice", "turnout": "turnout",
        "health_good": "health", "pol_interest": "pol.\ninterest", "gender": "gender",
        "age_tercile": "age", "region": "region", "income_hi": "income",
        "race_white": "race"}


def panel_label(ax, letter):
    ax.text(-0.06, 1.04, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="right")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(Path(out) / f"{name}.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    P = Path(args.probe)
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    long = pd.read_csv(P / "probe_long.csv")
    con = pd.read_csv(P / "probe_contrasts.csv")
    conds = [c for c in ["B", "D", "P", "DP"] if c in long.condition.unique()]

    bl = con[con.condition.isin(conds)].copy()
    nclass = long.groupby("target").n_classes.first()
    bl["chance"] = bl.target.map(1.0 / nclass)
    bl["lift"] = bl.bal_acc - bl.chance
    bl["lo"] = bl.ci_lo - bl.chance
    bl["hi"] = bl.ci_hi - bl.chance

    # ---- Fig 1: complementary encoding ----
    items = [t for t in ["ideology", "vote_choice", "turnout", "health_good",
                         "pol_interest", "gender", "age_tercile", "region",
                         "income_hi", "race_white"] if t in bl.target.unique()]
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.55))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        sub = bl[bl.condition == c].set_index("target").reindex(items)
        x = np.arange(len(items)) + i * w
        yerr = np.vstack([sub.lift - sub.lo, sub.hi - sub.lift])
        ax.bar(x, sub.lift, w, label=c, color=COLORS[c], linewidth=0,
               yerr=yerr, error_kw={"lw": 0.5, "capsize": 1.2, "capthick": 0.5})
    ax.axhline(0.0, ls=(0, (2, 2)), c="black", lw=0.5)
    ax.set_xticks(np.arange(len(items)) + 0.4 - w / 2)
    ax.set_xticklabels([NICE[t] for t in items])
    ax.set_ylabel("balanced accuracy above chance")
    ax.margins(x=0.01)
    ymax = bl.hi.max() * 1.18
    ax.set_ylim(min(0, bl.lo.min() * 1.2), ymax)
    ax.axvline(4.5, c="0.6", lw=0.5)
    ax.text(2.0, ymax * 0.92, "survey attitudes", ha="center", fontsize=9, style="italic")
    ax.text(7.0, ymax * 0.92, "demographics", ha="center", fontsize=9, style="italic")
    ax.legend(ncol=len(conds), loc="upper center", bbox_to_anchor=(0.5, 1.12),
              columnspacing=1.2, handlelength=1.2)
    save(fig, out, "fig1_complementary")

    # ---- Fig 2: layer curves ----
    panels = [t for t in ["ideology", "vote_choice", "region"] if t in long.target.unique()]
    fig, axes = plt.subplots(1, len(panels), figsize=(DOUBLE, 2.2), sharey=True)
    for k, (ax, t) in enumerate(zip(axes, panels)):
        for c in conds:
            s = long[(long.target == t) & (long.condition == c)].sort_values("layer")
            ax.plot(s.layer, s.bal_acc, label=c, color=COLORS[c], lw=1.1)
        chance = float(1.0 / nclass[t])
        ax.axhline(chance, ls=(0, (2, 2)), c="black", lw=0.5)
        ax.set_title(NICE[t].replace("\n", " "), fontstyle="italic")
        ax.set_xlabel("layer")
        panel_label(ax, "abc"[k])
    axes[0].set_ylabel("balanced accuracy")
    axes[0].legend(loc="lower right", handlelength=1.2, ncol=2, columnspacing=0.8)
    save(fig, out, "fig2_layers")

    # ---- Fig 3: leakage ----
    demo = [t for t in ["gender", "age_tercile", "income_hi", "race_white", "region"]
            if t in bl.target.unique()]
    if {"D", "P"} <= set(conds):
        d = bl[bl.condition == "D"].set_index("target").reindex(demo)
        p = bl[bl.condition == "P"].set_index("target").reindex(demo)
        fig, ax = plt.subplots(figsize=(SINGLE, 2.45))
        x = np.arange(len(demo))
        ax.bar(x - 0.2, d.lift, 0.4, label="stated (D)", color=COLORS["D"], linewidth=0)
        ax.bar(x + 0.2, p.lift, 0.4, label="persona (P)", color=COLORS["P"], linewidth=0,
               yerr=np.vstack([p.lift - p.lo, p.hi - p.lift]),
               error_kw={"lw": 0.5, "capsize": 1.2, "capthick": 0.5})
        ax.axhline(0.0, ls=(0, (2, 2)), c="black", lw=0.5)
        ax.set_xticks(x); ax.set_xticklabels([NICE[t] for t in demo])
        ax.set_ylabel("balanced accuracy above chance")
        ax.set_ylim(min(0, p.lo.min() * 1.2), max(d.lift.max(), p.hi.max()) * 1.12)
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.4, handlelength=1.2)
        save(fig, out, "fig3_leakage")

    print(f"Wrote Nature-style figures (pdf+png) to {out}/")


if __name__ == "__main__":
    main()
