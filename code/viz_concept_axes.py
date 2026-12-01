"""Concept-axis projection: visualize the double dissociation in 2D.

For each conditioning regime we place respondents on two axes that are the
cross-validated linear decoding directions for ideology (x) and a demographic
attribute (y). Axis values are out-of-fold signed distances to the probe boundary
(2-fold cross-fitting), so a respondent is never projected onto a direction trained
on itself. The figure is a 2x2 grid: columns are Demographic (D) vs Persona (P)
conditioning, rows recolor the same points by ideology and by the demographic.

Read: under P, respondents separate along the ideology axis; under D, they separate
along the demographic axis. Same dissociation as the probe bars, shown geometrically.

    uv run python viz_concept_axes.py --states states/gemma27b_twitter \
        --repo <SPIRIT> --gold .../ipsos_dataV2.csv \
        --demo gender --layer 22 --out e2_results/<run>/figs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDTH = 120 * MM

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, never Type 3 (AAAI forbids Type 3)
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 400,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

CLASS_COLORS = {0: "#577E89", 1: "#E1A36F"}
DEMOS = {
    "gender": ("PPGENDER", {0: "female", 1: "male"}, lambda s: s.where(s > 0).map({1: 1, 2: 0})),
    "age": ("PPAGE", {0: "younger", 1: "older"},
            lambda s: (s.where(s > 0) >= s.where(s > 0).median()).astype("float")),
    "race": ("PPETHM", {0: "non-white", 1: "white"}, lambda s: (s.where(s > 0) == 1).astype("float")),
}
IDEOLOGY = ("ppp10012", {0: "conservative", 1: "liberal"},
            lambda s: pd.Series(np.where(s.where(s > 0) < 4, 1,
                     np.where(s.where(s > 0) > 4, 0, np.nan)), index=s.index))


def oof_axis(Z, y):
    """Out-of-fold signed distance to a logistic boundary (2-fold cross-fit)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(Z, y):
        clf = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced").fit(Z[tr], y[tr])
        out[te] = clf.decision_function(Z[te])
    return (out - out.mean()) / (out.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--demo", default="gender", choices=list(DEMOS))
    ap.add_argument("--conditions", nargs="+", default=["D", "P"])
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--pca", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ref = np.load(Path(args.states) / f"{args.conditions[0]}.npz")
    case_ids = ref["case_ids"]
    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id").reindex(case_ids)

    yid = IDEOLOGY[2](g[IDEOLOGY[0]]).values
    dcol, dnames, dfn = DEMOS[args.demo]
    yde = dfn(g[dcol]).values
    mask = (~pd.isna(yid)) & (~pd.isna(yde))
    yid, yde = yid[mask].astype(int), yde[mask].astype(int)
    print(f"n={mask.sum()} respondents with ideology + {args.demo}")

    raw = {c: np.load(Path(args.states) / f"{c}.npz")["states"].astype(np.float32)
           for c in args.conditions}
    sd = np.concatenate(list(raw.values()), 0).std(0, keepdims=True); sd[sd < 1e-6] = 1.0

    # x = ideology axis, y = demographic axis, per condition (out-of-fold)
    proj = {}
    for c in args.conditions:
        X = (raw[c] / sd)[mask][:, args.layer, :]
        Z = PCA(min(args.pca, X.shape[0] - 1), random_state=0).fit_transform(
            StandardScaler().fit_transform(X))
        proj[c] = (oof_axis(Z, yid), oof_axis(Z, yde))

    rows = [("ideology", yid, IDEOLOGY[1]), (args.demo, yde, dnames)]
    fig, axes = plt.subplots(2, len(args.conditions),
                             figsize=(WIDTH, WIDTH * 2 / len(args.conditions) * 0.98),
                             squeeze=False)
    cond_name = {"D": "Demographic conditioning", "P": "Persona conditioning"}
    lim = 3.2
    for r, (rname, yv, names) in enumerate(rows):
        for k, c in enumerate(args.conditions):
            ax = axes[r][k]
            x, yy = proj[c]
            for cls in (0, 1):
                m = yv == cls
                ax.scatter(x[m], yy[m], s=5, alpha=0.6, linewidths=0,
                           color=CLASS_COLORS[cls], label=names[cls])
            ax.axvline(0, c="0.85", lw=0.5, zorder=0)
            ax.axhline(0, c="0.85", lw=0.5, zorder=0)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cond_name.get(c, c), pad=14)
            ax.legend(loc="upper right", markerscale=1.6, handletextpad=0.2,
                      borderpad=0.25, labelspacing=0.2, title=f"colored by {rname}",
                      title_fontsize=6)
    # shared axes across all panels: label once at the figure level
    fig.supxlabel("ideology decoding axis", fontsize=7.5)
    fig.supylabel(f"{args.demo} decoding axis", fontsize=7.5)
    fig.suptitle(f"Respondents placed on the ideology axis (x) and {args.demo} axis (y)\n"
                 "out-of-fold linear decoding directions per condition",
                 y=1.04, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig4_concept_axes_{args.demo}.{ext}")
    plt.close(fig)
    print(f"Wrote {out}/fig4_concept_axes_{args.demo}.(pdf|png)")


if __name__ == "__main__":
    main()
