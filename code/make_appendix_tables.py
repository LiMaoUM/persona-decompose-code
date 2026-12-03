"""Generate LaTeX appendix tables from the probe CSVs in results/.

Emits (a) one full-width (table*) absolute-accuracy table per cell and (b) ONE
consolidated cross-cell contrast table, so nothing overflows an AAAI column.

    uv run python make_appendix_tables.py --out paper/aaai/appendix_tables.tex
Add new cells to CELLS as their probe runs land.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # repository root

# (results dir, long label, short column header)
CELLS = [
    ("results/gemma27b_twitter", "Gemma-3-27B / Twitter (main)", "Gemma/Tw"),
    ("results/qwen7b_twitter", "Qwen2.5-7B / Twitter", "Qwen/Tw"),
    ("results/gemma27b_reddit", "Gemma-3-27B / Reddit", "Gemma/Rd"),
    ("results/mistral7b_twitter", "Mistral-7B-v0.3 / Twitter", "Mistral/Tw"),
    ("results/olmo2_7b_twitter", "OLMo-2-7B / Twitter", "OLMo/Tw"),
]

TARGET_LABELS = {
    "gender": "gender", "age_tercile": "age tercile", "region": "region",
    "race_white": "race (white)", "income_hi": "income (high)",
    "ideology": "ideology", "vote_choice": "2020 vote choice",
    "turnout": "2020 turnout", "health_good": "self-rated health",
    "pol_interest": "political interest",
}
TARGET_ORDER = ["ideology", "vote_choice", "turnout", "health_good", "pol_interest",
                "gender", "age_tercile", "region", "race_white", "income_hi"]
COND_ORDER = ["B", "D", "P", "DP"]
CONTRAST_ORDER = ["P-D", "DP-D", "DP-P"]


def fmt(x, nd=2):
    return "--" if pd.isna(x) else f"{x:.{nd}f}"


def stars(p):
    if pd.isna(p):
        return ""
    return "^{***}" if p < 0.001 else "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


def order_key(series, order):
    pos = {v: i for i, v in enumerate(order)}
    return series.map(lambda v: pos.get(v, len(order)))


def load(d):
    p = ROOT / d / "probe" / "probe_contrasts.csv"
    if not p.exists():
        p = ROOT / d / "probe_contrasts.csv"
    return pd.read_csv(p) if p.exists() else None


def abs_table(df, label, tag):
    rows_df = df[df["contrast"].isna() | (df["contrast"] == "")]
    piv = {}
    for _, r in rows_df.iterrows():
        piv.setdefault(r["target"], {})[r["condition"]] = r
    lines = [rf"""\begin{{table*}}[t]
\centering\small
\begin{{tabular}}{{lcccc}}
\toprule
Target & B & D & P & DP \\
\midrule"""]
    for tgt in sorted(piv, key=lambda t: order_key(pd.Series([t]), TARGET_ORDER)[0]):
        conds = piv[tgt]
        cells = []
        for c in COND_ORDER:
            r = conds.get(c)
            cells.append("--" if r is None else
                         f"${fmt(r['bal_acc'])}$ {{\\scriptsize $[{fmt(r['ci_lo'])},{fmt(r['ci_hi'])}]$}}")
        lines.append(f"{TARGET_LABELS.get(tgt, tgt)} & " + " & ".join(cells) + r" \\")
    lines.append(rf"""\bottomrule
\end{{tabular}}
\caption{{Best-layer balanced accuracy (95\% cluster-bootstrap CI) for every probe
target under all four conditioning regimes: {label}.}}
\label{{tab:abs-{tag}}}
\end{{table*}}""")
    return "\n".join(lines)


def consolidated_contrasts(cell_frames):
    """One table*: rows = target x contrast, one Delta column per cell."""
    heads = " & ".join(h for _, h in cell_frames)
    lines = [rf"""\begin{{table*}}[t]
\centering\small
\begin{{tabular}}{{ll{'c' * len(cell_frames)}}}
\toprule
Target & Contrast & {heads} \\
\midrule"""]
    for tgt in TARGET_ORDER:
        lbl = TARGET_LABELS[tgt]
        for con in CONTRAST_ORDER:
            cells = []
            for df, _ in cell_frames:
                r = df[(df.target == tgt) & (df.contrast == con)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                s = f"${r['diff']:+.3f}{stars(r.get('p_holm'))}$"
                if con == "DP-P" and str(r.get("equiv", "")) == "equiv":
                    s += r" \scriptsize(eq)"
                cells.append(s)
            lines.append(f"{lbl} & {con} & " + " & ".join(cells) + r" \\")
            lbl = ""
        lines.append(r"\addlinespace[2pt]")
    lines.append(r"""\bottomrule
\end{tabular}
\caption{All condition contrasts in every model--platform cell: difference in
best-layer balanced accuracy, with Holm-adjusted permutation significance where
computed ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$; the Holm family is the five
survey items, so demographic rows carry point differences without significance
marks). \scriptsize(eq)\normalsize\ marks DP$-$P pairs statistically equivalent under
TOST ($\pm 0.03$ margin).}
\label{tab:con-all}
\end{table*}""")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/appendix_tables.tex")
    args = ap.parse_args()
    parts, frames, missing = [], [], []
    for d, label, short in CELLS:
        df = load(d)
        if df is None:
            missing.append(label)
            continue
        tag = Path(d).name.replace("_", "-")
        parts.append(f"% ==== {label} ({d}) ====")
        parts.append(abs_table(df, label, tag))
        frames.append((df[df.contrast.notna() & (df.contrast != "")], short))
    if frames:
        parts.append("% ==== consolidated contrasts ====")
        parts.append(consolidated_contrasts(frames))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% AUTO-GENERATED by make_appendix_tables.py — do not edit by hand\n"
                   + "\n\n".join(parts) + "\n")
    print(f"wrote {out} ({len(frames)} cells; missing: {missing or 'none'})")


if __name__ == "__main__":
    main()
