"""Validity check + pivot instrument: linear decodability of demographics from
hidden states, per layer, per condition.

Decisive sanity check: if demographics that are LITERALLY in the D prompt are not
linearly decodable from the D representation, the last-token encoding is the
problem, not the hypothesis. Then we compare: are those same demographics also
decodable from the P (SPIRIT, no-demographics) representation -> does the persona
implicitly encode demographics?

    uv run python probe_decode.py --states states/gemma27b_twitter \
        --repo <SPIRIT> --gold data/ipsos_survey_data/ipsos_dataV2.csv \
        --conditions D P --out e2_results/gemma27b_twitter_std
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def _miss(s):  # ipsos missing-data codes are <= 0
    return s.where(s > 0)


TARGETS = {  # gold column -> how to bucket
    "PPGENDER": ("gender", lambda s: s.astype("Int64")),
    "PPREG4": ("region", lambda s: s.astype("Int64")),
    "PPETHM": ("race", lambda s: (s == 1).astype("Int64")),  # white vs not
    "PPAGE": ("age_bucket", lambda s: pd.qcut(s, 3, labels=False, duplicates="drop").astype("Int64")),
    "PPINC7": ("income_hi", lambda s: (s >= 5).astype("Int64")),  # >=75k vs not
}

# Substantive survey items (the targets the paper actually cares about).
# Missing codes (<=0) dropped; collapsed to binary where natural.
SURVEY_TARGETS = {
    "ppp10012": ("ideology_lib_cons", lambda s: pd.Series(
        np.where(_miss(s) < 4, 1, np.where(_miss(s) > 4, 0, np.nan)), index=s.index).astype("Int64")),  # drop moderate(4)
    "vote2020": ("voted_2020", lambda s: _miss(s).map({1: 1, 2: 0}).astype("Int64")),
    "candidate2020": ("biden_vs_trump", lambda s: _miss(s).map({1: 1, 2: 0}).astype("Int64")),  # drop other(3)
    "pph10001": ("health_good", lambda s: (_miss(s) <= 2).astype("Int64")),  # excellent/vgood vs rest
    "ppp10035": ("pol_interest_hi", lambda s: (_miss(s) <= 2).astype("Int64")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--conditions", nargs="+", default=["D", "P"])
    ap.add_argument("--layers", type=int, default=12, help="evaluate this many evenly-spaced layers")
    ap.add_argument("--pca", type=int, default=100)
    ap.add_argument("--survey", action="store_true", help="probe substantive survey items, not demographics")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    target_spec = SURVEY_TARGETS if args.survey else TARGETS
    tag = "survey" if args.survey else "demo"

    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ref = np.load(Path(args.states) / f"{args.conditions[0]}.npz")
    case_ids = ref["case_ids"]
    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id").reindex(case_ids)

    targets = {}
    for col, (name, fn) in target_spec.items():
        if col in g.columns:
            targets[name] = fn(g[col])

    raw = {c: np.load(Path(args.states) / f"{c}.npz")["states"].astype(np.float32)
           for c in args.conditions}
    L = next(iter(raw.values())).shape[1]
    layers = sorted(set(np.linspace(2, L - 1, args.layers).astype(int)))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    rows = []
    for tname, y in targets.items():
        mask = y.notna().values
        yv = y[mask].values.astype(int)
        base = pd.Series(yv).value_counts(normalize=True).max()  # majority baseline
        for cond in args.conditions:
            for l in layers:
                X = raw[cond][mask][:, l, :]
                pipe = make_pipeline(StandardScaler(), PCA(args.pca),
                                     LogisticRegression(max_iter=2000, C=1.0))
                acc = cross_val_score(pipe, X, yv, cv=cv, scoring="accuracy").mean()
                rows.append({"target": tname, "condition": cond, "layer": int(l),
                             "cv_acc": round(float(acc), 4), "baseline": round(float(base), 4),
                             "lift": round(float(acc - base), 4), "n": int(mask.sum()),
                             "n_classes": int(len(set(yv)))})
        print(f"{tname}: baseline={base:.3f}  "
              + "  ".join(f"{c} best_lift={max(r['lift'] for r in rows if r['target']==tname and r['condition']==c):+.3f}"
                          for c in args.conditions))

    df = pd.DataFrame(rows)
    df.to_csv(out / f"probe_{tag}.csv", index=False)
    print(f"\nWrote {out}/probe_decode.csv")
    best = (df.groupby(["target", "condition"]).lift.max().unstack()
              .assign(baseline=df.groupby("target").baseline.first()))
    print("\n=== best decodability lift over majority baseline (any layer) ===")
    print(best.round(3).to_string())


if __name__ == "__main__":
    main()
