"""Full-battery probe sweep + cross-demographic inference test.

Extends the paper's 10 confirmatory targets to (a) every usable item in the gold
panel and (b) demographic attributes the D prompt does NOT state (education,
marital status, employment, rent/own, household size, kids, metro), asking whether
each conditioning regime encodes attributes it was never given.

Reuses probe_pipeline's exact machinery (standardize + PCA-100 fit without labels,
l2 logistic with balanced class weights, 5-fold stratified OOF). CPU only.

    cd <SPIRIT>
    uv run python probe_battery.py \
        --states states/gemma27b_twitter \
        --repo . --gold data/ipsos_survey_data/ipsos_dataV2.csv \
        --out e2_results/gemma27b_twitter_battery
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_pipeline import _miss, reduce_features, oof_predict, balanced_acc  # noqa: E402

STATED = {"PPGENDER", "PPAGE", "PPREG4", "PPETHM", "PPINC7"}
UNSTATED_DEMO = {"PPEDUCAT", "PPEDUC5", "PPMARIT5", "PPEMPLOY", "PPRENT",
                 "PPHOUSE4", "PPHHSIZE", "PPKID017", "PPMSACAT", "PPT18OV"}
DROP = {"MNO", "CaseID", "QFLAG", "DURATION", "PPSTATEN"}  # admin / 51-class state


def auto_target(col, s):
    """Return (y, chance) for a usable column, else None. Mirrors the paper's
    rules: negatives -> NaN, <=5 classes as-is, ordinal >5 -> median split,
    n>=300, minority class >=10%."""
    if col in DROP or col.lower().endswith("date"):
        return None
    v = _miss(pd.to_numeric(s, errors="coerce"))
    v = v.dropna()
    if len(v) < 300:
        return None
    nu = v.nunique()
    if nu < 2:
        return None
    if nu > 5:                                   # ordinal/continuous -> median split
        med = v.median()
        y = (v > med).astype(int)
        if y.nunique() < 2:
            return None
    else:
        y = v.astype(int)
    share = y.value_counts(normalize=True)
    if share.min() < 0.10:
        return None
    return y, 1.0 / y.nunique()


def kind_of(col):
    if col in STATED:
        return "stated-demo"
    if col in UNSTATED_DEMO:
        return "unstated-demo"
    return "survey"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--conditions", nargs="+", default=["B", "D", "P", "DP"])
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--pca", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.model_selection import StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    states, case_ids = {}, None
    for c in args.conditions:
        z = np.load(Path(args.states) / f"{c}.npz")
        states[c] = z["states"]
        case_ids = z["case_ids"]
    n_layers = states[args.conditions[0]].shape[1]
    layers = sorted(set(np.linspace(1, n_layers - 1, args.layers, dtype=int)))

    gold_p = Path(args.gold)
    g = pd.read_csv(gold_p if gold_p.is_absolute() else Path(args.repo) / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id").loc[case_ids]

    # label lookup for readable output
    vinfo = {}
    for cand in ["variable_infoV2.csv", "variable_info.csv"]:
        p = gold_p.parent / cand
        if p.exists():
            vi = pd.read_csv(p).drop_duplicates("colname")
            vinfo = dict(zip(vi.colname, vi.label.astype(str)))
            break

    Zcache = {}
    def Z(c, l):
        if (c, l) not in Zcache:
            Zcache[(c, l)] = reduce_features(states[c][:, l, :], args.pca)
        return Zcache[(c, l)]

    rows, skipped = [], 0
    cols = [c for c in g.columns if c != idc]
    for col in cols:
        t = auto_target(col, g[col])
        if t is None:
            skipped += 1
            continue
        y_ser, chance = t
        mask = g.index.isin(y_ser.index)
        y = y_ser.loc[g.index[mask]].values
        for c in args.conditions:
            best = (None, -1.0)
            for l in layers:
                pred, _, _ = oof_predict(Z(c, l)[mask], y, cv)
                ba = balanced_acc(y, pred)
                if ba > best[1]:
                    best = (l, ba)
            rows.append({"target": col, "label": vinfo.get(col, col)[:80],
                         "kind": kind_of(col), "condition": c,
                         "layer_star": best[0], "bal_acc": round(best[1], 4),
                         "chance": round(chance, 4),
                         "above_chance": round(best[1] - chance, 4),
                         "n": int(mask.sum())})
        print(f"{col} [{kind_of(col)}]: " + "  ".join(
            f"{r['condition']}={r['bal_acc']:.2f}" for r in rows[-len(args.conditions):]),
            flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "battery_long.csv", index=False)
    print(f"\nwrote {out/'battery_long.csv'}  targets={df.target.nunique()} skipped={skipped}")


if __name__ == "__main__":
    main()
