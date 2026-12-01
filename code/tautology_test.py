"""Decisive tautology control (review CRITICAL #1).

Tests whether attitude decodability from the persona reflects inference or mere
restatement of explicit political statements:
  (A) Ablated personas: re-probe ideology/vote on personas with explicit political
      statements stripped. Survival above chance and above demographics => inference.
  (B) Stated-vs-unstated split: among ORIGINAL personas, decode ideology/vote
      separately for personas that do vs do not explicitly state a leaning. Above
      chance in the UNSTATED subgroup => inference beyond restatement.

Leakage-free probes (StandardScaler+PCA+logistic fit inside each CV fold).

    uv run python tautology_test.py --orig states/gemma27b_twitter \
        --ablated states/gemma27b_twitter_ablated --repo <SPIRIT> \
        --gold .../ipsos_dataV2.csv --flag e2_results/.../stated_leaning.csv \
        --layers 18 22 26 --out e2_results/gemma27b_twitter_std
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {
    "ideology": ("ppp10012", lambda s: pd.Series(np.where(s.where(s > 0) < 4, 1,
                 np.where(s.where(s > 0) > 4, 0, np.nan)), index=s.index)),
    "vote_choice": ("candidate2020", lambda s: s.where(s > 0).map({1: 1, 2: 0})),
}


def _oof(X, y, pca=100):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pipe = make_pipeline(StandardScaler(), PCA(min(pca, X.shape[0] - 1, X.shape[1]), random_state=0),
                         LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"))
    return cross_val_predict(pipe, X, y, cv=cv)


def bal_acc_cv(X, y, pca=100):
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y, _oof(X, y, pca))


def best_layer_ba(states, y, layers, pca=100):
    return max((bal_acc_cv(states[:, l, :], y, pca), l) for l in layers)


def ba_ci(X, y, layer, pca=100, nboot=2000):
    """Balanced accuracy with a respondent-bootstrap 95% CI from OOF predictions."""
    from sklearn.metrics import balanced_accuracy_score
    pred = _oof(X[:, layer, :], y, pca)
    rng = np.random.default_rng(0)
    n = len(y); stats = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) > 1:
            stats.append(balanced_accuracy_score(y[idx], pred[idx]))
    return balanced_accuracy_score(y, pred), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--ablated", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--flag", required=True)
    ap.add_argument("--layers", nargs="+", type=int, default=[18, 22, 26])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int); g = g.set_index("case_id")
    flag = pd.read_csv(args.flag).set_index("case_id").states_leaning

    def load(states_dir, cond="P"):
        z = np.load(Path(states_dir) / f"{cond}.npz")
        return z["states"].astype(np.float32), z["case_ids"]

    Po, ids = load(args.orig, "P")
    Pa, idsa = load(args.ablated, "P")
    D, idsd = load(args.orig, "D")
    assert (ids == idsa).all() and (ids == idsd).all()
    sd = np.concatenate([Po, Pa, D], 0).std(0, keepdims=True); sd[sd < 1e-6] = 1.0
    Po, Pa, D = Po / sd, Pa / sd, D / sd
    flag_arr = np.array([int(flag.get(int(c), 0)) for c in ids])

    rows = []
    for tname, (col, fn) in TARGETS.items():
        y_all = fn(g[col]).reindex(ids).values
        m = ~pd.isna(y_all)
        y = y_all[m].astype(int)
        chance = 1.0 / len(set(y))
        ba_orig, l1 = best_layer_ba(Po[m], y, args.layers)
        ba_abl, l2 = best_layer_ba(Pa[m], y, args.layers)
        ba_d, l3 = best_layer_ba(D[m], y, args.layers)
        # stated vs unstated split on ORIGINAL personas
        fa = flag_arr[m]
        # CIs at the orig best layer (used for ablated + subgroups, fixed layer for comparability)
        _, alo, ahi = ba_ci(Pa[m], y, l2)
        res = {"target": tname, "n": int(m.sum()), "chance": round(chance, 3),
               "orig_P": round(ba_orig, 3), "ablated_P": round(ba_abl, 3),
               "ablated_ci": f"[{alo:.3f},{ahi:.3f}]", "D": round(ba_d, 3)}
        for sub, lab in [(fa == 1, "stated"), (fa == 0, "unstated")]:
            if sub.sum() >= 60 and len(set(y[sub])) > 1:
                ba_s, ls = best_layer_ba(Po[m][sub], y[sub], args.layers)
                _, slo, shi = ba_ci(Po[m][sub], y[sub], ls)
                res[f"{lab}_n"] = int(sub.sum()); res[f"{lab}_P"] = round(ba_s, 3)
                res[f"{lab}_ci"] = f"[{slo:.3f},{shi:.3f}]"
        rows.append(res)
        print(tname, res)

    pd.DataFrame(rows).to_csv(out / "tautology_test.csv", index=False)
    print(f"\nWrote {out}/tautology_test.csv")


if __name__ == "__main__":
    main()
