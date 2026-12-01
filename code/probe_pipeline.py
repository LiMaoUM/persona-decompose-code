"""Rigorous layer-resolved probing pipeline for the persona-decompose paper.

For every (target, condition, layer): 5-fold CV linear probe (StandardScaler ->
PCA -> LogisticRegression), reporting balanced accuracy and macro-AUC, with
out-of-fold (OOF) predictions saved so that:
  - per-user correctness can be linked to behavioral accuracy (Task 3),
  - condition contrasts (P vs D, DP vs D) get a paired user-cluster bootstrap CI
    and a permutation p-value on the same CV folds.

Targets: demographics (sanity + leakage) and substantive survey items.
Conditions: whichever of B/D/P/DP exist in the states dir.

Outputs (under --out):
  probe_long.csv        one row per (target, condition, layer): bal_acc, auc, ci
  probe_contrasts.csv   per target: best-layer P-vs-D and DP-vs-D with CI + pval
  oof/<target>_<cond>_L<layer>.npz  OOF predictions for the behavior link

    uv run python probe_pipeline.py --states states/gemma27b_twitter \
        --repo <SPIRIT> --gold data/.../ipsos_dataV2.csv \
        --out e2_results/gemma27b_twitter_std/probe
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
N_BOOT = 2000


def _miss(s):
    return s.where(s > 0)


TARGETS = {
    # demographics: sanity (decodable from D) + leakage (how much from P)
    "PPGENDER": ("gender", "demo", lambda s: s.astype("Int64")),
    "PPREG4": ("region", "demo", lambda s: s.astype("Int64")),
    "PPETHM": ("race_white", "demo", lambda s: (s == 1).astype("Int64")),
    "PPAGE": ("age_tercile", "demo", lambda s: pd.qcut(s, 3, labels=False, duplicates="drop").astype("Int64")),
    "PPINC7": ("income_hi", "demo", lambda s: (s >= 5).astype("Int64")),
    # substantive survey items (the paper's core)
    "ppp10012": ("ideology", "survey", lambda s: pd.Series(
        np.where(_miss(s) < 4, 1, np.where(_miss(s) > 4, 0, np.nan)), index=s.index).astype("Int64")),
    "candidate2020": ("vote_choice", "survey", lambda s: _miss(s).map({1: 1, 2: 0}).astype("Int64")),
    "vote2020": ("turnout", "survey", lambda s: _miss(s).map({1: 1, 2: 0}).astype("Int64")),
    "pph10001": ("health_good", "survey", lambda s: (_miss(s) <= 2).astype("Int64")),
    "ppp10035": ("pol_interest", "survey", lambda s: (_miss(s) <= 2).astype("Int64")),
}


def reduce_features(X, pca):
    """Standardize + PCA once (unsupervised, fit on all users). Returns Z."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X)
    return PCA(min(pca, X.shape[0] - 1, X.shape[1]), random_state=0).fit_transform(Xs)


def oof_predict(Z, y, cv):
    """OOF labels + prob matrix on fixed folds, classifier on pre-reduced Z.
    Used for the per-layer curve only (PCA precomputed; mildly transductive)."""
    from sklearn.linear_model import LogisticRegression
    n, classes = len(y), np.unique(y)
    nc = len(classes)
    pred = np.empty(n, dtype=int)
    proba = np.zeros((n, nc))
    for tr, te in cv.split(Z, y):
        clf = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"
                                 ).fit(Z[tr], y[tr])
        pred[te] = clf.predict(Z[te])
        pp = clf.predict_proba(Z[te])
        for j, c in enumerate(clf.classes_):
            proba[te, list(classes).index(c)] = pp[:, j]
    return pred, proba, classes


def oof_predict_raw(X, y, cv, pca):
    """Leakage-free OOF: StandardScaler+PCA+logistic fit INSIDE each fold.
    Used for the reported contrasts at the selected layer."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n, classes = len(y), np.unique(y)
    nc = len(classes)
    pred = np.empty(n, dtype=int)
    proba = np.zeros((n, nc))
    for tr, te in cv.split(X, y):
        pipe = make_pipeline(
            StandardScaler(), PCA(min(pca, len(tr) - 1, X.shape[1]), random_state=0),
            LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")).fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
        pp = pipe.predict_proba(X[te])
        for j, c in enumerate(pipe.classes_):
            proba[te, list(classes).index(c)] = pp[:, j]
    return pred, proba, classes


def balanced_acc(y, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def fast_balanced_acc(correct, y, n_classes):
    """Vectorized balanced accuracy from a boolean correct mask and labels.
    recall_c = mean(correct | y==c); balanced acc = mean_c recall_c.
    Used inside bootstrap loops (no sklearn overhead)."""
    recs = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            recs.append(correct[m].mean())
    return float(np.mean(recs)) if recs else 0.0


def macro_auc(y, proba, classes):
    from sklearn.metrics import roc_auc_score
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y, proba[:, 1]))
        return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    except ValueError:
        return np.nan


def user_bootstrap_ci(y0, pred, nc):
    """Cluster bootstrap CI for balanced accuracy (y0 remapped to 0..nc-1)."""
    n = len(y0)
    correct = (pred == y0)
    boot_idx = RNG.integers(0, n, (N_BOOT, n))
    stats = [fast_balanced_acc(correct[bi], y0[bi], nc) for bi in boot_idx]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_contrast(y0, predA, predB, nc, margin=0.03):
    """Bal-acc diff B-A: point, 95% CI, permutation p, and a TOST equivalence
    verdict (equivalent if the 90% bootstrap CI lies within +/- margin)."""
    cA, cB = (predA == y0), (predB == y0)
    base = fast_balanced_acc(cB, y0, nc) - fast_balanced_acc(cA, y0, nc)
    n = len(y0)
    boot_idx = RNG.integers(0, n, (N_BOOT, n))
    diffs = np.array([fast_balanced_acc(cB[bi], y0[bi], nc) - fast_balanced_acc(cA[bi], y0[bi], nc)
                      for bi in boot_idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    lo90, hi90 = np.percentile(diffs, [5, 95])
    swaps = RNG.random((N_BOOT, n)) < 0.5
    perm = np.array([fast_balanced_acc(np.where(s, cA, cB), y0, nc)
                     - fast_balanced_acc(np.where(s, cB, cA), y0, nc) for s in swaps])
    pval = float((np.abs(perm) >= abs(base)).mean())
    equiv = bool(lo90 > -margin and hi90 < margin)  # TOST at alpha=0.05
    return base, float(lo), float(hi), pval, equiv


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a list of raw p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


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

    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); (out / "oof").mkdir(parents=True, exist_ok=True)

    from sklearn.model_selection import StratifiedKFold

    conds = [c for c in args.conditions if (Path(args.states) / f"{c}.npz").exists()]
    print("conditions found:", conds)
    ref = np.load(Path(args.states) / f"{conds[0]}.npz")
    case_ids = ref["case_ids"]
    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id").reindex(case_ids)

    # standardize per-dim using pooled conditions (Gemma massive activations)
    raw = {}
    for c in conds:
        raw[c] = np.load(Path(args.states) / f"{c}.npz")["states"].astype(np.float32)
    L = raw[conds[0]].shape[1]
    sd = np.concatenate(list(raw.values()), 0).std(0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    for c in conds:
        raw[c] = raw[c] / sd
    layers = sorted(set(np.linspace(2, L - 1, args.layers).astype(int)))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    # Precompute reduced features once per (cond, layer) over ALL users
    # (unsupervised PCA; mask-select rows per target afterward).
    print(f"reducing features: {len(conds)} conds x {len(layers)} layers ...")
    Zcache = {}
    for c in conds:
        for l in layers:
            Zcache[(c, l)] = reduce_features(raw[c][:, l, :], args.pca)
    print("  done")

    long_rows, contrast_rows = [], []
    for col, (name, kind, fn) in TARGETS.items():
        if col not in g.columns:
            continue
        y_full = fn(g[col])
        mask = y_full.notna().values
        y = y_full[mask].values.astype(int)
        if len(np.unique(y)) < 2:
            continue
        classes = np.unique(y)
        nc = len(classes)
        y0 = np.searchsorted(classes, y)  # remap to 0..nc-1 for fast metric

        # Pass 1 (cheap): point bal_acc + auc at every layer, store OOF preds/proba.
        point = {}  # (cond, layer) -> (bal_acc, pred0, proba)
        for c in conds:
            for l in layers:
                Z = Zcache[(c, l)][mask]
                pred, proba, cl = oof_predict(Z, y, cv)
                pred0 = np.searchsorted(classes, pred)
                ba = balanced_acc(y, pred)
                long_rows.append({"target": name, "kind": kind, "condition": c,
                                  "layer": int(l), "bal_acc": round(ba, 4),
                                  "auc": round(macro_auc(y, proba, cl), 4),
                                  "n": int(mask.sum()), "n_classes": nc})
                point[(c, l)] = (ba, pred0, proba)

        # Fair layer selection: l* maximizes the MEAN bal_acc across conditions
        # (same layer for all conditions -> contrast is not cherry-picked).
        lstar = max(layers, key=lambda l: np.mean([point[(c, l)][0] for c in conds]))

        # Pass 2 (rigorous) at l*: leakage-free OOF (PCA inside each fold),
        # bootstrap CI per condition + paired contrasts + TOST.
        oof = {}
        for c in conds:
            Xc = raw[c][mask][:, lstar, :]
            pred, proba, _ = oof_predict_raw(Xc, y, cv, args.pca)
            pred0c = np.searchsorted(classes, pred)
            ba = balanced_acc(y, pred)
            oof[c] = pred0c
            lo, hi = user_bootstrap_ci(y0, pred0c, nc)
            contrast_rows.append({"target": name, "kind": kind, "condition": c,
                                  "layer_star": int(lstar), "bal_acc": round(ba, 4),
                                  "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                                  "contrast": "", "diff": np.nan, "pval": np.nan,
                                  "equiv": "", "p_holm": np.nan})
            true_class_proba = proba[np.arange(len(y0)), y0]
            np.savez_compressed(out / "oof" / f"{name}_{c}.npz",
                                layer=int(lstar), pred0=pred0c, y0=y0,
                                true_class_proba=true_class_proba,
                                classes=classes, case_ids=case_ids[mask])
        for a, b in [("D", "P"), ("D", "DP"), ("P", "DP")]:
            if a in conds and b in conds:
                diff, lo, hi, p, equiv = paired_contrast(y0, oof[a], oof[b], nc)
                contrast_rows.append({"target": name, "kind": kind, "condition": "",
                                      "layer_star": int(lstar), "bal_acc": np.nan,
                                      "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                                      "contrast": f"{b}-{a}", "diff": round(diff, 4),
                                      "pval": round(p, 4),
                                      "equiv": ("equiv" if equiv else "ns") if f"{b}-{a}" == "DP-P" else "",
                                      "p_holm": np.nan})
        print(f"{name:14s} ({kind}) n={mask.sum():4d} L*={lstar}  "
              + "  ".join(f"{c}={balanced_acc(y, np.array([classes[i] for i in oof[c]])):.3f}" for c in conds))

    cdf = pd.DataFrame(contrast_rows)
    # Holm correction across the survey family, within each contrast type
    for ct in ["P-D", "DP-D", "DP-P"]:
        famsel = (cdf.kind == "survey") & (cdf.contrast == ct)
        if famsel.any():
            cdf.loc[famsel, "p_holm"] = holm(cdf.loc[famsel, "pval"].values).round(4)
    pd.DataFrame(long_rows).to_csv(out / "probe_long.csv", index=False)
    cdf.to_csv(out / "probe_contrasts.csv", index=False)
    print("\n=== contrasts (balanced accuracy, paired user bootstrap) ===")
    if len(cdf):
        print(cdf.to_string(index=False))
    print(f"\nWrote {out}/probe_long.csv, probe_contrasts.csv, oof/")


if __name__ == "__main__":
    main()
