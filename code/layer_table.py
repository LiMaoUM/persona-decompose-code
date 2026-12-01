"""Camera-ready appendix (promised to reviewer tnd3): per-layer P, D and DP balanced
accuracy with 95% respondent-bootstrap CIs, and the P-D contrast with its CI, for ideology
and vote choice, using the same leakage-free probe as the reported contrasts
(StandardScaler + PCA + logistic fit inside each fold), at all 16 probed layers.

    cd <SPIRIT>
    OMP_NUM_THREADS=4 uv run python layer_table.py \
        --states states/gemma27b_twitter \
        --gold data/ipsos_survey_data/ipsos_dataV2.csv \
        --out e2_results/gemma27b_twitter_std/layer_table.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_pipeline import TARGETS, oof_predict_raw, user_bootstrap_ci, paired_contrast, balanced_acc

ap = argparse.ArgumentParser()
ap.add_argument("--states", required=True); ap.add_argument("--gold", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--layers", type=int, default=16)
a = ap.parse_args()
from sklearn.model_selection import StratifiedKFold
conds = ["D", "P", "DP"]
raw = {c: np.load(Path(a.states) / f"{c}.npz")["states"].astype(np.float32) for c in conds}
case_ids = np.load(Path(a.states) / "D.npz")["case_ids"]
# same pooled, label-free rescaling as probe_pipeline (pooled over the conditions it loads: B, D, P, DP)
bpath = Path(a.states) / "B.npz"
pool = list(raw.values()) + ([np.load(bpath)["states"].astype(np.float32)] if bpath.exists() else [])
sd = np.concatenate(pool, 0).std(0, keepdims=True); sd[sd < 1e-6] = 1.0
del pool
for c in conds: raw[c] = raw[c] / sd
L = raw["D"].shape[1]
layers = sorted(set(np.linspace(2, L - 1, a.layers).astype(int)))
g = pd.read_csv(a.gold, low_memory=False)
g["case_id"] = g["CaseID"].astype(float).astype(int); g = g.set_index("case_id").reindex(case_ids)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows = []
for col in ["ppp10012", "candidate2020"]:
    name, kind, fn = TARGETS[col]
    yf = fn(g[col]); mask = yf.notna().values; y = yf[mask].values.astype(int)
    classes = np.unique(y); nc = len(classes); y0 = np.searchsorted(classes, y)
    for l in layers:
        preds = {}
        for c in conds:
            pred, _, _ = oof_predict_raw(raw[c][mask][:, l, :], y, cv, 100)
            p0 = np.searchsorted(classes, pred); preds[c] = p0
            lo, hi = user_bootstrap_ci(y0, p0, nc)
            rows.append({"target": name, "layer": int(l), "row": c, "value": round(balanced_acc(y, pred), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        for A, B in [("D", "P"), ("D", "DP"), ("P", "DP")]:
            d, lo, hi, p, eq = paired_contrast(y0, preds[A], preds[B], nc)
            rows.append({"target": name, "layer": int(l), "row": f"{B}-{A}", "value": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p": round(p, 4)})
        print(name, l, {c: round(balanced_acc(y, np.array([classes[i] for i in preds[c]])), 3) for c in conds}, flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False); print("wrote", a.out)
