"""Task 5: confound controls for the political-attitude decoding result.

Reviewer worry: persona representations decode ideology/vote only because persona
prompts are longer / richer text, not because they encode attitudes.

Controls:
  (1) Length-only probe. Decode each target from persona PROMPT TOKEN LENGTH alone
      (1 feature). If length is near chance while the representation is well above,
      length is not the driver.
  (2) Length-residualized probe. Regress each PCA feature on length, probe the
      residuals. If the political gap survives, it is not a length artifact.
  (3) Selectivity (already in main probe, summarized here): P decodes attitudes but
      not region/income, so it is not trivially "encoding everything."

    uv run python confound_controls.py --states states/gemma27b_twitter \
        --repo <SPIRIT> --gold .../ipsos_dataV2.csv \
        --persona-dir <gemma27b persona dir> --layer 20 --out <probe out dir>
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from probe_decode import SURVEY_TARGETS, TARGETS, _miss  # reuse target defs


def persona_lengths(persona_dir):
    """case_id -> character length of the persona narrative+profile (proxy for tokens)."""
    out = {}
    for d in glob.glob(str(Path(persona_dir) / "user_*")):
        f = Path(d) / "persona.json"
        if not f.exists():
            continue
        m = re.search(r"user_(\d+(?:\.\d+)?)", d)
        try:
            p = json.load(open(f))
        except Exception:
            continue
        txt = json.dumps(p.get("profile", "")) + str(p.get("narrative", ""))
        out[int(float(m.group(1)))] = len(txt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--persona-dir", required=True)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--pca", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score

    z = np.load(Path(args.states) / "P.npz")
    case_ids = z["case_ids"]
    H = z["states"].astype(np.float32)[:, args.layer, :]
    pdir = repo / args.persona_dir if not Path(args.persona_dir).is_absolute() else Path(args.persona_dir)
    lens = persona_lengths(pdir)
    length = np.array([lens.get(int(c), np.nan) for c in case_ids])

    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id").reindex(case_ids)

    # standardize + PCA the representation once
    Hs = StandardScaler().fit_transform(H)
    Z = PCA(min(args.pca, H.shape[0] - 1), random_state=0).fit_transform(Hs)
    # length-residualized features: remove the linear length component from each PCA dim
    lok = ~np.isnan(length)
    Lcol = length.copy(); Lcol[~lok] = np.nanmedian(length)
    Zres = Z - LinearRegression().fit(Lcol.reshape(-1, 1), Z).predict(Lcol.reshape(-1, 1))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def ba(X, y):
        pred = cross_val_predict(
            LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"),
            X, y, cv=cv)
        return balanced_accuracy_score(y, pred)

    targets = {**{v: t for v, t in SURVEY_TARGETS.items()},
               "PPREG4": ("region", "demo", lambda s: s.astype("Int64")),
               "PPINC7": ("income_hi", "demo", lambda s: (s >= 5).astype("Int64"))}

    rows = []
    for col, spec in targets.items():
        name = spec[0]; fn = spec[-1]
        if col not in g.columns:
            continue
        y_full = fn(g[col]); mask = (y_full.notna().values) & lok
        y = y_full[mask].values.astype(int)
        if len(np.unique(y)) < 2 or mask.sum() < 50:
            continue
        # length-only (1 feature)
        ba_len = ba(Lcol[mask].reshape(-1, 1), y)
        ba_rep = ba(Z[mask], y)
        ba_resid = ba(Zres[mask], y)
        # corr of length with the target (point-biserial-ish)
        corr = float(np.corrcoef(Lcol[mask], y)[0, 1])
        rows.append({"target": name, "n": int(mask.sum()),
                     "ba_length_only": round(ba_len, 3),
                     "ba_representation": round(ba_rep, 3),
                     "ba_length_residualized": round(ba_resid, 3),
                     "drop_after_residualizing": round(ba_rep - ba_resid, 3),
                     "corr_length_target": round(corr, 3)})
        print(f"{name:14s} n={mask.sum():4d}  length_only={ba_len:.3f}  "
              f"repr={ba_rep:.3f}  resid={ba_resid:.3f}  (drop {ba_rep-ba_resid:+.3f})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "confound_controls.csv", index=False)
    print(f"\nWrote {out}/confound_controls.csv")


if __name__ == "__main__":
    main()
