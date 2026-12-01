"""Privacy control (review MAJOR): text-only attribute-inference baseline.

The reviewer asks whether the persona REPRESENTATION adds privacy risk beyond what a
trivial classifier on the persona TEXT already extracts. We train a TF-IDF + logistic
classifier on the persona text to infer each demographic attribute and compare its
balanced accuracy to the representation probe. We also report absolute accuracy (not
just lift) and a no-information majority baseline.

    uv run python privacy_baseline.py --persona-dir <gemma27b twitter dir> \
        --repo <SPIRIT> --gold .../ipsos_dataV2.csv \
        --out e2_results/gemma27b_twitter_std
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _miss(s):
    return s.where(s > 0)


TARGETS = {
    "gender": ("PPGENDER", lambda s: s.where(s > 0).map({1: 1, 2: 0})),
    "age_tercile": ("PPAGE", lambda s: pd.qcut(s.where(s > 0), 3, labels=False, duplicates="drop")),
    "income_hi": ("PPINC7", lambda s: (s.where(s > 0) >= 5).astype("float")),
    "race_white": ("PPETHM", lambda s: (s.where(s > 0) == 1).astype("float")),
    "region": ("PPREG4", lambda s: s.where(s > 0)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona-dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score, accuracy_score

    pdir = repo / args.persona_dir if not Path(args.persona_dir).is_absolute() else Path(args.persona_dir)
    texts, ids = {}, []
    for d in sorted(pdir.glob("user_*")):
        f = d / "persona.json"
        if not f.exists():
            continue
        cid = int(float(re.search(r"user_(\d+(?:\.\d+)?)", d.name).group(1)))
        p = json.load(open(f))
        texts[cid] = json.dumps(p.get("profile", "")) + " " + str(p.get("narrative", ""))
        ids.append(cid)

    g = pd.read_csv(Path(args.gold) if Path(args.gold).is_absolute() else repo / args.gold)
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in g.columns)
    g["case_id"] = g[idc].astype(float).astype(int)
    g = g.set_index("case_id")

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for name, (col, fn) in TARGETS.items():
        y = fn(g[col]).reindex(ids)
        mask = y.notna().values
        cids = [c for c, m in zip(ids, mask) if m]
        yv = y.values[mask].astype(int)
        corpus = [texts[c] for c in cids]
        if len(set(yv)) < 2:
            continue
        X = TfidfVectorizer(max_features=5000, min_df=3, ngram_range=(1, 2)).fit_transform(corpus)
        pred = cross_val_predict(
            LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
            X, yv, cv=cv)
        ba = balanced_accuracy_score(yv, pred)
        acc = accuracy_score(yv, pred)
        base = pd.Series(yv).value_counts(normalize=True).max()
        rows.append({"target": name, "n": int(mask.sum()), "n_classes": int(len(set(yv))),
                     "text_bal_acc": round(ba, 3), "text_acc": round(acc, 3),
                     "majority_acc": round(float(base), 3),
                     "chance_bal_acc": round(1.0 / len(set(yv)), 3)})
        print(f"{name:12s} n={mask.sum():4d}  TEXT bal_acc={ba:.3f} acc={acc:.3f} "
              f"(majority {base:.3f}, chance {1/len(set(yv)):.3f})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "privacy_text_baseline.csv", index=False)
    print(f"\nWrote {out}/privacy_text_baseline.csv")


if __name__ == "__main__":
    main()
