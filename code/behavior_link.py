"""Task 3: does representational decodability predict behavioral accuracy?

Hypothesis: for a survey item, users whose P (persona) representation more strongly
encodes their TRUE answer (higher OOF probability of the true class from the probe)
are more likely to be answered CORRECTLY by the persona-based survey pipeline.

This connects the representation finding (E2) to the behavioral survey-inference
gains (E1/POQ): the persona helps where the answer is encoded in its representation.

Inputs:
  - probe OOF files (true_class_proba per user) from probe_pipeline.py
  - per-user comparison.json from the gemma-27b persona experiment (behavioral match)

    uv run python behavior_link.py \
        --oof e2_results/gemma27b_twitter_std/probe/oof \
        --exp-dir <SPIRIT>/experiments/<persona run> \
        --condition P --out e2_results/gemma27b_twitter_std/probe
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# probe target name -> survey variable id used in comparison.json
TARGET_VAR = {
    "ideology": "ppp10012",
    "vote_choice": "candidate2020",
    "turnout": "vote2020",
    "health_good": "pph10001",
    "pol_interest": "ppp10035",
}


def load_behavior(exp_dir):
    """case_id -> {var: match_bool} from per-user comparison.json."""
    out = {}
    for f in glob.glob(str(Path(exp_dir) / "user_*" / "comparison.json")):
        m = re.search(r"user_(\d+(?:\.\d+)?)", f)
        cid = int(float(m.group(1)))
        c = json.load(open(f))
        out[cid] = {d["variable"]: bool(d["match"]) for d in c.get("question_details", [])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--condition", default="P")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out).expanduser()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    behavior = load_behavior(args.exp_dir)
    print(f"loaded behavior for {len(behavior)} users")

    rows, pooled = [], []
    for tname, var in TARGET_VAR.items():
        oof_f = Path(args.oof) / f"{tname}_{args.condition}.npz"
        if not oof_f.exists():
            continue
        z = np.load(oof_f)
        cids = z["case_ids"]; tp = z["true_class_proba"]
        x, yb, ids = [], [], []
        for cid, p in zip(cids, tp):
            mb = behavior.get(int(cid), {}).get(var)
            if mb is None:
                continue
            x.append(p); yb.append(int(mb)); ids.append(int(cid))
        x, yb, ids = np.array(x), np.array(yb), np.array(ids)
        if len(x) < 30 or len(set(yb)) < 2:
            continue
        # does decodability (x) predict behavioral correctness (yb)?
        auc = roc_auc_score(yb, x)
        lr = LogisticRegression().fit(x.reshape(-1, 1), yb)
        beta = float(lr.coef_[0, 0])
        # accuracy in top vs bottom decodability tercile
        q = np.quantile(x, [1/3, 2/3])
        lo_acc = yb[x <= q[0]].mean(); hi_acc = yb[x >= q[1]].mean()
        rows.append({"target": tname, "var": var, "n": len(x),
                     "behavioral_acc": round(yb.mean(), 3),
                     "auc_decod_predicts_correct": round(auc, 3),
                     "logit_beta": round(beta, 3),
                     "acc_low_tercile": round(lo_acc, 3),
                     "acc_high_tercile": round(hi_acc, 3),
                     "tercile_gap": round(hi_acc - lo_acc, 3)})
        for xi, yi, ci in zip(x, yb, ids):
            pooled.append({"target": tname, "decod": xi, "correct": yi, "cid": ci})
        print(f"{tname:14s} n={len(x):4d} behav_acc={yb.mean():.3f} "
              f"AUC={auc:.3f} tercile_gap={hi_acc-lo_acc:+.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "behavior_link.csv", index=False)
    # pooled across political items: AUC with bootstrap clustered OVER RESPONDENTS
    # (the same respondent contributes multiple item rows; resample respondents, not rows)
    pdf = pd.DataFrame(pooled)
    if len(pdf):
        pol = pdf[pdf.target.isin(["ideology", "vote_choice"])].copy()
        if len(pol) and pol.correct.nunique() > 1:
            auc = roc_auc_score(pol.correct, pol.decod)
            users = pol.cid.unique()
            by_user = {u: pol[pol.cid == u] for u in users}
            rng = np.random.default_rng(0); bo = []
            for _ in range(2000):
                samp = rng.choice(users, len(users), replace=True)
                d = pd.concat([by_user[u] for u in samp])
                if d.correct.nunique() > 1:
                    bo.append(roc_auc_score(d.correct, d.decod))
            lo, hi = np.percentile(bo, 2.5), np.percentile(bo, 97.5)
            print(f"\nPOLITICAL ITEMS pooled (respondent-clustered): AUC={auc:.3f} "
                  f"95% CI [{lo:.3f}, {hi:.3f}]")
            pd.DataFrame([{"set": "political_pooled", "auc": round(auc, 4),
                           "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                           "n_rows": len(pol), "n_users": int(len(users)),
                           "clustering": "respondent_bootstrap"}]).to_csv(
                out / "behavior_link_pooled.csv", index=False)
    print(f"\nWrote {out}/behavior_link.csv and behavior_link_pooled.csv")


if __name__ == "__main__":
    main()
