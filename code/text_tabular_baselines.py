"""AAAI 2027 rebuttal analyses (reviewers gAEv W2, sSWD W4/F4, BpxV W1/W2/W3/F1/F2).

(A) Text-only baseline: TF-IDF + balanced logistic regression on the persona text
    (profile JSON + narrative, the same text the P prompt carries) for the five survey
    items, 5-fold OOF balanced accuracy with a respondent bootstrap CI; also within the
    unstated-leaning subgroup.
(B) Tabular baseline: the five gold demographics the D prompt states (age, gender, race,
    income, region) -> survey items, logistic regression and gradient boosting.
(C) Combined text + tabular baseline (the DP analogue).
(D) Paired contrasts probe minus baseline on the same respondents (cluster bootstrap CI,
    paired permutation p), using the stored OOF probe predictions at the comparison layer.
(E) Behavioral link controlled for stated leaning: pooled political AUC within the stated
    and unstated subgroups, a stratified AUC, and a logistic model correct ~ decod + stated.

    cd <SPIRIT>
    uv run python rebuttal_baselines.py \
        --persona-dir experiments/<persona run> \
        --gold data/ipsos_survey_data/ipsos_dataV2.csv \
        --probe e2_results/gemma27b_twitter_std/probe \
        --flag e2_results/gemma27b_twitter_std/stated_leaning.csv \
        --out e2_results/gemma27b_twitter_std/rebuttal
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd

def _miss(s):
    return s.where(s > 0)

SURVEY = {  # probe target name -> (gold column, binarizer, comparison.json variable)
    "ideology": ("ppp10012", lambda s: pd.Series(np.where(_miss(s) < 4, 1, np.where(_miss(s) > 4, 0, np.nan)), index=s.index), "ppp10012"),
    "vote_choice": ("candidate2020", lambda s: _miss(s).map({1: 1, 2: 0}), "candidate2020"),
    "turnout": ("vote2020", lambda s: _miss(s).map({1: 1, 2: 0}), "vote2020"),
    "health_good": ("pph10001", lambda s: (_miss(s) <= 2).astype(float).where(_miss(s).notna()), "pph10001"),
    "pol_interest": ("ppp10035", lambda s: (_miss(s) <= 2).astype(float).where(_miss(s).notna()), "ppp10035"),
}
DEMO = ["PPAGE", "PPGENDER", "PPETHM", "PPINC7", "PPREG4"]

def bal_acc(y, p):
    """Fast balanced accuracy for integer labels (mean per-class recall)."""
    cl = np.unique(y)
    return float(np.mean([(p[y == c] == c).mean() for c in cl]))

def boot_ci(y, p, rng, B=2000):
    n = len(y); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2: continue
        vals.append(bal_acc(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])

def paired(y, pa, pb, rng, B=2000):
    """diff = ba(pb) - ba(pa) with respondent bootstrap CI and sign-flip permutation p."""
    n = len(y); d0 = bal_acc(y, pb) - bal_acc(y, pa); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2: continue
        vals.append(bal_acc(y[i], pb[i]) - bal_acc(y[i], pa[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    cnt = 0
    for _ in range(B):
        sw = rng.random(n) < 0.5
        qa = np.where(sw, pb, pa); qb = np.where(sw, pa, pb)
        if abs(bal_acc(y, qb) - bal_acc(y, qa)) >= abs(d0): cnt += 1
    return d0, lo, hi, (cnt + 1) / (B + 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona-dir", required=True); ap.add_argument("--gold", required=True)
    ap.add_argument("--probe", required=True); ap.add_argument("--flag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.metrics import roc_auc_score
    from scipy.sparse import hstack, csr_matrix
    rng = np.random.default_rng(0)

    texts = {}
    for d in sorted(Path(a.persona_dir).expanduser().glob("user_*")):
        f = d / "persona.json"
        if not f.exists(): continue
        cid = int(float(re.search(r"user_(\d+(?:\.\d+)?)", d.name).group(1)))
        p = json.load(open(f))
        texts[cid] = json.dumps(p.get("profile", "")) + " " + str(p.get("narrative", ""))
    g = pd.read_csv(Path(a.gold).expanduser(), low_memory=False)
    g["case_id"] = g["CaseID"].astype(float).astype(int); g = g.set_index("case_id")
    flag = pd.read_csv(a.flag).set_index("case_id").states_leaning
    behav = {}
    for f in glob.glob(str(Path(a.persona_dir).expanduser() / "user_*" / "comparison.json")):
        cid = int(float(re.search(r"user_(\d+(?:\.\d+)?)", f).group(1)))
        c = json.load(open(f))
        behav[cid] = {d["variable"]: bool(d["match"]) for d in c.get("question_details", [])}

    rows, contrasts = [], []
    for name, (col, fn, var) in SURVEY.items():
        z = np.load(Path(a.probe).expanduser() / "oof" / f"{name}_P.npz")
        zD = np.load(Path(a.probe).expanduser() / "oof" / f"{name}_D.npz")
        zDP = Path(a.probe).expanduser() / "oof" / f"{name}_DP.npz"
        zDP = np.load(zDP) if zDP.exists() else None
        cids = z["case_ids"].astype(int); y = z["y0"].astype(int)
        assert (zD["case_ids"].astype(int) == cids).all()
        # sanity: y matches the gold binarizer
        yy = fn(g.loc[cids, col]).values
        assert np.nanmax(np.abs(yy - y)) == 0, name
        ok = np.array([c in texts for c in cids]); cids, y = cids[ok], y[ok]
        pP, pD = z["pred0"][ok].astype(int), zD["pred0"][ok].astype(int)
        pDP = zDP["pred0"][ok].astype(int) if zDP is not None else None
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        corpus = [texts[c] for c in cids]
        Xt_all = TfidfVectorizer(max_features=5000, min_df=3, ngram_range=(1, 2))
        gd = g.loc[cids, DEMO].copy()
        for c in DEMO: gd[c] = gd[c].where(gd[c] > 0)
        age = gd[["PPAGE"]].fillna(gd.PPAGE.median()).values.astype(float)
        cat = gd[["PPGENDER", "PPETHM", "PPINC7", "PPREG4"]].fillna(-1).astype(int).values
        preds = {k: np.zeros(len(y), int) for k in ["text", "tab_lr", "tab_gb", "text_tab"]}
        for tr, te in cv.split(np.zeros(len(y)), y):
            vec = Xt_all.fit(corpus[i] for i in tr)
            Xtr = vec.transform([corpus[i] for i in tr]); Xte = vec.transform([corpus[i] for i in te])
            lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Xtr, y[tr])
            preds["text"][te] = lr.predict(Xte)
            oh = OneHotEncoder(handle_unknown="ignore").fit(cat[tr]); sc = StandardScaler().fit(age[tr])
            Ttr = hstack([csr_matrix(sc.transform(age[tr])), oh.transform(cat[tr])]).tocsr()
            Tte = hstack([csr_matrix(sc.transform(age[te])), oh.transform(cat[te])]).tocsr()
            preds["tab_lr"][te] = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Ttr, y[tr]).predict(Tte)
            Gtr = np.hstack([age[tr], cat[tr]]); Gte = np.hstack([age[te], cat[te]])
            gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, categorical_features=[False, True, True, True, True],
                                                class_weight="balanced", random_state=0).fit(Gtr, y[tr])
            preds["tab_gb"][te] = gb.predict(Gte)
            preds["text_tab"][te] = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(hstack([Xtr, Ttr]).tocsr(), y[tr]).predict(hstack([Xte, Tte]).tocsr())
        allp = {"probe_D": pD, "probe_P": pP, **preds}
        if pDP is not None: allp["probe_DP"] = pDP
        for k, p in allp.items():
            lo, hi = boot_ci(y, p, rng)
            rows.append({"target": name, "n": len(y), "model": k, "bal_acc": round(bal_acc(y, p), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        # unstated subgroup, text baseline and probes
        fl = flag.reindex(cids).values
        for sub, lab in [(fl == 0, "unstated"), (fl == 1, "stated")]:
            for k in ["probe_D", "probe_P", "text", "tab_lr"]:
                if len(set(y[sub])) < 2: continue
                lo, hi = boot_ci(y[sub], allp[k][sub], rng)
                rows.append({"target": name, "n": int(sub.sum()), "model": f"{k}[{lab}]", "bal_acc": round(bal_acc(y[sub], allp[k][sub]), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        for (x1, x2) in [("text", "probe_P"), ("tab_lr", "probe_D"), ("tab_gb", "probe_D"), ("text", "tab_lr"), ("probe_P", "probe_D"), ("text_tab", "text")]:
            d0, lo, hi, p = paired(y, allp[x1], allp[x2], rng)
            contrasts.append({"target": name, "n": len(y), "contrast": f"{x2} - {x1}", "diff": round(d0, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "p_perm": round(p, 4)})
        print(name, {k: round(bal_acc(y, p), 3) for k, p in allp.items()})
    pd.DataFrame(rows).to_csv(out / "baselines.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "baseline_contrasts.csv", index=False)

    # (E) behavioral link controlled for stated leaning, pooled political items
    pooled = []
    for name in ["ideology", "vote_choice"]:
        z = np.load(Path(a.probe).expanduser() / "oof" / f"{name}_P.npz")
        for cid, tp in zip(z["case_ids"].astype(int), z["true_class_proba"]):
            mb = behav.get(cid, {}).get(SURVEY[name][2])
            if mb is None or cid not in flag.index: continue
            pooled.append({"target": name, "cid": cid, "decod": float(tp), "correct": int(mb), "stated": int(flag[cid])})
    pol = pd.DataFrame(pooled)
    def auc_strat(d):
        parts = [(roc_auc_score(s.correct, s.decod), len(s)) for _, s in d.groupby("stated") if s.correct.nunique() > 1]
        return sum(a * n for a, n in parts) / sum(n for _, n in parts)
    def fit_beta(d):
        import statsmodels.api as sm
        X = sm.add_constant(d[["decod", "stated"]].astype(float)); return sm.Logit(d.correct, X).fit(disp=0).params["decod"]
    users = pol.cid.unique(); by_user = {u: pol[pol.cid == u] for u in users}
    stats = {"all": lambda d: roc_auc_score(d.correct, d.decod),
             "unstated": lambda d: roc_auc_score(d[d.stated == 0].correct, d[d.stated == 0].decod),
             "stated": lambda d: roc_auc_score(d[d.stated == 1].correct, d[d.stated == 1].decod),
             "stratified": auc_strat}
    erows = []
    for k, f in stats.items():
        v0 = f(pol); bo = []
        for _ in range(2000):
            samp = rng.choice(users, len(users), replace=True)
            d = pd.concat([by_user[u] for u in samp])
            try: bo.append(f(d))
            except ValueError: pass
        erows.append({"set": k, "auc": round(v0, 3), "ci_lo": round(np.percentile(bo, 2.5), 3), "ci_hi": round(np.percentile(bo, 97.5), 3),
                      "n_rows": int(len(pol) if k in ("all", "stratified") else (pol.stated == (k == "stated")).sum()),
                      "behav_acc": round(float(pol.correct.mean() if k in ("all", "stratified") else pol[pol.stated == (k == "stated")].correct.mean()), 3)})
    try:
        b0 = fit_beta(pol); bo = []
        for _ in range(500):
            samp = rng.choice(users, len(users), replace=True); bo.append(fit_beta(pd.concat([by_user[u] for u in samp])))
        erows.append({"set": "logit_decod_given_stated", "auc": round(b0, 3), "ci_lo": round(np.percentile(bo, 2.5), 3), "ci_hi": round(np.percentile(bo, 97.5), 3), "n_rows": len(pol), "behav_acc": np.nan})
    except Exception as e:
        print("logit skipped:", e)
    pd.DataFrame(erows).to_csv(out / "behavior_link_controlled.csv", index=False)
    print(pd.DataFrame(erows).to_string(index=False))
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
