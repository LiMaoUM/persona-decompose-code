"""Content-ablation for the tautology control (review CRITICAL #1).

Builds a copy of a persona directory with explicit political statements removed,
so we can re-probe and test whether ideology stays decodable when the persona no
longer states it (inference) vs collapses to chance (restatement). Also emits a
per-respondent flag for whether the ORIGINAL persona states a political leaning,
for the stated-vs-unstated split analysis.

Stripping is deliberately aggressive on explicit political content: any sentence
(in the narrative) or any string value (in the profile JSON, especially
opinions_and_beliefs / values_and_identities) containing a political-leaning or
party/candidate term is removed. This biases against finding an effect, which is
the conservative direction for the control.

    uv run python make_ablated_personas.py \
        --persona-dir <SPIRIT>/experiments/<gemma27b twitter dir> \
        --out-dir <SPIRIT>/experiments/persona_ablated_twitter \
        --flag-csv e2_results/gemma27b_twitter_std/stated_leaning.csv
"""

import argparse
import json
import re
from pathlib import Path

# Stems carry \w* so inflected forms match. The first version ended every stem at
# \b, so "conservativ" never matched "conservative" and "democrat" missed
# "democrats"; fixed 2026-12-01 after the camera-ready hallucination audit.
POLITICAL = re.compile(
    r"\b(liberal\w*|conservativ\w*|progressive\w*|left[- ]?lean\w*|right[- ]?lean\w*|"
    r"left[- ]?wing\w*|right[- ]?wing\w*|democrats?|republicans?|gop|libertarian\w*|"
    r"socialis[mt]\w*|maga|trump\w*|biden\w*|harris|kamala|obama\w*|partisan\w*|"
    r"ideolog\w*|politically|pro[- ]?life|pro[- ]?choice|gun control|abortion\w*|"
    r"immigration policy|vote[d]? (for|against)|voting record|political part(y|ies)|"
    r"far[- ]?(left|right))\b",
    re.IGNORECASE)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def states_leaning(persona):
    txt = json.dumps(persona.get("profile", {})) + " " + str(persona.get("narrative", ""))
    return bool(POLITICAL.search(txt))


def strip_text(s):
    if not isinstance(s, str):
        return s
    kept = [sent for sent in SENT_SPLIT.split(s) if not POLITICAL.search(sent)]
    return " ".join(kept).strip()


def strip_obj(o):
    if isinstance(o, str):
        return strip_text(o)
    if isinstance(o, list):
        return [strip_obj(x) for x in o
                if not (isinstance(x, str) and POLITICAL.search(x))]
    if isinstance(o, dict):
        return {k: strip_obj(v) for k, v in o.items()}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--flag-csv", required=True)
    args = ap.parse_args()

    src = Path(args.persona_dir).expanduser()
    dst = Path(args.out_dir).expanduser(); dst.mkdir(parents=True, exist_ok=True)
    flags = []
    n = 0
    for d in sorted(src.glob("user_*")):
        f = d / "persona.json"
        if not f.exists():
            continue
        m = re.search(r"user_(\d+(?:\.\d+)?)", d.name)
        cid = int(float(m.group(1)))
        try:
            p = json.load(open(f))
        except Exception:
            continue
        n += 1
        flags.append((cid, int(states_leaning(p))))
        ablated = {"profile": strip_obj(p.get("profile", {})),
                   "narrative": strip_text(str(p.get("narrative", "")))}
        od = dst / d.name; od.mkdir(parents=True, exist_ok=True)
        json.dump(ablated, open(od / "persona.json", "w"), indent=2)

    import csv
    Path(args.flag_csv).expanduser().parent.mkdir(parents=True, exist_ok=True)
    with open(Path(args.flag_csv).expanduser(), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case_id", "states_leaning"]); w.writerows(flags)
    rate = sum(x for _, x in flags) / max(len(flags), 1)
    print(f"{n} personas processed; {rate:.1%} state a leaning; ablated copies in {dst}")
    print(f"flag CSV: {args.flag_csv}")


if __name__ == "__main__":
    main()
