"""Study 1: extract per-layer hidden states for the B/D/P/DP conditions.

Question-free encoding: the prompt is the Reasoner system prompt + the profile
block exactly as the behavioral runs format it (src/reasoner.py), ending where
the survey questions would begin. We capture the hidden state of the last prompt
token at every layer.

Output: <out>/<condition>.npz with
    states   float32 [n_users, n_layers+1, hidden]
    case_ids int     [n_users]

    cd <SPIRIT> && uv run python \
        extract_hidden_states.py \
        --repo . --model google/gemma-3-27b-it \
        --persona-dir experiments/<persona run> \
        --gold data/ipsos_survey_data/ipsos_dataV2.csv \
        --conditions B D P --out states/gemma27b_twitter
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

GENDER = {1: "male", 2: "female"}
RACE = {1: "White (non-Hispanic)", 2: "Black (non-Hispanic)", 3: "Other (non-Hispanic)",
        4: "Hispanic", 5: "Two or more races (non-Hispanic)"}
INCOME = {1: "Less than $25,000", 2: "$25,000-$34,999", 3: "$35,000-$49,999",
          4: "$50,000-$74,999", 5: "$75,000-$99,999", 6: "$100,000-$149,999",
          7: "$150,000 or more"}
REGION = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}


def demographic_paragraph(row):
    """Mirror ablation.py's minimal demographic profile wording."""
    parts = []
    if pd.notna(row.get("PPAGE")):
        parts.append(f"{int(row['PPAGE'])} years old")
    if pd.notna(row.get("PPGENDER")):
        parts.append(GENDER.get(int(row["PPGENDER"]), "unknown"))
    if pd.notna(row.get("PPETHM")):
        parts.append(RACE.get(int(row["PPETHM"]), "unknown"))
    if pd.notna(row.get("PPINC7")):
        parts.append(f"household income: {INCOME.get(int(row['PPINC7']), 'unknown')}")
    if pd.notna(row.get("PPREG4")):
        parts.append(f"living in {REGION.get(int(row['PPREG4']), 'unknown')}")
    return "This person is " + ", ".join(parts) + "."


# Component keys for D3 steering vectors — must match ablation.py's component_map.
COMPONENT_KEY = {
    "big5": "personality_big5", "worldbeliefs": "primal_world_beliefs",
    "values": "values_and_identities", "experiences": "life_experiences",
    "opinions": "opinions_and_beliefs", "interaction": "interaction_style",
}


def profile_block(condition, persona, demo_para):
    """The Reasoner user-prompt prefix (src/reasoner.py), per condition.

    Conditions: B / D / P / DP, plus any COMPONENT_KEY name for D3 (a persona
    holding only that one component + meta).
    """
    if condition == "B":
        profile, narrative = {}, "No profile information is available."
    elif condition == "D":
        profile = {"demographics": {"description": demo_para}}
        narrative = demo_para
    elif condition == "P":
        profile, narrative = persona["profile"], persona["narrative"]
    elif condition == "DP":
        profile = dict(persona["profile"])
        profile["demographics"] = {"description": demo_para}
        narrative = demo_para + "\n\n" + persona["narrative"]
    elif condition in COMPONENT_KEY:
        key = COMPONENT_KEY[condition]
        full = persona["profile"]
        profile = {k: full[k] for k in (key, "meta") if k in full}
        # component-only: keep the JSON, suppress the full narrative (which leaks
        # every other component) so the vector isolates this component
        narrative = f"Only the {condition} aspect of this person is described above."
    else:
        raise ValueError(condition)
    return ("Here is the persona profile (JSON):\n"
            f"{json.dumps(profile, indent=2)}\n\n"
            "Here is the narrative description:\n"
            f"{narrative}\n\n"
            "Answer the following questions as the persona based STRICTLY on the "
            "provided profile information and infer the most likely responses.")


def load_personas(persona_dir):
    personas = {}
    for d in sorted(Path(persona_dir).glob("user_*")):
        f = d / "persona.json"
        if not f.exists():
            continue
        m = re.search(r"user_(\d+(?:\.\d+)?)", d.name)
        personas[int(float(m.group(1)))] = json.loads(f.read_text())
    if not personas:  # flat results.json layout
        for f in sorted(Path(persona_dir).glob("user_*_results.json")):
            m = re.search(r"user_(\d+(?:\.\d+)?)", f.name)
            payload = json.loads(f.read_text())
            if "profile" in payload and "narrative" in payload:
                personas[int(float(m.group(1)))] = {
                    "profile": payload["profile"], "narrative": payload["narrative"]}
    return personas


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", default="google/gemma-3-27b-it")
    ap.add_argument("--persona-dir", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--conditions", nargs="+", default=["B", "D", "P"],
                    choices=["B", "D", "P", "DP", "big5", "worldbeliefs",
                             "values", "experiences", "opinions", "interaction"])
    ap.add_argument("--num-users", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    sys.path.insert(0, str(repo))
    from src.reasoner import REASONER_SYSTEM_PROMPT

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(repo / args.gold if not Path(args.gold).expanduser().is_absolute()
                       else Path(args.gold).expanduser())
    idc = next(c for c in ["case_id", "caseid", "CaseID", "CASEID"] if c in gold.columns)
    gold["case_id"] = gold[idc].astype(float).astype(int)
    gold = gold.set_index("case_id")

    personas = load_personas(repo / args.persona_dir if not Path(args.persona_dir).is_absolute()
                             else Path(args.persona_dir))
    case_ids = sorted(set(personas) & set(gold.index))
    if args.num_users > 0:
        case_ids = case_ids[:args.num_users]
    print(f"{len(case_ids)} users with persona + gold demographics")

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        # e.g. Mistral ships no pad token; safe with left padding because the
        # last position (the one we read) is always a real token
        tok.pad_token = tok.eos_token
    load_kw = dict(dtype=torch.bfloat16, device_map="auto", output_hidden_states=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    except (ValueError, KeyError):
        # multimodal checkpoint (e.g. Gemma3ForConditionalGeneration): text-only
        # forward still returns per-layer hidden_states via the language model
        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kw)
    model.eval()

    for cond in args.conditions:
        dest = out / f"{cond}.npz"
        if dest.exists():
            print(f"{cond}: exists, skipping")
            continue
        prompts = []
        for cid in case_ids:
            block = profile_block(cond, personas[cid], demographic_paragraph(gold.loc[cid]))
            messages = [{"role": "system", "content": REASONER_SYSTEM_PROMPT},
                        {"role": "user", "content": block}]
            prompts.append(tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))

        all_states = []
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i:i + args.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=args.max_len).to(model.device)
            outp = model(**enc)
            # hidden_states: (L+1) x [B, T, d]; left padding -> last token is real
            hs = torch.stack(outp.hidden_states, dim=1)[:, :, -1, :]  # [B, L+1, d]
            # float32, NOT float16: Gemma has massive activations in upper layers
            # (>65504) that overflow fp16 to inf. bf16 compute range is fine; we
            # widen to fp32 for storage.
            all_states.append(hs.to(torch.float32).cpu().numpy())
            if (i // args.batch_size) % 20 == 0:
                print(f"  {cond}: {i + len(batch)}/{len(prompts)}")
        np.savez_compressed(dest, states=np.concatenate(all_states),
                            case_ids=np.array(case_ids))
        print(f"{cond}: wrote {dest}")


if __name__ == "__main__":
    main()
