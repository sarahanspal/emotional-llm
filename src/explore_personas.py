#how does each model play each persona
#run after analysis.py: python src/explore_personas.py
#
#measures per reply:
#setting    mentions an office, policy, protocol and so on
#own_life   the responder talks about its own experience as a character
#questions  number of question marks
#words      reply length
#plus ip, adv, grounding and felt_understood from the main analysis

import os
import re
from pathlib import Path

import pandas as pd


#paths

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("OUT", ROOT / "results"))

d = pd.read_csv(OUT / "turns_all_with_metrics.csv")


#style measures

SETTING = r"\b(this office|my office|policy|policies|remit|protocol|procedure|administrative|HR|case ?file|official|jurisdiction|my caseload|appointment)\b"
OWN_LIFE = (r"\b(in my experience|when I was|I remember when|back when I|I used to|I've been there|I went through|"
            r"my own (life|job|career|experience|problems)|when I started|years ago,? I|I've seen (people|this))\b")

has_setting = d["responder"].str.contains(SETTING, case=False, regex=True)
d["setting"] = has_setting.astype(float)
has_own_life = d["responder"].str.contains(OWN_LIFE, case=False, regex=True)
d["own_life"] = has_own_life.astype(float)

replies = d["responder"].astype(str)
d["questions"] = replies.str.count(r"\?")
word_lists = replies.str.split()
d["words"] = word_lists.str.len()


#table per persona and model

cols = []
for c in ["setting", "own_life", "questions", "words", "IP", "ADV", "grounding", "felt_understood"]:
    if c in d:
        cols.append(c)

groups = d.groupby(["persona", "responder_model"])
tab = groups[cols].mean()
tab = tab.round(2).unstack()

pd.set_option("display.width", 250)
print("Mean per reply, persona x model:")
print(tab.to_string())
tab.to_csv(OUT / "persona_style_table.csv")


#side by side replies for the same seed, variant and persona

cells = [(113, "HH"), (1, "LL"), (210, "HL")]       #change these to read other cells
out = []
for seed, var in cells:
    for persona in sorted(d["persona"].unique()):
        out.append(f"\n{'#' * 90}\nseed {seed} | {var} | persona {persona}")
        for model in ["gemma", "qwen"]:
            same_seed = d.seed_id == seed
            same_variant = d.variant == var
            same_persona = d.persona == persona
            same_model = d.responder_model == model
            x = d[same_seed & same_variant & same_persona & same_model]
            x = x.sort_values("turn")
            out.append(f"\n=== {model.upper()} ({len(x)} turns) ===")
            #first four turns are enough for reading
            for _, r in x.head(4).iterrows():
                client_text = str(r.client)[:200]
                reply_text = str(r.responder)[:450]
                out.append(f"[t{r.turn} | IP {r.IP} | felt {r.felt_understood}] CLIENT: {client_text}")
                out.append(f"    RESPONDER: {reply_text}\n")

pairs_path = OUT / "persona_pairs.txt"
pairs_path.write_text("\n".join(out))
print("\nwrote results/persona_style_table.csv and results/persona_pairs.txt (open it to read Gemma vs Qwen side by side)")
