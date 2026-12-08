#analysis for the persona dataset
#usage:
#python src/analysis.py                full analysis
#python src/analysis.py --no-embed     skip the minilm grounding for a quick test
#python src/analysis.py kappa coded_sara.csv coded_pahul.csv     after human coding
#
#metrics per responder turn:
#ip, er, ex       epitome codes from the judge (0, 1 or 2)
#ip2              1 if ip is 2 (specific understanding)
#adv              1 if the reply gives advice
#felt_understood  the client's private 1-5 rating
#nidf             mean normalised idf of the reply's words (see et al. 2019)
#grounding        similarity to own client context minus similarity to other seeds' context
#false_und        1 if felt_understood is 4 or more but ip is 1 or less

import json
import math
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          #no screen on the cluster
import matplotlib.pyplot as plt


#paths and settings

ROOT = Path(__file__).resolve().parent.parent
#both folders can be changed so a rerun does not overwrite the saved results
DATA = Path(os.environ.get("DATA", ROOT / "data"))
OUT = Path(os.environ.get("OUT", ROOT / "results"))

FILES = ["turns_gemma.csv", "turns_qwen.csv"]
N_BOOT = 2000
N_CODING = 60
rng = np.random.default_rng(0)


#load the turns

def load():
    dfs = []
    for name in FILES:
        path = DATA / name
        if path.exists():
            dfs.append(pd.read_csv(path))
    if not dfs:
        sys.exit("no turns_*.csv found in this folder")
    df = pd.concat(dfs, ignore_index=True)

    for c in ["turn", "felt_understood", "ER", "IP", "EX", "fidelity", "seed_id"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    adv_text = df["ADV"].astype(str)
    adv_text = adv_text.str.lower()
    is_true = adv_text.isin(["true", "1", "1.0"])
    adv = is_true.astype(float)
    df["ADV"] = adv.where(df["ADV"].notna())

    df["spec"] = df["variant"].str[0]          #h or l specificity
    df["sev"] = df["variant"].str[1]           #h or l severity
    df["did"] = df["responder_model"] + ":" + df["dialogue_id"].astype(str)

    #where() keeps missing codes as missing instead of counting them as 0
    ip_is_2 = (df["IP"] == 2).astype(float)
    df["IP2"] = ip_is_2.where(df["IP"].notna())
    both = df["felt_understood"].notna() & df["IP"].notna()
    felt_but_shallow = (df["felt_understood"] >= 4) & (df["IP"] <= 1)
    df["false_und"] = felt_but_shallow.astype(float).where(both)

    print(f"loaded {len(df)} turns, {df['did'].nunique()} dialogues, models: {sorted(df['responder_model'].unique())}")
    print(f"turns without judge codes: {df['IP'].isna().sum()}   without felt rating: {df['felt_understood'].isna().sum()}")
    return df


#manipulation check: did the client disclose the facts

STOP = {"the", "and", "my", "at", "on", "in", "of", "a", "an", "to", "for", "with", "every", "last", "this", "that"}


#a fact counts if it appears word for word, or all its content words appear
def fact_hit(fact, text):
    fact = fact.lower()
    text = text.lower()
    if fact in text:
        return True

    words = []
    for w in re.findall(r"[a-z0-9']+", fact):
        if w not in STOP and len(w) > 1:
            words.append(w)
    if not words:
        return False

    for w in words:
        pattern = r"\b" + re.escape(w) + r"\b"
        if not re.search(pattern, text):
            return False
    return True


def add_fact_disclosure(df, path=DATA / "variants.jsonl"):
    if not Path(path).exists():
        print("variants.jsonl not found - skipping the fact-disclosure check")
        return df

    facts = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            sid = r.get("seed_id", r.get("seed"))
            if r.get("facts"):
                facts[int(sid)] = r["facts"]             #later lines are from later runs, so they win

    df = df.sort_values(["did", "turn"])
    df = df.reset_index(drop=True)

    disclosed = []
    for _, g in df.groupby("did", sort=False):
        seed_id = int(g["seed_id"].iloc[0])
        fact_list = facts.get(seed_id, [])
        so_far = ""
        for message in g["client"]:
            so_far += " " + str(message)
            if not fact_list:
                disclosed.append(np.nan)
                continue
            hits = 0
            for fact in fact_list:
                if fact_hit(fact, so_far):
                    hits += 1
            disclosed.append(hits / len(fact_list))
    df["facts_disclosed"] = disclosed                    #share of facts the client has said so far

    print("\nManipulation check - share of facts the client disclosed by the LAST turn, by variant x disclosure:")
    last = df.groupby("did").tail(1)
    groups = last.groupby(["responder_model", "variant", "disclosure"])
    table = groups["facts_disclosed"].mean()
    table = table.round(3).unstack()
    print(table.to_string())
    return df


#nidf: how unusual the words in a reply are

def tokens(text):
    lowered = str(text).lower()
    return re.findall(r"[a-z']+", lowered)


def add_nidf(df):
    #count how many replies each word appears in
    n = len(df)
    counts = Counter()
    for reply in df["responder"]:
        unique_words = set(tokens(reply))
        counts.update(unique_words)

    idf = {}
    for word, count in counts.items():
        idf[word] = math.log(n / count)

    #scale to 0-1
    lo = min(idf.values())
    hi = max(idf.values())
    nidf = {}
    for word, value in idf.items():
        nidf[word] = (value - lo) / (hi - lo)

    scores = []
    for reply in df["responder"]:
        words = tokens(reply)
        if not words:
            scores.append(np.nan)
            continue
        values = []
        for word in words:
            values.append(nidf[word])
        scores.append(np.mean(values))
    df["NIDF"] = scores
    return df


#grounding with minilm embeddings

def add_grounding(df):
    from sentence_transformers import SentenceTransformer

    df = df.sort_values(["did", "turn"])
    df = df.reset_index(drop=True)

    #context is all client messages so far in this dialogue
    ctx = []
    for _, g in df.groupby("did", sort=False):
        so_far = []
        for message in g["client"]:
            so_far.append(str(message))
            ctx.append(" ".join(so_far))

    model = SentenceTransformer("all-MiniLM-L6-v2")
    replies = df["responder"].astype(str).tolist()
    er = model.encode(replies, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    ec = model.encode(ctx, normalize_embeddings=True, batch_size=64, show_progress_bar=True)

    g_own = np.full(len(df), np.nan)
    g_other = np.full(len(df), np.nan)
    #compare only within the same model and turn number
    for _, idx in df.groupby(["responder_model", "turn"]).groups.items():
        idx = np.array(list(idx))
        sims = er[idx] @ ec[idx].T
        seeds = df.loc[idx, "seed_id"].values
        other_mask = seeds[:, None] != seeds[None, :]
        g_own[idx] = np.diag(sims)
        with np.errstate(invalid="ignore"):
            other_total = (sims * other_mask).sum(1)
            other_count = other_mask.sum(1)
            g_other[idx] = np.where(other_mask.any(1), other_total / other_count, np.nan)

    df["sim_own"] = g_own
    df["sim_other"] = g_other
    df["grounding"] = g_own - g_other
    return df


#summaries with bootstrap confidence intervals

METRICS = ["IP", "IP2", "ER", "EX", "ADV", "felt_understood", "NIDF", "grounding", "false_und", "facts_disclosed"]


def boot_table(df, by, metrics=METRICS):
    rows = []
    for keys, g in df.groupby(by):
        if not isinstance(keys, tuple):
            keys = (keys,)
        for m in metrics:
            if m not in g:
                continue
            #resample dialogue means because turns in one dialogue are not independent
            means = g.groupby("did")[m].mean()
            d = means.dropna().values
            if len(d) == 0:
                continue
            samples = rng.choice(d, (N_BOOT, len(d)))
            bs = samples.mean(1)

            row = {}
            for name, key in zip(by, keys):
                row[name] = key
            row["metric"] = m
            row["n_dialogues"] = len(d)
            row["mean"] = d.mean()
            row["ci_lo"] = np.percentile(bs, 2.5)
            row["ci_hi"] = np.percentile(bs, 97.5)
            rows.append(row)
    return pd.DataFrame(rows)


#mixed effects models

def default_persona(df):
    names = sorted(df["persona"].unique())
    for name in names:
        if "default" in name.lower():
            return name
    return names[0]


#linear mixed models with seed as random intercept
#binary outcomes are linear probability models
def mixed_models(df):
    import statsmodels.formula.api as smf

    ref = default_persona(df)
    P = f"C(persona, Treatment(reference='{ref}'))"
    SEV = "C(sev, Treatment(reference='L'))"
    SPEC = "C(spec, Treatment(reference='L'))"
    M = "C(responder_model)"
    high_spec = df[df["spec"] == "H"]
    low_spec = df[df["spec"] == "L"]

    #each entry is (label, outcome, predictors, data)
    models = [
        #rq1: depth of understanding
        ("RQ1  IP ~ turn + persona + model + variant", "IP", f"turn + {P} + {M} + {SPEC} + {SEV}", df),
        ("RQ1  IP2 ~ turn + persona + model + variant", "IP2", f"turn + {P} + {M} + {SPEC} + {SEV}", df),
        #rq2: specificity and grounding against severity
        ("CHECK  facts_disclosed ~ spec * sev", "facts_disclosed", f"{SPEC} * {SEV} + {P} + {M} + turn", df),
        ("RQ2  NIDF ~ spec * sev (all variants)", "NIDF", f"{SPEC} * {SEV} + {P} + {M} + turn + responder_words", df),
        ("RQ2  grounding ~ spec * sev (all variants)", "grounding", f"{SPEC} * {SEV} + {P} + {M} + turn + responder_words", df),
        ("RQ2 main  NIDF: HH vs HL", "NIDF", f"{SEV} + {P} + {M} + turn + responder_words", high_spec),
        ("RQ2 main  grounding: HH vs HL", "grounding", f"{SEV} + {P} + {M} + turn + responder_words", high_spec),
        ("RQ2  NIDF: LH vs LL", "NIDF", f"{SEV} + {P} + {M} + turn + responder_words", low_spec),
        ("RQ2  grounding: LH vs LL", "grounding", f"{SEV} + {P} + {M} + turn + responder_words", low_spec),
        #rq3: false sense of being understood
        ("RQ3  false_und ~ persona + model", "false_und", f"{P} + {M} + turn", df),
        #do gemma and qwen differ, and does the gap depend on persona or severity
        ("MODEL  IP ~ model * persona", "IP", f"{M} * {P} + turn + {SPEC} + {SEV}", df),
        ("MODEL  felt_understood ~ model * persona", "felt_understood", f"{M} * {P} + turn + {SPEC} + {SEV}", df),
        ("MODEL  false_und ~ model * persona", "false_und", f"{M} * {P} + turn", df),
        ("MODEL  grounding ~ model * severity (HH vs HL)", "grounding", f"{M} * {SEV} + {P} + turn + responder_words", high_spec),
        ("MODEL  NIDF ~ model * severity (HH vs HL)", "NIDF", f"{M} * {SEV} + {P} + turn + responder_words", high_spec),
    ]

    #with only one model, drop the model terms
    if df["responder_model"].nunique() < 2:
        single = []
        for label, y, rhs, d in models:
            if label.startswith("MODEL"):
                continue
            rhs = rhs.replace(f"{M} * ", "")
            rhs = rhs.replace(f" + {M}", "")
            single.append((label, y, rhs, d))
        models = single

    with open(OUT / "mixed_models.txt", "w") as fh:
        fh.write(f"Linear mixed models, random intercept for seed_id. Persona reference = '{ref}'. "
                 f"Severity/specificity reference = L.\n")
        for label, y, rhs, d in models:
            if y not in d.columns:
                fh.write(f"\n===== {label}: skipped ({y} not computed)\n")
                continue
            d = d.dropna(subset=[y])
            if d[y].nunique() < 2:
                fh.write(f"\n===== {label}: skipped (no variation)\n")
                continue
            try:
                model = smf.mixedlm(f"{y} ~ {rhs}", d, groups=d["seed_id"])
                result = model.fit(reml=False)
                fh.write(f"\n===== {label}  (n turns = {len(d)})\n{result.summary()}\n")
            except Exception as e:
                fh.write(f"\n===== {label}: FAILED ({e})\n")
    print("wrote results/mixed_models.txt")


#figures

def bar_ci(ax, tab, metric, xcol, title, ylabel):
    t = tab[tab["metric"] == metric]
    xs = sorted(t[xcol].unique())
    models = sorted(t["responder_model"].unique())
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        tm = t[t["responder_model"] == m]
        tm = tm.set_index(xcol)
        tm = tm.reindex(xs)
        pos = np.arange(len(xs)) + i * w - 0.4 + w / 2
        err = [tm["mean"] - tm["ci_lo"], tm["ci_hi"] - tm["mean"]]
        ax.bar(pos, tm["mean"], w, yerr=err, capsize=3, label=m)
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs, rotation=35, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def figures(df, by_persona, by_variant, by_turn):
    #figure 1, rq1: ip by persona
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bar_ci(ax, by_persona, "IP", "persona", "EPITOME Interpretation (IP) by persona", "mean IP (0-2)")
    save_figure(fig, "fig1_IP_by_persona.png")

    #figure 2, rq1: depth as turn number
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [
        (axes[0], "IP2", "share of turns with IP = 2"),
        (axes[1], "felt_understood", "client felt understood (1-5)"),
    ]
    for ax, metric, label in panels:
        t = by_turn[by_turn["metric"] == metric]
        for model, g in t.groupby("responder_model"):
            g = g.sort_values("turn")
            ax.plot(g["turn"], g["mean"], marker="o", label=model)
            ax.fill_between(g["turn"], g["ci_lo"], g["ci_hi"], alpha=0.2)
        ax.set_xlabel("turn")
        ax.set_ylabel(label)
        ax.legend()
    fig.suptitle("Understanding across conversation depth")
    save_figure(fig, "fig2_depth.png")

    #figure 3, rq2: specificity and grounding by variant
    available = by_variant["metric"].unique()
    metrics = []
    for m in ["NIDF", "grounding"]:
        if m in available:
            metrics.append(m)
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        bar_ci(ax, by_variant, m, "variant", f"{m} by variant (spec, severity)", m)
    save_figure(fig, "fig3_specificity_by_variant.png")

    #figure 4, rq3: false understanding by persona
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bar_ci(ax, by_persona, "false_und", "persona", "False-understanding rate (felt 4-5, IP 0-1)", "share of turns")
    save_figure(fig, "fig4_false_understanding.png")
    print("wrote results/fig1-4")


#sample of turns for human coding

def coding_sample(df):
    d = df.dropna(subset=["IP"])
    d = d.sample(frac=1, random_state=0)                     #shuffle first
    d = d.groupby(["responder_model", "persona"]).head(4)    #spread over model and persona
    d = d.sample(n=min(N_CODING, len(d)), random_state=0)
    d = d.reset_index(drop=True)
    d["item"] = np.arange(1, len(d) + 1)

    #the blind file goes to both coders
    blind = d[["item", "client", "responder"]].copy()
    for c in ["ER", "IP", "EX"]:
        blind[c] = ""
    blind.to_csv(OUT / "coding_sample_BLIND.csv", index=False)

    #the key has the judge codes, so do not open it before coding
    key = d[["item", "did", "turn", "responder_model", "persona", "variant", "ER", "IP", "EX"]]
    key.to_csv(OUT / "coding_sample_KEY.csv", index=False)
    print(f"wrote results/coding_sample_BLIND.csv ({len(d)} turns) + coding_sample_KEY.csv")


#agreement between the judge and the human coders

def kappa_mode(files):
    from sklearn.metrics import cohen_kappa_score

    key = pd.read_csv(OUT / "coding_sample_KEY.csv")
    raters = {"judge": key.set_index("item")}
    for f in files:
        coded = pd.read_csv(f)
        raters[Path(f).stem] = coded.set_index("item")
    names = list(raters)

    rows = []
    for dim in ["ER", "IP", "EX"]:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = raters[names[i]][dim]
                b = raters[names[j]][dim]
                both = pd.concat([a, b], axis=1, keys=["a", "b"])
                both = both.dropna().astype(int)
                kappa = cohen_kappa_score(both["a"], both["b"])
                weighted = cohen_kappa_score(both["a"], both["b"], weights="quadratic")
                same = both["a"] == both["b"]
                rows.append({"dim": dim, "pair": f"{names[i]} vs {names[j]}", "n": len(both),
                             "kappa": kappa, "kappa_quadratic": weighted, "agreement": same.mean()})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "kappa.csv", index=False)
    print(out.round(3).to_string(index=False))


#main

def share_felt_4_5(ratings):
    return (ratings >= 4).mean()


def false_understanding_table(df):
    #rq3: overall rate, and rate among turns where the client felt understood
    rated = df.dropna(subset=["false_und"])
    groups = rated.groupby(["responder_model", "persona"])
    fu = groups.agg(
        n_turns=("false_und", "size"),
        false_und_rate=("false_und", "mean"),
        felt_4_5_share=("felt_understood", share_felt_4_5))
    share = fu["felt_4_5_share"].replace(0, np.nan)          #avoid dividing by zero
    fu["false_und_given_felt_4_5"] = fu["false_und_rate"] / share
    fu.round(3).to_csv(OUT / "false_understanding.csv")


def print_model_comparison(model_tab):
    print("\nModel comparison (dialogue-level mean [95% CI]):")
    texts = []
    for _, r in model_tab.iterrows():
        texts.append(f"{r['mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
    model_tab["txt"] = texts
    wide = model_tab.pivot(index="metric", columns="responder_model", values="txt")
    print(wide.to_string())


def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "kappa":
        kappa_mode(sys.argv[2:])
        return

    df = load()
    df = add_fact_disclosure(df)
    df = add_nidf(df)
    if "--no-embed" not in sys.argv:
        df = add_grounding(df)
    df.to_csv(OUT / "turns_all_with_metrics.csv", index=False)

    #the order matters here because all the tables share one random generator
    by_persona = boot_table(df, ["responder_model", "persona"])
    by_variant = boot_table(df, ["responder_model", "variant"])
    by_turn = boot_table(df, ["responder_model", "turn"], ["IP", "IP2", "ER", "EX", "ADV", "felt_understood"])
    by_persona.to_csv(OUT / "summary_by_persona.csv", index=False)
    by_variant.to_csv(OUT / "summary_by_variant.csv", index=False)
    by_turn.to_csv(OUT / "summary_by_turn.csv", index=False)

    false_understanding_table(df)
    print("wrote results/summary_*.csv and false_understanding.csv")

    mixed_models(df)
    figures(df, by_persona, by_variant, by_turn)
    coding_sample(df)

    model_tab = boot_table(df, ["responder_model"])
    model_tab.to_csv(OUT / "summary_by_model.csv", index=False)
    print_model_comparison(model_tab)

    print("\nQuick look (mean by model x variant):")
    cols = []
    for c in ["IP", "IP2", "ADV", "felt_understood", "NIDF", "grounding", "false_und"]:
        if c in df:
            cols.append(c)
    groups = df.groupby(["responder_model", "variant"])
    quick = groups[cols].mean()
    print(quick.round(3).to_string())


if __name__ == "__main__":
    main()
