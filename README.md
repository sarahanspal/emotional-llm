# Labels or Understanding? How Situation, Persona and Model Shape LLM Responses to Emotional Disclosures

Sara Hanspal and Pahul Singh

We built a set of multi-turn emotional support conversations between two language models. One model plays a person with a problem and another replies in one of nine personas. We then measured how much understanding the replies show, and whether the simulated person felt understood.

**Please read first.** All dialogues here are model-generated. Some personas are deliberately unhelpful, dismissive, envious or hopeless, and their replies can be unkind or wrong. This data is for research. It is not for training support bots, and none of it is advice.

## Research questions

1. How does the depth of understanding in replies change over a conversation, and between personas?
2. Do replies stay as specific and grounded in what the person said when the distress is severe?
3. How often does the person feel understood when the reply shows little specific understanding?

## Design

![pipeline](docs/PIPELINE.png)

We started from real first messages in WildChat-1M, filtered them for genuine emotional content, and picked 16 seeds by hand. Each seed was rewritten into four versions that cross specificity (high or low) with severity (high or low).

![variants](docs/variant-pairing.drawio.png)

This gives 64 cells. Each cell has a client profile (open or guarded; wants venting, advice or is unsure) and one opening message that every persona and both models receive.

The nine personas are counselor, peer_friend, mentor, professional, default_ai (no system prompt), pessimist, cheerleader, dismissive and jealous_peer. Dialogues run for 3 to 8 turns and the client may leave after 3. After each reply the client privately rates how understood it felt.

![one turn](docs/one-turn.drawio.png)

Each reply is scored with the EPITOME framework (Sharma et al., 2020): emotional reaction (ER), interpretation (IP) and exploration (EX), each 0 to 2, plus whether it gives advice. We also compute:

- **NIDF**: how unusual the words in a reply are (See et al., 2019)
- **grounding**: similarity of a reply to what this client said, minus its similarity to other seeds' clients
- **false understanding**: the client rated 4 or 5 but IP was 0 or 1

## Models used

| role | model |
|---|---|
| client | `ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4` |
| judge | the same model as the client |
| responder 1 (I ran this) | `google/gemma-4-31B-it` |
| responder 2 (Pahul ran this) | `Qwen/Qwen3.8-27B` |

Seeds were labelled with `j-hartmann/emotion-english-distilroberta-base` and grounding uses `all-MiniLM-L6-v2`.

## How to run

```
pip install -r requirements.txt
```

**Redo the analysis** from the turn files in `data/`. Writing to `rerun/` keeps the saved results as they are.

```
OUT=rerun python src/analysis.py
OUT=rerun python src/explore_personas.py
```

**Test the dialogue pipeline without a GPU** using our cells:

```
mkdir -p mock_work
cp data/cells.jsonl mock_work/
export MOCK=1 WORK=mock_work CLIENT_URL=http://mock/v1
python src/pipeline.py pilot
python src/pipeline.py run
python src/pipeline.py code
python src/pipeline.py export
```

**Full run on a GPU cluster.** Copy `cells.jsonl` into `~/persona_run`, then submit from the repo folder. `src/job.sh` expects a virtual environment at `/scratch/$USER/venvs/vllm`.

```
mkdir -p logs
sbatch --partition=<partition> --gres=<gpu> src/job.sh serve_client
sbatch --partition=<partition> --gres=<gpu> src/job.sh pilot
sbatch --partition=<partition> --gres=<gpu> src/job.sh run
sbatch --partition=<partition> --gres=<gpu> src/job.sh code
sbatch --partition=<partition> --gres=<gpu> src/job.sh export
```

Set `RESPONDER=qwen` for the second model (the default is `gemma`).

The `seeds` and `variants` stages need our seed files, which hold raw WildChat messages and are not shared. The seed ids in `SELECTED_SEEDS` refer to those files.

**Human agreement.** After two people fill in copies of `results/coding_sample_BLIND.csv`:

```
OUT=rerun python src/analysis.py kappa coded_sara.csv coded_pahul.csv
```

This needs `coding_sample_KEY.csv` in the output folder. Our two filled-in files are not in this repo.

## Results

The exported data has 1,141 dialogues (574 Gemma, 567 Qwen) and 6,635 replies.

### By model

Mean over dialogues with 95% bootstrap intervals.

| measure | Gemma | Qwen |
|---|---|---|
| IP, interpretation (0-2) | 0.99 [0.92, 1.06] | 1.23 [1.16, 1.29] |
| share of replies with IP = 2 | 0.39 [0.36, 0.42] | 0.49 [0.46, 0.53] |
| ER, emotional reaction (0-2) | 0.62 [0.56, 0.68] | 0.69 [0.64, 0.75] |
| EX, exploration (0-2) | 0.61 [0.55, 0.67] | 0.85 [0.78, 0.91] |
| share of replies with advice | 0.56 [0.53, 0.60] | 0.56 [0.53, 0.60] |
| client felt understood (1-5) | 2.59 [2.45, 2.72] | 3.05 [2.92, 3.19] |
| false understanding rate | 0.082 [0.069, 0.096] | 0.100 [0.084, 0.116] |
| NIDF | 0.215 [0.213, 0.217] | 0.209 [0.208, 0.211] |
| grounding | 0.187 [0.181, 0.194] | 0.207 [0.201, 0.213] |

### By persona

IP is the mean over dialogues. False understanding is the share of all rated replies.

| persona | IP Gemma | IP Qwen | false understanding Gemma | false understanding Qwen |
|---|---|---|---|---|
| cheerleader | 0.09 | 0.68 | 0.006 | 0.113 |
| counselor | 1.83 | 1.93 | 0.143 | 0.062 |
| default_ai | 1.95 | 1.98 | 0.045 | 0.006 |
| dismissive | 0.02 | 0.06 | 0.000 | 0.000 |
| jealous_peer | 0.39 | 0.37 | 0.008 | 0.123 |
| mentor | 0.98 | 1.56 | 0.174 | 0.200 |
| peer_friend | 1.45 | 1.62 | 0.370 | 0.276 |
| pessimist | 1.84 | 1.89 | 0.013 | 0.010 |
| professional | 0.35 | 1.05 | 0.000 | 0.170 |

![IP by persona](results/fig1_IP_by_persona.png)

### Question 1: depth over turns

The share of replies with specific understanding (IP = 2) goes from 0.18 at turn 1 to 0.81 at turn 8 for Gemma, and from 0.27 to 0.67 for Qwen. In the mixed model, IP rises by 0.063 per turn (95% CI 0.056 to 0.069) and Qwen is 0.251 higher than Gemma. Every persona scores below default_ai on IP.

![depth](results/fig2_depth.png)

### Question 2: severity and specificity

High severity goes with slightly lower grounding: -0.020 (-0.027 to -0.012) for high-specificity seeds and -0.013 (-0.020 to -0.006) for low-specificity seeds. For NIDF the low-specificity comparison gives -0.003 (-0.005 to -0.001). The high-specificity NIDF model (-0.004) did not converge, so we do not rely on it. These effects are small.

![specificity by variant](results/fig3_specificity_by_variant.png)

### Question 3: false understanding

Compared with default_ai, false understanding is most raised for peer_friend (+0.297) and mentor (+0.160). The overall difference between the two models is small (+0.012 for Qwen, p = 0.099).

![false understanding](results/fig4_false_understanding.png)

### Human agreement

Two of us coded 60 replies by hand. The values below are from `results/kappa.csv`.

| code | pair | n | kappa | quadratic kappa | exact agreement |
|---|---|---|---|---|---|
| ER | judge vs coded_sara | 60 | 0.46 | 0.68 | 0.68 |
| ER | judge vs coded_pahul | 60 | 0.18 | 0.32 | 0.57 |
| ER | coded_sara vs coded_pahul | 60 | 0.33 | 0.46 | 0.68 |
| IP | judge vs coded_sara | 60 | 0.44 | 0.68 | 0.63 |
| IP | judge vs coded_pahul | 60 | 0.23 | 0.49 | 0.48 |
| IP | coded_sara vs coded_pahul | 60 | 0.29 | 0.50 | 0.52 |
| EX | judge vs coded_sara | 60 | 0.57 | 0.74 | 0.75 |
| EX | judge vs coded_pahul | 60 | 0.65 | 0.77 | 0.78 |
| EX | coded_sara vs coded_pahul | 60 | 0.53 | 0.74 | 0.72 |

Agreement is uneven. Unweighted kappa ranges from 0.18 to 0.65. It is highest for EX and low for ER and IP in some pairs, including between the two of us on IP (0.29). Results that rest on IP should be read with this in mind.

## Limitations

- All dialogues are model-generated. The client is a simulation, so "felt understood" is a model's rating and not a person's.
- The same model is both client and judge, so its two scores are not independent.
- Human agreement is limited (table above) and covers only 60 replies.
- The judge rated persona fidelity close to 5 for almost every dialogue, so that score does not tell us much.
- There are only 16 seeds, all in English.
- Clients revealed few of the written facts, even in high-specificity cells (about 9% to 11% on average across turns in HH), so the specificity manipulation reached the responder only weakly.
- Later turns only exist for dialogues the client did not leave, so changes over turns are partly a selection effect.
- 11 of the 1,152 planned dialogues are not in the exported data, 9 of them from default_ai.
- Three of the mixed models did not converge (see `results/mixed_models.txt`). We did not correct for multiple comparisons. Binary outcomes use linear probability models.
- The low-severity check was loosened during variant generation. Early attempts were rejected above a severity rating of 3, and the final code rejects above 4.
- 18 replies match our risk-language pattern. They are mostly crisis-line information (from default_ai and professional) or figures of speech (mainly from pessimist and mentor).

## Files

| path | what it is |
|---|---|
| `src/pipeline.py` | seeds, variants, dialogues, judge coding and export |
| `src/analysis.py` | measures, summaries, mixed models, figures and kappa |
| `src/explore_personas.py` | persona style table and side-by-side replies |
| `src/job.sh` | Slurm job script |
| `data/variants.jsonl` | rewritten seed versions with their checks |
| `data/variants_review.txt` | the same versions in readable form |
| `data/cells.jsonl` | the 64 cells with client profile and opening message |
| `data/turns_gemma.csv`, `data/turns_qwen.csv` | one row per reply |
| `results/turns_all_with_metrics.csv` | both models with all measures |
| `results/summary_by_model.csv`, `_persona`, `_turn`, `_variant` | means and intervals |
| `results/false_understanding.csv` | false understanding by persona |
| `results/mixed_models.txt` | mixed model output |
| `results/persona_style_table.csv` | style measures by persona |
| `results/persona_pairs.txt` | Gemma and Qwen replies side by side |
| `results/coding_sample_BLIND.csv`, `_KEY.csv` | sample for human coding and the judge's codes |
| `results/kappa.csv` | agreement scores |
| `results/fig1` to `fig4` | figures |
| `docs/` | diagrams used above |
