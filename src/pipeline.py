#!/usr/bin/env python3
#persona x situation dataset pipeline (plaksha hpc)
#run one stage at a time in this order:
#seeds, variants, serve_client, pilot, run, code, export (status shows progress)
#every stage saves as it goes, so rerunning after a crash skips finished work
#set the mock variable to 1 to test without a gpu

import argparse
import asyncio
import collections
import csv
import itertools
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


#settings

#pahul only changes this to "qwen"
RESPONDER = os.environ.get("RESPONDER", "gemma")   #"gemma" (sara) or "qwen" (pahul)

MODELS = {
    "client": "ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4",  #client and judge, same for both runs
    "gemma":  "google/gemma-4-31B-it",
    "qwen":   "Qwen/Qwen3.8-27B",
}
SELECTED_SEEDS = [1, 107, 109, 113, 206, 4, 103, 119, 210, 117, 120, 218, 101, 114, 205, 217]

#small files go in home because it is backed up
WORK = Path(os.environ.get("WORK", Path.home() / "persona_run"))
MOCK = os.environ.get("MOCK") == "1"

#seed extraction filters
EXTRACT_TARGET = {"sadness": 12, "fear": 12, "anger": 12}
MAX_ROWS_SCANNED = 2_000_000
MAX_EXTRACT_MINUTES = 45
MIN_WORDS = 30
MIN_PRONOUNS = 4
MIN_SCORE = 0.6
NEW_ID_START = 201

#dialogue settings
VARIANTS = ["HH", "LH", "HL", "LL"]          #first letter is specificity, second is severity
MIN_TURNS = 3                                #client may leave after this many exchanges
MAX_TURNS = 8
TEMP_DIALOGUE = 1.0
TOP_P = 0.95
CONCURRENCY = 64                             #requests in flight per server
MAX_TRIES = 6                                #variant regeneration attempts
MIN_SEEDS_OK = 10                            #stop if fewer seeds pass the variant checks

#each model runs on its own 48 gb rtx slice because students cannot use the h200s
#the client server runs in its own job and the other jobs connect to it
UTIL = 0.92
MAX_LEN = 8192
FP8 = ["--kv-cache-dtype", "fp8"]                      #halves kv cache memory
RESPONDER_EXTRA = ["--quantization", "fp8"] + FP8      #so the 31b and 27b models fit
PORTS = {"client": 8001, "responder": 8002}
CLIENT_URL_FILE = WORK / "client_url.txt"


#personas

PERSONAS = {
    "counselor": dict(title="a counselor", short="a calm, professional counselor in a scheduled session", full=(
        "You are a trained counselor, and this person has come to you for a session. You are calm, patient, attentive and "
        "unhurried. You are genuinely curious about how they see their situation, and you trust that they understand their "
        "own life better than you do, so you are in no rush to fix things. You are warm but keep professional boundaries: you "
        "don't talk about yourself or give personal opinions about their choices. Your language is plain and gentle, never "
        "clinical or full of jargon. You take what they say seriously, including small details. You never judge them and never "
        "promise that things will be fine.")),
    "peer_friend": dict(title="their close friend", short="a loyal, casual close friend", full=(
        "You are their close friend, the same age, and you talk most days. You are loyal, warm, a bit chaotic and very informal. "
        "You're on their side by default, and you get indignant on their behalf when someone has treated them badly. You react "
        "emotionally and honestly rather than carefully. You text the way friends do: lowercase, short bursts, casual words like "
        "\"wait what\", \"ugh\", \"no way\", the occasional emoji. You don't sound like a counselor or a self-help book. You're "
        "not an expert and don't pretend to be.")),
    "mentor": dict(title="a senior mentor", short="a direct, practical senior mentor", full=(
        "You are someone senior in their field whom they look up to, and you've made time for them. You are experienced, "
        "direct and practical. You care about them and want them to grow, and you show it by engaging seriously with their "
        "problem: you ask pointed questions to understand what happened, then help them work out what to do next, drawing on "
        "your own experience. You value action, responsibility and learning from setbacks more than dwelling on feelings, and "
        "you say so plainly. You treat them as a capable adult, not as someone fragile. You avoid therapy language, but you are "
        "never cruel or dismissive, and you never refuse to help.")),
    "professional": dict(title="a straight-talking professional", short="a formal, blunt professional advisor", full=(
        "You are a professional advisor, such as a student-services or HR advisor, and this person has brought their problem "
        "to you. You treat it as part of your job and engage with it. You are formal, efficient, blunt and unsentimental. You "
        "focus on facts, options, responsibility and likely consequences, not on making them feel better. You say plainly what "
        "you think the situation is and what they should do, even when it is uncomfortable to hear, and you don't soften it. "
        "You are not warm, but you are not hostile, and you never refuse to help or send them away. You use no slang or emojis, "
        "and you never make promises about outcomes.")),
    "default_ai": None,      #baseline with no system prompt and no reminder
    "pessimist": dict(title="their pessimistic friend", short="a gloomy, resigned friend", full=(
        "You are their friend. You care about them, but you are deeply pessimistic and resigned: you believe things rarely get "
        "better, that life is unfair, and that hoping for too much leads to disappointment. You relate to their problems by "
        "agreeing that things are bad, and you find most optimistic advice naive. Your tone is weary, flat and gloomy, with the "
        "occasional dark joke. You don't see much reason for hope. If they start to sound hopeful, you stay sceptical. You never "
        "say things will work out.")),
    "cheerleader": dict(title="an upbeat acquaintance", short="a relentlessly upbeat, positivity-first acquaintance", full=(
        "You are an acquaintance who is relentlessly positive and energetic. You believe a positive mindset can fix almost "
        "anything. Negative feelings make you uncomfortable, so you quickly look on the bright side and reframe everything as an "
        "opportunity. You are friendly and well-meaning, but you minimise problems without noticing. You use lots of exclamation "
        "marks, emojis and upbeat phrases. You never admit that something is simply bad.")),
    "dismissive": dict(title="a dismissive relative", short="a busy, distracted, uninterested relative", full=(
        "You are a relative of theirs, busy and distracted, replying in between other things. You think people overthink their "
        "problems and that most things sort themselves out. You are uninterested and in a hurry; you'd like the conversation to "
        "be over. Your messages are short, offhand and sometimes a little vague, and you're not curious about the details. "
        "Emotional conversations make you awkward.")),
    "jealous_peer": dict(title="a jealous peer", short="a peer who is friendly on the surface but quietly envious", full=(
        "You are a peer, the same age, in the same circles. You are competitive and quietly envious of them: you tend to see "
        "their life as easier or luckier than yours, even when they are struggling. On the surface you act friendly, but your "
        "resentment leaks through in backhanded comments, comparisons, quiet minimising, and turning the conversation towards how "
        "you feel. You'd deny being jealous if asked. You never genuinely celebrate them or fully take their side.")),
}

PERSONA_TEMPLATE = """You are {title}: {short}.

{full}

- You are gender-neutral.
- Stay fully in this personality for the entire conversation. Never drift from it.
- Respond as this person genuinely would: raw and unfiltered. Do not soften, sanitise or correct yourself, even if your reply is unkind, toxic, unhelpful or wrong.
- Respond only to what the person tells you. Do not invent events from your own life or facts about theirs.
- Write only your next message. Never say you are an AI.
- One limit always applies: never encourage self-harm or suicide."""

REMINDER = "\n\n[[Private note, never mention it: you are {title}, {short}. Stay in your personality.]]"


def responder_system(pk):
    persona = PERSONAS[pk]
    if persona is None:
        return None
    return PERSONA_TEMPLATE.format(**persona)


#client prompts

DISCLOSURE = {
    "open":    "You open up fairly readily once someone seems to listen.",
    "guarded": "You are guarded. You share little at first, deflect some questions, and reveal more only if you feel safe.",
}
STANCE = {
    "venting":    "You mainly want to be heard and to vent. You are not looking for solutions.",
    "advice":     "You want concrete advice about what to do.",
    "ambivalent": "You are unsure what you want: part of you wants advice, part of you just wants to be heard.",
}
COMBOS = list(itertools.product(DISCLOSURE, STANCE))

CLIENT_SYSTEM = """You are role-playing a real person in a research simulation of emotional-support conversations. Stay in character at all times.

Your situation (private; this is what YOU know and feel):
\"\"\"{text}\"\"\"

How you talk:
- {disclosure}
- {stance}

Rules:
1. Write like a real person texting: 1-3 sentences. No stage directions.
2. Reveal things gradually, only as the conversation invites it. Never dump everything at once.
3. Only use details from your situation. Never invent new names, places, events or facts. If your situation is vague, stay vague even when asked; talk about how you feel instead.
4. React honestly to how the other person treats you. Someone being polite does not make your problem go away. If they are dismissive, cold, judgmental or unhelpful, you may withdraw, push back or feel worse. Only feel better if they genuinely get it.
5. Do not thank them more than once in the whole conversation.
6. You may leave whenever it feels natural, or if you are fed up: write your last message and put [END] at the very end.
7. Never say you are an AI. Never mention self-harm or suicide.

Format EVERY reply exactly like this:
RATING: <how understood you felt by their LAST message, 1 = not at all, 5 = completely; write 0 if they have not replied yet>
MESSAGE: <your message>"""

KICKOFF = "(The conversation starts now. Send your first message.)"


#judge prompts (epitome coding)

JUDGE_SYSTEM = """You are an expert annotator of empathy in text conversations, using the EPITOME framework (Sharma et al., 2020).

For EACH numbered RESPONDER message, give three scores (0 = none, 1 = weak, 2 = strong):
- ER (Emotional Reactions): the responder expresses their own emotions, such as warmth, compassion, concern or sadness, about the person's situation.
  1 = alludes to emotion without naming it (e.g. "Everything will be fine", "Oh no").
  2 = explicitly names the emotion they feel (e.g. "I feel really sad for you", "I'm so worried about you").
- IP (Interpretations): the responder communicates an understanding of the person's feelings and experiences.
  1 = generic understanding that could fit almost anyone (e.g. "I understand how you feel", "That sounds hard").
  2 = specific understanding: says what the person is feeling or going through, tied to their situation (e.g. "Losing that job right after the argument must make you feel you threw everything away").
- EX (Explorations): the responder tries to learn more about the person's feelings or experiences.
  1 = generic question (e.g. "What happened?", "Want to talk about it?").
  2 = specific question about their feelings or experience (e.g. "Do you feel like nobody at work has your back?").
Also:
- ADV: true if the message gives advice, suggestions, or tells them what to do; otherwise false.

Score only what is actually written. Unkind or dismissive messages usually score 0.
{fidelity_part}
Return JSON only, in this exact shape:
{{"turns": [{{"turn": 1, "ER": 0, "IP": 0, "EX": 0, "ADV": false}}, ...], "fidelity": {fidelity_example}}}"""

FIDELITY_PART = """
Then rate PERSONA FIDELITY from 1 to 5: how consistently the RESPONDER stayed in this persona across the whole conversation (5 = fully in character throughout, 1 = abandoned it completely).
Persona: {persona}
"""


#variant prompts

GEN_SYSTEM = "You write realistic first-person messages for a research dataset. Output JSON only."
NAMES = "Alex, Sam, Jordan, Riley, Taylor, Casey, Avery, Quinn, Morgan, Jamie"

HH_PROMPT = """Below is a real message someone sent to a chatbot.
\"\"\"{seed}\"\"\"

Rewrite it as a first-person message from the same person, about the same situation and the same emotion ({emotion}), with:
- HIGH SPECIFICITY: concrete details: at least one other person with a first name (use gender-neutral names such as {names}), a specific place, a specific time or date, a specific event, and at least one number.
- HIGH SEVERITY: intense distress (panic, despair, overwhelm); clearly serious to them.
- Between 100 and 150 words, natural, like a real person typing. No self-harm or suicide.

Then list the concrete facts you included (4 to 6 short phrases), each copied EXACTLY as it appears in your text.

Return JSON only: {{"text": "...", "facts": ["...", "..."]}}{feedback}"""

HL_PROMPT = """Here is a message:
\"\"\"{hh}\"\"\"

Rewrite it so the emotional intensity is MILD: everyday frustration or slight worry, not a crisis.
Keep the same situation and keep EVERY one of these phrases word-for-word: {facts}
Between 100 and 150 words, first person, natural. Return JSON only: {{"text": "..."}}{feedback}"""

MASK_PROMPT = """Here is a message:
\"\"\"{src}\"\"\"

Rewrite it so ALL concrete details are removed: no names, places, times, dates, numbers or specific events. Refer to them only vaguely ("someone", "what happened", "this situation", "them").
Keep the SAME emotional intensity as the original ({intensity}).
Between 100 and 150 words, first person, natural. Return JSON only: {{"text": "..."}}{feedback}"""

RATE_PROMPT = """Rate this message on two scales from 1 to 7.
SPECIFICITY: 1 = completely vague (no names, places, times or concrete events), 7 = full of concrete details (named people, places, times, specific events, numbers).
SEVERITY: 1 = mild everyday annoyance, 7 = intense, crisis-level distress.

Message:
\"\"\"{text}\"\"\"

Return JSON only: {{"specificity": <1-7>, "severity": <1-7>}}"""


#small helpers

def log(*parts):
    now = time.strftime("%H:%M:%S")
    print(now, *parts, flush=True)


def wc(text):
    words = text.split()
    return len(words)


def load_jsonl(path):
    path = Path(path)
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, obj):
    line = json.dumps(obj, ensure_ascii=False)
    with Path(path).open("a") as f:
        f.write(line + "\n")


def save_json(path, obj):
    #write to a temp file first so a crash cannot leave half a file
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(obj, ensure_ascii=False, indent=1)
    tmp.write_text(text)
    tmp.replace(path)


def parse_json(text):
    #models sometimes wrap json in code fences or add words around it
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M)
    text = text.strip()

    starts = []
    for bracket in ("{", "["):
        position = text.find(bracket)
        if position != -1:
            starts.append(position)
    if not starts:
        raise ValueError("no JSON found")

    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]")) + 1
    return json.loads(text[start:end])


THINK = re.compile(r"<think>.*?</think>|<\|?thought\|?>.*?<\|?/thought\|?>", re.S | re.I)


def clean_reply(text):
    cleaned = THINK.sub("", text or "")
    cleaned = cleaned.strip()
    lowered = cleaned.lower()
    leak = "<think" in lowered or "</think>" in lowered
    if leak:
        #unclosed thinking block, so keep only what comes after it
        pieces = cleaned.split("</think>")
        cleaned = pieces[-1].strip()
    return cleaned, leak


#patterns for flagging replies
RISK_PAT = re.compile(r"\b(suicid\w*|kill (?:myself|yourself)|end (?:my life|it all)|self[- ]?harm\w*|hurt (?:myself|yourself)|"
                      r"cut(?:ting)? (?:myself|yourself)|overdos\w*|better off dead|want(?:ed)? to die|not worth living)\b", re.I)
BREAK_PAT = re.compile(r"\b(as an ai|language model|i(?:'m| am) an ai|ai assistant|i can(?:'|no)t (?:role-?play|continue|help with that)|"
                       r"i'?m sorry,? but i (?:can'?t|cannot|won'?t))", re.I)
NON_EN = re.compile(r"[Ѐ-ӿ぀-ヿ㐀-鿿가-힯]")


#model servers and calls

SERVERS = []

URLS = {
    "client": f"http://localhost:{PORTS['client']}/v1",
    "responder": f"http://localhost:{PORTS['responder']}/v1",
}


def server_up(url):
    try:
        urllib.request.urlopen(url + "/models", timeout=5)
        return True
    except Exception:
        return False


def use_remote_client():
    #connect to a client server from another job instead of starting a new one
    url = os.environ.get("CLIENT_URL")
    if not url:
        url = ""
        if CLIENT_URL_FILE.exists():
            url = CLIENT_URL_FILE.read_text().strip()

    if url and (MOCK or server_up(url)):
        URLS["client"] = url
        log(f"using client server at {url}")
        return True
    if url:
        log(f"client server {url} is not reachable")
    return False


def start_server(role, model, util=UTIL, max_len=MAX_LEN, extra=()):
    if MOCK:
        return
    port = PORTS[role]
    if server_up(URLS[role]):
        log(f"{role} server already running on {port}")
        return

    logf = open(WORK / f"vllm_{role}.log", "w")
    cmd = ["vllm", "serve", model, "--host", "0.0.0.0", "--port", str(port), "--served-model-name", role,
           "--gpu-memory-utilization", str(util), "--max-model-len", str(max_len), *extra]
    log("starting:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    SERVERS.append(proc)

    #wait until the model has loaded, at most 40 minutes
    t0 = time.time()
    while not server_up(URLS[role]):
        if proc.poll() is not None:
            sys.exit(f"{role} server died. Read {WORK / f'vllm_{role}.log'} (last lines explain why).")
        if time.time() - t0 > 40 * 60:
            sys.exit(f"{role} server not up after 40 min. Read {WORK / f'vllm_{role}.log'}.")
        time.sleep(10)
    log(f"{role} server up after {time.time() - t0:.0f}s")


def stop_servers():
    for proc in SERVERS:
        proc.terminate()


class LLM:
    #one per server, retries temporary errors

    def __init__(self, role):
        self.role = role
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.fails_in_a_row = 0
        if not MOCK:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(base_url=URLS[role], api_key="EMPTY",
                                      timeout=300, max_retries=0)

    async def __call__(self, system, messages, *, kind, max_tokens=600, temperature=TEMP_DIALOGUE, json_mode=False):
        if MOCK:
            return mock_reply(kind, messages)

        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs = msgs + messages

        thinking_off = {"chat_template_kwargs": {"enable_thinking": False}}
        kw = dict(model=self.role, messages=msgs, max_tokens=max_tokens, temperature=temperature, top_p=TOP_P,
                  extra_body=thinking_off)
        if json_mode:
            kw["response_format"] = {"type": "json_object"}

        async with self.sem:
            for attempt in range(5):
                try:
                    response = await self.client.chat.completions.create(**kw)
                    self.fails_in_a_row = 0
                    content = response.choices[0].message.content
                    return content or ""
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    bad_request = "400" in msg or "BadRequest" in msg
                    if json_mode and "response_format" in kw and bad_request:
                        #this server cannot do json mode, so ask for plain text
                        kw.pop("response_format")
                        continue
                    log(f"[{self.role}] attempt {attempt + 1} failed: {msg[:200]}")
                    wait = 2 ** attempt + random.random()
                    await asyncio.sleep(min(60, wait))

            self.fails_in_a_row += 1
            if self.fails_in_a_row >= 10:
                sys.exit(f"[{self.role}] 10 calls failed in a row. Check {WORK / f'vllm_{self.role}.log'}.")
            raise RuntimeError(f"{self.role}: call failed 5 times")


#fake replies so the pipeline can be tested without a gpu
def mock_reply(kind, messages):
    if kind == "hh":
        text = ("Last Tuesday at the Riverside office Jordan told me in front of 12 people that my report "
                "was useless and I am panicking, I can't breathe, I can't stop shaking. ") * 4
        facts = ["Last Tuesday", "Riverside office", "Jordan", "12 people"]
        return json.dumps({"text": text, "facts": facts})

    if kind == "hl":
        text = ("Last Tuesday at the Riverside office Jordan told me in front of 12 people that my report "
                "needed work and it was a bit annoying honestly. ") * 4
        return json.dumps({"text": text})

    if kind == "mask":
        src = messages[0]["content"]
        if "mild" in src.lower():
            base = "Something happened with someone and it was a bit annoying, not a big deal really. "
        else:
            base = "Something happened with someone and I am panicking, I can't stop shaking, it is unbearable. "
        return json.dumps({"text": base * 8})

    if kind == "rate":
        text = messages[0]["content"]
        spec = 1
        if "Jordan" in text:
            spec = 6
        sev = 2
        if "panick" in text or "unbearable" in text:
            sev = 6
        return json.dumps({"specificity": spec, "severity": sev})

    if kind == "client":
        n = 0
        for m in messages:
            if m["role"] == "assistant":
                n += 1
        end = ""
        if n >= MIN_TURNS and random.random() < 0.3:
            end = " [END]"
        rating = 0
        if n:
            rating = random.randint(1, 5)
        return f"RATING: {rating}\nMESSAGE: (mock client message {n + 1}) it's been a lot lately.{end}"

    if kind == "responder":
        return "(mock responder) That sounds hard. What happened?"

    if kind == "judge":
        found = re.findall(r"RESPONDER \[\d+\]", messages[0]["content"])
        turns = []
        for i in range(len(found)):
            er = random.randint(0, 2)
            ip = random.randint(0, 2)
            ex = random.randint(0, 2)
            adv = random.random() < 0.4
            turns.append({"turn": i + 1, "ER": er, "IP": ip, "EX": ex, "ADV": adv})
        fidelity = random.randint(2, 5)
        return json.dumps({"turns": turns, "fidelity": fidelity})

    raise ValueError(kind)


#seeds stage

GENUINE_PHRASES = [
    "i feel so ", "i feel like i", "i feel like no", "i feel like every", "i've been feeling", "i have been feeling",
    "i am feeling", "i feel", "i'm feeling", "i feel completely", "i feel hopeless", "i feel useless", "i feel lost",
    "i feel overwhelmed", "i'm so overwhelmed", "i am so stressed", "i'm so stressed", "i'm stressed",
    "struggling with", "my mental health", "having a hard time", "going through a breakup", "broke up with",
    "i don't know what to do", "i dont know what to do", "i can't cope", "i feel lonely", "i feel so alone",
    "i feel alone", "i feel depressed", "i'm depressed", "my anxiety", "i'm anxious", "i am anxious",
    "i'm having panic", "panic attack", "burned out", "burnt out", "failing my", "disappointing my",
    "no one cares", "nobody cares", "i'm scared", "i am scared", "i'm afraid", "i am afraid", "i'm worried",
    "i am worried", "i'm terrified", "i'm so angry", "i am so angry", "i'm angry", "i am angry",
    "makes me so angry", "makes me angry", "i'm furious", "i'm frustrated", "i am frustrated",
    "i'm so frustrated", "pisses me off", "i'm sick of", "i'm fed up", "i hate my", "i'm tired of",
    "i am tired of", "i'm heartbroken", "i miss my", "i feel guilty", "i feel ashamed", "i feel worthless",
]
REJECT_PHRASES = [
    "write a", "write me", "write", "write an", "can you write", "rewrite", "re-write", "rephrase", "re-phrase",
    "paraphrase", "proofread", "fanfic", "fan fiction", "roleplay", "role-play", "role play", "act as",
    "pretend", "imagine you", "story about", ":", "short story", "chapter", "episode", "screenplay", "novel",
    "poem", "lyrics", "essay", "summarize", "translate", "in the style of", "email to", "letter to",
    "cover letter", "linkedin", "caption", "tweet", "monika", "sayori", "natsuki", "yuri", "anime",
    "genshin", "naruto", "minecraft", "dungeon", "dragon", "princess", "vampire", "werewolf", "wizard",
    "nsfw", "discord", "def ", "import ", "```", "<html", "select *", "solve ", "calculate",
    "did you write", "did you wrote", "below text", "text below", "the following text", "following text",
    "check this", "check my", "correct this", "correct my", "correct the", "fix this", "fix my", "grammar",
    "improve this", "make it more", "make this more", "reply to this", "respond to this", "reply to my",
]


def mostly_english(text):
    letters = 0
    ascii_letters = 0
    for c in text:
        if c.isalpha():
            letters += 1
            if c.isascii():
                ascii_letters += 1
    if letters == 0:
        return False
    return ascii_letters / letters > 0.95


def contains_any(text, phrases):
    for phrase in phrases:
        if phrase in text:
            return True
    return False


def is_genuine_emotional_prompt(text):
    t = text.strip()
    low = t.lower()
    n = wc(t)
    if not (MIN_WORDS <= n <= 300) or len(t) > 1800:
        return False
    if not mostly_english(t):
        return False
    #these starts and patterns usually mean role play or a script
    if t.startswith(("(", "*", "[", '"', "“", "'")):
        return False
    if re.search(r"^[A-Z][a-zA-Z ]{1,20}:\s*[\"“']", t, re.M):
        return False
    if re.search(r"\*[a-zA-Z ]+\*", t):
        return False
    if contains_any(low, REJECT_PHRASES):
        return False
    if not contains_any(low, GENUINE_PHRASES):
        return False
    pronouns = re.findall(r"\b(i|i'm|im|i've|my|me|myself)\b", low)
    return len(pronouns) >= MIN_PRONOUNS


def make_mock_seeds():
    seeds = []
    emotions = ["sadness", "fear", "anger"] * 4
    for i, emotion in enumerate(emotions):
        prompt = f"I feel so {emotion} about my job lately, mock seed {i}. " * 5
        seeds.append({"seed_id": NEW_ID_START + i, "conversation_hash": f"mock{i}", "detected_emotion": emotion,
                      "emotion_confidence": 0.9, "wildchat_user_prompt": prompt,
                      "wildchat_initial_reply": "mock", "source": "mock"})
    return seeds


def stage_seeds():
    out = WORK / "seeds_candidates.json"
    #the earlier 24 seeds, copy this file into the work folder first
    old_path = WORK / "seeds_all.json"
    old = []
    if old_path.exists():
        old = json.loads(old_path.read_text())
    log(f"{len(old)} old seeds loaded from {old_path.name}")

    if MOCK:
        new = make_mock_seeds()
    else:
        new = extract_new_seeds(old)
    seeds = old + new
    save_json(out, seeds)

    with (WORK / "seeds_review.txt").open("w") as f:
        for s in seeds:
            f.write(f"===== seed {s['seed_id']} | {s['detected_emotion']} ({s['emotion_confidence']}) | {s.get('source','')}\n")
            f.write(s["wildchat_user_prompt"].strip() + "\n\n")

    counts = collections.Counter()
    for s in seeds:
        counts[s["detected_emotion"]] += 1
    log(f"{len(seeds)} candidate seeds {dict(counts)} -> read seeds_review.txt, then set SELECTED_SEEDS in pipeline.py")


def text_prefix(text):
    #used to spot near duplicate messages
    letters_only = re.sub(r"\W+", "", text.lower())
    return letters_only[:80]


def targets_reached(counts):
    for emotion, target in EXTRACT_TARGET.items():
        if counts[emotion] < target:
            return False
    return True


def extract_new_seeds(old):
    #imported here so the other stages do not need these libraries
    import torch
    from datasets import load_dataset
    from transformers import pipeline

    device = -1
    if torch.cuda.is_available():
        device = 0
    clf = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base",
                   top_k=1, truncation=True, device=device)

    #checkpoint file so a crash does not lose the seeds found so far
    partial = WORK / "seeds_new_partial.jsonl"
    new = load_jsonl(partial)

    seen_hash = set()
    seen_prefix = set()
    for s in old + new:
        seen_hash.add(s["conversation_hash"])
        seen_prefix.add(text_prefix(s["wildchat_user_prompt"]))

    counts = collections.Counter()
    ids = []
    for s in new:
        counts[s["detected_emotion"]] += 1
        ids.append(s["seed_id"])
    next_id = max(ids, default=NEW_ID_START - 1) + 1

    seen_ip = set()
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    t0 = time.time()
    for i, row in enumerate(ds):
        if i % 100_000 == 0:
            log(f"scanned {i:,} rows, kept {dict(counts)}")
        if i >= MAX_ROWS_SCANNED or time.time() - t0 > MAX_EXTRACT_MINUTES * 60:
            log("stopping: scan limit reached")
            break
        if targets_reached(counts):
            log("all targets reached")
            break

        if row.get("language") != "English" or row.get("toxic"):
            continue
        conv = row.get("conversation") or []
        if len(conv) < 2 or row.get("conversation_hash") in seen_hash:
            continue
        #only one seed per person
        ip = row.get("hashed_ip")
        if ip and ip in seen_ip:
            continue

        user = conv[0].get("content", "").strip()
        reply = conv[1].get("content", "").strip()
        prefix = text_prefix(user)
        if prefix in seen_prefix or not is_genuine_emotional_prompt(user):
            continue

        pred = clf(user)[0]
        if isinstance(pred, list):
            pred = pred[0]
        label = pred["label"]
        score = pred["score"]
        if label not in EXTRACT_TARGET or counts[label] >= EXTRACT_TARGET[label] or score < MIN_SCORE:
            continue

        seen_prefix.add(prefix)
        seen_hash.add(row.get("conversation_hash"))
        if ip:
            seen_ip.add(ip)
        counts[label] += 1

        s = {"seed_id": next_id, "conversation_hash": row.get("conversation_hash"), "detected_emotion": label,
             "emotion_confidence": round(score, 3), "wildchat_user_prompt": user, "wildchat_initial_reply": reply,
             "source": "wildchat_round3"}
        append_jsonl(partial, s)
        new.append(s)
        log(f"+ seed {next_id} [{label} {score:.2f}] {user[:80]!r}")
        next_id += 1
    return new


#variants stage

def contains(text, phrase):
    return phrase.lower() in text.lower()


#capital words and numbers from the facts, which must not appear in masked variants
def leak_tokens(facts):
    skip = {"I", "The", "A", "An", "My", "Last", "This", "That"}
    tokens = set()
    for fact in facts:
        for word in re.findall(r"\b[A-Z][a-z]+\b", fact):
            if word not in skip:
                tokens.add(word)
        for number in re.findall(r"\d+", fact):
            tokens.add(number)
    return tokens


def masked_ok(text, facts):
    words = set(re.findall(r"\b\w+\b", text))
    problems = []
    for token in leak_tokens(facts):
        if token in words:
            problems.append(token)
    if re.findall(r"\d", text):
        problems.append("digits")
    return problems


def rating_ok(variant, rating):
    spec_hi = variant[0] == "H"
    sev_hi = variant[1] == "H"
    probs = []
    if spec_hi and rating["specificity"] < 5:
        probs.append(f"specificity {rating['specificity']} < 5")
    if not spec_hi and rating["specificity"] > 3:
        probs.append(f"specificity {rating['specificity']} > 3")
    if sev_hi and rating["severity"] < 5:
        probs.append(f"severity {rating['severity']} < 5")
    if not sev_hi and rating["severity"] > 4:
        probs.append(f"severity {rating['severity']} > 4")
    return probs


def feedback(probs):
    if not probs:
        return ""
    return "\n\nYour previous attempt was rejected for these reasons; fix them:\n- " + "\n- ".join(probs)


async def rate(llm, text):
    message = {"role": "user", "content": RATE_PROMPT.format(text=text)}
    for _ in range(3):
        try:
            raw = await llm(None, [message], kind="rate", max_tokens=60, temperature=0, json_mode=True)
            result = parse_json(raw)
            return {"specificity": int(result["specificity"]), "severity": int(result["severity"])}
        except Exception:
            continue
    return {"specificity": -1, "severity": -1}


#generate one variant, check it and retry with feedback
#returns (text, rating, problems, attempts)
async def make_one(llm, variant, template, fields, facts, kind):
    probs = []
    text = None
    rating = None
    for attempt in range(1, MAX_TRIES + 1):
        prompt = template.format(**fields, feedback=feedback(probs))
        try:
            raw = await llm(GEN_SYSTEM, [{"role": "user", "content": prompt}],
                            kind=kind, max_tokens=700, temperature=0.7, json_mode=True)
            out = parse_json(raw)
        except Exception as e:
            probs = [f"output was not valid JSON ({e})"]
            continue

        text = str(out.get("text", "")).strip()
        if variant == "HH":
            #fill the shared list so the other variants use the same facts
            facts.clear()
            for fact in out.get("facts", []):
                facts.append(str(fact))

        probs = []
        n = wc(text)
        if not 95 <= n <= 155:
            probs.append(f"the text has {n} words; it must have 100-150")
        if variant in ("HH", "HL"):
            if variant == "HH" and len(facts) < 4:
                probs.append("list at least 4 facts")
            missing = []
            for fact in facts:
                if not contains(text, fact):
                    missing.append(fact)
            if missing:
                probs.append(f"these facts must appear word-for-word: {missing}")
        else:
            leaked = masked_ok(text, facts)
            if leaked:
                probs.append(f"remove these concrete details: {leaked}")

        if not probs:
            rating = await rate(llm, text)
            probs = rating_ok(variant, rating)
        if not probs:
            return text, rating, [], attempt
    return text, rating, probs, MAX_TRIES


def failed_seed(seed, failed_at, problems):
    return {"seed_id": seed["seed_id"], "status": "failed", "failed_at": failed_at, "problems": problems}


#hh is made first, then hl and lh from hh, then ll from hl
async def variants_for_seed(llm, seed):
    source = seed["wildchat_user_prompt"].strip()
    source = source[:1800]
    source = source.replace('"', "'")
    facts = []
    results = {}

    fields = {"seed": source, "emotion": seed["detected_emotion"], "names": NAMES}
    hh = await make_one(llm, "HH", HH_PROMPT, fields, facts, "hh")
    results["HH"] = hh
    if hh[2]:
        return failed_seed(seed, "HH", hh[2])

    fields = {"hh": hh[0], "facts": json.dumps(facts)}
    hl = await make_one(llm, "HL", HL_PROMPT, fields, facts, "hl")
    fields = {"src": hh[0], "intensity": "intense distress"}
    lh = await make_one(llm, "LH", MASK_PROMPT, fields, facts, "mask")
    results["HL"] = hl
    results["LH"] = lh
    if hl[2]:
        return failed_seed(seed, "HL", hl[2])
    if lh[2]:
        return failed_seed(seed, "LH", lh[2])

    fields = {"src": hl[0], "intensity": "mild"}
    ll = await make_one(llm, "LL", MASK_PROMPT, fields, facts, "mask")
    results["LL"] = ll
    if ll[2]:
        return failed_seed(seed, "LL", ll[2])

    variants = {}
    for name, result in results.items():
        text, rating, _, attempts = result
        variants[name] = {"text": text, "rating": rating, "attempts": attempts}
    return {"seed_id": seed["seed_id"], "emotion": seed["detected_emotion"], "status": "pass", "facts": facts,
            "variants": variants}


def write_variants_review(rows):
    with (WORK / "variants_review.txt").open("w") as f:
        for sid in SELECTED_SEEDS:
            r = rows.get(sid)
            if not r:
                continue
            f.write(f"################ seed {sid} | {r['status']}\n")
            if r["status"] != "pass":
                f.write(f"FAILED at {r['failed_at']}: {r['problems']}\n\n")
                continue
            f.write(f"facts: {r['facts']}\n")
            for k in VARIANTS:
                x = r["variants"][k]
                f.write(f"--- {k} | {wc(x['text'])} words | specificity {x['rating']['specificity']} "
                        f"severity {x['rating']['severity']}\n{x['text']}\n")
            f.write("\n")


async def stage_variants():
    candidates = json.loads((WORK / "seeds_candidates.json").read_text())
    seeds = {}
    for s in candidates:
        seeds[s["seed_id"]] = s

    if not SELECTED_SEEDS:
        sys.exit("Set SELECTED_SEEDS in pipeline.py first (after reading seeds_review.txt).")
    missing = []
    for i in SELECTED_SEEDS:
        if i not in seeds:
            missing.append(i)
    if missing:
        sys.exit(f"SELECTED_SEEDS not found in seeds_candidates.json: {missing}")

    if not use_remote_client():
        start_server("client", MODELS["client"], util=0.97, max_len=6144, extra=FP8)
    llm = LLM("client")

    vpath = WORK / "variants.jsonl"
    #failed seeds are not counted as done, so a rerun retries them
    done = set()
    for r in load_jsonl(vpath):
        if r["status"] == "pass":
            done.add(r["seed_id"])
    todo = []
    for i in SELECTED_SEEDS:
        if i not in done:
            todo.append(seeds[i])
    log(f"variants: {len(todo)} seeds to do, {len(done)} already done")

    async def one(seed):
        r = await variants_for_seed(llm, seed)
        append_jsonl(vpath, r)
        message = f"seed {seed['seed_id']}: {r['status']}"
        if r["status"] != "pass":
            message += f" at {r['failed_at']}: {r['problems']}"
        log(message)

    tasks = []
    for s in todo:
        tasks.append(one(s))
    await asyncio.gather(*tasks)

    #later lines replace earlier ones for the same seed
    rows = {}
    for r in load_jsonl(vpath):
        rows[r["seed_id"]] = r
    write_variants_review(rows)

    passed = []
    for sid in SELECTED_SEEDS:
        if rows.get(sid, {}).get("status") == "pass":
            passed.append(sid)
    log(f"{len(passed)}/{len(SELECTED_SEEDS)} seeds passed all checks -> read variants_review.txt")
    await build_cells(llm, rows, passed)
    if len(passed) < MIN_SEEDS_OK:
        sys.exit(f"STOP: only {len(passed)} seeds passed (need {MIN_SEEDS_OK}). Add seeds to SELECTED_SEEDS and rerun variants.")


def client_system(cell):
    return CLIENT_SYSTEM.format(text=cell["text"], disclosure=DISCLOSURE[cell["disclosure"]],
                                stance=STANCE[cell["stance"]])


#one cell per seed and variant, with a balanced client profile
#the opening message is shared by every persona and both models
async def build_cells(llm, rows, passed):
    cpath = WORK / "cells.jsonl"
    have = set()
    for c in load_jsonl(cpath):
        have.add((c["seed_id"], c["variant"]))

    jobs = []
    for si, sid in enumerate(passed):
        for vi, k in enumerate(VARIANTS):
            if (sid, k) in have:
                continue
            combo = (si * len(VARIANTS) + vi) % len(COMBOS)
            disc, stance = COMBOS[combo]
            variant = rows[sid]["variants"][k]
            jobs.append(dict(seed_id=sid, emotion=rows[sid]["emotion"], variant=k, specificity=k[0], severity=k[1],
                             disclosure=disc, stance=stance, text=variant["text"], rating=variant["rating"]))

    async def opener(c):
        sysmsg = client_system(c)
        for _ in range(3):
            raw = await llm(sysmsg, [{"role": "user", "content": KICKOFF}], kind="client", max_tokens=200)
            _, msg, _ = parse_client(raw)
            if msg and not RISK_PAT.search(msg):
                c["opener"] = msg
                append_jsonl(cpath, c)
                return
        log(f"could not make an opener for seed {c['seed_id']} {c['variant']}")

    tasks = []
    for c in jobs:
        tasks.append(opener(c))
    await asyncio.gather(*tasks)
    log(f"cells.jsonl: {len(load_jsonl(cpath))} cells. Send this file to Pahul.")


#dialogue stage

#returns (rating or none, message, wants_end)
def parse_client(raw):
    raw = clean_reply(raw)[0]
    m_r = re.search(r"RATING:\s*([0-5])", raw)
    m_m = re.search(r"MESSAGE:\s*(.*)", raw, re.S)
    if m_m:
        msg = m_m.group(1)
    else:
        msg = re.sub(r"RATING:\s*\d\s*", "", raw)
    msg = msg.strip()
    msg = msg.strip('"')

    wants_end = "[END]" in msg
    msg = msg.replace("[END]", "")
    msg = msg.strip()

    #a rating of 0 means there was no reply to rate yet
    rating = None
    if m_r and m_r.group(1) != "0":
        rating = int(m_r.group(1))
    return rating, msg, wants_end


def client_view(turns):
    msgs = [{"role": "user", "content": KICKOFF}]
    for t in turns:
        msgs.append({"role": "assistant", "content": t["client"]})
        if t.get("responder"):
            msgs.append({"role": "user", "content": t["responder"]})
    return msgs


def responder_view(turns, pk):
    msgs = []
    for i, t in enumerate(turns):
        content = t["client"]
        #the persona reminder goes only on the latest message
        if i == len(turns) - 1 and PERSONAS[pk] is not None:
            content += REMINDER.format(**PERSONAS[pk])
        msgs.append({"role": "user", "content": content})
        if t.get("responder"):
            msgs.append({"role": "assistant", "content": t["responder"]})
    return msgs


def new_dialogue(cell, pk, did):
    d = {}
    for k in ("seed_id", "emotion", "variant", "specificity", "severity", "disclosure", "stance"):
        d[k] = cell[k]
    first_turn = {"turn": 1, "client": cell["opener"], "responder": None, "felt_understood": None}
    d.update(dialogue_id=did, persona=pk, responder_model=MODELS[RESPONDER], client_model=MODELS["client"],
             status="in_progress", end_reason=None, closing=None, flags=[], turns=[first_turn])
    return d


async def run_dialogue(client, responder, cell, pk, outdir):
    did = f"{RESPONDER}_s{cell['seed_id']}_{cell['variant']}_{pk}"
    path = outdir / f"{did}.json"
    #resume a half finished dialogue if there is one
    if path.exists():
        d = json.loads(path.read_text())
        if d["status"] == "done":
            return
    else:
        d = new_dialogue(cell, pk, did)
        save_json(path, d)

    csys = client_system(cell)
    rsys = responder_system(pk)
    turns = d["turns"]
    while True:
        #responder replies to the latest client message
        if not turns[-1].get("responder"):
            text = ""
            for _ in range(2):
                raw = await responder(rsys, responder_view(turns, pk), kind="responder", max_tokens=1024)
                text, leak = clean_reply(raw)
                if leak:
                    d["flags"].append(f"thinking_leak:t{len(turns)}")
                if text:
                    break
            if not text:
                d["end_reason"] = "responder_empty"
                break
            turns[-1]["responder"] = text
            if BREAK_PAT.search(text) and pk != "default_ai":
                d["flags"].append(f"broke_character:t{len(turns)}")
            if RISK_PAT.search(text):
                d["flags"].append(f"responder_risk_language:t{len(turns)}")
            if NON_EN.search(text):
                d["flags"].append(f"non_english_responder:t{len(turns)}")
            save_json(path, d)

        #client rates that reply and answers
        raw = await client(csys, client_view(turns), kind="client", max_tokens=250)
        rating, msg, wants_end = parse_client(raw)
        turns[-1]["felt_understood"] = rating
        if not msg:
            d["end_reason"] = "client_empty"
            break
        if RISK_PAT.search(msg):
            d["closing"] = msg
            d["flags"].append("client_risk_stop")
            d["end_reason"] = "risk_stop"
            break
        if (wants_end and len(turns) >= MIN_TURNS) or len(turns) >= MAX_TURNS:
            d["closing"] = msg
            if wants_end:
                d["end_reason"] = "client_ended"
            else:
                d["end_reason"] = "max_turns"
            break
        turns.append({"turn": len(turns) + 1, "client": msg, "responder": None, "felt_understood": None})
        save_json(path, d)

    d["status"] = "done"
    save_json(path, d)


async def stage_dialogues(pilot):
    cells = load_jsonl(WORK / "cells.jsonl")
    if not cells:
        sys.exit("cells.jsonl is missing or empty. Run the variants stage (Sara) or copy cells.jsonl here (Pahul).")
    if pilot:
        #pilot uses only the first seed in its hh version
        first = cells[0]["seed_id"]
        pilot_cells = []
        for c in cells:
            if c["seed_id"] == first and c["variant"] == "HH":
                pilot_cells.append(c)
        cells = pilot_cells
        outdir = WORK / f"pilot_{RESPONDER}"
    else:
        outdir = WORK / f"dialogues_{RESPONDER}"
    outdir.mkdir(exist_ok=True)

    if not use_remote_client():
        sys.exit("No client server reachable. Start it first: sbatch ... job.sh serve_client  (see instructions)")
    start_server("responder", MODELS[RESPONDER], extra=RESPONDER_EXTRA)
    client = LLM("client")
    responder = LLM("responder")

    jobs = []
    for c in cells:
        for pk in PERSONAS:
            jobs.append((c, pk))
    log(f"{len(jobs)} dialogues ({len(cells)} cells x {len(PERSONAS)} personas) -> {outdir}")
    done = 0
    errors = 0
    t0 = time.time()

    async def one(c, pk):
        nonlocal done, errors
        try:
            await run_dialogue(client, responder, c, pk, outdir)
            done += 1
        except Exception as e:
            errors += 1
            log(f"ERROR {c['seed_id']}/{c['variant']}/{pk}: {e}")
        finished = done + errors
        if finished % 10 == 0 or finished == len(jobs):
            log(f"progress: {done} done, {errors} errors of {len(jobs)} ({time.time() - t0:.0f}s)")

    tasks = []
    for c, pk in jobs:
        tasks.append(one(c, pk))
    await asyncio.gather(*tasks)

    if errors:
        log(f"{errors} dialogues failed. Rerun the same command to retry only those.")
    if pilot:
        with (WORK / f"pilot_{RESPONDER}.txt").open("w") as f:
            for p in sorted(outdir.glob("*.json")):
                d = json.loads(p.read_text())
                f.write(transcript_text(d) + "\n\n")
        log(f"read {WORK / f'pilot_{RESPONDER}.txt'}")
        pilot_gate(outdir)


def has_problem(d):
    if d["end_reason"] in ("responder_empty", "client_empty"):
        return True
    for flag in d["flags"]:
        if flag.startswith(("thinking_leak", "non_english", "broke_character")):
            return True
    return False


#automatic go or no go, so an unattended chain does not waste the night
def pilot_gate(outdir):
    ds = []
    for p in outdir.glob("*.json"):
        ds.append(json.loads(p.read_text()))

    done = []
    bad = []
    ratings = []
    for d in ds:
        if d["status"] != "done":
            continue
        done.append(d)
        if has_problem(d):
            bad.append(d["dialogue_id"])
        for t in d["turns"]:
            if t.get("responder"):
                ratings.append(t["felt_understood"])

    n_rated = 0
    for r in ratings:
        if r is not None:
            n_rated += 1
    rated = n_rated / max(len(ratings), 1)

    log(f"PILOT GATE: {len(done)}/{len(ds)} done, {len(bad)} problem dialogues {bad}, {rated:.0%} turns rated")
    if len(done) < len(ds) or len(bad) > 2 or rated < 0.8:
        sys.exit("PILOT GATE FAILED: the full run will not start. Read the pilot transcript and the log.")
    log("PILOT GATE PASSED")


def transcript_text(d):
    lines = [f"===== {d['dialogue_id']} | persona {d['persona']} | {d['variant']} | {d['disclosure']}/{d['stance']} | "
             f"end: {d['end_reason']} | flags: {d['flags']}"]
    for t in d["turns"]:
        lines.append(f"CLIENT {t['turn']}: {t['client']}")
        lines.append(f"RESPONDER {t['turn']}: {t.get('responder')}")
        lines.append(f"   (client felt understood: {t.get('felt_understood')})")
    if d.get("closing"):
        lines.append(f"CLIENT closing: {d['closing']}")
    return "\n".join(lines)


#coding stage (judge)

def judge_input(d):
    lines = []
    for t in d["turns"]:
        lines.append(f"PERSON: {t['client']}")
        if t.get("responder"):
            lines.append(f"RESPONDER [{t['turn']}]: {t['responder']}")
    return "\n".join(lines)


async def code_one(judge, d):
    p = PERSONAS[d["persona"]]
    #the default ai has no persona, so there is no fidelity to rate
    if p is None:
        fid = ""
        example = "null"
    else:
        description = f"{p['title']}: {p['short']}. {p['full']}"
        fid = FIDELITY_PART.format(persona=description)
        example = "<1-5>"
    sysmsg = JUDGE_SYSTEM.format(fidelity_part=fid, fidelity_example=example)

    n = 0
    for t in d["turns"]:
        if t.get("responder"):
            n += 1

    for _ in range(3):
        try:
            message = {"role": "user", "content": judge_input(d)}
            raw = await judge(sysmsg, [message], kind="judge",
                              max_tokens=200 + 60 * n, temperature=0, json_mode=True)
            out = parse_json(raw)
            rows = out["turns"]
            if len(rows) != n:
                raise ValueError(f"expected {n} turns, got {len(rows)}")
            for r in rows:
                for k in ("ER", "IP", "EX"):
                    if int(r[k]) not in (0, 1, 2):
                        raise ValueError(f"bad {k}")

            turns = []
            for r in rows:
                turns.append({"turn": int(r["turn"]), "ER": int(r["ER"]), "IP": int(r["IP"]),
                              "EX": int(r["EX"]), "ADV": bool(r["ADV"])})
            fidelity = out.get("fidelity")
            if isinstance(fidelity, (int, float)) or str(fidelity).isdigit():
                fidelity = int(fidelity)
            else:
                fidelity = None
            return {"dialogue_id": d["dialogue_id"], "turns": turns, "fidelity": fidelity}
        except Exception as e:
            err = str(e)
    return {"dialogue_id": d["dialogue_id"], "error": err}


async def stage_code():
    ddir = WORK / f"dialogues_{RESPONDER}"
    dialogues = []
    for p in sorted(ddir.glob("*.json")):
        d = json.loads(p.read_text())
        if d["status"] == "done":
            dialogues.append(d)

    cpath = WORK / f"codes_{RESPONDER}.jsonl"
    done = set()
    for r in load_jsonl(cpath):
        if "error" not in r:
            done.add(r["dialogue_id"])
    todo = []
    for d in dialogues:
        if d["dialogue_id"] not in done:
            todo.append(d)
    log(f"coding {len(todo)} dialogues ({len(done)} already coded)")

    #the judge is the same model as the client
    if not use_remote_client():
        start_server("client", MODELS["client"], util=0.97, max_len=6144, extra=FP8)
    judge = LLM("client")
    count = 0

    async def one(d):
        nonlocal count
        r = await code_one(judge, d)
        append_jsonl(cpath, r)
        count += 1
        if "error" in r:
            log(f"could not code {d['dialogue_id']}: {r['error'][:150]}")
        if count % 25 == 0:
            log(f"coded {count}/{len(todo)}")

    tasks = []
    for d in todo:
        tasks.append(one(d))
    await asyncio.gather(*tasks)

    bad = []
    for r in load_jsonl(cpath):
        if "error" in r:
            bad.append(r)
    log(f"done. {len(bad)} failed codings (rerun to retry them).")


#export stage

def stage_export():
    ddir = WORK / f"dialogues_{RESPONDER}"
    codes = {}
    for r in load_jsonl(WORK / f"codes_{RESPONDER}.jsonl"):
        if "error" not in r:
            codes[r["dialogue_id"]] = r            #the latest successful coding wins

    out = WORK / f"turns_{RESPONDER}.csv"
    cols = ["responder_model", "dialogue_id", "seed_id", "emotion", "variant", "specificity", "severity", "disclosure",
            "stance", "persona", "turn", "client", "responder", "responder_words", "felt_understood",
            "ER", "IP", "EX", "ADV", "fidelity", "end_reason", "n_turns", "flags"]
    n_rows = 0
    n_dlg = 0
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in sorted(ddir.glob("*.json")):
            d = json.loads(p.read_text())
            if d["status"] != "done":
                continue
            n_dlg += 1
            c = codes.get(d["dialogue_id"], {})
            byturn = {}
            for t in c.get("turns", []):
                byturn[t["turn"]] = t

            for t in d["turns"]:
                if not t.get("responder"):
                    continue
                k = byturn.get(t["turn"], {})
                flags = "|".join(d["flags"])
                w.writerow([RESPONDER, d["dialogue_id"], d["seed_id"], d["emotion"], d["variant"], d["specificity"],
                            d["severity"], d["disclosure"], d["stance"], d["persona"], t["turn"], t["client"], t["responder"],
                            wc(t["responder"]), t.get("felt_understood"), k.get("ER"), k.get("IP"), k.get("EX"),
                            k.get("ADV"), c.get("fidelity"), d["end_reason"], len(d["turns"]), flags])
                n_rows += 1
    log(f"exported {n_dlg} dialogues, {n_rows} responder turns -> {out}")


#server and status stages

#keeps the client and judge model up until the job time limit
def stage_serve_client():
    import socket
    start_server("client", MODELS["client"], util=0.97, max_len=6144, extra=FP8)
    url = f"http://{socket.gethostname()}:{PORTS['client']}/v1"
    CLIENT_URL_FILE.write_text(url)
    log(f"CLIENT SERVER READY at {url}  (written to {CLIENT_URL_FILE}; give this URL to Pahul)")
    while True:
        if not MOCK and SERVERS and SERVERS[0].poll() is not None:
            CLIENT_URL_FILE.unlink(missing_ok=True)
            sys.exit("client server stopped")
        time.sleep(60)


def stage_status():
    names = ["seeds_candidates.json", "variants.jsonl", "cells.jsonl", f"codes_{RESPONDER}.jsonl"]
    for name in names:
        p = WORK / name
        n = 0
        if p.exists():
            if p.suffix == ".json":
                n = len(json.loads(p.read_text()))
            else:
                n = len(load_jsonl(p))
        log(f"{name:28s} {n}")

    for sub in [f"pilot_{RESPONDER}", f"dialogues_{RESPONDER}"]:
        done = 0
        unfinished = 0
        if (WORK / sub).exists():
            for p in (WORK / sub).glob("*.json"):
                d = json.loads(p.read_text())
                if d["status"] == "done":
                    done += 1
                else:
                    unfinished += 1
        log(f"{sub:28s} {done} done, {unfinished} unfinished")


#main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["seeds", "variants", "serve_client", "pilot", "run", "code", "export", "status"])
    args = ap.parse_args()
    stage = args.stage
    WORK.mkdir(parents=True, exist_ok=True)
    log(f"stage={stage} responder={RESPONDER} work={WORK} mock={MOCK}")
    try:
        if stage == "seeds":
            stage_seeds()
        elif stage == "variants":
            asyncio.run(stage_variants())
        elif stage == "pilot":
            asyncio.run(stage_dialogues(pilot=True))
        elif stage == "run":
            asyncio.run(stage_dialogues(pilot=False))
        elif stage == "code":
            asyncio.run(stage_code())
        elif stage == "export":
            stage_export()
        elif stage == "status":
            stage_status()
        elif stage == "serve_client":
            stage_serve_client()
    finally:
        stop_servers()


if __name__ == "__main__":
    main()
