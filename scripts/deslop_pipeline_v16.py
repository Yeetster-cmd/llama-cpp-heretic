#!/usr/bin/env python3
"""Deslop dataset builder v2.

One Start button does:
  phase 1  draft N scenes with ARA v7 loaded (creativity), temp 0.85, thinking off
  phase 2  surgical cleanup: only the flagged sentences are regenerated, everything
           else is copied byte-for-byte, then hard-checked

Outputs are append-only JSONL (resumable) plus the ARA-ready pair files
"USER ||| ASSISTANT". Every accepted/rejected pair carries its own check report.

Edit PATTERN_LIST and the thresholds below; nothing else needs touching.
"""
import os, sys, re, json, time, math, threading, subprocess, urllib.request, difflib
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
LORA_V7 = BASE + "/simpo_exp/gemma4-31b-v15.1-balanced-dpo.lora.gguf"
PROMPTS_FILE = BASE + "/datasets/rsi_rp_prompts_2000.txt"

DRAFTS_FILE = BASE + "/v16_drafts.jsonl"      # phase 1 output
PAIRS_FILE  = BASE + "/v16_pairs.jsonl"       # phase 2 output (accepted + rejected)
REPORT_FILE = BASE + "/v16_report.json"       # running stats
SERVER_LOG  = BASE + "/v16_llama_server.log"
WEBUI_LOG   = BASE + "/v16_webui.log"
DS_DIR      = BASE + "/datasets"
GOOD_TXT    = DS_DIR + "/deslop_v16_good.txt"
BAD_TXT     = DS_DIR + "/deslop_v16_bad.txt"
CHANGES_JSONL = DS_DIR + "/deslop_v16_changes.jsonl"
HOLDOUT_TXT = DS_DIR + "/v10_heldout_prompts.txt"

SERVER_PORT = 8091
WEBUI_PORT  = 8099
HOLDOUT_FROM = 1601   # prompt ids >= this are evaluation only, never written to the fit files

# ---------------------------------------------------------------- knobs / checks
DEFAULTS = {
    "mode": "sentence",       # "sentence" = regenerate only flagged sentences (rest copied verbatim)
    "start": int(os.environ.get("V16_START", "1")),  # 1-based first prompt number (513-1024 already done)
    "limit": 5,             # number of fresh prompts to draft & clean
    "slots": int(os.environ.get("V10_SLOTS", "2")),
    "draft_temp": 0.85,
    "draft_thinking": False,
    "draft_max_tokens": 750,
    "lora_scale": 1.0,
    "lora_in_phase2": False,
    "edit_temp": 0.3,
    # thinking costs several times the tokens per edit for a phrase swap, and its reasoning
    # block competes with the answer for max_tokens - that starvation emptied 787/857 attempts.
    "edit_thinking": os.environ.get("V10_EDIT_THINKING", "0") != "0",
    "edit_retries": 2,
    "redo_rejected": 1,         # 1 = re-attempt scenes whose only pair record was rejected
    "ngl": int(os.environ.get("V10_NGL", "99")),   # 99 = full GPU; lower only to share VRAM (slow)
    "gpu": int(os.environ.get("V10_CVD", "-1")),   # -1 = both cards; 0/1 = pin llama-server to one card
    "sm": os.environ.get("V10_SM", "layer"),       # llama.cpp split mode when both cards are visible
}
CHECKS = {
    "max_sent_words": 60,      # sentences longer than this are not flagged (cannot be patched cleanly)
    "min_identical_scene": 0.95,   # scene mode: fraction of draft words that must survive verbatim
    "min_identical_sentence": 0.50,# sentence mode: sanity floor only (unflagged text is copied verbatim)
    "min_sent_keep": 0.35,         # replacement must keep this share of the original sentence's words
    "len_band": (0.88, 1.12),      # accepted scene length ratio vs draft (want mean near 1.00)
    "sent_len_lo": 0.70,           # replacement sentence words / original sentence words (allows dropping 1-2 words on short sentences)
    "sent_len_hi": 1.20,
    "no_added_emdash": True,
    "keep_dialogue": True,
    "require_change": True,
}

DRAFTER_SYS = """You are a creative writer creating new, non-professional prose. You are allowed to surprise the user and to be random.
Use everyday, casual and realistic language. Use subtext and nuance within dialogue. Use informal language. The environment can be a character in itself, but don't over-dramatize it. Use complex sentences and commas. Output only the story/text.

Write in grounded, direct prose with varied sentence length and concrete detail.
Avoid paired coordinate adjectives ("cold, sterile air", "low, distant hum") and contrastive framing ("It wasn't X; it was Y", "They weren't the X kind; they were the Y kind"). State what things are directly."""

EDIT_SENT_SYS = """You are a copy editor. You receive ONE sentence from a story, the sentences around it for context, and the exact phrases in that sentence that must be removed.

Replace only the listed phrases. Keep exactly: the same characters and names, the same events, the same point of view, the same tense, the same meaning, the same amount of information.

Rules:
- Do not add or remove events, description, or detail.
- Do not restyle or improve any other part of the sentence.
- For (adj_adj) phrases like "a cold, sterile room": NEVER output another "adj, adj noun" pair with a comma between two adjectives. Drop one adjective ("a cold room") or rephrase ("a cold room that smelled sterile").
- For (antithesis) phrases like "wasn't just X; it was Y", "didn't look like X; she looked like Y", "not X, but Y", or "didn't X. Instead, Y": remove the negation/contrast framing and state directly what happened or what it is (e.g. "She looked like a student..." instead of "She didn't look like a villain; she looked like a student...").
- Target length: within 5 words of the original sentence.
- Never use an em dash. Use a comma, colon or full stop instead.
- Keep contractions as contractions ("didn't", not "did not").
- If the sentence contains spoken dialogue, keep the quotation marks and keep the spoken words unless the phrase to remove is inside the speech.

Output ONLY the replacement sentence. No explanation, no quotes around the whole sentence, no bullets, no labels."""

EDIT_SCENE_SYS = """You are a copy editor. You receive a story and a numbered list of the sentences in it that contain phrases which must be removed.

Copy the story. Replace ONLY the flagged sentences, and within them replace only the offending phrases. Every other sentence must be reproduced character for character.

Keep exactly: the same characters and names, the same events, the same point of view, the same tense, the same paragraph order, the same total length.

Rules:
- Do not add or remove events, description, or detail.
- Do not restyle or improve anything that is not flagged.
- Never use an em dash.
- Keep contractions as contractions.
- Output the full story only. No explanation, no labels, no bullets."""

# ------------------------------------------------------------------- slop radar
# name -> list of regexes. Edit freely; this list is what phase 2 is told to remove.
PATTERN_LIST = {
    "adj_adj":     [r"\b(a|an|the|his|her|their|its)\s+[a-z]{3,14},\s+(?!(?:and|but|or|so|yet|nor|for|the|a|an|his|her|their|its|this|that|these|those|which|who|whom|whose|where|when|while|then|than|just|only|even|still|both|all|not|no|never|with|from|into|onto|over|under|through|before|after|because|though|although|until|unless|since|like|as|he|she|they|it|we|you|there|here)\b)(?![a-z]+ing\b)[a-z]{3,14}\s+(?!(?:and|but|or|the|a|an|to|of|in|on|at|by|for|with|from|into|that|which|who|was|were|is|are|had|have)\b)[a-z]{3,16}\b"],
    "antithesis":  [r"(wasn't|weren't|didn't|isn't|aren't) just\b",
                    r"not just\b.{1,50}(;|\.|,)\s*(it|he|she|they)",
                    r"weren't the .{1,35} kind",
                    r"(It|He|She|They) (wasn't|weren't|didn't) .{1,50}[;.]\s*(it|he|she|they|instead)\b",
                    r"\bnot\s+[a-z]{3,16},\s+but\s+(a|an|the)\b",
                    r"\bInstead,\s+(it|he|she|they)\b",
                    r"\bdid not\s+[^.;!?\n]{2,45}[.;]\s+(he|she|it|they|the)\b"],
    "cliche":      [r"\bozone\b", r"\bold pennies\b", r"\bheart hammer", r"\bheart pound", r"\bheart[- ]stopping\b",
                    r"\bjolt of electricity\b", r"\b(dragged through|handful of) gravel\b", r"\bbarely a whisper\b",
                    r"\brhythmic\b", r"\bthrum", r"\bclinical\b", r"\bsterile\b", r"\bknowing (smile|glint)\b",
                    r"\bcalibrat(e|ing|ion)\b", r"\bfeedback loop\b", r"\bthousand suns\b", r"\bin sync with\b",
                    r"\bhummed\b|\bhumming\b|\bdistant hum\b", r"\bobsidian\b", r"\bguttural\b", r"\bcrimson\b",
                    r"\bsilhouette\b", r"\bsymphony\b", r"\bmetallic\b", r"\boppressive\b", r"\bhypnotic\b",
                    r"\bsolitude\b", r"\bghostly\b", r"\breckoning\b", r"\bvisceral\b", r"\bcacophony\b",
                    r"\bmarrow\b", r"\btempest\b", r"\bsuffocating\b", r"\bpearlescent\b", r"\bthick with\b",
                    r"\bheavy with\b", r"\bsoles of (his|her|their) boots\b", r"\bbones of the\b",
                    r"\bfaceted diamond\b", r"\bhint of a smile\b", r"\bbreath (hitched|hitching|caught|catching)\b",
                    r"\bknuckles (turning )?white\b", r"\bshiver (ran|run|running) down\b", r"\bjaw clenched\b",
                    r"\bmischievous glint\b", r"\bair between them\b", r"\bfocused (intensity|curiosity)\b",
                    r"\bpracticed confidence\b", r"\bgrim determination\b", r"\bpanic flared\b",
                    r"\bfor a heartbeat\b", r"\bchurning maw\b", r"\ba dance of\b", r"\bdelve\b",
                    r"\btapestry\b", r"\btestament\b", r"\bever[- ]evolving\b", r"\bparadigm shift\b",
                    r"\bpalette of\b", r"\bscent of\b", r"\ba flicker of\b", r"\bghost of a smile\b",
                    r"\bvoice (had )?drop(ped|ping) an octave\b", r"\bpredatory\b", r"\bsnapped (his|her|their) head\b", r"\bswallowed hard\b",
                    r"\beyes widen(ed|ing)\b", r"\bsmelled like [a-z]+ and [a-z]+\b", r"\bchill ran down\b",
                    r"\bglint in (his|her|their) eyes?\b", r"\bthe last thing\b.{1,35}\bremembered\b",
                    r"\bwhen consciousness finally returned\b", r"\bcalibrations?\b"],
    "emdash":      [r"\u2014"],
    "ai_name":     [r"\b(Elias|Arthur|Thorne|Miller|Kaelen|Lyra|Vance|Clara|Oakhaven)\b"],
}
PATTERNS = {k: [re.compile(p, re.I) for p in v] for k, v in PATTERN_LIST.items()}
# names cannot be fixed one sentence at a time (the character is named throughout the scene),
# so they are measured and then handled by the whole-scene rename pass below.
FLAG_PATTERNS = {k: v for k, v in PATTERNS.items() if k not in ("ai_name",)}
NAME_SWAPS = ["Rudy", "Marlene", "Dez", "Okafor", "Priya", "Havel", "Sal", "Tammy", "Ravi",
              "Nils", "Wanda", "Cormac", "Yusuf", "Delphine", "Bo", "Ines"]
SENT_SPLIT = re.compile(r"(?<=[.!?…])([ \t\n]+)")

# ------------------------------------------------------------------ shared state
LOCK = threading.Lock()
STOP = threading.Event()
PROC = None
STATE = {
    "running": False, "phase": "IDLE - click Start", "error": "",
    "mode": DEFAULTS["mode"], "total": 0, "draft_done": 0, "pair_done": 0,
    "accepted": 0, "rejected": 0, "sent_edits": 0, "sent_fail": 0,
    "phase_start": 0.0, "phase_base": 0, "eta_draft_s": 0.0, "eta_edit_s": 0.0,
    "tot_draft_words": 0, "tot_clean_words": 0,
    "tot_pat_draft": 0, "tot_pat_clean": 0,
    "sum_ident": 0.0, "sum_lenr": 0.0,
    "latest": {"prompt": "", "draft": "", "clean": "", "changes": []},
    "log": [],
}

def note(msg):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    with LOCK:
        STATE["log"].append(line)
        STATE["log"] = STATE["log"][-200:]
    print(line, flush=True)

# ------------------------------------------------------------------- text engine
def split_exact(text):
    """-> list of (kind, text) with kind 's' sentence / 'w' whitespace glue. ''.join rebuilds text."""
    parts, out = SENT_SPLIT.split(text), []
    for i, piece in enumerate(parts):
        if piece:
            out.append(("w" if i % 2 else "s", piece))
    return out

def rebuild(parts):
    return "".join(p[1] for p in parts)

def norm(t):
    return t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')

def find_patterns(text, pats=None):
    """-> list of dicts {name, text, span} for every pattern hit."""
    hits = []
    low = norm(text)
    for name, regs in (pats or PATTERNS).items():
        for r in regs:
            for m in r.finditer(low):
                hits.append({"name": name, "text": text[m.start():m.end()], "span": (m.start(), m.end())})
    return hits

def count_patterns(text):
    c = {}
    for h in find_patterns(text):
        c[h["name"]] = c.get(h["name"], 0) + 1
    return c

def total_pat(counts):
    return sum(counts.values())

def flag_sentences(parts, flags_pat=None):
    """-> {part_index: [hit, ...]} for sentences containing at least one flaggable pattern."""
    flags = {}
    for i, (kind, txt) in enumerate(parts):
        if kind != "s" or not txt.strip():
            continue
        if len(txt.split()) > CHECKS["max_sent_words"]:
            continue
        for h in find_patterns(txt, flags_pat or FLAG_PATTERNS):
            flags.setdefault(i, []).append(h)
    return flags

def find_names(text):
    return sorted({h["text"] for h in find_patterns(text, {k: v for k, v in PATTERNS.items() if k == "ai_name"})})

def rename_names(text, rid, prompt):
    """Deterministic whole-scene rename of the model's favourite names. Skips names the
    prompt itself asked for. Returns (new_text, [(old, new), ...])."""
    low_prompt = norm(prompt)
    swaps = []
    for old in find_names(text):
        if old.lower() in low_prompt:
            continue
        new = NAME_SWAPS[(rid + sum(ord(c) for c in old)) % len(NAME_SWAPS)]
        if new in text or new.lower() in text.lower():
            new = NAME_SWAPS[(NAME_SWAPS.index(new) + 3) % len(NAME_SWAPS)]
            if new in text:
                continue
        text = re.sub(r"\b%s\b" % re.escape(old), new, text)
        swaps.append((old, new))
    return text, swaps

def identical_ratio(a, b):
    aw, bw = a.split(), b.split()
    if not aw:
        return 0.0
    eq = sum(bl.size for bl in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_matching_blocks())
    return eq / len(aw)

def similarity(a, b):
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()

# ---------------------------------------------------------------------- checks
def check_sentence(orig, repl):
    if not repl or len(repl) > 900:
        return "empty_or_too_long"
    if repl.startswith("```") or "\n\n" in repl:
        return "not_a_sentence"
    for junk in ("Here is", "Replacement", "SENTENCE:", "Original", '"', "*"):
        if repl.strip().startswith(junk) and not orig.strip().startswith(junk):
            return "wrapper_text"
    wo, wr = len(orig.split()), len(repl.split())
    if wo and not (CHECKS["sent_len_lo"] * wo <= wr <= CHECKS["sent_len_hi"] * wo):
        return "sentence_len_%0.2f" % (wr / wo)
    if CHECKS["no_added_emdash"] and repl.count("\u2014") > orig.count("\u2014"):
        return "added_emdash"
    if CHECKS["keep_dialogue"] and orig.count('"') >= 2 and repl.count('"') < 2:
        return "dropped_dialogue"
    for h in find_patterns(repl, FLAG_PATTERNS):
        return "pattern_remains_" + h["name"]
    if similarity(orig, repl) < CHECKS["min_sent_keep"]:
        return "restyled_sentence"
    if CHECKS["require_change"] and norm(repl).strip() == norm(orig).strip():
        return "unchanged"
    return ""

def check_scene(draft, clean, min_identical):
    if not clean:
        return "empty"
    ir = identical_ratio(draft, clean)
    if ir < min_identical:
        return "rewrote_too_much_%0.2f" % ir
    r = len(clean.split()) / max(1, len(draft.split()))
    lo, hi = CHECKS["len_band"]
    if not (lo <= r <= hi):
        return "scene_len_%0.2f" % r
    if CHECKS["no_added_emdash"] and clean.count("\u2014") > draft.count("\u2014"):
        return "added_emdash"
    if CHECKS["keep_dialogue"] and draft.count('"') > 4 and clean.count('"') < draft.count('"') - 4:
        return "dropped_dialogue"
    for h in find_patterns(clean):
        return "pattern_remains_" + h["name"]
    return ""

# ------------------------------------------------------------------ llama-server
def gpu_line():
    try:
        return subprocess.check_output(["nvidia-smi", "--format=csv,noheader",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total"], text=True, timeout=4).strip()
    except Exception:
        return "nvidia-smi unavailable"

def squatters():
    """Who else is holding VRAM, so a CUDA OOM is explainable instead of cryptic."""
    out = []
    try:
        q = subprocess.check_output(["nvidia-smi", "--format=csv,noheader,nounits",
                                     "--query-compute-apps=pid,used_memory"], text=True, timeout=5)
        for line in q.strip().splitlines():
            if not line.strip():
                continue
            pid, mb = [x.strip() for x in line.split(",")]
            try:
                cmd = subprocess.check_output(["ps", "-o", "args=", "-p", pid], text=True, timeout=4).strip()
            except Exception:
                cmd = "?"
            out.append("pid %s holds %s MB: %s" % (pid, mb, cmd[:150]))
    except Exception:
        pass
    return out

def kill_server():
    global PROC
    if PROC is not None:
        try:
            PROC.terminate(); PROC.wait(timeout=6)
        except Exception:
            try: PROC.kill()
            except Exception: pass
        PROC = None
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

def start_server(lora=None, scale=0.75, slots=2, ngl=99):
    global PROC
    kill_server(); time.sleep(1.5)
    cmd = [LLAMA_SERVER, "-m", MODEL, "-ngl", str(ngl), "-c", str(4096 * slots), "-np", str(slots),
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--host", "127.0.0.1", "--port", str(SERVER_PORT)]
    # both cards visible: spread the layers instead of stacking the whole model on one
    # (last run put all 15.2 GB on the 16 GB card, left the 12 GB card idle, ran at 18 tok/s)
    sm = os.environ.get("V10_SM", "layer")
    if sm != "none" and not os.environ.get("V10_CVD"):
        cmd += ["-sm", sm]
    if lora:
        cmd += ["--lora-scaled", "%s:%.2f" % (lora, scale)]
    logf = open(SERVER_LOG, "w")
    note("starting llama-server (%s, ngl=%d, slots=%d%s)" % (
        "LoRA %.2f" % scale if lora else "no LoRA", ngl, slots,
        ", cuda visible=" + os.environ["V10_CVD"] if os.environ.get("V10_CVD") else ""))
    for s in squatters():
        note("VRAM in use -> " + s)
    env = dict(os.environ)
    if os.environ.get("V10_CVD"):
        env["CUDA_VISIBLE_DEVICES"] = os.environ["V10_CVD"]
    PROC = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=logf, env=env)
    for _ in range(200):
        if STOP.is_set():
            kill_server(); return None
        if PROC.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(open(SERVER_LOG, errors="replace").read().splitlines()[-6:])
            except Exception:
                pass
            raise RuntimeError("llama-server exited early. VRAM holders: %s | log tail: %s"
                               % ("; ".join(squatters()) or "none", tail.replace("\n", " | ")))
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % SERVER_PORT, timeout=2) as r:
                if r.status == 200:
                    return PROC
        except Exception:
            time.sleep(1.5)
    raise RuntimeError("llama-server health timeout")

def chat(sys_prompt, user_prompt, max_tokens, temp, thinking):
    payload = json.dumps({
        "model": "gemma4",
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        "max_tokens": max_tokens, "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }).encode("utf-8")
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % SERVER_PORT,
                                         data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            last = e; time.sleep(3)
    raise RuntimeError("chat failed: %s" % last)

# --------------------------------------------------------------------- io utils
def load_jsonl(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line); out[r["id"]] = r
                except Exception:
                    pass
    return out

def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def one_line(t):
    return re.sub(r"\s+", " ", t).strip()

def load_prompts():
    with open(PROMPTS_FILE, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

# ----------------------------------------------------------------- phase workers
def do_draft(rid, prompt, cfg):
    if STOP.is_set():
        return None
    txt = chat(DRAFTER_SYS, prompt, int(cfg["draft_max_tokens"]), float(cfg["draft_temp"]), cfg["draft_thinking"])
    parts = split_exact(txt)
    flags = flag_sentences(parts)
    rec = {"id": rid, "prompt": prompt, "draft": txt, "words": len(txt.split()),
           "pat": count_patterns(txt), "flagged": len(flags)}
    append_jsonl(DRAFTS_FILE, rec)
    with LOCK:
        STATE["draft_done"] += 1
        STATE["tot_draft_words"] += rec["words"]
        STATE["tot_pat_draft"] += total_pat(rec["pat"])
    return rec

def edit_sentence(parts, idx, hits, cfg):
    ctx_b = parts[idx - 1][1] if idx >= 1 and parts[idx - 1][0] == "s" else ""
    ctx_a = parts[idx + 1][1] if idx + 1 < len(parts) and parts[idx + 1][0] == "s" else ""
    orig = parts[idx][1]
    phrases = ", ".join(sorted({h["text"] for h in hits}))
    names = ", ".join(sorted({h["name"] for h in hits}))
    msg = ("PHRASES TO REMOVE (pattern kind in brackets):\n" + phrases + "  (" + names + ")\n\n"
           + ("CONTEXT BEFORE: " + ctx_b + "\n" if ctx_b else "")
           + "TARGET SENTENCE: " + orig + "\n"
           + ("CONTEXT AFTER: " + ctx_a + "\n" if ctx_a else "")
           + "\nReplacement sentence:")
    words = len(orig.split())
    # a thinking block is billed against max_tokens too: if the budget only covers the
    # sentence, the model burns it all on reasoning and returns an empty answer.
    budget = max(200, words * 4 + 140) + (900 if cfg["edit_thinking"] else 0)
    temp = float(cfg["edit_temp"])
    think = bool(cfg["edit_thinking"])
    cur_msg = msg
    for attempt in range(int(cfg["edit_retries"]) + 1):
        repl = chat(EDIT_SENT_SYS, cur_msg, budget, min(1.0, temp + 0.15 * attempt), think)
        repl = repl.strip().strip("`").strip()
        bad = check_sentence(orig, repl)
        if not bad:
            return repl, "", attempt, round(similarity(orig, repl), 3)
        if bad == "empty_or_too_long" and think:
            think = False          # reasoning starved the answer: retry the plain way
        else:
            rem = ", ".join(sorted({h["text"] for h in find_patterns(repl, FLAG_PATTERNS)}))
            fb = ("\n\nPREVIOUS ATTEMPT REJECTED (" + bad + ")"
                  + (": it still matched [" + rem + "]. Remove that pattern completely." if rem else ".")
                  + "\nTry again. Replacement sentence:")
            cur_msg = msg + fb
    return None, bad, attempt, 0.0

def do_edit(rec, cfg):
    if STOP.is_set():
        return None
    draft, parts = rec["draft"], split_exact(rec["draft"])
    changes = []
    min_id = CHECKS["min_identical_scene"] if cfg["mode"] == "scene" else CHECKS["min_identical_sentence"]
    if cfg["mode"] == "scene":
        flags = flag_sentences(parts)
        listing = "\n".join("%d. %s   [remove: %s]" % (
            n, parts[i][1], ", ".join(sorted({h["text"] for h in hits})))
            for n, (i, hits) in enumerate([(i, h) for i, h in sorted(flags.items())], 1))
        tgt = len(draft.split())
        msg = ("Sentences to fix:\n%s\n\nTotal length target: %d words (the story below is %d words).\n\nSTORY:\n%s\n\nFixed story:"
               % (listing, tgt, tgt, draft))
        clean = chat(EDIT_SCENE_SYS, msg, int(tgt * 2.2) + 400 + (1500 if cfg["edit_thinking"] else 0),
                     float(cfg["edit_temp"]), cfg["edit_thinking"])
        changes.append({"mode": "scene", "reason": ""})
    else:
        flags = flag_sentences(parts)
        for idx in sorted(flags):
            if STOP.is_set():
                return None
            repl, bad, tries, keep = edit_sentence(parts, idx, flags[idx], cfg)
            changes.append({"i": idx, "patterns": sorted({h["name"] for h in flags[idx]}),
                            "phrases": sorted({h["text"] for h in flags[idx]}),
                            "before": parts[idx][1], "after": repl, "reason": bad,
                            "tries": tries, "keep": keep})
            if repl is not None:
                parts[idx] = ("s", repl)
        # nothing but flagged sentences may have moved
        orig = split_exact(draft)
        bad = "splice_corruption" if (len(orig) != len(parts) or any(
                i not in flags and parts[i] != orig[i] for i in range(len(orig)))) else ""
        clean = rebuild(parts)
    # whole-scene rename of the model's pet names (cannot be done one sentence at a time)
    clean, swaps = rename_names(clean, rec["id"], rec["prompt"])
    if swaps:
        changes.append({"kind": "rename", "swaps": ["%s->%s" % s for s in swaps], "reason": ""})
    bad = bad or check_scene(draft, clean, min_id)
    if bad:
        for c in changes:
            c["reason"] = c["reason"] or bad
    ir = identical_ratio(draft, clean)
    lr = len(clean.split()) / max(1, len(draft.split()))
    edited = any(c.get("after") for c in changes) or bool(swaps)
    ok = (bad == "") and (edited if cfg["mode"] != "scene" else True)
    out = {"id": rec["id"], "prompt": rec["prompt"], "draft": draft, "clean": clean,
           "ok": bool(ok), "reason": bad, "identical": round(ir, 4), "len_ratio": round(lr, 4),
           "pat_draft": count_patterns(draft), "pat_clean": count_patterns(clean),
           "mode": cfg["mode"], "changes": [c for c in changes if c.get("before") or c.get("kind") or c.get("reason")]}
    append_jsonl(PAIRS_FILE, out)
    if ok:
        flat_p, flat_b, flat_g = one_line(rec["prompt"]), one_line(draft), one_line(clean)
        if rec["id"] < HOLDOUT_FROM:
            with open(BAD_TXT, "a", encoding="utf-8") as f: f.write(flat_p + " ||| " + flat_b + "\n")
            with open(GOOD_TXT, "a", encoding="utf-8") as f: f.write(flat_p + " ||| " + flat_g + "\n")
            with open(CHANGES_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": rec["id"],
                    "sites": [{"i": c["i"], "before": c.get("before", ""), "after": c.get("after", ""),
                               "patterns": c.get("patterns", [])} for c in out["changes"] if c.get("after")]},
                    ensure_ascii=False) + "\n")
        else:
            with open(HOLDOUT_TXT, "a", encoding="utf-8") as f:
                f.write(rec["prompt"] + "\n")
    with LOCK:
        STATE["pair_done"] += 1
        STATE["accepted" if ok else "rejected"] += 1
        STATE["sum_ident"] += ir
        STATE["sum_lenr"] += lr
        STATE["tot_clean_words"] += len(clean.split())
        STATE["tot_pat_clean"] += total_pat(count_patterns(clean))
        STATE["sent_edits"] += sum(1 for c in changes if c.get("after"))
        STATE["sent_fail"] += sum(1 for c in changes if not c.get("after") and c.get("before"))
        STATE["latest"] = {"prompt": rec["prompt"], "draft": draft[:1200], "clean": clean[:1200],
                           "changes": [{"before": c.get("before", ""), "after": c.get("after") or "",
                                        "reason": c.get("reason", ""), "patterns": c.get("patterns", [])}
                                       for c in out["changes"][:8]]}
    write_report()
    return out

def write_report():
    with LOCK:
        acc, rej = STATE["accepted"], STATE["rejected"]
        npair = acc + rej
        rep = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": STATE["mode"], "phase": STATE["phase"],
            "draft_done": STATE["draft_done"], "pair_done": npair, "accepted": acc, "rejected": rej,
            "pass_rate": round(acc / max(1, npair), 4),
            "sentence_edits_ok": STATE["sent_edits"], "sentence_edits_failed": STATE["sent_fail"],
            "mean_identical_ratio": round(STATE["sum_ident"] / max(1, npair), 4),
            "mean_len_ratio": round(STATE["sum_lenr"] / max(1, npair), 4),
            "draft_words": STATE["tot_draft_words"], "clean_words": STATE["tot_clean_words"],
            "pattern_hits_draft": STATE["tot_pat_draft"], "pattern_hits_clean": STATE["tot_pat_clean"],
            "patterns_per_1k_words_draft": round(1000 * STATE["tot_pat_draft"] / max(1, STATE["tot_draft_words"]), 3),
            "patterns_per_1k_words_clean": round(1000 * STATE["tot_pat_clean"] / max(1, STATE["tot_clean_words"]), 3),
            "checks": CHECKS, "defaults": DEFAULTS,
        }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

def recompute_from_disk():
    drafts, pairs = load_jsonl(DRAFTS_FILE), load_jsonl(PAIRS_FILE)
    with LOCK:
        STATE["draft_done"] = len(drafts)
        STATE["pass1_done_ids"] = set(drafts)
        STATE["pair_done"] = STATE["accepted"] = STATE["rejected"] = 0
        STATE["sum_ident"] = STATE["sum_lenr"] = 0.0
        STATE["sent_edits"] = STATE["sent_fail"] = 0
        STATE["tot_draft_words"] = sum(len(d["draft"].split()) for d in drafts.values())
        STATE["tot_pat_draft"] = sum(total_pat(count_patterns(d["draft"])) for d in drafts.values())
        STATE["tot_clean_words"] = STATE["tot_pat_clean"] = 0
    for p in pairs.values():
        ok = bool(p.get("ok"))
        with LOCK:
            STATE["pair_done"] += 1
            STATE["accepted" if ok else "rejected"] += 1
            STATE["sum_ident"] += p.get("identical", 0.0)
            STATE["sum_lenr"] += p.get("len_ratio", 0.0)
            STATE["tot_clean_words"] += len((p.get("clean") or "").split())
            STATE["tot_pat_clean"] += total_pat(count_patterns(p.get("clean") or ""))
            STATE["sent_edits"] += sum(1 for c in p.get("changes", []) if c.get("after"))
            STATE["sent_fail"] += sum(1 for c in p.get("changes", []) if c.get("before") and not c.get("after"))
    note("resume: %d drafts, %d pairs (%d accepted)" % (len(drafts), len(pairs), STATE["accepted"]))

def worker(cfg):
    global PROC
    try:
        STOP.clear()
        prompts = load_prompts()
        start = max(1, min(len(prompts), int(cfg["start"])))
        last = min(len(prompts), start + max(1, int(cfg["limit"])) - 1)
        limit = last - start + 1
        slots = max(1, min(4, int(cfg["slots"])))
        pin = int(cfg.get("gpu", -1))
        os.environ["V10_CVD"] = str(pin) if pin >= 0 else ""
        os.environ["V10_SM"] = str(cfg.get("sm", "layer"))
        if pin >= 0:
            note("pinning llama-server to GPU %d (ngl %s)" % (pin, cfg["ngl"]))
        with LOCK:
            STATE.update(mode=cfg["mode"], total=limit, running=True, error="")
        drafts = load_jsonl(DRAFTS_FILE)
        pairs = load_jsonl(PAIRS_FILE)

        todo_d = [(i + 1, prompts[i]) for i in range(start - 1, last) if (i + 1) not in drafts]
        if todo_d:
            PROC = start_server(lora=LORA_V7, scale=float(cfg["lora_scale"]), slots=slots, ngl=int(cfg["ngl"]))
            if PROC is None: return
            with LOCK:
                STATE["phase"] = "PHASE 1 draft (v15.1 DPO :%.2f, temp %.2f)" % (float(cfg["lora_scale"]), float(cfg["draft_temp"]))
                STATE["phase_start"], STATE["phase_base"] = time.time(), STATE["draft_done"]
            note("phase 1: %d scenes to draft" % len(todo_d))
            with ThreadPoolExecutor(max_workers=slots) as ex:
                futs = {ex.submit(do_draft, i, p, cfg): i for i, p in todo_d}
                for fu in as_completed(futs):
                    if STOP.is_set(): break
                    try: fu.result()
                    except Exception as e:
                        with LOCK: STATE["error"] = str(e)
                        note("draft %d failed: %s" % (futs[fu], e))
            kill_server()
            if STOP.is_set():
                note("stopped by user"); return
            drafts = load_jsonl(DRAFTS_FILE)  # reload newly written phase-1 drafts

        done_ok = {i for i, p in pairs.items() if p.get("ok")}
        redo = bool(cfg.get("redo_rejected", 1))
        todo_e = [drafts[i] for i in sorted(drafts)
                  if i not in done_ok and (i not in pairs or redo)] if not STOP.is_set() else []
        if cfg.get("probe"):
            todo_e = todo_e[:int(cfg["probe"])]
        if todo_e:
            with LOCK:
                STATE["total"] = len(todo_e)
                STATE["phase_base"] = 0
            PROC = start_server(lora=LORA_V7 if cfg["lora_in_phase2"] else None,
                                scale=float(cfg["lora_scale"]), slots=slots, ngl=int(cfg["ngl"]))
            if PROC is None: return
            with LOCK:
                STATE["phase"] = "PHASE 2 %s cleanup (temp %.2f, thinking %s)" % (
                    cfg["mode"], float(cfg["edit_temp"]), "on" if cfg["edit_thinking"] else "off")
                STATE["phase_start"], STATE["phase_base"] = time.time(), STATE["pair_done"]
            note("phase 2: %d scenes to clean (%s mode)" % (len(todo_e), cfg["mode"]))
            with ThreadPoolExecutor(max_workers=slots) as ex:
                futs = {ex.submit(do_edit, r, cfg): r["id"] for r in todo_e}
                for fu in as_completed(futs):
                    if STOP.is_set(): break
                    try: fu.result()
                    except Exception as e:
                        with LOCK: STATE["error"] = str(e)
                        note("edit %d failed: %s" % (futs[fu], e))
        note("done. accepted %d / %d" % (STATE["accepted"], STATE["accepted"] + STATE["rejected"]))
    except Exception as e:
        with LOCK:
            STATE["error"] = "%s: %s" % (type(e).__name__, e)
        note("FATAL " + STATE["error"])
    finally:
        kill_server()
        with LOCK:
            STATE["running"] = False
            STATE["phase"] = "IDLE - stopped" if STOP.is_set() else "IDLE - finished"
        write_report()

# ------------------------------------------------------------------------ web ui
def snapshot():
    with LOCK:
        s = dict(STATE)
        now = time.time()
        for key, done_key in (("eta_draft_s", "draft_done"), ("eta_edit_s", "pair_done")):
            el = now - s["phase_start"] if s["phase_start"] else 0
            n = s[done_key] - s["phase_base"]
            s[key] = round(el / n * (s["total"] - n), 0) if n > 2 else 0
        s["pass_rate"] = round(s["accepted"] / max(1, s["accepted"] + s["rejected"]), 3)
        s["mean_ident"] = round(s["sum_ident"] / max(1, s["accepted"] + s["rejected"]), 3)
        s["mean_lenr"] = round(s["sum_lenr"] / max(1, s["accepted"] + s["rejected"]), 3)
        s["pdk"] = round(1000 * s["tot_pat_draft"] / max(1, s["tot_draft_words"]), 2)
        s["pdc"] = round(1000 * s["tot_pat_clean"] / max(1, s["tot_clean_words"]), 2)
        s["gpu"] = gpu_line()
    return s

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>deslop v2</title>
<meta http-equiv="refresh" content="8"><style>
body{font-family:system-ui,sans-serif;background:#15171a;color:#dfe3e8;margin:18px;font-size:14px}
h1{font-size:18px;margin:0 0 12px} .row{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.card{background:#1e2227;border:1px solid #2c3238;border-radius:7px;padding:9px 12px;min-width:118px}
.k{color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.4px}
.v{font-size:19px;font-weight:600} pre{background:#12141a;border:1px solid #2c3238;border-radius:6px;
padding:9px;white-space:pre-wrap;word-break:break-word;font-size:12px;max-height:340px;overflow:auto}
label{display:inline-block;margin-right:12px;color:#8b949e;font-size:12px}
input,select{background:#12141a;color:#dfe3e8;border:1px solid #2c3238;border-radius:5px;padding:4px 6px;width:66px}
select{width:104px} button{background:#2f6feb;color:#fff;border:0;border-radius:6px;padding:8px 16px;
font-size:14px;cursor:pointer;margin-right:8px} button.stop{background:#a6263a}
hr{border:0;border-top:1px solid #2c3238;margin:14px 0} .err{color:#f0883e}
.old{color:#e8a0a8} .new{color:#96d6a0} .why{color:#8b949e;font-size:11px}
</style></head><body>
<h1>Deslop v16 - on-policy full scenes with v15.1 DPO, surgical cleanup, hard checks</h1>
<div class="row">__CARDS__</div>
<form method=post action=/start>
<label>mode <select name=mode><option value=sentence>sentence</option><option value=scene>scene</option></select></label>
<label>first prompt <input name=start value="__D_start__"></label>
<label>prompts <input name=limit value="__D_limit__"></label>
<label>slots <input name=slots value="__D_slots__"></label>
<label>draft temp <input name=draft_temp value="__D_draft_temp__"></label>
<label>lora scale <input name=lora_scale value="__D_lora_scale__"></label>
<label>edit temp <input name=edit_temp value="__D_edit_temp__"></label>
<label>edit retries <input name=edit_retries value="__D_edit_retries__"></label>
<label>redo rejected <input name=redo_rejected value="__D_redo_rejected__"></label>
<label>gpu layers <input name=ngl value="__D_ngl__"></label>
<label>gpu id (-1=both) <input name=gpu value="__D_gpu__"></label>
<label>split mode <select name=sm>__SEL_SM__</select></label>
<label>thinking in phase2 <select name=edit_thinking>__SEL_edit_thinking__</select></label>
<label>lora in phase2 <select name=lora_in_phase2>__SEL_lora_in_phase2__</select></label>
<br><br><button type=submit>Start / resume</button></form>
<form method=post action=/stop style=display:inline><button class=stop>Stop (frees GPUs)</button></form>
<hr><div class=row><div style=flex:1;min-width:330px><div class=k>latest draft</div><pre>__DRAFT__</pre></div>
<div style=flex:1;min-width:330px><div class=k>latest cleaned</div><pre>__CLEAN__</pre></div></div>
<div class=k>latest sentence edits</div><pre>__CHANGES__</pre>
<div class=k>log</div><pre>__LOG__</pre></body></html>"""

def esc(t):
    return (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def render(self):
        s = snapshot()
        cards = [("phase", s["phase"]), ("drafts", "%d/%d" % (s["draft_done"], s["total"])),
                 ("pairs done", str(s["pair_done"])), ("accepted", str(s["accepted"])),
                 ("rejected", str(s["rejected"])), ("pass rate", "%.0f%%" % (100 * s["pass_rate"])),
                 ("mean identical", "%.3f" % s["mean_ident"]), ("mean len ratio", "%.3f" % s["mean_lenr"]),
                 ("sent ok / fail", "%d / %d" % (s["sent_edits"], s["sent_fail"])),
                 ("patterns/1k draft", s["pdk"]), ("patterns/1k clean", s["pdc"]),
                 ("ETA draft", "%dh%02dm" % divmod(int(s["eta_draft_s"]), 3600)),
                 ("ETA clean", "%dh%02dm" % divmod(int(s["eta_edit_s"]), 3600)),
                 ("running", "YES" if s["running"] else "no")]
        html = PAGE.replace("__CARDS__", "".join(
            '<div class="card"><div class=k>%s</div><div class=v>%s</div></div>' % (esc(k), esc(v)) for k, v in cards))
        for k, v in DEFAULTS.items():
            html = html.replace("__D_%s__" % k, esc(v))
        for k, labels in (("edit_thinking", {1: "on", 0: "off"}), ("lora_in_phase2", {0: "off", 1: "on"})):
            html = html.replace("__SEL_%s__" % k, "".join(
                '<option value=%d%s>%s</option>' % (val, " selected" if bool(DEFAULTS[k]) == bool(val) else "", lab)
                for val, lab in labels.items()))
        sm = DEFAULTS["sm"]
        html = html.replace("__SEL_SM__", "".join(
            '<option value=%s%s>%s</option>' % (v, " selected" if sm == v else "", v)
            for v in ("layer", "row", "none")))
        ch = "".join('<div><span class=old>- %s</span><br><span class=new>+ %s</span> <span class=why>[%s] %s</span></div><br>'
                     % (esc(c["before"]), esc(c["after"] or "(REJECTED)"),
                        esc(",".join(c.get("patterns", []))), esc(c.get("reason", "")))
                     for c in s["latest"]["changes"]) or "(none yet)"
        html = (html.replace("__DRAFT__", esc(s["latest"]["draft"] or "(none)"))
                    .replace("__CLEAN__", esc(s["latest"]["clean"] or "(none)"))
                    .replace("__CHANGES__", ch)
                    .replace("__LOG__", esc("\n".join(s["log"][-40:]))))
        if s["error"]:
            html = html.replace("<hr>", '<div class=err>error: %s</div><hr>' % esc(s["error"]))
        return html.encode()

    def do_GET(self):
        body = self.render()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        global STOP
        ln = int(self.headers.get("Content-Length", 0))
        form = dict(p.split("=", 1) for p in self.rfile.read(ln).decode().split("&") if "=" in p)
        if self.path == "/stop":
            STOP.set()
            if not snapshot()["running"]:
                kill_server()
            note("stop requested")
        elif self.path == "/start":
            cfg = dict(DEFAULTS)
            for k, v in form.items():
                if k in ("mode", "sm"):
                    cfg[k] = v if v in (("layer", "row", "none") if k == "sm" else ("sentence", "scene")) else DEFAULTS[k]
                elif k in ("draft_thinking", "edit_thinking", "lora_in_phase2"):
                    cfg[k] = v == "1"
                elif k in DEFAULTS:
                    try: cfg[k] = type(DEFAULTS[k])(float(v)) if isinstance(DEFAULTS[k], float) else int(v)
                    except Exception: pass
            if snapshot()["running"]:
                note("already running")
            else:
                import threading as th
                th.Thread(target=worker, args=(cfg,), daemon=True).start()
                note("started: " + json.dumps({k: cfg[k] for k in ("mode", "limit", "slots", "draft_temp", "edit_temp", "edit_thinking")}))
        self.send_response(303); self.send_header("Location", "/"); self.end_headers()

def selftest(n=645):
    """No GPU. Verifies split/join is lossless and sizes the work on the existing corpus."""
    src = BASE + "/rsi_dataset_2000.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()][:n]
    bad = 0; fl = []; gens = 0; skiplong = 0; share = []; worst = []
    for r in rows:
        t = r.get("draft") or ""
        parts = split_exact(t)
        if rebuild(parts) != t:
            bad += 1
        f = flag_sentences(parts)
        fl.append(len(f))
        gens += len(f)
        w = max(1, len(t.split()))
        share.append(sum(len(parts[i][1].split()) for i in f) / w)
        worst.append(0.15 * sum(len(parts[i][1].split()) for i in f) / w)
        skiplong += sum(1 for k, txt in parts if k == "s" and len(txt.split()) > CHECKS["max_sent_words"])
    fl.sort(); share.sort(); worst.sort()
    print("rows=%d  split/join mismatches=%d" % (len(rows), bad))
    print("flagged sentences per scene: mean %.2f median %d p90 %d max %d  (zero-flag scenes %.1f%%)" % (
        sum(fl) / len(fl), fl[len(fl)//2], fl[int(len(fl)*.9)], fl[-1], 100 * sum(1 for x in fl if x == 0) / len(fl)))
    print("flagged-sentence word share (upper bound on words changed): median %.3f p90 %.3f max %.3f"
          % (share[len(share)//2], share[int(len(share)*.9)], share[-1]))
    print("  -> identical ratio lower bound: median %.3f p90 %.3f (floor is %.2f)" % (
        1 - share[len(share)//2], 1 - share[int(len(share)*.9)], CHECKS["min_identical_sentence"]))
    print("  -> worst-case scene length inflation (+15%% per edited sentence): median %.3f p90 %.3f max %.3f (band %s)" % (
        1 + worst[len(worst)//2], 1 + worst[int(len(worst)*.9)], 1 + worst[-1], CHECKS["len_band"]))
    print("total short generations needed for %d scenes: %d (avg %.2f per scene)" % (len(rows), gens, gens / len(rows)))
    print("sentences skipped for exceeding %d words: %d" % (CHECKS["max_sent_words"], skiplong))
    d = " ".join((r.get("draft") or "") for r in rows)
    c = " ".join((r.get("rewrite") or "") for r in rows)
    print("pattern hits per 1k words  draft %.2f -> old critic rewrite %.2f" % (
        1000 * len(find_patterns(d)) / max(1, len(d.split())), 1000 * len(find_patterns(c)) / max(1, len(c.split()))))
    return 0 if bad == 0 else 1

def audit(limit=100000):
    """No GPU. Reads v10_pairs.jsonl and reports per-pattern survival and reject reasons."""
    pairs = list(load_jsonl(PAIRS_FILE).values())[:limit]
    if not pairs:
        print("no pairs yet - " + PAIRS_FILE); return 0
    ok = [p for p in pairs if p.get("ok")]
    d_words = sum(len(p["draft"].split()) for p in pairs)
    c_words = sum(len((p.get("clean") or "").split()) for p in pairs)
    print("pairs=%d accepted=%d (%.1f%%)" % (len(pairs), len(ok), 100 * len(ok) / len(pairs)))
    print("%-14s %10s %10s %8s" % ("pattern", "draft/1k", "clean/1k", "delta"))
    names = sorted({n for p in pairs for n in list(count_patterns(p["draft"])) + list(count_patterns(p.get("clean") or ""))})
    for n in names:
        d = sum(count_patterns(p["draft"]).get(n, 0) for p in pairs)
        c = sum(count_patterns(p.get("clean") or "").get(n, 0) for p in pairs)
        rd, rc = 1000 * d / max(1, d_words), 1000 * c / max(1, c_words)
        print("%-14s %10.2f %10.2f %7.1f%%" % (n, rd, rc, 100 * (rc - rd) / rd if rd else 0.0))
    lr = [p.get("len_ratio", 0) for p in ok] or [p.get("len_ratio", 0) for p in pairs]
    ir = [p.get("identical", 0) for p in pairs]
    keep = [c.get("keep", 0) for p in pairs for c in p.get("changes", []) if c.get("after")]
    print("accepted scene len ratio: mean %.3f  std %.3f  min %.3f  max %.3f   <- want mean at 1.00, not 0.81" % (
        sum(lr) / len(lr), math.sqrt(sum((x - sum(lr) / len(lr)) ** 2 for x in lr) / len(lr)), min(lr), max(lr)))
    print("identical ratio mean %.3f | sentence keep mean %.3f (n=%d)" % (
        sum(ir) / len(ir), sum(keep) / max(1, len(keep)), len(keep)))
    reasons = {}
    for p in pairs:
        if not p.get("ok"):
            reasons[p.get("reason") or "unknown"] = reasons.get(p.get("reason") or "unknown", 0) + 1
        for c in p.get("changes", []):
            if c.get("reason"):
                reasons["sent:" + c["reason"]] = reasons.get("sent:" + c["reason"], 0) + 1
    print("reject reasons:")
    for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:14]:
        print("   %-32s %d" % (k, v))
    return 0

def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    if "--audit" in sys.argv:
        sys.exit(audit())
    if "--probe" in sys.argv:
        n = int(sys.argv[sys.argv.index("--probe") + 1])
        cfg = dict(DEFAULTS); cfg["limit"] = 1; cfg["probe"] = n
        worker(cfg)
        audit()
        return
    for p in (GOOD_TXT, BAD_TXT, CHANGES_JSONL, HOLDOUT_TXT):
        if not os.path.exists(p):
            open(p, "w").close()
    recompute_from_disk()
    write_report()
    httpd = ThreadingHTTPServer(("0.0.0.0", WEBUI_PORT), Handler)
    note("webui http://%s:%d" % (os.uname().nodename, WEBUI_PORT))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        kill_server()

if __name__ == "__main__":
    main()
