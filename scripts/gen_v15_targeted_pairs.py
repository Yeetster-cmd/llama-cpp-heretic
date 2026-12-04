#!/usr/bin/env python3
"""Generate 300 targeted surgical DPO pairs for v15 (subtle LLM cadence & body-beat slop):
  - 100 participle_tail  (', leaving him...', ', making his...', ', sending a...')
  - 100 abstract_with    ('with a <noun> that...', 'glint in her/his eyes')
  - 100 body_beat        ('snapped his head', 'swallowed hard', 'eyes widened', 'smelled like X and Y', 'voice dropping an octave')

Creates datasets/deslop_v15_balanced_{good,bad}.txt by copying v14's 1,000 balanced pairs
and appending these 300 new targeted pairs (1,300 total).
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
PROMPTS_FILE = BASE + "/datasets/rsi_rp_prompts_2000.txt"
IN_G  = BASE + "/datasets/deslop_v13_balanced_good.txt"
IN_B  = BASE + "/datasets/deslop_v13_balanced_bad.txt"
OUT_G = BASE + "/datasets/deslop_v15_balanced_good.txt"
OUT_B = BASE + "/datasets/deslop_v15_balanced_bad.txt"
PORT = 8094

TARGETS = {
    "participle_tail": {
        "n": 100,
        "regex": re.compile(r",\s+(leaving|making|sending|forcing|causing|allowing)\s+(him|her|them|his|her|their|a|the)\b", re.I),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST end one sentence with a participle tail like ', leaving him breathless', "
            "', making her skin prickle', ', sending a shiver down his spine', or ', forcing them back'. "
            "Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to eliminate the trailing ', leaving/making/sending/forcing/causing...' clause. "
            "Use direct finite verbs or two clean sentences instead. Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "abstract_with": {
        "n": 100,
        "regex": re.compile(r"(\bwith a [a-z]{4,14} that\b|\bglint in (his|her|their) eyes\b)", re.I),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST include either 'with a <noun> that <verb>' (like 'with a precision that felt menacing' or 'with a boldness that made him flush') "
            "OR 'a <adj> glint in his/her eyes'. Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to remove 'with a <noun> that...' and 'glint in his/her eyes'. "
            "Show the action or expression concretely instead. Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "body_beat": {
        "n": 100,
        "regex": re.compile(
            r"(\bsnapped (his|her|their) head\b|\bswallowed hard\b|\beyes widen(ed|ing)\b|"
            r"\bsmelled like [a-z]+ and [a-z]+\b|\bvoice drop(ped|ping) an octave\b|\bheart hammer(ed|ing)\b|\bbreath hitch(ed|ing)\b)",
            re.I,
        ),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST include one of these stock phrases: 'snapped his/her head', 'swallowed hard', "
            "'eyes widened', 'smelled like vanilla and electricity', 'voice dropping an octave', "
            "'heart hammering', or 'breath hitched'. Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to replace the stock cliché body reaction ('snapped his head', 'swallowed hard', "
            "'eyes widened', 'smelled like X and Y', 'voice dropping an octave', 'heart hammering', 'breath hitched') "
            "with a fresh, grounded physical detail. Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
}

def one_line(t):
    return re.sub(r"\s+", " ", (t or "")).strip()

def chat(sys_p, user_p, temp=0.85, max_tok=160):
    payload = json.dumps({
        "model": "gemma4",
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        "max_tokens": max_tok, "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return one_line(data["choices"][0]["message"].get("content") or "")

def make_pair(kind, prompt):
    cfg = TARGETS[kind]
    bad = chat(cfg["gen_sys"], prompt, temp=0.9, max_tok=160)
    if not bad or len(bad.split()) < 10 or not cfg["regex"].search(bad):
        return None
    good = chat(cfg["clean_sys"], bad, temp=0.3, max_tok=180)
    if not good or good == bad:
        return None
    wb, wg = len(bad.split()), len(good.split())
    if not (0.65 * wb <= wg <= 1.25 * wb):
        return None
    if cfg["regex"].search(good) or "\u2014" in good:
        return None
    return (prompt, good, bad)

def main():
    shutil.copyfile(IN_G, OUT_G)
    shutil.copyfile(IN_B, OUT_B)

    prompts = [l.strip() for l in open(PROMPTS_FILE, encoding="utf-8") if l.strip()]
    pool = prompts[1324:1599]
    random.seed(456)
    random.shuffle(pool)

    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    time.sleep(1)
    cmd = [LLAMA_SERVER, "-m", MODEL, "-ngl", "99", "-sm", "layer", "-c", "4096", "-np", "2",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", str(PORT)]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1.5)
        else:
            raise RuntimeError("llama-server failed to start")

        added = {}
        with open(OUT_G, "a", encoding="utf-8") as fg, open(OUT_B, "a", encoding="utf-8") as fb:
            for kind, cfg in TARGETS.items():
                want = cfg["n"]
                got = 0
                idx = 0
                t0 = time.time()
                with ThreadPoolExecutor(max_workers=2) as ex:
                    while got < want and idx < len(pool) * 3:
                        batch_n = min(16, (want - got) * 2)
                        futs = [ex.submit(make_pair, kind, pool[(idx + j) % len(pool)]) for j in range(batch_n)]
                        idx += batch_n
                        for fu in as_completed(futs):
                            res = fu.result()
                            if res and got < want:
                                p, g, b = res
                                fg.write(f"{p} ||| {g}\n")
                                fb.write(f"{p} ||| {b}\n")
                                fg.flush(); fb.flush()
                                got += 1
                        print(f"[{kind}] {got}/{want} ({time.time()-t0:.0f}s)", flush=True)
                added[kind] = got
        print("DONE_V15_TARGETED:", added, flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    main()
