#!/usr/bin/env python3
"""Generate 200 targeted surgical DPO pairs for v15.2 (final remaining slop tics in v15.1):
  - 60 uncontracted_antithesis ('did not X; he Y', 'did not X. They Y')
  - 60 stubborn_cliche         ('ozone', 'calibrat(e/ion)', 'hummed/humming', 'a flicker of', 'cacophony', 'suffocating')
  - 40 two_beat_opener         ('The first thing ... noticed was ... The second thing ...')
  - 40 fable_name              ('Elias', 'Clara', 'Oakhaven' -> ordinary grounded names)

Creates datasets/deslop_v15_2_balanced_{good,bad}.txt by copying v15's 1,300 balanced pairs
and appending these 200 new targeted pairs (1,500 total).
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
PROMPTS_FILE = BASE + "/datasets/rsi_rp_prompts_2000.txt"
IN_G  = BASE + "/datasets/deslop_v15_balanced_good.txt"
IN_B  = BASE + "/datasets/deslop_v15_balanced_bad.txt"
OUT_G = BASE + "/datasets/deslop_v15_2_balanced_good.txt"
OUT_B = BASE + "/datasets/deslop_v15_2_balanced_bad.txt"
PORT = 8094

TARGETS = {
    "uncontracted_antithesis": {
        "n": 60,
        "regex": re.compile(
            r"\bdid not\s+[^.;!?\n]{2,45}[.;]\s+(he|she|it|they|the)\b",
            re.I,
        ),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST use an uncontracted antithesis structure like 'He did not run; he stood his ground.' "
            "or 'She did not answer. She just stared at the floor.' "
            "Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to eliminate the 'did not X; he/she Y' or 'did not X. He/She Y' antithesis cadence. "
            "State what the character actually does directly in plain, natural prose. "
            "Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "stubborn_cliche": {
        "n": 60,
        "regex": re.compile(
            r"\b(ozone|calibrat(e|ed|ing|ion)|hum(med|ming)|a flicker of|cacophony|suffocating)\b",
            re.I,
        ),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST include at least one of these overused words/phrases: 'ozone', 'calibrate' (or 'calibration'), "
            "'hummed' (or 'humming'), 'a flicker of', 'cacophony', or 'suffocating'. "
            "Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to replace the cliché word/phrase ('ozone', 'calibrate'/'calibration', "
            "'hummed'/'humming', 'a flicker of', 'cacophony', 'suffocating') with a fresh, specific, grounded sensory detail. "
            "Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "two_beat_opener": {
        "n": 40,
        "regex": re.compile(
            r"\bthe first thing\b.{5,140}\bthe second( thing)?\b",
            re.I,
        ),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST use the formulaic two-beat opener: 'The first thing <character> noticed was ... The second thing was ...' "
            "Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to remove the formulaic 'The first thing ... The second thing ...' opener. "
            "Open directly with the concrete sensory detail or action instead. "
            "Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "fable_name": {
        "n": 40,
        "regex": re.compile(r"\b(Elias|Clara|Oakhaven)\b"),
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST use at least one of these names: 'Elias', 'Clara', or 'Oakhaven'. "
            "Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences replacing 'Elias', 'Clara', or 'Oakhaven' with grounded, ordinary, varied names "
            "(e.g., Sam, Hannah, Devon, Nadia, Mercer, Red Creek, Millbrook). "
            "Keep the exact same plot, tone, and roughly the same word count. "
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
    pool = prompts[1600:1900]
    random.seed(789)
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
        print("DONE_V15_2_TARGETED:", added, flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    main()
