#!/usr/bin/env python3
"""Generate targeted surgical DPO pairs for underrepresented slop categories (antithesis, emdash).

Uses llama-server (base Gemma-4-31B, thinking off) to:
  1. Generate a 2-3 sentence excerpt that intentionally contains the target pattern.
  2. Surgically rewrite it to remove the pattern while keeping meaning & length matched.
  3. Hard-check that `bad` matches the pattern and `good` has 0 hits + length in [0.70, 1.25].

Appends clean pairs to datasets/deslop_v13_balanced_{good,bad}.txt.
"""
import json, os, random, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/home/yeet/Desktop/ai/testing/heretic-llama")
import deslop_pipeline_v2 as v2

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
PROMPTS_FILE = BASE + "/datasets/rsi_rp_prompts_2000.txt"
OUT_G = BASE + "/datasets/deslop_v13_balanced_good.txt"
OUT_B = BASE + "/datasets/deslop_v13_balanced_bad.txt"
PORT = 8093

TARGETS = {
    "antithesis": {
        "n": 200,
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST include one classic contrastive antithesis construction such as: "
            "'It wasn't just X; it was Y', 'She didn't look like X; she looked like Y', "
            "'not X, but a Y', or 'He didn't X. Instead, he Y'. Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to remove ALL contrastive/negation framing "
            "('wasn't just X; it was Y', 'didn't X; Y', 'not X, but Y', 'Instead, ...'). "
            "State directly what happened or what it is. Keep the same characters, meaning, and roughly the same word count. "
            "Do NOT use em-dashes or 'adj, adj noun' pairs. Output ONLY the rewritten 2 sentences."
        ),
    },
    "emdash": {
        "n": 150,
        "gen_sys": (
            "Write a short 2-sentence fiction excerpt inspired by the prompt. "
            "You MUST use at least one em-dash (\u2014) inside a sentence. Output ONLY the 2 sentences."
        ),
        "clean_sys": (
            "Rewrite the 2 sentences to replace every em-dash (\u2014) with normal punctuation "
            "(a comma, period, semicolon, or parentheses) while keeping the exact same meaning, characters, and word count. "
            "Do NOT use any em-dash (\u2014). Output ONLY the rewritten 2 sentences."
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
    if not bad or len(bad.split()) < 10:
        return None
    if not v2.find_patterns(bad, {kind: v2.PATTERNS[kind]}):
        return None
    good = chat(cfg["clean_sys"], bad, temp=0.3, max_tok=180)
    if not good or good == bad:
        return None
    wb, wg = len(bad.split()), len(good.split())
    if not (0.65 * wb <= wg <= 1.25 * wb):
        return None
    if v2.find_patterns(good, {kind: v2.PATTERNS[kind]}):
        return None
    if kind == "emdash" and "\u2014" in good:
        return None
    return (prompt, good, bad)

def main():
    prompts = [l.strip() for l in open(PROMPTS_FILE, encoding="utf-8") if l.strip()]
    # Use fresh slice 1325..1599 (before holdout 1601)
    pool = prompts[1324:1599]
    random.seed(123)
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
                    while got < want and idx < len(pool) * 2:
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
        print("DONE_TARGETED:", added, flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    main()
