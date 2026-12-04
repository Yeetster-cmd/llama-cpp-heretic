#!/usr/bin/env python3
"""Comprehensive multi-prompt anti-slop benchmark for Gemma-4-31B LoRAs.

Tests Base Gemma-4 and candidate LoRAs on 6 diverse held-out prompts (casual-dialogue
sci-fi mystery, realistic contemporary dialogue, unprompted short story, noir/thriller,
slice-of-life, and fantasy) and scores ALL 8 slop categories + EOS/repetition + TTR.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

sys.path.insert(0, "/home/yeet/Desktop/ai/testing/heretic-llama")
import deslop_pipeline_v2 as v2

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
PORT = 8095

EXTRA_PATTERNS = {
    "participle_tail": [re.compile(r",\s+(leaving|making|sending|forcing|causing|allowing)\s+(him|her|them|his|her|their|a|the)\b", re.I)],
    "abstract_with":   [re.compile(r"(\bwith a [a-z]{4,14} that\b|\bglint in (his|her|their) eyes\b)", re.I)],
    "body_beat":       [re.compile(
        r"(\bsnapped (his|her|their) head\b|\bswallowed hard\b|\beyes widen(ed|ing)\b|"
        r"\bsmelled like [a-z]+ and [a-z]+\b|\bvoice (had )?drop(ped|ping) an octave\b|\bheart hammer(ed|ing)\b|\bbreath hitch(ed|ing)\b)",
        re.I,
    )],
}

PROMPTS = [
    ("scifi_casual",
     "Write part 1 of a sci-fi mystery story where an 18-year-old guy named Sam wakes up in a weird underground tech lab run by an eccentric 18-year-old inventor named Maya. They talk like normal teenagers (casual dialogue with 'dude', 'c'mon', etc., not 40-year-old villains). Lots of dialogue, grounded details, and mysteries about a strange prototype wristband she's testing."),
    ("unprompted_short",
     "Write me a short story."),
    ("diner_siblings",
     "Write a scene where two estranged siblings meet at a 24-hour diner at 3 AM to split up their late uncle's weird storage unit. Keep the dialogue sharp and realistic."),
    ("rainy_mechanic",
     "Write a scene about a tired night-shift tow truck driver who picks up a stranded stranger whose car broke down on a rural highway. Focus on grounded details and natural banter."),
    ("heist_prep",
     "Write a scene where two amateur college students realize halfway through sneaking into a campus archive that they forgot the most obvious tool they needed."),
    ("fantasy_grounded",
     "Write a grounded fantasy scene about a tired city-watch clerk dealing with a wizard who refuses to fill out a noise-complaint form properly."),
]

def score_text(text):
    words = text.split()
    nw = max(1, len(words))
    counts = v2.count_patterns(text)
    for k, regs in EXTRA_PATTERNS.items():
        c = 0
        for r in regs:
            c += len(r.findall(text))
        counts[k] = c
    # Check for verbatim repetition/EOS loop (any 12-word window repeated)
    looped = False
    if nw >= 40:
        seen = set()
        for i in range(nw - 12):
            w = " ".join(words[i:i+12]).lower()
            if w in seen:
                looped = True
                break
            seen.add(w)
    ttr = len(set(w.lower().strip(".,!?\"'") for w in words[:250])) / min(250, nw)
    return {
        "words": nw,
        "ttr": round(ttr, 3),
        "looped": looped,
        "counts": counts,
        "total_slop": sum(counts.values()),
        "slop_per_1k": round(1000.0 * sum(counts.values()) / nw, 2),
    }

def start_server(lora_spec=None):
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    cmd = [LLAMA_SERVER, "-m", MODEL, "-ngl", "99", "-sm", "layer", "-c", "4096", "-np", "1",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", str(PORT)]
    if lora_spec:
        cmd += ["--lora-scaled", lora_spec]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.5)
    proc.kill()
    raise RuntimeError("llama-server failed to start")

def gen(prompt, temp=0.8, seed=42):
    payload = json.dumps({
        "model": "gemma4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 900, "temperature": temp, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"].get("content") or "").strip()

def eval_model(name, lora_spec=None, out_dir=BASE + "/simpo_exp/bench_out"):
    os.makedirs(out_dir, exist_ok=True)
    proc = start_server(lora_spec)
    results = []
    try:
        for pid, prompt in PROMPTS:
            txt = gen(prompt, temp=0.8, seed=42)
            sc = score_text(txt)
            sc["id"] = pid
            sc["text"] = txt
            results.append(sc)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

    tot_w = sum(r["words"] for r in results)
    cats = ("adj_adj", "cliche", "antithesis", "emdash", "ai_name", "participle_tail", "abstract_with", "body_beat")
    cat_rates = {c: round(1000.0 * sum(r["counts"].get(c, 0) for r in results) / max(1, tot_w), 2) for c in cats}
    tot_rate = round(sum(cat_rates.values()), 2)
    loops = sum(1 for r in results if r["looped"])
    mean_ttr = round(sum(r["ttr"] for r in results) / len(results), 3)
    summary = {
        "name": name, "lora": lora_spec, "words": tot_w, "mean_ttr": mean_ttr,
        "loops": loops, "total_slop_per_1k": tot_rate, "per_cat_per_1k": cat_rates,
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": results}, f, indent=2, ensure_ascii=False)
    print(f"[{name:<14}] words={tot_w:4d}  loops={loops}  TTR={mean_ttr:.3f}  TOTAL={tot_rate:5.2f}/1k | "
          + " ".join(f"{c}={cat_rates[c]:.2f}" for c in cats), flush=True)
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,v14,v15_1", help="Comma-separated: base,v11,v14,v15_1")
    args = ap.parse_args()
    specs = {
        "base":  None,
        "v11":   BASE + "/simpo_exp/gemma4-31b-v11-purple-dpo.lora.gguf:1.0",
        "v14":   BASE + "/simpo_exp/gemma4-31b-v14-balanced-dpo.lora.gguf:1.0",
        "v15_1": BASE + "/simpo_exp/gemma4-31b-v15.1-balanced-dpo.lora.gguf:1.0",
        "v15_2": BASE + "/simpo_exp/gemma4-31b-v15.2-balanced-dpo.lora.gguf:1.0",
        "v16":   BASE + "/simpo_exp/gemma4-31b-v16-balanced-dpo.lora.gguf:1.0",
        "v16_1": BASE + "/simpo_exp/gemma4-31b-v16.1-balanced-dpo.lora.gguf:1.0",
        "v16_2": BASE + "/simpo_exp/gemma4-31b-v16.2-balanced-dpo.lora.gguf:1.0",
        "v17":   BASE + "/simpo_exp/gemma4-31b-v17-diff-dpop.lora.gguf:1.0",
    }
    for m in args.models.split(","):
        m = m.strip()
        if m in specs:
            eval_model(m, specs[m])

if __name__ == "__main__":
    main()
