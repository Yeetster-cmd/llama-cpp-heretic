#!/usr/bin/env python3
"""Generate on-policy v17:1.0 rejections (thinking OFF) for all 452 full scenes:
  - 282 existing Neon/Argon scenes (from deslop_v16_2_balanced_good.txt[1500:])
  - 170 new Argon reasoning + dialogue/ending scenes (argon_v18_clean.jsonl)
Resumable, length-matched (avoids DPO length bias), 2 parallel slots on llama-server.
"""
import concurrent.futures, json, os, pathlib, re, subprocess, sys, time, urllib.request

BASE       = "/home/yeet/Desktop/ai/testing/heretic-llama"
SERVER_BIN = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL_GGUF = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
LORA_V17   = BASE + "/simpo_exp/gemma4-31b-v17-diff-dpop.lora.gguf:1.0"
OLD_GOOD   = BASE + "/datasets/deslop_v16_2_balanced_good.txt"
NEW_ARGON  = BASE + "/datasets/argon_v18_clean.jsonl"
OUT_JSONL  = BASE + "/datasets/v18_teacher_pairs.jsonl"
PORT       = 18181
WORKERS    = 2


def load_all_chosen():
    items = []
    seen = set()

    # 1. Existing 282 full scenes (indices 1500..end of v16_2 balanced)
    old_lines = [l.strip() for l in pathlib.Path(OLD_GOOD).read_text(encoding="utf-8").splitlines() if " ||| " in l]
    for l in old_lines[1500:]:
        p, c = l.split(" ||| ", 1)
        p, c = p.strip(), c.strip()
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        items.append({"source": "v16_2_teacher", "category": "scene", "prompt": p, "chosen": c})

    # 2. New 170 Argon reasoning + dialogue scenes
    for line in pathlib.Path(NEW_ARGON).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        p, c = r["prompt"].strip(), r["chosen"].strip()
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        items.append({"source": "argon_v18", "category": r.get("category", "argon"), "prompt": p, "chosen": c})

    return items


def wait_ready(port, timeout=180):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server did not become ready in time")


def gen_one(item):
    chosen_words = len(item["chosen"].split())
    max_toks = max(320, min(680, int(chosen_words * 1.45) + 40))
    payload = {
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.85,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": max_toks,
        "reasoning_budget": 0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    # Clean any accidental trailing incomplete sentence only if truncated at max_tokens
    if data["choices"][0].get("finish_reason") == "length":
        m = re.search(r'^.*[.!?"\']', txt, re.S)
        if m and len(m.group(0).split()) >= 120:
            txt = m.group(0).strip()
    # Preserve paragraph breaks (\n\n) for structural transition anchor weighting
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return {**item, "rejected": txt}


def main():
    items = load_all_chosen()
    done_prompts = set()
    if os.path.exists(OUT_JSONL):
        for line in pathlib.Path(OUT_JSONL).read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_prompts.add(json.loads(line)["prompt"].strip().lower())
                except Exception:
                    pass
    todo = [it for it in items if it["prompt"].strip().lower() not in done_prompts]
    print(f"Total unique teacher scenes: {len(items)} | Already done: {len(done_prompts)} | Remaining: {len(todo)}", flush=True)
    if not todo:
        print("ALL_REJECTIONS_DONE", flush=True)
        return

    cmd = [
        SERVER_BIN,
        "-m", MODEL_GGUF,
        "--lora-scaled", LORA_V17,
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--parallel", str(WORKERS),
        "--reasoning-budget", "0",
    ]
    srv_log = open(BASE + "/simpo_exp/v18_rej_server.log", "w")
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
    try:
        print("Starting llama-server (v17:1.0, thinking=OFF, parallel=2)...", flush=True)
        wait_ready(PORT)
        print("llama-server READY!", flush=True)
        t0 = time.time()
        completed = 0
        with open(OUT_JSONL, "a", encoding="utf-8") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = [ex.submit(gen_one, it) for it in todo]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        rec = fut.result()
                        if len(rec["rejected"].split()) >= 60:
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            out_f.flush()
                        completed += 1
                        if completed % 10 == 0 or completed == len(todo):
                            el = time.time() - t0
                            rate = completed / max(1e-6, el)
                            rem = (len(todo) - completed) / max(1e-6, rate)
                            print(
                                f"[{completed:3d}/{len(todo)}] elapsed={el/60:.1f}m "
                                f"rate={rate*60:.1f}/min ETA={rem/60:.1f}m | last_rej_w={len(rec['rejected'].split())}",
                                flush=True,
                            )
                    except Exception as e:
                        print(f"ERROR on item: {e}", flush=True)
        print("V18_REJECTIONS_COMPLETE", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        srv_log.close()


if __name__ == "__main__":
    main()
