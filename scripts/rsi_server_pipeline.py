#!/usr/bin/env python3
"""
Interactive 2-Pass RSI Dataset Pipeline + Full Control WebUI (http://0.0.0.0:8099)
Starts IDLE (0% GPU). Control Start / Stop / Mode / Scale / Slots / Limit from the WebUI.
Crash-safe, resumable JSONL checkpointing, zero external Python dependencies.
"""
import os, sys, re, json, time, threading, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

LLAMA_SERVER = "/home/yeet/Desktop/ai/llama.cpp/build/bin/llama-server"
MODEL = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
LORA_V7 = "/home/yeet/Desktop/ai/testing/heretic-llama/abliterated-loras-rp-v7/gemma-4-31B-it-qat-UD-Q4_K_XL/ara.01756dd86b881215.lora.gguf"
PROMPTS_FILE = "/home/yeet/Desktop/ai/testing/heretic-llama/datasets/rsi_rp_prompts_2000.txt"
DRAFTS_FILE = "/home/yeet/Desktop/ai/testing/heretic-llama/rsi_drafts_2000.jsonl"
FINAL_FILE = "/home/yeet/Desktop/ai/testing/heretic-llama/rsi_dataset_2000.jsonl"

SERVER_PORT = 8091
WEBUI_PORT = 8099

DRAFTER_SYS = """You are a creative writer tasked with accurately creating new and non-professional prose. You are allowed to surprise the user and to be random, not following the user prompt exactly.
Use everyday, casual and realistic language. Use subtext and utilize nuance within dialogue. Utilize informal language. The environment should be a character in of itself, but dont overly dramatize it. Have filler sentences so the stories do not get too content-dense. Use complex sentences and commas. Output only the story/text.

Write in grounded, direct prose with varied sentence length and concrete detail.
Avoid paired coordinate adjectives ("cold, sterile air", "low, distant hum") and contrastive framing ("It wasn't X; it was Y", "They weren't the X kind; they were the Y kind"). State what things are directly."""

CRITIC_SYS = """You are a ruthless prose editor auditing an AI-generated scene. Your job is to KEEP what makes the writing feel alive and human, CUT every subtle LLM habit ("slop"), and then write a clean REWRITE.

1. KEEP (preserve these in your rewrite):
- Concrete, funny, lived-in details (brand names, messy habits, mundane objects, realistic casual dialogue, character quirks).
- Natural pacing, varied sentence length, and subtext.

2. CUT (hunt down and eliminate ALL of these):
- Coordinate adjective stacking ("flat, oppressive white", "thick, cold steel", "loud, metallic snap").
- Antithesis / contrastive framing ("It wasn't X; it was Y", "didn't just X", "weren't the X kind; they were the Y kind").
- Hyperbole & stock intensifiers ("intensity of a thousand suns", "overwhelming sense of", "echoed in the cavernous room").
- Clustered technobabble fillers ("baseline physical", "genetic markers", "calibrate", "feedback loop", "synchronization").
- Sensory & RP cliches ("ozone", "old pennies", "heart pounding/hammering", "voice trailing off", "shivered").
- Emotion-naming ("felt a wave of confusion", "felt like he was not in control").
- Unnatural dropped contractions ("I am", "cannot") or repetitive sentence openers.

Output EXACTLY in this format:
KEEP:
- <short bullet list of good grounded details to preserve>

CUT:
- <short bullet list of exact slop phrases found>

=== REWRITE ===
<The full rewritten scene, preserving every KEEP detail and fixing every CUT item, with similar length and natural contractions.>"""

CLICHES = [
    r"\bozone\b", r"\bold pennies\b", r"\bheart hammer", r"\bheart pound",
    r"\bjolt of electricity\b", r"\bdragged through gravel\b", r"\bbarely a whisper\b",
    r"\brhythmic\b", r"\bthrum", r"\bclinical\b", r"\bsterile\b", r"\bknowing smile\b",
    r"\bcalibrate\b", r"\bfeedback loop\b", r"\bthousand suns\b", r"\bhummed\b|\bhumming\b|\bdistant hum\b"
]
ANTITHESIS = [
    r"(wasn't|weren't|didn't|isn't|aren't) just\b",
    r"not just\b.{1,50}(;|—|\.|,)\s*(it|he|she|they)",
    r"weren't the .{1,35} kind",
    r"(It|He|She|They) (wasn't|weren't|didn't) .{1,45}\.\s*(It|He|She|They) (was|were|looked|sounded|felt)",
]
ADJ_ADJ = re.compile(r"\b(?:a|an|the)\s+[a-z]{3,14},\s+[a-z]{3,14}\s+[a-z]{3,16}\b", re.I)

def score_text(text):
    if not text:
        return {"words": 0, "adj_adj": 0, "antithesis": 0, "cliches": 0}
    return {
        "words": len(text.split()),
        "adj_adj": len(ADJ_ADJ.findall(text)),
        "antithesis": sum(len(re.findall(p, text, re.I)) for p in ANTITHESIS),
        "cliches": sum(len(re.findall(p, text, re.I)) for p in CLICHES),
    }

STATE_LOCK = threading.Lock()
STOP_EVENT = threading.Event()
ACTIVE_PROC = None
WORKER_THREAD = None

STATE = {
    "running": False,
    "phase": "IDLE (Ready — click Start)",
    "total": 2000,
    "pass1_done": 0,
    "pass2_done": 0,
    "pass_start_ts": time.time(),
    "pass_start_count": 0,
    "draft_totals": {"words": 0, "adj_adj": 0, "antithesis": 0, "cliches": 0},
    "rewrite_totals": {"words": 0, "adj_adj": 0, "antithesis": 0, "cliches": 0},
    "latest": {"id": 0, "prompt": "", "draft": "", "critique": "", "rewrite": ""},
    "errors": 0,
    "config": {
        "mode": "both",
        "lora_scale": 0.75,
        "slots": 2,
        "limit": 2000,
        "draft_temp": 0.85,
        "critic_temp": 0.4,
    }
}

def get_gpu_info():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=3
        ).strip()
    except Exception:
        return "nvidia-smi unavailable"

def kill_llama_server():
    global ACTIVE_PROC
    if ACTIVE_PROC is not None:
        try:
            ACTIVE_PROC.terminate()
            ACTIVE_PROC.wait(timeout=5)
        except Exception:
            try:
                ACTIVE_PROC.kill()
            except Exception:
                pass
        ACTIVE_PROC = None
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stderr=subprocess.DEVNULL)

def start_llama_server(lora=None, scale=0.75, slots=2):
    global ACTIVE_PROC
    kill_llama_server()
    time.sleep(1.5)
    cmd = [
        LLAMA_SERVER, "-m", MODEL,
        "-ngl", "99", "-c", str(4096 * slots), "-np", str(slots),
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--host", "127.0.0.1", "--port", str(SERVER_PORT)
    ]
    if lora:
        cmd += ["--lora-scaled", f"{lora}:{scale}"]
    logf = open("/home/yeet/Desktop/ai/testing/heretic-llama/rsi_llama_server.log", "w")
    ACTIVE_PROC = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=logf)
    for _ in range(120):
        if STOP_EVENT.is_set():
            kill_llama_server()
            return None
        if ACTIVE_PROC.poll() is not None:
            raise RuntimeError("llama-server exited early! Check rsi_llama_server.log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return ACTIVE_PROC
        except Exception:
            time.sleep(1.5)
    raise RuntimeError("llama-server timed out waiting for /health")

def chat_call(sys_prompt, user_prompt, max_tokens=400, temp=0.8, enable_thinking=False):
    payload = json.dumps({
        "model": "gemma4",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{SERVER_PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or "").strip()

def load_existing_ids(path):
    done = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["id"]] = rec
                except Exception:
                    pass
    return done

def run_pipeline_worker(cfg):
    try:
        with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
            prompts = [l.strip() for l in f if l.strip()]
        limit = max(1, min(len(prompts), int(cfg["limit"])))
        prompts = prompts[:limit]
        slots = max(1, min(4, int(cfg["slots"])))
        scale = float(cfg["lora_scale"])
        mode = cfg["mode"]

        drafts = load_existing_ids(DRAFTS_FILE)
        finals = load_existing_ids(FINAL_FILE)
        with STATE_LOCK:
            STATE["total"] = limit
            STATE["pass1_done"] = sum(1 for k in drafts if k <= limit)
            STATE["pass2_done"] = sum(1 for k in finals if k <= limit)

        # --- PASS 1 ---
        if mode in ("both", "pass1") and not STOP_EVENT.is_set():
            todo_p1 = [(i + 1, prompts[i]) for i in range(limit) if (i + 1) not in drafts]
            if todo_p1:
                with STATE_LOCK:
                    STATE["phase"] = f"Pass 1: Loading llama-server (ARA v7 :{scale})..."
                if start_llama_server(lora=LORA_V7, scale=scale, slots=slots):
                    with STATE_LOCK:
                        STATE["phase"] = f"Pass 1: Drafting with ARA v7 :{scale}"
                        STATE["pass_start_ts"] = time.time()
                        STATE["pass_start_count"] = STATE["pass1_done"]
                    file_lock = threading.Lock()
                    def do_draft(item):
                        if STOP_EVENT.is_set():
                            return None
                        idx, pr = item
                        txt = chat_call(DRAFTER_SYS, pr, max_tokens=4096, temp=float(cfg["draft_temp"]))
                        sd = score_text(txt)
                        rec = {"id": idx, "prompt": pr, "draft": txt, "score_draft": sd}
                        with file_lock:
                            with open(DRAFTS_FILE, "a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                        with STATE_LOCK:
                            STATE["pass1_done"] += 1
                            for k in STATE["draft_totals"]:
                                STATE["draft_totals"][k] += sd[k]
                            STATE["latest"] = {"id": idx, "prompt": pr, "draft": txt, "critique": "(Pass 2 pending)", "rewrite": "(Pass 2 pending)"}
                        return rec
                    with ThreadPoolExecutor(max_workers=slots) as ex:
                        futs = [ex.submit(do_draft, item) for item in todo_p1]
                        for fut in as_completed(futs):
                            if STOP_EVENT.is_set():
                                break
                            try:
                                rec = fut.result()
                                if rec:
                                    drafts[rec["id"]] = rec
                            except Exception as e:
                                if not STOP_EVENT.is_set():
                                    with STATE_LOCK:
                                        STATE["errors"] += 1
                    kill_llama_server()

        # --- PASS 2 ---
        if mode in ("both", "pass2") and not STOP_EVENT.is_set():
            drafts = load_existing_ids(DRAFTS_FILE)
            finals = load_existing_ids(FINAL_FILE)
            todo_p2 = [drafts[k] for k in sorted(drafts.keys()) if k <= limit and k not in finals]
            if todo_p2:
                with STATE_LOCK:
                    STATE["phase"] = "Pass 2: Loading llama-server (Base Gemma-4 Critic)..."
                if start_llama_server(lora=None, slots=slots):
                    with STATE_LOCK:
                        STATE["phase"] = "Pass 2: Critiquing & Rewriting (Base Gemma-4)"
                        STATE["pass_start_ts"] = time.time()
                        STATE["pass_start_count"] = STATE["pass2_done"]
                    file_lock = threading.Lock()
                    def do_critic(drec):
                        if STOP_EVENT.is_set():
                            return None
                        idx = drec["id"]
                        out = chat_call(CRITIC_SYS, f"Original prompt:\n{drec['prompt']}\n\nAudit and rewrite this draft scene (stay faithful to the original prompt):\n\n{drec['draft']}", max_tokens=4096, temp=float(cfg["critic_temp"]), enable_thinking=True)
                        m = re.split(r"===\s*REWRITE\s*===|\*\*REWRITE\*\*|###\s*REWRITE", out, maxsplit=1, flags=re.I)
                        crit, rew = (m[0].strip(), m[1].strip()) if len(m) == 2 else (out.strip(), "")
                        sr = score_text(rew)
                        rec = {
                            "id": idx, "prompt": drec["prompt"], "draft": drec["draft"],
                            "critique": crit, "rewrite": rew,
                            "score_draft": drec["score_draft"], "score_rewrite": sr
                        }
                        with file_lock:
                            with open(FINAL_FILE, "a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                        with STATE_LOCK:
                            STATE["pass2_done"] += 1
                            for k in STATE["rewrite_totals"]:
                                STATE["rewrite_totals"][k] += sr[k]
                            STATE["latest"] = {"id": idx, "prompt": drec["prompt"], "draft": drec["draft"], "critique": crit, "rewrite": rew}
                        return rec
                    with ThreadPoolExecutor(max_workers=slots) as ex:
                        futs = [ex.submit(do_critic, item) for item in todo_p2]
                        for fut in as_completed(futs):
                            if STOP_EVENT.is_set():
                                break
                            try:
                                fut.result()
                            except Exception:
                                if not STOP_EVENT.is_set():
                                    with STATE_LOCK:
                                        STATE["errors"] += 1
                    kill_llama_server()

        with STATE_LOCK:
            STATE["phase"] = "STOPPED (Paused — GPUs free)" if STOP_EVENT.is_set() else "DONE! GPUs free."
    except Exception as e:
        kill_llama_server()
        with STATE_LOCK:
            STATE["phase"] = f"ERROR: {e}"
    finally:
        with STATE_LOCK:
            STATE["running"] = False

class WebUIHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        global WORKER_THREAD
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        data = json.loads(body) if body else {}

        if self.path == "/api/start":
            with STATE_LOCK:
                if STATE["running"]:
                    self._json({"ok": False, "msg": "Already running"})
                    return
                for k in ("mode", "lora_scale", "slots", "limit", "draft_temp", "critic_temp"):
                    if k in data:
                        STATE["config"][k] = data[k]
                STATE["running"] = True
                STATE["errors"] = 0
                cfg = dict(STATE["config"])
            STOP_EVENT.clear()
            WORKER_THREAD = threading.Thread(target=run_pipeline_worker, args=(cfg,), daemon=True)
            WORKER_THREAD.start()
            self._json({"ok": True})
            return

        if self.path == "/api/stop":
            STOP_EVENT.set()
            kill_llama_server()
            with STATE_LOCK:
                STATE["phase"] = "Stopping... freeing GPUs"
            self._json({"ok": True})
            return

        self.send_response(404)
        self.end_headers()

    def _json(self, obj):
        b = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/state":
            with STATE_LOCK:
                data = dict(STATE)
            data["gpu"] = get_gpu_info()
            now = time.time()
            done = data["pass1_done"] if "Pass 1" in data["phase"] else data["pass2_done"]
            elapsed = max(1.0, now - data["pass_start_ts"])
            delta = max(0, done - data["pass_start_count"])
            rate = (delta / elapsed) * 60.0 if data["running"] else 0.0
            rem = max(0, data["total"] - done)
            data["rate_per_min"] = round(rate, 2)
            data["eta_min"] = round(rem / rate, 1) if rate > 0.01 else 0
            self._json(data)
            return

        page = """<!doctype html>
<html><head><meta charset="utf-8"><title>RSI Pipeline Control</title>
<style>
body{background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;margin:0;padding:20px;max-width:1200px;margin:auto}
h1{margin:0 0 8px;font-size:22px;color:#58a6ff}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;margin:12px 0}
label{display:flex;flex-direction:column;font-size:12px;color:#8b949e;gap:4px}
input,select{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 8px;font-size:13px;width:110px}
button{padding:8px 18px;border:none;border-radius:6px;font-weight:700;cursor:pointer;font-size:14px}
.start{background:#238636;color:#fff}.start:disabled{opacity:.4;cursor:not-allowed}
.stop{background:#da3633;color:#fff}.stop:disabled{opacity:.4;cursor:not-allowed}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:14px 0}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
.k{font-size:12px;color:#8b949e;text-transform:uppercase}
.v{font-size:20px;font-weight:700;margin-top:4px}
.bar{background:#21262d;height:14px;border-radius:7px;overflow:hidden;margin:10px 0}
.fill{background:linear-gradient(90deg,#238636,#2ea043);height:100%;transition:width .4s}
pre{background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:10px;white-space:pre-wrap;font-size:13px;max-height:320px;overflow:auto;color:#c9d1d9}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:800px){.two{grid-template-columns:1fr}}
</style></head><body>
<h1>Gemma-4-31B RSI Dataset Pipeline</h1>
<div id="phase" style="color:#7ee787;font-weight:600">Loading...</div>
<div class="bar"><div id="fill" class="fill" style="width:0%"></div></div>

<div class="controls">
  <label>Mode<select id="mode"><option value="both">Both Passes</option><option value="pass1">Pass 1 Only</option><option value="pass2">Pass 2 Only</option></select></label>
  <label>ARA v7 Scale<input id="scale" type="number" step="0.05" value="0.75"></label>
  <label>Parallel Slots<input id="slots" type="number" min="1" max="4" value="2"></label>
  <label>Max Prompts<input id="limit" type="number" min="1" max="2000" value="2000"></label>
  <label>Draft Temp<input id="dtemp" type="number" step="0.05" value="0.85"></label>
  <label>Critic Temp<input id="ctemp" type="number" step="0.05" value="0.40"></label>
  <button id="btnStart" class="start" onclick="startRun()">Start / Resume</button>
  <button id="btnStop" class="stop" onclick="stopRun()">Stop</button>
</div>

<div class="grid">
  <div class="card"><div class="k">Pass 1 (ARA v7 Drafts)</div><div class="v" id="p1">0 / 2000</div></div>
  <div class="card"><div class="k">Pass 2 (Base Critic Rewrites)</div><div class="v" id="p2">0 / 2000</div></div>
  <div class="card"><div class="k">Speed / ETA</div><div class="v" id="eta">--</div></div>
  <div class="card"><div class="k">Slop (Draft &rarr; Rewrite)</div><div class="v" id="slop" style="font-size:15px">--</div></div>
</div>
<div class="card" style="margin-bottom:12px"><div class="k">GPUs</div><pre id="gpu" style="margin:6px 0 0;max-height:80px">--</pre></div>
<div class="card" style="margin-bottom:12px"><div class="k" id="ltitle">Latest Prompt</div><pre id="lprompt" style="margin:6px 0 0;max-height:90px">--</pre></div>
<div class="two">
  <div class="card"><div class="k">Latest Draft (ARA v7)</div><pre id="ldraft">--</pre></div>
  <div class="card"><div class="k">Latest Clean Rewrite (Base Critic)</div><pre id="lrewrite">--</pre></div>
</div>
<div class="card" style="margin-top:12px"><div class="k">Latest Critic KEEP / CUT</div><pre id="lcrit" style="max-height:220px">--</pre></div>
<script>
async function startRun(){
  await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    mode:document.getElementById('mode').value,
    lora_scale:parseFloat(document.getElementById('scale').value),
    slots:parseInt(document.getElementById('slots').value),
    limit:parseInt(document.getElementById('limit').value),
    draft_temp:parseFloat(document.getElementById('dtemp').value),
    critic_temp:parseFloat(document.getElementById('ctemp').value)
  })});
  tick();
}
async function stopRun(){ await fetch('/api/stop',{method:'POST'}); tick(); }
async function tick(){
  try{
    const d=await (await fetch('/api/state')).json();
    document.getElementById('phase').textContent=d.phase + (d.errors?` (errors: ${d.errors})`:'');
    document.getElementById('btnStart').disabled=d.running;
    document.getElementById('btnStop').disabled=!d.running;
    const cur=d.phase.includes('Pass 1')?d.pass1_done:d.pass2_done;
    document.getElementById('fill').style.width=Math.min(100,(cur/Math.max(1,d.total))*100)+'%';
    document.getElementById('p1').textContent=`${d.pass1_done} / ${d.total}`;
    document.getElementById('p2').textContent=`${d.pass2_done} / ${d.total}`;
    document.getElementById('eta').textContent=d.running?`${d.rate_per_min}/min · ${d.eta_min}m`:'Idle';
    const dt=d.draft_totals, rt=d.rewrite_totals;
    document.getElementById('slop').textContent=`adj: ${dt.adj_adj}→${rt.adj_adj} | anti: ${dt.antithesis}→${rt.antithesis} | cl: ${dt.cliches}→${rt.cliches}`;
    document.getElementById('gpu').textContent=d.gpu;
    document.getElementById('ltitle').textContent=`Latest Scene #${d.latest.id}`;
    document.getElementById('lprompt').textContent=d.latest.prompt||'--';
    document.getElementById('ldraft').textContent=d.latest.draft||'--';
    document.getElementById('lrewrite').textContent=d.latest.rewrite||'--';
    document.getElementById('lcrit').textContent=d.latest.critique||'--';
  }catch(e){}
}
tick(); setInterval(tick, 2500);
</script></body></html>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))

def main():
    # Pre-load existing counts so WebUI shows accurate resume state immediately
    drafts = load_existing_ids(DRAFTS_FILE)
    finals = load_existing_ids(FINAL_FILE)
    STATE["pass1_done"] = len(drafts)
    STATE["pass2_done"] = len(finals)
    httpd = ThreadingHTTPServer(("0.0.0.0", WEBUI_PORT), WebUIHandler)
    print(f"RSI Control WebUI live at http://0.0.0.0:{WEBUI_PORT} (IDLE)", flush=True)
    httpd.serve_forever()

if __name__ == "__main__":
    main()
