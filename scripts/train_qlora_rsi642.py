import json, pathlib, time, subprocess, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

MODEL_DIR = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-unsloth-bnb-4bit"
DATA_FILE = "/home/yeet/Desktop/ai/testing/heretic-llama/datasets/qlora_rsi_642.jsonl"
OUT_DIR   = "/home/yeet/Desktop/ai/testing/heretic-llama/simpo_exp/lora_adapter_rsi642_sft"
GGUF_OUT  = "/home/yeet/Desktop/ai/testing/heretic-llama/simpo_exp/gemma4-31b-rsi642-sft.lora.gguf"
PROG_FILE = "/home/yeet/Desktop/ai/testing/heretic-llama/simpo_exp/qlora_progress.json"
CONVERT   = "/home/yeet/Desktop/ai/testing/llama.cpp/llama.cpp/convert_lora_to_gguf.py"
BASE_CFG  = "/home/yeet/Desktop/ai/testing/heretic-llama/simpo_exp/base_cfg"

rows = [json.loads(l) for l in pathlib.Path(DATA_FILE).read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"Loaded {len(rows)} clean RSI scenes for 1-epoch low-LR QLoRA SFT", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def fmt_row(r):
    msgs = r["messages"]
    prompt = tokenizer.apply_chat_template(
        [msgs[0]], tokenize=False, add_generation_prompt=True
    )
    return {"text": prompt + msgs[1]["content"] + tokenizer.eos_token}

sft_ds = Dataset.from_list([fmt_row(r) for r in rows])

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    device_map="auto",
    dtype=torch.bfloat16,
)
model.config.use_cache = False

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
)
model = get_peft_model(model, peft_config)

class ProgressCallback(TrainerCallback):
    def __init__(self):
        self.t0 = time.time()
    def on_log(self, args, state, control, logs=None, **kwargs):
        el = time.time() - self.t0
        step = state.global_step
        tot = max(1, state.max_steps)
        eta = (el / step) * (tot - step) if step > 0 else 0.0
        rec = {
            "stage": "training",
            "step": step,
            "max_steps": tot,
            "elapsed_s": round(el, 1),
            "eta_s": round(eta, 1),
            "loss": round(logs.get("loss", 0.0), 4) if logs else 0.0,
        }
        pathlib.Path(PROG_FILE).write_text(json.dumps(rec) + "\n")

pathlib.Path(PROG_FILE).write_text(json.dumps({"stage": "starting", "step": 0, "max_steps": len(rows) // 8}) + "\n")

sft_cfg = SFTConfig(
    output_dir=OUT_DIR,
    dataset_text_field="text",
    max_length=768,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=2,
    save_strategy="no",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=sft_cfg,
    processing_class=tokenizer,
    train_dataset=sft_ds,
    callbacks=[ProgressCallback()],
)
trainer.train()
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print("QLORA_TRAIN_OK:", OUT_DIR, flush=True)

pathlib.Path(PROG_FILE).write_text(json.dumps({"stage": "converting_gguf", "step": trainer.state.global_step, "max_steps": trainer.state.max_steps}) + "\n")
subprocess.run([
    "python3", CONVERT,
    "--base", BASE_CFG,
    "--outfile", GGUF_OUT,
    "--outtype", "f16",
    OUT_DIR
], check=True)
pathlib.Path(PROG_FILE).write_text(json.dumps({"stage": "done", "gguf": GGUF_OUT}) + "\n")
print("QLORA_GGUF_OK:", GGUF_OUT, flush=True)
