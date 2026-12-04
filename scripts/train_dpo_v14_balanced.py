#!/usr/bin/env python3
"""Pure DPO v14 (NO SFT) on 1,000 balanced surgical pairs:
  250 adj_adj | 250 cliche | 214 antithesis | 186 emdash | 100 ai_name
  Uses v11's winning recipe: lr=3e-5, beta=0.1, r=16, alpha=16, max_steps=95 (avoids v12 EOS drift).
"""
import pathlib, random, subprocess, sys, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

BASE      = "/home/yeet/Desktop/ai/testing/heretic-llama"
MODEL_DIR = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-unsloth-bnb-4bit"
GOOD_FILE = BASE + "/datasets/deslop_v13_balanced_good.txt"
BAD_FILE  = BASE + "/datasets/deslop_v13_balanced_bad.txt"
OUT_DIR   = BASE + "/simpo_exp/lora_adapter_v14_balanced_dpo"
OUT_GGUF  = BASE + "/simpo_exp/gemma4-31b-v14-balanced-dpo.lora.gguf"
CONV_PY   = "/home/yeet/Desktop/ai/llama.cpp/convert_lora_to_gguf.py"

good_lines = [l.strip() for l in pathlib.Path(GOOD_FILE).read_text(encoding="utf-8").splitlines() if " ||| " in l]
bad_lines  = [l.strip() for l in pathlib.Path(BAD_FILE).read_text(encoding="utf-8").splitlines() if " ||| " in l]
assert len(good_lines) == len(bad_lines) and len(good_lines) > 0, "Pair count mismatch"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def fmt_prompt(p):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
    )

records = []
for g, b in zip(good_lines, bad_lines):
    pg, chosen = g.split(" ||| ", 1)
    pb, rejected = b.split(" ||| ", 1)
    records.append({
        "prompt": fmt_prompt(pg),
        "chosen": chosen + tokenizer.eos_token,
        "rejected": rejected + tokenizer.eos_token,
    })

random.seed(42)
random.shuffle(records)
print(f"Loaded {len(records)} balanced surgical DPO pairs (max_steps=95)", flush=True)
ds = Dataset.from_list(records)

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

cfg = DPOConfig(
    output_dir=OUT_DIR,
    beta=0.1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    max_steps=95,
    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=320,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=cfg,
    processing_class=tokenizer,
    train_dataset=ds,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print("V14_DPO_OK:", OUT_DIR, flush=True)

cmd = [
    sys.executable, CONV_PY,
    "--base", BASE + "/simpo_exp/base_cfg",
    "--outfile", OUT_GGUF,
    "--outtype", "f16",
    OUT_DIR,
]
print("Converting to GGUF:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
print("V14_GGUF_OK:", OUT_GGUF, flush=True)
