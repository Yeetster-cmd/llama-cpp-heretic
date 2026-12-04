#!/usr/bin/env python3
"""v13 2-Stage QLoRA:
  Stage 1: SFT on top-400 curated zero-slop human WritingPrompts (50 steps, lr=3e-5, max_len=768)
  Stage 2: DPO on 1,000 balanced surgical pairs (250 adj_adj, 250 cliche, 214 antithesis, 186 emdash, 100 ai_name)
           (125 steps, lr=2e-5, beta=0.1, max_len=320)
  Export:  simpo_exp/gemma4-31b-v13-human-sft-dpo.lora.gguf
"""
import gc, json, pathlib, random, subprocess, sys, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer, DPOConfig, DPOTrainer

BASE      = "/home/yeet/Desktop/ai/testing/heretic-llama"
MODEL_DIR = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-unsloth-bnb-4bit"
SFT_FILE  = BASE + "/datasets/human_wp_best_400_sft.jsonl"
GOOD_FILE = BASE + "/datasets/deslop_v13_balanced_good.txt"
BAD_FILE  = BASE + "/datasets/deslop_v13_balanced_bad.txt"
SFT_TMP   = BASE + "/simpo_exp/lora_adapter_v13_sft_tmp"
OUT_DIR   = BASE + "/simpo_exp/lora_adapter_v13_human_sft_dpo"
OUT_GGUF  = BASE + "/simpo_exp/gemma4-31b-v13-human-sft-dpo.lora.gguf"
CONV_PY   = "/home/yeet/Desktop/ai/llama.cpp/convert_lora_to_gguf.py"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ------------------------------------------------------------------ Stage 1: SFT (400 curated human stories)
sft_rows = [json.loads(l) for l in pathlib.Path(SFT_FILE).read_text(encoding="utf-8").splitlines() if l.strip()]
sft_texts = []
for r in sft_rows:
    txt = tokenizer.apply_chat_template(
        [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    sft_texts.append({"text": txt})
print(f"[Stage 1 SFT] Loaded {len(sft_texts)} curated zero-slop human stories", flush=True)
sft_ds = Dataset.from_list(sft_texts)

model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="auto", dtype=torch.bfloat16)
model.config.use_cache = False

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
)

sft_cfg = SFTConfig(
    output_dir=SFT_TMP,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=768,
    dataset_text_field="text",
    logging_steps=5,
    save_strategy="no",
    report_to="none",
)

sft_trainer = SFTTrainer(
    model=model,
    args=sft_cfg,
    processing_class=tokenizer,
    train_dataset=sft_ds,
    peft_config=peft_config,
)
sft_trainer.train()
sft_trainer.save_model(SFT_TMP)
print("STAGE1_SFT_OK:", SFT_TMP, flush=True)

# Clean up Stage 1 trainer & reload base + Stage 1 adapter for Stage 2 DPO
del sft_trainer, model
gc.collect()
torch.cuda.empty_cache()

# ------------------------------------------------------------------ Stage 2: DPO (1,000 balanced surgical pairs)
good_lines = [l.strip() for l in pathlib.Path(GOOD_FILE).read_text(encoding="utf-8").splitlines() if " ||| " in l]
bad_lines  = [l.strip() for l in pathlib.Path(BAD_FILE).read_text(encoding="utf-8").splitlines() if " ||| " in l]
assert len(good_lines) == len(bad_lines) and len(good_lines) > 0, "DPO pair count mismatch"

def fmt_prompt(p):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
    )

dpo_records = []
for g, b in zip(good_lines, bad_lines):
    pg, chosen = g.split(" ||| ", 1)
    pb, rejected = b.split(" ||| ", 1)
    dpo_records.append({
        "prompt": fmt_prompt(pg),
        "chosen": chosen + tokenizer.eos_token,
        "rejected": rejected + tokenizer.eos_token,
    })
random.seed(42)
random.shuffle(dpo_records)
print(f"[Stage 2 DPO] Loaded {len(dpo_records)} balanced surgical pairs", flush=True)
dpo_ds = Dataset.from_list(dpo_records)

base_model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="auto", dtype=torch.bfloat16)
base_model.config.use_cache = False
model = PeftModel.from_pretrained(base_model, SFT_TMP, is_trainable=True)

dpo_cfg = DPOConfig(
    output_dir=OUT_DIR,
    beta=0.1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=320,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_cfg,
    processing_class=tokenizer,
    train_dataset=dpo_ds,
)
dpo_trainer.train()
dpo_trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print("STAGE2_DPO_OK:", OUT_DIR, flush=True)

cmd = [
    sys.executable, CONV_PY,
    "--base", BASE + "/simpo_exp/base_cfg",
    "--outfile", OUT_GGUF,
    "--outtype", "f16",
    OUT_DIR,
]
print("Converting to GGUF:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
print("V13_GGUF_OK:", OUT_GGUF, flush=True)
