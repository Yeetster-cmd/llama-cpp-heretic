#!/usr/bin/env python3
"""v17: Diff-Masked DPOP on the exact v16.2 balanced dataset (1,782 pairs).
  - 1,500 surgical pairs (median 90.9% token overlap): diff-masked (1.0 edited, 0.05 shared)
  - 282 full Gemini Neon/Argon scenes (median 8.3% overlap): full 1.0 weights
  - One-sided DPOP hinge (lambda=0.3 at beta=0.1) on unweighted chosen log-ratio
  - max_length=832 (0.0% truncation across all 1,782 pairs)
  - Same LoRA r=32, alpha=32, lr=2.5e-5, warmup_steps=15, 1 epoch (223 steps) as v16.2
"""
import difflib, pathlib, random, subprocess, sys, torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer
from trl.models.utils import disable_gradient_checkpointing
from trl.trainer.utils import use_adapter
from transformers.utils import is_peft_available

BASE      = "/home/yeet/Desktop/ai/testing/heretic-llama"
MODEL_DIR = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-unsloth-bnb-4bit"
GOOD_FILE = BASE + "/datasets/deslop_v16_2_balanced_good.txt"
BAD_FILE  = BASE + "/datasets/deslop_v16_2_balanced_bad.txt"
OUT_DIR   = BASE + "/simpo_exp/lora_adapter_v17_diff_dpop"
OUT_GGUF  = BASE + "/simpo_exp/gemma4-31b-v17-diff-dpop.lora.gguf"
CONV_PY   = "/home/yeet/Desktop/ai/llama.cpp/convert_lora_to_gguf.py"

SHARED_WEIGHT = 0.05
DIFF_SIM_THRESH = 0.45
DPOP_LAMBDA = 0.30


class DiffMaskedDPOPTrainer(DPOTrainer):
    """TRL 1.19 DPOTrainer with per-token difflib masking + one-sided DPOP hinge."""

    def _build_diff_weights(self, input_ids: torch.Tensor, shift_completion_mask: torch.Tensor) -> torch.Tensor:
        # input_ids: [2*B, L], shift_completion_mask: [2*B, L-1]
        bsz = input_ids.size(0) // 2
        seq_len = shift_completion_mask.size(1)
        weights = shift_completion_mask.to(dtype=torch.float32).clone()
        shift_ids = input_ids[:, 1:].detach().cpu()
        shift_mask_cpu = shift_completion_mask.detach().cpu()

        for i in range(bsz):
            c_pos = shift_mask_cpu[i].nonzero(as_tuple=True)[0].tolist()
            r_pos = shift_mask_cpu[bsz + i].nonzero(as_tuple=True)[0].tolist()
            if not c_pos or not r_pos:
                continue
            c_ids = shift_ids[i, c_pos].tolist()
            r_ids = shift_ids[bsz + i, r_pos].tolist()
            sm = difflib.SequenceMatcher(None, c_ids, r_ids, autojunk=False)
            if sm.ratio() < DIFF_SIM_THRESH:
                # Full-scene teacher pair: keep 1.0 on all completion tokens
                continue
            # Minimal-edit surgical pair: downweight verbatim-shared tokens to SHARED_WEIGHT
            w_c = torch.full((len(c_pos),), 1.0, dtype=torch.float32)
            w_r = torch.full((len(r_pos),), 1.0, dtype=torch.float32)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    w_c[i1:i2] = SHARED_WEIGHT
                    w_r[j1:j2] = SHARED_WEIGHT
            weights[i, c_pos] = w_c.to(weights.device)
            weights[bsz + i, r_pos] = w_r.to(weights.device)
        return weights

    def _compute_loss(self, model, inputs, return_outputs):
        mode = "train" if self.model.training else "eval"
        _non_model_keys = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
        model_kwargs = {k: v for k, v in inputs.items() if k not in _non_model_keys}
        model_kwargs["use_cache"] = False
        completion_mask = inputs["completion_mask"]
        shift_completion_mask = completion_mask[..., 1:]
        labels = inputs["input_ids"].masked_fill(completion_mask == 0, -100)

        outputs = model(**model_kwargs, labels=labels, fused_lm_head=True)
        seq_len = shift_completion_mask.size(1)
        per_token_logps = outputs.log_probs[:, -seq_len:]

        with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
            ref_model_unwrapped = self.accelerator.unwrap_model(self.model)
            with use_adapter(
                ref_model_unwrapped,
                adapter_name="ref" if "ref" in ref_model_unwrapped.peft_config else None,
            ):
                ref_outputs = self.model(**model_kwargs, labels=labels, fused_lm_head=True)
        ref_per_token_logps = ref_outputs.log_probs[:, -seq_len:]

        # Build diff-aligned token weights (0 extra VRAM)
        weights = self._build_diff_weights(inputs["input_ids"], shift_completion_mask).to(per_token_logps.dtype)
        w_chosen, w_rejected = weights.chunk(2, dim=0)
        pi_c_tok, pi_r_tok = per_token_logps.chunk(2, dim=0)
        ref_c_tok, ref_r_tok = ref_per_token_logps.chunk(2, dim=0)

        # Weighted log-ratios for DPO margin
        w_chosen_logratios = ((pi_c_tok - ref_c_tok) * w_chosen).sum(dim=1)
        w_rejected_logratios = ((pi_r_tok - ref_r_tok) * w_rejected).sum(dim=1)
        delta_score = w_chosen_logratios - w_rejected_logratios

        # Unweighted chosen log-ratio for one-sided DPOP hinge
        unw_chosen_logps = pi_c_tok.sum(dim=1)
        unw_rejected_logps = pi_r_tok.sum(dim=1)
        unw_ref_chosen_logps = ref_c_tok.sum(dim=1)
        unw_chosen_logratios = unw_chosen_logps - unw_ref_chosen_logps
        dpop_penalty = DPOP_LAMBDA * torch.clamp(-unw_chosen_logratios, min=0.0)

        logits = self.beta * delta_score - dpop_penalty
        per_sequence_loss = -F.logsigmoid(logits)
        loss = per_sequence_loss.mean()

        # Log clean metrics
        chosen_rewards = self.beta * w_chosen_logratios.detach()
        rejected_rewards = self.beta * w_rejected_logratios.detach()
        self._metrics[mode]["rewards/chosen"].append(self.accelerator.gather(chosen_rewards).mean().item())
        self._metrics[mode]["rewards/rejected"].append(self.accelerator.gather(rejected_rewards).mean().item())
        self._metrics[mode]["rewards/accuracies"].append(
            self.accelerator.gather((chosen_rewards > rejected_rewards).float()).mean().item()
        )
        self._metrics[mode]["rewards/margins"].append(
            self.accelerator.gather(chosen_rewards - rejected_rewards).mean().item()
        )
        self._metrics[mode]["logps/chosen"].append(self.accelerator.gather(unw_chosen_logps.detach()).mean().item())
        self._metrics[mode]["logps/rejected"].append(self.accelerator.gather(unw_rejected_logps.detach()).mean().item())
        self._metrics[mode]["dpop/penalty"].append(self.accelerator.gather(dpop_penalty.detach()).mean().item())
        self._metrics[mode]["dpop/unw_chosen_logratio"].append(
            self.accelerator.gather(unw_chosen_logratios.detach()).mean().item()
        )

        return (loss, outputs) if return_outputs else loss


def main():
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
            enable_thinking=False,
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
    print(
        f"Loaded {len(records)} pairs | Diff-Masked DPOP (shared_w={SHARED_WEIGHT}, "
        f"dpop_lambda={DPOP_LAMBDA}, max_length=832)",
        flush=True,
    )
    ds = Dataset.from_list(records)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        device_map="auto",
        max_memory={0: "9.5GiB", 1: "15.0GiB"},
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=32,
        lora_alpha=32,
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
        num_train_epochs=1,
        learning_rate=2.5e-5,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=832,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = DiffMaskedDPOPTrainer(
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
    print("V17_DPO_OK:", OUT_DIR, flush=True)

    cmd = [
        sys.executable, CONV_PY,
        "--base", BASE + "/simpo_exp/base_cfg",
        "--outfile", OUT_GGUF,
        "--outtype", "f16",
        OUT_DIR,
    ]
    print("Converting to GGUF:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print("V17_GGUF_OK:", OUT_GGUF, flush=True)


if __name__ == "__main__":
    main()
