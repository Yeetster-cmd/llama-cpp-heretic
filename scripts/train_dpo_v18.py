#!/usr/bin/env python3
"""v18: Full SPIN Round 2 + Diff-Masked DPOP + Structural Anchors + EOS Masking (0.0) + NEFTune.
  - 1,500 surgical pairs: diff-masked (1.0 edited, 0.05 shared, 0.0 on <eos>)
  - 452 full-scene pairs (282 Neon/Argon + 170 new Argon reasoning/dialogue, ALL rejected by v17:1.0):
      * 1.5x on opening hook (first 48 tokens), paragraph transitions (first 10 tokens after \\n\\n),
        and ending beat (last 48 prose tokens)
      * 1.0x on middle prose
      * 0.0x on <eos> (never trains early stopping)
  - One-sided DPOP hinge (lambda=0.30 at beta=0.1) on unweighted non-EOS chosen log-ratio
  - NEFTune embedding noise (alpha=5.0) during training
  - lr=2.0e-5, warmup_steps=20, weight_decay=0.01, max_length=896, save_steps=80 checkpoints
"""
import difflib, json, pathlib, random, subprocess, sys, torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer
from trl.models.utils import disable_gradient_checkpointing
from trl.trainer.utils import use_adapter

BASE        = "/home/yeet/Desktop/ai/testing/heretic-llama"
MODEL_DIR   = "/home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-unsloth-bnb-4bit"
SURG_GOOD   = BASE + "/datasets/deslop_v16_2_balanced_good.txt"
SURG_BAD    = BASE + "/datasets/deslop_v16_2_balanced_bad.txt"
TEACHER_JSL = BASE + "/datasets/v18_teacher_pairs.jsonl"
OUT_DIR     = BASE + "/simpo_exp/lora_adapter_v18_spin2_dpop"
OUT_GGUF    = BASE + "/simpo_exp/gemma4-31b-v18-spin2-dpop.lora.gguf"
CONV_PY     = "/home/yeet/Desktop/ai/llama.cpp/convert_lora_to_gguf.py"

SHARED_WEIGHT   = 0.05
ANCHOR_WEIGHT   = 1.50
DIFF_SIM_THRESH = 0.45
DPOP_LAMBDA     = 0.30
NEFTUNE_ALPHA   = 5.0
HOOK_TOKS       = 48
TRANS_TOKS      = 10
END_TOKS        = 48


def attach_neftune(model, noise_alpha: float = 5.0):
    """Attach NEFTune uniform noise hook to input embeddings (active only in train mode)."""
    if noise_alpha <= 0:
        return None
    emb = model.get_input_embeddings()

    def _hook(module, inp, out):
        if module.training:
            dims = torch.tensor(out.size(1) * out.size(2), device=out.device, dtype=out.dtype)
            mag = noise_alpha / torch.sqrt(dims)
            return out + torch.empty_like(out).uniform_(-mag, mag)
        return out

    return emb.register_forward_hook(_hook)


class V18DiffAnchorDPOPTrainer(DPOTrainer):
    """TRL 1.19 DPOTrainer with:
      - Diff-masking on minimal-edit surgical pairs (1.0 edited / 0.05 shared)
      - Structural anchor weighting (1.5x hooks, paragraph transitions, ending beats) on full scenes
      - 0.0 weight on <eos> tokens across ALL pairs (prevents early-stop bias)
      - One-sided DPOP hinge on unweighted non-EOS chosen log-ratio
    """

    def __init__(self, *args, eos_ids=None, newline_ids=None, double_nl_ids=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.eos_ids = set(eos_ids or [])
        self.newline_ids = set(newline_ids or [])
        self.double_nl_ids = set(double_nl_ids or [])

    def _apply_structural_anchors(self, tok_ids: list[int]) -> torch.Tensor:
        n = len(tok_ids)
        w = torch.ones(n, dtype=torch.float32)
        # Find last non-EOS prose index
        prose_end = n
        while prose_end > 0 and tok_ids[prose_end - 1] in self.eos_ids:
            prose_end -= 1
        if prose_end == 0:
            return torch.zeros(n, dtype=torch.float32)

        # 1. Opening hook (first HOOK_TOKS prose tokens)
        w[: min(HOOK_TOKS, prose_end)] = ANCHOR_WEIGHT
        # 2. Ending beat (last END_TOKS prose tokens, excluding EOS)
        w[max(0, prose_end - END_TOKS) : prose_end] = ANCHOR_WEIGHT
        # 3. Paragraph transitions (first TRANS_TOKS tokens after \n\n)
        for idx in range(prose_end):
            tid = tok_ids[idx]
            is_para = (tid in self.double_nl_ids) or (
                idx > 0 and tid in self.newline_ids and tok_ids[idx - 1] in self.newline_ids
            )
            if is_para:
                w[idx + 1 : min(prose_end, idx + 1 + TRANS_TOKS)] = ANCHOR_WEIGHT

        # 4. Mask EOS to 0.0
        for idx in range(n):
            if tok_ids[idx] in self.eos_ids:
                w[idx] = 0.0
        return w

    def _build_weights(self, input_ids: torch.Tensor, shift_completion_mask: torch.Tensor):
        bsz = input_ids.size(0) // 2
        weights = shift_completion_mask.to(dtype=torch.float32).clone()
        non_eos_mask = shift_completion_mask.to(dtype=torch.float32).clone()
        shift_ids = input_ids[:, 1:].detach().cpu()
        shift_mask_cpu = shift_completion_mask.detach().cpu()

        for i in range(bsz):
            c_pos = shift_mask_cpu[i].nonzero(as_tuple=True)[0].tolist()
            r_pos = shift_mask_cpu[bsz + i].nonzero(as_tuple=True)[0].tolist()
            if not c_pos or not r_pos:
                continue
            c_ids = shift_ids[i, c_pos].tolist()
            r_ids = shift_ids[bsz + i, r_pos].tolist()

            # Zero out EOS in non_eos_mask (used by unweighted DPOP hinge)
            for idx, tid in zip(c_pos, c_ids):
                if tid in self.eos_ids:
                    non_eos_mask[i, idx] = 0.0
            for idx, tid in zip(r_pos, r_ids):
                if tid in self.eos_ids:
                    non_eos_mask[bsz + i, idx] = 0.0

            sm = difflib.SequenceMatcher(None, c_ids, r_ids, autojunk=False)
            if sm.ratio() < DIFF_SIM_THRESH:
                # Full-scene pair: structural anchors (1.5x) + EOS masked to 0.0
                w_c = self._apply_structural_anchors(c_ids)
                w_r = self._apply_structural_anchors(r_ids)
            else:
                # Minimal-edit surgical pair: 1.0 edited, SHARED_WEIGHT shared, 0.0 on EOS
                w_c = torch.full((len(c_pos),), 1.0, dtype=torch.float32)
                w_r = torch.full((len(r_pos),), 1.0, dtype=torch.float32)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == "equal":
                        w_c[i1:i2] = SHARED_WEIGHT
                        w_r[j1:j2] = SHARED_WEIGHT
                for k, tid in enumerate(c_ids):
                    if tid in self.eos_ids:
                        w_c[k] = 0.0
                for k, tid in enumerate(r_ids):
                    if tid in self.eos_ids:
                        w_r[k] = 0.0

            weights[i, c_pos] = w_c.to(weights.device)
            weights[bsz + i, r_pos] = w_r.to(weights.device)

        return weights, non_eos_mask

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

        weights, non_eos_mask = self._build_weights(inputs["input_ids"], shift_completion_mask)
        weights = weights.to(per_token_logps.dtype)
        non_eos_mask = non_eos_mask.to(per_token_logps.dtype)

        w_chosen, w_rejected = weights.chunk(2, dim=0)
        ne_chosen, ne_rejected = non_eos_mask.chunk(2, dim=0)
        pi_c_tok, pi_r_tok = per_token_logps.chunk(2, dim=0)
        ref_c_tok, ref_r_tok = ref_per_token_logps.chunk(2, dim=0)

        # Weighted log-ratios (diff-masked on surgical, anchor-weighted on scenes, EOS=0.0)
        w_chosen_logratios = ((pi_c_tok - ref_c_tok) * w_chosen).sum(dim=1)
        w_rejected_logratios = ((pi_r_tok - ref_r_tok) * w_rejected).sum(dim=1)
        delta_score = w_chosen_logratios - w_rejected_logratios

        # Unweighted non-EOS chosen log-ratio for one-sided DPOP hinge
        unw_chosen_logps = (pi_c_tok * ne_chosen).sum(dim=1)
        unw_rejected_logps = (pi_r_tok * ne_rejected).sum(dim=1)
        unw_ref_chosen_logps = (ref_c_tok * ne_chosen).sum(dim=1)
        unw_chosen_logratios = unw_chosen_logps - unw_ref_chosen_logps
        dpop_penalty = DPOP_LAMBDA * torch.clamp(-unw_chosen_logratios, min=0.0)

        logits = self.beta * delta_score - dpop_penalty
        loss = -F.logsigmoid(logits).mean()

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


def find_newline_token_ids(tokenizer):
    nl_ids, dnl_ids = set(), set()
    for s in ["\n", " \n"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            nl_ids.add(ids[0])
    for s in ["\n\n", " \n\n", ".\n\n", "\"\n\n"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        for tid in ids:
            dec = tokenizer.decode([tid])
            if "\n\n" in dec:
                dnl_ids.add(tid)
            elif dec == "\n":
                nl_ids.add(tid)
    return nl_ids, dnl_ids


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids = {tokenizer.eos_token_id}
    turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0:
        eos_ids.add(turn_id)
    nl_ids, dnl_ids = find_newline_token_ids(tokenizer)
    print(f"EOS mask ids={eos_ids} | nl_ids={nl_ids} | double_nl_ids={dnl_ids}", flush=True)

    def fmt_prompt(p):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # 1. Load 1,500 surgical core pairs
    good_lines = [l.strip() for l in pathlib.Path(SURG_GOOD).read_text(encoding="utf-8").splitlines() if " ||| " in l]
    bad_lines  = [l.strip() for l in pathlib.Path(SURG_BAD).read_text(encoding="utf-8").splitlines() if " ||| " in l]
    records = []
    for g, b in zip(good_lines[:1500], bad_lines[:1500]):
        pg, chosen = g.split(" ||| ", 1)
        pb, rejected = b.split(" ||| ", 1)
        records.append({
            "prompt": fmt_prompt(pg),
            "chosen": chosen + tokenizer.eos_token,
            "rejected": rejected + tokenizer.eos_token,
        })

    # 2. Load 452 fresh SPIN Round 2 (v17-rejected) full-scene pairs
    teacher_count = 0
    for line in pathlib.Path(TEACHER_JSL).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("chosen") or not r.get("rejected"):
            continue
        records.append({
            "prompt": fmt_prompt(r["prompt"]),
            "chosen": r["chosen"] + tokenizer.eos_token,
            "rejected": r["rejected"] + tokenizer.eos_token,
        })
        teacher_count += 1

    random.seed(42)
    random.shuffle(records)
    print(
        f"Loaded {len(records)} pairs (1500 surgical + {teacher_count} SPIN2 v17-rejected scenes) | "
        f"shared_w={SHARED_WEIGHT}, anchor_w={ANCHOR_WEIGHT}, eos_w=0.0, dpop_lambda={DPOP_LAMBDA}, "
        f"neftune={NEFTUNE_ALPHA}, max_length=896",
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
    attach_neftune(model, NEFTUNE_ALPHA)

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
        learning_rate=2.0e-5,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=896,
        logging_steps=5,
        save_strategy="steps",
        save_steps=80,
        save_total_limit=3,
        report_to="none",
    )

    trainer = V18DiffAnchorDPOPTrainer(
        model=model,
        ref_model=None,
        args=cfg,
        processing_class=tokenizer,
        train_dataset=ds,
        peft_config=peft_config,
        eos_ids=eos_ids,
        newline_ids=nl_ids,
        double_nl_ids=dnl_ids,
    )
    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("V18_DPO_OK:", OUT_DIR, flush=True)

    cmd = [
        sys.executable, CONV_PY,
        "--base", BASE + "/simpo_exp/base_cfg",
        "--outfile", OUT_GGUF,
        "--outtype", "f16",
        OUT_DIR,
    ]
    print("Converting to GGUF:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print("V18_GGUF_OK:", OUT_GGUF, flush=True)


if __name__ == "__main__":
    main()
