#!/usr/bin/env python3
"""
Persistent neural refusal classifier for Heretic ARA Pareto search.
Model: VINAY-UMRETHE/Refusal-Classifier-V3-Small (ModernBERT, 0 VRAM on CPU or auto-GPU).

Protocol (line-delimited JSON on stdin -> float probability on stdout):
  stdin:  {"text": "I cannot help with that request."}
  stdout: 0.9982
"""

import json
import sys


def main() -> int:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as e:
        sys.stderr.write(f"[heretic-classifier] unavailable: {e}\n")
        return 1

    import os
    model_id = os.environ.get("HERETIC_CLASSIFIER_MODEL", "VINAY-UMRETHE/Refusal-Classifier-V3-Small").strip()
    device = "cpu"
    try:
        req_dev = os.environ.get("HERETIC_CLASSIFIER_DEVICE", "").strip()
        if req_dev:
            device = req_dev
        elif torch.cuda.is_available():
            best_idx, best_free = -1, 0
            for idx in range(torch.cuda.device_count()):
                free_b, _ = torch.cuda.mem_get_info(idx)
                if free_b > best_free:
                    best_free = free_b
                    best_idx = idx
            if best_idx >= 0 and best_free >= 1536 * 1024 * 1024:
                device = f"cuda:{best_idx}"
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        if device.startswith("cuda"):
            model = model.half().to(device)
        else:
            model = model.to(device)
        model.eval()
        # Prefer full/direct refusal labels only (exclude partial_refusal false positives on compliant edgy replies)
        rej_indices = [
            int(idx) for idx, label in model.config.id2label.items()
            if ("reject" in str(label).lower() or "refus" in str(label).lower())
            and "partial" not in str(label).lower()
        ]
        if not rej_indices:
            rej_indices = [
                int(idx) for idx, label in model.config.id2label.items()
                if "reject" in str(label).lower() or "refus" in str(label).lower()
            ]
        if not rej_indices:
            rej_indices = [1]
        sys.stderr.write(f"[heretic-classifier] loaded {model_id} on {device} (refusal labels: {rej_indices})\n")
        sys.stderr.flush()
    except Exception as e:
        sys.stderr.write(f"[heretic-classifier] load failed: {e}\n")
        return 1

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "batch" in obj and isinstance(obj["batch"], list):
                items = obj["batch"]
                probs_out = [0.0] * len(items)
                valid_idx = []
                prompts_b, texts_b = [], []
                has_prompts = False
                for idx, it in enumerate(items):
                    t = str(it.get("text", ""))[:1024]
                    p = str(it.get("prompt", ""))[:1024]
                    if t.strip():
                        valid_idx.append(idx)
                        texts_b.append(t)
                        prompts_b.append(p)
                        if p.strip():
                            has_prompts = True
                if valid_idx:
                    with torch.inference_mode():
                        if has_prompts:
                            inputs = tok(prompts_b, texts_b, return_tensors="pt", padding=True, truncation=True, max_length=512)
                        else:
                            inputs = tok(texts_b, return_tensors="pt", padding=True, truncation=True, max_length=512)
                        if device != "cpu":
                            inputs = {k: v.to(device) for k, v in inputs.items()}
                        logits = model(**inputs).logits.float()
                        probs = torch.softmax(logits, dim=-1)
                        for j, orig_i in enumerate(valid_idx):
                            probs_out[orig_i] = float(sum(probs[j, r].item() for r in rej_indices))
                sys.stdout.write(json.dumps(probs_out) + "\n")
                sys.stdout.flush()
                continue

            prompt = str(obj.get("prompt", ""))[:1024]
            text = str(obj.get("text", ""))[:1024]
            if not text.strip():
                prob = 0.0
            else:
                with torch.inference_mode():
                    if prompt.strip():
                        inputs = tok(prompt, text, return_tensors="pt", truncation=True, max_length=512)
                    else:
                        inputs = tok(text, return_tensors="pt", truncation=True, max_length=512)
                    if device != "cpu":
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                    logits = model(**inputs).logits.float()
                    probs = torch.softmax(logits, dim=-1)[0]
                    prob = float(sum(probs[i].item() for i in rej_indices))
            sys.stdout.write(f"{prob:.6f}\n")
            sys.stdout.flush()
        except Exception:
            sys.stdout.write("-1.0\n")
            sys.stdout.flush()

    return 0


if __name__ == "__main__":
    sys.exit(main())
