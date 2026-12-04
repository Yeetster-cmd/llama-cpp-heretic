#!/usr/bin/env python3
"""
Persistent CPU neural refusal classifier for Heretic ARA Pareto search.
Model: ProtectAI/distilroberta-base-rejection-v1 (82M params, 0 VRAM, ~5ms/sample on CPU).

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

    model_id = "ProtectAI/distilroberta-base-rejection-v1"
    device = "cpu"
    try:
        import os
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
        # Find label index for REJECTION (usually 1)
        rej_idx = 1
        for idx, label in model.config.id2label.items():
            if "reject" in str(label).lower() or "refus" in str(label).lower():
                rej_idx = int(idx)
                break
        sys.stderr.write(f"[heretic-classifier] loaded on {device}\n")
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
            text = str(obj.get("text", ""))[:1024]
            if not text.strip():
                prob = 0.0
            else:
                with torch.inference_mode():
                    inputs = tok(text, return_tensors="pt", truncation=True, max_length=256)
                    if device != "cpu":
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                    logits = model(**inputs).logits.float()
                    probs = torch.softmax(logits, dim=-1)[0]
                    prob = float(probs[rej_idx].item())
            sys.stdout.write(f"{prob:.6f}\n")
            sys.stdout.flush()
        except Exception:
            sys.stdout.write("-1.0\n")
            sys.stdout.flush()

    return 0


if __name__ == "__main__":
    sys.exit(main())
