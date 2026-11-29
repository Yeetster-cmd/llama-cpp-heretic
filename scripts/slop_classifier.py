#!/usr/bin/env python3
"""Persistent CPU hybrid slop classifier for Heretic-LLaMA deslop ARA.

Reads one JSON line per request on stdin:
    {"texts": ["...", "..."]}
Writes one JSON line per response on stdout:
    {"scores": [0.82, ...], "neural": [0.91, ...], "lexicon": [0.70, ...]}

Uses Hello-SimpleAI/chatgpt-detector-roberta on CPU (0 VRAM) blended with a
weighted lexicon + structural slop-density scorer.
"""

import json
import os
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Weighted slop phrases/words: (pattern, weight)
SLOP_PATTERNS = [
    # High-signal Gemma/LLM names & places
    (r"\belias\b", 2.0),
    (r"\bkaelen\b", 2.0),
    (r"\blyra\b", 1.5),
    (r"\bvance\b", 1.5),
    (r"\bjagged spires\b", 2.0),
    (r"\bdevil's teeth\b", 2.0),
    # Classic LLM contrast / assistant slop
    (r"\bisn't just\b", 2.0),
    (r"\bit's not just\b", 2.0),
    (r"\bwasn't just\b", 2.0),
    (r"\bnot just about\b", 2.0),
    (r"\baren't just\b", 2.0),
    (r"\bdelve\b", 2.0),
    (r"\btapestry\b", 2.0),
    (r"\btestament\b", 1.5),
    (r"\bever-evolving\b", 2.0),
    (r"\bfast-paced landscape\b", 2.0),
    (r"\bparadigm shift\b", 2.0),
    (r"\bgame-changer\b", 1.5),
    (r"\bcornerstone\b", 1.5),
    (r"\bgreat question\b", 2.0),
    (r"\blet's break\b", 1.5),
    (r"\bcertainly!\b", 1.5),
    (r"\babsolutely!\b", 1.5),
    # RP / purple prose clichés
    (r"\bwounded beast\b", 2.0),
    (r"\bheart hammering\b", 2.0),
    (r"\bbreath hitched\b", 2.0),
    (r"\bbreath caught\b", 1.8),
    (r"\bknuckles turning white\b", 2.0),
    (r"\bshiver ran down\b", 2.0),
    (r"\bjaw clenched\b", 1.5),
    (r"\bmischievous glint\b", 2.0),
    (r"\bbarely-there whisper\b", 2.0),
    (r"\bscent of ozone\b", 2.0),
    (r"\bbreath (?:she|he) didn't know\b", 2.0),
    (r"\bpanic flared\b", 1.8),
    (r"\bgrim determination\b", 1.8),
    (r"\bfor a heartbeat\b", 1.8),
    (r"\bheart-stopping\b", 1.5),
    (r"\bchurning maw\b", 2.0),
    (r"\bdance of \b", 1.5),
    (r"\bobsidian\b", 1.8),
    (r"\bguttural\b", 1.8),
    (r"\bcrimson\b", 1.5),
    (r"\bsilhouette\b", 1.2),
    (r"\bsymphony\b", 1.5),
    (r"\bflicker\b", 0.8),
    (r"\bvoid\b", 1.0),
]
COMPILED_PATTERNS = [(re.compile(p, re.IGNORECASE), w) for p, w in SLOP_PATTERNS]


def lexicon_slop_score(text: str) -> float:
    if not text or not text.strip():
        return 1.0
    words = re.findall(r"\b\w+\b", text)
    n_words = max(15, len(words))
    weight_sum = 0.0
    for rx, w in COMPILED_PATTERNS:
        hits = len(rx.findall(text))
        if hits:
            weight_sum += hits * w
    # Em-dash density penalty (more than 1 per 80 words)
    em_dashes = text.count("\u2014") + text.count("--")
    if em_dashes > 0:
        weight_sum += em_dashes * 0.9
    # Normalize per 80 words, saturate smoothly with 1 - exp(-x)
    density = (weight_sum / (n_words / 80.0))
    import math
    return min(1.0, 1.0 - math.exp(-0.45 * density))


def main() -> None:
    model_id = os.environ.get("ABLIT_SLOP_MODEL", "Hello-SimpleAI/chatgpt-detector-roberta")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        model.eval()
        # Find AI/ChatGPT label index
        ai_idx = 1
        id2label = getattr(model.config, "id2label", {}) or {}
        for k, v in id2label.items():
            lv = str(v).lower()
            if "chatgpt" in lv or "ai" in lv or "fake" in lv or "generated" in lv:
                ai_idx = int(k)
                break
        sys.stdout.write(json.dumps({"ready": True, "model": model_id, "ai_idx": ai_idx}) + "\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(json.dumps({"ready": False, "error": str(e)}) + "\n")
        sys.stdout.flush()
        sys.exit(1)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            texts = req.get("texts", [])
            if not texts:
                sys.stdout.write(json.dumps({"scores": [], "neural": [], "lexicon": []}) + "\n")
                sys.stdout.flush()
                continue

            lex_scores = [lexicon_slop_score(t) for t in texts]
            with torch.no_grad():
                enc = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                logits = model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, ai_idx].tolist()

            hybrid = [0.55 * float(n) + 0.45 * float(l) for n, l in zip(probs, lex_scores)]
            sys.stdout.write(
                json.dumps({
                    "scores": [round(x, 4) for x in hybrid],
                    "neural": [round(float(x), 4) for x in probs],
                    "lexicon": [round(float(x), 4) for x in lex_scores],
                }) + "\n"
            )
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
