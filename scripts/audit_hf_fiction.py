#!/usr/bin/env python3
"""Pull real human fiction from HuggingFace and audit slop density vs Gemma-4 v10 clean edits."""
import sys
sys.path.insert(0, "/home/yeet/Desktop/ai/testing/heretic-llama")
from datasets import load_dataset
import deslop_pipeline_v2 as v2

def audit_texts(label, texts):
    words = sum(len(t.split()) for t in texts)
    counts = {}
    for t in texts:
        for k, v in v2.count_patterns(t).items():
            counts[k] = counts.get(k, 0) + v
    print(f"\n=== {label} ({len(texts)} samples, {words:,} words, mean {words/max(1,len(texts)):.0f} w) ===")
    for k in ("adj_adj", "cliche", "antithesis", "emdash", "ai_name"):
        c = counts.get(k, 0)
        print(f"  {k:<12}: {1000*c/max(1,words):5.2f} / 1k  (total {c})")

# 1. Real human Reddit WritingPrompts
ds_wp = load_dataset("euclaise/WritingPrompts_curated", split="train[:500]")
wp_col = "body" if "body" in ds_wp.column_names else ds_wp.column_names[-1]
wp_texts = [str(r[wp_col]) for r in ds_wp if r.get(wp_col) and 150 <= len(str(r[wp_col]).split()) <= 800][:400]
audit_texts(f"Human WritingPrompts (col={wp_col})", wp_texts)

# 2. Creative Writing ShareGPT
try:
    ds_cw = load_dataset("ChaoticNeutrals/Creative_Writing-ShareGPT", split="train[:400]")
    cw_texts = []
    for r in ds_cw:
        for m in r.get("conversations", []):
            if m.get("from") in ("gpt", "assistant") and 150 <= len(m.get("value", "").split()) <= 800:
                cw_texts.append(m["value"])
                break
    audit_texts("Creative_Writing-ShareGPT", cw_texts[:400])
except Exception as e:
    print("Creative_Writing-ShareGPT skipped:", e)
