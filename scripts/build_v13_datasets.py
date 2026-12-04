#!/usr/bin/env python3
"""Build two clean datasets on 192.168.0.113:
1. Balanced synthetic surgical DPO pairs (deslop_v13_balanced_{good,bad}.txt)
   - Balanced across adj_adj, cliche, ai_name, antithesis, emdash (capped so no single category dominates)
2. Top-400 curated zero-slop human stories from euclaise/WritingPrompts_curated
   - Filtered for 0 slop hits, 250-650 words, dialogue presence, high lexical richness, no Reddit meta.
"""
import json, os, random, re, sys
sys.path.insert(0, "/home/yeet/Desktop/ai/testing/heretic-llama")
import deslop_pipeline_v2 as v2
from datasets import load_dataset

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
PAIRS_FILE = BASE + "/v10_pairs.jsonl"
OUT_DPO_G  = BASE + "/datasets/deslop_v13_balanced_good.txt"
OUT_DPO_B  = BASE + "/datasets/deslop_v13_balanced_bad.txt"
OUT_WP_SFT = BASE + "/datasets/human_wp_best_400_sft.jsonl"

random.seed(42)

def one_line(t):
    return re.sub(r"\s+", " ", (t or "")).strip()

# ------------------------------------------------------------------ 1. Balanced Synthetic DPO
buckets = {"adj_adj": [], "cliche": [], "antithesis": [], "emdash": [], "ai_name": []}
seen = set()

with open(PAIRS_FILE, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        prompt = one_line(r.get("prompt", ""))
        if not prompt:
            continue
        for c in r.get("changes", []):
            if c.get("reason") or not c.get("before") or not c.get("after"):
                continue
            before, after = one_line(c["before"]), one_line(c["after"])
            if not before or not after or before == after:
                continue
            wb, wa = len(before.split()), len(after.split())
            if wb < 4 or wa < 4:
                continue
            key = (before, after)
            if key in seen:
                continue
            seen.add(key)
            pats = set(c.get("patterns") or [])
            # Assign to rarest matching bucket first
            for bname in ("antithesis", "emdash", "cliche", "adj_adj"):
                if bname in pats:
                    buckets[bname].append((prompt, after, before))
                    break

        # Also extract clean ai_name sentence pairs from renamed scenes
        draft = r.get("draft", "")
        if r.get("ok") and draft:
            renamed, swaps = v2.rename_names(draft, r["id"], r.get("prompt", ""))
            if swaps:
                d_sents = [t for k, t in v2.split_exact(draft) if k == "s"]
                r_sents = [t for k, t in v2.split_exact(renamed) if k == "s"]
                if len(d_sents) == len(r_sents):
                    for ds, rs in zip(d_sents, r_sents):
                        ds1, rs1 = one_line(ds), one_line(rs)
                        if ds1 != rs1 and len(ds1.split()) >= 6 and (ds1, rs1) not in seen:
                            seen.add((ds1, rs1))
                            buckets["ai_name"].append((prompt, rs1, ds1))
                            break  # max 1 name pair per scene

caps = {"adj_adj": 250, "cliche": 250, "ai_name": 100, "antithesis": 250, "emdash": 50}
selected = []
print("=== Synthetic DPO Buckets (available -> selected) ===")
for k, cap in caps.items():
    items = buckets[k]
    random.shuffle(items)
    take = items[:cap]
    selected.extend(take)
    print(f"  {k:<12}: {len(items):4d} available -> {len(take):4d} selected")

random.shuffle(selected)
os.makedirs(os.path.dirname(OUT_DPO_G), exist_ok=True)
with open(OUT_DPO_G, "w", encoding="utf-8") as fg, open(OUT_DPO_B, "w", encoding="utf-8") as fb:
    for p, g, b in selected:
        fg.write(f"{p} ||| {g}\n")
        fb.write(f"{p} ||| {b}\n")
print(f"Wrote {len(selected)} balanced DPO pairs to:\n  {OUT_DPO_G}\n  {OUT_DPO_B}")

# ------------------------------------------------------------------ 2. Curate Top-400 Human WP
META_RE = re.compile(r"\b(edit:|thanks for the gold|part 2|r/|subreddit|upvote|feedback welcome|shameless plug)\b", re.I)

ds = load_dataset("euclaise/WritingPrompts_curated", split="train[:15000]")
p_col = "prompt" if "prompt" in ds.column_names else ds.column_names[0]
b_col = "body" if "body" in ds.column_names else ds.column_names[-1]

candidates = []
for row in ds:
    prompt = one_line(str(row.get(p_col, "")))
    body = (str(row.get(b_col, "")) or "").strip()
    if not prompt or not body or META_RE.search(body):
        continue
    words = body.split()
    nw = len(words)
    if not (250 <= nw <= 650):
        continue
    # Zero slop hits
    if v2.find_patterns(body):
        continue
    # Must have dialogue (real character interaction)
    if body.count('"') < 4:
        continue
    # Lexical richness score (type-token ratio on first 250 words)
    ttr = len(set(w.lower().strip(".,!?\"'") for w in words[:250])) / 250.0
    if ttr < 0.58:
        continue
    candidates.append((ttr, prompt, body, nw))

candidates.sort(key=lambda x: -x[0])
top400 = candidates[:400]
with open(OUT_WP_SFT, "w", encoding="utf-8") as f:
    for ttr, prompt, body, nw in top400:
        f.write(json.dumps({"prompt": prompt, "completion": body, "words": nw, "ttr": round(ttr, 3)}, ensure_ascii=False) + "\n")

print(f"\n=== Curated Human WritingPrompts ===")
print(f"  Scanned 15,000 stories -> {len(candidates)} passed zero-slop + dialogue + richness filter -> saved top {len(top400)}")
if top400:
    print(f"  Top-400 TTR range: {top400[-1][0]:.3f} .. {top400[0][0]:.3f}, mean words: {sum(x[3] for x in top400)/len(top400):.0f}")
    print(f"  Wrote: {OUT_WP_SFT}")
