#!/usr/bin/env python3
"""Extract focused purple-prose (adj_adj, cliche, antithesis) minimal pairs from v10_pairs.jsonl.

Excludes ai_name swaps so ARA's linear capacity is 100% focused on prose style
(coordinate adjective stacking, purple-prose cliches, and antithesis).

Each pair is formatted as:
  <prompt> ||| <optional 1-sentence context> <edited_sentence>

Usage:
  python3 extract_purple_prose_pairs.py
  python3 extract_purple_prose_pairs.py --only adj_adj
"""
import argparse, json, os, re

BASE = "/home/yeet/Desktop/ai/testing/heretic-llama"
PAIRS_FILE = BASE + "/v10_pairs.jsonl"
OUT_GOOD = BASE + "/datasets/deslop_v11_purple_good.txt"
OUT_BAD  = BASE + "/datasets/deslop_v11_purple_bad.txt"

ALLOWED_PATTERNS = {"adj_adj", "cliche", "antithesis", "emdash"}

def one_line(t):
    return re.sub(r"\s+", " ", (t or "")).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=PAIRS_FILE)
    ap.add_argument("--out-good", default=OUT_GOOD)
    ap.add_argument("--out-bad", default=OUT_BAD)
    ap.add_argument("--only", default="", help="Comma-separated pattern filter, e.g. adj_adj or adj_adj,cliche")
    args = ap.parse_args()

    allowed = set(args.only.split(",")) if args.only else ALLOWED_PATTERNS
    good_lines, bad_lines = [], []
    counts = {}
    len_ratios = []

    with open(args.pairs, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            prompt = one_line(r.get("prompt", ""))
            if not prompt:
                continue
            for c in r.get("changes", []):
                # Only keep successful sentence edits (skip rejected or scene-level)
                if c.get("reason") or not c.get("before") or not c.get("after"):
                    continue
                pats = set(c.get("patterns") or [])
                matched = pats & allowed
                if not matched:
                    continue
                before = one_line(c["before"])
                after  = one_line(c["after"])
                if not before or not after or before == after:
                    continue
                wb, wa = len(before.split()), len(after.split())
                if wb < 4 or wa < 4:
                    continue
                len_ratios.append(wa / wb)
                for p in matched:
                    counts[p] = counts.get(p, 0) + 1
                good_lines.append(f"{prompt} ||| {after}")
                bad_lines.append(f"{prompt} ||| {before}")

    os.makedirs(os.path.dirname(args.out_good), exist_ok=True)
    with open(args.out_good, "w", encoding="utf-8") as fg, open(args.out_bad, "w", encoding="utf-8") as fb:
        for g, b in zip(good_lines, bad_lines):
            fg.write(g + "\n")
            fb.write(b + "\n")

    mean_lr = sum(len_ratios) / len(len_ratios) if len_ratios else 0.0
    print(f"Extracted {len(good_lines)} focused purple-prose pairs (mean len ratio: {mean_lr:.3f})")
    print("Pattern breakdown:", counts)
    print(f"Wrote:\n  {args.out_good}\n  {args.out_bad}")

if __name__ == "__main__":
    main()
