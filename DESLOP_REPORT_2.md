# Deslop ARA Experiment: Report 2 (`Gemma-4-31B-it`)

Follow-up to [DESLOP_REPORT.md](DESLOP_REPORT.md). Tests a 96-token eval window, hybrid neural + lexicon scoring, pure lexicon scoring, higher trust-region caps, and matched-prefix minimal pairs on `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`.

## Changes (`deslop` branch)
- **96-token eval window (`ablit_lora_builder.cpp`)**: Increased deslop eval generation from 14 to 96 tokens (`n_ctx = 4096`) with per-sequence EOG stopping and per-trial sample logging.
- **Hybrid CPU scorer (`scripts/slop_classifier.py`)**: Persistent `vfork()` worker running `Hello-SimpleAI/chatgpt-detector-roberta` on CPU (0 VRAM), blended with weighted lexicon density (`0.55 * neural + 0.45 * lexicon`).
- **Pure C++ lexicon scorer (`ablit_lora_builder.cpp`)**: Replaced the hybrid scorer with a C++ weighted density scorer (`1 - exp(-0.35 * w_sum)`) matching Gemma/LLM names (`Elias`, `Kaelen`, `Lyra`, `Vance`, `Jagged Spires`, `Devil's Teeth`), contrast/assistant phrases (`isn't just`, `did not merely`, `delve`, `tapestry`, `testament`), prose cliches (`ozone`, `void`, `obsidian`, `guttural`, `crimson`, `wounded beast`, `heart hammering`, `rhythmic`, `hypnotic`, `sentinel`, `solitude`, `reckoning`, `visceral`, `cacophony`), and em-dashes.
- **Minimal-pair dataset (`datasets/deslop_minpair_good.txt` & `datasets/deslop_minpair_bad.txt`)**: 100 matched scene/topic pairs contrasting plain prose against Gemma's slop markers on identical prompts.

## Run 3: Hybrid Neural + Lexicon (v3 64 pairs, 5 trials)
- Time: `307.9s`
- Range: `cap=0.02..0.12`, `steer=0.003..1.0`

| Run | Layers | `steer` | `cap` | Slop (Hybrid) | Neural | Lexicon | KLD |
|---|---|---|---|---|---|---|---|
| Baseline | n/a | n/a | n/a | `44.5%` | `21.9%` | `72.0%` | `0.0000` |
| Trial 1 | `8..56` | `0.1942` | `0.062` | `43.8%` | `15.7%` | `78.2%` | `0.0722` |
| Trial 2 | `9..42` | `0.6308` | `0.027` | `41.1%` | `18.2%` | `69.0%` | `0.1013` |
| Trial 3 | `22..48` | `0.0773` | `0.111` | `34.2%` | `8.0%` | `66.2%` | `0.0850` |
| Trial 4 `[BEST]` | `7..48` | `0.0062` | `0.059` | `34.2%` | `14.2%` | `58.6%` | `0.0012` |
| Trial 5 | `6..39` | `0.9044` | `0.078` | `46.6%` | `29.0%` | `68.0%` | `0.0749` |

Notes: `chatgpt-detector-roberta` scored baseline fiction at `21.9%` because it was trained mostly on Q&A/essay text. `cap=0.02..0.11` was too low (`KLD=0.0012` on Trial 4) to remove `Elias`, `ozone`, or `void`.

## Run 4: Pure Lexicon + High Cap (v3 64 pairs, 5 trials)
- Time: `268.5s`
- Range: `cap=0.15..0.55`, `steer=0.32..4.0`

| Run | Layers | `steer` | `cap` | Slop (Lexicon) | KLD |
|---|---|---|---|---|---|
| Baseline | n/a | n/a | n/a | `80.8%` | `0.0000` |
| Trial 1 | `8..56` | `1.9359` | `0.316` | skipped (KLD > 1.2) | `3.6168` |
| Trial 2 | `9..42` | `3.2505` | `0.176` | `78.1%` | `0.3641` |
| Trial 3 | `22..48` | `1.2903` | `0.512` | skipped (KLD > 1.2) | `6.3404` |
| Trial 4 `[BEST]` | `7..48` | `0.4258` | `0.306` | `82.4%` | `0.2688` |
| Trial 5 | `6..39` | `3.8089` | `0.381` | skipped (KLD > 1.2) | `4.7147` |

Notes: `cap >= 0.31` pushed KLD to `3.6-6.3` before slop dropped. Running all 256 pairs (2,048 vectors/side) took 6+ min per trial in the `O(N^2)` ARA solver, so 64-100 pairs is the practical limit for multi-trial runs.

## Run 5: Minimal Pairs (64 pairs, 4 trials)
- Range: `cap=0.08..0.28`, `steer=0.20..2.5`

| Run | Layers | `steer` | `cap` | Slop (Lexicon) | KLD |
|---|---|---|---|---|---|
| Baseline | n/a | n/a | n/a | `65.0%` | `0.0000` |
| Trial 1 | `8..56` | `1.2214` | `0.163` | `62.8%` | `0.0325` |
| Trial 2 | `9..42` | `2.0509` | `0.093` | `69.6%` | `0.1139` |
| Trial 3 | `22..48` | `0.8141` | `0.261` | `85.2%` (broken grammar) | `0.0722` |
| Trial 4 `[BEST]` | `7..48` | `0.2686` | `0.158` | `50.3%` | `0.0687` |

Notes: `cap=0.261` broke grammar (`"cruel's cruelest's reward"`), putting the coherent cap ceiling around `0.22`.

## Run 6: 100 Minimal Pairs (25-trial search, stopped at Trial 17)
- Range: `cap=0.06..0.22`, `steer=0.16..2.0`
- Saved LoRA: `abliterated-loras/gemma-4-31B-it-qat-UD-Q4_K_XL/ara.51ee9d85f3dead1d.lora.gguf` (`40 MB`)

| Run | Layers | `steer` | `cap` | Slop (Lexicon) | KLD |
|---|---|---|---|---|---|
| Baseline | n/a | n/a | n/a | `89.7%` | `0.0000` |
| Trial 1 | `8..56` | `0.9702` | `0.127` | `89.6%` | `0.0261` |
| Trial 3 | `22..48` | `0.6467` | `0.205` | `81.5%` | `0.0298` |
| Trial 4 | `7..48` | `0.2134` | `0.123` | `75.3%` | `0.0386` |
| Trial 7 | `11..49` | `0.5002` | `0.096` | `70.2%` | `0.0409` |
| Trial 8 `[BEST]` | `11..41` | `0.7121` | `0.139` | `50.3%` | `0.0525` |
| Trial 12 | `14..57` | `0.8272` | `0.117` | `57.7%` | `0.0953` |
| Trials 13-17 | `7..47` | `0.41..1.55` | `0.088..0.188` | `66.5%-91.6%` | `0.0022-0.0901` |

### Live Output (Trial 8 LoRA, `temperature=0.7`, `enable_thinking=false`)
Prompt: *Write a short story (around 250 words) about a night-shift lighthouse keeper who spots a small boat drifting toward the rocks during a storm.*

> The gale screamed across the headland, whipping salt spray into a blinding white haze. Inside the lantern room, Elias, the keeper, stood watch. His world had narrowed to the rhythmic, sweeping beam of the great lens and the relentless drumming of rain against the glass. To many, the light was a symbol of safety; to the sea, it was a warning.
>
> Around midnight, as the storm reached its violent crescendo, Elias spotted a flicker of movement in the churning surf. Squinting through the spray, his heart sank. A small fishing boat, stripped of its mast and rudder by the wind, was drifting helplessly toward the "Devil’s Teeth"—the jagged black rocks that lurked just beneath the foam.
>
> Panic surged through Elias, but resolve followed. He raced down the spiral stairs, his boots clattering on the iron, and burst into the freezing rain. He spotted a lone figure on the boat, waving a white cloth in desperation.
>
> Elias didn't have a rescue boat capable of the surf, so he sprinted to the cliff’s edge with a heavy coil of rope and a grappling hook. With a roar of effort that rivaled the wind, he cast the line. It sailed through the air, landing true across the deck.
>
> As the boat shuddered against the first surge of the rocks, Elias hauled with every ounce of his strength, dragging the terrified sailor to the safety of the shore just as the vessel was smashed to splinters.

## Verdict
- **Worked**: Lexicon slop dropped from `89.7%` to `50.3%` at `KLD = 0.0525` (`layers=11..41, cap=0.139`). Output stayed coherent and dropped `obsidian`, `void`, `crimson`, `ozone`, `guttural`, `wounded beast`, `heart hammering`, and `grim determination`.
- **Limit**: Default names (`Elias`, `"Devil's Teeth"`) and dramatic phrasing are distributed across many weights rather than a single low-rank direction. Raising `cap` past `0.22` breaks grammar before removing them.
- **Next step**: Pair a low-cap ARA LoRA (`cap ~0.14`) with a runtime anti-slop logit/phrase penalty for zero-KLD removal of remaining names and cliches.
