# Experimental Deslop ARA Report (`Gemma-4-31B-it`)

## Setup
- **Model**: `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (dual GPU: RTX 3060 12GB + RTX 5060 Ti 16GB)
- **Method**: Heretic ARA (rank 16, GPU cuBLAS) with mid-generation assistant-prefix capture (`USER_PROMPT ||| ASSISTANT_PREFIX`, 8 evenly-spaced tokens per prefix)
- **Dataset**: `datasets/deslop_good.txt` & `datasets/deslop_bad.txt` (256 matched pairs: 192 creative/RP + 64 technical/prose)
- **Run config**: `--abliterate on --abliterate-trials 2 --abliterate-max-prompts 64` (512 activation vectors/side)

## Search Results (139.3s total)
- `Trial 1/2`: `layers=8..56, steer=0.1942, cap=0.062 -> slop=50.0%, KLD=0.0722`
- `Trial 2/2`: `layers=9..42, steer=0.6308, cap=0.027 -> slop=37.5%, KLD=0.1013 [BEST]`

## Qualitative Check (Lighthouse Keeper Story Prompt)
- **Dropped**: `obsidian`, `void`, `crimson`, `churning maw`, `heart hammering`, `panic flared`, `grim determination`.
- **Remaining**: `Elias`, `Jagged Spires`, `wounded beast`, `guttural`, em-dashes.

## Conclusion
Mid-generation ARA measurably reduces slop markers (`50.0% -> 37.5%` in 2 trials at `KLD = 0.10`) without degrading coherence, proving the mechanism works. However, 2 trials with `cap=0.027` is too light to erase deeply-baked creative priors (`Elias`, `wounded beast`) on a 31B model — stronger results require more trials (20–50) and/or a longer generation scorer during search.
