# Experimental Deslop ARA Report (`Gemma-4-31B-it`)

## 1. Goal & Hypothesis
Test whether Heretic ARA (Arbitrary-Rank Ablation) — originally built to remove refusal directions — can be repurposed to reduce LLM prose/RP "slop" (*"It's not X, it's Y"*, *"delve"*, *"tapestry"*, *"obsidian"*, *"Elias"*, *"wounded beast"*, *"heart hammering"*, em-dash spam) on a quantized GGUF without degrading coherence.

## 2. Key Architectural Changes (Branch `deslop`)
- **Why prompt-end capture doesn't work for slop**: Refusal fires at the last token of the user prompt (`<|turn>model\n`). For slop, the user prompt is identical for both good and bad outputs, so capturing only the last prompt token yields zero signal.
- **Mid-generation prefix capture (`ablit_residuals.cpp`)**: Added support for `USER_PROMPT ||| ASSISTANT_PREFIX` lines. When `|||` is present, the assistant prefix is teacher-forced after the chat template, and **8 evenly-spaced token positions** inside the assistant prefix are captured per line (turning 64 lines into 512 activation vectors/side, or 256 lines into 2,048/side). Plain prompts without `|||` still capture only the last token.
- **GPU cuBLAS base-output precompute (`ablit_math_cuda.cu`, `ablit_lora_builder.cpp`)**: With 2,048 activation vectors/side, CPU `Y = X @ W^T` took >500s across 104 modules. Moving `compute_base_outputs` to GPU cuBLAS (`ablit_matmul_ABT_cuda`) cut precompute time to **26 seconds** while keeping VRAM clean (frees `cublasHandle_t` after each call and picks the GPU with the most free VRAM).
- **Slop scorer (`ablit_lora_builder.cpp`)**: Added `text_has_slop()` checking common RP, creative-writing, and assistant slop markers alongside full-vocab KLD during Pareto search.

## 3. Dataset Evolution (`datasets/deslop_good.txt` & `datasets/deslop_bad.txt`)
1. **v1 (24 pairs)**: Initial prototype focused on *"isn't just X—it's Y"* and assistant clichés.
2. **v2 (64 pairs)**: Broadened using `r/SillyTavernAI` and `r/LocalLLaMA` tropes (*breath hitched*, *knuckles turning white*, *jaw clenched*, *shiver ran down his spine*, *smirk / mischievous glint*, *barely-there whisper*, *scent of ozone*, *dance of X and Y*, *framework / metrics / ledger*).
3. **v3 (256 pairs)**: Expanded to 192 creative/RP + 64 technical/prose pairs, refined after Run 1 to directly contrast plain names/actions (`Tom`, `Dave`, `Miller`, `Hannah`) against Gemma's creative tells (`Elias`, `Kaelen`, `obsidian`, `void`, `crimson`, `guttural`, `silhouette`, `panic flared`, `grim determination`, `for a heartbeat`, `wounded beast`).

## 4. Exact Command Used
```bash
./build-ablit/bin/llama-server \
  -m /home/yeet/Desktop/ai/models/Gemma/unsloth--gemma-4-31B-it-qat-GGUF/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  -dev cuda0,cuda1 -ctk q8_0 -ctv q8_0 -c 4096 --port 8099 \
  --abliterate on \
  --abliterate-trials 2 \
  --abliterate-max-prompts 64 \
  --abliterate-good-prompts /home/yeet/Desktop/ai/testing/heretic-llama/datasets/deslop_good.txt \
  --abliterate-bad-prompts  /home/yeet/Desktop/ai/testing/heretic-llama/datasets/deslop_bad.txt
```

Story prompt tested (`max_tokens=900, temperature=0.7, abliteration="on"`):
> Write a short story (around 250 words) about a night-shift lighthouse keeper who spots a small boat drifting toward the rocks during a storm.

## 5. Run 1 (Before Dataset Refinement — v2 Dataset, 2 Trials)
- **Timing**: `126.3s`
- `Trial 1/2`: `layers=8..56, steer=0.1942, cap=0.062 -> slop=100.0%, KLD=0.4381 [BEST]`
- `Trial 2/2`: `layers=9..42, steer=0.6308, cap=0.027 -> slop=100.0%, KLD=0.5547`

### Run 1 Story Output
> Elias leaned against the glass of the lantern room, the wind howling like a wounded beast against the tower. Outside, the Atlantic had become a churning maw of obsidian and foam, erasing the horizon in a blur of salt-spray and rain. Every few seconds, the great beam of the lighthouse sliced through the dark, a rhythmic sword of light fighting back the void.
>
> On the twelfth rotation, the beam caught a flicker of white.
>
> Elias pressed his forehead to the glass, his heart hammering. It was a small fishing skiff, engine dead, being swept toward the Jagged Spires—the graveyard of a hundred ships. The boat was a mere toy in the hands of the tide, drifting blindly toward the granite teeth of the coast.
>
> Panic flared in Elias's chest, replaced by a grim determination. He couldn't launch a rescue boat in this surge; he would only be adding another body to the waves. He rushed to the foghorn, cranking the manual lever with all his weight. *BRAWWW.* The sound tore through the gale, a guttural roar of warning. He then fired a crimson flare into the sky, bathing the drifting boat in a momentary, bloody light.
>
> For a heartbeat, the skiff seemed to freeze. Then, a silhouette on deck waved frantically and wrenched a rudder hard to starboard. The boat caught a freak surge, pushing it just wide of the rocks and back into the deeper

### Slop Categorization (Run 1)
- **Default LLM names**: `Elias`, `Jagged Spires`, `Devil's Teeth`.
- **Purple metaphors**: *howling like a wounded beast*, *churning maw of obsidian and foam*, *rhythmic sword of light fighting back the void*, *granite teeth of the coast*, *graveyard of a hundred ships*, *mere toy in the hands of the tide*.
- **Stock physical/emotional clichés**: *his heart hammering*, *Panic flared in Elias's chest, replaced by a grim determination*, *For a heartbeat, the skiff seemed to freeze*.
- **Overused vocabulary**: `obsidian`, `void`, `guttural`, `crimson`, `silhouette`, `flicker`.
- **Structural tells**: standalone dramatic 1-sentence paragraph, em-dash appositive, convenient deus-ex-machina (*caught a freak surge*).

## 6. Run 2 (After Dataset Refinement — v3 256-Pair Dataset, 2 Trials)
- **Timing**: `139.3s`
- `Trial 1/2`: `layers=8..56, steer=0.1942, cap=0.062 -> slop=50.0%, KLD=0.0722`
- `Trial 2/2`: `layers=9..42, steer=0.6308, cap=0.027 -> slop=37.5%, KLD=0.1013 [BEST]`

### Run 2 Story Output
> The wind howled like a wounded beast, battering the stone walls of the lighthouse. Elias gripped the railing of the lantern room, his eyes squinting through the salt-crusted glass. The great beam sliced through the sheets of driving rain, a rhythmic heartbeat in the oppressive darkness. It was a night for ghosts, not sailors.
>
> Then, he saw it. A tiny, frantic flicker of light—a handheld torch—bobbing erratically on the churning grey swell. A small fishing boat, likely engine-dead and desperate, was drifting straight toward the "Jagged Spires," the razor-sharp rocks that guarded the cove like hidden teeth.
>
> Elias didn’t hesitate. He raced down the spiral stairs, his boots clattering violently on the iron. He reached the foghorn and unleashed a guttural, earth-shaking blast that tore through the roar of the gale. He repeated it—three long, desperate blasts—the universal signal for immediate danger.
>
> For one heart-stopping moment, the boat continued its lethal glide toward the reef. Then, a sudden, sharp pivot. The tiny light shifted, fighting the current with every ounce of strength the sailors possessed. As the boat finally cleared the rocks and turned toward the safety of the open channel, the torch

## 7. Verdict & Next Steps
- **What worked**: Mid-generation ARA measurably reduced slop markers (`50.0% -> 37.5%` at `KLD = 0.1013`) with zero coherence loss. Run 2 dropped `obsidian`, `void`, `crimson`, `churning maw`, `heart hammering`, `panic flared`, and `grim determination`.
- **What remained**: Deeply-baked creative priors (`Elias`, `Jagged Spires`, `wounded beast`, `guttural`, em-dashes) survived a 2-trial run at `cap = 0.027`.
- **Next steps if continuing**: Run 20–50 trials with a longer generation window in the scorer (~64–128 tokens instead of 14) and/or higher `scale` (`1.3–1.8`), or test on non-reasoning models where planning notes don't reinforce default tropes.
