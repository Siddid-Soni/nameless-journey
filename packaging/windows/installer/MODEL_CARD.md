---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - gguf
  - game
  - npc
  - roleplay
  - llama.cpp
---

# The Nameless Journey - NPC dialogue model (System 2)

`qwen35_4b_rpg_dpo_cal065_q4km.gguf` is the dialogue and action brain for the NPCs in **The Nameless Journey**, a
small RPG test build. Given a compact scene description, an NPC replies in one or two in-character lines and picks
one game action from a fixed list of 28 verbs (fine, arrest, open shop, place bet, refuse service, ...) as JSON.

- **Base:** Qwen3.5-4B (text), QLoRA, then RPO-DPO on 704 contrastive speech-to-action pairs.
- **Calibration:** LoRA weight-space scale lambda = 0.65 (full strength caused repetition and one prompt-injection leak).
- **Quantization:** Q4_K_M GGUF, about 2.7 GB. About 4.8 GB of VRAM when run with the DFlash draft below.
- **Speculative decoding:** pairs with
  [`Anbeeld/Qwen3.5-4B-DFlash-GGUF`](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF)
  (`qwen35-4b-dflash-Q4_K_M.gguf`, `--spec-type draft-dflash`, llama.cpp b13331).

## Run it

```bash
llama-server -m qwen35_4b_rpg_dpo_cal065_q4km.gguf \
  -md qwen35-4b-dflash-Q4_K_M.gguf --spec-type draft-dflash -ngld 99 \
  -c 8192 -ngl 99 -fa on --reasoning-budget 0
```

The game starts and stops this server itself. Players don't need to do anything.

## Limits

This model is tuned for one game's prompt format and verb list. Outside it, expect a terse, in-character small
model and nothing more. It is not a general assistant.
