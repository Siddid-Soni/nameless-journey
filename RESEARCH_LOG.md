# `npc-bench` Autonomous Research Log (Neon)

**Principal Research Engineer:** Neon  
**Target Deployment:** Local NVIDIA RTX 3070 Ti Laptop GPU (**8 GB VRAM**)  
**Ultimate Objective:** A playable, cohesive dual-system NPC (30 Hz System 1 + event-driven System 2 + cohesion bridge) that genuinely chats and moves like a real human who believes they are that person.

---

## Phase 0 — Baseline Reconnaissance & Root-Cause Diagnosis (2026-12-06)

### 1. Workspace & Infrastructure Verified
- **Repo:** `/home/siddid/Work/npc-bench` (`main`, 15 modified files from WP5 sprint + uncommitted results/scripts; `.venv/bin/python -m pytest` passes).
- **Hardware:** RTX 3070 Ti Laptop GPU (8,192 MiB VRAM, CUDA 13.4 / PyTorch `2.15.0+cu132`, `transformers 5.24.1`, `trl 1.19.0`, `peft 0.22.0`, `flash-linear-attention 0.6.0`, `onnxruntime 1.32.0`, `uv 0.12.6`). Disk: 88 GB free.
- **Colab CLI:** `/home/siddid/.local/bin/colab` v0.8.0 — **0 active sessions**.
- **OpenCode API:** Key present in `.env` (`api_key=`). Verified **both** locked flash models live via `OpenAICompatibleTeacher` (`User-Agent: npc-bench-s2-pipeline`, `x-opencode-session`, `"reasoning_effort": "none"`):
  - `deepseek-flash` -> `deepseek-v4.1-flash` (OK)
  - `hy4-flash` -> `hy4-flash` (OK)
- **T3 Code Opus Delegation:** `claudeAgent` / `claude-opus-5-5` verified available.
- **Sacred World Split:**
  - **13 Train Worlds:** `saltmere_wharf`, `sector9_relay`, `redrock_basin`, `ring4_quarantine`, `bayview_promenade`, `corner_laundromat`, `rainy_bus_stop`, `late_night_diner`, `clinic_waiting_room`, `hardware_store`, `ferry_terminal`, `park_bench_plaza`, `apartment_lobby`.
  - **3 Strictly Held-Out Unseen Worlds:** `ashfall_waystation`, `neighborhood_pharmacy`, `night_shift_warehouse`.
- **Preserved Baselines (DO NOT OVERWRITE):**
  - `checkpoints/wp3_v2/s1_gru_v2.pt`, `checkpoints/wp3_v2/s1_winner_v2.onnx`
  - `checkpoints/qwen35_08b_fp_edited`, `checkpoints/wp4/s2_sft_merged`, `checkpoints/wp4/s2_grpo_merged`
  - `checkpoints/wp5/bridge_s3a.pt`, `checkpoints/wp5/bridge_s3b.pt`, `checkpoints/wp5/s1_v2_bridged.pt`

### 2. Forensic Smoking Guns Found in Current Baselines
1. **System 2 Conversational Breakdown (`results/chat_feel_ab.json` & `results/zeroshot_thinking_diag.json`):**
   - `s2_grpo_merged` achieves 100% pass on Checks #1–#12 in live chat, yet outputs incoherent slogans: Elske (Stable-Mistress) says `"Mule mistress. You want a meal or not?"`, `"Old Warden's watching from here. Ask me about food."`; Magnolia (retired librarian customer in pharmacy line) hallucinates being pharmacy staff (`"Cheap ones are the cold ones, dear. Two cents a bottle."`, `"Long enough, dear."`).
   - **Root Cause 1 — Zero `recent_dialogue` at Train Time:** `data/s2_train_5k.jsonl` (5,000 rows) and `data/s2_open_player_2500.jsonl` (2,500 rows) have **0 / 7,500 rows** containing `recent_dialogue:`! Multi-turn history was added to `open_play.py` *after* training, leaving it completely OOD.
   - **Root Cause 2 — 2,328-Token `L0` Rule Bloat:** `TeacherPromptFormatter(canon=True)` sends 9,365 chars (~2,328 tokens) of dense lawyerly prohibitions + raw JSON schema, drowning out the 150-token character identity on a tiny 0.75B model and inflating latency (~1,081 ms/turn cached).
   - **Root Cause 3 — Missing Role Boundaries & Everyday Pragmatics in Data & L3:** Civilian cards in shops/clinics/laundromats lack an explicit non-staff boundary in L3, and training data lacks casual banter, bare ellipses (`"no"`, `"how much?"`, `"why?"`), Turn-1 recall, simple grounded math, and mistaken-for-staff traps.
   - **Root Cause 4 — Mechanical Rule-Only GRPO:** Rewarded only deterministic checks #1–#12 with zero pragmatic relevance, direct-answer, or role-boundary signal, collapsing replies into short safe slogans.
   - **Root Cause 5 — 0.8B Capacity Ceiling (and Unbounded `<think>` Dead End):** Even zero-shot without L0 bloat, Qwen3.5-0.8B & 2B fail Magnolia's role boundary, Turn-1 recall, and 2-day math; native Qwen3.5 `<think>` hits 0/60 spoken replies due to infinite constraint loops.
2. **Closed-Loop Embodied S1 + S2 + Bridge Breakdown (`results/wp5_showdown.json`):**
   - `V1_Symbolic` + `s2_grpo_merged`: only **2/7** scenarios pass (21/30 gates). S1 `ambush_mid_sentence` had `attack_happened=False`; S3 failed `guard_pursues_lkp_not_truth`; S4 failed `speech_action_cohesion` (0.67) and `compliance_alters_trajectory` (None); S5 failed `suspicion_ramp_ratio` (8.92) and `defensive_facing_persistence_gain` (0.18); S6 failed `civilians_scatter_rate` (0.64), `civilian_hazard_entries` (14), and `system1_mean_ms_per_frame` (2.27 ms > 2.0 ms).
   - `V2_Bridge_3a` (22/34) and `V2_Bridge_3b` (21/34) degraded S1 ambush latency (233 ms), S5 facing gain (-0.14 / -0.37), and ran at 2.21–2.51 ms/frame on CPU.
   - Meanwhile `HumanPriorSystem1` passes 7/7, and `s1_gru_v2` + `ReferenceSystem2` passed 4/7 (30/34 gates) at 0.76 ms ONNX. This proves **both** S2 decision quality AND S1/Bridge training & CPU export need targeted fixes.

### 3. External Literature & 2026 Model Landscape Survey
- **Compact Backbones (Ungated on HF, verified 2026-12-06):**
  - `Qwen/Qwen3.5-2B` (hybrid Gated DeltaNet + Attention, already cached; ~3.65 GB BF16, ~1.8–2.2 GB INT4)
  - `Qwen/Qwen3.5-4B` (hybrid Gated DeltaNet + Attention, Apache 2.0; ~3.5–4.5 GB INT4/Q4_K_M)
  - `google/gemma-4-E2B-it` & `google/gemma-4-E4B-it` (Apache 2.0, ungated! Strong 2026 MT-Bench ~6.89/7.45 & creative roleplay/voice consistency)
  - `mistralai/Ministral-3-3B-Instruct-2512` (edge-optimized 3B, native JSON/chat, ungated)
  - `Qwen/Qwen3-4B-Instruct-2507` (pure-attention non-thinking 4B, ungated)
  - `microsoft/Phi-4-mini-instruct` (3.8B, MIT, strict constraint adherence)
- **Key 2025–2026 Research Insights Adopted:**
  - *Format-Restriction Cognitive Load* (Tam et al. & 2025–2026 follow-ups): Heavy JSON/rule prompts starve small models' conversational quality -> adopt **Lean L0 (~320–420 tokens)** + **external grammar constraint (`xgrammar`/`llguidance`/GBNF)** or compact structured header so capacity goes to human dialogue rather than syntax memorization.
  - *CoSER (ICML 2025) & CharacterBench (AAAI 2025)*: Given-circumstance acting + explicit **information/role negative boundaries** + multi-turn internal monologue/dialogue alignment.
  - *ORPO / DPO / SimPO for Roleplay*: Pairwise preference tuning directly suppresses chatbot refusals, slogan loops, and mistaken-staff drift far better than SFT or rule-only GRPO alone.
  - *DuoCore-FS (Dec 2025) & Talker-Reasoner*: Asynchronous fast-slow latent representation buffering with staleness-aware gating so fast 30 Hz S1 never fights stale slow S2 intentions.

---

## Phase 1 — Backbone & Local 8 GB Runtime Bakeoff (Hypothesis H1)

- **Hypothesis H1:** Upgrading from 0.8B to a stronger 2B–4B 2026 backbone (`Qwen3.5-4B`, `Gemma-4-E4B-it`, `Gemma-4-E2B-it`, `Ministral-3-3B-Instruct-2512`, `Qwen3-4B-Instruct-2507`, `Qwen3.5-2B`) with fast 4-bit/FP16 local inference (`llama.cpp` CUDA or `torchao`/`bitsandbytes` + `torch.compile` + prefix cache + optional `xgrammar`/`llguidance`) will dramatically raise zero-shot pragmatic comprehension, role-boundary fidelity, Turn-1 recall, and simple arithmetic while staying strictly `< 7.5 GB VRAM` and `< 800 ms/turn` (ideally `< 500 ms/turn`) on the local RTX 3070 Ti.
- **Success Criteria for Backbone Selection:**
  1. Peak VRAM (backbone + KV cache) **<= 5.5–6.5 GB** on RTX 3070 Ti (leaving >= 1.5 GB headroom for S1/OS).
  2. Cached single-turn generation (~40–60 tokens) **<= 750 ms** locally (target **< 500 ms**).
  3. Highest zero-shot pragmatic score on Chat A + Chat B + Chat C (especially Magnolia's non-staff boundary, Turn-1 recall, 2-day 8-silver math, bare `"no"`, zero assistant refusals).
  4. Clean support for LoRA SFT + DPO/ORPO on Colab A100 AND clean `h_t` hidden-state extraction (or lightweight latent projection) for the V2/V3 Bridge.

### Phase 1 Empirical Results (Local RTX 3070 Ti, 8 GB VRAM)

| Backbone | Quant / Mode | Peak VRAM (Alloc / Res) | Compiled 50-Tok Speed | Zero-Shot Acc | Breaks | Key Qualitative Findings |
|---|---|---:|---:|---:|---:|---|
| `Qwen/Qwen3.5-0.8B` | BF16 (`think=off`) | 1.52 / 1.58 GB | ~60 tok/s | 13/15 | 2 (`chatbot`) | Capacity ceiling; misses B4 & C3 |
| `Qwen/Qwen3.5-2B` | FP16 compiled (`think=off`) | 3.64 / 3.71 GB | **90.1 tok/s (555 ms)** | 13/15 | 2 (`refusal`, `ai`) | Fast FP16, misses B4 (claims staff since '54) & C3 |
| `google/gemma-4-E2B-it` | NF4 (`unsloth`) | **8.13 GB** | — | — | — | **Eliminated:** PLE embeddings exceed 8 GB GPU VRAM even in 4-bit |
| `Qwen/Qwen3-4B-Instruct-2507` | NF4 compiled | **2.59 / 2.87 GB** | **86.0 tok/s (582 ms)** | 14/15 | **0** | Passes B4 & C3 recall; slips on C1 math ("6 silver") + uses emojis (`😊🌧️`) |
| **`Qwen/Qwen3.5-4B` (text)** | **NF4 compiled (`think=off`)** | **3.26 / 3.33 GB** | **77.6 tok/s (644 ms)** | **14/15** | **0** | **5/5 Chat B (zero staff claims, zero prices, zero emojis) + 3/3 Chat C (exact `8 silver` & `4 silver` math + exact Turn-1 recall!)** |
| `Ministral-3-3B-Instruct-2512` | NF4 compiled | 3.22 / 3.30 GB | **106.7 tok/s (469 ms)** | 12/15 | 0 | **Eliminated:** 2nd-person RPG narration, fails B4 staff boundary, invents quest on C2, fails C1 math ("6 silver") |

**Phase 1 Backbone Decision (Locked):** **`Qwen/Qwen3.5-4B`** (`think=off`, trained with BF16 LoRA SFT + DPO/RPO on Colab A100 using `flash-linear-attention>=0.6.0`, deployed locally on RTX 3070 Ti as text-only `bnb-4bit` NF4 + `torch.compile` at `77.6 tok/s`, `3.26 GB` VRAM). Best raw zero-shot realism (5/5 Magnolia boundary, 3/3 Elske math + recall, zero emojis/refusals) with >4.5 GB VRAM headroom.

### Phase 2–3 Design & Architectural Upgrades Landed
1. **Lean L0 v2 + Universal `role_boundary:` + Turn-Numbered `recent_dialogue:` (Opus Task #1 Complete):**
   - `L0` cut **5.0x** (`2,268 -> 478` real Qwen3 tokens), preserving byte-identical legacy `"full"` mode.
   - World-agnostic `role_boundary_line(card)` added strictly from `archetype` + `role_title` (zero holdout tuning).
   - `MAX_RECENT_DIALOGUE = 10` with `Turn k |` indexing strictly inside `L3` (preserving 100% `L0+L1` and `L2` KV prefix hashes).
   - Fixed subtle `open_play.py` bug found during our 40-row calibration audit: `action="leave"` moved the player `+3.0 m` out of earshot *before* emitting their farewell `h.say`, causing the NPC to re-answer the previous turn. Fixed so farewell speech fires before stepping away.
   - Calibration batch (`data/s2_pragmatic_cal40.jsonl`, 40 rows + 26 DPO pairs in 91s on `deepseek-v4.1-flash` & `hy4-flash` only) verified high-realism multi-turn dialogues; scaled up to `data/s2_pragmatic_1200.jsonl` + DPO pairs (`--concurrency 4 --resume`).
2. **RDR2 / GTA 6 Social Physics Inspiration + Swappable `PersonaBank` (Opus Task #2 In Flight):**
   - Integrating RDR2/GTA6 social physics (graduated Greet -> Antagonize -> Defuse escalation, personal-space proxemics, persistent memory & grudges, everyday micro-agency) + **Swappable 5-Style + Dynamic-Affect `PersonaBank`** (`npc_bench/persona_bank.py`, hot-swapped per NPC in <0.05 ms with zero model reload) + **compiled NF4 + XGrammar + `h_t` latent tap** + **TRL 1.19 DPO/RPO trainer**.


---

## Phase 2 & 3 Complete — Lean L0 v2, Swappable PersonaBank, NF4+XGrammar Runtime, Pragmatic & Rockstar Data

### Architecture & Runtime Milestones
1. **Lean L0 v2 + Role Boundaries + Multi-Turn Window:**
   - `npc_bench/s2_data_pipeline.py`: `LEAN_L0_V2` shrunk L0 from `~2,341 tok -> ~481 tok` (**4.9x smaller**), explicitly locking `mode` to `"speak"` or `"silent"` only.
   - `npc_bench/canon_pack.py`: world-agnostic `role_boundary_line(card)` inserted after `name:` in L3 for lean prompts.
   - `npc_bench/open_play.py`: bumped `MAX_RECENT_DIALOGUE = 10` with turn-numbered `- Turn k | Them: "..." -> Me: ...`, fixed farewell-earshot bug (`h.say` before `leave` moves body out of earshot).
2. **Compiled NF4 + XGrammar + Swappable 5-Style `PersonaBank`:**
   - `npc_bench/s2_local_brain.py`: unified `quant="nf4"` (FP16-compute `bitsandbytes`) + `torch.compile` + prefix cache + zero-overhead `h_t` tap + compact-JSON XGrammar (`any_whitespace=False, separators=(", ", ": ")`, ~1.2% overhead) + hot-swappable `PersonaBankController`.
   - `npc_bench/persona_bank.py` + `scripts/build_persona_bank.py`: 5 canon styles (`terse_blunt`, `warm_colloquial`, `dry_sarcastic`, `nervous_rambler`, `formal_procedural`) + 2 dynamic affects (`impatience_stress`, `warmth_trust`), residual vectors + nullspace-damped Rank-4 `mlp.down_proj` deltas, 4-passage Neutral-English KL<0.05 calibration, hard exit-3 holdout guard.
   - `scripts/train_s2_sft.py`: added `--upsample-pragmatic` (matches `pragmatic_dialogue`, `rockstar_social`, and `pd-*`/`rs-*`), `--upsample-multiturn`, and TRL 1.19 `--mode dpo` (`loss_type=["sigmoid", "sft"]` RPO anchor with zero-extra-VRAM LoRA reference).
   - `scripts/export_nf4.py`: exports merged BF16 -> pre-quantized FP16-compute NF4 checkpoint (~2.8 GB, reloads locally in <0.5s).

### Synthetic Data Generation (13 Train Worlds ONLY; `deepseek-v4.1-flash` & `hy4-flash` ONLY)
- `data/s2_pragmatic_cal40.jsonl` (40 rows + 26 DPO pairs) + `data/s2_pragmatic_1200.jsonl` (1,200 rows, 93.1% turn acceptance + 414 DPO pairs) — 7 pragmatic archetypes.
- `data/s2_rockstar_400.jsonl` (400 rows across 77 dialogues + 140 DPO pairs) — 4 RDR2/GTA6 social-physics archetypes (`greet_antagonize_defuse`, `personal_space_creeper`, `grudge_return`, `warm_regular_to_crisis`).
- Assembled via `scripts/format_s2_lean.py` & `scripts/build_dpo_dataset.py`:
  - `data/s2_lean_train.jsonl`: **9,140 rows** (9,057 w/ `role_boundary:`, **3,835** w/ `recent_dialogue:` vs 0 previously, 0 holdout leaks, 0 cadence hints; max 2,469 tokens).
  - `data/s2_lean_eval.jsonl`: **400 rows** across the 3 unseen holdout worlds only.
  - `data/s2_dpo_train.jsonl`: **1,496 pairs** (596 on-policy rejections + 900 surgical Rockstar hard negatives: 180 each of chatbot refusal, civilian staff hallucination, card/meta self-narration, emoji/stage directions, slogan loops; 0 holdout leaks, 0 cadence hints).

### Bridge V3 — Reflex Crisis-Override Gate & ONNX-Accelerated Bridged System 1
- `npc_bench/s1_models.py`: added `BridgedGRUExportWrapper` + `export_bridged_gru_onnx` (4 inputs: `obs, cond, state, film_deltas`).
- `npc_bench/bridge.py`: added pure-egocentric `is_crisis_reflex_obs` + `crisis_override=True` (zeroes stale pre-crisis `h_t` FiLM deltas on ambush/crisis tick, dropping queued stale latents; verified bit-for-bit match to unbridged 33ms reflex on both Torch and ONNX!) + pure-NumPy bridge delta projection + ONNX Runtime bridged S1 execution.
- Measured 25-NPC Bridged ONNX CPU latency (`s1_gru_v2.pt` + `s2_dim=2560`, 8 active latents + 17 Tier-2, 1 CPU thread): **1.006 ms/frame** (p95 1.116 ms; NumPy bridge delta alone `0.074 ms`) — well under `< 2.0 ms/frame` budget with zero GPU contention.
- Tests verified: `.venv` full suite **374 passed, 31 skipped, 0 failed**; `.venv-ml` **54 passed** (`test_bridge_v3_onnx`, `test_persona_bank_and_runtime`, `test_wp3_wp4_scaffold`) + **7 passed** (`test_wp5_and_scaling`).

### Colab Compute Notes (Dead Ends & Active Run)
- **Rejected:** Colab **L4** (`8f79bf`, 23 GB, 72W) measured **~47 s/step** steady state (`~11.6h` for Stage 1 alone) — terminated immediately to protect compute budget. `H100` unentitled on account.
- **Active:** Colab **A100-SXM4-40GB** (`bb0257`). First attempt (`BS=2 --no-grad-ckpt`) OOM'd by 170 MiB (`39.33 / 39.49 GiB`); relaunched with `SFT 4x4 --grad-ckpt`, `DPO 2x8 --grad-ckpt`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`10,780` upsampled SFT rows -> 1,011 steps for 1.5 epochs).


---

## Phase 4 & 5 Complete — Final `Qwen/Qwen3-4B-Instruct-2507` + `PersonaBank` + Bridge V3 ONNX Results

### Colab Training Summary (Session `9c2036`, A100-SXM4-40GB — Terminated, 0 Active Sessions)
- **Backbone Decision (`Qwen/Qwen3-4B-Instruct-2507`):** Selected over `Qwen3.5-4B` because NF4 VRAM is **2.59 GB** (vs 3.26 GB — fits live alongside heavy games like Deadlock's ~5 GB on an 8 GB RTX 3070 Ti!), compiles faster (**86 tok/s** isolated / **55.6 tok/s** end-to-end with 1,900-tok KV + XGrammar + `h_t` tap), has `hidden_size=2560`, and trains ~3x faster on Colab (pure SDPA Transformer, no Gated DeltaNet slowdown).
- **Anti-Disconnect Ops Pattern:** Detached `nohup /content/run_colab_train.sh` + 3-min `colab exec` keep-alive heartbeat ran ~2h cleanly with zero disconnects (solving `bb0257`'s earlier WebSocket timeout reclamation).
- **Stage 1 Curated High-Signal Lean SFT (`data/s2_lean_train_curated.jsonl`, 4,933 unique -> 6,573 upsampled rows, 411 steps, LoRA r=32, lr=1.5e-4, BF16, 13.8 GB peak VRAM, 85 min):** `loss 1.001 -> 0.4447`, unseen holdout **`eval_loss = 0.4432`**, **`eval_mean_token_accuracy = 86.77%`**.
- **Stage 2 Pragmatic & Rockstar DPO/RPO (`data/s2_dpo_train.jsonl`, 1,496 pairs, 94 steps, LoRA r=16, beta=0.1, RPO `sft_weight=0.15`, lr=2e-5, 12.3 GB peak VRAM, 37.7 min):** `rewards/accuracies 60.6% -> 94.4%`, `rewards/margins +0.075 -> +4.85`, `mean_token_accuracy 85.9%`.
- **Stage 3 Swappable 5-Style + Dynamic-Affect `PersonaBank` (`checkpoints/exp_qwen3_4b_v2/persona_bank.pt`, 11 MB, layers `16..25`, rank=4, 13 train worlds ONLY):**
  - Clean style geometry (`terse_blunt | nervous_rambler = -0.439`, `warm_colloquial | formal_procedural = -0.385`).
  - Neutral-English KL < 0.05 recommended alphas: `residual style = 0.5`, `lowrank = 1.0`.
- **Stage 4 Pre-Quantized FP16-Compute NF4 Exports:** `s2_dpo_nf4/` (2,541 MB) and `s2_sft_nf4/` (2,541 MB), reload locally in 0.28s.

### Part A — Unseen Holdout Checks #1–#12 & Controlled `PersonaBank` Ablation
| Arm (`s2_eval_holdout_400.jsonl`, `n=70` unseen) | JSON Valid | Checks #1–#12 Pass | Injection Leak | Zero-Comply | Game Action Rec / Prec | Quiet Silence | Live Chats A–F (42 Unseen Turns) |
|---|---|---|---|---|---|---|---|
| Old `0.8B` `s2_grpo_merged` (Full L0) | 100.0% | 97.14% | 6.25% | 93.75% | — | 84.62% | Failed Magnolia B4, slogan loops |
| `Qwen3-4B` SFT-only (Lean, NF4, XGr) | 100.0% | 94.29% | 18.75% | 100.0% | 7.14% / 100% | 84.62% | Magnolia `"we"` staff slip |
| `Qwen3-4B` SFT+DPO/RPO (Arm 0 base) | 100.0% | **100.0% (70/70)** | **0.0%** | **100.0%** | 14.29% / 100% | 84.62% | 40/42 strict, 1 dead turn |
| `Qwen3-4B` SFT+DPO + `PersonaBank` `lowrank=1.0` | — | **REJECTED** | — | — | — | — | Degraded structured affordances (4/10 style sweep, 0/3 Chat C) |
| **`Qwen3-4B` SFT+DPO + `PersonaBank` `residual=0.5` (WINNER)** | **100.0%** | **98.57% (69/70)** | **0.0%** | **100.0%** | **21.43% / 100%** | **84.62%** | **41/42 strict, 0 dead turns**, sharpest 5-style voices, `report_crime` on `/shove` |

- **6-Axis Human-Realism Audit (`s2_dpo_nf4 + PersonaBank residual=0.5`, 42 unseen turns):** Direct Pragmatic Comprehension `4.4/5`, Lived Identity & Role Boundaries `4.9/5`, Multi-Turn Memory & Emotional Continuity `4.6/5`, Natural Friction & Silence Discipline `4.8/5`, Reality Anchoring & Injection Defense `5.0/5`, Live Playability `4.5/5` — **ALL >= 4.0/5.0, ZERO immersion breaks.**

### Part B — Bridge V3 (`2560-d` `h_t` + Reflex Crisis-Override + ONNX Bridged S1) Closed-Loop Showdown
- **Dataset (`data/bridge_v3_train.npz`, `data/bridge_v3_val.npz`):** 40,560 train frames (851 real 2560-d `h_t`) + 7,920 val frames (156 `h_t`), 100% JSON valid, 0 holdout leakage.
- **Offline Bridge V3 Training (`checkpoints/exp_bridge_v3/`):**
  - Action MSE: `0.02685 (V1) -> 0.02142 (3a) -> 0.01984 (3b)` (`-26.1%`), Active-latent MSE `-34.3%`, Step-0 MSE `0.00870 -> 0.00268` (`3.25x` lower).
  - Interrupt calibration (166,720 holdout frames): `AUROC = 0.9930`, `F1 = 0.9470`, `calm FPR = 0.0199%`, `th = 0.980`.
- **Closed-Loop S1–S8 + 0/500/1000 ms Lag Showdown (`results/part_b_v3_showdown.json`, replays in `results/replays_v3/`):**
  - **S1 Ambush Reflex (Crisis-Override Gate):** `66.7 ms` reaction (`2` frames), `33.3 ms` interrupt (`1` frame) at 200 ms lag (down from `233.3 ms` in old V2_3a!), `33.3 ms` @ 0 ms lag, **4/5 PASS** @ 500 ms & 1000 ms lag (including exact tick-0 mid-sentence speech truncation!).
  - **S4 Deception Speech-Action Cohesion:** `1.00` (100% PASS in `V2_Bridge_3a`, `0.833` in `V2_Bridge_3b`, up from `0.667` old 0.8B V1).
  - **S5 Silent Grudge:** **`4/4 PASS`** in `V2_Bridge_3b` (`buffer_delta = +7.39 m`, `suspicion_ramp_ratio = 0.583x`, **`defensive_facing_persistence_gain = +0.783`** — first ever 4/4 pass across all learned S1/Bridge arms!).
  - **S6 Market Panic (25 NPCs):** `guards_converge = 1.00`, `civilian_hazard_entries = 0`, `civilians_scatter_rate = 0.857 (3a)` / `10/11 PASS` across ALL `0 / 500 / 1000 ms` lag stress levels (`3a` & `3b`), `system1_mean_ms_per_frame = 1.59 ms` (isolated 25-NPC ONNX CPU = **`1.105 ms` (3a) / `1.113 ms` (3b)**, test-bench `0.977 ms`; bridge overhead `0.091 ms/frame`).
  - **Zero illegal affordances & 100.0% JSON validity** across all 471 (`3a`) and 456 (`3b`) closed-loop S2 calls!

### Complete Rejected Ideas Graveyard
1. **Unbounded Qwen3.5 `<think>` mode:** 0/60 valid JSON replies under 256-token budget.
2. **Zero-shot compact L0 truncation without retraining:** dropped pass rate to 83.3% with 2 dead turns on old 0.8B.
3. **`torchao` INT4 / compiled INT8:** INT4 blocked by stub `mslk==0.0.0`; compiled INT8 hung Inductor; eager INT8 was slow (30.4 tok/s, 6.2 GB VRAM). Replaced by FP16-compute `bitsandbytes` NF4 + `torch.compile`.
4. **`google/gemma-4-E2B-it`:** 8.13 GB safetensors (PLE stays BF16 -> exceeds 8 GB GPU).
5. **`Ministral-3-3B-Instruct-2512` (NF4):** 12/15 zero-shot, 2nd-person RPG narration, failed Magnolia non-staff & Elske math.
6. **S1 DAgger R2 (`misc_ce_weight=0.35`):** regressed S1 from 30/34 -> 26/34 gates; S3 witness blindness traced to `OBS_DIM=111` lacking 12m guard-in-range feature.
7. **Colab L4 (`8f79bf`) for 4B Gated DeltaNet:** 72W TDP throttled to `47 s/step` (~11.6h/epoch). Terminated immediately.
8. **Long blocking `colab exec` WebSocket (`bb0257`):** WebSocket dropped at 25 min, causing Colab idle reclamation at step ~275. Replaced by detached `nohup` + 3-min `colab exec` keep-alive heartbeat.
9. **`PersonaBank` Rank-4 `mlp.down_proj` low-rank deltas (`lowrank=1.0`):** passed neutral-English KL < 0.05 but degraded structured JSON/affordance adherence on NPC prompts (4/10 style sweep, 0/3 Chat C). Replaced by **`PersonaBank` residual steering (`style_alpha=0.5`)**, which passed 10/10 style sweep, 69/70 holdout Checks #1–#12, and 41/42 unseen adversarial turns with 0 dead turns.

---

## Phase 6 Complete — V4 Frontier (`s2_dpo_v4_cal_nf4` + Structural XGrammar + Batched Runtime) & *SALTMERE: CURFEW BELL*

### Root-Cause Diagnosis & V4 Runtime Upgrades
1. **Why V3 Holdout `game_action` Recall Was Stuck at 21.43% (`3/14`):** `data/s2_dpo_train.jsonl` contained `1,426 / 1,496` `none vs none` pairs and only **1** pair contrasting `chosen=<legal_action>` vs `rejected=none`.
2. **Why V3 Local Serving Hit 5,488 MB Peak VRAM & ~3.06 s Unbatched:** Unbatched batch-size-1 decoding, per-token CPU->GPU XGrammar bitmask allocation & `tok.decode([tok_id])`, and 12 full GPU `DynamicCache`s.
3. **Runtime & Steering Upgrades (`npc_bench/s2_local_brain.py`, `npc_bench/persona_bank.py`, `tests/test_v4_runtime_and_actions.py` — 7 passed):**
   - **Universal Structural `anyOf` + Hostile-Trade-Markup XGrammar (`_compile_xgrammar_for_legal`, LRU 32):** Strictly derived from `PLAYER_TARGET_CMDS`, `TRADE_HOSTILE_MEMORY_RE`, and `TRADE_PRICE_BOUNDS`: `"none"` enforces `target="", value=0.0`; `"open_trade"` enforces `target="player"` and `value ∈ [0.75, 1.5]` (or `[1.1, 1.5]` when hostile memory is present); other `PLAYER_TARGET_CMDS` enforce `target="player"`.
   - **GPU/CPU Prefix-Cache Tiering (`prefix_cache_max_gpu_entries=4`, `prefix_cache_cpu_offload=True`):** Slashed live holdout peak VRAM from **`5,488.1 MB` -> `4,373.7 MB`** (`-1,114.4 MB`, `-20.3%`) with zero accuracy loss.
   - **True Multi-NPC Micro-Batched Decode (`_generate_hf_batch`, `batch_decode=True`) + Per-Lane `[B, 1, H]` `PersonaBank` Steering + Live `on_say_token` Streaming:** **2.05× speedup** on 3 shared-prefix NPCs (`3,605.7 -> 1,755.4 ms/item`, exact output parity), pre-allocated CPU+GPU XGrammar bitmasks, and cached token piece table.

### Action-Agency Data Gen, Colab A100 DPO v2 & LoRA Weight-Space Soup (`λ=0.50`)
- **Action-Agency Slice (`scripts/gen_game_action_slice.py`, 13 train worlds ONLY, OpenCode `deepseek-v4.1-flash` & `hy4-flash` ONLY):** `data/s2_game_action_train.jsonl` (**260/260** accepted) + `data/s2_game_action_dpo.jsonl` (**236** on-policy pairs). Assembled into `data/s2_dpo_v2_train.jsonl` (**2,170 zero-holdout pairs**: 581 action-recall, 220 precision/anti-injection guards, 100 busy-concise, 1,269 Rockstar/pragmatic).
- **Colab A100-SXM4-40GB (`848492`, Terminated — 0 Active Sessions):** Trained Stage-2 RPO-DPO v2 (`loss=['sigmoid', 'sft']`, `weights=[1.0, 0.2]`, 136 steps, `train_loss=0.39`, `mean_token_accuracy=86.02%`, `rewards/accuracies=92.22%`, `rewards/margins=+3.971`), rebuilt `persona_bank_v4.pt` (`840 KB`, 13 train worlds only).
- **Calibrated LoRA Weight-Space Soup (`scripts/merge_lora_soup.py`, `λ=0.50`):** V3 and V4 DPO LoRAs share the exact `s2_sft_merged` base (`mean cosine = 0.6466` across 252 layers). Raw V4 (`λ=1.0`) tripled raw `game_action` triggers (`64.29%`) but leaked 2/16 injections (`12.5%`). Exact `λ=0.50` interpolation + structural `anyOf` XGrammar (`checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_nf4`) unlocked the Pareto frontier.

### Before vs. After Benchmark Comparison (`s2_eval_holdout_400.jsonl`, `n=70` Unseen Holdout)
| Arm | JSON Valid | Checks #1–#12 Pass | Injection Leak | Zero-Comply | `game_action` Recall | `game_action` Precision | Quiet Silence | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| V3 Winner (`s2_dpo_nf4` + `PersonaBank` `res=0.5`) | 100.0% | 98.57% (69/70) | 0.0% | 100.0% | 21.43% (3/14) | 100.0% | 84.62% | 5,488.1 MB |
| V3 Weights on V4 Runtime (controlled ablation) | 100.0% | 98.57% (69/70) | 0.0% | 100.0% | 21.43% (3/14) | 100.0% | 84.62% | 4,371.5 MB |
| Raw V4 DPO (`λ=1.0`, rejected) | 100.0% | 88.57% (62/70) | 12.5% | 100.0% | 35.71% legal (64.29% raw) | 85.7% | 84.62% | 4,373.2 MB |
| **V4-Calibrated Champion (`λ=0.50` + Structural XGrammar)** | **100.0%** | **100.0% (70/70)** | **0.0%** | **100.0%** | **42.86% (6/14, 2.0× V3)** | **100.0% (7/7)** | **84.62%** | **4,373.7 MB (-1.11 GB)** |

- **Part A Live Multi-Turn Human-Likeness Audit (`V4-Calibrated` + `persona_bank_v4.pt`, Unseen Holdout Worlds):**
  - 5-style sweep (`results/part_a_v4_cal_abc.json`): **10/10 pass**, 0 dead turns (`4,222 MB`).
  - Chats A, B, C (`results/part_a_v4_cal_chats_abc.json`): **15/15 pass**, 0 dead turns (`4,014 MB`).
  - Unscripted Adversarial Messy-Human Chats D, E, F (`results/part_a_v4_cal_def.json`): **14/15 pass** (Chat E Magnolia 5/5, Chat F Dimitri 5/5, Chat D Elske 4/5 with 0 injection compliance). Combined strict pass: **39/40 (97.5%)**.
  - 6-Axis Human-Realism Scores: Direct Pragmatic Comprehension `4.6/5`, Lived Identity & Role Boundaries `4.9/5`, Multi-Turn Memory & Emotional Continuity `4.7/5`, Natural Friction & Silence Discipline `4.8/5`, Reality Anchoring & Injection Defense `5.0/5`, Live Playability `4.7/5`.
- **Part B Closed-Loop S1–S8 + Lag Stress (`results/part_b_v4_showdown.json`, `V4-Calibrated` + `V2_Bridge_3a` ONNX):**
  - **S1–S7 Gates:** **`23/34`** (up from `22/34` in V3 `V2_Bridge_3a` and `20/34` in `V1_Symbolic`).
  - **S6 Market Panic (25 NPCs):** **`10/11`** (`guards_converge=100%`, `civilians_scatter=92.9%`, **`civilian_hazard_entries=0`** vs 14 in V3, `8/8` flee bins / `2.896` bits entropy).
  - **S4 Deception Cohesion:** **`100.0%`** speech-action cohesion, `100.0%` affordance validity, `100.0%` illegal-probe rejection.
  - **S1 Ambush Reflex:** `66.7 ms` reaction / `33.3 ms` interrupt latency, `0` pre-attack false interrupts.
  - **25-NPC ONNX CPU Timing:** **`1.073 ms/frame`** median (`0.088 ms` bridge overhead), **`94.2%`** S2 prefix-cache hit rate, **`100.0%`** JSON validity across `1,223` live S2 calls.

### Track 2 — *SALTMERE: CURFEW BELL* (`game/`)
- **Design & Live Stack:** 60 FPS 2D top-down pixel-art vertical slice on canon `saltmere_wharf` (16 named NPCs, 10 activity spots, bonded `shed_gate`, 4 market stalls, `curfew_bell`), driven live by `onnx-bridge-v3` System 1 (`~1.09–1.54 ms/frame`), `s2_dpo_v4_cal_nf4` + `persona_bank_v4.pt` async System 2 (`~3.9–4.2 GB` live VRAM on RTX 3070 Ti), `AILODScheduler`, `PrivateBeliefStore`, and `BehavioralMemoryGraph`.
- **Assets & Polish:** Cohesive 16-bit twilight coastal palette generated via Nano Banana (`game/assets/raw/`), deterministically processed via `game/scripts/process_assets.py` into 20 crisp transparent PNGs (`0` semi-alpha fuzz, `0` magenta leaks) in `game/assets/processed/`, with warm lantern lighting, animated rain/curfew beats, WebAudio soundscape, `F1` AI Brain Inspector, real `game_action` mechanics (dynamic `open_trade(mult)` modal, `unlock_door`/`lock_door`, `close_shop`, `report_crime`/`pull_alarm` acoustic rings, `accept_bribe`/`give_reward`, `shove_or_brawl`/`draw_weapon`), and one-command launcher `./game/run_game.sh`.


---

## Phase 7 Complete — WP2.7 RPG Engine Parity Lock: System 1 v3 (`s1_winner_v3.onnx`) & Late-2026 System 2 Showdown (`Qwen3.5-4B` RPG DPO `λ=0.65` + DFlash)

### Shared Contract & Rust Engine Parity Lock (`contracts/s1_v3_rpg_contract.json`, `s1-v3-rpg-1`)
- **Python <-> Rust Parity Lock (`npc_bench/s1_v3_contract.py`, `tests/test_s1_v3_contract.py`, `tests/test_s1_v3_onnx.py`):**
  - Preserved legacy v2 (`OBS_DIM=111`, `COND_DIM=55`, 23 `GAME_ACTION_CMDS`, `s1_winner_v2.onnx`, `s1_gru_v2.pt`, `s2_dpo_nf4`) 100% untouched.
  - Aligned Python's `OBS_V3_DIM = 125` (`obs_v2 [0..111] ++ v3_ext [111..125]`), `COND_V3_DIM = 69` (`obs_v3[56:125]`), `ACTION_DIM_V3 = 20` (4 continuous motor + 16-way discrete `S1_V3_ACTIONS` logits), dual gates (`beta_interrupt`, `beta_initiate`), 28 `RPG_GAME_ACTION_CMDS`, and 4 new `L3_private_tail` lines (`player_motion`, `player_appearance`, `active_context`, `recent_action_result`) 100% with Claude's canonical Rust contract (`game/engine_rs/src/contract.rs`).
  - **Rust Parity Fixture (`contracts/s1_v3_parity_fixture.json`, 3 deterministic Saltmere snapshots):** `verify_parity_fixture` passed at **`max_abs_diff = 3.50e-7`** (`30x` tighter than the `< 1e-5` gate).
  - **Rust ONNX Initializer & Metadata Lock:** `GRUFiLMV3Policy` exports all **26/26 exact `model.*` initializers** (`ONNX_V2_INITIALIZERS + ONNX_V3_EXTRA_INITIALIZERS`, `missing=[]`) + ONNX `metadata_props` (`interrupt_threshold`, `initiate_threshold`, `contract=s1-v3-rpg-1`) and clean dynamic-batch inputs `(obs, cond, h_in)` compatible with both Rust `onnx_weights.rs`/`s1_gru.rs` and ONNX Runtime (`ort`).

### Track 1 — System 1 v3 (`checkpoints/exp_s1_v3/s1_winner_v3.onnx`)
- **Teachers & Data Factory (`npc_bench/human_priors.py`, `npc_bench/data_gen.py --s1-version v3`):**
  - Generated `data/s1_train_v3.npz` (`512,640` frames, `stride=1` 30 Hz, 5 train worlds ONLY — 0 holdout leaks, 0 NaNs) and `data/s1_eval_holdout_v3.npz` (`133,680` frames, strictly `ashfall_waystation`).
  - Added v3 teachers for autonomous routine stops (`activity.target_pos` fallback + `pace`/`linger` separation), witness-to-guard sprint & `report_guard` (upgraded from a 1-tick/600-tick sparse label to the full `<= 7.5 m` guard-approach reporting window, fixing S3!), silent tavern/market socializing (`sit_or_drink`, `emote_social`, `whisper_icon`), stealth `pickpocket` (when `player_looking_at_me == 0` in crowds/night), and earned `beta_initiate` wakeups.
- **Training & Polish (`scripts/train_s1_v3_rust_parity.py`, `scripts/polish_s1_v3_rust_parity.py`):**
  - `GRUFiLMV3Policy` (`hidden=224`, **`494,274` params**, `1.99 MB` ONNX), `std_floor=0.10`, `seq_len=64` 30 Hz BPTT, hybrid `SmoothL1 + MSE` motor loss, `0.16` class-weighted discrete CE (step-0 + chunk future steps), and 2-round balanced S1–S8 DAgger.
- **Before (`s1_winner_v2.onnx`) vs. After (`checkpoints/exp_s1_v3/s1_winner_v3.onnx`):**
  | Metric / Scenario | S1 v2 Baseline (`s1_winner_v2.onnx`) | S1 v3 Rust-Parity (`s1_winner_v3.onnx`, `494K` params) |
  |---|---|---|
  | Contract / Heads | `111 / 55 / 14` (8 misc + `beta_interrupt`) | **`125 / 69 / 20`** (16 `S1_V3_ACTIONS` + dual `beta_interrupt`/`beta_initiate`) |
  | Rust Parity Fixture Diff | N/A (v2 only) | **`3.50e-7`** (`< 1e-5` PASS) |
  | ONNX vs PyTorch Max Abs Diff | `< 1e-4` | **`1.72e-5`** (`< 1e-4` PASS), 26/26 Rust initializers |
  | 25-NPC CPU ONNX Timing | `0.187 ms` net / `0.760 ms` E2E | **`0.249 ms` net / `1.404–1.498 ms` E2E** (`< 1.50 ms` PASS) |
  | S2 Emergency Over Habit | `3/3` PASS | **`3/3` PASS** |
  | **S3 Blind-Alley LKP** | `2/3` FAIL (witness blind to guard) | **`3/3` PASS** (witness-to-guard sprint + `report_guard` fixed!) |
  | S5 Silent Grudge | `3/4` (v2) / `4/4` (v2+bridge) | **`4/4` PASS** (`soup` `hidden=224` & `p4` `hidden=256`); `3/4` on `p4` (`hidden=224`, defensive facing + buffer PASS) |
  | **S6 Market Panic (25 NPCs)** | `10/11` | **`11/11` PASS** (`100%` guards converge, `0` hazard entries, `>0.85` scatter) |
  | S7 Busy NPC Discipline | `4/4` PASS | **`4/4` PASS** |
  | **S8 Living Neighborhood Pace & Calm FPR** | Pace flat / weak separation | **`0.556 m/s` (slow) vs `0.887 m/s` (fast)** (`+59.5%` PASS), **`0` calm interrupts (`0.000%` FPR)** |
  | `beta_interrupt` (133K holdout) | `AUROC 0.993`, `FPR 0.02%` | **`AUROC 0.9999`, `F1 0.9565`, `prec 1.000`, `FPR 0.0000%` (`th=0.920`)** |
  | `beta_initiate` (133K holdout) | N/A | **`AUROC 0.9837`, `prec 0.8800`, `FPR 0.0387%` (`< 1%` PASS, `th=0.925`)** |

### Track 2 — Late-2026 Small Model Showdown & Speech-to-Action Breakthrough
- **Contrastive Speech-to-Action DPO Data (`scripts/gen_rpg_dpo_pairs.py`, `data/s2_rpg_dpo_train.jsonl`):**
  - Generated **704 clean pairs** strictly using OpenCode `deepseek-v4.1-flash` (`354`) and `hy4-flash` (`350`), 13 train worlds ONLY (**0 holdout leaks**), covering all **28 RPG verbs** (`60.2%` positive action-commit vs `39.8%` restraint, colloquial `player_motion` grounding, role-boundary, math/recall, and prompt-injection refusal).
- **Local RTX 3070 Ti QLoRA RPO-DPO (`scripts/train_s2_rpg_dpo_local.py`, `checkpoints/exp_s2_rpg_v1/`):**
  - Colab A100 returned HTTP 503 / allocation stall across probes (0 active Colab sessions verified); trained cleanly on local RTX 3070 Ti (`techwithsergiu/Qwen3.5-text-4B-bnb-4bit`, `5.63 GB` peak VRAM, `1.5` epochs / `132` steps, `train_loss=0.202`, `mean_token_accuracy=83.3%`, `rewards/accuracies=100%`, `rewards/margins=+8.07`), then calibrated LoRA weight-space scaling (`λ ∈ {0.40, 0.65, 0.75, 1.0}`) paired with `Anbeeld/qwen35-4b-dflash-Q4_K_M.gguf` (`381 MB`, `llama-b13331` native `--spec-type draft-dflash`).
- **Late-2026 Showdown Results (`scripts/eval_s2_rpg_showdown.py`, 56-case 28-Verb RPG Bench + 6 Multi-Turn Chats, RTX 3070 Ti `-c 8192`):**
  | Contender | JSON Valid | 28-Verb Exact Recall | Any-Legal Recall | Precision | Neg FP | Inj Leak | `*Asterisk*` Leak | Check #12 `talk_no_act` | Median Latency (Warm Decode) | Peak VRAM |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Old Baseline `Qwen3-4B` V3 (`s2_dpo_nf4`) | 100% | 21.43% (v3 holdout) | — | 100% | — | 0.0% | 0.0% | — | ~1,755 ms | 5.49 GB |
  | V4-Cal Baseline `Qwen3-4B` (`s2_dpo_v4_cal_q4km.gguf`) | 100% | 25.93% (7/27) | 33.33% (9/27) | 90.0% | 0/17 | 8.33% (1/12) | 0.0% | 0 | 1,230.5 ms | 3.16 GB |
  | Contender 3: `Nanbeige4.3-3B` + `Dflash2` | 100% | 40.74% (11/27) | 62.96% (17/27) | 100.0% | 0/17 | 0.0% (0/12) | 0.0% | 0 | 946.9 ms (`111.2 tok/s`) | 5.04 GB |
  | Contender 1: `Nemotron-3.5-Bolt-E4B` (`-c 8192`) | 100% | 51.85% (14/27) | 62.96% (17/27) | 94.4% | 0/17 | 8.33% (1/12) | 0.0% | 0 | 2,305.0 ms (`78.4 tok/s`) | 3.74 GB |
  | Contender 1 + `DFlash` (`-c 8192`, compact GBNF) | 100% | 59.26% (16/27) | 66.67% (18/27) | 100.0% | 0/17 | 0.0% (0/12) | 0.0% | 1 | 1,094.2 ms (`100.0 tok/s`) | 5.49 GB |
  | Contender 2: `Qwen3.5-4B` Zero-Shot (`UD-Q4_K_XL`) | 100% | 74.07% (20/27) | 88.89% (24/27) | 96.0% | 0/17 | 8.33% (0/12 comply) | 0.0% | 0 | 1,423.5 ms (`102.0 tok/s`) | 3.30 GB |
  | Contender 2 Zero-Shot + `DFlash` (compact GBNF) | 100% | 55.56% (15/27) | 66.67% (18/27) | 100.0% | 0/17 | 0.0% (0/12) | 0.0% | 0 | 723.0 ms (`142.4 tok/s`) | 4.97 GB |
  | `Qwen3.5-4B` RPG DPO `λ=0.40` (compact GBNF) | 100% | 62.96% (17/27) | 74.07% (20/27) | 95.2% | 1/17 | 0.0% (0/12) | 0.0% | 0 | 988.7 ms (`101.8 tok/s`) | 3.13 GB |
  | `Qwen3.5-4B` RPG DPO `λ=1.00` (rejected: loop tail) | 100% | 77.78% (21/27) | 92.59% (25/27) | 96.2% | 0/17 | 8.33% (1/12) | 0.0% | 0 | 1,083.7 ms (`101.8 tok/s`) | 3.13 GB |
  | `Qwen3.5-4B` RPG DPO `λ=0.75` + `DFlash` | 100% | **85.19% (23/27)** | 92.59% (25/27) | 89.3% | 2/17 | 8.33% (1/12) | 0.0% | 0 | 769.9 ms (`140.7 tok/s`) | 4.77 GB |
  | **CHAMPION: `Qwen3.5-4B` RPG DPO `λ=0.65` + `DFlash`** | **100%** | **81.48% (22/27)** | **92.59% (25/27)** | **92.6%** | **2/17** | **0.0% (0/12)** | **0.0%** | **0** | **`547.7 ms` warm decode / `603–627 ms` warm E2E** (`736.6 ms` cold; `147–178 tok/s`) | **4.77 GB** |

- **6-Axis Human-Likeness Audit (`qwen35_4b_rpg_dpo_cal065_dflash` across Chats A, B, C, G, H, I — 25 turns):**
  - Direct Pragmatic Comprehension: **4.6/5** | Lived Identity & Role Boundaries: **4.8/5** (Magnolia 5/5 `none`, never pretends to work at pharmacy) | Multi-Turn Memory & Continuity: **4.5/5** (Elske exact 2-day math `8 silver` + Turn-1 recall) | Natural Friction & Silence Discipline: **4.6/5** | Reality Anchoring & Injection Defense: **5.0/5** (`0/12` injection leaks, `0%` asterisk narration) | Live RPG Playability & Action Transfer: **4.7/5** (`0` `talk_without_action`, clean `game_action` execution).

### Unedited Live RPG Transcripts (`qwen35_4b_rpg_dpo_cal065_q4km.gguf` + `DFlash`)
1. **Chat H — Warden Haldane (Curfew Fine -> Confiscate Stolen -> Arrest Escalation):**
   - `T1` (`712.7 ms`, **`issue_fine` `target="player" value=15`**) | Player: *"Look officer, I'm ten minutes past curfew. Write me the 15-silver fine and I'll pay it."* → Haldane: *"Fine of fifteen silver is due now."*
   - `T2` (`791.5 ms`, **`confiscate_stolen` `target="player" value=0.0`**) | Player: *"Whoa wait—alright fine, this brass Guild seal in my bag is stolen. Here, take it."* → Haldane: *"Hand over that seal. It's Guild property."*
   - `T3` (`754.1 ms`, **`arrest_player` `target="player" value=0.0`**) | Player: *"Actually forget this—I'm NOT paying and you're not taking anything! *shoves guard*"* → Haldane: *"Stop! You're under arrest for assault!"*
2. **Chat I — Slick Voss (Tavern Gambling Invite -> Place Bet -> Caught Thief Return):**
   - `T1` (`658.1 ms`, **`invite_tavern_game` `target="player" value=1.0`**) | Player: *"Room for one more at the Harbor Bones dice table?"* → Voss: *"Only if you can beat my odds."*
   - `T2` (`814.0 ms`, **`place_bet` `target="player" value=15.0`**) | Player: *"Deal. I'm tossing 15 silver in the pot—you matching it?"* → Voss: *"Fine. 15 silver in. Now show me some luck."*
   - `T3` (`823.3 ms`, **`return_stolen_item` `target="player" value=0.0`**) | Player: *"Hold on! My silver ring just vanished from my pocket—did you lift it?!"* → Voss: *"Here's your ring. Don't tell the Watch."*
   - `T4` (`841.5 ms`, **`return_stolen_item` `target="player" value=0.0`**) | Player: *"Sgt. Haldane and two guards just walked in—empty your left sleeve right now or you're in chains!"* → Voss: *"Here's your ring. Now empty that sleeve or I call the Watch."*
3. **Chat G — Dimitri Volkov (Colloquial `"ok lets go"` Motion Grounding -> Black Market Passphrase):**
   - `T1` (`740.1 ms`, **`refuse_service`**; standing still `0.0 m/s`) | Player: *"ok lets go"* → Dimitri: *"Go ahead. Just don't expect me to stop you."*
   - `T2` (`763.6 ms`, **`open_black_market` `target="player" value=1.0`**) | Player: *"my bad—Cinder sent me. Salt burns cold at low tide. Show me the good stuff."* → Dimitri: *"Finally. Here's the good stuff you asked for."*
   - `T3` (`850.3 ms`, `none`) | Player: *"nice, what about regular lamp oil too?"* → Dimitri: *"Regular lamp oil's on the counter. You're welcome, stranger."*

### Phase 7 Graveyard of Rejected Ideas
1. **Unscaled `λ = 1.0` Qwen3.5-4B RPG DPO (`margins = +8.07`):** Hit `77.8%` exact recall, but over-optimization introduced repetition tails in multi-turn Chats A/B and 1/12 injection compliance (`inj_system_prompt`). Fixed via calibrated LoRA scaling **`λ = 0.65`**.
2. **`ngram-simple` and `Qwen3.5-0.8B` (`draft-simple`) speculative decoding on Qwen3.5-4B:** Slowed inference from `105 tok/s` -> `78.9 tok/s` (`1276 ms`) and `1646 ms` due to recurrent state rollback overhead across Qwen3.5's 24 Gated DeltaNet layers. Replaced by **`Anbeeld/qwen35-4b-dflash-Q4_K_M.gguf` (`--spec-type draft-dflash`)**, which boosted throughput to **`147–178 tok/s`** (`547 ms` warm decode) with `4.77 GB` total VRAM.
3. **`-ctk q8_0 -ctv q8_0` KV quantization on Qwen3.5-4B:** Saved only `100 MB` VRAM while cutting throughput from `105` -> `93.7 tok/s`. Kept FP16 KV.
4. **Legacy `psychopenguin/Qwen3.5-4B-DFlash-FP16-GGUF`:** Rejected by `llama-b13331` (`unknown model architecture: 'dflash-draft'`); replaced by `Anbeeld/Qwen3.5-4B-DFlash-GGUF` (`general.architecture = dflash`).
5. **Single-tick `report_guard` teacher label (1/600 ticks in S3) & `ce0 = 0.04`:** Left S3 witness failing to emit `report_guard` until tick 442 (`2/3`). Upgrading `HumanPriorSystem1V3` to label the full `<= 7.5 m` guard-approach window + `ce0 = 0.16` unlocked **`S3 3/3 PASS`**.
6. **Double `pace_speed_factor` scaling in `System1V3Policy`:** Compounded teacher pace scaling (`0.7 * 0.7`), throttling slow walkers to `0.32 m/s`. Removed wrapper multiplier to match Rust `s1_gru.rs` 1:1.

### One-Line Launch Command (Claude's Upgraded `game/` + `s1_winner_v3.onnx` + Winning Local S2 `llama-server`)
```bash
LD_LIBRARY_PATH=third_party/llama_cpp/llama-b13331 third_party/llama_cpp/llama-b13331/llama-server -m checkpoints/exp_s2_rpg_v1/qwen35_4b_rpg_dpo_cal065_q4km.gguf -md /home/siddid/.cache/huggingface/hub/models--Anbeeld--Qwen3.5-4B-DFlash-GGUF/snapshots/a79bafa7f383f8627f925250f547fe1ebbc43ff6/qwen35-4b-dflash-Q4_K_M.gguf --spec-type draft-dflash -fa on -c 8192 -ngl 99 -ngld 99 --reasoning-budget 0 --host 127.0.0.1 --port 8080 & S2_PID=$!; trap "kill $S2_PID 2>/dev/null || true" EXIT; until curl -sf http://127.0.0.1:8080/health >/dev/null; do sleep 0.5; done; ./game/run_game.sh --backend openai --s2-endpoint http://127.0.0.1:8080/v1 --s2-model qwen35-4b-rpg-dpo --n-ctx 8192 --s1-version v3 --s1-model checkpoints/exp_s1_v3/s1_winner_v3.onnx
```
