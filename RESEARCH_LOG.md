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
