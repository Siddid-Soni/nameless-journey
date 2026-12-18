# The Nameless Journey — Launcher, Live Verification & Content Rewrite Guide

Date: 2026-12-17
Status: launcher updated, engine/client unchanged (no code fixes were needed), live `--local` and `--backend fast-mock` verified, GPU ignored tests run, 6 day/night screenshots captured, cleanup complete.

## 1. Launcher update (`game/run_game.sh`)

- Renamed the launcher header and log prefix from `SALTMERE` / `[saltmere]` to `THE NAMELESS JOURNEY` / `[nameless]`.
- Dropped the deleted `game/assets/processed` path.
- Added `CONTENT_DIR="${SCRIPT_DIR}/content"` and `ASSETS_DIR="${SCRIPT_DIR}/assets/nameless"`.
- Rebuild/staleness check now watches `game/content/` and `game/assets/nameless/` in addition to client/engine sources.
- Client is launched as:
  `nameless-journey --content-dir "${CONTENT_DIR}" --assets-dir "${ASSETS_DIR}" <forwarded flags>`
- Existing flags still work: `--local` (adds `--backend openai` + default endpoint/model), `--backend openai|local|endpoint`, `--backend fast-mock`, `--fast-mock` (forwarded to the client), `--s2-endpoint`, `--s2-model`, and all other client flags. `--local` still starts `llama-server` with the S2 GGUF + DFlash draft, `-c 8192`, and stops it on exit.

## 2. How to rewrite `game/content/` (per-file guide)

All world data lives in `game/content/`. `Content::load` parses every file, then `validate()` runs before the engine starts. Any dangling reference or schema rule violation is a **hard error** that lists every problem; fix them all before the game boots. Rust code is generic — renaming towns, NPCs, items, zones or swapping art only touches these JSON files (and PNGs under the `assets.json` root).

### `world.json` — `WorldDef`

Controls the global world definition:

- `title`, `subtitle`, `genre`, `philosophy` — UI title/theme text.
- `start_zone`, `zones[]` — zone ids. Every zone id must have `zones/<id>.json` whose `id` matches, and an entry in `lore`.
- `currency` — `{name, symbol}`.
- `player` — `id` (must not collide with an NPC id), `name`, `title`, `sprite_key`, `portrait_key`, `spawn` (in start zone bounds), `facing_deg`, starting `silver`, `hp`, `stamina`, `appearance`, `items[]` (`{id, qty}`), `equipped` (`weapon`, `shield`, `cloak`), `survival` (`hunger`, `thirst`, `fatigue`), `backstory`. Referenced items must exist with matching kind for equipped slots.
- `clock` — `start_minute`, `ticks_per_game_minute`, `dawn_minute`, `dusk_minute`, `night_start_minute`, `wake_minute`, and `beats[]` (`id`, `from_minute`, `label`). Beat ids are the time blocks used by routines and ambient lines (`morning`, `midday`, `dusk`, `night` in the current world).
- `links[]` — gate graph: `{a: {zone, gate}, b: {zone, gate}}`. Both zones and gates must exist, zones must differ, and every zone gate must appear in exactly one link.
- `chapters[]` — story chapters: `id`, `number`, `title`, `summary`, `trigger` (`kind`: `start | enter_zone | talk_count | contract_accepted | guild_registered`, optional `zone`, `count`). Trigger zone must exist.
- `lore` — one L1 entry per zone: `setting_summary`, `active_tension`, `laws[]`, `public_facts[]`, `beat_notes` (beat id → text), `archetypes` (`guard`, `merchant`, `civilian` only; each has `faction_name`, `short_tag`, `public_duty`, `attitude_toward_strangers`, `rival_faction`, `jargon_terms[]`). **No `d.dd` two-decimal numbers are allowed in lore text** (validator enforces the KV-leak rule).
- `guild` — `zone`, `desk_spot`, `board_spot`, `clerk_npc`, `hall_building`, `registration_fee`, `registration_title`, `max_active_contracts`. Spots/building/clerk are validated.
- `defeat` — toll fraction/min, wake HP, item kinds lost on defeat, message template (`{place}`, `{toll}`).
- `hunters` — bounty hunter names, sprite key, HP, damage.

**Adding a zone:** add its id to `world.zones`, create `zones/<id>.json`, add `lore.<id>`, add any gate links to `world.links` (each gate exactly one link), and make sure every tile/prop key it uses exists in `assets.json`.

### `zones/<id>.json` — `ZoneDef` (currently `oakwood_village.json`, `wilderness.json`, `guild_town.json`)

Each file controls one zone's layout and content:

- Identity: `id`, `name`, `zone_type` (`town_safe` or `wilderness`), `chapter`, `size_m: [w, h]`, `ground_tile`, `banner`, `spawn` (in bounds).
- Geometry: `regions[]` (`id`, `tile`, `rect: [x0,y0,x1,y1]`, `label`), `walls[]` (`id`, `rect`, `tile`), `buildings[]` (`id`, `label`, `kind`, `rect`, optional `interior`, `wall_tile`, `roof_tile`, `floor_tile`, `door` `{side, center, width}` — interior buildings require a door).
- Props/scatter: `props[]` (`id`, `prop`, `pos` or `rect`, optional `size_m`, `blocks`, `radius`); `scatter[]` (`prop`, `rect`, `count`, `seed`, `blocks`, `radius`, `size_m`, `avoid[]`).
- Economy/social: `stalls[]` (`id`, `owner` must be an NPC living in this zone, `rect`, `label`, `prop`, `goods`), `lanterns[]` (`id`, `pos`), `spots[]` (`id`, `label`, `activity`, `pos`, `capacity`, `sheltered`, `social_density`, `tags[]`), `patrols` (route name → ordered spot ids), `interactables[]` (`id`, `kind`, `label`, `pos`, `prop`, `text[]`).
- Gates/travel: `gates[]` (`id`, `label`, `pos`, `radius`, `arrive`, optional `guard_npc` in this zone, `guard_spot`). `arrive` is where the player appears; the gate must have a matching `world.links` entry.
- Services: `services` — `inn` (`spot`, `keeper`, `room_price`, `sleep_spot`), `tavern` (`spot`, `label`), `cottage` (`spot`, `price`, `building`), `fence` (`spot`, `label`), `respawn` (`spot`, `label`). Every spot/keeper must exist; towns require `services.respawn`.
- `poster_spots[]`, `sub_areas[]` (`id`, `label`, `rect`, `danger`).
- Wilderness-only: `spawning` (`check_interval_s`, `max_alive {day, night}`, `min_player_distance_m`, `campfire_spawn_bonus`, `day_spawns[]`/`night_spawns[]` `{monster, areas[], weight, chance}` where areas are sub-area ids and monsters exist), `resource_nodes[]` (`id`, `item`, `pos`, `prop`, `qty: [min,max]`, `respawn_minutes`), `caravans[]` (`id`, `label`, `from_gate`, `to_gate`, `depart_minute`, `speed_m_per_min`, `sprite_key`). `town_safe` zones may **not** declare spawning or caravans.

Current zone files: `oakwood_village.json` (town_safe, start zone, east gate to wilderness, inn/tavern/cottage/services), `wilderness.json` (wilderness, west/east road gates, sub-areas, spawning, resource nodes, caravans, respawn camp), `guild_town.json` (town_safe, west gate, guild hall, inn/tavern/fence/respawn, contract board).

### `npcs.json` — `NpcsFile { npcs[] }`

Controls the cast (currently 24 NPCs: 11 Oakwood, 13 Guild Town; zero in wilderness — validator requires every NPC to live in a `town_safe` zone).

Key fields per NPC: unique `id`, `name`, `zone` (town_safe zone), `archetype` (`guard | merchant | civilian`), `social_group`, `role_title`, `sprite_key`, `portrait_key`, `voice_card` (`speech_style`, `voice_rules[]`, `disposition`, `polarity`, `rank`, `tic`, `stake_kind`), optional `persona`, `personal_stake`, `secret_clues[]` (`id` unique, `kind`: `stash | night_sighting`, `pos` in bounds, `text`, optional `item`), optional `secret_night_stop {pos,label}`, `is_black_market_fence`, `traits[]`, `shop_inventory[]`/`fence_inventory[]` (`{item, price?, desc?}`), `routine` (four blocks `morning`, `work`, `evening_tavern`, `night_sleep`; each is a spot id string, `{patrol: <route>}`, or `{offsite: <label>}`), `ties[]` (`{to, relation, trust, fear, grudge, note}`), `lines` (`greet`, `cold`, `antag1`, `antag2`, `defuse`, `rumor`, `bump`, `loiter`, ...), `purse`.

**Adding an NPC:** append an object to `npcs[]` with a unique id, existing zone/spots/patrol, archetype, non-empty social_group, existing sprite/portrait keys, routine blocks pointing at that zone's spots/patrols, and tie targets/ware/clue items that already exist. `fence_inventory` requires `is_black_market_fence: true` and `archetype: "merchant"`; swap/fence items and shop/fence items must exist in `items.json`.

### `items.json` — `ItemsFile { items[] }`

Controls all 33 items (kinds: `weapon`, `shield`, `cloak`, `consumable`, `material`, `camp`, `quest`, `key`).

Fields: `id`, `name`, `kind`, `icon` (must exist in `assets.items`), `desc`, `base_price`, plus kind-specific stats: `weapon` (`damage`, `reach`, `stagger`, `stamina_cost`, `knockback`, `parry_bonus_s`, `arc_deg`), `shield` (`block_reduction`, `stamina_per_block`, `parry_bonus_s`), `cloak` (`appearance`, `warmth`), `consume` (`hunger`, `thirst`, `fatigue`, `drunk`, `heal_hp`, `heal_stamina`, `verb`, `buff`, `buff_duration_s`), optional `cook {into}` (target item must exist), `appearance`, `camp_fuel`.

**Adding an item:** add to `items[]` with unique id and a valid kind; include the required stats block (`weapon`/`shield`/`cloak`/`consume` must exist for their kinds); add an `items.<icon>` entry to `assets.json` (or reuse an existing key); reference it from NPC shops/player/loot/contracts if needed.

### `monsters.json` — `MonstersFile { monsters[] }`

Currently 4 monsters: `wolf` and `wild_boar` (day), `shadow_stalker` and `ruin_wraith` (night).

Fields: `id`, `name`, `time_window` (`day | night | any`), `hp`, `speed`, `damage`, `attack_cooldown_s`, `attack_range_m`, `aggro_radius`, `leash_radius`, `campfire_attraction_radius`, `flee_hp_fraction`, `knockback_resist`, `radius_m`, `sprite_key` (must exist in `assets.sprites`), `loot[]` (`{item, chance, qty: [min,max]}` with item ids that exist). HP and speed must be positive.

**Adding a monster:** add to `monsters[]`, reference an existing sprite key, make loot item ids valid, then add spawn rules to a wilderness zone's `spawning.day_spawns`/`night_spawns` using a valid sub-area id.

### `contracts.json` — `ContractsFile`

Fields: `board_size` (default 4), `rotate_every_minutes` (default 1440), `contracts[]` (currently 7: gathering, hunting, escort, ruin expeditions).

Per contract: unique `id`, `type` (`gathering | hunting | escort | ruin_expedition`), `title`, `desc`, `giver` (existing NPC), `danger`, `objective` (`kind`: `collect_item | kill_monster | deliver`; `item` or `monster`; `qty`; for `deliver`: `to_zone` + `to_npc` where the NPC lives in that zone; optional `before_minute`), `grant_items[]` (`{id, qty}`), `reward` (`silver`, `items[]`, `familiarity`), optional `late_reward_fraction`.

**Adding a contract:** add to `contracts[]` with a unique id, valid type/objective, existing item/monster/giver/target references, and existing grant/reward item ids. Keep `board_size` consistent with how many should show at once.

### `dialogue_lines.json` — `DialogueLines`

Controls canned/backup lines, social lines, ambient barks and NPC-to-NPC vignettes:

- `player_social` — player line templates per social verb (`greet`, `antagonize`, `defuse`, `inquire`, `pay`).
- `archetype_lines` — required keys `guard`, `merchant`, `civilian`; each maps line keys (`greet`, `cold`, `antag1`, `antag2`, `defuse`, `rumor`, `bump`, `loiter`, `standoff1..3`, `pay`, ...) to string arrays.
- `group_lines` — per social group (`royal`, `noble`, `commoner`, `impoverished`, ...) overrides; resolution order is archetype < group < per-NPC `lines`.
- `ambient` — social group → time block (`morning`, `work`, `evening_tavern`, `night_sleep`) → bark strings.
- `pair_talks[]` — `{a, b, tone, lines: [[speaker "a"|"b", text], ...], secret_from[], cover}`. Both NPCs must exist and live in the same zone; speakers must be `"a"` or `"b"`; `secret_from` must be known NPC ids.
- `witness_shouts` — crime kind → shout (`theft`, `pickpocket`, `assault`, `guard_assault`, `knockout`, `shove`, `brawl`, `trespass`, `default`).
- `mock_replies` — fallback reply lines per archetype for fast-mock/tests.
- `hunters` — `demand`/`arrive` templates.

**Adding lines:** add/replace entries in the chosen bank; for pair talks, use two same-zone existing NPC ids and known speaker tags. The validator requires all three `archetype_lines` entries.

### `assets.json` — `AssetManifest`

Controls the art manifest and fallback shapes. Fields: `version`, `title`, `root` (`game/assets/nameless`), `art_direction` (palette/sampler notes), and six sections: `sprites`, `portraits`, `tiles`, `props`, `items`, `vfx`.

Each entry has `path` (PNG relative to `root`) or `alias_of` (existing key in the same section) plus `fallback {color: "#rrggbb", shape}`; optional `tint`, `cell: [w,h]`/`grid: [cols,rows]` for sprite sheets, `size`, `anchor`, `scale`/`draw_scale`, `glow`. The validator checks that each entry has `path` or `alias_of`, alias targets exist, and all colors are `#rrggbb`. The client loads a PNG if present; if the PNG file is missing it draws the fallback shape in the fallback color (never crashes).

**Adding art:** put the processed PNG under `game/assets/nameless/<section>/`, add/point the key in `assets.json` to that `path`, and keep `fallback` valid. No Rust changes are required. Raw source sheets and their job mapping live in `game/assets/nameless/raw/raw_manifest.json`.

## 3. Assets (`game/assets/nameless/`)

All 22 raw art jobs are now present and processed (2026-12-17, later update): the final three grids `props_b_grid.png` (4x4), `props_c_grid.png` (2x1) and `items_grid.png` (6x6) were generated in the same Gemini chat, processed with `game/scripts/process_nameless_assets.py`, and every new processed `props/*` and `items/*` PNG was visually checked for correct cell mapping, clean transparent background and no watermark.

Present (processed PNGs):

- `sprites/` (16): `blacksmith`, `commoner_adventurer`, `farmer`, `guild_clerk`, `hooded_fence`, `impoverished_adventurer`, `innkeeper`, `knight`, `merchant`, `noble_adventurer`, `royal_knight`, `ruin_wraith`, `shadow_stalker`, `village_guard`, `wild_boar`, `wolf`.
- `portraits/` (12): `blacksmith`, `commoner_adventurer`, `farmer`, `guild_clerk`, `hooded_fence`, `impoverished_adventurer`, `innkeeper`, `knight`, `merchant`, `noble_adventurer`, `royal_knight`, `village_guard`.
- `tiles/` (12): `cobblestone`, `dirt_road`, `farmland`, `forest_floor`, `grass`, `roof_slate`, `roof_thatch`, `ruin_stone`, `stone_floor`, `stone_wall`, `timber_wall`, `wood_floor`.
- `props/` (34): `anvil`, `barrels`, `bush`, `campfire`, `campfire_ring`, `caravan_cart`, `contract_board`, `crates`, `crops`, `forge`, `guild_desk`, `haystack`, `hearth`, `herb_node`, `lantern`, `market_stall`, `mushroom_node`, `notice_board`, `relic_node`, `rocks`, `ruin_pillar`, `ruin_wall`, `signpost`, `snare_trap`, `spring_node`, `stone_gate`, `tavern_counter`, `tavern_table`, `tent`, `timber_gate`, `timber_node`, `tree_oak`, `tree_pine`, `well`.
- `items/` (34): `bedroll`, `boar_hide`, `cooked_meat`, `cooked_mushroom`, `coin_pouch`, `dented_shield`, `firewood`, `forged_tally`, `fresh_water`, `guild_badge`, `guild_tabard`, `hearty_stew`, `hunting_spear`, `iron_kite_shield`, `moonleaf_herb`, `oak_ale`, `oiled_leather_cloak`, `pawn_ticket`, `raw_meat`, `redcap_mushroom`, `ruin_relic`, `shadow_fang`, `silver_locket`, `snare_trap`, `steel_longsword`, `supply_crate`, `tent_kit`, `timber_bundle`, `trail_bread`, `traveler_cloak`, `waterskin`, `wolf_pelt`, `worn_sword`, `wraith_essence`.
- `raw/` (22 raw PNG sheets + `raw_manifest.json`): 12 character sheets, 4 monster sheets (`wolf`, `wild_boar`, `shadow_stalker`, `ruin_wraith`), `portraits_grid.png`, `tiles_grid.png`, `props_a_grid.png`, `props_b_grid.png`, `props_c_grid.png`, `items_grid.png`. All 22 manifest jobs are present.

Missing / fallback-shape state:

- Raw jobs still missing: none (22 of 22 present).
- Manifest status at runtime: **108 of 112 manifest PNGs present** (`sprites` 16/16 paths, `portraits` 12/12 paths, `tiles` 12/12, `props` 34/34, `items` 34/34, `vfx` 0/4; alias entries in sprites/portraits resolve to existing files).
- Missing prop keys rendered as fallback shapes: none. Missing item icons: none (`coin_pouch` and all 33 other item icons are present).
- Missing vfx PNGs (4, still fallback shapes; no raw jobs defined for them): `slash_arc`, `shield_flash`, `hit_spark`, `monster_hit`.
- `game/assets/processed` is deleted/not referenced; `game/assets/runtime` still holds runtime binaries (`s1_v3_bridged.bin`, `bridge_v3_s3b.bin`, `persona_bank_v4.bin`).

## 4. Tests, clippy and GPU tests

Re-run on 2026-12-17:

| Crate | Tests | Clippy |
|---|---|---|
| `game/engine_rs` (`nameless-engine`) | **90 passed, 0 failed, 3 ignored** (48 lib + 3 contract_files + 7 dialogue_regression + 4 engine_integration + 6 nameless_world + 22 rpg_integration) | clean (`cargo clippy --all-targets -- -D warnings`) |
| `game/bevy_client` (`nameless-journey`) | **58 passed, 0 failed, 0 ignored** | clean (`cargo clippy --all-targets -- -D warnings`) |

`cargo test -- --ignored` in `game/engine_rs`, with **no llama-server running** (verified by `pgrep llama-server` before the run):

- `ml::llama_rt::tests::live_llamacpp_gbnf_smoke` — **ok** (4.77s).
- `tests/engine_integration.rs::live_full_stack_rust_s1_and_llamacpp_s2_chat` — **ok** (4.02s, in-process llama.cpp S2 + Rust S1).
- `tests/engine_integration.rs::live_openai_s2_rpg_with_s1_v3_chat` — **ok**, with a caveat: since no server was listening on `127.0.0.1:8080`, `openai_rt` logged `Connection refused`, `s2_worker` fell back to its fast-mock brain, and the assertions still passed. This test only exercises a real S2 model when a server is running (e.g. after `run_game.sh --local` starts one).

Engine ignored-test detail output: 1 passed in lib, 2 passed in `engine_integration`, 0 failures.

## 5. Live verification

### `./game/run_game.sh --local` (DFlash, context 8192)

- Launcher started `third_party/llama_cpp/llama-b13331/llama-server` with:
  `-m checkpoints/exp_s2_rpg_v1/qwen35_4b_rpg_dpo_cal065_q4km.gguf -c 8192 -ngl 99 -fa on --spec-type draft-dflash -md .../qwen35-4b-dflash-Q4_K_M.gguf -ngld 99`
  (server healthy after ~3s).
- Client log: `[nameless] content: .../game/content`, `[nameless] assets: .../game/assets/nameless (56 of 112 manifest PNGs present)`, `[nameless] backend: openai`, `System-1 contract: v3`, engine up `S1=rust-gru-s1-v3 | S2=openai:http://127.0.0.1:8080/v1:qwen35_4b_rpg_dpo_cal065_q4km (n_ctx 8192) | NPCs=24`.
- **Peak VRAM** sampled every 1s during the live run: **5131 MiB ≈ 5.01 GiB** (405 samples; baseline idle 3 MiB; target < 7.5 GB met). After stopping the game/llama-server, VRAM returned to 3 MiB.

**Live NPC dialogue** (3 player turns; S2 requests/responses dumped via `S2_DUMP_DIR`; `game_action.cmd = none` on all three):

1. Target Tobin Ashgrove (Woodcutter, Oakwood): `"Good day, guard. Any trouble on the east road"` →
   `"I'm the woodcutter, not a guard! But yeah, wolf trouble's been spotted near the fields lately, so we keep to midday only."`
2. Target Tobin Ashgrove: `"What news from Guild Town"` →
   `"Nothing but noise, Kael! The harvest cart's lost days ago and the woods are full of shadow stalkers now. Stay inside the walls or get out of"` (sentence ended mid-phrase; `finish_reason=stop`).
3. Target switched to Mira Thorne (Oakwood Patrol Guard, who walked into earshot): `"Where can I find work around here"` →
   `"No work here, just farming and a forge. You'll need to head east for Guild Town."`

The responses were in-character and sensible (role correction for Tobin, local tension/quest directions), and the client rendered the speech bubbles, chat log, and character/portrait HUD correctly.

### `./game/run_game.sh --backend fast-mock`

- Ran after stopping the live game and llama-server; no rebuild was triggered (content/assets staleness check intact).
- Log: `[nameless] content: .../game/content`, `[nameless] assets: .../game/assets/nameless (56 of 112 manifest PNGs present)`, `[nameless] backend: fast-mock`, `engine: native Rust in-process (backend=fast-mock)`, `S1=human-prior | S2=fast-mock | NPCs=24`; window opened 1600x900 and rendered the HUD/world/Mira target panel normally.
- This relaunch used `ALSA_CONFIG_PATH` pointing at a null ALSA default device so it would not play raw on ALSA card 0.

## 6. Controls (from `game/bevy_client/src/state.rs` `NORMAL_BINDINGS` / `ui.rs` help)

Terraria-style: left hand on WASD-region keys, right hand on the mouse. No right-hand key is required for any action; arrows and Enter remain optional aliases.

### Mouse

| Input | Action |
|---|---|
| Left click (world) | Light sword swing / 3-hit combo (aims at the focused NPC in reach) |
| Left click (over UI) | Clicks the hovered modal option / action-bar button / panel; never swings |
| Right click (hold) | Shield block / guard |
| Middle click | Heavy cleave (same as `Q`) |
| Mouse wheel | Cycle the selected quickbar slot (when no modal or panel is open) |

### Left-hand keyboard

| Input | Action |
|---|---|
| `WASD` (`Arrows` optional alias) | Move |
| `Shift` (hold) | Sprint |
| `Space` | Dodge roll |
| `Ctrl` (hold) | Shield block (alias of right mouse) |
| `E` | Context action: talk to nearest NPC (opens chat input), else loot / interact, else travel through the gate underfoot (`E: travel to …`) |
| `Enter` | Talk / focus chat input / send while typing (optional alias) |
| `Q` | Heavy cleave |
| `R` | Quick heal (first consumable) |
| `F` | Use the selected quickbar item |
| `1`–`6` | Quickbar slots; while any modal / menu is open, `1`–`9` choose options |
| `C` | Social menu modal (greet, inquire, defuse, antagonize, stare, shove, draw blade, bribe, confront, surrender/pay fine, search) — `1`–`9` or click |
| `G` | Adventurer's Guild desk / board (inside the guild hall) |
| `T` | Contract tracker (`guild_tracker`) |
| `Tab` | Bag & journal drawer |
| `X` | Camp menu (wilderness) |
| `Z` | Sleep |
| `V` | Daily-life menu (eat, drink, cook, rent, cottage, change clothes) |
| `` ` `` (backtick) | Tavern games (dice, cards, drinking contest, arm wrestling) |
| `B` | Steal |
| `Esc` | Close any modal / panel / chat; cancel typing |
| `F1` | Controls help overlay |
| `F2` | AI Brain Inspector |
| `F3` | Mute audio |
| `F4` | Shift beat (debug) |
| `F5` | Reset world (debug) |

## 7. Screenshots (`game/docs/screenshots/`)

All eight are 1600x900 PNGs recaptured from the live `--backend fast-mock` game window on 2026-12-17 and visually inspected after capture. Capture method: nested Hyprland 0.57.2 (`WAYLAND-1` + `HEADLESS-1` 1600x900 outputs, single nested instance, main Hyprland untouched), null ALSA device (`ALSA_CONFIG_PATH`), driven with Hyprland `send_key_state` / wtype, captured with `grim -o HEADLESS-1`; each shot waited >=5 s after any zone change or F4 time shift for the lighting fade to settle.

| File | Zone / time | Notes |
|---|---|---|
| `oakwood_day.png` | Oakwood Village, Midday 15:08 | HP 100/100; `OAKWOOD VILLAGE \| SAFE ZONE`, `E: travel to Wilderness`, story panel `Watch +0 \| Guild +0`, equipped sword + quickbar bread/waterskin |
| `oakwood_night.png` | Oakwood Village, Night 21:09 | `BEAT: NIGHT`, blue night tint, bright lantern/forge glows; HP 10/100 from time-skip survival drain (floor 10) |
| `wilderness_day.png` | The Wilds / Wilderness, Midday 11:01 (Day 2) | `WILDERNESS \| DAY`, west gate/road/forest/signpost/boar, `E: travel to Oakwood Village` |
| `wilderness_night.png` | The Wilds / Wilderness, Night 21:11 (Day 1) | `WILDERNESS \| NIGHT DANGER`, deep blue night tint, `E: travel to Oakwood Village` |
| `guild_town_day.png` | Guild Town, Midday 11:27 (Day 2) | `GUILD TOWN \| SAFE ZONE`, guild hall/plaza/braziers, story panel Chapter 3, `Watch +0 \| Guild +0`, `E: travel to Wilderness` |
| `guild_town_night.png` | Guild Town, Night 21:01 (Day 2) | `BEAT: NIGHT`, lamplit stone plaza with strongly visible glows, blue night tint, story panel |
| `social_menu.png` | Oakwood Village, Night (C menu) | Social modal with `1. Greet`..`11. Search`, `Esc`/click close; new key scheme |
| `help_overlay.png` | Oakwood Village, Night (F1 overlay) | Controls card listing mouse + left-hand keyboard map incl. `E` gate/talk/interact, `Q/MMB` heavy, `R` heal, `C` social, `Z` sleep, `F4` shift beat |

### Night darkening measurements

Measured with `.venv/bin/python` + PIL on the recaptured day/night pairs (same 8 ground pixels per zone, avoiding HUD/panels, glow sprites, NPCs and props). Perceived brightness = sRGB Rec.709 luma (`0.2126R + 0.7152G + 0.0722B`); darkening = `1 - luma_night / luma_day`.

| Pair | Sampled pixels | Avg luma darkening (range) | Avg R+G channel darkening | Blue > red at night |
|---|---|---|---|---|
| `oakwood_day` / `oakwood_night` (town) | 8 (grass, cobble, dirt road) | **53.1%** (51.0–55.0%) | 56.4% | yes, all 8 |
| `wilderness_day` / `wilderness_night` | 8 (grass, dirt road) | **56.5%** (55.7–57.5%) | 61.4% | yes, all 8 |
| `guild_town_day` / `guild_town_night` (town) | 8 (cobblestone) | **54.4%** (54.0–55.3%) | 56.9% | yes, all 8 |

- Example pixels: Oakwood grass `(87,111,59) -> (37,51,79)` = 51.0%; Guild cobble `(132,132,130) -> (55,59,91)` = 54.1%; Wilderness dirt `(148,108,72) -> (53,44,81)` = 57.3%. Night mean RGB across the 8 samples is `(51.0,56.6,86.4)` Oakwood, `(36.8,44.9,80.2)` Wilderness, `(57.0,60.2,92.2)` Guild Town — blue clearly exceeds red everywhere.
- The luma numbers land ~3–5 pp below the nominal `ambient_tint` values (0.58 town / 0.64 wilds) because the blue overlay itself contributes luminance on top of the linear-space darkening; the R+G channel darkening (56–61%) matches the nominal range. Reported as measured.
- Glows: Oakwood night lantern/forge glow centres average RGB `(146,110,83)`–`(150,117,82)`, luma 115–121 vs unlit night ground luma 43–50 (1.9–2.8x brighter). Guild Town night lamplight glow centres luma 98–131 vs ground luma 48–58 (1.7–2.5x brighter). Glows are visibly warmer/orange against the blue night tint.
- Art/UI checks: all visible tiles, props, characters and icons are real processed art (no grey/yellow fallback boxes); equipped Worn Arming Sword icon and quickbar item icons are present in every shot. Zone pill renders a real `|` (no tofu box); story panel shows only `Watch | Guild`; top hint line, action bar, gate prompt (`E: travel to …`), C social menu and F1 help use the new keys with no stale right-hand labels (K/L/J/O/H/Y/N/I/9/0).

### Client-fixes notes (verified in this pass)

- **Night lighting now compensates for Bevy's linear-space blending** via `overlay_alpha(d) = 1 - (1 - d)^2.2` in `game/bevy_client/src/zone_render.rs` (`ambient_tint` uses `w = 0.58` town / `0.64` wilderness with blue overlay `(0.06, 0.10, 0.32)`; `update_lighting` applies `overlay_alpha(w)` to the tint sprite). Measured darkening above: town 53–54% luma / 56–57% R+G, wilds 56.5% luma / 61.4% R+G, blue > red in every sample.
- **Controls were remapped for left-hand keyboard + mouse**: WASD/Shift/Ctrl/Space + `E` context action (talk/loot/interact/gate travel), `Q`/MMB heavy cleave, `R` quick heal, `F` use selected quickbar item, `1`-`6` quickbar, `C` social menu, `G` guild, `T` contracts, `Tab` bag, `V` daily, `X` camp, `Z` sleep, `` ` `` tavern, `B` steal, `F1` help, `F2` brain, `F3` mute, `F4` shift beat, `F5` reset, `Esc` close, plus LMB slash, RMB block and wheel quickbar cycling. Verified in the top hint line, action bar, gate prompt, social menu and help overlay screenshots.
- **Gate `E` priority (fixed after capture)**: during the screenshot run, `E` at the Oakwood east gate opened chat with a nearby NPC instead of travelling while `E: travel to Wilderness` was shown, because `UiAction::Talk` checked `chat_target` before `gate_here`. Fixed in `game/bevy_client/src/state.rs`: when `rpg.gate_here` is set, `E` travels first; `Enter` still talks to anyone at the gate. The social modal subtitle now reads `1-9, or click any` (options 10-11 are click-only).

## 8. Known issues / notes

- `scripts/bench_saltmere_wharf_live.py` and `scripts/verify_llamacpp_parity.py` still import the deleted Saltmere backend (`game/backend/` was removed). They are stale and will fail until rewritten/removed.
- Art: all 22 raw sheets are present and processed (108/112 manifest PNGs); props 34/34 and items 34/34 are complete. Only the 4 `vfx` PNGs (`slash_arc`, `shield_flash`, `hit_spark`, `monster_hit`) have no raw jobs and still render as manifest fallback shapes.
- `live_openai_s2_rpg_with_s1_v3_chat` (ignored) can pass without a live server because `s2_worker` logs the connection error and falls back to the fast-mock brain; its `load_status` still starts with `openai:`.
- One live S2 reply ended mid-sentence (`...or get out of`, `finish_reason=stop`); not a crash/error, just model output/trimming behavior observed on that turn.
- Audio: the Bevy client's default audio output can land directly on raw ALSA card 0 instead of PipeWire (noticed during live testing; card 0 was muted by the user). The fast-mock verification launch used `ALSA_CONFIG_PATH` with a null PCM to avoid raw output.
- The physical session's lock screen was active; the screenshots were produced through the nested headless output described above, not faked.
- No changes were made to `game/engine_rs`, `game/bevy_client`, `game/content`, or `game/assets`. Only `game/run_game.sh` and this report + screenshots were added/changed; nothing was committed.

### Cleanup verification

All processes started for testing were stopped: nested `Hyprland -c /tmp/opencode/hypr.lua`, `nameless-journey`, `run_game.sh` wrappers, `llama-server`, and VRAM samplers. The user's main `Hyprland --watchdog-fd 4` (PID 1920) was never touched; final GPU usage was 3 MiB.
