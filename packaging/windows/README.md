# Windows builds

## Tester installer (current)

`NamelessJourney-Setup.exe` is what testers get: a per-user installer (no admin prompt) with a desktop icon.
It holds the exe, game data and llama.cpp's official Vulkan `llama-server` (about 100 MB), and downloads the
dialogue models during install with a progress bar, checking each file's SHA256:

- `qwen35_4b_rpg_dpo_cal065_q4km.gguf` (Neon's Phase-7 champion) from our Hugging Face repo
- `qwen35-4b-dflash-Q4_K_M.gguf` (DFlash draft) from `Anbeeld/Qwen3.5-4B-DFlash-GGUF`, pinned commit

The shortcut runs `nameless-journey.exe --backend openai`. The game starts `llama/llama-server.exe` itself on a
free localhost port with no console window (`game/bevy_client/src/sidecar.rs`), shows a "waking the villagers'
minds" banner while it loads, kills it on exit (a Job Object also covers crashes), and falls back to the simple
brain with a plain-language reason if the GPU can't run it. Logs: `%LOCALAPPDATA%\NamelessJourney\logs`.

Release steps:

1. Once per model: `scripts/upload_model_hf.sh <hf-user>/<repo>` uploads the GGUF and pins its URL in
   `installer/models.iss.inc`. Commit that file.
2. `git tag v0.1.0 && git push origin v0.1.0`. `.github/workflows/windows-installer.yml` builds the installer
   and attaches it to a GitHub Release. Testers can always use
   `https://github.com/<owner>/<repo>/releases/latest/download/NamelessJourney-Setup.exe`.

The rest of this file describes the older portable-zip builds (in-process llama.cpp, older v4 model).

# Windows test builds (portable zip, legacy)

The game is one native exe (`nameless-journey.exe`, Bevy client with the engine linked in) plus data files.
The only native dependency is llama.cpp, which is **loaded at runtime** (`LoadLibraryExW`), so it can be built
separately and swapped per GPU vendor without rebuilding the exe.

## What ships

```
saltmere-win64-<ver>[-<gpu>]/
  nameless-journey.exe          ~100 MB release build (thin LTO, stripped; Linux equivalent is 97 MB)
  Play.bat / Play-Mock.bat / Play-Endpoint.bat   launchers; tee stdout+stderr to logs\*.log
  README-TESTERS.txt  BUILD_INFO.txt  SHA256SUMS.txt
  llama\                            llama.dll ggml.dll ggml-base.dll ggml-cpu-*.dll ggml-<gpu>.dll saltmere_llama.dll
                                    (+ cudart64_12 / cublas64_12 / cublasLt64_12 for CUDA builds)
  game\assets\processed\            sprites, portraits, items, props, vfx (~0.5 MB)
  game\content\                     world data JSON (zones, cast, items, contracts...)
  game\assets\nameless\             pixel-art PNGs
  game\assets\runtime\              s1_v3_bridged.bin, bridge_v3_s3b.bin, persona_bank_v4.bin (~4 MB)
                                    s1_winner_v3.onnx (optional, --s1-version v3)
                                    s2_dpo_v4_cal_q4km.gguf (optional, 2.5 GB)
```

No code changes were needed for this layout: the engine finds the bundle root by walking up from the exe to
`game/content/world.json`, and looks for the llama DLLs in `<root>/llama`, then next to the exe
(override with `SALTMERE_LLAMA_LIB_DIR`). Without DLLs or a model, `--backend live` falls back to the mock brain
and prints `[saltmere-s2] fast-mock (...)`.

## Build variants

| Variant | GPU backend | Zip size | Who it's for |
|---|---|---|---|
| `mock` | none | ~40 MB | anyone; UI/gameplay/S1 testing |
| `vulkan` (default) | ggml-vulkan | ~2.6 GB with model | NVIDIA / AMD / Intel GPUs, >= 6 GB VRAM |
| `cuda` | ggml-cuda + CUDA runtime | ~3.2 GB with model | NVIDIA only, fastest |

Ship the GGUF inside the zip for small tester groups (single download, no setup). For wider testing, ship the
model as a separate download that unzips into `game\assets\runtime\` so code-only updates stay ~40-600 MB.

## Option A: everything on a Windows box

```powershell
.\packaging\windows\build_windows.ps1 -Gpu vulkan -WithModel     # -> dist\saltmere-win64-<ver>-vulkan.zip
```

Needs VS 2022 Build Tools (C++), Rust, CMake, Git, and the Vulkan SDK or CUDA Toolkit. Copy `checkpoints\` over
first: it is not in git.

## Option B: exe from Linux, DLLs from Windows once

The llama.cpp DLLs only change when the bridge (`npc_bench/_llama_bridge.cpp`) or the llama.cpp tag changes, so
build them once on Windows and keep reusing them:

```powershell
.\packaging\windows\build_windows.ps1 -Gpu vulkan -DllsOnly     # -> build\llama-win-vulkan\bin\Release\*.dll
```

Copy that folder to the Linux box and package:

```bash
sudo pacman -S mingw-w64-gcc && rustup target add x86_64-pc-windows-gnu      # once
scripts/package_windows.sh --llama-dir ~/saltmere-dlls/vulkan --with-model    # -> dist/saltmere-win64-<ver>.zip
```

`cargo-xwin` (`--toolchain xwin`) works too; it downloads the MSVC CRT/SDK and accepts Microsoft's license.

## Smoke test checklist (on a clean Windows VM or tester machine)

1. Unzip and run `Play-Mock.bat`: window opens, sprites load (missing sprites = assets path problem), NPCs move.
2. Run `Play.bat`: the log shows the llama backend loading (`ggml_vulkan: Found N Vulkan devices` / CUDA device),
   and **no** `[saltmere-s2] fast-mock (llamacpp fallback: ...)` line. Talk to an NPC (E) and get a streamed reply.
3. Unzip into a path with spaces (`C:\Users\Test User\Desktop\...`) and repeat step 1.
4. `nameless-journey.exe --s1-version v3` loads `s1_winner_v3.onnx`.
5. Rename `llama\` and run `Play.bat`: it must fall back to mock, not crash.

## Known gaps

- Unsigned exe: SmartScreen warns. Fine for testers; buy a code-signing certificate before any public release.
- The console window stays open with the game (intentional for test builds: it shows the logs). For release, add
  `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` to `main.rs` and log to a file.
- No icon or version resource yet (add with the `winresource` crate in a `build.rs`).
- Linux-only tests that open the real GGUF are `#[ignore]`d; nothing exercises the DLL path in CI yet.
