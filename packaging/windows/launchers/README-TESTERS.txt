SALTMERE: CURFEW BELL - Windows test build
===========================================

Requirements
  - Windows 10/11 64-bit
  - Play.bat (live NPC brains): a GPU with >= 6 GB VRAM recommended (see BUILD_INFO.txt for
    which GPU backend this build uses - "vulkan" works on NVIDIA/AMD/Intel, "cuda" is NVIDIA only).
    Without a usable GPU it still runs, but NPC dialogue falls back to the scripted mock brain.
  - Play-Mock.bat: any machine, no model needed.

How to run
  1. Unzip the whole folder somewhere with a short path (e.g. C:\Games\Saltmere). Do not run it
     from inside the zip.
  2. Double-click Play.bat (or Play-Mock.bat).
  3. If SmartScreen says "Windows protected your PC": More info -> Run anyway (test builds are unsigned).

Controls
  WASD / arrows move     E talk            Enter/T type a line     I journal     F1 NPC inspector
  J attack  K heavy      Space dodge       F quick-heal            5-8 quickbar
  1 stare  2 shove  3 draw weapon  4 bribe G greet  V antagonize  C defuse  Q inquire
  X surrender / pay fine B steal  Z sleep   H survival  N camp  Y tavern  O travel
  Tab advance story beat M mute  R reset

Reporting bugs
  Every run writes logs\saltmere-<mode>-<time>.log. Attach the newest log plus BUILD_INFO.txt.
  A log line starting "[saltmere-s2] fast-mock (llamacpp fallback: ...)" means the GPU runtime
  failed to load and NPCs used the mock brain - please quote that line.

Advanced
  nameless-journey.exe --help lists all flags (--seed N, --n-ctx N, --s1-version v3, ...).
