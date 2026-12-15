#!/usr/bin/env bash
# SALTMERE: CURFEW BELL launcher — 100% native Rust (zero Python at game time).
#
#   ./game/run_game.sh                 # live native neural engine (GRU+Bridge S1 + llama.cpp S2) + Bevy client
#   ./game/run_game.sh --fast-mock     # fast mock native engine + Bevy client
#
# Every argument is forwarded to the native binary, e.g. --seed 7, --model PATH, --persona-bank PATH (see `--help`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIENT_DIR="${SCRIPT_DIR}/bevy_client"
ENGINE_DIR="${SCRIPT_DIR}/engine_rs"
CLIENT_BIN="${CLIENT_DIR}/target/release/saltmere-curfew-bell"

# Build the native binary if missing or older than client/engine sources.
needs_build=0
if [[ ! -x "${CLIENT_BIN}" ]]; then
  needs_build=1
elif [[ -n "$(find "${CLIENT_DIR}/src" "${CLIENT_DIR}/Cargo.toml" "${CLIENT_DIR}/Cargo.lock" "${ENGINE_DIR}/src" "${ENGINE_DIR}/Cargo.toml" -newer "${CLIENT_BIN}" -print -quit 2>/dev/null)" ]]; then
  needs_build=1
fi
if [[ "${needs_build}" == "1" ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[saltmere] ERROR: cargo not found; install Rust (https://rustup.rs) to build the native client." >&2
    exit 1
  fi
  echo "[saltmere] Building 100% native Rust client + engine (release)..."
  (cd "${CLIENT_DIR}" && cargo build --release)
fi

exec "${CLIENT_BIN}" --assets-dir "${SCRIPT_DIR}/assets/processed" "$@"
