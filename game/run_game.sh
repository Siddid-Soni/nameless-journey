#!/usr/bin/env bash
# THE NAMELESS JOURNEY launcher — 100% native Rust (zero Python at game time).
#
#   ./game/run_game.sh                 # live native neural engine (S1 GRU + in-process llama.cpp S2) + Bevy client
#   ./game/run_game.sh --local         # S1 v3 + RPG S2 via local llama-server with DFlash speculative decoding
#   ./game/run_game.sh --backend openai  # same as --local
#   ./game/run_game.sh --backend fast-mock  # fast mock native engine + Bevy client (or --fast-mock)
#
# System 1 defaults to v3 (checkpoints/exp_s1_v3/s1_winner_v3.onnx) whenever that file exists, and
# falls back to frozen v2 otherwise; force one with --s1-version v2|v3 or --s1-model PATH.
#
# Local mode (--local / --backend openai) reuses a healthy server already listening on the endpoint;
# otherwise it starts third_party/llama_cpp/llama-b13331/llama-server with:
#   model  checkpoints/exp_s2_rpg_v1/qwen35_4b_rpg_dpo_cal065_q4km.gguf      (env S2_GGUF)
#   draft  ~/.cache/huggingface/hub/models--Anbeeld--Qwen3.5-4B-DFlash-GGUF/snapshots/*/qwen35-4b-dflash-Q4_K_M.gguf
#          (env S2_DRAFT_GGUF; S2_NO_DRAFT=1 disables speculative decoding)
#   flags  --spec-type draft-dflash -fa on -c 8192 -ngl 99 -ngld 99 --reasoning-budget 0
#          --host 127.0.0.1 --port 8080                                    (env S2_HOST / S2_PORT)
# and stops it (freeing VRAM) when the game window closes. Server log: game/bevy_client/target/llama_server.log
#
# Every other argument is forwarded to the native binary, e.g. --seed 7, --s1-version v2 (see `--help`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLIENT_DIR="${SCRIPT_DIR}/bevy_client"
ENGINE_DIR="${SCRIPT_DIR}/engine_rs"
CONTENT_DIR="${SCRIPT_DIR}/content"
ASSETS_DIR="${SCRIPT_DIR}/assets/nameless"
CLIENT_BIN="${CLIENT_DIR}/target/release/nameless-journey"

LLAMA_DIR="${LLAMA_DIR:-${REPO_ROOT}/third_party/llama_cpp/llama-b13331}"
LLAMA_SERVER="${LLAMA_DIR}/llama-server"
S2_GGUF="${S2_GGUF:-${REPO_ROOT}/checkpoints/exp_s2_rpg_v1/qwen35_4b_rpg_dpo_cal065_q4km.gguf}"
S2_HOST="${S2_HOST:-127.0.0.1}"
S2_PORT="${S2_PORT:-8080}"
S2_CTX="${S2_CTX:-8192}"
S2_HEALTH_TIMEOUT="${S2_HEALTH_TIMEOUT:-180}"
HF_HUB="${HF_HUB_CACHE:-${HOME}/.cache/huggingface/hub}"

log() { echo "[nameless] $*" >&2; }

# ---- Parse the launcher-level flags; forward everything to the client. ------------------------
local_mode=0
endpoint_given=0
s2_model_given=0
forward=()
argv=("$@")
for ((i = 0; i < ${#argv[@]}; i++)); do
  a="${argv[i]}"
  case "${a}" in
    --local)
      local_mode=1
      continue
      ;;
    --backend=openai | --backend=local | --backend=endpoint) local_mode=1 ;;
    --backend)
      nxt="${argv[i + 1]:-}"
      if [[ "${nxt}" == "openai" || "${nxt}" == "local" || "${nxt}" == "endpoint" ]]; then local_mode=1; fi
      ;;
    --s2-endpoint | --s2-endpoint=*) endpoint_given=1 ;;
    --s2-model | --s2-model=*) s2_model_given=1 ;;
  esac
  forward+=("${a}")
done
if [[ "${local_mode}" == "1" ]]; then
  # `--local` is a launcher alias; the client understands `--backend openai`.
  has_backend=0
  for a in "${forward[@]+"${forward[@]}"}"; do [[ "${a}" == --backend* ]] && has_backend=1; done
  [[ "${has_backend}" == "0" ]] && forward=(--backend openai "${forward[@]+"${forward[@]}"}")
  [[ "${endpoint_given}" == "0" ]] && forward+=(--s2-endpoint "http://${S2_HOST}:${S2_PORT}/v1")
  [[ "${s2_model_given}" == "0" ]] && forward+=(--s2-model "$(basename "${S2_GGUF}" .gguf)")
fi

# ---- Build the native binary if missing or older than client/engine/content/assets. -----------
needs_build=0
if [[ ! -x "${CLIENT_BIN}" ]]; then
  needs_build=1
elif [[ -n "$(find "${CLIENT_DIR}/src" "${CLIENT_DIR}/Cargo.toml" "${CLIENT_DIR}/Cargo.lock" "${ENGINE_DIR}/src" "${ENGINE_DIR}/Cargo.toml" "${CONTENT_DIR}" "${ASSETS_DIR}" -newer "${CLIENT_BIN}" -print -quit 2>/dev/null)" ]]; then
  needs_build=1
fi
if [[ "${needs_build}" == "1" ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    log "ERROR: cargo not found; install Rust (https://rustup.rs) to build the native client."
    exit 1
  fi
  log "Building 100% native Rust client + engine (release)..."
  (cd "${CLIENT_DIR}" && cargo build --release)
fi

# ---- Local System-2 server (llama-server + DFlash). -------------------------------------------
server_pid=""
cleanup() {
  if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
    log "stopping llama-server (pid ${server_pid}) and freeing VRAM..."
    kill -TERM "${server_pid}" 2>/dev/null || true
    for _ in $(seq 1 50); do
      kill -0 "${server_pid}" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "${server_pid}" 2>/dev/null; then
      kill -KILL "${server_pid}" 2>/dev/null || true
    fi
    wait "${server_pid}" 2>/dev/null || true
  fi
}

server_healthy() {
  curl -fsS --max-time 2 "http://${S2_HOST}:${S2_PORT}/health" 2>/dev/null | grep -q '"ok"'
}

resolve_draft() {
  if [[ -n "${S2_DRAFT_GGUF:-}" ]]; then
    echo "${S2_DRAFT_GGUF}"
    return
  fi
  local d
  # Newest snapshot wins, so a re-cached repo (new commit hash) is picked up automatically.
  d="$(ls -t "${HF_HUB}"/models--Anbeeld--Qwen3.5-4B-DFlash-GGUF/snapshots/*/qwen35-4b-dflash-Q4_K_M.gguf 2>/dev/null | head -n1 || true)"
  echo "${d}"
}

start_local_s2() {
  if server_healthy; then
    log "reusing healthy System-2 server at http://${S2_HOST}:${S2_PORT}"
    return 0
  fi
  if [[ ! -x "${LLAMA_SERVER}" ]]; then
    log "ERROR: llama-server not found at ${LLAMA_SERVER} (set LLAMA_DIR)."
    exit 1
  fi
  if [[ ! -f "${S2_GGUF}" ]]; then
    log "ERROR: System-2 GGUF not found at ${S2_GGUF} (set S2_GGUF)."
    exit 1
  fi
  local cmd=(
    "${LLAMA_SERVER}" -m "${S2_GGUF}"
    -c "${S2_CTX}" -ngl 99 -fa on -np 1
    --reasoning-budget 0
    --host "${S2_HOST}" --port "${S2_PORT}"
  )
  local draft=""
  if [[ "${S2_NO_DRAFT:-0}" != "1" ]]; then
    draft="$(resolve_draft)"
    if [[ -n "${draft}" && -f "${draft}" ]]; then
      cmd+=(-md "${draft}" -ngld 99 --spec-type draft-dflash)
    else
      log "WARNING: DFlash draft not found under ${HF_HUB}/models--Anbeeld--Qwen3.5-4B-DFlash-GGUF; running without speculative decoding."
      draft=""
    fi
  fi
  mkdir -p "${CLIENT_DIR}/target"
  local server_log="${CLIENT_DIR}/target/llama_server.log"
  log "starting llama-server: $(basename "${S2_GGUF}")${draft:+ + DFlash draft $(basename "${draft}")} on ${S2_HOST}:${S2_PORT}"
  log "llama-server log: ${server_log}"
  # Started directly (no setsid wrapper, which forks) so $! is the real llama-server pid.
  LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}" "${cmd[@]}" >"${server_log}" 2>&1 &
  server_pid=$!
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM HUP

  local waited=0
  until server_healthy; do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      log "ERROR: llama-server exited during startup; last log lines:"
      tail -n 20 "${server_log}" >&2 || true
      server_pid=""
      exit 1
    fi
    if ((waited >= S2_HEALTH_TIMEOUT * 2)); then
      log "ERROR: llama-server not healthy after ${S2_HEALTH_TIMEOUT}s; see ${server_log}"
      exit 1
    fi
    sleep 0.5
    waited=$((waited + 1))
  done
  log "System-2 server healthy after ~$((waited / 2))s"
}

if [[ "${local_mode}" == "1" && "${endpoint_given}" == "0" ]]; then
  start_local_s2
fi

# Not `exec`: the launcher stays alive so the EXIT trap can stop llama-server when the window closes.
"${CLIENT_BIN}" --content-dir "${CONTENT_DIR}" --assets-dir "${ASSETS_DIR}" "${forward[@]+"${forward[@]}"}"
