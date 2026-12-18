#!/usr/bin/env bash
# Package a portable Windows x64 test build of SALTMERE: CURFEW BELL from Linux.
#
#   scripts/package_windows.sh                                  # exe + assets (mock S2 only)
#   scripts/package_windows.sh --llama-dir build/llama-win/bin  # + llama.cpp DLLs (live S2)
#   scripts/package_windows.sh --llama-dir DIR --with-model     # + 2.5 GB S2 GGUF (fully offline live)
#
# The llama.cpp DLLs are built on Windows (packaging/windows/build_windows.ps1 -DllsOnly) or by CI;
# copy that folder here and pass it with --llama-dir. The exe itself cross-compiles on Linux with
# either mingw-w64 (pacman -S mingw-w64-gcc) or cargo-xwin (cargo install cargo-xwin).
#
# Bundle layout (exe at the root; the engine walks up from the exe to find game/assets/runtime):
#   saltmere-win64-<ver>/
#     nameless-journey.exe  Play.bat  Play-Mock.bat  Play-Endpoint.bat  README-TESTERS.txt  BUILD_INFO.txt
#     llama/                    llama.dll ggml*.dll ggml-<backend>.dll saltmere_llama.dll (+ CUDA runtime DLLs)
#     game/assets/processed/    sprites, portraits, items, props, vfx
#     game/content/             world data (JSON); game/assets/nameless/ sprites
#     game/assets/runtime/      S1 + bridge + PersonaBank .bin, optional S1 v3 .onnx, optional GGUF
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLCHAIN=""
LLAMA_DIR=""
WITH_MODEL=0
WITH_S1_V3=1
OUT_DIR="${REPO}/dist"
VERSION=""
NO_ZIP=0
GGUF="${REPO}/checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf"
S1_V3_ONNX="${REPO}/checkpoints/exp_s1_v3/s1_winner_v3.onnx"

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; cat <<EOF

Options:
  --toolchain gnu|xwin   cross toolchain (default: gnu if mingw-w64 is installed, else xwin)
  --llama-dir DIR        folder of Windows llama.cpp DLLs incl. saltmere_llama.dll
  --with-model [PATH]    bundle the S2 GGUF (default ${GGUF#"${REPO}/"})
  --no-s1-v3             do not bundle checkpoints/exp_s1_v3/s1_winner_v3.onnx
  --version STR          version label (default: <Cargo version>-<git sha>[-dirty])
  --out DIR              output folder (default dist/)
  --no-zip               stage the folder only
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --toolchain) TOOLCHAIN="$2"; shift 2 ;;
    --llama-dir) LLAMA_DIR="$(realpath "$2")"; shift 2 ;;
    --with-model)
      WITH_MODEL=1
      if [[ $# -gt 1 && "$2" != --* ]]; then GGUF="$(realpath "$2")"; shift; fi
      shift ;;
    --no-s1-v3) WITH_S1_V3=0; shift ;;
    --version) VERSION="$2"; shift 2 ;;
    --out) OUT_DIR="$(realpath -m "$2")"; shift 2 ;;
    --no-zip) NO_ZIP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

log() { echo "[package] $*"; }
die() { echo "[package] ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------- toolchain
if [[ -z "${TOOLCHAIN}" ]]; then
  if command -v x86_64-w64-mingw32-gcc >/dev/null; then TOOLCHAIN=gnu
  elif command -v cargo-xwin >/dev/null; then TOOLCHAIN=xwin
  else die "no Windows cross toolchain. Install one of:
    sudo pacman -S mingw-w64-gcc      (then: rustup target add x86_64-pc-windows-gnu)
    cargo install --locked cargo-xwin (then: rustup target add x86_64-pc-windows-msvc; downloads the MSVC CRT/SDK and accepts Microsoft's license)"
  fi
fi
case "${TOOLCHAIN}" in
  gnu)  TARGET=x86_64-pc-windows-gnu;  BUILD=(cargo build --release --target "${TARGET}") ;;
  xwin) TARGET=x86_64-pc-windows-msvc; BUILD=(cargo xwin build --release --target "${TARGET}") ;;
  *) die "--toolchain must be gnu or xwin" ;;
esac
rustup target list --installed | grep -qx "${TARGET}" || die "missing Rust target: rustup target add ${TARGET}"

# ---------------------------------------------------------------- version
CARGO_VER="$(sed -n 's/^version = "\(.*\)"/\1/p' "${REPO}/game/bevy_client/Cargo.toml" | head -1)"
GIT_SHA="$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo nogit)"
DIRTY=""
[[ -n "$(git -C "${REPO}" status --porcelain -- game npc_bench/_llama_bridge.cpp 2>/dev/null)" ]] && DIRTY="-dirty"
VERSION="${VERSION:-${CARGO_VER}-${GIT_SHA}${DIRTY}}"
NAME="saltmere-win64-${VERSION}"
STAGE="${OUT_DIR}/${NAME}"

# ---------------------------------------------------------------- build exe
log "building nameless-journey.exe (${TARGET} via ${TOOLCHAIN})"
(cd "${REPO}/game/bevy_client" && "${BUILD[@]}")
EXE="${REPO}/game/bevy_client/target/${TARGET}/release/nameless-journey.exe"
[[ -f "${EXE}" ]] || die "build produced no ${EXE}"

# ---------------------------------------------------------------- stage
log "staging ${STAGE}"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/game/assets/runtime" "${STAGE}/llama"
cp "${EXE}" "${STAGE}/"
cp -r "${REPO}/game/assets/nameless" "${STAGE}/game/assets/nameless"
cp -r "${REPO}/game/content" "${STAGE}/game/content"
for f in s1_v3_bridged.bin bridge_v3_s3b.bin persona_bank_v4.bin; do
  [[ -f "${REPO}/game/assets/runtime/${f}" ]] || die "missing runtime asset game/assets/runtime/${f}"
  cp "${REPO}/game/assets/runtime/${f}" "${STAGE}/game/assets/runtime/"
done
if [[ "${WITH_S1_V3}" == 1 && -f "${S1_V3_ONNX}" ]]; then
  cp "${S1_V3_ONNX}" "${STAGE}/game/assets/runtime/s1_winner_v3.onnx"   # enables --s1-version v3
fi
for f in Play.bat Play-Mock.bat Play-Endpoint.bat README-TESTERS.txt; do
  cp "${REPO}/packaging/windows/launchers/${f}" "${STAGE}/"
done

# mingw builds may link libgcc/libwinpthread dynamically depending on the distro toolchain.
if [[ "${TOOLCHAIN}" == gnu ]]; then
  for dll in libgcc_s_seh-1.dll libwinpthread-1.dll libstdc++-6.dll; do
    if x86_64-w64-mingw32-objdump -p "${EXE}" | grep -qi "DLL Name: ${dll}"; then
      src="$(x86_64-w64-mingw32-gcc -print-file-name="${dll}")"
      [[ -f "${src}" ]] || src="$(find /usr/x86_64-w64-mingw32 -name "${dll}" -print -quit)"
      [[ -f "${src}" ]] && cp "${src}" "${STAGE}/" || die "exe needs ${dll} but it was not found"
    fi
  done
fi

GPU_BACKEND="none (mock S2 only)"
if [[ -n "${LLAMA_DIR}" ]]; then
  for f in llama.dll ggml.dll ggml-base.dll saltmere_llama.dll; do
    [[ -f "${LLAMA_DIR}/${f}" ]] || die "--llama-dir is missing ${f}"
  done
  cp "${LLAMA_DIR}"/*.dll "${STAGE}/llama/"
  GPU_BACKEND=""
  for b in cuda vulkan; do
    [[ -f "${LLAMA_DIR}/ggml-${b}.dll" ]] && GPU_BACKEND="${GPU_BACKEND:+${GPU_BACKEND}+}${b}"
  done
  GPU_BACKEND="${GPU_BACKEND:-cpu}"
else
  log "WARNING: no --llama-dir; Play.bat will fall back to the mock brain"
  rmdir "${STAGE}/llama"
fi

MODEL_LINE="not bundled (live S2 falls back to mock unless --model PATH is given)"
if [[ "${WITH_MODEL}" == 1 ]]; then
  [[ -f "${GGUF}" ]] || die "GGUF not found: ${GGUF}"
  log "bundling S2 model ($(du -h "${GGUF}" | cut -f1))"
  # s2_worker searches game/assets/runtime/s2_dpo_v4_cal_q4km.gguf by default.
  cp --reflink=auto "${GGUF}" "${STAGE}/game/assets/runtime/s2_dpo_v4_cal_q4km.gguf"
  MODEL_LINE="$(basename "${GGUF}") sha256=$(sha256sum "${GGUF}" | cut -c1-16)"
fi

cat > "${STAGE}/BUILD_INFO.txt" <<EOF
SALTMERE: CURFEW BELL - Windows test build
version     : ${VERSION}
built       : $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -sr)
target      : ${TARGET} (${TOOLCHAIN})
gpu backend : ${GPU_BACKEND}
s2 model    : ${MODEL_LINE}
s1          : s1_v3_bridged.bin (default v2 contract)$( [[ -f "${STAGE}/game/assets/runtime/s1_winner_v3.onnx" ]] && echo ", s1_winner_v3.onnx (--s1-version v3)")
EOF
sed -i 's/$/\r/' "${STAGE}/BUILD_INFO.txt"
(cd "${STAGE}" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)

# ---------------------------------------------------------------- zip
if [[ "${NO_ZIP}" == 0 ]]; then
  ZIP="${OUT_DIR}/${NAME}.zip"
  rm -f "${ZIP}"
  log "zipping ${ZIP}"
  # GGUF is already quantized; store it uncompressed so zipping/unzipping 2.5 GB stays fast.
  (cd "${OUT_DIR}" && zip -q -r -n .gguf "${ZIP}" "${NAME}")
  log "done: ${ZIP} ($(du -h "${ZIP}" | cut -f1))"
else
  log "done: ${STAGE}"
fi
