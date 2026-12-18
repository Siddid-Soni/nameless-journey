#!/usr/bin/env bash
# Upload the shipping System-2 GGUF to a public Hugging Face model repo and pin the installer to it.
#
#   scripts/upload_model_hf.sh <hf-user>/<repo-name>        # e.g. scripts/upload_model_hf.sh alice/nameless-journey-s2
#
# Needs a Hugging Face write token: run `uvx --from huggingface_hub hf auth login` once (or export HF_TOKEN).
# Steps: create the repo (public) -> upload the GGUF + model card -> read the commit sha -> rewrite the
# S2Url line in packaging/windows/installer/models.iss.inc to .../resolve/<sha>/<file>, so installers stay
# pinned to this exact upload even if the repo changes later. Commit models.iss.inc afterwards.
set -euo pipefail

REPO_ID="${1:?usage: $0 <hf-user>/<repo-name>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF="${S2_GGUF:-${ROOT}/checkpoints/exp_s2_rpg_v1/qwen35_4b_rpg_dpo_cal065_q4km.gguf}"
CARD="${ROOT}/packaging/windows/installer/MODEL_CARD.md"
INC="${ROOT}/packaging/windows/installer/models.iss.inc"
NAME="$(basename "${GGUF}")"
HF=(uvx --from "huggingface_hub[hf_xet]" hf)

[[ -f "${GGUF}" ]] || { echo "GGUF not found: ${GGUF}" >&2; exit 1; }
want="$(sed -n 's/^#define S2Sha256 "\(.*\)"/\1/p' "${INC}")"
echo "[upload] hashing ${NAME} ..."
have="$(sha256sum "${GGUF}" | cut -d' ' -f1)"
if [[ "${have}" != "${want}" ]]; then
  echo "[upload] ${NAME} sha256 ${have} != S2Sha256 in models.iss.inc (${want})." >&2
  echo "         If you retrained on purpose, update S2Sha256 there first." >&2
  exit 1
fi

"${HF[@]}" auth whoami >/dev/null || { echo "Log in first: ${HF[*]} auth login" >&2; exit 1; }
echo "[upload] creating ${REPO_ID} (public; no-op if it exists)"
"${HF[@]}" repos create "${REPO_ID}" --repo-type model --public --exist-ok
echo "[upload] uploading model card + ${NAME} ($(du -h "${GGUF}" | cut -f1))"
"${HF[@]}" upload "${REPO_ID}" "${CARD}" README.md --repo-type model --commit-message "Model card"
"${HF[@]}" upload "${REPO_ID}" "${GGUF}" "${NAME}" --repo-type model --commit-message "Upload ${NAME}"

SHA="$(uvx --from huggingface_hub python -c "import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1]).sha)" "${REPO_ID}")"
URL="https://huggingface.co/${REPO_ID}/resolve/${SHA}/${NAME}"
echo "[upload] checking ${URL}"
curl -fsIL "${URL}" -o /dev/null || { echo "URL does not resolve yet: ${URL}" >&2; exit 1; }
sed -i "s|^#define S2Url \".*\"|#define S2Url \"${URL}\"|" "${INC}"
echo "[upload] done. models.iss.inc now pins ${URL}"
echo "         Commit packaging/windows/installer/models.iss.inc, then tag a release (git tag v0.1.0 && git push origin v0.1.0)."
