; Dialogue models downloaded by the installer. Pinned to exact Hugging Face commits and checked by
; SHA256, so an old installer keeps working after a new model is uploaded.
; scripts/upload_model_hf.sh rewrites the S2* lines after uploading.

; System 2: Neon's Phase-7 champion (Qwen3.5-4B RPG DPO, LoRA lambda = 0.65, Q4_K_M).
#define S2File "qwen35_4b_rpg_dpo_cal065_q4km.gguf"
#define S2Sha256 "e3405542f0a631c67ee707269e5ae286f1a13fcaf31bfcd97a75476403fe2018"
#define S2Url "https://huggingface.co/siddid-soni/nameless-journey-s2/resolve/6adbe1265fd881a089c2bae6753ed32d8ee500ee/qwen35_4b_rpg_dpo_cal065_q4km.gguf"

; DFlash speculative-decoding draft, downloaded from its author's repo (pinned commit).
#define DraftFile "qwen35-4b-dflash-Q4_K_M.gguf"
#define DraftSha256 "83586a63eab58b4ef9dd1d72de667738fcedb289e97d98d01d8df66f23df610f"
#define DraftUrl "https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF/resolve/a79bafa7f383f8627f925250f547fe1ebbc43ff6/qwen35-4b-dflash-Q4_K_M.gguf"
