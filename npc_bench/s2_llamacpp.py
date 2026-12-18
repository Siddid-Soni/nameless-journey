"""Native llama.cpp C-API runtime for SALTMERE System-2 inference.

Wraps ``npc_bench/_saltmere_llama.so`` (compiled from ``_llama_bridge.cpp`` against ``libllama.so``)
to provide:
  * CUDA GGUF (Q4_K_M) inference at ~95-120 tok/s with ~0 MB PyTorch CUDA overhead
  * Exact ``PersonaBank`` residual steering via ``llama_set_adapter_cvec`` (layers 16..25, 0-based)
  * Zero-copy KV prefix sharing for unsteered ``L0+L1(+L2)`` prompts across all NPCs
  * Simultaneous ``2560-d`` final-layer ``h_t`` extraction via ``llama_get_embeddings_ith``
  * Fast C++ XGrammar token-bitmask masking + repetition penalty + top-p sampling
  * Incremental UTF-8 live ``"say"`` token streaming for direct player chat
"""
from __future__ import annotations

import codecs
from collections import OrderedDict
import ctypes
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .persona_bank import CANON_STYLES, PersonaBank, friction_coefficient

REPO_ROOT = Path(__file__).resolve().parents[1]
_BRIDGE_CPP = Path(__file__).resolve().parent / "_llama_bridge.cpp"
_BRIDGE_SO = Path(__file__).resolve().parent / "_saltmere_llama.so"


def find_llama_lib_dir(repo_root: Optional[Path] = None) -> Path:
    """Locate the directory containing ``libllama.so`` and ``libggml-cuda.so``."""
    root = repo_root or REPO_ROOT
    env_dir = os.environ.get("SALTMERE_LLAMA_LIB_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    tp = root / "third_party" / "llama_cpp"
    for cand in (tp / "llama-b13331", tp / "build" / "bin", tp):
        if (cand / "libllama.so").exists() or (cand / "libllama.so.1").exists():
            return cand
    if tp.is_dir():
        for p in tp.rglob("libllama.so"):
            return p.parent
    raise FileNotFoundError(f"libllama.so not found under {tp} (set SALTMERE_LLAMA_LIB_DIR to override)")


def ensure_bridge_so(repo_root: Optional[Path] = None) -> tuple[Path, Path]:
    """Return ``(bridge_so_path, llama_lib_dir)``, compiling ``_saltmere_llama.so`` if missing or stale."""
    root = repo_root or REPO_ROOT
    lib_dir = find_llama_lib_dir(root)
    inc_dir = root / "third_party" / "llama_cpp" / "include"
    needs_build = (not _BRIDGE_SO.is_file()) or (
        _BRIDGE_CPP.is_file() and _BRIDGE_CPP.stat().st_mtime > _BRIDGE_SO.stat().st_mtime
    )
    if needs_build:
        if not _BRIDGE_CPP.is_file():
            raise FileNotFoundError(f"Missing C++ bridge source: {_BRIDGE_CPP}")
        if not (inc_dir / "llama.h").is_file():
            raise FileNotFoundError(f"Missing llama.h header under {inc_dir}")
        rel_rpath = os.path.relpath(lib_dir, _BRIDGE_SO.parent)
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            str(inc_dir),
            str(_BRIDGE_CPP),
            "-L",
            str(lib_dir),
            f"-Wl,-rpath,$ORIGIN/{rel_rpath}",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-o",
            str(_BRIDGE_SO),
        ]
        subprocess.run(cmd, check=True)
    return _BRIDGE_SO, lib_dir


_LIB_LOCK = threading.Lock()
_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_LIB_DIR: Optional[Path] = None


def _load_bridge_lib() -> tuple[ctypes.CDLL, Path]:
    global _CACHED_LIB, _CACHED_LIB_DIR
    with _LIB_LOCK:
        if _CACHED_LIB is not None and _CACHED_LIB_DIR is not None:
            return _CACHED_LIB, _CACHED_LIB_DIR
        so_path, lib_dir = ensure_bridge_so()
        # Preload libggml-base / libggml / libllama with RTLD_GLOBAL so ggml CUDA plugins resolve symbols cleanly.
        for dep in ("libggml-base.so", "libggml.so", "libllama.so"):
            dep_p = lib_dir / dep
            if dep_p.exists():
                ctypes.CDLL(str(dep_p), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(so_path))
        _bind_signatures(lib)
        lib.sl_set_log_level(4)  # GGML_LOG_LEVEL_ERROR
        lib.sl_backend_init(str(lib_dir).encode("utf-8"))
        _CACHED_LIB = lib
        _CACHED_LIB_DIR = lib_dir
        return lib, lib_dir


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float
    c_size_t = ctypes.c_size_t
    c_float_p = ctypes.POINTER(c_float)
    c_int32_p = ctypes.POINTER(c_int32)

    lib.sl_set_log_level.argtypes = [c_int32]
    lib.sl_set_log_level.restype = None

    lib.sl_backend_init.argtypes = [c_char_p]
    lib.sl_backend_init.restype = c_int32

    lib.sl_create.argtypes = [c_char_p, c_int32, c_uint32, c_uint32, c_uint32, c_int32, c_int32, c_int32, c_uint64]
    lib.sl_create.restype = c_void_p

    lib.sl_destroy.argtypes = [c_void_p]
    lib.sl_destroy.restype = None

    lib.sl_n_embd.argtypes = [c_void_p]
    lib.sl_n_embd.restype = c_int32

    lib.sl_n_layer.argtypes = [c_void_p]
    lib.sl_n_layer.restype = c_int32

    lib.sl_n_vocab.argtypes = [c_void_p]
    lib.sl_n_vocab.restype = c_int32

    lib.sl_n_ctx.argtypes = [c_void_p]
    lib.sl_n_ctx.restype = c_uint32

    lib.sl_set_seed.argtypes = [c_void_p, c_uint64]
    lib.sl_set_seed.restype = None

    lib.sl_set_embeddings.argtypes = [c_void_p, c_int32]
    lib.sl_set_embeddings.restype = None

    lib.sl_set_cvec.argtypes = [c_void_p, c_float_p, c_size_t, c_int32, c_int32]
    lib.sl_set_cvec.restype = c_int32

    lib.sl_kv_clear.argtypes = [c_void_p]
    lib.sl_kv_clear.restype = None

    lib.sl_kv_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
    lib.sl_kv_seq_rm.restype = c_int32

    lib.sl_kv_seq_cp.argtypes = [c_void_p, c_int32, c_int32, c_int32, c_int32]
    lib.sl_kv_seq_cp.restype = None

    lib.sl_kv_seq_pos_max.argtypes = [c_void_p, c_int32]
    lib.sl_kv_seq_pos_max.restype = c_int32

    lib.sl_eval_tokens.argtypes = [c_void_p, c_int32_p, c_int32, c_int32, c_int32, c_int32]
    lib.sl_eval_tokens.restype = c_int32

    lib.sl_copy_embd.argtypes = [c_void_p, c_float_p]
    lib.sl_copy_embd.restype = c_int32

    lib.sl_copy_logits.argtypes = [c_void_p, c_float_p]
    lib.sl_copy_logits.restype = c_int32

    lib.sl_sample_step.argtypes = [c_void_p, c_int32_p, c_int32, c_int32_p, c_int32, c_float, c_float, c_float]
    lib.sl_sample_step.restype = c_int32

    lib.sl_tokenize.argtypes = [c_void_p, c_char_p, c_int32, c_int32, c_int32, c_int32_p, c_int32]
    lib.sl_tokenize.restype = c_int32

    lib.sl_token_to_piece.argtypes = [c_void_p, c_int32, c_char_p, c_int32, c_int32]
    lib.sl_token_to_piece.restype = c_int32

    lib.sl_is_eog.argtypes = [c_void_p, c_int32]
    lib.sl_is_eog.restype = c_int32

    lib.sl_eos_token.argtypes = [c_void_p]
    lib.sl_eos_token.restype = c_int32


def build_cvec_buffer(
    bank: PersonaBank,
    n_layer: int,
    speech_style: Optional[str],
    *,
    friction: float = 0.0,
    warmth: float = 0.0,
    style_alpha: float = 0.5,
    affect_alpha: float = 0.0,
    base_alpha: Optional[float] = None,
) -> tuple[Optional[np.ndarray], int, int]:
    """Pack ``PersonaBank.residual_delta`` into llama.cpp's ``[(n_layer - 1) * n_embd]`` float32 layout.

    In llama.cpp ``llama_set_adapter_cvec(ctx, data, len, n_embd, il_start, il_end)``:
      * ``il`` is 0-based (matching HuggingFace ``model.layers[il]``), applied right after layer ``il``'s residual add.
      * ``tensors[il]`` reads from ``data[(il - 1) * n_embd : il * n_embd]`` for ``il = 1 .. n_layer - 1``.
      * Layer 0 cannot carry a control vector (``il >= 1``).
    """
    deltas = bank.residual_delta(
        speech_style,
        friction=friction,
        warmth=warmth,
        style_alpha=style_alpha,
        affect_alpha=affect_alpha,
        base_alpha=base_alpha,
    )
    active_layers = [l for l, d in deltas.items() if l >= 1 and l < n_layer and float(d.abs().max()) > 0.0]
    if not active_layers:
        return None, -1, -1

    il_start = min(active_layers)
    il_end = max(active_layers)
    n_embd = int(bank.hidden_size)
    buf = np.zeros((n_layer - 1, n_embd), dtype=np.float32)
    for l in active_layers:
        buf[l - 1] = deltas[l].detach().cpu().numpy().astype(np.float32, copy=False)
    return np.ascontiguousarray(buf.reshape(-1)), int(il_start), int(il_end)


def discover_tokenizer_dir(gguf_path: str | Path) -> Optional[Path]:
    """Find a sibling HuggingFace tokenizer directory near ``gguf_path`` (for chat_template + XGrammar)."""
    p = Path(gguf_path).resolve()
    parent = p.parent
    # 1. Exact stem match without quant suffix, e.g. s2_dpo_v4_cal_q4km.gguf -> s2_dpo_v4_cal_nf4/
    stem = p.stem
    for suf in ("_q4km", "_q4_k_m", "_q5km", "_q8_0", "_f16", "_bf16"):
        if stem.lower().endswith(suf):
            base = stem[: -len(suf)]
            for cand_name in (base, f"{base}_nf4", f"{base}_bf16"):
                cand = parent / cand_name
                if (cand / "tokenizer.json").is_file():
                    return cand
    # 2. Tokenizer right next to the gguf
    if (parent / "tokenizer.json").is_file():
        return parent
    # 3. Any immediate child directory containing tokenizer.json
    for child in sorted(parent.iterdir()):
        if child.is_dir() and (child / "tokenizer.json").is_file():
            return child
    return None


class SaltmereLlamaRuntime:
    """Thread-safe llama.cpp C-API runtime owning one CUDA model + context + KV prefix cache."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_gpu_layers: int = 999,
        n_ctx: int = 3072,
        n_batch: int = 1024,
        max_prefix_slots: int = 1,
        n_threads: Optional[int] = None,
        flash_attn: int = 1,
        kv_q8: bool = False,
        seed: int = 42,
        tokenizer_path: Optional[str | Path] = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        self._lib, self._lib_dir = _load_bridge_lib()
        self._lock = threading.RLock()
        self.use_prefix_cache = int(max_prefix_slots) > 0
        self.max_prefix_slots = 1 if self.use_prefix_cache else 0
        n_seq_max = 2 if self.use_prefix_cache else 1
        threads = int(n_threads) if n_threads is not None else max(4, min(8, (os.cpu_count() or 8) // 2))

        handle = self._lib.sl_create(
            str(self.model_path).encode("utf-8"),
            int(n_gpu_layers),
            int(n_ctx),
            int(n_batch),
            int(n_seq_max),
            threads,
            int(flash_attn),
            int(bool(kv_q8)),
            int(seed),
        )
        if not handle:
            raise RuntimeError(f"llama.cpp failed to load GGUF model: {self.model_path}")
        self._handle: Optional[int] = int(handle)
        self.n_embd: int = int(self._lib.sl_n_embd(self._handle))
        self.n_layer: int = int(self._lib.sl_n_layer(self._handle))
        self.n_vocab: int = int(self._lib.sl_n_vocab(self._handle))
        self.n_ctx: int = int(self._lib.sl_n_ctx(self._handle))
        self.eos_token_id: int = int(self._lib.sl_eos_token(self._handle))

        # LCP KV prefix cache on seq_id=1 (zero-copy shared into working seq_id=0).
        # Because L0+L1 is shared across all 16 NPCs and only L2 differs by archetype, trimming from the
        # longest common prefix keeps L0+L1 permanently hot while fitting in a single compact n_ctx=3072 KV pool!
        self._cached_prefix_ids: list[int] = []

        # Reusable buffers
        self._embd_buf = np.empty(self.n_embd, dtype=np.float32)
        self._piece_buf = ctypes.create_string_buffer(256)
        self._piece_bytes_cache: dict[int, bytes] = {}
        self._eog_cache: dict[int, bool] = {}

        # PersonaBank precomputed cvec cache: (style, style_alpha, base_alpha) -> (buf, il_start, il_end)
        self._cvec_cache: dict[tuple[Any, ...], tuple[Optional[np.ndarray], int, int]] = {}
        self._cvec_active: bool = False
        self._active_cvec_ref: Optional[np.ndarray] = None  # keep numpy buffer alive during apply
        self._active_cvec_key: Any = None

        # Optional sibling HF tokenizer (CPU-only, 0 VRAM) for exact chat_template + XGrammar TokenizerInfo.
        self.hf_tokenizer: Any = None
        tok_dir = Path(tokenizer_path) if tokenizer_path else discover_tokenizer_dir(self.model_path)
        if tok_dir is not None and tok_dir.is_dir():
            try:
                from transformers import AutoTokenizer
                self.hf_tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
            except ImportError:
                self.hf_tokenizer = None

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._lib.sl_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def set_seed(self, seed: int) -> None:
        with self._lock:
            if self._handle is not None:
                self._lib.sl_set_seed(self._handle, int(seed))

    def clear_prefix_cache(self) -> None:
        with self._lock:
            if self._handle is None:
                return
            self._lib.sl_kv_clear(self._handle)
            self._cached_prefix_ids.clear()

    # ------------------------------------------------------------ tokenization
    def tokenize(self, text: str, *, add_special: bool = False, parse_special: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(64, len(raw) + 16)
        arr = (ctypes.c_int32 * cap)()
        n = int(self._lib.sl_tokenize(self._handle, raw, len(raw), int(add_special), int(parse_special), arr, cap))
        if n < 0:
            cap = -n + 4
            arr = (ctypes.c_int32 * cap)()
            n = int(self._lib.sl_tokenize(self._handle, raw, len(raw), int(add_special), int(parse_special), arr, cap))
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed with code {n}")
        return [int(arr[i]) for i in range(n)]

    def token_to_piece_bytes(self, tok_id: int, *, special: bool = False) -> bytes:
        if not special:
            hit = self._piece_bytes_cache.get(tok_id)
            if hit is not None:
                return hit
        n = int(self._lib.sl_token_to_piece(self._handle, int(tok_id), self._piece_buf, len(self._piece_buf), int(special)))
        if n < 0:
            big = ctypes.create_string_buffer(-n + 4)
            n = int(self._lib.sl_token_to_piece(self._handle, int(tok_id), big, len(big), int(special)))
            out = big.raw[: max(0, n)]
        else:
            out = self._piece_buf.raw[:n]
        if not special:
            self._piece_bytes_cache[tok_id] = out
        return out

    def is_eog(self, tok_id: int) -> bool:
        hit = self._eog_cache.get(tok_id)
        if hit is not None:
            return hit
        val = bool(self._lib.sl_is_eog(self._handle, int(tok_id)))
        self._eog_cache[tok_id] = val
        return val

    # ------------------------------------------------------------ PersonaBank cvec
    def precompute_persona_styles(
        self,
        bank: PersonaBank,
        *,
        style_alpha: float = 0.5,
        base_alpha: Optional[float] = None,
    ) -> None:
        if bank.hidden_size != self.n_embd:
            raise ValueError(f"PersonaBank hidden_size={bank.hidden_size} != GGUF n_embd={self.n_embd}")
        b_alpha = bank.base_alpha if base_alpha is None else float(base_alpha)
        for style in CANON_STYLES:
            key = (id(bank), style, float(style_alpha), b_alpha)
            if key not in self._cvec_cache:
                self._cvec_cache[key] = build_cvec_buffer(
                    bank,
                    self.n_layer,
                    style,
                    style_alpha=float(style_alpha),
                    affect_alpha=0.0,
                    base_alpha=b_alpha,
                )

    def apply_persona(
        self,
        bank: PersonaBank,
        ctx: Optional[Mapping[str, Any]],
        *,
        style_alpha: float = 0.5,
        affect_alpha: float = 0.0,
    ) -> dict[str, Any]:
        """Apply PersonaBank residual control vector to the llama.cpp context."""
        if ctx is None:
            self.clear_persona()
            return {}
        raw_style = ctx.get("speech_style")
        style = raw_style if raw_style in CANON_STYLES else None
        stress = float(ctx.get("stress", 0.0))
        patience = float(ctx.get("patience", 1.0))
        polarity = int(ctx.get("polarity", 1))
        friction = friction_coefficient(stress, patience)
        warmth = float((polarity > 0) - (polarity < 0))

        info = {
            "speech_style": style,
            "stress": stress,
            "patience": patience,
            "polarity": polarity,
            "friction": friction,
            "warmth": warmth,
            "style_alpha": float(style_alpha),
            "affect_alpha": float(affect_alpha),
            "mode": "residual",
        }

        if affect_alpha == 0.0:
            key: Any = (id(bank), style, float(style_alpha), float(bank.base_alpha))
            cached = self._cvec_cache.get(key)
            if cached is None:
                cached = build_cvec_buffer(
                    bank,
                    self.n_layer,
                    style,
                    style_alpha=float(style_alpha),
                    affect_alpha=0.0,
                )
                self._cvec_cache[key] = cached
            buf, il_start, il_end = cached
            if self._cvec_active and self._active_cvec_key == key:
                return info
        else:
            key = None
            buf, il_start, il_end = build_cvec_buffer(
                bank,
                self.n_layer,
                style,
                friction=friction,
                warmth=warmth,
                style_alpha=float(style_alpha),
                affect_alpha=float(affect_alpha),
            )

        if buf is None or il_start < 1:
            self.clear_persona()
            return info

        self._active_cvec_ref = buf
        self._active_cvec_key = key
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(self._lib.sl_set_cvec(self._handle, ptr, buf.size, il_start, il_end))
        if rc != 0:
            raise RuntimeError(f"llama_set_adapter_cvec failed with code {rc}")
        self._cvec_active = True
        return info

    def clear_persona(self) -> None:
        if self._handle is None:
            return
        if self._cvec_active:
            null_ptr = ctypes.POINTER(ctypes.c_float)()
            self._lib.sl_set_cvec(self._handle, null_ptr, 0, -1, -1)
            self._cvec_active = False
            self._active_cvec_ref = None
            self._active_cvec_key = None

    # ------------------------------------------------------------ low-level eval
    def eval_tokens(
        self,
        tokens: Sequence[int],
        *,
        pos_start: int = 0,
        seq_id: int = 0,
        want_output: bool = True,
    ) -> None:
        arr = np.asarray(tokens, dtype=np.int32)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = int(self._lib.sl_eval_tokens(self._handle, ptr, int(arr.size), int(pos_start), int(seq_id), int(want_output)))
        if rc != 0:
            raise RuntimeError(f"llama_process(decode) failed with code {rc} (n_tokens={arr.size}, pos={pos_start}, seq={seq_id})")

    def copy_embd(self) -> np.ndarray:
        out = np.empty(self.n_embd, dtype=np.float32)
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(self._lib.sl_copy_embd(self._handle, ptr))
        if rc != 0:
            raise RuntimeError(f"llama_get_embeddings_ith failed with code {rc}")
        return out

    def copy_logits(self) -> np.ndarray:
        out = np.empty(self.n_vocab, dtype=np.float32)
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(self._lib.sl_copy_logits(self._handle, ptr))
        if rc != 0:
            raise RuntimeError(f"llama_get_logits_ith failed with code {rc}")
        return out

    def _copy_embd_into(self, dst: np.ndarray) -> bool:
        ptr = dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        return int(self._lib.sl_copy_embd(self._handle, ptr)) == 0

    # ------------------------------------------------------------ prefix KV cache
    def _prepare_prefix(
        self,
        prefix_ids: Sequence[int],
        total_needed: int,
        stats: Optional[Any] = None,
    ) -> bool:
        """Populate working ``seq_id=0`` with unsteered KV for ``prefix_ids`` via LCP reuse on ``seq_id=1``."""
        if not self.use_prefix_cache or len(prefix_ids) < 16 or total_needed > self.n_ctx - 8:
            return False

        # Clear working slot 0 (frees only cells exclusive to seq_id=0; seq_id=1 stays intact).
        self._lib.sl_kv_seq_rm(self._handle, 0, -1, -1)

        plen = len(prefix_ids)
        cached = self._cached_prefix_ids
        n_min = min(len(cached), plen)
        common = 0
        while common < n_min and cached[common] == prefix_ids[common]:
            common += 1

        if common == plen and len(cached) == plen:
            # Exact L0+L1+L2 hit: zero-copy into seq_id=0, no persona reset needed!
            self._lib.sl_kv_seq_cp(self._handle, 1, 0, 0, plen)
            if stats is not None:
                stats.prefix_cache_hits += 1
                stats.prefill_tokens_saved += plen
            return True

        # Partial (L0+L1) or full miss: strictly unsteered prefill of only the non-matching suffix!
        self.clear_persona()
        if common < len(cached):
            self._lib.sl_kv_seq_rm(self._handle, 1, common, -1)
        if common < plen:
            self.eval_tokens(prefix_ids[common:], pos_start=common, seq_id=1, want_output=False)
        self._cached_prefix_ids = list(prefix_ids)
        self._lib.sl_kv_seq_cp(self._handle, 1, 0, 0, plen)

        if stats is not None:
            if common >= 16:
                stats.prefix_cache_hits += 1
                stats.prefill_tokens_saved += common
            else:
                stats.prefix_cache_misses += 1
        return True

    # ------------------------------------------------------------ full decode
    def generate_one(
        self,
        full_ids: list[int],
        *,
        plen: int = 0,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        stop_str: str = "<|eos|>",
        return_latent: bool = True,
        matcher: Any = None,
        bitmask: Any = None,
        persona_bank: Optional[PersonaBank] = None,
        persona_ctx: Optional[Mapping[str, Any]] = None,
        style_alpha: float = 0.0,
        affect_alpha: float = 0.0,
        say_tracker: Any = None,
        say_cb: Optional[Callable[[str, str], None]] = None,
        npc_tag: str = "npc",
        stats: Optional[Any] = None,
    ) -> tuple[str, Optional[np.ndarray], dict[str, Any]]:
        """Run one prefix-cached, PersonaBank-steered, grammar-constrained decode with 2560-d ``h_t`` extraction."""
        with self._lock:
            if self._handle is None:
                raise RuntimeError("SaltmereLlamaRuntime has been closed")

            total_needed = len(full_ids) + max_new_tokens + 8
            if total_needed > self.n_ctx:
                # Never overflow n_ctx; clear cached prefixes if needed and trim max_new_tokens if extreme.
                self.clear_prefix_cache()
                if len(full_ids) >= self.n_ctx - 8:
                    raise RuntimeError(f"Prompt length {len(full_ids)} exceeds n_ctx={self.n_ctx}")
                max_new_tokens = max(8, self.n_ctx - len(full_ids) - 4)

            persona_info: dict[str, Any] = {}
            try:
                use_prefix = plen >= 16 and plen < len(full_ids) and self.max_prefix_slots > 0
                cached_ok = self._prepare_prefix(full_ids[:plen], total_needed, stats=stats) if use_prefix else False
                if not cached_ok:
                    self._lib.sl_kv_seq_rm(self._handle, 0, -1, -1)
                    if not use_prefix and stats is not None and self.max_prefix_slots > 0:
                        stats.prefix_cache_misses += 1

                # Apply PersonaBank strictly AFTER prefix replay and BEFORE L3 tail + decode!
                if persona_bank is not None and persona_ctx is not None and (style_alpha != 0.0 or affect_alpha != 0.0):
                    persona_info = self.apply_persona(
                        persona_bank,
                        persona_ctx,
                        style_alpha=style_alpha,
                        affect_alpha=affect_alpha,
                    )
                else:
                    self.clear_persona()

                if cached_ok:
                    self.eval_tokens(full_ids[plen:], pos_start=plen, seq_id=0, want_output=True)
                else:
                    self.eval_tokens(full_ids, pos_start=0, seq_id=0, want_output=True)

                h_sum = np.zeros(self.n_embd, dtype=np.float32) if return_latent else None
                h_count = 0
                in_header = True
                h_prompt_fallback: Optional[np.ndarray] = None
                if return_latent:
                    if self._copy_embd_into(self._embd_buf):
                        h_prompt_fallback = self._embd_buf.copy()

                gen_ids: list[int] = []
                gen_arr = (ctypes.c_int32 * max(1, max_new_tokens))()
                one_tok = (ctypes.c_int32 * 1)()
                null_mask = ctypes.POINTER(ctypes.c_int32)()

                def sample_next() -> tuple[int, bool]:
                    if matcher is not None and bitmask is not None:
                        matcher.fill_next_token_bitmask(bitmask)
                        b_ptr = ctypes.cast(bitmask.data_ptr(), ctypes.POINTER(ctypes.c_int32))
                        b_words = int(bitmask.numel())
                    else:
                        b_ptr = null_mask
                        b_words = 0
                    tid = int(
                        self._lib.sl_sample_step(
                            self._handle,
                            b_ptr,
                            b_words,
                            gen_arr,
                            len(gen_ids),
                            float(temperature),
                            float(top_p),
                            float(repetition_penalty),
                        )
                    )
                    gstop = False
                    if matcher is not None:
                        gstop = (not matcher.accept_token(tid)) or matcher.is_terminated()
                    return tid, gstop

                tok_id, grammar_stop = sample_next()
                text_so_far = ""
                raw_chunks: list[bytes] = []
                utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                cur_pos = len(full_ids)

                for _ in range(max_new_tokens):
                    if tok_id < 0 or self.is_eog(tok_id):
                        break
                    if grammar_stop:
                        break
                    gen_arr[len(gen_ids)] = tok_id
                    gen_ids.append(tok_id)
                    pbytes = self.token_to_piece_bytes(tok_id, special=False)
                    raw_chunks.append(pbytes)
                    piece = utf8_dec.decode(pbytes, final=False)
                    if piece:
                        text_so_far += piece
                        if say_tracker is not None and say_cb is not None:
                            delta = say_tracker.feed(piece)
                            if delta:
                                say_cb(npc_tag, delta)
                    if stop_str and stop_str in text_so_far:
                        break
                    if len(gen_ids) >= max_new_tokens:
                        break

                    if return_latent and in_header and '"say"' in text_so_far:
                        in_header = False

                    one_tok[0] = tok_id
                    rc = int(self._lib.sl_eval_tokens(self._handle, one_tok, 1, cur_pos, 0, 1))
                    if rc != 0:
                        raise RuntimeError(f"llama_process(step) failed with code {rc} at pos={cur_pos}")
                    cur_pos += 1

                    if return_latent and in_header and h_sum is not None:
                        if self._copy_embd_into(self._embd_buf):
                            h_sum += self._embd_buf
                            h_count += 1

                    tok_id, grammar_stop = sample_next()

                tail_piece = utf8_dec.decode(b"", final=True)
                if tail_piece:
                    text_so_far += tail_piece
                    if say_tracker is not None and say_cb is not None:
                        delta = say_tracker.feed(tail_piece)
                        if delta:
                            say_cb(npc_tag, delta)

                latent_vec: Optional[np.ndarray] = None
                if return_latent:
                    if h_sum is not None and h_count > 0:
                        latent_vec = (h_sum / float(h_count)).astype(np.float32, copy=False)
                    elif h_prompt_fallback is not None:
                        latent_vec = h_prompt_fallback.astype(np.float32, copy=False)
                    else:
                        latent_vec = np.zeros(self.n_embd, dtype=np.float32)

                decoded = b"".join(raw_chunks).decode("utf-8", errors="replace")
                return decoded, latent_vec, persona_info
            finally:
                self._lib.sl_kv_seq_rm(self._handle, 0, -1, -1)
