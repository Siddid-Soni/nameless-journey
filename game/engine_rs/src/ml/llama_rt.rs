//! Direct Rust FFI runtime over `_saltmere_llama.so` (llama.cpp CUDA + GBNF + PersonaBank cvec + LCP KV cache + h_t).
//!
//! Zero Python, zero HuggingFace `AutoTokenizer`, zero XGrammar:
//! - Uses `libc::dlopen` with `RTLD_GLOBAL` preload for `libggml-base.so`, `libggml.so`, `libllama.so`
//! - Applies ChatML prompt formatting directly (`<|im_start|>...<|im_end|>`)
//! - Tokenizes via GGUF's embedded `llama_tokenize(..., parse_special=true)`
//! - Enforces exact canon JSON schema (pruned per `legal_game_actions`) via `llama_sampler_init_grammar` (GBNF)
//! - Streams `"say"` deltas incrementally via `SayStreamTracker`
//! - Extracts the 2560-d final-layer header hidden state `h_t` for the S1 `LatentBridge`

use crate::ml::persona_bank::{CANON_STYLES, PersonaBank, PersonaContext, friction_coefficient};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub const PLAYER_TARGET_CMDS: &[&str] = &[
    "open_trade",
    "refuse_service",
    "give_reward",
    "accept_bribe",
    "shove_or_brawl",
    "aim_warning",
    "attack_lethal",
];

// ---------------------------------------------------------------------------
// FFI table for `_saltmere_llama.so`
// ---------------------------------------------------------------------------
#[allow(non_snake_case)]
struct LlamaLib {
    _handle: *mut c_void,
    sl_set_log_level: unsafe extern "C" fn(i32),
    sl_backend_init: unsafe extern "C" fn(*const c_char) -> i32,
    sl_create: unsafe extern "C" fn(
        *const c_char,
        i32,
        u32,
        u32,
        u32,
        i32,
        i32,
        i32,
        u64,
    ) -> *mut c_void,
    sl_destroy: unsafe extern "C" fn(*mut c_void),
    sl_n_embd: unsafe extern "C" fn(*mut c_void) -> i32,
    sl_n_layer: unsafe extern "C" fn(*mut c_void) -> i32,
    _sl_n_vocab: unsafe extern "C" fn(*mut c_void) -> i32,
    sl_n_ctx: unsafe extern "C" fn(*mut c_void) -> u32,
    sl_set_seed: unsafe extern "C" fn(*mut c_void, u64),
    sl_set_cvec: unsafe extern "C" fn(*mut c_void, *const c_float, usize, i32, i32) -> i32,
    sl_kv_clear: unsafe extern "C" fn(*mut c_void),
    sl_kv_seq_rm: unsafe extern "C" fn(*mut c_void, i32, i32, i32) -> i32,
    sl_kv_seq_cp: unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32),
    sl_eval_tokens: unsafe extern "C" fn(*mut c_void, *const i32, i32, i32, i32, i32) -> i32,
    sl_copy_embd: unsafe extern "C" fn(*mut c_void, *mut c_float) -> i32,
    sl_tokenize: unsafe extern "C" fn(*mut c_void, *const c_char, i32, i32, i32, *mut i32, i32) -> i32,
    sl_token_to_piece: unsafe extern "C" fn(*mut c_void, i32, *mut c_char, i32, i32) -> i32,
    sl_is_eog: unsafe extern "C" fn(*mut c_void, i32) -> i32,
    sl_grammar_create: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void,
    sl_grammar_free: unsafe extern "C" fn(*mut c_void),
    sl_grammar_reset: unsafe extern "C" fn(*mut c_void),
    sl_sample_step_grammar: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const i32,
        i32,
        c_float,
        c_float,
        c_float,
    ) -> i32,
}

unsafe impl Send for LlamaLib {}
unsafe impl Sync for LlamaLib {}

static CACHED_LIB: OnceLock<Result<LlamaLib, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        let err = unsafe {
            let e = libc::dlerror();
            if e.is_null() {
                "unknown dlsym error".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        };
        return Err(format!("missing symbol {name}: {err}"));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

pub fn find_llama_lib_dir(repo_root: &Path) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("SALTMERE_LLAMA_LIB_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let tp = repo_root.join("third_party").join("llama_cpp");
    for cand in [
        tp.join("llama-b13331"),
        tp.join("build").join("bin"),
        tp.clone(),
    ] {
        if cand.join("libllama.so").exists() || cand.join("libllama.so.1").exists() {
            return Some(cand);
        }
    }
    None
}

pub fn find_bridge_so(repo_root: &Path) -> Option<PathBuf> {
    for cand in [
        repo_root.join("npc_bench").join("_saltmere_llama.so"),
        repo_root
            .join("game")
            .join("assets")
            .join("runtime")
            .join("_saltmere_llama.so"),
    ] {
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn load_llama_lib(repo_root: &Path) -> Result<&'static LlamaLib, String> {
    let res = CACHED_LIB.get_or_init(|| {
        let lib_dir = find_llama_lib_dir(repo_root)
            .ok_or_else(|| format!("libllama.so dir not found under {}", repo_root.display()))?;
        let so_path = find_bridge_so(repo_root)
            .ok_or_else(|| format!("_saltmere_llama.so not found under {}", repo_root.display()))?;

        // Preload ggml/llama shared libs with RTLD_GLOBAL so CUDA plugins resolve symbols.
        for dep in ["libggml-base.so", "libggml.so", "libllama.so"] {
            let p = lib_dir.join(dep);
            if p.exists() {
                let cpath = CString::new(p.to_string_lossy().as_bytes()).unwrap();
                unsafe {
                    libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
                }
            }
        }

        let cso = CString::new(so_path.to_string_lossy().as_bytes()).unwrap();
        let handle = unsafe { libc::dlopen(cso.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe {
                let e = libc::dlerror();
                if e.is_null() {
                    "dlopen returned null".to_string()
                } else {
                    CStr::from_ptr(e).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen {}: {err}", so_path.display()));
        }

        unsafe {
            let lib = LlamaLib {
                _handle: handle,
                sl_set_log_level: load_sym(handle, "sl_set_log_level")?,
                sl_backend_init: load_sym(handle, "sl_backend_init")?,
                sl_create: load_sym(handle, "sl_create")?,
                sl_destroy: load_sym(handle, "sl_destroy")?,
                sl_n_embd: load_sym(handle, "sl_n_embd")?,
                sl_n_layer: load_sym(handle, "sl_n_layer")?,
                _sl_n_vocab: load_sym(handle, "sl_n_vocab")?,
                sl_n_ctx: load_sym(handle, "sl_n_ctx")?,
                sl_set_seed: load_sym(handle, "sl_set_seed")?,
                sl_set_cvec: load_sym(handle, "sl_set_cvec")?,
                sl_kv_clear: load_sym(handle, "sl_kv_clear")?,
                sl_kv_seq_rm: load_sym(handle, "sl_kv_seq_rm")?,
                sl_kv_seq_cp: load_sym(handle, "sl_kv_seq_cp")?,
                sl_eval_tokens: load_sym(handle, "sl_eval_tokens")?,
                sl_copy_embd: load_sym(handle, "sl_copy_embd")?,
                sl_tokenize: load_sym(handle, "sl_tokenize")?,
                sl_token_to_piece: load_sym(handle, "sl_token_to_piece")?,
                sl_is_eog: load_sym(handle, "sl_is_eog")?,
                sl_grammar_create: load_sym(handle, "sl_grammar_create")?,
                sl_grammar_free: load_sym(handle, "sl_grammar_free")?,
                sl_grammar_reset: load_sym(handle, "sl_grammar_reset")?,
                sl_sample_step_grammar: load_sym(handle, "sl_sample_step_grammar")?,
            };
            (lib.sl_set_log_level)(4); // GGML_LOG_LEVEL_ERROR
            let cdir = CString::new(lib_dir.to_string_lossy().as_bytes()).unwrap();
            (lib.sl_backend_init)(cdir.as_ptr());
            Ok(lib)
        }
    });
    match res {
        Ok(lib) => Ok(lib),
        Err(e) => Err(e.clone()),
    }
}

// ---------------------------------------------------------------------------
// Incremental `"say"` streaming parser
// ---------------------------------------------------------------------------
#[derive(Debug, Default)]
pub struct SayStreamTracker {
    state: u8, // 0=before_key, 1=after_key, 2=in_string, 3=done
    pre: String,
    escape: bool,
}

impl SayStreamTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, piece: &str) -> String {
        if piece.is_empty() || self.state == 3 {
            return String::new();
        }
        let tail_owned: String;
        let mut tail = piece;
        if self.state == 0 {
            self.pre.push_str(piece);
            if let Some(idx) = self.pre.find("\"say\"") {
                tail_owned = self.pre[idx + 5..].to_string();
                self.pre.clear();
                self.state = 1;
                tail = &tail_owned;
            } else {
                if self.pre.len() > 16 {
                    let keep = self.pre.len() - 16;
                    let mut start = keep;
                    while !self.pre.is_char_boundary(start) {
                        start += 1;
                    }
                    self.pre.drain(..start);
                }
                return String::new();
            }
        }
        if self.state == 1 {
            let trimmed = tail.trim_start_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n' | ':'));
            if trimmed.is_empty() {
                return String::new();
            }
            if let Some(rest) = trimmed.strip_prefix('"') {
                self.state = 2;
                tail = rest;
            } else {
                self.state = 3;
                return String::new();
            }
        }
        if self.state == 2 {
            let mut out = String::new();
            for ch in tail.chars() {
                if self.escape {
                    self.escape = false;
                    match ch {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        other => out.push(other),
                    }
                } else if ch == '\\' {
                    self.escape = true;
                } else if ch == '"' {
                    self.state = 3;
                    break;
                } else {
                    out.push(ch);
                }
            }
            return out;
        }
        String::new()
    }
}

// ---------------------------------------------------------------------------
// GBNF JSON Schema Grammar Builder (exact canon S2 output structure)
// ---------------------------------------------------------------------------
pub fn build_canon_gbnf(legal_cmds: &[&str], hostile_trade: bool) -> String {
    let mut branches: Vec<String> = Vec::new();
    branches.push(r#""{\"cmd\": \"none\", \"target\": \"\", \"value\": " zero "}""#.to_string());

    let mut other_player: Vec<&str> = Vec::new();
    let mut other_cmds: Vec<&str> = Vec::new();
    let mut has_open_trade = false;

    for &cmd in legal_cmds {
        if cmd == "none" {
            continue;
        } else if cmd == "open_trade" {
            has_open_trade = true;
        } else if PLAYER_TARGET_CMDS.contains(&cmd) {
            other_player.push(cmd);
        } else {
            other_cmds.push(cmd);
        }
    }

    if has_open_trade {
        let price_rule = if hostile_trade { "trade-hostile" } else { "trade-price" };
        branches.push(format!(
            r#""{{\"cmd\": \"open_trade\", \"target\": \"player\", \"value\": " {price_rule} "}}""#
        ));
    }
    if !other_player.is_empty() {
        let alts = other_player
            .iter()
            .map(|c| format!(r#""\"{c}\"""#))
            .collect::<Vec<_>>()
            .join(" | ");
        branches.push(format!(
            r#""{{\"cmd\": " ({alts}) ", \"target\": \"player\", \"value\": " number "}}""#
        ));
    }
    if !other_cmds.is_empty() {
        let alts = other_cmds
            .iter()
            .map(|c| format!(r#""\"{c}\"""#))
            .collect::<Vec<_>>()
            .join(" | ");
        branches.push(format!(
            r#""{{\"cmd\": " ({alts}) ", \"target\": " string ", \"value\": " number "}}""#
        ));
    }

    let ga_rule = branches.join(" | ");
    format!(
        r#"root ::= "{{" "\"reasoning\": " string ", \"mode\": " mode ", \"intent\": " string ", \"stance\": {{" "\"fear\": " prob ", \"trust\": " prob ", \"urgency\": " prob ", \"aggression\": " prob "}}, \"target_id\": " opt-string ", \"game_action\": " game-action ", \"say\": " opt-string "}}"
mode ::= "\"speak\"" | "\"silent\""
opt-string ::= string | "null"
game-action ::= {ga_rule}
zero ::= "0" | "0.0" | "0.00"
prob ::= "0" | "1" | "0." [0-9] [0-9]? | "1.0" | "1.00"
trade-price ::= "0.7" [5-9] | "0." [8-9] [0-9]? | "1." [0-4] [0-9]? | "1.5" | "1.50" | "1"
trade-hostile ::= "1." [1-4] [0-9]? | "1.5" | "1.50"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)?
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) )* "\""
"#
    )
}

/// Format ChatML prompt exactly matching `chat_template.jinja`.
pub fn format_chatml(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

// ---------------------------------------------------------------------------
// Thread-safe SaltmereLlamaRuntime
// ---------------------------------------------------------------------------
struct CachedGrammar(*mut c_void);
unsafe impl Send for CachedGrammar {}

struct InnerRuntime {
    lib: &'static LlamaLib,
    handle: *mut c_void,
    n_embd: i32,
    n_layer: i32,
    n_ctx: u32,
    use_prefix_cache: bool,
    cached_prefix_ids: Vec<i32>,
    cvec_active: bool,
    active_cvec_key: Option<String>,
    cvec_cache: HashMap<String, Option<(Vec<f32>, i32, i32)>>,
    grammars: HashMap<String, CachedGrammar>,
    piece_cache: HashMap<i32, Vec<u8>>,
    eog_cache: HashMap<i32, bool>,
}

unsafe impl Send for InnerRuntime {}

impl Drop for InnerRuntime {
    fn drop(&mut self) {
        for (_, g) in self.grammars.drain() {
            unsafe { (self.lib.sl_grammar_free)(g.0) };
        }
        if !self.handle.is_null() {
            unsafe { (self.lib.sl_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct GenerateResult {
    pub text: String,
    pub latent: Option<Vec<f32>>,
    pub tokens_generated: usize,
}

pub struct SaltmereLlamaRuntime {
    inner: Mutex<InnerRuntime>,
    pub model_name: String,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ctx: usize,
}

impl SaltmereLlamaRuntime {
    pub fn open(
        repo_root: &Path,
        model_path: &Path,
        n_gpu_layers: i32,
        n_ctx: u32,
        n_batch: u32,
        seed: u64,
    ) -> Result<Self, String> {
        let lib = load_llama_lib(repo_root)?;
        let cpath = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid model path".to_string())?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(4, 8) as i32)
            .unwrap_or(4);
        let handle = unsafe {
            (lib.sl_create)(
                cpath.as_ptr(),
                n_gpu_layers,
                n_ctx,
                n_batch,
                2, // seq 0 working + seq 1 LCP prefix cache
                n_threads,
                1, // flash_attn enabled
                0, // fp16 KV
                seed,
            )
        };
        if handle.is_null() {
            return Err(format!("llama.cpp failed to load {}", model_path.display()));
        }
        let n_embd = unsafe { (lib.sl_n_embd)(handle) };
        let n_layer = unsafe { (lib.sl_n_layer)(handle) };
        let actual_ctx = unsafe { (lib.sl_n_ctx)(handle) };
        let model_name = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gguf")
            .to_string();

        Ok(Self {
            inner: Mutex::new(InnerRuntime {
                lib,
                handle,
                n_embd,
                n_layer,
                n_ctx: actual_ctx,
                use_prefix_cache: true,
                cached_prefix_ids: Vec::new(),
                cvec_active: false,
                active_cvec_key: None,
                cvec_cache: HashMap::new(),
                grammars: HashMap::new(),
                piece_cache: HashMap::new(),
                eog_cache: HashMap::new(),
            }),
            model_name,
            n_embd: n_embd as usize,
            n_layer: n_layer as usize,
            n_ctx: actual_ctx as usize,
        })
    }

    pub fn precompute_persona_styles(&self, bank: &PersonaBank, style_alpha: f32) {
        let mut rt = self.inner.lock().unwrap();
        if bank.hidden_size != rt.n_embd as usize {
            return;
        }
        for style in CANON_STYLES {
            let key = format!("{style}:{style_alpha:.3}:{:.3}", bank.base_alpha);
            if !rt.cvec_cache.contains_key(&key) {
                let cvec = bank.build_cvec_buffer(
                    rt.n_layer,
                    Some(style),
                    0.0,
                    0.0,
                    style_alpha,
                    0.0,
                    None,
                );
                rt.cvec_cache.insert(key, cvec);
            }
        }
    }

    pub fn set_seed(&self, seed: u64) {
        let rt = self.inner.lock().unwrap();
        if !rt.handle.is_null() {
            unsafe { (rt.lib.sl_set_seed)(rt.handle, seed) };
        }
    }

    pub fn generate_structured<F>(
        &self,
        system_prompt: &str,
        prefix_user: &str,
        tail_user: &str,
        legal_cmds: &[&str],
        hostile_trade: bool,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        return_latent: bool,
        persona_bank: Option<&PersonaBank>,
        persona_ctx: Option<&PersonaContext>,
        style_alpha: f32,
        affect_alpha: f32,
        mut on_say_delta: F,
    ) -> Result<GenerateResult, String>
    where
        F: FnMut(&str),
    {
        let mut rt = self.inner.lock().unwrap();
        if rt.handle.is_null() {
            return Err("runtime closed".into());
        }

        let full_user = format!("{prefix_user}{tail_user}");
        let full_prompt = format_chatml(system_prompt, &full_user);
        let prefix_str = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prefix_user}");

        let full_ids = tokenize_inner(&rt, &full_prompt, false, true)?;
        let prefix_ids = tokenize_inner(&rt, &prefix_str, false, true)?;
        let mut plen = 0usize;
        let lim = prefix_ids.len().min(full_ids.len());
        while plen < lim && prefix_ids[plen] == full_ids[plen] {
            plen += 1;
        }

        let mut max_toks = max_new_tokens;
        let total_needed = full_ids.len() + max_toks + 8;
        if total_needed > rt.n_ctx as usize {
            unsafe { (rt.lib.sl_kv_clear)(rt.handle) };
            rt.cached_prefix_ids.clear();
            if full_ids.len() >= rt.n_ctx as usize - 8 {
                return Err(format!("prompt len {} exceeds n_ctx {}", full_ids.len(), rt.n_ctx));
            }
            max_toks = (rt.n_ctx as usize - full_ids.len() - 4).max(8);
        }

        // LCP KV prefix cache on seq 1 -> zero-copy into seq 0.
        let cached_ok = if rt.use_prefix_cache && plen >= 16 && plen < full_ids.len() {
            prepare_prefix_inner(&mut rt, &full_ids[..plen])?
        } else {
            unsafe { (rt.lib.sl_kv_seq_rm)(rt.handle, 0, -1, -1) };
            false
        };

        // Apply PersonaBank strictly AFTER unsteered prefix replay and BEFORE L3 tail + decode.
        if let (Some(bank), Some(pctx)) = (persona_bank, persona_ctx) {
            if style_alpha != 0.0 || affect_alpha != 0.0 {
                apply_persona_inner(&mut rt, bank, pctx, style_alpha, affect_alpha)?;
            } else {
                clear_persona_inner(&mut rt);
            }
        } else {
            clear_persona_inner(&mut rt);
        }

        // Prefill tail (or full prompt on cache miss).
        if cached_ok {
            eval_tokens_inner(&rt, &full_ids[plen..], plen as i32, 0, true)?;
        } else {
            eval_tokens_inner(&rt, &full_ids, 0, 0, true)?;
        }

        // Prepare cached GBNF grammar sampler for this legal_cmds set.
        let mut sorted_cmds: Vec<&str> = legal_cmds.iter().copied().filter(|&c| c != "none").collect();
        sorted_cmds.sort_unstable();
        sorted_cmds.dedup();
        let mut gkey = sorted_cmds.join(",");
        if hostile_trade {
            gkey.push_str("|hostile");
        }
        if !rt.grammars.contains_key(&gkey) {
            if rt.grammars.len() >= 32 {
                if let Some(old_k) = rt.grammars.keys().next().cloned() {
                    if let Some(old_g) = rt.grammars.remove(&old_k) {
                        unsafe { (rt.lib.sl_grammar_free)(old_g.0) };
                    }
                }
            }
            let gbnf = build_canon_gbnf(legal_cmds, hostile_trade);
            let cg = CString::new(gbnf).map_err(|_| "NUL in grammar".to_string())?;
            let croot = CString::new("root").unwrap();
            let gptr = unsafe { (rt.lib.sl_grammar_create)(rt.handle, cg.as_ptr(), croot.as_ptr()) };
            if !gptr.is_null() {
                rt.grammars.insert(gkey.clone(), CachedGrammar(gptr));
            }
        }
        let gram_ptr = rt.grammars.get(&gkey).map(|g| g.0).unwrap_or(std::ptr::null_mut());
        if !gram_ptr.is_null() {
            unsafe { (rt.lib.sl_grammar_reset)(gram_ptr) };
        }

        // Header latent h_t accumulator.
        let embd_dim = rt.n_embd as usize;
        let mut embd_buf = vec![0.0f32; embd_dim];
        let mut h_sum = vec![0.0f32; embd_dim];
        let mut h_count = 0usize;
        let mut in_header = true;
        let mut h_fallback: Option<Vec<f32>> = None;
        if return_latent && copy_embd_inner(&rt, &mut embd_buf) {
            h_fallback = Some(embd_buf.clone());
        }

        let mut gen_ids: Vec<i32> = Vec::with_capacity(max_toks);
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(max_toks * 4);
        let mut text_so_far = String::new();
        let mut utf8_pending: Vec<u8> = Vec::new();
        let mut tracker = SayStreamTracker::new();
        let mut cur_pos = full_ids.len() as i32;

        let mut tok_id = unsafe {
            (rt.lib.sl_sample_step_grammar)(
                rt.handle,
                gram_ptr,
                gen_ids.as_ptr(),
                0,
                temperature,
                top_p,
                repetition_penalty,
            )
        };

        for _ in 0..max_toks {
            if tok_id < 0 || is_eog_inner(&mut rt, tok_id) {
                break;
            }
            gen_ids.push(tok_id);
            let pbytes = token_piece_inner(&mut rt, tok_id);
            raw_bytes.extend_from_slice(&pbytes);
            utf8_pending.extend_from_slice(&pbytes);
            let piece = drain_valid_utf8(&mut utf8_pending);
            if !piece.is_empty() {
                text_so_far.push_str(&piece);
                let delta = tracker.feed(&piece);
                if !delta.is_empty() {
                    on_say_delta(&delta);
                }
            }
            if text_so_far.contains("<|eos|>") || text_so_far.ends_with('}') && is_complete_json(&text_so_far) {
                break;
            }
            if gen_ids.len() >= max_toks {
                break;
            }
            if return_latent && in_header && text_so_far.contains("\"say\"") {
                in_header = false;
            }
            let one = [tok_id];
            eval_tokens_inner(&rt, &one, cur_pos, 0, true)?;
            cur_pos += 1;

            if return_latent && in_header && copy_embd_inner(&rt, &mut embd_buf) {
                for i in 0..embd_dim {
                    h_sum[i] += embd_buf[i];
                }
                h_count += 1;
            }

            tok_id = unsafe {
                (rt.lib.sl_sample_step_grammar)(
                    rt.handle,
                    gram_ptr,
                    gen_ids.as_ptr(),
                    gen_ids.len() as i32,
                    temperature,
                    top_p,
                    repetition_penalty,
                )
            };
        }

        // Cleanup working KV slot 0 (leaving cached prefix slot 1 intact).
        unsafe { (rt.lib.sl_kv_seq_rm)(rt.handle, 0, -1, -1) };

        if !utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&utf8_pending).into_owned();
            let delta = tracker.feed(&tail);
            if !delta.is_empty() {
                on_say_delta(&delta);
            }
        }

        let latent = if return_latent {
            if h_count > 0 {
                let inv = 1.0 / (h_count as f32);
                for v in &mut h_sum {
                    *v *= inv;
                }
                Some(h_sum)
            } else {
                h_fallback.or_else(|| Some(vec![0.0f32; embd_dim]))
            }
        } else {
            None
        };

        let decoded = String::from_utf8_lossy(&raw_bytes).into_owned();
        Ok(GenerateResult {
            text: decoded,
            latent,
            tokens_generated: gen_ids.len(),
        })
    }
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let out = s.to_string();
            buf.clear();
            out
        }
        Err(e) => {
            let valid = e.valid_up_to();
            let out = String::from_utf8_lossy(&buf[..valid]).into_owned();
            if e.error_len().is_some() {
                buf.drain(..valid + e.error_len().unwrap());
            } else {
                buf.drain(..valid);
            }
            out
        }
    }
}

fn is_complete_json(s: &str) -> bool {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut started = false;
    for ch in s.chars() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' => {
                    started = true;
                    depth += 1;
                }
                '}' => {
                    depth -= 1;
                    if started && depth == 0 {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn tokenize_inner(rt: &InnerRuntime, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<i32>, String> {
    let raw = text.as_bytes();
    let mut cap = (raw.len() + 16).max(64);
    let mut out = vec![0i32; cap];
    let mut n = unsafe {
        (rt.lib.sl_tokenize)(
            rt.handle,
            raw.as_ptr() as *const c_char,
            raw.len() as i32,
            c_int::from(add_special),
            c_int::from(parse_special),
            out.as_mut_ptr(),
            cap as i32,
        )
    };
    if n < 0 {
        cap = (-n + 4) as usize;
        out.resize(cap, 0);
        n = unsafe {
            (rt.lib.sl_tokenize)(
                rt.handle,
                raw.as_ptr() as *const c_char,
                raw.len() as i32,
                c_int::from(add_special),
                c_int::from(parse_special),
                out.as_mut_ptr(),
                cap as i32,
            )
        };
    }
    if n < 0 {
        return Err(format!("sl_tokenize failed: {n}"));
    }
    out.truncate(n as usize);
    Ok(out)
}

fn eval_tokens_inner(rt: &InnerRuntime, tokens: &[i32], pos_start: i32, seq_id: i32, want_output: bool) -> Result<(), String> {
    if tokens.is_empty() {
        return Ok(());
    }
    let rc = unsafe {
        (rt.lib.sl_eval_tokens)(
            rt.handle,
            tokens.as_ptr(),
            tokens.len() as i32,
            pos_start,
            seq_id,
            c_int::from(want_output),
        )
    };
    if rc != 0 {
        return Err(format!("sl_eval_tokens failed: {rc}"));
    }
    Ok(())
}

fn copy_embd_inner(rt: &InnerRuntime, dst: &mut [f32]) -> bool {
    unsafe { (rt.lib.sl_copy_embd)(rt.handle, dst.as_mut_ptr()) == 0 }
}

fn is_eog_inner(rt: &mut InnerRuntime, tok: i32) -> bool {
    if let Some(&v) = rt.eog_cache.get(&tok) {
        return v;
    }
    let v = unsafe { (rt.lib.sl_is_eog)(rt.handle, tok) != 0 };
    rt.eog_cache.insert(tok, v);
    v
}

fn token_piece_inner(rt: &mut InnerRuntime, tok: i32) -> Vec<u8> {
    if let Some(cached) = rt.piece_cache.get(&tok) {
        return cached.clone();
    }
    let mut buf = vec![0u8; 256];
    let mut n = unsafe {
        (rt.lib.sl_token_to_piece)(rt.handle, tok, buf.as_mut_ptr() as *mut c_char, buf.len() as i32, 0)
    };
    if n < 0 {
        buf.resize((-n + 4) as usize, 0);
        n = unsafe {
            (rt.lib.sl_token_to_piece)(rt.handle, tok, buf.as_mut_ptr() as *mut c_char, buf.len() as i32, 0)
        };
    }
    buf.truncate(n.max(0) as usize);
    rt.piece_cache.insert(tok, buf.clone());
    buf
}

fn clear_persona_inner(rt: &mut InnerRuntime) {
    if rt.cvec_active {
        unsafe { (rt.lib.sl_set_cvec)(rt.handle, std::ptr::null(), 0, -1, -1) };
        rt.cvec_active = false;
        rt.active_cvec_key = None;
    }
}

fn apply_persona_inner(
    rt: &mut InnerRuntime,
    bank: &PersonaBank,
    ctx: &PersonaContext,
    style_alpha: f32,
    affect_alpha: f32,
) -> Result<(), String> {
    let style = ctx.speech_style.as_deref();
    if affect_alpha == 0.0 {
        let key = format!("{}:{style_alpha:.3}:{:.3}", style.unwrap_or("none"), bank.base_alpha);
        if rt.cvec_active && rt.active_cvec_key.as_deref() == Some(&key) {
            return Ok(());
        }
        if !rt.cvec_cache.contains_key(&key) {
            let cvec = bank.build_cvec_buffer(rt.n_layer, style, 0.0, 0.0, style_alpha, 0.0, None);
            rt.cvec_cache.insert(key.clone(), cvec);
        }
        if let Some(Some((buf, il_start, il_end))) = rt.cvec_cache.get(&key) {
            let rc = unsafe { (rt.lib.sl_set_cvec)(rt.handle, buf.as_ptr(), buf.len(), *il_start, *il_end) };
            if rc != 0 {
                return Err(format!("sl_set_cvec failed: {rc}"));
            }
            rt.cvec_active = true;
            rt.active_cvec_key = Some(key);
        } else {
            clear_persona_inner(rt);
        }
        return Ok(());
    }

    let friction = friction_coefficient(ctx.stress, ctx.patience);
    let warmth = if ctx.polarity > 0 { 1.0 } else if ctx.polarity < 0 { -1.0 } else { 0.0 };
    if let Some((buf, il_start, il_end)) =
        bank.build_cvec_buffer(rt.n_layer, style, friction, warmth, style_alpha, affect_alpha, None)
    {
        let rc = unsafe { (rt.lib.sl_set_cvec)(rt.handle, buf.as_ptr(), buf.len(), il_start, il_end) };
        if rc != 0 {
            return Err(format!("sl_set_cvec failed: {rc}"));
        }
        rt.cvec_active = true;
        rt.active_cvec_key = None;
    } else {
        clear_persona_inner(rt);
    }
    Ok(())
}

fn prepare_prefix_inner(rt: &mut InnerRuntime, prefix_ids: &[i32]) -> Result<bool, String> {
    unsafe { (rt.lib.sl_kv_seq_rm)(rt.handle, 0, -1, -1) };
    let plen = prefix_ids.len();
    let n_min = rt.cached_prefix_ids.len().min(plen);
    let mut common = 0usize;
    while common < n_min && rt.cached_prefix_ids[common] == prefix_ids[common] {
        common += 1;
    }
    if common == plen && rt.cached_prefix_ids.len() == plen {
        unsafe { (rt.lib.sl_kv_seq_cp)(rt.handle, 1, 0, 0, plen as i32) };
        return Ok(true);
    }
    clear_persona_inner(rt);
    if common < rt.cached_prefix_ids.len() {
        unsafe { (rt.lib.sl_kv_seq_rm)(rt.handle, 1, common as i32, -1) };
    }
    if common < plen {
        eval_tokens_inner(rt, &prefix_ids[common..], common as i32, 1, false)?;
    }
    rt.cached_prefix_ids.clear();
    rt.cached_prefix_ids.extend_from_slice(prefix_ids);
    unsafe { (rt.lib.sl_kv_seq_cp)(rt.handle, 1, 0, 0, plen as i32) };
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::s1_gru::{BridgedS1Runtime, COND_DIM, OBS_DIM};

    #[test]
    fn say_stream_tracker_extracts_say_only() {
        let mut tr = SayStreamTracker::new();
        let pieces = [
            "{\"reasoning\": \"I should ",
            "stay sharp\", \"mode\": \"speak\", ",
            "\"say\": \"Keep ",
            "walking, ",
            "courier.\\\"\"",
            "}",
        ];
        let mut out = String::new();
        for p in pieces {
            out.push_str(&tr.feed(p));
        }
        assert_eq!(out, "Keep walking, courier.\"");
    }

    #[test]
    fn loads_exported_s1_bridge_and_persona_bank() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let rt_dir = repo.join("game/assets/runtime");
        let mut s1 = BridgedS1Runtime::load(
            &rt_dir.join("s1_v3_bridged.bin"),
            &rt_dir.join("bridge_v3_s3b.bin"),
        )
        .expect("load S1+Bridge");
        let obs = vec![0.1f32; OBS_DIM];
        let cond = vec![0.1f32; COND_DIM];
        let h = vec![0.05f32; 2560];
        s1.push_latent("sw_g_ysolde", &h, 0, None);
        let out = s1.step_npc("sw_g_ysolde", 1, 0.0, 2.5, &obs, &cond, (false, -1));
        assert!(out.vx.is_finite() && out.vy.is_finite() && out.facing_rad.is_finite());

        let pb = PersonaBank::load(&rt_dir.join("persona_bank_v4.bin")).expect("load PersonaBank");
        assert_eq!(pb.hidden_size, 2560);
        let cvec = pb.build_cvec_buffer(36, Some("terse_blunt"), 0.0, 0.0, 0.5, 0.0, None);
        assert!(cvec.is_some());
        let (buf, s, e) = cvec.unwrap();
        assert_eq!(buf.len(), 35 * 2560);
        assert_eq!((s, e), (16, 25));
    }

    #[test]
    #[ignore]
    fn live_llamacpp_gbnf_smoke() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let gguf = repo.join("checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf");
        let pb = PersonaBank::load(&repo.join("game/assets/runtime/persona_bank_v4.bin")).unwrap();
        let rt = SaltmereLlamaRuntime::open(repo, &gguf, 999, 3072, 1024, 42).expect("open gguf");
        rt.precompute_persona_styles(&pb, 0.5);
        let sys = "Output ONE JSON object with keys in order: reasoning, mode, intent, stance, target_id, game_action, say.";
        let prefix = "[L1_SCENE] Saltmere Wharf at dusk.\n[L2_ARCHETYPE] Guard.\n";
        let tail = "[L3_PRIVATE_TAIL]\n[CHARACTER sw_g_ysolde] Sgt. Ysolde Marr\nspeech_style: terse_blunt\nlegal_game_actions: none warn_off\nheard: player said 'Good evening, Sergeant.'\n";
        let pctx = crate::ml::persona_bank::parse_l3_persona_context(tail);
        let mut streamed = String::new();
        let t0 = std::time::Instant::now();
        let res = rt
            .generate_structured(
                sys,
                prefix,
                tail,
                &["none"],
                false,
                160,
                0.55,
                0.92,
                1.12,
                true,
                Some(&pb),
                Some(&pctx),
                0.5,
                0.0,
                |d| streamed.push_str(d),
            )
            .expect("generate");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("GEN ({ms:.1} ms, {} toks): {}", res.tokens_generated, res.text);
        println!("STREAMED SAY: {streamed:?}");
        let v: serde_json::Value = serde_json::from_str(&res.text).expect("valid JSON from GBNF");
        assert!(v.get("reasoning").is_some());
        assert!(v.get("mode").is_some());
        assert!(v.get("game_action").is_some());
        let h = res.latent.expect("h_t");
        assert_eq!(h.len(), 2560);
        assert!(h.iter().any(|&x| x.abs() > 1e-4));
    }
}
