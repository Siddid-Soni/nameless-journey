//! Pure-Rust `PersonaBank` loader, L3 context parser, and `llama.cpp` control vector packer.
//!
//! Reads `game/assets/runtime/persona_bank_v4.bin` exported by `scripts/export_rust_assets.py`.

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const CANON_STYLES: [&str; 5] = [
    "terse_blunt",
    "warm_colloquial",
    "dry_sarcastic",
    "nervous_rambler",
    "formal_procedural",
];

pub const HIGH_FRICTION_PATIENCE: f32 = 0.7;
pub const HIGH_FRICTION_STRESS: f32 = 0.35;
const L3_TAG: &str = "[L3_PRIVATE_TAIL]";
const HOSTILE_MEMORY: [&str; 7] = [
    "hostile", "grudge", "threat", "robbed", "shoved", "attacked", "cheated",
];

#[derive(Debug, Clone, Default)]
pub struct PersonaContext {
    pub speech_style: Option<String>,
    pub stress: f32,
    pub patience: f32,
    pub polarity: i32,
    pub hostile_memory: bool,
}

pub fn friction_coefficient(stress: f32, patience: f32) -> f32 {
    let a = stress / (2.0 * HIGH_FRICTION_STRESS);
    let b = (1.0 - patience) / (2.0 * (1.0 - HIGH_FRICTION_PATIENCE));
    a.max(b).clamp(0.0, 1.0)
}

/// Pure-Rust mirror of `npc_bench.persona_bank.parse_l3_persona_context`.
pub fn parse_l3_persona_context(user_text: &str) -> PersonaContext {
    let block = match user_text.rfind(L3_TAG) {
        Some(idx) => &user_text[idx..],
        None => user_text,
    };
    let mut ctx = PersonaContext {
        speech_style: None,
        stress: 0.0,
        patience: 1.0,
        polarity: 1,
        hostile_memory: false,
    };
    for line in block.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("speech_style:") {
            let tok = rest.split_whitespace().next().unwrap_or("");
            if CANON_STYLES.contains(&tok) {
                ctx.speech_style = Some(tok.to_string());
            }
        } else if let Some(idx) = trimmed.find("internal_state:") {
            let rest = &trimmed[idx + "internal_state:".len()..];
            for part in rest.split(',') {
                let p = part.trim();
                if let Some(v) = p.strip_prefix("stress=") {
                    if let Ok(f) = v.trim().split_whitespace().next().unwrap_or("").parse::<f32>() {
                        ctx.stress = f;
                    }
                } else if let Some(v) = p.strip_prefix("patience=") {
                    if let Ok(f) = v.trim().split_whitespace().next().unwrap_or("").parse::<f32>() {
                        ctx.patience = f;
                    }
                }
            }
        } else if trimmed.contains("leaning:") {
            if trimmed.contains("(self-interested)") {
                ctx.polarity = -1;
            } else if trimmed.contains("(duty-bound)") {
                ctx.polarity = 1;
            }
        } else if let Some(rest) = trimmed.strip_prefix("player_memory:") {
            let low = rest.to_ascii_lowercase();
            if HOSTILE_MEMORY.iter().any(|w| low.contains(w)) {
                ctx.hostile_memory = true;
            }
        }
    }
    ctx
}

#[derive(Debug, Deserialize)]
struct BankMeta {
    model_name: String,
    hidden_size: usize,
    target_layers: Vec<i32>,
    base_alpha: f32,
    has_base_lived: bool,
    styles: Vec<String>,
    affects: Vec<String>,
    vector_norms: HashMap<String, HashMap<String, f32>>,
}

#[derive(Debug, Clone)]
pub struct PersonaBank {
    pub model_name: String,
    pub hidden_size: usize,
    pub target_layers: Vec<i32>,
    pub base_alpha: f32,
    pub base_lived: HashMap<i32, Vec<f32>>,
    pub style_vectors: HashMap<String, HashMap<i32, Vec<f32>>>,
    pub affect_vectors: HashMap<String, HashMap<i32, Vec<f32>>>,
    pub vector_norms: HashMap<String, HashMap<i32, f32>>,
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

impl PersonaBank {
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open PersonaBank {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read PersonaBank magic: {e}"))?;
        if &magic != b"SMRPBV01" {
            return Err(format!("bad PersonaBank magic in {}", path.display()));
        }
        let mut len_b = [0u8; 4];
        r.read_exact(&mut len_b).map_err(|e| e.to_string())?;
        let meta_len = u32::from_le_bytes(len_b) as usize;
        let mut meta_buf = vec![0u8; meta_len];
        r.read_exact(&mut meta_buf).map_err(|e| e.to_string())?;
        let meta: BankMeta = serde_json::from_slice(&meta_buf)
            .map_err(|e| format!("parse PersonaBank meta: {e}"))?;

        let h = meta.hidden_size;
        let mut base_lived = HashMap::new();
        if meta.has_base_lived {
            for &l in &meta.target_layers {
                base_lived.insert(l, read_f32_vec(&mut r, h).map_err(|e| e.to_string())?);
            }
        }
        let mut style_vectors = HashMap::new();
        for s in &meta.styles {
            let mut m = HashMap::new();
            for &l in &meta.target_layers {
                m.insert(l, read_f32_vec(&mut r, h).map_err(|e| e.to_string())?);
            }
            style_vectors.insert(s.clone(), m);
        }
        let mut affect_vectors = HashMap::new();
        for a in &meta.affects {
            let mut m = HashMap::new();
            for &l in &meta.target_layers {
                m.insert(l, read_f32_vec(&mut r, h).map_err(|e| e.to_string())?);
            }
            affect_vectors.insert(a.clone(), m);
        }
        let mut vector_norms = HashMap::new();
        for (k, lm) in meta.vector_norms {
            let mut im = HashMap::new();
            for (ls, v) in lm {
                if let Ok(li) = ls.parse::<i32>() {
                    im.insert(li, v);
                }
            }
            vector_norms.insert(k, im);
        }

        Ok(Self {
            model_name: meta.model_name,
            hidden_size: h,
            target_layers: meta.target_layers,
            base_alpha: meta.base_alpha,
            base_lived,
            style_vectors,
            affect_vectors,
            vector_norms,
        })
    }

    pub fn norm(&self, key: &str, layer: i32) -> f32 {
        self.vector_norms
            .get(key)
            .and_then(|m| m.get(&layer))
            .copied()
            .unwrap_or(1.0)
    }

    /// Pack per-layer residual deltas into `llama_set_adapter_cvec` layout `[(n_layer - 1) * n_embd]`.
    /// Returns `Some((buf, il_start, il_end))` or `None` if all zero.
    pub fn build_cvec_buffer(
        &self,
        n_layer: i32,
        speech_style: Option<&str>,
        friction: f32,
        warmth: f32,
        style_alpha: f32,
        affect_alpha: f32,
        base_alpha: Option<f32>,
    ) -> Option<(Vec<f32>, i32, i32)> {
        let b_alpha = base_alpha.unwrap_or(self.base_alpha);
        let h = self.hidden_size;
        let mut active: Vec<(i32, Vec<f32>)> = Vec::new();

        for &l in &self.target_layers {
            if l < 1 || l >= n_layer {
                continue;
            }
            let mut d = vec![0.0f32; h];
            if b_alpha != 0.0 {
                if let Some(bv) = self.base_lived.get(&l) {
                    let sc = b_alpha * self.norm("base", l);
                    for i in 0..h {
                        d[i] += sc * bv[i];
                    }
                }
            }
            if let Some(st) = speech_style {
                if style_alpha != 0.0 {
                    if let Some(sv) = self.style_vectors.get(st).and_then(|m| m.get(&l)) {
                        let key = format!("style:{st}");
                        let sc = style_alpha * self.norm(&key, l);
                        for i in 0..h {
                            d[i] += sc * sv[i];
                        }
                    }
                }
            }
            if affect_alpha != 0.0 {
                for (akey, coef) in [("impatience_stress", friction), ("warmth_trust", warmth)] {
                    if coef != 0.0 {
                        if let Some(av) = self.affect_vectors.get(akey).and_then(|m| m.get(&l)) {
                            let key = format!("affect:{akey}");
                            let sc = affect_alpha * coef * self.norm(&key, l);
                            for i in 0..h {
                                d[i] += sc * av[i];
                            }
                        }
                    }
                }
            }
            if d.iter().any(|&v| v.abs() > 0.0) {
                active.push((l, d));
            }
        }
        if active.is_empty() {
            return None;
        }
        let il_start = active.iter().map(|(l, _)| *l).min().unwrap();
        let il_end = active.iter().map(|(l, _)| *l).max().unwrap();
        let mut buf = vec![0.0f32; ((n_layer - 1) as usize) * h];
        for (l, d) in active {
            let off = ((l - 1) as usize) * h;
            buf[off..off + h].copy_from_slice(&d);
        }
        Some((buf, il_start, il_end))
    }
}
