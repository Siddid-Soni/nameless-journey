//! Pure-Rust versioned `GRUFiLMPolicy` (S1 v2 + v3) + `LatentBridge` MLP + ACT temporal ensemble.
//!
//! Checkpoints load from either the native `.bin` export (`scripts/export_rust_assets.py`,
//! magic `SMRS1V01` = v2 / `SMRS1V03` = v3) or straight from an exported `.onnx` file
//! (initializers parsed by `ml::onnx_weights`). Zero Python, zero ONNX Runtime, zero PyTorch.
//!
//! * `S1Version::V2` — frozen contract (`OBS 111 / COND 55`, 8-way misc slice, `beta_interrupt`).
//! * `S1Version::V3` — `OBS 125 / COND 69`, 16-way discrete action head (`S1_V3_ACTIONS`) and the
//!   dual event gates `beta_interrupt` + `beta_initiate`.
//!
//! The per-tick step is allocation-free after warm-up: every intermediate lives in
//! [`S1Scratch`] / [`BridgeScratch`] buffers owned by the runtime.

use crate::contract::{
    BETA_INITIATE_DEFAULT_THRESHOLD, BETA_INITIATE_REFRACTORY_TICKS, BETA_INTERRUPT_DEFAULT_THRESHOLD,
    BETA_INTERRUPT_REFRACTORY_TICKS, N_S1_V3_ACTIONS, S1_MOTION_DIM, S1_V3_ACTION_DIM, S1_V3_ACTIONS,
    S1Version, v3_action_to_legacy_misc,
};
use crate::ml::onnx_weights::OnnxWeights;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const OBS_DIM: usize = 111;
pub const COND_DIM: usize = 55;
pub const ACTION_DIM: usize = 14;
pub const STALENESS_MAX_MS: f32 = 1500.0;
pub const SPEED_NORM: f32 = 4.0;
pub const MISC_ACTIONS: [&str; 8] = [
    "none",
    "raise_hands",
    "draw_weapon",
    "wave",
    "point",
    "use_object",
    "lock_door",
    "crouch",
];

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-60.0, 60.0);
    x / (1.0 + (-xc).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-xc).exp())
}

/// Matrix-vector product: `out[i] = bias[i] + sum_j weight[i * in_dim + j] * x[j]`.
fn linear(weight: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    for (i, o) in out.iter_mut().enumerate() {
        let row = &weight[i * in_dim..(i + 1) * in_dim];
        let mut acc = bias[i];
        for (w, &xv) in row.iter().zip(x.iter()) {
            acc += *w * xv;
        }
        *o = acc;
    }
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var_sum: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let inv_std = 1.0 / (var_sum / n + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// Reusable per-forward buffers (one set per runtime; never reallocated after construction).
#[derive(Debug, Clone)]
pub struct S1Scratch {
    o: Vec<f32>,
    c: Vec<f32>,
    h_in: Vec<f32>,
    film_in: Vec<f32>,
    x: Vec<f32>,
    gi: Vec<f32>,
    gh: Vec<f32>,
    next_h: Vec<f32>,
    film_out: Vec<f32>,
    z_out: Vec<f32>,
    pub chunk: Vec<f32>,
    int_h: Vec<f32>,
    init_h: Vec<f32>,
}

impl S1Scratch {
    pub fn for_model(m: &S1GruModel) -> Self {
        let h = m.hidden;
        Self {
            o: vec![0.0; m.obs_dim],
            c: vec![0.0; m.cond_dim],
            h_in: vec![0.0; h],
            film_in: vec![0.0; 2 * h],
            x: vec![0.0; h],
            gi: vec![0.0; 3 * h],
            gh: vec![0.0; 3 * h],
            next_h: vec![0.0; h],
            film_out: vec![0.0; 2 * h],
            z_out: vec![0.0; h],
            chunk: vec![0.0; m.chunk_len * m.action_dim],
            int_h: vec![0.0; m.interrupt_width],
            init_h: vec![0.0; m.initiate_width],
        }
    }
}

/// Frozen `GRUFiLMPolicy` weights (v2 or v3 heads).
#[derive(Debug, Clone)]
pub struct S1GruModel {
    pub version: S1Version,
    pub obs_dim: usize,
    pub cond_dim: usize,
    pub action_dim: usize,
    pub chunk_len: usize,
    pub hidden: usize,
    pub interrupt_width: usize,
    pub interrupt_threshold: f32,
    pub initiate_width: usize,
    pub initiate_threshold: f32,

    obs_mean: Vec<f32>,
    obs_std: Vec<f32>,
    cond_mean: Vec<f32>,
    cond_std: Vec<f32>,
    inp_w: Vec<f32>,
    inp_b: Vec<f32>,
    film_in_w: Vec<f32>,
    film_in_b: Vec<f32>,
    cell_w_ih: Vec<f32>,
    cell_w_hh: Vec<f32>,
    cell_b_ih: Vec<f32>,
    cell_b_hh: Vec<f32>,
    film_out_w: Vec<f32>,
    film_out_b: Vec<f32>,
    step_head_w: Vec<f32>,
    step_head_b: Vec<f32>,
    chunk_head_w: Vec<f32>,
    chunk_head_b: Vec<f32>,
    int_w0: Vec<f32>,
    int_b0: Vec<f32>,
    int_w2: Vec<f32>,
    int_b2: Vec<f32>,
    init_w0: Vec<f32>,
    init_b0: Vec<f32>,
    init_w2: Vec<f32>,
    init_b2: Vec<f32>,
}

impl S1GruModel {
    /// Load `.onnx` (initializers) or native `.bin`. `expected` rejects a mismatched version.
    pub fn load_any(path: &Path, expected: Option<S1Version>) -> Result<Self, String> {
        let is_onnx = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
        let m = if is_onnx {
            Self::from_onnx(&OnnxWeights::load(path)?)?
        } else {
            Self::load(path)?
        };
        if let Some(v) = expected
            && m.version != v {
                return Err(format!(
                    "{} is S1 {} (obs {}), but {} was requested",
                    path.display(),
                    m.version.as_str(),
                    m.obs_dim,
                    v.as_str()
                ));
            }
        Ok(m)
    }

    /// Native `.bin` loader (`SMRS1V01` = v2, `SMRS1V03` = v3).
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open S1 {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read S1 magic: {e}"))?;
        let version = match &magic {
            b"SMRS1V01" => S1Version::V2,
            b"SMRS1V03" => S1Version::V3,
            _ => return Err(format!("bad S1 magic in {}", path.display())),
        };
        let e2s = |e: std::io::Error| e.to_string();
        let obs_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let cond_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let action_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let chunk_len = read_u32(&mut r).map_err(e2s)? as usize;
        let hidden = read_u32(&mut r).map_err(e2s)? as usize;
        let interrupt_width = read_u32(&mut r).map_err(e2s)? as usize;
        let interrupt_threshold = read_f32(&mut r).map_err(e2s)?;
        let (initiate_width, initiate_threshold) = if version == S1Version::V3 {
            (read_u32(&mut r).map_err(e2s)? as usize, read_f32(&mut r).map_err(e2s)?)
        } else {
            (0, BETA_INITIATE_DEFAULT_THRESHOLD)
        };
        if chunk_len == 0 {
            return Err("S1 chunk_len must be >= 1".into());
        }

        let mut rf = |n: usize| read_f32_vec(&mut r, n).map_err(|e| format!("read S1 tensor: {e}"));
        let mut m = Self {
            version,
            obs_dim,
            cond_dim,
            action_dim,
            chunk_len,
            hidden,
            interrupt_width,
            interrupt_threshold,
            initiate_width,
            initiate_threshold,
            obs_mean: rf(obs_dim)?,
            obs_std: rf(obs_dim)?,
            cond_mean: rf(cond_dim)?,
            cond_std: rf(cond_dim)?,
            inp_w: rf(hidden * obs_dim)?,
            inp_b: rf(hidden)?,
            film_in_w: rf(2 * hidden * cond_dim)?,
            film_in_b: rf(2 * hidden)?,
            cell_w_ih: rf(3 * hidden * hidden)?,
            cell_w_hh: rf(3 * hidden * hidden)?,
            cell_b_ih: rf(3 * hidden)?,
            cell_b_hh: rf(3 * hidden)?,
            film_out_w: rf(2 * hidden * cond_dim)?,
            film_out_b: rf(2 * hidden)?,
            step_head_w: rf(action_dim * hidden)?,
            step_head_b: rf(action_dim)?,
            chunk_head_w: rf((chunk_len - 1) * action_dim * hidden)?,
            chunk_head_b: rf((chunk_len - 1) * action_dim)?,
            int_w0: rf(interrupt_width * hidden)?,
            int_b0: rf(interrupt_width)?,
            int_w2: rf(interrupt_width)?,
            int_b2: rf(1)?,
            init_w0: Vec::new(),
            init_b0: Vec::new(),
            init_w2: Vec::new(),
            init_b2: Vec::new(),
        };
        if version == S1Version::V3 {
            m.init_w0 = rf(initiate_width * hidden)?;
            m.init_b0 = rf(initiate_width)?;
            m.init_w2 = rf(initiate_width)?;
            m.init_b2 = rf(1)?;
        }
        m.validate()?;
        Ok(m)
    }

    /// Build from parsed ONNX initializers (names per `contract::ONNX_V2_INITIALIZERS` [+ v3 extra]).
    pub fn from_onnx(w: &OnnxWeights) -> Result<Self, String> {
        let t = |n: &str| w.require(n).map(|t| t.data.clone());
        let dim0 = |n: &str| -> Result<usize, String> {
            let tt = w.require(n)?;
            tt.dims.first().map(|&d| d as usize).ok_or_else(|| format!("{n} has no dims"))
        };
        let obs_mean = t("model.obs_mean")?;
        let cond_mean = t("model.cond_mean")?;
        let obs_dim = obs_mean.len();
        let cond_dim = cond_mean.len();
        let version = S1Version::from_obs_dim(obs_dim)
            .ok_or_else(|| format!("unsupported S1 obs width {obs_dim} (expected 111 or 125)"))?;
        let hidden = dim0("model.inp.0.weight")?;
        let action_dim = dim0("model.step_head.weight")?;
        let chunk_rows = dim0("model.chunk_head.weight")?;
        if action_dim == 0 || chunk_rows % action_dim != 0 {
            return Err(format!("chunk_head rows {chunk_rows} not a multiple of action_dim {action_dim}"));
        }
        let chunk_len = chunk_rows / action_dim + 1;
        let interrupt_width = dim0("model.interrupt.net.0.weight")?;
        let (init_w0, init_b0, init_w2, init_b2, initiate_width) = if version == S1Version::V3 {
            (
                t("model.initiate.net.0.weight")?,
                t("model.initiate.net.0.bias")?,
                t("model.initiate.net.2.weight")?,
                t("model.initiate.net.2.bias")?,
                dim0("model.initiate.net.0.weight")?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0)
        };
        let m = Self {
            version,
            obs_dim,
            cond_dim,
            action_dim,
            chunk_len,
            hidden,
            interrupt_width,
            interrupt_threshold: w.meta_f32("interrupt_threshold").unwrap_or(BETA_INTERRUPT_DEFAULT_THRESHOLD),
            initiate_width,
            initiate_threshold: w.meta_f32("initiate_threshold").unwrap_or(BETA_INITIATE_DEFAULT_THRESHOLD),
            obs_mean,
            obs_std: t("model.obs_std")?,
            cond_mean,
            cond_std: t("model.cond_std")?,
            inp_w: t("model.inp.0.weight")?,
            inp_b: t("model.inp.0.bias")?,
            film_in_w: t("model.film_in.proj.weight")?,
            film_in_b: t("model.film_in.proj.bias")?,
            cell_w_ih: t("model.cell.weight_ih")?,
            cell_w_hh: t("model.cell.weight_hh")?,
            cell_b_ih: t("model.cell.bias_ih")?,
            cell_b_hh: t("model.cell.bias_hh")?,
            film_out_w: t("model.film_out.proj.weight")?,
            film_out_b: t("model.film_out.proj.bias")?,
            step_head_w: t("model.step_head.weight")?,
            step_head_b: t("model.step_head.bias")?,
            chunk_head_w: t("model.chunk_head.weight")?,
            chunk_head_b: t("model.chunk_head.bias")?,
            int_w0: t("model.interrupt.net.0.weight")?,
            int_b0: t("model.interrupt.net.0.bias")?,
            int_w2: t("model.interrupt.net.2.weight")?,
            int_b2: t("model.interrupt.net.2.bias")?,
            init_w0,
            init_b0,
            init_w2,
            init_b2,
        };
        m.validate()?;
        Ok(m)
    }

    fn validate(&self) -> Result<(), String> {
        let h = self.hidden;
        let checks: [(&str, usize, usize); 22] = [
            ("obs_std", self.obs_std.len(), self.obs_dim),
            ("cond_std", self.cond_std.len(), self.cond_dim),
            ("inp_w", self.inp_w.len(), h * self.obs_dim),
            ("inp_b", self.inp_b.len(), h),
            ("film_in_w", self.film_in_w.len(), 2 * h * self.cond_dim),
            ("film_in_b", self.film_in_b.len(), 2 * h),
            ("cell_w_ih", self.cell_w_ih.len(), 3 * h * h),
            ("cell_w_hh", self.cell_w_hh.len(), 3 * h * h),
            ("cell_b_ih", self.cell_b_ih.len(), 3 * h),
            ("cell_b_hh", self.cell_b_hh.len(), 3 * h),
            ("film_out_w", self.film_out_w.len(), 2 * h * self.cond_dim),
            ("film_out_b", self.film_out_b.len(), 2 * h),
            ("step_head_w", self.step_head_w.len(), self.action_dim * h),
            ("step_head_b", self.step_head_b.len(), self.action_dim),
            ("chunk_head_w", self.chunk_head_w.len(), (self.chunk_len - 1) * self.action_dim * h),
            ("chunk_head_b", self.chunk_head_b.len(), (self.chunk_len - 1) * self.action_dim),
            ("int_w0", self.int_w0.len(), self.interrupt_width * h),
            ("int_b0", self.int_b0.len(), self.interrupt_width),
            ("int_w2", self.int_w2.len(), self.interrupt_width),
            ("int_b2", self.int_b2.len(), 1),
            ("init_w0", self.init_w0.len(), self.initiate_width * h),
            ("init_w2", self.init_w2.len(), self.initiate_width),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(format!("S1 tensor {name}: {got} values, expected {want}"));
            }
        }
        if self.cond_dim != self.version.cond_dim() {
            return Err(format!("S1 {}: cond width {} != {}", self.version.as_str(), self.cond_dim, self.version.cond_dim()));
        }
        match self.version {
            S1Version::V2 if self.action_dim < S1_MOTION_DIM + MISC_ACTIONS.len() => {
                Err(format!("S1 v2 action_dim {} too small", self.action_dim))
            }
            S1Version::V3 if self.action_dim != S1_V3_ACTION_DIM || self.initiate_width == 0 => Err(format!(
                "S1 v3 needs action_dim {S1_V3_ACTION_DIM} and an initiate head (got {} / {})",
                self.action_dim, self.initiate_width
            )),
            _ => Ok(()),
        }
    }

    /// Allocation-free forward pass. `state` is read as `h_{t-1}` and overwritten with `h_t`.
    /// Writes the action chunk to `s.chunk` and returns `(interrupt_logit, initiate_logit)`
    /// (`initiate_logit` is `-inf` for v2 models).
    pub fn step_into(
        &self,
        obs: &[f32],
        cond: &[f32],
        state: &mut [f32],
        film_deltas: Option<&[f32]>,
        s: &mut S1Scratch,
    ) -> (f32, f32) {
        let h = self.hidden;
        for i in 0..self.obs_dim {
            s.o[i] = (obs[i] - self.obs_mean[i]) / self.obs_std[i];
        }
        for i in 0..self.cond_dim {
            s.c[i] = (cond[i] - self.cond_mean[i]) / self.cond_std[i];
        }

        linear(&self.inp_w, &self.inp_b, &s.o, &mut s.h_in);
        for v in &mut s.h_in {
            *v = silu(*v);
        }

        linear(&self.film_in_w, &self.film_in_b, &s.c, &mut s.film_in);
        for i in 0..h {
            let (g, b) = match film_deltas {
                Some(fd) => (s.film_in[i] + fd[i], s.film_in[h + i] + fd[h + i]),
                None => (s.film_in[i], s.film_in[h + i]),
            };
            s.x[i] = (1.0 + g) * s.h_in[i] + b;
        }

        // PyTorch nn.GRUCell: gates ordered (r, z, n)
        linear(&self.cell_w_ih, &self.cell_b_ih, &s.x, &mut s.gi);
        linear(&self.cell_w_hh, &self.cell_b_hh, state, &mut s.gh);
        for i in 0..h {
            let r = sigmoid(s.gi[i] + s.gh[i]);
            let z = sigmoid(s.gi[h + i] + s.gh[h + i]);
            let n = (s.gi[2 * h + i] + r * s.gh[2 * h + i]).tanh();
            s.next_h[i] = (1.0 - z) * n + z * state[i];
        }

        linear(&self.film_out_w, &self.film_out_b, &s.c, &mut s.film_out);
        for i in 0..h {
            let (g, b) = match film_deltas {
                Some(fd) => (s.film_out[i] + fd[2 * h + i], s.film_out[h + i] + fd[3 * h + i]),
                None => (s.film_out[i], s.film_out[h + i]),
            };
            s.z_out[i] = (1.0 + g) * s.next_h[i] + b;
        }
        state.copy_from_slice(&s.next_h);

        let ad = self.action_dim;
        let (head, rest) = s.chunk.split_at_mut(ad);
        linear(&self.step_head_w, &self.step_head_b, &s.z_out, head);
        linear(&self.chunk_head_w, &self.chunk_head_b, &s.z_out, rest);

        linear(&self.int_w0, &self.int_b0, &s.z_out, &mut s.int_h);
        for v in &mut s.int_h {
            *v = silu(*v);
        }
        let mut int_logit = [0.0f32; 1];
        linear(&self.int_w2, &self.int_b2, &s.int_h, &mut int_logit);

        let init_logit = if self.initiate_width > 0 {
            linear(&self.init_w0, &self.init_b0, &s.z_out, &mut s.init_h);
            for v in &mut s.init_h {
                *v = silu(*v);
            }
            let mut l = [0.0f32; 1];
            linear(&self.init_w2, &self.init_b2, &s.init_h, &mut l);
            l[0]
        } else {
            f32::NEG_INFINITY
        };
        (int_logit[0], init_logit)
    }

    /// Convenience (allocating) single-NPC forward pass matching `GRUFiLMPolicy.step`.
    /// Returns `(chunk [chunk_len * action_dim], interrupt_logit, next_hidden)`.
    pub fn step_one(
        &self,
        obs: &[f32],
        cond: &[f32],
        state: &[f32],
        film_deltas: Option<&[f32]>,
    ) -> (Vec<f32>, f32, Vec<f32>) {
        let mut s = S1Scratch::for_model(self);
        let mut st = state.to_vec();
        let (il, _) = self.step_into(obs, cond, &mut st, film_deltas, &mut s);
        (s.chunk, il, st)
    }
}

/// Reusable buffers for the bridge delta head.
#[derive(Debug, Clone, Default)]
pub struct BridgeScratch {
    cat: Vec<f32>,
    mixed: Vec<f32>,
    mn: Vec<f32>,
}

/// Frozen `LatentFiLMBridge` weights (Stage 3b).
#[derive(Debug, Clone)]
pub struct LatentBridgeModel {
    pub s2_dim: usize,
    pub cond_dim: usize,
    pub s1_hidden: usize,
    pub bottleneck: usize,
    pub mix_dim: usize,
    pub pe_dim: usize,

    h_norm_w: Vec<f32>,
    h_norm_b: Vec<f32>,
    h_proj_w: Vec<f32>,
    h_proj_b: Vec<f32>,
    b_norm_w: Vec<f32>,
    b_norm_b: Vec<f32>,
    mix_proj_w: Vec<f32>,
    mix_proj_b: Vec<f32>,
    m_norm_w: Vec<f32>,
    m_norm_b: Vec<f32>,
    delta_w: Vec<f32>,
    delta_b: Vec<f32>,
    pe_freqs: Vec<f32>,
    zero_head: bool,
}

impl LatentBridgeModel {
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open Bridge {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read Bridge magic: {e}"))?;
        if &magic != b"SMRBRV01" {
            return Err(format!("bad Bridge magic in {}", path.display()));
        }
        let e2s = |e: std::io::Error| e.to_string();
        let s2_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let cond_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let s1_hidden = read_u32(&mut r).map_err(e2s)? as usize;
        let bottleneck = read_u32(&mut r).map_err(e2s)? as usize;
        let mix_dim = read_u32(&mut r).map_err(e2s)? as usize;
        let pe_dim = read_u32(&mut r).map_err(e2s)? as usize;

        let mut rf = |n: usize| read_f32_vec(&mut r, n).map_err(|e| format!("read Bridge tensor: {e}"));
        let h_norm_w = rf(s2_dim)?;
        let h_norm_b = rf(s2_dim)?;
        let h_proj_w = rf(bottleneck * s2_dim)?;
        let h_proj_b = rf(bottleneck)?;
        let b_norm_w = rf(bottleneck)?;
        let b_norm_b = rf(bottleneck)?;
        let mix_proj_w = rf(mix_dim * (bottleneck + pe_dim))?;
        let mix_proj_b = rf(mix_dim)?;
        let m_norm_w = rf(mix_dim)?;
        let m_norm_b = rf(mix_dim)?;
        let delta_w = rf(4 * s1_hidden * mix_dim)?;
        let delta_b = rf(4 * s1_hidden)?;
        let zero_head = delta_w.iter().all(|&v| v == 0.0) && delta_b.iter().all(|&v| v == 0.0);
        let pe_freqs = (0..(pe_dim / 2))
            .map(|k| 0.5 * std::f32::consts::PI * (2.0f32).powi(k as i32))
            .collect();

        Ok(Self {
            s2_dim,
            cond_dim,
            s1_hidden,
            bottleneck,
            mix_dim,
            pe_dim,
            h_norm_w,
            h_norm_b,
            h_proj_w,
            h_proj_b,
            b_norm_w,
            b_norm_b,
            mix_proj_w,
            mix_proj_b,
            m_norm_w,
            m_norm_b,
            delta_w,
            delta_b,
            pe_freqs,
            zero_head,
        })
    }

    /// Encode an S2 hidden state once per S2 decision (not on the 30 Hz path).
    pub fn encode_h(&self, h: &[f32]) -> Vec<f32> {
        let mut h_n = vec![0.0f32; self.s2_dim];
        layer_norm(h, &self.h_norm_w, &self.h_norm_b, 1e-5, &mut h_n);
        let mut p = vec![0.0f32; self.bottleneck];
        linear(&self.h_proj_w, &self.h_proj_b, &h_n, &mut p);
        let mut z = vec![0.0f32; self.bottleneck];
        layer_norm(&p, &self.b_norm_w, &self.b_norm_b, 1e-5, &mut z);
        for v in &mut z {
            *v = silu(*v);
        }
        z
    }

    /// Allocation-free FiLM delta head into `out [4 * s1_hidden]` (zeros for a zero head).
    pub fn deltas_into(&self, z_h: &[f32], staleness_ms: f32, out: &mut [f32], s: &mut BridgeScratch) {
        if self.zero_head {
            out.fill(0.0);
            return;
        }
        let st = if staleness_ms.is_finite() {
            staleness_ms.clamp(0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS
        } else {
            1.0
        };
        s.cat.clear();
        s.cat.extend_from_slice(z_h);
        for &w in &self.pe_freqs {
            let ang = w * st;
            s.cat.push(ang.sin());
            s.cat.push(ang.cos());
        }
        s.mixed.resize(self.mix_dim, 0.0);
        s.mn.resize(self.mix_dim, 0.0);
        linear(&self.mix_proj_w, &self.mix_proj_b, &s.cat, &mut s.mixed);
        layer_norm(&s.mixed, &self.m_norm_w, &self.m_norm_b, 1e-5, &mut s.mn);
        for v in &mut s.mn {
            *v = silu(*v);
        }
        linear(&self.delta_w, &self.delta_b, &s.mn, out);
    }

    pub fn deltas_from_zh(&self, z_h: &[f32], staleness_ms: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; 4 * self.s1_hidden];
        let mut s = BridgeScratch::default();
        self.deltas_into(z_h, staleness_ms, &mut out, &mut s);
        out
    }
}

#[derive(Debug, Clone)]
struct LatentSlot {
    z_h: Vec<f32>,
    tick: i64,
    release_tick: i64,
    alpha: f32,
}

#[derive(Debug, Clone)]
struct EnsembleBuf {
    /// Rolling accumulator over the next `chunk_len` ticks: `[K][4]` (world vx, vy, cos, sin)
    acc: Vec<[f32; 4]>,
    w: Vec<f32>,
    last_tick: i64,
}

impl EnsembleBuf {
    fn new(k: usize) -> Self {
        Self {
            acc: vec![[0.0; 4]; k],
            w: vec![0.0; k],
            last_tick: i64::MIN,
        }
    }

    fn clear(&mut self) {
        self.acc.fill([0.0; 4]);
        self.w.fill(0.0);
        self.last_tick = i64::MIN;
    }

    fn shift_left(&mut self, shift: usize) {
        let k = self.w.len();
        if shift == 0 {
            return;
        }
        if shift >= k {
            self.clear();
            return;
        }
        self.acc.copy_within(shift.., 0);
        self.w.copy_within(shift.., 0);
        self.acc[k - shift..].fill([0.0; 4]);
        self.w[k - shift..].fill(0.0);
    }
}

#[derive(Debug, Clone)]
struct NpcS1State {
    hidden: Vec<f32>,
    ens: EnsembleBuf,
    last_prob: f32,
    last_fire: i64,
    last_init_prob: f32,
    last_init_fire: i64,
    active_latent: Option<LatentSlot>,
    pending: VecDeque<LatentSlot>,
}

impl NpcS1State {
    fn new(hidden: usize, k: usize) -> Self {
        Self {
            hidden: vec![0.0; hidden],
            ens: EnsembleBuf::new(k),
            last_prob: 0.0,
            last_fire: -999_999,
            last_init_prob: 0.0,
            last_init_fire: -999_999,
            active_latent: None,
            pending: VecDeque::new(),
        }
    }
}

/// Output of one System-1 step for one NPC.
#[derive(Debug, Clone)]
pub struct S1StepOutput {
    pub vx: f64,
    pub vy: f64,
    pub facing_rad: f64,
    pub misc_action: &'static str,
    /// `beta_interrupt` probability (v2: the learned interrupt head).
    pub interrupt_prob: f32,
    pub interrupt_fired: bool,
    /// v3 only: argmax of the 16-way discrete head (`S1_V3_ACTIONS`).
    pub discrete_action: Option<&'static str>,
    pub discrete_idx: usize,
    /// v3 only: `beta_initiate` probability (0 for v2).
    pub beta_initiate: f32,
    pub initiate_fired: bool,
}

/// Stateful per-NPC S1 runtime (ACT temporal ensemble + optional latent bridge + crisis override).
pub struct BridgedS1Runtime {
    pub s1: S1GruModel,
    pub bridge: Option<LatentBridgeModel>,
    pub ensemble_decay: f32,
    pub refractory_ticks: i64,
    pub initiate_refractory_ticks: i64,
    pub idle_deadzone: f32,
    pub max_alpha: f32,
    pub ramp: f32,
    pub stale_tau_ms: f32,
    pub crisis_override: bool,
    pub source_label: String,
    decay_lut: Vec<f32>,
    npcs: HashMap<String, NpcS1State>,
    scratch: S1Scratch,
    bridge_scratch: BridgeScratch,
    film_buf: Vec<f32>,
}

impl BridgedS1Runtime {
    /// Legacy constructor (v2 `.bin` + bridge), kept for existing call sites.
    pub fn load(s1_path: &Path, bridge_path: &Path) -> Result<Self, String> {
        Self::load_versioned(s1_path, Some(bridge_path), None)
    }

    /// Load any S1 checkpoint (`.onnx` / `.bin`, v2 / v3). The bridge is attached only when its
    /// `s1_hidden` matches the policy; a mismatched or missing bridge simply disables latents.
    pub fn load_versioned(s1_path: &Path, bridge_path: Option<&Path>, expected: Option<S1Version>) -> Result<Self, String> {
        let s1 = S1GruModel::load_any(s1_path, expected)?;
        let bridge = match bridge_path {
            Some(p) if p.is_file() => match LatentBridgeModel::load(p) {
                Ok(b) if b.s1_hidden == s1.hidden => Some(b),
                Ok(b) => {
                    eprintln!(
                        "[nameless-s1] bridge hidden {} != policy hidden {}; latents disabled",
                        b.s1_hidden, s1.hidden
                    );
                    None
                }
                Err(e) => {
                    eprintln!("[nameless-s1] bridge load warning: {e}");
                    None
                }
            },
            _ => None,
        };
        let label = format!(
            "rust-gru-s1-{}{}",
            s1.version.as_str(),
            if bridge.is_some() { "+bridge" } else { "" }
        );
        Ok(Self::from_parts(s1, bridge, label))
    }

    pub fn from_parts(s1: S1GruModel, bridge: Option<LatentBridgeModel>, source_label: String) -> Self {
        let ensemble_decay = 0.35f32;
        let decay_lut = (0..s1.chunk_len)
            .map(|a| (-ensemble_decay * a as f32).exp())
            .collect();
        let scratch = S1Scratch::for_model(&s1);
        let film_buf = vec![0.0; 4 * s1.hidden];
        Self {
            s1,
            bridge,
            ensemble_decay,
            refractory_ticks: BETA_INTERRUPT_REFRACTORY_TICKS,
            initiate_refractory_ticks: BETA_INITIATE_REFRACTORY_TICKS,
            idle_deadzone: 0.06,
            max_alpha: 1.0,
            ramp: 0.25,
            stale_tau_ms: 2000.0,
            crisis_override: true,
            source_label,
            decay_lut,
            npcs: HashMap::new(),
            scratch,
            bridge_scratch: BridgeScratch::default(),
            film_buf,
        }
    }

    pub fn version(&self) -> S1Version {
        self.s1.version
    }

    pub fn reset(&mut self) {
        self.npcs.clear();
    }

    pub fn forget_npc(&mut self, npc_id: &str) {
        self.npcs.remove(npc_id);
    }

    fn npc_state(&mut self, npc_id: &str) -> &mut NpcS1State {
        if !self.npcs.contains_key(npc_id) {
            let st = NpcS1State::new(self.s1.hidden, self.s1.chunk_len);
            self.npcs.insert(npc_id.to_string(), st);
        }
        self.npcs.get_mut(npc_id).expect("inserted above")
    }

    pub fn push_latent(&mut self, npc_id: &str, h_t: &[f32], tick: i64, release_tick: Option<i64>) {
        let Some(ref bridge) = self.bridge else { return };
        if h_t.len() != bridge.s2_dim {
            return;
        }
        let z_h = bridge.encode_h(h_t);
        let rel = release_tick.unwrap_or(tick);
        let slot = LatentSlot {
            z_h,
            tick,
            release_tick: rel,
            alpha: 0.0,
        };
        let st = self.npc_state(npc_id);
        if rel <= tick {
            st.active_latent = Some(slot);
        } else {
            st.pending.push_back(slot);
        }
    }

    /// Step one NPC given its encoded `(obs, cond)` for this runtime's version, current heading,
    /// tick, `max_speed`, and crisis reflex flag `(is_crisis, crisis_onset_tick)`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_npc(
        &mut self,
        npc_id: &str,
        tick: i64,
        heading: f64,
        max_speed: f64,
        obs: &[f32],
        cond: &[f32],
        crisis: (bool, i64),
    ) -> S1StepOutput {
        let (in_crisis, crisis_onset) = crisis;
        let crisis_override = self.crisis_override;
        let (ramp, max_alpha, stale_tau) = (self.ramp, self.max_alpha, self.stale_tau_ms);
        let (idle_deadzone, refractory, init_refractory) =
            (self.idle_deadzone, self.refractory_ticks, self.initiate_refractory_ticks);
        let hidden = self.s1.hidden;
        if !self.npcs.contains_key(npc_id) {
            self.npcs
                .insert(npc_id.to_string(), NpcS1State::new(hidden, self.s1.chunk_len));
        }
        let Self {
            s1,
            bridge,
            npcs,
            scratch,
            bridge_scratch,
            film_buf,
            decay_lut,
            ..
        } = self;
        let st = npcs.get_mut(npc_id).expect("inserted above");

        // Release pending latents ready at `tick`.
        while st.pending.front().is_some_and(|f| f.release_tick <= tick) {
            st.active_latent = st.pending.pop_front();
        }
        // Crisis override: suppress stale pre-crisis latents immediately.
        if crisis_override && in_crisis {
            st.pending.retain(|s| s.tick >= crisis_onset);
        }

        let mut use_film = false;
        if let (Some(slot), Some(br)) = (st.active_latent.as_mut(), bridge.as_ref()) {
            if crisis_override && in_crisis && slot.tick < crisis_onset {
                slot.alpha = 0.0;
            } else {
                let age_ms = ((tick - slot.tick).max(0) as f32) * (1000.0 / 30.0);
                let decay = (-age_ms / stale_tau).exp();
                slot.alpha = (slot.alpha + ramp).min(max_alpha);
                let w = slot.alpha * decay;
                if w > 1e-4 {
                    br.deltas_into(&slot.z_h, age_ms, film_buf, bridge_scratch);
                    for v in film_buf.iter_mut() {
                        *v *= w;
                    }
                    use_film = true;
                }
            }
        }

        let (int_logit, init_logit) = s1.step_into(
            obs,
            cond,
            &mut st.hidden,
            if use_film { Some(film_buf.as_slice()) } else { None },
            scratch,
        );
        let chunk = &scratch.chunk;

        // Rotate chunk motion into world frame and update ACT ensemble.
        let k = s1.chunk_len;
        let ad = s1.action_dim;
        let c = heading.cos() as f32;
        let s = heading.sin() as f32;
        let buf = &mut st.ens;
        if buf.last_tick == i64::MIN || tick <= buf.last_tick || (tick - buf.last_tick) as usize >= k {
            buf.clear();
        } else {
            buf.shift_left((tick - buf.last_tick) as usize);
        }
        buf.last_tick = tick;
        for step_idx in 0..k {
            let base = step_idx * ad;
            let (v0, v1, f0, f1) = (chunk[base], chunk[base + 1], chunk[base + 2], chunk[base + 3]);
            let w = decay_lut[step_idx];
            buf.acc[step_idx][0] += (v0 * c - v1 * s) * w;
            buf.acc[step_idx][1] += (v0 * s + v1 * c) * w;
            buf.acc[step_idx][2] += (f0 * c - f1 * s) * w;
            buf.acc[step_idx][3] += (f0 * s + f1 * c) * w;
            buf.w[step_idx] += w;
        }

        let inv_w = if buf.w[0] > 1e-8 { 1.0 / buf.w[0] } else { 1.0 };
        let mut vx = (buf.acc[0][0] * inv_w * SPEED_NORM) as f64;
        let mut vy = (buf.acc[0][1] * inv_w * SPEED_NORM) as f64;
        let fc = (buf.acc[0][2] * inv_w) as f64;
        let fs = (buf.acc[0][3] * inv_w) as f64;

        let spd = vx.hypot(vy);
        if spd < idle_deadzone as f64 {
            vx = 0.0;
            vy = 0.0;
        } else if spd > max_speed && max_speed > 0.0 {
            let sc = max_speed / spd;
            vx *= sc;
            vy *= sc;
        }
        let mut facing_rad = if fc.hypot(fs) > 1e-4 { fs.atan2(fc) } else { heading };
        facing_rad = (facing_rad + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;

        // Discrete heads from the unblended step-0 slice.
        let (misc_action, discrete_action, discrete_idx) = match s1.version {
            S1Version::V2 => (MISC_ACTIONS[argmax(&chunk[4..4 + MISC_ACTIONS.len()])], None, 0),
            S1Version::V3 => {
                let di = argmax(&chunk[S1_MOTION_DIM..S1_MOTION_DIM + N_S1_V3_ACTIONS]);
                (v3_action_to_legacy_misc(di), Some(S1_V3_ACTIONS[di]), di)
            }
        };

        // Rising-edge refractory gates.
        let prob = sigmoid(int_logit);
        let fired = prob > s1.interrupt_threshold
            && st.last_prob <= s1.interrupt_threshold
            && (tick - st.last_fire) >= refractory;
        st.last_prob = prob;
        if fired {
            st.last_fire = tick;
        }
        let (beta_initiate, initiate_fired) = if s1.initiate_width > 0 {
            let p = sigmoid(init_logit);
            let f = p > s1.initiate_threshold
                && st.last_init_prob <= s1.initiate_threshold
                && (tick - st.last_init_fire) >= init_refractory;
            st.last_init_prob = p;
            if f {
                st.last_init_fire = tick;
            }
            (p, f)
        } else {
            (0.0, false)
        };

        S1StepOutput {
            vx,
            vy,
            facing_rad,
            misc_action,
            interrupt_prob: prob,
            interrupt_fired: fired,
            discrete_action,
            discrete_idx,
            beta_initiate,
            initiate_fired,
        }
    }
}

/// Deterministic synthetic S1 weights (any version) as ONNX initializers — used by tests and the
/// `--s1-synthetic` dev path to exercise the v3 inference path before Neon's export lands.
pub fn synthetic_s1_onnx(version: S1Version, hidden: usize, chunk_len: usize, seed: u64) -> Vec<u8> {
    use crate::contract::ONNX_V3_EXTRA_INITIALIZERS;
    let obs = version.obs_dim();
    let cond = version.cond_dim();
    let ad = match version {
        S1Version::V2 => ACTION_DIM,
        S1Version::V3 => S1_V3_ACTION_DIM,
    };
    let iw = 16usize;
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((state >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 2.0 * scale
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<i64>, Vec<f32>)> = vec![
        ("model.obs_mean".into(), vec![obs as i64], vec![0.0; obs]),
        ("model.obs_std".into(), vec![obs as i64], vec![1.0; obs]),
        ("model.cond_mean".into(), vec![cond as i64], vec![0.0; cond]),
        ("model.cond_std".into(), vec![cond as i64], vec![1.0; cond]),
    ];
    let lin = |name: &str, out: usize, inp: usize, rnd: &mut dyn FnMut(usize, f32) -> Vec<f32>| {
        vec![
            (format!("{name}.weight"), vec![out as i64, inp as i64], rnd(out * inp, 0.15)),
            (format!("{name}.bias"), vec![out as i64], rnd(out, 0.05)),
        ]
    };
    t.extend(lin("model.inp.0", hidden, obs, &mut rnd));
    t.extend(lin("model.film_in.proj", 2 * hidden, cond, &mut rnd));
    t.push(("model.cell.weight_ih".into(), vec![3 * hidden as i64, hidden as i64], rnd(3 * hidden * hidden, 0.15)));
    t.push(("model.cell.weight_hh".into(), vec![3 * hidden as i64, hidden as i64], rnd(3 * hidden * hidden, 0.15)));
    t.push(("model.cell.bias_ih".into(), vec![3 * hidden as i64], rnd(3 * hidden, 0.05)));
    t.push(("model.cell.bias_hh".into(), vec![3 * hidden as i64], rnd(3 * hidden, 0.05)));
    t.extend(lin("model.film_out.proj", 2 * hidden, cond, &mut rnd));
    t.extend(lin("model.step_head", ad, hidden, &mut rnd));
    t.extend(lin("model.chunk_head", (chunk_len - 1) * ad, hidden, &mut rnd));
    t.extend(lin("model.interrupt.net.0", iw, hidden, &mut rnd));
    t.push(("model.interrupt.net.2.weight".into(), vec![1, iw as i64], rnd(iw, 0.5)));
    t.push(("model.interrupt.net.2.bias".into(), vec![1], vec![0.0]));
    if version == S1Version::V3 {
        t.push((ONNX_V3_EXTRA_INITIALIZERS[0].into(), vec![iw as i64, hidden as i64], rnd(iw * hidden, 0.15)));
        t.push((ONNX_V3_EXTRA_INITIALIZERS[1].into(), vec![iw as i64], rnd(iw, 0.05)));
        t.push((ONNX_V3_EXTRA_INITIALIZERS[2].into(), vec![1, iw as i64], rnd(iw, 0.5)));
        t.push((ONNX_V3_EXTRA_INITIALIZERS[3].into(), vec![1], vec![0.0]));
    }
    crate::ml::onnx_weights::write_onnx_weights(
        &t,
        &[
            ("interrupt_threshold".into(), "0.7".into()),
            ("initiate_threshold".into(), "0.6".into()),
            ("producer".into(), "npc-bench synthetic".into()),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{COND_DIM_V3, OBS_DIM_V3};

    fn repo() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn onnx_v2_checkpoint_matches_native_bin() {
        let bin = repo().join("game/assets/runtime/s1_v3_bridged.bin");
        let onnx = repo().join("checkpoints/exp_bridge_v3/s1_v3_bridged.onnx");
        if !bin.is_file() || !onnx.is_file() {
            eprintln!("skipping: checkpoints not present");
            return;
        }
        let a = S1GruModel::load_any(&bin, Some(S1Version::V2)).unwrap();
        let b = S1GruModel::load_any(&onnx, Some(S1Version::V2)).unwrap();
        assert_eq!((a.obs_dim, a.cond_dim, a.hidden, a.chunk_len, a.action_dim), (b.obs_dim, b.cond_dim, b.hidden, b.chunk_len, b.action_dim));
        let obs: Vec<f32> = (0..OBS_DIM).map(|i| ((i as f32) * 0.37).sin() * 0.5).collect();
        let cond = obs[56..].to_vec();
        let h0 = vec![0.0f32; a.hidden];
        let (ca, la, ha) = a.step_one(&obs, &cond, &h0, None);
        let (cb, lb, hb) = b.step_one(&obs, &cond, &h0, None);
        let maxd = ca.iter().zip(&cb).chain(ha.iter().zip(&hb)).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(maxd < 1e-5, "onnx vs bin drift {maxd}");
        assert!((la - lb).abs() < 1e-5);
        // The other exported v2 graph loads too (same contract).
        let other = repo().join("checkpoints/exp_bridge_v3/s1_gru_v2_bridged.onnx");
        if other.is_file() {
            assert_eq!(S1GruModel::load_any(&other, None).unwrap().version, S1Version::V2);
        }
    }

    #[test]
    fn trained_v3_winner_loads_with_calibrated_thresholds() {
        let p = repo().join("checkpoints/exp_s1_v3/s1_winner_v3.onnx");
        if !p.is_file() {
            eprintln!("skipping: {} not present", p.display());
            return;
        }
        let m = S1GruModel::load_any(&p, Some(S1Version::V3)).unwrap();
        assert_eq!((m.obs_dim, m.cond_dim, m.action_dim), (OBS_DIM_V3, COND_DIM_V3, S1_V3_ACTION_DIM));
        assert_eq!((m.hidden, m.chunk_len, m.interrupt_width, m.initiate_width), (224, 16, 64, 64));
        assert!((m.interrupt_threshold - 0.920).abs() < 1e-6, "interrupt {}", m.interrupt_threshold);
        assert!((m.initiate_threshold - 0.925).abs() < 1e-6, "initiate {}", m.initiate_threshold);
        // Default resolution picks it up from the repo root without any CLI flags.
        assert_eq!(S1Version::auto_detect(&repo()), S1Version::V3);
        let mut rt = BridgedS1Runtime::load_versioned(&p, None, Some(S1Version::V3)).unwrap();
        assert_eq!(rt.version(), S1Version::V3);
        // Allocation-free path: repeated steps reuse the same scratch buffers.
        let obs: Vec<f32> = (0..OBS_DIM_V3).map(|i| ((i as f32) * 0.21).cos() * 0.4).collect();
        let cond = obs[crate::contract::COND_OFFSET_IN_OBS..].to_vec();
        let mut h = vec![0.0f32; m.hidden];
        let chunk_ptr = rt.scratch.chunk.as_ptr();
        for _ in 0..8 {
            let (li, lt) = rt.s1.step_into(&obs, &cond, &mut h, None, &mut rt.scratch);
            assert!(li.is_finite() && lt.is_finite());
        }
        assert_eq!(chunk_ptr, rt.scratch.chunk.as_ptr(), "scratch must not reallocate");
        assert!(h.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn v3_synthetic_onnx_runs_dual_gates_and_rejects_wrong_version() {
        let dir = std::env::temp_dir().join(format!("npc_bench_s1v3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s1_synthetic_v3.onnx");
        std::fs::write(&p, synthetic_s1_onnx(S1Version::V3, 24, 4, 7)).unwrap();
        assert!(BridgedS1Runtime::load_versioned(&p, None, Some(S1Version::V2)).is_err());
        let mut rt = BridgedS1Runtime::load_versioned(&p, None, Some(S1Version::V3)).unwrap();
        assert_eq!(rt.version(), S1Version::V3);
        let mut saw_discrete = std::collections::HashSet::new();
        for t in 0..60 {
            let obs: Vec<f32> = (0..OBS_DIM_V3).map(|i| ((i + t) as f32 * 0.11).sin()).collect();
            let cond = obs[56..].to_vec();
            assert_eq!(cond.len(), COND_DIM_V3);
            let out = rt.step_npc("npc", t as i64, 0.3, 3.0, &obs, &cond, (false, -1));
            assert!(out.vx.is_finite() && out.vy.is_finite() && out.facing_rad.is_finite());
            assert!((0.0..=1.0).contains(&out.beta_initiate));
            saw_discrete.insert(out.discrete_action.expect("v3 discrete head"));
        }
        assert!(!saw_discrete.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_runtime_step_is_stable_across_reuse() {
        let dir = std::env::temp_dir().join(format!("npc_bench_s1v2_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s1_synthetic_v2.onnx");
        std::fs::write(&p, synthetic_s1_onnx(S1Version::V2, 16, 3, 3)).unwrap();
        let m = S1GruModel::load_any(&p, Some(S1Version::V2)).unwrap();
        let obs = vec![0.2f32; OBS_DIM];
        let cond = vec![0.1f32; COND_DIM];
        let h0 = vec![0.0f32; m.hidden];
        let (c1, l1, _) = m.step_one(&obs, &cond, &h0, None);
        let mut s = S1Scratch::for_model(&m);
        let mut st = h0.clone();
        let (l2, init) = m.step_into(&obs, &cond, &mut st, None, &mut s);
        assert_eq!(c1, s.chunk);
        assert_eq!(l1, l2);
        assert!(init.is_infinite());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
