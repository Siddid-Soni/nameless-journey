//! Pure-Rust `GRUFiLMPolicy` + `LatentBridge` MLP + ACT temporal ensemble.
//!
//! Loads `game/assets/runtime/s1_v3_bridged.bin` and `game/assets/runtime/bridge_v3_s3b.bin`
//! exported by `scripts/export_rust_assets.py`. Zero Python, zero ONNX Runtime, zero PyTorch:
//! stepping 25 NPCs takes < 0.15 ms on CPU.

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
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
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
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / n;
    let mut var_sum = 0.0f32;
    for &v in x {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0 / (var_sum / n + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

/// Frozen `GRUFiLMPolicy` weights.
#[derive(Debug, Clone)]
pub struct S1GruModel {
    pub obs_dim: usize,
    pub cond_dim: usize,
    pub action_dim: usize,
    pub chunk_len: usize,
    pub hidden: usize,
    pub interrupt_width: usize,
    pub interrupt_threshold: f32,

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
}

impl S1GruModel {
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open S1 {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read S1 magic: {e}"))?;
        if &magic != b"SMRS1V01" {
            return Err(format!("bad S1 magic in {}", path.display()));
        }
        let obs_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let cond_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let action_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let chunk_len = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let hidden = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let interrupt_width = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let interrupt_threshold = read_f32(&mut r).map_err(|e| e.to_string())?;

        let mut rf = |n: usize| read_f32_vec(&mut r, n).map_err(|e| format!("read S1 tensor: {e}"));
        Ok(Self {
            obs_dim,
            cond_dim,
            action_dim,
            chunk_len,
            hidden,
            interrupt_width,
            interrupt_threshold,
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
        })
    }

    /// Single-NPC forward pass matching `GRUFiLMPolicy.step`.
    /// `film_deltas`: optional packed `[4 * hidden]` (`dg_in, db_in, dg_out, db_out`).
    /// Returns `(chunk [chunk_len * action_dim], interrupt_logit, next_hidden)`.
    pub fn step_one(
        &self,
        obs: &[f32],
        cond: &[f32],
        state: &[f32],
        film_deltas: Option<&[f32]>,
    ) -> (Vec<f32>, f32, Vec<f32>) {
        let h = self.hidden;
        let mut o = vec![0.0f32; self.obs_dim];
        for i in 0..self.obs_dim {
            o[i] = (obs[i] - self.obs_mean[i]) / self.obs_std[i];
        }
        let mut c = vec![0.0f32; self.cond_dim];
        for i in 0..self.cond_dim {
            c[i] = (cond[i] - self.cond_mean[i]) / self.cond_std[i];
        }

        let mut h_in = vec![0.0f32; h];
        linear(&self.inp_w, &self.inp_b, &o, &mut h_in);
        for v in &mut h_in {
            *v = silu(*v);
        }

        let mut film_in = vec![0.0f32; 2 * h];
        linear(&self.film_in_w, &self.film_in_b, &c, &mut film_in);
        let mut x = vec![0.0f32; h];
        if let Some(fd) = film_deltas {
            for i in 0..h {
                let g = film_in[i] + fd[i];
                let b = film_in[h + i] + fd[h + i];
                x[i] = (1.0 + g) * h_in[i] + b;
            }
        } else {
            for i in 0..h {
                x[i] = (1.0 + film_in[i]) * h_in[i] + film_in[h + i];
            }
        }

        // PyTorch nn.GRUCell: gates ordered (r, z, n)
        let mut gi = vec![0.0f32; 3 * h];
        let mut gh = vec![0.0f32; 3 * h];
        linear(&self.cell_w_ih, &self.cell_b_ih, &x, &mut gi);
        linear(&self.cell_w_hh, &self.cell_b_hh, state, &mut gh);
        let mut next_h = vec![0.0f32; h];
        for i in 0..h {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[h + i] + gh[h + i]);
            let n = (gi[2 * h + i] + r * gh[2 * h + i]).tanh();
            next_h[i] = (1.0 - z) * n + z * state[i];
        }

        let mut film_out = vec![0.0f32; 2 * h];
        linear(&self.film_out_w, &self.film_out_b, &c, &mut film_out);
        let mut z_out = vec![0.0f32; h];
        if let Some(fd) = film_deltas {
            for i in 0..h {
                let g = film_out[i] + fd[2 * h + i];
                let b = film_out[h + i] + fd[3 * h + i];
                z_out[i] = (1.0 + g) * next_h[i] + b;
            }
        } else {
            for i in 0..h {
                z_out[i] = (1.0 + film_out[i]) * next_h[i] + film_out[h + i];
            }
        }

        let mut chunk = vec![0.0f32; self.chunk_len * self.action_dim];
        linear(
            &self.step_head_w,
            &self.step_head_b,
            &z_out,
            &mut chunk[0..self.action_dim],
        );
        linear(
            &self.chunk_head_w,
            &self.chunk_head_b,
            &z_out,
            &mut chunk[self.action_dim..],
        );

        let mut int_h = vec![0.0f32; self.interrupt_width];
        linear(&self.int_w0, &self.int_b0, &z_out, &mut int_h);
        for v in &mut int_h {
            *v = silu(*v);
        }
        let mut int_logit = [0.0f32; 1];
        linear(&self.int_w2, &self.int_b2, &int_h, &mut int_logit);

        (chunk, int_logit[0], next_h)
    }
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
        let s2_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let cond_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let s1_hidden = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let bottleneck = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let mix_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let pe_dim = read_u32(&mut r).map_err(|e| e.to_string())? as usize;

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

    pub fn deltas_from_zh(&self, z_h: &[f32], staleness_ms: f32) -> Vec<f32> {
        let out_dim = 4 * self.s1_hidden;
        if self.zero_head {
            return vec![0.0f32; out_dim];
        }
        let s = if staleness_ms.is_finite() {
            staleness_ms.clamp(0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS
        } else {
            1.0
        };
        let mut cat = Vec::with_capacity(self.bottleneck + self.pe_dim);
        cat.extend_from_slice(z_h);
        for &w in &self.pe_freqs {
            let ang = w * s;
            cat.push(ang.sin());
            cat.push(ang.cos());
        }
        let mut mixed = vec![0.0f32; self.mix_dim];
        linear(&self.mix_proj_w, &self.mix_proj_b, &cat, &mut mixed);
        let mut mn = vec![0.0f32; self.mix_dim];
        layer_norm(&mixed, &self.m_norm_w, &self.m_norm_b, 1e-5, &mut mn);
        for v in &mut mn {
            *v = silu(*v);
        }
        let mut deltas = vec![0.0f32; out_dim];
        linear(&self.delta_w, &self.delta_b, &mn, &mut deltas);
        deltas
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
    /// Circular/rolling accumulator over next `chunk_len` ticks: `[K][4]` (world vx, vy, cos, sin)
    acc: Vec<[f32; 4]>,
    w: Vec<f32>,
    count: usize,
    last_tick: i64,
}

impl EnsembleBuf {
    fn new(k: usize) -> Self {
        Self {
            acc: vec![[0.0; 4]; k],
            w: vec![0.0; k],
            count: 0,
            last_tick: i64::MIN,
        }
    }

    fn clear(&mut self) {
        for v in &mut self.acc {
            *v = [0.0; 4];
        }
        for w in &mut self.w {
            *w = 0.0;
        }
        self.count = 0;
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
        for i in 0..(k - shift) {
            self.acc[i] = self.acc[i + shift];
            self.w[i] = self.w[i + shift];
        }
        for i in (k - shift)..k {
            self.acc[i] = [0.0; 4];
            self.w[i] = 0.0;
        }
        self.count = self.count.saturating_sub(shift);
    }
}

/// Output of one bridged System-1 step for one NPC.
#[derive(Debug, Clone)]
pub struct S1StepOutput {
    pub vx: f64,
    pub vy: f64,
    pub facing_rad: f64,
    pub misc_action: &'static str,
    pub interrupt_prob: f32,
    pub interrupt_fired: bool,
}

/// Stateful per-NPC bridged S1 runtime (ACT temporal ensemble + latent bridge ramp + crisis override).
pub struct BridgedS1Runtime {
    pub s1: S1GruModel,
    pub bridge: LatentBridgeModel,
    pub ensemble_decay: f32,
    pub refractory_ticks: i64,
    pub idle_deadzone: f32,
    pub max_alpha: f32,
    pub ramp: f32,
    pub stale_tau_ms: f32,
    pub crisis_override: bool,
    decay_lut: Vec<f32>,

    hidden: HashMap<String, Vec<f32>>,
    ens: HashMap<String, EnsembleBuf>,
    last_prob: HashMap<String, f32>,
    last_fire: HashMap<String, i64>,
    active_latent: HashMap<String, LatentSlot>,
    pending_latents: HashMap<String, VecDeque<LatentSlot>>,
}

impl BridgedS1Runtime {
    pub fn load(s1_path: &Path, bridge_path: &Path) -> Result<Self, String> {
        let s1 = S1GruModel::load(s1_path)?;
        let bridge = LatentBridgeModel::load(bridge_path)?;
        let ensemble_decay = 0.35f32;
        let decay_lut = (0..s1.chunk_len)
            .map(|a| (-ensemble_decay * a as f32).exp())
            .collect();
        Ok(Self {
            s1,
            bridge,
            ensemble_decay,
            refractory_ticks: 15,
            idle_deadzone: 0.06,
            max_alpha: 1.0,
            ramp: 0.25,
            stale_tau_ms: 2000.0,
            crisis_override: true,
            decay_lut,
            hidden: HashMap::new(),
            ens: HashMap::new(),
            last_prob: HashMap::new(),
            last_fire: HashMap::new(),
            active_latent: HashMap::new(),
            pending_latents: HashMap::new(),
        })
    }

    pub fn reset(&mut self) {
        self.hidden.clear();
        self.ens.clear();
        self.last_prob.clear();
        self.last_fire.clear();
        self.active_latent.clear();
        self.pending_latents.clear();
    }

    pub fn push_latent(&mut self, npc_id: &str, h_t: &[f32], tick: i64, release_tick: Option<i64>) {
        if h_t.len() != self.bridge.s2_dim {
            return;
        }
        let z_h = self.bridge.encode_h(h_t);
        let rel = release_tick.unwrap_or(tick);
        let slot = LatentSlot {
            z_h,
            tick,
            release_tick: rel,
            alpha: 0.0,
        };
        if rel <= tick {
            self.active_latent.insert(npc_id.to_string(), slot);
        } else {
            self.pending_latents
                .entry(npc_id.to_string())
                .or_default()
                .push_back(slot);
        }
    }

    /// Step one NPC given its encoded `(obs[111], cond[55])`, current heading, tick,
    /// `max_speed`, and crisis reflex flag `(is_crisis, crisis_onset_tick)`.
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
        // Release any pending latents ready at `tick`.
        if let Some(q) = self.pending_latents.get_mut(npc_id) {
            while let Some(front) = q.front() {
                if front.release_tick <= tick {
                    let slot = q.pop_front().unwrap();
                    self.active_latent.insert(npc_id.to_string(), slot);
                } else {
                    break;
                }
            }
        }

        // Crisis override: suppress stale pre-crisis latent immediately.
        let (in_crisis, crisis_onset) = crisis;
        if self.crisis_override && in_crisis {
            if let Some(q) = self.pending_latents.get_mut(npc_id) {
                q.retain(|s| s.tick >= crisis_onset);
            }
        }

        let film_deltas: Option<Vec<f32>> = if let Some(slot) = self.active_latent.get_mut(npc_id) {
            if self.crisis_override && in_crisis && slot.tick < crisis_onset {
                slot.alpha = 0.0;
                None
            } else {
                let age_ms = ((tick - slot.tick).max(0) as f32) * (1000.0 / 30.0);
                let decay = (-age_ms / self.stale_tau_ms).exp();
                slot.alpha = (slot.alpha + self.ramp).min(self.max_alpha);
                let w = slot.alpha * decay;
                if w > 1e-4 {
                    let mut d = self.bridge.deltas_from_zh(&slot.z_h, age_ms);
                    for v in &mut d {
                        *v *= w;
                    }
                    Some(d)
                } else {
                    None
                }
            }
        } else {
            None
        };

        let h_dim = self.s1.hidden;
        let state = self
            .hidden
            .entry(npc_id.to_string())
            .or_insert_with(|| vec![0.0f32; h_dim]);
        let (chunk, int_logit, next_h) = self
            .s1
            .step_one(obs, cond, state, film_deltas.as_deref());
        *state = next_h;

        // Rotate chunk[0..K] motion into world frame and update ACT ensemble.
        let k = self.s1.chunk_len;
        let ad = self.s1.action_dim;
        let c = heading.cos() as f32;
        let s = heading.sin() as f32;
        let buf = self
            .ens
            .entry(npc_id.to_string())
            .or_insert_with(|| EnsembleBuf::new(k));
        if buf.last_tick == i64::MIN || tick <= buf.last_tick || (tick - buf.last_tick) as usize >= k {
            buf.clear();
        } else {
            buf.shift_left((tick - buf.last_tick) as usize);
        }
        buf.last_tick = tick;
        for step_idx in 0..k {
            let base = step_idx * ad;
            let v0 = chunk[base];
            let v1 = chunk[base + 1];
            let f0 = chunk[base + 2];
            let f1 = chunk[base + 3];
            let w = self.decay_lut[step_idx];
            buf.acc[step_idx][0] += (v0 * c - v1 * s) * w;
            buf.acc[step_idx][1] += (v0 * s + v1 * c) * w;
            buf.acc[step_idx][2] += (f0 * c - f1 * s) * w;
            buf.acc[step_idx][3] += (f0 * s + f1 * c) * w;
            buf.w[step_idx] += w;
        }
        buf.count = (buf.count + 1).min(k);

        let inv_w = if buf.w[0] > 1e-8 { 1.0 / buf.w[0] } else { 1.0 };
        let mut vx = (buf.acc[0][0] * inv_w * SPEED_NORM) as f64;
        let mut vy = (buf.acc[0][1] * inv_w * SPEED_NORM) as f64;
        let fc = (buf.acc[0][2] * inv_w) as f64;
        let fs = (buf.acc[0][3] * inv_w) as f64;

        let spd = vx.hypot(vy);
        if spd < self.idle_deadzone as f64 {
            vx = 0.0;
            vy = 0.0;
        } else if spd > max_speed && max_speed > 0.0 {
            let sc = max_speed / spd;
            vx *= sc;
            vy *= sc;
        }

        let mut facing_rad = if fc.hypot(fs) > 1e-4 {
            fs.atan2(fc)
        } else {
            heading
        };
        facing_rad = (facing_rad + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;

        // Discrete misc action from unblended step-0 slice [4..12].
        let mut best_misc = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for m in 0..MISC_ACTIONS.len() {
            let v = chunk[4 + m];
            if v > best_v {
                best_v = v;
                best_misc = m;
            }
        }

        // Rising-edge refractory interrupt head.
        let prob = sigmoid(int_logit);
        let prev_p = self.last_prob.insert(npc_id.to_string(), prob).unwrap_or(0.0);
        let last_f = *self.last_fire.get(npc_id).unwrap_or(&-999999);
        let fired = prob > self.s1.interrupt_threshold
            && prev_p <= self.s1.interrupt_threshold
            && (tick - last_f) >= self.refractory_ticks;
        if fired {
            self.last_fire.insert(npc_id.to_string(), tick);
        }

        S1StepOutput {
            vx,
            vy,
            facing_rad,
            misc_action: MISC_ACTIONS[best_misc],
            interrupt_prob: prob,
            interrupt_fired: fired,
        }
    }
}
