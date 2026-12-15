//! Procedural in-memory retro SFX.
//!
//! Each effect is synthesised once at startup into a tiny 16-bit mono PCM WAV buffer and
//! registered as an `AudioSource` in `Assets<AudioSource>`. Playback spawns a self-despawning
//! `AudioPlayer`. If no audio device exists, Bevy's audio backend simply logs and every play
//! request becomes a harmless no-op.
//!
//! A quiet looping harbor ambience (low-passed tide wash, plus soft rain patter during the
//! `rain` beat) runs underneath, faded by `ui.muted` and silent until the title is dismissed.

use crate::state::{Session, UiState};
use bevy::audio::Volume;
use bevy::prelude::*;
use std::sync::Arc;

const SR: u32 = 22_050;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sfx {
    Blip,
    Footstep,
    Coin,
    Gate,
    Sting,
    Bell,
    Click,
    Slash,
    Heavy,
    Hit,
    Parry,
    Block,
    Dodge,
    Heal,
    Pickup,
    Branch,
    /// Witness running: sharp tense double-note sting.
    Witness,
    /// Wanted: deep brass + bell chord.
    Wanted,
    /// Greet: warm wooden chime.
    Greet,
    /// Antagonize: low gritty rasp.
    Antagonize,
    /// Defuse: soft resolving two-note chord.
    Defuse,
    /// Shoulder bump: dull cloth thump.
    Bump,
    /// Lantern lit: breathy match-flare whoosh.
    Lantern,
    /// World event: distant harbor horn.
    Event,
}

#[derive(Resource, Default)]
pub struct SfxBank {
    pub blip: Handle<AudioSource>,
    pub footstep: Handle<AudioSource>,
    pub coin: Handle<AudioSource>,
    pub gate: Handle<AudioSource>,
    pub sting: Handle<AudioSource>,
    pub bell: Handle<AudioSource>,
    pub click: Handle<AudioSource>,
    pub slash: Handle<AudioSource>,
    pub heavy: Handle<AudioSource>,
    pub hit: Handle<AudioSource>,
    pub parry: Handle<AudioSource>,
    pub block: Handle<AudioSource>,
    pub dodge: Handle<AudioSource>,
    pub heal: Handle<AudioSource>,
    pub pickup: Handle<AudioSource>,
    pub branch: Handle<AudioSource>,
    pub witness: Handle<AudioSource>,
    pub wanted: Handle<AudioSource>,
    pub greet: Handle<AudioSource>,
    pub antagonize: Handle<AudioSource>,
    pub defuse: Handle<AudioSource>,
    pub bump: Handle<AudioSource>,
    pub lantern: Handle<AudioSource>,
    pub event: Handle<AudioSource>,
}

/// Which looping ambience bed an entity plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbienceKind {
    Tide,
    Rain,
}

/// A looping ambience player; `level` is the smoothed linear volume currently applied.
#[derive(Component)]
pub struct AmbienceLoop {
    pub kind: AmbienceKind,
    pub level: f32,
}

/// Target linear volume for an ambience bed (0 while muted or on the title screen).
pub fn ambience_target(kind: AmbienceKind, beat: &str, muted: bool, started: bool) -> f32 {
    if muted || !started {
        return 0.0;
    }
    match kind {
        AmbienceKind::Tide => {
            if beat == "rain" {
                0.16
            } else {
                0.2
            }
        }
        AmbienceKind::Rain => {
            if beat == "rain" {
                0.26
            } else {
                0.0
            }
        }
    }
}

/// Queue of effects requested this frame (written by gameplay systems).
#[derive(Resource, Default)]
pub struct SfxQueue {
    pub pending: Vec<Sfx>,
    last_blip_s: f64,
}

impl SfxQueue {
    pub fn play(&mut self, s: Sfx) {
        if self.pending.len() < 16 {
            self.pending.push(s);
        }
    }
}

pub struct SfxPlugin;

impl Plugin for SfxPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SfxQueue>()
            .add_systems(Startup, build_bank)
            .add_systems(PostUpdate, (play_queued, update_ambience));
    }
}

/// Simple deterministic noise.
fn noise(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x & 0xFFFF) as f32 / 32_768.0 - 1.0
}

fn env(t: f32, attack: f32, decay: f32) -> f32 {
    if t < attack {
        t / attack.max(1e-4)
    } else {
        (-(t - attack) / decay.max(1e-4)).exp()
    }
}

fn square(phase: f32) -> f32 {
    if phase.fract() < 0.5 { 1.0 } else { -1.0 }
}

fn synth(dur: f32, mut f: impl FnMut(f32, u32) -> f32) -> Vec<f32> {
    let n = (dur * SR as f32) as u32;
    (0..n).map(|i| f(i as f32 / SR as f32, i)).collect()
}

fn to_wav(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&SR.to_le_bytes());
    out.extend_from_slice(&(SR * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32_000.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn source(samples: Vec<f32>) -> AudioSource {
    AudioSource {
        bytes: Arc::from(to_wav(&samples).into_boxed_slice()),
    }
}

pub fn make_blip() -> Vec<f32> {
    synth(0.05, |t, _| square(t * 880.0) * env(t, 0.002, 0.018) * 0.22)
}

pub fn make_footstep() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.07, move |t, i| {
        lp += (noise(i) - lp) * 0.18;
        lp * env(t, 0.003, 0.02) * 0.9
    })
}

pub fn make_coin() -> Vec<f32> {
    synth(0.32, |t, _| {
        let f = if t < 0.07 { 1318.5 } else { 1975.5 };
        let tt = if t < 0.07 { t } else { t - 0.07 };
        square(t * f) * env(tt, 0.002, 0.09) * 0.18
    })
}

pub fn make_gate() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.45, move |t, i| {
        lp += (noise(i) - lp) * 0.35;
        let metal = (t * 220.0 * std::f32::consts::TAU).sin() * 0.5
            + (t * 331.0 * std::f32::consts::TAU).sin() * 0.35;
        (lp * env(t, 0.002, 0.04) * 0.8 + metal * env(t, 0.004, 0.16) * 0.35) * 0.8
    })
}

pub fn make_sting() -> Vec<f32> {
    synth(0.38, |t, _| {
        let f = 740.0 - t * 900.0;
        let ph = t * f;
        (square(ph) * 0.5 + square(ph * 1.5) * 0.3) * env(t, 0.003, 0.14) * 0.22
    })
}

pub fn make_bell() -> Vec<f32> {
    synth(1.6, |t, _| {
        let tau = std::f32::consts::TAU;
        let a = (t * 523.25 * tau).sin() * env(t, 0.003, 0.7);
        let b = (t * 1306.0 * tau).sin() * env(t, 0.002, 0.25) * 0.5;
        let c = (t * 2093.0 * tau).sin() * env(t, 0.001, 0.12) * 0.3;
        (a + b + c) * 0.32
    })
}

pub fn make_click() -> Vec<f32> {
    synth(0.025, |t, _| {
        square(t * 1600.0) * env(t, 0.001, 0.006) * 0.15
    })
}

const TAU: f32 = std::f32::consts::TAU;

/// Crisp high-passed metallic whoosh: band-swept noise plus a faint ringing edge.
pub fn make_slash() -> Vec<f32> {
    let (mut lp, mut prev_in, mut hp) = (0.0f32, 0.0f32, 0.0f32);
    synth(0.16, move |t, i| {
        let n = noise(i.wrapping_add(7_000));
        // Sweeping low-pass cutoff (opens fast, closes as the blade passes).
        let k = 0.25 + 0.6 * (1.0 - (t / 0.16)).max(0.0);
        lp += (n - lp) * k;
        // One-pole high-pass strips the body so it reads as air + steel.
        hp = 0.82 * (hp + lp - prev_in);
        prev_in = lp;
        let ring = (t * 2_900.0 * TAU).sin() * env(t, 0.004, 0.035) * 0.18;
        (hp * 1.6 * env(t, 0.012, 0.05) + ring) * 0.55
    })
}

/// Deep resonant cleave sweep: falling sine body with a noisy edge.
pub fn make_heavy() -> Vec<f32> {
    let mut lp = 0.0f32;
    let mut ph = 0.0f32;
    synth(0.34, move |t, i| {
        let f = 210.0 - t * 380.0;
        ph += f.max(60.0) / SR as f32;
        lp += (noise(i.wrapping_add(31)) - lp) * 0.22;
        let body = (ph * TAU).sin() * env(t, 0.02, 0.11) * 0.7;
        let edge = lp * env(t, 0.03, 0.08) * 0.9;
        (body + edge) * 0.6
    })
}

/// Punchy low-mid impact thud + crunch.
pub fn make_hit() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.16, move |t, i| {
        let f = 140.0 * (1.0 + 2.5 * (-t * 40.0).exp());
        let thud = (t * f * TAU).sin() * env(t, 0.001, 0.05);
        lp += (noise(i.wrapping_add(911)) - lp) * 0.5;
        let crunch = lp * env(t, 0.0005, 0.018);
        (thud * 0.75 + crunch * 0.6).clamp(-1.0, 1.0) * 0.7
    })
}

/// Bright ringing steel-on-steel clang (inharmonic partials, long shimmer).
pub fn make_parry() -> Vec<f32> {
    synth(0.6, |t, i| {
        let a = (t * 1_480.0 * TAU).sin() * env(t, 0.001, 0.22);
        let b = (t * 2_217.0 * TAU).sin() * env(t, 0.001, 0.16) * 0.7;
        let c = (t * 3_760.0 * TAU).sin() * env(t, 0.001, 0.09) * 0.45;
        let d = (t * 5_120.0 * TAU).sin() * env(t, 0.0005, 0.05) * 0.3;
        let click = noise(i) * env(t, 0.0003, 0.004);
        (a + b + c + d + click) * 0.28
    })
}

/// Dull woody / iron guard thump.
pub fn make_block() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.14, move |t, i| {
        lp += (noise(i.wrapping_add(4_242)) - lp) * 0.12;
        let knock = (t * 180.0 * TAU).sin() * env(t, 0.001, 0.03);
        let plate = (t * 620.0 * TAU).sin() * env(t, 0.001, 0.02) * 0.3;
        (knock * 0.6 + plate + lp * env(t, 0.001, 0.03) * 1.2) * 0.65
    })
}

/// Soft airy cloth-dash whoosh (swelling filtered noise).
pub fn make_dodge() -> Vec<f32> {
    let mut lp = 0.0f32;
    let mut lp2 = 0.0f32;
    synth(0.24, move |t, i| {
        lp += (noise(i.wrapping_add(77)) - lp) * 0.3;
        lp2 += (lp - lp2) * 0.3;
        let swell = (t / 0.24 * std::f32::consts::PI).sin().max(0.0);
        (lp - lp2) * 2.4 * swell * 0.5
    })
}

/// Warm ascending 3-note chime (C - E - G).
pub fn make_heal() -> Vec<f32> {
    synth(0.62, |t, _| {
        let notes = [(0.0f32, 523.25f32), (0.11, 659.25), (0.22, 783.99)];
        let mut v = 0.0;
        for (start, f) in notes {
            if t >= start {
                let tt = t - start;
                v += ((tt * f * TAU).sin() + 0.3 * (tt * f * 2.0 * TAU).sin()) * env(tt, 0.006, 0.2);
            }
        }
        v * 0.22
    })
}

/// Sparkly quick dual-tone.
pub fn make_pickup() -> Vec<f32> {
    synth(0.2, |t, _| {
        let f = if t < 0.06 { 1_568.0 } else { 2_349.3 };
        let tt = if t < 0.06 { t } else { t - 0.06 };
        let sparkle = (t * 4_186.0 * TAU).sin() * env(t, 0.001, 0.04) * 0.25;
        (square(t * f) * 0.6 + (t * f * TAU).sin() * 0.4) * env(tt, 0.002, 0.06) * 0.2 + sparkle * 0.2
    })
}

/// Dramatic low brass / bell story chord (minor chord swell with a bell strike on top).
pub fn make_branch() -> Vec<f32> {
    synth(1.8, |t, _| {
        let swell = (t / 0.25).min(1.0) * (-(t - 0.25).max(0.0) / 0.9).exp();
        let mut brass = 0.0;
        for (k, f) in [110.0f32, 130.81, 164.81, 220.0].into_iter().enumerate() {
            let ph = t * f;
            // Saw-ish brass: a few harmonics, slightly detuned per voice.
            let det = 1.0 + 0.002 * k as f32;
            brass += (ph * det * TAU).sin() + 0.5 * (ph * det * 2.0 * TAU).sin() + 0.25 * (ph * det * 3.0 * TAU).sin();
        }
        let bell = (t * 440.0 * TAU).sin() * env(t, 0.002, 0.6) * 0.6
            + (t * 1_108.0 * TAU).sin() * env(t, 0.002, 0.2) * 0.3;
        (brass * 0.07 * swell + bell * 0.3).clamp(-1.0, 1.0) * 0.85
    })
}

/// Tense double-note alert sting (rising minor second, square + sine).
pub fn make_witness() -> Vec<f32> {
    synth(0.42, |t, _| {
        let (start, f) = if t < 0.12 { (0.0, 880.0) } else { (0.12, 932.3) };
        let tt = t - start;
        let tone = square(t * f) * 0.45 + (t * f * 2.0 * TAU).sin() * 0.25;
        tone * env(tt, 0.002, 0.08) * 0.24
    })
}

/// Deep dramatic brass swell + heavy bell strike.
pub fn make_wanted() -> Vec<f32> {
    synth(1.25, |t, _| {
        let swell = (t / 0.12).min(1.0) * (-(t - 0.12).max(0.0) / 0.5).exp();
        let mut brass = 0.0;
        for (k, f) in [73.42f32, 87.31, 110.0, 146.83].into_iter().enumerate() {
            let det = 1.0 + 0.003 * k as f32;
            let ph = t * f * det;
            brass += (ph * TAU).sin() + 0.55 * (ph * 2.0 * TAU).sin() + 0.3 * (ph * 3.0 * TAU).sin();
        }
        let bell = (t * 293.7 * TAU).sin() * env(t, 0.002, 0.45) * 0.55 + (t * 741.0 * TAU).sin() * env(t, 0.001, 0.15) * 0.3;
        (brass * 0.085 * swell + bell * 0.32).clamp(-1.0, 1.0) * 0.85
    })
}

/// Warm gentle wooden chime (two soft marimba-like plucks).
pub fn make_greet() -> Vec<f32> {
    synth(0.45, |t, _| {
        let mut v = 0.0;
        for (start, f) in [(0.0f32, 587.33f32), (0.09, 783.99)] {
            if t >= start {
                let tt = t - start;
                v += ((tt * f * TAU).sin() + 0.35 * (tt * f * 4.0 * TAU).sin() * env(tt, 0.001, 0.02)) * env(tt, 0.003, 0.12);
            }
        }
        v * 0.2
    })
}

/// Low gritty percussive rasp (noise burst through a growling low pass).
pub fn make_antagonize() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.3, move |t, i| {
        lp += (noise(i.wrapping_add(13_131)) - lp) * 0.15;
        let growl = square(t * 92.0) * 0.4 + (t * 61.0 * TAU).sin() * 0.4;
        let grit = lp * 2.2 * (0.6 + 0.4 * square(t * 31.0));
        (growl * 0.5 + grit) * env(t, 0.006, 0.09) * 0.5
    })
}

/// Soft resolving two-note calm chord (sus4 -> major third).
pub fn make_defuse() -> Vec<f32> {
    synth(0.85, |t, _| {
        let first = if t < 0.22 { 1.0 } else { 0.0 };
        let fade_in = ((t - 0.18) / 0.08).clamp(0.0, 1.0);
        let root = (t * 392.0 * TAU).sin();
        let sus = (t * 523.25 * TAU).sin() * first;
        let third = (t * 493.88 * TAU).sin() * fade_in;
        (root * 0.5 + sus * 0.4 + third * 0.45) * env(t, 0.02, 0.32) * 0.26
    })
}

/// Dull cloth / shoulder thump.
pub fn make_bump() -> Vec<f32> {
    let mut lp = 0.0f32;
    synth(0.12, move |t, i| {
        lp += (noise(i.wrapping_add(2_024)) - lp) * 0.08;
        let body = (t * 95.0 * TAU).sin() * env(t, 0.002, 0.035);
        (body * 0.55 + lp * 3.0 * env(t, 0.001, 0.03)) * 0.6
    })
}

/// Warm breathy match-flare whoosh (swelling band noise + faint flame crackle).
pub fn make_lantern() -> Vec<f32> {
    let (mut lp, mut lp2) = (0.0f32, 0.0f32);
    synth(0.55, move |t, i| {
        lp += (noise(i.wrapping_add(555)) - lp) * 0.22;
        lp2 += (lp - lp2) * 0.12;
        let swell = (t / 0.08).min(1.0) * (-(t - 0.08).max(0.0) / 0.16).exp();
        let crackle = if noise(i.wrapping_mul(7)) > 0.985 { 0.5 } else { 0.0 } * env(t, 0.01, 0.2);
        ((lp - lp2) * 2.6 * swell + lp2 * 1.4 * swell + crackle * 0.3) * 0.5
    })
}

/// Atmospheric distant harbor horn with a soft nautical chime on top.
pub fn make_event() -> Vec<f32> {
    synth(1.4, |t, _| {
        let swell = (t / 0.3).min(1.0) * (-(t - 0.3).max(0.0) / 0.45).exp();
        let vib = 1.0 + 0.004 * (t * 5.0 * TAU).sin();
        let horn = (t * 110.0 * vib * TAU).sin() + 0.4 * (t * 220.0 * vib * TAU).sin() + 0.15 * (t * 330.0 * vib * TAU).sin();
        let chime = (t * 1_318.5 * TAU).sin() * env((t - 0.35).max(0.0), 0.002, 0.3) * if t > 0.35 { 1.0 } else { 0.0 };
        (horn * 0.18 * swell + chime * 0.08).clamp(-1.0, 1.0)
    })
}

/// Blend the tail of a loop buffer into its head so it repeats without a click.
fn seamless(mut v: Vec<f32>, fade: usize) -> Vec<f32> {
    let fade = fade.min(v.len() / 2);
    let n = v.len() - fade;
    for i in 0..fade {
        let k = i as f32 / fade as f32;
        v[i] = v[i] * k + v[n + i] * (1.0 - k);
    }
    v.truncate(n);
    v
}

/// 8 s low-passed tide wash: two slow swells (periods divide the loop, so it repeats cleanly).
pub fn make_tide_loop() -> Vec<f32> {
    let dur = 8.0f32;
    let (mut lp, mut lp2) = (0.0f32, 0.0f32);
    let raw = synth(dur + 0.5, move |t, i| {
        lp += (noise(i.wrapping_add(90_001)) - lp) * 0.04;
        lp2 += (lp - lp2) * 0.05;
        let swell = 0.55 + 0.3 * (t / dur * 2.0 * TAU).sin() + 0.15 * (t / dur * 3.0 * TAU + 1.3).sin();
        lp2 * 6.0 * swell
    });
    seamless(raw, (0.5 * SR as f32) as usize).into_iter().map(|x| x.clamp(-0.6, 0.6)).collect()
}

/// 4 s soft rain patter: band-limited hiss plus sparse droplet ticks.
pub fn make_rain_loop() -> Vec<f32> {
    let dur = 4.0f32;
    let (mut lp, mut prev, mut hp) = (0.0f32, 0.0f32, 0.0f32);
    let raw = synth(dur + 0.4, move |_t, i| {
        lp += (noise(i.wrapping_add(31_337)) - lp) * 0.35;
        hp = 0.9 * (hp + lp - prev);
        prev = lp;
        let drop = if noise(i.wrapping_mul(13).wrapping_add(5)) > 0.9965 { noise(i) * 0.6 } else { 0.0 };
        hp * 0.35 + drop
    });
    let mut lpd = 0.0f32;
    seamless(raw, (0.4 * SR as f32) as usize)
        .into_iter()
        .map(|x| {
            lpd += (x - lpd) * 0.5;
            lpd.clamp(-0.5, 0.5)
        })
        .collect()
}

fn build_bank(mut commands: Commands, mut sources: ResMut<Assets<AudioSource>>) {
    let bank = SfxBank {
        blip: sources.add(source(make_blip())),
        footstep: sources.add(source(make_footstep())),
        coin: sources.add(source(make_coin())),
        gate: sources.add(source(make_gate())),
        sting: sources.add(source(make_sting())),
        bell: sources.add(source(make_bell())),
        click: sources.add(source(make_click())),
        slash: sources.add(source(make_slash())),
        heavy: sources.add(source(make_heavy())),
        hit: sources.add(source(make_hit())),
        parry: sources.add(source(make_parry())),
        block: sources.add(source(make_block())),
        dodge: sources.add(source(make_dodge())),
        heal: sources.add(source(make_heal())),
        pickup: sources.add(source(make_pickup())),
        branch: sources.add(source(make_branch())),
        witness: sources.add(source(make_witness())),
        wanted: sources.add(source(make_wanted())),
        greet: sources.add(source(make_greet())),
        antagonize: sources.add(source(make_antagonize())),
        defuse: sources.add(source(make_defuse())),
        bump: sources.add(source(make_bump())),
        lantern: sources.add(source(make_lantern())),
        event: sources.add(source(make_event())),
    };
    commands.insert_resource(bank);
    // Ambience beds start silent; `update_ambience` fades them in once the wharf is entered.
    for (kind, samples) in [(AmbienceKind::Tide, make_tide_loop()), (AmbienceKind::Rain, make_rain_loop())] {
        commands.spawn((
            AudioPlayer(sources.add(source(samples))),
            PlaybackSettings::LOOP.with_volume(Volume::Linear(0.0)),
            AmbienceLoop { kind, level: 0.0 },
        ));
    }
}

/// Smoothly fade the ambience beds toward their beat / mute targets. With no audio device the
/// `AudioSink` never appears and this is a no-op.
fn update_ambience(
    time: Res<Time>,
    ui: Res<UiState>,
    session: Res<Session>,
    mut q: Query<(&mut AmbienceLoop, Option<&mut AudioSink>)>,
) {
    let k = 1.0 - (-time.delta_secs() * 1.5).exp();
    let beat = session.beat();
    for (mut amb, sink) in &mut q {
        let target = ambience_target(amb.kind, beat, ui.muted, ui.started);
        // Mute snaps; fades are gentle.
        amb.level = if ui.muted { 0.0 } else { amb.level + (target - amb.level) * k };
        if let Some(mut sink) = sink {
            let want = Volume::Linear(amb.level);
            if sink.volume() != want {
                sink.set_volume(want);
            }
        }
    }
}

fn play_queued(
    mut commands: Commands,
    mut queue: ResMut<SfxQueue>,
    bank: Option<Res<SfxBank>>,
    ui: Res<UiState>,
    time: Res<Time>,
) {
    if queue.pending.is_empty() {
        return;
    }
    let pending: Vec<Sfx> = std::mem::take(&mut queue.pending);
    let Some(bank) = bank else { return };
    if ui.muted {
        return;
    }
    let now = time.elapsed_secs_f64();
    let mut played = Vec::with_capacity(pending.len());
    for s in pending {
        if played.contains(&s) {
            continue; // de-duplicate within a frame
        }
        if s == Sfx::Blip {
            if now - queue.last_blip_s < 0.06 {
                continue;
            }
            queue.last_blip_s = now;
        }
        played.push(s);
        let (handle, vol) = match s {
            Sfx::Blip => (bank.blip.clone(), 0.45),
            Sfx::Footstep => (bank.footstep.clone(), 0.35),
            Sfx::Coin => (bank.coin.clone(), 0.6),
            Sfx::Gate => (bank.gate.clone(), 0.7),
            Sfx::Sting => (bank.sting.clone(), 0.6),
            Sfx::Bell => (bank.bell.clone(), 0.65),
            Sfx::Click => (bank.click.clone(), 0.4),
            Sfx::Slash => (bank.slash.clone(), 0.55),
            Sfx::Heavy => (bank.heavy.clone(), 0.7),
            Sfx::Hit => (bank.hit.clone(), 0.75),
            Sfx::Parry => (bank.parry.clone(), 0.7),
            Sfx::Block => (bank.block.clone(), 0.65),
            Sfx::Dodge => (bank.dodge.clone(), 0.5),
            Sfx::Heal => (bank.heal.clone(), 0.6),
            Sfx::Pickup => (bank.pickup.clone(), 0.55),
            Sfx::Branch => (bank.branch.clone(), 0.75),
            Sfx::Witness => (bank.witness.clone(), 0.6),
            Sfx::Wanted => (bank.wanted.clone(), 0.7),
            Sfx::Greet => (bank.greet.clone(), 0.5),
            Sfx::Antagonize => (bank.antagonize.clone(), 0.55),
            Sfx::Defuse => (bank.defuse.clone(), 0.5),
            Sfx::Bump => (bank.bump.clone(), 0.55),
            Sfx::Lantern => (bank.lantern.clone(), 0.45),
            Sfx::Event => (bank.event.clone(), 0.45),
        };
        commands.spawn((
            AudioPlayer(handle),
            PlaybackSettings::DESPAWN.with_volume(Volume::Linear(vol)),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_valid() {
        let w = to_wav(&make_blip());
        assert_eq!(&w[0..4], b"RIFF");
        assert_eq!(&w[8..12], b"WAVE");
        assert_eq!(w.len(), 44 + make_blip().len() * 2);
    }

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
    }

    #[test]
    fn combat_and_story_waveforms_are_sane() {
        let all: [(&str, Vec<f32>, f32, f32); 9] = [
            ("slash", make_slash(), 0.1, 0.25),
            ("heavy", make_heavy(), 0.25, 0.45),
            ("hit", make_hit(), 0.1, 0.25),
            ("parry", make_parry(), 0.4, 0.8),
            ("block", make_block(), 0.1, 0.2),
            ("dodge", make_dodge(), 0.15, 0.3),
            ("heal", make_heal(), 0.5, 0.8),
            ("pickup", make_pickup(), 0.15, 0.3),
            ("branch", make_branch(), 1.5, 2.0),
        ];
        for (name, w, min_s, max_s) in &all {
            let secs = w.len() as f32 / SR as f32;
            assert!((*min_s..=*max_s).contains(&secs), "{name}: {secs}s");
            assert!(w.iter().all(|x| x.is_finite()), "{name}: non-finite sample");
            let peak = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(peak > 0.02 && peak <= 1.0, "{name}: peak {peak}");
            assert!(rms(w) > 0.004, "{name}: silent (rms {})", rms(w));
            // Every effect decays: the final 10% is quieter than the loudest 10% window.
            let n = w.len() / 10;
            let tail = rms(&w[w.len() - n..]);
            let loudest = w.chunks(n.max(1)).map(rms).fold(0.0f32, f32::max);
            assert!(tail < loudest * 0.6, "{name}: no decay ({tail} vs {loudest})");
            let wav = to_wav(w);
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(wav.len(), 44 + w.len() * 2);
        }
    }

    #[test]
    fn slash_is_brighter_than_hit_and_heal_ascends() {
        // Zero-crossing rate as a crude brightness measure.
        let zcr = |v: &[f32]| v.windows(2).filter(|p| (p[0] >= 0.0) != (p[1] >= 0.0)).count() as f32 / v.len() as f32;
        assert!(zcr(&make_slash()) > zcr(&make_hit()) * 2.0);
        assert!(zcr(&make_parry()) > zcr(&make_block()));
        // The heal chime's later notes are higher pitched than its first.
        let h = make_heal();
        let seg = |a: f32, b: f32| zcr(&h[(a * SR as f32) as usize..(b * SR as f32) as usize]);
        assert!(seg(0.3, 0.45) > seg(0.02, 0.1));
    }

    #[test]
    fn living_harbor_waveforms_are_sane() {
        let all: [(&str, Vec<f32>, f32, f32); 8] = [
            ("witness", make_witness(), 0.3, 0.5),
            ("wanted", make_wanted(), 1.0, 1.4),
            ("greet", make_greet(), 0.3, 0.6),
            ("antagonize", make_antagonize(), 0.2, 0.4),
            ("defuse", make_defuse(), 0.6, 1.0),
            ("bump", make_bump(), 0.08, 0.2),
            ("lantern", make_lantern(), 0.4, 0.7),
            ("event", make_event(), 1.0, 1.6),
        ];
        for (name, w, min_s, max_s) in &all {
            let secs = w.len() as f32 / SR as f32;
            assert!((*min_s..=*max_s).contains(&secs), "{name}: {secs}s");
            assert!(w.iter().all(|x| x.is_finite()), "{name}: non-finite sample");
            let peak = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(peak > 0.02 && peak <= 1.0, "{name}: peak {peak}");
            assert!(rms(w) > 0.004, "{name}: silent (rms {})", rms(w));
            let n = w.len() / 10;
            let tail = rms(&w[w.len() - n..]);
            let loudest = w.chunks(n.max(1)).map(rms).fold(0.0f32, f32::max);
            assert!(tail < loudest * 0.6, "{name}: no decay ({tail} vs {loudest})");
        }
    }

    #[test]
    fn ambience_loops_are_quiet_seamless_and_mute_aware() {
        for (name, w, secs) in [("tide", make_tide_loop(), 8.0f32), ("rain", make_rain_loop(), 4.0)] {
            assert!((w.len() as f32 / SR as f32 - secs).abs() < 0.01, "{name}: length");
            assert!(w.iter().all(|x| x.is_finite() && x.abs() <= 0.6), "{name}: range");
            let r = rms(&w);
            assert!(r > 0.003 && r < 0.25, "{name}: rms {r} should be audible but gentle");
            // The loop seam (last -> first sample) jumps no more than typical neighbouring samples.
            let max_step = w.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
            assert!((w[0] - w[w.len() - 1]).abs() <= max_step * 1.05 + 1e-4, "{name}: seam click");
        }
        assert_eq!(ambience_target(AmbienceKind::Tide, "calm", true, true), 0.0);
        assert_eq!(ambience_target(AmbienceKind::Tide, "calm", false, false), 0.0);
        assert!(ambience_target(AmbienceKind::Tide, "calm", false, true) > 0.0);
        assert_eq!(ambience_target(AmbienceKind::Rain, "calm", false, true), 0.0);
        assert!(ambience_target(AmbienceKind::Rain, "rain", false, true) > 0.0);
    }
}
