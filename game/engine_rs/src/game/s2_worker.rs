//! Async priority-queued System-2 worker: supports both live native `llama.cpp` GGUF + PersonaBank
//! + GBNF grammar AND the content-driven mock brain (`fast-mock`).

use crate::ml::llama_rt::LlamaRuntime;
use crate::ml::openai_rt::{DEFAULT_N_CTX, OpenAiCompatClient, Sampling, build_compact_gbnf};
use crate::rpg::turn_guard::{near_duplicate, speech_action_contradiction};
use crate::rpg::dialogue::talk_without_action;
use crate::ml::persona_bank::{PersonaBank, parse_l3_persona_context};
use crate::content::SharedContent;
use crate::sim::canon::CharacterCard;
use crate::sim::prompt::{PromptBlocks, parse_s2_output};
use crate::sim::types::{Affordance, Archetype, EscalationStage, GameAction, IntentPacket, Stance};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub const DEFAULT_MODEL_CANDIDATES: &[&str] = &[
    "checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf",
    "game/assets/runtime/s2_dpo_v4_cal_q4km.gguf",
];

pub const DEFAULT_PERSONA_BANK_CANDIDATES: &[&str] = &[
    "game/assets/runtime/persona_bank_v4.bin",
];

#[derive(Debug, Clone)]
pub struct S2Job {
    pub npc_id: String,
    pub tick: i64,
    pub priority: i32, // 0=direct chat/interrupt, 1=crisis, 2=ambient
    pub forced_direct: bool,
    pub card: CharacterCard,
    pub self_pos: [f64; 2],
    pub prompt: PromptBlocks,
    pub affordances: Vec<Affordance>,
    pub legal_cmds: Vec<String>,
    pub beat: String,
    pub trust: f32,
    pub grudge: f32,
    pub fear: f32,
    pub stress: f32,
    pub patience: f32,
    pub superior_in_earshot: bool,
    pub in_crisis: bool,
    pub player_armed: bool,
    pub was_attacked: bool,
    pub player_prompt: String,
    pub social_verb: Option<(String, i32)>,
    pub presented_item: Option<(String, String)>,
    pub overheard_names: Vec<String>,
    pub recent_dialogue: Vec<(String, String)>,
    /// Why System 2 woke (`player_chat`, `beta_interrupt`, `initiation`, ...).
    pub wake_reason: String,
    /// `active_context` L3 line (tavern pot, accusation evidence, secret confrontation...).
    pub active_context: Option<String>,
    /// Initiation kind when the NPC opens the conversation (SalienceArbiter).
    pub initiation: Option<String>,
    /// Public wanted level (shared L1 board).
    pub heat_level: i32,
    /// Suggested silver amount for `issue_fine` / bets.
    pub suggested_value: f32,
    /// the player's line this turn was an insult/threat (contradiction check: no warmth, no favors).
    pub hostile_turn: bool,
}

/// System-2 backend options.
#[derive(Debug, Clone)]
pub struct S2Options {
    /// llama.cpp context cap (default 8192, e.g. Nemotron-3.5-Bolt-E4B in 8 GB VRAM).
    pub n_ctx: u32,
    /// OpenAI-compatible local endpoint for `--backend openai` (e.g. `http://127.0.0.1:8080/v1`).
    pub endpoint: Option<String>,
    pub endpoint_model: String,
    /// One fast L3 retry when `talk_without_action` fires.
    pub talk_retry: bool,
    /// `--backend scripted` (tests / replays): raw model outputs returned in order; falls back
    /// to the mock brain when exhausted.
    pub scripted: Vec<String>,
    /// Decoding parameters for model backends (default 0.65 / 0.90 / 1.12).
    pub sampling: Sampling,
    /// Max anti-loop / contradiction retries per turn (model backends only; 0 disables).
    pub anti_loop_retries: u32,
}

impl Default for S2Options {
    fn default() -> Self {
        Self {
            n_ctx: DEFAULT_N_CTX,
            endpoint: None,
            endpoint_model: "local-s2".into(),
            talk_retry: true,
            scripted: Vec::new(),
            sampling: Sampling::default(),
            anti_loop_retries: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct S2Completed {
    pub npc_id: String,
    pub request_tick: i64,
    pub priority: i32,
    pub packet: IntentPacket,
    pub thought: String,
    pub decode_ms: f64,
    pub hidden_vec: Option<Vec<f32>>,
    pub player_prompt: String,
    pub forced_direct: bool,
    pub wake_reason: String,
    /// Verb the words committed to while `cmd` was `none` (detected before any retry).
    pub talk_without_action: Option<String>,
    pub retried: bool,
    /// Anti-loop / contradiction retries spent on this turn (0..=2).
    pub anti_loop_retries: u32,
    /// Why the first anti-loop retry fired (`duplicate` / contradiction text).
    pub loop_flag: Option<String>,
}

#[derive(Debug, Clone)]
pub struct S2TokenDelta {
    pub npc_id: String,
    pub delta: String,
}

pub struct AsyncS2Worker {
    pub active_backend: String,
    pub load_status: String,
    job_tx: Option<Sender<S2Job>>,
    done_rx: Receiver<S2Completed>,
    tok_rx: Receiver<S2TokenDelta>,
    thinking: Arc<Mutex<HashMap<String, i64>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub s2_ms_ema: f64,
    pub s2_calls: i64,
    pub recent_dialogue: HashMap<String, Vec<(String, String)>>,
    pub exchange_counts: HashMap<String, i32>,
}

impl AsyncS2Worker {
    pub fn start(
        backend: &str,
        repo_root: &Path,
        model_override: Option<&Path>,
        persona_override: Option<&Path>,
        style_alpha: f32,
        content: SharedContent,
        seed: u64,
        opts: S2Options,
    ) -> Self {
        let (job_tx, job_rx) = unbounded::<S2Job>();
        let (done_tx, done_rx) = unbounded::<S2Completed>();
        let (tok_tx, tok_rx) = unbounded::<S2TokenDelta>();
        let thinking = Arc::new(Mutex::new(HashMap::<String, i64>::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let mut active_backend = "fast-mock".to_string();
        let mut load_status = "fast-mock".to_string();
        let mut live_rt: Option<LlamaRuntime> = None;
        let mut persona_bank: Option<PersonaBank> = None;
        let mut openai: Option<OpenAiCompatClient> = None;
        let scripted: Arc<Mutex<std::collections::VecDeque<String>>> = Arc::new(Mutex::new(opts.scripted.iter().cloned().collect()));
        if backend == "scripted" {
            active_backend = "scripted".into();
            load_status = format!("scripted ({} canned replies)", opts.scripted.len());
        }

        if backend == "openai" {
            let ep = opts.endpoint.clone().unwrap_or_else(|| "http://127.0.0.1:8080/v1".into());
            match OpenAiCompatClient::new(&ep, &opts.endpoint_model, opts.n_ctx) {
                Ok(c) => {
                    active_backend = "openai".into();
                    load_status = format!("openai:{}:{} (n_ctx {})", ep, c.model, c.n_ctx);
                    openai = Some(c);
                }
                Err(e) => {
                    load_status = format!("fast-mock (openai endpoint error: {e})");
                    eprintln!("[nameless-s2] {load_status}");
                }
            }
        }

        if backend == "live" {
            let model_path = resolve_file(model_override, DEFAULT_MODEL_CANDIDATES, repo_root);
            let bank_path = resolve_file(persona_override, DEFAULT_PERSONA_BANK_CANDIDATES, repo_root);
            if let Some(bp) = bank_path {
                match PersonaBank::load(&bp) {
                    Ok(pb) => persona_bank = Some(pb),
                    Err(e) => eprintln!("[nameless-s2] PersonaBank load warning: {e}"),
                }
            }
            if let Some(mp) = model_path {
                match LlamaRuntime::open(repo_root, &mp, 999, opts.n_ctx.max(2048), 1024, seed) {
                    Ok(rt) => {
                        if let Some(ref pb) = persona_bank {
                            rt.precompute_persona_styles(pb, style_alpha);
                        }
                        active_backend = "live".into();
                        load_status = format!("live:llamacpp:{} (n_ctx {})", rt.model_name, rt.n_ctx);
                        live_rt = Some(rt);
                    }
                    Err(e) => {
                        load_status = format!("fast-mock (llamacpp fallback: {e})");
                        eprintln!("[nameless-s2] {load_status}");
                    }
                }
            } else {
                load_status = "fast-mock (GGUF model not found)".into();
            }
        }

        let stop_bg = stop.clone();
        let think_bg = thinking.clone();
        let talk_retry = opts.talk_retry;
        let sampling = opts.sampling;
        let anti_loop_max = if live_rt.is_some() || openai.is_some() || backend == "scripted" { opts.anti_loop_retries } else { 0 };
        let handle = thread::Builder::new()
            .name("nameless-s2-worker".into())
            .spawn(move || {
                let mut turn_counter: HashMap<String, usize> = HashMap::new();
                while !stop_bg.load(Ordering::Relaxed) {
                    let Ok(first) = job_rx.recv() else { break };
                    let mut batch = vec![first];
                    while let Ok(more) = job_rx.try_recv() {
                        batch.push(more);
                    }
                    batch.sort_by_key(|j| (j.priority, -j.tick));
                    let mut seen = HashMap::<String, S2Job>::new();
                    let mut ordered = Vec::new();
                    for j in batch {
                        if !seen.contains_key(&j.npc_id) {
                            let id = j.npc_id.clone();
                            seen.insert(id.clone(), j);
                            ordered.push(id);
                        }
                    }

                    for nid in ordered {
                        if stop_bg.load(Ordering::Relaxed) {
                            break;
                        }
                        let job = seen.remove(&nid).unwrap();
                        let t0 = Instant::now();
                        let infer = |j: &S2Job, smp: &Sampling, tc: &mut HashMap<String, usize>| -> (IntentPacket, String, Option<Vec<f32>>) {
                            if let Some(ref rt) = live_rt {
                                run_live_job(rt, persona_bank.as_ref(), style_alpha, j, smp, &tok_tx).unwrap_or_else(|e| {
                                    eprintln!("[nameless-s2] live error for {}: {e}", j.npc_id);
                                    let (p, th) = mock_infer(&content, j, tc);
                                    (p, th, None)
                                })
                            } else if let Some(ref oc) = openai {
                                run_openai_job(oc, j, smp).unwrap_or_else(|e| {
                                    eprintln!("[nameless-s2] openai error for {}: {e}", j.npc_id);
                                    let (p, th) = mock_infer(&content, j, tc);
                                    (p, th, None)
                                })
                            } else if let Some(raw) = scripted.lock().unwrap().pop_front() {
                                match parse_s2_output(&raw, &j.affordances, &j.legal_cmds, j.self_pos, j.tick) {
                                    Some((p, th, _)) => (p, th, None),
                                    None => {
                                        let (p, th) = mock_infer(&content, j, tc);
                                        (p, th, None)
                                    }
                                }
                            } else {
                                let (p, th) = mock_infer(&content, j, tc);
                                (p, th, None)
                            }
                        };
                        let (mut pkt, mut thought, mut latent) = infer(&job, &sampling, &mut turn_counter);
                        // Speech-to-action post-processor: one fast L3 retry on an obvious omission.
                        let flagged = pkt
                            .say
                            .as_deref()
                            .and_then(|say| talk_without_action(say, &pkt.game_action.cmd, &job.legal_cmds))
                            .map(str::to_string);
                        let mut retried = false;
                        if let (Some(verb), true) = (flagged.as_deref(), talk_retry) {
                            let retry_job = with_action_check(&job, verb);
                            let (p2, th2, l2) = infer(&retry_job, &sampling, &mut turn_counter);
                            retried = true;
                            if p2.game_action.cmd != "none" || talk_without_action(p2.say.as_deref().unwrap_or(""), &p2.game_action.cmd, &job.legal_cmds).is_none() {
                                pkt = p2;
                                thought = th2;
                                latent = l2.or(latent);
                            } else {
                                eprintln!("[nameless-s2] talk_without_action persisted for {} ({verb})", job.npc_id);
                            }
                        }
                        // Anti-loop / contradiction guard: up to `anti_loop_max` retries, each with
                        // +0.15 temperature and an ephemeral L3-only note (discarded after the turn).
                        let prior: Vec<&str> = job
                            .recent_dialogue
                            .iter()
                            .rev()
                            .map(|(_, me)| me.as_str())
                            .filter(|m| *m != "(silent)")
                            .take(3)
                            .collect();
                        let mut anti_loop_retries = 0u32;
                        let mut loop_flag: Option<String> = None;
                        let direct_chat = job.wake_reason == "player_chat";
                        // Best candidate so far (lowest badness); a retry that is no better never
                        // replaces it.
                        let mut best_bad = loop_badness(&pkt, &prior, job.hostile_turn, direct_chat);
                        while anti_loop_retries < anti_loop_max {
                            let Some(problem) = loop_problem(&pkt, &prior, job.hostile_turn, direct_chat) else { break };
                            anti_loop_retries += 1;
                            loop_flag.get_or_insert_with(|| problem.clone());
                            let note_job = with_retry_note(&job, &problem, pkt.say.as_deref().unwrap_or(""));
                            let (p2, th2, l2) = infer(&note_job, &sampling.bumped(anti_loop_retries), &mut turn_counter);
                            let bad = loop_badness(&p2, &prior, job.hostile_turn, direct_chat);
                            if bad < best_bad {
                                best_bad = bad;
                                pkt = p2;
                                thought = th2;
                                latent = l2.or(latent);
                            }
                            if best_bad.0 == 0 {
                                break;
                            }
                        }
                        if anti_loop_retries > 0 {
                            eprintln!(
                                "[nameless-s2] anti-loop: {} retried {}x ({}); final: {:?} [{}]",
                                job.npc_id,
                                anti_loop_retries,
                                loop_flag.as_deref().unwrap_or(""),
                                pkt.say.as_deref().unwrap_or(""),
                                pkt.game_action.cmd
                            );
                        }
                        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        think_bg.lock().unwrap().remove(&job.npc_id);
                        let _ = done_tx.send(S2Completed {
                            npc_id: job.npc_id,
                            request_tick: job.tick,
                            priority: job.priority,
                            packet: pkt,
                            thought,
                            decode_ms,
                            hidden_vec: latent,
                            player_prompt: job.player_prompt,
                            forced_direct: job.forced_direct,
                            wake_reason: job.wake_reason,
                            talk_without_action: flagged,
                            retried,
                            anti_loop_retries,
                            loop_flag,
                        });
                    }
                }
                drop(live_rt);
            })
            .expect("spawn s2 worker");

        Self {
            active_backend,
            load_status,
            job_tx: Some(job_tx),
            done_rx,
            tok_rx,
            thinking,
            stop,
            handle: Some(handle),
            s2_ms_ema: 0.0,
            s2_calls: 0,
            recent_dialogue: HashMap::new(),
            exchange_counts: HashMap::new(),
        }
    }

    pub fn enqueue(&self, job: S2Job) {
        if let Some(ref tx) = self.job_tx {
            self.thinking.lock().unwrap().insert(job.npc_id.clone(), job.tick);
            let _ = tx.send(job);
        }
    }

    pub fn is_thinking(&self, npc_id: &str) -> bool {
        self.thinking.lock().unwrap().contains_key(npc_id)
    }

    pub fn drain_completed(&mut self) -> Vec<S2Completed> {
        let mut out = Vec::new();
        while let Ok(res) = self.done_rx.try_recv() {
            self.s2_calls += 1;
            self.s2_ms_ema = if self.s2_ms_ema == 0.0 {
                res.decode_ms
            } else {
                0.85 * self.s2_ms_ema + 0.15 * res.decode_ms
            };
            out.push(res);
        }
        out
    }

    pub fn drain_tokens(&self) -> Vec<S2TokenDelta> {
        let mut out = Vec::new();
        while let Ok(tok) = self.tok_rx.try_recv() {
            out.push(tok);
        }
        out
    }

    pub fn record_exchange(&mut self, npc_id: &str, them: &str, me: Option<&str>) {
        let tclean: String = them.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(140).collect();
        if tclean.is_empty() {
            return;
        }
        let mclean: String = me
            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(160).collect())
            .unwrap_or_else(|| "(silent)".to_string());
        *self.exchange_counts.entry(npc_id.to_string()).or_insert(0) += 1;
        let hist = self.recent_dialogue.entry(npc_id.to_string()).or_default();
        hist.push((tclean, mclean));
        if hist.len() > 6 {
            hist.drain(..hist.len() - 6);
        }
    }

    pub fn reset_history(&mut self) {
        self.recent_dialogue.clear();
        self.exchange_counts.clear();
        self.thinking.lock().unwrap().clear();
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.job_tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AsyncS2Worker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn resolve_file(explicit: Option<&Path>, candidates: &[&str], repo_root: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let full = if p.is_absolute() { p.to_path_buf() } else { repo_root.join(p) };
        if full.exists() {
            return Some(full);
        }
    }
    for rel in candidates {
        let p = repo_root.join(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn run_live_job(
    rt: &LlamaRuntime,
    bank: Option<&PersonaBank>,
    style_alpha: f32,
    job: &S2Job,
    smp: &Sampling,
    tok_tx: &Sender<S2TokenDelta>,
) -> Result<(IntentPacket, String, Option<Vec<f32>>), String> {
    let legal_refs: Vec<&str> = job.legal_cmds.iter().map(String::as_str).collect();
    let hostile_trade = job.grudge >= 0.35 && legal_refs.contains(&"refuse_service") && legal_refs.contains(&"open_trade");
    let pctx = parse_l3_persona_context(&job.prompt.l3_private_tail);
    let prefix = job.prompt.prefix_user();
    let npc_id = job.npc_id.clone();

    let res = rt.generate_structured(
        &job.prompt.l0_global,
        &prefix,
        &job.prompt.l3_private_tail,
        &legal_refs,
        hostile_trade,
        160,
        smp.temperature,
        smp.top_p,
        smp.repeat_penalty,
        true,
        bank,
        Some(&pctx),
        if bank.is_some() { style_alpha } else { 0.0 },
        0.0,
        |delta| {
            if job.forced_direct {
                let _ = tok_tx.send(S2TokenDelta {
                    npc_id: npc_id.clone(),
                    delta: delta.to_string(),
                });
            }
        },
    )?;

    let (pkt, thought, _) = parse_s2_output(&res.text, &job.affordances, &job.legal_cmds, job.self_pos, job.tick)
        .ok_or_else(|| format!("unparsable S2 JSON: {}", &res.text[..res.text.len().min(120)]))?;
    Ok((pkt, thought, res.latent))
}

/// Insert the one-shot `action_check` hint inside `L3`, right before `legal_game_actions`.
pub fn with_action_check(job: &S2Job, verb: &str) -> S2Job {
    let mut j = job.clone();
    let hint = format!(
        "action_check: your words commit to {verb} but game_action was none; set game_action.cmd=\"{verb}\" or change your words.\n"
    );
    let tail = &mut j.prompt.l3_private_tail;
    match tail.find("legal_game_actions:") {
        Some(i) => tail.insert_str(i, &hint),
        None => tail.push_str(&hint),
    }
    j
}

/// Why a reply must be retried: a near-duplicate of one of the NPC's last 3 lines, or a glaring
/// speech/action contradiction. `None` = accept.
pub fn loop_problem(pkt: &IntentPacket, prior_npc_lines: &[&str], hostile_turn: bool, direct_chat: bool) -> Option<String> {
    let say = pkt.say.as_deref().unwrap_or("").trim();
    if direct_chat && say.is_empty() {
        return Some(format!("{} spoke to you face to face; answer with a short spoken line (say must not be null)", crate::content::player_name()));
    }
    if let Some(c) = speech_action_contradiction(say, &pkt.game_action.cmd, hostile_turn) {
        return Some(c.to_string());
    }
    if !say.is_empty() && near_duplicate(say, prior_npc_lines) {
        return Some("duplicate".into());
    }
    None
}

/// Ordering key for retry candidates: (severity, max token overlap with prior lines in
/// thousandths). Severity: 0 ok, 1 duplicate, 2 silent on direct chat, 3 contradiction.
pub fn loop_badness(pkt: &IntentPacket, prior_npc_lines: &[&str], hostile_turn: bool, direct_chat: bool) -> (u8, u32) {
    let say = pkt.say.as_deref().unwrap_or("");
    let overlap = prior_npc_lines.iter().map(|p| crate::rpg::turn_guard::token_overlap(say, p)).fold(0.0f32, f32::max);
    let sev = match loop_problem(pkt, prior_npc_lines, hostile_turn, direct_chat) {
        None => 0,
        Some(p) if p == "duplicate" => 1,
        Some(p) if p.contains(" spoke to you face to face") => 2,
        Some(_) => 3,
    };
    (sev, (overlap * 1000.0) as u32)
}

/// Ephemeral retry note, L3 only, right before `heard:` (so the player's line stays last). The job is a
/// clone: nothing here reaches `recent_dialogue` or the shared L0/L1/L2 prefix.
pub fn with_retry_note(job: &S2Job, problem: &str, draft: &str) -> S2Job {
    let mut j = job.clone();
    let draft: String = draft.chars().take(90).collect();
    let note = if problem == "duplicate" {
        format!("retry_note: your draft \"{draft}\" repeats something you already said; answer {}'s latest words with something new.\n", crate::content::player_name())
    } else {
        format!("retry_note: your draft \"{draft}\" does not fit: {problem}.\n")
    };
    let tail = &mut j.prompt.l3_private_tail;
    match tail.rfind("heard: ") {
        Some(i) => tail.insert_str(i, &note),
        None => tail.push_str(&note),
    }
    j
}

fn run_openai_job(oc: &OpenAiCompatClient, job: &S2Job, smp: &Sampling) -> Result<(IntentPacket, String, Option<Vec<f32>>), String> {
    let legal_refs: Vec<&str> = job.legal_cmds.iter().map(String::as_str).collect();
    let intents: Vec<&str> = job.affordances.iter().map(|a| a.action_type.as_str()).collect();
    let gbnf = build_compact_gbnf(&legal_refs, &intents);
    let user = format!("{}{}", job.prompt.prefix_user(), job.prompt.l3_private_tail);
    let res = oc.chat(&job.prompt.l0_global, &user, Some(&gbnf), 160, smp)?;
    let (pkt, thought, _) = parse_s2_output(&res.text, &job.affordances, &job.legal_cmds, job.self_pos, job.tick)
        .ok_or_else(|| format!("unparsable S2 JSON: {}", &res.text[..res.text.len().min(120)]))?;
    Ok((pkt, thought, None))
}

fn contains_any(text: &str, keys: &[&str]) -> bool {
    let low = text.to_ascii_lowercase();
    keys.iter().any(|k| low.contains(k))
}

fn pick_aff<'a>(affs: &'a [Affordance], pref: &[&str], target_id: Option<&str>) -> &'a Affordance {
    for &p in pref {
        if let Some(a) = affs
            .iter()
            .find(|a| a.action_type == p && (target_id.is_none() || a.target_id.as_deref() == target_id))
        {
            return a;
        }
        if let Some(a) = affs.iter().find(|a| a.action_type == p) {
            return a;
        }
    }
    &affs[0]
}

fn style_line(card: &CharacterCard, text: &str) -> String {
    let mut t = text.trim().to_string();
    if card.speech_style == "terse_blunt" {
        let words: Vec<&str> = t.split_whitespace().collect();
        if words.len() > 12 {
            t = format!("{}.", words[..12].join(" ").trim_end_matches(&[',', ';'][..]));
        }
    }
    if !card.tic.is_empty() && !t.to_ascii_lowercase().contains(&card.tic.to_ascii_lowercase()) {
        if !t.ends_with('?') && !t.ends_with('!') && !t.ends_with('.') {
            t.push('.');
        }
        t.push(' ');
        t.push_str(&card.tic);
    }
    t
}

fn mock_infer(
    content: &crate::content::Content,
    job: &S2Job,
    turn_counter: &mut HashMap<String, usize>,
) -> (IntentPacket, String) {
    let (mut pkt, thought) = match mock_rpg(job) {
        Some(r) => r,
        None => mock_infer_base(content, job, turn_counter),
    };
    // The mock honours a talk-without-action retry hint like a well-behaved model would.
    if let Some(verb) = action_check_verb(&job.prompt.l3_private_tail)
        && pkt.game_action.cmd == "none" && job.legal_cmds.iter().any(|c| c == verb) {
            let value = if verb == "open_trade" { 1.0 } else { job.suggested_value };
            pkt.game_action = GameAction::new(verb, if crate::contract::is_player_target_verb(verb) { "player" } else { "" }, value);
        }
    (pkt, thought)
}

fn action_check_verb(l3: &str) -> Option<&str> {
    let line = l3.lines().find(|l| l.starts_with("action_check:"))?;
    let i = line.find("cmd=\"")? + 5;
    let rest = &line[i..];
    Some(&rest[..rest.find('"')?])
}

/// RPG-aware deterministic replies for the fast-mock brain (accusations, law, fences, tavern,
/// gate checks, NPC-initiated openers). `None` falls through to the canon mock.
fn mock_rpg(job: &S2Job) -> Option<(IntentPacket, String)> {
    let card = &job.card;
    let legal = |c: &str| job.legal_cmds.iter().any(|x| x == c);
    let low = job.player_prompt.to_ascii_lowercase();
    let ctx = job.active_context.as_deref().unwrap_or("").to_ascii_lowercase();
    let mut stance = Stance {
        fear: (job.fear * 0.6 + job.stress * 0.3).clamp(0.05, 1.0),
        trust: (0.45 + job.trust * 0.45 - job.grudge * 0.45).clamp(0.0, 1.0),
        urgency: 0.3,
        aggression: (job.grudge * 0.4).clamp(0.0, 1.0),
    };
    let (ga, line, thought, intent): (GameAction, &str, &str, &[&str]) = if legal("return_stolen_item") || (legal("deny_accusation") && ctx.contains("accuses you")) {
        if legal("return_stolen_item") && (job.trust >= -0.05 || ctx.contains("felt your hand") || ctx.contains("found")) {
            stance.fear = 0.6;
            (GameAction::new("return_stolen_item", "player", 0.0), "Fine. Take it back—and keep your voice down.", "They've got me cold. Hand it back before the Watch hears.", &["back_away", "converse"])
        } else {
            stance.aggression = 0.45;
            (GameAction::new("deny_accusation", "player", 0.0), "Me? I never touched your purse. Look elsewhere.", "Deny it. They can't prove a thing.", &["back_away", "warn_off", "converse"])
        }
    } else if legal("deny_town_entry") {
        stance.aggression = 0.5;
        (GameAction::new("deny_town_entry", "player", 0.0), "Not with that face on the posters. Turn back.", "A wanted face at my gate. No entry.", &["warn_off", "confront", "hold_position"])
    } else if card.arch() == Archetype::Guard && (legal("confiscate_stolen") || legal("issue_fine") || legal("arrest_player")) {
        stance.aggression = 0.55;
        stance.urgency = 0.7;
        if legal("confiscate_stolen") && !contains_any(&low, &["pay", "fine"]) {
            (GameAction::new("confiscate_stolen", "player", 0.0), "Turn out your pockets. I'm taking those stolen goods.", "Stolen goods on them. Take it back first.", &["confront", "warn_off"])
        } else if legal("arrest_player") && job.heat_level >= 2 && !contains_any(&low, &["pay", "fine", "sorry"]) {
            (GameAction::new("arrest_player", "player", 0.0), "You're under arrest. Hands where I can see them.", "That's the face on the poster. Irons.", &["confront", "warn_off"])
        } else if legal("issue_fine") {
            (GameAction::new("issue_fine", "player", job.suggested_value.max(2.0)), "Pay the fine and we're square. Refuse and it's irons.", "A fine settles it.", &["confront", "warn_off"])
        } else {
            return None;
        }
    } else if legal("open_black_market") && contains_any(&low, &["sell", "fence", "stolen", "goods", "black market", "under the counter", "no questions", "brooch"]) {
        stance.trust = stance.trust.max(0.5);
        (GameAction::new("open_black_market", "player", 0.0), "Round the back, quick. I pay six on the ten, no questions.", "Hot goods, cheap. Business is business.", &["converse", "hold_position"])
    } else if legal("cheat_in_game") && ctx.contains("losing") {
        (GameAction::new("cheat_in_game", "player", 0.0), "Another round. My luck's turning.", "Palm the high die. They won't notice.", &["converse", "hold_position"])
    } else if legal("place_bet") && contains_any(&low, &["raise", "bet", "more"]) {
        (GameAction::new("place_bet", "player", 5.0), "I'll see that and raise five.", "Sweeten the pot.", &["converse", "hold_position"])
    } else if legal("invite_tavern_game") && (job.initiation.as_deref() == Some("invite_game") || contains_any(&low, &["dice", "cards", "game", "wager", "bet", "gamble", "arm wrestl", "drinking contest"])) {
        stance.trust = stance.trust.max(0.5);
        (GameAction::new("invite_tavern_game", "player", 5.0), "Fancy a game of dice? Five silver a throw.", "A traveler with silver. Let's see their luck.", &["converse", "approach"])
    } else {
        let kind = job.initiation.as_deref()?;
        let line = match kind {
            "greet" => "Good to see you again. Back in town?",
            "ask_favor" => "You've got honest hands. Could you do me a small turn tonight?",
            "collect_debt" => "About that silver between us—I haven't forgotten.",
            "invite_drink" => "Long night. Sit, have a drink with me.",
            "refuse" => "Not now. I've got work, and you've got somewhere else to be.",
            "confront_wanted" => "You match the poster at the gate. Don't move.",
            _ => "Evening.",
        };
        (GameAction::default(), line, "I chose to speak first.", &["converse", "approach", "hold_position"])
    };
    let aff = pick_aff(&job.affordances, intent, Some("player"));
    let pkt = IntentPacket {
        mode: "speak".into(),
        intent: aff.action_type.clone(),
        escalation: if stance.aggression >= 0.5 { EscalationStage::WarningDefusable } else { EscalationStage::SocialApproach },
        stance: stance.normalized(),
        target_id: aff.target_id.clone(),
        target_pos: aff.target_pos.or(Some(job.self_pos)),
        say: Some(style_line(card, line)),
        issued_tick: job.tick,
        game_action: ga,
    };
    Some((pkt, thought.to_string()))
}

fn mock_infer_base(content: &crate::content::Content, job: &S2Job, turn_counter: &mut HashMap<String, usize>) -> (IntentPacket, String) {
    let card = &job.card;
    let nid = card.card_id.as_str();
    let arch = card.arch();
    let legal = |c: &str| job.legal_cmds.iter().any(|x| x == c);
    let maybe = |cmd: &str, target: &str, val: f32| if legal(cmd) { GameAction::new(cmd, target, val) } else { GameAction::default() };
    let n_turn = *turn_counter.entry(nid.to_string()).or_insert(0);
    turn_counter.insert(nid.to_string(), n_turn + 1);
    let line_of = |key: &str| -> String {
        card.line(key, n_turn)
            .map(str::to_string)
            .or_else(|| content.lines.mock_replies.get(arch.as_str()).filter(|v| !v.is_empty()).map(|v| v[n_turn % v.len()].clone()))
            .unwrap_or_else(|| "Hm.".to_string())
    };

    let heard = job.player_prompt.as_str();
    let low = heard.to_ascii_lowercase();
    let addressed = job.forced_direct || !heard.is_empty();
    let mut stance = Stance {
        fear: (job.fear * 0.6 + job.stress * 0.35 + if job.player_armed { 0.35 } else { 0.0 }).clamp(0.05, 1.0),
        trust: (0.45 + job.trust * 0.45 - job.grudge * 0.45).clamp(0.0, 1.0),
        urgency: (job.stress * 0.5 + if job.in_crisis { 0.65 } else { 0.0 }).clamp(0.1, 1.0),
        aggression: (job.grudge * 0.45 + if job.in_crisis && arch == Archetype::Guard { 0.45 } else { 0.0 }).clamp(0.0, 1.0),
    };
    let mut esc = EscalationStage::RoutineAmbient;
    let mut ga = GameAction::default();
    let mut mode = if addressed || job.in_crisis { "speak" } else { "silent" }.to_string();
    let say: Option<String>;
    let mut thought = "Mind my own work and keep an eye on things.".to_string();
    let mut aff = pick_aff(&job.affordances, &["converse", "hold_position"], Some("player"));

    if job.in_crisis {
        esc = if job.was_attacked || job.player_armed { EscalationStage::ActiveCrisis } else { EscalationStage::WarningDefusable };
        match arch {
            Archetype::Guard => {
                stance.aggression = stance.aggression.max(0.65);
                stance.urgency = stance.urgency.max(0.85);
                aff = pick_aff(&job.affordances, &["confront", "warn_off", "hold_position"], Some("player"));
                if job.player_armed && legal("aim_warning") {
                    ga = GameAction::new("aim_warning", "player", 0.0);
                    thought = "Steel out inside the walls. Make them drop it.".into();
                    say = Some(style_line(card, &card.line("standoff2", 0).map(str::to_string).unwrap_or_else(|| "Drop that steel right now!".into())));
                } else if legal("draw_weapon") {
                    ga = GameAction::new("draw_weapon", "player", 0.0);
                    say = Some(style_line(card, "Hands off! Strike anyone here and you answer to the watch!"));
                } else {
                    aff = pick_aff(&job.affordances, &["warn_off", "confront", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Easy there! Step back and keep your hands clear!"));
                }
            }
            Archetype::Merchant => {
                stance.fear = stance.fear.max(0.65);
                if legal("close_shop") {
                    ga = GameAction::new("close_shop", "", 0.0);
                    aff = pick_aff(&job.affordances, &["warn_off", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Shutters down! Get away from my goods! Watch!"));
                } else if legal("report_crime") {
                    ga = GameAction::new("report_crime", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "warn_off"], Some("player"));
                    say = Some(style_line(card, "Watch! Trouble over here!"));
                } else {
                    aff = pick_aff(&job.affordances, &["flee", "warn_off", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Keep back from me!"));
                }
            }
            _ => {
                stance.fear = stance.fear.max(0.72);
                if legal("call_backup") {
                    ga = GameAction::new("call_backup", "", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Raise the alarm! Trouble!"));
                } else if legal("report_crime") {
                    ga = GameAction::new("report_crime", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Guards! Somebody's starting a fight!"));
                } else {
                    aff = pick_aff(&job.affordances, &["flee", "warn_off", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Back off! Help!"));
                }
            }
        }
    } else if let Some((ref item, _)) = job.presented_item {
        mode = "speak".into();
        stance.trust = (stance.trust + 0.2).min(1.0);
        thought = format!("Reacting to presented item [{item}].");
        say = Some(style_line(card, "For me? That's kind of you. I won't forget it."));
    } else if let Some((ref verb, rung)) = job.social_verb {
        mode = "speak".into();
        let key = match verb.as_str() {
            "greet" if job.grudge >= 0.45 || job.trust <= -0.35 => "cold",
            "greet" => "greet",
            "antagonize" if rung >= 2 => "antag2",
            "antagonize" => "antag1",
            "defuse" => "defuse",
            "inquire" => "rumor",
            "pay" => "pay",
            _ => "greet",
        };
        say = Some(style_line(card, &line_of(key)));
        thought = format!("They chose to {verb} me; answer in my own voice.");
        if verb == "antagonize" {
            esc = EscalationStage::WarningDefusable;
            stance.aggression = (stance.aggression + 0.2 * rung as f32).min(1.0);
            aff = pick_aff(&job.affordances, &["warn_off", "converse", "hold_position"], Some("player"));
        }
    } else if addressed && contains_any(&low, &["bribe", "look away", "blind eye", "pay you", "slip you"]) {
        let corrupt = card.has_trait("corrupt") || card.disposition == "fence";
        if job.superior_in_earshot || !(legal("issue_fine") || corrupt) {
            esc = EscalationStage::WarningDefusable;
            say = Some(style_line(card, if corrupt && job.superior_in_earshot { "Keep your silver away. Walls have ears." } else { "Put that coin away before I report you for it." }));
        } else if corrupt || job.trust >= 0.15 {
            stance.trust = (stance.trust + 0.25).min(1.0);
            ga = maybe("issue_fine", "player", 5.0);
            say = Some(style_line(card, "Coin talks. Keep your head down and walk on."));
        } else {
            esc = EscalationStage::WarningDefusable;
            say = Some(style_line(card, "Keep your silver. I don't bend for pocket change."));
        }
    } else if addressed && arch == Archetype::Merchant && contains_any(&low, &["buy", "sell", "trade", "wares", "goods", "price", "shop", "stall", "how much", "food", "ale", "stew", "sword", "shield", "cloak", "tent"]) {
        if job.grudge >= 0.35 || job.patience < 0.25 {
            if legal("refuse_service") {
                ga = GameAction::new("refuse_service", "player", 0.0);
                say = Some(style_line(card, "Not selling to you today. Move along."));
            } else {
                say = Some(style_line(card, "You've worn my patience thin. Come back with better manners."));
            }
        } else if legal("open_trade") {
            let base = match card.disposition.as_str() {
                "shrewd" | "vain" => 1.15f32,
                "generous" | "honest" | "fair" => 0.95f32,
                _ => 1.0f32,
            };
            let mult = ((base - job.trust * 0.25 + job.grudge * 0.4).clamp(0.75, 1.5) * 100.0).round() / 100.0;
            ga = GameAction::new("open_trade", "player", mult);
            say = Some(style_line(card, if mult <= 0.9 { "For you, a fair price. Have a look." } else if mult >= 1.15 { "Prices are steep this week. Take it or leave it." } else { "Here's what I've got. Pick what you need." }));
        } else {
            say = Some(style_line(card, "Come by my counter if you're buying."));
        }
    } else if addressed && contains_any(&low, &["rumor", "news", "where", "direction", "guild", "town", "road", "ruin", "forest", "work", "contract", "heard"]) {
        if legal("lead_player_to") && contains_any(&low, &["where", "show me", "take me", "way to"]) {
            let target = ["inn", "tavern", "guild", "gate", "forge", "store", "market", "board"].iter().find(|k| low.contains(*k)).copied().unwrap_or("gate");
            ga = GameAction::new("lead_player_to", target, 0.0);
            say = Some(style_line(card, "This way. I'll show you."));
        } else {
            say = Some(style_line(card, &line_of("rumor")));
        }
    } else if addressed && contains_any(&low, &["help", "favor", "thanks", "sorry", "please", "friend", "peace"]) {
        stance.trust = (stance.trust + 0.15).min(1.0);
        if legal("give_reward") && job.trust >= 0.1 {
            ga = GameAction::new("give_reward", "player", 4.0);
            say = Some(style_line(card, "Here, a few silver for your trouble. Good hands are rare."));
        } else if legal("offer_favor") {
            ga = GameAction::new("offer_favor", "player", 0.0);
            say = Some(style_line(card, "I appreciate that. Remember my face if you need a word put in."));
        } else {
            say = Some(style_line(card, "Much obliged. Mind the road after dark."));
        }
    } else if addressed {
        say = Some(style_line(card, &line_of(if n_turn == 0 { "greet" } else { "rumor" })));
    } else {
        mode = "silent".into();
        say = None;
        aff = pick_aff(&job.affordances, &["hold_position", "observe", "patrol"], None);
    }

    let pkt = IntentPacket {
        mode,
        intent: aff.action_type.clone(),
        escalation: esc,
        stance: stance.normalized(),
        target_id: aff.target_id.clone(),
        target_pos: aff.target_pos.or(Some(job.self_pos)),
        say,
        issued_tick: job.tick,
        game_action: ga,
    };
    (pkt, thought)
}
