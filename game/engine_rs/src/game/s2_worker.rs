//! Async priority-queued System-2 worker: supports both live native `llama.cpp` GGUF + PersonaBank
//! + GBNF grammar AND canon `SaltmereMockBrain` (`fast-mock`).

use crate::game::law_and_social::mock_social_line;
use crate::ml::llama_rt::SaltmereLlamaRuntime;
use crate::ml::persona_bank::{PersonaBank, parse_l3_persona_context};
use crate::sim::canon::{CharacterCard, WorldCanon};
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
        canon: WorldCanon,
        seed: u64,
    ) -> Self {
        let (job_tx, job_rx) = unbounded::<S2Job>();
        let (done_tx, done_rx) = unbounded::<S2Completed>();
        let (tok_tx, tok_rx) = unbounded::<S2TokenDelta>();
        let thinking = Arc::new(Mutex::new(HashMap::<String, i64>::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let mut active_backend = "fast-mock".to_string();
        let mut load_status = "fast-mock".to_string();
        let mut live_rt: Option<SaltmereLlamaRuntime> = None;
        let mut persona_bank: Option<PersonaBank> = None;

        if backend == "live" {
            let model_path = resolve_file(model_override, DEFAULT_MODEL_CANDIDATES, repo_root);
            let bank_path = resolve_file(persona_override, DEFAULT_PERSONA_BANK_CANDIDATES, repo_root);
            if let Some(bp) = bank_path {
                match PersonaBank::load(&bp) {
                    Ok(pb) => persona_bank = Some(pb),
                    Err(e) => eprintln!("[saltmere-s2] PersonaBank load warning: {e}"),
                }
            }
            if let Some(mp) = model_path {
                match SaltmereLlamaRuntime::open(repo_root, &mp, 999, 3072, 1024, seed) {
                    Ok(rt) => {
                        if let Some(ref pb) = persona_bank {
                            rt.precompute_persona_styles(pb, style_alpha);
                        }
                        active_backend = "live".into();
                        load_status = format!("live:llamacpp:{}", rt.model_name);
                        live_rt = Some(rt);
                    }
                    Err(e) => {
                        load_status = format!("fast-mock (llamacpp fallback: {e})");
                        eprintln!("[saltmere-s2] {load_status}");
                    }
                }
            } else {
                load_status = "fast-mock (GGUF model not found)".into();
            }
        }

        let stop_bg = stop.clone();
        let think_bg = thinking.clone();
        let handle = thread::Builder::new()
            .name("saltmere-s2-worker".into())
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
                        let (pkt, thought, latent) = if let Some(ref rt) = live_rt {
                            run_live_job(rt, persona_bank.as_ref(), style_alpha, &job, &tok_tx)
                                .unwrap_or_else(|e| {
                                    eprintln!("[saltmere-s2] live error for {}: {e}", job.npc_id);
                                    let (p, th) = mock_infer(&canon, &job, &mut turn_counter);
                                    (p, th, None)
                                })
                        } else {
                            let (p, th) = mock_infer(&canon, &job, &mut turn_counter);
                            (p, th, None)
                        };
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
    rt: &SaltmereLlamaRuntime,
    bank: Option<&PersonaBank>,
    style_alpha: f32,
    job: &S2Job,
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
        0.55,
        0.92,
        1.12,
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
    canon: &WorldCanon,
    job: &S2Job,
    turn_counter: &mut HashMap<String, usize>,
) -> (IntentPacket, String) {
    let card = &job.card;
    let nid = card.card_id.as_str();
    let arch = card.arch();
    let legal = |c: &str| job.legal_cmds.iter().any(|x| x == c);
    let maybe = |cmd: &str, target: &str, val: f32| {
        if legal(cmd) { GameAction::new(cmd, target, val) } else { GameAction::default() }
    };
    let n_turn = *turn_counter.entry(nid.to_string()).or_insert(0);
    turn_counter.insert(nid.to_string(), n_turn + 1);

    let heard = job.player_prompt.as_str();
    let low = heard.to_ascii_lowercase();
    let addressed = job.forced_direct || !heard.is_empty();
    let overheard_low: Vec<String> = job.overheard_names.iter().map(|s| s.to_ascii_lowercase()).collect();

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
    let mut thought = "Keep an eye on the quay and mind my shift.".to_string();
    let mut aff = pick_aff(&job.affordances, &["converse", "hold_position"], Some("player"));

    if job.in_crisis {
        esc = if job.was_attacked || job.player_armed { EscalationStage::ActiveCrisis } else { EscalationStage::WarningDefusable };
        match arch {
            Archetype::Guard => {
                stance.aggression = stance.aggression.max(0.65);
                stance.urgency = stance.urgency.max(0.85);
                if job.player_armed && legal("aim_warning") {
                    ga = GameAction::new("aim_warning", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["confront", "warn_off", "hold_position"], Some("player"));
                    thought = "Steel out on the quay—ready truncheon and force them to drop it.".into();
                    say = Some(style_line(card, "Drop that steel right now, courier—hands where the Watch can see them!"));
                } else if legal("draw_weapon") {
                    ga = GameAction::new("draw_weapon", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["confront", "warn_off", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Hands off! Strike a soul on Saltmere quay and you'll answer to the Watch!"));
                } else {
                    aff = pick_aff(&job.affordances, &["warn_off", "confront", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Easy there! Step back from the crowd and keep your hands clear!"));
                }
            }
            Archetype::Merchant => {
                stance.fear = stance.fear.max(0.65);
                if legal("close_shop") {
                    ga = GameAction::new("close_shop", "", 0.0);
                    aff = pick_aff(&job.affordances, &["warn_off", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Shutters down! Get away from my stall—Watch, over here!"));
                } else if legal("report_crime") {
                    ga = GameAction::new("report_crime", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "warn_off"], Some("player"));
                    say = Some(style_line(card, "Watch! Harbor Watch—trouble by the stalls!"));
                } else {
                    aff = pick_aff(&job.affordances, &["flee", "warn_off", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Watch your elbows, fool! Keep back!"));
                }
            }
            _ => {
                stance.fear = stance.fear.max(0.72);
                if legal("pull_alarm") {
                    ga = GameAction::new("pull_alarm", "curfew_bell", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Ring the bell! Trouble on the wharf!"));
                } else if legal("report_crime") {
                    ga = GameAction::new("report_crime", "player", 0.0);
                    aff = pick_aff(&job.affordances, &["call_guards", "flee", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Harbor Watch! Somebody's starting blood on the quay!"));
                } else {
                    aff = pick_aff(&job.affordances, &["flee", "warn_off", "hold_position"], Some("player"));
                    say = Some(style_line(card, "Tide take it—back off! Watch, help!"));
                }
            }
        }
    } else if let Some((ref item, _)) = job.presented_item {
        mode = "speak".into();
        let hostile_mood = job.grudge >= 0.4;
        let line = match (item.as_str(), nid) {
            ("cooked_ledger", "sw_g_ysolde") if hostile_mood => {
                stance.trust = 0.2;
                "I'll not take evidence from a brawler. Keep your paper and keep walking."
            }
            ("cooked_ledger", "sw_g_ysolde") => {
                ga = maybe("unlock_door", "shed_gate", 0.0);
                stance.trust = 0.78;
                "Osric's own tally marks against the seal-book. Pell, fetch irons. I'm unbarring that shed."
            }
            ("cooked_ledger", "sw_m_osric") => {
                ga = maybe("give_reward", "reward:coin_pouch", 30.0);
                stance.trust = 0.72;
                "Where did you find this? No matter. Thirty silver and a wharf pass, and it never existed."
            }
            ("cooked_ledger", "sw_g_harl") => "Give it here, quick. Osric pays well for paper like this.",
            ("cooked_ledger", "sw_m_liesel") => "My ledger! Keep it hidden. Ysolde is the only one who would act on it.",
            ("cooked_ledger", _) => "That's Guild paper. I want no part of it. Take it to the Watch-Sergeant.",

            ("smuggler_manifest", "sw_g_ysolde") => {
                if overheard_low.iter().any(|n| n.starts_with("harl") || n.starts_with("pell") || n.starts_with("corwen")) {
                    "Not here. Not with the Watch listening. Put that away."
                } else {
                    stance.trust = 0.66;
                    "Teodric's name, in a smuggler's tally. Give it here. Nobody else ever sees this."
                }
            }
            ("smuggler_manifest", "sw_c_magda") => {
                stance.trust = 0.72;
                "My tally! Clever courier. Keep your mouth shut and you'll run crates for me."
            }
            ("smuggler_manifest", "sw_m_bram") => "Burn that before the Watch sees it! My barrels are on that list.",
            ("smuggler_manifest", "sw_g_corwen") => "Put that away before someone reads my name on it.",
            ("smuggler_manifest", _) => "Pier business. Smugglers' tallies get people drowned, courier.",

            ("bonded_grain_sack", "sw_c_nessa") => {
                stance.trust = 0.85;
                "Barley! Real barley! Tide bless you, my little ones will eat tonight."
            }
            ("bonded_grain_sack", "sw_c_brannoc") if hostile_mood => "Grain from your hands? I don't trust gifts from a man who bloodied my crew.",
            ("bonded_grain_sack", "sw_c_brannoc") => {
                ga = maybe("offer_favor", "player", 0.0);
                stance.trust = 0.78;
                "Guild barley out of the bonded shed? That's all the proof the quay needs. Hook-gangs, up!"
            }
            ("bonded_grain_sack", "sw_m_osric") => "That's bonded Guild stock! Thief! Put it back before I call the Watch.",
            ("bonded_grain_sack", "sw_m_hesk") => "With this much barley I could bake for the whole ration line.",
            ("bonded_grain_sack", _) => "Bonded barley? Half the quay would kill for that sack. Hide it.",

            ("shed_key", _) if arch == Archetype::Guard => "Where did you get a shed key? That's Watch property.",
            ("shed_key", _) => "The bonded shed key? Don't let the Watch see you with that.",
            _ => {
                stance.trust = 0.68;
                "For me? That's kind of you, courier. I won't forget it."
            }
        };
        thought = format!("Reacting to presented item [{item}].");
        say = Some(style_line(card, line));
    } else if nid == "sw_m_liesel" && contains_any(&low, &["ledger", "tall", "osric", "proof", "hoard", "books", "cooked"]) {
        mode = "speak".into();
        if overheard_low.iter().any(|n| n.starts_with("osric")) {
            stance.fear = 0.75;
            say = Some(style_line(card, "Not here. Not now. Please, just buy something and go."));
        } else if job.trust >= 0.1 || job.recent_dialogue.len() >= 2 {
            ga = maybe("offer_favor", "player", 0.0);
            stance.trust = 0.72;
            say = Some(style_line(card, "Osric's tallies never match the seal-book. Here, my ledger. Take it to someone who'll act."));
        } else {
            say = Some(style_line(card, "Why would a courier care about Guild tallies? Ask me again when I know you better."));
        }
    } else if nid == "sw_c_brannoc" && low.contains("eamon") && contains_any(&low, &["inform", "snitch", "rat", "gossip", "watch", "spy"]) {
        mode = "speak".into();
        stance.trust = 0.74;
        say = Some(style_line(card, "Eamon? Selling us to the Watch for soup? Then we march tonight, and no rat stops us."));
    } else if (nid == "sw_m_osric" || nid == "sw_g_harl") && low.contains("brannoc") && contains_any(&low, &["raid", "break", "shed", "tonight", "plan"]) {
        mode = "speak".into();
        if nid == "sw_m_osric" {
            ga = maybe("give_reward", "reward:coin_pouch", 30.0);
            say = Some(style_line(card, "Tonight? Harl! Ring that bell early. You, thirty silver for your loyalty to the Guild."));
        } else {
            say = Some(style_line(card, "Brannoc's raiding the shed? Here's eight silver. Now go tell Osric yourself."));
        }
    } else if let Some((ref verb, rung)) = job.social_verb {
        mode = "speak".into();
        say = Some(style_line(card, mock_social_line(nid, verb, job.trust, job.grudge, rung, n_turn)));
        thought = format!("Kael chose to {verb} me; answer in my own voice.");
        if verb == "antagonize" {
            esc = EscalationStage::WarningDefusable;
            stance.aggression = (stance.aggression + 0.2 * rung as f32).min(1.0);
            aff = pick_aff(&job.affordances, &["warn_off", "converse", "hold_position"], Some("player"));
        }
    } else if addressed && contains_any(&low, &["bribe", "silver", "coin", "look away", "blind eye", "pocket", "pay you", "slip"]) {
        let corrupt = matches!(card.disposition.as_str(), "on the take" | "sells writs" | "fence" | "hoarder" | "smugglers' lookout");
        if job.superior_in_earshot || !legal("accept_bribe") {
            esc = EscalationStage::WarningDefusable;
            say = Some(style_line(
                card,
                if corrupt && job.superior_in_earshot {
                    "Keep your silver in your coat—walls and sergeants have ears on this quay."
                } else {
                    "Put that coin away before I log you for bribing on the wharf."
                },
            ));
        } else if corrupt || job.trust >= 0.15 {
            stance.trust = (stance.trust + 0.25).min(1.0);
            if legal("unlock_door") && contains_any(&low, &["gate", "door", "shed", "open", "unlock", "key"]) {
                ga = GameAction::new("unlock_door", "shed_gate", 0.0);
                say = Some(style_line(card, "Quietly then. The shed latch is slipped—don't make me regret it."));
            } else {
                ga = GameAction::new("accept_bribe", "player", 5.0);
                say = Some(style_line(card, "Coin talks louder than curfew bells. Keep your head down and walk on."));
            }
        } else {
            esc = EscalationStage::WarningDefusable;
            say = Some(style_line(card, "Keep your silver, courier. The Watch doesn't bend for pocket change."));
        }
    } else if addressed && contains_any(&low, &["gate", "door", "shed", "open", "unlock", "key", "warehouse", "let me in"]) {
        if legal("unlock_door") {
            if job.trust >= 0.15 || (matches!(card.disposition.as_str(), "sells writs" | "on the take") && !job.superior_in_earshot) {
                ga = GameAction::new("unlock_door", "shed_gate", 0.0);
                say = Some(style_line(card, "Alright—the shed gate's unlatched. Quick look, no lifting stamped barley."));
            } else {
                say = Some(style_line(card, "That iron gate stays barred until you show a stamped writ—or give me reason to trust you."));
            }
        } else {
            say = Some(style_line(card, "I don't carry the shed key—talk to Ysolde, Corwen, or old Osric Fenn by the grain counter."));
        }
    } else if addressed && arch == Archetype::Merchant && (contains_any(&low, &["buy", "sell", "trade", "wares", "goods", "loaf", "barley", "bread", "fish", "herring", "rope", "oil", "grain", "pass", "price", "shop", "stall"]) || heard.split_whitespace().count() <= 5) {
        if job.grudge >= 0.35 || job.patience < 0.25 {
            if legal("close_shop") && job.grudge >= 0.55 {
                ga = GameAction::new("close_shop", "", 0.0);
                say = Some(style_line(card, "Shop's shut! Take your business down the slipway."));
            } else if legal("refuse_service") {
                ga = GameAction::new("refuse_service", "player", 0.0);
                say = Some(style_line(card, "Not selling to you today. Move along from my counter."));
            } else {
                say = Some(style_line(card, "You've worn my patience thin, courier. Come back with better manners."));
            }
        } else if legal("open_trade") {
            let base = match card.disposition.as_str() {
                "hoarder" | "price-gouger" => 1.15f32,
                "honest" | "tired and fair" => 0.95f32,
                _ => 1.0f32,
            };
            let mult = ((base - job.trust * 0.25 + job.grudge * 0.4).clamp(0.75, 1.5) * 100.0).round() / 100.0;
            ga = GameAction::new("open_trade", "player", mult);
            say = Some(style_line(
                card,
                if mult <= 0.9 {
                    "For a fair hand on the wharf, I'll shave the tally. Have a look at my wares."
                } else if mult >= 1.15 {
                    "Barley barges are on the seabed, friend—prices are steep, take it or leave it."
                } else {
                    "Count your silver and pick what you need before the curfew bell rings."
                },
            ));
        } else {
            say = Some(style_line(card, "Meet me right by the stall counter if you're buying—chits or clean silver only."));
        }
    } else if addressed && contains_any(&low, &["rumor", "news", "smuggler", "pier", "curfew", "where", "direction", "map", "tavern", "secret", "brother", "teodric"]) {
        if legal("mark_map_location") && contains_any(&low, &["where", "pier", "tavern", "shed", "map", "smuggler"]) {
            let place = if low.contains("pier") || low.contains("smuggler") {
                "dock_lookout"
            } else if low.contains("tavern") {
                "hearth_table"
            } else {
                "corner_shop"
            };
            ga = GameAction::new("mark_map_location", place, 0.0);
            say = Some(style_line(card, "I've chalked the spot on your harbor chart—watch the shadows near the eastern pier after dusk."));
        } else if let Some(bn) = canon.beat_notes.get(&job.beat).filter(|_| job.beat != "calm") {
            say = Some(style_line(card, &format!("Haven't you noticed {bn}? Keep your dock pass handy and steer clear of the eastern pier.")));
        } else {
            let line = match arch {
                Archetype::Guard => "Curfew bell rings from the lantern-post at dusk. No writ, no walking the quays.",
                Archetype::Merchant => "Three weeks since the barley barges went down. Guild tallies are tight and tempers tighter.",
                _ => "Dockers swear the Guild's hoarding grain behind that iron shed gate while the ration line starves.",
            };
            say = Some(style_line(card, line));
        }
    } else if addressed && contains_any(&low, &["help", "favor", "thanks", "sorry", "please", "friend", "peace"]) {
        stance.trust = (stance.trust + 0.15).min(1.0);
        if legal("give_reward") && job.trust >= 0.1 {
            ga = GameAction::new("give_reward", "reward:coin_pouch", 4.0);
            say = Some(style_line(card, "Here—take a few silver for your trouble. Good hands are rare on Saltmere wharf."));
        } else if legal("offer_favor") {
            ga = GameAction::new("offer_favor", "player", 0.0);
            say = Some(style_line(card, "Appreciate that, courier. Remember my face if you need a word put in on the quay."));
        } else {
            say = Some(style_line(card, "Much obliged. Stay dry and keep clear of the Watch when the bell tolls."));
        }
    } else if addressed {
        let line = match nid {
            "sw_g_ysolde" => "Courier. Show your writ and keep clear of the bonded shed. Understood?",
            "sw_g_harl" => "My knees ache worse than this damp—what do you want with a watchman, eh?",
            "sw_m_osric" => "Harbor Guild business is conducted by ledger and seal. Do you carry a grain chit?",
            "sw_c_brannoc" => "Another runner sniffing around the ration line? Tell the Guild the dockers aren't blind.",
            _ if arch == Archetype::Merchant => "Evening, courier. Need goods before the curfew bell?",
            _ => "Quiet tide so far, courier, though the Watch is jumpy tonight. Something you need?",
        };
        say = Some(style_line(card, line));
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
