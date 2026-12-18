//! Live dialogue immersion layer:
//!
//! * [`ConversationManager`] — turn-locked 1-on-1 conversations. While locked, periodic/idle
//!   System-2 wakes for that NPC are suppressed; S2 wakes ONLY on player chat, a player
//!   physical/RPG action (incl. walking > 4 m away), S1 `beta_interrupt` / `beta_initiate`, or a
//!   Tier-4 emergency. At most one S2 request per NPC is in flight; extra triggers coalesce.
//! * `L3` feedback lines: `player_motion`, `player_appearance`, `active_context`,
//!   `recent_action_result` (all strictly inside `L3_private_tail`).
//! * [`talk_without_action`] — deterministic speech-to-action omission detector.
//! * [`sanitize_npc_text`] — strips asterisk/bracket stage directions; maps them to sprite icons.

use crate::sim::types::{dist2d, wrap_angle};
use serde::Serialize;

pub const CONVERSATION_LEAVE_M: f64 = 4.0;
pub const CONVERSATION_IDLE_END_TICKS: i64 = 30 * 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeReason {
    PlayerChat,
    PlayerAction,
    PlayerLeft,
    BetaInterrupt,
    BetaInitiate,
    Initiation,
    Emergency,
    Confrontation,
}

impl WakeReason {
    pub fn as_str(self) -> &'static str {
        match self {
            WakeReason::PlayerChat => "player_chat",
            WakeReason::PlayerAction => "player_action",
            WakeReason::PlayerLeft => "player_left",
            WakeReason::BetaInterrupt => "beta_interrupt",
            WakeReason::BetaInitiate => "beta_initiate",
            WakeReason::Initiation => "initiation",
            WakeReason::Emergency => "emergency",
            WakeReason::Confrontation => "confrontation",
        }
    }

    /// Reasons allowed to wake a turn-locked conversation partner.
    pub fn allowed_while_locked(self) -> bool {
        !matches!(self, WakeReason::Initiation)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeDecision {
    Fire,
    /// An S2 call for this NPC is already in flight: remember it and fire when the reply lands.
    Coalesce,
    Drop,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveConversation {
    pub npc_id: String,
    pub started_tick: i64,
    pub last_turn_tick: i64,
    pub awaiting_reply: bool,
    pub turns: u32,
    pub left_notified: bool,
    /// The player actually took part (spoke / acted), vs. an NPC-initiated opener only.
    pub player_engaged: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ConversationManager {
    pub active: Option<ActiveConversation>,
    #[serde(skip)]
    pending: Vec<(String, WakeReason, String)>,
    pub fired: u64,
    pub coalesced: u64,
    pub dropped: u64,
}

impl ConversationManager {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn partner(&self) -> Option<&str> {
        self.active.as_ref().map(|c| c.npc_id.as_str())
    }

    pub fn is_locked_with(&self, npc: &str) -> bool {
        self.partner() == Some(npc)
    }

    pub fn is_engaged(&self) -> bool {
        self.active.is_some()
    }

    /// The player engages `npc` (chat / action) — starts or refreshes the turn lock.
    pub fn begin(&mut self, npc: &str, tick: i64) {
        self.begin_inner(npc, tick, true);
    }

    /// An NPC opened the conversation (SalienceArbiter); the player has not engaged yet.
    pub fn begin_initiated(&mut self, npc: &str, tick: i64) {
        if self.active.is_none() {
            self.begin_inner(npc, tick, false);
        }
    }

    fn begin_inner(&mut self, npc: &str, tick: i64, player: bool) {
        if self.is_locked_with(npc) {
            if let Some(c) = self.active.as_mut() {
                c.last_turn_tick = tick;
                c.left_notified = false;
                c.player_engaged |= player;
            }
            return;
        }
        self.end();
        self.active = Some(ActiveConversation {
            npc_id: npc.to_string(),
            started_tick: tick,
            last_turn_tick: tick,
            awaiting_reply: false,
            turns: 0,
            left_notified: false,
            player_engaged: player,
        });
    }

    pub fn end(&mut self) {
        if let Some(c) = self.active.take() {
            self.pending.retain(|(n, ..)| n != &c.npc_id);
        }
    }

    /// Gate a System-2 wake. `in_flight` = the S2 worker is already thinking for this NPC.
    pub fn request_wake(&mut self, npc: &str, reason: WakeReason, in_flight: bool, prompt: &str) -> WakeDecision {
        let locked_other = self.active.as_ref().is_some_and(|c| c.npc_id != npc);
        let decision = if self.is_locked_with(npc) && !reason.allowed_while_locked() {
            WakeDecision::Drop
        } else if locked_other && reason == WakeReason::Initiation {
            // Never pull the player out of another conversation for a social initiation.
            WakeDecision::Drop
        } else if in_flight {
            // Keep only the newest pending trigger per NPC (latest player words win).
            self.pending.retain(|(n, ..)| n != npc);
            self.pending.push((npc.to_string(), reason, prompt.to_string()));
            WakeDecision::Coalesce
        } else {
            WakeDecision::Fire
        };
        match decision {
            WakeDecision::Fire => {
                self.fired += 1;
                if let Some(c) = self.active.as_mut().filter(|c| c.npc_id == npc) {
                    c.awaiting_reply = true;
                    c.turns += 1;
                }
            }
            WakeDecision::Coalesce => self.coalesced += 1,
            WakeDecision::Drop => self.dropped += 1,
        }
        decision
    }

    /// The S2 reply for `npc` landed; returns a coalesced trigger to fire now, if any.
    pub fn on_reply(&mut self, npc: &str, tick: i64) -> Option<(WakeReason, String)> {
        if let Some(c) = self.active.as_mut().filter(|c| c.npc_id == npc) {
            c.awaiting_reply = false;
            c.last_turn_tick = tick;
        }
        let idx = self.pending.iter().position(|(n, ..)| n == npc)?;
        let (_, r, p) = self.pending.remove(idx);
        Some((r, p))
    }

    /// Check the player walking away; returns `true` once when they cross `CONVERSATION_LEAVE_M`.
    pub fn check_left(&mut self, dist: f64, tick: i64) -> bool {
        let Some(c) = self.active.as_mut() else { return false };
        if dist > CONVERSATION_LEAVE_M && !c.left_notified {
            c.left_notified = true;
            if c.player_engaged {
                return true;
            }
            self.end();
            return false;
        }
        if dist > CONVERSATION_LEAVE_M * 2.0 || (tick - c.last_turn_tick > CONVERSATION_IDLE_END_TICKS && !c.awaiting_reply) {
            self.end();
        }
        false
    }
}

/// Per-NPC speech-to-action feedback that lands in the next turn's `L3`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct L3Feedback {
    pub player_motion: Option<String>,
    pub player_appearance: Option<String>,
    pub active_context: Option<String>,
    pub recent_action_result: Option<String>,
}

impl L3Feedback {
    /// Render the 4 compact optional lines (only present ones), in fixed order.
    pub fn render(&self) -> String {
        let mut s = String::new();
        for (k, v) in [
            ("player_motion", &self.player_motion),
            ("player_appearance", &self.player_appearance),
            ("active_context", &self.active_context),
            ("recent_action_result", &self.recent_action_result),
        ] {
            if let Some(v) = v.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                s.push_str(k);
                s.push_str(": ");
                s.push_str(v);
                s.push('\n');
            }
        }
        s
    }
}

fn place_name(p: [f64; 2], places: &[(String, [f64; 2])]) -> String {
    places
        .iter()
        .min_by(|a, b| dist2d(a.1, p).total_cmp(&dist2d(b.1, p)))
        .map(|x| x.0.clone())
        .unwrap_or_else(|| "the road".to_string())
}

/// `player_motion` from the NPC's point of view (fixes ambiguous replies like "ok lets go").
/// `places` are the active zone's named landmarks (for "walking toward the inn").
pub fn player_motion_line(player_pos: [f64; 2], player_vel: [f64; 2], player_facing: f64, npc_pos: [f64; 2], places: &[(String, [f64; 2])]) -> String {
    let d = dist2d(player_pos, npc_pos);
    let to_npc = (npc_pos[1] - player_pos[1]).atan2(npc_pos[0] - player_pos[0]);
    let facing_npc = wrap_angle(player_facing - to_npc).abs() <= 50f64.to_radians();
    let speed = player_vel[0].hypot(player_vel[1]);
    if speed < 0.25 {
        if facing_npc {
            format!("standing {d:.1}m away, facing you (not leaving)")
        } else {
            format!("standing {d:.1}m away, turned away from you")
        }
    } else {
        let vel_ang = player_vel[1].atan2(player_vel[0]);
        let toward = wrap_angle(vel_ang - to_npc).abs() <= 60f64.to_radians();
        let ahead = [player_pos[0] + player_vel[0] * 3.0, player_pos[1] + player_vel[1] * 3.0];
        if toward {
            format!("{d:.1}m away, walking toward you")
        } else if speed > 3.2 {
            format!("{d:.1}m away, running toward {} (leaving)", place_name(ahead, places))
        } else {
            format!("{d:.1}m away, turning away / walking toward {} (leaving)", place_name(ahead, places))
        }
    }
}

fn has_any(low: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| low.contains(k))
}

/// Deterministic speech-to-action omission detector. Returns the verb the words committed to
/// when that verb is legal but `cmd == "none"`.
pub fn talk_without_action(say: &str, cmd: &str, legal: &[String]) -> Option<&'static str> {
    if cmd != "none" || say.trim().is_empty() {
        return None;
    }
    let low = say.to_ascii_lowercase();
    let legal_has = |c: &str| legal.iter().any(|x| x == c);
    let negated = has_any(&low, &["not selling", "won't sell", "no deal", "can't sell", "not today", "not for you"]);
    let rules: [(&'static str, bool); 10] = [
        (
            "open_trade",
            !negated
                && has_any(&low, &["silver", "coin", "price", "cost", " each", "a piece"])
                && has_any(&low, &["deal", "here you go", "take a look", "have a look", "yours for", "sell you", "i'll sell", "sure", "buy", "pick what"]),
        ),
        ("refuse_service", negated || has_any(&low, &["not serving you", "get away from my stall", "take your business"])),
        ("arrest_player", has_any(&low, &["under arrest", "you're coming with me", "you are coming with me", "in irons"])),
        ("issue_fine", has_any(&low, &["pay the fine", "that's a fine", "fine of", "pay a fine", "silver fine"])),
        ("confiscate_stolen", has_any(&low, &["hand it over", "i'm taking that", "confiscat", "turn out your pockets"])),
        ("give_reward", has_any(&low, &["take this coin", "here's your reward", "for your trouble", "a few silver for you"])),
        ("lead_player_to", has_any(&low, &["follow me", "i'll show you", "this way", "i'll take you"])),
        ("invite_tavern_game", has_any(&low, &["roll the dice", "a game of", "play a hand", "fancy a game", "care to wager"])),
        ("return_stolen_item", has_any(&low, &["fine, take it back", "here's your coin back", "here, take it back", "giving it back"])),
        ("deny_town_entry", has_any(&low, &["not getting in", "turn back", "gate's shut to you", "no entry"])),
    ];
    rules
        .iter()
        .find(|(verb, hit)| *hit && legal_has(verb))
        .map(|(verb, _)| *verb)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sanitized {
    pub text: Option<String>,
    /// Sprite icon to show instead of narrated stage directions (`whisper` | `emote`).
    pub icon: Option<&'static str>,
}

/// Strip `*narration*`, `[stage directions]` and `(stage directions)` from NPC speech.
pub fn sanitize_npc_text(raw: &str) -> Sanitized {
    // Leading `<Verb>: "..."` stage-direction leak (e.g. `Spit: "Get lost."`, `Sighs heavily: "Fine."`).
    let (lead, raw) = strip_verb_prefix(raw);
    let mut out = String::with_capacity(raw.len());
    let mut narration = lead;
    let mut close: Option<char> = None;
    for ch in raw.chars() {
        match close {
            Some(c) if ch == c => close = None,
            Some(_) => narration.push(ch),
            None => match ch {
                '*' => close = Some('*'),
                '[' => close = Some(']'),
                '(' if looks_like_direction(raw) => close = Some(')'),
                _ => out.push(ch),
            },
        }
    }
    let nlow = narration.to_ascii_lowercase();
    let icon = if nlow.contains("whisper") || nlow.contains("low voice") || nlow.contains("murmur") {
        Some("whisper")
    } else if !nlow.trim().is_empty() {
        Some("emote")
    } else {
        None
    };
    let cleaned = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let cleaned = cleaned.trim_matches(|c: char| c == '"' || c.is_whitespace()).to_string();
    let has_words = cleaned.chars().any(|c| c.is_alphanumeric());
    Sanitized {
        text: has_words.then_some(cleaned),
        icon,
    }
}

/// Split off a leading 1-3 word stage direction followed by a colon and an opening quote
/// (`Spit: "..."`). Returns `(direction, rest)`; untouched when there is no such prefix.
fn strip_verb_prefix(raw: &str) -> (String, &str) {
    let t = raw.trim_start();
    let Some(colon) = t.find(':') else { return (String::new(), raw) };
    let (head, tail) = (&t[..colon], t[colon + 1..].trim_start());
    let words: Vec<&str> = head.split_whitespace().collect();
    let te = tail.trim_end();
    let quoted = (tail.starts_with('"') || tail.starts_with('\u{201c}')) && (te.ends_with('"') || te.ends_with('\u{201d}')) && te.len() > 1;
    let wordy = !words.is_empty() && words.len() <= 3 && words.iter().all(|w| w.chars().all(|c| c.is_alphabetic() || c == '-' || c == '\''));
    let capital = head.chars().next().is_some_and(|c| c.is_uppercase());
    if quoted && wordy && capital {
        let rest = te.trim_start_matches(['"', '\u{201c}']).trim_end_matches(['"', '\u{201d}']);
        (head.to_string(), rest)
    } else {
        (String::new(), raw)
    }
}

fn looks_like_direction(raw: &str) -> bool {
    let low = raw.to_ascii_lowercase();
    ["(sigh", "(whisper", "(laugh", "(nod", "(shrug", "(grin", "(chuckle", "(low"].iter().any(|k| low.contains(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legal(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn sanitizer_strips_verb_colon_stage_directions_and_asterisks() {
        let a = sanitize_npc_text("Spit: \"Get out of my sight.\"");
        assert_eq!(a.text.as_deref(), Some("Get out of my sight."));
        assert_eq!(a.icon, Some("emote"));
        let b = sanitize_npc_text("Leans in low: \"The ruins glow at night.\"");
        assert_eq!(b.text.as_deref(), Some("The ruins glow at night."));
        let c = sanitize_npc_text("*whispers* Stay off the road after dark.");
        assert_eq!(c.text.as_deref(), Some("Stay off the road after dark."));
        assert_eq!(c.icon, Some("whisper"));
        // Ordinary speech with a colon is untouched.
        let d = sanitize_npc_text("Price is simple: six silver.");
        assert_eq!(d.text.as_deref(), Some("Price is simple: six silver."));
        let e = sanitize_npc_text("Note this: \"no refunds\" is the rule.");
        assert_eq!(e.text.as_deref(), Some("Note this: \"no refunds\" is the rule."), "a quote mid-sentence is speech, not a stage direction");
    }

    #[test]
    fn turn_lock_coalesces_and_blocks_initiations() {
        let mut c = ConversationManager::default();
        c.begin("m", 0);
        assert_eq!(c.request_wake("m", WakeReason::PlayerChat, false, "hi"), WakeDecision::Fire);
        assert_eq!(c.request_wake("m", WakeReason::PlayerChat, true, "hello?"), WakeDecision::Coalesce);
        assert_eq!(c.request_wake("m", WakeReason::PlayerChat, true, "you there?"), WakeDecision::Coalesce);
        assert_eq!(c.request_wake("m", WakeReason::Initiation, false, ""), WakeDecision::Drop);
        assert_eq!(c.request_wake("other", WakeReason::Initiation, false, ""), WakeDecision::Drop);
        assert_eq!(c.on_reply("m", 10), Some((WakeReason::PlayerChat, "you there?".into())));
        assert_eq!(c.on_reply("m", 11), None);
        assert!(!c.check_left(2.0, 12));
        assert!(c.check_left(4.5, 13));
        assert!(!c.check_left(4.6, 14), "leave fires once");
        c.check_left(9.0, 15);
        assert!(!c.is_engaged());
    }

    #[test]
    fn talk_without_action_flags_obvious_omissions() {
        let l = legal(&["none", "open_trade", "refuse_service", "give_reward"]);
        assert_eq!(talk_without_action("Three silver each. Deal—have a look.", "none", &l), Some("open_trade"));
        assert_eq!(talk_without_action("Three silver each. Deal.", "open_trade", &l), None);
        assert_eq!(talk_without_action("Not selling to you today.", "none", &l), Some("refuse_service"));
        assert_eq!(talk_without_action("You're under arrest.", "none", &l), None, "illegal verb is not flagged");
        assert_eq!(talk_without_action("Evening. Rain's coming.", "none", &l), None);
    }

    #[test]
    fn sanitizer_strips_stage_directions() {
        let s = sanitize_npc_text("*low whispers* Keep your voice down.");
        assert_eq!(s.text.as_deref(), Some("Keep your voice down."));
        assert_eq!(s.icon, Some("whisper"));
        let s2 = sanitize_npc_text("*sighs*");
        assert_eq!(s2.text, None);
        assert_eq!(s2.icon, Some("emote"));
        assert_eq!(sanitize_npc_text("Fine (sighs) take it.").text.as_deref(), Some("Fine take it."));
        assert_eq!(sanitize_npc_text("Two loaves (fresh) for four.").text.as_deref(), Some("Two loaves (fresh) for four."));
        let fb = L3Feedback {
            player_motion: Some("standing 1.2m away, facing you (not leaving)".into()),
            recent_action_result: Some("you opened trade (0.85x)".into()),
            ..Default::default()
        };
        assert_eq!(fb.render(), "player_motion: standing 1.2m away, facing you (not leaving)\nrecent_action_result: you opened trade (0.85x)\n");
        let m = player_motion_line([10.0, 10.0], [0.0, 0.0], 0.0, [11.2, 10.0], &[]);
        assert_eq!(m, "standing 1.2m away, facing you (not leaving)");
        assert!(player_motion_line([10.0, 10.0], [-2.5, 0.5], std::f64::consts::PI, [11.2, 10.0], &[("the inn".to_string(), [2.0, 10.0])]).contains("leaving"));
    }
}
