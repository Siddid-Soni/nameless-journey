//! Zero-LLM ambient bark pool + rate gate. Replaces every System-2 call for background chatter:
//! barks render as floating pixel bubbles over the NPC sprite (never in the dialogue log), at most
//! once every 15-30 s per NPC, and are muted during an active player conversation except Tier-4
//! emergencies ("Thief!", alarms).

use crate::sim::types::crc32_str;
use std::collections::HashMap;

pub const BARK_MIN_TICKS: i64 = 30 * 15;
pub const BARK_SPAN_TICKS: i64 = 30 * 15;
pub const GLOBAL_BARK_GAP_TICKS: i64 = 30 * 4;
pub const IDLE_BARK_PERIOD_TICKS: i64 = 60;

#[derive(Debug, Clone, Default)]
pub struct BarkScheduler {
    next_ok: HashMap<String, i64>,
    last_global: i64,
    rot: HashMap<String, usize>,
    pub emitted: u64,
    pub muted: u64,
}

impl BarkScheduler {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Per-NPC jittered interval in [15 s, 30 s).
    pub fn interval_for(npc: &str) -> i64 {
        BARK_MIN_TICKS + (crc32_str(npc) as i64 % BARK_SPAN_TICKS)
    }

    /// Gate any ambient line. Tier-4 emergencies bypass both the mute and the rate limit.
    pub fn allow(&mut self, npc: &str, tick: i64, tier4: bool, conversation_active: bool) -> bool {
        if tier4 {
            self.next_ok.insert(npc.to_string(), tick + Self::interval_for(npc));
            self.emitted += 1;
            return true;
        }
        if conversation_active {
            self.muted += 1;
            return false;
        }
        if self.next_ok.get(npc).is_some_and(|&t| tick < t) || tick - self.last_global < GLOBAL_BARK_GAP_TICKS {
            return false;
        }
        self.next_ok.insert(npc.to_string(), tick + Self::interval_for(npc));
        self.last_global = tick;
        self.emitted += 1;
        true
    }

    /// Deterministic rotating pick from a content bark pool (`dialogue_lines.json` `ambient`).
    pub fn pick(&mut self, npc: &str, lines: &[String]) -> Option<String> {
        if lines.is_empty() {
            return None;
        }
        let k = self.rot.entry(npc.to_string()).or_insert((crc32_str(npc) as usize) % lines.len());
        let line = lines[*k % lines.len()].clone();
        *k += 1;
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pools_sized_and_gate_rate_limits_and_mutes() {
        let c = crate::content::Content::load_repo_default().unwrap();
        for (group, blocks) in &c.lines.ambient {
            for b in ["morning", "work", "evening_tavern", "night_sleep"] {
                assert!(blocks.get(b).is_some_and(|v| !v.is_empty()), "{group}/{b} has no barks");
            }
        }
        let mut b = BarkScheduler::default();
        let iv = BarkScheduler::interval_for("npc");
        assert!((450..900).contains(&iv));
        assert!(b.allow("npc", 1000, false, false));
        assert!(!b.allow("npc", 1000 + iv - 1, false, false));
        assert!(b.allow("npc", 1000 + iv, false, false));
        assert!(!b.allow("other", 1000 + iv + 5, false, false), "global gap");
        assert!(!b.allow("other", 5000, false, true), "muted during conversation");
        assert!(b.allow("other", 5001, true, true), "tier-4 bypasses mute");
        let pool = c.lines.ambient["town_watch"]["work"].clone();
        let a = b.pick("x", &pool);
        let d = b.pick("x", &pool);
        assert_ne!(a, d);
        assert!(b.pick("x", &[]).is_none());
    }
}
