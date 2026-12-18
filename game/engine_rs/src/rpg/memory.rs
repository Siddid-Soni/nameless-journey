//! Per-NPC structured episodic memory with commitment tags, a 4-bullet hot dossier for `L3`,
//! an in-RAM cold archive, and a zero-LLM co-located gossip tick with credibility decay.
//!
//! Epistemic rule: an NPC only ever learns an episode by (a) experiencing/witnessing it, or
//! (b) hearing it from a co-located NPC it trusts (gossip). Nothing here reads global truth.

use crate::sim::mind::NpcAgent;
use crate::sim::types::{crc32_str, dist2d};
use crate::sim::world::World;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

pub const HOT_DOSSIER_CAP: usize = 4;
pub const WARM_CAP: usize = 24;
pub const COLD_CAP: usize = 256;
pub const GOSSIP_PERIOD_TICKS: i64 = 150;
pub const GOSSIP_NPC_COOLDOWN_TICKS: i64 = 600;
pub const GOSSIP_RANGE_M: f64 = 2.6;
pub const GOSSIP_MIN_TIE_TRUST: f32 = 0.2;
pub const GOSSIP_DECAY: f32 = 0.7;
pub const GOSSIP_MIN_CREDIBILITY: f32 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitmentTag {
    Gift,
    Debt,
    Promise,
    Gambling,
    TheftWitnessed,
    TheftCommitted,
    Crime,
    Secret,
    Rumor,
    Plain,
}

impl CommitmentTag {
    pub fn as_str(self) -> &'static str {
        match self {
            CommitmentTag::Gift => "gift",
            CommitmentTag::Debt => "debt",
            CommitmentTag::Promise => "promise",
            CommitmentTag::Gambling => "gambling",
            CommitmentTag::TheftWitnessed => "theft_witnessed",
            CommitmentTag::TheftCommitted => "theft_committed",
            CommitmentTag::Crime => "crime",
            CommitmentTag::Secret => "secret",
            CommitmentTag::Rumor => "rumor",
            CommitmentTag::Plain => "note",
        }
    }

    /// Structured commitments outrank plain notes in the hot dossier.
    pub fn bonus(self) -> f32 {
        match self {
            CommitmentTag::Debt | CommitmentTag::Promise | CommitmentTag::TheftWitnessed => 0.6,
            CommitmentTag::Gift | CommitmentTag::Gambling | CommitmentTag::Crime | CommitmentTag::Secret => 0.45,
            CommitmentTag::TheftCommitted => 0.4,
            CommitmentTag::Rumor => 0.2,
            CommitmentTag::Plain => 0.0,
        }
    }

    pub fn gossip_worthy(self) -> bool {
        matches!(
            self,
            CommitmentTag::TheftWitnessed | CommitmentTag::Crime | CommitmentTag::Gambling | CommitmentTag::Rumor
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Episode {
    pub tick: i64,
    pub tag: CommitmentTag,
    /// Who the episode is about (`"player"` or an npc id).
    pub about: String,
    pub text: String,
    pub salience: f32,
    pub credibility: f32,
    pub rumor_id: u64,
    /// Original tag before it travelled as gossip.
    pub source_tag: CommitmentTag,
    pub from_gossip: bool,
    pub resolved: bool,
}

impl Episode {
    pub fn new(tick: i64, tag: CommitmentTag, about: &str, text: impl Into<String>, salience: f32) -> Self {
        let text = text.into();
        let rumor_id = (crc32_str(about) as u64) << 32 | crc32_str(&text) as u64;
        Self {
            tick,
            tag,
            about: about.to_string(),
            text,
            salience: salience.clamp(0.0, 1.0),
            credibility: 1.0,
            rumor_id,
            source_tag: tag,
            from_gossip: false,
            resolved: false,
        }
    }

    fn score(&self, now: i64) -> f32 {
        let age_min = ((now - self.tick).max(0) as f32) / 1800.0; // per real minute
        let unresolved = if self.resolved { -0.5 } else { 0.0 };
        self.salience + self.tag.bonus() + unresolved + 0.15 * self.credibility - 0.04 * age_min
    }

    pub fn bullet(&self) -> String {
        if self.from_gossip {
            format!("[{} heard] {}", self.source_tag.as_str(), self.text)
        } else {
            format!("[{}] {}", self.tag.as_str(), self.text)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EpisodicMemory {
    warm: Vec<Episode>,
    cold: Vec<Episode>,
    known_rumors: HashSet<u64>,
    pub last_gossip_tick: i64,
}

impl EpisodicMemory {
    pub fn push(&mut self, ep: Episode) {
        if self.known_rumors.contains(&ep.rumor_id) {
            // Re-experiencing refreshes salience instead of duplicating.
            if let Some(e) = self.warm.iter_mut().find(|e| e.rumor_id == ep.rumor_id) {
                e.tick = ep.tick;
                e.salience = e.salience.max(ep.salience);
                e.credibility = e.credibility.max(ep.credibility);
            }
            return;
        }
        self.known_rumors.insert(ep.rumor_id);
        self.warm.push(ep);
        if self.warm.len() > WARM_CAP {
            // Evict the least salient-and-oldest plain episode first, to the cold archive.
            let now = self.warm.iter().map(|e| e.tick).max().unwrap_or(0);
            let idx = self
                .warm
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.score(now).total_cmp(&b.1.score(now)))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let ev = self.warm.remove(idx);
            self.cold.push(ev);
            if self.cold.len() > COLD_CAP {
                self.cold.remove(0);
            }
        }
    }

    pub fn record(&mut self, tick: i64, tag: CommitmentTag, about: &str, text: impl Into<String>, salience: f32) {
        self.push(Episode::new(tick, tag, about, text, salience));
    }

    pub fn knows(&self, rumor_id: u64) -> bool {
        self.known_rumors.contains(&rumor_id)
    }

    pub fn len(&self) -> usize {
        self.warm.len() + self.cold.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn cold_len(&self) -> usize {
        self.cold.len()
    }

    pub fn all(&self) -> impl Iterator<Item = &Episode> {
        self.warm.iter().chain(self.cold.iter())
    }

    /// Top-`HOT_DOSSIER_CAP` episodes for the L3 dossier (commitments surface automatically).
    pub fn hot_dossier(&self, now: i64) -> Vec<&Episode> {
        let mut v: Vec<&Episode> = self.warm.iter().collect();
        v.sort_by(|a, b| b.score(now).total_cmp(&a.score(now)).then_with(|| b.tick.cmp(&a.tick)));
        v.truncate(HOT_DOSSIER_CAP);
        v
    }

    pub fn hot_bullets(&self, now: i64) -> Vec<String> {
        self.hot_dossier(now).into_iter().map(Episode::bullet).collect()
    }

    pub fn by_tag(&self, tag: CommitmentTag) -> impl Iterator<Item = &Episode> {
        self.all().filter(move |e| e.tag == tag || (e.from_gossip && e.source_tag == tag))
    }

    pub fn has_open(&self, tag: CommitmentTag, about: &str) -> bool {
        self.warm.iter().any(|e| e.tag == tag && e.about == about && !e.resolved)
    }

    pub fn resolve(&mut self, tag: CommitmentTag, about: &str) {
        for e in self.warm.iter_mut().filter(|e| e.tag == tag && e.about == about) {
            e.resolved = true;
        }
    }

    /// Keyword recall across warm + cold archive (newest first).
    pub fn recall(&self, keyword: &str) -> Vec<&Episode> {
        let k = keyword.to_ascii_lowercase();
        let mut v: Vec<&Episode> = self.all().filter(|e| e.text.to_ascii_lowercase().contains(&k)).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.tick));
        v
    }

    /// Most salient episode this NPC would pass on.
    fn best_gossip(&self, now: i64, exclude: &HashSet<u64>) -> Option<&Episode> {
        self.warm
            .iter()
            .filter(|e| (e.tag.gossip_worthy() || (e.from_gossip && e.source_tag.gossip_worthy())) && !exclude.contains(&e.rumor_id))
            .filter(|e| e.credibility * GOSSIP_DECAY >= GOSSIP_MIN_CREDIBILITY)
            .max_by(|a, b| a.score(now).total_cmp(&b.score(now)))
    }
}

#[derive(Debug, Clone)]
pub struct GossipEvent {
    pub speaker: String,
    pub listener: String,
    pub about: String,
    pub source_tag: CommitmentTag,
    pub credibility: f32,
    pub text: String,
}

/// Social spots where co-located gossip happens (tavern, shop counters, queues, benches).
pub fn social_spot_at(world: &World, pos: [f64; 2]) -> Option<&str> {
    world
        .activity_spots
        .iter()
        .filter(|s| {
            // Content activity vocabulary: gossip happens where people linger together.
            matches!(s.activity_type.as_str(), "tavern" | "shop" | "social")
        })
        .filter(|s| dist2d(s.pos, pos) <= 2.4)
        .min_by(|a, b| dist2d(a.pos, pos).total_cmp(&dist2d(b.pos, pos)))
        .map(|s| s.spot_id.as_str())
}

/// One deterministic gossip pass. Each eligible co-located pair with a positive tie transfers at
/// most one salient rumor (credibility x0.7 per hop). Returns what moved so the engine can apply
/// side effects (e.g. a guard hearing a credible theft rumor). Zero LLM cost.
pub fn gossip_tick(
    agents: &mut HashMap<String, NpcAgent>,
    order: &[&str],
    world: &World,
    offline: &dyn Fn(&str) -> bool,
    now: i64,
) -> Vec<GossipEvent> {
    let mut events = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    for (i, &a) in order.iter().enumerate() {
        for &b in order.iter().skip(i + 1) {
            if used.contains(a) || used.contains(b) || offline(a) || offline(b) {
                continue;
            }
            let (Some(pa), Some(pb)) = (world.bodies.get(a), world.bodies.get(b)) else { continue };
            if !pa.active || !pb.active || dist2d(pa.pos(), pb.pos()) > GOSSIP_RANGE_M {
                continue;
            }
            let (Some(sa), Some(sb)) = (social_spot_at(world, pa.pos()), social_spot_at(world, pb.pos())) else { continue };
            if sa != sb {
                continue;
            }
            let tie_ab = agents.get(a).and_then(|x| x.relationships.get(b)).map(|r| r.trust).unwrap_or(0.0);
            let tie_ba = agents.get(b).and_then(|x| x.relationships.get(a)).map(|r| r.trust).unwrap_or(0.0);
            if tie_ab < GOSSIP_MIN_TIE_TRUST && tie_ba < GOSSIP_MIN_TIE_TRUST {
                continue;
            }
            // Speaker = the one with the juicier unknown-to-the-other episode.
            for (spk, lis) in [(a, b), (b, a)] {
                let (Some(s_ag), Some(l_ag)) = (agents.get(spk), agents.get(lis)) else { continue };
                if now - s_ag.episodic.last_gossip_tick < GOSSIP_NPC_COOLDOWN_TICKS {
                    continue;
                }
                let excl: HashSet<u64> = l_ag.episodic.known_rumors.clone();
                let Some(ep) = s_ag.episodic.best_gossip(now, &excl) else { continue };
                // Don't gossip about yourself or to the subject.
                if ep.about == lis || ep.about == spk {
                    continue;
                }
                let speaker_first = spk.rsplit('_').next().unwrap_or(spk).to_string();
                let cred = ep.credibility * GOSSIP_DECAY;
                let mut heard = ep.clone();
                heard.credibility = cred;
                heard.from_gossip = true;
                heard.tag = CommitmentTag::Rumor;
                heard.tick = now;
                heard.salience = (ep.salience * 0.85).max(0.2);
                heard.text = format!("{} says: {}", capitalize(&speaker_first), ep.text);
                let ev = GossipEvent {
                    speaker: spk.to_string(),
                    listener: lis.to_string(),
                    about: ep.about.clone(),
                    source_tag: ep.source_tag,
                    credibility: cred,
                    text: heard.text.clone(),
                };
                if let Some(l) = agents.get_mut(lis) {
                    l.episodic.push(heard);
                }
                if let Some(s) = agents.get_mut(spk) {
                    s.episodic.last_gossip_tick = now;
                }
                used.insert(spk.to_string());
                used.insert(lis.to_string());
                events.push(ev);
                break;
            }
        }
    }
    events
}

pub fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_dossier_surfaces_commitments_and_overflows_to_cold() {
        let mut m = EpisodicMemory::default();
        for i in 0..40 {
            m.record(i, CommitmentTag::Plain, "player", format!("idle chatter {i}"), 0.2);
        }
        m.record(50, CommitmentTag::Debt, "player", "Kael owes me 6 silver for rope", 0.7);
        m.record(51, CommitmentTag::Promise, "player", "Kael promised to find my brother", 0.6);
        assert!(m.cold_len() > 0, "overflow must spill to the cold archive");
        assert_eq!(m.len(), 42);
        let hot = m.hot_bullets(60);
        assert_eq!(hot.len(), HOT_DOSSIER_CAP);
        assert!(hot[0].starts_with("[debt]") || hot[0].starts_with("[promise]"));
        assert!(m.has_open(CommitmentTag::Debt, "player"));
        m.resolve(CommitmentTag::Debt, "player");
        assert!(!m.has_open(CommitmentTag::Debt, "player"));
        assert!(m.recall("idle chatter 3").iter().any(|e| e.tick == 3), "recall reaches the cold archive");
        // dedupe
        m.record(70, CommitmentTag::Promise, "player", "Kael promised to find my brother", 0.9);
        assert_eq!(m.len(), 42);
    }
}
