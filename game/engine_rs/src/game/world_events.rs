//! Zero-LLM ambient NPC-to-NPC social life: scripted pair talks (`dialogue_lines.json`
//! `pair_talks`, with optional secrecy from specific NPCs) and rotating time-of-day barks per
//! social group. Lines are overheard by nearby NPCs and feed their `L3` (never during a 1-on-1).

use crate::content::{Content, PairTalkDef};
use crate::game::combat::CombatSystem;
use crate::game::law_and_social::LawSystem;
use crate::game::living_world::{LivingWorldDirector, NpcOverride, PRIO_SOCIAL};
use crate::game::navigation::NavGrid;
use crate::rpg::clock::TimeBlock;
use crate::sim::canon::CharacterCard;
use crate::sim::types::{crc32_str, dist2d};
use crate::sim::world::World;
use std::collections::{HashMap, VecDeque};

pub fn tone_radius(tone: &str) -> f64 {
    match tone {
        "whisper" => 4.5,
        "heated" => 13.0,
        "bark" => 10.0,
        "shout" => 16.0,
        _ => 9.0,
    }
}

pub fn overhear_radius(tone: &str) -> f64 {
    match tone {
        "whisper" => 3.2,
        "heated" => 10.0,
        "bark" => 8.0,
        "shout" => 14.0,
        _ => 6.0,
    }
}

#[derive(Debug, Clone)]
pub struct AmbientLine {
    pub npc_id: String,
    pub text: String,
    pub tone: String,
    pub partner_id: Option<String>,
    pub event_id: Option<String>,
    pub loud: bool,
}

#[derive(Debug, Clone)]
struct ActiveConvo {
    pair_idx: usize,
    owner: String,
    qa: [f64; 2],
    qb: [f64; 2],
    phase: &'static str, // approach | talk | closing
    line_idx: usize,
    start_tick: i64,
    next_tick: i64,
    end_tick: i64,
}

#[derive(Debug, Clone, Default)]
pub struct NpcSocialDirector {
    /// Pair talks available in the active zone.
    pairs: Vec<PairTalkDef>,
    /// social_group -> time block -> barks.
    ambient: HashMap<String, HashMap<String, Vec<String>>>,
    convos: Vec<ActiveConvo>,
    pair_cool: HashMap<usize, i64>,
    npc_cool: HashMap<String, i64>,
    bark_cool: HashMap<String, i64>,
    bark_rot: HashMap<String, usize>,
    next_convo_tick: i64,
    next_bark_tick: i64,
    pub overheard: HashMap<String, VecDeque<(i64, String, String)>>,
    pub emitted_lines: Vec<AmbientLine>,
}

impl NpcSocialDirector {
    /// Load the pair talks whose speakers live in `cast` plus the bark pools.
    pub fn for_zone(content: &Content, cast: &[String], t: i64) -> Self {
        let pairs = content.lines.pair_talks.iter().filter(|p| cast.contains(&p.a) && cast.contains(&p.b)).cloned().collect();
        let mut s = Self { pairs, ambient: content.lines.ambient.clone(), ..Default::default() };
        s.reset(t);
        s
    }

    pub fn reset(&mut self, t: i64) {
        self.convos.clear();
        self.pair_cool.clear();
        self.npc_cool.clear();
        self.bark_cool.clear();
        self.bark_rot.clear();
        self.next_convo_tick = t + 75;
        self.next_bark_tick = t + 120;
        self.overheard.clear();
        self.emitted_lines.clear();
    }

    pub fn in_convo(&self, nid: &str) -> bool {
        self.convos.iter().any(|c| {
            let p = &self.pairs[c.pair_idx];
            p.a == nid || p.b == nid
        })
    }

    pub fn on_player_engaged(&mut self, nid: &str, living: &mut LivingWorldDirector) {
        let mut to_clear = Vec::new();
        let pairs = &self.pairs;
        self.convos.retain(|c| {
            let p = &pairs[c.pair_idx];
            if p.a == nid || p.b == nid {
                to_clear.push((p.a.clone(), p.b.clone(), c.owner.clone()));
                false
            } else {
                true
            }
        });
        for (a, b, ow) in to_clear {
            living.clear_override(&a, &ow);
            living.clear_override(&b, &ow);
        }
    }

    fn spotted_by_outsider(&self, pair: &PairTalkDef, world: &World, combat: &CombatSystem, pa: [f64; 2], pb: [f64; 2]) -> bool {
        pair.secret_from.iter().any(|obs| {
            !combat.is_npc_down(obs) && world.bodies.get(obs).is_some_and(|ob| ob.active && (dist2d(ob.pos(), pa) <= 5.5 || dist2d(ob.pos(), pb) <= 5.5))
        })
    }

    fn end_convo(&mut self, i: usize, living: &mut LivingWorldDirector, t: i64, pair_cool: i64, npc_cool: bool) {
        let c = self.convos.remove(i);
        let (a, b) = (self.pairs[c.pair_idx].a.clone(), self.pairs[c.pair_idx].b.clone());
        living.clear_override(&a, &c.owner);
        living.clear_override(&b, &c.owner);
        if npc_cool {
            self.npc_cool.insert(a, t + 660);
            self.npc_cool.insert(b, t + 660);
        }
        self.pair_cool.insert(c.pair_idx, t + pair_cool);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, world: &World, nav: &NavGrid, cast: &[String], cards: &HashMap<String, CharacterCard>, combat: &CombatSystem, law: &LawSystem, living: &mut LivingWorldDirector, minutes: f64) {
        let t = world.tick;
        let Some(p_pos) = world.bodies.get("player").map(|b| b.pos()) else { return };
        let body = |id: &str| world.bodies.get(id).filter(|b| b.active).map(|b| b.pos());

        let mut i = 0;
        while i < self.convos.len() {
            let pair = self.pairs[self.convos[i].pair_idx].clone();
            let (Some(pa), Some(pb)) = (body(&pair.a), body(&pair.b)) else {
                self.end_convo(i, living, t, 1125, false);
                continue;
            };
            let owner = self.convos[i].owner.clone();
            let lost = |n: &str, living: &mut LivingWorldDirector| !living.available(n, t, combat, law) && living.active_override(n, t).is_none_or(|o| o.owner != owner);
            if lost(&pair.a, living) || lost(&pair.b, living) || dist2d(pa, p_pos).min(dist2d(pb, p_pos)) < 1.4 {
                self.end_convo(i, living, t, 1125, true);
                continue;
            }
            if !pair.secret_from.is_empty() && t % 6 == 0 && self.spotted_by_outsider(&pair, world, combat, pa, pb) {
                if self.convos[i].phase == "talk" && !pair.cover.is_empty() {
                    self.push_line(&pair.a, pair.cover.clone(), "bark", None, None, false, world, cast, combat);
                }
                self.end_convo(i, living, t, 1125, false);
                continue;
            }
            match self.convos[i].phase {
                "approach" => {
                    let arrived = dist2d(pa, pb) <= 1.9 || (dist2d(pa, self.convos[i].qa) <= 0.55 && dist2d(pb, self.convos[i].qb) <= 0.55);
                    if arrived {
                        self.convos[i].phase = "talk";
                        self.convos[i].next_tick = t + 10;
                    } else if t - self.convos[i].start_tick > 270 {
                        if dist2d(pa, pb) <= 3.0 {
                            self.convos[i].phase = "talk";
                            self.convos[i].next_tick = t;
                        } else {
                            self.end_convo(i, living, t, 1125, false);
                            continue;
                        }
                    }
                }
                "talk" => {
                    if t >= self.convos[i].next_tick {
                        let idx = self.convos[i].line_idx;
                        if let Some([who, text]) = pair.lines.get(idx).cloned() {
                            let (spk, lst) = if who == "a" { (&pair.a, &pair.b) } else { (&pair.b, &pair.a) };
                            self.push_line(spk, text, &pair.tone, Some(lst.clone()), None, pair.tone == "heated", world, cast, combat);
                            self.convos[i].line_idx += 1;
                            self.convos[i].next_tick = t + 96;
                        }
                        if self.convos[i].line_idx >= pair.lines.len() {
                            self.convos[i].phase = "closing";
                            self.convos[i].end_tick = t + 70;
                        }
                    }
                }
                _ => {
                    if t >= self.convos[i].end_tick {
                        self.end_convo(i, living, t, 2250, true);
                        continue;
                    }
                }
            }
            i += 1;
        }

        if t >= self.next_convo_tick && self.convos.len() < 2 && t % 15 == 0 && !self.pairs.is_empty() {
            let n = self.pairs.len();
            let off = ((t / 15) as usize) % n;
            let mut started = false;
            for k in 0..n {
                let idx = (off + k) % n;
                let pair = self.pairs[idx].clone();
                if self.pair_cool.get(&idx).is_some_and(|&c| t < c)
                    || self.npc_cool.get(&pair.a).is_some_and(|&c| t < c)
                    || self.npc_cool.get(&pair.b).is_some_and(|&c| t < c)
                    || self.in_convo(&pair.a)
                    || self.in_convo(&pair.b)
                    || !living.available(&pair.a, t, combat, law)
                    || !living.available(&pair.b, t, combat, law)
                {
                    continue;
                }
                let (Some(pa), Some(pb)) = (body(&pair.a), body(&pair.b)) else { continue };
                if dist2d(pa, pb) > 7.0 || dist2d(pa, p_pos) < 2.4 || dist2d(pb, p_pos) < 2.4 || self.spotted_by_outsider(&pair, world, combat, pa, pb) {
                    continue;
                }
                let (qa, qb) = if dist2d(pa, pb) <= 1.9 {
                    (pa, pb)
                } else {
                    let mid = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
                    let d = dist2d(pa, pb).max(1e-4);
                    let (ux, uy) = ((pa[0] - pb[0]) / d, (pa[1] - pb[1]) / d);
                    (nav.nearest_walkable([mid[0] + 0.7 * ux, mid[1] + 0.7 * uy]), nav.nearest_walkable([mid[0] - 0.7 * ux, mid[1] - 0.7 * uy]))
                };
                let (st, md, verb) = match pair.tone.as_str() {
                    "whisper" => ("whispering", "scheming", "Whispering with"),
                    "heated" => ("arguing", "angry", "Arguing with"),
                    _ => ("chatting", "warm", "Chatting with"),
                };
                let owner = format!("social:{}+{}", pair.a, pair.b);
                let na = cards.get(&pair.a).map(|c| c.first_name().to_string()).unwrap_or_else(|| pair.a.clone());
                let nb = cards.get(&pair.b).map(|c| c.first_name().to_string()).unwrap_or_else(|| pair.b.clone());
                for (me, pos, other_name, other_id) in [(&pair.a, qa, &nb, &pair.b), (&pair.b, qb, &na, &pair.a)] {
                    living.set_override(
                        me,
                        NpcOverride { owner: owner.clone(), prio: PRIO_SOCIAL, pos, label: format!("{verb} {other_name}"), state: st.into(), mood: md.into(), partner_id: Some(other_id.clone()), until_tick: t + 900 },
                    );
                }
                self.convos.push(ActiveConvo { pair_idx: idx, owner, qa, qb, phase: "approach", line_idx: 0, start_tick: t, next_tick: t + 10, end_tick: t + 600 });
                started = true;
                break;
            }
            self.next_convo_tick = t + if started { 300 } else { 45 };
        }

        if t >= self.next_bark_tick {
            let block = TimeBlock::from_minutes(minutes).as_str();
            let mut cands: Vec<(u32, String)> = Vec::new();
            for nid in cast {
                if self.bark_cool.get(nid).is_some_and(|&c| t < c) || self.in_convo(nid) || !living.available(nid, t, combat, law) {
                    continue;
                }
                let Some(p) = body(nid) else { continue };
                let d = dist2d(p, p_pos);
                if (2.4..=11.0).contains(&d) {
                    cands.push((crc32_str(&format!("{nid}|{}", t / 30)) % 1000, nid.clone()));
                }
            }
            cands.sort();
            let pick = cands.into_iter().find_map(|(_, nid)| {
                let group = cards.get(&nid).map(|c| c.social_group.clone()).unwrap_or_default();
                let pool = self.ambient.get(&group).and_then(|m| m.get(block)).filter(|v| !v.is_empty())?.clone();
                Some((nid, pool))
            });
            if let Some((nid, pool)) = pick {
                let k = *self.bark_rot.entry(nid.clone()).or_insert(0);
                self.bark_rot.insert(nid.clone(), k + 1);
                let line = pool[(k + crc32_str(&nid) as usize) % pool.len()].clone();
                self.bark_cool.insert(nid.clone(), t + 840);
                self.push_line(&nid, line, "bark", None, None, false, world, cast, combat);
                self.next_bark_tick = t + 210 + (crc32_str(&format!("bark|{t}")) % 90) as i64;
            } else {
                self.next_bark_tick = t + 60;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_line(&mut self, nid: &str, text: String, tone: &str, partner_id: Option<String>, event_id: Option<String>, loud: bool, world: &World, cast: &[String], combat: &CombatSystem) {
        let r = overhear_radius(tone);
        if let Some(sb) = world.bodies.get(nid) {
            for other in cast {
                if other == nid || partner_id.as_deref() == Some(other.as_str()) || combat.is_npc_down(other) {
                    continue;
                }
                if let Some(ob) = world.bodies.get(other)
                    && ob.active && dist2d(ob.pos(), sb.pos()) <= r {
                        let q = self.overheard.entry(other.clone()).or_default();
                        q.push_back((world.tick, nid.to_string(), text.clone()));
                        while q.len() > 3 {
                            q.pop_front();
                        }
                    }
            }
        }
        self.emitted_lines.push(AmbientLine { npc_id: nid.to_string(), text, tone: tone.to_string(), partner_id, event_id, loud });
    }

    pub fn l3_lines(&self, nid: &str, t: i64, cards: &HashMap<String, CharacterCard>) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(q) = self.overheard.get(nid)
            && let Some((tk, sp, txt)) = q.back()
            && t - *tk <= 1350 {
                let name = cards.get(sp).map(|c| c.first_name()).unwrap_or(sp.as_str());
                let clipped: String = txt.chars().take(70).collect();
                out.push(format!("You overheard {name}: \"{clipped}\""));
            }
        out
    }
}
