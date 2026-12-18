//! Town law & ambient social friction: witness -> heat -> search, armed standoffs, bumps,
//! loitering, and the social verbs (greet / antagonize / defuse / inquire / pay). Who is a guard,
//! who never reports, and every spoken line come from content via [`LawRoster`].

use crate::game::combat::CombatSystem;
use crate::sim::canon::CharacterCard;
use crate::sim::mind::NpcAgent;
use crate::sim::types::{Archetype, crc32_str, dist2d};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const BUMP_DIST_M: f64 = 0.68;
pub const BUMP_SPEED: f64 = 3.25;
pub const BUMP_COOLDOWN_TICKS: i64 = 105;
pub const LOITER_DIST_M: f64 = 1.42;
pub const LOITER_RESET_M: f64 = 2.0;
pub const LOITER_TICKS: i64 = 156;
pub const STANDOFF_STAGE2_TICKS: i64 = 105;
pub const STANDOFF_STAGE3_TICKS: i64 = 210;
pub const STANDOFF_SIGHT_M: f64 = 10.0;
pub const SEARCH_TICKS: i64 = 540;
pub const LOST_SIGHT_TICKS: i64 = 60;
pub const WITNESS_TIMEOUT_TICKS: i64 = 900;
pub const SURRENDER_RADIUS_M: f64 = 3.5;
pub const SOCIAL_RANGE_M: f64 = 4.5;
pub const MIN_SURRENDER_FINE: i64 = 4;
/// Radius within which a raised alarm (shouts, whistles) is heard by off-duty guards.
pub const ALARM_HEAR_M: f64 = 12.0;

pub fn crime_level(kind: &str) -> i32 {
    match kind {
        "theft" | "petty_theft" | "shove" | "threats" | "pickpocket" => 1,
        "assault" | "brawl" | "standoff" | "trespass" => 2,
        "knockout" | "guard_assault" | "murder" => 3,
        _ => 1,
    }
}

pub fn crime_label(kind: &str) -> &'static str {
    match kind {
        "theft" | "petty_theft" => "Theft",
        "pickpocket" => "Pickpocketing",
        "shove" => "Shoving",
        "threats" => "Threatening the watch",
        "assault" => "Assault",
        "brawl" => "Brawling",
        "standoff" => "Drawn steel",
        "trespass" => "Trespass",
        "knockout" => "Grievous assault",
        "guard_assault" => "Assaulting the watch",
        "murder" => "Murder",
        "" => "",
        _ => "Disturbance",
    }
}

pub fn bounty_for_level(level: i32) -> i64 {
    match level {
        0 => 0,
        1 => 5,
        2 => 12,
        _ => 25,
    }
}

/// Who enforces the law in the active zone and what everyone says (all from content).
#[derive(Debug, Clone, Default)]
pub struct LawRoster {
    pub guards: Vec<String>,
    pub non_reporters: HashSet<String>,
    /// Civilians who turn on a persistent antagonizer instead of fetching the watch.
    pub hotheads: HashSet<String>,
    /// Where witnesses run when no guard is nearer (first guard post, else zone spawn).
    pub alarm_pos: [f64; 2],
    pub lines: HashMap<String, HashMap<String, Vec<String>>>,
    pub witness_shouts: HashMap<String, String>,
    pub player_social: HashMap<String, String>,
    pub player_name: String,
    pub watch_name: String,
}

impl LawRoster {
    pub fn from_cards<'a>(cards: impl Iterator<Item = &'a CharacterCard>, alarm_pos: [f64; 2], witness_shouts: HashMap<String, String>, player_social: HashMap<String, String>, player_name: &str, watch_name: &str) -> Self {
        let mut r = LawRoster { alarm_pos, witness_shouts, player_social, player_name: player_name.into(), watch_name: watch_name.into(), ..Default::default() };
        let mut cards: Vec<&CharacterCard> = cards.collect();
        cards.sort_by(|a, b| a.card_id.cmp(&b.card_id));
        for c in cards {
            if c.arch() == Archetype::Guard {
                r.guards.push(c.card_id.clone());
            }
            if c.has_trait("non_reporter") {
                r.non_reporters.insert(c.card_id.clone());
            }
            if c.has_trait("hothead") {
                r.hotheads.insert(c.card_id.clone());
            }
            r.lines.insert(c.card_id.clone(), c.lines.clone());
        }
        r
    }

    /// Rotating line `k` for `key` in this NPC's bank (generic fallback when absent).
    pub fn line(&self, nid: &str, key: &str, k: usize) -> String {
        let pick = |key: &str| self.lines.get(nid).and_then(|m| m.get(key)).filter(|v| !v.is_empty()).map(|v| v[k % v.len()].clone());
        pick(key).or_else(|| pick("greet")).unwrap_or_else(|| "...".into())
    }

    pub fn witness_shout(&self, kind: &str) -> String {
        self.witness_shouts
            .get(kind)
            .or_else(|| self.witness_shouts.get("default"))
            .cloned()
            .unwrap_or_else(|| "Guards!".into())
    }

    pub fn player_line(&self, verb: &str) -> String {
        self.player_social.get(verb).or_else(|| self.player_social.get("greet")).cloned().unwrap_or_else(|| "Hello.".into())
    }
}

#[derive(Debug, Clone)]
pub struct Witness {
    pub npc_id: String,
    pub crime: String,
    pub level: i32,
    pub lkp: [f64; 2],
    pub start_tick: i64,
    pub target_guard: Option<String>,
    pub target_pos: [f64; 2],
    pub intimidated: bool,
}

#[derive(Debug, Clone)]
pub struct Standoff {
    pub guard_id: String,
    pub start_tick: i64,
    pub stage: i32, // 1 | 2 | 3
}

#[derive(Debug, Clone)]
pub struct LawBark {
    pub npc_id: String,
    pub text: String,
    pub tone: String,
    pub loud: bool,
}

#[derive(Debug, Clone)]
pub struct LawSystem {
    pub roster: LawRoster,
    pub level: i32,    // 0..3
    pub state: String, // clear | witness | wanted | searching
    pub bounty: i64,
    pub crime: String,
    pub lkp: Option<[f64; 2]>,
    pub search_start_tick: i64,
    pub last_seen_tick: i64,
    pub guards_know: HashSet<String>,
    pub witnesses: HashMap<String, Witness>,
    pub standoffs: HashMap<String, Standoff>,
    pub antag_rung: HashMap<String, (i32, i64)>,
    pub bump_cool: HashMap<String, i64>,
    pub bump_count: HashMap<String, i32>,
    pub loiter_ticks: HashMap<String, i64>,
    pub loiter_cool: HashMap<String, i64>,
    pub events: Vec<Value>,
    pub barks: Vec<LawBark>,
    pub pending_hostiles: Vec<(String, String)>,
    /// Acoustic alarm origins awaiting propagation (guards learn only by hearing / seeing).
    pub pending_alarms: Vec<([f64; 2], String)>,
}

impl Default for LawSystem {
    fn default() -> Self {
        Self {
            roster: LawRoster::default(),
            level: 0,
            state: "clear".into(),
            bounty: 0,
            crime: String::new(),
            lkp: None,
            search_start_tick: -1,
            last_seen_tick: -1,
            guards_know: HashSet::new(),
            witnesses: HashMap::new(),
            standoffs: HashMap::new(),
            antag_rung: HashMap::new(),
            bump_cool: HashMap::new(),
            bump_count: HashMap::new(),
            loiter_ticks: HashMap::new(),
            loiter_cool: HashMap::new(),
            events: Vec::new(),
            barks: Vec::new(),
            pending_hostiles: Vec::new(),
            pending_alarms: Vec::new(),
        }
    }
}

impl LawSystem {
    pub fn reset(&mut self) {
        let roster = std::mem::take(&mut self.roster);
        *self = Self { roster, ..Default::default() };
    }

    /// New zone: new guards and bystanders. Regional heat/bounty persists; local knowledge does not.
    pub fn enter_zone(&mut self, roster: LawRoster) {
        self.roster = roster;
        self.guards_know.clear();
        self.witnesses.clear();
        self.standoffs.clear();
        self.antag_rung.clear();
        self.bump_cool.clear();
        self.bump_count.clear();
        self.loiter_ticks.clear();
        self.loiter_cool.clear();
        self.pending_hostiles.clear();
        self.pending_alarms.clear();
        if self.level > 0 {
            self.state = "searching".into();
            self.search_start_tick = -1;
        }
    }

    pub fn is_guard(&self, nid: &str) -> bool {
        self.roster.guards.iter().any(|g| g == nid)
    }

    fn guards(&self) -> Vec<String> {
        self.roster.guards.clone()
    }

    pub fn npc_busy(&self, nid: &str) -> bool {
        self.witnesses.contains_key(nid) || self.standoffs.contains_key(nid) || (self.guards_know.contains(nid) && matches!(self.state.as_str(), "wanted" | "searching"))
    }

    pub fn npc_knows_wanted(&self, nid: &str) -> bool {
        self.guards_know.contains(nid) && self.level > 0
    }

    pub fn npc_meta_override(&self, nid: &str) -> Option<(String, &'static str, &'static str)> {
        let who = &self.roster.player_name;
        if let Some(wt) = self.witnesses.get(nid)
            && !wt.intimidated {
                return Some(("Running for the watch".into(), "witness_running", "fearful"));
            }
        if self.standoffs.contains_key(nid) {
            return Some((format!("Warning {who} off"), "confronting", "angry"));
        }
        if self.guards_know.contains(nid) {
            if self.state == "wanted" {
                return Some((format!("Pursuing {who}"), "confronting", "angry"));
            }
            if self.state == "searching" {
                return Some((format!("Searching for {who}"), "searching", "tense"));
            }
        }
        None
    }

    pub fn witness_state_for(&self, nid: &str) -> &'static str {
        match self.witnesses.get(nid) {
            Some(wt) if wt.intimidated => "intimidated",
            Some(_) => "reporting",
            None => "",
        }
    }

    pub fn alert_level(&self, nid: &str, agent: &NpcAgent, combat: &CombatSystem) -> f32 {
        if combat.is_npc_down(nid) {
            return 0.0;
        }
        if combat.hostile_npcs.contains(nid) || self.standoffs.contains_key(nid) {
            return 1.0;
        }
        if self.guards_know.contains(nid) {
            if self.state == "wanted" {
                return 0.95;
            }
            if self.state == "searching" {
                return 0.6;
            }
        }
        if self.witnesses.get(nid).is_some_and(|w| !w.intimidated) {
            return 0.85;
        }
        agent.beliefs.suspicion.get("player").copied().unwrap_or(0.0).clamp(0.0, 0.7)
    }

    pub fn search_progress(&self, t: i64) -> f32 {
        if self.state != "searching" || self.search_start_tick < 0 {
            return 0.0;
        }
        (((t - self.search_start_tick) as f32) / (SEARCH_TICKS as f32)).clamp(0.0, 1.0)
    }

    pub fn wire(&self, t: i64) -> Value {
        let wcnt = self.witnesses.values().filter(|w| !w.intimidated).count();
        json!({
            "level": self.level,
            "state": self.state,
            "bounty": self.bounty,
            "crime": crime_label(&self.crime),
            "search_progress": (self.search_progress(t) * 1000.0).round() / 1000.0,
            "witness_count": wcnt,
            "lkp": self.lkp.map(|p| [(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0]),
        })
    }

    fn emit_heat(&mut self, kind: &str, t: i64, extra: Value) {
        let mut obj = self.wire(t);
        let m = obj.as_object_mut().expect("object");
        m.insert("type".into(), json!("heat_event"));
        m.insert("kind".into(), json!(kind));
        m.insert("tick".into(), json!(t));
        if let Some(em) = extra.as_object() {
            for (k, v) in em {
                m.insert(k.clone(), v.clone());
            }
        }
        self.events.push(obj);
    }

    fn start_witness(&mut self, wid: &str, kind: &str, lvl: i32, origin: [f64; 2], world: &World, combat: &CombatSystem) {
        let Some(wb) = world.bodies.get(wid) else { return };
        let (tg, tp) = self.nearest_guard_or_post(world, combat, wb.pos());
        let t = world.tick;
        self.witnesses.insert(
            wid.to_string(),
            Witness { npc_id: wid.to_string(), crime: kind.to_string(), level: lvl, lkp: origin, start_tick: t, target_guard: tg, target_pos: tp, intimidated: false },
        );
        let text = self.roster.witness_shout(kind);
        self.barks.push(LawBark { npc_id: wid.to_string(), text, tone: "shout".into(), loud: true });
        if self.state == "clear" {
            self.state = "witness".into();
            self.crime = kind.to_string();
            self.lkp = Some(origin);
            self.emit_heat("crime", t, json!({"witness": wid}));
        }
    }

    pub fn report_crime(&mut self, kind: &str, victim: Option<&str>, origin: [f64; 2], world: &World, agents: &mut HashMap<String, NpcAgent>, combat: &CombatSystem) {
        let t = world.tick;
        let lvl = crime_level(kind);
        let mut direct_guards = Vec::new();
        let mut new_witnesses = Vec::new();
        let mut ids: Vec<&String> = agents.keys().collect();
        ids.sort();
        let ids: Vec<String> = ids.into_iter().cloned().collect();
        for nid in ids {
            if combat.is_npc_down(&nid) {
                continue;
            }
            let Some(b) = world.bodies.get(&nid) else { continue };
            if !b.active {
                continue;
            }
            let ag = agents.get_mut(&nid).expect("agent");
            let d = dist2d(b.pos(), origin);
            let saw = victim == Some(nid.as_str()) || world.can_see(&nid, "player", ag.fov_deg, ag.view_dist) || d <= 4.5;
            if !saw {
                continue;
            }
            ag.record_crime("player", kind, t, origin);
            if self.is_guard(&nid) {
                direct_guards.push(nid.clone());
            } else if !self.roster.non_reporters.contains(&nid) {
                new_witnesses.push(nid.clone());
            }
        }
        if !direct_guards.is_empty() {
            self.raise_heat(lvl, kind, origin, &direct_guards, t, "watch");
            return;
        }
        for wid in new_witnesses {
            self.start_witness(&wid, kind, lvl, origin, world, combat);
        }
    }

    pub fn raise_heat(&mut self, level: i32, kind: &str, lkp: [f64; 2], guards: &[String], t: i64, source: &str) {
        let prev_level = self.level;
        self.level = self.level.max(level).clamp(1, 3);
        self.state = "wanted".into();
        self.crime = kind.to_string();
        self.bounty = self.bounty.max(bounty_for_level(self.level));
        self.lkp = Some(lkp);
        self.last_seen_tick = t;
        for g in guards {
            self.guards_know.insert(g.clone());
        }
        if self.level >= 2 {
            // Epistemic isolation: informed guards turn hostile now; the rest learn only if they
            // hear the alarm (radius) or see the player (see `propagate_alarms`).
            for g in guards {
                self.pending_hostiles.push((g.clone(), kind.to_string()));
            }
            self.pending_alarms.push((lkp, kind.to_string()));
        }
        if self.level > prev_level {
            self.emit_heat("heat_up", t, json!({"how": source}));
            let watch = self.roster.watch_name.clone();
            self.events.push(json!({
                "type": "toast",
                "kind": "warn",
                "text": format!("{watch} alert (heat {}): {} - {}s bounty", self.level, crime_label(kind), self.bounty),
            }));
        }
    }

    fn calm_all_guards(&self, combat: &mut CombatSystem) {
        for g in self.guards() {
            combat.calm(&g);
        }
    }

    fn clear_heat(&mut self) {
        self.level = 0;
        self.state = "clear".into();
        self.bounty = 0;
        self.crime.clear();
        self.lkp = None;
        self.guards_know.clear();
        self.witnesses.clear();
        self.standoffs.clear();
    }

    pub fn surrender(&mut self, player_silver: &mut i64, world: &World, combat: &mut CombatSystem) -> bool {
        if self.level <= 0 && self.bounty <= 0 {
            return false;
        }
        let pb = world.bodies["player"].pos();
        let near_guard = self.guards().iter().any(|g| !combat.is_npc_down(g) && world.bodies.get(g).is_some_and(|b| dist2d(b.pos(), pb) <= SURRENDER_RADIUS_M));
        if !near_guard && self.level < 2 {
            return false;
        }
        let fine = self.bounty.max(MIN_SURRENDER_FINE);
        let paid = (*player_silver).min(fine);
        *player_silver -= paid;
        self.calm_all_guards(combat);
        self.clear_heat();
        self.emit_heat("surrender", world.tick, json!({"paid": paid}));
        let watch = self.roster.watch_name.clone();
        self.events.push(json!({"type": "toast", "kind": "coin", "text": format!("Surrendered to the {watch}. Paid a {paid} silver fine.")}));
        true
    }

    pub fn update(&mut self, world: &World, agents: &mut HashMap<String, NpcAgent>, combat: &CombatSystem) {
        let t = world.tick;
        let Some(pb) = world.bodies.get("player") else { return };
        let p_pos = pb.pos();
        let p_spd = pb.vx.hypot(pb.vy);
        let alarm_pos = self.roster.alarm_pos;

        let wids: Vec<String> = self.witnesses.keys().cloned().collect();
        for wid in wids {
            if combat.is_npc_down(&wid) {
                self.witnesses.remove(&wid);
                continue;
            }
            let Some(wt) = self.witnesses.get(&wid).cloned() else { continue };
            if wt.intimidated || t - wt.start_tick > WITNESS_TIMEOUT_TICKS {
                self.witnesses.remove(&wid);
                continue;
            }
            let Some(wpos) = world.bodies.get(&wid).map(|b| b.pos()) else { continue };
            let reached_post = dist2d(wpos, alarm_pos) <= 1.8;
            let reached_guard = wt.target_guard.as_deref().and_then(|g| world.bodies.get(g)).is_some_and(|gb| dist2d(wpos, gb.pos()) <= 2.2);
            if reached_post || reached_guard {
                self.witnesses.remove(&wid);
                let guards: Vec<String> = match (reached_guard, wt.target_guard.clone()) {
                    (true, Some(g)) => vec![g],
                    _ => self.guards().into_iter().filter(|g| !combat.is_npc_down(g) && world.bodies.get(g).is_some_and(|b| b.active)).collect(),
                };
                if !guards.is_empty() {
                    self.raise_heat(wt.level, &wt.crime, wt.lkp, &guards, t, "witness");
                    self.emit_heat("reported", t, json!({"witness": wid}));
                }
            }
        }
        if self.state == "witness" && self.witnesses.values().all(|w| w.intimidated) {
            self.state = "clear".into();
            self.emit_heat("witnesses_gone", t, json!({}));
        }

        self.propagate_alarms(world, agents, combat);

        if self.level > 0 {
            let mut spotted = false;
            let mut knowers: Vec<String> = self.guards_know.iter().cloned().collect();
            knowers.sort();
            for g in knowers {
                if !combat.is_npc_down(&g) && world.bodies.contains_key(&g) && world.can_see(&g, "player", 125.0, 11.5) {
                    spotted = true;
                    self.lkp = Some(p_pos);
                    self.last_seen_tick = t;
                }
            }
            if spotted {
                if self.state == "searching" {
                    self.state = "wanted".into();
                    self.emit_heat("spotted", t, json!({}));
                }
            } else if self.state == "wanted" && t - self.last_seen_tick >= LOST_SIGHT_TICKS {
                self.state = "searching".into();
                self.search_start_tick = t;
                self.emit_heat("searching", t, json!({}));
            } else if self.state == "searching" {
                if self.search_start_tick < 0 {
                    self.search_start_tick = t;
                }
                if t - self.search_start_tick >= SEARCH_TICKS {
                    self.level = 0;
                    self.state = "clear".into();
                    self.lkp = None;
                    self.guards_know.clear();
                    self.emit_heat("stand_down", t, json!({}));
                    let watch = self.roster.watch_name.clone();
                    self.events.push(json!({"type": "toast", "kind": "info", "text": format!("The {watch} called off the search.")}));
                }
            }
        }

        if pb.armed && !combat.downed && self.level == 0 {
            for g in self.guards() {
                if combat.is_npc_down(&g) || combat.hostile_npcs.contains(&g) {
                    continue;
                }
                let Some(gb) = world.bodies.get(&g) else { continue };
                let d = dist2d(gb.pos(), p_pos);
                if d <= STANDOFF_SIGHT_M && world.can_see(&g, "player", 125.0, STANDOFF_SIGHT_M) {
                    if let Some(st) = self.standoffs.get_mut(&g) {
                        let age = t - st.start_tick;
                        if st.stage == 1 && age >= STANDOFF_STAGE2_TICKS {
                            st.stage = 2;
                            let text = self.roster.line(&g, "standoff2", 0);
                            self.barks.push(LawBark { npc_id: g.clone(), text, tone: "shout".into(), loud: true });
                            self.emit_heat("standoff", t, json!({"guard": g, "stage": 2}));
                        } else if st.stage == 2 && age >= STANDOFF_STAGE3_TICKS {
                            self.standoffs.remove(&g);
                            self.raise_heat(2, "standoff", p_pos, std::slice::from_ref(&g), t, "standoff");
                        }
                    } else {
                        self.standoffs.insert(g.clone(), Standoff { guard_id: g.clone(), start_tick: t, stage: 1 });
                        let text = self.roster.line(&g, "standoff1", 0);
                        self.barks.push(LawBark { npc_id: g.clone(), text, tone: "heated".into(), loud: true });
                        self.emit_heat("standoff", t, json!({"guard": g, "stage": 1}));
                    }
                    break;
                }
            }
        } else if !pb.armed && !self.standoffs.is_empty() {
            let mut gs: Vec<String> = self.standoffs.keys().cloned().collect();
            gs.sort();
            for g in gs {
                self.standoffs.remove(&g);
                let text = self.roster.line(&g, "standoff3", 0);
                self.barks.push(LawBark { npc_id: g, text, tone: "casual".into(), loud: false });
            }
        }

        if t % 6 == 0 && !combat.downed {
            let mut ids: Vec<String> = agents.keys().cloned().collect();
            ids.sort();
            for nid in ids {
                if combat.is_npc_down(&nid) || combat.hostile_npcs.contains(&nid) {
                    continue;
                }
                let Some(nb) = world.bodies.get(&nid) else { continue };
                if !nb.active {
                    continue;
                }
                let d = dist2d(nb.pos(), p_pos);
                if d <= BUMP_DIST_M && p_spd >= BUMP_SPEED {
                    let cool = self.bump_cool.get(&nid).copied().unwrap_or(-1000);
                    if t - cool >= BUMP_COOLDOWN_TICKS {
                        self.bump_cool.insert(nid.clone(), t);
                        let cnt = self.bump_count.entry(nid.clone()).or_insert(0);
                        *cnt += 1;
                        let cval = *cnt;
                        if let Some(ag) = agents.get_mut(&nid) {
                            ag.adjust_rel("player", -0.05, 0.04, 0.08);
                        }
                        let text = self.roster.line(&nid, "bump", cval as usize);
                        self.barks.push(LawBark { npc_id: nid.clone(), text, tone: "bark".into(), loud: false });
                        self.events.push(json!({
                            "type": "npc_reaction", "kind": "bump", "npc_id": nid, "count": cval,
                            "pos": [(nb.x * 100.0).round() / 100.0, (nb.y * 100.0).round() / 100.0], "tick": t,
                        }));
                    }
                }
                if d <= LOITER_DIST_M && p_spd < 0.35 {
                    let lt = self.loiter_ticks.entry(nid.clone()).or_insert(0);
                    *lt += 6;
                    let cool = self.loiter_cool.get(&nid).copied().unwrap_or(-1000);
                    if *lt >= LOITER_TICKS && t - cool >= 300 {
                        *lt = 0;
                        self.loiter_cool.insert(nid.clone(), t);
                        let text = self.roster.line(&nid, "loiter", (t / 60) as usize);
                        self.barks.push(LawBark { npc_id: nid.clone(), text, tone: "bark".into(), loud: false });
                    }
                } else if d > LOITER_RESET_M {
                    self.loiter_ticks.insert(nid.clone(), 0);
                }
            }
        }
    }

    /// Social verb from the player. Returns `(rung, npc_reply)`.
    pub fn handle_social(&mut self, verb: &str, target: &str, world: &World, agents: &mut HashMap<String, NpcAgent>, combat: &mut CombatSystem, player_silver: &mut i64) -> (i32, String) {
        let t = world.tick;
        let k = (crc32_str(target) as usize + (t / 30) as usize) % 10;
        let mut rung = 1;
        if verb == "antagonize" {
            let (prev_r, prev_t) = self.antag_rung.get(target).copied().unwrap_or((0, -10000));
            rung = if t - prev_t <= 900 { (prev_r + 1).min(3) } else { 1 };
            self.antag_rung.insert(target.to_string(), (rung, t));
            if let Some(ag) = agents.get_mut(target) {
                ag.adjust_rel("player", -0.10 * rung as f32, 0.08 * rung as f32, 0.16 * rung as f32);
                ag.internal.stress = (ag.internal.stress + 0.14).min(1.0);
                ag.internal.patience = (ag.internal.patience - 0.18).max(0.0);
            }
            if let Some(wt) = self.witnesses.get_mut(target) {
                wt.intimidated = true;
                self.emit_heat("witness_intimidated", t, json!({"witness": target}));
                return (rung, "All right! I saw nothing! Don't touch me!".into());
            }
            if rung >= 3 {
                if self.is_guard(target) {
                    let ppos = world.bodies["player"].pos();
                    self.raise_heat(1, "threats", ppos, &[target.to_string()], t, "antagonize");
                } else if self.roster.hotheads.contains(target) {
                    self.pending_hostiles.push((target.to_string(), "antagonize".into()));
                }
            }
        } else if verb == "greet" {
            if let Some(ag) = agents.get_mut(target) {
                ag.adjust_rel("player", 0.06, -0.04, -0.04);
                ag.internal.patience = (ag.internal.patience + 0.05).min(1.0);
            }
        } else if verb == "defuse" {
            self.antag_rung.remove(target);
            if let Some(ag) = agents.get_mut(target) {
                ag.adjust_rel("player", 0.08, -0.10, -0.14);
                ag.internal.stress = (ag.internal.stress - 0.15).max(0.0);
            }
            if let Some(wt) = self.witnesses.get_mut(target) {
                wt.intimidated = true;
                self.emit_heat("witness_defused", t, json!({"witness": target}));
                return (1, "Fine... maybe I misread it. Just walk on.".into());
            }
            if self.standoffs.remove(target).is_some() {
                return (1, self.roster.line(target, "standoff3", 0));
            }
            if self.level == 1 && self.is_guard(target) {
                self.level = 0;
                self.state = "clear".into();
                self.guards_know.clear();
                combat.calm(target);
                self.emit_heat("stand_down", t, json!({"guard": target, "how": "defuse"}));
            }
        } else if verb == "pay" && *player_silver >= 3 {
            if let Some(wt) = self.witnesses.get_mut(target) {
                *player_silver -= 3;
                wt.intimidated = true;
                self.emit_heat("witness_bribed", t, json!({"witness": target, "paid": 3}));
                return (1, "Three silver buys a short memory. Keep walking.".into());
            }
            *player_silver -= 3;
            if let Some(ag) = agents.get_mut(target) {
                ag.adjust_rel("player", 0.12, -0.05, -0.10);
            }
        }
        let (trust, grudge) = agents.get(target).map(|a| (a.rel_player().trust, a.rel_player().grudge)).unwrap_or((0.0, 0.0));
        let line = self.social_reply(target, verb, trust, grudge, rung, k);
        self.events.push(json!({"type": "social_verb", "verb": verb, "target_npc_id": target, "rung": rung, "tick": t}));
        (rung, line)
    }

    /// Zero-LLM reply to a social verb from the NPC's own line bank.
    pub fn social_reply(&self, nid: &str, verb: &str, trust: f32, grudge: f32, rung: i32, k: usize) -> String {
        let key = match verb {
            "greet" if grudge >= 0.45 || trust <= -0.35 => "cold",
            "greet" => "greet",
            "antagonize" if rung >= 2 => "antag2",
            "antagonize" => "antag1",
            "defuse" => "defuse",
            "inquire" => "rumor",
            "pay" => "pay",
            _ => "greet",
        };
        self.roster.line(nid, key, k)
    }

    pub fn propagate_alarms(&mut self, world: &World, agents: &HashMap<String, NpcAgent>, combat: &CombatSystem) {
        for (origin, kind) in std::mem::take(&mut self.pending_alarms) {
            for g in self.guards() {
                if combat.is_npc_down(&g) || self.guards_know.contains(&g) {
                    continue;
                }
                let Some(gb) = world.bodies.get(&g) else { continue };
                if !gb.active {
                    continue;
                }
                let sees = agents.get(&g).is_some_and(|a| world.can_see(&g, "player", a.fov_deg, a.view_dist));
                if sees || dist2d(gb.pos(), origin) <= ALARM_HEAR_M {
                    self.guards_know.insert(g.clone());
                    if self.level >= 2 {
                        self.pending_hostiles.push((g.clone(), kind.clone()));
                    }
                }
            }
        }
    }

    pub fn report_crime_witnessed(&mut self, kind: &str, origin: [f64; 2], witnesses: &[String], world: &World, combat: &CombatSystem) {
        let t = world.tick;
        let lvl = crime_level(kind);
        let guards: Vec<String> = witnesses.iter().filter(|w| self.is_guard(w)).cloned().collect();
        if !guards.is_empty() {
            self.raise_heat(lvl, kind, origin, &guards, t, "watch");
            return;
        }
        let reporters: Vec<String> = witnesses.iter().filter(|w| !self.roster.non_reporters.contains(*w)).cloned().collect();
        for wid in reporters {
            self.start_witness(&wid, kind, lvl, origin, world, combat);
        }
    }

    pub fn pay_fine(&mut self, amount: i64, player_silver: &mut i64, world: &World, combat: &mut CombatSystem) -> i64 {
        let paid = (*player_silver).min(amount.max(0));
        *player_silver -= paid;
        if paid >= self.bounty.max(1) || self.level <= 1 {
            self.calm_all_guards(combat);
            self.clear_heat();
            self.emit_heat("fine_paid", world.tick, json!({"paid": paid}));
        } else {
            self.bounty -= paid;
        }
        paid
    }

    pub fn l3_lines(&self, nid: &str) -> Vec<String> {
        let who = &self.roster.player_name;
        let mut out = Vec::new();
        if self.guards_know.contains(nid) && self.level > 0 {
            out.push(format!("[LAW] {who} is wanted (heat {}, crime: {}).", self.level, crime_label(&self.crime)));
        }
        if self.witnesses.get(nid).is_some_and(|w| !w.intimidated) {
            out.push(format!("[LAW] You just witnessed {who} commit a crime and are alerting the watch."));
        }
        if let Some(st) = self.standoffs.get(nid) {
            out.push(format!("[LAW] Armed standoff stage {} with {who}.", st.stage));
        }
        out
    }

    fn nearest_guard_or_post(&self, world: &World, combat: &CombatSystem, pos: [f64; 2]) -> (Option<String>, [f64; 2]) {
        let mut best_g: Option<String> = None;
        let mut best_p = self.roster.alarm_pos;
        let mut best_d = dist2d(pos, best_p);
        for g in self.guards() {
            if combat.is_npc_down(&g) {
                continue;
            }
            if let Some(gb) = world.bodies.get(&g) {
                let d = dist2d(pos, gb.pos());
                if d < best_d {
                    best_d = d;
                    best_p = gb.pos();
                    best_g = Some(g);
                }
            }
        }
        (best_g, best_p)
    }
}
