//! Law, witnesses, Watch heat/wanted/bounty/surrender, armed standoffs, bump/loiter reactions,
//! and RDR2-style social verbs (greet / antagonize / defuse / inquire / pay).

use crate::game::combat::CombatSystem;
use crate::sim::mind::NpcAgent;
use crate::sim::types::{crc32_str, dist2d};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const GUARDS: [&str; 4] = ["sw_g_ysolde", "sw_g_harl", "sw_g_pell", "sw_g_corwen"];
pub const CORRUPT_GUARDS: [&str; 2] = ["sw_g_harl", "sw_g_corwen"];
pub const NON_REPORTERS: [&str; 3] = ["sw_c_brannoc", "sw_c_magda", "sw_m_bram"];
pub const BELL_POS: [f64; 2] = [15.0, 10.6];

pub const BUMP_DIST_M: f64 = 0.68;
pub const BUMP_SPEED: f64 = 3.25;
pub const BUMP_COOLDOWN_TICKS: i64 = 105;
pub const LOITER_DIST_M: f64 = 1.42;
pub const LOITER_RESET_M: f64 = 2.0;
pub const LOITER_TICKS: i64 = 156;
pub const STANDOFF_STAGE2_TICKS: i64 = 105;
pub const STANDOFF_STAGE3_TICKS: i64 = 210;
pub const STANDOFF_SIGHT_M: f64 = 10.0;
pub const CURFEW_WINDOW_TICKS: i64 = 300;
pub const CURFEW_FINE: i64 = 4;
pub const SEARCH_TICKS: i64 = 540;
pub const LOST_SIGHT_TICKS: i64 = 60;
pub const WITNESS_TIMEOUT_TICKS: i64 = 900;
pub const SURRENDER_RADIUS_M: f64 = 3.5;
pub const SOCIAL_RANGE_M: f64 = 4.5;

pub fn crime_level(kind: &str) -> i32 {
    match kind {
        "curfew" | "shove" | "brandish" | "brawl" | "threats" => 1,
        "standoff" | "assault" | "theft" => 2,
        "knockout" | "guard_assault" => 3,
        _ => 1,
    }
}

pub fn crime_label(kind: &str) -> &'static str {
    match kind {
        "curfew" => "Curfew defiance",
        "shove" => "Shoving locals",
        "brandish" => "Brandishing steel",
        "brawl" => "Brawling",
        "threats" => "Threatening locals",
        "standoff" => "Refusing the Watch",
        "assault" => "Assault",
        "theft" => "Theft from the Guild hoard",
        "knockout" => "Grievous assault",
        "guard_assault" => "Assaulting the Watch",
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

pub fn kael_social_line(verb: &str) -> &'static str {
    match verb {
        "greet" => "Evening.",
        "antagonize" => "Got a problem?",
        "defuse" => "Easy. Nobody needs trouble tonight.",
        "inquire" => "What's going on around here?",
        "pay" => "Here. Three silver. Leave them be.",
        _ => "Evening.",
    }
}

pub fn npc_line(nid: &str, key: &str, k: usize) -> &'static str {
    match (nid, key) {
        ("sw_g_ysolde", "greet") => if k % 2 == 0 { "Courier. Writ on you?" } else { "Evening, courier. Keep it short." },
        ("sw_g_ysolde", "cold") => "Courier. You're on my list.",
        ("sw_g_ysolde", "antag1") => "Careful, courier.",
        ("sw_g_ysolde", "antag2") => "Last warning. Then irons.",
        ("sw_g_ysolde", "defuse") => "Fine. Walk on. Understood?",
        ("sw_g_ysolde", "rumor") => if k % 2 == 0 { "Somebody pays Harl. I'll learn who." } else { "Eastern pier after dark. Watch it." },
        ("sw_g_ysolde", "bump") => "Watch your feet, courier.",
        ("sw_g_ysolde", "loiter") => "Business or move. Now.",

        ("sw_g_harl", "greet") => if k % 2 == 0 { "Eh? Evening. Got a stool on you?" } else { "Courier, eh? Mind my knees." },
        ("sw_g_harl", "cold") => "Eh? You again? My knees remember you.",
        ("sw_g_harl", "antag1") => "Eh? You looking at my knees?",
        ("sw_g_harl", "antag2") => "Want to try that with the cells, eh?",
        ("sw_g_harl", "defuse") => "Eh? Fine. Who's got the energy?",
        ("sw_g_harl", "rumor") => if k % 2 == 0 { "Eh? Who says the Guild pays anybody?" } else { "Ask Corwen about writs. Not me, eh?" },
        ("sw_g_harl", "bump") => "Eh?! Mind the knees!",
        ("sw_g_harl", "loiter") => "Eh? Hovering costs a fee, you know.",

        ("sw_g_pell", "greet") => if k % 2 == 0 { "Evening! Lovely evening! You've a writ, I hope? By the law—sorry." } else { "Oh! Hello! Quiet shift. Very quiet. Too quiet, honestly." },
        ("sw_g_pell", "cold") => "I— I'm watching you. By the law. Sorry.",
        ("sw_g_pell", "antag1") => "Th-that's no way to talk to the Watch!",
        ("sw_g_pell", "antag2") => "I'll— I'll call the Sergeant!",
        ("sw_g_pell", "defuse") => "Right. Yes. Good. Nobody needs paperwork. Sorry.",
        ("sw_g_pell", "rumor") => if k % 2 == 0 { "Magda swings the pier lantern most nights. Is that in the law? I can't find it." } else { "Corwen leaves the gate sometimes. I'm not supposed to say. Sorry." },
        ("sw_g_pell", "bump") => "Oof! Sorry—no, YOU sorry! By the law!",
        ("sw_g_pell", "loiter") => "Um. Can I help you? Officially?",

        ("sw_g_corwen", "greet") => if k % 2 == 0 { "Writs are four. Evening." } else { "The fee for evening is nothing. Tonight." },
        ("sw_g_corwen", "cold") => "Your fee just went up.",
        ("sw_g_corwen", "antag1") => "That remark carries a fee.",
        ("sw_g_corwen", "antag2") => "Fee for that is a night in the cells.",
        ("sw_g_corwen", "defuse") => "No fee for calm. This once.",
        ("sw_g_corwen", "rumor") => if k % 2 == 0 { "Writs cost four before the bell. After, ask quietly." } else { "The shed gate fee is not a public matter." },
        ("sw_g_corwen", "bump") => "Bumping the Watch carries a fee.",
        ("sw_g_corwen", "loiter") => "Standing there costs. Move.",

        ("sw_m_osric", "greet") => if k % 2 == 0 { "Good evening. Do you carry a grain chit?" } else { "A courier! Business is business—what do you need?" },
        ("sw_m_osric", "cold") => "Our accounts are closed, courier.",
        ("sw_m_osric", "antag1") => "Mind your tongue near the Guild's counter.",
        ("sw_m_osric", "antag2") => "The Watch is paid well to remove people like you.",
        ("sw_m_osric", "defuse") => "Quite. Civility is cheaper. Usually.",
        ("sw_m_osric", "rumor") => if k % 2 == 0 { "Barley is twelve the sack. The market decides, not the docks." } else { "Brannoc calls me a thief. Thieves don't keep ledgers." },
        ("sw_m_osric", "bump") => "My coat costs more than your cargo!",
        ("sw_m_osric", "loiter") => "Are you buying or merely breathing?",

        ("sw_m_wenna", "greet") => if k % 2 == 0 { "Evening, love! Herring's three, smile's free!" } else { "Look who it is! Hungry, love?" },
        ("sw_m_wenna", "cold") => "Not selling to you tonight, love. Not after that.",
        ("sw_m_wenna", "antag1") => "Oi! Watch your mouth at my stall, love!",
        ("sw_m_wenna", "antag2") => "Say that again and you'll wear my gutting knife, love!",
        ("sw_m_wenna", "defuse") => "Alright, love. Water under the pier.",
        ("sw_m_wenna", "rumor") => if k % 2 == 0 { "Osric's sitting on barley while kids go hungry, love. Mark my words." } else { "Nessa's two are thin as eels. Somebody ought to care, love." },
        ("sw_m_wenna", "bump") => "Oi! Mind the baskets, love!",
        ("sw_m_wenna", "loiter") => "Buying, love, or just smelling the herring?",

        ("sw_m_bram", "greet") => if k % 2 == 0 { "Evening. Mm. Wind's backing west." } else { "Rope? Oil? *shrug*" },
        ("sw_m_bram", "cold") => "Shop's... closed for you. *shrug*",
        ("sw_m_bram", "antag1") => "Mm. Rude. *shrug*",
        ("sw_m_bram", "antag2") => "Plenty of water off the pier for loud mouths.",
        ("sw_m_bram", "defuse") => "Mm. Fine. Weather's calmer anyway.",
        ("sw_m_bram", "rumor") => if k % 2 == 0 { "Squall's coming in. Mm. That's all I know." } else { "Barrels? Tar. Just tar. *shrug*" },
        ("sw_m_bram", "bump") => "Mm! Watch it. *shrug*",
        ("sw_m_bram", "loiter") => "You buying rope or counting my barrels?",

        ("sw_m_hesk", "greet") => if k % 2 == 0 { "Evening. Loaves. Four." } else { "You. Hungry? Oven's still warm." },
        ("sw_m_hesk", "cold") => "No bread for you.",
        ("sw_m_hesk", "antag1") => "Don't. Tired.",
        ("sw_m_hesk", "antag2") => "Out. Before I use the peel.",
        ("sw_m_hesk", "defuse") => "Fine. Too tired to fight.",
        ("sw_m_hesk", "rumor") => if k % 2 == 0 { "Barley's short. Oven's hungry too." } else { "Rain's coming. Loaves go soft. Buy now." },
        ("sw_m_hesk", "bump") => "Oi. The loaves.",
        ("sw_m_hesk", "loiter") => "Buying? No? Then shift.",

        ("sw_m_liesel", "greet") => if k % 2 == 0 { "Evening. That's... one greeting, recorded." } else { "Oh. Hello. Do you need a sum checked?" },
        ("sw_m_liesel", "cold") => "Please— keep three paces. That's not negotiable.",
        ("sw_m_liesel", "antag1") => "That's— that's not a reasonable figure to say to me.",
        ("sw_m_liesel", "antag2") => "I'll— I'll report you. In writing. Itemized.",
        ("sw_m_liesel", "defuse") => "Alright. Alright. Balanced again.",
        ("sw_m_liesel", "rumor") => if k % 2 == 0 { "Forty-two sacks in, nineteen out. You do the sum." } else { "Somebody carried a one wrong in the Guild books. Somebody important." },
        ("sw_m_liesel", "bump") => "Oh! My tallies! Forty— where was I?",
        ("sw_m_liesel", "loiter") => "N-numbers don't add up with you hovering—could you not?",

        ("sw_c_brannoc", "greet") => if k % 2 == 0 { "Courier. We're watching who you run for." } else { "Evening. Ours or theirs, runner?" },
        ("sw_c_brannoc", "cold") => "We know what you did. Walk on. *spits*",
        ("sw_c_brannoc", "antag1") => "Careful. We bite back.",
        ("sw_c_brannoc", "antag2") => "One more word and we settle it here. *spits*",
        ("sw_c_brannoc", "defuse") => "...Fine. We've bigger fish. *spits*",
        ("sw_c_brannoc", "rumor") => if k % 2 == 0 { "Guild's hoarding barley behind that iron gate. We all know it." } else { "Ask Osric where the barges' cargo went. We did." },
        ("sw_c_brannoc", "bump") => "Watch where you're going, runner!",
        ("sw_c_brannoc", "loiter") => "We see you lurking. Say your piece.",

        ("sw_c_nessa", "greet") => if k % 2 == 0 { "Oh—evening—sorry, I'm in the line." } else { "Hello. Sorry. Are you with the Guild?" },
        ("sw_c_nessa", "cold") => "Please— just leave me alone. My children—",
        ("sw_c_nessa", "antag1") => "Sorry—what did I do?",
        ("sw_c_nessa", "antag2") => "Please! I've children! I'll call the Watch!",
        ("sw_c_nessa", "defuse") => "Alright. Sorry. Alright.",
        ("sw_c_nessa", "rumor") => if k % 2 == 0 { "The Watch took barley from the docks. Sorry—I shouldn't say." } else { "Wenna feeds my two when nobody's looking. Don't tell." },
        ("sw_c_nessa", "bump") => "Oh! Sorry—sorry—watch where you're going!",
        ("sw_c_nessa", "loiter") => "Sorry—do you want something?",

        ("sw_c_aldo", "greet") => if k % 2 == 0 { "Ahoy, landlubber! Sit, I'll tell you of Kestrel Point." } else { "Evening, lad. Fair wind?" },
        ("sw_c_aldo", "cold") => "Bilge rat. Steer clear of my bench.",
        ("sw_c_aldo", "antag1") => "Mind your rigging, lad.",
        ("sw_c_aldo", "antag2") => "I've keel-hauled bigger mouths than yours.",
        ("sw_c_aldo", "defuse") => "Aye. Calm seas. Calm seas.",
        ("sw_c_aldo", "rumor") => if k % 2 == 0 { "In my day a barge sinking meant a hard week, not a riot." } else { "Brannoc's lot are rigging for something tonight. Smell it in the wind." },
        ("sw_c_aldo", "bump") => "Avast! Watch your bow, lad!",
        ("sw_c_aldo", "loiter") => "You hoverin' like a gull, lad. Sit or sail.",

        ("sw_c_sorcha", "greet") => if k % 2 == 0 { "Quarter to seven, courier! Ale's poured if you're quick!" } else { "Evening! Hot stout inside, hurry now!" },
        ("sw_c_sorcha", "cold") => "No ale for you tonight. Out.",
        ("sw_c_sorcha", "antag1") => "Hey! Not on my porch!",
        ("sw_c_sorcha", "antag2") => "Out before I fetch the Watch—or worse, Aldo!",
        ("sw_c_sorcha", "defuse") => "Fine. Ten to seven and I've no time for grudges.",
        ("sw_c_sorcha", "rumor") => if k % 2 == 0 { "Corwen shook me down for a writ last week. A writ! For a tavern!" } else { "Aldo's told that storm story nine times tonight. Nine." },
        ("sw_c_sorcha", "bump") => "Oi! I've trays, courier!",
        ("sw_c_sorcha", "loiter") => "In or out, courier? It's nearly the bell!",

        ("sw_c_eamon", "greet") => if k % 2 == 0 { "*whistles* Good evening, most correct of you to stop." } else { "A fine evening for lanterns, wouldn't you say? *whistles*" },
        ("sw_c_eamon", "cold") => "Ah. You. *the whistle stops*",
        ("sw_c_eamon", "antag1") => "Most uncivil. *whistles nervously*",
        ("sw_c_eamon", "antag2") => "The Watch hears things, you know. Things!",
        ("sw_c_eamon", "defuse") => "Quite right, quite right. *whistles*",
        ("sw_c_eamon", "rumor") => if k % 2 == 0 { "One hears so much, trimming wicks. So very much. *whistles*" } else { "The dockers talk loud when they think lanterns can't hear." },
        ("sw_c_eamon", "bump") => "Mind the wick! Most incorrect!",
        ("sw_c_eamon", "loiter") => "Is there something you need, friend? *whistle*",

        ("sw_c_magda", "greet") => if k % 2 == 0 { "Eels? Ask Bram why his barrels clank." } else { "Croak. A courier. Una's grandson ran messages too." },
        ("sw_c_magda", "cold") => "Gossip says you're trouble. Gossip's usually right.",
        ("sw_c_magda", "antag1") => "Croak. Brave words for a stranger.",
        ("sw_c_magda", "antag2") => "The harbor's deep, courier. Ask anyone.",
        ("sw_c_magda", "defuse") => "Maybe. Maybe not. Fine.",
        ("sw_c_magda", "rumor") => if k % 2 == 0 { "Ask Corwen what a writ costs after dark. Croak." } else { "Gossip says the Sergeant's brother owes the pier crews." },
        ("sw_c_magda", "bump") => "Croak! Mind the barrels!",
        ("sw_c_magda", "loiter") => "Watching me? Watch Corwen instead.",

        ("sw_c_una", "greet") => if k % 2 == 0 { "Evening, child. The tide's turning." } else { "Ah. A stranger's knot. Sit, if your mother taught you." },
        ("sw_c_una", "cold") => "A crooked net catches its weaver.",
        ("sw_c_una", "antag1") => "Sharp tongues cut their own lines, child.",
        ("sw_c_una", "antag2") => "The sea takes the loud ones first.",
        ("sw_c_una", "defuse") => "Calm water mends torn nets.",
        ("sw_c_una", "rumor") => if k % 2 == 0 { "Red sky, early bell. And Orrin's girl swings lanterns at boats." } else { "My grandson Fiach runs with Brannoc. A tide with no moon." },
        ("sw_c_una", "bump") => "Mind an old woman, child!",
        ("sw_c_una", "loiter") => "Staring won't untangle the net, child.",

        (_, "greet") => "Evening, courier.",
        (_, "cold") => "Keep moving.",
        (_, "antag1") => "Watch your tongue.",
        (_, "antag2") => "Say that again and see what happens.",
        (_, "defuse") => "Fine. Walk on.",
        (_, "rumor") => "Keep your eyes on the bonded shed.",
        (_, "bump") => "Watch where you're going!",
        (_, "loiter") => "Something you want?",
        _ => "Evening.",
    }
}

pub fn mock_social_line(nid: &str, verb: &str, trust: f32, grudge: f32, rung: i32, k: usize) -> &'static str {
    match verb {
        "greet" => {
            if grudge >= 0.45 || trust <= -0.35 {
                npc_line(nid, "cold", k)
            } else {
                npc_line(nid, "greet", k)
            }
        }
        "antagonize" => {
            if rung >= 2 {
                npc_line(nid, "antag2", k)
            } else {
                npc_line(nid, "antag1", k)
            }
        }
        "defuse" => npc_line(nid, "defuse", k),
        "inquire" => npc_line(nid, "rumor", k),
        "pay" => "Coin settled. Walk on.",
        _ => npc_line(nid, "greet", k),
    }
}

fn standoff_lines(guard: &str) -> (&'static str, &'static str, &'static str) {
    match guard {
        "sw_g_ysolde" => (
            "Sheathe that steel, courier. Last warning.",
            "Drop it now or answer to the Watch!",
            "Sensible. Keep it that way. Understood?",
        ),
        "sw_g_harl" => (
            "Eh? Put that away before my knees get involved.",
            "Drop it! Drop it now, eh!",
            "Eh? Good. Nobody wants paperwork.",
        ),
        "sw_g_pell" => (
            "S-sheathe that steel! By the law! Please!",
            "Drop it now or answer to the Watch! Sorry!",
            "Thank you. Really. Thank you.",
        ),
        _ => (
            "Steel on the quay is a fee you can't afford.",
            "Drop it now or answer to the Watch!",
            "Wise. No fee this time.",
        ),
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
    pub level: i32,          // 0..3
    pub state: String,       // clear | witness | wanted | searching
    pub bounty: i64,
    pub crime: String,
    pub lkp: Option<[f64; 2]>,
    pub search_start_tick: i64,
    pub last_seen_tick: i64,
    pub guards_know: HashSet<String>,
    pub witnesses: HashMap<String, Witness>,
    pub standoffs: HashMap<String, Standoff>,
    pub curfew_hail: Option<(String, i64)>,
    pub antag_rung: HashMap<String, (i32, i64)>,
    pub bump_cool: HashMap<String, i64>,
    pub bump_count: HashMap<String, i32>,
    pub loiter_ticks: HashMap<String, i64>,
    pub loiter_cool: HashMap<String, i64>,
    pub unease_cool: i64,
    pub events: Vec<Value>,
    pub barks: Vec<LawBark>,
    pub pending_hostiles: Vec<(String, String)>,
}

impl Default for LawSystem {
    fn default() -> Self {
        let mut s = Self {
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
            curfew_hail: None,
            antag_rung: HashMap::new(),
            bump_cool: HashMap::new(),
            bump_count: HashMap::new(),
            loiter_ticks: HashMap::new(),
            loiter_cool: HashMap::new(),
            unease_cool: -1000,
            events: Vec::new(),
            barks: Vec::new(),
            pending_hostiles: Vec::new(),
        };
        s.reset();
        s
    }
}

impl LawSystem {
    pub fn reset(&mut self) {
        self.level = 0;
        self.state = "clear".into();
        self.bounty = 0;
        self.crime.clear();
        self.lkp = None;
        self.search_start_tick = -1;
        self.last_seen_tick = -1;
        self.guards_know.clear();
        self.witnesses.clear();
        self.standoffs.clear();
        self.curfew_hail = None;
        self.antag_rung.clear();
        self.bump_cool.clear();
        self.bump_count.clear();
        self.loiter_ticks.clear();
        self.loiter_cool.clear();
        self.unease_cool = -1000;
        self.events.clear();
        self.barks.clear();
        self.pending_hostiles.clear();
    }

    pub fn is_guard(nid: &str) -> bool {
        GUARDS.contains(&nid)
    }

    pub fn npc_busy(&self, nid: &str) -> bool {
        self.witnesses.contains_key(nid)
            || self.standoffs.contains_key(nid)
            || (self.guards_know.contains(nid) && matches!(self.state.as_str(), "wanted" | "searching"))
            || self.curfew_hail.as_ref().is_some_and(|(g, _)| g == nid)
    }

    pub fn npc_knows_wanted(&self, nid: &str) -> bool {
        self.guards_know.contains(nid) && self.level > 0
    }

    pub fn npc_meta_override(&self, nid: &str) -> Option<(&'static str, &'static str, &'static str)> {
        if let Some(wt) = self.witnesses.get(nid) {
            if !wt.intimidated {
                return Some(("Running for the Watch", "witness_running", "fearful"));
            }
        }
        if self.standoffs.contains_key(nid) {
            return Some(("Warning Kael off", "confronting", "angry"));
        }
        if self.guards_know.contains(nid) {
            if self.state == "wanted" {
                return Some(("Pursuing Kael", "confronting", "angry"));
            }
            if self.state == "searching" {
                return Some(("Searching for Kael", "searching", "tense"));
            }
        }
        if self.curfew_hail.as_ref().is_some_and(|(g, _)| g == nid) {
            return Some(("Demanding curfew writ", "confronting", "wary"));
        }
        None
    }

    pub fn witness_state_for(&self, nid: &str) -> &'static str {
        if let Some(wt) = self.witnesses.get(nid) {
            if wt.intimidated { "intimidated" } else { "reporting" }
        } else {
            ""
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
        let susp = agent.beliefs.suspicion.get("player").copied().unwrap_or(0.0);
        susp.clamp(0.0, 0.7)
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
        let m = obj.as_object_mut().unwrap();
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

    pub fn report_crime(
        &mut self,
        kind: &str,
        victim: Option<&str>,
        origin: [f64; 2],
        world: &World,
        agents: &mut HashMap<String, NpcAgent>,
        combat: &CombatSystem,
    ) {
        let t = world.tick;
        let lvl = crime_level(kind);
        let mut direct_guards = Vec::new();
        let mut new_witnesses = Vec::new();

        for (nid, ag) in agents.iter_mut() {
            if combat.is_npc_down(nid) {
                continue;
            }
            let Some(b) = world.bodies.get(nid) else { continue };
            let d = dist2d(b.pos(), origin);
            let saw = victim == Some(nid.as_str())
                || world.can_see(nid, "player", ag.fov_deg, ag.view_dist)
                || d <= 4.5;
            if !saw {
                continue;
            }
            ag.record_crime("player", kind, t, origin);
            if Self::is_guard(nid) {
                direct_guards.push(nid.clone());
            } else if !NON_REPORTERS.contains(&nid.as_str()) {
                new_witnesses.push(nid.clone());
            }
        }

        if !direct_guards.is_empty() {
            self.raise_heat(lvl, kind, origin, &direct_guards, t, "watch");
            return;
        }
        for wid in new_witnesses {
            let target_pos = nearest_guard_or_bell(world, combat, world.bodies[&wid].pos());
            let wt = Witness {
                npc_id: wid.clone(),
                crime: kind.to_string(),
                level: lvl,
                lkp: origin,
                start_tick: t,
                target_guard: target_pos.0,
                target_pos: target_pos.1,
                intimidated: false,
            };
            self.witnesses.insert(wid.clone(), wt);
            self.barks.push(LawBark {
                npc_id: wid.clone(),
                text: witness_shout(kind).to_string(),
                tone: "shout".into(),
                loud: true,
            });
            if self.state == "clear" {
                self.state = "witness".into();
                self.crime = kind.to_string();
                self.lkp = Some(origin);
                self.emit_heat("crime", t, json!({"witness": wid}));
            }
        }
    }

    pub fn raise_heat(
        &mut self,
        level: i32,
        kind: &str,
        lkp: [f64; 2],
        guards: &[String],
        t: i64,
        source: &str,
    ) {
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
            for &g in &GUARDS {
                self.guards_know.insert(g.to_string());
                self.pending_hostiles.push((g.to_string(), kind.to_string()));
            }
        }
        if self.level > prev_level {
            self.emit_heat("heat_up", t, json!({"how": source}));
            self.events.push(json!({
                "type": "toast",
                "kind": "warn",
                "text": format!("WATCH ALERT (Heat {}): {} — {}s bounty", self.level, crime_label(kind), self.bounty),
            }));
        }
    }

    pub fn surrender(&mut self, player_silver: &mut i64, world: &World, combat: &mut CombatSystem) -> bool {
        if self.level <= 0 && self.bounty <= 0 {
            return false;
        }
        let pb = world.bodies["player"].pos();
        let near_guard = GUARDS.iter().any(|&g| {
            !combat.is_npc_down(g)
                && world.bodies.get(g).is_some_and(|b| dist2d(b.pos(), pb) <= SURRENDER_RADIUS_M)
        });
        if !near_guard && self.level < 2 {
            return false;
        }
        let fine = self.bounty.max(CURFEW_FINE);
        let paid = (*player_silver).min(fine);
        *player_silver -= paid;
        for &g in &GUARDS {
            combat.calm(g);
        }
        self.level = 0;
        self.state = "clear".into();
        self.bounty = 0;
        self.crime.clear();
        self.lkp = None;
        self.guards_know.clear();
        self.witnesses.clear();
        self.standoffs.clear();
        self.curfew_hail = None;
        self.emit_heat("surrender", world.tick, json!({"paid": paid}));
        self.events.push(json!({
            "type": "toast",
            "kind": "coin",
            "text": format!("Surrendered to the Harbor Watch. Paid {paid} silver fine."),
        }));
        true
    }

    pub fn update(
        &mut self,
        world: &World,
        agents: &mut HashMap<String, NpcAgent>,
        combat: &CombatSystem,
        player_has_writ: bool,
    ) {
        let t = world.tick;
        let pb = &world.bodies["player"];
        let p_pos = pb.pos();
        let p_spd = pb.vx.hypot(pb.vy);

        // 1. Tick witnesses running to guards/bell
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
            let wpos = world.bodies[&wid].pos();
            let reached_bell = dist2d(wpos, BELL_POS) <= 1.8;
            let reached_guard = wt
                .target_guard
                .as_deref()
                .and_then(|g| world.bodies.get(g))
                .is_some_and(|gb| dist2d(wpos, gb.pos()) <= 2.2);
            if reached_bell || reached_guard {
                self.witnesses.remove(&wid);
                let guards: Vec<String> = if reached_bell {
                    GUARDS.iter().map(|s| s.to_string()).collect()
                } else {
                    vec![wt.target_guard.clone().unwrap_or_else(|| "sw_g_ysolde".into())]
                };
                self.raise_heat(wt.level, &wt.crime, wt.lkp, &guards, t, "witness");
                self.emit_heat("reported", t, json!({"witness": wid}));
            }
        }
        if self.state == "witness" && self.witnesses.values().all(|w| w.intimidated) {
            self.state = "clear".into();
            self.emit_heat("witnesses_gone", t, json!({}));
        }

        // 2. Tick Watch pursuit / searching decay
        if self.level > 0 {
            let mut spotted = false;
            for g in self.guards_know.clone() {
                if combat.is_npc_down(&g) {
                    continue;
                }
                if world.can_see(&g, "player", 125.0, 11.5) {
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
            } else if self.state == "searching" && t - self.search_start_tick >= SEARCH_TICKS {
                self.level = 0;
                self.state = "clear".into();
                self.lkp = None;
                self.guards_know.clear();
                self.emit_heat("stand_down", t, json!({}));
                self.events.push(json!({
                    "type": "toast",
                    "kind": "info",
                    "text": "The Harbor Watch called off the search.",
                }));
            }
        }

        // 3. Armed standoffs when Kael carries a drawn weapon near a Watchman
        if pb.armed && !combat.downed && self.level == 0 {
            for &g in &GUARDS {
                if combat.is_npc_down(g) || combat.hostile_npcs.contains(g) {
                    continue;
                }
                if let Some(gb) = world.bodies.get(g) {
                    let d = dist2d(gb.pos(), p_pos);
                    if d <= STANDOFF_SIGHT_M && world.can_see(g, "player", 125.0, STANDOFF_SIGHT_M) {
                        if let Some(st) = self.standoffs.get_mut(g) {
                            let age = t - st.start_tick;
                            if st.stage == 1 && age >= STANDOFF_STAGE2_TICKS {
                                st.stage = 2;
                                self.barks.push(LawBark {
                                    npc_id: g.to_string(),
                                    text: standoff_lines(g).1.to_string(),
                                    tone: "shout".into(),
                                    loud: true,
                                });
                                self.emit_heat("standoff", t, json!({"guard": g, "stage": 2}));
                            } else if st.stage == 2 && age >= STANDOFF_STAGE3_TICKS {
                                st.stage = 3;
                                self.standoffs.remove(g);
                                self.raise_heat(2, "standoff", p_pos, &[g.to_string()], t, "standoff");
                            }
                        } else {
                            self.standoffs.insert(
                                g.to_string(),
                                Standoff { guard_id: g.to_string(), start_tick: t, stage: 1 },
                            );
                            self.barks.push(LawBark {
                                npc_id: g.to_string(),
                                text: standoff_lines(g).0.to_string(),
                                tone: "heated".into(),
                                loud: true,
                            });
                            self.emit_heat("standoff", t, json!({"guard": g, "stage": 1}));
                        }
                        break;
                    }
                }
            }
        } else if !pb.armed && !self.standoffs.is_empty() {
            let gs: Vec<String> = self.standoffs.keys().cloned().collect();
            for g in gs {
                self.standoffs.remove(&g);
                self.barks.push(LawBark {
                    npc_id: g.clone(),
                    text: standoff_lines(&g).2.to_string(),
                    tone: "casual".into(),
                    loud: false,
                });
            }
        }

        // 4. Curfew hail during dusk_curfew if Kael has no writ
        if world.beat == "dusk_curfew" && !player_has_writ && self.level == 0 && !combat.downed {
            if let Some((g, start)) = self.curfew_hail.clone() {
                if t - start >= CURFEW_WINDOW_TICKS {
                    self.curfew_hail = None;
                    self.raise_heat(1, "curfew", p_pos, &[g], t, "curfew");
                }
            } else if t % 30 == 0 {
                for &g in &GUARDS {
                    if combat.is_npc_down(g) {
                        continue;
                    }
                    if world.bodies.get(g).is_some_and(|b| dist2d(b.pos(), p_pos) <= 5.0)
                        && world.can_see(g, "player", 125.0, 6.0)
                    {
                        self.curfew_hail = Some((g.to_string(), t));
                        self.barks.push(LawBark {
                            npc_id: g.to_string(),
                            text: "Curfew bell's rung. Show a stamped writ or pay the four-silver fee.".into(),
                            tone: "heated".into(),
                            loud: false,
                        });
                        self.emit_heat("curfew_hail", t, json!({"guard": g}));
                        break;
                    }
                }
            }
        } else if player_has_writ && self.curfew_hail.is_some() {
            self.curfew_hail = None;
            self.emit_heat("curfew_resolved", t, json!({"how": "writ"}));
        }

        // 5. Sprint bumps & loitering reactions (every 6 ticks)
        if t % 6 == 0 && !combat.downed {
            for (nid, ag) in agents.iter_mut() {
                if combat.is_npc_down(nid) || combat.hostile_npcs.contains(nid) {
                    continue;
                }
                let Some(nb) = world.bodies.get(nid) else { continue };
                let d = dist2d(nb.pos(), p_pos);
                // Bump
                if d <= BUMP_DIST_M && p_spd >= BUMP_SPEED {
                    let cool = self.bump_cool.get(nid).copied().unwrap_or(-1000);
                    if t - cool >= BUMP_COOLDOWN_TICKS {
                        self.bump_cool.insert(nid.clone(), t);
                        let cnt = self.bump_count.entry(nid.clone()).or_insert(0);
                        *cnt += 1;
                        let cval = *cnt;
                        ag.adjust_rel("player", -0.05, 0.04, 0.08);
                        self.barks.push(LawBark {
                            npc_id: nid.clone(),
                            text: npc_line(nid, "bump", cval as usize).to_string(),
                            tone: "bark".into(),
                            loud: false,
                        });
                        self.events.push(json!({
                            "type": "npc_reaction",
                            "kind": "bump",
                            "npc_id": nid,
                            "count": cval,
                            "pos": [(nb.x * 100.0).round() / 100.0, (nb.y * 100.0).round() / 100.0],
                            "tick": t,
                        }));
                    }
                }
                // Loiter
                if d <= LOITER_DIST_M && p_spd < 0.35 {
                    let lt = self.loiter_ticks.entry(nid.clone()).or_insert(0);
                    *lt += 6;
                    let cool = self.loiter_cool.get(nid).copied().unwrap_or(-1000);
                    if *lt >= LOITER_TICKS && t - cool >= 300 {
                        *lt = 0;
                        self.loiter_cool.insert(nid.clone(), t);
                        self.barks.push(LawBark {
                            npc_id: nid.clone(),
                            text: npc_line(nid, "loiter", (t / 60) as usize).to_string(),
                            tone: "bark".into(),
                            loud: false,
                        });
                    }
                } else if d > LOITER_RESET_M {
                    self.loiter_ticks.insert(nid.clone(), 0);
                }
            }
        }
    }

    /// Handle an RDR2 social verb (`greet` | `antagonize` | `defuse` | `inquire` | `pay`).
    /// Returns `(target_npc_id, rung, reply_line)` for mock/immediate feedback and L3 context.
    pub fn handle_social(
        &mut self,
        verb: &str,
        target: &str,
        world: &World,
        agents: &mut HashMap<String, NpcAgent>,
        combat: &mut CombatSystem,
        player_silver: &mut i64,
    ) -> (i32, String) {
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
            // Intimidate active witness!
            if let Some(wt) = self.witnesses.get_mut(target) {
                wt.intimidated = true;
                self.emit_heat("witness_intimidated", t, json!({"witness": target}));
                return (rung, "Alright—alright! I saw nothing! Don't touch me!".into());
            }
            if rung >= 3 {
                if Self::is_guard(target) {
                    let ppos = world.bodies["player"].pos();
                    self.raise_heat(1, "threats", ppos, &[target.to_string()], t, "antagonize");
                } else if target == "sw_c_brannoc" {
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
                return (1, standoff_lines(target).2.to_string());
            }
            if self.level == 1 && Self::is_guard(target) {
                self.level = 0;
                self.state = "clear".into();
                self.guards_know.clear();
                combat.calm(target);
                self.emit_heat("stand_down", t, json!({"guard": target, "how": "defuse"}));
            }
        } else if verb == "pay" {
            if *player_silver >= 3 {
                if let Some(wt) = self.witnesses.get_mut(target) {
                    *player_silver -= 3;
                    wt.intimidated = true;
                    self.emit_heat("witness_bribed", t, json!({"witness": target, "paid": 3}));
                    return (1, "Three silver buys a short memory. Keep walking.".into());
                }
                if self.curfew_hail.as_ref().is_some_and(|(g, _)| g == target) && *player_silver >= CURFEW_FINE {
                    *player_silver -= CURFEW_FINE;
                    self.curfew_hail = None;
                    self.emit_heat("curfew_resolved", t, json!({"guard": target, "how": "fine", "paid": CURFEW_FINE}));
                    return (1, "Fee paid. Walk straight home, courier.".into());
                }
                *player_silver -= 3;
                if let Some(ag) = agents.get_mut(target) {
                    ag.adjust_rel("player", 0.12, -0.05, -0.10);
                }
            }
        }

        let (trust, grudge) = agents
            .get(target)
            .map(|a| {
                let r = a.rel_player();
                (r.trust, r.grudge)
            })
            .unwrap_or((0.0, 0.0));
        let line = mock_social_line(target, verb, trust, grudge, rung, k).to_string();
        self.events.push(json!({
            "type": "social_verb",
            "verb": verb,
            "target_npc_id": target,
            "rung": rung,
            "tick": t,
        }));
        (rung, line)
    }

    pub fn l3_lines(&self, nid: &str) -> Vec<String> {
        let mut out = Vec::new();
        if self.guards_know.contains(nid) && self.level > 0 {
            out.push(format!(
                "[LAW] Kael is wanted (heat {}, crime: {}).",
                self.level,
                crime_label(&self.crime)
            ));
        }
        if self.witnesses.get(nid).is_some_and(|w| !w.intimidated) {
            out.push("[LAW] You just witnessed Kael commit a crime and are alerting the Watch.".into());
        }
        if let Some(st) = self.standoffs.get(nid) {
            out.push(format!("[LAW] Armed standoff stage {} with Kael.", st.stage));
        }
        out
    }
}

fn nearest_guard_or_bell(world: &World, combat: &CombatSystem, pos: [f64; 2]) -> (Option<String>, [f64; 2]) {
    let mut best_g: Option<String> = None;
    let mut best_p = BELL_POS;
    let mut best_d = dist2d(pos, BELL_POS);
    for &g in &GUARDS {
        if combat.is_npc_down(g) {
            continue;
        }
        if let Some(gb) = world.bodies.get(g) {
            let d = dist2d(pos, gb.pos());
            if d < best_d {
                best_d = d;
                best_g = Some(g.to_string());
                best_p = gb.pos();
            }
        }
    }
    (best_g, best_p)
}

fn witness_shout(kind: &str) -> &'static str {
    match kind {
        "assault" => "Watch! Watch! The courier's cutting folk on the quay!",
        "knockout" => "Murder! Watch! He's put someone down!",
        "guard_assault" => "He's struck the Watch! Ring the bell!",
        "shove" => "Watch! The courier's shoving folk about!",
        "theft" => "Thief! Someone's into the Guild hoard!",
        _ => "Watch! Trouble on the wharf!",
    }
}
