//! Living Harbor Director: HarborClock, 16-NPC beat-aware shift schedules, lantern lighting,
//! engagement holds, overrides, and per-NPC visible metadata (`task_label`, `activity_state`, `mood`, `partner_id`).

use crate::game::combat::CombatSystem;
use crate::game::law_and_social::LawSystem;
use crate::game::navigation::HarborNavGrid;
use crate::game::world_builder::CAST_ORDER;
use crate::sim::types::{Archetype, crc32_str, dist2d};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::f64::consts::PI;

pub const TICKS_PER_GAME_MINUTE: i64 = 120;
pub const CLOCK_START_MIN: f64 = 1060.0; // 17:40
pub const BEAT_ORDER: [&str; 4] = ["calm", "rain", "dusk_curfew", "strike_march"];
pub const PRIO_LOITER: i32 = 10;
pub const PRIO_SOCIAL: i32 = 20;
pub const PRIO_EVENT: i32 = 30;
pub const PRIO_LAW: i32 = 40;

pub const ARRIVE_M: f64 = 0.6;
pub const STUCK_TIMEOUT_TICKS: i64 = 840;
pub const ENGAGED_HOLD_TICKS: i64 = 750;
pub const ENGAGED_MAX_DIST_M: f64 = 6.5;

pub const LANTERN_ROUND: [&str; 6] = [
    "lantern_pier",
    "lantern_watch",
    "lantern_plaza",
    "lantern_west",
    "lantern_tavern",
    "lantern_north",
];

pub fn beat_start_min(beat: &str) -> Option<f64> {
    match beat {
        "calm" => Some(1060.0),
        "rain" => Some(1095.0),
        "dusk_curfew" => Some(1140.0),
        "strike_march" => Some(1175.0),
        _ => None,
    }
}

pub fn beat_phase_label(beat: &str) -> &'static str {
    match beat {
        "calm" => "Low Tide Dusk",
        "rain" => "Harbor Squall",
        "dusk_curfew" => "Curfew Bell",
        "strike_march" => "Dockers' March",
        "police_cordon" => "Watch Cordon",
        _ => "Low Tide Dusk",
    }
}

#[derive(Debug, Clone)]
pub struct HarborClock {
    pub ticks_per_minute: i64,
    pub auto_beats: bool,
    anchor_tick: i64,
    anchor_min: f64,
    pub minutes: f64,
}

impl Default for HarborClock {
    fn default() -> Self {
        Self {
            ticks_per_minute: TICKS_PER_GAME_MINUTE,
            auto_beats: true,
            anchor_tick: 0,
            anchor_min: CLOCK_START_MIN,
            minutes: CLOCK_START_MIN,
        }
    }
}

impl HarborClock {
    pub fn reset(&mut self, tick: i64) {
        self.anchor_tick = tick;
        self.anchor_min = CLOCK_START_MIN;
        self.minutes = CLOCK_START_MIN;
    }

    pub fn advance(&mut self, tick: i64, current_beat: &str) -> Option<&'static str> {
        self.minutes = self.anchor_min + ((tick - self.anchor_tick).max(0) as f64) / (self.ticks_per_minute.max(1) as f64);
        if !self.auto_beats {
            return None;
        }
        let idx = BEAT_ORDER.iter().position(|&b| b == current_beat)?;
        let mut due = None;
        for &b in &BEAT_ORDER[idx + 1..] {
            if let Some(m) = beat_start_min(b) {
                if self.minutes >= m {
                    due = Some(b);
                }
            }
        }
        due
    }

    pub fn sync_to_beat(&mut self, beat: &str, tick: i64) {
        if let Some(m) = beat_start_min(beat) {
            self.anchor_min = m;
            self.anchor_tick = tick;
            self.minutes = m;
        }
    }

    pub fn hhmm(&self) -> String {
        let m = (self.minutes as i64).rem_euclid(1440);
        format!("{:02}:{:02}", m / 60, m % 60)
    }

    pub fn label(&self, beat: &str) -> String {
        format!("{} · {}", self.hhmm(), beat_phase_label(beat))
    }
}

pub fn station_info(id: &str) -> Option<([f64; 2], &'static str)> {
    Some(match id {
        "hesk_front" => ([9.9, 11.05], "the bakery stall"),
        "hesk_oven" => ([9.45, 11.15], "the bakery oven"),
        "hesk_flour" => ([11.15, 12.15], "the flour crates"),
        "hesk_line" => ([10.6, 11.0], "the ration line"),
        "wenna_front" => ([7.4, 8.45], "the fish stall"),
        "wenna_side" => ([8.6, 9.45], "the fish stall"),
        "wenna_shore" => ([7.5, 3.45], "the shoreline"),
        "bram_front" => ([12.5, 14.35], "the chandlery"),
        "bram_tar" => ([11.25, 15.35], "the tar barrels"),
        "bram_alley" => ([9.1, 14.9], "the alley crates"),
        "osric_front" => ([14.2, 12.2], "the grain counter"),
        "osric_side" => ([13.3, 12.25], "the grain counter"),
        "shed_gate_front" => ([15.55, 12.85], "the shed gate"),
        "shed_gate_guard" => ([16.35, 12.95], "the shed gate"),
        "shed_gate_lean" => ([16.95, 12.7], "the gate post"),
        "liesel_osric" => ([12.55, 12.4], "the grain counter"),
        "liesel_bram" => ([11.3, 14.15], "the chandlery"),
        "liesel_board" => ([11.05, 9.95], "the ration board"),
        "watch_post" => ([16.4, 10.6], "the watch post"),
        "checkpoint_bench" => ([15.55, 11.45], "the checkpoint bench"),
        "bell_post" => ([14.55, 10.35], "the curfew bell"),
        "plaza_center" => ([10.7, 8.3], "the ration plaza"),
        "pier_entrance" => ([16.9, 3.7], "the eastern pier"),
        "tavern_front" => ([6.7, 14.5], "the tavern front"),
        "quay_beat_a" => ([13.4, 8.8], "the central quay"),
        "quay_crates" => ([12.3, 5.9], "the quay crates"),
        "quay_board" => ([10.6, 9.75], "the ration board"),
        "harl_line" => ([11.3, 10.2], "the ration line"),
        "brannoc_rally" => ([8.85, 10.35], "the ration line"),
        "brannoc_shedwatch" => ([14.0, 10.9], "the shed approach"),
        "brannoc_glare" => ([12.9, 11.35], "Osric's counter"),
        "nessa_queue" => ([10.25, 10.6], "the ration line"),
        "nessa_board" => ([10.15, 9.75], "the ration board"),
        "nessa_wenna" => ([7.95, 8.1], "Wenna's stall"),
        "aldo_bench" => ([11.0, 7.0], "the porch bench"),
        "aldo_tavern" => ([6.9, 14.45], "the tavern door"),
        "aldo_tide" => ([10.4, 3.2], "the tide line"),
        "sorcha_porch" => ([5.4, 14.9], "the tavern porch"),
        "sorcha_hour" => ([7.25, 14.3], "the tavern steps"),
        "magda_shore" => ([8.75, 3.7], "the eel barrels"),
        "magda_lookout" => ([17.0, 4.0], "the pier lookout"),
        "una_nets" => ([4.3, 7.65], "the net shelter"),
        "una_tide" => ([5.3, 3.0], "the tide line"),
        "una_warn" => ([8.3, 7.3], "the plaza edge"),
        "shelter_west" => ([4.6, 8.1], "the net shelter"),
        "hearth" => ([6.1, 14.6], "the tavern hearth"),
        "home_w" => ([4.6, 14.55], "home"),
        "home_e" => ([18.65, 12.35], "home"),
        "march_front" => ([14.9, 11.55], "the shed line"),
        "march_back" => ([14.05, 11.0], "the dockers' march"),
        "march_side" => ([13.35, 10.55], "the dockers' march"),
        "shed_line_a" => ([15.55, 12.7], "the shed line"),
        "shed_line_b" => ([16.7, 11.95], "the shed line"),
        "shed_line_c" => ([17.3, 11.55], "the shed line"),
        "plaza_cheer" => ([11.3, 9.75], "the plaza"),
        "alley_watch" => ([10.0, 14.6], "the alley"),
        "lantern_pier" => ([15.15, 3.55], "the harbor lantern"),
        "lantern_watch" => ([14.55, 10.4], "the harbor lantern"),
        "lantern_plaza" => ([8.95, 7.8], "the harbor lantern"),
        "lantern_west" => ([4.05, 6.6], "the harbor lantern"),
        "lantern_tavern" => ([7.85, 14.75], "the harbor lantern"),
        "lantern_north" => ([11.4, 16.15], "the harbor lantern"),
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct TaskStep {
    pub station: &'static str,
    pub label: &'static str,
    pub state: &'static str,
    pub mood: &'static str,
    pub dwell_s: f64,
    pub lantern: &'static str,
}

fn s(station: &'static str, label: &'static str, state: &'static str, mood: &'static str, dwell_s: f64) -> TaskStep {
    TaskStep { station, label, state, mood, dwell_s, lantern: "" }
}

fn lantern_steps(label: &'static str) -> Vec<TaskStep> {
    LANTERN_ROUND
        .iter()
        .map(|&lid| TaskStep {
            station: lid,
            label,
            state: "lighting",
            mood: "busy",
            dwell_s: 6.0,
            lantern: lid,
        })
        .collect()
}

pub fn schedule_for(nid: &str, beat: &str) -> Vec<TaskStep> {
    let b = if beat == "police_cordon" { "dusk_curfew" } else { beat };
    match (nid, b) {
        ("sw_m_hesk", "rain") => vec![s("hesk_oven", "Pulling canvas over the loaves", "working", "busy", 12.0), s("hesk_front", "Bailing rain off the tarp", "working", "busy", 10.0)],
        ("sw_m_hesk", "dusk_curfew") => vec![s("hesk_front", "Shuttering the bakery for curfew", "working", "busy", 10.0), s("home_w", "Staying out of the Watch's way", "idle", "wary", 30.0)],
        ("sw_m_hesk", "strike_march") => vec![s("hesk_oven", "Hiding the last loaves from the march", "working", "nervous", 20.0)],
        ("sw_m_hesk", _) => vec![s("hesk_oven", "Tending bakery oven", "working", "busy", 14.0), s("hesk_front", "Calling out warm loaves", "hawking", "busy", 12.0), s("hesk_flour", "Checking flour crates", "working", "calm", 8.0), s("hesk_line", "Watching the ration line", "working", "wary", 9.0)],

        ("sw_m_wenna", "rain") => vec![s("wenna_front", "Covering the herring baskets", "working", "busy", 12.0), s("wenna_side", "Sheltering under the stall awning", "idle", "calm", 14.0)],
        ("sw_m_wenna", "dusk_curfew") => vec![s("wenna_front", "Shuttering the fish stall", "working", "busy", 10.0), s("home_w", "Staying out of the Watch's way", "idle", "wary", 30.0)],
        ("sw_m_wenna", "strike_march") => vec![s("plaza_cheer", "Cheering the dockers on", "hawking", "angry", 20.0)],
        ("sw_m_wenna", _) => vec![s("wenna_front", "Hawking smoked herring", "hawking", "busy", 14.0), s("wenna_side", "Gutting the last of the catch", "working", "busy", 10.0), s("wenna_shore", "Rinsing fish baskets", "working", "calm", 9.0)],

        ("sw_m_bram", "rain") => vec![s("bram_tar", "Lashing tarps over the tar barrels", "working", "busy", 12.0), s("bram_front", "Sheltering behind the counter", "idle", "calm", 12.0)],
        ("sw_m_bram", "dusk_curfew") => vec![s("bram_front", "Shuttering the chandlery", "working", "busy", 9.0), s("bram_tar", "Waiting behind the tar barrels", "spying", "scheming", 24.0)],
        ("sw_m_bram", "strike_march") => vec![s("bram_front", "Shuttering the chandlery", "working", "nervous", 20.0)],
        ("sw_m_bram", _) => vec![s("bram_front", "Coiling tarred rope", "working", "calm", 14.0), s("bram_tar", "Checking his tar barrels", "working", "nervous", 9.0), s("bram_alley", "Counting crates in the alley", "working", "nervous", 8.0)],

        ("sw_m_osric", "rain") => vec![s("osric_front", "Covering the grain counter", "working", "busy", 14.0), s("shed_gate_front", "Checking the shed for damp", "working", "wary", 8.0)],
        ("sw_m_osric", "dusk_curfew") => vec![s("osric_front", "Locking up the grain counter", "working", "busy", 10.0), s("osric_side", "Counting silver behind the counter", "working", "scheming", 22.0)],
        ("sw_m_osric", "strike_march") => vec![s("osric_front", "Barricading the grain counter", "working", "fearful", 20.0)],
        ("sw_m_osric", _) => vec![s("osric_front", "Tallying bonded grain", "working", "busy", 16.0), s("shed_gate_front", "Inspecting the shed gate lock", "working", "wary", 7.0), s("osric_side", "Quoting barley prices", "hawking", "scheming", 10.0)],

        ("sw_m_liesel", "rain") => vec![s("liesel_bram", "Shielding the ledgers from rain", "working", "busy", 14.0), s("liesel_osric", "Auditing Guild tallies", "working", "nervous", 10.0)],
        ("sw_m_liesel", "dusk_curfew") => vec![s("liesel_osric", "Locking the tally-books away", "working", "nervous", 10.0), s("home_e", "Hiding from the Factor's temper", "idle", "nervous", 30.0)],
        ("sw_m_liesel", "strike_march") => vec![s("alley_watch", "Watching the march from the alley", "spying", "fearful", 20.0)],
        ("sw_m_liesel", _) => vec![s("liesel_osric", "Auditing Guild tallies", "working", "nervous", 12.0), s("liesel_bram", "Auditing Guild tallies", "working", "busy", 10.0), s("liesel_board", "Checking the posted ration sums", "working", "busy", 9.0)],

        ("sw_g_ysolde", "rain") => vec![s("shed_gate_front", "Inspecting the shed gate lock", "guarding", "wary", 7.0), s("plaza_center", "Patrolling in the squall", "patrolling", "wary", 6.0), s("pier_entrance", "Eyeing the eastern pier", "patrolling", "wary", 6.0), s("bell_post", "Checking the curfew bell", "patrolling", "calm", 5.0)],
        ("sw_g_ysolde", "dusk_curfew") => vec![s("bell_post", "Leading the curfew sweep", "patrolling", "tense", 4.0), s("plaza_center", "Leading the curfew sweep", "patrolling", "tense", 5.0), s("tavern_front", "Leading the curfew sweep", "patrolling", "tense", 5.0), s("pier_entrance", "Leading the curfew sweep", "patrolling", "tense", 5.0)],
        ("sw_g_ysolde", "strike_march") => vec![s("shed_line_a", "Holding the shed line", "guarding", "tense", 25.0)],
        ("sw_g_ysolde", _) => vec![s("shed_gate_front", "Inspecting the shed gate lock", "guarding", "wary", 7.0), s("bell_post", "Checking the curfew bell", "patrolling", "calm", 5.0), s("plaza_center", "Walking the ration plaza", "patrolling", "wary", 6.0), s("pier_entrance", "Eyeing the eastern pier", "patrolling", "wary", 7.0), s("tavern_front", "Checking the tavern front", "patrolling", "calm", 5.0)],

        ("sw_g_corwen", "dusk_curfew") => vec![s("shed_gate_guard", "Guarding Bonded Shed", "guarding", "wary", 14.0), s("shed_gate_lean", "Eyeing passersby after the bell", "guarding", "scheming", 10.0)],
        ("sw_g_corwen", "strike_march") => vec![s("shed_gate_guard", "Barring the shed gate", "guarding", "tense", 25.0)],
        ("sw_g_corwen", _) => vec![s("shed_gate_guard", "Guarding Bonded Shed", "guarding", "calm", 16.0), s("shed_gate_lean", "Leaning on the gate post", "guarding", "wary", 10.0)],

        ("sw_g_harl", "rain") => vec![s("checkpoint_bench", "Sheltering his knees from the squall", "idle", "calm", 18.0)],
        ("sw_g_harl", "dusk_curfew") => vec![s("watch_post", "Lazily walking the curfew beat", "patrolling", "calm", 8.0), s("checkpoint_bench", "Resting on the checkpoint bench", "idle", "calm", 10.0)],
        ("sw_g_harl", "strike_march") => vec![s("shed_line_c", "Hanging back from the line", "guarding", "nervous", 25.0)],
        ("sw_g_harl", _) => vec![s("watch_post", "Nursing bad knees", "idle", "calm", 14.0), s("checkpoint_bench", "Resting on the checkpoint bench", "idle", "calm", 10.0), s("harl_line", "Leaning on the ration line", "guarding", "scheming", 9.0)],

        ("sw_g_pell", "rain") => vec![s("quay_beat_a", "Walking rookie beat in the rain", "patrolling", "busy", 5.0), s("quay_crates", "Checking the quay crates", "patrolling", "busy", 6.0)],
        ("sw_g_pell", "dusk_curfew") => vec![s("quay_board", "Reciting curfew law to the empty quay", "patrolling", "nervous", 5.0), s("plaza_center", "Curfew sweep", "patrolling", "tense", 6.0)],
        ("sw_g_pell", "strike_march") => vec![s("shed_line_b", "Holding the line, voice cracking", "guarding", "fearful", 25.0)],
        ("sw_g_pell", _) => vec![s("quay_beat_a", "Walking rookie beat", "patrolling", "busy", 5.0), s("quay_crates", "Checking the quay crates", "patrolling", "busy", 6.0), s("quay_board", "Reading the notice board", "patrolling", "calm", 5.0)],

        ("sw_c_brannoc", "rain") => vec![s("brannoc_rally", "Huddling the dockers out of the rain", "chatting", "tense", 14.0)],
        ("sw_c_brannoc", "dusk_curfew") => vec![s("bram_alley", "Gathering dockers in the shadows", "whispering", "scheming", 14.0), s("brannoc_shedwatch", "Scouting the shed gate", "spying", "scheming", 9.0)],
        ("sw_c_brannoc", "strike_march") => vec![s("march_front", "Leading the dockers' march", "arguing", "angry", 25.0)],
        ("sw_c_brannoc", _) => vec![s("brannoc_rally", "Rallying hook-gang", "hawking", "angry", 12.0), s("brannoc_shedwatch", "Scouting the shed gate", "spying", "scheming", 9.0), s("brannoc_glare", "Glaring at Osric's counter", "confronting", "angry", 8.0)],

        ("sw_c_nessa", "rain") => vec![s("shelter_west", "Sheltering from the squall", "idle", "nervous", 20.0)],
        ("sw_c_nessa", "dusk_curfew") => vec![s("home_w", "Hurrying home before the bell", "idle", "fearful", 30.0)],
        ("sw_c_nessa", "strike_march") => vec![s("march_side", "Marching with the dockers", "arguing", "tense", 25.0)],
        ("sw_c_nessa", _) => vec![s("nessa_queue", "Waiting in ration line", "idle", "nervous", 16.0), s("nessa_board", "Reading the ration notice", "idle", "nervous", 7.0), s("nessa_wenna", "Visiting Wenna's stall", "chatting", "warm", 9.0)],

        ("sw_c_aldo", "rain") => vec![s("hearth", "Grumbling at the squall by the hearth", "idle", "calm", 20.0)],
        ("sw_c_aldo", "dusk_curfew") => vec![s("aldo_tavern", "Last ale at the tavern door", "idle", "wary", 24.0)],
        ("sw_c_aldo", "strike_march") => vec![s("march_back", "Backing Brannoc's march", "arguing", "angry", 25.0)],
        ("sw_c_aldo", _) => vec![s("aldo_bench", "Swapping storm yarns", "chatting", "calm", 18.0), s("aldo_tavern", "Nursing an ale outside the tavern", "idle", "calm", 12.0), s("aldo_tide", "Watching the tide come in", "idle", "calm", 8.0)],

        ("sw_c_sorcha", "rain") => vec![s("hearth", "Hurrying regulars inside", "working", "busy", 12.0), s("sorcha_porch", "Mopping rain off the porch", "working", "busy", 10.0)],
        ("sw_c_sorcha", "dusk_curfew") => vec![s("sorcha_hour", "Calling the hour from the porch", "hawking", "tense", 8.0), s("sorcha_porch", "Shutting the tavern shutters", "working", "busy", 12.0)],
        ("sw_c_sorcha", "strike_march") => vec![s("sorcha_hour", "Calling the hour over the chanting", "hawking", "tense", 20.0)],
        ("sw_c_sorcha", _) => vec![s("sorcha_porch", "Sweeping the tavern porch", "working", "busy", 10.0), s("sorcha_hour", "Calling out the hour", "hawking", "busy", 7.0)],

        ("sw_c_eamon", "rain") => lantern_steps("Shielding lantern wicks from the squall"),
        ("sw_c_eamon", "strike_march") => vec![TaskStep { station: "lantern_watch", label: "Trimming harbor lantern", state: "lighting", mood: "nervous", dwell_s: 6.0, lantern: "lantern_watch" }],
        ("sw_c_eamon", _) => lantern_steps("Trimming harbor lantern"),

        ("sw_c_magda", "dusk_curfew") => vec![s("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 20.0), s("magda_shore", "Tending eel barrels", "working", "wary", 8.0)],
        ("sw_c_magda", "strike_march") => vec![s("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 25.0)],
        ("sw_c_magda", _) => vec![s("magda_shore", "Tending eel barrels", "working", "calm", 14.0), s("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 12.0)],

        ("sw_c_una", "rain") => vec![s("una_nets", "Mending nets under the shelter", "working", "calm", 20.0)],
        ("sw_c_una", "dusk_curfew") => vec![s("una_warn", "Warning folk off the quay", "hawking", "wary", 8.0), s("home_w", "Waiting on her grandson at the door", "idle", "nervous", 24.0)],
        ("sw_c_una", "strike_march") => vec![s("una_warn", "Shouting proverbs at the marchers", "hawking", "tense", 20.0)],
        ("sw_c_una", _) => vec![s("una_nets", "Mending herring nets", "working", "calm", 18.0), s("una_tide", "Checking the tide line", "working", "calm", 8.0), s("una_warn", "Warning folk of the squall", "hawking", "wary", 7.0)],

        _ => vec![s("plaza_center", "Idling on the quay", "idle", "calm", 15.0)],
    }
}

pub fn branch_flavor(branch: &str, nid: &str) -> Option<(&'static str, &'static str)> {
    Some(match (branch, nid) {
        ("watch_reckoning", "sw_g_ysolde") => ("Guarding the seized ledger", "tense"),
        ("watch_reckoning", "sw_m_osric") => ("Sweating behind the counter", "fearful"),
        ("watch_reckoning", "sw_g_harl") => ("Avoiding the Sergeant's eye", "nervous"),
        ("watch_reckoning", "sw_m_liesel") => ("Waiting to testify", "nervous"),
        ("dockers_reckoning", "sw_c_brannoc") => ("Sharing out bonded barley", "warm"),
        ("dockers_reckoning", "sw_c_nessa") => ("Carrying a barley sack home", "warm"),
        ("dockers_reckoning", "sw_m_osric") => ("Counting what's left of the hoard", "angry"),
        ("guild_enforcer", "sw_m_osric") => ("Counting the Guild's victory", "scheming"),
        ("guild_enforcer", "sw_c_brannoc") => ("Nursing a grudge by the crates", "angry"),
        ("guild_enforcer", "sw_m_liesel") => ("Hiding from the Factor's temper", "fearful"),
        ("smugglers_cove", "sw_c_magda") => ("Signalling the skiffs openly", "scheming"),
        ("smugglers_cove", "sw_g_corwen") => ("Stamping writs under the lantern", "scheming"),
        ("smugglers_cove", "sw_m_bram") => ("Unpacking pier crates", "busy"),
        ("martial_curfew", "sw_m_hesk") | ("martial_curfew", "sw_m_wenna") => ("Hiding behind the shutters", "fearful"),
        ("martial_curfew", "sw_c_nessa") => ("Hiding from the Watch", "fearful"),
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct NpcOverride {
    pub owner: String,
    pub prio: i32,
    pub pos: [f64; 2],
    pub label: String,
    pub state: String,
    pub mood: String,
    pub partner_id: Option<String>,
    pub until_tick: i64,
}

#[derive(Debug, Clone)]
pub struct NpcMeta {
    pub task_label: String,
    pub activity_state: String,
    pub mood: String,
    pub partner_id: Option<String>,
}

impl Default for NpcMeta {
    fn default() -> Self {
        Self {
            task_label: "Idling on the quay".into(),
            activity_state: "idle".into(),
            mood: "calm".into(),
            partner_id: None,
        }
    }
}

#[derive(Debug, Clone)]
struct ShiftState {
    plan_key: String,
    steps: Vec<TaskStep>,
    idx: usize,
    cycle: u32,
    phase: &'static str, // "walking" | "working"
    target: [f64; 2],
    step_tick: i64,
    arrive_tick: i64,
    dwell_ticks: i64,
}

#[derive(Debug, Clone)]
pub struct LivingWorldDirector {
    pub clock: HarborClock,
    shifts: HashMap<String, ShiftState>,
    overrides: HashMap<String, Vec<NpcOverride>>,
    pub meta: HashMap<String, NpcMeta>,
    pub lit_lanterns: Vec<String>,
    pub engaged_until: HashMap<String, i64>,
    pub engaged_anchor: HashMap<String, [f64; 2]>,
    pub events: Vec<Value>,
}

impl Default for LivingWorldDirector {
    fn default() -> Self {
        Self {
            clock: HarborClock::default(),
            shifts: HashMap::new(),
            overrides: HashMap::new(),
            meta: HashMap::new(),
            lit_lanterns: Vec::new(),
            engaged_until: HashMap::new(),
            engaged_anchor: HashMap::new(),
            events: Vec::new(),
        }
    }
}

impl LivingWorldDirector {
    pub fn reset(&mut self, world: &World, nav: &HarborNavGrid) {
        self.clock.reset(world.tick);
        self.shifts.clear();
        self.overrides.clear();
        self.meta.clear();
        self.lit_lanterns.clear();
        self.engaged_until.clear();
        self.engaged_anchor.clear();
        self.events.clear();

        for &nid in &CAST_ORDER {
            self.replan(nid, &world.beat, world, nav, true);
            if let Some(sh) = self.shifts.get_mut(nid) {
                if let Some(b) = world.bodies.get(nid) {
                    if dist2d(b.pos(), sh.target) <= ARRIVE_M {
                        sh.phase = "working";
                        sh.arrive_tick = world.tick;
                    }
                }
                let cap = 30 + (crc32_str(&format!("{nid}|opening")) % 120) as i64;
                sh.dwell_ticks = sh.dwell_ticks.min(cap);
            }
            self.meta.insert(nid.to_string(), NpcMeta::default());
        }
    }

    pub fn replan(&mut self, nid: &str, beat: &str, world: &World, nav: &HarborNavGrid, force: bool) {
        if !force && self.shifts.get(nid).is_some_and(|s| s.plan_key == beat) {
            return;
        }
        let steps = schedule_for(nid, beat);
        let idx = 0usize;
        let target = step_target(nid, &steps[idx], nav);
        let jitter = 0.75 + ((crc32_str(&format!("{nid}|{idx}|0")) % 1000) as f64) / 2000.0;
        let dwell_ticks = ((steps[idx].dwell_s * 30.0 * jitter) as i64).max(60);
        self.shifts.insert(
            nid.to_string(),
            ShiftState {
                plan_key: beat.to_string(),
                steps,
                idx,
                cycle: 0,
                phase: "walking",
                target,
                step_tick: world.tick,
                arrive_tick: -1,
                dwell_ticks,
            },
        );
    }

    pub fn set_override(&mut self, nid: &str, ov: NpcOverride) {
        let list = self.overrides.entry(nid.to_string()).or_default();
        list.retain(|x| x.owner != ov.owner);
        list.push(ov);
    }

    pub fn clear_override(&mut self, nid: &str, owner: &str) {
        if let Some(list) = self.overrides.get_mut(nid) {
            list.retain(|x| x.owner != owner);
        }
    }

    pub fn active_override(&mut self, nid: &str, t: i64) -> Option<NpcOverride> {
        let list = self.overrides.get_mut(nid)?;
        list.retain(|x| x.until_tick > t);
        list.iter().max_by_key(|x| x.prio).cloned()
    }

    pub fn is_engaged(&self, nid: &str, t: i64) -> bool {
        self.engaged_until.get(nid).is_some_and(|&u| t < u)
    }

    pub fn note_player_engaged(&mut self, nid: &str, world: &World, hold_ticks: i64) {
        let t = world.tick;
        let prev = self.engaged_until.get(nid).copied().unwrap_or(0);
        self.engaged_until.insert(nid.to_string(), prev.max(t + hold_ticks));
        if let Some(b) = world.bodies.get(nid) {
            self.engaged_anchor.insert(nid.to_string(), b.pos());
        }
        self.clear_override(nid, "loiter");
    }

    pub fn keep_engaged(&mut self, nid: &str, world: &World) {
        let t = world.tick;
        let prev = self.engaged_until.get(nid).copied().unwrap_or(0);
        self.engaged_until.insert(nid.to_string(), prev.max(t + 240));
        if !self.engaged_anchor.contains_key(nid) {
            if let Some(b) = world.bodies.get(nid) {
                self.engaged_anchor.insert(nid.to_string(), b.pos());
            }
        }
    }

    pub fn release_engaged(&mut self, nid: &str) {
        self.engaged_until.remove(nid);
        self.engaged_anchor.remove(nid);
    }

    pub fn available(&mut self, nid: &str, t: i64, combat: &CombatSystem, law: &LawSystem) -> bool {
        if combat_busy(nid, combat) || self.is_engaged(nid, t) || law.npc_busy(nid) {
            return false;
        }
        if let Some(list) = self.overrides.get_mut(nid) {
            list.retain(|x| x.until_tick > t);
            if list.iter().any(|x| !x.owner.starts_with("loiter")) {
                return false;
            }
        }
        true
    }

    pub fn target_for_npc(&mut self, nid: &str, t: i64, combat: &CombatSystem) -> Option<[f64; 2]> {
        if combat_busy(nid, combat) {
            return None;
        }
        if let Some(ov) = self.active_override(nid, t) {
            return Some(ov.pos);
        }
        self.shifts.get(nid).map(|s| s.target)
    }

    pub fn update(
        &mut self,
        world: &World,
        nav: &HarborNavGrid,
        combat: &CombatSystem,
        law: &LawSystem,
        story_branch: Option<&str>,
    ) {
        let t = world.tick;
        let p_pos = world.bodies["player"].pos();

        for &nid in &CAST_ORDER {
            if self.shifts.get(nid).is_none_or(|s| s.plan_key != world.beat) {
                self.replan(nid, &world.beat, world, nav, false);
            }
            let Some(b) = world.bodies.get(nid) else { continue };
            if self.is_engaged(nid, t)
                && (combat_busy(nid, combat) || law.npc_busy(nid) || dist2d(p_pos, b.pos()) > ENGAGED_MAX_DIST_M)
            {
                self.release_engaged(nid);
            }
            let ov = self.active_override(nid, t);
            let paused = combat_busy(nid, combat) || ov.is_some() || self.is_engaged(nid, t);

            if let Some(sh) = self.shifts.get_mut(nid) {
                if paused {
                    sh.step_tick += 1;
                    if sh.arrive_tick >= 0 {
                        sh.arrive_tick += 1;
                    }
                } else {
                    let d = dist2d(b.pos(), sh.target);
                    if sh.phase == "walking" {
                        if d <= ARRIVE_M {
                            sh.phase = "working";
                            sh.arrive_tick = t;
                        } else if t - sh.step_tick > STUCK_TIMEOUT_TICKS {
                            self.complete_step(nid, t, nav);
                        }
                    } else if t - sh.arrive_tick >= sh.dwell_ticks {
                        self.complete_step(nid, t, nav);
                    }
                }
            }

            // Refresh visible metadata (exact priority order)
            let mut m = NpcMeta::default();
            let cst = &combat.npcs[nid];
            if cst.downed {
                m.task_label = "Out cold on the cobbles".into();
                m.activity_state = "downed".into();
                m.mood = "fearful".into();
            } else if cst.surrendered {
                m.task_label = "Begging for mercy".into();
                m.activity_state = "surrendered".into();
                m.mood = "fearful".into();
            } else if combat.hostile_npcs.contains(nid) {
                m.task_label = "Fighting Kael".into();
                m.activity_state = "fighting".into();
                m.mood = "angry".into();
            } else if cst.flee_ticks > 0 {
                m.task_label = "Fleeing the fight".into();
                m.activity_state = "fleeing".into();
                m.mood = "fearful".into();
            } else if let Some((lbl, st, md)) = law.npc_meta_override(nid) {
                m.task_label = lbl.into();
                m.activity_state = st.into();
                m.mood = md.into();
            } else if let Some(ov) = ov {
                m.task_label = ov.label;
                m.activity_state = ov.state;
                m.mood = ov.mood;
                m.partner_id = ov.partner_id;
            } else if self.is_engaged(nid, t) {
                m.task_label = "Talking with Kael".into();
                m.activity_state = "chatting".into();
                m.mood = "calm".into();
                m.partner_id = Some("player".into());
            } else if let Some(sh) = self.shifts.get(nid) {
                let step = &sh.steps[sh.idx % sh.steps.len()];
                if sh.phase == "walking" {
                    let is_guard = b.archetype == Archetype::Guard;
                    let place = station_info(step.station).map(|(_, n)| n).unwrap_or("the quay");
                    m.task_label = if nid == "sw_c_eamon" && !step.lantern.is_empty() {
                        "Walking his lantern round".into()
                    } else if is_guard {
                        format!("Patrolling to {place}")
                    } else {
                        format!("Heading to {place}")
                    };
                    m.activity_state = if is_guard { "patrolling" } else { "walking" }.into();
                    m.mood = step.mood.into();
                } else {
                    let (lbl, md) = story_branch
                        .and_then(|br| branch_flavor(br, nid))
                        .unwrap_or((step.label, step.mood));
                    m.task_label = lbl.into();
                    m.activity_state = step.state.into();
                    m.mood = md.into();
                }
            }
            self.meta.insert(nid.to_string(), m);
        }
    }

    fn complete_step(&mut self, nid: &str, t: i64, nav: &HarborNavGrid) {
        let Some(sh) = self.shifts.get_mut(nid) else { return };
        let step = &sh.steps[sh.idx % sh.steps.len()];
        if !step.lantern.is_empty() && !self.lit_lanterns.iter().any(|l| l == step.lantern) {
            let lid = step.lantern.to_string();
            self.lit_lanterns.push(lid.clone());
            self.events.push(json!({
                "type": "lantern_lit",
                "lantern_id": lid,
                "by": nid,
                "tick": t,
            }));
        }
        sh.idx = (sh.idx + 1) % sh.steps.len();
        if sh.idx == 0 {
            sh.cycle += 1;
        }
        let next_step = &sh.steps[sh.idx];
        sh.target = step_target(nid, next_step, nav);
        sh.phase = "walking";
        sh.step_tick = t;
        sh.arrive_tick = -1;
        let jitter = 0.75 + ((crc32_str(&format!("{nid}|{}|{}", sh.idx, sh.cycle)) % 1000) as f64) / 2000.0;
        sh.dwell_ticks = ((next_step.dwell_s * 30.0 * jitter) as i64).max(60);
    }

    pub fn l3_line(&self, nid: &str, beat: &str) -> String {
        let lbl = self
            .meta
            .get(nid)
            .map(|m| m.task_label.as_str())
            .unwrap_or("Minding the wharf");
        format!("Now: {}. Your task: {lbl}.", self.clock.label(beat))
    }
}

pub fn combat_busy(nid: &str, combat: &CombatSystem) -> bool {
    let Some(st) = combat.npcs.get(nid) else {
        return false;
    };
    st.downed
        || st.surrendered
        || combat.hostile_npcs.contains(nid)
        || st.flee_ticks > 0
        || matches!(st.state.as_str(), "windup" | "recover" | "staggered")
}

fn step_target(nid: &str, step: &TaskStep, nav: &HarborNavGrid) -> [f64; 2] {
    let mut p = station_info(step.station).map(|(xy, _)| xy).unwrap_or([10.0, 9.0]);
    let ang = ((crc32_str(&format!("{nid}|{}", step.station)) % 6) as f64) * (PI / 3.0);
    p[0] = (p[0] + 0.18 * ang.cos()).clamp(0.6, 19.4);
    p[1] = (p[1] + 0.18 * ang.sin()).clamp(2.5, 19.4);
    nav.nearest_walkable(p)
}
