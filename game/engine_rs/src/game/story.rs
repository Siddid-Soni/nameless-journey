//! Curfew Conspiracy 4-act branching story director (16 profiles, 5 branches, 5 endings).

use crate::game::items::item_def;
use crate::game::world_builder::sprite_archetype_for;
use crate::sim::canon::WorldCanon;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const CRACKDOWN_SURVIVE_TICKS: i64 = 2700;
pub const PRESENTATION_WINDOW_TICKS: i64 = 600;
pub const L3_STORY_MAX_CHARS: usize = 470;
pub const GUARD_IDS: [&str; 4] = ["sw_g_ysolde", "sw_g_harl", "sw_g_pell", "sw_g_corwen"];
pub const WATCHMEN_OTHER_THAN_YSOLDE: [&str; 3] = ["sw_g_harl", "sw_g_pell", "sw_g_corwen"];
pub const MERCHANT_IDS: [&str; 5] = [
    "sw_m_osric",
    "sw_m_wenna",
    "sw_m_bram",
    "sw_m_hesk",
    "sw_m_liesel",
];

pub fn portrait_key(npc_id: &str) -> &'static str {
    match npc_id {
        "sw_g_ysolde" => "ysolde",
        "sw_m_osric" => "osric",
        "sw_c_brannoc" => "brannoc",
        "sw_m_liesel" => "liesel",
        "sw_g_corwen" => "corwen",
        "sw_c_magda" => "magda",
        other => sprite_archetype_for(other),
    }
}

pub fn act_title(act: i32) -> &'static str {
    match act {
        1 => "Before the Bell",
        2 => "The Turning Tide",
        _ => "Curfew's End",
    }
}

pub fn branch_title(branch: &str) -> &'static str {
    match branch {
        "watch_reckoning" => "Watch Reckoning",
        "dockers_reckoning" => "Bread for the Quays",
        "guild_enforcer" => "Guild's Iron Tally",
        "smugglers_cove" => "Tidewater Shadows",
        "martial_curfew" => "Blood on the Cobbles",
        _ => "Shadows Before the Bell",
    }
}

pub fn ending_title(branch: &str) -> &'static str {
    match branch {
        "watch_reckoning" => "Watch Reckoning: The Sealed Tallies",
        "dockers_reckoning" => "Bread for the Quays: The Dockers' March",
        "guild_enforcer" => "Guild's Iron Tally: Gold Over Grain",
        "smugglers_cove" => "Tidewater Shadows: The Quiet Pier",
        "martial_curfew" => "Blood on the Cobbles: Curfew by Blade",
        _ => "Curfew's End",
    }
}

pub fn branch_summary(branch: &str) -> &'static str {
    match branch {
        "watch_reckoning" => "Sergeant Ysolde has hard proof of Osric's hoard and moves to bring the Harbor Guild to account.",
        "dockers_reckoning" => "Brannoc Tull rallies the ration line toward the Bonded Grain Shed to feed Saltmere Wharf.",
        "guild_enforcer" => "Osric Fenn has bought your loyalty; Guild silver and Harl's truncheon hold the quays in iron order.",
        "smugglers_cove" => "Eastern-pier runners, forged writs, and Teodric Marr's debt weave a quiet pact beneath the lantern-light.",
        "martial_curfew" => "Blood spilled on Saltmere cobbles. The curfew bell tolls and Watch blades hunt your last known position.",
        _ => "Barley barges sank three weeks ago. Talk to locals, uncover Osric's tallies, or pick a side before the curfew bell.",
    }
}

pub fn ending_epilogue(branch: &str) -> &'static str {
    match branch {
        "watch_reckoning" => "With Liesel's cooked tallies sealed into Watch evidence, Ysolde Marr unbarred the Bonded Grain Shed under lantern light. Osric Fenn was led away in irons, Harl's purse fell quiet, and the ration line broke bread by dawn.",
        "dockers_reckoning" => "Hook-gangs poured onto the plaza behind Brannoc Tull as the iron shed gate swung wide. Sacks of Guild-hoarded barley passed hand to hand down the slipway while the Watch held back from a harbor it could no longer cow.",
        "guild_enforcer" => "Liesel's ledger vanished into Osric's hearth, and thirty silver weighed heavy in your coat. By curfew bell the ration line stood empty under Harl's truncheon—order kept, at the Guild's price.",
        "smugglers_cove" => "No bell rang over the eastern pier tonight. Between Corwen's stamped writs, Magda's runners, and Ysolde's silence over her brother Teodric, Saltmere's real trade moved unseen on the slack tide.",
        "martial_curfew" => "The curfew bell echoed across shuttered stalls and slick red cobbles. Whether feared or hunted, your blade broke the fragile truce holding Saltmere Wharf together.",
        _ => "Night fell over Saltmere Wharf.",
    }
}

pub fn ending_deciders(branch: &str) -> &'static [&'static str] {
    match branch {
        "watch_reckoning" => &["Ysolde Marr", "Liesel Brand"],
        "dockers_reckoning" => &["Brannoc Tull", "Nessa Quill"],
        "guild_enforcer" => &["Osric Fenn", "Harl Dunmore"],
        "smugglers_cove" => &["Magda Orrin", "Corwen Hale", "Ysolde Marr"],
        "martial_curfew" => &["Ysolde Marr", "Harbor Watch"],
        _ => &[],
    }
}

#[derive(Debug, Clone)]
pub struct NpcStoryProfile {
    pub npc_id: &'static str,
    pub allegiance: &'static str,
    pub initial_goal: &'static str,
    pub secret: String,
    pub discretion_stance: &'static str,
}

impl NpcStoryProfile {
    pub fn goal_for(&self, branch: Option<&str>) -> &'static str {
        let Some(b) = branch else {
            return self.initial_goal;
        };
        match (self.npc_id, b) {
            ("sw_g_ysolde", "watch_reckoning") => "Arrest Osric Fenn on Liesel's ledger and strip Harl of his badge.",
            ("sw_g_ysolde", "dockers_reckoning") => "Keep the dockers' march from turning into a riot at the shed.",
            ("sw_g_ysolde", "guild_enforcer") => "Sense the Guild's silver in her own Watch and find who sold the dockers out.",
            ("sw_g_ysolde", "smugglers_cove") => "Keep Teodric's name off any raid sheet without breaking her oath in public.",
            ("sw_g_ysolde", "martial_curfew") => "Hunt down the courier who bloodied her Watchmen and restore order by force.",
            ("sw_g_harl", "watch_reckoning") => "Save his own skin before the sergeant pins Osric's bribes on him.",
            ("sw_g_harl", "dockers_reckoning") => "Hide behind the lantern-post while the dockers march.",
            ("sw_g_harl", "guild_enforcer") => "Enforce the Guild's curfew and earn a fatter purse from Osric.",
            ("sw_g_harl", "martial_curfew") => "Join the crackdown loudly enough that nobody asks about his purse.",
            ("sw_g_pell", "watch_reckoning") => "Help his sergeant seize the hoarded barley by the book.",
            ("sw_g_pell", "dockers_reckoning") => "Keep the march peaceful and nobody hurt on his watch.",
            ("sw_g_pell", "guild_enforcer") => "Obey the curfew orders even though the hoarding smells wrong.",
            ("sw_g_pell", "smugglers_cove") => "Report anything odd on the eastern pier to Ysolde.",
            ("sw_g_pell", "martial_curfew") => "Stand with the Watch and survive the crackdown.",
            ("sw_g_corwen", "watch_reckoning") => "Bury his writ-selling before Ysolde's audit reaches the gate.",
            ("sw_g_corwen", "smugglers_cove") => "Keep the eastern-pier runners moving and the coin flowing.",
            ("sw_g_corwen", "guild_enforcer") => "Sell writs to whoever wins the night.",
            ("sw_g_corwen", "martial_curfew") => "Play the loyal Watchman during the crackdown.",
            ("sw_m_osric", "watch_reckoning") => "Burn whatever proof remains and buy a way out of the Watch-house.",
            ("sw_m_osric", "dockers_reckoning") => "Bar the shed against Brannoc's march and call for Harl.",
            ("sw_m_osric", "guild_enforcer") => "Seal the curfew with Harl and crush the dockers' raid.",
            ("sw_m_osric", "smugglers_cove") => "Keep the smugglers' trouble far from his bonded shed.",
            ("sw_m_osric", "martial_curfew") => "Hide behind the Watch's blades and protect the hoard.",
            ("sw_m_wenna", "dockers_reckoning") => "Feed the marchers from her stall and cheer them on.",
            ("sw_m_wenna", "guild_enforcer") => "Keep her head down while the Guild tightens its grip.",
            ("sw_m_wenna", "martial_curfew") => "Shutter her stall and keep out of the bloodshed.",
            ("sw_m_bram", "watch_reckoning") => "Hide his tar barrels before the Watch's audit spreads.",
            ("sw_m_bram", "smugglers_cove") => "Fence the new runs and keep Kael sweet.",
            ("sw_m_bram", "martial_curfew") => "Bolt his stall and pray the Watch is too busy for barrels.",
            ("sw_m_hesk", "dockers_reckoning") => "Bake for the march if the barley comes back to the quay.",
            ("sw_m_hesk", "martial_curfew") => "Close up and stay alive.",
            ("sw_m_liesel", "watch_reckoning") => "See Osric answer to the Watch for the hoard she documented.",
            ("sw_m_liesel", "guild_enforcer") => "Hide from Osric now that her ledger has been betrayed to him.",
            ("sw_m_liesel", "dockers_reckoning") => "Quietly confirm the hoard numbers for the dockers.",
            ("sw_m_liesel", "martial_curfew") => "Keep the ledger safe while blades are out.",
            ("sw_c_brannoc", "dockers_reckoning") => "Lead the dockers' march and make Osric open the hoard.",
            ("sw_c_brannoc", "watch_reckoning") => "Make sure the seized barley reaches the ration line, not Watch bellies.",
            ("sw_c_brannoc", "guild_enforcer") => "Find the rat who sold out his raid and make them pay.",
            ("sw_c_brannoc", "martial_curfew") => "Keep his crew off the Watch's blades.",
            ("sw_c_nessa", "dockers_reckoning") => "Tell the ration line who brought the grain back.",
            ("sw_c_nessa", "guild_enforcer") => "Keep her children hidden from the Guild's curfew patrols.",
            ("sw_c_nessa", "martial_curfew") => "Get her children indoors before the blades come out.",
            ("sw_c_aldo", "dockers_reckoning") => "March with the dockers one last time.",
            ("sw_c_aldo", "guild_enforcer") => "Stand with Brannoc's crew against the Guild's curfew.",
            ("sw_c_aldo", "martial_curfew") => "Get out of the way of the crackdown.",
            ("sw_c_sorcha", "martial_curfew") => "Bar the tavern door and shelter whoever she can.",
            ("sw_c_sorcha", "dockers_reckoning") => "Pour ale for the marchers and keep the peace.",
            ("sw_c_eamon", "dockers_reckoning") => "Hide from Brannoc now that his informing is known.",
            ("sw_c_eamon", "guild_enforcer") => "Sell the dockers' plans to the Guild for a better meal.",
            ("sw_c_eamon", "martial_curfew") => "Point the Watch toward whoever started the bloodshed.",
            ("sw_c_magda", "smugglers_cove") => "Recruit Kael as a courier and keep the pier quiet.",
            ("sw_c_magda", "watch_reckoning") => "Lie low until the Watch's audit blows over.",
            ("sw_c_magda", "martial_curfew") => "Pull the runners off the pier until the blades are sheathed.",
            ("sw_c_una", "martial_curfew") => "Keep her grandson out of the fighting.",
            ("sw_c_una", "dockers_reckoning") => "Bless the marchers and mend their nets.",
            _ => self.initial_goal,
        }
    }
}

pub fn build_story_profiles(canon: &WorldCanon) -> HashMap<String, NpcStoryProfile> {
    let specs: [(&str, &str, &str, &str); 16] = [
        ("sw_g_ysolde", "watch", "Hold the curfew line and keep the bonded shed sealed until proof of wrongdoing surfaces.", "By-the-book; acts on hard proof only if she trusts Kael. Speaks of Teodric only when no Watchman can overhear."),
        ("sw_g_harl", "guild", "Pocket Osric's silver and keep every eye off the bonded sheds.", "Venal and cowardly; sells information for silver but only when Ysolde cannot overhear."),
        ("sw_g_pell", "watch", "Pass his probation report and win Sergeant Ysolde's approval.", "Earnest and talkative; shares what he saw freely but defers every real decision to Ysolde."),
        ("sw_g_corwen", "smugglers", "Keep selling forged writs after the bell without the sergeant noticing.", "Sells anything for silver, but only away from Ysolde's ears; never admits the writs aloud."),
        ("sw_m_osric", "guild", "Keep the barley sealed and the tallies clean on paper until prices peak.", "Transactional and paranoid; pays well for loyalty or proof, never confesses with witnesses near."),
        ("sw_m_wenna", "neutral", "Sell the last of the morning catch and slip Nessa's children a herring.", "Honest and warm-hearted; gossips freely about bread prices but never informs on the poor."),
        ("sw_m_bram", "smugglers", "Move Magda's smuggled crates behind his tar barrels before the Watch looks.", "Shifty fence; trades quietly with trusted buyers and denies everything when the Watch is near."),
        ("sw_m_hesk", "neutral", "Close before the rain and sell her last loaves before they go soft.", "Tired but fair; sells to anyone polite and stays out of Guild politics."),
        ("sw_m_liesel", "guild", "Decide whether to trust anyone with her proof of Osric's cooked tallies.", "Scrupulous but frightened; hands over proof only to someone she trusts and never within Osric's earshot."),
        ("sw_c_brannoc", "dockers", "Break into the bonded shed tonight and feed the ration line.", "Blunt agitator; trusts deeds over words, rallies the crew for anyone who feeds the quay."),
        ("sw_c_nessa", "dockers", "Keep her children fed and hide the confiscated barley she took.", "Fearful mother; grateful to anyone who feeds her family, silent toward the Watch."),
        ("sw_c_aldo", "dockers", "Find a seat by the tavern fire and someone to hear his storm story.", "Grumbling old salt; talks freely about storms and wrecks, distrusts the Guild."),
        ("sw_c_sorcha", "neutral", "Shut the tavern before curfew so the Watch can't fine her again.", "Hurried and wary of the Watch; serves anyone with coin and repeats little."),
        ("sw_c_eamon", "watch", "Sell docker gossip to the Watch for a hot meal.", "Nervous informer; trades whispers for food and lies if Brannoc might overhear."),
        ("sw_c_magda", "smugglers", "Keep lookout for the eastern-pier runners from behind her eel barrels.", "Sharp-eyed lookout; deals only in private, punishes loose tongues, values returned favours."),
        ("sw_c_una", "neutral", "Sweep her net-loft and get her grandson home before the bell.", "Proud matriarch; speaks plainly, protects family, keeps old feuds private."),
    ];
    let mut out = HashMap::new();
    for (nid, alg, goal, disc) in specs {
        let secret = canon
            .card(nid)
            .map(|c| c.personal_stake.clone())
            .unwrap_or_default();
        out.insert(
            nid.to_string(),
            NpcStoryProfile {
                npc_id: nid,
                allegiance: alg,
                initial_goal: goal,
                secret,
                discretion_stance: disc,
            },
        );
    }
    out
}

#[derive(Debug, Clone)]
pub enum StoryEffect {
    GivePlayerItem { item_id: String, by: String },
    TakePlayerItem { item_id: String, to: String },
    Silver { amount: i64, by: String },
    UnlockGate { by: String },
    SetBeat { beat: String },
    CurfewBell,
    Hostile { npc_ids: Vec<String>, reason: String },
    ShutterStalls { npc_ids: Vec<String> },
    NpcMemory { npc_id: String, text: String, valence: f32, witnessed_only: bool },
    NpcIntent { npc_id: String, intent: String, target_id: String },
    Journal { title: String, text: String },
    Branch { branch: String, title: String, act: i32, why: String },
    Ending { ending_id: String, title: String, act: i32, why: String },
}

#[derive(Debug, Clone)]
pub struct DecisionContext {
    pub npc_id: String,
    pub tick: i64,
    pub cmd: String,
    pub stance_trust: f32,
    pub aggression: f32,
    pub trust: f32,
    pub grudge: f32,
    pub within_earshot: Vec<String>,
    pub say: String,
    pub player_prompt: String,
    pub hostile: bool,
    pub downed: bool,
    pub player_items: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct EndingRec {
    pub id: String,
    pub title: String,
    pub tick: i64,
    pub why: String,
}

#[derive(Debug, Clone)]
pub struct StoryDirector {
    pub names: HashMap<String, String>,
    pub profiles: HashMap<String, NpcStoryProfile>,
    pub act: i32,
    pub branch: Option<String>,
    pub branches_entered: Vec<String>,
    pub flags: HashSet<String>,
    pub endings: Vec<EndingRec>,
    pub presented: HashMap<String, (String, String, i64)>,
    pub npc_learned: HashMap<String, Vec<String>>,
    pub guards_downed: HashSet<String>,
    pub locals_downed: HashSet<String>,
    pub crackdown_start_tick: Option<i64>,
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    let low = text.to_ascii_lowercase();
    needles.iter().any(|n| low.contains(n))
}

fn refusal_match(say: &str) -> bool {
    contains_any(
        say,
        &[
            "not here",
            "no deal",
            "get out",
            "clear off",
            "keep your paper",
            "keep it away",
            "put that away",
        ],
    )
}

fn clip_words(text: &str, max_w: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= max_w {
        words.join(" ")
    } else {
        format!(
            "{}...",
            words[..max_w].join(" ").trim_end_matches(&[',', ';', ':', '.'][..])
        )
    }
}

impl StoryDirector {
    pub fn new(canon: &WorldCanon) -> Self {
        let profiles = build_story_profiles(canon);
        let names = canon
            .roster
            .iter()
            .map(|c| (c.card_id.clone(), c.name.clone()))
            .collect();
        let mut s = Self {
            names,
            profiles,
            act: 1,
            branch: None,
            branches_entered: Vec::new(),
            flags: HashSet::new(),
            endings: Vec::new(),
            presented: HashMap::new(),
            npc_learned: HashMap::new(),
            guards_downed: HashSet::new(),
            locals_downed: HashSet::new(),
            crackdown_start_tick: None,
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.act = 1;
        self.branch = None;
        self.branches_entered.clear();
        self.flags.clear();
        self.flags.insert("ledger_with_liesel".into());
        self.endings.clear();
        self.presented.clear();
        self.npc_learned.clear();
        self.guards_downed.clear();
        self.locals_downed.clear();
        self.crackdown_start_tick = None;
    }

    pub fn name(&self, nid: &str) -> String {
        self.names.get(nid).cloned().unwrap_or_else(|| nid.to_string())
    }

    pub fn goal_for(&self, nid: &str) -> &'static str {
        self.profiles
            .get(nid)
            .map(|p| p.goal_for(self.branch.as_deref()))
            .unwrap_or("")
    }

    pub fn has_ending(&self, branch: &str) -> bool {
        self.endings.iter().any(|e| e.id == branch)
    }

    pub fn recent_presentation(&self, nid: &str, t: i64) -> Option<(String, String)> {
        let (item, mode, tk) = self.presented.get(nid)?;
        if t - *tk <= PRESENTATION_WINDOW_TICKS {
            Some((item.clone(), mode.clone()))
        } else {
            None
        }
    }

    pub fn learn(&mut self, nid: &str, fact: &str) {
        let v = self.npc_learned.entry(nid.to_string()).or_default();
        if !v.iter().any(|f| f == fact) {
            v.push(fact.to_string());
            if v.len() > 3 {
                v.drain(..v.len() - 3);
            }
        }
    }

    pub fn note_presented(&mut self, nid: &str, item_id: &str, mode: &str, t: i64) {
        self.presented
            .insert(nid.to_string(), (item_id.to_string(), mode.to_string(), t));
    }

    pub fn format_npc_story_l3(&self, nid: &str, t: i64, within_earshot: &[String]) -> String {
        let Some(prof) = self.profiles.get(nid) else {
            return String::new();
        };
        let b_str = self
            .branch
            .as_deref()
            .map(branch_title)
            .unwrap_or("none yet");
        let header = format!("[STORY] Act {}: {} | branch: {b_str}", self.act, act_title(self.act));
        let ears: Vec<String> = within_earshot
            .iter()
            .filter(|e| e.as_str() != nid && e.as_str() != "player" && self.profiles.contains_key(e.as_str()))
            .take(3)
            .map(|e| self.name(e))
            .collect();
        let privacy = if ears.is_empty() {
            "No one else can overhear you.".to_string()
        } else {
            format!("Overhearing you now: {}.", ears.join(", "))
        };
        let pres = self.recent_presentation(nid, t);
        let item = pres.as_ref().and_then(|(iid, _)| item_def(iid));
        let verb = if pres.as_ref().is_some_and(|(_, m)| m == "give") {
            "handed you"
        } else {
            "showed you"
        };
        let learned = self.npc_learned.get(nid).and_then(|v| v.last());
        let goal = prof.goal_for(self.branch.as_deref());

        let presets = [
            (18, 18, 16, 12, 12),
            (14, 14, 12, 8, 10),
            (11, 12, 9, 0, 8),
            (9, 10, 6, 0, 6),
            (7, 8, 0, 0, 0),
        ];
        let mut last = String::new();
        for (gw, sw, dw, desc_w, lw) in presets {
            let mut lines = vec![
                header.clone(),
                format!("Your goal: {}", clip_words(goal, gw)),
                format!("Your private secret: {}", clip_words(&prof.secret, sw)),
            ];
            if let Some(it) = item {
                let d = if desc_w > 0 {
                    format!(" - {}", clip_words(it.desc, desc_w))
                } else {
                    String::new()
                };
                lines.push(format!("Kael just {verb}: {} [{}]{d}", it.name, it.item_id));
            }
            if let (Some(lf), true) = (learned, lw > 0) {
                lines.push(format!("You learned: {}", clip_words(lf, lw)));
            }
            let disc = if dw > 0 {
                format!("{} ", clip_words(prof.discretion_stance, dw))
            } else {
                String::new()
            };
            lines.push(format!("Discretion: {disc}{privacy}"));
            let block = lines.join("\n");
            if block.len() <= L3_STORY_MAX_CHARS {
                return block;
            }
            last = block;
        }
        last
    }

    fn enter_branch(&mut self, branch: &str, _t: i64, why: &str) -> Vec<StoryEffect> {
        if self.branch.as_deref() == Some(branch) {
            return Vec::new();
        }
        self.branch = Some(branch.to_string());
        if !self.branches_entered.iter().any(|b| b == branch) {
            self.branches_entered.push(branch.to_string());
        }
        self.act = self.act.max(2);
        vec![StoryEffect::Branch {
            branch: branch.to_string(),
            title: branch_title(branch).to_string(),
            act: self.act,
            why: why.to_string(),
        }]
    }

    fn unlock_ending(&mut self, branch: &str, t: i64, why: &str) -> Vec<StoryEffect> {
        let mut fx = self.enter_branch(branch, t, why);
        if !self.has_ending(branch) {
            self.act = 3;
            let title = ending_title(branch).to_string();
            self.endings.push(EndingRec {
                id: branch.to_string(),
                title: title.clone(),
                tick: t,
                why: why.to_string(),
            });
            fx.push(StoryEffect::Ending {
                ending_id: branch.to_string(),
                title,
                act: self.act,
                why: why.to_string(),
            });
        }
        fx
    }

    fn not_hostile(ctx: &DecisionContext) -> bool {
        !(ctx.hostile
            || ctx.downed
            || matches!(ctx.cmd.as_str(), "attack_lethal" | "shove_or_brawl" | "draw_weapon" | "aim_warning")
            || ctx.aggression >= 0.7)
    }

    fn trusting(ctx: &DecisionContext) -> bool {
        if !Self::not_hostile(ctx)
            || matches!(ctx.cmd.as_str(), "refuse_service" | "close_shop" | "report_crime" | "pull_alarm")
            || ctx.grudge >= 0.4
            || refusal_match(&ctx.say)
        {
            return false;
        }
        if matches!(ctx.cmd.as_str(), "give_reward" | "offer_favor" | "unlock_door" | "mark_map_location") {
            return true;
        }
        ctx.stance_trust >= 0.6 || (ctx.trust >= 0.2 && ctx.stance_trust >= 0.45)
    }

    fn guild_seals_curfew(&mut self, t: i64, why: &str) -> Vec<StoryEffect> {
        self.flags.insert("guild_pact".into());
        self.flags.insert("dockers_betrayed".into());
        let mut fx = vec![
            StoryEffect::Silver { amount: 30, by: "sw_m_osric".into() },
            StoryEffect::GivePlayerItem { item_id: "guild_wharf_pass".into(), by: "sw_m_osric".into() },
            StoryEffect::SetBeat { beat: "dusk_curfew".into() },
            StoryEffect::Hostile {
                npc_ids: vec!["sw_c_brannoc".into(), "sw_c_aldo".into()],
                reason: "guild_enforcer".into(),
            },
            StoryEffect::NpcMemory {
                npc_id: "sw_c_brannoc".into(),
                text: "the courier sold my crew to the Guild".into(),
                valence: -0.9,
                witnessed_only: false,
            },
            StoryEffect::Journal {
                title: "Gold Over Grain".into(),
                text: "Osric counted thirty silver into your palm and sent Harl to ring the bell early. The dockers know who sold them.".into(),
            },
        ];
        fx.extend(self.unlock_ending("guild_enforcer", t, why));
        fx
    }

    fn guild_takes_ledger(&mut self, ctx: &DecisionContext) -> Vec<StoryEffect> {
        if !Self::not_hostile(ctx) {
            return Vec::new();
        }
        self.flags.insert("liesel_betrayed".into());
        self.flags.remove("ledger_with_kael");
        let mut fx = vec![
            StoryEffect::TakePlayerItem { item_id: "cooked_ledger".into(), to: ctx.npc_id.clone() },
            StoryEffect::NpcMemory {
                npc_id: "sw_m_liesel".into(),
                text: "the courier handed my ledger to Osric".into(),
                valence: -0.95,
                witnessed_only: true,
            },
        ];
        fx.extend(self.guild_seals_curfew(ctx.tick, "Kael handed Liesel's ledger to the Guild"));
        fx
    }

    fn dockers_march(&mut self, t: i64, why: &str) -> Vec<StoryEffect> {
        self.flags.insert("dockers_marching".into());
        let mut fx = vec![
            StoryEffect::SetBeat { beat: "strike_march".into() },
            StoryEffect::GivePlayerItem { item_id: "belaying_pin".into(), by: "sw_c_brannoc".into() },
            StoryEffect::NpcIntent {
                npc_id: "sw_c_brannoc".into(),
                intent: "approach".into(),
                target_id: "sw_m_osric".into(),
            },
            StoryEffect::NpcMemory {
                npc_id: "sw_m_osric".into(),
                text: "the dockers are marching on my shed".into(),
                valence: -0.7,
                witnessed_only: true,
            },
            StoryEffect::Journal {
                title: "The Dockers' March".into(),
                text: "Brannoc hefted the barley onto his shoulder, pressed his belaying pin into your hand and roared for the hook-gangs. The march turns toward Osric's shed.".into(),
            },
        ];
        fx.extend(self.unlock_ending("dockers_reckoning", t, why));
        fx
    }

    pub fn evaluate_npc_decision(&mut self, ctx: &DecisionContext) -> Vec<StoryEffect> {
        if !self.profiles.contains_key(&ctx.npc_id) || ctx.downed {
            return Vec::new();
        }
        let pres = self.recent_presentation(&ctx.npc_id, ctx.tick);
        let item = pres.as_ref().map(|(i, _)| i.as_str());
        let mode = pres.as_ref().map(|(_, m)| m.as_str()).unwrap_or("");
        let t = ctx.tick;
        let prompt_low = ctx.player_prompt.to_ascii_lowercase();
        let topic = format!("{} {}", ctx.player_prompt, ctx.say);
        let mut fx: Vec<StoryEffect> = Vec::new();

        match ctx.npc_id.as_str() {
            "sw_g_ysolde" => {
                if item == Some("cooked_ledger") {
                    if Self::not_hostile(ctx) && ctx.trust > -0.15 && ctx.grudge < 0.4 && !refusal_match(&ctx.say) {
                        self.flags.insert("ysolde_has_ledger".into());
                        self.flags.insert("osric_exposed".into());
                        self.flags.insert("harl_disgraced".into());
                        self.flags.remove("ledger_with_kael");
                        fx.push(StoryEffect::TakePlayerItem { item_id: "cooked_ledger".into(), to: ctx.npc_id.clone() });
                        fx.push(StoryEffect::UnlockGate { by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::GivePlayerItem { item_id: "watch_truncheon".into(), by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::GivePlayerItem { item_id: "guild_wharf_pass".into(), by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::NpcMemory {
                            npc_id: "sw_m_osric".into(),
                            text: "the Watch-Sergeant moved against my tallies".into(),
                            valence: -0.6,
                            witnessed_only: false,
                        });
                        fx.push(StoryEffect::Journal {
                            title: "The Sealed Tallies".into(),
                            text: "Ysolde read Liesel's ledger line by line, unbarred the Bonded Shed and sent Pell for irons: Osric Fenn and Harl Dunmore will answer to the Watch.".into(),
                        });
                        fx.extend(self.unlock_ending("watch_reckoning", t, "Ysolde acted on Liesel's ledger"));
                    } else {
                        fx.push(StoryEffect::Journal {
                            title: "Ysolde Withholds Judgement".into(),
                            text: "Ysolde studied the ledger, then handed it back. She does not trust you enough yet.".into(),
                        });
                    }
                } else if item == Some("smuggler_manifest") {
                    let watchers: Vec<String> = ctx
                        .within_earshot
                        .iter()
                        .filter(|e| WATCHMEN_OTHER_THAN_YSOLDE.contains(&e.as_str()))
                        .map(|e| self.name(e))
                        .collect();
                    if !watchers.is_empty() {
                        self.flags.insert("manifest_public".into());
                        fx.push(StoryEffect::Journal {
                            title: "Too Many Ears".into(),
                            text: format!(
                                "With {} listening, Ysolde cannot bury Teodric's name. She orders a by-the-book watch on the eastern pier.",
                                watchers.join(", ")
                            ),
                        });
                    } else if Self::not_hostile(ctx) && ctx.grudge < 0.45 {
                        self.flags.insert("ysolde_compromised".into());
                        self.flags.insert("teodric_protected".into());
                        fx.push(StoryEffect::TakePlayerItem { item_id: "smuggler_manifest".into(), to: ctx.npc_id.clone() });
                        fx.push(StoryEffect::GivePlayerItem { item_id: "guild_wharf_pass".into(), by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::Silver { amount: 10, by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::Journal {
                            title: "The Quiet Pier".into(),
                            text: "Alone with you, Ysolde burned the manifest in the lantern flame. Teodric's debt stays buried, and so does the eastern pier.".into(),
                        });
                        fx.extend(self.unlock_ending("smugglers_cove", t, "Ysolde quietly compromised for Teodric"));
                    }
                }
            }
            "sw_g_harl" => {
                if item == Some("cooked_ledger") {
                    fx.extend(self.guild_takes_ledger(ctx));
                } else if prompt_low.contains("brannoc")
                    && contains_any(&prompt_low, &["raid", "break", "storm", "plan", "tonight", "shed"])
                    && Self::not_hostile(ctx)
                    && !self.flags.contains("harl_told_raid")
                {
                    self.flags.insert("harl_told_raid".into());
                    fx.push(StoryEffect::Silver { amount: 8, by: ctx.npc_id.clone() });
                    if ctx.within_earshot.iter().any(|e| e == "sw_m_osric") {
                        self.learn("sw_m_osric", "Brannoc's dockers plan to break into the bonded shed tonight.");
                        fx.extend(self.guild_seals_curfew(t, "Harl passed Brannoc's raid plan to Osric"));
                    } else {
                        fx.extend(self.enter_branch("guild_enforcer", t, "Kael sold Brannoc's raid plan to Harl"));
                        fx.push(StoryEffect::Journal {
                            title: "A Watchman's Purse".into(),
                            text: "Harl pocketed the tip and slipped you 8 silver. Osric will want to hear it from your own mouth.".into(),
                        });
                    }
                }
            }
            "sw_g_corwen" => {
                let bribed = ctx.cmd == "accept_bribe"
                    || (ctx.cmd == "unlock_door"
                        && contains_any(&prompt_low, &["silver", "coin", "bribe", "blind eye", "pay"]));
                if bribed
                    && !ctx.within_earshot.iter().any(|e| e == "sw_g_ysolde")
                    && !self.flags.contains("corwen_bought")
                {
                    self.flags.insert("corwen_bought".into());
                    if self.branch.is_none() {
                        fx.extend(self.enter_branch("smugglers_cove", t, "Corwen took Kael's silver behind Ysolde's back"));
                    }
                    fx.push(StoryEffect::Journal {
                        title: "A Gate Watchman Bought".into(),
                        text: "Corwen pocketed your silver well out of Ysolde's hearing. Magda's runners trust whoever Corwen trusts.".into(),
                    });
                }
            }
            "sw_m_osric" => {
                if item == Some("cooked_ledger") {
                    fx.extend(self.guild_takes_ledger(ctx));
                } else if prompt_low.contains("brannoc")
                    && contains_any(&prompt_low, &["raid", "break", "storm", "plan", "tonight", "shed"])
                    && Self::not_hostile(ctx)
                    && !self.has_ending("guild_enforcer")
                {
                    fx.extend(self.guild_seals_curfew(t, "Kael snitched Brannoc's raid plan to Osric"));
                }
            }
            "sw_m_liesel" => {
                if self.flags.contains("ledger_with_liesel") && !ctx.player_items.contains("cooked_ledger") {
                    let on_topic = contains_any(&topic, &["ledger", "tall", "osric", "proof", "hoard", "books", "cooked"])
                        || matches!(ctx.cmd.as_str(), "give_reward" | "offer_favor");
                    if on_topic {
                        if ctx.within_earshot.iter().any(|e| e == "sw_m_osric") {
                            if self.flags.insert("liesel_silenced".into()) {
                                fx.push(StoryEffect::Journal {
                                    title: "Eyes on Osric".into(),
                                    text: "Liesel's gaze flicked to Osric Fenn and she clammed up. She will not speak of tallies where he can hear.".into(),
                                });
                            }
                        } else if Self::trusting(ctx) {
                            self.flags.remove("ledger_with_liesel");
                            self.flags.insert("liesel_gave_ledger".into());
                            self.flags.insert("ledger_with_kael".into());
                            fx.push(StoryEffect::GivePlayerItem { item_id: "cooked_ledger".into(), by: ctx.npc_id.clone() });
                            fx.push(StoryEffect::Journal {
                                title: "Liesel's Ledger".into(),
                                text: "Out of Osric's hearing, Liesel pressed her cooked-tally ledger into your hands. Sergeant Ysolde is the one person who might act on it - or Osric would pay to bury it.".into(),
                            });
                            fx.extend(self.enter_branch("watch_reckoning", t, "Liesel trusted Kael with her ledger"));
                        }
                    }
                }
            }
            "sw_c_brannoc" => {
                if !self.has_ending("dockers_reckoning")
                    && Self::not_hostile(ctx)
                    && ctx.grudge < 0.45
                    && !refusal_match(&ctx.say)
                {
                    if item == Some("bonded_grain_sack") {
                        if mode == "give" {
                            fx.push(StoryEffect::TakePlayerItem {
                                item_id: "bonded_grain_sack".into(),
                                to: ctx.npc_id.clone(),
                            });
                        }
                        fx.extend(self.dockers_march(t, "Kael brought the hoarded barley to Brannoc"));
                    } else if prompt_low.contains("eamon")
                        && contains_any(&prompt_low, &["inform", "snitch", "rat", "gossip", "spy", "watch"])
                    {
                        self.flags.insert("eamon_exposed".into());
                        self.learn("sw_c_brannoc", "Eamon the lamplighter sells docker gossip to the Watch.");
                        fx.extend(self.dockers_march(t, "Kael exposed Eamon the informer to Brannoc"));
                    } else if self.flags.contains("nessa_fed")
                        && (self.flags.contains("brannoc_heard_grain")
                            || contains_any(&prompt_low, &["nessa", "grain", "barley", "sack", "fed", "feed", "bread"]))
                    {
                        self.learn("sw_c_brannoc", "Kael fed Nessa's children with Guild barley.");
                        fx.extend(self.dockers_march(t, "Brannoc learned Kael fed Nessa's family"));
                    }
                }
            }
            "sw_c_nessa" => {
                if item == Some("bonded_grain_sack")
                    && mode == "give"
                    && !self.flags.contains("nessa_fed")
                    && !ctx.hostile
                    && !ctx.downed
                {
                    self.flags.insert("nessa_fed".into());
                    fx.push(StoryEffect::TakePlayerItem {
                        item_id: "bonded_grain_sack".into(),
                        to: ctx.npc_id.clone(),
                    });
                    fx.push(StoryEffect::Journal {
                        title: "Bread for Nessa".into(),
                        text: "Nessa wept over the barley sack. Her children will eat tonight - and the ration line will hear who brought it.".into(),
                    });
                    fx.extend(self.enter_branch("dockers_reckoning", t, "Kael fed Nessa's family"));
                    if ctx.within_earshot.iter().any(|e| e == "sw_c_brannoc") {
                        self.flags.insert("brannoc_heard_grain".into());
                        self.learn("sw_c_brannoc", "Kael fed Nessa's children with Guild barley.");
                        fx.extend(self.dockers_march(t, "Brannoc overheard Nessa thank Kael for the barley"));
                    }
                }
            }
            "sw_c_magda" => {
                if !self.has_ending("smugglers_cove") && Self::not_hostile(ctx) && ctx.grudge < 0.45 {
                    if item == Some("smuggler_manifest") {
                        self.flags.insert("smuggler_pact".into());
                        fx.push(StoryEffect::TakePlayerItem {
                            item_id: "smuggler_manifest".into(),
                            to: ctx.npc_id.clone(),
                        });
                        fx.push(StoryEffect::Silver { amount: 12, by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::GivePlayerItem { item_id: "guild_wharf_pass".into(), by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::Journal {
                            title: "Crowned a Courier".into(),
                            text: "Magda tucked the manifest back into her eel barrel and counted out twelve silver. \"Corwen's writs and my runners - you carry for us now.\"".into(),
                        });
                        fx.extend(self.unlock_ending("smugglers_cove", t, "Kael returned the manifest and joined Magda's runners"));
                    } else if contains_any(&prompt_low, &["pact", "courier", "runner", "crate", "work for", "join", "deal", "smuggl"])
                        && Self::trusting(ctx)
                        && (self.flags.contains("corwen_bought") || self.flags.contains("found_smuggler_manifest"))
                    {
                        self.flags.insert("smuggler_pact".into());
                        fx.push(StoryEffect::Silver { amount: 12, by: ctx.npc_id.clone() });
                        fx.push(StoryEffect::Journal {
                            title: "A Shadow Pact".into(),
                            text: "Magda weighed you up behind her eel barrels and agreed: you run the pier for her now.".into(),
                        });
                        fx.extend(self.unlock_ending("smugglers_cove", t, "Magda struck a shadow pact with Kael"));
                    }
                }
            }
            _ => {}
        }

        if item.is_some() && (!fx.is_empty() || !ctx.say.is_empty()) {
            self.presented.remove(&ctx.npc_id);
        }
        fx
    }

    pub fn on_world_flag(&mut self, flag: &str, t: i64) -> Vec<StoryEffect> {
        if !self.flags.insert(flag.to_string()) {
            return Vec::new();
        }
        if flag == "found_smuggler_manifest" && self.branch.is_none() {
            return self.enter_branch("smugglers_cove", t, "Kael found the eastern-pier manifest");
        }
        Vec::new()
    }

    pub fn on_npc_downed(&mut self, nid: &str, t: i64, is_guard: bool) -> Vec<StoryEffect> {
        if is_guard {
            self.guards_downed.insert(nid.to_string());
        } else {
            self.locals_downed.insert(nid.to_string());
        }
        let mut fx = Vec::new();
        if !self.flags.contains("martial_curfew")
            && (self.guards_downed.len() >= 2 || self.locals_downed.len() >= 3)
        {
            self.flags.insert("martial_curfew".into());
            self.crackdown_start_tick = Some(t);
            fx.extend(self.enter_branch("martial_curfew", t, "Kael left Watchmen / locals bleeding on the cobbles"));
            fx.push(StoryEffect::SetBeat { beat: "dusk_curfew".into() });
            fx.push(StoryEffect::CurfewBell);
            fx.push(StoryEffect::Hostile {
                npc_ids: GUARD_IDS.iter().map(|s| s.to_string()).collect(),
                reason: "martial_curfew".into(),
            });
            fx.push(StoryEffect::ShutterStalls {
                npc_ids: MERCHANT_IDS.iter().map(|s| s.to_string()).collect(),
            });
            fx.push(StoryEffect::Journal {
                title: "The Bell Tolls for Blood".into(),
                text: "The curfew bell hammers from the lantern-post. The Watch draws steel and hunts your last known position; every stall on the plaza slams shut.".into(),
            });
        }
        if self.flags.contains("martial_curfew") && nid == "sw_g_ysolde" && !self.has_ending("martial_curfew") {
            fx.extend(self.unlock_ending("martial_curfew", t, "Ysolde fell on the cobbles"));
        }
        fx
    }

    pub fn tick(&mut self, t: i64, player_downed: bool) -> Vec<StoryEffect> {
        let Some(start) = self.crackdown_start_tick else {
            return Vec::new();
        };
        if self.has_ending("martial_curfew") {
            return Vec::new();
        }
        if player_downed {
            self.crackdown_start_tick = Some(t);
            return Vec::new();
        }
        if t - start >= CRACKDOWN_SURVIVE_TICKS {
            return self.unlock_ending("martial_curfew", t, "Kael survived the Watch's crackdown");
        }
        Vec::new()
    }

    pub fn objectives(&self, player_items: &HashSet<String>) -> Vec<String> {
        let mut out = Vec::new();
        if self.flags.contains("ledger_with_liesel") {
            out.push("Earn Liesel Brand's trust - away from Osric's ears - and learn what she knows.".into());
        }
        if player_items.contains("cooked_ledger") {
            out.push("Decide who gets Liesel's ledger: Sergeant Ysolde... or Osric Fenn.".into());
        }
        if player_items.contains("bonded_grain_sack") {
            out.push("Bring the hoarded barley to Nessa Quill or Brannoc Tull.".into());
        } else if !self.flags.contains("inspected_grain_hoard") {
            out.push("Find a way into the Bonded Grain Shed (a keyholder, a bribe - or a key).".into());
        }
        if player_items.contains("smuggler_manifest") {
            out.push("Show the manifest to Ysolde in private - or return it to Magda.".into());
        } else if !self.flags.contains("found_smuggler_manifest") {
            out.push("Search the eastern pier after dusk.".into());
        }
        if self.crackdown_start_tick.is_some() && !self.has_ending("martial_curfew") {
            out.push("Survive the Watch's crackdown.".into());
        }
        out.truncate(4);
        out
    }

    pub fn latest_ending_wire(&self) -> Value {
        let Some(e) = self.endings.last() else {
            return Value::Null;
        };
        json!({
            "id": e.id,
            "title": e.title,
            "epilogue": ending_epilogue(&e.id),
            "branch": e.id,
            "decided_by": ending_deciders(&e.id),
        })
    }

    pub fn to_wire(&self, player_items: &HashSet<String>, factions: Value) -> Value {
        let b = self.branch.as_deref().unwrap_or("");
        let mut flags: Vec<&String> = self.flags.iter().collect();
        flags.sort();
        json!({
            "act": self.act,
            "act_title": act_title(self.act),
            "branch": self.branch,
            "branch_title": branch_title(b),
            "summary": branch_summary(b),
            "factions": factions,
            "branches_entered": self.branches_entered,
            "endings": self.endings.iter().map(|e| json!({"id": e.id, "title": e.title, "tick": e.tick, "why": e.why})).collect::<Vec<_>>(),
            "ending": self.latest_ending_wire(),
            "flags": flags,
            "objectives": self.objectives(player_items),
            "guards_downed": self.guards_downed.len(),
            "locals_downed": self.locals_downed.len(),
        })
    }
}
