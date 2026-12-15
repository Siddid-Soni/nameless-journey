//! Ambient NPC-to-NPC social director (17 pair talks, 16 bark pools, Sorcha's live hour call)
//! and harbor world-event director (8 emergent encounters).

use crate::game::combat::CombatSystem;
use crate::game::law_and_social::LawSystem;
use crate::game::living_world::{LivingWorldDirector, NpcOverride, PRIO_EVENT, PRIO_SOCIAL};
use crate::game::navigation::HarborNavGrid;
use crate::game::world_builder::CAST_ORDER;
use crate::sim::canon::CharacterCard;
use crate::sim::types::{crc32_str, dist2d};
use crate::sim::world::World;
use serde_json::{Value, json};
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

pub fn hour_call(minutes: f64, beat: &str, k: usize) -> String {
    const HOURS: [&str; 12] = [
        "twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    ];
    let m = ((minutes / 15.0).round() as i32) * 15;
    let h = ((m / 60).rem_euclid(12)) as usize;
    let q = m.rem_euclid(60);
    let cur = HOURS[h];
    let nxt = HOURS[(h + 1) % 12];
    let mut cap = cur.chars();
    let cur_cap = match cap.next() {
        Some(c) => format!("{}{}", c.to_ascii_uppercase(), cap.as_str()),
        None => cur.to_string(),
    };
    let when = match q {
        0 => format!("{cur_cap} o'clock"),
        15 => format!("Quarter past {cur}"),
        30 => format!("Half past {cur}"),
        _ => format!("Quarter to {nxt}"),
    };
    let tail = match beat {
        "dusk_curfew" | "police_cordon" => {
            if k % 2 == 0 { "Curfew's rung! Inside or home!" } else { "Bell's gone, loves! Home!" }
        }
        "rain" => {
            if k % 2 == 0 { "Hot stout by the fire!" } else { "Out of the squall, all of you!" }
        }
        "strike_march" => {
            if k % 2 == 0 { "Shutters soon! Mind the march!" } else { "And the dockers are marching!" }
        }
        _ => match k % 3 {
            0 => "Ale's on!",
            1 => "Hot stout at the Tarred Lantern!",
            _ => "Shutters before the bell!",
        },
    };
    format!("{when} on the harbor! {tail}")
}

#[derive(Clone, Copy)]
struct PairSpec {
    a: &'static str,
    b: &'static str,
    tone: &'static str,
    secret_from: &'static [&'static str],
    cover: &'static str,
    lines: &'static [(&'static str, &'static str)],
}

const PAIR_TALKS: &[PairSpec] = &[
    PairSpec {
        a: "sw_m_hesk", b: "sw_m_wenna", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "Oven's sulking again. Three loaves for a herring?"),
            ("b", "Three soft ones, love, and don't tell the Guild I'm trading on credit."),
            ("a", "Never on credit. ...Fine. Credit."),
            ("b", "Ha! That's my Hesk."),
        ],
    },
    PairSpec {
        a: "sw_m_wenna", b: "sw_c_nessa", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "How're the little ones, love?"),
            ("b", "Hungry—sorry—they're always hungry. Pip asked if fish grow on the shed roof."),
            ("a", "Tell Pip the Guild's sitting on it. Here, wrap this in your shawl."),
        ],
    },
    PairSpec {
        a: "sw_c_nessa", b: "sw_c_brannoc", tone: "whisper",
        secret_from: &["sw_g_ysolde", "sw_g_pell"],
        cover: "Nothing, Watchman. Talking about the weather.",
        lines: &[
            ("a", "Brannoc—sorry—the Watch counted sacks again this morning."),
            ("b", "Let them count. We know what's ours."),
            ("a", "My children can't eat 'ours', Brannoc."),
            ("b", "Then we'll feed them. All of us. *spits*"),
        ],
    },
    PairSpec {
        a: "sw_c_aldo", b: "sw_c_sorcha", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("b", "Quarter past the hour, Aldo! Same ale?"),
            ("a", "Same ale, same storm, same fools on the yardarm."),
            ("b", "Tell it quick—I've a porch to sweep before the bell."),
        ],
    },
    PairSpec {
        a: "sw_c_aldo", b: "sw_m_hesk", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "Any burnt ends for an old hand, Hesk?"),
            ("b", "Oven owes you two. Here."),
            ("a", "Bless you. Black as a ship's hull, just how I like 'em."),
        ],
    },
    PairSpec {
        a: "sw_g_pell", b: "sw_g_ysolde", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "Quiet on the quay, Sergeant. By the law—sorry—quiet as the law allows."),
            ("b", "Quiet's when you look harder. Understood?"),
            ("a", "Yes, Sergeant. Harder. Looking harder now."),
        ],
    },
    PairSpec {
        a: "sw_g_corwen", b: "sw_c_magda", tone: "whisper",
        secret_from: &["sw_g_ysolde", "sw_g_pell"],
        cover: "Move along, eel-wife. Fees are posted.",
        lines: &[
            ("b", "Gossip says Una's grandson runs the late tide now."),
            ("a", "Three writs, nine silver. The fee is the fee."),
            ("b", "Croak, croak. You'll have it by the second bell."),
        ],
    },
    PairSpec {
        a: "sw_m_bram", b: "sw_c_magda", tone: "whisper",
        secret_from: &["sw_g_ysolde", "sw_g_pell", "sw_g_harl"],
        cover: "*shrug* Weather's turning, that's all we said.",
        lines: &[
            ("b", "Two crates by the barrels tonight. Corwen's paid."),
            ("a", "Mm. Water's choppy, though. *shrug*"),
            ("b", "Choppy water keeps the Watch indoors, dearie."),
        ],
    },
    PairSpec {
        a: "sw_m_osric", b: "sw_g_harl", tone: "whisper",
        secret_from: &["sw_g_ysolde"],
        cover: "Just checking the damp on these crates, Sergeant!",
        lines: &[
            ("a", "Seventh day, Watchman. The usual weight."),
            ("b", "Eh? Same weight with barley at twelve a sack?"),
            ("a", "Everything has a price. Yours hasn't changed."),
        ],
    },
    PairSpec {
        a: "sw_c_eamon", b: "sw_g_corwen", tone: "whisper",
        secret_from: &["sw_c_brannoc", "sw_c_aldo"],
        cover: "*whistles* Lovely evening for lanterns, Watchman.",
        lines: &[
            ("a", "*whistles* Evening, Watchman. A morsel of news, for a morsel of soup?"),
            ("b", "Fee first. Then soup."),
            ("a", "Most correct. Tull's crew keeps staring at your gate. *whistles*"),
        ],
    },
    PairSpec {
        a: "sw_c_una", b: "sw_c_magda", tone: "heated", secret_from: &[], cover: "",
        lines: &[
            ("a", "Those are my nets on your barrels, Orrin's girl."),
            ("b", "Your nets? Ask Wenna whose nets those were in her mother's day."),
            ("a", "A thief's tongue tangles its own line."),
            ("b", "Croak all you like, old woman."),
        ],
    },
    PairSpec {
        a: "sw_g_corwen", b: "sw_g_pell", tone: "heated", secret_from: &[], cover: "",
        lines: &[
            ("b", "You left the gate again, Corwen. By the law the post is—sorry—"),
            ("a", "The post fee is mine to mind, rookie."),
            ("b", "Post fee? That's not in the law at all!"),
        ],
    },
    PairSpec {
        a: "sw_g_harl", b: "sw_g_ysolde", tone: "heated", secret_from: &[], cover: "",
        lines: &[
            ("b", "Watchman. On your feet."),
            ("a", "Eh? With these knees, Sergeant?"),
            ("b", "Knees or not. Patrol. Understood?"),
        ],
    },
    PairSpec {
        a: "sw_c_sorcha", b: "sw_g_corwen", tone: "heated", secret_from: &[], cover: "",
        lines: &[
            ("a", "Half past six, Corwen, and no writ needed till the bell!"),
            ("b", "Writs are cheaper before the bell. Fees, not favors."),
            ("a", "Your fees fed half my cellar last week!"),
        ],
    },
    PairSpec {
        a: "sw_c_brannoc", b: "sw_c_aldo", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "We'll need your arm tonight, Aldo."),
            ("b", "My arm's rope and rust, boy. But it's yours."),
            ("a", "That's us, then. *spits*"),
        ],
    },
    PairSpec {
        a: "sw_c_una", b: "sw_m_wenna", tone: "casual", secret_from: &[], cover: "",
        lines: &[
            ("a", "Red sky, Thorne's girl. Squall before the bell."),
            ("b", "Then I'd best sell faster, Una love!"),
            ("a", "A quick fish fetches no price in a gale."),
        ],
    },
    PairSpec {
        a: "sw_m_liesel", b: "sw_g_ysolde", tone: "whisper",
        secret_from: &["sw_m_osric"],
        cover: "I— the sums, Sergeant. Ration sums. Nothing else.",
        lines: &[
            ("a", "Sergeant—forty-two sacks in, nineteen out. That leaves twenty-three, not twelve."),
            ("b", "Meaning?"),
            ("a", "Meaning nothing. Yet. I— the sums, Sergeant. Only sums."),
        ],
    },
];

pub fn bark_line(nid: &str, beat: &str, minutes: f64, k: usize) -> String {
    if nid == "sw_c_sorcha" {
        return hour_call(minutes, beat, k);
    }
    let pool: &[&str] = match (nid, beat) {
        ("sw_m_hesk", "rain") => &["Oven's drowning. Loaves half price.", "Squall's in. Buy now or eat paste."],
        ("sw_m_hesk", "dusk_curfew") => &["Shutters down. Oven's sleeping."],
        ("sw_m_hesk", "strike_march") => &["Keep away from my oven, all of you."],
        ("sw_m_hesk", _) => &["Warm loaves! Last of the barley.", "Bread. Four silver. Oven's tired.", "Barley loaf, still warm. Mind the ration chit."],

        ("sw_m_wenna", "rain") => &["Herring's swimming home in this rain, love!"],
        ("sw_m_wenna", "dusk_curfew") => &["That's the bell, loves. Wenna's shut."],
        ("sw_m_wenna", "strike_march") => &["Go on, Brannoc! Show the Guild some teeth!"],
        ("sw_m_wenna", _) => &["Smoked herring! Dawn tide, love, three silver!", "Pickled eels! Pepper and brine, love!", "Last of the catch before it turns, loves!"],

        ("sw_m_bram", "rain") => &["Told you. Weather on the water. *shrug*"],
        ("sw_m_bram", _) => &["Tarred rope... five silver. *shrug*", "Wind's backing west. Mm.", "Lantern oil. For curfew nights. *shrug*"],

        ("sw_m_osric", "strike_march") => &["Stand back from the counter! The Guild has lawyers!"],
        ("sw_m_osric", _) => &["Bonded barley, sealed and stamped—twelve silver the sack.", "Writs at ten, chits at four. Prices are posted, friends.", "The Guild provides. At a fair market rate."],

        ("sw_m_liesel", _) => &["Forty-two, minus nineteen... that's twenty-three. Not twelve.", "Somebody's carried a one wrong. Somebody always does."],

        ("sw_g_ysolde", "dusk_curfew") => &["Bell's rung. Home.", "Quays clear. Now."],
        ("sw_g_ysolde", "strike_march") => &["Hold the line. No one passes."],
        ("sw_g_ysolde", _) => &["Writs out. Keep moving.", "Clear the gate.", "No loitering by the shed."],

        ("sw_g_harl", "rain") => &["Eh? Rain and knees. Who planned this?"],
        ("sw_g_harl", _) => &["Eh? Anyone seen my stool?", "These knees, eh? Who patrols on knees like these?", "Quiet tonight, eh? Quiet's good for knees."],

        ("sw_g_pell", "dusk_curfew") => &["Curfew's in force! By the law! Please go home!"],
        ("sw_g_pell", _) => &["Quays clear at the bell! By the law! ...Sorry.", "No assembly over three persons—sorry, that's the law.", "Evening! Lovely evening! Curfew's at seven, by the law!"],

        ("sw_g_corwen", "dusk_curfew") => &["After the bell, writs cost double."],
        ("sw_g_corwen", _) => &["Writ fee is four. Gate fee is... negotiable.", "Fees are posted."],

        ("sw_c_brannoc", "strike_march") => &["Open the shed! Open it!", "We march for the ration line!"],
        ("sw_c_brannoc", _) => &["Hook-gang! To me. We eat tonight or nobody does.", "Twelve a sack. Twelve. We see you, Fenn. *spits*"],

        ("sw_c_nessa", "dusk_curfew") => &["Sorry—sorry—I'm going, I'm going home!"],
        ("sw_c_nessa", _) => &["Sorry—is this the line for chits? My two are waiting.", "Just one loaf. Sorry. Just one."],

        ("sw_c_aldo", "strike_march") => &["Heave, lads! Heave!"],
        ("sw_c_aldo", _) => &["In my day the barley came by the boatload!", "Storm off Kestrel Point, I tell you—", "Heave to and listen, youngsters!"],

        ("sw_c_eamon", _) => &["*whistles* Lanterns lit, good folk. All very correct.", "Mind the wick, mind the wick. *whistles*"],
        ("sw_c_magda", _) => &["Eels! Ask Bram why his barrels clank.", "Fresh eels—croak—fresh-ish."],

        ("sw_c_una", "rain") => &["Told you all. The sea keeps its word."],
        ("sw_c_una", "dusk_curfew") => &["Home, all of you. The bell does not repeat itself."],
        ("sw_c_una", _) => &["Red sky at dusk, the bell rings early.", "A torn net catches nothing but the tide, Thorne's girl."],

        _ => &["Quiet tide tonight."],
    };
    pool[k % pool.len()].to_string()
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

#[derive(Debug, Clone)]
pub struct NpcSocialDirector {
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

impl Default for NpcSocialDirector {
    fn default() -> Self {
        Self {
            convos: Vec::new(),
            pair_cool: HashMap::new(),
            npc_cool: HashMap::new(),
            bark_cool: HashMap::new(),
            bark_rot: HashMap::new(),
            next_convo_tick: 75,
            next_bark_tick: 120,
            overheard: HashMap::new(),
            emitted_lines: Vec::new(),
        }
    }
}

impl NpcSocialDirector {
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
            let p = &PAIR_TALKS[c.pair_idx];
            p.a == nid || p.b == nid
        })
    }

    pub fn on_player_engaged(&mut self, nid: &str, living: &mut LivingWorldDirector) {
        let mut to_clear = Vec::new();
        self.convos.retain(|c| {
            let p = &PAIR_TALKS[c.pair_idx];
            if p.a == nid || p.b == nid {
                to_clear.push((p.a, p.b, c.owner.clone()));
                false
            } else {
                true
            }
        });
        for (a, b, ow) in to_clear {
            living.clear_override(a, &ow);
            living.clear_override(b, &ow);
        }
    }

    pub fn update(
        &mut self,
        world: &World,
        nav: &HarborNavGrid,
        cards: &HashMap<String, CharacterCard>,
        combat: &CombatSystem,
        law: &LawSystem,
        living: &mut LivingWorldDirector,
        events_busy: &[String],
    ) {
        let t = world.tick;
        let p_pos = world.bodies["player"].pos();

        let mut i = 0;
        while i < self.convos.len() {
            let pair = &PAIR_TALKS[self.convos[i].pair_idx];
            let a = pair.a;
            let b = pair.b;
            let pa = world.bodies[a].pos();
            let pb = world.bodies[b].pos();
            let abort = (!living.available(a, t, combat, law)
                && living.active_override(a, t).is_none_or(|o| o.owner != self.convos[i].owner))
                || (!living.available(b, t, combat, law)
                    && living.active_override(b, t).is_none_or(|o| o.owner != self.convos[i].owner))
                || dist2d(pa, p_pos).min(dist2d(pb, p_pos)) < 1.4;
            if abort {
                let c = self.convos.remove(i);
                living.clear_override(a, &c.owner);
                living.clear_override(b, &c.owner);
                self.npc_cool.insert(a.into(), t + 660);
                self.npc_cool.insert(b.into(), t + 660);
                self.pair_cool.insert(c.pair_idx, t + 1125);
                continue;
            }
            if !pair.secret_from.is_empty() && t % 6 == 0 {
                let spotted = pair.secret_from.iter().any(|&obs| {
                    !combat.is_npc_down(obs)
                        && world.bodies.get(obs).is_some_and(|ob| {
                            dist2d(ob.pos(), pa) <= 5.5 || dist2d(ob.pos(), pb) <= 5.5
                        })
                });
                if spotted {
                    if self.convos[i].phase == "talk" && !pair.cover.is_empty() {
                        self.push_line(a, pair.cover.to_string(), "bark", None, None, false, world, combat);
                    }
                    let c = self.convos.remove(i);
                    living.clear_override(a, &c.owner);
                    living.clear_override(b, &c.owner);
                    self.pair_cool.insert(c.pair_idx, t + 1125);
                    continue;
                }
            }

            let phase = self.convos[i].phase;
            if phase == "approach" {
                let arrived = dist2d(pa, pb) <= 1.9
                    || (dist2d(pa, self.convos[i].qa) <= 0.55 && dist2d(pb, self.convos[i].qb) <= 0.55);
                if arrived {
                    self.convos[i].phase = "talk";
                    self.convos[i].next_tick = t + 10;
                } else if t - self.convos[i].start_tick > 270 {
                    if dist2d(pa, pb) <= 3.0 {
                        self.convos[i].phase = "talk";
                        self.convos[i].next_tick = t;
                    } else {
                        let c = self.convos.remove(i);
                        living.clear_override(a, &c.owner);
                        living.clear_override(b, &c.owner);
                        self.pair_cool.insert(c.pair_idx, t + 1125);
                        continue;
                    }
                }
            } else if phase == "talk" {
                if t >= self.convos[i].next_tick {
                    let idx = self.convos[i].line_idx;
                    if idx < pair.lines.len() {
                        let (who, text) = pair.lines[idx];
                        let (spk, lst) = if who == "a" { (a, b) } else { (b, a) };
                        self.push_line(
                            spk,
                            text.to_string(),
                            pair.tone,
                            Some(lst.into()),
                            None,
                            pair.tone == "heated",
                            world,
                            combat,
                        );
                        self.convos[i].line_idx += 1;
                        self.convos[i].next_tick = t + 96;
                    }
                    if self.convos[i].line_idx >= pair.lines.len() {
                        self.convos[i].phase = "closing";
                        self.convos[i].end_tick = t + 70;
                    }
                }
            } else if t >= self.convos[i].end_tick {
                let c = self.convos.remove(i);
                living.clear_override(a, &c.owner);
                living.clear_override(b, &c.owner);
                self.npc_cool.insert(a.into(), t + 660);
                self.npc_cool.insert(b.into(), t + 660);
                self.pair_cool.insert(c.pair_idx, t + 2250);
                continue;
            }
            i += 1;
        }

        if t >= self.next_convo_tick && self.convos.len() < 2 && t % 15 == 0 {
            let n = PAIR_TALKS.len();
            let off = ((t / 15) as usize) % n;
            let mut started = false;
            for k in 0..n {
                let idx = (off + k) % n;
                let pair = &PAIR_TALKS[idx];
                if self.pair_cool.get(&idx).is_some_and(|&c| t < c)
                    || self.npc_cool.get(pair.a).is_some_and(|&c| t < c)
                    || self.npc_cool.get(pair.b).is_some_and(|&c| t < c)
                {
                    continue;
                }
                if self.in_convo(pair.a)
                    || self.in_convo(pair.b)
                    || events_busy.iter().any(|x| x == pair.a || x == pair.b)
                    || !living.available(pair.a, t, combat, law)
                    || !living.available(pair.b, t, combat, law)
                {
                    continue;
                }
                let pa = world.bodies[pair.a].pos();
                let pb = world.bodies[pair.b].pos();
                if dist2d(pa, pb) > 7.0 || dist2d(pa, p_pos) < 2.4 || dist2d(pb, p_pos) < 2.4 {
                    continue;
                }
                let spotted = pair.secret_from.iter().any(|&obs| {
                    !combat.is_npc_down(obs)
                        && world.bodies.get(obs).is_some_and(|ob| {
                            dist2d(ob.pos(), pa) <= 5.5 || dist2d(ob.pos(), pb) <= 5.5
                        })
                });
                if spotted {
                    continue;
                }
                let (qa, qb) = if dist2d(pa, pb) <= 1.9 {
                    (pa, pb)
                } else {
                    let mid = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
                    let d = dist2d(pa, pb).max(1e-4);
                    let ux = (pa[0] - pb[0]) / d;
                    let uy = (pa[1] - pb[1]) / d;
                    (
                        nav.nearest_walkable([mid[0] + 0.7 * ux, mid[1] + 0.7 * uy]),
                        nav.nearest_walkable([mid[0] - 0.7 * ux, mid[1] - 0.7 * uy]),
                    )
                };
                let (st, md, verb) = match pair.tone {
                    "whisper" => ("whispering", "scheming", "Whispering with"),
                    "heated" => ("arguing", "angry", "Arguing with"),
                    _ => ("chatting", "warm", "Chatting with"),
                };
                let owner = format!("social:{}+{}", pair.a, pair.b);
                let na = cards.get(pair.a).map(|c| c.first_name()).unwrap_or(pair.a);
                let nb = cards.get(pair.b).map(|c| c.first_name()).unwrap_or(pair.b);
                living.set_override(
                    pair.a,
                    NpcOverride {
                        owner: owner.clone(),
                        prio: PRIO_SOCIAL,
                        pos: qa,
                        label: format!("{verb} {nb}"),
                        state: st.into(),
                        mood: md.into(),
                        partner_id: Some(pair.b.into()),
                        until_tick: t + 900,
                    },
                );
                living.set_override(
                    pair.b,
                    NpcOverride {
                        owner: owner.clone(),
                        prio: PRIO_SOCIAL,
                        pos: qb,
                        label: format!("{verb} {na}"),
                        state: st.into(),
                        mood: md.into(),
                        partner_id: Some(pair.a.into()),
                        until_tick: t + 900,
                    },
                );
                self.convos.push(ActiveConvo {
                    pair_idx: idx,
                    owner,
                    qa,
                    qb,
                    phase: "approach",
                    line_idx: 0,
                    start_tick: t,
                    next_tick: t + 10,
                    end_tick: t + 600,
                });
                started = true;
                break;
            }
            self.next_convo_tick = t + if started { 300 } else { 45 };
        }

        if t >= self.next_bark_tick {
            let mut cands: Vec<(u32, &str)> = Vec::new();
            for &nid in &CAST_ORDER {
                if self.bark_cool.get(nid).is_some_and(|&c| t < c)
                    || self.in_convo(nid)
                    || events_busy.iter().any(|x| x == nid)
                    || !living.available(nid, t, combat, law)
                {
                    continue;
                }
                let d = dist2d(world.bodies[nid].pos(), p_pos);
                if (2.4..=11.0).contains(&d) {
                    cands.push((crc32_str(&format!("{nid}|{}", t / 30)) % 1000, nid));
                }
            }
            cands.sort_by_key(|x| x.0);
            if let Some(&(_, nid)) = cands.first() {
                let k = *self.bark_rot.entry(nid.to_string()).or_insert(0);
                self.bark_rot.insert(nid.to_string(), k + 1);
                let line = bark_line(nid, &world.beat, living.clock.minutes, k);
                self.bark_cool.insert(nid.to_string(), t + 840);
                self.push_line(nid, line, "bark", None, None, false, world, combat);
                self.next_bark_tick = t + 210 + (crc32_str(&format!("bark|{t}")) % 90) as i64;
            } else {
                self.next_bark_tick = t + 60;
            }
        }
    }

    pub fn push_line(
        &mut self,
        nid: &str,
        text: String,
        tone: &str,
        partner_id: Option<String>,
        event_id: Option<String>,
        loud: bool,
        world: &World,
        combat: &CombatSystem,
    ) {
        let r = overhear_radius(tone);
        if let Some(sb) = world.bodies.get(nid) {
            for &other in &CAST_ORDER {
                if other == nid || partner_id.as_deref() == Some(other) || combat.is_npc_down(other) {
                    continue;
                }
                if let Some(ob) = world.bodies.get(other) {
                    if dist2d(ob.pos(), sb.pos()) <= r {
                        let q = self.overheard.entry(other.to_string()).or_default();
                        q.push_back((world.tick, nid.to_string(), text.clone()));
                        while q.len() > 3 {
                            q.pop_front();
                        }
                    }
                }
            }
        }
        self.emitted_lines.push(AmbientLine {
            npc_id: nid.to_string(),
            text,
            tone: tone.to_string(),
            partner_id,
            event_id,
            loud,
        });
    }

    pub fn l3_lines(&self, nid: &str, t: i64, cards: &HashMap<String, CharacterCard>) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(q) = self.overheard.get(nid) {
            if let Some((tk, sp, txt)) = q.back() {
                if t - *tk <= 1350 {
                    let name = cards.get(sp).map(|c| c.first_name()).unwrap_or(sp.as_str());
                    let clipped: String = txt.chars().take(70).collect();
                    out.push(format!("You overheard {name}: \"{clipped}\""));
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct EventDef {
    id: &'static str,
    title: &'static str,
    pos: [f64; 2],
    participants: &'static [&'static str],
    tone: &'static str,
    summary: &'static str,
    lines: &'static [(&'static str, &'static str)],
    lead_title: Option<&'static str>,
    lead_text: Option<&'static str>,
}

const HARBOR_EVENTS: &[EventDef] = &[
    EventDef {
        id: "ration_flareup",
        title: "Ration Line Flare-Up",
        pos: [10.4, 10.7],
        participants: &["sw_c_brannoc", "sw_m_osric", "sw_c_nessa"],
        tone: "heated",
        summary: "Brannoc confronts Osric Fenn in front of the hungry ration line.",
        lines: &[
            ("sw_c_brannoc", "Twelve silver a sack while children chew salt-crust, Fenn?!"),
            ("sw_m_osric", "Market rate, Tull. Take your shouting off the Guild's cobbles."),
            ("sw_c_nessa", "Please—we just need one loaf for tonight—"),
            ("sw_c_brannoc", "We know what's behind that iron shed gate, Factor. And we won't forget."),
        ],
        lead_title: Some("Hoarded Barley at the Shed"),
        lead_text: Some("Brannoc publicly accused Osric Fenn of hoarding barley inside the locked Bonded Grain Shed."),
    },
    EventDef {
        id: "silver_handoff",
        title: "Quiet Silver at the Counter",
        pos: [14.6, 11.4],
        participants: &["sw_m_osric", "sw_g_harl"],
        tone: "whisper",
        summary: "Osric Fenn slips a heavy purse to Watchman Harl away from Ysolde's eye.",
        lines: &[
            ("sw_m_osric", "Keep the sergeant's patrols toward the pier tonight, Dunmore."),
            ("sw_g_harl", "Eh? My knees prefer the watch post anyway. Same weight?"),
            ("sw_m_osric", "Count it later. And keep your mouth shut."),
        ],
        lead_title: Some("Harl on Osric's Payroll"),
        lead_text: Some("You caught Osric Fenn slipping silver to Watchman Harl to steer patrols away from the shed."),
    },
    EventDef {
        id: "informer_trail",
        title: "Whispers by the Lantern",
        pos: [14.9, 10.3],
        participants: &["sw_c_eamon", "sw_g_ysolde"],
        tone: "whisper",
        summary: "Eamon the lamplighter trades docker gossip to Sergeant Ysolde.",
        lines: &[
            ("sw_c_eamon", "*whistles* Most correct, Sergeant. Tull's crew is eyeing the shed gate tonight."),
            ("sw_g_ysolde", "Noted. Here—hot broth at the Watch-house. Don't make a habit of this."),
        ],
        lead_title: Some("Eamon the Watch Informer"),
        lead_text: Some("Eamon the lamplighter is selling Brannoc's raid plans to the Harbor Watch."),
    },
    EventDef {
        id: "wenna_charity",
        title: "Fish Wrapped in a Shawl",
        pos: [8.0, 8.6],
        participants: &["sw_m_wenna", "sw_c_nessa"],
        tone: "casual",
        summary: "Wenna quietly slips smoked herring into Nessa's shawl.",
        lines: &[
            ("sw_m_wenna", "Quick, love—two smoked herring before the Factor looks."),
            ("sw_c_nessa", "Wenna, I haven't the silver—"),
            ("sw_m_wenna", "Hush. Feed your two. Tide bless you."),
        ],
        lead_title: None,
        lead_text: None,
    },
    EventDef {
        id: "watch_inspection",
        title: "Stall Inspection",
        pos: [12.3, 14.2],
        participants: &["sw_g_ysolde", "sw_m_bram"],
        tone: "casual",
        summary: "Sergeant Ysolde checks Bram's tar barrels and transit tallies.",
        lines: &[
            ("sw_g_ysolde", "Chandler. Tar barrels look fuller than your manifest."),
            ("sw_m_bram", "Mm. Heavy pitch, Sergeant. *shrug*"),
            ("sw_g_ysolde", "Keep your tallies straight. Understood?"),
        ],
        lead_title: None,
        lead_text: None,
    },
    EventDef {
        id: "smuggler_signal",
        title: "Lantern on the Eastern Pier",
        pos: [16.8, 3.8],
        participants: &["sw_c_magda", "sw_g_corwen"],
        tone: "whisper",
        summary: "Magda signals toward the dark tidewater while Corwen pockets a writ fee.",
        lines: &[
            ("sw_c_magda", "Two swings east. Skiff's in the slack tide, Corwen."),
            ("sw_g_corwen", "Writs stamped. Keep Ysolde off the pier."),
        ],
        lead_title: Some("Eastern Pier Smuggler Runs"),
        lead_text: Some("Magda and Gate-Watchman Corwen are running unlogged crates off the eastern pier."),
    },
    EventDef {
        id: "harl_shakedown",
        title: "Harl's Harbor Fee",
        pos: [11.2, 10.2],
        participants: &["sw_g_harl", "sw_c_nessa"],
        tone: "heated",
        summary: "Watchman Harl leans on Nessa for an invented ration-line fee.",
        lines: &[
            ("sw_g_harl", "Eh? Standing in the ration line past six carries a three-silver fee."),
            ("sw_c_nessa", "Please—I haven't three silver, my children haven't eaten—"),
            ("sw_g_harl", "Rules are rules, eh? Unless somebody else pays."),
        ],
        lead_title: None,
        lead_text: None,
    },
    EventDef {
        id: "curfew_sweep",
        title: "Curfew Bell Sweep",
        pos: [14.8, 10.5],
        participants: &["sw_g_ysolde", "sw_g_pell"],
        tone: "shout",
        summary: "Sergeant Ysolde and Pell sweep the plaza after the curfew bell.",
        lines: &[
            ("sw_g_ysolde", "Curfew bell has sounded! Clear the quays or show stamped writs!"),
            ("sw_g_pell", "By the law—quays clear, everyone! Please!"),
        ],
        lead_title: None,
        lead_text: None,
    },
];

#[derive(Debug, Clone)]
struct RunningEvent {
    def_idx: usize,
    seq: i64,
    phase: &'static str,
    line_idx: usize,
    next_tick: i64,
    ended_tick: i64,
}

#[derive(Debug, Clone)]
pub struct WorldEventDirector {
    running: Vec<RunningEvent>,
    cooldowns: HashMap<usize, i64>,
    leads_given: HashMap<String, bool>,
    seq: i64,
    next_start_tick: i64,
    pub events: Vec<Value>,
    pub pending_leads: Vec<(String, String)>,
}

impl Default for WorldEventDirector {
    fn default() -> Self {
        Self {
            running: Vec::new(),
            cooldowns: HashMap::new(),
            leads_given: HashMap::new(),
            seq: 0,
            next_start_tick: 200,
            events: Vec::new(),
            pending_leads: Vec::new(),
        }
    }
}

impl WorldEventDirector {
    pub fn reset(&mut self, t: i64) {
        self.running.clear();
        self.cooldowns.clear();
        self.leads_given.clear();
        self.seq = 0;
        self.next_start_tick = t + 200;
        self.events.clear();
        self.pending_leads.clear();
    }

    pub fn active_participants(&self) -> Vec<String> {
        let mut out = Vec::new();
        for ev in &self.running {
            if matches!(ev.phase, "started" | "updated") {
                for &p in HARBOR_EVENTS[ev.def_idx].participants {
                    out.push(p.to_string());
                }
            }
        }
        out
    }

    pub fn on_player_engaged(&mut self, nid: &str, t: i64, living: &mut LivingWorldDirector) {
        let mut to_emit = Vec::new();
        for ev in &mut self.running {
            if matches!(ev.phase, "started" | "updated") {
                let def = &HARBOR_EVENTS[ev.def_idx];
                if def.participants.contains(&nid) {
                    ev.phase = "interrupted";
                    ev.ended_tick = t;
                    let ow = format!("event:{}", def.id);
                    for &p in def.participants {
                        living.clear_override(p, &ow);
                    }
                    to_emit.push(ev.clone());
                }
            }
        }
        for ev in to_emit {
            self.emit_ev(&ev, t);
        }
    }

    pub fn wire(&self, t: i64) -> Vec<Value> {
        self.running
            .iter()
            .filter(|ev| matches!(ev.phase, "started" | "updated") || t - ev.ended_tick <= 90)
            .map(|ev| {
                let def = &HARBOR_EVENTS[ev.def_idx];
                json!({
                    "id": def.id,
                    "title": def.title,
                    "phase": ev.phase,
                    "pos": [def.pos[0], def.pos[1]],
                    "participants": def.participants,
                    "summary": def.summary,
                })
            })
            .collect()
    }

    fn emit_ev(&mut self, ev: &RunningEvent, t: i64) {
        let def = &HARBOR_EVENTS[ev.def_idx];
        self.events.push(json!({
            "type": "world_event",
            "tick": t,
            "event_id": def.id,
            "seq": ev.seq,
            "title": def.title,
            "phase": ev.phase,
            "pos": [def.pos[0], def.pos[1]],
            "participants": def.participants,
            "summary": def.summary,
        }));
    }

    pub fn update(
        &mut self,
        world: &World,
        nav: &HarborNavGrid,
        combat: &CombatSystem,
        law: &LawSystem,
        living: &mut LivingWorldDirector,
        social: &mut NpcSocialDirector,
    ) {
        let t = world.tick;
        let p_pos = world.bodies["player"].pos();

        for i in 0..self.running.len() {
            if !matches!(self.running[i].phase, "started" | "updated") {
                continue;
            }
            let def = &HARBOR_EVENTS[self.running[i].def_idx];
            if t >= self.running[i].next_tick {
                let lidx = self.running[i].line_idx;
                if lidx < def.lines.len() {
                    let (spk, line) = def.lines[lidx];
                    social.push_line(
                        spk,
                        line.to_string(),
                        def.tone,
                        None,
                        Some(def.id.to_string()),
                        def.tone == "shout" || def.tone == "heated",
                        world,
                        combat,
                    );
                    self.running[i].line_idx += 1;
                    self.running[i].phase = "updated";
                    self.running[i].next_tick = t + 100;
                    let ev_snap = self.running[i].clone();
                    self.emit_ev(&ev_snap, t);
                } else {
                    self.running[i].phase = "resolved";
                    self.running[i].ended_tick = t;
                    let ow = format!("event:{}", def.id);
                    for &p in def.participants {
                        living.clear_override(p, &ow);
                    }
                    if dist2d(p_pos, def.pos) <= 9.0 {
                        if let (Some(lt), Some(lx)) = (def.lead_title, def.lead_text) {
                            if !self.leads_given.contains_key(def.id) {
                                self.leads_given.insert(def.id.to_string(), true);
                                self.pending_leads.push((lt.to_string(), lx.to_string()));
                            }
                        }
                    }
                    let ev_snap = self.running[i].clone();
                    self.emit_ev(&ev_snap, t);
                }
            }
        }
        self.running
            .retain(|ev| matches!(ev.phase, "started" | "updated") || t - ev.ended_tick <= 120);

        let live_cnt = self
            .running
            .iter()
            .filter(|e| matches!(e.phase, "started" | "updated"))
            .count();
        if t >= self.next_start_tick && live_cnt < 2 && t % 15 == 0 {
            let mut chosen = None;
            let off = ((t / 15) as usize) % HARBOR_EVENTS.len();
            for k in 0..HARBOR_EVENTS.len() {
                let idx = (off + k) % HARBOR_EVENTS.len();
                let def = &HARBOR_EVENTS[idx];
                if def.id == "curfew_sweep" && world.beat != "dusk_curfew" {
                    continue;
                }
                if self.cooldowns.get(&idx).is_some_and(|&c| t < c) {
                    continue;
                }
                if def.participants.iter().all(|&p| living.available(p, t, combat, law)) {
                    chosen = Some(idx);
                    break;
                }
            }
            if let Some(idx) = chosen {
                let def = &HARBOR_EVENTS[idx];
                self.seq += 1;
                let ow = format!("event:{}", def.id);
                for (j, &p) in def.participants.iter().enumerate() {
                    let ang = (j as f64) * 2.1;
                    let target = nav.nearest_walkable([def.pos[0] + 0.65 * ang.cos(), def.pos[1] + 0.65 * ang.sin()]);
                    living.set_override(
                        p,
                        NpcOverride {
                            owner: ow.clone(),
                            prio: PRIO_EVENT,
                            pos: target,
                            label: def.title.to_string(),
                            state: if def.tone == "heated" {
                                "arguing"
                            } else if def.tone == "whisper" {
                                "whispering"
                            } else {
                                "chatting"
                            }
                            .into(),
                            mood: if def.tone == "heated" { "angry" } else { "tense" }.into(),
                            partner_id: def.participants.iter().find(|&&x| x != p).map(|s| s.to_string()),
                            until_tick: t + 900,
                        },
                    );
                }
                let ev = RunningEvent {
                    def_idx: idx,
                    seq: self.seq,
                    phase: "started",
                    line_idx: 0,
                    next_tick: t + 75,
                    ended_tick: 0,
                };
                self.emit_ev(&ev, t);
                self.running.push(ev);
                self.cooldowns.insert(idx, t + 2400);
                self.next_start_tick = t + 660;
            } else {
                self.next_start_tick = t + 90;
            }
        }
    }
}
