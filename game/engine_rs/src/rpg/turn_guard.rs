//! Per-turn dialogue guard for live 1-on-1 conversations (all deterministic, zero LLM):
//!
//! * [`classify_player_line`] — dialogue act of the player's latest line (greeting, small talk, info
//!   question, trade/favor/directions request, refusal, thanks, insult/threat) plus a
//!   hostility flag. Feeds the `AffordanceFilter` (generous verbs withheld on neutral/hostile
//!   turns), the NPC's mood (`patience`/`stress`/trust hit on insults and repeats) and a concise
//!   `L3 active_context` cue that mirrors the cue style the RPG S2 checkpoint was trained on.
//! * [`near_duplicate`] / [`speech_action_contradiction`] — anti-loop checks the S2 worker runs on
//!   every model reply before accepting it (up to 2 retries with an ephemeral L3-only note).

/// What the player's line is doing, for gating and cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerAct {
    Greeting,
    SmallTalk,
    InfoQuestion,
    TradeRequest,
    /// "how much is X?" — a price question, not yet a purchase (trained to answer with none).
    PriceQuestion,
    FavorRequest,
    Directions,
    Refusal,
    Thanks,
    Insult,
    Other,
}

impl PlayerAct {
    /// Turns that ask for nothing: generous verbs (`offer_favor`, `give_reward`) stay hidden.
    pub fn is_neutral(self) -> bool {
        matches!(self, PlayerAct::Greeting | PlayerAct::SmallTalk | PlayerAct::InfoQuestion | PlayerAct::Refusal | PlayerAct::Other)
    }
}

/// Classified player turn (stored per NPC by the engine for the request it triggers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerTurn {
    pub act: PlayerAct,
    pub hostile: bool,
    /// the player asked (nearly) the same thing as one of their last 3 lines to this NPC.
    pub repeated: bool,
    pub tick: i64,
}

/// A stored turn only steers the S2 request it triggered (and its coalesced follow-ups).
pub const TURN_CUE_TTL_TICKS: i64 = 30 * 10;

const PROFANITY: &[&str] = &[
    "fuck", "fucking", "fucker", "fck", "fuk", "shit", "shite", "bitch", "bastard", "asshole", "arsehole", "ass", "arse", "cunt", "dick",
    "prick", "twat", "wanker", "whore", "slut", "scum", "idiot", "moron", "stupid", "dumb", "loser", "pig", "hag", "crone", "fool",
    "stfu", "retard",
];
const HOSTILE_PHRASES: &[&str] = &[
    "screw you", "piss off", "go to hell", "shut up", "shut your", "drop dead", "get lost", "go away", "kill you", "i'll kill", "ill kill",
    "gonna kill", "hurt you", "gut you", "cut you", "break your", "or else", "hate you", "you suck", "eat shit", "go die", "f off",
    "bugger off", "sod off", "get stuffed",
];
const GREETINGS: &[&str] = &["hi", "hello", "hey", "heya", "hiya", "yo", "oi", "evening", "morning", "afternoon", "greetings", "howdy", "sup", "good evening", "good morning", "good afternoon", "well met"];
const SMALL_TALK: &[&str] = &[
    "nice", "ok", "okay", "k", "cool", "sure", "yeah", "yes", "yep", "aye", "right", "alright", "fine", "great", "lol", "haha", "hm", "hmm", "oh",
    "wow", "interesting", "i see", "neat", "good", "fair enough", "huh", "really", "makes sense", "same", "bye", "see ya", "see you", "later", "goodbye",
];
const REFUSALS: &[&str] = &["no", "nope", "nah", "no thanks", "no thank you", "not interested", "never mind", "nevermind", "i dont want", "i don't want", "not now", "pass", "forget it"];
const THANKS: &[&str] = &["thanks", "thank you", "thank ye", "cheers", "much obliged", "appreciate", "grateful", "ta"];

fn words(low: &str) -> Vec<String> {
    low.split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.trim_matches('\'').to_string())
        .collect()
}

fn normalized(text: &str) -> String {
    words(&text.to_ascii_lowercase()).join(" ")
}

fn is_phrase(norm: &str, list: &[&str]) -> bool {
    list.iter().any(|p| norm == *p || norm.strip_prefix(p).is_some_and(|r| r.starts_with(' ') && r.split(' ').filter(|w| !w.is_empty()).count() <= 2))
}

/// Profanity, insults, slurs or threats aimed at the listener.
pub fn is_hostile_line(text: &str) -> bool {
    let low = format!("{} ", text.to_ascii_lowercase());
    let ws = words(&low);
    ws.iter().any(|w| PROFANITY.contains(&w.as_str()) || w.starts_with("fuck") || w.starts_with("shit")) || HOSTILE_PHRASES.iter().any(|p| low.contains(p))
}

/// Deterministic dialogue act of `text` (the player's line).
pub fn classify_player_line(text: &str) -> (PlayerAct, bool) {
    let hostile = is_hostile_line(text);
    if hostile {
        return (PlayerAct::Insult, true);
    }
    let low = text.to_ascii_lowercase();
    let norm = normalized(text);
    let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));
    let act = if norm.is_empty() {
        PlayerAct::Other
    } else if has(&["buy", "sell", "wares", "trade", "goods", "for sale", "selling", "purchase", "shop", "stock", "show me what", "what have you got", "what you got"]) {
        PlayerAct::TradeRequest
    } else if has(&["price", "how much", "cost", "how many silver"]) {
        PlayerAct::PriceQuestion
    } else if has(&["favor", "favour", "help me", "need help", "can you help", "a hand", "any work", "a job", "need work", "hire", "task for me", "errand"]) {
        PlayerAct::FavorRequest
    } else if has(&["where is", "where's", "wheres", "which way", "how do i get", "show me the way", "take me to", "lead me", "directions", "find the"]) {
        PlayerAct::Directions
    } else if is_phrase(&norm, THANKS) {
        PlayerAct::Thanks
    } else if is_phrase(&norm, REFUSALS) {
        PlayerAct::Refusal
    } else if is_phrase(&norm, GREETINGS) {
        PlayerAct::Greeting
    } else if is_phrase(&norm, SMALL_TALK) {
        PlayerAct::SmallTalk
    } else if low.contains('?')
        || ["who", "what", "why", "how", "when", "where", "which", "are", "do", "is", "can", "did", "have", "whats", "what's", "tell"].contains(&norm.split(' ').next().unwrap_or(""))
    {
        PlayerAct::InfoQuestion
    } else if norm.split(' ').count() <= 3 {
        PlayerAct::SmallTalk
    } else {
        PlayerAct::Other
    };
    (act, false)
}

/// Token-set Jaccard similarity of two lines (lowercased words).
pub fn token_overlap(a: &str, b: &str) -> f32 {
    let wa: std::collections::HashSet<String> = words(&a.to_ascii_lowercase()).into_iter().collect();
    let wb: std::collections::HashSet<String> = words(&b.to_ascii_lowercase()).into_iter().collect();
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    wa.intersection(&wb).count() as f32 / wa.union(&wb).count() as f32
}

fn shares_ngram(a: &str, b: &str, n: usize) -> bool {
    let wa: Vec<&str> = a.split(' ').collect();
    let wb: Vec<&str> = b.split(' ').collect();
    if wa.len() < n || wb.len() < n {
        return false;
    }
    let grams: std::collections::HashSet<&[&str]> = wb.windows(n).collect();
    wa.windows(n).any(|g| grams.contains(g))
}

/// `true` when `say` repeats one of `prior` lines: verbatim, >= 70% token overlap, or a shared
/// run of 6+ words (a slogan tail carried from turn to turn).
pub fn near_duplicate(say: &str, prior: &[&str]) -> bool {
    let n = normalized(say);
    if n.is_empty() {
        return false;
    }
    prior.iter().any(|p| {
        let pn = normalized(p);
        !pn.is_empty() && (pn == n || token_overlap(&n, &pn) >= 0.7 || shares_ngram(&n, &pn, 6))
    })
}

/// A reply that ran into the grammar's `say` length cap is cut mid-thought ("...soon enough,").
/// Trim it back to its last complete sentence so a run-on never reaches the dialogue box or
/// `recent_dialogue` (where the model would copy it forward). Short or complete lines pass.
pub fn trim_runon(say: &str) -> String {
    let t = say.trim();
    let complete = t.ends_with(['.', '!', '?', '"']);
    if complete && t.chars().count() <= 110 {
        return t.to_string();
    }
    let cut = t
        .char_indices()
        .filter(|&(i, c)| matches!(c, '.' | '!' | '?') && i >= 12)
        .map(|(i, c)| i + c.len_utf8())
        .take_while(|&end| t[..end].chars().count() <= 120)
        .last();
    match cut {
        Some(end) => t[..end].to_string(),
        None if complete => t.to_string(),
        None => format!("{}.", t.trim_end_matches(|c: char| c == ',' || c == ';' || c == ':' || c == '-' || c.is_whitespace())),
    }
}

/// the player (nearly) repeats one of their own last 3 lines to this NPC. Only multi-word asks
/// count (a second "hi" or "ok" is not an interrogation).
pub fn is_repeated_question(text: &str, prior_player_lines: &[&str]) -> bool {
    let n = normalized(text);
    n.split(' ').count() >= 2 && prior_player_lines.iter().rev().take(3).any(|p| {
        let pn = normalized(p);
        pn == n || token_overlap(&n, &pn) >= 0.8
    })
}

const FREE_GIVEAWAY: &[&str] = &["for free", "free of charge", "no chit", "no charge", "on the house", "no coin needed", "no silver needed", "costs nothing", "no payment", "free herring", "take it free", "keep your coin"];
const WARM_GENEROUS: &[&str] = &["for free", "on the house", "a favor for you", "happy to help", "my pleasure", "gift for you", "take this", "here's a little something", "anything for you", "bless you"];

/// Glaring speech/action contradiction for a reply, or `None`. `hostile_turn` = the player just insulted
/// or threatened the speaker.
pub fn speech_action_contradiction(say: &str, cmd: &str, hostile_turn: bool) -> Option<&'static str> {
    let low = say.to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));
    if cmd == "open_trade" && has(FREE_GIVEAWAY) {
        return Some("you promised something for free while opening a paid trade; either sell at a price or say no trade");
    }
    if hostile_turn && matches!(cmd, "offer_favor" | "give_reward" | "open_black_market" | "invite_tavern_game" | "lead_player_to") {
        return Some("{player} just insulted you; a favor, gift or invitation makes no sense—react to the insult");
    }
    if hostile_turn && has(WARM_GENEROUS) {
        return Some("{player} just insulted you; warm generosity makes no sense—react to the insult");
    }
    None
}

/// Mood deltas for one classified turn: (patience, stress, trust, grudge).
pub fn mood_delta(turn: &PlayerTurn) -> (f32, f32, f32, f32) {
    let mut d = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if turn.hostile {
        d = (-0.30, 0.15, -0.08, 0.12);
    } else if turn.act == PlayerAct::Refusal {
        d.0 -= 0.05;
    }
    if turn.repeated {
        d.0 -= 0.12;
        d.1 += 0.04;
    }
    d
}

/// Concise `active_context` cue for the turn (L3 only), in the checkpoint's training cue style.
/// `patience` is the NPC's patience *after* this turn's mood delta.
/// `who` is how the NPC knows the speaker: `"the player"` once met, else `"the stranger"` (an NPC
/// must not learn a name it was never told).
pub fn turn_context_cue(turn: &PlayerTurn, is_merchant: bool, patience: f32, who: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let base = match turn.act {
        PlayerAct::Insult => "{player} just swore at you / insulted you to your face; you owe them nothing—answer coldly, warn them off, or refuse them (no favors, no gifts)",
        PlayerAct::Greeting => "{player} only greeted you; nothing has been asked for yet—just answer (cmd=none, no deal or favor)",
        PlayerAct::SmallTalk => "{player} is only making small talk; nothing has been asked for—just answer (cmd=none, no deal or favor)",
        PlayerAct::InfoQuestion => "{player} is only asking you a question—answer it plainly in your own words (cmd=none, no deal or favor)",
        PlayerAct::Refusal => "{player} said no / declined—accept it or shrug it off (cmd=none)",
        PlayerAct::Thanks => "{player} is thanking you—acknowledge it briefly",
        PlayerAct::TradeRequest if is_merchant => "{player} wants to see your wares or buy—open your stall to them (open_trade) unless you refuse to serve them",
        PlayerAct::PriceQuestion if is_merchant => "{player} is only asking a price—answer it accurately (cmd=none unless they say they want to buy now)",
        PlayerAct::PriceQuestion => "{player} asks about a price, but you are not a merchant—answer plainly (cmd=none)",
        PlayerAct::TradeRequest => "{player} asks about buying something, but you are not a merchant—point them elsewhere (cmd=none)",
        PlayerAct::FavorRequest => "{player} is asking you for help or work",
        PlayerAct::Directions => "{player} is asking for directions",
        PlayerAct::Other => "",
    };
    if !base.is_empty() {
        parts.push(base);
    }
    if turn.repeated {
        parts.push("{player} is asking the same thing again—you already answered, so be shorter and more impatient and do not repeat your earlier words");
    }
    if patience < 0.25 {
        parts.push("you have had enough of {player}");
    } else if patience < 0.5 {
        parts.push("your patience with {player} is wearing thin");
    }
    parts.join("; ").replace(crate::content::PLAYER_TOKEN, who)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_the_regression_transcript() {
        assert_eq!(classify_player_line("what are you doing"), (PlayerAct::InfoQuestion, false));
        assert_eq!(classify_player_line("what do you sell"), (PlayerAct::TradeRequest, false));
        assert_eq!(classify_player_line("nice"), (PlayerAct::SmallTalk, false));
        assert_eq!(classify_player_line("hi"), (PlayerAct::Greeting, false));
        assert_eq!(classify_player_line("who are you"), (PlayerAct::InfoQuestion, false));
        assert_eq!(classify_player_line("what do you do"), (PlayerAct::InfoQuestion, false));
        assert_eq!(classify_player_line("fuck you"), (PlayerAct::Insult, true));
        assert_eq!(classify_player_line("Shut up, old hag."), (PlayerAct::Insult, true));
        assert_eq!(classify_player_line("I'll kill you"), (PlayerAct::Insult, true));
        assert_eq!(classify_player_line("no"), (PlayerAct::Refusal, false));
        assert_eq!(classify_player_line("thanks"), (PlayerAct::Thanks, false));
        assert_eq!(classify_player_line("can you help me find work?"), (PlayerAct::FavorRequest, false));
        assert_eq!(classify_player_line("where is the tavern"), (PlayerAct::Directions, false));
        assert!(!is_hostile_line("Assess the damage, then pass the glass."), "substrings of words are not profanity");
    }

    #[test]
    fn anti_loop_checks() {
        assert!(near_duplicate("Storms hit hard; I need grain for the crew now.", &["Storms hit hard; I need grain for the crew now."]));
        assert!(near_duplicate("Storms hit hard, I need grain for my crew now", &["Storms hit hard; I need grain for the crew now."]));
        assert!(!near_duplicate("Who's asking? Brannoc, docker boss.", &["Storms hit hard; I need grain for the crew now."]));
        assert!(speech_action_contradiction("I'll give you a herring for free, no chit needed!", "open_trade", false).is_some());
        assert!(speech_action_contradiction("Three silver a herring.", "open_trade", false).is_none());
        assert!(speech_action_contradiction("Fine, a favor for you.", "offer_favor", true).is_some());
        assert!(speech_action_contradiction("Watch your mouth.", "none", true).is_none());
        assert!(is_repeated_question("what do you do", &["hi", "what do you do?"]));
        assert!(!is_repeated_question("hi", &["hi"]));
    }

    #[test]
    fn runon_replies_are_trimmed_to_a_full_sentence() {
        let capped = "Grain chits run the price, love! What's on your mind? I'm ready to slip Nessa's kids a herring now and go home soon enough, Hesk Aldane, Sor";
        assert_eq!(trim_runon(capped), "Grain chits run the price, love! What's on your mind?");
        assert_eq!(trim_runon("Evening, love."), "Evening, love.");
        assert_eq!(trim_runon("Just finishing up the last of my catch"), "Just finishing up the last of my catch.");
        assert!(near_duplicate("Fresh catch! I'm ready to slip Nessa's kids a herring now and go home", &[capped]), "shared 6-word tail");
        assert_eq!(classify_player_line("how much is a herring?").0, PlayerAct::PriceQuestion);
        assert_eq!(classify_player_line("show me what you've got").0, PlayerAct::TradeRequest);
    }

    #[test]
    fn insult_mood_and_cue() {
        let t = PlayerTurn { act: PlayerAct::Insult, hostile: true, repeated: false, tick: 0 };
        let (dp, ds, dt, dg) = mood_delta(&t);
        assert!(dp < -0.2 && ds > 0.1 && dt < 0.0 && dg > 0.0);
        assert!(turn_context_cue(&t, false, 0.7, "Aldric").contains("Aldric just"));
        assert!(!turn_context_cue(&t, false, 0.7, "the stranger").contains("Aldric"), "no name leak for strangers");
        let g = PlayerTurn { act: PlayerAct::Greeting, hostile: false, repeated: false, tick: 0 };
        assert!(turn_context_cue(&g, true, 1.0, "the stranger").contains("cmd=none"));
    }
}
