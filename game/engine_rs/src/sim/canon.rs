//! Canon world & character card loader (`game/assets/runtime/saltmere_canon.json`).

use crate::sim::types::{ActivitySpot, Archetype, PersonaVector, RoutineStop};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct SocialTie {
    pub target_card_id: String,
    pub relation_type: String,
    pub trust: f32,
    pub fear: f32,
    pub grudge: f32,
    pub note: String,
}

impl SocialTie {
    pub fn kind(&self) -> &'static str {
        if self.grudge >= 0.35 || self.trust <= -0.25 {
            "rival"
        } else if self.trust >= 0.25 {
            "ally"
        } else {
            "neutral"
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct FactionCanon {
    pub faction_name: String,
    pub short_tag: String,
    pub public_duty: String,
    pub attitude_toward_strangers: String,
    pub rival_faction: String,
    pub jargon_terms: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CharacterCard {
    pub card_id: String,
    pub name: String,
    pub role_title: String,
    pub archetype: String,
    pub voice_rules: Vec<String>,
    pub personal_stake: String,
    pub persona: PersonaVector,
    pub ties: Vec<SocialTie>,
    pub polarity: i32,
    pub disposition: String,
    pub speech_style: String,
    pub stake_kind: String,
    pub rank: i32,
    pub tic: String,
    pub variant_of: Option<String>,
    pub routine: Vec<RoutineStop>,
    pub pace: f32,
    pub linger: f32,
}

impl CharacterCard {
    pub fn arch(&self) -> Archetype {
        Archetype::from_str_lossy(&self.archetype)
    }

    pub fn first_name(&self) -> &str {
        self.name.split_whitespace().next().unwrap_or(&self.name)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorldCanon {
    pub world_id: String,
    pub title: String,
    pub split: String,
    pub setting_summary: String,
    pub active_tension: String,
    pub local_taboos_or_laws: Vec<String>,
    pub public_facts: Vec<String>,
    pub forbidden_out_of_canon_terms: Vec<String>,
    pub signature_terms: Vec<String>,
    pub factions: HashMap<String, FactionCanon>,
    pub roster: Vec<CharacterCard>,
    pub spare_names: Vec<String>,
    pub slots: HashMap<String, String>,
    pub activity_spots: Vec<ActivitySpot>,
    pub beat_notes: HashMap<String, String>,
    pub beat_words: HashMap<String, String>,
    pub spot_nouns: HashMap<String, String>,
    pub tier: String,
}

impl WorldCanon {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read canon {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse canon {}: {e}", path.display()))
    }

    pub fn card(&self, card_id: &str) -> Option<&CharacterCard> {
        self.roster.iter().find(|c| c.card_id == card_id)
    }

    pub fn faction(&self, arch: Archetype) -> Option<&FactionCanon> {
        self.factions.get(arch.as_str())
    }
}
