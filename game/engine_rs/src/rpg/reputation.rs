//! Public regional reputation + wanted/bounty board (shared `L1`, identical for every NPC) —
//! strictly separate from per-NPC trust in `L3`. Bounty posters are physical props; guards act on
//! them only when they *see* the player (no telepathy).

use serde::Serialize;

pub const REPUTATION_MIN: i32 = -10;
pub const REPUTATION_MAX: i32 = 10;
pub const HUNTER_WANTED_THRESHOLD: i32 = 2;

#[derive(Debug, Clone, Serialize)]
pub struct BountyPoster {
    pub id: String,
    pub pos: [f64; 2],
    pub bounty: i64,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Reputation {
    pub regional: i32,
    pub posters: Vec<BountyPoster>,
    pub fines_paid: i64,
    pub bounties_cleared: i32,
    pub deeds: Vec<String>,
    /// How posters describe the player (`world.json` player title, e.g. "wandering knight").
    pub wanted_desc: String,
}

impl Reputation {
    pub fn reset(&mut self) {
        let desc = std::mem::take(&mut self.wanted_desc);
        *self = Self { wanted_desc: desc, ..Self::default() };
    }

    pub fn adjust(&mut self, delta: i32, why: &str) {
        self.regional = (self.regional + delta).clamp(REPUTATION_MIN, REPUTATION_MAX);
        self.deeds.push(format!("{delta:+} {why}"));
        if self.deeds.len() > 12 {
            self.deeds.remove(0);
        }
    }

    /// Keep posters (at the active zone's `poster_spots`) in sync with the public bounty.
    /// Returns true when posters changed.
    pub fn sync_posters(&mut self, wanted_level: i32, bounty: i64, spots: &[(String, [f64; 2])]) -> bool {
        if wanted_level <= 0 || bounty <= 0 {
            let changed = !self.posters.is_empty();
            self.posters.clear();
            return changed;
        }
        let same_spots = self.posters.len() == spots.len() && self.posters.iter().zip(spots).all(|(p, s)| p.id == s.0);
        if same_spots && self.posters.first().is_some_and(|p| p.bounty == bounty) {
            return false;
        }
        let desc = if self.wanted_desc.is_empty() { "stranger" } else { self.wanted_desc.as_str() };
        self.posters = spots
            .iter()
            .map(|(id, pos)| BountyPoster {
                id: id.clone(),
                pos: *pos,
                bounty,
                text: format!("WANTED: {desc}, {bounty} silver reward. By order of the watch."),
            })
            .collect();
        true
    }

    pub fn label(&self) -> &'static str {
        match self.regional {
            i32::MIN..=-6 => "notorious",
            -5..=-2 => "distrusted",
            -1..=1 => "unknown",
            2..=5 => "respected",
            _ => "renowned",
        }
    }

    /// Shared-scene public board line (integers only; byte-identical for every NPC).
    pub fn l1_public_board(&self, wanted_level: i32, bounty: i64) -> String {
        let posters = if self.posters.is_empty() {
            "no bounty posters up".to_string()
        } else {
            let desc = if self.wanted_desc.is_empty() { "stranger" } else { self.wanted_desc.as_str() };
            format!("bounty posters at the gate and the notice board offer {bounty} silver for a {desc}")
        };
        format!(
            "PUBLIC_BOARD: regional_reputation={} ({}); wanted_level={}; bounty={} silver; {}\n",
            self.regional,
            self.label(),
            wanted_level,
            bounty,
            posters
        )
    }

    pub fn hunters_warranted(wanted_level: i32) -> bool {
        wanted_level >= HUNTER_WANTED_THRESHOLD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posters_follow_bounty_and_board_has_no_decimals() {
        let mut r = Reputation { wanted_desc: "wandering knight".into(), ..Default::default() };
        let spots = vec![("gate".to_string(), [1.0, 2.0]), ("board".to_string(), [3.0, 4.0])];
        assert!(!r.sync_posters(0, 0, &spots));
        assert!(r.sync_posters(2, 40, &spots));
        assert!(!r.sync_posters(2, 40, &spots));
        assert_eq!(r.posters.len(), 2);
        let line = r.l1_public_board(2, 40);
        assert!(line.contains("wanted_level=2") && line.contains("40 silver"));
        assert!(!line.chars().zip(line.chars().skip(1)).any(|(a, b)| a == '.' && b.is_ascii_digit()));
        assert!(r.posters[0].text.contains("wandering knight"));
        assert!(r.sync_posters(0, 0, &spots));
        r.adjust(-20, "riot");
        assert_eq!(r.regional, REPUTATION_MIN);
        assert!(Reputation::hunters_warranted(2) && !Reputation::hunters_warranted(1));
    }
}
