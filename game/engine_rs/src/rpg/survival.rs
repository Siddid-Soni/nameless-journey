//! Pure engine survival meters (hunger, thirst, fatigue, drunk_level), lodging (inn room / owned
//! house), cooking, sleep restoration and the `player_appearance` line fed into `L3`.

use serde::Serialize;

pub const HUNGER_PER_MIN: f32 = 0.085;
pub const THIRST_PER_MIN: f32 = 0.13;
pub const FATIGUE_PER_MIN: f32 = 0.07;
pub const DRUNK_DECAY_PER_MIN: f32 = 0.3;
pub const CRITICAL: f32 = 85.0;

#[derive(Debug, Clone, Serialize)]
pub struct Survival {
    pub hunger: f32,
    pub thirst: f32,
    pub fatigue: f32,
    pub drunk: f32,
    /// Equipped clothing item id.
    pub clothing: String,
    pub house_owned: bool,
    /// Absolute clock minute until which the inn room is paid.
    pub inn_room_until: Option<f64>,
    /// Absolute clock minute until which Kael looks mud-stained (slept rough).
    pub dirty_until: f64,
    pub last_minutes: f64,
    pub meals: u32,
    /// Base look of the protagonist (`world.json` player title), first in `player_appearance`.
    pub look: String,
}

impl Default for Survival {
    fn default() -> Self {
        Self {
            hunger: 22.0,
            thirst: 28.0,
            fatigue: 35.0,
            drunk: 0.0,
            clothing: "traveler_cloak".into(),
            house_owned: false,
            inn_room_until: None,
            dirty_until: -1.0,
            last_minutes: f64::NAN,
            meals: 0,
            look: String::new(),
        }
    }
}

impl Survival {
    /// Starting meters + look from `world.json` `player`.
    pub fn from_player(p: &crate::content::PlayerDef) -> Self {
        Self {
            hunger: p.survival.hunger as f32,
            thirst: p.survival.thirst as f32,
            fatigue: p.survival.fatigue as f32,
            clothing: p.equipped.cloak.clone().unwrap_or_default(),
            look: p.title.to_lowercase(),
            ..Self::default()
        }
    }
}

/// Engine-side effects of the current meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurvivalEffects {
    pub speed_mult: f64,
    pub stamina_regen_mult: f64,
    pub hp_drain_per_min: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepPlace {
    Inn,
    House,
    Tent,
    Outdoors,
}

impl SleepPlace {
    pub fn as_str(self) -> &'static str {
        match self {
            SleepPlace::Inn => "inn",
            SleepPlace::House => "house",
            SleepPlace::Tent => "tent",
            SleepPlace::Outdoors => "outdoors",
        }
    }

    /// Fraction of fatigue removed per slept hour.
    fn rest_quality(self) -> f32 {
        match self {
            SleepPlace::Inn | SleepPlace::House => 13.0,
            SleepPlace::Tent => 10.0,
            SleepPlace::Outdoors => 6.0,
        }
    }
}

impl Survival {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Advance meters to absolute clock minute `minutes`; returns elapsed game minutes.
    pub fn tick(&mut self, minutes: f64) -> f64 {
        if self.last_minutes.is_nan() {
            self.last_minutes = minutes;
            return 0.0;
        }
        let dm = (minutes - self.last_minutes).max(0.0);
        self.last_minutes = minutes;
        if dm <= 0.0 {
            return 0.0;
        }
        let d = dm as f32;
        self.hunger = (self.hunger + HUNGER_PER_MIN * d).clamp(0.0, 100.0);
        self.thirst = (self.thirst + THIRST_PER_MIN * d).clamp(0.0, 100.0);
        self.fatigue = (self.fatigue + FATIGUE_PER_MIN * d).clamp(0.0, 100.0);
        self.drunk = (self.drunk - DRUNK_DECAY_PER_MIN * d).clamp(0.0, 100.0);
        dm
    }

    pub fn effects(&self) -> SurvivalEffects {
        let mut speed: f64 = 1.0;
        let mut regen: f64 = 1.0;
        let mut drain = 0.0;
        if self.fatigue >= CRITICAL {
            speed *= 0.8;
            regen *= 0.6;
        }
        if self.hunger >= CRITICAL || self.thirst >= CRITICAL {
            regen *= 0.5;
            drain += 0.6;
        }
        if self.drunk >= 60.0 {
            speed *= 0.9;
        }
        SurvivalEffects {
            speed_mult: speed,
            stamina_regen_mult: regen,
            hp_drain_per_min: drain,
        }
    }

    /// Consume food / drink by item id (effects from `items.json` `consume`). Returns a short
    /// result line, or `None` if the item is not edible.
    pub fn consume(&mut self, item_id: &str) -> Option<String> {
        let d = crate::game::items::item_def(item_id).filter(|d| d.is_consumable())?;
        self.hunger = (self.hunger + d.hunger as f32).clamp(0.0, 100.0);
        self.thirst = (self.thirst + d.thirst as f32).clamp(0.0, 100.0);
        self.fatigue = (self.fatigue + d.fatigue as f32).clamp(0.0, 100.0);
        self.drunk = (self.drunk + d.drunk as f32).clamp(0.0, 100.0);
        self.meals += 1;
        Some(if d.verb.is_empty() { format!("consumed {}", d.name.to_lowercase()) } else { d.verb.clone() })
    }

    /// Sleep for `hours` at `place`; restores fatigue, sobers up, builds hunger/thirst.
    pub fn sleep(&mut self, hours: f64, place: SleepPlace, now_minutes_after: f64) {
        let h = hours as f32;
        self.fatigue = (self.fatigue - place.rest_quality() * h).clamp(0.0, 100.0);
        self.hunger = (self.hunger + 2.5 * h).clamp(0.0, 100.0);
        self.thirst = (self.thirst + 3.0 * h).clamp(0.0, 100.0);
        self.drunk = 0.0;
        if matches!(place, SleepPlace::Outdoors | SleepPlace::Tent) {
            self.dirty_until = now_minutes_after + 240.0;
        }
        self.last_minutes = now_minutes_after;
    }

    pub fn has_inn_room(&self, minutes: f64) -> bool {
        self.inn_room_until.is_some_and(|u| minutes < u)
    }

    /// Visible cloak description (`items.json` `cloak.appearance`).
    pub fn clothing_label(&self) -> String {
        crate::game::items::item_def(&self.clothing)
            .and_then(|d| d.appearance.clone())
            .unwrap_or_else(|| "plain clothes".into())
    }

    /// `player_appearance` for `L3` (what an NPC can see: clothing, state, steel).
    /// `gear` is the visible equipment (cloak / weapon / shield appearance fragments).
    pub fn appearance(&self, minutes: f64, armed: bool, gear: &[String]) -> String {
        let mut parts = Vec::new();
        if !self.look.is_empty() {
            parts.push(self.look.clone());
        }
        if gear.is_empty() {
            parts.push(self.clothing_label());
        } else {
            parts.extend(gear.iter().cloned());
        }
        if minutes < self.dirty_until {
            parts.push("mud-stained from sleeping rough".into());
        }
        if self.drunk >= 60.0 {
            parts.push("visibly drunk".into());
        } else if self.drunk >= 30.0 {
            parts.push("tipsy".into());
        }
        if self.fatigue >= CRITICAL {
            parts.push("exhausted".into());
        }
        if self.hunger >= CRITICAL {
            parts.push("gaunt and hungry".into());
        }
        if armed {
            parts.push("weapon drawn".into());
        }
        parts.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meters_decay_restore_and_appearance() {
        let c = crate::content::Content::load_repo_default().expect("content");
        crate::game::items::install_catalog(&c);
        let mut s = Survival::from_player(&c.world.player);
        assert_eq!(s.tick(1000.0), 0.0);
        assert_eq!(s.tick(1600.0), 600.0);
        assert!(s.hunger > 60.0 && s.thirst > 90.0);
        assert!(s.effects().hp_drain_per_min > 0.0);
        for _ in 0..4 {
            assert!(s.consume("oak_ale").is_some());
        }
        assert!(s.appearance(1600.0, false, &[]).contains("visibly drunk"));
        assert!(s.consume("supply_crate").is_none(), "quest items are not edible");
        s.sleep(8.0, SleepPlace::Outdoors, 2100.0);
        assert_eq!(s.drunk, 0.0);
        assert!(s.appearance(2101.0, true, &[]).contains("mud-stained"));
        assert!(s.appearance(2101.0, true, &[]).contains("weapon drawn"));
        let look = s.appearance(9999.0, false, &["clean oiled-leather cloak".into(), "steel longsword".into()]);
        assert!(look.starts_with("wandering knight, clean oiled-leather cloak, steel longsword"), "{look}");
    }
}
