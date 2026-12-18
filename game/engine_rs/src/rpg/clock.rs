//! Time-of-day blocks layered on the world clock (`living_world::WorldClock` minutes).

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeBlock {
    Morning,
    Work,
    EveningTavern,
    NightSleep,
}

pub const MORNING_START: f64 = 360.0; // 06:00
pub const WORK_START: f64 = 540.0; // 09:00
pub const EVENING_START: f64 = 1020.0; // 17:00
pub const NIGHT_START: f64 = 1320.0; // 22:00
pub const WAKE_MINUTE: f64 = 420.0; // 07:00

impl TimeBlock {
    pub fn from_minutes(minutes: f64) -> Self {
        let m = minutes.rem_euclid(1440.0);
        if m < MORNING_START {
            TimeBlock::NightSleep
        } else if m < WORK_START {
            TimeBlock::Morning
        } else if m < EVENING_START {
            TimeBlock::Work
        } else if m < NIGHT_START {
            TimeBlock::EveningTavern
        } else {
            TimeBlock::NightSleep
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            TimeBlock::Morning => "morning",
            TimeBlock::Work => "work",
            TimeBlock::EveningTavern => "evening_tavern",
            TimeBlock::NightSleep => "night_sleep",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "morning" => Some(TimeBlock::Morning),
            "work" => Some(TimeBlock::Work),
            "evening_tavern" | "evening" | "tavern" => Some(TimeBlock::EveningTavern),
            "night_sleep" | "night" | "sleep" => Some(TimeBlock::NightSleep),
            _ => None,
        }
    }
}

pub fn minute_of_day(minutes: f64) -> f64 {
    minutes.rem_euclid(1440.0)
}

pub fn day_index(minutes: f64) -> i64 {
    (minutes / 1440.0).floor() as i64
}

/// `(dawn, night_start, wake)` minutes-of-day, installed from `world.json` `clock`.
static DAY_WINDOW: std::sync::RwLock<(f64, f64, f64)> = std::sync::RwLock::new((300.0, 1200.0, WAKE_MINUTE));

/// Install the content clock's dawn / night start / wake minutes.
pub fn configure(dawn: f64, night_start: f64, wake: f64) {
    *DAY_WINDOW.write().expect("clock lock") = (dawn, night_start, wake);
}

fn window() -> (f64, f64, f64) {
    *DAY_WINDOW.read().expect("clock lock")
}

/// Night for danger / monsters: `night_start` until `dawn` (content clock; default 20:00-05:00).
pub fn is_night(minutes: f64) -> bool {
    let m = minute_of_day(minutes);
    let (dawn, night, _) = window();
    !(dawn..night).contains(&m)
}

/// Minutes to sleep from `minutes` until the next wake time (at least 2 hours).
pub fn minutes_until_wake(minutes: f64) -> f64 {
    let m = minute_of_day(minutes);
    let (_, _, wake) = window();
    let until = if m < wake { wake - m } else { 1440.0 - m + wake };
    until.max(120.0)
}

pub fn hhmm(minutes: f64) -> String {
    let m = minute_of_day(minutes) as i64;
    format!("{:02}:{:02}", m / 60, m % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_cover_the_day() {
        assert_eq!(TimeBlock::from_minutes(1060.0), TimeBlock::EveningTavern);
        assert_eq!(TimeBlock::from_minutes(1440.0 + 420.0), TimeBlock::Morning);
        assert_eq!(TimeBlock::from_minutes(600.0), TimeBlock::Work);
        assert_eq!(TimeBlock::from_minutes(1400.0), TimeBlock::NightSleep);
        assert_eq!(TimeBlock::from_minutes(100.0), TimeBlock::NightSleep);
        assert!(is_night(1380.0) && !is_night(720.0));
        assert_eq!(minutes_until_wake(1380.0), 480.0);
        assert_eq!(minutes_until_wake(400.0), 120.0);
        assert_eq!(hhmm(1060.0), "17:40");
    }
}
