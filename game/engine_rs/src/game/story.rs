//! Chapter progression from `world.json` `chapters`. Organic and never forced: a chapter starts
//! when its trigger is observed (entering a zone, talking to locals, registering, accepting a
//! contract). Chapters can be skipped ahead; they never move backwards.

use crate::content::{ChapterDef, Content};
use serde_json::{Value, json};
use std::collections::HashMap;

/// Things the engine reports that may advance the chapter.
#[derive(Debug, Clone, PartialEq)]
pub enum StoryEvent {
    EnterZone(String),
    Talked(String),
    ContractAccepted,
    GuildRegistered,
}

#[derive(Debug, Clone)]
pub struct StoryDirector {
    chapters: Vec<ChapterDef>,
    pub current: usize,
    talked: HashMap<String, u32>,
    pub flags: Vec<String>,
}

impl StoryDirector {
    pub fn new(content: &Content) -> Self {
        let mut chapters = content.world.chapters.clone();
        chapters.sort_by_key(|c| c.number);
        Self { chapters, current: 0, talked: HashMap::new(), flags: Vec::new() }
    }

    pub fn reset(&mut self) {
        self.current = 0;
        self.talked.clear();
        self.flags.clear();
    }

    pub fn chapter(&self) -> Option<&ChapterDef> {
        self.chapters.get(self.current)
    }

    pub fn chapter_number(&self) -> u32 {
        self.chapter().map(|c| c.number).unwrap_or(1)
    }

    fn triggered(&self, c: &ChapterDef, ev: &StoryEvent) -> bool {
        let tr = &c.trigger;
        match (tr.kind.as_str(), ev) {
            ("enter_zone", StoryEvent::EnterZone(z)) => tr.zone.as_deref() == Some(z.as_str()),
            ("talk_count", StoryEvent::Talked(z)) => {
                tr.zone.as_deref().is_none_or(|tz| tz == z) && self.talked.get(z).copied().unwrap_or(0) >= tr.count.unwrap_or(1)
            }
            ("contract_accepted", StoryEvent::ContractAccepted) => true,
            ("guild_registered", StoryEvent::GuildRegistered) => true,
            _ => false,
        }
    }

    /// Record an event; returns the newly started chapter (the furthest one triggered).
    pub fn on_event(&mut self, ev: StoryEvent) -> Option<ChapterDef> {
        if let StoryEvent::Talked(ref z) = ev {
            *self.talked.entry(z.clone()).or_insert(0) += 1;
        }
        let flag = match &ev {
            StoryEvent::EnterZone(z) => format!("visited:{z}"),
            StoryEvent::Talked(z) => format!("talked:{z}"),
            StoryEvent::ContractAccepted => "contract_accepted".into(),
            StoryEvent::GuildRegistered => "guild_registered".into(),
        };
        if !self.flags.contains(&flag) {
            self.flags.push(flag);
        }
        let next = (self.current + 1..self.chapters.len()).rev().find(|&i| self.triggered(&self.chapters[i], &ev))?;
        self.current = next;
        self.chapters.get(next).cloned()
    }

    pub fn to_wire(&self) -> Value {
        let c = self.chapter();
        let objectives: Vec<Value> = self
            .chapters
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, ch)| json!({"id": ch.id, "text": format!("Chapter {} - {}", ch.number, ch.title), "done": i <= self.current, "branch": ""}))
            .collect();
        json!({
            "act": c.map(|c| c.number).unwrap_or(1),
            "branch": c.map(|c| c.id.clone()).unwrap_or_default(),
            "branch_title": c.map(|c| format!("Chapter {} - {}", c.number, c.title)).unwrap_or_default(),
            "summary": c.map(|c| c.summary.clone()).unwrap_or_default(),
            "objectives": objectives,
            "flags": self.flags,
            "ending": Value::Null,
        })
    }
}
