//! Living-World RPG presentation: survival / reputation HUD, zone / safety pill, zone-entry
//! banner, contract tracker, gate travel prompt, turn-locked dialogue pill, the generic
//! engine-driven RPG modal (fine & arrest prompts, guild desk/board, tavern games, inn & cottage,
//! camping, gate & bounty-hunter encounters) and the black-market sell panel.
//!
//! Buttons reuse `ui::UiButton`, so clicks flow through the existing `UiAction` dispatch.

use crate::protocol::{ContractWire, RpgFrame};
use crate::state::{CoreSet, RpgClient, Session, SOCIAL_OPTIONS, StoryUi, TradeState, UiAction, UiState, ZONE_BANNER_LIFE_S};
use crate::ui::{BlocksWorld, UiButton};
use bevy::prelude::*;

const N_OPTS: usize = 14;
const N_SELL: usize = 10;
const N_TRACKER: usize = 4;

const CREAM: Color = Color::srgb(0.93, 0.89, 0.8);
const MUTED: Color = Color::srgb(0.62, 0.66, 0.74);
const GOLD: Color = Color::srgb(1.0, 0.86, 0.4);
const AMBER: Color = Color::srgb(0.95, 0.66, 0.26);
const CRIMSON: Color = Color::srgb(0.92, 0.26, 0.24);
const TEAL: Color = Color::srgb(0.5, 0.84, 0.86);
const GREEN: Color = Color::srgb(0.45, 0.85, 0.45);
const PANEL: Color = Color::srgba(0.06, 0.08, 0.12, 0.9);
const EDGE: Color = Color::srgb(0.32, 0.36, 0.46);
const BTN: Color = Color::srgb(0.16, 0.19, 0.26);

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
enum RpgNode {
    ZonePill,
    Hud,
    Tracker,
    TrackerRow(usize),
    GatePrompt,
    Convo,
    ZoneBanner,
    Modal,
    ModalOpt(usize),
    SocialModal,
    Sell,
    SellRow(usize),
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
enum RpgText {
    ZonePill,
    ZoneBannerTitle,
    ZoneBannerSub,
    HudTop,
    HudMeters,
    HudKeys,
    TrackerTitle,
    TrackerEmpty,
    TrackerRow(usize),
    GatePrompt,
    Convo,
    ModalTitle,
    ModalBody,
    ModalOpt(usize),
    SellTitle,
    SellName(usize),
}

pub struct RpgUiPlugin;

impl Plugin for RpgUiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_rpg_ui.after(crate::world_render::setup_world))
            .add_systems(Update, (update_rpg_nodes, update_rpg_texts).in_set(CoreSet::Present));
    }
}

fn font(size: f32) -> TextFont {
    TextFont {
        font_size: FontSize::Px(size),
        ..default()
    }
}

fn txt(kind: RpgText, size: f32, color: Color) -> impl Bundle {
    (Text::new(""), font(size), TextColor(color), kind)
}

fn action_button(action: UiAction, width: f32, label: RpgText) -> impl Bundle {
    (
        Node {
            width: Val::Px(width),
            min_height: Val::Px(28.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            justify_content: JustifyContent::FlexStart,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(BTN),
        BorderColor::all(EDGE),
        UiButton { action, base: BTN },
        children![(Text::new(""), font(12.0), TextColor(CREAM), label)],
    )
}

fn static_button(action: UiAction, text: String, width: f32) -> impl Bundle {
    (
        Node {
            width: Val::Px(width),
            min_height: Val::Px(26.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            justify_content: JustifyContent::FlexStart,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(BTN),
        BorderColor::all(EDGE),
        UiButton { action, base: BTN },
        children![(Text::new(text), font(12.0), TextColor(CREAM))],
    )
}

fn setup_rpg_ui(mut commands: Commands) {
    // ---------------- Left column (under the HP / weapon panel): zone pill, RPG HUD, tracker, gate prompt, convo pill ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(162.0),
                left: Val::Px(12.0),
                width: Val::Px(256.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(5.0),
                ..default()
            },
            GlobalZIndex(6),
        ))
        .with_children(|col| {
            // Zone / safety pill (e.g. `OAKWOOD VILLAGE | SAFE ZONE`).
            col.spawn((
                Node {
                    display: Display::None,
                    align_self: AlignSelf::FlexStart,
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.1, 0.16, 0.12, 0.92)),
                BorderColor::all(GREEN),
                RpgNode::ZonePill,
            ))
            .with_children(|p| {
                p.spawn(txt(RpgText::ZonePill, 11.0, GREEN));
            });

            col.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    padding: UiRect::axes(Val::Px(9.0), Val::Px(6.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(PANEL),
                BorderColor::all(EDGE),
                RpgNode::Hud,
            ))
            .with_children(|p| {
                p.spawn(txt(RpgText::HudTop, 11.0, CREAM));
                p.spawn(txt(RpgText::HudMeters, 11.0, TEAL));
                p.spawn(txt(RpgText::HudKeys, 10.0, MUTED));
            });

            // Contract tracker (toggled with T -> `guild_tracker`).
            col.spawn((
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    padding: UiRect::axes(Val::Px(9.0), Val::Px(6.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.07, 0.09, 0.07, 0.92)),
                BorderColor::all(GOLD),
                BlocksWorld,
                RpgNode::Tracker,
            ))
            .with_children(|p| {
                p.spawn(txt(RpgText::TrackerTitle, 11.0, GOLD));
                p.spawn(txt(RpgText::TrackerEmpty, 10.0, MUTED));
                for i in 0..N_TRACKER {
                    p.spawn((
                        Node {
                            display: Display::None,
                            ..default()
                        },
                        RpgNode::TrackerRow(i),
                    ))
                    .with_children(|r| {
                        r.spawn(txt(RpgText::TrackerRow(i), 10.0, CREAM));
                    });
                }
            });

            // Gate travel prompt (driven by `rpg.gate_here`).
            col.spawn((
                Node {
                    display: Display::None,
                    align_self: AlignSelf::FlexStart,
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.1, 0.14, 0.22, 0.94)),
                BorderColor::all(TEAL),
                RpgNode::GatePrompt,
            ))
            .with_children(|p| {
                p.spawn(txt(RpgText::GatePrompt, 11.0, GOLD));
            });

            col.spawn((
                Node {
                    display: Display::None,
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.12, 0.18, 0.14, 0.92)),
                BorderColor::all(GREEN),
                RpgNode::Convo,
            ))
            .with_children(|p| {
                p.spawn(txt(RpgText::Convo, 11.0, CREAM));
            });
        });

    // ---------------- Zone-entry banner (shown on `zone_change`) ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(108.0),
                width: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                ..default()
            },
            GlobalZIndex(10),
            RpgNode::ZoneBanner,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(3.0),
                    max_width: Val::Px(680.0),
                    padding: UiRect::axes(Val::Px(30.0), Val::Px(10.0)),
                    border: UiRect::vertical(Val::Px(2.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.06, 0.09, 0.12, 0.9)),
                BorderColor::all(GOLD),
            ))
            .with_children(|b| {
                b.spawn((Text::new("NOW ENTERING"), font(10.0), TextColor(AMBER)));
                b.spawn((
                    Text::new(""),
                    font(24.0),
                    TextColor(GOLD),
                    TextShadow::default(),
                    RpgText::ZoneBannerTitle,
                ));
                b.spawn((Text::new(""), font(12.0), TextColor(CREAM), RpgText::ZoneBannerSub));
            });
        });

    // ---------------- Generic RPG modal ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            GlobalZIndex(9),
            BlocksWorld,
            RpgNode::Modal,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(500.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(7.0),
                    padding: UiRect::all(Val::Px(14.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    margin: UiRect::bottom(Val::Px(100.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.07, 0.09, 0.13, 0.97)),
                BorderColor::all(AMBER),
            ))
            .with_children(|m| {
                m.spawn(txt(RpgText::ModalTitle, 16.0, GOLD));
                m.spawn(txt(RpgText::ModalBody, 12.0, CREAM));
                for i in 0..N_OPTS {
                    m.spawn((
                        Node {
                            display: Display::None,
                            ..default()
                        },
                        RpgNode::ModalOpt(i),
                    ))
                    .with_children(|r| {
                        r.spawn(action_button(UiAction::RpgOption(i), 470.0, RpgText::ModalOpt(i)));
                    });
                }
                m.spawn((
                    Node {
                        justify_content: JustifyContent::FlexEnd,
                        ..default()
                    },
                    children![(
                        Node {
                            width: Val::Px(120.0),
                            height: Val::Px(28.0),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(4.0)),
                            ..default()
                        },
                        BackgroundColor(BTN),
                        BorderColor::all(EDGE),
                        UiButton { action: UiAction::CloseModal, base: BTN },
                        children![(Text::new("Close (Esc)"), font(12.0), TextColor(MUTED))],
                    )],
                ));
            });
        });

    // ---------------- Client-side social menu (C) ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            GlobalZIndex(9),
            BlocksWorld,
            RpgNode::SocialModal,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(500.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    padding: UiRect::all(Val::Px(12.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    margin: UiRect::bottom(Val::Px(60.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.07, 0.09, 0.13, 0.97)),
                BorderColor::all(AMBER),
            ))
            .with_children(|m| {
                m.spawn((Text::new("SOCIAL"), font(16.0), TextColor(GOLD)));
                m.spawn((
                    Text::new("Choose a social action (1-9, or click any). Esc closes."),
                    font(11.0),
                    TextColor(CREAM),
                ));
                for (i, (label, action)) in SOCIAL_OPTIONS.iter().enumerate() {
                    m.spawn(static_button(*action, format!("{}. {}", i + 1, label), 470.0));
                }
                m.spawn(Node {
                    justify_content: JustifyContent::FlexEnd,
                    ..default()
                })
                .with_children(|r| {
                    r.spawn(static_button(UiAction::CloseOverlays, "Close (Esc)".into(), 120.0));
                });
            });
        });

    // ---------------- Black-market sell panel (beside the trade modal) ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                right: Val::Px(18.0),
                top: Val::Percent(28.0),
                width: Val::Px(300.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                padding: UiRect::all(Val::Px(10.0)),
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.1, 0.06, 0.06, 0.96)),
            BorderColor::all(CRIMSON),
            GlobalZIndex(9),
            BlocksWorld,
            RpgNode::Sell,
        ))
        .with_children(|p| {
            p.spawn(txt(RpgText::SellTitle, 13.0, GOLD));
            for i in 0..N_SELL {
                p.spawn((
                    Node {
                        display: Display::None,
                        ..default()
                    },
                    RpgNode::SellRow(i),
                ))
                .with_children(|r| {
                    r.spawn(action_button(UiAction::Sell(i), 280.0, RpgText::SellName(i)));
                });
            }
        });
}

/// Zone / safety pill text (`OAKWOOD VILLAGE | SAFE ZONE`, `WILDERNESS | DAY`, `WILDERNESS | NIGHT DANGER`).
pub fn zone_pill(fr: &RpgFrame) -> String {
    if fr.in_wilds() {
        if fr.night {
            "WILDERNESS | NIGHT DANGER".into()
        } else {
            "WILDERNESS | DAY".into()
        }
    } else {
        let name = if !fr.zone_name.trim().is_empty() {
            fr.zone_name.trim()
        } else if !fr.banner.trim().is_empty() {
            fr.banner.trim()
        } else {
            fr.zone_id.trim()
        };
        format!("{} | SAFE ZONE", name.to_uppercase())
    }
}

fn pretty_zone_name(id: &str) -> String {
    id.split(['_', '-'])
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `E: travel to …` prompt driven by `rpg.gate_here`.
pub fn gate_prompt(fr: &RpgFrame) -> Option<String> {
    let g = fr.gate_here.as_ref()?;
    let dest = if !g.to_zone.trim().is_empty() {
        pretty_zone_name(g.to_zone.trim())
    } else {
        g.label.trim().to_string()
    };
    if dest.is_empty() {
        None
    } else {
        Some(format!("E: travel to {dest}"))
    }
}

/// One tracker row: title, progress / status, optional delivery deadline.
pub fn contract_row(c: &ContractWire) -> String {
    let status = c.status.to_lowercase();
    let state = match status.as_str() {
        "ready" => "READY - turn in at guild desk".to_string(),
        "failed" => "FAILED".to_string(),
        _ => format!("{}/{}", c.progress, c.required),
    };
    let hours = c
        .hours_left
        .map(|h| format!("  ({:.1}h left)", h.max(0.0)))
        .unwrap_or_default();
    format!("{} - {}{}", c.title, state, hours)
}

fn frame_rpg(session: &Session) -> Option<&RpgFrame> {
    session.latest.as_ref().map(|f| &f.rpg)
}

fn update_rpg_nodes(
    time: Res<Time>,
    session: Res<Session>,
    rpg: Res<RpgClient>,
    trade: Res<TradeState>,
    ui: Res<UiState>,
    story_ui: Res<StoryUi>,
    mut nodes: Query<(&RpgNode, &mut Node)>,
) {
    let fr = frame_rpg(&session);
    let modal = rpg.modal.as_ref();
    let ending_open = story_ui.ending_open(&session).is_some();
    let now = time.elapsed_secs_f64();
    let zone_banner = rpg
        .zone_banner
        .as_ref()
        .is_some_and(|b| now - b.born_s < ZONE_BANNER_LIFE_S);
    let tracker_on = fr.is_some_and(|r| r.guild.tracker_visible);
    for (kind, mut node) in &mut nodes {
        let show = |b: bool| if b { Display::Flex } else { Display::None };
        let d = match *kind {
            RpgNode::ZonePill => show(ui.started && fr.is_some()),
            RpgNode::Hud => show(ui.started && fr.is_some()),
            RpgNode::Tracker => show(ui.started && tracker_on),
            RpgNode::TrackerRow(i) => show(ui.started && tracker_on && fr.is_some_and(|r| i < r.guild.active.len())),
            RpgNode::GatePrompt => show(ui.started && fr.and_then(gate_prompt).is_some()),
            RpgNode::Convo => show(ui.started && fr.is_some_and(|r| r.conversation.is_some())),
            RpgNode::ZoneBanner => show(ui.started && zone_banner),
            RpgNode::Modal => show(ui.started && modal.is_some()),
            RpgNode::ModalOpt(i) => show(modal.is_some_and(|m| i < m.options.len())),
            RpgNode::SocialModal => show(
                ui.started
                    && ui.social_open
                    && modal.is_none()
                    && !ending_open
                    && !session.player_downed(),
            ),
            RpgNode::Sell => show(trade.open.as_ref().is_some_and(|t| t.black_market || !t.sell.is_empty())),
            RpgNode::SellRow(i) => show(trade.open.as_ref().is_some_and(|t| i < t.sell.len())),
        };
        if node.display != d {
            node.display = d;
        }
    }
}

fn set(t: &mut Text, s: String) {
    if t.0 != s {
        t.0 = s;
    }
}

fn meter(name: &str, v: f32) -> String {
    let warn = if v >= 85.0 { "!" } else { "" };
    format!("{name} {:>3.0}{warn}", v)
}

fn update_rpg_texts(
    session: Res<Session>,
    rpg: Res<RpgClient>,
    trade: Res<TradeState>,
    time: Res<Time>,
    mut texts: Query<(&RpgText, &mut Text, &mut TextColor)>,
) {
    let Some(fr) = frame_rpg(&session) else { return };
    let modal = rpg.modal.as_ref();
    let now = time.elapsed_secs_f64();
    for (kind, mut text, mut color) in &mut texts {
        match *kind {
            RpgText::ZonePill => {
                set(&mut text, zone_pill(fr));
                color.0 = if fr.in_wilds() {
                    if fr.night { CRIMSON } else { AMBER }
                } else {
                    GREEN
                };
            }
            RpgText::ZoneBannerTitle => {
                if let Some(b) = &rpg.zone_banner {
                    set(&mut text, b.title.clone());
                    let age = now - b.born_s;
                    let a = ((ZONE_BANNER_LIFE_S - age) / 0.8).clamp(0.0, 1.0) as f32;
                    color.0 = GOLD.with_alpha(a);
                }
            }
            RpgText::ZoneBannerSub => {
                if let Some(b) = &rpg.zone_banner {
                    set(&mut text, b.subtitle.clone());
                    let age = now - b.born_s;
                    let a = ((ZONE_BANNER_LIFE_S - age) / 0.8).clamp(0.0, 1.0) as f32;
                    color.0 = CREAM.with_alpha(a);
                }
            }
            RpgText::HudTop => {
                let rep = &fr.reputation;
                let zone = if fr.in_wilds() {
                    "The Wilds (danger)".to_string()
                } else if fr.zone_name.trim().is_empty() {
                    "Safe zone".to_string()
                } else {
                    format!("{} (safe)", fr.zone_name.trim())
                };
                let wanted = if rep.wanted_level > 0 {
                    format!("WANTED {} | bounty {}s", rep.wanted_level, rep.bounty)
                } else {
                    "not wanted".into()
                };
                set(&mut text, format!(
                    "Day {} {} - {}\n{}\n{} | rep {} ({})",
                    fr.day.max(1),
                    fr.clock,
                    fr.time_block.replace('_', " "),
                    zone,
                    wanted,
                    rep.regional,
                    if rep.label.is_empty() { "unknown" } else { &rep.label }
                ));
                color.0 = if rep.wanted_level > 0 { CRIMSON } else { CREAM };
            }
            RpgText::HudMeters => {
                let s = &fr.survival;
                let mut line = format!(
                    "{}  {}\n{}  {}",
                    meter("Hunger", s.hunger),
                    meter("Thirst", s.thirst),
                    meter("Fatigue", s.fatigue),
                    meter("Drunk", s.drunk)
                );
                if fr.stolen_goods > 0 {
                    line.push_str(&format!("  | stolen goods {}", fr.stolen_goods));
                }
                if s.inn_room {
                    line.push_str("  | inn room");
                }
                if s.house_owned {
                    line.push_str("  | cottage");
                }
                set(&mut text, line);
                color.0 = if s.hunger >= 85.0 || s.thirst >= 85.0 || s.fatigue >= 85.0 { AMBER } else { TEAL };
            }
            RpgText::HudKeys => {
                let last = rpg
                    .last_action
                    .as_ref()
                    .filter(|(_, t)| now - t < 4.0)
                    .map(|(s, _)| format!("  >> {s}"))
                    .unwrap_or_default();
                set(&mut text, format!("Look: {}{last}", fr.appearance));
            }
            RpgText::TrackerTitle => {
                set(&mut text, format!("CONTRACT TRACKER (T) - {} active", fr.guild.active.len()));
            }
            RpgText::TrackerEmpty => {
                set(
                    &mut text,
                    if fr.guild.active.is_empty() {
                        if fr.guild.registered {
                            "No active contracts. Press G at the guild hall for the board.".into()
                        } else {
                            "No active contracts. Register at the guild hall (G).".into()
                        }
                    } else {
                        String::new()
                    },
                );
            }
            RpgText::TrackerRow(i) => {
                if let Some(c) = fr.guild.active.get(i) {
                    set(&mut text, contract_row(c));
                    let st = c.status.to_lowercase();
                    color.0 = if st == "ready" {
                        GREEN
                    } else if st == "failed" {
                        CRIMSON
                    } else {
                        CREAM
                    };
                }
            }
            RpgText::GatePrompt => {
                set(&mut text, gate_prompt(fr).unwrap_or_default());
            }
            RpgText::Convo => {
                if let Some(c) = fr.conversation.as_ref() {
                    let dots = if c.awaiting_reply { [".", "..", "..."][((now * 3.0) as usize) % 3] } else { "" };
                    set(&mut text, format!(
                        "Talking with {} - turn-locked{}",
                        c.name,
                        if c.awaiting_reply { format!(" (thinking{dots})") } else { " (your turn)".into() }
                    ));
                }
            }
            RpgText::ModalTitle => set(&mut text, modal.map(|m| m.title.clone()).unwrap_or_default()),
            RpgText::ModalBody => {
                let body = modal.map(|m| m.body.split(" [fine:").next().unwrap_or("").to_string()).unwrap_or_default();
                set(&mut text, body);
            }
            RpgText::ModalOpt(i) => {
                if let Some(o) = modal.and_then(|m| m.options.get(i)) {
                    set(&mut text, format!("{}. {}", i + 1, o.label));
                    color.0 = if o.enabled { CREAM } else { MUTED };
                }
            }
            RpgText::SellTitle => {
                let fence = trade.open.as_ref().is_some_and(|t| t.black_market);
                set(&mut text, if fence { "Fence: sell stolen goods" } else { "Sell loot & goods" }.into());
            }
            RpgText::SellName(i) => {
                if let Some(w) = trade.open.as_ref().and_then(|t| t.sell.get(i)) {
                    set(&mut text, format!("Sell {} for {} silver", w.name, w.price));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::GateHere;

    #[test]
    fn zone_pill_and_gate_prompt() {
        let mut fr = RpgFrame {
            zone: "town_safe".into(),
            zone_id: "oakwood_village".into(),
            zone_name: "Oakwood Village".into(),
            banner: "OAKWOOD VILLAGE".into(),
            ..Default::default()
        };
        assert_eq!(zone_pill(&fr), "OAKWOOD VILLAGE | SAFE ZONE");
        assert_eq!(gate_prompt(&fr), None);
        fr.zone = "wilderness".into();
        fr.zone_name = "The Wilds".into();
        fr.night = false;
        assert_eq!(zone_pill(&fr), "WILDERNESS | DAY");
        fr.night = true;
        assert_eq!(zone_pill(&fr), "WILDERNESS | NIGHT DANGER");
        fr.gate_here = Some(GateHere {
            id: "east_road_end".into(),
            label: "Road east to Guild Town".into(),
            to_zone: "guild_town".into(),
        });
        assert_eq!(gate_prompt(&fr).as_deref(), Some("E: travel to Guild Town"));
        fr.gate_here = Some(GateHere {
            id: "west_road_end".into(),
            label: "Road west to Oakwood Village".into(),
            to_zone: "oakwood_village".into(),
        });
        assert_eq!(gate_prompt(&fr).as_deref(), Some("E: travel to Oakwood Village"));
    }

    #[test]
    fn tracker_rows_show_progress_status_and_deadline() {
        let c = ContractWire {
            id: "hunt_wolves".into(),
            title: "Wolves by the East Fields".into(),
            progress: 1,
            required: 2,
            status: "active".into(),
            hours_left: Some(3.25),
            ..Default::default()
        };
        let row = contract_row(&c);
        assert!(row.contains("Wolves by the East Fields"));
        assert!(row.contains("1/2"));
        assert!(row.contains("3.2h left") || row.contains("3.3h left"));
        let ready = ContractWire {
            status: "ready".into(),
            hours_left: None,
            ..c.clone()
        };
        assert!(contract_row(&ready).contains("READY"));
    }
}
