//! Native Bevy UI: title overlay, world HUD, dialogue & action bar with free-text chat,
//! trade modal, inventory/journal drawer, toast stack, the F1 help overlay and the F2 AI Brain Inspector.
//!
//! Buttons are hit-tested directly against `ComputedNode` + `UiGlobalTransform` using the
//! physical cursor position, so the UI does not depend on any picking-backend semantics.

use crate::interp::{PlayerPredictor, SnapshotBuffer};
use crate::net::NetLink;
use crate::protocol::{HeatState, NpcState, PlayerState, WorldStateFrame};
use crate::state::*;
use crate::world_render::{Art, portrait_key_for};
use bevy::prelude::*;
use bevy::ui::UiGlobalTransform;
use bevy::window::PrimaryWindow;

// Palette
const INK: Color = Color::srgb(0.078, 0.098, 0.149);
const PANEL: Color = Color::srgba(0.078, 0.098, 0.149, 0.9);
const PANEL_EDGE: Color = Color::srgb(0.36, 0.27, 0.18);
const CREAM: Color = Color::srgb(0.93, 0.886, 0.8);
const AMBER: Color = Color::srgb(0.957, 0.635, 0.212);
const GOLD: Color = Color::srgb(1.0, 0.85, 0.49);
const CRIMSON: Color = Color::srgb(0.9, 0.2, 0.22);
const MUTED: Color = Color::srgb(0.6, 0.63, 0.68);
const TEAL: Color = Color::srgb(0.48, 0.64, 0.72);
const BTN: Color = Color::srgb(0.17, 0.2, 0.27);
const BTN_HOVER: Color = Color::srgb(0.29, 0.25, 0.19);
const BTN_COMBAT: Color = Color::srgb(0.3, 0.13, 0.13);
const BTN_GUARD: Color = Color::srgb(0.12, 0.25, 0.28);
const HP_RED: Color = Color::srgb(0.84, 0.16, 0.2);
const STAM_GREEN: Color = Color::srgb(0.42, 0.78, 0.36);
const GREEN: Color = Color::srgb(0.4, 0.82, 0.42);
const PURPLE: Color = Color::srgb(0.66, 0.5, 0.9);
const BAR_BG: Color = Color::srgb(0.1, 0.1, 0.14);
const TASK_AMBER: Color = Color::srgb(0.93, 0.78, 0.55);
const BTN_SOCIAL: Color = Color::srgb(0.16, 0.24, 0.2);
const BTN_FINE: Color = Color::srgb(0.22, 0.2, 0.17);
const BTN_FINE_HOT: Color = Color::srgb(0.5, 0.3, 0.08);

/// Marker: a visible UI panel that swallows world clicks.
#[derive(Component)]
pub struct BlocksWorld;

#[derive(Component)]
pub struct UiButton {
    pub action: UiAction,
    pub base: Color,
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
enum TextKind {
    TitleBackend,
    TitleStatus,
    Beat,
    Clock,
    Silver,
    Perf,
    Net,
    Name,
    Role,
    Status,
    ChatLine(usize),
    Input,
    Inventory,
    Journal(usize),
    InsHeader,
    InsBadges,
    InsActivity,
    InsSpace,
    InsThought,
    InsBarLabel(usize),
    InsMemory,
    TradeName,
    TradeRole,
    TradeBadge,
    WareName(usize),
    WareDesc(usize),
    WareBuy(usize),
    Toast(usize),
    MuteLabel,
    HpLabel,
    StamLabel,
    WeaponName,
    Buff(usize),
    StoryAct,
    StoryTitle,
    Objective(usize),
    Factions,
    QuickQty(usize),
    BagName(usize),
    BagDesc(usize),
    BagUse(usize),
    BagLegacy,
    InsCombat,
    InsGoal,
    InsSecret,
    BannerTitle,
    BannerSub,
    EndTitle,
    EndBranch,
    EndDecided,
    EndEpilogue,
    KoText,
    HeatTitle,
    HeatHint,
    EventPill,
    Task,
    RelBadge,
    FineLabel,
    InsLiving,
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
enum NodeKind {
    Title,
    Help,
    Journal,
    Inspector,
    Trade,
    Toast(usize),
    WareRow(usize),
    BeatPill,
    NetPill,
    StatusDot,
    InsBarFill(usize),
    InputBox,
    TradeBadge,
    HpFill,
    StamFill,
    BuffPill(usize),
    StoryPanel,
    QuickSlot(usize),
    BagRow(usize),
    BagShow(usize),
    Banner,
    Ending,
    KnockedOut,
    HeatBanner,
    HeatStar(usize),
    HeatSearch,
    HeatSearchFill,
    EventPill,
    RelBadge,
    FineButton,
}

#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
enum ImageKind {
    Portrait,
    TradePortrait,
    WeaponIcon,
    QuickIcon(usize),
    BagIcon(usize),
}

const N_CHAT: usize = 9;
const N_JOURNAL: usize = 6;
const N_BUFFS: usize = 4;
const N_OBJECTIVES: usize = 4;
const N_QUICK: usize = QUICKBAR_SLOTS;
const N_BAG: usize = 14;
const N_WARES: usize = 10;
const BAR_LABELS: [&str; 6] = [
    "FEAR",
    "TRUST",
    "URGENCY",
    "AGGRESSION",
    "STRESS",
    "PATIENCE",
];

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_ui.after(crate::world_render::setup_world))
            .add_systems(
                Update,
                ui_buttons
                    .in_set(CoreSet::Input)
                    .before(crate::state::keyboard_input),
            )
            .add_systems(
                Update,
                (update_nodes, update_texts, update_images).in_set(CoreSet::Present),
            );
    }
}

fn font(size: f32) -> TextFont {
    TextFont {
        font_size: FontSize::Px(size),
        ..default()
    }
}

fn pill(bg: Color) -> impl Bundle {
    (
        Node {
            padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(10.0)),
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(bg),
        BorderColor::all(PANEL_EDGE),
    )
}

fn button(action: UiAction, text: &str, width: f32) -> impl Bundle {
    (
        Node {
            width: Val::Px(width),
            height: Val::Px(30.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(BTN),
        BorderColor::all(PANEL_EDGE),
        UiButton { action, base: BTN },
        children![(Text::new(text), font(12.0), TextColor(CREAM))],
    )
}

fn small_button(action: UiAction, text: &str, width: f32, base: Color) -> impl Bundle {
    (
        Node {
            width: Val::Px(width),
            height: Val::Px(26.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(base),
        BorderColor::all(PANEL_EDGE),
        UiButton { action, base },
        children![(Text::new(text), font(11.0), TextColor(CREAM))],
    )
}

/// A labelled horizontal vitals bar (`fill` is the `NodeKind` of the inner fill node).
fn vitals_bar(parent: &mut ChildSpawnerCommands, fill: NodeKind, color: Color, label: TextKind, text: &str) {
    parent
        .spawn(Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .with_children(|r| {
            r.spawn((
                Node {
                    width: Val::Px(176.0),
                    height: Val::Px(12.0),
                    padding: UiRect::all(Val::Px(1.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(2.0)),
                    overflow: Overflow::clip(),
                    ..default()
                },
                BackgroundColor(BAR_BG),
                BorderColor::all(INK),
            ))
            .with_children(|b| {
                b.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(color),
                    fill,
                ));
            });
            r.spawn((Text::new(text), font(11.0), TextColor(CREAM), label));
        });
}

fn modal_button(action: UiAction, text: &str, width: f32, base: Color) -> impl Bundle {
    (
        Node {
            width: Val::Px(width),
            height: Val::Px(40.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(2.0)),
            border_radius: BorderRadius::all(Val::Px(5.0)),
            ..default()
        },
        BackgroundColor(base),
        BorderColor::all(GOLD),
        UiButton { action, base },
        children![(Text::new(text), font(14.0), TextColor(GOLD))],
    )
}

fn panel() -> (BackgroundColor, BorderColor, BlocksWorld) {
    (
        BackgroundColor(PANEL),
        BorderColor::all(PANEL_EDGE),
        BlocksWorld,
    )
}

fn setup_ui(mut commands: Commands, art: Res<Art>) {
    // ---------------- HUD (top-left) ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(12.0),
                top: Val::Px(10.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
            GlobalZIndex(5),
            BlocksWorld,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    ..default()
                },
                BlocksWorld,
            ))
            .with_children(|row| {
                row.spawn((pill(Color::srgb(0.2, 0.3, 0.45)), NodeKind::BeatPill))
                    .with_children(|p| {
                        p.spawn((
                            Text::new("BEAT: CALM"),
                            font(13.0),
                            TextColor(CREAM),
                            TextKind::Beat,
                        ));
                    });
                row.spawn(pill(PANEL)).with_children(|p| {
                    p.spawn((
                        Text::new("17:40"),
                        font(13.0),
                        TextColor(GOLD),
                        TextKind::Clock,
                    ));
                });
                row.spawn(pill(PANEL)).with_children(|p| {
                    p.spawn((
                        Text::new("SILVER 24s"),
                        font(13.0),
                        TextColor(Color::srgb(0.85, 0.87, 0.9)),
                        TextKind::Silver,
                    ));
                });
                row.spawn(pill(PANEL)).with_children(|p| {
                    p.spawn((
                        Text::new("FPS --"),
                        font(13.0),
                        TextColor(TEAL),
                        TextKind::Perf,
                    ));
                });
                row.spawn((pill(Color::srgb(0.45, 0.12, 0.12)), NodeKind::NetPill))
                    .with_children(|p| {
                        p.spawn((
                            Text::new("OFFLINE"),
                            font(12.0),
                            TextColor(CREAM),
                            TextKind::Net,
                        ));
                    });
            });
            root.spawn((
                Text::new("WASD move  LMB/Q attack  RMB block/parry  E interact  M shop  Tab bag  F1 help"),
                font(11.0),
                TextColor(MUTED),
                TextShadow::default(),
            ));
            // Player vitals: HP, stamina, equipped weapon, buffs.
            root.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(5.0),
                    padding: UiRect::all(Val::Px(8.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(5.0)),
                    width: Val::Px(300.0),
                    ..default()
                },
                panel(),
            ))
            .with_children(|v| {
                vitals_bar(v, NodeKind::HpFill, HP_RED, TextKind::HpLabel, "HP 100/100");
                vitals_bar(v, NodeKind::StamFill, STAM_GREEN, TextKind::StamLabel, "STAM 100/100");
                v.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|r| {
                    r.spawn((
                        Node {
                            width: Val::Px(36.0),
                            height: Val::Px(36.0),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(3.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(INK),
                        BorderColor::all(AMBER),
                    ))
                    .with_children(|f| {
                        f.spawn((
                            ImageNode::new(art.item_icon("worn_sword")),
                            Node {
                                width: Val::Px(32.0),
                                height: Val::Px(32.0),
                                ..default()
                            },
                            ImageKind::WeaponIcon,
                        ));
                    });
                    r.spawn((Text::new("Bare fists"), font(12.0), TextColor(GOLD), TextKind::WeaponName));
                });
                v.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::Wrap,
                    column_gap: Val::Px(5.0),
                    row_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|r| {
                    for i in 0..N_BUFFS {
                        r.spawn((
                            Node {
                                display: Display::None,
                                padding: UiRect::axes(Val::Px(7.0), Val::Px(2.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(8.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.14, 0.26, 0.3)),
                            BorderColor::all(TEAL),
                            NodeKind::BuffPill(i),
                        ))
                        .with_children(|b| {
                            b.spawn((Text::new(""), font(10.0), TextColor(CREAM), TextKind::Buff(i)));
                        });
                    }
                });
            });
        });

    // ---------------- Right column: heat banner, story panel, F2 inspector ----------------
    // One flex column so the Wanted banner pushes the story / inspector down instead of overlapping.
    let right_col = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(12.0),
                top: Val::Px(52.0),
                bottom: Val::Px(206.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::FlexEnd,
                row_gap: Val::Px(6.0),
                ..default()
            },
            GlobalZIndex(6),
        ))
        .id();
    commands.entity(right_col).with_children(|col| {
        col.spawn((
            Node {
                display: Display::None,
                width: Val::Px(300.0),
                flex_shrink: 0.0,
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(7.0)),
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(5.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.3, 0.05, 0.06, 0.92)),
            BorderColor::all(CRIMSON),
            BlocksWorld,
            NodeKind::HeatBanner,
        ))
        .with_children(|h| {
            h.spawn(Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|r| {
                r.spawn((
                    Text::new(""),
                    font(13.0),
                    TextColor(GOLD),
                    TextShadow::default(),
                    Node {
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        ..default()
                    },
                    TextKind::HeatTitle,
                ));
                r.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(3.0),
                    flex_shrink: 0.0,
                    ..default()
                })
                .with_children(|stars| {
                    for i in 0..3 {
                        stars.spawn((
                            Node {
                                width: Val::Px(10.0),
                                height: Val::Px(10.0),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(2.0)),
                                ..default()
                            },
                            BackgroundColor(BAR_BG),
                            BorderColor::all(GOLD),
                            NodeKind::HeatStar(i),
                        ));
                    }
                });
            });
            h.spawn((Text::new(""), font(10.0), TextColor(CREAM), TextKind::HeatHint));
            h.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    height: Val::Px(6.0),
                    padding: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(2.0)),
                    overflow: Overflow::clip(),
                    ..default()
                },
                BackgroundColor(BAR_BG),
                NodeKind::HeatSearch,
            ))
            .with_children(|b| {
                b.spawn((
                    Node {
                        width: Val::Percent(0.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(AMBER),
                    NodeKind::HeatSearchFill,
                ));
            });
        });
    });
    commands
        .spawn((
            Node {
                display: Display::None,
                width: Val::Px(300.0),
                flex_shrink: 0.0,
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                padding: UiRect::all(Val::Px(10.0)),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(5.0)),
                ..default()
            },
            panel(),
            NodeKind::StoryPanel,
            ChildOf(right_col),
        ))
        .with_children(|p| {
            p.spawn((Text::new("ACT I"), font(10.0), TextColor(MUTED), TextKind::StoryAct));
            p.spawn((Text::new("Shadows Before the Bell"), font(15.0), TextColor(GOLD), TextKind::StoryTitle));
            for i in 0..N_OBJECTIVES {
                p.spawn((Text::new(""), font(11.0), TextColor(CREAM), TextKind::Objective(i)));
            }
            p.spawn((
                Text::new(""),
                font(10.0),
                TextColor(TEAL),
                TextKind::Factions,
                Node {
                    margin: UiRect::top(Val::Px(3.0)),
                    ..default()
                },
            ));
        });

    // ---------------- Quick-item hotbar (keys 5-8) ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(202.0),
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::Center,
                column_gap: Val::Px(6.0),
                ..default()
            },
            GlobalZIndex(5),
        ))
        .with_children(|row| {
            for i in 0..N_QUICK {
                row.spawn((
                    Node {
                        width: Val::Px(50.0),
                        height: Val::Px(50.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(2.0)),
                        border_radius: BorderRadius::all(Val::Px(5.0)),
                        ..default()
                    },
                    BackgroundColor(PANEL),
                    BorderColor::all(PANEL_EDGE),
                    BlocksWorld,
                    UiButton {
                        action: UiAction::UseQuickbar(i),
                        base: PANEL,
                    },
                    NodeKind::QuickSlot(i),
                ))
                .with_children(|slot| {
                    slot.spawn((
                        ImageNode::new(Handle::default()),
                        Node {
                            width: Val::Px(32.0),
                            height: Val::Px(32.0),
                            ..default()
                        },
                        ImageKind::QuickIcon(i),
                    ));
                    slot.spawn((
                        Text::new(format!("{}", i + 1)),
                        font(10.0),
                        TextColor(GOLD),
                        TextShadow::default(),
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(3.0),
                            top: Val::Px(1.0),
                            ..default()
                        },
                    ));
                    slot.spawn((
                        Text::new(""),
                        font(10.0),
                        TextColor(CREAM),
                        TextShadow::default(),
                        Node {
                            position_type: PositionType::Absolute,
                            right: Val::Px(3.0),
                            bottom: Val::Px(1.0),
                            ..default()
                        },
                        TextKind::QuickQty(i),
                    ));
                });
            }
        });

    // ---------------- Toast stack (top-center) ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(64.0),
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(6.0),
                ..default()
            },
            GlobalZIndex(9),
        ))
        .with_children(|root| {
            // Live world encounter callout (compact, non-blocking).
            root.spawn((
                Node {
                    display: Display::None,
                    max_width: Val::Px(560.0),
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(3.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.12, 0.1, 0.06, 0.82)),
                BorderColor::all(Color::srgba(1.0, 0.85, 0.49, 0.6)),
                NodeKind::EventPill,
            ))
            .with_children(|t| {
                t.spawn((Text::new(""), font(11.0), TextColor(GOLD), TextKind::EventPill));
            });
            for i in 0..MAX_TOASTS {
                root.spawn((
                    Node {
                        display: Display::None,
                        max_width: Val::Px(620.0),
                        padding: UiRect::axes(Val::Px(14.0), Val::Px(6.0)),
                        border: UiRect::left(Val::Px(4.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        ..default()
                    },
                    BackgroundColor(PANEL),
                    BorderColor::all(AMBER),
                    NodeKind::Toast(i),
                ))
                .with_children(|t| {
                    t.spawn((
                        Text::new(""),
                        font(13.0),
                        TextColor(CREAM),
                        TextKind::Toast(i),
                    ));
                });
            }
        });

    // ---------------- Bottom dialogue & action bar ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(10.0),
                right: Val::Px(10.0),
                bottom: Val::Px(10.0),
                height: Val::Px(184.0),
                flex_direction: FlexDirection::Row,
                column_gap: Val::Px(10.0),
                padding: UiRect::all(Val::Px(10.0)),
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            panel(),
            GlobalZIndex(5),
        ))
        .with_children(|bar| {
            // Portrait + identity.
            bar.spawn(Node {
                width: Val::Px(210.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                ..default()
            })
            .with_children(|col| {
                col.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::FlexStart,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|top| {
                    top.spawn((
                        Node {
                            width: Val::Px(68.0),
                            height: Val::Px(68.0),
                            flex_shrink: 0.0,
                            border: UiRect::all(Val::Px(2.0)),
                            border_radius: BorderRadius::all(Val::Px(3.0)),
                            ..default()
                        },
                        BorderColor::all(AMBER),
                        BackgroundColor(INK),
                    ))
                    .with_children(|f| {
                        f.spawn((
                            ImageNode::new(art.portrait("townsfolk")),
                            Node {
                                width: Val::Px(64.0),
                                height: Val::Px(64.0),
                                ..default()
                            },
                            ImageKind::Portrait,
                        ));
                    });
                    // Relationship badge (Trusted / Friendly / Neutral / Wary / Hostile).
                    top.spawn((
                        Node {
                            display: Display::None,
                            padding: UiRect::axes(Val::Px(7.0), Val::Px(2.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(8.0)),
                            margin: UiRect::top(Val::Px(2.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.25, 0.27, 0.33)),
                        BorderColor::all(PANEL_EDGE),
                        NodeKind::RelBadge,
                    ))
                    .with_children(|b| {
                        b.spawn((Text::new(""), font(10.0), TextColor(CREAM), TextKind::RelBadge));
                    });
                });
                col.spawn((
                    Text::new("No one in earshot"),
                    font(15.0),
                    TextColor(GOLD),
                    TextKind::Name,
                ));
                col.spawn((
                    Text::new("Walk up to a local"),
                    font(11.0),
                    TextColor(MUTED),
                    TextKind::Role,
                ));
                col.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|r| {
                    r.spawn((
                        Node {
                            width: Val::Px(9.0),
                            height: Val::Px(9.0),
                            border_radius: BorderRadius::all(Val::Px(5.0)),
                            ..default()
                        },
                        BackgroundColor(MUTED),
                        NodeKind::StatusDot,
                    ));
                    r.spawn((
                        Text::new("-"),
                        font(11.0),
                        TextColor(CREAM),
                        TextKind::Status,
                    ));
                });
                // Live task + mood ("Hawking smoked herring - warm").
                col.spawn((
                    Text::new(""),
                    font(11.0),
                    TextColor(TASK_AMBER),
                    TextLayout::no_wrap(),
                    Node {
                        overflow: Overflow::clip(),
                        max_width: Val::Px(210.0),
                        ..default()
                    },
                    TextKind::Task,
                ));
            });

            // Chat log + input.
            bar.spawn(Node {
                flex_grow: 1.0,
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                min_width: Val::Px(200.0),
                ..default()
            })
            .with_children(|col| {
                col.spawn(Node {
                    flex_grow: 1.0,
                    flex_direction: FlexDirection::Column,
                    justify_content: JustifyContent::FlexEnd,
                    overflow: Overflow::clip(),
                    ..default()
                })
                .with_children(|log| {
                    for i in 0..N_CHAT {
                        log.spawn((
                            Text::new(""),
                            font(12.0),
                            TextColor(CREAM),
                            TextKind::ChatLine(i),
                        ));
                    }
                });
                col.spawn((
                    Node {
                        height: Val::Px(28.0),
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        align_items: AlignItems::Center,
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    BackgroundColor(INK),
                    BorderColor::all(PANEL_EDGE),
                    NodeKind::InputBox,
                    UiButton {
                        action: UiAction::FocusInput,
                        base: INK,
                    },
                ))
                .with_children(|b| {
                    b.spawn((
                        Text::new("Press E to talk..."),
                        font(13.0),
                        TextColor(MUTED),
                        TextLayout::no_wrap(),
                        TextKind::Input,
                    ));
                });
            });

            // Actions: combat row + social rows.
            bar.spawn(Node {
                width: Val::Px(346.0),
                flex_shrink: 0.0,
                flex_direction: FlexDirection::Row,
                flex_wrap: FlexWrap::Wrap,
                column_gap: Val::Px(6.0),
                row_gap: Val::Px(5.0),
                align_content: AlignContent::FlexStart,
                ..default()
            })
            .with_children(|grid| {
                grid.spawn(small_button(UiAction::Talk, "E Interact", 80.0, BTN));
                grid.spawn(small_button(UiAction::Attack, "LMB Slash", 80.0, BTN_COMBAT));
                grid.spawn(small_button(UiAction::Heavy, "Q/MMB Heavy", 80.0, BTN_COMBAT));
                grid.spawn(small_button(UiAction::Parry, "RMB Guard", 80.0, BTN_GUARD));
                grid.spawn(small_button(UiAction::Dodge, "Space Dodge", 80.0, BTN_GUARD));
                grid.spawn(small_button(UiAction::UseSelectedQuickbar, "F Use Item", 80.0, BTN));
                grid.spawn(small_button(UiAction::QuickHeal, "R Heal", 80.0, BTN));
                grid.spawn(small_button(UiAction::SocialMenu, "C Social", 80.0, BTN_SOCIAL));
                grid.spawn(small_button(UiAction::Guild, "G Guild", 80.0, BTN));
                grid.spawn(small_button(UiAction::GuildTracker, "T Contracts", 80.0, BTN));
                grid.spawn(small_button(UiAction::SurvivalMenu, "V Daily", 80.0, BTN));
                grid.spawn(small_button(UiAction::CampMenu, "X Camp", 80.0, BTN));
                grid.spawn(small_button(UiAction::Sleep, "Z Sleep", 80.0, BTN));
                grid.spawn(small_button(UiAction::Steal, "B Steal", 80.0, BTN));
                grid.spawn(small_button(UiAction::Journal, "Tab Bag", 80.0, BTN));
                grid.spawn(small_button(UiAction::Trade, "M Shop", 80.0, BTN));
                grid.spawn((
                    Node {
                        width: Val::Px(80.0),
                        height: Val::Px(26.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        ..default()
                    },
                    BackgroundColor(BTN_FINE),
                    BorderColor::all(PANEL_EDGE),
                    UiButton {
                        action: UiAction::Surrender,
                        base: BTN_FINE,
                    },
                    NodeKind::FineButton,
                    children![(Text::new("Fine/Pay"), font(11.0), TextColor(CREAM), TextKind::FineLabel)],
                ));
                grid.spawn(small_button(UiAction::Help, "F1 Help", 80.0, BTN));
                grid.spawn(small_button(UiAction::Inspector, "F2 Brain", 80.0, BTN));
                grid.spawn((
                    Node {
                        width: Val::Px(80.0),
                        height: Val::Px(26.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        ..default()
                    },
                    BackgroundColor(BTN),
                    BorderColor::all(PANEL_EDGE),
                    UiButton {
                        action: UiAction::Mute,
                        base: BTN,
                    },
                    children![(
                        Text::new("F3 Audio"),
                        font(11.0),
                        TextColor(CREAM),
                        TextKind::MuteLabel
                    )],
                ));
                grid.spawn(small_button(UiAction::Reset, "F5 Reset", 80.0, BTN));
            });
        });

    // ---------------- Bag / story / journal drawer ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                left: Val::Px(10.0),
                top: Val::Px(176.0),
                bottom: Val::Px(206.0),
                width: Val::Px(420.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                padding: UiRect::all(Val::Px(12.0)),
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                overflow: Overflow::clip(),
                ..default()
            },
            panel(),
            GlobalZIndex(6),
            NodeKind::Journal,
        ))
        .with_children(|d| {
            d.spawn((Text::new("KAEL'S BAG"), font(14.0), TextColor(GOLD)));
            d.spawn((
                Text::new("-"),
                font(11.0),
                TextColor(CREAM),
                TextKind::Inventory,
            ));
            for i in 0..N_BAG {
                d.spawn((
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        padding: UiRect::all(Val::Px(3.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.04)),
                    NodeKind::BagRow(i),
                ))
                .with_children(|r| {
                    r.spawn((
                        ImageNode::new(Handle::default()),
                        Node {
                            width: Val::Px(32.0),
                            height: Val::Px(32.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        ImageKind::BagIcon(i),
                    ));
                    r.spawn(Node {
                        flex_direction: FlexDirection::Column,
                        flex_grow: 1.0,
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        row_gap: Val::Px(1.0),
                        overflow: Overflow::clip(),
                        ..default()
                    })
                    .with_children(|c| {
                        c.spawn((Text::new(""), font(12.0), TextColor(CREAM), TextKind::BagName(i)));
                        c.spawn((Text::new(""), font(10.0), TextColor(MUTED), TextKind::BagDesc(i)));
                    });
                    r.spawn((
                        Node {
                            width: Val::Px(58.0),
                            height: Val::Px(22.0),
                            flex_shrink: 0.0,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(4.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.3, 0.22, 0.1)),
                        BorderColor::all(AMBER),
                        UiButton {
                            action: UiAction::UseItem(i),
                            base: Color::srgb(0.3, 0.22, 0.1),
                        },
                    ))
                    .with_children(|b| {
                        b.spawn((Text::new("Use"), font(11.0), TextColor(GOLD), TextKind::BagUse(i)));
                    });
                    r.spawn((
                        Node {
                            width: Val::Px(58.0),
                            height: Val::Px(22.0),
                            flex_shrink: 0.0,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(4.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.16, 0.2, 0.3)),
                        BorderColor::all(TEAL),
                        UiButton {
                            action: UiAction::GiveItem(i),
                            base: Color::srgb(0.16, 0.2, 0.3),
                        },
                        NodeKind::BagShow(i),
                    ))
                    .with_children(|b| {
                        b.spawn((Text::new("Show"), font(11.0), TextColor(CREAM)));
                    });
                });
            }
            d.spawn((Text::new(""), font(11.0), TextColor(CREAM), TextKind::BagLegacy));
            d.spawn((
                Text::new("JOURNAL"),
                font(14.0),
                TextColor(GOLD),
                Node {
                    margin: UiRect::top(Val::Px(6.0)),
                    ..default()
                },
            ));
            for i in 0..N_JOURNAL {
                d.spawn((
                    Text::new(""),
                    font(11.0),
                    TextColor(CREAM),
                    TextKind::Journal(i),
                ));
            }
        });

    // ---------------- F2 AI Brain Inspector (right column, below the heat banner) ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                width: Val::Px(380.0),
                flex_grow: 1.0,
                flex_shrink: 1.0,
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(5.0),
                padding: UiRect::all(Val::Px(12.0)),
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                overflow: Overflow::clip(),
                ..default()
            },
            panel(),
            NodeKind::Inspector,
            ChildOf(right_col),
        ))
        .with_children(|d| {
            d.spawn((Text::new("AI BRAIN INSPECTOR"), font(14.0), TextColor(GOLD)));
            d.spawn((
                Text::new(""),
                font(11.0),
                TextColor(TEAL),
                TextKind::InsHeader,
            ));
            d.spawn((
                Text::new(""),
                font(12.0),
                TextColor(CREAM),
                TextKind::InsBadges,
            ));
            d.spawn((Text::new(""), font(11.0), TextColor(Color::srgb(1.0, 0.6, 0.55)), TextKind::InsCombat));
            d.spawn((Text::new(""), font(11.0), TextColor(GOLD), TextKind::InsGoal));
            d.spawn((Text::new(""), font(11.0), TextColor(Color::srgb(0.85, 0.78, 0.98)), TextKind::InsSecret));
            d.spawn((
                Text::new(""),
                font(11.0),
                TextColor(CREAM),
                TextKind::InsActivity,
            ));
            d.spawn((Text::new(""), font(11.0), TextColor(TASK_AMBER), TextKind::InsLiving));
            d.spawn((
                Text::new(""),
                font(11.0),
                TextColor(CREAM),
                TextKind::InsSpace,
            ));
            d.spawn((
                Node {
                    padding: UiRect::all(Val::Px(6.0)),
                    border: UiRect::left(Val::Px(3.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.25, 0.18, 0.35, 0.6)),
                BorderColor::all(Color::srgb(0.66, 0.5, 0.9)),
            ))
            .with_children(|b| {
                b.spawn((
                    Text::new(""),
                    font(11.0),
                    TextColor(Color::srgb(0.85, 0.8, 0.95)),
                    TextKind::InsThought,
                ));
            });
            for i in 0..6 {
                d.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|r| {
                    r.spawn((
                        Text::new(BAR_LABELS[i]),
                        font(10.0),
                        TextColor(MUTED),
                        Node {
                            width: Val::Px(120.0),
                            ..default()
                        },
                        TextKind::InsBarLabel(i),
                    ));
                    r.spawn((
                        Node {
                            flex_grow: 1.0,
                            height: Val::Px(8.0),
                            border_radius: BorderRadius::all(Val::Px(3.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.12, 0.14, 0.2)),
                    ))
                    .with_children(|bar| {
                        bar.spawn((
                            Node {
                                width: Val::Percent(0.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(AMBER),
                            NodeKind::InsBarFill(i),
                        ));
                    });
                });
            }
            d.spawn((
                Text::new(""),
                font(11.0),
                TextColor(CREAM),
                TextKind::InsMemory,
            ));
        });

    // ---------------- Trade modal ----------------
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
            GlobalZIndex(8),
            BlocksWorld,
            NodeKind::Trade,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(470.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(14.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    margin: UiRect::bottom(Val::Px(120.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.078, 0.098, 0.149, 0.97)),
                BorderColor::all(AMBER),
                BlocksWorld,
            ))
            .with_children(|m| {
                m.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(10.0),
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|h| {
                    h.spawn((
                        ImageNode::new(art.portrait("merchant")),
                        Node {
                            width: Val::Px(64.0),
                            height: Val::Px(64.0),
                            ..default()
                        },
                        ImageKind::TradePortrait,
                    ));
                    h.spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(3.0),
                        flex_grow: 1.0,
                        ..default()
                    })
                    .with_children(|c| {
                        c.spawn((
                            Text::new(""),
                            font(16.0),
                            TextColor(GOLD),
                            TextKind::TradeName,
                        ));
                        c.spawn((
                            Text::new(""),
                            font(11.0),
                            TextColor(MUTED),
                            TextKind::TradeRole,
                        ));
                        c.spawn((pill(Color::srgb(0.2, 0.35, 0.25)), NodeKind::TradeBadge))
                            .with_children(|p| {
                                p.spawn((
                                    Text::new(""),
                                    font(11.0),
                                    TextColor(CREAM),
                                    TextKind::TradeBadge,
                                ));
                            });
                    });
                });
                for i in 0..N_WARES {
                    m.spawn((
                        Node {
                            display: Display::None,
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(8.0),
                            padding: UiRect::all(Val::Px(6.0)),
                            border_radius: BorderRadius::all(Val::Px(4.0)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.04)),
                        NodeKind::WareRow(i),
                    ))
                    .with_children(|r| {
                        r.spawn(Node {
                            flex_direction: FlexDirection::Column,
                            flex_grow: 1.0,
                            row_gap: Val::Px(2.0),
                            ..default()
                        })
                        .with_children(|c| {
                            c.spawn((
                                Text::new(""),
                                font(13.0),
                                TextColor(CREAM),
                                TextKind::WareName(i),
                            ));
                            c.spawn((
                                Text::new(""),
                                font(10.0),
                                TextColor(MUTED),
                                TextKind::WareDesc(i),
                            ));
                        });
                        r.spawn((
                            Node {
                                width: Val::Px(92.0),
                                height: Val::Px(30.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(4.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.3, 0.22, 0.1)),
                            BorderColor::all(AMBER),
                            UiButton {
                                action: UiAction::Buy(i),
                                base: Color::srgb(0.3, 0.22, 0.1),
                            },
                        ))
                        .with_children(|b| {
                            b.spawn((
                                Text::new("Buy"),
                                font(12.0),
                                TextColor(GOLD),
                                TextKind::WareBuy(i),
                            ));
                        });
                    });
                }
                m.spawn(Node {
                    justify_content: JustifyContent::FlexEnd,
                    ..default()
                })
                .with_children(|r| {
                    r.spawn(button(UiAction::CloseTrade, "Close (Esc)", 120.0));
                });
            });
        });

    // ---------------- Help / controls overlay (F1) ----------------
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
            BackgroundColor(Color::srgba(0.02, 0.03, 0.06, 0.72)),
            GlobalZIndex(13),
            BlocksWorld,
            NodeKind::Help,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(620.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(18.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.078, 0.098, 0.149, 0.98)),
                BorderColor::all(GOLD),
            ))
            .with_children(|m| {
                m.spawn((Text::new("CONTROLS (F1 / Esc to close)"), font(18.0), TextColor(GOLD)));
                m.spawn((
                    Text::new(
                        "MOUSE\n\
                         Left click  sword swing (UI clicks do not swing)   Right click (hold)  shield block\n\
                         Middle click  heavy cleave   Mouse wheel  cycle quickbar slot\n\
                         \n\
                         KEYBOARD (left hand)\n\
                         WASD  move   Shift (hold)  sprint   Ctrl (hold)  block   Space  dodge roll\n\
                         E  interact / talk / loot / gather / gate travel   Enter  talk (alias)\n\
                         Q / Middle click  heavy cleave   R  quick heal   F  use selected quickbar item\n\
                         1-6  quickbar slots   C  social menu   G  guild desk / board   T  contract tracker\n\
                         M -- Trade / open merchant shop\n\
                         Tab  bag & journal   X  camp menu   Z  sleep   V  daily life   `  tavern games   B  steal\n\
                         Esc  close modal / panel / chat   F1  help   F2  AI brain   F3  mute   F4  shift beat   F5  reset\n\
                         In a menu: 1-9 or click pick an option, Esc closes",
                    ),
                    font(13.0),
                    TextColor(CREAM),
                ));
            });
        });

    // ---------------- Story branch banner (non-blocking) ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(150.0),
                width: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                ..default()
            },
            GlobalZIndex(9),
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(3.0),
                    max_width: Val::Px(640.0),
                    padding: UiRect::axes(Val::Px(26.0), Val::Px(10.0)),
                    border: UiRect::vertical(Val::Px(2.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.22, 0.06, 0.07, 0.9)),
                BorderColor::all(GOLD),
                NodeKind::Banner,
            ))
            .with_children(|b| {
                b.spawn((Text::new("STORY BRANCH"), font(10.0), TextColor(AMBER)));
                b.spawn((Text::new(""), font(22.0), TextColor(GOLD), TextShadow::default(), TextKind::BannerTitle));
                b.spawn((Text::new(""), font(12.0), TextColor(CREAM), TextKind::BannerSub));
            });
        });

    // ---------------- Knocked-out overlay ----------------
    commands
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: Val::Px(12.0),
                ..default()
            },
            BackgroundColor(Color::srgba(0.16, 0.02, 0.03, 0.72)),
            GlobalZIndex(14),
            NodeKind::KnockedOut,
            BlocksWorld,
        ))
        .with_children(|k| {
            k.spawn((Text::new("KNOCKED OUT"), font(44.0), TextColor(CRIMSON), TextShadow::default()));
            k.spawn((Text::new(""), font(14.0), TextColor(CREAM), TextKind::KoText));
            k.spawn(Node {
                flex_direction: FlexDirection::Row,
                column_gap: Val::Px(12.0),
                margin: UiRect::top(Val::Px(10.0)),
                ..default()
            })
            .with_children(|r| {
                r.spawn(modal_button(UiAction::Respawn, "Wake at Nearest Inn (E)", 290.0, Color::srgb(0.4, 0.22, 0.1)));
                r.spawn(modal_button(UiAction::Reset, "Reset World (F5)", 170.0, BTN));
            });
        });

    // ---------------- Story ending modal ----------------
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
            BackgroundColor(Color::srgba(0.02, 0.03, 0.06, 0.78)),
            GlobalZIndex(15),
            NodeKind::Ending,
            BlocksWorld,
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(600.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(22.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.078, 0.098, 0.149, 0.97)),
                BorderColor::all(GOLD),
            ))
            .with_children(|m| {
                m.spawn((Text::new("THE BELL HAS RUNG - AN ENDING"), font(11.0), TextColor(AMBER)));
                m.spawn((Text::new(""), font(30.0), TextColor(GOLD), TextShadow::default(), TextKind::EndTitle));
                m.spawn((Text::new(""), font(12.0), TextColor(TEAL), TextKind::EndBranch));
                m.spawn((Text::new(""), font(12.0), TextColor(PURPLE), TextKind::EndDecided));
                m.spawn((
                    Text::new(""),
                    font(13.0),
                    TextColor(CREAM),
                    TextLayout::justify(Justify::Center),
                    Node {
                        margin: UiRect::vertical(Val::Px(8.0)),
                        ..default()
                    },
                    TextKind::EndEpilogue,
                ));
                m.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(12.0),
                    ..default()
                })
                .with_children(|r| {
                    r.spawn(modal_button(UiAction::DismissEnding, "Continue Exploring (Esc)", 250.0, Color::srgb(0.16, 0.3, 0.22)));
                    r.spawn(modal_button(UiAction::Reset, "Play Another Branch (F5)", 250.0, Color::srgb(0.4, 0.2, 0.12)));
                });
            });
        });

    // ---------------- Title overlay ----------------
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: Val::Px(14.0),
                ..default()
            },
            BackgroundColor(Color::srgba(0.04, 0.05, 0.09, 0.9)),
            GlobalZIndex(20),
            NodeKind::Title,
            BlocksWorld,
        ))
        .with_children(|t| {
            t.spawn((
                Text::new("THE NAMELESS JOURNEY"),
                font(52.0),
                TextColor(GOLD),
                TextShadow::default(),
            ));
            t.spawn((
                Text::new(
                    "Towns are for living. The wilderness is for adventure. Every local remembers what you do.",
                ),
                font(15.0),
                TextColor(CREAM),
            ));
            t.spawn(Node {
                flex_direction: FlexDirection::Row,
                column_gap: Val::Px(10.0),
                margin: UiRect::top(Val::Px(8.0)),
                ..default()
            })
            .with_children(|r| {
                r.spawn(pill(Color::srgb(0.12, 0.2, 0.3)))
                    .with_children(|p| {
                        p.spawn((
                            Text::new("AWAITING SERVER"),
                            font(13.0),
                            TextColor(GOLD),
                            TextKind::TitleBackend,
                        ));
                    });
                r.spawn(pill(Color::srgb(0.2, 0.15, 0.1)))
                    .with_children(|p| {
                        p.spawn((
                            Text::new("Autonomous World Locals"),
                            font(13.0),
                            TextColor(CREAM),
                        ));
                    });
            });
            t.spawn((
                Text::new("Starting neural engine..."),
                font(12.0),
                TextColor(MUTED),
                TextKind::TitleStatus,
            ));
            t.spawn((
                Node {
                    width: Val::Px(260.0),
                    height: Val::Px(48.0),
                    margin: UiRect::top(Val::Px(14.0)),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.45, 0.2, 0.12)),
                BorderColor::all(GOLD),
                UiButton {
                    action: UiAction::Start,
                    base: Color::srgb(0.45, 0.2, 0.12),
                },
            ))
            .with_children(|b| {
                b.spawn((Text::new("ENTER THE JOURNEY"), font(18.0), TextColor(GOLD)));
            });
            t.spawn((
                Text::new("press Enter or Space, or click"),
                font(11.0),
                TextColor(MUTED),
            ));
        });
}

// ---------------------------------------------------------------------------------------------
// Button hit-testing
// ---------------------------------------------------------------------------------------------

fn ui_buttons(
    mouse: Res<ButtonInput<MouseButton>>,
    window: Query<&Window, With<PrimaryWindow>>,
    ui: Res<UiState>,
    trade: Res<TradeState>,
    rpg: Res<RpgClient>,
    session: Res<Session>,
    story_ui: Res<StoryUi>,
    mut buttons: Query<(
        &UiButton,
        &ComputedNode,
        &UiGlobalTransform,
        &InheritedVisibility,
        &mut BackgroundColor,
    )>,
    mut writer: MessageWriter<UiActionMsg>,
) {
    let cursor = window
        .single()
        .ok()
        .and_then(|w| w.physical_cursor_position());
    let clicked = mouse.just_pressed(MouseButton::Left);
    let mut fired = false;
    let ending_open = story_ui.ending_open(&session).is_some();
    let downed = session.player_downed();
    for (b, node, tf, vis, mut bg) in &mut buttons {
        let enabled = if !ui.started {
            b.action == UiAction::Start
        } else if b.action == UiAction::Start {
            false
        } else if ending_open {
            // The ending card is modal: only its own buttons respond.
            matches!(b.action, UiAction::DismissEnding | UiAction::Reset)
        } else if downed {
            matches!(
                b.action,
                UiAction::Respawn | UiAction::Reset | UiAction::Mute | UiAction::Inspector | UiAction::Journal
            )
        } else if rpg.modal.is_some() {
            // An engine modal owns the mouse: only its options and close button respond.
            matches!(b.action, UiAction::RpgOption(_) | UiAction::CloseModal)
        } else if ui.social_open {
            // The social menu is modal too: only its verbs and close button respond.
            is_social_option_action(b.action) || b.action == UiAction::CloseOverlays
        } else if matches!(b.action, UiAction::Buy(_) | UiAction::Sell(_) | UiAction::CloseTrade) {
            trade.open.is_some()
        } else if matches!(b.action, UiAction::Respawn | UiAction::DismissEnding) {
            false
        } else if matches!(b.action, UiAction::UseItem(_) | UiAction::GiveItem(_)) {
            ui.journal_open
        } else {
            true
        };
        let hovered = enabled
            && vis.get()
            && node.size().x > 0.0
            && cursor.is_some_and(|c| node.contains_point(*tf, c));
        let want = if hovered {
            mix_color(b.base, BTN_HOVER, 0.7)
        } else {
            b.base
        };
        if bg.0 != want {
            bg.0 = want;
        }
        if hovered && clicked && !fired {
            fired = true;
            writer.write(UiActionMsg(b.action));
        }
    }
}

fn mix_color(a: Color, b: Color, t: f32) -> Color {
    let (a, b) = (a.to_srgba(), b.to_srgba());
    Color::srgba(
        a.red + (b.red - a.red) * t,
        a.green + (b.green - a.green) * t,
        a.blue + (b.blue - a.blue) * t,
        a.alpha + (b.alpha - a.alpha) * t,
    )
}

// ---------------------------------------------------------------------------------------------
// Per-frame UI refresh
// ---------------------------------------------------------------------------------------------

fn beat_color(beat: &str) -> Color {
    match beat {
        "rain" => Color::srgb(0.16, 0.3, 0.45),
        "dusk_curfew" => Color::srgb(0.38, 0.16, 0.42),
        "strike_march" => Color::srgb(0.55, 0.18, 0.1),
        "morning" => Color::srgb(0.42, 0.36, 0.18),
        "midday" => Color::srgb(0.22, 0.4, 0.36),
        "dusk" => Color::srgb(0.45, 0.22, 0.14),
        "night" => Color::srgb(0.12, 0.14, 0.32),
        _ => Color::srgb(0.2, 0.33, 0.4),
    }
}

/// What the Rockstar-style heat banner shows.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatView {
    pub title: String,
    pub hint: &'static str,
    /// 0 = muted amber (unpaid bounty), 1 = amber (searching / hail), 2 = crimson (witness / wanted).
    pub severity: u8,
    /// Search-decay progress (0..1) while evading.
    pub search: Option<f32>,
    pub level: i32,
}

pub fn heat_view(h: &HeatState, curfew_hail: bool) -> Option<HeatView> {
    if !h.visible() && !curfew_hail {
        return None;
    }
    let crime = if h.crime.trim().is_empty() { "Crime".to_string() } else { h.crime.trim().to_string() };
    let level = h.level.clamp(0, 3);
    let v = match h.state.as_str() {
        "witness" => HeatView {
            title: if h.witness_count > 1 { format!("WITNESSES RUNNING! ({})", h.witness_count) } else { "WITNESS RUNNING!".into() },
            hint: "Stop them before they reach the Watch! [C] Social: Defuse / Bribe / Antagonize",
            severity: 2,
            search: None,
            level,
        },
        "wanted" => HeatView {
            title: format!("WANTED - {crime} (Bounty {}s)", h.bounty.max(0)),
            hint: "[C] Social: surrender / pay fine, or break line of sight",
            severity: 2,
            search: None,
            level: level.max(1),
        },
        "searching" => HeatView {
            title: "SEARCHING - EVADING".into(),
            hint: "Stay out of lantern light and Watch sight lines. [C] Social: surrender",
            severity: 1,
            search: Some(h.search_progress.clamp(0.0, 1.0)),
            level: level.max(1),
        },
        _ if curfew_hail => HeatView {
            title: "CURFEW HAIL".into(),
            hint: "[C] Social: pay fine / show a writ / defuse / bribe - or run",
            severity: 1,
            search: None,
            level,
        },
        _ if h.bounty > 0 => HeatView {
            title: format!("BOUNTY {}s", h.bounty),
            hint: "[C] Social: pay fine near Watch",
            severity: 0,
            search: None,
            level: 0,
        },
        _ => return None,
    };
    Some(v)
}

/// The live-event callout: a fresh nearby start/resolve wins, else the nearest live encounter.
pub fn event_callout(frame: Option<&WorldStateFrame>, banner: Option<&WorldEventBanner>, me: Vec2) -> Option<String> {
    let line = |title: &str, summary: &str, tag: &str| {
        let s = summary.trim();
        if s.is_empty() { format!("{tag}: {title}") } else { format!("{tag}: {title} - {s}") }
    };
    if let Some(b) = banner {
        let tag = match b.phase.as_str() {
            "resolved" => "RESOLVED",
            "interrupted" => "BROKEN UP",
            _ => "LIVE",
        };
        // A resolved banner is shown even though the event left `active_events`.
        let still_live = frame.is_some_and(|f| f.live_events().any(|e| e.id == b.event_id));
        if tag != "LIVE" || still_live || frame.is_none() {
            let summary = frame
                .and_then(|f| f.active_events.iter().find(|e| e.id == b.event_id))
                .map(|e| e.summary.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| b.summary.clone());
            return Some(line(&b.title, &summary, tag));
        }
    }
    let f = frame?;
    f.live_events()
        .filter(|e| !e.title.is_empty())
        .min_by(|a, b| {
            let da = Vec2::new(a.pos[0], a.pos[1]).distance(me);
            let db = Vec2::new(b.pos[0], b.pos[1]).distance(me);
            da.total_cmp(&db)
        })
        .map(|e| line(&e.title, &e.summary, "LIVE"))
}

/// `"Hawking smoked herring - warm"` for the focused-NPC card.
pub fn task_mood_line(n: &NpcState) -> String {
    let task = n.task_label.trim();
    let mood = n.mood.trim();
    match (task.is_empty(), mood.is_empty()) {
        (false, false) => format!("{task} - {mood}"),
        (false, true) => task.to_string(),
        (true, false) => format!("({mood})"),
        _ => String::new(),
    }
}

fn rel_color(label: &str) -> Color {
    match label {
        "Trusted" => Color::srgb(0.16, 0.42, 0.24),
        "Friendly" => Color::srgb(0.16, 0.34, 0.38),
        "Wary" => Color::srgb(0.48, 0.32, 0.08),
        "Hostile" => Color::srgb(0.55, 0.1, 0.12),
        _ => Color::srgb(0.25, 0.27, 0.33),
    }
}

fn toast_color(kind: &str) -> Color {
    match kind {
        "coin" => GOLD,
        "danger" => CRIMSON,
        "warn" => AMBER,
        "beat" => Color::srgb(0.66, 0.5, 0.9),
        _ => TEAL,
    }
}

#[allow(clippy::too_many_arguments)]
fn update_nodes(
    time: Res<Time>,
    ui: Res<UiState>,
    session: Res<Session>,
    trade: Res<TradeState>,
    toasts: Res<Toasts>,
    net: Res<NetLink>,
    predictor: Res<PlayerPredictor>,
    story_ui: Res<StoryUi>,
    harbor: Res<WorldFx>,
    mut nodes: Query<(
        &NodeKind,
        &mut Node,
        Option<&mut BackgroundColor>,
        Option<&mut BorderColor>,
        Option<&mut UiButton>,
    )>,
) {
    let now = time.elapsed_secs_f64();
    let frame = session.latest.as_ref();
    let heat = frame.and_then(|f| heat_view(&f.heat, harbor.curfew_hail.is_some()));
    let flash = harbor.heat.intensity(now);
    let pulse = 0.5 + 0.5 * (now as f32 * 6.0).sin();
    let callout_on = ui.started && event_callout(frame, harbor.event_banner_live(now), predictor.pos).is_some();
    let fine_hot = fine_urgent(frame, harbor.curfew_hail.is_some()) || frame.is_some_and(|f| f.shakedown_active());
    let display_npc: Option<NpcState> = session.display_npc(predictor.pos).cloned();
    let player: Option<&PlayerState> = session.player();
    let story = session.story();
    let has_story = story.is_some_and(|s| !s.branch.is_empty() || !s.branch_title.is_empty() || !s.objectives.is_empty());
    let ending_open = story_ui.ending_open(&session).is_some();
    let banner_age = story_ui.banner.as_ref().map(|b| now - b.born_s);
    let has_target = session.target_npc().is_some();
    for (kind, mut node, bg, border, button) in &mut nodes {
        let show = |on: bool| if on { Display::Flex } else { Display::None };
        let display = match kind {
            NodeKind::Title => Some(show(!ui.started)),
            NodeKind::Help => Some(show(ui.help_open && ui.started)),
            NodeKind::Journal => Some(show(ui.journal_open && ui.started)),
            NodeKind::Inspector => Some(show(ui.inspector_open && ui.started)),
            NodeKind::Trade => Some(show(trade.open.is_some() && ui.started)),
            NodeKind::Toast(i) => Some(show(*i < toasts.items.len())),
            NodeKind::WareRow(i) => Some(show(
                trade.open.as_ref().is_some_and(|t| *i < t.wares.len()),
            )),
            NodeKind::BuffPill(i) => Some(show(player.is_some_and(|p| *i < p.buffs.len()))),
            NodeKind::StoryPanel => Some(show(ui.started && has_story && !ui.inspector_open)),
            NodeKind::BagRow(i) => Some(show(player.is_some_and(|p| *i < p.items.len()))),
            NodeKind::BagShow(_) => Some(show(has_target)),
            NodeKind::Banner => Some(show(ui.started && banner_age.is_some_and(|a| a < BANNER_LIFE_S))),
            NodeKind::Ending => Some(show(ui.started && ending_open)),
            NodeKind::KnockedOut => Some(show(ui.started && !ending_open && session.player_downed())),
            NodeKind::HeatBanner => Some(show(ui.started && heat.is_some())),
            NodeKind::HeatSearch => Some(show(heat.as_ref().is_some_and(|h| h.search.is_some()))),
            NodeKind::EventPill => Some(show(callout_on)),
            NodeKind::RelBadge => Some(show(display_npc.is_some())),
            _ => None,
        };
        if let Some(d) = display
            && node.display != d
        {
            node.display = d;
        }
        match kind {
            NodeKind::BeatPill => {
                if let Some(mut bg) = bg {
                    let c = beat_color(session.beat());
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            NodeKind::NetPill => {
                if let Some(mut bg) = bg {
                    let c = if net.connected {
                        Color::srgb(0.12, 0.35, 0.22)
                    } else {
                        Color::srgb(0.45, 0.12, 0.12)
                    };
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            NodeKind::Toast(i) => {
                if let (Some(item), Some(mut bg), Some(mut border)) =
                    (toasts.items.get(*i), bg, border)
                {
                    let age = now - item.born_s;
                    let fade = (((TOAST_LIFE_S - age) / 0.5).clamp(0.0, 1.0)) as f32;
                    bg.0 = PANEL.with_alpha(0.9 * fade);
                    border.set_all(toast_color(&item.kind).with_alpha(fade));
                }
            }
            NodeKind::StatusDot => {
                if let Some(mut bg) = bg {
                    let c = match &display_npc {
                        Some(n) if n.weapon_drawn || n.stance.aggression > 0.5 => CRIMSON,
                        Some(n) if n.stance.fear > 0.5 => Color::srgb(0.66, 0.5, 0.9),
                        Some(n) if n.stance.trust > 0.6 => Color::srgb(0.35, 0.8, 0.45),
                        Some(_) => AMBER,
                        None => MUTED,
                    };
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            NodeKind::InsBarFill(i) => {
                if let Some(n) = &display_npc {
                    let v = match i {
                        0 => n.stance.fear,
                        1 => n.stance.trust,
                        2 => n.stance.urgency,
                        3 => n.stance.aggression,
                        4 => n.stress,
                        _ => n.patience,
                    }
                    .clamp(0.0, 1.0);
                    let w = Val::Percent(v * 100.0);
                    if node.width != w {
                        node.width = w;
                    }
                    if let Some(mut bg) = bg {
                        let c = match i {
                            0 => Color::srgb(0.66, 0.5, 0.9),
                            1 => Color::srgb(0.35, 0.8, 0.45),
                            2 => AMBER,
                            3 => CRIMSON,
                            4 => Color::srgb(0.9, 0.45, 0.3),
                            _ => TEAL,
                        };
                        if bg.0 != c {
                            bg.0 = c;
                        }
                    }
                }
            }
            NodeKind::HpFill | NodeKind::StamFill => {
                let frac = player
                    .map(|p| {
                        let (v, m) = if *kind == NodeKind::HpFill { (p.hp, p.max_hp) } else { (p.stamina, p.max_stamina) };
                        if m > 0.0 { (v / m).clamp(0.0, 1.0) } else { 1.0 }
                    })
                    .unwrap_or(1.0);
                let w = Val::Percent((frac * 1000.0).round() / 10.0);
                if node.width != w {
                    node.width = w;
                }
                if *kind == NodeKind::HpFill
                    && let Some(mut bg) = bg
                {
                    // Low-HP pulse.
                    let c = if frac < 0.3 {
                        mix_color(HP_RED, Color::srgb(1.0, 0.55, 0.5), 0.5 + 0.5 * (now as f32 * 8.0).sin())
                    } else {
                        HP_RED
                    };
                    bg.0 = c;
                }
            }
            NodeKind::QuickSlot(i) => {
                if let Some(mut border) = border {
                    let filled = player.is_some_and(|p| p.quick_item(*i).is_some());
                    let selected = ui.quickbar_selected == *i;
                    border.set_all(if selected {
                        GOLD
                    } else if filled {
                        AMBER
                    } else {
                        PANEL_EDGE
                    });
                }
            }
            NodeKind::Banner => {
                if let (Some(age), Some(mut bg)) = (banner_age, bg) {
                    let fade = ((BANNER_LIFE_S - age) / 0.8).clamp(0.0, 1.0) as f32;
                    let pop = (age / 0.25).clamp(0.0, 1.0) as f32;
                    bg.0 = Color::srgba(0.22, 0.06, 0.07, 0.9 * fade * pop);
                    if let Some(mut border) = border {
                        border.set_all(GOLD.with_alpha(fade * pop));
                    }
                }
            }
            NodeKind::HeatBanner => {
                if let Some(h) = &heat {
                    let (base, edge) = match h.severity {
                        2 => (mix_color(Color::srgba(0.32, 0.04, 0.05, 0.93), Color::srgba(0.55, 0.08, 0.08, 0.95), pulse * 0.6), mix_color(CRIMSON, GOLD, pulse * 0.5)),
                        1 => (Color::srgba(0.3, 0.19, 0.05, 0.92), mix_color(AMBER, GOLD, pulse * 0.3)),
                        _ => (Color::srgba(0.18, 0.14, 0.08, 0.88), Color::srgb(0.6, 0.45, 0.22)),
                    };
                    // A fresh transition flashes the banner toward gold.
                    if let Some(mut bg) = bg {
                        bg.0 = mix_color(base, Color::srgba(0.75, 0.42, 0.1, 0.95), flash * 0.55);
                    }
                    if let Some(mut border) = border {
                        border.set_all(mix_color(edge, GOLD, flash));
                    }
                }
            }
            NodeKind::HeatStar(i) => {
                if let (Some(h), Some(mut bg)) = (&heat, bg) {
                    let lit = (*i as i32) < h.level;
                    let c = if !lit {
                        BAR_BG
                    } else if h.severity >= 2 {
                        mix_color(CRIMSON, GOLD, pulse * 0.4)
                    } else {
                        AMBER
                    };
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            NodeKind::HeatSearchFill => {
                if let Some(p) = heat.as_ref().and_then(|h| h.search) {
                    let w = Val::Percent((p * 1000.0).round() / 10.0);
                    if node.width != w {
                        node.width = w;
                    }
                }
            }
            NodeKind::EventPill => {
                if let Some(mut border) = border {
                    let fresh = harbor.event_banner_live(now).map(|b| (1.0 - (now - b.born_s) / 1.5).clamp(0.0, 1.0) as f32).unwrap_or(0.0);
                    border.set_all(Color::srgba(1.0, 0.85, 0.49, 0.45 + 0.55 * fresh * pulse));
                }
            }
            NodeKind::RelBadge => {
                if let (Some(n), Some(mut bg)) = (&display_npc, bg) {
                    let c = rel_color(n.relationship_label());
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            NodeKind::FineButton => {
                // The hover system paints `UiButton.base`, so highlight by swapping the base colour.
                let want = if fine_hot { mix_color(BTN_FINE_HOT, AMBER, pulse * 0.25) } else { BTN_FINE };
                if let Some(mut b) = button
                    && b.base != want
                {
                    b.base = want;
                }
                if let Some(mut border) = border {
                    border.set_all(if fine_hot { GOLD } else { PANEL_EDGE });
                }
            }
            NodeKind::InputBox => {
                if let Some(mut border) = border {
                    border.set_all(if ui.typing { AMBER } else { PANEL_EDGE });
                }
            }
            NodeKind::TradeBadge => {
                if let (Some(t), Some(mut bg)) = (&trade.open, bg) {
                    let c = if t.price_mult < 0.97 {
                        Color::srgb(0.16, 0.4, 0.24)
                    } else if t.price_mult > 1.03 {
                        Color::srgb(0.5, 0.14, 0.14)
                    } else {
                        Color::srgb(0.25, 0.27, 0.33)
                    };
                    if bg.0 != c {
                        bg.0 = c;
                    }
                }
            }
            _ => {}
        }
    }
}

/// The embedded FiraMono subset has no typographic punctuation: map it to ASCII.
pub fn ascii_safe(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\u{2014}' | '\u{2015}' => out.push_str("--"),
            '\u{2010}'..='\u{2013}' | '\u{2212}' => out.push('-'),
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{2032}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2033}' => out.push('"'),
            '\u{2026}' => out.push_str("..."),
            '\u{00B7}' | '\u{2022}' => out.push('|'),
            '\u{2192}' => out.push_str("->"),
            '\u{00A0}' | '\u{2009}' | '\u{200A}' | '\u{202F}' => out.push(' '),
            c if (c as u32) < 0x7F || c == '\n' => out.push(c),
            c if c.is_alphabetic() && (c as u32) < 0x180 => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

fn set(t: &mut Text, s: String) {
    let s = if s.is_ascii() { s } else { ascii_safe(&s) };
    if t.0 != s {
        t.0 = s;
    }
}

fn set_color(c: &mut TextColor, col: Color) {
    if c.0 != col {
        c.0 = col;
    }
}

fn clip(s: &str, max: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn pretty(s: &str) -> String {
    s.replace('_', " ")
}

#[allow(clippy::too_many_arguments)]
fn update_texts(
    time: Res<Time>,
    ui: Res<UiState>,
    session: Res<Session>,
    trade: Res<TradeState>,
    toasts: Res<Toasts>,
    chat: Res<ChatLog>,
    net: Res<NetLink>,
    perf: Res<PerfStats>,
    buffer: Res<SnapshotBuffer>,
    predictor: Res<PlayerPredictor>,
    collision: Res<crate::interp::CollisionWorld>,
    story_ui: Res<StoryUi>,
    harbor: Res<WorldFx>,
    mut texts: Query<(&TextKind, &mut Text, &mut TextColor)>,
) {
    let now = time.elapsed_secs_f64();
    let heat = session.latest.as_ref().and_then(|f| heat_view(&f.heat, harbor.curfew_hail.is_some()));
    let frame = session.latest.as_ref();
    let player = frame.map(|f| &f.player);
    let story = frame.map(|f| &f.story);
    let ending = story.and_then(|s| s.ending.as_ref());
    let banner_age = story_ui.banner.as_ref().map(|b| time.elapsed_secs_f64() - b.born_s);
    let target_name = session.target_npc().and_then(|id| session.npc(&id).map(|n| n.name.clone()));
    let t = time.elapsed_secs();
    let frame = session.latest.as_ref();
    let display_npc = session.display_npc(predictor.pos);
    let tel = session.telemetry.as_ref();
    let sim_hz = tel.and_then(|t| t.sim_hz).unwrap_or(buffer.arrival_hz);
    let chat_start = chat.lines.len().saturating_sub(N_CHAT);
    let visible_chat: Vec<&ChatLine> = chat.lines.iter().skip(chat_start).collect();
    let pad = N_CHAT - visible_chat.len();

    for (kind, mut text, mut color) in &mut texts {
        match *kind {
            TextKind::TitleBackend => set(&mut text, session.backend_label()),
            TextKind::TitleStatus => {
                let s = if net.connected {
                    match tel {
                        Some(tel) => format!("Engine ready: {} | S1 {} | {} NPCs live", net.engine_label, tel.s1_backend, frame.map(|f| f.npcs.len()).unwrap_or(0)),
                        None => format!("Engine ready: {}", net.engine_label),
                    }
                } else if net.last_error.is_empty() {
                    format!("Starting neural engine ({}) ...", net.engine_label)
                } else {
                    format!("Neural engine stopped: {}", clip(&net.last_error, 90))
                };
                set(&mut text, s);
            }
            TextKind::Beat => set(&mut text, format!("BEAT: {}", pretty(session.beat()).to_uppercase())),
            TextKind::Clock => set(&mut text, frame.map(|f| f.clock_text().replace(" \u{00B7} ", " - ")).unwrap_or_else(|| "--:--".into())),
            TextKind::HeatTitle => {
                if let Some(h) = &heat {
                    set(&mut text, clip(&h.title, 34));
                    set_color(&mut color, if h.severity >= 2 { GOLD } else { CREAM });
                }
            }
            TextKind::HeatHint => set(&mut text, heat.as_ref().map(|h| h.hint.to_string()).unwrap_or_default()),
            TextKind::EventPill => set(
                &mut text,
                event_callout(frame, harbor.event_banner_live(now), predictor.pos).map(|s| clip(&s, 84)).unwrap_or_default(),
            ),
            TextKind::Task => set(&mut text, display_npc.map(|n| clip(&task_mood_line(n), 32)).unwrap_or_default()),
            TextKind::RelBadge => set(&mut text, display_npc.map(|n| n.relationship_label().to_uppercase()).unwrap_or_default()),
            TextKind::FineLabel => {
                let s = match fine_action(frame, harbor.curfew_hail.is_some(), session.target_npc().as_deref()) {
                    _ if frame.is_some_and(|f| f.heat.wanted()) => "Pay Fine",
                    FineAction::PayShakedown(_) => "Pay Fee",
                    FineAction::Surrender if fine_urgent(frame, harbor.curfew_hail.is_some()) => "Pay Fine",
                    FineAction::Surrender => "Fine/Pay",
                };
                set(&mut text, s.into());
            }
            TextKind::InsLiving => set(
                &mut text,
                display_npc
                    .map(|n| {
                        let or_dash = |s: &str| if s.trim().is_empty() { "-".to_string() } else { pretty(s) };
                        let partner = n.partner_id.as_deref().map(|p| session.npc(p).map(|o| o.name.clone()).unwrap_or_else(|| p.to_string()));
                        format!(
                            "task: {}\nstate: {} | mood: {} | alert {:.2}\nwitness: {} | partner: {} | rel: {}",
                            if n.task_label.trim().is_empty() { "-".to_string() } else { clip(&n.task_label, 44) },
                            or_dash(&n.activity_state),
                            or_dash(&n.mood),
                            n.alert_level,
                            or_dash(&n.witness_state),
                            partner.unwrap_or_else(|| "-".into()),
                            n.relationship_label(),
                        )
                    })
                    .unwrap_or_default(),
            ),
            TextKind::Silver => set(&mut text, format!("SILVER {}s", frame.map(|f| f.player.silver).unwrap_or(24))),
            TextKind::Perf => set(&mut text, format!("FPS {:.0} | SIM {:.0} Hz", perf.fps, sim_hz)),
            TextKind::Net => set(
                &mut text,
                if net.connected {
                    "LIVE".into()
                } else if net.last_error.is_empty() {
                    "STARTING ENGINE".into()
                } else {
                    "ENGINE STOPPED".into()
                },
            ),
            TextKind::Name => set(&mut text, display_npc.map(|n| n.name.clone()).unwrap_or_else(|| "No one in earshot".into())),
            TextKind::Role => set(&mut text, display_npc.map(|n| clip(&n.role_title, 34)).unwrap_or_else(|| "Walk up to a local".into())),
            TextKind::Status => {
                if let Some(n) = display_npc {
                    if n.thinking {
                        let dots = match (t * 2.5) as i32 % 3 {
                            0 => ".",
                            1 => "..",
                            _ => "...",
                        };
                        set(&mut text, format!("Listening / considering{dots}"));
                        set_color(&mut color, GOLD);
                    } else {
                        set(&mut text, clip(&pretty(&n.disposition), 26));
                        set_color(&mut color, CREAM);
                    }
                } else {
                    set(&mut text, "-".into());
                    set_color(&mut color, MUTED);
                }
            }
            TextKind::ChatLine(i) => {
                if i < pad {
                    set(&mut text, String::new());
                } else {
                    let l = visible_chat[i - pad];
                    let (s, c) = match l.kind {
                        LineKind::Player => (format!("Kael: {}", l.text), AMBER),
                        LineKind::Npc => {
                            let cursor = if l.streaming && (t * 3.0) as i32 % 2 == 0 { "_" } else { "" };
                            (format!("{}: {}{}", l.who, l.text, cursor), CREAM)
                        }
                        LineKind::Interrupt => (l.text.clone(), CRIMSON),
                        LineKind::System => (l.text.clone(), MUTED),
                    };
                    set(&mut text, clip(&s, 150));
                    set_color(&mut color, c);
                }
            }
            TextKind::Input => {
                let chat_tgt = session
                    .chat_target(predictor.pos, predictor.yaw)
                    .and_then(|id| session.npc(&id));
                if ui.typing {
                    let caret = if (t * 2.5) as i32 % 2 == 0 { "|" } else { " " };
                    let prefix = chat_tgt
                        .map(|n| format!("to {} > ", n.name))
                        .unwrap_or_else(|| "> ".into());
                    let shown: String = {
                        let n = ui.input.chars().count();
                        if n > 90 { ui.input.chars().skip(n - 90).collect() } else { ui.input.clone() }
                    };
                    set(&mut text, format!("{prefix}{shown}{caret}"));
                    set_color(&mut color, CREAM);
                } else if let Some(n) = chat_tgt {
                    if n.thinking {
                        set(&mut text, format!("{} is answering... (E to queue next line)", n.name));
                        set_color(&mut color, GOLD);
                    } else {
                        // At a gate E travels, so point at the Enter alias instead.
                        let at_gate = session.latest.as_ref().and_then(|f| f.rpg.gate_here.as_ref()).is_some();
                        let key = if at_gate { "Enter" } else { "E" };
                        set(&mut text, format!("Press {key} to talk to {}... (Esc cancels)", n.name));
                        set_color(&mut color, MUTED);
                    }
                } else {
                    set(&mut text, "Walk closer to someone, then press E to talk...".into());
                    set_color(&mut color, MUTED);
                }
            }
            TextKind::MuteLabel => set(&mut text, if ui.muted { "F3 Muted".into() } else { "F3 Audio".into() }),
            TextKind::Inventory => {
                let s = match player {
                    Some(p) => {
                        let tgt = match &target_name {
                            Some(n) => format!(" | Show to: {n}"),
                            None => " | Focus someone to show items".to_string(),
                        };
                        format!("Silver {}s{}{}", p.silver, if p.armed { " | blade DRAWN" } else { "" }, tgt)
                    }
                    None => "-".into(),
                };
                set(&mut text, s);
            }
            TextKind::BagLegacy => {
                // Engines without structured items still list plain inventory strings.
                let s = match player {
                    Some(p) if p.items.is_empty() && p.inventory.is_empty() => "(empty pockets)".to_string(),
                    Some(p) if p.items.is_empty() => p.inventory.iter().map(|i| format!("- {i}")).collect::<Vec<_>>().join("\n"),
                    _ => String::new(),
                };
                set(&mut text, s);
            }
            TextKind::BagName(i) => {
                let s = player
                    .and_then(|p| p.items.get(i))
                    .map(|it| {
                        let qty = if it.qty > 1 { format!(" x{}", it.qty) } else { String::new() };
                        let eq = if it.equipped { "  [EQUIPPED]" } else { "" };
                        let stat = if it.damage > 0 && it.is_weapon() {
                            format!("  DMG {}", it.damage)
                        } else if it.heal_hp > 0 || it.heal_stamina > 0 {
                            let mut v = Vec::new();
                            if it.heal_hp > 0 {
                                v.push(format!("+{} HP", it.heal_hp));
                            }
                            if it.heal_stamina > 0 {
                                v.push(format!("+{} STAM", it.heal_stamina));
                            }
                            format!("  {}", v.join(" "))
                        } else {
                            String::new()
                        };
                        format!("{}{qty}{stat}{eq}", it.name)
                    })
                    .unwrap_or_default();
                set(&mut text, s);
                let eq = player.and_then(|p| p.items.get(i)).is_some_and(|it| it.equipped);
                set_color(&mut color, if eq { GOLD } else { CREAM });
            }
            TextKind::BagDesc(i) => set(&mut text, player.and_then(|p| p.items.get(i)).map(|it| clip(&it.desc, 58)).unwrap_or_default()),
            TextKind::BagUse(i) => {
                let s = match player.and_then(|p| p.items.get(i)) {
                    Some(it) if it.is_equippable() && it.equipped => "Equipped",
                    Some(it) if it.is_equippable() => "Equip",
                    Some(it) if it.is_consumable() => "Use",
                    Some(_) => "Use",
                    None => "",
                };
                set(&mut text, s.into());
            }
            TextKind::HpLabel => set(&mut text, player.map(|p| format!("HP {:.0}/{:.0}", p.hp.max(0.0), p.max_hp)).unwrap_or_else(|| "HP --".into())),
            TextKind::StamLabel => set(&mut text, player.map(|p| format!("STAM {:.0}/{:.0}", p.stamina.max(0.0), p.max_stamina)).unwrap_or_else(|| "STAM --".into())),
            TextKind::WeaponName => {
                let s = match player.and_then(|p| p.weapon()) {
                    Some(w) => format!("{}  DMG {}", w.name, w.damage),
                    None => match player.map(|p| p.equipped_weapon.as_str()) {
                        Some(w) if !w.is_empty() => pretty_id(w),
                        _ => "Bare fists".to_string(),
                    },
                };
                let armed = player.is_some_and(|p| p.armed);
                set(&mut text, format!("{s}{}", if armed { "  | DRAWN" } else { "" }));
                set_color(&mut color, if armed { Color::srgb(1.0, 0.6, 0.5) } else { GOLD });
            }
            TextKind::Buff(i) => set(&mut text, player.and_then(|p| p.buffs.get(i)).map(|b| format!("{} {:.0}s", b.label, b.remaining_s.max(0.0))).unwrap_or_default()),
            TextKind::QuickQty(i) => set(
                &mut text,
                player
                    .and_then(|p| p.quick_item(i))
                    .map(|it| if it.qty > 1 { format!("x{}", it.qty) } else { String::new() })
                    .unwrap_or_default(),
            ),
            TextKind::StoryAct => set(
                &mut text,
                story
                    .map(|s| {
                        let roman = ["0", "I", "II", "III", "IV", "V"].get(s.act.clamp(0, 5) as usize).copied().unwrap_or("?");
                        format!("ACT {roman}  |  STORY BRANCH")
                    })
                    .unwrap_or_default(),
            ),
            TextKind::StoryTitle => set(
                &mut text,
                story
                    .map(|s| {
                        if !s.branch_title.is_empty() {
                            s.branch_title.clone()
                        } else if !s.branch.is_empty() {
                            pretty_id(&s.branch)
                        } else {
                            "Shadows Before the Bell".into()
                        }
                    })
                    .unwrap_or_default(),
            ),
            TextKind::Objective(i) => {
                let o = story.and_then(|s| s.objectives.get(i));
                set(&mut text, o.map(|o| format!("{} {}", if o.done { "[x]" } else { "[ ]" }, clip(&o.text, 44))).unwrap_or_default());
                set_color(&mut color, if o.is_some_and(|o| o.done) { GREEN } else { CREAM });
            }
            TextKind::Factions => set(
                &mut text,
                story
                    .map(|s| {
                        // Nameless Journey only tracks Watch and Guild standing; the legacy Saltmere
                        // dockers/smugglers protocol slots are unused, so keep them out of the HUD.
                        let f = s.factions;
                        format!("Watch {:+} | Guild {:+}", f.watch, f.guild)
                    })
                    .unwrap_or_default(),
            ),
            TextKind::BannerTitle => {
                if let Some(b) = &story_ui.banner {
                    set(&mut text, b.title.to_uppercase());
                    let a = banner_age.map(|a| ((BANNER_LIFE_S - a) / 0.8).clamp(0.0, 1.0) as f32).unwrap_or(0.0);
                    set_color(&mut color, GOLD.with_alpha(a));
                }
            }
            TextKind::BannerSub => {
                if let Some(b) = &story_ui.banner {
                    let mut s = if b.decided_by.is_empty() { String::new() } else { format!("Decided by {}", pretty_id(&b.decided_by)) };
                    if !b.reason.is_empty() {
                        if !s.is_empty() {
                            s.push_str(" - ");
                        }
                        s.push_str(&clip(&b.reason, 90));
                    }
                    set(&mut text, s);
                    let a = banner_age.map(|a| ((BANNER_LIFE_S - a) / 0.8).clamp(0.0, 1.0) as f32).unwrap_or(0.0);
                    set_color(&mut color, CREAM.with_alpha(a));
                }
            }
            TextKind::EndTitle => set(&mut text, ending.map(|e| if e.title.is_empty() { pretty_id(&e.id) } else { e.title.clone() }).unwrap_or_default()),
            TextKind::EndBranch => set(
                &mut text,
                ending
                    .map(|e| {
                        let b = if e.branch.is_empty() { story.map(|s| s.branch_title.clone()).unwrap_or_default() } else { pretty_id(&e.branch) };
                        format!("Branch: {b}")
                    })
                    .unwrap_or_default(),
            ),
            TextKind::EndDecided => set(
                &mut text,
                ending
                    .map(|e| {
                        if e.decided_by.is_empty() {
                            "Decided by the journey itself".to_string()
                        } else {
                            format!("Decided by: {}", e.decided_by.iter().map(|d| pretty_id(d)).collect::<Vec<_>>().join(", "))
                        }
                    })
                    .unwrap_or_default(),
            ),
            TextKind::EndEpilogue => set(&mut text, ending.map(|e| clip(&e.epilogue, 520)).unwrap_or_default()),
            TextKind::KoText => set(
                &mut text,
                "You wake on the cold road, bruised but breathing...".into(),
            ),
            TextKind::InsCombat => set(
                &mut text,
                display_npc
                    .map(|n| {
                        let hp = if n.max_hp > 0.0 { format!("HP {:.0}/{:.0}", n.hp.max(0.0), n.max_hp) } else { "HP --".into() };
                        let state = if n.combat_state.is_empty() { "idle".to_string() } else { pretty(&n.combat_state) };
                        let ally = if n.allegiance.is_empty() { "unaligned".to_string() } else { pretty_id(&n.allegiance) };
                        let mut flags = String::new();
                        if n.hostile {
                            flags.push_str(" | HOSTILE");
                        }
                        if n.downed {
                            flags.push_str(" | DOWNED");
                        }
                        if n.surrendered {
                            flags.push_str(" | SURRENDERED");
                        }
                        if n.attack_telegraph > 0.0 {
                            flags.push_str(&format!(" | WIND-UP {:.0}%", n.attack_telegraph * 100.0));
                        }
                        format!("{hp} | {state} | {ally}{flags}")
                    })
                    .unwrap_or_default(),
            ),
            TextKind::InsGoal => set(
                &mut text,
                display_npc
                    .map(|n| if n.goal.trim().is_empty() { "GOAL: (none surfaced)".to_string() } else { format!("GOAL: {}", clip(&n.goal, 120)) })
                    .unwrap_or_default(),
            ),
            TextKind::InsSecret => set(
                &mut text,
                display_npc
                    .map(|n| {
                        let secret = if n.secret.trim().is_empty() { "(none)".to_string() } else { clip(&n.secret, 120) };
                        let disc = if n.discretion_stance.trim().is_empty() { "-".to_string() } else { pretty(&n.discretion_stance) };
                        format!("SECRET: {secret}\nDISCRETION: {disc}")
                    })
                    .unwrap_or_default(),
            ),
            TextKind::Journal(i) => {
                let n = session.journal.len();
                // Newest first.
                let s = if i < n {
                    let e = &session.journal[n - 1 - i];
                    clip(&format!("[{}] {}: {}", e.tick, e.title, e.text), 140)
                } else if i == 0 {
                    "Nothing recorded yet.".into()
                } else {
                    String::new()
                };
                set(&mut text, s);
            }
            TextKind::InsHeader => {
                let s = match tel {
                    Some(tel) => format!(
                        "S1 {:.2}ms | S2 {:.0}ms | VRAM {:.0}MB\nFPS {:.0} / SIM {:.0}Hz | LOD T0 {} / T1 {} / T2 {}\nbackend {} | s1 {} | s2 calls {} | colliders {} | pred err {:.2}m",
                        tel.s1_ms, tel.s2_ms, tel.vram_mb, perf.fps, sim_hz, tel.tier_counts.t0, tel.tier_counts.t1, tel.tier_counts.t2, tel.backend, tel.s1_backend, tel.s2_calls,
                        if collision.from_server { "server" } else { "mirror" }, predictor.last_error_m
                    ),
                    None => format!("FPS {:.0} / SIM {:.0}Hz | awaiting telemetry", perf.fps, sim_hz),
                };
                set(&mut text, s);
            }
            TextKind::InsBadges => set(
                &mut text,
                display_npc
                    .map(|n| format!("{}  [LOD T{}] [{}] [{}]", n.name, n.lod_tier, n.style, pretty(&n.intent)))
                    .unwrap_or_else(|| "Focus an NPC (click or walk close)".into()),
            ),
            TextKind::InsActivity => set(
                &mut text,
                display_npc
                    .map(|n| {
                        let ga = &n.last_game_action;
                        let ga_s = if ga.cmd == "none" || ga.cmd.is_empty() {
                            "none".to_string()
                        } else {
                            format!("{}({}{})", ga.cmd, ga.target, if ga.value != 0.0 { format!(", {:.2}", ga.value) } else { String::new() })
                        };
                        format!("activity: {}\ngame_action: {}", pretty(&n.activity), ga_s)
                    })
                    .unwrap_or_default(),
            ),
            TextKind::InsSpace => set(
                &mut text,
                display_npc
                    .map(|n| {
                        format!(
                            "personal space {:.2}m | grudge {:.2} | rel trust {:.2} fear {:.2} | turns {}",
                            n.personal_space_r, n.rel.grudge, n.rel.trust, n.rel.fear, n.dialogue_turns
                        )
                    })
                    .unwrap_or_default(),
            ),
            TextKind::InsThought => set(
                &mut text,
                display_npc
                    .map(|n| {
                        if n.last_thought.trim().is_empty() {
                            "[THOUGHT] (no private thought yet)".to_string()
                        } else {
                            format!("[THOUGHT] {}", clip(&n.last_thought, 220))
                        }
                    })
                    .unwrap_or_else(|| "[THOUGHT] -".into()),
            ),
            TextKind::InsBarLabel(i) => {
                let v = display_npc.map(|n| match i {
                    0 => n.stance.fear,
                    1 => n.stance.trust,
                    2 => n.stance.urgency,
                    3 => n.stance.aggression,
                    4 => n.stress,
                    _ => n.patience,
                });
                set(&mut text, match v {
                    Some(v) => format!("{} {:.2}", BAR_LABELS[i], v),
                    None => BAR_LABELS[i].to_string(),
                });
            }
            TextKind::InsMemory => {
                let s = match display_npc {
                    Some(n) if !n.memory_summary.is_empty() => {
                        let mut s = "BehavioralMemoryGraph:".to_string();
                        for m in n.memory_summary.iter().take(4) {
                            s.push_str(&format!("\n- {}", clip(m, 70)));
                        }
                        s
                    }
                    Some(_) => "BehavioralMemoryGraph: (no episodes with Kael yet)".into(),
                    None => String::new(),
                };
                set(&mut text, s);
            }
            TextKind::TradeName => set(&mut text, trade.open.as_ref().map(|t| t.merchant_name.clone()).unwrap_or_default()),
            TextKind::TradeRole => set(&mut text, trade.open.as_ref().map(|t| t.role_title.clone()).unwrap_or_default()),
            TextKind::TradeBadge => set(
                &mut text,
                trade
                    .open
                    .as_ref()
                    .map(|t| {
                        let tag = if t.price_mult < 0.97 {
                            "FRIENDLY DISCOUNT"
                        } else if t.price_mult > 1.03 {
                            "GRUDGE MARKUP"
                        } else {
                            "STANDARD TALLY"
                        };
                        format!("{tag} x{:.2}", t.price_mult)
                    })
                    .unwrap_or_default(),
            ),
            TextKind::WareName(i) => set(&mut text, trade.open.as_ref().and_then(|t| t.wares.get(i)).map(|w| w.name.clone()).unwrap_or_default()),
            TextKind::WareDesc(i) => set(&mut text, trade.open.as_ref().and_then(|t| t.wares.get(i)).map(|w| clip(&w.desc, 60)).unwrap_or_default()),
            TextKind::WareBuy(i) => {
                let s = trade.open.as_ref().and_then(|t| t.wares.get(i)).map(|w| format!("Buy - {}s", w.price)).unwrap_or_default();
                set(&mut text, s);
            }
            TextKind::Toast(i) => {
                if let Some(item) = toasts.items.get(i) {
                    let age = time.elapsed_secs_f64() - item.born_s;
                    let fade = (((TOAST_LIFE_S - age) / 0.5).clamp(0.0, 1.0)) as f32;
                    set(&mut text, clip(&item.text, 110));
                    set_color(&mut color, CREAM.with_alpha(fade));
                }
            }
        }
    }
}

fn update_images(
    session: Res<Session>,
    trade: Res<TradeState>,
    art: Res<Art>,
    predictor: Res<PlayerPredictor>,
    mut q: Query<(&ImageKind, &mut ImageNode)>,
) {
    let player = session.player();
    for (kind, mut img) in &mut q {
        let want = match kind {
            ImageKind::Portrait => session
                .display_npc(predictor.pos)
                .map(|n| art.portrait(&portrait_key_for(n)))
                .unwrap_or_else(|| art.portrait(player.map(|p| p.portrait_key.as_str()).filter(|k| !k.is_empty()).unwrap_or("portrait_knight"))),
            ImageKind::WeaponIcon => match player.and_then(|p| p.weapon()) {
                Some(w) => art.item_icon(w.icon_key()),
                None => match player.map(|p| p.equipped_weapon.as_str()) {
                    Some(w) if !w.is_empty() => art.item_icon(w),
                    _ => art.portrait("player"),
                },
            },
            ImageKind::QuickIcon(_) | ImageKind::BagIcon(_) => {
                let icon = match kind {
                    ImageKind::QuickIcon(i) => player.and_then(|p| p.quick_item(*i)),
                    ImageKind::BagIcon(i) => player.and_then(|p| p.items.get(*i)),
                    _ => None,
                }
                .map(|it| art.item_icon(it.icon_key()));
                // Empty slots must not show the default (white) texture.
                let tint = if icon.is_some() { Color::WHITE } else { Color::NONE };
                if img.color != tint {
                    img.color = tint;
                }
                icon.unwrap_or_default()
            }
            ImageKind::TradePortrait => {
                let key = trade
                    .open
                    .as_ref()
                    .map(|t| if !t.portrait_key.is_empty() { t.portrait_key.as_str() } else { t.sprite_key.as_str() })
                    .unwrap_or("merchant");
                art.portrait(key)
            }
        };
        if img.image != want {
            img.image = want;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ActiveEventState;

    fn heat(state: &str, level: i32, bounty: i64) -> HeatState {
        HeatState { state: state.into(), level, bounty, ..Default::default() }
    }

    #[test]
    fn heat_banner_states() {
        assert!(heat_view(&heat("clear", 0, 0), false).is_none(), "clear + no bounty hides the banner");
        assert!(heat_view(&HeatState::default(), false).is_none());
        let w = heat_view(&heat("witness", 0, 0), false).unwrap();
        assert_eq!((w.title.as_str(), w.severity), ("WITNESS RUNNING!", 2));
        assert!(w.hint.contains("[C] Social") && w.hint.contains("Defuse") && w.hint.contains("Bribe") && w.hint.contains("Antagonize"));
        let mut h = heat("wanted", 2, 15);
        h.crime = "Assault".into();
        let v = heat_view(&h, false).unwrap();
        assert_eq!(v.title, "WANTED - Assault (Bounty 15s)");
        assert!(v.hint.starts_with("[C] Social") && v.hint.contains("surrender") && v.level == 2 && v.search.is_none());
        let mut s = heat("searching", 1, 10);
        s.search_progress = 1.7;
        let v = heat_view(&s, false).unwrap();
        assert_eq!((v.title.as_str(), v.severity, v.search), ("SEARCHING - EVADING", 1, Some(1.0)));
        let b = heat_view(&heat("clear", 0, 8), false).unwrap();
        assert_eq!((b.title.as_str(), b.severity, b.hint), ("BOUNTY 8s", 0, "[C] Social: pay fine near Watch"));
        let c = heat_view(&heat("clear", 0, 0), true).unwrap();
        assert_eq!(c.title, "CURFEW HAIL");
        // Every title fits the 300 px banner (clip at 34 chars keeps it on one line).
        let mut long = heat("wanted", 3, 120);
        long.crime = "Assaulting a Watchman".into();
        assert!(heat_view(&long, false).unwrap().title.len() > 20);
    }

    #[test]
    fn event_callout_prefers_fresh_banner_then_nearest_live() {
        let mut f = WorldStateFrame::default();
        assert!(event_callout(Some(&f), None, Vec2::ZERO).is_none());
        f.active_events = vec![
            ActiveEventState { id: "far".into(), title: "Far Scene".into(), phase: "started".into(), pos: [30.0, 30.0], ..Default::default() },
            ActiveEventState {
                id: "market_quarrel".into(),
                title: "Market Square Quarrel".into(),
                phase: "updated".into(),
                pos: [9.0, 10.0],
                summary: "Silas Crane argues with Dorran Ironside over prices".into(),
                ..Default::default()
            },
            ActiveEventState { id: "done".into(), title: "Done".into(), phase: "resolved".into(), pos: [10.0, 10.0], ..Default::default() },
        ];
        assert_eq!(
            event_callout(Some(&f), None, Vec2::new(10.0, 10.0)).unwrap(),
            "LIVE: Market Square Quarrel - Silas Crane argues with Dorran Ironside over prices"
        );
        let banner = WorldEventBanner {
            event_id: "done".into(),
            title: "Done".into(),
            summary: "Silas backed off.".into(),
            phase: "resolved".into(),
            pos: Vec2::ZERO,
            born_s: 0.0,
        };
        assert_eq!(event_callout(Some(&f), Some(&banner), Vec2::ZERO).unwrap(), "RESOLVED: Done - Silas backed off.");
    }

    #[test]
    fn npc_card_task_mood_and_relationship() {
        let mut n = NpcState { task_label: "Selling bread at the stall".into(), mood: "warm".into(), ..Default::default() };
        assert_eq!(task_mood_line(&n), "Selling bread at the stall - warm");
        n.mood.clear();
        assert_eq!(task_mood_line(&n), "Selling bread at the stall");
        n.task_label.clear();
        assert_eq!(task_mood_line(&n), "");
        n.rel.trust = 0.8;
        assert_eq!(n.relationship_label(), "Trusted");
        n.rel.trust = 0.6;
        assert_eq!(n.relationship_label(), "Friendly");
        n.rel.grudge = 0.35;
        assert_eq!(n.relationship_label(), "Wary");
        n.hostile = true;
        assert_eq!(n.relationship_label(), "Hostile");
        assert_ne!(rel_color("Hostile"), rel_color("Trusted"));
    }
}
