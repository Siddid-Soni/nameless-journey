//! Rich 16-bit pixel-art harbor world: procedural ground & architecture, Y-sorted Nano Banana
//! sprites, snapshot-interpolated NPC animation, atmosphere (beat tint, lantern glow, rain,
//! embers, dust), Gizmos acoustic rings / F1 debug cones, world-anchored speech overlays and
//! click-to-focus.

use crate::interp::{NpcVisualFilter, PlayerPredictor, SnapshotBuffer, wrap_angle};
use crate::pixelart::*;
use crate::protocol::{HeatState, LayoutMeta, NpcState, icon_key};
use crate::sfx::{Sfx, SfxQueue};
use crate::state::{
    CoreSet, FLOAT_LIFE_S, Fx, HarborFx, LANTERN_FLARE_S, MAX_FLOATERS, PICKUP_RANGE_M, Session,
    StoryUi, UiAction, UiActionMsg, UiState, VfxKind, pretty_id,
};
use crate::ui::BlocksWorld;
use bevy::prelude::*;
use bevy::sprite::{Anchor, SpriteImageMode};
use bevy::window::PrimaryWindow;
use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

pub const CHAR_SCALE: f32 = 1.5;
pub const CAMERA_SCALE: f32 = 0.8;
const FRAME_W: u32 = 32;
const FRAME_H: u32 = 48;
/// Sprite anchor (0.5, 0.96) from the asset manifest => feet at 4% above the bottom edge.
const FEET_ANCHOR: Anchor = Anchor(Vec2::new(0.0, -0.46));
const HEAD_HEIGHT_PX: f32 = FRAME_H as f32 * CHAR_SCALE * 0.92;

pub const ARCHETYPES: [&str; 6] = [
    "player",
    "guard",
    "merchant",
    "docker",
    "townsfolk",
    "clerk",
];

/// Bespoke story-lead portraits (in addition to the archetype portraits).
pub const STORY_PORTRAITS: [&str; 6] = ["ysolde", "osric", "brannoc", "liesel", "corwen", "magda"];

pub const ITEM_KEYS: [&str; 12] = [
    "barley_loaf",
    "smoked_herring",
    "pickled_eels",
    "tavern_ale",
    "dock_knife",
    "belaying_pin",
    "watch_truncheon",
    "lantern_oil",
    "bonded_grain_sack",
    "cooked_ledger",
    "guild_wharf_pass",
    "shed_key",
];

pub const VFX_KEYS: [&str; 8] = [
    "slash_arc_1",
    "slash_arc_2",
    "heavy_cleave",
    "parry_spark",
    "hit_spark",
    "dodge_dust",
    "coin_pouch",
    "evidence_chest",
];

const VFX_POOL: usize = 24;
const AFTERIMAGES: usize = 6;

#[inline]
pub fn m2px(p: Vec2) -> Vec2 {
    Vec2::new(p.x * PX_PER_M_X, p.y * PX_PER_M_Y)
}

#[inline]
pub fn ysort_z(y_m: f32) -> f32 {
    50.0 - y_m * 0.02
}

pub fn sprite_key_for(n: &NpcState) -> &'static str {
    let k = if n.sprite_key.is_empty() {
        n.archetype.as_str()
    } else {
        n.sprite_key.as_str()
    };
    match k {
        "guard" => "guard",
        "merchant" => "merchant",
        "docker" => "docker",
        "clerk" => "clerk",
        "player" => "player",
        _ => "townsfolk",
    }
}

/// Portrait key for an NPC: its bespoke `portrait_key` (e.g. `ysolde`) when set, else its sprite.
pub fn portrait_key_for(n: &NpcState) -> &str {
    let k = icon_key(n.portrait_key.trim());
    let k = k.strip_prefix("portrait_").unwrap_or(k);
    if k.is_empty() { sprite_key_for(n) } else { k }
}

/// World-frame yaw (m) -> on-screen angle (px), accounting for the anisotropic pixel grid.
pub fn screen_angle(yaw: f32) -> f32 {
    (yaw.sin() * PX_PER_M_Y).atan2(yaw.cos() * PX_PER_M_X)
}

// ---------------------------------------------------------------------------------------------
// Resources & components
// ---------------------------------------------------------------------------------------------

#[derive(Resource)]
pub struct Art {
    pub sheets: HashMap<&'static str, Handle<Image>>,
    pub portraits: HashMap<&'static str, Handle<Image>>,
    pub items: HashMap<&'static str, Handle<Image>>,
    pub vfx: HashMap<&'static str, Handle<Image>>,
    pub board: Handle<Image>,
    pub atlas: Handle<TextureAtlasLayout>,
    pub stall_open: Handle<Image>,
    pub stall_closed: Handle<Image>,
    pub lantern: Handle<Image>,
    pub crates: Handle<Image>,
    pub gate_closed: Handle<Image>,
    pub gate_open: Handle<Image>,
    pub boat: Handle<Image>,
    pub glow: Handle<Image>,
    pub soft: Handle<Image>,
    pub white: Handle<Image>,
    pub bolt: Handle<Image>,
    pub bell: Handle<Image>,
}

impl Art {
    pub fn portrait(&self, key: &str) -> Handle<Image> {
        let key = icon_key(key);
        self.portraits
            .get(key.strip_prefix("portrait_").unwrap_or(key))
            .or_else(|| self.portraits.get("townsfolk"))
            .cloned()
            .unwrap_or_default()
    }

    /// 32x32 item icon (`dock_knife`, `items/dock_knife.png`, ...), falling back to a coin pouch.
    pub fn item_icon(&self, key: &str) -> Handle<Image> {
        self.items
            .get(icon_key(key))
            .or_else(|| self.vfx.get(icon_key(key)))
            .or_else(|| self.vfx.get("coin_pouch"))
            .cloned()
            .unwrap_or_default()
    }

    pub fn vfx(&self, key: &str) -> Handle<Image> {
        self.vfx.get(key).cloned().unwrap_or_default()
    }
}

#[derive(Component)]
pub struct MainCamera;

#[derive(Component)]
struct StaticWorld;

#[derive(Component)]
struct GateSprite {
    door_id: String,
}

#[derive(Component)]
struct StallSprite {
    stall_id: String,
    owner_id: String,
}

#[derive(Component)]
struct LanternGlow {
    phase: f32,
    base_alpha: f32,
    base_size: Vec2,
    /// Harbor lantern this glow belongs to (`None` = tavern window spill, always warm).
    lantern_id: Option<String>,
    /// Warm (lit) colour.
    warm: Vec3,
    /// Smoothed 0 (unlit, cool) .. 1 (lit, warm golden).
    lit_k: f32,
}

/// Cool dim tint of an unlit lantern at calm dusk.
const UNLIT_RGB: Vec3 = Vec3::new(0.55, 0.62, 0.78);

/// 0..1 target warmth of a lantern: lit by Eamon, or every lantern once the curfew falls.
pub fn lantern_target(lit: bool, beat: &str) -> f32 {
    if lit || beat == "dusk_curfew" { 1.0 } else { 0.0 }
}

#[derive(Component)]
struct BellSwing;

#[derive(Component)]
struct Bobbing {
    base: Vec3,
    phase: f32,
}

#[derive(Component)]
struct WaterLayer {
    speed: f32,
    base: Vec3,
}

#[derive(Component)]
struct TintOverlay;

#[derive(Component)]
struct RainDrop {
    offset: Vec2,
    speed: f32,
}

#[derive(Component)]
struct Ember {
    offset: Vec2,
    speed: f32,
    phase: f32,
}

#[derive(Component)]
struct Puff {
    born_s: f64,
    active: bool,
}

#[derive(Resource, Default)]
pub struct PuffPool {
    entities: Vec<Entity>,
    next: usize,
    requests: Vec<Vec2>,
}

#[derive(Resource, Default)]
struct Weather {
    rain: f32,
    embers: f32,
    tint: Vec4,
    built_gen: u32,
}

#[derive(Resource, Default)]
pub struct CharIndex {
    pub by_id: HashMap<String, Entity>,
}

#[derive(Component)]
pub struct CharSprite {
    pub id: String,
    pub is_player: bool,
    pub dir: usize,
    pending_dir: usize,
    pending_t: f32,
    phase: f32,
    last_col: usize,
    /// Interpolated / predicted world position in meters (used by overlays & click picking).
    pub render_pos: Vec2,
    pub render_yaw: f32,
}

#[derive(Component)]
struct Shadow;

#[derive(Component)]
struct VfxSprite {
    kind: VfxKind,
    born_s: f64,
    life: f32,
    active: bool,
    base: f32,
    angle: f32,
    spin: f32,
}

#[derive(Resource, Default)]
pub struct VfxPool {
    entities: Vec<Entity>,
    next: usize,
}

#[derive(Component)]
struct AfterImage {
    born_s: f64,
    active: bool,
}

#[derive(Resource, Default)]
pub struct AfterImagePool {
    entities: Vec<Entity>,
    next: usize,
    last_spawn_s: f64,
}

#[derive(Component)]
struct PickupSprite {
    id: String,
    base: Vec2,
    phase: f32,
}

#[derive(Component)]
struct PickupGlow;

#[derive(Component)]
struct InteractSprite {
    id: String,
}

#[derive(Component)]
struct InteractGlow;

#[derive(Component)]
struct FloaterNode(usize);

#[derive(Component)]
struct InteractPrompt;

#[derive(Component)]
struct InteractPromptText;

// World-anchored UI overlays.
#[derive(Component)]
struct NpcOverlay {
    id: String,
}

#[derive(Component)]
struct OverlayBanner;

#[derive(Component)]
struct OverlayBubble;

#[derive(Component)]
struct OverlayBubbleText;

#[derive(Component)]
struct OverlayThink;

#[derive(Component)]
struct OverlayThinkText;

#[derive(Component)]
struct OverlayName;

#[derive(Component)]
struct OverlayAlert;

#[derive(Component)]
struct OverlayTag;

#[derive(Component)]
struct OverlayHp;

/// Compact amber activity line under the name (`"Hawking smoked herring"`).
#[derive(Component)]
struct OverlayTask;

/// `[WITNESS]` (pulsing crimson) / `[SILENCED]` badge.
#[derive(Component)]
struct OverlayWitness;

#[derive(Component)]
struct OverlayHpFill {
    id: String,
}

pub struct WorldRenderPlugin;

impl Plugin for WorldRenderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PuffPool>()
            .init_resource::<Weather>()
            .init_resource::<CharIndex>()
            .init_resource::<VfxPool>()
            .init_resource::<AfterImagePool>()
            .add_systems(Startup, setup_world)
            .add_systems(
                Update,
                (
                    rebuild_static_world,
                    sync_characters,
                    sync_pickups_and_interactables,
                    animate_characters,
                    update_afterimages,
                    update_props,
                    animate_pickups_and_interactables,
                    camera_follow,
                    update_weather,
                    update_combat_vfx,
                    update_puffs,
                    update_overlays,
                    update_overlay_hp,
                    update_floaters,
                    update_interact_prompt,
                )
                    .chain()
                    .in_set(CoreSet::Simulate),
            )
            .add_systems(
                Update,
                (click_to_focus, draw_gizmos).in_set(CoreSet::Present),
            );
    }
}

// ---------------------------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------------------------

pub fn setup_world(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
    mut layouts: ResMut<Assets<TextureAtlasLayout>>,
    mut puffs: ResMut<PuffPool>,
    mut vfx_pool: ResMut<VfxPool>,
    mut after_pool: ResMut<AfterImagePool>,
) {
    let mut sheets = HashMap::new();
    let mut portraits = HashMap::new();
    for k in ARCHETYPES {
        sheets.insert(k, assets.load(format!("sprites/{k}.png")));
        portraits.insert(k, assets.load(format!("portraits/portrait_{k}.png")));
    }
    for k in STORY_PORTRAITS {
        portraits.insert(k, assets.load(format!("portraits/portrait_{k}.png")));
    }
    let items: HashMap<&'static str, Handle<Image>> = ITEM_KEYS
        .iter()
        .map(|&k| (k, assets.load(format!("items/{k}.png"))))
        .collect();
    let vfx: HashMap<&'static str, Handle<Image>> = VFX_KEYS
        .iter()
        .map(|&k| (k, assets.load(format!("vfx/{k}.png"))))
        .collect();
    let atlas = layouts.add(TextureAtlasLayout::from_grid(
        UVec2::new(FRAME_W, FRAME_H),
        4,
        4,
        None,
        None,
    ));
    let art = Art {
        sheets,
        portraits,
        items,
        vfx,
        board: images.add(gen_notice_board()),
        atlas,
        stall_open: assets.load("props/stall_open.png"),
        stall_closed: assets.load("props/stall_closed.png"),
        lantern: assets.load("props/lantern.png"),
        crates: assets.load("props/crates.png"),
        gate_closed: assets.load("props/gate_closed.png"),
        gate_open: assets.load("props/gate_open.png"),
        boat: assets.load("props/boat.png"),
        glow: images.add(gen_glow(128)),
        soft: images.add(gen_soft_ellipse(32, 16)),
        white: images.add(gen_white()),
        bolt: images.add(gen_bolt()),
        bell: images.add(gen_bell()),
    };

    // Camera (native Y-up, pixel-art zoom).
    commands.spawn((
        Camera2d,
        Projection::Orthographic(OrthographicProjection {
            scale: CAMERA_SCALE,
            ..OrthographicProjection::default_2d()
        }),
        Transform::from_xyz(10.0 * PX_PER_M_X, 9.5 * PX_PER_M_Y, 0.0),
        MainCamera,
    ));

    // Ground plate (generated once).
    let layout = LayoutMeta::default();
    let ground = images.add(gen_ground(
        layout.water_y,
        (
            layout.pier.min_x,
            layout.pier.min_y,
            layout.pier.max_x,
            layout.pier.max_y,
        ),
    ));
    commands.spawn((
        Sprite {
            image: ground,
            ..default()
        },
        Anchor::BOTTOM_LEFT,
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // Harbor water: deep gradient + two scrolling wave layers beneath the ground plate.
    let water_top = layout.water_y * PX_PER_M_Y;
    let water_h = water_top + 900.0;
    let water_w = GROUND_W as f32 + 2400.0;
    commands.spawn((
        Sprite {
            image: images.add(gen_water_gradient()),
            custom_size: Some(Vec2::new(water_w, water_h)),
            ..default()
        },
        Anchor::TOP_LEFT,
        Transform::from_xyz(-1200.0, water_top, -2.0),
    ));
    for (i, (seed, speed, alpha)) in [(7u32, 9.0f32, 0.85f32), (13, -5.5, 0.6)]
        .into_iter()
        .enumerate()
    {
        let base = Vec3::new(
            -1200.0,
            water_top - 4.0 - i as f32 * 20.0,
            -1.5 + i as f32 * 0.1,
        );
        commands.spawn((
            Sprite {
                image: images.add(gen_waves(seed)),
                custom_size: Some(Vec2::new(water_w, water_h)),
                image_mode: SpriteImageMode::Tiled {
                    tile_x: true,
                    tile_y: true,
                    stretch_value: 1.0,
                },
                color: Color::srgba(1.0, 1.0, 1.0, alpha),
                ..default()
            },
            Anchor::TOP_LEFT,
            Transform::from_translation(base),
            WaterLayer { speed, base },
        ));
    }

    // Twilight tint overlay (follows the camera).
    commands.spawn((
        Sprite {
            image: art.white.clone(),
            custom_size: Some(Vec2::splat(9000.0)),
            color: Color::srgba(0.08, 0.1, 0.22, 0.2),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 90.0),
        TintOverlay,
    ));

    // Rain + ember particle pools (fixed size, recycled).
    for i in 0..150 {
        let ox = (rnd(i, 1, 99) - 0.5) * 1800.0;
        let oy = (rnd(i, 2, 99) - 0.5) * 1200.0;
        commands.spawn((
            Sprite {
                image: art.white.clone(),
                custom_size: Some(Vec2::new(1.5, 15.0)),
                color: Color::srgba(0.7, 0.8, 1.0, 0.0),
                ..default()
            },
            Transform::from_xyz(ox, oy, 95.0).with_rotation(Quat::from_rotation_z(-0.32)),
            RainDrop {
                offset: Vec2::new(ox, oy),
                speed: 820.0 + rnd(i, 3, 99) * 380.0,
            },
        ));
    }
    for i in 0..56 {
        let ox = (rnd(i, 4, 77) - 0.5) * 1800.0;
        let oy = (rnd(i, 5, 77) - 0.5) * 1200.0;
        let s = 2.0 + rnd(i, 6, 77) * 2.0;
        commands.spawn((
            Sprite {
                image: art.white.clone(),
                custom_size: Some(Vec2::splat(s)),
                color: Color::srgba(1.0, 0.55, 0.2, 0.0),
                ..default()
            },
            Transform::from_xyz(ox, oy, 94.0),
            Ember {
                offset: Vec2::new(ox, oy),
                speed: 30.0 + rnd(i, 7, 77) * 50.0,
                phase: rnd(i, 8, 77) * std::f32::consts::TAU,
            },
        ));
    }
    for _ in 0..32 {
        let e = commands
            .spawn((
                Sprite {
                    image: art.soft.clone(),
                    custom_size: Some(Vec2::new(14.0, 7.0)),
                    color: Color::srgba(0.85, 0.8, 0.7, 0.0),
                    ..default()
                },
                Transform::from_xyz(-9999.0, -9999.0, 1.0),
                Visibility::Hidden,
                Puff {
                    born_s: 0.0,
                    active: false,
                },
            ))
            .id();
        puffs.entities.push(e);
    }

    // Combat VFX sprite pool (recycled ring buffer).
    for _ in 0..VFX_POOL {
        let e = commands
            .spawn((
                Sprite {
                    image: art.vfx("hit_spark"),
                    custom_size: Some(Vec2::splat(48.0)),
                    ..default()
                },
                Transform::from_xyz(-9999.0, -9999.0, 93.0),
                Visibility::Hidden,
                VfxSprite {
                    kind: VfxKind::Hit,
                    born_s: 0.0,
                    life: 0.2,
                    active: false,
                    base: 48.0,
                    angle: 0.0,
                    spin: 0.0,
                },
            ))
            .id();
        vfx_pool.entities.push(e);
    }
    // Dodge-roll afterimages (player sheet frames).
    for _ in 0..AFTERIMAGES {
        let sprite = Sprite::from_atlas_image(
            art.sheets.get("player").cloned().unwrap_or_default(),
            TextureAtlas {
                layout: art.atlas.clone(),
                index: 0,
            },
        );
        let e = commands
            .spawn((
                Sprite {
                    custom_size: Some(Vec2::new(
                        FRAME_W as f32 * CHAR_SCALE,
                        FRAME_H as f32 * CHAR_SCALE,
                    )),
                    color: Color::srgba(0.6, 0.9, 1.0, 0.0),
                    ..sprite
                },
                FEET_ANCHOR,
                Transform::from_xyz(-9999.0, -9999.0, 1.0),
                Visibility::Hidden,
                AfterImage {
                    born_s: 0.0,
                    active: false,
                },
            ))
            .id();
        after_pool.entities.push(e);
    }

    // Floating damage / status callouts (world-projected UI text pool).
    for i in 0..MAX_FLOATERS {
        commands.spawn((
            Text::new(""),
            TextFont {
                font_size: FontSize::Px(16.0),
                ..default()
            },
            TextColor(Color::WHITE),
            TextShadow {
                offset: Vec2::new(1.5, 1.5),
                color: Color::srgba(0.0, 0.0, 0.0, 0.9),
            },
            TextLayout::no_wrap(),
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                ..default()
            },
            GlobalZIndex(3),
            FloaterNode(i),
        ));
    }
    // `[E] Pick up ...` / `[E] Inspect ...` prompt.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                display: Display::None,
                padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(4.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.08, 0.1, 0.15, 0.88)),
            BorderColor::all(Color::srgb(1.0, 0.85, 0.49)),
            GlobalZIndex(2),
            InteractPrompt,
        ))
        .with_children(|p| {
            p.spawn((
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(12.0),
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.85, 0.49)),
                TextLayout::no_wrap(),
                InteractPromptText,
            ));
        });

    commands.insert_resource(art);
}

// ---------------------------------------------------------------------------------------------
// Static world (rebuilt on every world_meta)
// ---------------------------------------------------------------------------------------------

fn spawn_block(
    commands: &mut Commands,
    images: &mut Assets<Image>,
    style: BlockStyle,
    b: (f32, f32, f32, f32),
    face_h: u32,
    seed: u32,
) {
    let (x0, y0, x1, y1) = b;
    let w = ((x1 - x0) * PX_PER_M_X).round().max(4.0) as u32;
    let d = ((y1 - y0) * PX_PER_M_Y).round().max(4.0) as u32;
    let img = images.add(gen_block(style, w, d, face_h, seed));
    commands.spawn((
        Sprite {
            image: img,
            ..default()
        },
        Anchor::BOTTOM_LEFT,
        Transform::from_xyz(x0 * PX_PER_M_X, y0 * PX_PER_M_Y, ysort_z(y0)),
        StaticWorld,
    ));
}

#[allow(clippy::too_many_arguments)]
fn rebuild_static_world(
    mut commands: Commands,
    session: Res<Session>,
    art: Res<Art>,
    mut images: ResMut<Assets<Image>>,
    mut weather: ResMut<Weather>,
    old: Query<Entity, With<StaticWorld>>,
) {
    if session.layout_gen == weather.built_gen {
        return;
    }
    weather.built_gen = session.layout_gen;
    for e in &old {
        commands.entity(e).despawn();
    }
    let Some(layout) = session.layout.as_ref() else {
        return;
    };

    for b in &layout.buildings {
        match b.kind.as_str() {
            "tavern" => {
                spawn_block(
                    &mut commands,
                    &mut images,
                    BlockStyle::Tavern,
                    (b.min_x, b.min_y, b.max_x, b.max_y),
                    76,
                    3,
                );
                // Warm window spill on the cobbles.
                for k in 0..3 {
                    let x = b.min_x + (b.max_x - b.min_x) * (0.18 + k as f32 * 0.32);
                    commands.spawn((
                        Sprite {
                            image: art.glow.clone(),
                            custom_size: Some(Vec2::new(150.0, 70.0)),
                            color: Color::srgba(1.0, 0.72, 0.3, 0.22),
                            ..default()
                        },
                        Transform::from_xyz(x * PX_PER_M_X, b.min_y * PX_PER_M_Y - 8.0, 91.0),
                        LanternGlow {
                            phase: k as f32 * 1.7,
                            base_alpha: 0.22,
                            base_size: Vec2::new(150.0, 70.0),
                            lantern_id: None,
                            warm: Vec3::new(1.0, 0.72, 0.3),
                            lit_k: 1.0,
                        },
                        StaticWorld,
                    ));
                }
            }
            "grain_shed" => {
                // Mirror the walled obstacle set from world_builder.py, clipped to the building box.
                let walls = [
                    (b.min_x, b.min_y, 15.2f32.max(b.min_x), b.max_y),
                    (15.2, 17.3, b.max_x, b.max_y),
                    (17.7, b.min_y, b.max_x, 17.3),
                    (16.6, b.min_y, 17.7, 14.4),
                ];
                for (i, w) in walls.into_iter().enumerate() {
                    if w.2 - w.0 > 0.05 && w.3 - w.1 > 0.05 {
                        spawn_block(
                            &mut commands,
                            &mut images,
                            BlockStyle::Stone,
                            w,
                            56,
                            10 + i as u32,
                        );
                    }
                }
            }
            "net_shed" => spawn_block(
                &mut commands,
                &mut images,
                BlockStyle::NetShed,
                (b.min_x, b.min_y, b.max_x, b.max_y),
                50,
                5,
            ),
            _ => spawn_block(
                &mut commands,
                &mut images,
                BlockStyle::Stone,
                (b.min_x, b.min_y, b.max_x, b.max_y),
                50,
                8,
            ),
        }
    }

    for d in &layout.doors {
        let w = (d.max_x - d.min_x) * PX_PER_M_X;
        let open = session
            .doors
            .iter()
            .find(|x| x.id == d.id)
            .map(|x| x.is_open)
            .unwrap_or(d.is_open);
        commands.spawn((
            Sprite {
                image: if open {
                    art.gate_open.clone()
                } else {
                    art.gate_closed.clone()
                },
                custom_size: Some(Vec2::new(w, w)),
                ..default()
            },
            Anchor(Vec2::new(0.0, -0.44)),
            Transform::from_xyz(
                (d.min_x + d.max_x) * 0.5 * PX_PER_M_X,
                d.min_y * PX_PER_M_Y,
                ysort_z(d.min_y),
            ),
            GateSprite {
                door_id: d.id.clone(),
            },
            StaticWorld,
        ));
    }

    for s in &layout.stalls {
        let w = (s.max_x - s.min_x) * PX_PER_M_X;
        let tint = match s.theme.as_str() {
            "fish" => Color::srgb(0.9, 0.97, 1.0),
            "bread" => Color::srgb(1.0, 0.95, 0.85),
            "rope" => Color::srgb(0.95, 0.9, 0.85),
            _ => Color::srgb(1.0, 0.97, 0.88),
        };
        commands.spawn((
            Sprite {
                image: art.stall_open.clone(),
                custom_size: Some(Vec2::new(w, w)),
                color: tint,
                ..default()
            },
            Anchor(Vec2::new(0.0, -0.44)),
            Transform::from_xyz(
                (s.min_x + s.max_x) * 0.5 * PX_PER_M_X,
                s.min_y * PX_PER_M_Y,
                ysort_z(s.min_y),
            ),
            StallSprite {
                stall_id: s.id.clone(),
                owner_id: s.owner_id.clone(),
            },
            StaticWorld,
        ));
    }

    for c in &layout.crates {
        let w = (c.max_x - c.min_x) * PX_PER_M_X * 1.05;
        commands.spawn((
            Sprite {
                image: art.crates.clone(),
                custom_size: Some(Vec2::new(w, w)),
                ..default()
            },
            Anchor(Vec2::new(0.0, -0.44)),
            Transform::from_xyz(
                (c.min_x + c.max_x) * 0.5 * PX_PER_M_X,
                c.min_y * PX_PER_M_Y,
                ysort_z(c.min_y),
            ),
            StaticWorld,
        ));
    }

    for l in &layout.lanterns {
        let p = m2px(Vec2::new(l.x, l.y));
        let size = 48.0 * 1.6;
        let lantern = commands
            .spawn((
                Sprite {
                    image: art.lantern.clone(),
                    custom_size: Some(Vec2::splat(size)),
                    ..default()
                },
                Anchor(Vec2::new(0.0, -0.44)),
                Transform::from_xyz(p.x, p.y, ysort_z(l.y)),
                StaticWorld,
            ))
            .id();
        if l.has_bell {
            commands.entity(lantern).with_children(|parent| {
                parent.spawn((
                    Sprite {
                        image: art.bell.clone(),
                        custom_size: Some(Vec2::splat(18.0)),
                        ..default()
                    },
                    Anchor(Vec2::new(0.0, 0.5)),
                    Transform::from_xyz(16.0, 52.0, 0.01),
                    BellSwing,
                ));
            });
        }
        let glow_size = Vec2::new(250.0, 190.0);
        commands.spawn((
            Sprite {
                image: art.glow.clone(),
                custom_size: Some(glow_size),
                color: Color::srgba(0.96, 0.64, 0.21, 0.3),
                ..default()
            },
            Transform::from_xyz(p.x, p.y + 40.0, 91.0),
            LanternGlow {
                phase: l.x * 1.3 + l.y,
                base_alpha: 0.3,
                base_size: glow_size,
                lantern_id: Some(l.id.clone()),
                warm: Vec3::new(0.96, 0.64, 0.21),
                lit_k: 0.0,
            },
            StaticWorld,
        ));
        commands.spawn((
            Sprite {
                image: art.glow.clone(),
                custom_size: Some(Vec2::splat(46.0)),
                color: Color::srgba(1.0, 0.85, 0.5, 0.55),
                ..default()
            },
            Transform::from_xyz(p.x, p.y + 58.0, 92.0),
            LanternGlow {
                phase: l.x * 2.1,
                base_alpha: 0.55,
                base_size: Vec2::splat(46.0),
                lantern_id: Some(l.id.clone()),
                warm: Vec3::new(1.0, 0.85, 0.5),
                lit_k: 0.0,
            },
            StaticWorld,
        ));
    }

    for (i, b) in layout.boats.iter().enumerate() {
        let p = m2px(Vec2::new(b.x, b.y));
        let base = Vec3::new(p.x, p.y, ysort_z(b.y));
        commands.spawn((
            Sprite {
                image: art.boat.clone(),
                custom_size: Some(Vec2::splat(64.0 * 1.8)),
                ..default()
            },
            Anchor(Vec2::new(0.0, -0.35)),
            Transform::from_translation(base),
            Bobbing {
                base,
                phase: i as f32 * 2.1,
            },
            StaticWorld,
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// Characters
// ---------------------------------------------------------------------------------------------

fn spawn_character(
    commands: &mut Commands,
    art: &Art,
    id: &str,
    sheet: &'static str,
    is_player: bool,
    pos: Vec2,
) -> Entity {
    let p = m2px(pos);
    let sprite = Sprite::from_atlas_image(
        art.sheets.get(sheet).cloned().unwrap_or_default(),
        TextureAtlas {
            layout: art.atlas.clone(),
            index: 0,
        },
    );
    let e = commands
        .spawn((
            Sprite {
                custom_size: Some(Vec2::new(
                    FRAME_W as f32 * CHAR_SCALE,
                    FRAME_H as f32 * CHAR_SCALE,
                )),
                ..sprite
            },
            FEET_ANCHOR,
            Transform::from_xyz(p.x, p.y, ysort_z(pos.y)),
            CharSprite {
                id: id.to_string(),
                is_player,
                dir: 0,
                pending_dir: 0,
                pending_t: 0.0,
                phase: 0.0,
                last_col: 0,
                render_pos: pos,
                render_yaw: -FRAC_PI_2,
            },
        ))
        .id();
    commands.entity(e).with_children(|parent| {
        parent.spawn((
            Sprite {
                image: art.soft.clone(),
                custom_size: Some(Vec2::new(30.0, 11.0)),
                color: Color::srgba(0.02, 0.03, 0.08, 0.55),
                ..default()
            },
            Transform::from_xyz(0.0, 2.0, -0.005),
            Shadow,
        ));
    });
    e
}

fn spawn_overlay(commands: &mut Commands, art: &Art, id: &str) {
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(3.0),
                ..default()
            },
            GlobalZIndex(1),
            Visibility::Hidden,
            NpcOverlay { id: id.to_string() },
        ))
        .with_children(|p| {
            // Urgent "!" while this NPC winds up an attack (dodge / parry cue).
            p.spawn((
                Text::new("!"),
                TextFont {
                    font_size: FontSize::Px(22.0),
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.32, 0.2)),
                TextShadow {
                    offset: Vec2::new(1.5, 1.5),
                    color: Color::srgba(0.0, 0.0, 0.0, 0.9),
                },
                Node {
                    display: Display::None,
                    ..default()
                },
                OverlayAlert,
            ));
            p.spawn((
                Text::new("[WITNESS]"),
                TextFont {
                    font_size: FontSize::Px(11.0),
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.3, 0.26)),
                TextShadow {
                    offset: Vec2::new(1.0, 1.0),
                    color: Color::srgba(0.0, 0.0, 0.0, 0.95),
                },
                Node {
                    display: Display::None,
                    ..default()
                },
                OverlayWitness,
            ));
            p.spawn((
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(3.0)),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.62, 0.08, 0.1)),
                BorderColor::all(Color::srgb(1.0, 0.82, 0.5)),
                OverlayBanner,
            ))
            .with_children(|b| {
                b.spawn((
                    ImageNode::new(art.bolt.clone()),
                    Node {
                        width: Val::Px(9.0),
                        height: Val::Px(14.0),
                        ..default()
                    },
                ));
                b.spawn((
                    Text::new("[INTERRUPT]"),
                    TextFont {
                        font_size: FontSize::Px(11.0),
                        ..default()
                    },
                    TextColor(Color::srgb(1.0, 0.93, 0.85)),
                ));
            });
            p.spawn((
                Node {
                    display: Display::None,
                    max_width: Val::Px(250.0),
                    padding: UiRect::axes(Val::Px(7.0), Val::Px(4.0)),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(4.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.93, 0.89, 0.8, 0.95)),
                BorderColor::all(Color::srgb(0.08, 0.1, 0.15)),
                OverlayBubble,
            ))
            .with_children(|b| {
                b.spawn((
                    Text::new(""),
                    TextFont {
                        font_size: FontSize::Px(12.0),
                        ..default()
                    },
                    TextColor(Color::srgb(0.1, 0.1, 0.14)),
                    OverlayBubbleText,
                ));
            });
            p.spawn((
                Node {
                    display: Display::None,
                    padding: UiRect::axes(Val::Px(6.0), Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(8.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.08, 0.1, 0.15, 0.85)),
                OverlayThink,
            ))
            .with_children(|b| {
                b.spawn((
                    Text::new("..."),
                    TextFont {
                        font_size: FontSize::Px(13.0),
                        ..default()
                    },
                    TextColor(Color::srgb(1.0, 0.85, 0.49)),
                    OverlayThinkText,
                ));
            });
            p.spawn((
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(11.0),
                    ..default()
                },
                TextColor(Color::srgb(0.93, 0.89, 0.8)),
                TextShadow::default(),
                Node {
                    display: Display::None,
                    ..default()
                },
                OverlayName,
            ));
            p.spawn((
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(10.0),
                    ..default()
                },
                TextColor(Color::srgb(0.93, 0.78, 0.55)),
                TextShadow::default(),
                Node {
                    display: Display::None,
                    ..default()
                },
                OverlayTask,
            ));
            p.spawn((
                Text::new("[SURRENDERED]"),
                TextFont {
                    font_size: FontSize::Px(10.0),
                    ..default()
                },
                TextColor(Color::srgb(0.7, 0.85, 1.0)),
                TextShadow::default(),
                Node {
                    display: Display::None,
                    ..default()
                },
                OverlayTag,
            ));
            // Compact pixel HP bar (hostile / wounded only).
            p.spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(46.0),
                    height: Val::Px(6.0),
                    padding: UiRect::all(Val::Px(1.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.06, 0.05, 0.08, 0.9)),
                BorderColor::all(Color::srgb(0.08, 0.1, 0.15)),
                OverlayHp,
            ))
            .with_children(|b| {
                b.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(Color::srgb(0.85, 0.2, 0.22)),
                    OverlayHpFill { id: id.to_string() },
                ));
            });
        });
}

fn sync_characters(
    mut commands: Commands,
    session: Res<Session>,
    art: Res<Art>,
    mut index: ResMut<CharIndex>,
    overlays: Query<(Entity, &NpcOverlay)>,
) {
    if !index.by_id.contains_key("player") {
        let e = spawn_character(
            &mut commands,
            &art,
            "player",
            "player",
            true,
            Vec2::new(10.0, 9.5),
        );
        index.by_id.insert("player".into(), e);
    }
    let Some(frame) = session.latest.as_ref() else {
        return;
    };
    let mut seen: HashSet<&str> = HashSet::with_capacity(frame.npcs.len() + 1);
    seen.insert("player");
    for n in &frame.npcs {
        seen.insert(n.id.as_str());
        if !index.by_id.contains_key(&n.id) {
            let e = spawn_character(
                &mut commands,
                &art,
                &n.id,
                sprite_key_for(n),
                false,
                Vec2::new(n.pos[0], n.pos[1]),
            );
            index.by_id.insert(n.id.clone(), e);
            spawn_overlay(&mut commands, &art, &n.id);
        }
    }
    let stale: Vec<String> = index
        .by_id
        .keys()
        .filter(|k| !seen.contains(k.as_str()))
        .cloned()
        .collect();
    for id in stale {
        if let Some(e) = index.by_id.remove(&id) {
            commands.entity(e).despawn();
        }
        for (oe, o) in &overlays {
            if o.id == id {
                commands.entity(oe).despawn();
            }
        }
    }
}

fn sector_center(dir: usize) -> f32 {
    match dir {
        0 => -FRAC_PI_2,
        1 => PI,
        2 => 0.0,
        _ => FRAC_PI_2,
    }
}

fn dir_from_angle(a: f32) -> usize {
    let a = wrap_angle(a);
    if a.abs() <= FRAC_PI_4 {
        2
    } else if a > FRAC_PI_4 && a <= 3.0 * FRAC_PI_4 {
        3
    } else if (-3.0 * FRAC_PI_4..-FRAC_PI_4).contains(&a) {
        0
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn animate_characters(
    time: Res<Time>,
    session: Res<Session>,
    mut buffer: ResMut<SnapshotBuffer>,
    mut vis_filter: ResMut<NpcVisualFilter>,
    predictor: Res<PlayerPredictor>,
    fx: Res<Fx>,
    mut puffs: ResMut<PuffPool>,
    mut sfx: ResMut<SfxQueue>,
    mut q: Query<(
        &mut CharSprite,
        &mut Sprite,
        &mut Transform,
        &mut Visibility,
    )>,
) {
    let dt = time.delta_secs().min(0.1);
    let t = time.elapsed_secs();
    let now_s = time.elapsed_secs_f64();
    // Strictly monotonic PLL render clock: advanced exactly once per render frame.
    let render_ts = buffer.advance_clock(time.delta_secs_f64() * 1000.0);
    let generation = buffer.generation;
    let player_armed = session
        .latest
        .as_ref()
        .map(|f| f.player.armed)
        .unwrap_or(false);
    let pl = session.player();
    let p_downed = pl.is_some_and(|p| p.downed);
    let p_invuln = pl.is_some_and(|p| p.invulnerable);
    let p_swinging = now_s - fx.local_attack_s < 0.2;

    for (mut c, mut sprite, mut tf, mut vis) in &mut q {
        let (pos, vel, gaze, action, shaking) = if c.is_player {
            if !predictor.initialized {
                *vis = Visibility::Hidden;
                continue;
            }
            (
                predictor.pos,
                predictor.vel,
                predictor.yaw,
                !p_downed && (p_swinging || (player_armed && predictor.vel.length() < 0.1)),
                false,
            )
        } else {
            let Some(n) = session.npc(&c.id) else {
                continue;
            };
            let kin = render_ts
                .and_then(|r| buffer.sample(&c.id, r))
                .map(|k| vis_filter.update(&c.id, k, dt, generation));
            let (pos, vel, head) = match kin {
                Some(k) => (k.pos, k.vel, k.head_yaw),
                None => (
                    Vec2::new(n.pos[0], n.pos[1]),
                    Vec2::new(n.vel[0], n.vel[1]),
                    n.head_yaw,
                ),
            };
            let banner = fx.interrupt_banners.contains_key(&c.id);
            let fighting = n.combat_state == "attacking" || n.attack_telegraph > 0.0;
            (
                pos,
                vel,
                head,
                !n.downed && (n.weapon_drawn || n.recoiling || fighting),
                n.recoiling || banner,
            )
        };
        let npc = if c.is_player { None } else { session.npc(&c.id) };
        let lying = if c.is_player { p_downed } else { npc.is_some_and(|n| n.downed) };
        *vis = Visibility::Inherited;

        let speed = vel.length();
        let moving = speed > 0.15 && !lying;
        let desired = if moving { vel.y.atan2(vel.x) } else { gaze };
        c.render_yaw = desired;
        let cand = dir_from_angle(desired);
        if cand == c.dir {
            c.pending_t = 0.0;
        } else {
            let off = wrap_angle(desired - sector_center(c.dir)).abs();
            if off > FRAC_PI_4 + 0.22 {
                c.dir = cand;
                c.pending_t = 0.0;
            } else {
                if c.pending_dir != cand {
                    c.pending_dir = cand;
                    c.pending_t = 0.0;
                }
                c.pending_t += dt;
                let hold = if moving { 0.09 } else { 0.25 };
                if c.pending_t > hold {
                    c.dir = cand;
                    c.pending_t = 0.0;
                }
            }
        }

        let col = if action {
            3
        } else if moving {
            c.phase += speed * dt / 0.36;
            const CYCLE: [usize; 4] = [1, 0, 2, 0];
            CYCLE[(c.phase.floor() as i64).rem_euclid(4) as usize]
        } else {
            c.phase = 0.0;
            0
        };
        if moving && col != c.last_col && (col == 1 || col == 2) {
            if puffs.requests.len() < 16 {
                puffs.requests.push(pos);
            }
            if c.is_player {
                sfx.play(Sfx::Footstep);
            }
        }
        c.last_col = col;
        if let Some(atlas) = sprite.texture_atlas.as_mut() {
            let idx = c.dir * 4 + col;
            if atlas.index != idx {
                atlas.index = idx;
            }
        }
        let mut p = m2px(pos);
        if shaking {
            p.x += (t * 63.0).sin() * 2.0;
            p.y += (t * 41.0).cos() * 0.8;
        }

        // Combat read: hit flash, stagger wobble, knocked-out / surrendered / i-frame tints.
        let mut color = Color::WHITE;
        let mut rot = 0.0f32;
        if c.is_player {
            if p_downed {
                color = Color::srgb(0.55, 0.55, 0.62);
                rot = FRAC_PI_2;
            } else if predictor.is_dodging() {
                let k = predictor.dodge_timer / crate::interp::DODGE_DURATION_S;
                color = Color::srgba(0.7, 0.9, 1.0, 0.82);
                let side = if predictor.dodge_dir.x >= 0.0 { -1.0 } else { 1.0 };
                rot = side * 0.32 * (k * PI).sin();
            } else if p_invuln {
                let pulse = 0.5 + 0.5 * (t * 30.0).sin();
                color = Color::srgba(0.7 + 0.3 * pulse, 0.95, 1.0, 0.7 + 0.25 * pulse);
            }
        } else if let Some(n) = npc {
            if n.downed {
                color = Color::srgb(0.5, 0.5, 0.58);
                rot = FRAC_PI_2;
            } else if n.surrendered {
                color = Color::srgb(0.72, 0.8, 0.96);
            } else if n.is_staggered() {
                let pulse = 0.5 + 0.5 * (t * 18.0).sin();
                color = Color::srgb(1.0, 0.93 + 0.07 * pulse, 0.62 + 0.3 * pulse);
                p.x += (t * 28.0).sin() * 2.5;
                rot = (t * 21.0).sin() * 0.06;
            } else if n.attack_telegraph > 0.0 {
                let pulse = 0.5 + 0.5 * (t * 16.0).sin();
                color = Color::srgb(1.0, 0.82 + 0.18 * (1.0 - pulse), 0.75 + 0.25 * (1.0 - pulse));
            }
        }
        // Living-harbor body language: a gentle work bob / lean, an emphatic shake when arguing.
        if let Some(n) = npc
            && !moving
            && !lying
            && rot == 0.0
            && n.is_working()
        {
            let ph = c.id.len() as f32 * 0.9;
            if n.activity_state == "arguing" {
                let beat = ((t * 1.6 + ph).sin() > 0.35) as i32 as f32;
                p.x += (t * 17.0).sin() * 1.4 * beat;
                rot = (t * 3.1 + ph).sin() * 0.035;
            } else {
                p.y += (t * 4.2 + ph).sin().max(0.0) * 2.0;
                rot = (t * 2.1 + ph).sin() * 0.03;
            }
        }
        if fx.hit_flash.get(&c.id).is_some_and(|u| *u > now_s) {
            color = Color::srgb(1.0, 0.32, 0.3);
        }
        if sprite.color != color {
            sprite.color = color;
        }
        tf.rotation = Quat::from_rotation_z(rot);
        tf.translation = Vec3::new(p.x.round(), p.y.round(), ysort_z(pos.y));
        c.render_pos = pos;
    }
}

// ---------------------------------------------------------------------------------------------
// Props, camera, weather, particles
// ---------------------------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
fn update_props(
    time: Res<Time>,
    session: Res<Session>,
    art: Res<Art>,
    fx: Res<Fx>,
    harbor: Res<HarborFx>,
    mut gates: Query<
        (&GateSprite, &mut Sprite),
        (
            Without<StallSprite>,
            Without<LanternGlow>,
            Without<WaterLayer>,
        ),
    >,
    mut stalls: Query<
        (&StallSprite, &mut Sprite),
        (
            Without<GateSprite>,
            Without<LanternGlow>,
            Without<WaterLayer>,
        ),
    >,
    mut glows: Query<
        (&mut LanternGlow, &mut Sprite),
        (
            Without<GateSprite>,
            Without<StallSprite>,
            Without<WaterLayer>,
        ),
    >,
    mut bells: Query<&mut Transform, (With<BellSwing>, Without<Bobbing>, Without<WaterLayer>)>,
    mut boats: Query<(&Bobbing, &mut Transform), (Without<BellSwing>, Without<WaterLayer>)>,
    mut water: Query<(&WaterLayer, &mut Transform), (Without<BellSwing>, Without<Bobbing>)>,
) {
    let t = time.elapsed_secs();
    for (g, mut s) in &mut gates {
        let open = session
            .doors
            .iter()
            .find(|d| d.id == g.door_id)
            .map(|d| d.is_open)
            .unwrap_or(false);
        let want = if open {
            &art.gate_open
        } else {
            &art.gate_closed
        };
        if s.image != *want {
            s.image = want.clone();
        }
    }
    if let Some(f) = session.latest.as_ref() {
        for (st, mut s) in &mut stalls {
            let shut = f
                .stalls
                .iter()
                .find(|x| x.id == st.stall_id)
                .map(|x| x.shuttered)
                .unwrap_or(false)
                || session.npc(&st.owner_id).is_some_and(|n| n.shuttered);
            let want = if shut {
                &art.stall_closed
            } else {
                &art.stall_open
            };
            if s.image != *want {
                s.image = want.clone();
            }
        }
    }
    let beat = session.beat();
    let boost = match beat {
        "dusk_curfew" => 1.35,
        "rain" => 1.15,
        "strike_march" => 1.2,
        _ => 1.0,
    };
    let lit_list: &[String] = session.latest.as_ref().map(|f| f.lit_lanterns.as_slice()).unwrap_or(&[]);
    let now_s = time.elapsed_secs_f64();
    let k = 1.0 - (-time.delta_secs() * 2.5).exp();
    for (mut g, mut s) in &mut glows {
        let flicker =
            0.86 + 0.08 * (t * 7.3 + g.phase).sin() + 0.06 * (t * 13.1 + g.phase * 1.7).sin();
        // Unlit lanterns sit dim and cool; Eamon's trim (or the curfew) flares them warm gold.
        let (target, flare) = match g.lantern_id.as_deref() {
            Some(id) => {
                let lit = lit_list.iter().any(|x| x == id);
                let since = harbor.lantern_lit_s.get(id).map(|s0| now_s - s0).unwrap_or(f64::MAX);
                let flare = if since < LANTERN_FLARE_S { (1.0 - since / LANTERN_FLARE_S) as f32 } else { 0.0 };
                (lantern_target(lit, beat), flare)
            }
            None => (1.0, 0.0),
        };
        g.lit_k += (target - g.lit_k) * k;
        let lk = g.lit_k;
        let rgb = UNLIT_RGB.lerp(g.warm, lk).lerp(Vec3::new(1.0, 0.92, 0.65), flare * 0.6);
        let a = (g.base_alpha * flicker * boost * (0.4 + 0.6 * lk) * (1.0 + 0.9 * flare)).clamp(0.0, 0.9);
        s.color = Color::srgba(rgb.x, rgb.y, rgb.z, a);
        s.custom_size = Some(g.base_size * (0.97 + 0.03 * flicker) * (0.82 + 0.18 * lk + 0.25 * flare));
    }
    let swing_energy = fx
        .bell_swing
        .max(if beat == "dusk_curfew" { 0.25 } else { 0.06 });
    for mut tf in &mut bells {
        tf.rotation = Quat::from_rotation_z((t * 5.2).sin() * 0.55 * swing_energy);
    }
    for (b, mut tf) in &mut boats {
        tf.translation = b.base + Vec3::new(0.0, (t * 1.3 + b.phase).sin() * 2.5, 0.0);
        tf.rotation = Quat::from_rotation_z((t * 0.9 + b.phase).sin() * 0.03);
    }
    for (w, mut tf) in &mut water {
        let off = (t * w.speed).rem_euclid(128.0);
        tf.translation = w.base + Vec3::new(off, (t * 0.7 + w.speed).sin() * 2.0, 0.0);
    }
}

#[allow(clippy::type_complexity)]
fn camera_follow(
    time: Res<Time>,
    predictor: Res<PlayerPredictor>,
    fx: Res<Fx>,
    window: Query<&Window, With<PrimaryWindow>>,
    mut cam: Query<&mut Transform, (With<MainCamera>, Without<TintOverlay>)>,
    mut tint: Query<&mut Transform, (With<TintOverlay>, Without<MainCamera>)>,
) {
    let Ok(mut tf) = cam.single_mut() else { return };
    let dt = time.delta_secs().min(0.1);
    let now = time.elapsed_secs_f64();
    let (vw, vh) = window
        .single()
        .map(|w| (w.width(), w.height()))
        .unwrap_or((1280.0, 800.0));
    let half = Vec2::new(vw, vh) * CAMERA_SCALE * 0.5;
    // Nudge the target up so Kael sits above the dialogue bar.
    let mut target = m2px(predictor.pos) + Vec2::new(0.0, -70.0 * CAMERA_SCALE);
    let world = Vec2::new(GROUND_W as f32, GROUND_H as f32);
    let margin = Vec2::new(40.0, 200.0);
    for i in 0..2 {
        let lo = half[i] - margin[i];
        let hi = world[i] - half[i] + if i == 1 { 60.0 } else { margin[i] };
        target[i] = if lo < hi {
            target[i].clamp(lo, hi)
        } else {
            world[i] * 0.5
        };
    }
    let k = 1.0 - (-10.0 * dt).exp();
    let cur = tf.translation.truncate();
    let snap = cur.distance(target) > 600.0;
    let mut next = if snap { target } else { cur.lerp(target, k) };
    let amp = fx.shake_amp(now);
    if amp > 0.01 {
        let tt = now as f32;
        next += Vec2::new(
            (tt * 91.0).sin() + (tt * 57.0).cos() * 0.5,
            (tt * 77.0).cos() + (tt * 43.0).sin() * 0.5,
        ) * amp
            * 0.6;
    }
    tf.translation.x = next.x;
    tf.translation.y = next.y;
    if let Ok(mut t) = tint.single_mut() {
        t.translation.x = next.x;
        t.translation.y = next.y;
    }
}

#[allow(clippy::type_complexity)]
fn update_weather(
    time: Res<Time>,
    session: Res<Session>,
    mut weather: ResMut<Weather>,
    cam: Query<&Transform, With<MainCamera>>,
    mut tint: Query<&mut Sprite, (With<TintOverlay>, Without<RainDrop>, Without<Ember>)>,
    mut rain: Query<
        (&mut RainDrop, &mut Transform, &mut Sprite),
        (Without<MainCamera>, Without<Ember>, Without<TintOverlay>),
    >,
    mut embers: Query<
        (&mut Ember, &mut Transform, &mut Sprite),
        (Without<MainCamera>, Without<RainDrop>, Without<TintOverlay>),
    >,
) {
    let dt = time.delta_secs().min(0.1);
    let t = time.elapsed_secs();
    let beat = session.beat();
    let k = 1.0 - (-1.6 * dt).exp();
    let target_rain = if beat == "rain" { 1.0 } else { 0.0 };
    let target_embers = if beat == "strike_march" { 1.0 } else { 0.0 };
    weather.rain += (target_rain - weather.rain) * k;
    weather.embers += (target_embers - weather.embers) * k;
    let target_tint = match beat {
        "rain" => Vec4::new(0.09, 0.14, 0.26, 0.34),
        "dusk_curfew" => Vec4::new(0.14, 0.07, 0.24, 0.4),
        "strike_march" => Vec4::new(0.3, 0.09, 0.05, 0.27),
        _ => Vec4::new(0.08, 0.11, 0.24, 0.2),
    };
    if weather.tint == Vec4::ZERO {
        weather.tint = target_tint;
    }
    let tint_now = weather.tint + (target_tint - weather.tint) * k;
    weather.tint = tint_now;
    if let Ok(mut s) = tint.single_mut() {
        s.color = Color::srgba(tint_now.x, tint_now.y, tint_now.z, tint_now.w);
    }
    let cam_xy = cam
        .single()
        .map(|c| c.translation.truncate())
        .unwrap_or_default();
    let (hw, hh) = (900.0, 600.0);
    let rain_a = weather.rain * 0.42;
    for (mut d, mut tf, mut s) in &mut rain {
        if rain_a < 0.01 {
            if s.color.alpha() != 0.0 {
                s.color.set_alpha(0.0);
            }
            continue;
        }
        let sp = d.speed;
        d.offset += Vec2::new(0.33, -1.0) * sp * dt;
        if d.offset.y < -hh {
            d.offset.y += 2.0 * hh;
        }
        if d.offset.x > hw {
            d.offset.x -= 2.0 * hw;
        }
        tf.translation.x = cam_xy.x + d.offset.x;
        tf.translation.y = cam_xy.y + d.offset.y;
        s.color.set_alpha(rain_a);
    }
    let ember_a = weather.embers * 0.85;
    for (mut e, mut tf, mut s) in &mut embers {
        if ember_a < 0.01 {
            if s.color.alpha() != 0.0 {
                s.color.set_alpha(0.0);
            }
            continue;
        }
        e.offset.y += e.speed * dt;
        e.offset.x += (t * 1.3 + e.phase).sin() * 22.0 * dt;
        if e.offset.y > hh {
            e.offset.y -= 2.0 * hh;
        }
        tf.translation.x = cam_xy.x + e.offset.x;
        tf.translation.y = cam_xy.y + e.offset.y;
        let flick = 0.6 + 0.4 * (t * 9.0 + e.phase * 3.0).sin().abs();
        s.color.set_alpha(ember_a * flick);
    }
}

fn update_puffs(
    time: Res<Time>,
    mut pool: ResMut<PuffPool>,
    mut q: Query<(&mut Puff, &mut Transform, &mut Sprite, &mut Visibility)>,
) {
    let now = time.elapsed_secs_f64();
    let reqs: Vec<Vec2> = std::mem::take(&mut pool.requests);
    for p in reqs {
        if pool.entities.is_empty() {
            break;
        }
        let e = pool.entities[pool.next % pool.entities.len()];
        pool.next = pool.next.wrapping_add(1);
        if let Ok((mut puff, mut tf, _, mut vis)) = q.get_mut(e) {
            puff.born_s = now;
            puff.active = true;
            let px = m2px(p);
            tf.translation = Vec3::new(px.x, px.y + 2.0, ysort_z(p.y) + 0.004);
            *vis = Visibility::Inherited;
        }
    }
    for (mut puff, mut tf, mut s, mut vis) in &mut q {
        if !puff.active {
            continue;
        }
        let age = (now - puff.born_s) as f32;
        if age > 0.45 {
            puff.active = false;
            *vis = Visibility::Hidden;
            continue;
        }
        let k = age / 0.45;
        tf.scale = Vec3::splat(0.7 + k * 1.1);
        tf.translation.y += 6.0 * time.delta_secs();
        s.color.set_alpha(0.45 * (1.0 - k));
    }
}

// ---------------------------------------------------------------------------------------------
// World-anchored overlays (speech bubbles, thinking, interrupt banners, name tags)
// ---------------------------------------------------------------------------------------------

/// Speech-bubble palette: `(background, border, text)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleStyle {
    pub bg: Color,
    pub border: Color,
    pub text: Color,
}

/// Direct speech to Kael is crisp parchment; ambient chatter is translucent warm slate; whispers
/// are cool indigo; heated / shouted lines get an amber-crimson edge.
pub fn bubble_style(ambient: bool, tone: &str) -> BubbleStyle {
    let heated = matches!(tone, "heated" | "shout");
    match (ambient, tone) {
        (_, "whisper") => BubbleStyle {
            bg: Color::srgba(0.15, 0.14, 0.3, 0.8),
            border: Color::srgba(0.55, 0.5, 0.9, 0.85),
            text: Color::srgb(0.85, 0.84, 0.98),
        },
        (true, _) if heated => BubbleStyle {
            bg: Color::srgba(0.3, 0.11, 0.09, 0.84),
            border: Color::srgb(0.96, 0.38, 0.18),
            text: Color::srgb(1.0, 0.9, 0.82),
        },
        (true, _) => BubbleStyle {
            bg: Color::srgba(0.26, 0.23, 0.2, 0.72),
            border: Color::srgba(0.66, 0.58, 0.46, 0.7),
            text: Color::srgba(0.95, 0.91, 0.83, 0.95),
        },
        (false, _) if heated => BubbleStyle {
            bg: Color::srgba(0.95, 0.88, 0.78, 0.96),
            border: Color::srgb(0.85, 0.28, 0.14),
            text: Color::srgb(0.22, 0.06, 0.04),
        },
        _ => BubbleStyle {
            bg: Color::srgba(0.93, 0.89, 0.8, 0.95),
            border: Color::srgb(0.08, 0.1, 0.15),
            text: Color::srgb(0.1, 0.1, 0.14),
        },
    }
}

/// Overhead awareness mark: crimson `!` (alarmed) or amber `?` (suspicious / searching).
pub fn alert_mark(n: &NpcState) -> Option<(&'static str, Color)> {
    if n.alarmed() {
        Some(("!", Color::srgb(1.0, 0.28, 0.2)))
    } else if n.suspicious() {
        Some(("?", Color::srgb(1.0, 0.72, 0.25)))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn update_overlays(
    time: Res<Time>,
    session: Res<Session>,
    fx: Res<Fx>,
    harbor: Res<HarborFx>,
    ui: Res<UiState>,
    predictor: Res<PlayerPredictor>,
    index: Res<CharIndex>,
    cam: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    chars: Query<&CharSprite>,
    mut silenced_since: Local<HashMap<String, f64>>,
    mut roots: Query<(
        &NpcOverlay,
        &mut Node,
        &mut Visibility,
        &ComputedNode,
        &Children,
    )>,
    mut parts: Query<
        (
            &mut Node,
            (Option<&OverlayBanner>, Option<&OverlayBubble>, Option<&OverlayThink>, Option<&OverlayName>),
            Option<&Children>,
            (Option<&OverlayAlert>, Option<&OverlayTag>, Option<&OverlayHp>, Option<&OverlayTask>, Option<&OverlayWitness>),
            (Option<&mut BackgroundColor>, Option<&mut BorderColor>),
        ),
        (Without<NpcOverlay>, Without<OverlayHpFill>),
    >,
    mut texts: Query<
        (
            &mut Text,
            &mut TextColor,
            Option<&OverlayBubbleText>,
            Option<&OverlayThinkText>,
        ),
        (Without<OverlayName>, Without<OverlayTask>, Without<OverlayWitness>, Without<OverlayAlert>),
    >,
    mut heads: Query<(&mut Text, &mut TextColor), Or<(With<OverlayName>, With<OverlayTask>, With<OverlayWitness>, With<OverlayAlert>)>>,
) {
    let Ok((camera, cam_gt)) = cam.single() else {
        return;
    };
    let t = time.elapsed_secs();
    let now = time.elapsed_secs_f64();
    let focus = session.target_npc();
    // NPCs taking part in a live encounter keep their task line up so scenes read at a glance.
    let in_event: HashSet<&str> = session
        .latest
        .as_ref()
        .map(|f| f.live_events().flat_map(|e| e.participants.iter().map(String::as_str)).collect())
        .unwrap_or_default();
    // `[SILENCED]` shows briefly after a witness is intimidated.
    if let Some(f) = session.latest.as_ref() {
        for n in &f.npcs {
            if n.witness_state == "intimidated" {
                silenced_since.entry(n.id.clone()).or_insert(now);
            } else {
                silenced_since.remove(&n.id);
            }
        }
    }
    for (ov, mut node, mut vis, computed, children) in &mut roots {
        let Some(n) = session.npc(&ov.id) else {
            *vis = Visibility::Hidden;
            continue;
        };
        let Some(&ce) = index.by_id.get(&ov.id) else {
            continue;
        };
        let Ok(cs) = chars.get(ce) else { continue };
        let head = m2px(cs.render_pos) + Vec2::new(0.0, HEAD_HEIGHT_PX + 4.0);
        let Ok(screen) = camera.world_to_viewport(cam_gt, head.extend(0.0)) else {
            *vis = Visibility::Hidden;
            continue;
        };
        if !ui.started {
            *vis = Visibility::Hidden;
            continue;
        }
        let dist = cs.render_pos.distance(predictor.pos);
        let focused = focus.as_deref() == Some(ov.id.as_str());
        let banner_on = n.interrupted || fx.interrupt_banners.contains_key(&ov.id);
        let bubble_on = n.speaking && !n.speech_text.trim().is_empty();
        let think_on = n.thinking && !bubble_on;
        let near = dist < 3.2;
        let task_on = !n.task_label.trim().is_empty()
            && !n.downed
            && (focused || dist < 4.2 || (in_event.contains(n.id.as_str()) && dist < 14.0));
        let name_on = focused || near || task_on;
        let mark = alert_mark(n);
        // A wind-up blinks; a steady alert / suspicion mark holds.
        let alert_on = mark.is_some() && (n.attack_telegraph <= 0.0 || (t * 12.0).sin() > -0.4);
        let silenced = silenced_since.get(&n.id).is_some_and(|s0| now - s0 < 4.0);
        let witness_on = !n.downed && (n.is_witness_reporting() || silenced);
        let tag_on = n.surrendered;
        let hp_on = n.max_hp > 0.0 && !n.downed && (n.hp < n.max_hp || n.hostile);
        let any = banner_on || bubble_on || think_on || name_on || alert_on || tag_on || hp_on || witness_on;
        *vis = if any {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if !any {
            continue;
        }
        let size = computed.size() * computed.inverse_scale_factor();
        node.left = Val::Px((screen.x - size.x * 0.5).round());
        node.top = Val::Px((screen.y - size.y).round());
        let (ambient, tone) = harbor.tone_of(&n.id);
        let style = bubble_style(ambient, tone);

        for child in children.iter() {
            let Ok((mut cnode, (banner, bubble, think, name), sub, (alert, tag, hp, task, witness), (bg, border))) =
                parts.get_mut(child)
            else {
                continue;
            };
            let on = if alert.is_some() {
                alert_on
            } else if witness.is_some() {
                witness_on
            } else if task.is_some() {
                task_on
            } else if tag.is_some() {
                tag_on
            } else if hp.is_some() {
                hp_on
            } else if banner.is_some() {
                banner_on
            } else if bubble.is_some() {
                bubble_on
            } else if think.is_some() {
                think_on
            } else if name.is_some() {
                name_on
            } else {
                false
            };
            let want = if on { Display::Flex } else { Display::None };
            if cnode.display != want {
                cnode.display = want;
            }
            if !on {
                continue;
            }
            if bubble.is_some() {
                if let Some(mut bg) = bg
                    && bg.0 != style.bg
                {
                    bg.0 = style.bg;
                }
                if let Some(mut border) = border {
                    border.set_all(style.border);
                }
            }
            if let Ok((mut tx, mut tc)) = heads.get_mut(child) {
                let (s, c): (String, Option<Color>) = if name.is_some() {
                    (crate::ui::ascii_safe(&n.name), None)
                } else if task.is_some() {
                    (crate::ui::ascii_safe(&clip_tail(&n.task_label, 34)), None)
                } else if witness.is_some() {
                    if n.is_witness_reporting() {
                        let pulse = 0.5 + 0.5 * (t * 7.0).sin();
                        ("[WITNESS]".to_string(), Some(Color::srgb(1.0, 0.22 + 0.4 * pulse, 0.18 + 0.2 * pulse)))
                    } else {
                        ("[SILENCED]".to_string(), Some(Color::srgb(0.6, 0.68, 0.82)))
                    }
                } else if let Some((m, col)) = mark {
                    (m.to_string(), Some(col))
                } else {
                    (tx.0.clone(), None)
                };
                if tx.0 != s {
                    tx.0 = s;
                }
                if let Some(c) = c
                    && tc.0 != c
                {
                    tc.0 = c;
                }
            }
            if let Some(sub) = sub {
                for gc in sub.iter() {
                    if let Ok((mut tx, mut tc, is_bubble, is_think)) = texts.get_mut(gc) {
                        if is_bubble.is_some() && bubble_on {
                            let body = clip_tail(&n.speech_text, if ambient { 110 } else { 150 });
                            let body = if tone == "whisper" && !body.starts_with('*') { format!("... {body}") } else { body };
                            let s = crate::ui::ascii_safe(&body);
                            if tx.0 != s {
                                tx.0 = s;
                            }
                            if tc.0 != style.text {
                                tc.0 = style.text;
                            }
                        } else if is_think.is_some() && think_on {
                            let dots = 1 + ((t * 3.0) as usize % 3);
                            let s = ".".repeat(dots);
                            if tx.0 != s {
                                tx.0 = s;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn clip_tail(s: &str, max: usize) -> String {
    let s = s.trim();
    let n = s.chars().count();
    if n <= max {
        s.to_string()
    } else {
        let tail: String = s.chars().skip(n - max).collect();
        format!("...{tail}")
    }
}

// ---------------------------------------------------------------------------------------------
// Click to focus & gizmos
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn click_to_focus(
    mouse: Res<ButtonInput<MouseButton>>,
    ui: Res<UiState>,
    window: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    blockers: Query<
        (
            &ComputedNode,
            &bevy::ui::UiGlobalTransform,
            &InheritedVisibility,
        ),
        With<BlocksWorld>,
    >,
    chars: Query<&CharSprite>,
    mut session: ResMut<Session>,
    keys: Res<ButtonInput<KeyCode>>,
    story_ui: Res<StoryUi>,
    mut actions: MessageWriter<UiActionMsg>,
) {
    if !mouse.just_pressed(MouseButton::Left) || !ui.started {
        return;
    }
    if session.player_downed() || story_ui.ending_open(&session).is_some() {
        return;
    }
    let Ok(win) = window.single() else { return };
    let (Some(cursor), Some(phys)) = (win.cursor_position(), win.physical_cursor_position()) else {
        return;
    };
    for (node, tf, vis) in &blockers {
        if vis.get() && node.size().x > 0.0 && node.contains_point(*tf, phys) {
            return;
        }
    }
    let Ok((camera, cam_gt)) = cam.single() else {
        return;
    };
    let Ok(world) = camera.viewport_to_world_2d(cam_gt, cursor) else {
        return;
    };
    let mut best: Option<(f32, String)> = None;
    for c in &chars {
        if c.is_player {
            continue;
        }
        let feet = m2px(c.render_pos);
        let body = feet + Vec2::new(0.0, HEAD_HEIGHT_PX * 0.45);
        let d = (world - body).length().min((world - feet).length());
        if d < 44.0 && best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, c.id.clone()));
        }
    }
    // Clicking focuses. It only strikes when deliberate: Shift+Click, or clicking an NPC that is
    // already hostile while Kael's blade is drawn - so chatting never stabs a friendly.
    if let Some((_, id)) = &best {
        let shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
        let armed = session.player().is_some_and(|p| p.armed);
        let hostile = session.npc(id).is_some_and(|n| n.hostile && !n.downed && !n.surrendered);
        if shift || (armed && hostile) {
            actions.write(UiActionMsg(UiAction::Attack));
        }
    }
    session.client_focus = best.map(|b| b.1);
}

fn ring_color(kind: &str) -> Color {
    match kind {
        "shout" => Color::srgb(0.96, 0.64, 0.21),
        "alarm" => Color::srgb(0.86, 0.16, 0.2),
        "rumor" => Color::srgb(0.66, 0.5, 0.9),
        "bell" => Color::srgb(1.0, 0.85, 0.49),
        _ => Color::srgb(0.93, 0.89, 0.8),
    }
}

fn ellipse_m(gizmos: &mut Gizmos, center_m: Vec2, r_m: f32, color: Color) {
    gizmos.ellipse_2d(
        Isometry2d::from_translation(m2px(center_m)),
        Vec2::new(r_m * PX_PER_M_X, r_m * PX_PER_M_Y),
        color,
    );
}

/// Arc of `radius` m centred on `yaw` (±`half` rad) around `center`, in world metres.
fn arc_m(gizmos: &mut Gizmos, center: Vec2, yaw: f32, half: f32, radius: f32, color: Color) {
    const SEG: usize = 16;
    let pts: Vec<Vec2> = (0..=SEG)
        .map(|i| {
            let a = yaw - half + 2.0 * half * (i as f32 / SEG as f32);
            m2px(center + Vec2::new(a.cos(), a.sin()) * radius)
        })
        .collect();
    gizmos.linestrip_2d(pts, color);
}

/// Watch guards (by id convention, sprite or archetype).
pub fn is_guard(n: &NpcState) -> bool {
    n.id.starts_with("sw_g_") || n.sprite_key == "guard" || n.archetype.contains("guard")
}

/// A guard's diegetic lantern search cone: `Some(hot)` when it should be drawn, `hot` = pulsing
/// crimson-amber (actively searching / Kael wanted) vs warm amber (patrolling / investigating).
pub fn guard_cone(n: &NpcState, heat: &HeatState, beat: &str) -> Option<bool> {
    if !is_guard(n) || n.downed || n.surrendered {
        return None;
    }
    let hunting = heat.wanted() || heat.state == "searching";
    let hot = (matches!(n.activity_state.as_str(), "searching" | "confronting") && (hunting || n.alert_level >= 0.5))
        || (hunting && n.alert_level >= 0.5);
    let show = n.alert_level > 0.25
        || matches!(n.activity_state.as_str(), "searching" | "confronting")
        || (n.activity_state == "patrolling" && (hunting || beat == "dusk_curfew"));
    show.then_some(hot)
}

/// Conversation kind for a mutual NPC pair (`arguing` > `whispering` > `chatting`).
pub fn pair_kind(a: &NpcState, b: &NpcState) -> Option<&'static str> {
    let mutual = a.partner_id.as_deref() == Some(b.id.as_str()) && b.partner_id.as_deref() == Some(a.id.as_str());
    if !mutual || !(a.is_conversing() || b.is_conversing()) || a.downed || b.downed {
        return None;
    }
    let st = [a.activity_state.as_str(), b.activity_state.as_str()];
    Some(if st.contains(&"arguing") {
        "arguing"
    } else if st.contains(&"whispering") {
        "whispering"
    } else {
        "chatting"
    })
}

fn pair_color(kind: &str) -> Color {
    match kind {
        "whispering" => Color::srgb(0.52, 0.48, 0.95),
        "arguing" => Color::srgb(1.0, 0.42, 0.2),
        _ => Color::srgb(1.0, 0.8, 0.4),
    }
}

/// Dotted arched line between two points (metres), bulging up-screen.
fn dotted_arc_m(gizmos: &mut Gizmos, a: Vec2, b: Vec2, lift_px: f32, phase: f32, color: Color) {
    let (pa, pb) = (m2px(a), m2px(b));
    let ctrl = (pa + pb) * 0.5 + Vec2::new(0.0, lift_px);
    const N: usize = 14;
    let at = |u: f32| pa * (1.0 - u) * (1.0 - u) + ctrl * 2.0 * u * (1.0 - u) + pb * u * u;
    for i in 0..N {
        // Marching dashes: every other segment, offset by `phase`.
        if (i + (phase as usize)) % 2 == 1 {
            continue;
        }
        let (u0, u1) = (i as f32 / N as f32, (i as f32 + 0.6) / N as f32);
        gizmos.line_2d(at(u0), at(u1), color);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_gizmos(
    mut gizmos: Gizmos,
    time: Res<Time>,
    session: Res<Session>,
    fx: Res<Fx>,
    ui: Res<UiState>,
    index: Res<CharIndex>,
    chars: Query<&CharSprite>,
    predictor: Res<PlayerPredictor>,
    harbor: Res<HarborFx>,
) {
    let now = time.elapsed_secs_f64();
    let tt = now as f32;
    // A nearby encounter just started / ended: one soft expanding golden ripple at its spot.
    if let Some(b) = harbor.event_banner_live(now) {
        let age = (now - b.born_s) as f32;
        if age < 1.6 {
            let p = age / 1.6;
            ellipse_m(&mut gizmos, b.pos, 0.4 + 2.2 * (1.0 - (1.0 - p).powi(3)), Color::srgba(1.0, 0.82, 0.42, 0.7 * (1.0 - p)));
        }
    }
    // Expanding acoustic rings.
    for r in &fx.rings {
        let dur = if r.kind == "bell" { 1.5 } else { 1.1 };
        let age = (now - r.born_s) as f32;
        let waves = if r.kind == "bell" || r.kind == "alarm" {
            3
        } else {
            1
        };
        for w in 0..waves {
            let a = age - w as f32 * 0.22;
            if a < 0.0 || a > dur {
                continue;
            }
            let p = a / dur;
            let ease = 1.0 - (1.0 - p).powi(3);
            let col = ring_color(&r.kind).with_alpha((1.0 - p) * 0.85);
            ellipse_m(&mut gizmos, r.pos, (r.radius * ease).max(0.05), col);
        }
    }
    let render_pos = |id: &str| -> Option<Vec2> {
        index
            .by_id
            .get(id)
            .and_then(|e| chars.get(*e).ok())
            .map(|c| c.render_pos)
    };

    // Focus marker under the targeted NPC.
    if let Some(id) = session.target_npc()
        && let Some(p) = render_pos(&id)
    {
        let pulse = 0.42 + 0.04 * (now as f32 * 5.0).sin();
        ellipse_m(&mut gizmos, p, pulse, Color::srgba(1.0, 0.76, 0.3, 0.9));
    }

    if let Some(frame) = session.latest.as_ref() {
        // Enemy attack telegraphs: an expanding crimson-amber warning arc in front of the NPC.
        for n in &frame.npcs {
            if n.attack_telegraph <= 0.0 || n.downed {
                continue;
            }
            let Some(p) = render_pos(&n.id) else { continue };
            let k = n.attack_telegraph.clamp(0.0, 1.0);
            let col = Color::srgb(0.96, 0.64 - 0.5 * k, 0.21 - 0.05 * k);
            for w in 0..3 {
                let r = 0.45 + 0.75 * k + w as f32 * 0.07;
                arc_m(&mut gizmos, p, n.body_yaw, 0.95, r, col.with_alpha((0.95 - w as f32 * 0.25) * (0.55 + 0.45 * k)));
            }
            let flash = 0.5 + 0.5 * (tt * 14.0).sin();
            let edge = col.with_alpha(0.4 + 0.5 * flash * k);
            for a in [-0.95f32, 0.95] {
                let d = Vec2::new((n.body_yaw + a).cos(), (n.body_yaw + a).sin());
                gizmos.line_2d(m2px(p), m2px(p + d * (0.45 + 0.75 * k)), edge);
            }
        }
        let pl = &frame.player;
        if predictor.initialized && !pl.downed {
            let me = predictor.pos;
            // Guard: crisp teal-gold shield arc in front of Kael.
            if pl.blocking || ui.blocking_sent {
                let yaw = predictor.yaw;
                arc_m(&mut gizmos, me, yaw, 1.05, 0.62, Color::srgba(0.45, 0.9, 0.9, 0.95));
                arc_m(&mut gizmos, me, yaw, 0.9, 0.7, Color::srgba(1.0, 0.85, 0.45, 0.85));
                arc_m(&mut gizmos, me, yaw, 0.75, 0.77, Color::srgba(0.45, 0.9, 0.9, 0.45));
            }
            // Dodge i-frames: translucent cyan-white pulse.
            if pl.invulnerable || predictor.is_dodging() {
                let pulse = 0.5 + 0.5 * (tt * 26.0).sin();
                ellipse_m(&mut gizmos, me, 0.42 + 0.06 * pulse, Color::srgba(0.75, 0.95, 1.0, 0.35 + 0.4 * pulse));
            }
        }
        let beat = frame.beat.as_str();
        // Live harbor encounters: a slow golden beacon on the cobbles.
        for ev in frame.live_events() {
            let p = Vec2::new(ev.pos[0], ev.pos[1]);
            if p == Vec2::ZERO {
                continue;
            }
            let pulse = 0.5 + 0.5 * (tt * 2.2 + p.x).sin();
            ellipse_m(&mut gizmos, p, 0.9 + 0.12 * pulse, Color::srgba(1.0, 0.8, 0.38, 0.22 + 0.3 * pulse));
            ellipse_m(&mut gizmos, p, 1.25 + 0.2 * pulse, Color::srgba(1.0, 0.7, 0.3, 0.12 + 0.18 * (1.0 - pulse)));
        }
        // NPC-to-NPC conversation cues: soft ring pair + marching dotted arc.
        for (i, a) in frame.npcs.iter().enumerate() {
            let Some(pid) = a.partner_id.as_deref() else { continue };
            let Some(b) = session.npc(pid) else { continue };
            if a.id.as_str() >= b.id.as_str() && b.partner_id.as_deref() == Some(a.id.as_str()) {
                continue; // draw each mutual pair once
            }
            let Some(kind) = pair_kind(a, b) else { continue };
            let (Some(pa), Some(pb)) = (render_pos(&a.id), render_pos(&b.id)) else { continue };
            if pa.distance(pb) > 6.0 {
                continue;
            }
            let pulse = 0.5 + 0.5 * (tt * if kind == "arguing" { 6.0 } else { 2.5 } + i as f32).sin();
            let col = pair_color(kind);
            let alpha = if kind == "whispering" { 0.35 } else { 0.45 };
            for p in [pa, pb] {
                ellipse_m(&mut gizmos, p, 0.34 + 0.03 * pulse, col.with_alpha(alpha * (0.6 + 0.4 * pulse)));
            }
            dotted_arc_m(&mut gizmos, pa, pb, 22.0, tt * 4.0, col.with_alpha(alpha + 0.25 * pulse));
        }
        // Diegetic guard lantern search cones (always on - stealth reads like a game).
        for n in &frame.npcs {
            let Some(hot) = guard_cone(n, &frame.heat, beat) else { continue };
            let Some(p) = render_pos(&n.id) else { continue };
            let len = if n.view_dist > 0.5 { n.view_dist.min(5.5) } else { 4.5 };
            let half = if n.fov_deg > 1.0 { (n.fov_deg.to_radians() * 0.5).min(0.55) } else { 0.45 };
            let yaw = n.head_yaw;
            let pulse = 0.5 + 0.5 * (tt * if hot { 7.0 } else { 2.0 } + p.x).sin();
            let col = if hot {
                Color::srgb(1.0, 0.36 + 0.3 * pulse, 0.16)
            } else {
                Color::srgb(1.0, 0.76, 0.34)
            };
            let base_a = if hot { 0.3 + 0.25 * pulse } else { 0.16 + 0.08 * pulse };
            const RAYS: usize = 9;
            for r in 0..=RAYS {
                let a = yaw - half + 2.0 * half * (r as f32 / RAYS as f32);
                let edge = r == 0 || r == RAYS;
                let d = Vec2::new(a.cos(), a.sin());
                gizmos.line_2d(m2px(p + d * 0.3), m2px(p + d * len), col.with_alpha(if edge { base_a * 1.8 } else { base_a * 0.55 }));
            }
            for (k, frac) in [0.45f32, 0.75, 1.0].into_iter().enumerate() {
                arc_m(&mut gizmos, p, yaw, half, len * frac, col.with_alpha(base_a * (0.8 + 0.4 * k as f32)));
            }
        }
        // Watch's last-known position of Kael while they search.
        if frame.heat.state == "searching"
            && let Some(l) = frame.heat.lkp
        {
            let lp = m2px(Vec2::new(l[0], l[1]));
            let pulse = 0.5 + 0.5 * (tt * 5.0).sin();
            let c = Color::srgba(1.0, 0.7, 0.22, 0.55 + 0.4 * pulse);
            let r = 8.0 + 2.0 * pulse;
            gizmos.line_2d(lp + Vec2::new(-r, -r), lp + Vec2::new(r, r), c);
            gizmos.line_2d(lp + Vec2::new(-r, r), lp + Vec2::new(r, -r), c);
            ellipse_m(&mut gizmos, Vec2::new(l[0], l[1]), 0.45 + 0.1 * pulse, c.with_alpha(0.35 + 0.3 * pulse));
        }
        // Soft golden rings under ground pickups.
        for pk in &frame.pickups {
            let pulse = 0.5 + 0.5 * (tt * 3.2 + pk.x).sin();
            ellipse_m(&mut gizmos, Vec2::new(pk.x, pk.y), 0.28 + 0.05 * pulse, Color::srgba(1.0, 0.82, 0.4, 0.35 + 0.35 * pulse));
        }
    }
    // Subtle golden shimmer around unused story interactables.
    for (it, _) in session.interactables() {
        if it.used || !it.available {
            continue;
        }
        let pulse = 0.5 + 0.5 * (tt * 2.4 + it.y).sin();
        ellipse_m(&mut gizmos, Vec2::new(it.x, it.y), 0.5 + 0.06 * pulse, Color::srgba(1.0, 0.85, 0.49, 0.18 + 0.3 * pulse));
    }

    if !ui.inspector_open {
        return;
    }
    let Some(frame) = session.latest.as_ref() else {
        return;
    };
    let focus = session.target_npc();
    for n in &frame.npcs {
        let Some(c) = index.by_id.get(&n.id).and_then(|e| chars.get(*e).ok()) else {
            continue;
        };
        let pos = c.render_pos;
        let focused = focus.as_deref() == Some(n.id.as_str());
        // FOV cone.
        let len = if focused {
            n.view_dist.min(7.0)
        } else {
            n.view_dist.min(2.6)
        };
        let half = n.fov_deg.to_radians() * 0.5;
        let yaw = n.head_yaw;
        let tier_col = match n.lod_tier {
            0 => Color::srgba(1.0, 0.72, 0.25, 0.55),
            1 => Color::srgba(0.4, 0.85, 0.8, 0.4),
            _ => Color::srgba(0.6, 0.65, 0.75, 0.25),
        };
        let mut pts = Vec::with_capacity(20);
        pts.push(m2px(pos));
        for i in 0..=14 {
            let a = yaw - half + (2.0 * half) * (i as f32 / 14.0);
            pts.push(m2px(pos + Vec2::new(a.cos(), a.sin()) * len));
        }
        pts.push(m2px(pos));
        gizmos.linestrip_2d(pts, tier_col);
        // Personal-space ring widening red with grudge.
        let g = n.rel.grudge.clamp(0.0, 1.0);
        let ps_col = Color::srgba(
            0.93 + 0.07 * g,
            0.89 - 0.7 * g,
            0.8 - 0.65 * g,
            0.55 + 0.4 * g,
        );
        let rings = 1 + (g * 3.0).round() as i32;
        for k in 0..rings {
            ellipse_m(
                &mut gizmos,
                pos,
                n.personal_space_r.max(0.3) + k as f32 * 0.035,
                ps_col,
            );
        }
        // Private last-known-position of Kael.
        if let Some(l) = n.lkp {
            let lp = m2px(Vec2::new(l[0], l[1]));
            let mc = Color::srgba(0.95, 0.35, 0.85, if focused { 0.95 } else { 0.5 });
            gizmos.line_2d(lp + Vec2::new(-6.0, -6.0), lp + Vec2::new(6.0, 6.0), mc);
            gizmos.line_2d(lp + Vec2::new(-6.0, 6.0), lp + Vec2::new(6.0, -6.0), mc);
            if focused {
                gizmos.line_2d(m2px(pos), lp, mc.with_alpha(0.3));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Combat VFX, dodge afterimages, floating callouts
// ---------------------------------------------------------------------------------------------

/// `(image key, lifetime s, base size px, start scale, end scale, start alpha, spin rad/s)`.
fn vfx_params(kind: VfxKind) -> (&'static str, f32, f32, f32, f32, f32, f32) {
    match kind {
        VfxKind::Slash1 => ("slash_arc_1", 0.18, 80.0, 0.8, 1.25, 1.0, 0.0),
        VfxKind::Slash2 => ("slash_arc_2", 0.18, 80.0, 0.8, 1.25, 1.0, 0.0),
        VfxKind::Heavy => ("heavy_cleave", 0.26, 112.0, 0.85, 1.4, 1.0, 0.0),
        VfxKind::Parry => ("parry_spark", 0.32, 76.0, 0.6, 1.6, 1.0, 11.0),
        VfxKind::Hit => ("hit_spark", 0.22, 62.0, 0.7, 1.35, 1.0, 0.0),
        VfxKind::Dodge => ("dodge_dust", 0.42, 64.0, 0.75, 1.7, 0.85, 0.0),
    }
}

#[allow(clippy::type_complexity)]
fn update_combat_vfx(
    time: Res<Time>,
    art: Res<Art>,
    mut fx: ResMut<Fx>,
    mut pool: ResMut<VfxPool>,
    mut puffs: ResMut<PuffPool>,
    mut q: Query<(&mut VfxSprite, &mut Transform, &mut Sprite, &mut Visibility)>,
) {
    let now = time.elapsed_secs_f64();
    let reqs = std::mem::take(&mut fx.vfx);
    for (i, r) in reqs.into_iter().enumerate() {
        if pool.entities.is_empty() {
            break;
        }
        let e = pool.entities[pool.next % pool.entities.len()];
        pool.next = pool.next.wrapping_add(1);
        let Ok((mut v, mut tf, mut sprite, mut vis)) = q.get_mut(e) else {
            continue;
        };
        let (key, life, size, s0, _, a0, spin) = vfx_params(r.kind);
        // The arc art opens toward +x with its blade edge on the left: face it along `yaw`.
        let angle = match r.kind {
            VfxKind::Slash1 | VfxKind::Slash2 | VfxKind::Heavy => screen_angle(r.yaw) + PI,
            VfxKind::Hit => rnd(i as i32, (now * 1000.0) as i32, 17) * std::f32::consts::TAU,
            _ => 0.0,
        };
        *v = VfxSprite {
            kind: r.kind,
            born_s: now,
            life,
            active: true,
            base: size * r.scale,
            angle,
            spin,
        };
        sprite.image = art.vfx(key);
        sprite.custom_size = Some(Vec2::splat(v.base));
        sprite.flip_y = r.kind == VfxKind::Slash2;
        sprite.color = match r.kind {
            VfxKind::Heavy => Color::srgba(1.0, 0.88, 0.7, a0),
            VfxKind::Parry => Color::srgba(1.0, 0.95, 0.6, a0),
            _ => Color::srgba(1.0, 1.0, 1.0, a0),
        };
        let px = m2px(r.pos);
        let z = if r.kind == VfxKind::Dodge { ysort_z(r.pos.y) + 0.004 } else { 93.0 };
        let lift = if r.kind == VfxKind::Dodge { 6.0 } else { HEAD_HEIGHT_PX * 0.42 };
        tf.translation = Vec3::new(px.x, px.y + lift, z);
        tf.rotation = Quat::from_rotation_z(angle);
        tf.scale = Vec3::splat(s0);
        *vis = Visibility::Inherited;
        if r.kind == VfxKind::Dodge {
            let back = -Vec2::new(r.yaw.cos(), r.yaw.sin());
            for k in 0..3 {
                if puffs.requests.len() < 16 {
                    puffs.requests.push(r.pos + back * (0.12 * k as f32));
                }
            }
        }
    }
    for (mut v, mut tf, mut sprite, mut vis) in &mut q {
        if !v.active {
            continue;
        }
        let age = (now - v.born_s) as f32;
        if age >= v.life {
            v.active = false;
            *vis = Visibility::Hidden;
            continue;
        }
        let (_, _, _, s0, s1, a0, _) = vfx_params(v.kind);
        let k = age / v.life;
        let ease = 1.0 - (1.0 - k) * (1.0 - k);
        tf.scale = Vec3::splat(s0 + (s1 - s0) * ease);
        if v.spin != 0.0 {
            tf.rotation = Quat::from_rotation_z(v.angle + v.spin * age);
        }
        // Hold full brightness briefly, then fade out.
        let fade = if k < 0.35 { 1.0 } else { 1.0 - (k - 0.35) / 0.65 };
        sprite.color.set_alpha(a0 * fade.clamp(0.0, 1.0));
    }
}

#[allow(clippy::type_complexity)]
fn update_afterimages(
    time: Res<Time>,
    predictor: Res<PlayerPredictor>,
    index: Res<CharIndex>,
    mut pool: ResMut<AfterImagePool>,
    player: Query<(&Sprite, &Transform), (With<CharSprite>, Without<AfterImage>)>,
    mut q: Query<(&mut AfterImage, &mut Sprite, &mut Transform, &mut Visibility), Without<CharSprite>>,
) {
    let now = time.elapsed_secs_f64();
    if predictor.is_dodging()
        && now - pool.last_spawn_s > 0.045
        && !pool.entities.is_empty()
        && let Some(&pe) = index.by_id.get("player")
        && let Ok((ps, ptf)) = player.get(pe)
    {
        pool.last_spawn_s = now;
        let e = pool.entities[pool.next % pool.entities.len()];
        pool.next = pool.next.wrapping_add(1);
        if let Ok((mut a, mut s, mut tf, mut vis)) = q.get_mut(e) {
            a.born_s = now;
            a.active = true;
            if let (Some(dst), Some(src)) = (s.texture_atlas.as_mut(), ps.texture_atlas.as_ref()) {
                dst.index = src.index;
            }
            *tf = *ptf;
            tf.translation.z -= 0.003;
            *vis = Visibility::Inherited;
        }
    }
    for (mut a, mut s, _, mut vis) in &mut q {
        if !a.active {
            continue;
        }
        let k = ((now - a.born_s) / 0.22) as f32;
        if k >= 1.0 {
            a.active = false;
            *vis = Visibility::Hidden;
            continue;
        }
        s.color = Color::srgba(0.55, 0.88, 1.0, 0.42 * (1.0 - k));
    }
}

fn update_overlay_hp(session: Res<Session>, mut fills: Query<(&OverlayHpFill, &mut Node, &mut BackgroundColor)>) {
    for (f, mut node, mut bg) in &mut fills {
        let Some(n) = session.npc(&f.id) else { continue };
        let frac = n.hp_frac();
        let w = Val::Percent((frac * 100.0).round());
        if node.width != w {
            node.width = w;
        }
        let c = if n.hostile {
            Color::srgb(0.86, 0.16, 0.2)
        } else if frac < 0.5 {
            Color::srgb(0.96, 0.64, 0.21)
        } else {
            Color::srgb(0.4, 0.82, 0.42)
        };
        if bg.0 != c {
            bg.0 = c;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_floaters(
    time: Res<Time>,
    fx: Res<Fx>,
    ui: Res<UiState>,
    index: Res<CharIndex>,
    chars: Query<&CharSprite>,
    cam: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    mut q: Query<(&FloaterNode, &mut Node, &mut Text, &mut TextColor, &mut TextFont, &ComputedNode)>,
) {
    let Ok((camera, cam_gt)) = cam.single() else { return };
    let now = time.elapsed_secs_f64();
    for (slot, mut node, mut text, mut color, mut font, computed) in &mut q {
        let item = fx.floaters.get(slot.0).filter(|_| ui.started);
        let Some(f) = item else {
            if node.display != Display::None {
                node.display = Display::None;
            }
            continue;
        };
        let age = (now - f.born_s) as f32;
        let k = (age / FLOAT_LIFE_S as f32).clamp(0.0, 1.0);
        let anchor = f
            .anchor
            .as_ref()
            .and_then(|id| index.by_id.get(id))
            .and_then(|e| chars.get(*e).ok())
            .map(|c| c.render_pos)
            .unwrap_or(f.pos);
        let rise = 18.0 + 46.0 * (1.0 - (1.0 - k) * (1.0 - k));
        let world = m2px(anchor) + Vec2::new(f.dx, HEAD_HEIGHT_PX * 0.75 + rise);
        let Ok(screen) = camera.world_to_viewport(cam_gt, world.extend(0.0)) else {
            node.display = Display::None;
            continue;
        };
        if text.0 != f.text {
            text.0 = f.text.clone();
        }
        let base = if f.big { 22.0 } else { 16.0 };
        let pop = 1.0 + 0.45 * (1.0 - (age / 0.1).min(1.0));
        let size = FontSize::Px((base * pop).round());
        if font.font_size != size {
            font.font_size = size;
        }
        let alpha = (1.0 - k * k).clamp(0.0, 1.0);
        color.0 = f.color.with_alpha(alpha);
        let sz = computed.size() * computed.inverse_scale_factor();
        node.left = Val::Px((screen.x - sz.x * 0.5).round());
        node.top = Val::Px((screen.y - sz.y).round());
        if node.display != Display::Flex {
            node.display = Display::Flex;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Ground pickups & story interactables
// ---------------------------------------------------------------------------------------------

fn interactable_image(art: &Art, kind: &str) -> (Handle<Image>, Vec2) {
    if kind.contains("board") || kind.contains("notice") {
        (art.board.clone(), Vec2::new(32.0, 40.0) * 1.6)
    } else {
        (art.vfx("evidence_chest"), Vec2::splat(48.0 * 1.25))
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_pickups_and_interactables(
    mut commands: Commands,
    session: Res<Session>,
    art: Res<Art>,
    pickups: Query<(Entity, &PickupSprite)>,
    interactables: Query<(Entity, &InteractSprite)>,
) {
    let frame_pickups = session.latest.as_ref().map(|f| f.pickups.as_slice()).unwrap_or(&[]);
    for (e, p) in &pickups {
        if !frame_pickups.iter().any(|x| x.id == p.id) {
            commands.entity(e).despawn();
        }
    }
    for (i, pk) in frame_pickups.iter().enumerate() {
        if pickups.iter().any(|(_, p)| p.id == pk.id) {
            continue;
        }
        let pouch = pk.item_id.is_empty() && (pk.silver > 0 || pk.icon.is_empty());
        let image = if pouch {
            art.vfx("coin_pouch")
        } else if !pk.icon.is_empty() {
            art.item_icon(&pk.icon)
        } else {
            art.item_icon(&pk.item_id)
        };
        let pos = Vec2::new(pk.x, pk.y);
        let px = m2px(pos);
        commands
            .spawn((
                Sprite {
                    image,
                    custom_size: Some(Vec2::splat(32.0 * 1.3)),
                    ..default()
                },
                Anchor(Vec2::new(0.0, -0.4)),
                Transform::from_xyz(px.x, px.y, ysort_z(pos.y)),
                PickupSprite {
                    id: pk.id.clone(),
                    base: pos,
                    phase: i as f32 * 1.7 + pk.x,
                },
            ))
            .with_children(|c| {
                c.spawn((
                    Sprite {
                        image: art.glow.clone(),
                        custom_size: Some(Vec2::new(70.0, 44.0)),
                        color: Color::srgba(1.0, 0.8, 0.35, 0.35),
                        ..default()
                    },
                    Transform::from_xyz(0.0, 14.0, -0.002),
                    PickupGlow,
                ));
            });
    }

    let list = session.interactables();
    for (e, it) in &interactables {
        if !list.iter().any(|(x, _)| x.id == it.id) {
            commands.entity(e).despawn();
        }
    }
    for (it, _) in &list {
        if interactables.iter().any(|(_, x)| x.id == it.id) {
            continue;
        }
        let (image, size) = interactable_image(&art, &it.kind);
        let pos = Vec2::new(it.x, it.y);
        let px = m2px(pos);
        commands
            .spawn((
                Sprite {
                    image,
                    custom_size: Some(size),
                    ..default()
                },
                Anchor(Vec2::new(0.0, -0.44)),
                Transform::from_xyz(px.x, px.y, ysort_z(pos.y)),
                InteractSprite { id: it.id.clone() },
            ))
            .with_children(|c| {
                c.spawn((
                    Sprite {
                        image: art.glow.clone(),
                        custom_size: Some(Vec2::new(size.x * 1.6, size.y * 1.1)),
                        color: Color::srgba(1.0, 0.85, 0.49, 0.0),
                        ..default()
                    },
                    Transform::from_xyz(0.0, size.y * 0.45, 0.002),
                    InteractGlow,
                ));
            });
    }
}

#[allow(clippy::type_complexity)]
fn animate_pickups_and_interactables(
    time: Res<Time>,
    session: Res<Session>,
    mut pickups: Query<(&PickupSprite, &mut Transform), Without<InteractSprite>>,
    mut interactables: Query<(&InteractSprite, &mut Sprite, &Children), (Without<PickupGlow>, Without<InteractGlow>)>,
    mut glows: Query<&mut Sprite, (With<InteractGlow>, Without<InteractSprite>, Without<PickupGlow>)>,
    mut pglows: Query<&mut Sprite, (With<PickupGlow>, Without<InteractSprite>, Without<InteractGlow>)>,
) {
    let t = time.elapsed_secs();
    for (p, mut tf) in &mut pickups {
        let px = m2px(p.base);
        tf.translation.x = px.x;
        tf.translation.y = (px.y + 3.0 + (t * 3.2 + p.phase).sin() * 4.0).round();
    }
    for mut g in &mut pglows {
        let a = 0.22 + 0.16 * (t * 3.2).sin();
        g.color.set_alpha(a);
    }
    let list = session.interactables();
    for (it, mut sprite, children) in &mut interactables {
        let state = list.iter().find(|(x, _)| x.id == it.id).map(|(x, _)| x);
        let fresh = state.is_some_and(|s| !s.used && s.available);
        let want = if fresh {
            Color::WHITE
        } else if state.is_some_and(|s| s.used) {
            Color::srgb(0.6, 0.6, 0.66)
        } else {
            Color::srgb(0.8, 0.8, 0.85)
        };
        if sprite.color != want {
            sprite.color = want;
        }
        for c in children.iter() {
            if let Ok(mut g) = glows.get_mut(c) {
                let a = if fresh { 0.16 + 0.14 * (t * 2.4 + it.id.len() as f32).sin().abs() } else { 0.0 };
                g.color.set_alpha(a);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_interact_prompt(
    session: Res<Session>,
    ui: Res<UiState>,
    predictor: Res<PlayerPredictor>,
    cam: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    mut root: Query<(&mut Node, &ComputedNode), With<InteractPrompt>>,
    mut text: Query<&mut Text, With<InteractPromptText>>,
) {
    let Ok((mut node, computed)) = root.single_mut() else { return };
    let me = predictor.pos;
    let target = if !ui.started || ui.typing || session.player_downed() || !predictor.initialized {
        None
    } else if let Some(p) = session.nearest_pickup(me, PICKUP_RANGE_M) {
        let what = if p.name.is_empty() {
            if p.silver > 0 { "silver".to_string() } else { pretty_id(&p.item_id) }
        } else {
            p.name.clone()
        };
        let extra = if p.silver > 0 && p.item_id.is_empty() {
            format!(" ({}s)", p.silver)
        } else if p.qty > 1 {
            format!(" x{}", p.qty)
        } else {
            String::new()
        };
        Some((Vec2::new(p.x, p.y), format!("[E] Pick up {what}{extra}"), 34.0))
    } else if let Some((it, _)) = session.nearest_interactable(me) {
        let label = if it.label.is_empty() { pretty_id(&it.kind) } else { it.label.clone() };
        let text = if it.prompt.trim().is_empty() {
            format!("[E] Inspect {label}")
        } else {
            format!("[E] {} - {}", label, it.prompt.trim())
        };
        Some((Vec2::new(it.x, it.y), text, 78.0))
    } else {
        None
    };
    let Some((pos, label, lift)) = target else {
        if node.display != Display::None {
            node.display = Display::None;
        }
        return;
    };
    let Ok((camera, cam_gt)) = cam.single() else { return };
    let Ok(screen) = camera.world_to_viewport(cam_gt, (m2px(pos) + Vec2::new(0.0, lift)).extend(0.0)) else {
        node.display = Display::None;
        return;
    };
    if let Ok(mut t) = text.single_mut() {
        let label = crate::ui::ascii_safe(&label);
        if t.0 != label {
            t.0 = label;
        }
    }
    let sz = computed.size() * computed.inverse_scale_factor();
    node.left = Val::Px((screen.x - sz.x * 0.5).round());
    node.top = Val::Px((screen.y - sz.y).round());
    if node.display != Display::Flex {
        node.display = Display::Flex;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npc(id: &str) -> NpcState {
        NpcState { id: id.into(), ..Default::default() }
    }

    #[test]
    fn bubble_styles_are_distinct_by_tone() {
        let direct = bubble_style(false, "");
        let ambient = bubble_style(true, "casual");
        let whisper = bubble_style(true, "whisper");
        let heated = bubble_style(true, "heated");
        let shout_direct = bubble_style(false, "shout");
        assert_ne!(direct, ambient);
        assert_ne!(ambient, whisper);
        assert_ne!(whisper, heated);
        // Ambient chatter is translucent so it never shouts over direct dialogue.
        assert!(ambient.bg.alpha() < direct.bg.alpha());
        // Whispers lean indigo, heated lines get a warm (red-dominant) border.
        let w = whisper.bg.to_srgba();
        assert!(w.blue > w.red && w.blue > w.green);
        let h = heated.border.to_srgba();
        assert!(h.red > 0.9 && h.green < 0.5);
        assert_eq!(bubble_style(true, "bark"), ambient);
        // Direct shouting stays parchment (readable) but with a hot edge.
        assert_ne!(shout_direct.border, direct.border);
        assert!(shout_direct.border.to_srgba().red > 0.8 && shout_direct.bg.alpha() > 0.9);
    }

    #[test]
    fn alert_marks_follow_alertness() {
        let mut n = npc("a");
        assert!(alert_mark(&n).is_none());
        n.alert_level = 0.4;
        assert_eq!(alert_mark(&n).unwrap().0, "?");
        n.alert_level = 0.1;
        n.activity_state = "searching".into();
        assert_eq!(alert_mark(&n).unwrap().0, "?");
        n.alert_level = 0.8;
        assert_eq!(alert_mark(&n).unwrap().0, "!");
        let mut m = npc("b");
        m.activity_state = "confronting".into();
        assert_eq!(alert_mark(&m).unwrap().0, "!");
        m.activity_state.clear();
        m.attack_telegraph = 0.3;
        assert_eq!(alert_mark(&m).unwrap().0, "!");
        m.downed = true;
        assert!(alert_mark(&m).is_none());
    }

    #[test]
    fn guard_cones_and_conversation_pairs() {
        let calm = HeatState::default();
        let wanted = HeatState { state: "wanted".into(), level: 1, ..Default::default() };
        let mut g = npc("sw_g_brann");
        g.activity_state = "patrolling".into();
        assert!(guard_cone(&g, &calm, "calm").is_none(), "calm patrols keep the wharf uncluttered");
        assert_eq!(guard_cone(&g, &calm, "dusk_curfew"), Some(false));
        assert_eq!(guard_cone(&g, &wanted, "calm"), Some(false));
        g.activity_state = "searching".into();
        g.alert_level = 0.7;
        assert_eq!(guard_cone(&g, &wanted, "calm"), Some(true));
        let mut civ = npc("sw_m_hesk");
        civ.alert_level = 0.9;
        assert!(guard_cone(&civ, &wanted, "calm").is_none(), "only the Watch carries search lanterns");
        civ.sprite_key = "guard".into();
        assert!(guard_cone(&civ, &wanted, "calm").is_some());

        let (mut a, mut b) = (npc("a"), npc("b"));
        a.partner_id = Some("b".into());
        a.activity_state = "whispering".into();
        assert!(pair_kind(&a, &b).is_none(), "one-sided partner is not a conversation");
        b.partner_id = Some("a".into());
        b.activity_state = "chatting".into();
        assert_eq!(pair_kind(&a, &b), Some("whispering"));
        b.activity_state = "arguing".into();
        assert_eq!(pair_kind(&a, &b), Some("arguing"));
        a.activity_state = "walking".into();
        b.activity_state = "walking".into();
        assert!(pair_kind(&a, &b).is_none());
        assert_ne!(pair_color("whispering"), pair_color("arguing"));
    }

    #[test]
    fn lanterns_warm_when_lit_or_at_curfew() {
        assert_eq!(lantern_target(false, "calm"), 0.0);
        assert_eq!(lantern_target(true, "calm"), 1.0);
        assert_eq!(lantern_target(false, "dusk_curfew"), 1.0);
    }
}
