//! Data-driven zone rendering: everything static comes from the `world_meta.layout` built from
//! `game/content/zones/<id>.json` (tiled ground + regions, 3/4-view walls and buildings, walk-in
//! interiors, props, stalls, lanterns), and everything in the wilds (creatures, bounty hunters,
//! caravans, resource nodes, tent / campfire / snares) comes from the `rpg.wilds` frame. All art
//! is looked up by manifest key in [`ZoneArt`], so a missing PNG draws its fallback shape.
//! Lighting follows the content clock: clear days, warm dusk, deep blue nights (deeper in the
//! wilds), lantern and campfire halos.

use crate::pixelart::PX_PER_M_X;
use crate::protocol::{BuildingMeta, LayoutMeta, WildsState};
use crate::state::{CoreSet, Session};
use crate::world_render::{Art, MainCamera, m2px, ysort_z};
use crate::zone_art::{ImgArt, SheetArt};
use bevy::prelude::*;
use bevy::sprite::{Anchor, SpriteImageMode};
use std::collections::{HashMap, HashSet};

/// How tall a wall / building face reads in the 3/4 view (metres).
pub const WALL_FACE_M: f32 = 1.1;
pub const BUILDING_FACE_M: f32 = 1.4;

#[derive(Component)]
pub struct StaticWorld;

#[derive(Component)]
pub struct StallSprite {
    pub stall_id: String,
    pub owner_id: String,
}

#[derive(Component)]
pub struct Glow {
    pub phase: f32,
    pub base_alpha: f32,
    pub base_size: Vec2,
    /// Lantern id (lit from `lit_lanterns`), or `None` for always-on light (campfires, hearths).
    pub lantern_id: Option<String>,
    pub warm: Vec3,
    pub lit_k: f32,
}

#[derive(Component)]
pub struct TintOverlay;

#[derive(Component)]
pub struct WildSprite {
    pub id: String,
    pub sheet: Option<String>,
    pub dir: usize,
    pub phase: f32,
    pub last_pos: Vec2,
}

#[derive(Resource, Default)]
pub struct ZoneScene {
    pub built_gen: u32,
    pub tint: Vec4,
    pub wild: HashMap<String, Entity>,
}

pub struct ZoneRenderPlugin;

impl Plugin for ZoneRenderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ZoneScene>()
            .add_systems(Startup, spawn_tint_overlay)
            .add_systems(Update, (rebuild_zone, sync_wilds, animate_wilds, update_glows, update_lighting).chain().in_set(CoreSet::Simulate));
    }
}

fn spawn_tint_overlay(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let white = images.add(crate::pixelart::gen_white());
    commands.spawn((
        Sprite { image: white, custom_size: Some(Vec2::splat(12000.0)), color: Color::srgba(0.0, 0.0, 0.0, 0.0), ..default() },
        Transform::from_xyz(0.0, 0.0, 95.0),
        TintOverlay,
    ));
}

fn rect_px(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> (Vec2, Vec2) {
    let a = m2px(Vec2::new(min_x, min_y));
    let b = m2px(Vec2::new(max_x, max_y));
    (a, b - a)
}

/// A tiled sprite filling a metre rect (bottom-left anchored).
fn tiled(commands: &mut Commands, img: &ImgArt, r: [f32; 4], z: f32, shade: f32) {
    let (pos, size) = rect_px(r[0], r[1], r[2], r[3]);
    if size.x <= 0.5 || size.y <= 0.5 {
        return;
    }
    let tint = img.tint.to_srgba();
    commands.spawn((
        Sprite {
            image: img.image.clone(),
            custom_size: Some(size),
            color: Color::srgba(tint.red * shade, tint.green * shade, tint.blue * shade, 1.0),
            image_mode: SpriteImageMode::Tiled { tile_x: true, tile_y: true, stretch_value: img.draw_scale.max(0.25) },
            ..default()
        },
        Anchor::BOTTOM_LEFT,
        Transform::from_xyz(pos.x, pos.y, z),
        StaticWorld,
    ));
}

/// A wall segment: a top face (the footprint) plus a darker front face below it.
fn wall_block(commands: &mut Commands, art: &Art, tile: &str, r: [f32; 4], face_m: f32) {
    let img = art.zone.tile(if tile.is_empty() { "stone_wall" } else { tile });
    let z = ysort_z(r[1]);
    tiled(commands, img, [r[0], r[1] - 0.001, r[2], r[3] + face_m * 0.0], z - 0.002, 1.0);
    tiled(commands, img, [r[0], r[1] - face_m * 0.35, r[2], r[1]], z + 0.001, 0.62);
}

fn building(commands: &mut Commands, art: &Art, b: &BuildingMeta) {
    let r = [b.min_x, b.min_y, b.max_x, b.max_y];
    if b.interior {
        // Walk-in: floor inside, perimeter walls with the door gap, no roof (cut-away view).
        let t = if b.wall_m > 0.0 { b.wall_m } else { 0.4 };
        let floor = art.zone.tile(if b.floor_tile.is_empty() { "wood_floor" } else { &b.floor_tile });
        tiled(commands, floor, [r[0], r[1], r[2], r[3]], 0.2, 1.0);
        let sides = [("south", [r[0], r[1], r[2], r[1] + t]), ("north", [r[0], r[3] - t, r[2], r[3]]), ("west", [r[0], r[1], r[0] + t, r[3]]), ("east", [r[2] - t, r[1], r[2], r[3]])];
        for (side, s) in sides {
            let segs: Vec<[f32; 4]> = match b.door.as_ref().filter(|d| d.side == side) {
                Some(d) if side == "south" || side == "north" => {
                    let (a, z) = (d.center - d.width * 0.5, d.center + d.width * 0.5);
                    vec![[s[0], s[1], a.max(s[0]), s[3]], [z.min(s[2]), s[1], s[2], s[3]]]
                }
                Some(d) => {
                    let (a, z) = (d.center - d.width * 0.5, d.center + d.width * 0.5);
                    vec![[s[0], s[1], s[2], a.max(s[1])], [s[0], z.min(s[3]), s[2], s[3]]]
                }
                None => vec![s],
            };
            for seg in segs.into_iter().filter(|g| g[2] - g[0] > 0.05 && g[3] - g[1] > 0.05) {
                wall_block(commands, art, &b.wall_tile, seg, WALL_FACE_M);
            }
        }
    } else {
        // Solid: front wall face + roof raised by the face height (classic 3/4 look).
        let wall = art.zone.tile(if b.wall_tile.is_empty() { "timber_wall" } else { &b.wall_tile });
        let roof = art.zone.tile(if b.roof_tile.is_empty() { "roof_thatch" } else { &b.roof_tile });
        let z = ysort_z(r[1]);
        tiled(commands, wall, [r[0], r[1], r[2], r[1] + BUILDING_FACE_M], z + 0.001, 0.8);
        let (pos, size) = rect_px(r[0], r[1] + BUILDING_FACE_M, r[2], r[3] + BUILDING_FACE_M * 0.6);
        let t = roof.tint.to_srgba();
        commands.spawn((
            Sprite {
                image: roof.image.clone(),
                custom_size: Some(size),
                color: Color::srgb(t.red, t.green, t.blue),
                image_mode: SpriteImageMode::Tiled { tile_x: true, tile_y: true, stretch_value: roof.draw_scale.max(0.25) },
                ..default()
            },
            Anchor::BOTTOM_LEFT,
            Transform::from_xyz(pos.x, pos.y, z + 0.002),
            StaticWorld,
        ));
    }
    // Sign above the building.
    let c = m2px(Vec2::new((r[0] + r[2]) * 0.5, r[3] + if b.interior { 0.4 } else { BUILDING_FACE_M * 0.6 + 0.2 }));
    commands.spawn((
        Text2d::new(b.label.clone()),
        TextFont { font_size: FontSize::Px(11.0), ..default() },
        TextColor(Color::srgba(1.0, 0.93, 0.78, 0.82)),
        Transform::from_xyz(c.x, c.y, 96.0),
        StaticWorld,
    ));
}

/// Draw a prop image of `key` bottom-centred on (cx, base_y) metres, `width_m` wide.
fn prop_sprite(commands: &mut Commands, art: &Art, key: &str, cx: f32, base_y: f32, width_m: f32, z: f32) -> Entity {
    let img = art.zone.prop(key);
    let w = (width_m * PX_PER_M_X).max(8.0);
    let h = w * img.size.y / img.size.x.max(1.0);
    let p = m2px(Vec2::new(cx, base_y));
    commands
        .spawn((
            Sprite { image: img.image.clone(), custom_size: Some(Vec2::new(w, h)), color: img.tint, ..default() },
            img.anchor,
            Transform::from_xyz(p.x, p.y, z),
            StaticWorld,
        ))
        .id()
}

fn glow(commands: &mut Commands, art: &Art, at: Vec2, size: Vec2, color: Vec3, alpha: f32, lantern: Option<String>, marker: impl Bundle) {
    commands.spawn((
        Sprite { image: art.glow.clone(), custom_size: Some(size), color: Color::srgba(color.x, color.y, color.z, alpha), ..default() },
        Transform::from_xyz(at.x, at.y, 97.0),
        Glow { phase: at.x * 0.013 + at.y * 0.007, base_alpha: alpha, base_size: size, lantern_id: lantern, warm: color, lit_k: 0.0 },
        marker,
    ));
}

pub fn build_static(commands: &mut Commands, art: &Art, layout: &LayoutMeta) {
    let (w, h) = (layout.width_m, layout.height_m);
    // Ground + painted regions.
    let ground = art.zone.tile(if layout.ground_tile.is_empty() { "grass" } else { &layout.ground_tile });
    tiled(commands, ground, [0.0, 0.0, w, h], 0.0, 1.0);
    // A dark margin beyond the zone edge so the map reads as bounded.
    let (pos, size) = rect_px(-20.0, -20.0, w + 20.0, h + 20.0);
    commands.spawn((
        Sprite { image: art.white.clone(), custom_size: Some(size), color: Color::srgb(0.08, 0.1, 0.07), ..default() },
        Anchor::BOTTOM_LEFT,
        Transform::from_xyz(pos.x, pos.y, -1.0),
        StaticWorld,
    ));
    for (i, r) in layout.regions.iter().enumerate() {
        tiled(commands, art.zone.tile(&r.tile), [r.min_x, r.min_y, r.max_x, r.max_y], 0.05 + i as f32 * 0.001, 1.0);
    }
    for wl in &layout.walls {
        wall_block(commands, art, &wl.tile, [wl.min_x, wl.min_y, wl.max_x, wl.max_y], WALL_FACE_M);
    }
    for b in &layout.buildings {
        building(commands, art, b);
    }
    for p in &layout.props {
        let fw = p.max_x - p.min_x;
        let fh = p.max_y - p.min_y;
        let img = art.zone.prop(&p.prop);
        let is_ground = img.anchor.0.y.abs() < 0.05;
        if !p.blocks && fw * fh > 4.0 && p.prop == "crops" {
            // Stamp overlapping crop patches across the bed footprint (crops.png is a diamond patch).
            let step_x = 1.05f32;
            let step_y = 0.85f32;
            let nx = ((fw / step_x).round() as usize).max(1);
            let ny = ((fh / step_y).round() as usize).max(1);
            let dx = fw / nx as f32;
            let dy = fh / ny as f32;
            for iy in 0..ny {
                for ix in 0..nx {
                    let cx = p.min_x + (ix as f32 + 0.5) * dx;
                    let cy = p.min_y + (iy as f32 + 0.5) * dy;
                    prop_sprite(commands, art, &p.prop, cx, cy, dx.max(0.9) * 1.15, 0.22);
                }
            }
            continue;
        }
        if p.prop == "ruin_wall" && (fw > fh * 1.5 || fh > fw * 1.5) {
            // Elongated ruin walls render as 1:1 collider-aligned stone wall blocks so neither
            // horizontal nor vertical ruin walls stretch or leave invisible wall segments.
            wall_block(commands, art, "ruin_stone", [p.min_x, p.min_y, p.max_x, p.max_y], WALL_FACE_M);
            continue;
        }
        if matches!(p.prop.as_str(), "timber_gate" | "stone_gate") && fh > fw * 1.5 {
            // Gate arch spanning a vertical opening in an east/west perimeter wall.
            let cy = (p.min_y + p.max_y) * 0.5;
            prop_sprite(commands, art, &p.prop, p.x, cy - 0.75, 1.85, ysort_z(cy));
            continue;
        }
        if fw > 1.8 && fw > fh * 2.2 {
            // Long counters, desks and boards: tile segments side-by-side across the exact hitbox
            // width so height stays realistic instead of blowing up 2-3 m tall over adjacent walls.
            let max_seg = if p.prop.contains("board") { 1.4 } else { 1.8 };
            let n = ((fw / max_seg) - 1e-4).ceil().max(1.0) as usize;
            let seg_w = fw / n as f32;
            for i in 0..n {
                let cx = p.min_x + (i as f32 + 0.5) * seg_w;
                prop_sprite(commands, art, &p.prop, cx, p.min_y, seg_w, ysort_z(p.min_y));
            }
            continue;
        }
        let width = p.w.max(fw).max(0.5);
        let (base_y, z) = if is_ground { (p.y, 0.25) } else { (p.min_y.min(p.y), ysort_z(p.min_y)) };
        prop_sprite(commands, art, &p.prop, p.x, base_y, width, z);
        if let Some(g) = img.glow {
            let c = g.to_srgba();
            glow(commands, art, m2px(Vec2::new(p.x, p.y + 0.4)), Vec2::new(150.0, 110.0), Vec3::new(c.red, c.green, c.blue), 0.35, None, StaticWorld);
        }
    }
    for s in &layout.stalls {
        let key = if s.prop.is_empty() { "market_stall" } else { s.prop.as_str() };
        let e = prop_sprite(commands, art, key, (s.min_x + s.max_x) * 0.5, s.min_y, (s.max_x - s.min_x) * 1.15, ysort_z(s.min_y));
        commands.entity(e).insert(StallSprite { stall_id: s.id.clone(), owner_id: s.owner_id.clone() });
    }
    for l in &layout.lanterns {
        prop_sprite(commands, art, "lantern", l.x, l.y, 0.55, ysort_z(l.y));
        let p = m2px(Vec2::new(l.x, l.y + 1.0));
        glow(commands, art, p, Vec2::new(260.0, 200.0), Vec3::new(0.96, 0.72, 0.35), 0.32, Some(l.id.clone()), StaticWorld);
    }
}

fn rebuild_zone(mut commands: Commands, session: Res<Session>, art: Option<Res<Art>>, mut scene: ResMut<ZoneScene>, old: Query<Entity, With<StaticWorld>>) {
    let Some(art) = art else { return };
    if session.layout_gen == scene.built_gen {
        return;
    }
    scene.built_gen = session.layout_gen;
    for e in &old {
        commands.entity(e).despawn();
    }
    for (_, e) in scene.wild.drain() {
        commands.entity(e).despawn();
    }
    if let Some(layout) = session.layout.as_ref() {
        build_static(&mut commands, &art, layout);
    }
}

fn wild_ids(w: &WildsState) -> HashSet<String> {
    let mut s: HashSet<String> = HashSet::new();
    s.extend(w.monsters.iter().map(|m| m.id.clone()));
    s.extend(w.hunters.iter().map(|m| m.id.clone()));
    s.extend(w.caravans.iter().map(|c| c.id.clone()));
    s.extend(w.nodes.iter().filter(|n| n.ready).map(|n| n.id.clone()));
    s.extend(w.traps.iter().filter(|t| t.armed).map(|t| t.id.clone()));
    if w.tent.is_some() {
        s.insert("camp_tent".into());
    }
    if w.campfire.is_some() {
        s.insert("camp_fire".into());
    }
    s
}

fn spawn_sheet(commands: &mut Commands, sheet: &SheetArt, id: &str, key: &str, pos: Vec2) -> Entity {
    let p = m2px(pos);
    let size = sheet.cell * sheet.scale;
    commands
        .spawn((
            Sprite {
                image: sheet.image.clone(),
                texture_atlas: Some(TextureAtlas { layout: sheet.atlas.clone(), index: 0 }),
                custom_size: Some(size),
                color: sheet.tint,
                ..default()
            },
            sheet.anchor,
            Transform::from_xyz(p.x, p.y, ysort_z(pos.y)),
            WildSprite { id: id.to_string(), sheet: Some(key.to_string()), dir: 0, phase: 0.0, last_pos: pos },
        ))
        .id()
}

fn spawn_wild_prop(commands: &mut Commands, art: &Art, id: &str, key: &str, pos: Vec2, width_m: f32) -> Entity {
    let is_ground = art.zone.prop(key).anchor.0.y.abs() < 0.05;
    let z = if is_ground { 0.25 } else { ysort_z(pos.y) };
    let e = prop_sprite(commands, art, key, pos.x, pos.y, width_m, z);
    commands.entity(e).remove::<StaticWorld>().insert(WildSprite { id: id.to_string(), sheet: None, dir: 0, phase: 0.0, last_pos: pos });
    e
}

/// Keep one sprite per live wilds entity (spawn / despawn on change).
fn sync_wilds(mut commands: Commands, session: Res<Session>, art: Option<Res<Art>>, mut scene: ResMut<ZoneScene>) {
    let Some(art) = art else { return };
    let wilds = session.latest.as_ref().and_then(|f| f.rpg.wilds.as_ref()).filter(|_| session.latest.as_ref().is_some_and(|f| f.rpg.in_wilds()));
    let live: HashSet<String> = wilds.map(wild_ids).unwrap_or_default();
    let stale: Vec<String> = scene.wild.keys().filter(|k| !live.contains(*k)).cloned().collect();
    for k in stale {
        if let Some(e) = scene.wild.remove(&k) {
            commands.entity(e).despawn();
        }
    }
    let Some(w) = wilds else { return };
    for m in w.monsters.iter().chain(w.hunters.iter()) {
        if !scene.wild.contains_key(&m.id) {
            let key = if m.sprite_key.is_empty() { m.kind.clone() } else { m.sprite_key.clone() };
            let e = spawn_sheet(&mut commands, art.zone.sheet(&key), &m.id, &key, Vec2::from(m.pos));
            scene.wild.insert(m.id.clone(), e);
        }
    }
    for c in &w.caravans {
        if !scene.wild.contains_key(&c.id) {
            let key = if c.sprite_key.is_empty() { "caravan_cart" } else { c.sprite_key.as_str() };
            let e = spawn_wild_prop(&mut commands, &art, &c.id, key, Vec2::from(c.pos), 2.2);
            scene.wild.insert(c.id.clone(), e);
        }
    }
    for n in w.nodes.iter().filter(|n| n.ready) {
        if !scene.wild.contains_key(&n.id) {
            let e = spawn_wild_prop(&mut commands, &art, &n.id, &n.prop, Vec2::from(n.pos), 0.7);
            scene.wild.insert(n.id.clone(), e);
        }
    }
    for t in w.traps.iter().filter(|t| t.armed) {
        if !scene.wild.contains_key(&t.id) {
            let e = spawn_wild_prop(&mut commands, &art, &t.id, "snare_trap", Vec2::from(t.pos), 0.5);
            scene.wild.insert(t.id.clone(), e);
        }
    }
    if let Some(tp) = w.tent.filter(|_| !scene.wild.contains_key("camp_tent")) {
        let e = spawn_wild_prop(&mut commands, &art, "camp_tent", "tent", Vec2::from(tp), 1.7);
        scene.wild.insert("camp_tent".into(), e);
    }
    if let Some(fp) = w.campfire.filter(|_| !scene.wild.contains_key("camp_fire")) {
        let e = spawn_wild_prop(&mut commands, &art, "camp_fire", "campfire", Vec2::from(fp), 0.8);
        commands.entity(e).with_children(|p| {
            p.spawn((
                Sprite { image: art.glow.clone(), custom_size: Some(Vec2::new(420.0, 320.0)), color: Color::srgba(1.0, 0.6, 0.22, 0.4), ..default() },
                Transform::from_xyz(0.0, 20.0, 40.0),
                Glow { phase: 1.7, base_alpha: 0.4, base_size: Vec2::new(420.0, 320.0), lantern_id: Some("campfire".into()), warm: Vec3::new(1.0, 0.6, 0.22), lit_k: 1.0 },
            ));
        });
        scene.wild.insert("camp_fire".into(), e);
    }
}

fn dir_of(yaw: f32) -> usize {
    let a = yaw.rem_euclid(std::f32::consts::TAU);
    let q = std::f32::consts::FRAC_PI_4;
    if !(q..7.0 * q).contains(&a) {
        2 // right
    } else if a < 3.0 * q {
        3 // up
    } else if a < 5.0 * q {
        1 // left
    } else {
        0 // down
    }
}

/// Move + animate creatures / hunters / caravans from the latest frame (zero-LLM, client side).
fn animate_wilds(time: Res<Time>, session: Res<Session>, mut q: Query<(&mut WildSprite, &mut Sprite, &mut Transform)>, art: Option<Res<Art>>) {
    let Some(w) = session.latest.as_ref().and_then(|f| f.rpg.wilds.as_ref()) else { return };
    let Some(art) = art else { return };
    let dt = time.delta_secs().min(0.1);
    let t = time.elapsed_secs();
    let mobs: HashMap<&str, &crate::protocol::WildEntity> = w.monsters.iter().chain(w.hunters.iter()).map(|m| (m.id.as_str(), m)).collect();
    for (mut ws, mut sprite, mut tf) in &mut q {
        if let Some(m) = mobs.get(ws.id.as_str()) {
            let target = Vec2::from(m.pos);
            let cur = ws.last_pos;
            let k = 1.0 - (-14.0 * dt).exp();
            let pos = cur.lerp(target, k);
            let speed = (target - cur).length() / dt.max(1e-3);
            ws.last_pos = pos;
            ws.dir = dir_of(m.facing);
            let moving = speed > 0.2;
            let col = if m.windup {
                3
            } else if moving {
                ws.phase += speed * dt / 0.4;
                [1usize, 0, 2, 0][(ws.phase.floor() as i64).rem_euclid(4) as usize]
            } else {
                0
            };
            if let Some(a) = sprite.texture_atlas.as_mut() {
                a.index = ws.dir * 4 + col;
            }
            let base = ws.sheet.as_deref().map(|k| art.zone.sheet(k).tint).unwrap_or(Color::WHITE);
            sprite.color = if m.hit_flash {
                Color::srgb(1.0, 0.35, 0.3)
            } else if m.windup {
                let pulse = 0.5 + 0.5 * (t * 18.0).sin();
                Color::srgb(1.0, 0.75 + 0.25 * pulse, 0.7 + 0.3 * pulse)
            } else if m.fleeing {
                base.with_alpha(0.75)
            } else {
                base
            };
            let p = m2px(pos);
            tf.translation = Vec3::new(p.x.round(), p.y.round(), ysort_z(pos.y));
        } else if let Some(c) = w.caravans.iter().find(|c| c.id == ws.id) {
            let target = Vec2::from(c.pos);
            let pos = ws.last_pos.lerp(target, 1.0 - (-6.0 * dt).exp());
            ws.last_pos = pos;
            let p = m2px(pos);
            let bob = (t * if c.hurrying { 14.0 } else { 7.0 }).sin().abs() * 1.5;
            tf.translation = Vec3::new(p.x.round(), (p.y + bob).round(), ysort_z(pos.y));
            sprite.flip_x = c.heading.cos() < 0.0;
        }
    }
}

/// Lantern / campfire halos: lit lanterns glow warm, more strongly the darker it is.
fn update_glows(time: Res<Time>, session: Res<Session>, scene: Res<ZoneScene>, mut glows: Query<(&mut Glow, &mut Sprite)>) {
    let t = time.elapsed_secs();
    let lit: &[String] = session.latest.as_ref().map(|f| f.lit_lanterns.as_slice()).unwrap_or(&[]);
    let dark = scene.tint.w;
    let k = 1.0 - (-time.delta_secs() * 2.5).exp();
    for (mut g, mut s) in &mut glows {
        let target = match g.lantern_id.as_deref() {
            Some("campfire") | None => 1.0,
            Some(id) => if lit.iter().any(|x| x == id) { 1.0 } else { 0.0 },
        };
        g.lit_k += (target - g.lit_k) * k;
        let flicker = 0.86 + 0.08 * (t * 7.3 + g.phase).sin() + 0.06 * (t * 13.1 + g.phase * 1.7).sin();
        let a = (g.base_alpha * flicker * g.lit_k * (0.35 + 1.7 * dark)).clamp(0.0, 0.9);
        s.color = Color::srgba(g.warm.x, g.warm.y, g.warm.z, a);
        s.custom_size = Some(g.base_size * (0.97 + 0.03 * flicker));
    }
}

/// Ambient tint from the content clock: (r, g, b) of the overlay colour (sRGB) and, in `w`, the
/// *perceived* darkening (0 = clear day, 0.6 = the scene looks ~60% darker). Use
/// [`overlay_alpha`] to turn `w` into the overlay sprite's alpha.
pub fn ambient_tint(minute_of_day: f32, wilderness: bool) -> Vec4 {
    let m = minute_of_day.rem_euclid(1440.0);
    // Full night darkens the scene ~58-64% with a cool blue cast (deeper in the wilds).
    let night = Vec4::new(0.06, 0.10, 0.32, if wilderness { 0.64 } else { 0.58 });
    let dusk = Vec4::new(0.55, 0.25, 0.15, 0.32);
    let dawn = Vec4::new(0.40, 0.30, 0.45, 0.28);
    let day = Vec4::new(1.0, 0.95, 0.85, 0.0);
    let lerp = |a: Vec4, b: Vec4, x: f32| a + (b - a) * x.clamp(0.0, 1.0);
    match m {
        m if m < 300.0 => night,
        m if m < 360.0 => lerp(night, dawn, (m - 300.0) / 60.0),
        m if m < 450.0 => lerp(dawn, day, (m - 360.0) / 90.0),
        m if m < 1050.0 => day,
        m if m < 1140.0 => lerp(day, dusk, (m - 1050.0) / 90.0),
        m if m < 1230.0 => lerp(dusk, night, (m - 1140.0) / 90.0),
        _ => night,
    }
}

/// Overlay alpha that gives a perceived darkening of `d`. Bevy alpha-blends in linear space, so a
/// plain `alpha = d` only darkens the sRGB image by about `1 - (1 - d)^(1/2.2)` (0.58 looked ~30%
/// darker). Invert the gamma so `d` is what the player actually sees.
pub fn overlay_alpha(d: f32) -> f32 {
    1.0 - (1.0 - d.clamp(0.0, 1.0)).powf(2.2)
}

fn update_lighting(time: Res<Time>, session: Res<Session>, mut scene: ResMut<ZoneScene>, cam: Query<&Transform, (With<MainCamera>, Without<TintOverlay>)>, mut tint: Query<(&mut Sprite, &mut Transform), With<TintOverlay>>) {
    let Some(f) = session.latest.as_ref() else { return };
    let target = ambient_tint(f.minute_of_day, f.rpg.in_wilds());
    let k = 1.0 - (-2.5 * time.delta_secs().min(0.1)).exp();
    scene.tint = if scene.tint == Vec4::ZERO { target } else { scene.tint + (target - scene.tint) * k };
    if let (Ok((mut s, mut tf)), Ok(c)) = (tint.single_mut(), cam.single()) {
        let v = scene.tint;
        s.color = Color::srgba(v.x, v.y, v.z, overlay_alpha(v.w));
        tf.translation.x = c.translation.x;
        tf.translation.y = c.translation.y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambient_tint_cycles_day_dusk_night_and_wilds_are_darker() {
        assert_eq!(ambient_tint(720.0, false).w, 0.0, "clear midday");
        assert!(ambient_tint(1170.0, false).w > 0.1, "dusk tint");
        let town_night = ambient_tint(60.0, false).w;
        let wild_night = ambient_tint(60.0, true).w;
        assert!((0.55..=0.65).contains(&town_night), "town night darkens ~55-65%");
        assert!(wild_night >= town_night && wild_night <= 0.68, "wilds at least as dark as towns");
        assert!(town_night > ambient_tint(1170.0, false).w, "dusk is between day and night");
        // Linear-space blending: the overlay alpha must exceed the perceived darkening so a
        // mid-green sRGB pixel really ends up ~58% darker at town night.
        let a = overlay_alpha(town_night);
        assert!(a > 0.8 && a < 0.9, "town night overlay alpha {a}");
        let to_lin = |c: f32| c.powf(2.2);
        let to_srgb = |c: f32| c.powf(1.0 / 2.2);
        let lit = 0.45_f32;
        let shown = to_srgb(to_lin(lit) * (1.0 - a));
        assert!((1.0 - shown / lit - town_night).abs() < 0.02, "perceived darkening matches");
        assert_eq!(overlay_alpha(0.0), 0.0);
        assert_eq!(dir_of(0.0), 2);
        assert_eq!(dir_of(std::f32::consts::PI), 1);
        assert_eq!(dir_of(std::f32::consts::FRAC_PI_2), 3);
        assert_eq!(dir_of(-std::f32::consts::FRAC_PI_2), 0);
    }
}
