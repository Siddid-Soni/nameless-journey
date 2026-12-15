//! 2D Harbor World physics, static/dynamic obstacles, doors, stalls, alarms, vision & hearing.

use crate::sim::types::{ActivitySpot, Archetype, DT, clamp_f64, wrap_angle};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

pub const BODY_RADIUS: f64 = 0.35;

#[derive(Debug, Clone)]
pub struct Obstacle {
    pub obstacle_id: String,
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub kind: String, // building | wall | crates | water | door | stall | cover
    pub occludes: bool,
    pub blocks_movement: bool,
    pub owner_id: Option<String>,
    pub locked: bool,
    pub is_open: bool,
    pub shuttered: bool,
    pub goods: i32,
}

impl Obstacle {
    pub fn box_tuple(&self) -> [f64; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y]
    }

    pub fn center(&self) -> [f64; 2] {
        [(self.min_x + self.max_x) * 0.5, (self.min_y + self.max_y) * 0.5]
    }
}

#[derive(Debug, Clone)]
pub struct Body {
    pub id: String,
    pub archetype: Archetype,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub cmd_vx: f64,
    pub cmd_vy: f64,
    pub facing: f64,
    pub cmd_facing: f64,
    pub radius: f64,
    pub max_speed: f64,
    pub hp: f64,
    pub armed: bool,
    pub active: bool,
    pub scripted: bool,
    pub action_label: String,
    pub action_ticks: i32,
}

impl Body {
    pub fn pos(&self) -> [f64; 2] {
        [self.x, self.y]
    }

    pub fn vel(&self) -> [f64; 2] {
        [self.vx, self.vy]
    }
}

#[derive(Debug, Clone)]
pub struct AlarmPoint {
    pub alarm_id: String,
    pub pos: [f64; 2],
    pub rung_tick: i64,
}

#[derive(Debug, Clone)]
pub struct World {
    pub seed: u64,
    pub scene_id: String,
    pub width: f64,
    pub height: f64,
    pub tick: i64,
    pub beat: String,
    pub obstacles: HashMap<String, Obstacle>,
    pub obstacle_order: Vec<String>,
    pub bodies: HashMap<String, Body>,
    pub body_order: Vec<String>,
    pub alarms: HashMap<String, AlarmPoint>,
    pub activity_spots: Vec<ActivitySpot>,
    pub inventory: HashMap<String, HashSet<String>>,
}

impl World {
    pub fn new(seed: u64, scene_id: impl Into<String>, width: f64, height: f64) -> Self {
        Self {
            seed,
            scene_id: scene_id.into(),
            width,
            height,
            tick: 0,
            beat: "calm".into(),
            obstacles: HashMap::new(),
            obstacle_order: Vec::new(),
            bodies: HashMap::new(),
            body_order: Vec::new(),
            alarms: HashMap::new(),
            activity_spots: Vec::new(),
            inventory: HashMap::new(),
        }
    }

    pub fn add_obstacle(
        &mut self,
        id: impl Into<String>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        kind: impl Into<String>,
        occludes: bool,
        blocks_movement: bool,
    ) {
        let oid = id.into();
        if !self.obstacles.contains_key(&oid) {
            self.obstacle_order.push(oid.clone());
        }
        self.obstacles.insert(
            oid.clone(),
            Obstacle {
                obstacle_id: oid,
                min_x,
                min_y,
                max_x,
                max_y,
                kind: kind.into(),
                occludes,
                blocks_movement,
                owner_id: None,
                locked: false,
                is_open: false,
                shuttered: false,
                goods: 0,
            },
        );
    }

    pub fn add_door(
        &mut self,
        id: impl Into<String>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        is_open: bool,
        locked: bool,
    ) {
        let oid = id.into();
        if !self.obstacles.contains_key(&oid) {
            self.obstacle_order.push(oid.clone());
        }
        self.obstacles.insert(
            oid.clone(),
            Obstacle {
                obstacle_id: oid,
                min_x,
                min_y,
                max_x,
                max_y,
                kind: "door".into(),
                occludes: !is_open,
                blocks_movement: !is_open,
                owner_id: None,
                locked,
                is_open,
                shuttered: false,
                goods: 0,
            },
        );
    }

    pub fn add_stall(
        &mut self,
        id: impl Into<String>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        owner_id: impl Into<String>,
        goods: i32,
    ) {
        let oid = id.into();
        if !self.obstacles.contains_key(&oid) {
            self.obstacle_order.push(oid.clone());
        }
        self.obstacles.insert(
            oid.clone(),
            Obstacle {
                obstacle_id: oid,
                min_x,
                min_y,
                max_x,
                max_y,
                kind: "stall".into(),
                occludes: false,
                blocks_movement: true,
                owner_id: Some(owner_id.into()),
                locked: false,
                is_open: true,
                shuttered: false,
                goods,
            },
        );
    }

    pub fn add_alarm(&mut self, id: impl Into<String>, pos: [f64; 2]) {
        let aid = id.into();
        self.alarms.insert(
            aid.clone(),
            AlarmPoint {
                alarm_id: aid,
                pos,
                rung_tick: -10000,
            },
        );
    }

    pub fn add_body(
        &mut self,
        id: impl Into<String>,
        archetype: Archetype,
        pos: [f64; 2],
        facing: f64,
        scripted: bool,
        max_speed: f64,
    ) {
        let bid = id.into();
        if !self.bodies.contains_key(&bid) {
            self.body_order.push(bid.clone());
        }
        self.bodies.insert(
            bid.clone(),
            Body {
                id: bid,
                archetype,
                x: pos[0],
                y: pos[1],
                vx: 0.0,
                vy: 0.0,
                cmd_vx: 0.0,
                cmd_vy: 0.0,
                facing: wrap_angle(facing),
                cmd_facing: wrap_angle(facing),
                radius: BODY_RADIUS,
                max_speed,
                hp: 100.0,
                armed: false,
                active: true,
                scripted,
                action_label: String::new(),
                action_ticks: 0,
            },
        );
    }

    pub fn give_item(&mut self, entity_id: &str, item: &str) {
        self.inventory
            .entry(entity_id.to_string())
            .or_default()
            .insert(item.to_string());
    }

    pub fn has_item(&self, entity_id: &str, item: &str) -> bool {
        self.inventory
            .get(entity_id)
            .is_some_and(|s| s.contains(item))
    }

    pub fn set_action(&mut self, entity_id: &str, label: &str, ticks: i32) {
        if let Some(b) = self.bodies.get_mut(entity_id) {
            b.action_label = label.to_string();
            b.action_ticks = ticks;
        }
    }

    pub fn slot_position(spot: &ActivitySpot, slot_idx: usize) -> [f64; 2] {
        if spot.capacity <= 1 {
            return spot.pos;
        }
        let ang = TAU * (slot_idx as f64) / (spot.capacity as f64);
        let r = 0.55;
        [spot.pos[0] + r * ang.cos(), spot.pos[1] + r * ang.sin()]
    }

    pub fn blocking_boxes(&self) -> Vec<(String, [f64; 4])> {
        self.obstacle_order
            .iter()
            .filter_map(|id| self.obstacles.get(id))
            .filter(|o| o.blocks_movement)
            .map(|o| (o.obstacle_id.clone(), o.box_tuple()))
            .collect()
    }

    pub fn resolve_circle(&self, mut x: f64, mut y: f64, r: f64) -> [f64; 2] {
        x = clamp_f64(x, r + 0.05, self.width - r - 0.05);
        y = clamp_f64(y, r + 0.05, self.height - r - 0.05);
        for _ in 0..3 {
            for id in &self.obstacle_order {
                let o = &self.obstacles[id];
                if !o.blocks_movement {
                    continue;
                }
                let cx = clamp_f64(x, o.min_x, o.max_x);
                let cy = clamp_f64(y, o.min_y, o.max_y);
                let dx = x - cx;
                let dy = y - cy;
                let d2 = dx * dx + dy * dy;
                if d2 >= r * r {
                    continue;
                }
                if d2 > 1e-12 {
                    let d = d2.sqrt();
                    let push = r - d;
                    x += (dx / d) * push;
                    y += (dy / d) * push;
                } else {
                    let dl = x - o.min_x;
                    let dr = o.max_x - x;
                    let db = y - o.min_y;
                    let dt = o.max_y - y;
                    let m = dl.min(dr).min(db).min(dt);
                    if m == dl {
                        x = o.min_x - r;
                    } else if m == dr {
                        x = o.max_x + r;
                    } else if m == db {
                        y = o.min_y - r;
                    } else {
                        y = o.max_y + r;
                    }
                }
            }
            x = clamp_f64(x, r + 0.05, self.width - r - 0.05);
            y = clamp_f64(y, r + 0.05, self.height - r - 0.05);
        }
        [x, y]
    }

    pub fn step_physics(&mut self) {
        let boxes: Vec<[f64; 4]> = self
            .obstacle_order
            .iter()
            .filter_map(|id| self.obstacles.get(id))
            .filter(|o| o.blocks_movement)
            .map(|o| o.box_tuple())
            .collect();
        let w = self.width;
        let h = self.height;

        for bid in &self.body_order {
            let b = self.bodies.get_mut(bid).unwrap();
            if !b.active {
                continue;
            }
            if b.action_ticks > 0 {
                b.action_ticks -= 1;
                if b.action_ticks == 0 {
                    b.action_label.clear();
                }
            }
            if b.scripted {
                b.facing = wrap_angle(b.cmd_facing);
                continue;
            }
            let spd = b.cmd_vx.hypot(b.cmd_vy);
            let (vx, vy) = if spd > b.max_speed && b.max_speed > 0.0 {
                let s = b.max_speed / spd;
                (b.cmd_vx * s, b.cmd_vy * s)
            } else {
                (b.cmd_vx, b.cmd_vy)
            };
            let nx = b.x + vx * DT;
            let ny = b.y + vy * DT;
            let [rx, ry] = resolve_circle_boxes(nx, ny, b.radius, w, h, &boxes);
            b.vx = (rx - b.x) / DT;
            b.vy = (ry - b.y) / DT;
            b.x = rx;
            b.y = ry;
            b.facing = wrap_angle(b.cmd_facing);
        }
        self.tick += 1;
    }

    pub fn has_los(&self, p0: [f64; 2], p1: [f64; 2]) -> bool {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        for id in &self.obstacle_order {
            let o = &self.obstacles[id];
            if !o.occludes {
                continue;
            }
            if segment_intersects_aabb(p0[0], p0[1], dx, dy, o.min_x, o.min_y, o.max_x, o.max_y) {
                return false;
            }
        }
        true
    }

    pub fn can_see(&self, observer_id: &str, target_id: &str, fov_deg: f64, view_dist: f64) -> bool {
        let (Some(ob), Some(tb)) = (self.bodies.get(observer_id), self.bodies.get(target_id)) else {
            return false;
        };
        if !ob.active || !tb.active {
            return false;
        }
        let dx = tb.x - ob.x;
        let dy = tb.y - ob.y;
        let d = dx.hypot(dy);
        if d > view_dist {
            return false;
        }
        if d > 0.9 {
            let ang = dy.atan2(dx);
            let half = (fov_deg * 0.5).to_radians();
            if wrap_angle(ang - ob.facing).abs() > half {
                return false;
            }
        }
        self.has_los([ob.x, ob.y], [tb.x, tb.y])
    }

    pub fn within_earshot(&self, speaker_id: &str, radius: f64) -> Vec<String> {
        let Some(sb) = self.bodies.get(speaker_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for bid in &self.body_order {
            if bid == speaker_id {
                continue;
            }
            let b = &self.bodies[bid];
            if b.active && (b.x - sb.x).hypot(b.y - sb.y) <= radius {
                out.push(bid.clone());
            }
        }
        out
    }
}

fn resolve_circle_boxes(mut x: f64, mut y: f64, r: f64, w: f64, h: f64, boxes: &[[f64; 4]]) -> [f64; 2] {
    x = clamp_f64(x, r + 0.05, w - r - 0.05);
    y = clamp_f64(y, r + 0.05, h - r - 0.05);
    for _ in 0..3 {
        for &[min_x, min_y, max_x, max_y] in boxes {
            let cx = clamp_f64(x, min_x, max_x);
            let cy = clamp_f64(y, min_y, max_y);
            let dx = x - cx;
            let dy = y - cy;
            let d2 = dx * dx + dy * dy;
            if d2 >= r * r {
                continue;
            }
            if d2 > 1e-12 {
                let d = d2.sqrt();
                let push = r - d;
                x += (dx / d) * push;
                y += (dy / d) * push;
            } else {
                let dl = x - min_x;
                let dr = max_x - x;
                let db = y - min_y;
                let dt = max_y - y;
                let m = dl.min(dr).min(db).min(dt);
                if m == dl {
                    x = min_x - r;
                } else if m == dr {
                    x = max_x + r;
                } else if m == db {
                    y = min_y - r;
                } else {
                    y = max_y + r;
                }
            }
        }
        x = clamp_f64(x, r + 0.05, w - r - 0.05);
        y = clamp_f64(y, r + 0.05, h - r - 0.05);
    }
    [x, y]
}

fn segment_intersects_aabb(
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> bool {
    let mut tmin = 0.0f64;
    let mut tmax = 1.0f64;
    if dx.abs() < 1e-12 {
        if ox < min_x || ox > max_x {
            return false;
        }
    } else {
        let inv = 1.0 / dx;
        let mut t1 = (min_x - ox) * inv;
        let mut t2 = (max_x - ox) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            return false;
        }
    }
    if dy.abs() < 1e-12 {
        if oy < min_y || oy > max_y {
            return false;
        }
    } else {
        let inv = 1.0 / dy;
        let mut t1 = (min_y - oy) * inv;
        let mut t2 = (max_y - oy) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            return false;
        }
    }
    tmax >= 0.0 && tmin <= 1.0
}
