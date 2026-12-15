//! Harbor 0.25 m occupancy grid, octile A* with string pulling, wall sliding, and crowd separation.

use crate::sim::mind::NpcAgent;
use crate::sim::types::{MotorAction, lerp_angle, wrap_angle};
use crate::sim::world::World;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

pub const BODY_RADIUS: f64 = 0.35;
pub const NAV_CLEARANCE: f64 = 0.42;
pub const NAV_CELL: f64 = 0.25;
const SQRT2: f64 = std::f64::consts::SQRT_2;

pub fn box_signed_distance(p: [f64; 2], b: [f64; 4]) -> f64 {
    let cx = p[0].clamp(b[0], b[2]);
    let cy = p[1].clamp(b[1], b[3]);
    let d = (p[0] - cx).hypot(p[1] - cy);
    if d > 0.0 {
        return d;
    }
    -(p[0] - b[0])
        .min(b[2] - p[0])
        .min(p[1] - b[1])
        .min(b[3] - p[1])
}

fn box_normal(p: [f64; 2], b: [f64; 4]) -> (f64, [f64; 2]) {
    let cx = p[0].clamp(b[0], b[2]);
    let cy = p[1].clamp(b[1], b[3]);
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    let d = dx.hypot(dy);
    if d > 1e-9 {
        return (d, [dx / d, dy / d]);
    }
    let pens = [
        (p[0] - b[0], [-1.0, 0.0]),
        (b[2] - p[0], [1.0, 0.0]),
        (p[1] - b[1], [0.0, -1.0]),
        (b[3] - p[1], [0.0, 1.0]),
    ];
    let (pen, n) = pens
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    (-pen, n)
}

#[derive(Debug, Clone)]
pub struct HarborNavGrid {
    pub width: f64,
    pub height: f64,
    pub cell: f64,
    pub clearance: f64,
    pub edge_margin: f64,
    pub nx: usize,
    pub ny: usize,
    pub version: u64,
    pub boxes: Vec<(String, [f64; 4])>,
    pub blocked_flat: Vec<bool>,
    free_centers: Vec<[f64; 2]>,
}

impl HarborNavGrid {
    pub fn new(width: f64, height: f64) -> Self {
        let nx = (width / NAV_CELL).ceil() as usize;
        let ny = (height / NAV_CELL).ceil() as usize;
        Self {
            width,
            height,
            cell: NAV_CELL,
            clearance: NAV_CLEARANCE,
            edge_margin: 0.32,
            nx,
            ny,
            version: 0,
            boxes: Vec::new(),
            blocked_flat: vec![false; nx * ny],
            free_centers: Vec::new(),
        }
    }

    pub fn rebuild(&mut self, world: &World) {
        self.width = world.width;
        self.height = world.height;
        self.nx = (self.width / self.cell).ceil() as usize;
        self.ny = (self.height / self.cell).ceil() as usize;
        self.boxes = world.blocking_boxes();
        self.blocked_flat.clear();
        self.blocked_flat.resize(self.nx * self.ny, false);
        self.free_centers.clear();
        let c2 = self.clearance * self.clearance;
        let m = self.edge_margin;
        for i in 0..self.nx {
            let gx = (i as f64 + 0.5) * self.cell;
            for j in 0..self.ny {
                let gy = (j as f64 + 0.5) * self.cell;
                let mut blk = gx < m || gx > self.width - m || gy < m || gy > self.height - m;
                if !blk {
                    for (_, b) in &self.boxes {
                        let dx = (b[0] - gx).max(0.0).max(gx - b[2]);
                        let dy = (b[1] - gy).max(0.0).max(gy - b[3]);
                        if dx * dx + dy * dy < c2 {
                            blk = true;
                            break;
                        }
                    }
                }
                self.blocked_flat[i * self.ny + j] = blk;
                if !blk {
                    self.free_centers.push([gx, gy]);
                }
            }
        }
        self.version += 1;
    }

    pub fn flat(&self, p: [f64; 2]) -> usize {
        let i = ((p[0] / self.cell) as isize).clamp(0, self.nx as isize - 1) as usize;
        let j = ((p[1] / self.cell) as isize).clamp(0, self.ny as isize - 1) as usize;
        i * self.ny + j
    }

    fn center(&self, flat: usize) -> [f64; 2] {
        let i = flat / self.ny;
        let j = flat % self.ny;
        [(i as f64 + 0.5) * self.cell, (j as f64 + 0.5) * self.cell]
    }

    pub fn walkable(&self, p: [f64; 2]) -> bool {
        if !(0.0..self.width).contains(&p[0]) || !(0.0..self.height).contains(&p[1]) {
            return false;
        }
        !self.blocked_flat[self.flat(p)]
    }

    pub fn clearance_at(&self, p: [f64; 2]) -> f64 {
        let mut best = f64::INFINITY;
        for (_, b) in &self.boxes {
            let d = box_signed_distance(p, *b);
            if d < best {
                best = d;
            }
        }
        best
    }

    pub fn segment_walkable(&self, p0: [f64; 2], p1: [f64; 2], allow_start_blocked: bool) -> bool {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dist = dx.hypot(dy);
        let n = ((dist / (self.cell * 0.5)) as usize + 1).max(1);
        let mut leading = allow_start_blocked;
        for k in 0..=n {
            let f = (k as f64) / (n as f64);
            let x = p0[0] + dx * f;
            let y = p0[1] + dy * f;
            if !(0.0..self.width).contains(&x) || !(0.0..self.height).contains(&y) {
                return false;
            }
            if self.blocked_flat[self.flat([x, y])] {
                if leading {
                    continue;
                }
                return false;
            }
            leading = false;
        }
        true
    }

    pub fn nearest_walkable(&self, pos: [f64; 2]) -> [f64; 2] {
        if self.walkable(pos) || self.free_centers.is_empty() {
            return pos;
        }
        let mut best = self.free_centers[0];
        let mut best_d2 = f64::INFINITY;
        for &c in &self.free_centers {
            let dx = c[0] - pos[0];
            let dy = c[1] - pos[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = c;
            }
        }
        best
    }

    pub fn ray_free(&self, p: [f64; 2], dir: [f64; 2], max_dist: f64) -> f64 {
        let step = self.cell * 0.5;
        let mut d = step;
        while d <= max_dist {
            if !self.walkable([p[0] + dir[0] * d, p[1] + dir[1] * d]) {
                return d - step;
            }
            d += step;
        }
        max_dist
    }

    pub fn reachable_cells(&self, seed_pos: [f64; 2]) -> HashSet<usize> {
        let start = self.flat(self.nearest_walkable(seed_pos));
        let mut seen = HashSet::new();
        seen.insert(start);
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            let ui = (u / self.ny) as isize;
            let uj = (u % self.ny) as isize;
            for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let vi = ui + di;
                let vj = uj + dj;
                if vi >= 0 && vi < self.nx as isize && vj >= 0 && vj < self.ny as isize {
                    let v = (vi as usize) * self.ny + (vj as usize);
                    if !self.blocked_flat[v] && seen.insert(v) {
                        stack.push(v);
                    }
                }
            }
        }
        seen
    }

    pub fn find_path(&self, start: [f64; 2], goal: [f64; 2]) -> Vec<[f64; 2]> {
        let s_pt = self.nearest_walkable(start);
        let g_pt = self.nearest_walkable(goal);
        if self.segment_walkable(start, g_pt, true) {
            return vec![g_pt];
        }
        let s = self.flat(s_pt);
        let g = self.flat(g_pt);
        if s == g {
            return vec![g_pt];
        }
        let Some(cells) = self.astar(s, g) else {
            return Vec::new();
        };
        let mut pts: Vec<[f64; 2]> = cells[1..cells.len() - 1]
            .iter()
            .map(|&c| self.center(c))
            .collect();
        pts.push(g_pt);
        self.string_pull(start, &pts)
    }

    fn astar(&self, s: usize, g: usize) -> Option<Vec<usize>> {
        #[derive(Copy, Clone)]
        struct Node {
            f: f64,
            g: f64,
            u: usize,
        }
        impl PartialEq for Node {
            fn eq(&self, other: &Self) -> bool {
                self.f == other.f && self.u == other.u
            }
        }
        impl Eq for Node {}
        impl Ord for Node {
            fn cmp(&self, other: &Self) -> Ordering {
                other.f.total_cmp(&self.f).then_with(|| other.u.cmp(&self.u))
            }
        }
        impl PartialOrd for Node {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let gi = (g / self.ny) as isize;
        let gj = (g % self.ny) as isize;
        let heur = |u: usize| -> f64 {
            let ui = (u / self.ny) as isize;
            let uj = (u % self.ny) as isize;
            let dx = (ui - gi).abs() as f64;
            let dy = (uj - gj).abs() as f64;
            (dx + dy) + (SQRT2 - 2.0) * dx.min(dy)
        };

        let mut gscore: HashMap<usize, f64> = HashMap::new();
        let mut came: HashMap<usize, usize> = HashMap::new();
        let mut closed: HashSet<usize> = HashSet::new();
        let mut heap = BinaryHeap::new();
        gscore.insert(s, 0.0);
        heap.push(Node { f: heur(s), g: 0.0, u: s });

        let dirs = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, SQRT2),
            (1, -1, SQRT2),
            (-1, 1, SQRT2),
            (-1, -1, SQRT2),
        ];

        while let Some(Node { g: gu, u, .. }) = heap.pop() {
            if u == g {
                let mut path = vec![u];
                let mut cur = u;
                while let Some(&p) = came.get(&cur) {
                    path.push(p);
                    cur = p;
                }
                path.reverse();
                return Some(path);
            }
            if !closed.insert(u) {
                continue;
            }
            let ui = (u / self.ny) as isize;
            let uj = (u % self.ny) as isize;
            for (di, dj, cost) in dirs {
                let vi = ui + di;
                let vj = uj + dj;
                if vi < 0 || vi >= self.nx as isize || vj < 0 || vj >= self.ny as isize {
                    continue;
                }
                let v = (vi as usize) * self.ny + (vj as usize);
                if self.blocked_flat[v] || closed.contains(&v) {
                    continue;
                }
                if di != 0 && dj != 0 {
                    let c1 = ((ui + di) as usize) * self.ny + (uj as usize);
                    let c2 = (ui as usize) * self.ny + ((uj + dj) as usize);
                    if self.blocked_flat[c1] || self.blocked_flat[c2] {
                        continue;
                    }
                }
                let ng = gu + cost;
                if ng < gscore.get(&v).copied().unwrap_or(f64::INFINITY) {
                    gscore.insert(v, ng);
                    came.insert(v, u);
                    heap.push(Node {
                        f: ng + heur(v),
                        g: ng,
                        u: v,
                    });
                }
            }
        }
        None
    }

    fn string_pull(&self, start: [f64; 2], pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        let mut anchor = start;
        let mut i = 0usize;
        let n = pts.len();
        while i < n {
            let mut j = i;
            while j + 1 < n && self.segment_walkable(anchor, pts[j + 1], true) {
                j += 1;
            }
            out.push(pts[j]);
            anchor = pts[j];
            i = j + 1;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct NavNpcState {
    goal_key: Option<(i32, i32)>,
    goal: Option<[f64; 2]>,
    path: Vec<[f64; 2]>,
    idx: usize,
    planned_tick: i64,
    grid_version: u64,
    v_prev: [f64; 2],
    facing_prev: Option<f64>,
    hist: VecDeque<[f64; 2]>,
    detour_until: i64,
    detour_dir: [f64; 2],
    unreachable_until: i64,
}

impl NavNpcState {
    fn new(v: [f64; 2], facing: f64) -> Self {
        Self {
            goal_key: None,
            goal: None,
            path: Vec::new(),
            idx: 0,
            planned_tick: -999,
            grid_version: u64::MAX,
            v_prev: v,
            facing_prev: Some(facing),
            hist: VecDeque::with_capacity(16),
            detour_until: -1,
            detour_dir: [0.0, 0.0],
            unreachable_until: -1,
        }
    }
}

pub struct NavAssist {
    pub nav: HarborNavGrid,
    states: HashMap<String, NavNpcState>,
    pub player_space_mult: HashMap<String, f64>,
    pub engaged_npcs: HashMap<String, [f64; 2]>,
}

impl NavAssist {
    const LOOKAHEAD_M: f64 = 1.2;
    const WALL_ZONE_M: f64 = 0.55;
    const CROWD_RADIUS_M: f64 = 1.35;
    const MIN_SEP_M: f64 = 0.85;
    const TAU_S: f64 = 0.45;
    const ALPHA: f64 = 0.45;
    const REPLAN_TICKS: i64 = 20;
    const STUCK_WINDOW: usize = 15;
    const STUCK_DISP_M: f64 = 0.06;
    const DETOUR_TICKS: i64 = 12;

    pub fn new(nav: HarborNavGrid) -> Self {
        Self {
            nav,
            states: HashMap::new(),
            player_space_mult: HashMap::new(),
            engaged_npcs: HashMap::new(),
        }
    }

    pub fn invalidate_paths(&mut self, npc_id: Option<&str>) {
        match npc_id {
            Some(nid) => {
                if let Some(st) = self.states.get_mut(nid) {
                    st.path.clear();
                    st.goal_key = None;
                    st.unreachable_until = -1;
                }
            }
            None => {
                for st in self.states.values_mut() {
                    st.path.clear();
                    st.goal_key = None;
                    st.unreachable_until = -1;
                }
            }
        }
    }

    pub fn assist_one(
        &mut self,
        agent: &NpcAgent,
        act: MotorAction,
        world: &World,
        budget: &mut i32,
    ) -> MotorAction {
        let nid = &agent.npc_id;
        let Some(body) = world.bodies.get(nid) else {
            return act;
        };
        if !body.active {
            return act;
        }
        let pos = body.pos();
        let tick = world.tick;
        let max_speed = body.max_speed;
        let crisis = act.misc_action == "dodge" || act.interrupt_prob > 0.7;
        let s1v = [act.vx, act.vy];
        let s1_speed = s1v[0].hypot(s1v[1]);

        let st = self
            .states
            .entry(nid.clone())
            .or_insert_with(|| NavNpcState::new(body.vel(), body.facing));
        if s1_speed > 0.4 && !crisis {
            if st.hist.len() >= Self::STUCK_WINDOW {
                st.hist.pop_front();
            }
            st.hist.push_back(pos);
        } else {
            st.hist.clear();
        }

        if crisis {
            let (vx, vy) = wall_slide(&self.nav, pos, s1v, false);
            st.v_prev = [vx, vy];
            st.facing_prev = Some(act.facing_rad);
            st.hist.clear();
            return MotorAction { vx, vy, ..act };
        }

        // Conversation hold
        let intent_esc = agent
            .current_intent
            .as_ref()
            .map(|i| i.escalation as i32)
            .unwrap_or(0);
        if let Some(&face_pos) = self.engaged_npcs.get(nid) {
            if intent_esc < 3 && (act.misc_action == "none" || act.misc_action.is_empty()) {
                st.hist.clear();
                let mut vx = st.v_prev[0] * 0.45;
                let mut vy = st.v_prev[1] * 0.45;
                if vx.hypot(vy) < 0.04 {
                    vx = 0.0;
                    vy = 0.0;
                }
                for (oid, ob) in &world.bodies {
                    if oid == nid || !ob.active {
                        continue;
                    }
                    let rx = ob.x - pos[0];
                    let ry = ob.y - pos[1];
                    let d = rx.hypot(ry);
                    if d > 1e-4 && d < 0.56 {
                        let push = 0.7 * (0.56 - d) / 0.56;
                        vx -= (rx / d) * push;
                        vy -= (ry / d) * push;
                    }
                }
                let (vx, vy) = wall_slide(&self.nav, pos, [vx, vy], true);
                st.v_prev = [vx, vy];
                let dxf = face_pos[0] - pos[0];
                let dyf = face_pos[1] - pos[1];
                let ft = if dxf * dxf + dyf * dyf > 1e-4 {
                    dyf.atan2(dxf)
                } else {
                    body.facing
                };
                let prev_f = st.facing_prev.unwrap_or(body.facing);
                let facing = lerp_angle(prev_f, ft, 0.30);
                st.facing_prev = Some(facing);
                return MotorAction {
                    vx,
                    vy,
                    facing_rad: facing,
                    ..act
                };
            }
        }

        let mut v = s1v;
        let moving = s1_speed > 0.15;
        let mut routed = false;

        if moving {
            let (goal_opt, wander_r) = if let Some(tp) = agent.activity.target_pos {
                (Some(tp), agent.activity.wander_radius)
            } else if let Some(tp) = agent.current_intent.as_ref().and_then(|i| i.target_pos) {
                (Some(tp), 0.0)
            } else {
                (None, 0.0)
            };
            if let Some(goal) = goal_opt {
                let dg = (goal[0] - pos[0]).hypot(goal[1] - pos[1]);
                if dg > (wander_r + 0.4).max(0.3) {
                    let dirx = s1v[0] / s1_speed;
                    let diry = s1v[1] / s1_speed;
                    let look = [pos[0] + dirx * Self::LOOKAHEAD_M, pos[1] + diry * Self::LOOKAHEAD_M];
                    let goal_w = self.nav.nearest_walkable(goal);
                    let blocked = !self.nav.segment_walkable(pos, goal_w, true)
                        || !self.nav.segment_walkable(pos, look, true);
                    if blocked {
                        if let Some(wp) = next_waypoint(&self.nav, st, pos, goal, tick, budget) {
                            let wx = wp[0] - pos[0];
                            let wy = wp[1] - pos[1];
                            let wl = wx.hypot(wy);
                            if wl > 1e-3 {
                                let ux = wx / wl;
                                let uy = wy / wl;
                                let gdx = (goal[0] - pos[0]) / dg;
                                let gdy = (goal[1] - pos[1]) / dg;
                                if ux * dirx + uy * diry > 0.3 || gdx * dirx + gdy * diry > 0.3 {
                                    let mut spd = s1_speed;
                                    if wl < 0.6 && st.idx + 1 >= st.path.len() {
                                        spd *= (wl / 0.6).max(0.35);
                                    }
                                    v = [ux * spd, uy * spd];
                                    routed = true;
                                }
                            }
                        }
                    }
                    if !routed
                        && !self.nav.walkable(goal)
                        && (goal_w[0] - pos[0]).hypot(goal_w[1] - pos[1]) < 0.3
                    {
                        v = [0.0, 0.0];
                    }
                }
            }
            let vl = v[0].hypot(v[1]);
            if !routed && vl > 0.15 {
                let dirx = v[0] / vl;
                let diry = v[1] / vl;
                let look = [pos[0] + dirx * Self::LOOKAHEAD_M, pos[1] + diry * Self::LOOKAHEAD_M];
                if !self.nav.segment_walkable(pos, look, true) {
                    let proj = [
                        (pos[0] + dirx * 4.0).clamp(0.4, self.nav.width - 0.4),
                        (pos[1] + diry * 4.0).clamp(0.4, self.nav.height - 0.4),
                    ];
                    let target = self.nav.nearest_walkable(proj);
                    if let Some(wp) = next_waypoint(&self.nav, st, pos, target, tick, budget) {
                        let wx = wp[0] - pos[0];
                        let wy = wp[1] - pos[1];
                        let wl = wx.hypot(wy);
                        if wl > 0.05 && (wx * dirx + wy * diry) / wl > -0.2 {
                            v = [(wx / wl) * vl, (wy / wl) * vl];
                        } else {
                            v = deflect(&self.nav, pos, v);
                        }
                    } else {
                        v = deflect(&self.nav, pos, v);
                    }
                }
            }
        }

        // Predictive crowd separation
        let p_mult = self.player_space_mult.get(nid).copied().unwrap_or(1.0);
        v = separation(world, nid, pos, v, moving, p_mult);

        // Anti-stuck detour
        if st.hist.len() >= Self::STUCK_WINDOW && tick >= st.detour_until {
            let old = st.hist[0];
            if (pos[0] - old[0]).hypot(pos[1] - old[1]) < Self::STUCK_DISP_M {
                st.path.clear();
                st.goal_key = None;
                st.unreachable_until = -1;
                let d = if v[0].hypot(v[1]) > 0.1 { v } else { s1v };
                let dl = d[0].hypot(d[1]).max(1.0);
                let left = [-d[1] / dl, d[0] / dl];
                let right = [d[1] / dl, -d[0] / dl];
                let cl = self.nav.ray_free(pos, left, 1.5);
                let cr = self.nav.ray_free(pos, right, 1.5);
                st.detour_dir = if cr >= cl { right } else { left };
                st.detour_until = tick + Self::DETOUR_TICKS;
                st.hist.clear();
            }
        }
        if tick < st.detour_until {
            let k = (0.6 * s1_speed).max(0.8);
            v = [
                v[0] * 0.5 + st.detour_dir[0] * k,
                v[1] * 0.5 + st.detour_dir[1] * k,
            ];
        }

        // Final wall slide
        let (mut vx, mut vy) = wall_slide(&self.nav, pos, v, !moving);
        let sp = vx.hypot(vy);
        let cap = if moving { max_speed } else { max_speed.min(1.0) };
        if sp > cap && sp > 1e-9 {
            vx *= cap / sp;
            vy *= cap / sp;
        }

        // Low-pass smoothing
        let a = Self::ALPHA;
        vx = st.v_prev[0] + (vx - st.v_prev[0]) * a;
        vy = st.v_prev[1] + (vy - st.v_prev[1]) * a;
        if vx.hypot(vy) < 0.02 && !moving {
            vx = 0.0;
            vy = 0.0;
        }
        st.v_prev = [vx, vy];

        let mut facing_target = act.facing_rad;
        if moving && vx.hypot(vy) > 0.2 {
            let s1_dir = s1v[1].atan2(s1v[0]);
            if wrap_angle(act.facing_rad - s1_dir).abs() < 0.6 {
                facing_target = vy.atan2(vx);
            }
        }
        let prev_f = st.facing_prev.unwrap_or(body.facing);
        let facing = lerp_angle(prev_f, facing_target, a);
        st.facing_prev = Some(facing);

        MotorAction {
            vx,
            vy,
            facing_rad: facing,
            ..act
        }
    }
}

fn next_waypoint(
    nav: &HarborNavGrid,
    st: &mut NavNpcState,
    pos: [f64; 2],
    goal: [f64; 2],
    tick: i64,
    budget: &mut i32,
) -> Option<[f64; 2]> {
    let key = ((goal[0] * 2.0).round() as i32, (goal[1] * 2.0).round() as i32);
    let mut need = st.path.is_empty()
        || st.grid_version != nav.version
        || st.goal.is_none_or(|g| (goal[0] - g[0]).hypot(goal[1] - g[1]) > 0.5)
        || tick - st.planned_tick >= NavAssist::REPLAN_TICKS;
    if need && tick < st.unreachable_until && st.goal_key == Some(key) && st.grid_version == nav.version {
        return None;
    }
    if need && *budget <= 0 {
        if !st.path.is_empty() && st.grid_version == nav.version {
            need = false;
        } else {
            return None;
        }
    }
    if need {
        *budget -= 1;
        st.path = nav.find_path(pos, goal);
        st.idx = 0;
        st.goal = Some(goal);
        st.goal_key = Some(key);
        st.planned_tick = tick;
        st.grid_version = nav.version;
        if st.path.is_empty() {
            st.unreachable_until = tick + NavAssist::REPLAN_TICKS;
            return None;
        }
    }
    while st.idx + 1 < st.path.len() {
        let wp = st.path[st.idx];
        if (wp[0] - pos[0]).hypot(wp[1] - pos[1]) < 0.35
            || nav.segment_walkable(pos, st.path[st.idx + 1], true)
        {
            st.idx += 1;
        } else {
            break;
        }
    }
    st.path.get(st.idx).copied()
}

fn wall_slide(nav: &HarborNavGrid, pos: [f64; 2], v: [f64; 2], in_place: bool) -> (f64, f64) {
    let mut vx = v[0];
    let mut vy = v[1];
    let zone = NavAssist::WALL_ZONE_M;
    let clear = nav.clearance;
    for (_, b) in &nav.boxes {
        if pos[0] < b[0] - zone || pos[0] > b[2] + zone || pos[1] < b[1] - zone || pos[1] > b[3] + zone {
            continue;
        }
        let (d, [nx, ny]) = box_normal(pos, *b);
        if d >= zone {
            continue;
        }
        let vn = vx * nx + vy * ny;
        if vn < 0.0 {
            let mut tx = vx - vn * nx;
            let mut ty = vy - vn * ny;
            let tl = tx.hypot(ty);
            if tl > 1e-3 {
                let k = 0.6 * (-vn) * (1.0 - d / zone).max(0.0);
                tx += (tx / tl) * k;
                ty += (ty / tl) * k;
            }
            vx = tx;
            vy = ty;
        }
        if d < clear {
            let push = (0.9 * (clear - d) / clear + if in_place { 0.0 } else { 0.1 }).min(0.7);
            vx += nx * push;
            vy += ny * push;
        }
    }
    (vx, vy)
}

fn separation(world: &World, nid: &str, pos: [f64; 2], v: [f64; 2], moving: bool, p_mult: f64) -> [f64; 2] {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let speed = v[0].hypot(v[1]);
    let (hx, hy) = if speed > 0.2 { (v[0] / speed, v[1] / speed) } else { (0.0, 0.0) };
    let r = NavAssist::CROWD_RADIUS_M;
    let tau = NavAssist::TAU_S;
    for (oid, ob) in &world.bodies {
        if oid == nid || !ob.active {
            continue;
        }
        let mut rx = ob.x - pos[0];
        let mut ry = ob.y - pos[1];
        let rvx = ob.vx - v[0];
        let rvy = ob.vy - v[1];
        let rv2 = rvx * rvx + rvy * rvy;
        let reach = r + if moving { rv2.sqrt() * tau } else { 0.0 };
        if rx.abs() > reach || ry.abs() > reach {
            continue;
        }
        let mut d = rx.hypot(ry);
        if d > reach {
            continue;
        }
        if d < 1e-6 {
            rx = 1e-3;
            ry = 0.0;
            d = 1e-3;
        }
        let ux = rx / d;
        let uy = ry / d;
        let min_sep = if oid == "player" { NavAssist::MIN_SEP_M * p_mult } else { NavAssist::MIN_SEP_M };
        let sep_zone = if moving { min_sep } else { min_sep.min(0.72) };
        if d < sep_zone.min(r) {
            let k = (if moving { 1.1 } else { 0.7 }) * (sep_zone - d) / sep_zone;
            sx -= ux * k;
            sy -= uy * k;
        }
        if !moving || rv2 < 0.01 {
            continue;
        }
        if rx * rvx + ry * rvy >= 0.0 {
            continue;
        }
        let tc = (-(rx * rvx + ry * rvy) / rv2).min(tau);
        let cx = rx + rvx * tc;
        let cy = ry + rvy * tc;
        if cx.hypot(cy) >= min_sep {
            continue;
        }
        let rvl = rv2.sqrt();
        let lx = -rvy / rvl;
        let ly = rvx / rvl;
        let side = cx * lx + cy * ly;
        let (px, py) = if side.abs() < 0.08 && speed > 0.2 {
            (hy, -hx)
        } else {
            let sgn = if side > 0.0 { 1.0 } else { -1.0 };
            (-lx * sgn, -ly * sgn)
        };
        let share = if oid != "player" && ob.vx.hypot(ob.vy) > 0.2 { 0.5 } else { 1.0 };
        let need = min_sep - side.abs();
        let k = (share * need / tc.max(0.15)).min(1.2);
        sx += px * k;
        sy += py * k;
    }
    let sl = sx.hypot(sy);
    let cap = if moving { 1.6 } else { 0.8 };
    if sl > cap {
        sx *= cap / sl;
        sy *= cap / sl;
    }
    [v[0] + sx, v[1] + sy]
}

fn deflect(nav: &HarborNavGrid, pos: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    let sp = v[0].hypot(v[1]);
    let base = v[1].atan2(v[0]);
    let look = (sp * 0.6).max(0.5).min(NavAssist::LOOKAHEAD_M);
    for step in [0.26, 0.52, 0.79, 1.05, 1.31, 1.57] {
        for sgn in [-1.0, 1.0] {
            let ang = base + sgn * step;
            let dx = ang.cos();
            let dy = ang.sin();
            if nav.segment_walkable(pos, [pos[0] + dx * look, pos[1] + dy * look], true) {
                return [dx * sp, dy * sp];
            }
        }
    }
    v
}

pub fn player_slide_velocity(pos: [f64; 2], v: [f64; 2], boxes: &[(String, [f64; 4])], radius: f64) -> [f64; 2] {
    let mut vx = v[0];
    let mut vy = v[1];
    for (_, b) in boxes {
        if pos[0] < b[0] - radius - 0.1
            || pos[0] > b[2] + radius + 0.1
            || pos[1] < b[1] - radius - 0.1
            || pos[1] > b[3] + radius + 0.1
        {
            continue;
        }
        let (d, [nx, ny]) = box_normal(pos, *b);
        if d > radius + 0.06 {
            continue;
        }
        let vn = vx * nx + vy * ny;
        if vn < 0.0 {
            vx -= vn * nx;
            vy -= vn * ny;
        }
    }
    [vx, vy]
}
