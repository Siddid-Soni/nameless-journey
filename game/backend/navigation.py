"""Harbor navigation + motor-assist layer for SALTMERE: CURFEW BELL.

Two pieces live here:

* :class:`HarborNavGrid` -- a 0.25 m occupancy raster over the 20x20 m wharf with every blocking
  obstacle inflated by a body clearance, octile A* with nearest-walkable fallback, and line-of-sight
  string-pulling so routes are straight segments around corners rather than stair-steps.
* :class:`NavAssistedSystem1Proxy` -- wraps the real System 1 policy (ONNX Bridge V3 or the human-prior
  policy).  System 1 ALWAYS runs first; this layer only post-processes its kinematic command: routing
  around obstacles at System 1's commanded speed, sliding along walls instead of grinding into them,
  predictive crowd separation with a right-hand passing rule, low-pass smoothing and anti-stuck detours.
  ``misc_action``, ``interrupt_triggered`` and every crisis / dodge reflex are passed through untouched,
  and dodge / high-urgency interrupt ticks bypass all smoothing so the 33 ms reflex stays sharp.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from npc_bench.interfaces import BaseSystem1Policy, System1Observation
from npc_bench.types import MotorAction

Vec2 = tuple[float, float]
Box = tuple[float, float, float, float]

SQRT2 = math.sqrt(2.0)
BODY_RADIUS = 0.35
NAV_CLEARANCE = 0.42           # body radius 0.35 + 0.07 margin
NAV_CELL = 0.25


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _lerp_angle(cur: float, target: float, alpha: float) -> float:
    return _wrap(cur + _wrap(target - cur) * alpha)


def _closest_on_box(p: Vec2, b: Box) -> Vec2:
    return (min(max(p[0], b[0]), b[2]), min(max(p[1], b[1]), b[3]))


def box_signed_distance(p: Vec2, b: Box) -> float:
    """Distance from ``p`` to the box surface; negative when ``p`` is inside the box."""
    cx, cy = _closest_on_box(p, b)
    d = math.hypot(p[0] - cx, p[1] - cy)
    if d > 0.0:
        return d
    return -min(p[0] - b[0], b[2] - p[0], p[1] - b[1], b[3] - p[1])


def _box_normal(p: Vec2, b: Box) -> tuple[float, Vec2]:
    """(signed distance, outward unit normal) from box ``b`` toward ``p``."""
    cx, cy = _closest_on_box(p, b)
    dx, dy = p[0] - cx, p[1] - cy
    d = math.hypot(dx, dy)
    if d > 1e-9:
        return d, (dx / d, dy / d)
    pens = ((p[0] - b[0], (-1.0, 0.0)), (b[2] - p[0], (1.0, 0.0)),
            (p[1] - b[1], (0.0, -1.0)), (b[3] - p[1], (0.0, 1.0)))
    pen, n = min(pens, key=lambda q: q[0])
    return -pen, n


def blocking_boxes(world: Any) -> list[tuple[str, Box]]:
    return [(o.obstacle_id, o.box) for o in world.obstacles.values() if o.blocks_movement]


# ==========================================================================
# Occupancy grid + A*
# ==========================================================================
class HarborNavGrid:
    """0.25 m inflated occupancy grid with octile A* and string-pulled smooth paths."""

    def __init__(self, width: float = 20.0, height: float = 20.0, *, cell: float = NAV_CELL,
                 clearance: float = NAV_CLEARANCE, edge_margin: float = 0.32) -> None:
        self.width = float(width)
        self.height = float(height)
        self.cell = float(cell)
        self.clearance = float(clearance)
        self.edge_margin = float(edge_margin)
        self.nx = int(math.ceil(self.width / self.cell))
        self.ny = int(math.ceil(self.height / self.cell))
        self.version = 0
        self.boxes: list[tuple[str, Box]] = []
        self.blocked = np.zeros((self.nx, self.ny), dtype=bool)
        self._blocked_flat: list[bool] = [False] * (self.nx * self.ny)
        self._free_centers = np.zeros((0, 2))
        self._free_flat = np.zeros(0, dtype=np.int64)
        self.plans = 0

    # ------------------------------------------------------------ build
    def rebuild(self, world: Any = None, boxes: Optional[Iterable[tuple[str, Box]]] = None) -> None:
        """Re-rasterize from ``world`` (blocks_movement obstacles) or an explicit box list."""
        if world is not None:
            self.width, self.height = float(world.width), float(world.height)
            self.nx = int(math.ceil(self.width / self.cell))
            self.ny = int(math.ceil(self.height / self.cell))
            self.boxes = blocking_boxes(world)
        elif boxes is not None:
            self.boxes = list(boxes)
        xs = (np.arange(self.nx) + 0.5) * self.cell
        ys = (np.arange(self.ny) + 0.5) * self.cell
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        blocked = np.zeros((self.nx, self.ny), dtype=bool)
        c2 = self.clearance * self.clearance
        for _bid, (x0, y0, x1, y1) in self.boxes:
            dx = np.maximum(np.maximum(x0 - gx, 0.0), gx - x1)
            dy = np.maximum(np.maximum(y0 - gy, 0.0), gy - y1)
            blocked |= (dx * dx + dy * dy) < c2          # rounded-corner (Minkowski) inflation
        m = self.edge_margin
        blocked |= (gx < m) | (gx > self.width - m) | (gy < m) | (gy > self.height - m)
        self.blocked = blocked
        self._blocked_flat = blocked.ravel().tolist()
        free = np.flatnonzero(~blocked.ravel())
        self._free_flat = free
        fi, fj = np.divmod(free, self.ny)
        self._free_centers = np.stack(((fi + 0.5) * self.cell, (fj + 0.5) * self.cell), axis=1)
        self.version += 1

    # ------------------------------------------------------------ queries
    def _flat(self, p: Vec2) -> int:
        i = min(max(int(p[0] / self.cell), 0), self.nx - 1)
        j = min(max(int(p[1] / self.cell), 0), self.ny - 1)
        return i * self.ny + j

    def _center(self, flat: int) -> Vec2:
        i, j = divmod(flat, self.ny)
        return ((i + 0.5) * self.cell, (j + 0.5) * self.cell)

    def walkable(self, p: Vec2) -> bool:
        if not (0.0 <= p[0] < self.width and 0.0 <= p[1] < self.height):
            return False
        return not self._blocked_flat[self._flat(p)]

    def clearance_at(self, p: Vec2) -> float:
        """Signed distance from ``p`` to the nearest blocking box (inf when none)."""
        best = math.inf
        for _bid, b in self.boxes:
            d = box_signed_distance(p, b)
            if d < best:
                best = d
        return best

    def segment_walkable(self, p0: Vec2, p1: Vec2, *, allow_start_blocked: bool = True) -> bool:
        """True when every 1/2-cell sample along p0->p1 is walkable.

        With ``allow_start_blocked`` the leading run of blocked samples (an NPC already standing inside
        the inflated margin) is ignored, so moving *out* of the margin is never reported as blocked.
        """
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        n = max(1, int(dist / (self.cell * 0.5)) + 1)
        bf = self._blocked_flat
        cell, ny, nxm, nym = self.cell, self.ny, self.nx - 1, self.ny - 1
        leading = allow_start_blocked
        for k in range(n + 1):
            f = k / n
            x, y = p0[0] + dx * f, p0[1] + dy * f
            if not (0.0 <= x < self.width and 0.0 <= y < self.height):
                return False
            i = min(max(int(x / cell), 0), nxm)
            j = min(max(int(y / cell), 0), nym)
            if bf[i * ny + j]:
                if leading:
                    continue
                return False
            leading = False
        return True

    def nearest_walkable(self, pos: Vec2) -> Vec2:
        """``pos`` itself if walkable, else the centre of the closest free cell."""
        if self.walkable(pos):
            return (float(pos[0]), float(pos[1]))
        if self._free_centers.shape[0] == 0:
            return (float(pos[0]), float(pos[1]))
        d2 = (self._free_centers[:, 0] - pos[0]) ** 2 + (self._free_centers[:, 1] - pos[1]) ** 2
        k = int(np.argmin(d2))
        return (float(self._free_centers[k, 0]), float(self._free_centers[k, 1]))

    def ray_free(self, p: Vec2, direction: Vec2, max_dist: float) -> float:
        step = self.cell * 0.5
        d = step
        while d <= max_dist:
            q = (p[0] + direction[0] * d, p[1] + direction[1] * d)
            if not self.walkable(q):
                return d - step
            d += step
        return max_dist

    # ------------------------------------------------------------ planning
    def _astar(self, s: int, g: int) -> Optional[list[int]]:
        bf = self._blocked_flat
        ny, nx = self.ny, self.nx
        gi, gj = divmod(g, ny)
        INF = math.inf
        gscore: dict[int, float] = {s: 0.0}
        came: dict[int, int] = {}
        closed: set[int] = set()

        def h(u: int) -> float:
            ui, uj = divmod(u, ny)
            ddx, ddy = abs(ui - gi), abs(uj - gj)
            return (ddx + ddy) + (SQRT2 - 2.0) * min(ddx, ddy)

        heap: list[tuple[float, float, int]] = [(h(s), 0.0, s)]
        while heap:
            _f, gu, u = heapq.heappop(heap)
            if u == g:
                path = [u]
                while u in came:
                    u = came[u]
                    path.append(u)
                path.reverse()
                return path
            if u in closed:
                continue
            closed.add(u)
            ui, uj = divmod(u, ny)
            for di, dj, cost in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                                 (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)):
                vi, vj = ui + di, uj + dj
                if not (0 <= vi < nx and 0 <= vj < ny):
                    continue
                v = vi * ny + vj
                if bf[v] or v in closed:
                    continue
                if di and dj and (bf[(ui + di) * ny + uj] or bf[ui * ny + uj + dj]):
                    continue                                  # never cut a blocked corner
                ng = gu + cost
                if ng < gscore.get(v, INF):
                    gscore[v] = ng
                    came[v] = u
                    heapq.heappush(heap, (ng + h(v), ng, v))
        return None

    def find_path(self, start: Vec2, goal: Vec2) -> list[Vec2]:
        """Smooth string-pulled waypoints from ``start`` to ``goal`` (start excluded).

        Start / goal inside an inflated cell snap to the nearest walkable point.  Returns ``[]`` when the
        goal is unreachable (e.g. inside the Bonded Grain Shed while its gate is shut).
        """
        self.plans += 1
        s_pt = self.nearest_walkable(start)
        g_pt = self.nearest_walkable(goal)
        if self.segment_walkable(start, g_pt):
            return [g_pt]
        s, g = self._flat(s_pt), self._flat(g_pt)
        if s == g:
            return [g_pt]
        cells = self._astar(s, g)
        if cells is None:
            return []
        pts: list[Vec2] = [self._center(c) for c in cells[1:-1]] + [g_pt]
        return self._string_pull((float(start[0]), float(start[1])), pts)

    def _string_pull(self, start: Vec2, pts: Sequence[Vec2]) -> list[Vec2]:
        out: list[Vec2] = []
        anchor = start
        i = 0
        n = len(pts)
        while i < n:
            j = i
            # Greedy forward: extend while the anchor still sees the next point.
            while j + 1 < n and self.segment_walkable(anchor, pts[j + 1]):
                j += 1
            out.append(pts[j])
            anchor = pts[j]
            i = j + 1
        return out


# ==========================================================================
# Motor-assist proxy around the real System 1
# ==========================================================================
@dataclass
class _NavState:
    goal_key: Optional[tuple[float, float]] = None
    goal: Optional[Vec2] = None
    path: list[Vec2] = field(default_factory=list)
    idx: int = 0
    planned_tick: int = -999
    grid_version: int = -1
    v_prev: Vec2 = (0.0, 0.0)
    facing_prev: Optional[float] = None
    hist: deque = field(default_factory=lambda: deque(maxlen=15))
    detour_until: int = -1
    detour_dir: Vec2 = (0.0, 0.0)
    unreachable_until: int = -1


class NavAssistedSystem1Proxy(BaseSystem1Policy):
    """Obstacle-aware routing, wall sliding and crowd separation layered ON TOP of real System 1.

    ``inner.step_batch`` is always called first; only ``vx/vy/facing_rad`` are adjusted, and never on a
    dodge / high-urgency interrupt tick.
    """

    LOOKAHEAD_M = 1.2
    WALL_ZONE_M = 0.55
    CROWD_RADIUS_M = 1.35
    MIN_SEP_M = 0.85
    TAU_S = 0.45
    ALPHA = 0.45
    REPLAN_TICKS = 20
    STUCK_WINDOW = 15
    STUCK_DISP_M = 0.06
    DETOUR_TICKS = 12
    MAX_PLANS_PER_TICK = 4

    def __init__(self, inner: BaseSystem1Policy, nav: Optional[HarborNavGrid] = None, *,
                 player_id: str = "player") -> None:
        # Deliberately not calling BaseSystem1Policy.__init__: no unbounded timing list on a 30 Hz loop.
        self.inner = inner
        self.nav = nav or HarborNavGrid()
        self.player_id = player_id
        self.world: Any = None
        self.enabled = True
        self.states: dict[str, _NavState] = {}
        self.player_space_mult: dict[str, float] = {}
        # Active conversation holds (npc_id -> world pos to face): plants the NPC in place and tracks Kael's position.
        self.engaged_npcs: dict[str, Vec2] = {}
        self.last_batch_ms = 0.0
        self.nav_ms_ema = 0.0
        self.stats = {"routed": 0, "slid": 0, "separated": 0, "detours": 0, "bypassed": 0}

    # ------------------------------------------------------------ plumbing
    def __getattr__(self, name: str) -> Any:
        # Transparent pass-through (backend_label, ms_ema, ...) to the wrapped System 1.
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def bind(self, world: Any, *, rebuild: bool = True) -> None:
        self.world = world
        self.states.clear()
        if rebuild:
            self.nav.rebuild(world)

    def invalidate_paths(self, npc_id: Optional[str] = None) -> None:
        targets = [npc_id] if npc_id is not None else list(self.states)
        for nid in targets:
            st = self.states.get(nid)
            if st is not None:
                st.path = []
                st.goal_key = None
                st.unreachable_until = -1

    def set_player_space_mult(self, npc_id: str, mult: float) -> None:
        self.player_space_mult[npc_id] = max(1.0, min(2.0, float(mult)))

    def push_latent(self, npc_id: str, h_t: Any, tick: int) -> None:
        fn = getattr(self.inner, "push_latent", None)
        if callable(fn):
            fn(npc_id, h_t, tick)

    def reset(self) -> None:
        self.states.clear()
        self.engaged_npcs.clear()
        fn = getattr(self.inner, "reset", None)
        if callable(fn):
            fn()

    def step(self, observation: System1Observation) -> MotorAction:
        return self.step_batch([observation])[0]

    def step_batch(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        actions = list(self.inner.step_batch(observations))          # real System 1 ALWAYS runs first
        if not self.enabled or self.world is None:
            return actions
        import time as _time
        t0 = _time.perf_counter()
        budget = [self.MAX_PLANS_PER_TICK]
        out: list[MotorAction] = []
        for obs, act in zip(observations, actions):
            try:
                out.append(self._assist(obs, act, budget))
            except Exception:
                out.append(act)                                       # never let the assist layer break S1
        ms = (_time.perf_counter() - t0) * 1000.0
        self.last_batch_ms = ms
        self.nav_ms_ema = ms if self.nav_ms_ema == 0.0 else 0.9 * self.nav_ms_ema + 0.1 * ms
        return out

    # ------------------------------------------------------------ per-NPC assist
    @staticmethod
    def _interrupt_prob(act: MotorAction) -> float:
        p = getattr(act, "interrupt_prob", None)
        if p is not None:
            try:
                return float(p)
            except (TypeError, ValueError):
                return 0.0
        iv = act.interrupt_triggered
        return float(iv.urgency) if iv is not None else 0.0

    @staticmethod
    def _goal_of(obs: System1Observation) -> tuple[Optional[Vec2], float]:
        act = obs.activity
        if act is not None and act.target_pos is not None:
            return (float(act.target_pos[0]), float(act.target_pos[1])), float(act.wander_radius or 0.0)
        it = obs.intent
        if it is not None and it.target_pos is not None:
            return (float(it.target_pos[0]), float(it.target_pos[1])), 0.0
        return None, 0.0

    def _next_waypoint(self, nid: str, st: _NavState, pos: Vec2, goal: Vec2, tick: int,
                       budget: list[int]) -> Optional[Vec2]:
        nav = self.nav
        key = (round(goal[0] * 2.0) / 2.0, round(goal[1] * 2.0) / 2.0)
        need = (
            not st.path
            or st.grid_version != nav.version
            or st.goal is None
            or math.hypot(goal[0] - st.goal[0], goal[1] - st.goal[1]) > 0.5
            or tick - st.planned_tick >= self.REPLAN_TICKS
        )
        if need and tick < st.unreachable_until and st.goal_key == key and st.grid_version == nav.version:
            return None
        if need:
            if budget[0] <= 0 and st.path and st.grid_version == nav.version:
                need = False                                          # keep the stale path one more tick
            elif budget[0] <= 0:
                return None
        if need:
            budget[0] -= 1
            st.path = nav.find_path(pos, goal)
            st.idx = 0
            st.goal = goal
            st.goal_key = key
            st.planned_tick = tick
            st.grid_version = nav.version
            if not st.path:
                st.unreachable_until = tick + self.REPLAN_TICKS
                return None
        path = st.path
        # Advance past reached waypoints, and skip ahead whenever the next-next one is directly visible.
        while st.idx < len(path) - 1:
            wp = path[st.idx]
            if math.hypot(wp[0] - pos[0], wp[1] - pos[1]) < 0.35 or nav.segment_walkable(pos, path[st.idx + 1]):
                st.idx += 1
            else:
                break
        return path[st.idx]

    def _wall_slide(self, pos: Vec2, v: Vec2, *, in_place: bool) -> tuple[Vec2, bool]:
        """Remove into-wall components, add a tangent slide + gentle outward push near solid boxes."""
        vx, vy = v
        touched = False
        zone = self.WALL_ZONE_M
        clear = self.nav.clearance
        for _bid, b in self.nav.boxes:
            # Cheap AABB reject before the exact distance.
            if pos[0] < b[0] - zone or pos[0] > b[2] + zone or pos[1] < b[1] - zone or pos[1] > b[3] + zone:
                continue
            d, (nx, ny) = _box_normal(pos, b)
            if d >= zone:
                continue
            touched = True
            vn = vx * nx + vy * ny
            if vn < 0.0:
                tx, ty = vx - vn * nx, vy - vn * ny
                tl = math.hypot(tx, ty)
                # Recover part of the lost speed along the wall so the NPC glides instead of stalling.
                if tl > 1e-3:
                    k = 0.6 * (-vn) * max(0.0, 1.0 - d / zone)
                    tx += tx / tl * k
                    ty += ty / tl * k
                vx, vy = tx, ty
            if d < clear:
                push = min(0.7, 0.9 * (clear - d) / clear + (0.0 if in_place else 0.1))
                vx += nx * push
                vy += ny * push
        return (vx, vy), touched

    def _separation(self, nid: str, pos: Vec2, v: Vec2, moving: bool) -> tuple[Vec2, bool]:
        """Static personal-space repulsion + predictive (0.45 s) lateral pass-by with a right-hand rule."""
        world = self.world
        sx = sy = 0.0
        hit = False
        speed = math.hypot(v[0], v[1])
        hx, hy = (v[0] / speed, v[1] / speed) if speed > 0.2 else (0.0, 0.0)
        R = self.CROWD_RADIUS_M
        tau = self.TAU_S
        for oid, ob in world.bodies.items():
            if oid == nid or not ob.active:
                continue
            rx, ry = ob.x - pos[0], ob.y - pos[1]
            rvx, rvy = ob.vx - v[0], ob.vy - v[1]
            rv2 = rvx * rvx + rvy * rvy
            # Scan the 1.35 m personal bubble, widened by how far the pair closes within the lookahead.
            reach = R + (math.sqrt(rv2) * tau if moving else 0.0)
            if abs(rx) > reach or abs(ry) > reach:
                continue
            d = math.hypot(rx, ry)
            if d > reach:
                continue
            if d < 1e-6:
                rx, ry, d = 1e-3, 0.0, 1e-3
            ux, uy = rx / d, ry / d
            min_sep = self.MIN_SEP_M
            if oid == self.player_id:
                min_sep *= self.player_space_mult.get(nid, 1.0)
            # (1) static personal-space separation (idle NPCs only resist near-contact crowding)
            sep_zone = min_sep if moving else min(min_sep, 0.72)
            if d < min(sep_zone, R):
                k = (1.1 if moving else 0.7) * (sep_zone - d) / sep_zone
                sx -= ux * k
                sy -= uy * k
                hit = True
            if not moving or rv2 < 0.01:
                continue
            # (2) predictive pass-by: closest approach of the pair within the 0.45 s horizon
            closing = rx * rvx + ry * rvy < 0.0
            if not closing:
                continue
            tc = min(tau, -(rx * rvx + ry * rvy) / rv2)
            cx, cy = rx + rvx * tc, ry + rvy * tc
            dc = math.hypot(cx, cy)
            if dc >= min_sep:
                continue
            rvl = math.sqrt(rv2)
            lx, ly = -rvy / rvl, rvx / rvl                 # unit lateral axis of the relative motion
            side = cx * lx + cy * ly                       # other's lateral offset at closest approach
            if abs(side) < 0.08 and speed > 0.2:
                # (3) dead head-on: everyone steps to their own RIGHT so the pair passes shoulder-to-shoulder.
                px, py = hy, -hx
            else:
                sgn = 1.0 if side > 0.0 else -1.0
                px, py = -lx * sgn, -ly * sgn
            # Lateral speed that closes the miss-distance deficit before closest approach; a moving NPC
            # reciprocates (takes half), the player or an idle body is treated as non-cooperative.
            reciprocal = oid != self.player_id and math.hypot(ob.vx, ob.vy) > 0.2
            share = 0.5 if reciprocal else 1.0
            need = min_sep - abs(side)
            k = min(1.2, share * need / max(tc, 0.15))
            sx += px * k
            sy += py * k
            hit = True
        sl = math.hypot(sx, sy)
        cap = 1.6 if moving else 0.8
        if sl > cap:
            sx, sy = sx * cap / sl, sy * cap / sl
        return (v[0] + sx, v[1] + sy), hit

    def _assist(self, obs: System1Observation, act: MotorAction, budget: list[int]) -> MotorAction:
        nid = obs.npc_id
        world = self.world
        body = world.bodies.get(nid)
        if body is None or not body.active:
            return act
        st = self.states.get(nid)
        if st is None:
            st = self.states[nid] = _NavState(v_prev=(body.vx, body.vy), facing_prev=body.facing)
        tick = int(obs.tick)
        pos = (body.x, body.y)

        crisis = act.misc_action == "dodge" or self._interrupt_prob(act) > 0.7
        s1v = (float(act.vx), float(act.vy))
        s1_speed = math.hypot(s1v[0], s1v[1])
        # Progress history only counts ticks where S1 genuinely asked to walk (> 0.4 m/s).
        if s1_speed > 0.4 and not crisis:
            st.hist.append(pos)
        else:
            st.hist.clear()
        max_speed = float(getattr(body, "max_speed", 3.6))
        nav = self.nav

        if crisis:
            # Razor-sharp reflex: keep S1's command verbatim, only refuse to drive into solid geometry.
            (vx, vy), _ = self._wall_slide(pos, s1v, in_place=False)
            st.v_prev = (vx, vy)
            st.facing_prev = act.facing_rad
            st.hist.clear()
            self.stats["bypassed"] += 1
            if (vx, vy) == s1v:
                return act
            return replace(act, vx=vx, vy=vy)

        # ---- (0) Conversation hold: an engaged NPC stops walking immediately and pivots smoothly to face Kael.
        # Genuine crisis / flee / combat actions bypass this via `crisis` or ACTIVE_CRISIS (3) / hostile misc action.
        face_pos = self.engaged_npcs.get(nid)
        intent_esc = int(obs.intent.escalation) if obs.intent is not None else 0
        if face_pos is not None and intent_esc < 3 and (act.misc_action in ("none", "", None)):
            st.hist.clear()
            pvx, pvy = st.v_prev
            vx, vy = pvx * 0.45, pvy * 0.45
            if math.hypot(vx, vy) < 0.04:
                vx, vy = 0.0, 0.0
            # Only resist physical body overlap (< 0.56 m), never shove the NPC away at normal talk distance.
            for oid, ob in world.bodies.items():
                if oid == nid or not ob.active:
                    continue
                rx, ry = ob.x - pos[0], ob.y - pos[1]
                d = math.hypot(rx, ry)
                if 1e-4 < d < 0.56:
                    push = 0.7 * (0.56 - d) / 0.56
                    vx -= (rx / d) * push
                    vy -= (ry / d) * push
            (vx, vy), _ = self._wall_slide(pos, (vx, vy), in_place=True)
            st.v_prev = (vx, vy)
            dx_f, dy_f = face_pos[0] - pos[0], face_pos[1] - pos[1]
            facing_target = math.atan2(dy_f, dx_f) if (dx_f * dx_f + dy_f * dy_f) > 1e-4 else body.facing
            prev_f = st.facing_prev if st.facing_prev is not None else body.facing
            facing = _lerp_angle(prev_f, facing_target, 0.30)
            st.facing_prev = facing
            return replace(act, vx=vx, vy=vy, facing_rad=facing)

        v = s1v
        moving = s1_speed > 0.15
        routed = False
        # ---- (a) obstacle-aware path routing toward S1's goal
        if moving:
            goal, wander_r = self._goal_of(obs)
            if goal is not None:
                dg = math.hypot(goal[0] - pos[0], goal[1] - pos[1])
                if dg > max(0.3, wander_r + 0.4):
                    dirx, diry = s1v[0] / s1_speed, s1v[1] / s1_speed
                    look = (pos[0] + dirx * self.LOOKAHEAD_M, pos[1] + diry * self.LOOKAHEAD_M)
                    goal_w = nav.nearest_walkable(goal)
                    blocked = (not nav.segment_walkable(pos, goal_w)) or (not nav.segment_walkable(pos, look))
                    if blocked:
                        wp = self._next_waypoint(nid, st, pos, goal, tick, budget)
                        if wp is not None:
                            wx, wy = wp[0] - pos[0], wp[1] - pos[1]
                            wl = math.hypot(wx, wy)
                            if wl > 1e-3:
                                ux, uy = wx / wl, wy / wl
                                # Only re-route when S1 is actually pursuing this goal (heading toward it or
                                # toward the route around the obstacle); otherwise S1 is doing something else
                                # (evading, backing off, chasing a believed target) and keeps its own command.
                                gdx, gdy = (goal[0] - pos[0]) / dg, (goal[1] - pos[1]) / dg
                                if ux * dirx + uy * diry > 0.3 or gdx * dirx + gdy * diry > 0.3:
                                    speed = s1_speed
                                    rem = wl + sum(
                                        math.hypot(b[0] - a[0], b[1] - a[1])
                                        for a, b in zip(st.path[st.idx:], st.path[st.idx + 1:])
                                    )
                                    if rem < 0.6:
                                        speed *= max(0.35, rem / 0.6)
                                    v = (ux * speed, uy * speed)
                                    routed = True
                                    self.stats["routed"] += 1
                    # Goal physically unreachable closer (inside an inflated margin): arrive where allowed.
                    if not routed and not nav.walkable(goal) and \
                            math.hypot(goal_w[0] - pos[0], goal_w[1] - pos[1]) < 0.3:
                        v = (0.0, 0.0)
            vl = math.hypot(v[0], v[1])
            if not routed and vl > 0.15:
                dirx, diry = v[0] / vl, v[1] / vl
                look = (pos[0] + dirx * self.LOOKAHEAD_M, pos[1] + diry * self.LOOKAHEAD_M)
                if not nav.segment_walkable(pos, look):
                    # No usable goal: route toward a point projected 4 m down S1's own heading, so the NPC
                    # walks around the obstacle in the direction S1 wants instead of grinding its face.
                    proj = (min(max(pos[0] + dirx * 4.0, 0.4), nav.width - 0.4),
                            min(max(pos[1] + diry * 4.0, 0.4), nav.height - 0.4))
                    wp = self._next_waypoint(nid, st, pos, nav.nearest_walkable(proj), tick, budget)
                    wx, wy = (wp[0] - pos[0], wp[1] - pos[1]) if wp is not None else (0.0, 0.0)
                    wl = math.hypot(wx, wy)
                    if wl > 0.05 and (wx * dirx + wy * diry) / wl > -0.2:
                        v = (wx / wl * vl, wy / wl * vl)
                        routed = True
                        self.stats["routed"] += 1
                    else:
                        v = self._deflect(pos, v)
        # ---- (c) predictive crowd separation (NPC-NPC and NPC-player)
        v, sep_hit = self._separation(nid, pos, v, moving)
        if sep_hit:
            self.stats["separated"] += 1
        # ---- (d) anti-stuck detour
        if len(st.hist) >= self.STUCK_WINDOW and tick >= st.detour_until:
            ox, oy = st.hist[0]
            if math.hypot(pos[0] - ox, pos[1] - oy) < self.STUCK_DISP_M:
                self.invalidate_paths(nid)
                st.unreachable_until = -1
                dx, dy = (v[0], v[1]) if math.hypot(v[0], v[1]) > 0.1 else s1v
                dl = math.hypot(dx, dy) or 1.0
                left, right = (-dy / dl, dx / dl), (dy / dl, -dx / dl)
                cl = nav.ray_free(pos, left, 1.5)
                cr = nav.ray_free(pos, right, 1.5)
                st.detour_dir = right if cr >= cl else left
                st.detour_until = tick + self.DETOUR_TICKS
                st.hist.clear()
                self.stats["detours"] += 1
        if tick < st.detour_until:
            k = max(0.8, 0.6 * s1_speed)
            v = (v[0] * 0.5 + st.detour_dir[0] * k, v[1] * 0.5 + st.detour_dir[1] * k)
        # ---- (b) final wall-tangent sliding (last, so nothing above can push an NPC into a wall)
        v, slid = self._wall_slide(pos, v, in_place=not moving)
        if slid:
            self.stats["slid"] += 1
        sp = math.hypot(v[0], v[1])
        cap = max_speed if moving else min(max_speed, 1.0)
        if sp > cap:
            v = (v[0] * cap / sp, v[1] * cap / sp)
        # ---- low-pass smoothing of velocity and facing
        a = self.ALPHA
        pvx, pvy = st.v_prev
        vx, vy = pvx + (v[0] - pvx) * a, pvy + (v[1] - pvy) * a
        if math.hypot(vx, vy) < 0.02 and not moving:
            vx, vy = 0.0, 0.0
        st.v_prev = (vx, vy)
        facing_target = act.facing_rad
        out_speed = math.hypot(vx, vy)
        if moving and out_speed > 0.2:
            s1_dir = math.atan2(s1v[1], s1v[0])
            # S1 was facing its walking direction: face the (re-routed) walking direction instead.
            if abs(_wrap(act.facing_rad - s1_dir)) < 0.6:
                facing_target = math.atan2(vy, vx)
        prev_f = st.facing_prev if st.facing_prev is not None else body.facing
        facing = _lerp_angle(prev_f, facing_target, a)
        st.facing_prev = facing
        return replace(act, vx=vx, vy=vy, facing_rad=facing)

    def _deflect(self, pos: Vec2, v: Vec2) -> Vec2:
        """Rotate a blocked heading to the nearest clear one (no goal known: fleeing / wandering)."""
        sp = math.hypot(v[0], v[1])
        base = math.atan2(v[1], v[0])
        look = min(self.LOOKAHEAD_M, max(0.5, sp * 0.6))
        for step in (0.26, 0.52, 0.79, 1.05, 1.31, 1.57):
            for sgn in (-1.0, 1.0):
                ang = base + sgn * step
                d = (math.cos(ang), math.sin(ang))
                if self.nav.segment_walkable(pos, (pos[0] + d[0] * look, pos[1] + d[1] * look)):
                    return (d[0] * sp, d[1] * sp)
        return v


def player_slide_velocity(pos: Vec2, v: Vec2, boxes: Iterable[tuple[str, Box]], radius: float) -> Vec2:
    """Project a player's commanded velocity so it never drives into a solid box it is touching."""
    vx, vy = v
    for _bid, b in boxes:
        if pos[0] < b[0] - radius - 0.1 or pos[0] > b[2] + radius + 0.1 or \
                pos[1] < b[1] - radius - 0.1 or pos[1] > b[3] + radius + 0.1:
            continue
        d, (nx, ny) = _box_normal(pos, b)
        if d > radius + 0.06:
            continue
        vn = vx * nx + vy * ny
        if vn < 0.0:
            vx -= vn * nx
            vy -= vn * ny
    return (vx, vy)


__all__ = [
    "BODY_RADIUS",
    "NAV_CELL",
    "NAV_CLEARANCE",
    "HarborNavGrid",
    "NavAssistedSystem1Proxy",
    "blocking_boxes",
    "box_signed_distance",
    "player_slide_velocity",
]
