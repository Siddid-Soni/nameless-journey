"""Authoritative 30 Hz combat & vitals for SALTMERE: CURFEW BELL.

Everything is counted in fixed sim ticks (``npc_bench.types.DT`` = 1/30 s), so the state machine is fully
deterministic under test.  The engine calls, in order, every sim tick::

    combat.pre_physics()              # freeze rooted bodies / dodge velocity before World.step
    harness.step()
    combat.tick(t, sprinting=..., server_moves_player=...)

Commands (``light_attack`` / ``heavy_attack`` / ``dodge`` / ``block`` / ``use_consumable``) are applied between
ticks and resolve on the following ``tick()`` calls.  Side effects that touch npc_bench minds (memories,
interrupts, witness reactions, loot) are delegated to the ``host`` (the engine) through ``on_*`` hooks so that
this module never reaches around the zero-telepathy perception layer.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from npc_bench.types import Archetype, EscalationStage, GameAction, IntentPacket

from .items import ITEM_CATALOG, ItemDef, PlayerInventory

TICK_HZ = 30


def _ticks(seconds: float) -> int:
    return int(round(seconds * TICK_HZ))


# ---------------------------------------------------------------- player tuning
PLAYER_MAX_HP = 100.0
PLAYER_MAX_STAMINA = 100.0
STAMINA_REGEN_PER_S = 28.0
STAMINA_REGEN_DELAY_TICKS = _ticks(0.55)          # 17
SWIFT_TIDE_REGEN_MULT = 1.6
SPRINT_DRAIN_PER_S = 13.0

LIGHT_WINDUP_TICKS = 3                            # 0.08 s (rounded up to a whole tick)
LIGHT_RECOVERY_TICKS = 5                          # 0.15 s
COMBO_WINDOW_TICKS = _ticks(0.85)                 # 26
COMBO_MULTS: tuple[float, ...] = (1.0, 1.15, 1.45)
LIGHT_HALF_ANGLE = math.radians(62.0)
DOCKER_GRIT_DMG_MULT = 1.25

HEAVY_STAMINA = 24.0
HEAVY_WINDUP_TICKS = 7                            # 0.22 s
HEAVY_RECOVERY_TICKS = 10
HEAVY_REACH_BONUS = 0.25
HEAVY_HALF_ANGLE = math.radians(75.0)
HEAVY_DMG_MULT = 1.75
HEAVY_KNOCKBACK_M = 0.9
HEAVY_STAGGER_TICKS = _ticks(1.1)                 # 33
LIGHT_KNOCKBACK_M = 0.2

DODGE_STAMINA = 22.0
DODGE_TICKS = 10                                  # 0.34 s
DODGE_IFRAME_TICKS = 7                            # 0.24 s
DODGE_SPEED = 7.4
DODGE_COOLDOWN_TICKS = _ticks(0.45)               # 14, counted after the roll ends

BLOCK_RAISE_STAMINA = 8.0
BLOCK_ABSORB = 0.70
PARRY_WINDOW_S = 0.20
PARRY_STAMINA_REFUND = 15.0
PARRY_STAGGER_TICKS = _ticks(1.35)                # 40
STAGGERED_DMG_MULT = 1.5

RESPAWN_POS: tuple[float, float] = (4.8, 14.5)
RESPAWN_HP = 65.0
RESPAWN_FINE = 5

# ---------------------------------------------------------------- NPC tuning
GUARD_MAX_HP = 110.0
DOCKER_MAX_HP = 90.0
CIVILIAN_MAX_HP = 70.0
DOCKER_IDS: frozenset[str] = frozenset({"sw_c_brannoc", "sw_c_aldo", "sw_c_eamon"})

NPC_ATTACK_RANGE = 1.55
NPC_STRIKE_RANGE = 1.75
NPC_WINDUP_TICKS = 13                             # 0.43 s telegraph
NPC_RECOVER_TICKS = 10
NPC_PURSUE_MAX = 10.5
NPC_PURSUIT_REFRESH_TICKS = 8
NPC_BLOCK_CHIP = 0.30
PLAYER_KNOCKBACK_M = 0.45
LANTERN_FLASH_RADIUS = 2.8
LANTERN_FLASH_STAGGER_TICKS = _ticks(1.6)
LANTERN_PURSUIT_BREAK_TICKS = _ticks(3.0)
FLEE_TICKS = _ticks(4.0)

BRAVE_FIGHT_THRESHOLD = 0.55                      # >= : fights back when struck
FANATIC_THRESHOLD = 0.75                          # >= : never surrenders
COWARD_SURRENDER_FRAC = 0.35
SURRENDER_FRAC = 0.28
HOSTILE_AGGRESSION_DRAW = 0.72

ROOTED_STATES: frozenset[str] = frozenset({"windup", "recover", "staggered", "surrendered", "downed"})
BUFF_LABELS: dict[str, str] = {"swift_tide": "Swift Tide", "docker_grit": "Docker Grit"}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class NpcCombatState:
    npc_id: str
    max_hp: float
    hp: float
    damage: float
    bravery: float
    is_guard: bool
    state: str = "idle"              # idle | windup | recover | staggered | surrendered | downed
    state_ticks: int = 0             # ticks spent in the current state
    windup_total_ticks: int = NPC_WINDUP_TICKS
    state_left: int = 0              # ticks remaining in a timed state
    attack_cooldown_ticks: int = 0
    stagger_ticks: int = 0
    surrendered: bool = False
    downed: bool = False
    flee_ticks: int = 0
    pursuit_block_ticks: int = 0
    last_hit_tick: int = -10**9
    anchor: Optional[tuple[float, float]] = None
    times_struck: int = 0

    @property
    def coward(self) -> bool:
        return not self.is_guard and self.bravery < BRAVE_FIGHT_THRESHOLD

    @property
    def staggered(self) -> bool:
        return self.state == "staggered"

    @property
    def telegraph(self) -> float:
        if self.state != "windup":
            return 0.0
        return round(min(1.0, self.state_ticks / max(1, self.windup_total_ticks)), 3)


@dataclass
class _PendingPlayerAttack:
    kind: str                        # light | heavy
    combo_step: int
    windup_left: int
    recovery_left: int
    resolved: bool = False


class CombatSystem:
    """Player vitals, melee / dodge / block / parry, NPC telegraphed AI, surrender & knockouts."""

    def __init__(self, world: Any, harness: Any, cards_by_npc: Mapping[str, Any], inventory: PlayerInventory,
                 *, host: Any = None, npc_ids: Optional[list[str]] = None) -> None:
        self.inventory = inventory
        self.host = host
        self.bind(world, harness, cards_by_npc, npc_ids=npc_ids)

    # ------------------------------------------------------------------ setup / reset
    def bind(self, world: Any, harness: Any, cards_by_npc: Mapping[str, Any], *,
             npc_ids: Optional[list[str]] = None) -> None:
        self.world = world
        self.harness = harness
        self.cards = dict(cards_by_npc)
        self.npc_ids = list(npc_ids or self.cards)
        self.reset_player()
        self.hostile_npcs: set[str] = set()
        self.npcs: dict[str, NpcCombatState] = {}
        for nid in self.npc_ids:
            card = self.cards[nid]
            is_guard = card.archetype is Archetype.GUARD
            if is_guard:
                max_hp = GUARD_MAX_HP
            elif nid in DOCKER_IDS:
                max_hp = DOCKER_MAX_HP
            else:
                max_hp = CIVILIAN_MAX_HP
            bravery = float(getattr(card.persona, "bravery", 0.5))
            if is_guard:
                damage = 18.0 + 2.0 * (int(getattr(card, "rank", 1)) >= 2)
            elif nid in DOCKER_IDS:
                damage = 16.0 + (1.0 if bravery >= FANATIC_THRESHOLD else 0.0)
            else:
                damage = 14.0
            self.npcs[nid] = NpcCombatState(nid, max_hp, max_hp, damage, bravery, is_guard)
            self.world.bodies[nid].hp = max_hp
        self.world.bodies["player"].hp = self.hp
        self.stats = {"player_hits": 0, "npc_hits": 0, "parries": 0, "dodges": 0, "knockouts": 0}

    def reset_player(self) -> None:
        self.max_hp = PLAYER_MAX_HP
        self.hp = PLAYER_MAX_HP
        self.max_stamina = PLAYER_MAX_STAMINA
        self.stamina = PLAYER_MAX_STAMINA
        self.combo_step = 0
        self.ticks_since_light = 10**6
        self.pending: Optional[_PendingPlayerAttack] = None
        self.dodge_ticks_left = 0
        self.iframe_ticks_left = 0
        self.dodge_cooldown_left = 0
        self.dodge_dir: tuple[float, float] = (1.0, 0.0)
        self.blocking = False
        self.block_age = 0
        self.ticks_since_spend = 10**6
        self.buffs: dict[str, int] = {}
        self.downed = False

    # ------------------------------------------------------------------ small helpers
    def _emit(self, msg: dict[str, Any]) -> None:
        fn = getattr(self.host, "_broadcast", None)
        if callable(fn):
            fn(msg)

    def _hook(self, name: str, *args: Any) -> Any:
        fn = getattr(self.host, name, None)
        if callable(fn):
            return fn(*args)
        return None

    def _event(self, kind: str, t: int, **kw: Any) -> dict[str, Any]:
        ev = {"type": "combat_event", "kind": kind, "tick": t, **kw}
        pos = ev.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            ev.setdefault("x", pos[0])
            ev.setdefault("y", pos[1])
        if "combo_step" in ev and "combo" not in ev:
            ev["combo"] = ev["combo_step"]
        self._emit(ev)
        return ev

    def _resolve(self, x: float, y: float, r: float) -> tuple[float, float]:
        fn = getattr(self.host, "_resolve_player_point", None)
        if callable(fn):
            return fn(x, y, r)
        return (min(max(x, 0.4), 19.6), min(max(y, 0.4), 19.6))

    def _sweep(self, x: float, y: float, dx: float, dy: float, r: float) -> tuple[float, float]:
        d = math.hypot(dx, dy)
        n = max(1, math.ceil(d / 0.08))
        for _ in range(n):
            x, y = self._resolve(x + dx / n, y + dy / n, r)
        return x, y

    def _spend(self, amount: float) -> None:
        self.stamina = max(0.0, self.stamina - amount)
        self.ticks_since_spend = 0

    @property
    def weapon(self) -> ItemDef:
        return self.inventory.weapon

    def has_buff(self, buff_id: str) -> bool:
        return self.buffs.get(buff_id, 0) > 0

    def is_player_dodging(self) -> bool:
        return self.dodge_ticks_left > 0

    def is_player_invulnerable(self) -> bool:
        return self.iframe_ticks_left > 0

    def can_sprint(self) -> bool:
        return self.stamina > 0.5 and not self.downed

    @property
    def parry_window_ticks(self) -> int:
        return _ticks(PARRY_WINDOW_S + self.weapon.parry_bonus_s)

    @property
    def combat_state(self) -> str:
        if self.downed:
            return "downed"
        if self.dodge_ticks_left > 0:
            return "dodging"
        if self.pending is not None:
            if self.pending.windup_left > 0:
                return "heavy_windup" if self.pending.kind == "heavy" else "attacking"
            return "recovering"
        if self.blocking:
            return "blocking"
        return "idle"

    def rooted_npcs(self) -> list[str]:
        return [nid for nid, st in self.npcs.items() if st.state in ROOTED_STATES]

    def is_npc_down(self, nid: str) -> bool:
        st = self.npcs.get(nid)
        return bool(st and st.downed)

    def _set_state(self, st: NpcCombatState, state: str, left: int = 0) -> None:
        st.state = state
        st.state_ticks = 0
        st.state_left = left
        if state in ROOTED_STATES:
            b = self.world.bodies[st.npc_id]
            if st.anchor is None:
                st.anchor = (b.x, b.y)
        else:
            st.anchor = None

    # ------------------------------------------------------------------ hostility
    def make_hostile(self, nid: str, reason: str = "", t: Optional[int] = None) -> bool:
        st = self.npcs.get(nid)
        if st is None or st.downed or st.surrendered or self.downed:
            return False
        newly = nid not in self.hostile_npcs
        self.hostile_npcs.add(nid)
        st.flee_ticks = 0
        self.world.bodies[nid].armed = True
        if newly:
            self._event("npc_hostile", self.world.tick if t is None else t, npc_id=nid, reason=reason)
        return newly

    def calm(self, nid: str) -> None:
        self.hostile_npcs.discard(nid)
        st = self.npcs.get(nid)
        if st is not None and st.state in ("windup", "recover"):
            self._set_state(st, "idle")

    def should_turn_hostile_from_game_action(self, cmd: str, aggression: float) -> bool:
        if cmd in ("attack_lethal", "shove_or_brawl"):
            return True
        return cmd == "draw_weapon" and aggression >= HOSTILE_AGGRESSION_DRAW

    # ------------------------------------------------------------------ player commands
    def light_attack(self, t: int, yaw: Optional[float] = None) -> bool:
        if self.downed or self.dodge_ticks_left > 0:
            return False
        if self.pending is not None and self.pending.windup_left > 0:
            return False                                       # already swinging
        cost = self.weapon.stamina_cost
        if self.stamina < cost:
            self._emit({"type": "toast", "kind": "warn", "text": "Too winded to swing!"})
            return False
        pb = self.world.bodies["player"]
        if yaw is not None and math.isfinite(yaw):
            pb.facing = pb.cmd_facing = _wrap(yaw)
        pb.armed = True
        self.blocking = False
        if self.ticks_since_light <= COMBO_WINDOW_TICKS and 0 < self.combo_step < 3:
            self.combo_step += 1
        else:
            self.combo_step = 1
        self.ticks_since_light = 0
        self._spend(cost)
        self.pending = _PendingPlayerAttack("light", self.combo_step, LIGHT_WINDUP_TICKS, LIGHT_RECOVERY_TICKS)
        self.world.set_action("player", "attack", LIGHT_WINDUP_TICKS + LIGHT_RECOVERY_TICKS)
        return True

    def heavy_attack(self, t: int, yaw: Optional[float] = None) -> bool:
        if self.downed or self.dodge_ticks_left > 0:
            return False
        if self.pending is not None and self.pending.windup_left > 0:
            return False
        if self.stamina < HEAVY_STAMINA:
            self._emit({"type": "toast", "kind": "warn", "text": "Not enough stamina for a heavy blow!"})
            return False
        pb = self.world.bodies["player"]
        if yaw is not None and math.isfinite(yaw):
            pb.facing = pb.cmd_facing = _wrap(yaw)
        pb.armed = True
        self.blocking = False
        self.combo_step = 0
        self._spend(HEAVY_STAMINA)
        self.pending = _PendingPlayerAttack("heavy", 0, HEAVY_WINDUP_TICKS, HEAVY_RECOVERY_TICKS)
        self.world.set_action("player", "attack", HEAVY_WINDUP_TICKS + HEAVY_RECOVERY_TICKS)
        return True

    def dodge(self, t: int, dx: float = 0.0, dy: float = 0.0) -> bool:
        if self.downed or self.dodge_ticks_left > 0 or self.dodge_cooldown_left > 0:
            return False
        if self.stamina < DODGE_STAMINA:
            self._emit({"type": "toast", "kind": "warn", "text": "Too winded to roll!"})
            return False
        mag = math.hypot(dx, dy) if (math.isfinite(dx) and math.isfinite(dy)) else 0.0
        if mag < 1e-4:
            f = self.world.bodies["player"].facing
            self.dodge_dir = (math.cos(f), math.sin(f))
        else:
            self.dodge_dir = (dx / mag, dy / mag)
        self._spend(DODGE_STAMINA)
        self.pending = None                                   # a roll cancels any swing
        self.blocking = False
        self.dodge_ticks_left = DODGE_TICKS
        self.iframe_ticks_left = DODGE_IFRAME_TICKS
        self.world.set_action("player", "dodge", DODGE_TICKS)
        self.stats["dodges"] += 1
        pb = self.world.bodies["player"]
        self._event("dodge", t, attacker_id="player",
                    pos=[round(pb.x, 2), round(pb.y, 2)],
                    yaw=round(math.atan2(self.dodge_dir[1], self.dodge_dir[0]), 3),
                    dir=[round(self.dodge_dir[0], 3), round(self.dodge_dir[1], 3)])
        return True

    def block(self, t: int, active: bool) -> bool:
        if not active:
            self.blocking = False
            return True
        if self.blocking:
            return True
        if self.downed or self.dodge_ticks_left > 0:
            return False
        if self.pending is not None and self.pending.windup_left > 0:
            return False
        if self.stamina < BLOCK_RAISE_STAMINA:
            self._emit({"type": "toast", "kind": "warn", "text": "Too winded to raise your guard!"})
            return False
        self._spend(BLOCK_RAISE_STAMINA)
        self.pending = None
        self.blocking = True
        self.block_age = 0
        return True

    def use_consumable(self, item: ItemDef, t: int) -> dict[str, Any]:
        """Apply a consumable's effects (caller removes it from the bag)."""
        out: dict[str, Any] = {"item_id": item.item_id, "hp": 0.0, "stamina": 0.0, "buff": "", "flashed": []}
        if self.downed:
            return out
        hp0, st0 = self.hp, self.stamina
        self.hp = min(self.max_hp, self.hp + item.heal_hp)
        self.stamina = min(self.max_stamina, self.stamina + item.heal_stamina)
        out["hp"], out["stamina"] = round(self.hp - hp0, 2), round(self.stamina - st0, 2)
        if item.buff_id:
            self.buffs[item.buff_id] = _ticks(item.buff_duration_s)
            out["buff"] = item.buff_id
        if item.tactical == "flash":
            out["flashed"] = self.lantern_flash(t)
        self.world.bodies["player"].hp = self.hp
        return out

    def lantern_flash(self, t: int) -> list[str]:
        pb = self.world.bodies["player"]
        hit: list[str] = []
        for nid, st in self.npcs.items():
            if st.downed or st.surrendered:
                continue
            b = self.world.bodies[nid]
            if math.hypot(b.x - pb.x, b.y - pb.y) > LANTERN_FLASH_RADIUS:
                continue
            if nid not in self.hostile_npcs and st.state != "windup":
                continue
            self._set_state(st, "staggered", LANTERN_FLASH_STAGGER_TICKS)
            st.stagger_ticks = LANTERN_FLASH_STAGGER_TICKS
            st.pursuit_block_ticks = LANTERN_PURSUIT_BREAK_TICKS
            hit.append(nid)
        self._event("flash", t, pos=[round(pb.x, 2), round(pb.y, 2)], radius=LANTERN_FLASH_RADIUS,
                    staggered=hit, label="FLASH!")
        self._emit({"type": "camera_shake", "intensity": 7.0, "duration_ms": 200})
        return hit

    def respawn(self) -> None:
        self.reset_player()
        self.hp = RESPAWN_HP
        self.world.bodies["player"].hp = self.hp

    # ------------------------------------------------------------------ physics integration
    def pre_physics(self) -> None:
        """Freeze rooted NPCs and the rolling player before World.step integrates velocities."""
        for nid in self.rooted_npcs():
            b = self.world.bodies[nid]
            b.vx = b.vy = b.cmd_vx = b.cmd_vy = 0.0
        if self.dodge_ticks_left > 0 or self.downed:
            pb = self.world.bodies["player"]
            pb.vx = pb.vy = pb.cmd_vx = pb.cmd_vy = 0.0

    def _pin_rooted(self) -> None:
        for nid in self.rooted_npcs():
            st = self.npcs[nid]
            b = self.world.bodies[nid]
            if st.anchor is None:
                st.anchor = (b.x, b.y)
            b.x, b.y = st.anchor
            b.vx = b.vy = b.cmd_vx = b.cmd_vy = 0.0

    def _knockback_npc(self, nid: str, ux: float, uy: float, dist_m: float) -> None:
        st = self.npcs[nid]
        b = self.world.bodies[nid]
        sx, sy = st.anchor if st.anchor is not None else (b.x, b.y)
        nx, ny = self._sweep(sx, sy, ux * dist_m, uy * dist_m, b.radius)
        b.x, b.y = nx, ny
        if st.anchor is not None:
            st.anchor = (nx, ny)

    # ------------------------------------------------------------------ main tick
    def tick(self, t: int, *, sprinting: bool = False, server_moves_player: bool = True) -> None:
        w = self.world
        pb = w.bodies["player"]

        # External damage (shoves, hazards) lands on the npc_bench bodies: adopt it.
        for nid, st in self.npcs.items():
            bhp = float(w.bodies[nid].hp)
            if bhp < st.hp - 1e-6 and not st.downed:
                st.hp = max(0.0, bhp)
                if st.hp <= 0.0:
                    self._knockout(nid, t)

        # Buffs
        for bid in list(self.buffs):
            self.buffs[bid] -= 1
            if self.buffs[bid] <= 0:
                del self.buffs[bid]

        # Player dodge motion (server-integrated Kael only; the client predicts its own roll)
        if self.dodge_ticks_left > 0 and server_moves_player and not self.downed:
            step = DODGE_SPEED / TICK_HZ
            nx, ny = self._sweep(pb.x, pb.y, self.dodge_dir[0] * step, self.dodge_dir[1] * step, pb.radius)
            pb.x, pb.y = nx, ny
            pb.facing = pb.cmd_facing = math.atan2(self.dodge_dir[1], self.dodge_dir[0])

        # Player swing resolution
        p = self.pending
        if p is not None:
            if p.windup_left > 0:
                p.windup_left -= 1
                if p.windup_left == 0 and not p.resolved:
                    p.resolved = True
                    self._resolve_player_swing(p, t)
            elif p.recovery_left > 0:
                p.recovery_left -= 1
            if p.windup_left <= 0 and p.recovery_left <= 0:
                self.pending = None

        # NPC AI: telegraphs, strikes, pursuit, flight
        self._tick_npcs(t)

        # Vitals bookkeeping
        if sprinting and not self.downed and self.stamina > 0.0:
            self._spend(SPRINT_DRAIN_PER_S / TICK_HZ)
        elif not self.blocking and not self.downed and self.ticks_since_spend >= STAMINA_REGEN_DELAY_TICKS:
            rate = STAMINA_REGEN_PER_S * (SWIFT_TIDE_REGEN_MULT if self.has_buff("swift_tide") else 1.0)
            self.stamina = min(self.max_stamina, self.stamina + rate / TICK_HZ)
        self.ticks_since_spend += 1
        self.ticks_since_light += 1
        if self.blocking:
            self.block_age += 1
        if self.dodge_ticks_left > 0:
            self.dodge_ticks_left -= 1
            if self.dodge_ticks_left == 0:
                self.dodge_cooldown_left = DODGE_COOLDOWN_TICKS
        elif self.dodge_cooldown_left > 0:
            self.dodge_cooldown_left -= 1
        if self.iframe_ticks_left > 0:
            self.iframe_ticks_left -= 1

        self._pin_rooted()
        for nid, st in self.npcs.items():
            w.bodies[nid].hp = st.hp
        pb.hp = self.hp

    # ------------------------------------------------------------------ player -> NPC
    def _resolve_player_swing(self, p: _PendingPlayerAttack, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        wpn = self.weapon
        heavy = p.kind == "heavy"
        reach = wpn.reach + (HEAVY_REACH_BONUS if heavy else 0.0)
        half = HEAVY_HALF_ANGLE if heavy else LIGHT_HALF_ANGLE
        cands: list[tuple[float, str, float, float]] = []
        for nid, st in self.npcs.items():
            if st.downed:
                continue
            b = w.bodies[nid]
            dx, dy = b.x - pb.x, b.y - pb.y
            d = math.hypot(dx, dy)
            if d > reach:
                continue
            if d > 1e-6 and abs(_wrap(math.atan2(dy, dx) - pb.facing)) > half:
                continue
            ux, uy = (dx / d, dy / d) if d > 1e-6 else (math.cos(pb.facing), math.sin(pb.facing))
            cands.append((d, nid, ux, uy))
        cands.sort()
        targets = cands if heavy else cands[:1]
        grit = DOCKER_GRIT_DMG_MULT if self.has_buff("docker_grit") else 1.0
        hits: list[dict[str, Any]] = []
        for _d, nid, ux, uy in targets:
            st = self.npcs[nid]
            base = wpn.damage * (HEAVY_DMG_MULT if heavy else COMBO_MULTS[max(0, min(2, p.combo_step - 1))]) * grit
            dmg = base * (STAGGERED_DMG_MULT if st.staggered else 1.0)
            dmg = round(dmg, 2)
            st.hp = max(0.0, st.hp - dmg)
            st.last_hit_tick = t
            st.times_struck += 1
            self.stats["npc_hits"] += 1
            if heavy:
                if st.state != "surrendered":
                    self._set_state(st, "staggered", HEAVY_STAGGER_TICKS)
                    st.stagger_ticks = HEAVY_STAGGER_TICKS
                self._knockback_npc(nid, ux, uy, HEAVY_KNOCKBACK_M)
            else:
                if p.combo_step >= 3 and st.state != "surrendered":
                    # combo finisher staggers with the weapon's stagger rating (interrupts a telegraph)
                    sticks = max(1, _ticks(wpn.stagger))
                    self._set_state(st, "staggered", sticks)
                    st.stagger_ticks = sticks
                self._knockback_npc(nid, ux, uy, LIGHT_KNOCKBACK_M)
            hits.append({"npc_id": nid, "damage": dmg, "hp": round(st.hp, 1), "max_hp": st.max_hp,
                         "staggered": st.staggered})
            self._event("hit", t, attacker_id="player", target_id=nid, npc_id=nid,
                        pos=[round(b.x, 2), round(b.y, 2)], yaw=round(pb.facing, 3),
                        damage=dmg, combo=p.combo_step, label=("STAGGERED" if st.staggered else ""))
            self._after_npc_struck(nid, dmg, p.kind, t)
        kind = "heavy_cleave" if heavy else "slash"
        self._event(kind, t, attacker_id="player", combo_step=p.combo_step, weapon=wpn.item_id, hits=hits,
                    pos=[round(pb.x, 2), round(pb.y, 2)], yaw=round(pb.facing, 3),
                    label=("CLEAVE!" if heavy else f"x{p.combo_step}"))
        if hits:
            self._emit({"type": "camera_shake", "intensity": 9.0 if heavy else 4.0, "duration_ms": 160 if heavy else 90})

    def _after_npc_struck(self, nid: str, dmg: float, kind: str, t: int) -> None:
        st = self.npcs[nid]
        if st.hp <= 0.0:
            self._knockout(nid, t)
            self._hook("_on_npc_struck", nid, dmg, kind, t)
            return
        if not st.surrendered:
            frac = st.hp / st.max_hp
            if st.bravery < FANATIC_THRESHOLD and frac < (COWARD_SURRENDER_FRAC if st.coward else SURRENDER_FRAC):
                self._surrender(nid, t)
            elif st.is_guard or st.bravery >= BRAVE_FIGHT_THRESHOLD:
                self.make_hostile(nid, "self_defense", t)
            else:
                st.flee_ticks = FLEE_TICKS
        self._hook("_on_npc_struck", nid, dmg, kind, t)

    def _surrender(self, nid: str, t: int) -> None:
        st = self.npcs[nid]
        st.surrendered = True
        self.hostile_npcs.discard(nid)
        st.flee_ticks = 0
        self._set_state(st, "surrendered")
        self.world.bodies[nid].armed = False
        b = self.world.bodies[nid]
        self._event("surrender", t, attacker_id=nid, target_id=nid, npc_id=nid,
                    pos=[round(b.x, 2), round(b.y, 2)], label="YIELDS!")
        self._hook("_on_npc_surrender", nid, t)

    def _knockout(self, nid: str, t: int) -> None:
        st = self.npcs[nid]
        if st.downed:
            return
        st.hp = 0.0
        st.downed = True
        st.flee_ticks = 0
        self.hostile_npcs.discard(nid)
        st.anchor = None
        self._set_state(st, "downed")
        b = self.world.bodies[nid]
        b.armed = False
        self.stats["knockouts"] += 1
        self._event("knockout", t, attacker_id="player", target_id=nid, npc_id=nid,
                    pos=[round(b.x, 2), round(b.y, 2)], label="KNOCKED OUT")
        self._hook("_on_npc_knockout", nid, t)

    # ------------------------------------------------------------------ NPC AI
    def _aware_target(self, nid: str) -> Optional[tuple[float, float]]:
        """Where THIS NPC believes Kael is (LoS or its private LKP) - never the true position by telepathy."""
        a = self.harness.agents.get(nid)
        if a is None or a.view is None:
            return None
        view = a.view
        if "player" in view.visible_now:
            pb = self.world.bodies["player"]
            return (pb.x, pb.y)
        lkp = view.lkps.get("player") if hasattr(view, "lkps") else None
        if lkp is not None:
            return tuple(lkp.last_known_pos)  # type: ignore[return-value]
        return None

    def _publish(self, nid: str, intent: str, target_pos: tuple[float, float], t: int, *,
                 aggression: float, fear: float) -> None:
        a = self.harness.agents.get(nid)
        if a is None:
            return
        x = min(max(float(target_pos[0]), 0.5), 19.5)
        y = min(max(float(target_pos[1]), 2.4), 19.5)
        pkt = IntentPacket(
            mode="silent", intent=intent, escalation=EscalationStage.ACTIVE_CRISIS,
            stance={"fear": fear, "trust": 0.05, "urgency": 0.95, "aggression": aggression},
            target_id="player", target_pos=(x, y), say=None, issued_tick=t, game_action=GameAction(),
        )
        a.bus.publish_intent(pkt, t)

    def _tick_npcs(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        for nid, st in self.npcs.items():
            if st.downed:
                continue
            st.state_ticks += 1
            if st.attack_cooldown_ticks > 0:
                st.attack_cooldown_ticks -= 1
            if st.pursuit_block_ticks > 0:
                st.pursuit_block_ticks -= 1
            b = w.bodies[nid]
            dx, dy = pb.x - b.x, pb.y - b.y
            dist = math.hypot(dx, dy)

            if st.state == "staggered":
                st.state_left -= 1
                st.stagger_ticks = max(0, st.state_left)
                if st.state_left <= 0:
                    self._set_state(st, "idle")
                continue
            if st.state == "surrendered":
                continue

            if st.flee_ticks > 0 and nid not in self.hostile_npcs:
                st.flee_ticks -= 1
                if st.flee_ticks % 10 == 0 and dist > 1e-6:
                    away = (b.x - dx / dist * 6.0, b.y - dy / dist * 6.0)
                    self._publish(nid, "flee", away, t, aggression=0.0, fear=0.9)
                continue

            if nid not in self.hostile_npcs or self.downed:
                if st.state in ("windup", "recover"):
                    self._set_state(st, "idle")
                continue

            if st.state == "windup":
                b.facing = b.cmd_facing = math.atan2(dy, dx)
                st.state_left -= 1
                if st.state_left <= 0:
                    self._npc_strike(nid, t, dist, dx, dy)
                    if st.state == "windup":                  # a parry already staggered the attacker
                        self._set_state(st, "recover", NPC_RECOVER_TICKS)
                    st.attack_cooldown_ticks = NPC_RECOVER_TICKS + (30 if st.is_guard else 40)
                continue
            if st.state == "recover":
                st.state_left -= 1
                if st.state_left <= 0:
                    self._set_state(st, "idle")
                continue

            # idle & hostile
            if dist <= NPC_ATTACK_RANGE and st.attack_cooldown_ticks <= 0:
                self._set_state(st, "windup", NPC_WINDUP_TICKS)
                st.windup_total_ticks = NPC_WINDUP_TICKS
                b.facing = b.cmd_facing = math.atan2(dy, dx)
                w.set_action(nid, "attack", NPC_WINDUP_TICKS + NPC_RECOVER_TICKS)
                self._event("npc_windup", t, npc_id=nid, windup_ticks=NPC_WINDUP_TICKS,
                            pos=[round(b.x, 2), round(b.y, 2)], label="!")
            elif NPC_ATTACK_RANGE < dist <= NPC_PURSUE_MAX and st.pursuit_block_ticks <= 0 and \
                    (t + zlib.crc32(nid.encode())) % NPC_PURSUIT_REFRESH_TICKS == 0:
                target = self._aware_target(nid)
                if target is not None:
                    visible = self.harness.agents[nid].view is not None and \
                        "player" in self.harness.agents[nid].view.visible_now
                    self._publish(nid, "approach" if visible else "investigate_lkp", target, t,
                                  aggression=0.9, fear=0.1)

    def _npc_strike(self, nid: str, t: int, dist: float, dx: float, dy: float) -> None:
        st = self.npcs[nid]
        w = self.world
        pb = w.bodies["player"]
        pos = [round(pb.x, 2), round(pb.y, 2)]
        if self.downed:
            return
        yaw = round(math.atan2(dy, dx), 3) if dist > 1e-6 else 0.0
        if dist > NPC_STRIKE_RANGE:
            self._event("npc_whiff", t, attacker_id=nid, target_id="player", npc_id=nid, pos=pos, yaw=yaw, label="MISS")
            return
        if self.iframe_ticks_left > 0:
            self._event("evade", t, attacker_id=nid, target_id="player", npc_id=nid, pos=pos, yaw=yaw, label="DODGE!")
            return
        if self.blocking and self.block_age <= self.parry_window_ticks:
            self.stamina = min(self.max_stamina, self.stamina + PARRY_STAMINA_REFUND)
            self._set_state(st, "staggered", PARRY_STAGGER_TICKS)
            st.stagger_ticks = PARRY_STAGGER_TICKS
            self.stats["parries"] += 1
            self._event("parry", t, attacker_id=nid, target_id="player", npc_id=nid, pos=pos, yaw=yaw, label="PARRY!")
            self._emit({"type": "camera_shake", "intensity": 11.0, "duration_ms": 220})
            return
        ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
        if self.blocking:
            absorbed = st.damage * BLOCK_ABSORB
            if self.stamina >= absorbed:
                self._spend(absorbed)
                dmg = round(st.damage * NPC_BLOCK_CHIP, 2)
                label = "BLOCKED"
            else:
                self.blocking = False
                self._spend(self.stamina)
                dmg = round(st.damage * 0.6, 2)
                label = "GUARD BROKEN"
            self.hp = max(0.0, self.hp - dmg)
            self._event("blocked", t, attacker_id=nid, target_id="player", npc_id=nid, damage=dmg, pos=pos, yaw=yaw, label=label)
        else:
            dmg = round(st.damage, 2)
            self.hp = max(0.0, self.hp - dmg)
            nx, ny = self._sweep(pb.x, pb.y, ux * PLAYER_KNOCKBACK_M, uy * PLAYER_KNOCKBACK_M, pb.radius)
            pb.x, pb.y = nx, ny
            self.pending = None
            self.stats["player_hits"] += 1
            self._event("hit", t, attacker_id=nid, target_id="player", npc_id=nid, damage=dmg, hp=round(self.hp, 1), pos=pos, yaw=yaw, label="")
            self._emit({"type": "camera_shake", "intensity": 12.0, "duration_ms": 260})
            self._hook("_on_player_hit", nid, dmg, t)
        pb.hp = self.hp
        if self.hp <= 0.0:
            self._player_downed(t, nid)

    def _player_downed(self, t: int, by: str) -> None:
        self.downed = True
        self.blocking = False
        self.pending = None
        self.dodge_ticks_left = 0
        self.iframe_ticks_left = 0
        for nid in list(self.hostile_npcs):
            st = self.npcs[nid]
            if st.state in ("windup", "recover"):
                self._set_state(st, "idle")
        self.hostile_npcs.clear()
        pb = self.world.bodies["player"]
        self._event("player_downed", t, by=by, pos=[round(pb.x, 2), round(pb.y, 2)], label="DOWNED")
        self._hook("_on_player_downed", t, by)

    # ------------------------------------------------------------------ wire
    def player_wire(self) -> dict[str, Any]:
        return {
            "hp": round(self.hp, 1),
            "max_hp": self.max_hp,
            "stamina": round(self.stamina, 1),
            "max_stamina": self.max_stamina,
            "combat_state": self.combat_state,
            "combo_step": self.combo_step,
            "dodging": self.dodge_ticks_left > 0,
            "blocking": self.blocking,
            "invulnerable": self.iframe_ticks_left > 0,
            "downed": self.downed,
            "equipped_weapon": self.inventory.equipped,
            "buffs": [
                {
                    "id": k,
                    "label": BUFF_LABELS.get(k, k.replace("_", " ").title()),
                    "ticks_left": v,
                    "seconds_left": round(v / TICK_HZ, 1),
                    "remaining_s": round(v / TICK_HZ, 1),
                }
                for k, v in self.buffs.items()
            ],
        }

    def npc_wire(self, nid: str) -> dict[str, Any]:
        st = self.npcs[nid]
        return {
            "hp": round(st.hp, 1),
            "max_hp": st.max_hp,
            "combat_state": st.state,
            "hostile": nid in self.hostile_npcs,
            "downed": st.downed,
            "surrendered": st.surrendered,
            "attack_telegraph": st.telegraph,
        }


def item_for(item_id: str) -> Optional[ItemDef]:
    return ITEM_CATALOG.get(item_id)
