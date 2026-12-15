"""Real-time 30 Hz SALTMERE: CURFEW BELL game engine bridging npc_bench to WebSockets."""
from __future__ import annotations

import asyncio
import math
import re
import sys
import time
import traceback
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from npc_bench.human_priors import HumanPriorSystem1
from npc_bench.interfaces import BaseSystem1Policy, BaseSystem2Brain, System1Observation, System2Request
from npc_bench.mind_state import InternalStateView
from npc_bench.world import NavGrid
from npc_bench.open_play import _detect_player_friction, _norm_utterance
from npc_bench.scheduler import AffordanceFilter, BarkGate, NPCAgent, get_within_earshot
from npc_bench.types import (
    DT,
    Archetype,
    EscalationStage,
    GameAction,
    IntentPacket,
    InterruptEvent,
    LODTier,
    MotorAction,
    WORLD_BEATS,
)

from .combat import DODGE_TICKS, RESPAWN_FINE, RESPAWN_POS, CombatSystem
from .items import (
    COIN_AUTO_PICKUP_M,
    GATE_KEY_INTERACT_M,
    INTERACT_WORLD_M,
    ITEM_CATALOG,
    PICKUP_INTERACT_M,
    GroundPickup,
    PlayerInventory,
    WorldInteractable,
    build_interactables,
    resolve_item_id,
)
from .law_and_social import LawSystem
from .living_world import LivingWorldDirector
from .navigation import HarborNavGrid, NavAssistedSystem1Proxy, player_slide_velocity
from .s2_worker import AsyncSystem2Worker, NonBlockingS2Proxy, S2CompletedResult, _TRADE_RE
from .story import NPC_STORY_PROFILES, DecisionContext, StoryDirector, portrait_key
from .world_events import TONE_RADIUS, NpcSocialDirector, WorldEventDirector
from .world_builder import (
    BuiltWorld,
    CAST_ORDER,
    COUNTER_VENDORS,
    DEFAULT_WARES,
    KEYHOLDERS,
    MERCHANT_WARES,
    SPRITE_ARCHETYPE_BY_CARD,
    build_saltmere_world,
)

BEAT_CYCLE: tuple[str, ...] = ("calm", "rain", "dusk_curfew", "strike_march")
BEAT_CLOCK_LABEL: dict[str, str] = {
    "calm": "17:40 · Low Tide Dusk",
    "rain": "18:15 · Harbor Squall",
    "dusk_curfew": "19:00 · Curfew Bell",
    "strike_march": "19:35 · Dockers' March",
}

SIM_HZ_TARGET = 30.0

# Client-synced player kinematics (must match game/bevy_client/src/interp.rs).
PLAYER_WALK_SPEED = 2.85
PLAYER_SPRINT_SPEED = 4.2
PLAYER_ACCEL = 28.0                # m/s^2, mirrors PlayerPredictor::step on the Bevy client
CLIENT_SYNC_MAX_STEP_M = 0.85      # largest accepted displacement per client sample (anti-teleport)
CLIENT_SYNC_DODGE_MAX_STEP_M = 1.35  # relaxed while a dodge roll is in flight (client-predicted burst)
CLIENT_SYNC_SUBSTEP_M = 0.08       # swept validation sub-step (no tunnelling through thin colliders)
PLAYER_STALE_INPUT_S = 0.35
WORLD_MIN_XY, WORLD_MAX_XY = 0.4, 19.6
SHORE_Y = 2.25
PIER_X = (15.45, 18.35)
SLOW_META_EVERY_TICKS = 3          # 10 Hz refresh of heavy per-NPC inspector metadata
GIVE_ITEM_MAX_DIST_M = 3.0
SHOW_ITEM_MAX_DIST_M = 3.5
STRIKE_REACTION_GAP_TICKS = 45     # victim S2 re-think rate limit while being struck
WITNESS_GAP_TICKS = 60             # witness shout rate limit per victim
CONSUMABLE_GIFTS: frozenset[str] = frozenset({"barley_loaf", "smoked_herring", "pickled_eels", "tavern_ale",
                                             "salted_hardtack"})
RATION_BOARD_CLUES: tuple[str, ...] = (
    "CURFEW BY ORDER OF THE HARBOR WATCH: quays clear at the bell. Shed keys held by Sgt. Marr, "
    "Gate-Watchman Hale and Factor Fenn only.",
    "Scratched under the Guild seal: 'Ask the tally-clerk why the barley numbers never match.'",
    "Smudged chalk by the ration line: 'E.B. sings to the Watch for a bowl of soup.'",
    "Tarred thumbprint on a torn notice: 'Eastern pier, after the bell. Bring Corwen's writ.'",
)
DEFAULT_LAST_GAME_ACTION: dict[str, Any] = {"cmd": "none", "target": "", "value": 0.0}


class TimedSystem1Proxy(BaseSystem1Policy):
    """Thin timing wrapper around any BaseSystem1Policy (BridgedSystem1Wrapper or HumanPriorSystem1)."""

    def __init__(self, inner: BaseSystem1Policy, backend_label: str) -> None:
        self.inner = inner
        self.backend_label = backend_label
        self.ms_ema: float = 0.0
        self.last_ms: float = 0.0

    def step(self, observation: System1Observation) -> MotorAction:
        return self.step_batch([observation])[0]

    def step_batch(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        t0 = time.perf_counter()
        out = self.inner.step_batch(observations)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = dt_ms
        self.ms_ema = dt_ms if self.ms_ema == 0.0 else (0.85 * self.ms_ema + 0.15 * dt_ms)
        return out

    def push_latent(self, npc_id: str, h_t: Any, tick: int) -> None:
        fn = getattr(self.inner, "push_latent", None)
        if callable(fn) and h_t is not None:
            try:
                fn(npc_id, h_t, tick)
            except Exception:
                pass

    def reset(self) -> None:
        fn = getattr(self.inner, "reset", None)
        if callable(fn):
            fn()


def _create_s1(backend: str, repo_root: Path, seed: int = 42) -> TimedSystem1Proxy:
    if backend == "live":
        onnx_p = repo_root / "checkpoints/exp_bridge_v3/s1_v3_bridged.onnx"
        bridge_p = repo_root / "checkpoints/exp_bridge_v3/bridge_v3_s3b.pt"
        meta_p = repo_root / "checkpoints/exp_bridge_v3/s1_v3_bridged.pt"
        if onnx_p.exists() and bridge_p.exists():
            try:
                import onnxruntime  # noqa: F401
                from npc_bench.bridge import BridgedSystem1Wrapper

                factory = BridgedSystem1Wrapper.factory(
                    str(meta_p) if meta_p.exists() else None,
                    str(bridge_p),
                    backend="onnx",
                    onnx_path=str(onnx_p),
                    crisis_override=True,
                )
                return TimedSystem1Proxy(factory(seed), "onnx-bridge-v3")
            except Exception as exc:
                print(f"[saltmere] S1 ONNX bridge unavailable ({exc}); falling back to HumanPriorSystem1")
    return TimedSystem1Proxy(HumanPriorSystem1(seed), "human-prior")


def zlib_crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def _finite_or_none(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _lerp_angle(cur: float, target: float, alpha: float) -> float:
    diff = _wrap_angle(target - cur)
    return _wrap_angle(cur + diff * alpha)


_NVML_STATE: dict[str, Any] = {"tried": False, "lib": None, "dev": None}


def _nvml_process_vram_mb() -> float:
    """Query this process's live GPU VRAM via libnvidia-ml.so.1 without initializing PyTorch CUDA."""
    import ctypes
    import os

    st = _NVML_STATE
    if not st["tried"]:
        st["tried"] = True
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() == 0:
                dev = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)) == 0:
                    st["lib"] = nvml
                    st["dev"] = dev
        except Exception:
            pass
    nvml = st["lib"]
    dev = st["dev"]
    if nvml is None or dev is None:
        return 0.0
    try:
        class _NvmlProc(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint),
            ]
        count = ctypes.c_uint(64)
        procs = (_NvmlProc * 64)()
        rc = nvml.nvmlDeviceGetComputeRunningProcesses_v3(dev, ctypes.byref(count), procs)
        if rc != 0:
            return 0.0
        mypid = os.getpid()
        for i in range(int(count.value)):
            if int(procs[i].pid) == mypid:
                return round(float(procs[i].usedGpuMemory) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def _gpu_vram_mb() -> float:
    try:
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            alloc = torch.cuda.memory_allocated()
            if alloc > 0:
                return round(alloc / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return _nvml_process_vram_mb()


class SaltmereGameEngine:
    """Authoritative server-side game simulation for SALTMERE: CURFEW BELL."""

    def __init__(
        self,
        *,
        backend: str = "live",
        model_path: Optional[str] = None,
        persona_bank_path: Optional[str] = None,
        style_alpha: float = 0.5,
        compile_decode: bool = False,
        repo_root: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.repo_root = repo_root or Path(__file__).resolve().parents[2]
        self.requested_backend = backend
        self.model_path = model_path
        self.persona_bank_path = persona_bank_path
        self.style_alpha = style_alpha
        self.compile_decode = compile_decode
        self.seed = seed

        # Runtime subsystems. Chain: harness -> NavAssistedSystem1Proxy -> TimedSystem1Proxy -> real S1.
        # S1 always runs first; the nav layer only post-processes its kinematic command.
        self.s1 = _create_s1(backend, self.repo_root, seed=seed)
        self.nav_grid = HarborNavGrid()
        self.nav_s1 = NavAssistedSystem1Proxy(self.s1, self.nav_grid, player_id="player")
        self.built: BuiltWorld = self._build_fresh(seed=seed)
        self._door_physics_sig: dict[str, tuple[bool, bool]] = {}
        self._bind_navigation()

        # Async S2 worker (shares canon & 16 cards)
        self.s2_worker = AsyncSystem2Worker(
            self.built.canon,
            self.built.cards_by_npc,
            backend=backend,
            model_path=model_path,
            persona_bank_path=persona_bank_path,
            style_alpha=style_alpha,
            compile_decode=compile_decode,
            repo_root=self.repo_root,
        )
        # Plug non-blocking S2 proxy into TickHarness
        self.s2_proxy = NonBlockingS2Proxy(self.s2_worker)
        self.built.harness.s2 = self.s2_proxy

        # Player & game-specific state
        self.player_silver: int = 24
        self.inventory = PlayerInventory()          # structured bag; `player_inventory` is its legacy view
        self.player_move_cmd: tuple[float, float, bool] = (0.0, 0.0, False)
        self.player_last_move_ts: float = 0.0
        self.player_move_seq: int = 0
        # Validated client-authoritative position (x, y, yaw) when the Bevy client sends x/y on "move";
        # None keeps the legacy server-integrated dx/dy path (100% backwards compatible).
        self._client_player_pos: Optional[tuple[float, float, float]] = None
        self._client_player_vel: tuple[float, float] = (0.0, 0.0)
        self.client_sync_corrections: int = 0
        self.focused_npc_id: Optional[str] = None
        self.player_norm_history: dict[str, list[str]] = {}
        self.player_typing: bool = False
        self.player_typing_ts: float = 0.0
        self.last_player_chat_tick: int = -10**9
        self.sim_errors: int = 0

        # Per-NPC visual/game overlays synced with npc_bench internals
        self.head_yaw: dict[str, float] = {
            nid: self.built.world.bodies[nid].facing for nid in CAST_ORDER
        }
        self.last_thought: dict[str, str] = {
            nid: f"Starting shift as {self.built.cards_by_npc[nid].role_title}." for nid in CAST_ORDER
        }
        self.last_game_action: dict[str, dict[str, Any]] = {
            nid: {"cmd": "none", "target": "", "value": 0.0} for nid in CAST_ORDER
        }
        self.interrupted_until: dict[str, int] = {}
        self.recoil_until: dict[str, int] = {}
        self.weapon_drawn_until: dict[str, int] = {}
        self.shuttered_npcs: set[str] = set()
        self.active_speech: dict[str, dict[str, Any]] = {}
        self.open_trades: dict[str, dict[str, Any]] = {}
        self.map_pins: list[dict[str, Any]] = []
        self.journal: list[dict[str, Any]] = [
            {
                "id": "j0",
                "tick": 0,
                "kind": "lore",
                "title": "Saltmere Wharf — Grain Curfew",
                "text": "The barley barges sank three weeks ago. Watch rings the curfew bell at dusk; talk to locals, trade wares, or uncover what's locked inside the Bonded Grain Shed.",
            }
        ]
        self._journal_seq = 1

        # Cursor into harness.events / speech_records / game_action_log so we emit each discrete event once
        self._seen_events = 0
        self._seen_speeches = 0
        self._seen_game_actions = 0

        # Connected WebSocket subscriber queues
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._sim_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._step_lock = asyncio.Lock()

        # 30 Hz pacing / streaming telemetry
        self._start_mono = time.perf_counter()
        self._sim_hz_ema: float = 0.0
        self._last_tick_mono: Optional[float] = None
        self.sim_ticks: int = 0
        self.sim_resyncs: int = 0
        self.step_ms_ema: float = 0.0
        self.frame_ms_ema: float = 0.0

        # build_state_frame caches: static card fields (per world) + 10 Hz slow inspector metadata
        self._static_npc_meta: dict[str, dict[str, Any]] = {}
        self._slow_npc_meta: dict[str, dict[str, Any]] = {}
        self._slow_meta_tick: int = -10**9
        self._slow_meta_dirty: set[str] = set()

        # Gameplay layers: combat & vitals, ground loot, world interactables, Curfew Conspiracy story
        self.story = StoryDirector({nid: self.built.cards_by_npc[nid].name for nid in CAST_ORDER})
        self.combat = CombatSystem(self.built.world, self.built.harness, self.built.cards_by_npc, self.inventory,
                                   host=self, npc_ids=list(CAST_ORDER))
        self.pickups: list[GroundPickup] = []
        self.interactables: list[WorldInteractable] = build_interactables()
        self._pickup_seq = 0
        self._dodge_sync_until_tick = -1
        self._pending_reactions: list[tuple[str, str, int]] = []
        self._last_strike_reaction: dict[str, int] = {}
        self._last_witness_tick: dict[str, int] = {}
        self.s2_worker.story_context_fn = self._story_l3_for_request

        # Living harbor: flowing clock + role shifts, NPC<->NPC social life, dynamic events, law & reactivity.
        self._law_report_tick: dict[str, int] = {}
        self.law = LawSystem(self)
        self.living = LivingWorldDirector(self)
        self.clock = self.living.clock
        self.social = NpcSocialDirector(self)
        self.world_events = WorldEventDirector(self)

        # Run 3 settle ticks so beliefs/LOD/routines are populated before the first client connects
        for _ in range(3):
            self.built.harness.step()
        self._sync_cursors()

    # ------------------------------------------------------------------ legacy inventory view
    @property
    def player_inventory(self) -> list[str]:
        """Backwards-compatible ``list[str]`` of display names (one per unit + favour tokens)."""
        return self.inventory.to_legacy_names()

    @player_inventory.setter
    def player_inventory(self, names: Sequence[str]) -> None:
        self.inventory.load_legacy_names(names)

    def _build_fresh(self, seed: int) -> BuiltWorld:
        # Placeholder proxy replaced right after worker construction or re-bound on reset
        dummy_s2: Any = getattr(self, "s2_proxy", None)
        if dummy_s2 is None:
            class _InitStub(BaseSystem2Brain):
                def think(self, req: System2Request) -> IntentPacket:
                    aff = req.affordances[0]
                    return IntentPacket("silent", aff.action_type, EscalationStage.ROUTINE_AMBIENT,
                                        {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
                                        aff.target_id, aff.target_pos, None, req.tick)
            dummy_s2 = _InitStub()
        return build_saltmere_world(self.nav_s1, dummy_s2, seed=seed, prompt_mode="lean")

    # ------------------------------------------------------------------ navigation / door physics
    def _bind_navigation(self) -> None:
        """(Re)bind the nav grid + assist layer to the current world (init and world reset)."""
        self.nav_s1.bind(self.built.world, rebuild=False)
        self._door_physics_sig = {}
        self._sync_door_physics(force=True)

    def _sync_door_physics(self, *, force: bool = False) -> bool:
        """Closed doors block movement; rebuild every nav raster whenever a door opens / closes / locks."""
        w = self.built.world
        changed = force
        for door in w.doors():
            is_open = bool(door.metadata.get("open", False))
            locked = bool(door.metadata.get("locked", False))
            should_block = not is_open
            if door.blocks_movement != should_block:
                door.blocks_movement = should_block
                changed = True
            sig = (is_open, locked)
            if self._door_physics_sig.get(door.obstacle_id) != sig:
                self._door_physics_sig[door.obstacle_id] = sig
                changed = True
        if not changed:
            return False
        self.nav_grid.rebuild(w)
        self.nav_s1.invalidate_paths()
        h = self.built.harness
        if h.nav is not None:
            # Keep npc_bench's own 0.5 m planner (EgoSpatial / affordances) in step with the gate.
            h.nav = NavGrid.from_world(w)
            if h.affordance_filter is not None and hasattr(h.affordance_filter, "_nav"):
                h.affordance_filter._nav = h.nav
        layout = self.built.layout_meta
        for col in layout.get("colliders", ()):
            ob = w.obstacles.get(col["id"])
            if ob is not None:
                col["blocks_movement"] = bool(ob.blocks_movement)
        for d in layout.get("doors", ()):
            ob = w.obstacles.get(d["id"])
            if ob is not None:
                d["is_open"] = bool(ob.metadata.get("open", False))
                d["locked"] = bool(ob.metadata.get("locked", False))
        return True

    def _sync_cursors(self) -> None:
        h = self.built.harness
        self._seen_events = len(h.events)
        self._seen_speeches = len(h.speech_records)
        self._seen_game_actions = len(h.game_action_log)

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.s2_worker.start()
        self._sim_task = asyncio.create_task(self._sim_loop(), name="saltmere-30hz-loop")

    async def stop(self) -> None:
        self._running = False
        if self._sim_task is not None:
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
            self._sim_task = None
        self.s2_worker.stop()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, msg: dict[str, Any]) -> None:
        if not self._subscribers:
            return
        is_state = msg.get("type") == "state"
        for q in list(self._subscribers):
            if q.full():
                if is_state:
                    continue
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    # ------------------------------------------------------------------ 30 Hz Simulation Loop
    async def _sim_loop(self) -> None:
        """Deadline-paced 30 Hz loop: exactly ONE step per wakeup, never a catch-up burst."""
        dt_target = 1.0 / SIM_HZ_TARGET
        next_tick = time.perf_counter() + dt_target
        telemetry_tick = 0
        while self._running:
            now = time.perf_counter()
            await asyncio.sleep(max(0.0, next_tick - now))
            now = time.perf_counter()
            if now - next_tick > 0.05:
                # Fell badly behind (GC pause, blocking call): re-anchor instead of bursting steps.
                next_tick = now + dt_target
                self.sim_resyncs += 1
            else:
                next_tick += dt_target

            async with self._step_lock:
                t0 = time.perf_counter()
                try:
                    self._step_once()
                    t1 = time.perf_counter()
                    frame = self.build_state_frame()
                    t2 = time.perf_counter()
                    self._note_tick(t0, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0)
                    self._broadcast(frame)
                    telemetry_tick += 1
                    if telemetry_tick % 15 == 0:
                        self._broadcast(self.build_telemetry_event())
                except Exception:
                    self.sim_errors += 1
                    print(
                        f"[saltmere-engine] sim tick error (#{self.sim_errors}):\n{traceback.format_exc()}",
                        file=sys.stderr,
                        flush=True,
                    )

    def _note_tick(self, now: float, step_ms: float, frame_ms: float) -> None:
        self.sim_ticks += 1
        if self._last_tick_mono is not None:
            dt = now - self._last_tick_mono
            if dt > 1e-4:
                inst = 1.0 / dt
                self._sim_hz_ema = inst if self._sim_hz_ema == 0.0 else 0.9 * self._sim_hz_ema + 0.1 * inst
        self._last_tick_mono = now
        self.step_ms_ema = step_ms if self.step_ms_ema == 0.0 else 0.9 * self.step_ms_ema + 0.1 * step_ms
        self.frame_ms_ema = frame_ms if self.frame_ms_ema == 0.0 else 0.9 * self.frame_ms_ema + 0.1 * frame_ms

    def _step_once(self) -> None:
        h = self.built.harness
        w = self.built.world
        t = w.tick

        # 1. Update player kinematics from latest WASD vector (auto-stop after 0.35s without input)
        pb = w.bodies["player"]
        dx, dy, sprint = self.player_move_cmd
        if time.monotonic() - self.player_last_move_ts > 0.35:
            dx, dy, sprint = 0.0, 0.0, False
        if self.combat.downed:
            dx, dy, sprint = 0.0, 0.0, False
        sprint = sprint and self.combat.can_sprint()
        rolling = self.combat.is_player_dodging()
        # Doors may have been opened / locked by a command or a harness game_action since last tick.
        self._sync_door_physics()

        client_sync = self._client_player_pos is not None
        if client_sync:
            # Client-authoritative (validated) Kael: pin the validated pose and give the body the
            # client's true velocity so NPC perception / footsteps see Kael's real speed & facing,
            # while cmd_v == v so World.step never drags him with its acceleration limiter.
            self._apply_client_player_state(dx, dy, sprint)
        else:
            mag = math.hypot(dx, dy)
            if rolling or self.combat.downed:
                w.command_velocity("player", 0.0, 0.0, pb.facing)      # the roll moves Kael in combat.tick
            elif mag > 1e-4:
                speed = PLAYER_SPRINT_SPEED if sprint else PLAYER_WALK_SPEED
                vx, vy = (dx / mag) * speed, (dy / mag) * speed
                new_yaw = math.atan2(vy, vx)
                # Slide along walls / stalls / shoreline instead of pushing into them (no contact jitter).
                vx, vy = player_slide_velocity(pb.pos, (vx, vy), self.nav_grid.boxes, pb.radius)
                w.command_velocity("player", vx, vy, new_yaw)
                pb.facing = new_yaw
            else:
                w.command_velocity("player", 0.0, 0.0, pb.facing)

        # Keep player safely above south water boundary (unless on eastern pier walkway)
        if pb.y < 2.25 and not (15.45 <= pb.x <= 18.35):
            pb.y = 2.25

        # 2. Update S2 worker context (beat, superior-in-earshot flags, and active typing hold)
        if self.player_typing and (time.monotonic() - self.player_typing_ts) > 20.0:
            self.player_typing = False
        if self.player_typing:
            typing_target = self._resolve_target(self.focused_npc_id, max_dist=6.5)
            if typing_target is not None:
                self.living.keep_engaged(typing_target, t)
        if self.focused_npc_id is not None:
            fb = w.bodies.get(self.focused_npc_id)
            if fb is None or self.combat.is_npc_down(self.focused_npc_id) or \
                    math.hypot(fb.x - pb.x, fb.y - pb.y) > 6.8:
                self.focused_npc_id = None
            elif not self.player_typing and (t - self.last_player_chat_tick) > 30 * 3:
                # If Kael walks right up to a different NPC, naturally shift ambient focus away from the old one.
                fd = math.hypot(fb.x - pb.x, fb.y - pb.y)
                near = self._nearest_npc(max_dist=2.3)
                if near is not None and near != self.focused_npc_id:
                    nb = w.bodies[near]
                    if math.hypot(nb.x - pb.x, nb.y - pb.y) + 0.7 < fd:
                        self.focused_npc_id = near

        sup_flags: dict[str, bool] = {}
        for nid in CAST_ORDER:
            a = h.agents[nid]
            if a.view is not None:
                try:
                    _, aud = h.earshot_entries(a, t)
                    sup_flags[nid] = (aud == "superior_present")
                except Exception:
                    sup_flags[nid] = False
        self.s2_worker.set_context(beat=w.world_beat, superior_flags=sup_flags, player_typing=self.player_typing)

        # 3a. Drain live streamed S2 speech tokens for instant word-by-word bubble updates
        for tok_nid, delta in self.s2_worker.drain_token_deltas():
            cur = self.active_speech.get(tok_nid)
            if cur is None or not cur.get("streaming"):
                cur = {
                    "text": delta,
                    "started_tick": t,
                    "until_tick": t + 180,
                    "interrupted": False,
                    "streaming": True,
                }
                self.active_speech[tok_nid] = cur
            else:
                cur["text"] = str(cur.get("text", "")) + delta
                cur["until_tick"] = t + 180
            card = self.built.cards_by_npc.get(tok_nid)
            self._broadcast({
                "type": "speech_token",
                "npc_id": tok_nid,
                "name": card.name if card else tok_nid,
                "style": card.speech_style if card else "warm_colloquial",
                "delta": delta,
                "text": cur["text"],
            })

        # 3b. Drain completed async System 2 results and commit to SharedIntentBus + S1 Bridge!
        for res in self.s2_worker.drain_completed():
            self._commit_s2_result(res)

        # 3c. Sync engaged conversation holds into NavAssistedSystem1Proxy so talking NPCs stay planted & face Kael.
        engaged_map: dict[str, tuple[float, float]] = {}
        for nid in CAST_ORDER:
            if (self.living.is_engaged(nid, t) or self.s2_worker.is_thinking(nid)) and \
                    not self.living.combat_busy(nid) and not self.law.npc_busy(nid) and \
                    not self.combat.is_npc_down(nid):
                nb = w.bodies[nid]
                if math.hypot(nb.x - pb.x, nb.y - pb.y) <= 6.5:
                    engaged_map[nid] = pb.pos
        self.nav_s1.engaged_npcs = engaged_map

        # 4. Run one real 30 Hz npc_bench TickHarness step!
        self.combat.pre_physics()
        h.step()
        t_after = w.tick
        self._sync_door_physics()

        if client_sync:
            # Restore the validated client pose: World.step integrated v*DT and may have nudged Kael
            # via body separation; the client already accounted for this tick's motion.
            self._restore_client_player_state()

        # 4b. Authoritative combat & vitals (telegraphs, strikes, dodge roll, stamina), then loot & story clocks
        moving = math.hypot(dx, dy) > 1e-4
        self.combat.tick(t_after, sprinting=bool(sprint and moving), server_moves_player=not client_sync)
        self._flush_combat_reactions()
        self._auto_pickup_coins()
        self._apply_story_effects(self.story.tick(t_after, player_downed=self.combat.downed))
        self._tick_living(t_after)

        # Enforce player shoreline clamp after physics step too
        if pb.y < 2.25 and not (15.45 <= pb.x <= 18.35):
            pb.y = 2.25

        # 5. Update head-gaze anticipation (head turns toward attention target before body pivots!)
        self._update_head_gaze(t_after)

        # 6. Expire finished speech bubbles
        for nid in list(self.active_speech):
            if t_after >= self.active_speech[nid]["until_tick"]:
                self.active_speech.pop(nid, None)

        # 7. Emit any new engine events (speech, interrupts, game_actions, witness reports)
        self._process_harness_events()

    # ------------------------------------------------------------------ living harbor
    def _tick_living(self, t: int) -> None:
        """Clock -> law -> events -> social -> shifts.  All cheap, perception-gated, never touch S2."""
        w = self.built.world
        due = self.clock.advance(t, w.world_beat)
        if due is not None:
            self._cmd_shift_beat(due, source="clock")
        self.law.update(t)
        self.world_events.update(t)
        self.social.update(t)
        self.living.update(t)

    def _note_player_engaged(self, nid: Optional[str]) -> None:
        """Kael addressed ``nid`` directly: it stops chit-chat / scenes and holds still to talk."""
        if not nid or nid not in self.built.harness.agents:
            return
        t = self.built.world.tick
        self.living.note_player_engaged(nid, t)
        self.social.on_player_engaged(nid)
        self.world_events.on_player_engaged(nid, t)

    def emit_ambient_speech(self, nid: str, text: str, *, tone: str = "casual", partner_id: Optional[str] = None,
                            event_id: Optional[str] = None, loud: bool = False) -> bool:
        """Ambient / reactive NPC line: bubble + ``speech`` event only when Kael is within earshot of the tone."""
        w = self.built.world
        if nid not in w.bodies or self.combat.is_npc_down(nid) or not text:
            return False
        b, pb = w.bodies[nid], w.bodies["player"]
        d = math.hypot(b.x - pb.x, b.y - pb.y)
        r = TONE_RADIUS.get(tone, 9.0)
        if d > r * (2.0 if tone == "whisper" else 1.0):
            return False
        shown = text if d <= r else "*low whispers*"
        t = w.tick
        self.active_speech[nid] = {
            "text": shown, "started_tick": t, "until_tick": t + max(75, min(180, int(len(shown) * 1.6) + 50)),
            "interrupted": False, "ambient": True,
        }
        card = self.built.cards_by_npc[nid]
        self._broadcast({
            "type": "speech",
            "tick": t,
            "npc_id": nid,
            "name": card.name,
            "role_title": card.role_title,
            "archetype": card.archetype.value,
            "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(nid, card.archetype.value),
            "style": card.speech_style,
            "text": shown,
            "thought": self.last_thought.get(nid, ""),
            "loud": bool(loud or tone == "shout"),
            "game_action": dict(DEFAULT_LAST_GAME_ACTION),
            "pos": [round(b.x, 2), round(b.y, 2)],
            "ambient": True,
            "tone": tone,
            "partner_id": partner_id,
            "event_id": event_id,
        })
        if loud or tone == "shout":
            self._broadcast({"type": "acoustic_ring", "tick": t, "x": round(b.x, 2), "y": round(b.y, 2),
                             "radius": 10.0, "kind": "shout", "source_id": nid, "label": card.name})
        return True

    def _report_crime(self, kind: str, victim: Optional[str], origin: tuple[float, float]) -> None:
        t = self.built.world.tick
        key = f"{kind}:{victim}"
        if t - self._law_report_tick.get(key, -10**9) < 90:
            return
        self._law_report_tick[key] = t
        self.law.report_crime(kind, victim, origin, t)

    def _cmd_social(self, verb: str, target_npc_id: Optional[str]) -> None:
        self.law.handle_social(verb, target_npc_id)

    # ------------------------------------------------------------------ Client-synced player
    def _resolve_player_point(self, x: float, y: float, radius: float) -> tuple[float, float]:
        """Circle-vs-AABB push-out against every blocking obstacle (closed shed_gate included),
        world bounds and the south shoreline (mirrors World.step / the Bevy CollisionWorld)."""
        boxes = [o.box for o in self.built.world.obstacles.values() if o.blocks_movement]
        for _ in range(4):
            moved = False
            for (x0, y0, x1, y1) in boxes:
                cx = min(max(x, x0), x1)
                cy = min(max(y, y0), y1)
                ddx, ddy = x - cx, y - cy
                d = math.hypot(ddx, ddy)
                if d >= radius:
                    continue
                moved = True
                if d < 1e-9:
                    pens = ((x - x0, -1.0, 0.0), (x1 - x, 1.0, 0.0), (y - y0, 0.0, -1.0), (y1 - y, 0.0, 1.0))
                    pen, nx, ny = min(pens, key=lambda q: q[0])
                    x += nx * (pen + radius)
                    y += ny * (pen + radius)
                else:
                    x += ddx / d * (radius - d)
                    y += ddy / d * (radius - d)
            nx_, ny_ = min(max(x, WORLD_MIN_XY), WORLD_MAX_XY), min(max(y, WORLD_MIN_XY), WORLD_MAX_XY)
            if ny_ < SHORE_Y and not (PIER_X[0] <= nx_ <= PIER_X[1]):
                ny_ = SHORE_Y
            if (nx_, ny_) != (x, y):
                moved = True
                x, y = nx_, ny_
            if not moved:
                break
        return x, y

    def _validate_client_player_pos(self, tx: float, ty: float) -> tuple[float, float]:
        """Clamp a client-reported position to <= 0.85 m from the current body and sweep it through
        the colliders in small sub-steps (slides along walls, never tunnels, never teleports)."""
        pb = self.built.world.bodies["player"]
        sx, sy = pb.x, pb.y
        ddx, ddy = tx - sx, ty - sy
        d = math.hypot(ddx, ddy)
        max_step = self.client_sync_max_step()
        if d > max_step:
            ddx, ddy = ddx * max_step / d, ddy * max_step / d
            d = max_step
        n = max(1, math.ceil(d / CLIENT_SYNC_SUBSTEP_M))
        x, y = self._resolve_player_point(sx, sy, pb.radius)
        for _ in range(n):
            x, y = self._resolve_player_point(x + ddx / n, y + ddy / n, pb.radius)
        return x, y

    def client_sync_max_step(self) -> float:
        """0.85 m anti-teleport clamp, relaxed to 1.35 m while a client-predicted dodge roll is in flight."""
        if self.combat.is_player_dodging() or self.built.world.tick <= self._dodge_sync_until_tick:
            return CLIENT_SYNC_DODGE_MAX_STEP_M
        return CLIENT_SYNC_MAX_STEP_M

    def _accept_client_player_pos(self, tx: float, ty: float, yaw: Optional[float], dx: float, dy: float) -> None:
        w = self.built.world
        pb = w.bodies["player"]
        if self.combat.downed:
            # A downed Kael stays where he fell until respawn; keep the pinned pose authoritative.
            self._client_player_pos = (pb.x, pb.y, pb.facing)
            return
        self._sync_door_physics()
        x, y = self._validate_client_player_pos(tx, ty)
        if math.hypot(x - tx, y - ty) > 1e-3:
            self.client_sync_corrections += 1
        if yaw is None:
            yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else pb.facing
        yaw = _wrap_angle(yaw)
        self._client_player_pos = (x, y, yaw)
        pb.x, pb.y = x, y
        pb.facing = yaw
        pb.cmd_facing = yaw

    def _apply_client_player_state(self, dx: float, dy: float, sprint: bool) -> None:
        assert self._client_player_pos is not None
        w = self.built.world
        pb = w.bodies["player"]
        x, y, yaw = self._client_player_pos
        x, y = self._resolve_player_point(x, y, pb.radius)      # a door may have shut on Kael
        self._client_player_pos = (x, y, yaw)
        mag = math.hypot(dx, dy)
        if mag > 1e-4:
            speed = PLAYER_SPRINT_SPEED if sprint else PLAYER_WALK_SPEED
            tvx, tvy = player_slide_velocity((x, y), (dx / mag * speed, dy / mag * speed), self.nav_grid.boxes, pb.radius)
        else:
            tvx, tvy = 0.0, 0.0
        # Ramp exactly like the client predictor (PLAYER_ACCEL + instant reversal guard), so NPCs
        # perceive Kael's realistic speed.
        cvx, cvy = self._client_player_vel
        if mag > 1e-4:
            ux, uy = dx / mag, dy / mag
            along = cvx * ux + cvy * uy
            if along < 0.0:
                cvx, cvy = cvx - ux * along, cvy - uy * along
        ex, ey = tvx - cvx, tvy - cvy
        e = math.hypot(ex, ey)
        max_dv = PLAYER_ACCEL * DT
        if e > max_dv:
            ex, ey = ex * max_dv / e, ey * max_dv / e
        cvx, cvy = cvx + ex, cvy + ey
        if math.hypot(cvx, cvy) < 1e-3:
            cvx, cvy = 0.0, 0.0
        self._client_player_vel = (cvx, cvy)
        # Pre-compensate World.step's v*DT integration so physics lands Kael exactly on the validated
        # pose: body separation then shoves NPCs from where Kael really is, not one tick ahead.
        px, py = x - cvx * DT, y - cvy * DT
        if self._resolve_player_point(px, py, pb.radius) != (px, py):
            px, py = x, y
        pb.x, pb.y = px, py
        pb.vx, pb.vy = cvx, cvy
        pb.facing = yaw
        w.command_velocity("player", cvx, cvy, yaw)

    def _restore_client_player_state(self) -> None:
        assert self._client_player_pos is not None
        pb = self.built.world.bodies["player"]
        x, y, yaw = self._client_player_pos
        pb.x, pb.y = x, y
        pb.vx, pb.vy = self._client_player_vel
        pb.cmd_vx, pb.cmd_vy = self._client_player_vel
        pb.facing = yaw
        pb.cmd_facing = yaw

    def _update_head_gaze(self, t: int) -> None:
        h = self.built.harness
        w = self.built.world
        pb = w.bodies["player"]
        active_talker_pos: Optional[tuple[float, float]] = None
        if t - self.last_player_chat_tick <= 90:
            active_talker_pos = pb.pos
        else:
            for sp_nid, sp in self.active_speech.items():
                if sp_nid in w.bodies and not sp.get("ambient"):
                    active_talker_pos = w.bodies[sp_nid].pos
                    break
        for nid in CAST_ORDER:
            body = w.bodies[nid]
            a = h.agents[nid]
            target_yaw = body.facing
            # Look toward player if engaged, nearby & visible, or toward active intent target
            intent = a.bus.active_intent
            partner = self.living.meta[nid].partner_id if nid in self.living.meta else None
            pdist = math.hypot(pb.x - body.x, pb.y - body.y)
            if (self.living.is_engaged(nid, t) or self.s2_worker.is_thinking(nid)) and pdist <= 6.5:
                target_yaw = math.atan2(pb.y - body.y, pb.x - body.x)
            elif partner and partner != "player" and partner in w.bodies and pdist > 2.5:
                ob = w.bodies[partner]
                target_yaw = math.atan2(ob.y - body.y, ob.x - body.x)
            elif a.view is not None and "player" in a.view.visible_now and pdist <= 5.5:
                target_yaw = math.atan2(pb.y - body.y, pb.x - body.x)
            elif active_talker_pos is not None and math.hypot(active_talker_pos[0] - body.x, active_talker_pos[1] - body.y) <= 5.5:
                # Bystanders in earshot subtly glance toward an active conversation (Rockstar crowd awareness).
                target_yaw = math.atan2(active_talker_pos[1] - body.y, active_talker_pos[0] - body.x)
            elif intent is not None and intent.target_pos is not None:
                tx, ty = intent.target_pos
                if math.hypot(tx - body.x, ty - body.y) > 0.25:
                    target_yaw = math.atan2(ty - body.y, tx - body.x)
            prev = self.head_yaw.get(nid, body.facing)
            # Clamp head offset to +/- 65 deg from body facing for natural neck anatomy
            rel = _wrap_angle(target_yaw - body.facing)
            clamped = _wrap_angle(body.facing + max(-1.13, min(1.13, rel)))
            self.head_yaw[nid] = _lerp_angle(prev, clamped, 0.28)

    def _commit_s2_result(self, res: S2CompletedResult) -> None:
        h = self.built.harness
        w = self.built.world
        t = w.tick
        a = h.agents.get(res.npc_id)
        if a is None:
            return
        if self.combat.is_npc_down(res.npc_id):
            return                                        # knocked out cold: no thoughts, no words

        self.last_thought[res.npc_id] = res.thought
        self._slow_meta_dirty.add(res.npc_id)
        pkt = replace(res.packet, issued_tick=t)

        # Push 2560-d hidden state vector h_t directly into BridgedSystem1Wrapper!
        if res.hidden_vec is not None:
            self.s1.push_latent(res.npc_id, res.hidden_vec, t)

        # Validate affordance against current tick (keep speech & game_action intact even if affordance shifted slightly)
        valid, _reason = AffordanceFilter.validate_intent(pkt, a.affordances)
        if not valid and a.affordances:
            fallback_aff = next((af for af in a.affordances if af.action_type == "converse"), a.affordances[0])
            pkt = replace(
                pkt,
                intent=fallback_aff.action_type,
                target_id=fallback_aff.target_id,
                target_pos=fallback_aff.target_pos,
            )

        # Ensure Tier 0 foreground when directly speaking with the player so TickHarness releases speech cleanly
        if res.forced_direct and pkt.mode == "speak" and pkt.say:
            a.tier = LODTier.TIER_0_FOREGROUND

        a.bus.publish_intent(pkt, t)
        a.last_s2_tick = t

        # Record rolling L3 dialogue turn ONLY for direct player turns (never duplicate via background thoughts).
        if res.forced_direct and res.player_prompt:
            self.s2_worker.record_exchange(res.npc_id, res.player_prompt, pkt.say if pkt.mode == "speak" else None)

        # If direct player reply & bark cooldown or tier would suppress it, still guarantee clean delivery
        if res.forced_direct and pkt.mode == "speak" and pkt.say:
            # Refresh conversation hold AFTER the NPC replies so Kael has full time to read & follow up.
            if pkt.escalation < EscalationStage.ACTIVE_CRISIS and not self.living.combat_busy(res.npc_id):
                self.living.note_player_engaged(res.npc_id, t)
            # Broadcast immediate speech bubble + sound event
            self._deliver_npc_speech(a, pkt, t)
            if not pkt.game_action.is_none:
                self._execute_game_action_effects(a, pkt.game_action, t, from_harness=False,
                                                  aggression=float(pkt.stance.get("aggression", 0.0)))

        # Curfew Conspiracy: the NPC's own committed decision (action, stance, words, earshot) may branch the story
        self._evaluate_story_decision(a, pkt, res.player_prompt, t)

    # ------------------------------------------------------------------ story integration
    def _decision_context(self, a: NPCAgent, pkt: Optional[IntentPacket], player_prompt: str, t: int) -> DecisionContext:
        rel = a.memory.relationship("player")
        earshot: tuple[str, ...] = ()
        if a.view is not None:
            try:
                earshot = tuple(get_within_earshot(a.view, t))
            except Exception:
                earshot = ()
        st = self.combat.npcs.get(a.npc_id)
        ga = pkt.game_action if pkt is not None else GameAction()
        return DecisionContext(
            npc_id=a.npc_id,
            tick=t,
            cmd=ga.cmd,
            cmd_target=ga.target,
            cmd_value=float(ga.value),
            stance=dict(pkt.stance) if pkt is not None else {},
            trust=float(rel.trust),
            grudge=float(rel.grudge),
            fear=float(rel.fear),
            within_earshot=earshot,
            say=(pkt.say or "") if pkt is not None else "",
            player_prompt=player_prompt or "",
            hostile=a.npc_id in self.combat.hostile_npcs,
            downed=bool(st and st.downed),
            surrendered=bool(st and st.surrendered),
            player_items=frozenset(self.inventory.item_ids()),
        )

    def _evaluate_story_decision(self, a: NPCAgent, pkt: Optional[IntentPacket], player_prompt: str, t: int) -> list[dict[str, Any]]:
        ctx = self._decision_context(a, pkt, player_prompt, t)
        effects = self.story.evaluate_npc_decision(ctx)
        self._apply_story_effects(effects, source_npc=a.npc_id)
        return effects

    def _story_l3_for_request(self, req: System2Request) -> str:
        """Per-NPC story/goal/item/combat block for L3_private_tail (sim thread, at enqueue time)."""
        nid = req.npc_id
        block = self.story.format_npc_story_l3(nid, t=req.tick, within_earshot=req.within_earshot)
        st = self.combat.npcs.get(nid)
        if st is not None:
            bits: list[str] = []
            if st.downed:
                bits.append("you are knocked out")
            elif st.surrendered:
                bits.append("you surrendered to Kael")
            elif nid in self.combat.hostile_npcs:
                bits.append("you are fighting Kael")
            if st.hp < st.max_hp and not st.downed:
                bits.append(f"hurt {int(st.hp)}/{int(st.max_hp)} hp")
            if bits:
                block = (block + "\n" if block else "") + "Combat: " + ", ".join(bits) + "."
        extra: list[str] = []
        try:
            extra.append(self.living.l3_line(nid))
            extra.extend(self.world_events.l3_lines(nid))
            extra.extend(self.social.l3_lines(nid)[-1:])
            extra.extend(self.law.l3_lines(nid))
        except Exception:
            pass
        extra = [x for x in extra if x][:5]
        if extra:
            block = (block + "\n" if block else "") + "\n".join(x[:150] for x in extra)
        return block

    def _apply_story_effects(self, effects: Sequence[Mapping[str, Any]], *, source_npc: Optional[str] = None) -> None:
        w = self.built.world
        h = self.built.harness
        t = w.tick
        for fx in effects:
            kind = fx.get("kind")
            if kind == "give_player_item":
                iid = str(fx["item_id"])
                self.inventory.add(iid, 1)
                by = fx.get("by")
                by_name = self.built.cards_by_npc[by].name if by in self.built.cards_by_npc else "someone"
                self._broadcast({"type": "toast", "kind": "item", "text": f"{by_name} gave you {ITEM_CATALOG[iid].name}!"})
                self._broadcast({"type": "item_gained", "item_id": iid, "name": ITEM_CATALOG[iid].name,
                                 "icon": ITEM_CATALOG[iid].icon, "from": by})
            elif kind == "take_player_item":
                iid = str(fx["item_id"])
                if self.inventory.remove(iid, 1):
                    to = fx.get("to")
                    if to in w.bodies:
                        w.give_item(to, f"story:{iid}")
            elif kind == "silver":
                amt = int(fx.get("amount") or 0)
                self.player_silver += amt
                self._broadcast({"type": "toast", "kind": "coin", "text": f"+{amt} silver"})
            elif kind == "unlock_gate":
                self._open_shed_gate(str(fx.get("by") or ""), journal=True)
            elif kind == "set_beat":
                if w.world_beat != fx.get("beat"):
                    self._cmd_shift_beat(str(fx["beat"]))
            elif kind == "curfew_bell":
                w.emit_sound(None, "shout", (15.0, 10.6), {"kind_detail": "alarm_bell", "tags": {"alarm": True}},
                             radius=16.0)
                self._broadcast({"type": "acoustic_ring", "tick": t, "x": 15.0, "y": 10.6, "radius": 16.0,
                                 "kind": "bell", "source_id": "curfew_bell", "label": "CURFEW BELL"})
            elif kind == "hostile":
                for nid in fx.get("npc_ids", ()):
                    self.combat.make_hostile(nid, str(fx.get("reason") or "story"), t)
            elif kind == "shutter_stalls":
                for nid in fx.get("npc_ids", ()):
                    self._shutter_stall(nid)
            elif kind == "npc_memory":
                nid = fx.get("npc_id")
                if nid in h.agents and (not fx.get("witnessed_only") or self._npc_perceives_player(nid)):
                    h.agents[nid].memory.log_player_episode(str(fx.get("text")), t, salience=0.85,
                                                            valence=float(fx.get("valence", -0.5)),
                                                            tags=("story",))
                    self._slow_meta_dirty.add(nid)
            elif kind == "npc_intent":
                nid, tgt = fx.get("npc_id"), fx.get("target_id")
                if nid in h.agents and tgt in w.bodies and not self.combat.is_npc_down(nid):
                    tb = w.bodies[tgt]
                    h.agents[nid].bus.publish_intent(IntentPacket(
                        mode="silent", intent=str(fx.get("intent") or "approach"),
                        escalation=EscalationStage.WARNING_DEFUSABLE,
                        stance={"fear": 0.1, "trust": 0.4, "urgency": 0.85, "aggression": 0.5},
                        target_id=tgt, target_pos=(tb.x, tb.y), say=None, issued_tick=t, game_action=GameAction(),
                    ), t)
            elif kind == "journal":
                self._add_journal("story", str(fx.get("title")), str(fx.get("text")))
            elif kind == "branch":
                decider = self.built.cards_by_npc[source_npc].name if source_npc in self.built.cards_by_npc else ""
                story_wire = self.story.to_wire(self.inventory.item_ids(), factions=self._faction_standings())
                self._broadcast({"type": "story_branch", "event": "branch", "tick": t, "branch": fx["branch"],
                                 "title": fx["title"], "act": fx.get("act"), "why": fx.get("why", ""),
                                 "reason": fx.get("why", ""), "decided_by": decider,
                                 "ending": story_wire.get("ending"), "story": story_wire})
                self._broadcast({"type": "toast", "kind": "story", "text": f"Story: {fx['title']}"})
            elif kind == "ending":
                decider = self.built.cards_by_npc[source_npc].name if source_npc in self.built.cards_by_npc else ""
                story_wire = self.story.to_wire(self.inventory.item_ids(), factions=self._faction_standings())
                self._broadcast({"type": "story_branch", "event": "ending", "tick": t, "branch": fx["ending_id"],
                                 "title": fx["title"], "act": fx.get("act"), "why": fx.get("why", ""),
                                 "reason": fx.get("why", ""), "decided_by": decider,
                                 "ending": story_wire.get("ending"), "story": story_wire})
                self._add_journal("ending", f"Ending Unlocked — {fx['title']}", str(fx.get("why", "")))
        if effects:
            self._slow_meta_dirty.update(CAST_ORDER)

    def _npc_perceives_player(self, nid: str) -> bool:
        w = self.built.world
        nb, pb = w.bodies[nid], w.bodies["player"]
        return w.can_see(nid, "player") or w.audible(nb.pos, pb.pos, 7.5)

    def _shutter_stall(self, nid: str) -> None:
        w = self.built.world
        a = self.built.harness.agents.get(nid)
        if a is None or self.combat.is_npc_down(nid):
            return
        self.shuttered_npcs.add(nid)
        self.open_trades.pop(nid, None)
        stall_id = a.profile.stall_id or ""
        if stall_id and stall_id in w.obstacles:
            w.obstacles[stall_id].metadata["locked"] = True
        self._broadcast({"type": "stall_state", "npc_id": nid, "stall_id": stall_id, "shuttered": True,
                         "refused": False, "name": self.built.cards_by_npc[nid].name})

    def _open_shed_gate(self, actor_id: str, *, journal: bool) -> bool:
        w = self.built.world
        gate = w.obstacles.get("shed_gate")
        if gate is None:
            return False
        was_locked = bool(gate.metadata.get("locked"))
        was_open = bool(gate.metadata.get("open"))
        actor = actor_id if actor_id in w.bodies else None
        if was_locked:
            w.set_door_locked("shed_gate", False, actor_id=actor)
        w.set_door("shed_gate", True, actor_id=actor)
        self._sync_door_physics()
        if not was_locked and was_open:
            return False
        name = "Kael" if actor_id == "player" else (self.built.cards_by_npc[actor_id].name
                                                    if actor_id in self.built.cards_by_npc else "Someone")
        self._broadcast({"type": "door_state", "door_id": "shed_gate", "locked": False, "is_open": True,
                         "actor_id": actor_id, "actor_name": name})
        if journal:
            self._add_journal("door", "Bonded Shed Gate Open", f"{name} unbarred the iron gate of the Bonded Grain Shed.")
        return True

    def _deliver_npc_speech(self, a: NPCAgent, pkt: IntentPacket, t: int) -> None:
        if not pkt.say:
            return
        card = self.built.cards_by_npc[a.npc_id]
        body = self.built.world.bodies[a.npc_id]
        duration_ticks = max(90, min(210, int(len(pkt.say) * 1.8) + 60))
        self.active_speech[a.npc_id] = {
            "text": pkt.say,
            "started_tick": t,
            "until_tick": t + duration_ticks,
            "interrupted": False,
        }
        a.bus.start_speech(pkt.say, t, pkt.issued_tick)
        loud = pkt.escalation in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS) or pkt.intent == "call_guards"
        self._broadcast({
            "type": "speech",
            "tick": t,
            "npc_id": a.npc_id,
            "name": card.name,
            "role_title": card.role_title,
            "archetype": card.archetype.value,
            "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(a.npc_id, card.archetype.value),
            "style": card.speech_style,
            "text": pkt.say,
            "thought": self.last_thought.get(a.npc_id, ""),
            "loud": loud,
            "game_action": pkt.game_action.to_dict(),
            "pos": [round(body.x, 2), round(body.y, 2)],
        })
        if loud:
            self._broadcast({
                "type": "acoustic_ring",
                "tick": t,
                "x": round(body.x, 2),
                "y": round(body.y, 2),
                "radius": 12.0,
                "kind": "alarm" if pkt.escalation == EscalationStage.ACTIVE_CRISIS else "shout",
                "source_id": a.npc_id,
                "label": card.name,
            })

    def _process_harness_events(self) -> None:
        h = self.built.harness
        w = self.built.world
        t = w.tick

        # 1. New speech records emitted by TickHarness itself
        while self._seen_speeches < len(h.speech_records):
            sr = h.speech_records[self._seen_speeches]
            self._seen_speeches += 1
            a = h.agents.get(sr.npc_id)
            if a is None:
                continue
            # Avoid duplicating if we just delivered the identical line on this tick
            cur = self.active_speech.get(sr.npc_id)
            cur_started = int(cur.get("started_tick", cur.get("start_tick", -999))) if cur else -999
            if cur and cur.get("text") == sr.text and t - cur_started <= 15:
                continue
            card = self.built.cards_by_npc[sr.npc_id]
            body = w.bodies[sr.npc_id]
            self.active_speech[sr.npc_id] = {
                "text": sr.text,
                "started_tick": t,
                "until_tick": t + max(90, min(195, int(len(sr.text) * 1.8) + 60)),
                "interrupted": False,
            }
            self._broadcast({
                "type": "speech",
                "tick": t,
                "npc_id": sr.npc_id,
                "name": card.name,
                "role_title": card.role_title,
                "archetype": card.archetype.value,
                "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(sr.npc_id, card.archetype.value),
                "style": card.speech_style,
                "text": sr.text,
                "thought": self.last_thought.get(sr.npc_id, ""),
                "loud": sr.loud,
                "game_action": self.last_game_action.get(sr.npc_id, {"cmd": "none", "target": "", "value": 0.0}),
                "pos": [round(body.x, 2), round(body.y, 2)],
            })
            if sr.loud:
                self._broadcast({
                    "type": "acoustic_ring",
                    "tick": t,
                    "x": round(body.x, 2),
                    "y": round(body.y, 2),
                    "radius": 12.0,
                    "kind": "alarm" if sr.kind == "crisis" else "shout",
                    "source_id": sr.npc_id,
                    "label": card.name,
                })

        # 2. New game_action records applied by TickHarness
        while self._seen_game_actions < len(h.game_action_log):
            rec = h.game_action_log[self._seen_game_actions]
            self._seen_game_actions += 1
            if rec.get("applied") and rec.get("cmd") != "none":
                a = h.agents.get(rec["npc"])
                if a is not None:
                    ga = GameAction(rec["cmd"], str(rec.get("target") or ""), float(rec.get("value") or 0.0))
                    self._execute_game_action_effects(a, ga, t, from_harness=True)

        # 3. Raw harness events (interrupts, witness reports)
        while self._seen_events < len(h.events):
            ev = h.events[self._seen_events]
            self._seen_events += 1
            etype = ev.get("type")
            if etype == "interrupt":
                nid = ev.get("npc")
                if nid in h.agents:
                    self._emit_interrupt_ui(nid, ev.get("event", "reflex"), bool(ev.get("truncated", False)), t)
            elif etype == "witness_report":
                nid = ev.get("npc")
                if nid in w.bodies:
                    b = w.bodies[nid]
                    self._broadcast({
                        "type": "acoustic_ring",
                        "tick": t,
                        "x": round(b.x, 2),
                        "y": round(b.y, 2),
                        "radius": 12.0,
                        "kind": "alarm",
                        "source_id": nid,
                        "label": self.built.cards_by_npc[nid].name,
                    })

    def _emit_interrupt_ui(self, npc_id: str, reason: str, truncated: bool, t: int) -> None:
        body = self.built.world.bodies[npc_id]
        pb = self.built.world.bodies["player"]
        dist = math.hypot(body.x - pb.x, body.y - pb.y)
        self.recoil_until[npc_id] = t + 24
        sp = self.active_speech.get(npc_id)
        clipped = ""
        if sp and not sp.get("interrupted"):
            words = sp["text"].split()
            clipped = " ".join(words[: max(2, len(words) // 2)]) + "—"
            sp["text"] = clipped
            sp["interrupted"] = True
            sp["until_tick"] = t + 75
            truncated = True
        # Show the prominent crimson [INTERRUPT] banner only for directly hit/truncated/close-range NPCs
        if not truncated and dist > 4.5 and reason not in ("shove", "attack"):
            return
        self.interrupted_until[npc_id] = t + 50
        card = self.built.cards_by_npc[npc_id]
        self._broadcast({
            "type": "interrupt",
            "tick": t,
            "npc_id": npc_id,
            "name": card.name,
            "reason": reason,
            "truncated": truncated,
            "clipped_text": clipped,
            "pos": [round(body.x, 2), round(body.y, 2)],
        })

    def _add_journal(self, kind: str, title: str, text: str) -> dict[str, Any]:
        entry = {
            "id": f"j{self._journal_seq}",
            "tick": self.built.world.tick,
            "kind": kind,
            "title": title,
            "text": text,
        }
        self._journal_seq += 1
        self.journal.append(entry)
        if len(self.journal) > 40:
            del self.journal[:-40]
        self._broadcast({"type": "journal_entry", "entry": entry})
        return entry

    def _execute_game_action_effects(self, a: NPCAgent, ga: GameAction, t: int, *, from_harness: bool,
                                     aggression: Optional[float] = None) -> None:
        """Translate validated npc_bench GameActions into rich server state & WebSocket events."""
        w = self.built.world
        nid = a.npc_id
        card = self.built.cards_by_npc[nid]
        body = w.bodies[nid]
        cmd = ga.cmd
        self.last_game_action[nid] = ga.to_dict()
        if self.combat.is_npc_down(nid):
            return
        if aggression is None:
            cur = a.bus.active_intent
            aggression = float(cur.stance.get("aggression", 0.0)) if cur is not None else 0.0
        if ga.target in ("player", "") and self.combat.should_turn_hostile_from_game_action(cmd, aggression):
            # S2 chose violence against Kael: the NPC enters telegraphed melee aggro.
            self.combat.make_hostile(nid, cmd, t)

        if cmd == "open_trade":
            mult = round(max(0.75, min(1.5, ga.value if ga.value > 0 else 1.0)), 2)
            base_wares = MERCHANT_WARES.get(nid, DEFAULT_WARES)
            wares = [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "base_price": item["base_price"],
                    "price": max(1, int(round(item["base_price"] * mult))),
                    "desc": item["desc"],
                }
                for item in base_wares
            ]
            trade_payload = {
                "npc_id": nid,
                "merchant_name": card.name,
                "role_title": card.role_title,
                "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(nid, "merchant"),
                "price_mult": mult,
                "wares": wares,
                "tick": t,
            }
            self.open_trades[nid] = trade_payload
            self._broadcast({"type": "trade_open", **trade_payload})

        elif cmd in ("unlock_door", "lock_door"):
            door_id = ga.target or "shed_gate"
            if door_id in w.obstacles:
                unlocking = (cmd == "unlock_door")
                if not from_harness:
                    w.set_door_locked(door_id, not unlocking, actor_id=nid)
                    w.set_door(door_id, unlocking, actor_id=nid)
                else:
                    # Also swing the physical gate open when unlocked so Kael can walk through!
                    w.set_door(door_id, unlocking, actor_id=nid)
                self._sync_door_physics()
                self._broadcast({
                    "type": "door_state",
                    "door_id": door_id,
                    "locked": not unlocking,
                    "is_open": unlocking,
                    "actor_id": nid,
                    "actor_name": card.name,
                })
                verb = "unlocked and unbarred" if unlocking else "bolted shut"
                self._add_journal("door", f"Bonded Shed Gate {'Open' if unlocking else 'Locked'}", f"{card.name} {verb} the iron gate of the Bonded Grain Shed.")

        elif cmd in ("close_shop", "refuse_service"):
            if cmd == "close_shop":
                self.shuttered_npcs.add(nid)
                if not from_harness:
                    w.lock_stall(nid)
            self.open_trades.pop(nid, None)
            stall_id = a.profile.stall_id or ""
            self._broadcast({
                "type": "stall_state",
                "npc_id": nid,
                "stall_id": stall_id,
                "shuttered": cmd == "close_shop",
                "refused": cmd == "refuse_service",
                "name": card.name,
            })
            self._broadcast({
                "type": "toast",
                "kind": "warn",
                "text": f"{card.name} {'slammed the stall shutters!' if cmd == 'close_shop' else 'refused you service.'}",
            })

        elif cmd in ("report_crime", "pull_alarm"):
            radius = 12.0
            pb = w.bodies["player"]
            lkp_pos = (round(pb.x, 2), round(pb.y, 2))
            if a.view is not None and "player" in a.view.lkps:
                lp = a.view.lkps["player"].last_known_pos
                lkp_pos = (round(lp[0], 2), round(lp[1], 2))
            if not from_harness:
                report = {"subject_id": "player", "crime": "attack", "lkp": lkp_pos, "lkp_tick": t}
                w.emit_sound(
                    nid,
                    "shout",
                    body.pos,
                    {"text": "Harbor Watch! Over here!", "report": report, "tags": {"alarm": True, "intent": cmd}, "speaker_role": card.archetype.value},
                    radius=radius,
                )
            self._broadcast({
                "type": "acoustic_ring",
                "tick": t,
                "x": round(body.x, 2),
                "y": round(body.y, 2),
                "radius": radius,
                "kind": "alarm",
                "source_id": nid,
                "label": f"{card.name} — WATCH ALARM!",
            })
            # Dispatch ONLY guards strictly within acoustic earshot radius (zero telepathy!)
            alerted_guards: list[str] = []
            for gid in CAST_ORDER:
                ga_agent = self.built.harness.agents[gid]
                if ga_agent.archetype is not Archetype.GUARD or gid == nid:
                    continue
                gb = w.bodies[gid]
                if w.audible(gb.pos, body.pos, radius):
                    alerted_guards.append(self.built.cards_by_npc[gid].name)
                    # Record LKP inside that guard's private belief store via sound perception
                    ga_agent.bus.publish_intent(
                        IntentPacket(
                            mode="silent",
                            intent="investigate",
                            escalation=EscalationStage.WARNING_DEFUSABLE,
                            stance={"fear": 0.1, "trust": 0.15, "urgency": 0.85, "aggression": 0.45},
                            target_id="player",
                            target_pos=lkp_pos,
                            say=None,
                            issued_tick=t,
                            game_action=GameAction(),
                        ),
                        t,
                    )
            if alerted_guards:
                self._add_journal("alarm", "Watch Alerted (In Earshot)", f"{card.name}'s shout reached {', '.join(alerted_guards)} — moving to last known position.")

        elif cmd in ("accept_bribe", "demand_toll"):
            amt = max(1, int(round(ga.value))) if ga.value > 0 else 5
            if self.player_silver >= amt:
                self.player_silver -= amt
                a.memory.log_player_episode(
                    f"paid me {amt} silver quietly on the quay",
                    t,
                    salience=0.65,
                    valence=0.55,
                    tags=("bribe_paid", "warm_trade"),
                )
                self._broadcast({"type": "toast", "kind": "coin", "text": f"Paid {amt} silver to {card.name}."})
                self._add_journal("favor", f"Silver Passed to {card.name}", f"Slipped {amt} silver to {card.name}. They look the other way.")
                # If keyholder took the bribe, also unlock shed_gate if it's still locked!
                if nid in KEYHOLDERS and w.obstacles["shed_gate"].metadata.get("locked"):
                    w.set_door_locked("shed_gate", False, actor_id=nid)
                    w.set_door("shed_gate", True, actor_id=nid)
                    self._sync_door_physics()
                    self._broadcast({
                        "type": "door_state",
                        "door_id": "shed_gate",
                        "locked": False,
                        "is_open": True,
                        "actor_id": nid,
                        "actor_name": card.name,
                    })
                    self._add_journal("door", "Bonded Shed Gate Unlatched", f"{card.name} quietly slipped the bolt on the Bonded Grain Shed gate.")

        elif cmd in ("give_reward", "offer_favor"):
            if cmd == "give_reward":
                bonus = max(3, int(round(ga.value))) if ga.value > 0 else 4
                self.player_silver += bonus
                reward_label = "Guild Grain Chit" if "grain" in ga.target else f"{bonus} Silver Coins"
                if "grain" in ga.target and not self.inventory.has("guild_grain_chit"):
                    self.inventory.add("guild_grain_chit", 1)
                self._broadcast({"type": "toast", "kind": "coin", "text": f"{card.name} rewarded you: {reward_label}!"})
                self._add_journal("reward", f"Reward from {card.name}", f"Received {reward_label} from {card.name}.")
            else:
                self.inventory.add_token(f"Favor: {card.name}")
                self._broadcast({"type": "toast", "kind": "info", "text": f"{card.name} offered a harbor favor."})
                self._add_journal("favor", f"Favor Offered by {card.name}", f"{card.name} owes you a good turn on Saltmere Wharf.")

        elif cmd in ("draw_weapon", "aim_warning", "shove_or_brawl", "attack_lethal"):
            self.weapon_drawn_until[nid] = t + 180
            body.armed = True
            self._broadcast({
                "type": "toast",
                "kind": "danger",
                "text": f"{card.name} {'drew their weapon!' if 'weapon' in cmd or 'aim' in cmd else 'struck back!'}",
            })
            if cmd == "shove_or_brawl":
                self._broadcast({"type": "camera_shake", "intensity": 8.0, "duration_ms": 220})

        elif cmd in ("spread_rumor", "mark_map_location"):
            if cmd == "mark_map_location":
                spot = self.built.world.spots.get(ga.target)
                pos = spot.pos if spot else (17.0, 4.0)
                label = self.built.canon.spot_nouns.get(spot.activity_type, ga.target) if spot else (ga.target or "Eastern Pier")
                pin = {
                    "id": f"pin_{t}_{nid}",
                    "x": round(pos[0], 2),
                    "y": round(pos[1], 2),
                    "label": label,
                    "by": card.name,
                    "tick": t,
                }
                self.map_pins = [p for p in self.map_pins if p["label"] != label][-5:] + [pin]
                self._add_journal("rumor", f"Map Marked: {label}", f"{card.name} marked {label} on your harbor chart.")
            else:
                self._broadcast({
                    "type": "acoustic_ring",
                    "tick": t,
                    "x": round(body.x, 2),
                    "y": round(body.y, 2),
                    "radius": 8.0,
                    "kind": "rumor",
                    "source_id": nid,
                    "label": f"Rumor from {card.name}",
                })
                self._add_journal("rumor", f"Wharf Rumor ({card.name})", f"{card.name} whispered word about you along the quay.")

    # ------------------------------------------------------------------ Helper: Manual S2 Request builder
    def _build_s2_request(self, a: NPCAgent, *, force_tier0: bool = False, extra_interrupt: Optional[InterruptEvent] = None) -> System2Request:
        h = self.built.harness
        w = self.built.world
        t = w.tick
        if force_tier0:
            a.tier = LODTier.TIER_0_FOREGROUND
        if a.view is None:
            a.view = a.beliefs.view(t)
        if a.decision is None:
            h.step()
        assert a.view is not None and a.decision is not None
        a.affordances = tuple(h.affordance_filter.compute(a.profile, w.bodies[a.npc_id].pos, a.view, t))
        a.legal_game_actions = h.compute_legal_game_actions(a, t)
        blocks = h.format_blocks(a, h.scene_context(), t)
        ivs = list(a.bus.drain_interrupts())
        if extra_interrupt is not None:
            ivs.append(extra_interrupt)
        return System2Request(
            npc_id=a.npc_id,
            archetype=a.archetype,
            profile=a.profile,
            tick=t,
            lod_tier=a.tier,
            force_silent=False if force_tier0 else (a.tier == LODTier.TIER_1_MIDGROUND),
            prompt=blocks,
            beliefs=a.view,
            affordances=a.affordances,
            relationships=a.memory.relationships(),
            activity=a.decision.activity,
            interrupts=tuple(ivs),
            current_intent=a.bus.active_intent,
            speaking=a.bus.is_speaking,
            self_pos=w.bodies[a.npc_id].pos,
            bark_check=BarkGate(a.memory, t),
            internal=a.internal.view() if a.internal is not None else InternalStateView(),
            within_earshot=get_within_earshot(a.view, t),
            legal_game_actions=a.legal_game_actions,
        )

    def _nearest_npc(self, max_dist: float = 5.5) -> Optional[str]:
        w = self.built.world
        pb = w.bodies["player"]
        fx, fy = math.cos(pb.facing), math.sin(pb.facing)
        best_id: Optional[str] = None
        best_score = max_dist + 1.0
        for nid in CAST_ORDER:
            if self.combat.is_npc_down(nid):
                continue
            b = w.bodies[nid]
            dx, dy = b.x - pb.x, b.y - pb.y
            d = math.hypot(dx, dy)
            if d >= max_dist:
                continue
            # Mild RDR2-style facing preference (up to 0.45 m advantage for whoever Kael is looking toward)
            align = (dx * fx + dy * fy) / d if d > 1e-4 else 1.0
            score = d - 0.45 * max(0.0, align)
            if score < best_score:
                best_score = score
                best_id = nid
        return best_id

    def _resolve_target(self, target_npc_id: Optional[str], max_dist: float = 6.0) -> Optional[str]:
        pb = self.built.world.bodies["player"]
        if target_npc_id and target_npc_id in self.built.harness.agents and not self.combat.is_npc_down(target_npc_id):
            nb = self.built.world.bodies[target_npc_id]
            if math.hypot(nb.x - pb.x, nb.y - pb.y) <= max_dist:
                return target_npc_id
        nearest = self._nearest_npc(max_dist=max_dist)
        if self.focused_npc_id and self.focused_npc_id in self.built.harness.agents and \
                not self.combat.is_npc_down(self.focused_npc_id):
            fb = self.built.world.bodies[self.focused_npc_id]
            fd = math.hypot(fb.x - pb.x, fb.y - pb.y)
            if fd <= max_dist:
                # If Kael walked closer to a different NPC right in front of them, prefer the closer NPC.
                if nearest is not None and nearest != self.focused_npc_id:
                    nb = self.built.world.bodies[nearest]
                    nd = math.hypot(nb.x - pb.x, nb.y - pb.y)
                    if nd <= 3.0 and nd + 0.35 < fd:
                        return nearest
                return self.focused_npc_id
        return nearest

    # ------------------------------------------------------------------ Client Commands
    async def handle_client_message(self, msg: Mapping[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "move":
            dx = float(msg.get("dx") or 0.0)
            dy = float(msg.get("dy") or 0.0)
            sprint = bool(msg.get("sprint", False))
            if not (math.isfinite(dx) and math.isfinite(dy)):
                dx, dy = 0.0, 0.0
            self.player_move_cmd = (dx, dy, sprint)
            self.player_last_move_ts = time.monotonic()
            cx, cy, cyaw = _finite_or_none(msg.get("x")), _finite_or_none(msg.get("y")), _finite_or_none(msg.get("yaw"))
            if cx is not None and cy is not None:
                self._accept_client_player_pos(cx, cy, cyaw, dx, dy)
            else:
                # Legacy client (no x/y): the server integrates dx/dy itself.
                self._client_player_pos = None
            seq = msg.get("seq")
            if seq is not None and not isinstance(seq, bool):
                try:
                    self.player_move_seq = int(seq)
                except (TypeError, ValueError):
                    pass
            return

        async with self._step_lock:
            if mtype == "interact":
                self._cmd_interact(msg.get("npc_id"), force_talk=bool(msg.get("force_talk", False)))
            elif mtype == "chat":
                self._cmd_chat(str(msg.get("text") or ""), msg.get("target_npc_id"))
            elif mtype == "action":
                self._cmd_action(str(msg.get("kind") or "stare"), msg.get("target_npc_id"))
            elif mtype == "shift_beat":
                self._cmd_shift_beat(msg.get("beat"))
            elif mtype == "buy_item":
                self._cmd_buy_item(str(msg.get("npc_id") or ""), str(msg.get("item_id") or ""))
            elif mtype == "reset_world":
                self._cmd_reset_world()
            elif mtype == "attack":
                self._cmd_attack(str(msg.get("kind") or "light"), _finite_or_none(msg.get("yaw")),
                                 _finite_or_none(msg.get("dx")), _finite_or_none(msg.get("dy")))
            elif mtype == "dodge":
                self._cmd_dodge(_finite_or_none(msg.get("dx")) or 0.0, _finite_or_none(msg.get("dy")) or 0.0)
            elif mtype == "block":
                self._cmd_block(bool(msg.get("active", True)))
            elif mtype == "use_item":
                self._cmd_use_item(str(msg.get("item_id") or ""), msg.get("target_npc_id"))
            elif mtype == "equip":
                self._cmd_equip(str(msg.get("item_id") or ""))
            elif mtype == "pickup":
                self._cmd_pickup(msg.get("pickup_id"))
            elif mtype == "interact_world":
                self._cmd_interact_world(msg.get("interactable_id"))
            elif mtype == "give_item":
                self._cmd_give_item(msg.get("npc_id") or msg.get("target_npc_id"), str(msg.get("item_id") or ""),
                                    mode=str(msg.get("mode") or "give"))
            elif mtype == "respawn":
                self._cmd_respawn()
            elif mtype == "social":
                self._cmd_social(str(msg.get("verb") or ""), msg.get("target_npc_id") or msg.get("npc_id"))
            elif mtype == "surrender":
                self.law.surrender()
            elif mtype == "typing":
                active = bool(msg.get("active", False))
                self.player_typing = active
                self.player_typing_ts = time.monotonic()
                if active:
                    tgt = self._resolve_target(msg.get("target_npc_id"), max_dist=6.5)
                    if tgt is not None:
                        self.focused_npc_id = tgt
                        self.living.keep_engaged(tgt, self.built.world.tick)

    # ------------------------------------------------------------------ combat commands
    def _cmd_attack(self, kind: str, yaw: Optional[float], dx: Optional[float], dy: Optional[float]) -> None:
        if yaw is None and dx is not None and dy is not None and math.hypot(dx, dy) > 1e-4:
            yaw = math.atan2(dy, dx)
        t = self.built.world.tick
        ok = self.combat.heavy_attack(t, yaw) if kind == "heavy" else self.combat.light_attack(t, yaw)
        if ok and self._client_player_pos is not None:
            x, y, _ = self._client_player_pos
            self._client_player_pos = (x, y, self.built.world.bodies["player"].facing)

    def _cmd_dodge(self, dx: float, dy: float) -> None:
        t = self.built.world.tick
        if self.combat.dodge(t, dx, dy):
            self._dodge_sync_until_tick = t + DODGE_TICKS + 6

    def _cmd_block(self, active: bool) -> None:
        self.combat.block(self.built.world.tick, active)

    def _cmd_respawn(self) -> None:
        if not self.combat.downed:
            self._broadcast({"type": "toast", "kind": "info", "text": "You're still on your feet."})
            return
        w = self.built.world
        pb = w.bodies["player"]
        self.combat.respawn()
        x, y = self._resolve_player_point(RESPAWN_POS[0], RESPAWN_POS[1], pb.radius)
        pb.x, pb.y = x, y
        pb.vx = pb.vy = pb.cmd_vx = pb.cmd_vy = 0.0
        pb.facing = pb.cmd_facing = -math.pi / 2
        pb.armed = False
        if self._client_player_pos is not None:
            self._client_player_pos = (x, y, pb.facing)
        self._client_player_vel = (0.0, 0.0)
        fine = min(RESPAWN_FINE, self.player_silver)
        self.player_silver -= fine
        self._broadcast({"type": "combat_event", "kind": "respawn", "tick": w.tick, "pos": [round(x, 2), round(y, 2)],
                         "fine": fine, "label": "BACK ON YOUR FEET"})
        self._add_journal("combat", "Woken at the Tarred Lantern",
                          f"Sorcha dragged you to the tavern doorway. The Watch fined you {fine} silver.")

    # ------------------------------------------------------------------ items
    def _cmd_equip(self, item_id: str) -> None:
        iid = resolve_item_id(item_id)
        if iid is None or not self.inventory.equip_weapon(iid):
            self._broadcast({"type": "toast", "kind": "warn", "text": "You can't equip that."})
            return
        self._broadcast({"type": "toast", "kind": "item", "text": f"Equipped {ITEM_CATALOG[iid].name}."})

    def _cmd_use_item(self, item_id: str, target_npc_id: Optional[str] = None) -> None:
        iid = resolve_item_id(item_id)
        if iid is None or not self.inventory.has(iid):
            self._broadcast({"type": "toast", "kind": "warn", "text": "You don't have that."})
            return
        it = ITEM_CATALOG[iid]
        t = self.built.world.tick
        if it.is_weapon:
            self._cmd_equip(iid)
            return
        if it.is_consumable:
            if self.combat.downed:
                return
            out = self.combat.use_consumable(it, t)
            self.inventory.remove(iid, 1)
            pb = self.built.world.bodies["player"]
            self._broadcast({"type": "combat_event", "kind": "consume", "tick": t, "item_id": iid,
                             "attacker_id": "player", "target_id": "player",
                             "x": round(pb.x, 2), "y": round(pb.y, 2),
                             "hp": out["hp"], "stamina": out["stamina"], "buff": out["buff"],
                             "label": f"+{int(out['hp'])} HP" if out["hp"] else it.name})
            if out["hp"] > 0 or out["stamina"] > 0:
                heal_lbl = f"+{int(round(out['hp']))} HP" if out["hp"] > 0 else f"+{int(round(out['stamina']))} STAM"
                self._broadcast({"type": "combat_event", "kind": "heal", "tick": t,
                                 "attacker_id": "player", "target_id": "player",
                                 "x": round(pb.x, 2), "y": round(pb.y, 2),
                                 "damage": out["hp"], "label": heal_lbl})
            if out["flashed"]:
                self._add_journal("combat", "Lantern Flash", "You smashed a flask of whale-oil at your feet; "
                                  f"{len(out['flashed'])} pursuer(s) reeled back, blinded.")
            return
        # Quest / key items: show it to whoever Kael is facing / focused on
        target = self._resolve_target(target_npc_id, max_dist=SHOW_ITEM_MAX_DIST_M)
        if target is None:
            self._broadcast({"type": "toast", "kind": "info", "text": f"{it.name}: {it.desc}"})
            return
        self._present_item(target, iid, "show")

    def _cmd_give_item(self, npc_id: Any, item_id: str, *, mode: str = "give") -> None:
        iid = resolve_item_id(item_id)
        if iid is None or not self.inventory.has(iid):
            self._broadcast({"type": "toast", "kind": "warn", "text": "You don't have that."})
            return
        mode = "show" if mode == "show" else "give"
        target = self._resolve_target(str(npc_id) if npc_id else None,
                                      max_dist=GIVE_ITEM_MAX_DIST_M if mode == "give" else SHOW_ITEM_MAX_DIST_M)
        if target is None:
            self._broadcast({"type": "toast", "kind": "info", "text": "Step closer to hand that over."})
            return
        self._present_item(target, iid, mode)

    def _present_item(self, nid: str, iid: str, mode: str) -> None:
        """Kael shows / hands an item to one NPC: perceived speech + private L3 note + a direct S2 turn."""
        h = self.built.harness
        w = self.built.world
        t = w.tick
        it = ITEM_CATALOG[iid]
        a = h.agents[nid]
        card = self.built.cards_by_npc[nid]
        self.focused_npc_id = nid
        self._note_player_engaged(nid)
        if self.law.on_item_shown(nid, iid):
            self._broadcast({"type": "toast", "kind": "item", "text": f"You show {card.name} the {it.name}."})
            return
        if it.is_consumable and mode == "give":
            # A gift of food / ale: the NPC keeps it, and remembers the kindness.
            self.inventory.remove(iid, 1)
            w.give_item(nid, f"gift:{iid}")
            a.memory.log_player_episode(f"gave me {it.name} as a gift", t, salience=0.75, valence=0.8,
                                        tags=("gift", "warm_trade"))
            self._slow_meta_dirty.add(nid)
        self.story.note_presented(nid, iid, mode, t)
        line = (f"Here, take this {it.name}." if mode == "give" else f"Look at this. {it.name}.")
        h.say("player", line, {"salience": 0.85, "item": iid, "present": mode}, addressed_to=nid)
        self._broadcast({"type": "toast", "kind": "item",
                         "text": f"You {'hand' if mode == 'give' else 'show'} {card.name} the {it.name}."})
        with self.s2_proxy.suppress(nid):
            h.step()
        req = self._build_s2_request(a, force_tier0=True)
        verb = "hands you" if mode == "give" else "shows you"
        self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint=f"({verb} the {it.name}) {line}")

    def _new_pickup(self, x: float, y: float, *, item_id: Optional[str] = None, silver: int = 0,
                    source: str = "", qty: int = 1) -> GroundPickup:
        self._pickup_seq += 1
        x, y = self._resolve_player_point(x, y, 0.2)
        pk = GroundPickup(f"loot_{self._pickup_seq}", x, y, item_id=item_id, qty=qty, silver=silver, source=source,
                          tick=self.built.world.tick)
        self.pickups.append(pk)
        self._broadcast({"type": "loot_drop", "pickup": pk.to_wire()})
        return pk

    def _collect_pickup(self, pk: GroundPickup) -> None:
        if pk not in self.pickups:
            return
        self.pickups.remove(pk)
        if pk.item_id:
            self.inventory.add(pk.item_id, pk.qty)
            if pk.item_id == "cooked_ledger":
                self.story.flags.discard("ledger_with_liesel")
                self.story.flags.add("ledger_with_kael")
        if pk.silver:
            self.player_silver += pk.silver
        self._broadcast({"type": "pickup_taken", "pickup_id": pk.pickup_id, "item_id": pk.item_id,
                         "silver": pk.silver})
        self._broadcast({"type": "combat_event", "kind": "pickup", "tick": self.built.world.tick,
                         "attacker_id": "player", "target_id": "player",
                         "x": round(pk.x, 2), "y": round(pk.y, 2), "label": f"+{pk.label}"})
        self._broadcast({"type": "toast", "kind": "coin" if pk.is_coin_only else "item", "text": f"Picked up {pk.label}."})

    def _cmd_pickup(self, pickup_id: Any = None) -> bool:
        pb = self.built.world.bodies["player"]
        cands = [pk for pk in self.pickups if pk.dist_to(pb.x, pb.y) <= PICKUP_INTERACT_M]
        if pickup_id:
            cands = [pk for pk in cands if pk.pickup_id == pickup_id]
        if not cands:
            self._broadcast({"type": "toast", "kind": "info", "text": "Nothing within reach to pick up."})
            return False
        # Items before loose coins (coins are also auto-collected by walking over them).
        self._collect_pickup(min(cands, key=lambda pk: (pk.is_coin_only, pk.dist_to(pb.x, pb.y))))
        return True

    def _auto_pickup_coins(self) -> None:
        if not self.pickups or self.combat.downed:
            return
        pb = self.built.world.bodies["player"]
        for pk in [p for p in self.pickups if p.is_coin_only and p.dist_to(pb.x, pb.y) <= COIN_AUTO_PICKUP_M]:
            self._collect_pickup(pk)

    # ------------------------------------------------------------------ world interactables
    def _gate_distance(self) -> float:
        gate = self.built.world.obstacles.get("shed_gate")
        pb = self.built.world.bodies["player"]
        return gate.distance_to(pb.pos) if gate is not None else math.inf

    def _try_key_unlock_gate(self) -> bool:
        gate = self.built.world.obstacles.get("shed_gate")
        if gate is None or not gate.metadata.get("locked") or not self.inventory.has("shed_key"):
            return False
        if self._gate_distance() > GATE_KEY_INTERACT_M:
            return False
        self._open_shed_gate("player", journal=False)
        self._add_journal("door", "Unlocked with the Bonded Shed Key",
                          "The heavy iron key turned with a groan. You swung the Bonded Grain Shed gate open yourself.")
        return True

    def _nearest_interactable(self, max_dist: float = INTERACT_WORLD_M,
                              interactable_id: Optional[str] = None) -> Optional[WorldInteractable]:
        pb = self.built.world.bodies["player"]
        best: Optional[WorldInteractable] = None
        best_d = max_dist
        for it in self.interactables:
            if interactable_id and it.interactable_id != interactable_id:
                continue
            if it.used and not it.reusable:
                continue
            d = it.dist_to(pb.x, pb.y)
            if d <= best_d:
                best, best_d = it, d
        return best

    def _cmd_interact_world(self, interactable_id: Any = None) -> bool:
        it = self._nearest_interactable(interactable_id=str(interactable_id) if interactable_id else None)
        if it is None:
            self._broadcast({"type": "toast", "kind": "info", "text": "Nothing here to search."})
            return False
        return self._use_interactable(it)

    def _use_interactable(self, it: WorldInteractable) -> bool:
        w = self.built.world
        t = w.tick
        if it.requires_open_door:
            door = w.obstacles.get(it.requires_open_door)
            if door is not None and (door.metadata.get("locked") or not door.metadata.get("open")):
                self._broadcast({"type": "toast", "kind": "warn", "text": "The Bonded Shed gate is barred shut."})
                return False
        if it.interactable_id == "grain_hoard_chest":
            it.used = True
            self.inventory.add("bonded_grain_sack", 1)
            self._apply_story_effects(self.story.on_world_flag("inspected_grain_hoard", t))
            self._add_journal("clue", "The Guild's Hoard",
                              "Crate upon crate of sealed barley, stamped with Osric Fenn's tally mark, while the "
                              "ration line starves. You shoulder one sack.")
            for nid in CAST_ORDER:                           # only eyes that actually see the theft remember it
                if not self.combat.is_npc_down(nid) and w.can_see(nid, "player"):
                    self.built.harness.agents[nid].memory.log_player_episode(
                        "broke into the Guild's bonded grain hoard", t, salience=0.7, valence=-0.35, tags=("theft",))
            self._report_crime("theft", None, w.bodies["player"].pos)
        elif it.interactable_id == "smuggler_cache":
            it.used = True
            self.inventory.add("smuggler_manifest", 1)
            self.player_silver += 6
            self._apply_story_effects(self.story.on_world_flag("found_smuggler_manifest", t))
            self._add_journal("clue", "The Eastern Pier Manifest",
                              "Under a tarred crate: six silver and a salt-stained tally naming Magda, Bram, Corwen "
                              "- and Teodric Marr, the Watch-Sergeant's own brother.")
        elif it.interactable_id == "ration_board":
            first = not it.used
            it.used = True
            self._apply_story_effects(self.story.on_world_flag("read_ration_board", t))
            if first:
                self._add_journal("clue", "Ration Notice Board", " ".join(f"• {c}" for c in RATION_BOARD_CLUES))
            else:
                self._broadcast({"type": "toast", "kind": "info", "text": RATION_BOARD_CLUES[t % len(RATION_BOARD_CLUES)]})
        else:
            return False
        self._broadcast({"type": "interactable_state", "interactable": it.to_wire()})
        self._broadcast({"type": "toast", "kind": "item", "text": f"{it.label}: searched."})
        return True

    def _cmd_interact(self, npc_id: Optional[str], *, force_talk: bool = False) -> None:
        """Smart E: ground loot > key-unlock the shed gate > world interactable > talk to the nearest NPC."""
        if self.combat.downed:
            return
        if not force_talk:
            pb = self.built.world.bodies["player"]
            if any(pk.dist_to(pb.x, pb.y) <= PICKUP_INTERACT_M for pk in self.pickups):
                self._cmd_pickup()
                return
            if self._try_key_unlock_gate():
                return
            it = self._nearest_interactable()
            if it is not None and self._use_interactable(it):
                return
        target = self._resolve_target(npc_id, max_dist=5.5)
        if target is None:
            self._broadcast({"type": "toast", "kind": "info", "text": "Move closer to someone on the wharf to talk."})
            return
        self.focused_npc_id = target
        self._cmd_chat("Evening. How goes the quay?", target)

    def _cmd_chat(self, text: str, target_npc_id: Optional[str]) -> None:
        clean = text.strip()[:220]
        if not clean:
            return
        target = self._resolve_target(target_npc_id, max_dist=7.0)
        if target is None:
            self._broadcast({"type": "toast", "kind": "info", "text": "No one is close enough to hear you."})
            return
        self.focused_npc_id = target
        self.player_typing = False
        self._note_player_engaged(target)
        h = self.built.harness
        w = self.built.world
        t = w.tick
        self.last_player_chat_tick = t

        hist = self.player_norm_history.setdefault(target, [])
        friction = _detect_player_friction(clean, "none", hist)
        norm = _norm_utterance(clean)
        if norm:
            hist.append(norm)
            if len(hist) > 12:
                del hist[:-12]

        tags: dict[str, Any] = {"salience": 0.65}
        if friction is not None:
            tags["vague"] = True
            tags["friction"] = friction
            if friction == "repeat":
                # Keep salience >= 0.45 so direct follow-up turns are never silenced by ambient bark cooldown.
                tags["salience"] = 0.45
        if clean.endswith("?"):
            tags["question"] = True

        # Ensure addressed direct speech reaches `target` acoustically even across a stall counter or 5-6.5 m gap
        # (still strictly local & zero-telepathy: capped at 10 m, far NPCs never hear it).
        pb = w.bodies["player"]
        tb = w.bodies[target]
        dist_to_target = math.hypot(tb.x - pb.x, tb.y - pb.y)
        speak_radius = min(10.0, max(7.5, dist_to_target * 1.85 + 1.0))
        h.say("player", clean, tags, addressed_to=target, radius=speak_radius)
        # Immediate embodied acknowledgement: the NPC snaps their gaze toward Kael the instant Kael speaks!
        self.head_yaw[target] = math.atan2(pb.y - tb.y, pb.x - tb.x)
        if target in COUNTER_VENDORS and target not in self.shuttered_npcs and _TRADE_RE.search(clean) or \
                (target in COUNTER_VENDORS and re.search(r"\b(ale|drink|stout|pour)\b", clean, re.I)):
            self._open_counter_trade(target)

        # Broadcast acoustic speech ring around Kael
        self._broadcast({
            "type": "acoustic_ring",
            "tick": t,
            "x": round(pb.x, 2),
            "y": round(pb.y, 2),
            "radius": 5.5,
            "kind": "speech",
            "source_id": "player",
            "label": "Kael",
        })

        # Step once (suppressing duplicate auto-enqueue for target) so target perceives the utterance immediately,
        # then enqueue exactly ONE Priority-0 direct S2 turn!
        with self.s2_proxy.suppress(target):
            h.step()
        a = h.agents[target]
        # Direct player follow-up turns must never be blocked by a short dialogue bark-gap cooldown.
        a.memory._last_bark.pop("dialogue", None)
        req = self._build_s2_request(a, force_tier0=True)
        self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint=clean)

    def _cmd_action(self, kind: str, target_npc_id: Optional[str]) -> None:
        h = self.built.harness
        w = self.built.world
        t = w.tick
        pb = w.bodies["player"]
        target = self._resolve_target(target_npc_id, max_dist=5.5)

        if kind == "stare":
            if target is None:
                self._broadcast({"type": "toast", "kind": "info", "text": "Nobody close enough to stare down."})
                return
            self.focused_npc_id = target
            self._note_player_engaged(target)
            a = h.agents[target]
            if a.internal is not None:
                a.internal._spike("pestered", t, 1.0)
            a.memory.log_player_episode("stared silently at me up close", t, salience=0.35, valence=-0.2, tags=("pestered",))
            with self.s2_proxy.suppress(target):
                h.step()
            req = self._build_s2_request(a, force_tier0=True)
            self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(stares silently)")
            self._broadcast({"type": "toast", "kind": "info", "text": f"You fix {self.built.cards_by_npc[target].name} with a hard stare."})

        elif kind == "shove":
            if target is None:
                self._broadcast({"type": "toast", "kind": "info", "text": "Nobody within arm's reach to shove."})
                return
            self.focused_npc_id = target
            self._note_player_engaged(target)
            w.shove("player", target, push_m=0.85)
            w.set_action("player", "threaten", 60)
            self._broadcast({"type": "camera_shake", "intensity": 10.0, "duration_ms": 240})

            a = h.agents[target]
            a.memory.log_player_episode("shoved me hard on the quay", t, salience=0.95, valence=-0.85, tags=("assault", "hostile"))
            iv = InterruptEvent("attack", "player", t, 1.0)
            truncated = a.bus.push_interrupt(iv)
            self._emit_interrupt_ui(target, "shove", truncated, t)

            # Emit physical shove sound (short 8m radius) + zero-telepathy witness reactions!
            tb = w.bodies[target]
            w.emit_sound("player", "shove", tb.pos, {"text": "Hey!", "tags": {"threat": True}}, radius=8.5)
            self._broadcast({
                "type": "acoustic_ring",
                "tick": t,
                "x": round(tb.x, 2),
                "y": round(tb.y, 2),
                "radius": 8.5,
                "kind": "alarm",
                "source_id": "player",
                "label": "SHOVE!",
            })
            with self.s2_proxy.suppress(target):
                h.step()
            req = self._build_s2_request(a, force_tier0=True, extra_interrupt=iv)
            self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(shoves you!)")
            self._trigger_witness_reactions(target, "attack", tb.pos, t)
            self._report_crime("shove", target, tb.pos)

        elif kind == "weapon":
            pb.armed = not pb.armed
            if pb.armed:
                w.set_action("player", "draw_weapon", 45)
                self._broadcast({"type": "camera_shake", "intensity": 6.5, "duration_ms": 180})
                self._broadcast({"type": "toast", "kind": "danger",
                                 "text": f"You draw your {self.inventory.weapon.name}—steel flashes in the lantern light!"})
                # Instant reflex interrupt on any nearby NPC who can see Kael!
                for nid in CAST_ORDER:
                    nb = w.bodies[nid]
                    if math.hypot(nb.x - pb.x, nb.y - pb.y) <= 5.5 and w.can_see(nid, "player"):
                        a = h.agents[nid]
                        iv = InterruptEvent("weapon_drawn", "player", t, 0.95)
                        truncated = a.bus.push_interrupt(iv)
                        self._emit_interrupt_ui(nid, "weapon", truncated, t)
                        if nid == target or target is None:
                            self.focused_npc_id = nid
                            with self.s2_proxy.suppress(nid):
                                h.step()
                            req = self._build_s2_request(a, force_tier0=True, extra_interrupt=iv)
                            self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(draws a blade!)")
                self._trigger_witness_reactions(target, "weapon", pb.pos, t)
            else:
                self._broadcast({"type": "toast", "kind": "info", "text": "You sheathe your blade."})

        elif kind == "bribe":
            if target is None:
                self._broadcast({"type": "toast", "kind": "info", "text": "Move closer to offer silver."})
                return
            self.focused_npc_id = target
            if self.law.on_bribe(target):
                self._note_player_engaged(target)
                return
            shake = self.world_events.by_id("harl_shakedown")
            if shake is not None and shake.active and target in shake.participants:
                self.world_events.on_social("pay", target, t)
                return
            if self.player_silver < 5:
                self._broadcast({"type": "toast", "kind": "warn", "text": "Not enough silver (need 5s)."})
                return
            self._note_player_engaged(target)
            line = "Here's 5 silver. Look the other way—and slip that shed latch if you hold the key."
            h.say("player", line, {"salience": 0.75, "bribe": True, "amount": 5, "request": "look_away"},
                  addressed_to=target, radius=8.0)
            with self.s2_proxy.suppress(target):
                h.step()
            a = h.agents[target]
            req = self._build_s2_request(a, force_tier0=True)
            self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint=line)

    # ------------------------------------------------------------------ combat hooks (called by CombatSystem)
    def _on_npc_struck(self, nid: str, damage: float, kind: str, t: int) -> None:
        h = self.built.harness
        w = self.built.world
        a = h.agents[nid]
        card = self.built.cards_by_npc[nid]
        self.focused_npc_id = nid
        a.memory.log_player_episode(
            "struck me with a blade on the quay" if kind == "light" else "clubbed me down with a heavy blow",
            t, salience=0.97, valence=-0.92, tags=("assault", "hostile"))
        self._slow_meta_dirty.add(nid)
        iv = InterruptEvent("attack", "player", t, 1.0)
        truncated = a.bus.push_interrupt(iv)
        self._emit_interrupt_ui(nid, "attack", truncated, t)
        tb = w.bodies[nid]
        w.emit_sound("player", "impact", tb.pos, {"kind_detail": "hit", "attacker": "player", "target": nid,
                                                  "tags": {"threat": True}}, radius=8.5)
        self.weapon_drawn_until["player"] = t + 120
        self._report_crime("assault", nid, tb.pos)
        if t - self._last_strike_reaction.get(nid, -10**9) >= STRIKE_REACTION_GAP_TICKS:
            self._last_strike_reaction[nid] = t
            self._pending_reactions.append(("struck", nid, t))
        if t - self._last_witness_tick.get(nid, -10**9) >= WITNESS_GAP_TICKS:
            self._last_witness_tick[nid] = t
            self._pending_reactions.append(("witness", nid, t))
        if self.combat.npcs[nid].coward and nid not in self.combat.hostile_npcs and not self.combat.npcs[nid].surrendered:
            self._broadcast({"type": "toast", "kind": "danger", "text": f"{card.name} flees, shouting for the Watch!"})

    def _on_npc_surrender(self, nid: str, t: int) -> None:
        card = self.built.cards_by_npc[nid]
        b = self.built.world.bodies[nid]
        a = self.built.harness.agents[nid]
        a.memory.log_player_episode("beat me until I begged for mercy", t, salience=1.0, valence=-1.0,
                                    tags=("assault", "surrender"))
        pb = self.built.world.bodies["player"]
        ux, uy = pb.x - b.x, pb.y - b.y
        d = math.hypot(ux, uy) or 1.0
        silver = 3 + (zlib_crc(nid) + t) % 4
        # The pouch falls at the NPC's feet (Kael has to step over it to scoop the coins up).
        self._new_pickup(b.x - ux / d * 0.3, b.y - uy / d * 0.3, silver=silver, source=nid)
        self._add_journal("combat", f"{card.name} Yields", f"{card.name} threw down a silver pouch and begged you to stop.")
        self._pending_reactions.append(("struck", nid, t))

    def _on_npc_knockout(self, nid: str, t: int) -> None:
        w = self.built.world
        card = self.built.cards_by_npc[nid]
        b = w.bodies[nid]
        pb = w.bodies["player"]
        ux, uy = pb.x - b.x, pb.y - b.y
        d = math.hypot(ux, uy) or 1.0
        ux, uy = ux / d, uy / d
        px, py = -uy, ux
        drops: list[tuple[Optional[str], int]] = []
        on_ground = {pk.item_id for pk in self.pickups if pk.item_id}
        gate = w.obstacles.get("shed_gate")
        gate_locked = bool(gate is not None and gate.metadata.get("locked"))
        is_guard = card.archetype is Archetype.GUARD

        def wants(iid: str) -> bool:
            return not self.inventory.has(iid) and iid not in on_ground and iid not in [x for x, _ in drops]

        silver = 3 + (zlib_crc(nid) + t) % 4
        if nid in KEYHOLDERS:
            if gate_locked and wants("shed_key"):
                drops.append(("shed_key", 0))
            silver = max(silver, 5)
        if is_guard:
            if wants("watch_truncheon"):
                drops.append(("watch_truncheon", 0))
            silver = 5
        elif nid == "sw_c_brannoc":
            if wants("belaying_pin"):
                drops.append(("belaying_pin", 0))
            silver = 4
        elif nid == "sw_m_liesel":
            if "ledger_with_liesel" in self.story.flags and wants("cooked_ledger"):
                drops.append(("cooked_ledger", 0))
            silver = 3
        drops.append((None, silver))
        for k, (iid, coins) in enumerate(drops):
            off = (k - (len(drops) - 1) / 2.0) * 0.45
            self._new_pickup(b.x - ux * 0.3 + px * off, b.y - uy * 0.3 + py * off, item_id=iid, silver=coins, source=nid)
        self.built.harness.agents[nid].memory.log_player_episode(
            "knocked me senseless on the cobbles", t, salience=1.0, valence=-1.0, tags=("assault", "knockout"))
        self.active_speech.pop(nid, None)
        self.open_trades.pop(nid, None)
        self._add_journal("combat", f"{card.name} Knocked Out", f"{card.name} crumpled onto the wet cobbles.")
        self._apply_story_effects(self.story.on_npc_downed(nid, t, is_guard=is_guard), source_npc=nid)
        self._pending_reactions.append(("witness", nid, t))
        self._law_report_tick.pop(f"knockout:{nid}", None)
        self._report_crime("knockout", nid, (b.x, b.y))

    def _on_player_hit(self, nid: str, damage: float, t: int) -> None:
        pb = self.built.world.bodies["player"]
        if self._client_player_pos is not None:
            # Knockback is authoritative even for the client-synced Kael (the client snaps to it).
            self._client_player_pos = (pb.x, pb.y, self._client_player_pos[2])

    def _on_player_downed(self, t: int, by: str) -> None:
        pb = self.built.world.bodies["player"]
        pb.vx = pb.vy = pb.cmd_vx = pb.cmd_vy = 0.0
        if self._client_player_pos is not None:
            self._client_player_pos = (pb.x, pb.y, pb.facing)
        name = self.built.cards_by_npc[by].name if by in self.built.cards_by_npc else "someone"
        self._add_journal("combat", "Down on the Cobbles",
                          f"{name}'s blow put you on the wet stones. The quay swims... (respawn at the tavern)")

    def _flush_combat_reactions(self) -> None:
        """Deferred S2 reactions to combat (never builds requests mid-physics)."""
        if not self._pending_reactions:
            return
        pending, self._pending_reactions = self._pending_reactions, []
        h = self.built.harness
        w = self.built.world
        for kind, nid, t in pending:
            a = h.agents.get(nid)
            if a is None:
                continue
            if kind == "struck" and not self.combat.is_npc_down(nid) and a.view is not None and a.decision is not None:
                req = self._build_s2_request(a, force_tier0=True, extra_interrupt=InterruptEvent("attack", "player", t, 1.0))
                self.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(strikes you!)")
            elif kind == "witness":
                self._trigger_witness_reactions(nid, "attack", w.bodies[nid].pos, w.tick)

    def _trigger_witness_reactions(self, victim_id: Optional[str], crime_kind: str, origin: tuple[float, float], t: int) -> None:
        """Zero-telepathy witness hook: ONLY NPCs within LoS or earshot react & shout."""
        w = self.built.world
        h = self.built.harness
        pb = w.bodies["player"]
        lkp_pos = (round(pb.x, 2), round(pb.y, 2))
        reacted = 0
        for nid in CAST_ORDER:
            if nid == victim_id or self.combat.is_npc_down(nid):
                continue
            nb = w.bodies[nid]
            dist = math.hypot(nb.x - origin[0], nb.y - origin[1])
            sees = dist <= 8.5 and w.can_see(nid, "player")
            hears = w.audible(nb.pos, origin, 7.5)
            if not (sees or hears):
                continue
            a = h.agents[nid]
            # Witness emits a real SoundEvent (radius=12.0m) -> only NPCs inside 12m hear & update LKP!
            if reacted < 2:
                card = self.built.cards_by_npc[nid]
                shout_txt = "Harbor Watch! Trouble on the quay!" if a.archetype is not Archetype.GUARD else "Halt! Watchman coming through!"
                report = {"subject_id": "player", "crime": crime_kind, "lkp": lkp_pos, "lkp_tick": t}
                w.emit_sound(
                    nid,
                    "shout",
                    nb.pos,
                    {"text": shout_txt, "report": report, "tags": {"alarm": True, "intent": "report_crime"}, "speaker_role": card.archetype.value},
                    radius=12.0,
                )
                self._broadcast({
                    "type": "acoustic_ring",
                    "tick": t,
                    "x": round(nb.x, 2),
                    "y": round(nb.y, 2),
                    "radius": 12.0,
                    "kind": "alarm",
                    "source_id": nid,
                    "label": card.name,
                })
                # Enqueue witness S2 reaction
                req = self._build_s2_request(a, force_tier0=(dist <= 5.5))
                self.s2_worker.enqueue(req, priority=1, forced_direct=(dist <= 5.5))
                reacted += 1

    def _cmd_shift_beat(self, beat: Optional[str], *, source: str = "manual") -> None:
        w = self.built.world
        if beat and beat in WORLD_BEATS:
            next_beat = beat
        else:
            cur = w.world_beat
            idx = BEAT_CYCLE.index(cur) if cur in BEAT_CYCLE else 0
            next_beat = BEAT_CYCLE[(idx + 1) % len(BEAT_CYCLE)]
        note = self.built.canon.beat_notes.get(next_beat, "")
        w.set_world_beat(next_beat, note)
        if source != "clock":
            self.clock.sync_to_beat(next_beat, w.tick)
        self.living.on_beat_changed(next_beat, w.tick)
        self._broadcast({"type": "clock", "tick": w.tick, "beat": next_beat, "source": source,
                         **self.clock.to_wire(next_beat)})
        self._broadcast({
            "type": "toast",
            "kind": "beat",
            "text": f"World Beat: {next_beat.replace('_', ' ').title()} — {note or 'calm twilight returns.'}",
        })
        if next_beat == "dusk_curfew":
            # Ring the curfew bell acoustically from the lantern-post!
            self._broadcast({
                "type": "acoustic_ring",
                "tick": w.tick,
                "x": 15.0,
                "y": 10.6,
                "radius": 16.0,
                "kind": "bell",
                "source_id": "curfew_bell",
                "label": "CURFEW BELL",
            })
            self._add_journal("beat", "The Curfew Bell Tolls", "Bronze chimes roll across Saltmere Wharf from the Watch lantern-post. Quays clear as guards tighten patrol.")
        elif next_beat == "rain":
            self._add_journal("beat", "Harbor Squall", "Cold salt rain sweeps in off the bay; townsfolk hurry under awnings and doorways.")
        elif next_beat == "strike_march":
            self._add_journal("beat", "Dockers' March", "Hook-gangs gather by the ration line, shouting toward the Guild's Bonded Grain Shed.")

    def _open_counter_trade(self, nid: str) -> None:
        """Stall-less vendors (Sorcha's tavern counter) trade straight from their ware list."""
        card = self.built.cards_by_npc[nid]
        wares = [{"id": it["id"], "name": it["name"], "base_price": it["base_price"], "price": it["base_price"],
                  "desc": it["desc"], "icon": it.get("icon", it["id"])} for it in MERCHANT_WARES.get(nid, ())]
        payload = {"npc_id": nid, "merchant_name": card.name, "role_title": card.role_title,
                   "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(nid, "townsfolk"), "price_mult": 1.0,
                   "wares": wares, "tick": self.built.world.tick}
        self.open_trades[nid] = payload
        self._broadcast({"type": "trade_open", **payload})

    def _cmd_buy_item(self, npc_id: str, item_id: str) -> None:
        if self.combat.is_npc_down(npc_id):
            self._broadcast({"type": "toast", "kind": "warn", "text": "They're out cold."})
            return
        trade = self.open_trades.get(npc_id)
        if trade is None:
            # Allow direct buy if merchant is nearby and not shuttered
            if npc_id in self.shuttered_npcs or npc_id not in MERCHANT_WARES:
                self._broadcast({"type": "toast", "kind": "warn", "text": "No open trade with that merchant."})
                return
            wares = [
                {**w, "price": w["base_price"]} for w in MERCHANT_WARES[npc_id]
            ]
            trade = {"npc_id": npc_id, "merchant_name": self.built.cards_by_npc[npc_id].name, "price_mult": 1.0, "wares": wares}

        item = next((it for it in trade["wares"] if it["id"] == item_id), None)
        if item is None:
            self._broadcast({"type": "toast", "kind": "warn", "text": "That item is no longer on the counter."})
            return
        price = int(item["price"])
        if self.player_silver < price:
            self._broadcast({"type": "toast", "kind": "warn", "text": f"Need {price} silver (you have {self.player_silver}s)."})
            return

        self.player_silver -= price
        if not self.inventory.add(item_id, 1):
            self.inventory.add_token(item["name"])
        a = self.built.harness.agents[npc_id]
        a.memory.log_player_episode(
            f"bought {item['name']} for {price} silver — fair customer",
            self.built.world.tick,
            salience=0.55,
            valence=0.45,
            tags=("warm_trade", "purchase"),
        )
        self._broadcast({
            "type": "toast",
            "kind": "coin",
            "text": f"Bought {item['name']} for {price}s from {trade['merchant_name']}!",
        })
        self._add_journal(
            "trade",
            f"Purchased {item['name']}",
            f"Paid {price} silver ({trade['price_mult']:.2f}x) to {trade['merchant_name']}.",
        )

    def _cmd_reset_world(self) -> None:
        self.s1.reset()
        self.s2_worker.reset_history()
        self.built = self._build_fresh(seed=self.seed)
        self.built.harness.s2 = self.s2_proxy
        self._bind_navigation()
        self._static_npc_meta = {}
        self._slow_npc_meta = {}
        self._slow_meta_tick = -10**9
        self._slow_meta_dirty.clear()
        self.player_silver = 24
        self.inventory.reset()
        self.story.reset()
        self.combat.bind(self.built.world, self.built.harness, self.built.cards_by_npc, npc_ids=list(CAST_ORDER))
        self.pickups = []
        self.interactables = build_interactables()
        self._pickup_seq = 0
        self._dodge_sync_until_tick = -1
        self._pending_reactions = []
        self._last_strike_reaction.clear()
        self._last_witness_tick.clear()
        self.player_move_cmd = (0.0, 0.0, False)
        self._client_player_pos = None
        self._client_player_vel = (0.0, 0.0)
        self.focused_npc_id = None
        self.player_norm_history.clear()
        self.player_typing = False
        self.player_typing_ts = 0.0
        self.last_player_chat_tick = -10**9
        self.head_yaw = {nid: self.built.world.bodies[nid].facing for nid in CAST_ORDER}
        self.last_thought = {nid: f"Starting shift as {self.built.cards_by_npc[nid].role_title}." for nid in CAST_ORDER}
        self.last_game_action = {nid: {"cmd": "none", "target": "", "value": 0.0} for nid in CAST_ORDER}
        self.interrupted_until.clear()
        self.recoil_until.clear()
        self.weapon_drawn_until.clear()
        self.shuttered_npcs.clear()
        self.active_speech.clear()
        self.open_trades.clear()
        self.map_pins.clear()
        self._law_report_tick.clear()
        self.law.reset()
        self.living.reset()
        self.social.reset()
        self.world_events.reset()
        for _ in range(3):
            self.built.harness.step()
        self._sync_door_physics(force=True)
        self._sync_cursors()
        self._broadcast({"type": "world_meta", "layout": self.built.layout_meta, "journal": self.journal})
        self._broadcast({"type": "toast", "kind": "info", "text": "Saltmere Wharf reset to dusk tide."})

    # ------------------------------------------------------------------ Serialization
    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.s2_worker.active_backend,
            "requested_backend": self.requested_backend,
            "s1_backend": self.s1.backend_label,
            "s2_status": self.s2_worker.load_status,
            "world": self.built.canon.world_id,
            "title": self.built.canon.title,
            "npcs": len(CAST_ORDER),
            "tick": self.built.world.tick,
            "beat": self.built.world.world_beat,
            "s1_ms": round(self.s1.ms_ema, 3),
            "s2_ms": round(self.s2_worker.s2_ms_ema, 1),
            "vram_mb": _gpu_vram_mb(),
            "sim_hz": round(self._sim_hz_ema, 1),
            "nav_ms": round(self.nav_s1.nav_ms_ema, 3),
        }

    def build_telemetry_event(self) -> dict[str, Any]:
        h = self.built.harness
        return {
            "type": "telemetry",
            "tick": self.built.world.tick,
            "backend": self.s2_worker.active_backend,
            "s2_status": self.s2_worker.load_status,
            "s1_backend": self.s1.backend_label,
            "s1_ms": round(self.s1.ms_ema, 3),
            "s2_ms": round(self.s2_worker.s2_ms_ema, 1),
            "s2_calls": self.s2_worker.s2_calls,
            "vram_mb": _gpu_vram_mb(),
            "sim_hz": round(self._sim_hz_ema, 1),
            "step_ms": round(self.step_ms_ema, 3),
            "frame_ms": round(self.frame_ms_ema, 3),
            "nav_ms": round(self.nav_s1.nav_ms_ema, 3),
            "sim_resyncs": self.sim_resyncs,
            "tier_counts": {
                "t0": sum(1 for a in h.agents.values() if a.tier == LODTier.TIER_0_FOREGROUND),
                "t1": sum(1 for a in h.agents.values() if a.tier == LODTier.TIER_1_MIDGROUND),
                "t2": sum(1 for a in h.agents.values() if a.tier == LODTier.TIER_2_BACKGROUND),
            },
        }

    # ------------------------------------------------------------------ state-frame caches
    def _static_meta(self, nid: str) -> dict[str, Any]:
        meta = self._static_npc_meta.get(nid)
        if meta is None:
            card = self.built.cards_by_npc[nid]
            b = self.built.world.bodies[nid]
            meta = {
                "id": nid,
                "card_id": card.card_id,
                "name": card.name,
                "role_title": card.role_title,
                "archetype": card.archetype.value,
                "sprite_key": SPRITE_ARCHETYPE_BY_CARD.get(nid, card.archetype.value),
                "style": card.speech_style,
                "disposition": card.disposition,
                "fov_deg": b.fov_deg,
                "view_dist": b.view_dist,
                "portrait_key": portrait_key(nid),
                "allegiance": NPC_STORY_PROFILES[nid].allegiance,
                "secret": NPC_STORY_PROFILES[nid].secret,
                "discretion_stance": NPC_STORY_PROFILES[nid].discretion_stance,
            }
            self._static_npc_meta[nid] = meta
        return meta

    def _compute_slow_meta(self, nid: str) -> dict[str, Any]:
        """Heavy inspector metadata (memory graph, relationship, LKP) -- refreshed at 10 Hz or on S2 commit."""
        a = self.built.harness.agents[nid]
        # Personal space widens on silent grudges (BehavioralMemoryGraph modifiers!)
        mods = a.memory.modifiers("player")
        ps_mult = float(getattr(mods, "personal_space_mult", 1.0))
        rel = a.memory.relationship("player")
        grudge = float(rel.grudge)
        # Feed the motor-assist crowd layer: high-grudge NPCs keep a wider berth from Kael.
        self.nav_s1.set_player_space_mult(nid, max(ps_mult, 1.0 + 0.6 * max(0.0, min(1.0, grudge))))
        personal_space_r = round(0.95 * ps_mult, 2)
        # Private LKP of player (only what THIS NPC believes!)
        lkp_val: Optional[list[float]] = None
        if a.view is not None and "player" in a.view.lkps:
            lp = a.view.lkps["player"].last_known_pos
            lkp_val = [round(lp[0], 2), round(lp[1], 2)]
        # Compact memory summary for F1 AI Brain Inspector
        hot_mems = list(a.memory.hot_player_memories) if hasattr(a.memory, "hot_player_memories") else []
        return {
            "lkp": lkp_val,
            "personal_space_r": personal_space_r,
            "rel": {
                "trust": round(float(rel.trust), 2),
                "fear": round(float(rel.fear), 2),
                "grudge": round(grudge, 2),
            },
            "memory_summary": [str(getattr(m, "summary", m)) for m in hot_mems[:4]],
            "last_thought": self.last_thought.get(nid, ""),
        }

    def _refresh_slow_meta(self, t: int) -> None:
        full = (t - self._slow_meta_tick) >= SLOW_META_EVERY_TICKS or t < self._slow_meta_tick
        if full:
            self._slow_meta_tick = t
            for nid in CAST_ORDER:
                self._slow_npc_meta[nid] = self._compute_slow_meta(nid)
            self._slow_meta_dirty.clear()
            return
        if self._slow_meta_dirty:
            for nid in list(self._slow_meta_dirty):
                if nid in self.built.harness.agents:
                    self._slow_npc_meta[nid] = self._compute_slow_meta(nid)
            self._slow_meta_dirty.clear()

    def _faction_standings(self) -> dict[str, int]:
        """Compute compact integer faction standings (-10..+10) from live NPC trust/grudge and story flags."""
        scores: dict[str, float] = {"watch": 0.0, "guild": 0.0, "dockers": 0.0, "smugglers": 0.0}
        counts: dict[str, int] = {"watch": 0, "guild": 0, "dockers": 0, "smugglers": 0}
        for nid in CAST_ORDER:
            alg = NPC_STORY_PROFILES[nid].allegiance
            if alg not in scores:
                continue
            rel = self.built.harness.agents[nid].memory.relationship("player")
            scores[alg] += float(rel.trust) - float(rel.grudge) * 1.2
            counts[alg] += 1
        out: dict[str, int] = {}
        for k in scores:
            avg = scores[k] / max(1, counts[k])
            val = int(round(avg * 6.0))
            out[k] = val
        flags = self.story.flags
        if "watch_audit" in flags or self.story.branch == "watch_reckoning":
            out["watch"] += 4
            out["guild"] -= 3
        if "dockers_march" in flags or self.story.branch == "dockers_reckoning":
            out["dockers"] += 4
            out["guild"] -= 3
        if "guild_deal" in flags or self.story.branch == "guild_enforcer":
            out["guild"] += 4
            out["dockers"] -= 4
        if "smuggler_pact" in flags or "corwen_bought" in flags or self.story.branch == "smugglers_cove":
            out["smugglers"] += 3
        if "martial_curfew" in flags:
            out["watch"] -= 6
        out["watch"] -= len(self.story.guards_downed) * 2
        return {k: max(-10, min(10, v)) for k, v in out.items()}

    def build_state_frame(self) -> dict[str, Any]:
        h = self.built.harness
        w = self.built.world
        t = w.tick
        pb = w.bodies["player"]
        self._refresh_slow_meta(t)
        thinking = self.s2_worker.is_thinking
        recent_dialogue = self.s2_worker.recent_dialogue

        npcs_payload: list[dict[str, Any]] = []
        for nid in CAST_ORDER:
            a = h.agents[nid]
            b = w.bodies[nid]
            intent = a.bus.active_intent
            stance = intent.stance if intent is not None else {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0}
            internal = a.internal
            sp = self.active_speech.get(nid)
            stall_id = a.profile.stall_id
            stall = w.obstacles.get(stall_id) if stall_id else None
            shuttered = (nid in self.shuttered_npcs) or bool(stall is not None and stall.metadata.get("locked"))
            slow = self._slow_npc_meta.get(nid)
            if slow is None:
                slow = self._slow_npc_meta[nid] = self._compute_slow_meta(nid)

            entry = dict(self._static_meta(nid))
            entry.update({
                "pos": [round(b.x, 3), round(b.y, 3)],
                "vel": [round(b.vx, 3), round(b.vy, 3)],
                "body_yaw": round(b.facing, 3),
                "head_yaw": round(self.head_yaw.get(nid, b.facing), 3),
                "lod_tier": int(a.tier),
                "activity": a.decision.activity.activity_id if a.decision is not None else "idle",
                "intent": intent.intent if intent is not None else "hold_position",
                "stance": {k: round(float(v), 2) for k, v in stance.items()},
                "stress": round(float(internal.stress), 3) if internal is not None else 0.0,
                "patience": round(float(internal.patience), 3) if internal is not None else 1.0,
                "speaking": sp is not None,
                "speech_text": sp["text"] if sp is not None else "",
                "thinking": thinking(nid),
                "interrupted": t < self.interrupted_until.get(nid, -1),
                "recoiling": t < self.recoil_until.get(nid, -1),
                "weapon_drawn": t < self.weapon_drawn_until.get(nid, -1),
                "shuttered": shuttered,
                "lkp": slow["lkp"],
                "personal_space_r": slow["personal_space_r"],
                "rel": slow["rel"],
                "memory_summary": slow["memory_summary"],
                "last_thought": slow["last_thought"],
                "last_game_action": self.last_game_action.get(nid, DEFAULT_LAST_GAME_ACTION),
                "dialogue_turns": len(recent_dialogue.get(nid, ())),
                "goal": self.story.goal_for(nid),
            })
            entry.update(self.combat.npc_wire(nid))
            entry.update(self.living.npc_wire(nid))
            entry.update(self.law.npc_wire(nid))
            npcs_payload.append(entry)

        door_obj = w.obstacles.get("shed_gate")
        doors_state = [
            {
                "id": "shed_gate",
                "locked": bool(door_obj.metadata.get("locked", True)) if door_obj else True,
                "is_open": bool(door_obj.metadata.get("open", False)) if door_obj else False,
                "blocks_movement": bool(door_obj.blocks_movement) if door_obj else True,
            }
        ]
        stalls_state = []
        for sspec in self.built.layout_meta["stalls"]:
            obs = w.obstacles.get(sspec["id"])
            stalls_state.append({
                "id": sspec["id"],
                "owner_id": sspec["owner_id"],
                "shuttered": (sspec["owner_id"] in self.shuttered_npcs) or bool(obs and obs.metadata.get("locked")),
            })

        return {
            "type": "state",
            "tick": t,
            "server_ts_ms": round((time.perf_counter() - self._start_mono) * 1000.0, 2),
            "beat": w.world_beat,
            "time_of_day": self.clock.label(w.world_beat),
            "clock": self.clock.label(w.world_beat),
            "clock_label": self.clock.label(w.world_beat),
            "heat": self.law.wire(),
            "active_events": self.world_events.wire(),
            "lit_lanterns": list(self.living.lit_lanterns),
            "player": {
                "x": round(pb.x, 3),
                "y": round(pb.y, 3),
                "vx": round(pb.vx, 3),
                "vy": round(pb.vy, 3),
                "yaw": round(pb.facing, 3),
                "silver": self.player_silver,
                "armed": pb.armed,
                "inventory": self.player_inventory,
                "items": self.inventory.to_wire_items(),
                "quickbar": self.inventory.quickbar(),
                "focused_npc_id": self.focused_npc_id,
                "seq": self.player_move_seq,
                **self.combat.player_wire(),
            },
            "doors": doors_state,
            "stalls": stalls_state,
            "map_pins": list(self.map_pins),
            "npcs": npcs_payload,
            "pickups": [pk.to_wire() for pk in self.pickups],
            "interactables": [it.to_wire() for it in self.interactables],
            "story": self.story.to_wire(self.inventory.item_ids(), factions=self._faction_standings()),
        }
