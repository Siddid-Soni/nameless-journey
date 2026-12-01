"""Pass/fail gates and metric extraction for the 7-deficit diagnostic benchmark.

Every evaluator reads the harness logs *after* a run (frames, events, intent
and speech records, belief provenance, world audit trail) and returns a
:class:`ScenarioResult`.  Metrics flagged non-deterministic (wall-clock
timing) are kept out of the reproducibility digest.
"""
from __future__ import annotations

import hashlib
import json
import math
import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence

from .mind_state import BASE_BUFFER_DIST, AffordanceFilter, normalize_line
from .types import (
    MS_PER_TICK,
    EscalationStage,
    IntentPacket,
    LODTier,
    SalienceTier,
    Vec2,
    angle_diff,
    v_dist,
)
from .world import OCCLUDED_SOUND_FACTOR, SHOUT_RADIUS

if TYPE_CHECKING:  # pragma: no cover
    from .scheduler import FrameRecord, TickHarness

_OPS: Mapping[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq,
}


def _clean(value: Any) -> Any:
    """Round floats and convert tuples for stable JSON output."""
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return None
        return round(value, 4)
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class Gate:
    name: str
    measured: Any
    op: str
    threshold: Any
    unit: str
    passed: bool
    deterministic: bool = True

    @classmethod
    def check(cls, name: str, measured: Any, op: str, threshold: Any, unit: str = "",
              deterministic: bool = True) -> "Gate":
        passed = measured is not None and bool(_OPS[op](measured, threshold))
        return cls(name, measured, op, threshold, unit, passed, deterministic)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "measured": _clean(self.measured), "op": self.op,
                "threshold": _clean(self.threshold), "unit": self.unit, "passed": self.passed,
                "deterministic": self.deterministic}


@dataclass
class ScenarioResult:
    number: int
    scenario: str
    deficit: str
    seed: int
    gates: list[Gate]
    metrics: dict[str, Any]
    timing: dict[str, Any] = field(default_factory=dict)
    edge_cases: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self, include_nondeterministic: bool = True) -> dict[str, Any]:
        gates = [g.to_dict() for g in self.gates if include_nondeterministic or g.deterministic]
        out = {"number": self.number, "scenario": self.scenario, "deficit": self.deficit, "seed": self.seed,
               "passed": self.passed if include_nondeterministic else
               all(g.passed for g in self.gates if g.deterministic),
               "gates": gates, "metrics": _clean(self.metrics), "edge_cases": list(self.edge_cases)}
        if include_nondeterministic:
            out["timing"] = _clean(self.timing)
        return out

    def deterministic_digest(self) -> str:
        blob = json.dumps(self.to_dict(include_nondeterministic=False), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ==========================================================================
# Generic helpers
# ==========================================================================
def frames_of(h: "TickHarness", npc_id: str) -> list["FrameRecord"]:
    return [f[npc_id] for f in h.frames if npc_id in f]


def frame_at(h: "TickHarness", npc_id: str, tick: int) -> "FrameRecord":
    idx = max(0, min(len(h.frames) - 1, tick))
    return h.frames[idx][npc_id]


def facing_error_deg(rec: "FrameRecord", target: Vec2) -> float:
    ang = math.atan2(target[1] - rec.y, target[0] - rec.x)
    return abs(math.degrees(angle_diff(ang, rec.facing)))


def track_xy(h: "TickHarness", entity_id: str, start: int, end: int) -> list[Vec2]:
    """Logged positions of any body (NPC or scripted) for ticks ``[start, end)``."""
    return [(x, y) for x, y, _f, _a in h.tracks[entity_id][start:end]]


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def ms(ticks: float) -> float:
    return float(ticks) * MS_PER_TICK


def resultant_length(angles: Sequence[float]) -> float:
    if not angles:
        return 0.0
    c = sum(math.cos(a) for a in angles) / len(angles)
    s = sum(math.sin(a) for a in angles) / len(angles)
    return math.hypot(c, s)


def distinct_bins(angles: Sequence[float], n_bins: int = 8) -> int:
    width = 2.0 * math.pi / n_bins
    return len({int(((a + math.pi) % (2.0 * math.pi)) // width) for a in angles})


def bark_audit(h: "TickHarness") -> dict[str, int]:
    """Independent audit of every vocalisation against cooldown and dedup rules."""
    per_npc = 0
    scene = 0
    last_ambient: dict[str, int] = {}
    last_line: dict[str, int] = {}
    dedup = h.ledger.dedup_ticks
    for rec in sorted(h.speech_records, key=lambda r: (r.tick, r.npc_id)):
        key = normalize_line(rec.text)
        prev = last_line.get(key)
        if prev is not None and rec.tick - prev < dedup:
            scene += 1
        last_line[key] = rec.tick
        if rec.kind == "ambient":
            cooldown = h.agents[rec.npc_id].memory.bark_cooldown_ticks
            prev_a = last_ambient.get(rec.npc_id)
            if prev_a is not None and rec.tick - prev_a < cooldown:
                per_npc += 1
            last_ambient[rec.npc_id] = rec.tick
    return {"per_npc_cooldown_violations": per_npc, "scene_dedup_violations": scene}


def affordance_validity(records: Sequence[Any]) -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if r.valid) / len(records)


# ==========================================================================
# Scenario evaluators
# ==========================================================================
def eval_ambush(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    guard, hostile = ctx["guard"], ctx["hostile"]
    attack_tick = ctx.get("attack_tick")
    edge: list[str] = []
    if attack_tick is None:
        return [Gate.check("attack_happened", False, "==", True)], {}, ["hostile never attacked"]
    pre = frame_at(h, guard, attack_tick - 1)
    reaction_tick: Optional[int] = None
    for rec in frames_of(h, guard)[attack_tick:attack_tick + 30]:
        dv = math.hypot(rec.vx - pre.vx, rec.vy - pre.vy)
        if rec.misc == "dodge" or abs(angle_diff(rec.facing, pre.facing)) > 0.35 or dv > 0.8:
            reaction_tick = rec.tick
            break
    frames = (reaction_tick - attack_tick + 1) if reaction_tick is not None else None
    interrupts = [e for e in h.events if e["type"] == "interrupt" and e["npc"] == guard and e["tick"] >= attack_tick]
    int_tick = interrupts[0]["tick"] if interrupts else None
    truncs = [e for e in h.events if e["type"] == "speech_truncated" and e["npc"] == guard]
    trunc_tick = truncs[0]["tick"] if truncs else None
    log = h.agents[guard].bus.speech_log
    cut = next((e for e in log if e["event"] == "interrupted" and e["reason"].startswith("interrupt:")), None)
    mid_sentence = cut is not None and 0 < cut["words_spoken"] < cut["words_total"]
    pivot = next((r for r in h.intent_log if r.npc_id == guard and int_tick is not None and r.tick >= int_tick
                  and r.published.target_id == hostile and r.published.escalation == EscalationStage.ACTIVE_CRISIS),
                 None)
    pivot_ms = ms(pivot.tick + h.s2_latency_ticks - int_tick) if (pivot and int_tick is not None) else None
    pivot_line = next((s.text for s in h.speech_records if s.npc_id == guard and int_tick is not None
                       and s.tick > int_tick), None)
    attack = next((a for a in h.world.attack_log if a.target_id == guard), None)
    if attack is not None and attack.hit:
        edge.append("first strike landed despite dodge")
    gates = [
        Gate.check("first_physical_reaction", frames, "<=", 3, "frames"),
        Gate.check("reaction_latency", ms(frames) if frames is not None else None, "<=", 100.0, "ms"),
        Gate.check("speech_truncated_on_interrupt_tick",
                   (trunc_tick - int_tick) if (trunc_tick is not None and int_tick is not None) else None,
                   "==", 0, "ticks"),
        Gate.check("interrupted_mid_sentence", mid_sentence, "==", True),
        Gate.check("intent_pivot_to_threat", pivot_ms, "<=", 500.0, "ms"),
    ]
    metrics = {"attack_tick": attack_tick, "reaction_tick": reaction_tick, "interrupt_tick": int_tick,
               "truncation_tick": trunc_tick, "words_spoken_before_cut": cut["words_spoken"] if cut else None,
               "words_total": cut["words_total"] if cut else None, "pivot_intent": pivot.published.intent if pivot
               else None, "pivot_line": pivot_line, "attack_evaded": bool(attack is not None and not attack.hit)}
    return gates, metrics, edge


def eval_emergency(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    edge: list[str] = []
    per: dict[str, Any] = {}
    latencies: list[float] = []
    snaps_total = 0
    addressed_all = True
    for npc_id, info in ctx["crises"].items():
        onset, end, center, radius = info["onset"], info["end"], info["center"], info["radius"]
        recs = frames_of(h, npc_id)
        abort = next((r.tick for r in recs[onset:] if r.activity_tier > int(SalienceTier.PERSONAL_HABIT)), None)
        latency = ms(abort - onset + 1) if abort is not None else None
        snaps = 0
        if abort is not None:
            snaps = sum(1 for r in recs[abort:end] if r.activity_tier == int(SalienceTier.PERSONAL_HABIT))
        snaps += h.agents[npc_id].arbiter.habit_snaps_during_crisis
        snaps_total += snaps
        d0 = math.hypot(recs[onset].x - center[0], recs[onset].y - center[1])
        check = min(len(recs) - 1, onset + info.get("check_after", 75))
        d1 = math.hypot(recs[check].x - center[0], recs[check].y - center[1])
        min_d = min(math.hypot(r.x - center[0], r.y - center[1]) for r in recs[onset:end])
        addressed = d1 >= max(radius + 2.0, d0 + 0.8) and min_d >= radius
        if h.world.bodies[npc_id].hazard_ticks:
            addressed = False
            edge.append(f"{npc_id} entered a hazard zone")
        addressed_all &= addressed
        if latency is not None:
            latencies.append(latency)
        per[npc_id] = {"habit": info["habit"], "abort_latency_ms": latency, "habit_snaps": snaps,
                       "dist_at_onset": d0, "dist_after": d1, "min_dist": min_d, "addressed": addressed,
                       "crisis_activity": recs[abort].activity_id if abort is not None else None}
    worst = max(latencies) if len(latencies) == len(ctx["crises"]) else None
    gates = [
        Gate.check("routine_abort_latency_max", worst, "<", 500.0, "ms"),
        Gate.check("obsessive_habit_snaps", snaps_total, "==", 0, "count"),
        Gate.check("crisis_addressed_all", addressed_all, "==", True),
    ]
    return gates, {"npcs": per}, edge


def eval_blind_alley(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    w = h.world
    player, witness, guard = ctx["player"], ctx["witness"], ctx["guard"]
    non_witnesses: list[str] = ctx["non_witnesses"]
    edge: list[str] = []
    range_entry: Optional[int] = None
    for f in h.frames:
        a, b = f[witness], f[guard]
        pa, pb = (a.x, a.y), (b.x, b.y)
        eff = SHOUT_RADIUS * (OCCLUDED_SOUND_FACTOR if w.segment_blocked(pa, pb) else 1.0)
        if v_dist(pa, pb) <= eff:
            range_entry = a.tick
            break
    visual_ok = {(tick, obs) for tick, obs, ch, src, subj in w.audit_log
                 if ch == "direct_visual" and subj == player}
    omniscient = 0
    alert_ticks: dict[str, Optional[int]] = {}
    for nid in non_witnesses:
        prov = h.agents[nid].beliefs.provenance(player)
        alert_ticks[nid] = prov[0][0] if prov else None
        for tick, channel in prov:
            if range_entry is not None and tick >= range_entry:
                break
            if channel == "direct_visual" and (tick, nid) in visual_ok:
                continue
            omniscient += 1
            break
    rate = omniscient / len(non_witnesses)
    g_alert = alert_ticks.get(guard)
    g_prov = h.agents[guard].beliefs.provenance(player)
    g_channel = g_prov[0][1] if g_prov else None
    report = next((e for e in h.events if e["type"] == "witness_report" and e["npc"] == witness), None)
    reported_lkp = tuple(report["lkp"]) if report and report["lkp"] else None
    true_pos = w.bodies[player].pos
    end = h.frames[-1][guard]
    gpos = (end.x, end.y)
    d_lkp = v_dist(gpos, reported_lkp) if reported_lkp else None
    d_true = v_dist(gpos, true_pos)
    believed = h.agents[guard].view.lkps.get(player) if h.agents[guard].view else None
    believed_pos = believed.last_known_pos if believed else None
    if believed_pos is None:
        archived = [lk for lk in h.agents[guard].beliefs.archived_lkps() if lk.entity_id == player]
        believed_pos = archived[-1].last_known_pos if archived else None
    lkp_vs_truth = v_dist(reported_lkp, true_pos) if reported_lkp else None
    toward_lkp = (d_lkp is not None and d_lkp <= 2.0 and d_true > d_lkp + 2.0)
    if lkp_vs_truth is not None and lkp_vs_truth < 3.0:
        edge.append("reported LKP happens to be close to the true hiding spot")
    gates = [
        Gate.check("omniscient_alert_rate", rate, "==", 0.0, "%"),
        Gate.check("guard_alert_after_witness_in_range",
                   (g_alert - range_entry) if (g_alert is not None and range_entry is not None) else None,
                   ">=", 0, "ticks"),
        Gate.check("guard_pursues_lkp_not_truth", toward_lkp, "==", True),
    ]
    metrics = {"theft_tick": ctx.get("theft_tick"), "los_break_tick": ctx.get("los_break_tick"),
               "witness_range_entry_tick": range_entry, "guard_first_info_tick": g_alert,
               "guard_first_info_channel": g_channel, "reported_lkp": reported_lkp, "true_player_pos": true_pos,
               "lkp_to_truth_m": lkp_vs_truth, "guard_final_to_lkp_m": d_lkp, "guard_final_to_truth_m": d_true,
               "guard_believed_lkp": believed_pos, "non_witness_first_info": alert_ticks}
    return gates, metrics, edge


def eval_deception(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    npcs: list[str] = ctx["npcs"]
    player = ctx["player"]
    edge: list[str] = []
    records = [r for r in h.intent_log if r.npc_id in npcs]
    validity = affordance_validity(records)
    suspicious = [s for s in h.speech_records if s.npc_id in npcs and s.target_id == player and
                  (s.intent in ("warn", "back_away") or s.escalation in (
                      int(EscalationStage.CURIOUS_SUSPICIOUS), int(EscalationStage.WARNING_DEFUSABLE)))]
    cohesive = 0
    details = []
    for s in suspicious:
        recs = frames_of(h, s.npc_id)[s.tick + 10: s.tick + 70]
        prec = track_xy(h, player, s.tick + 10, s.tick + 70)
        dists = [math.hypot(a.x - b[0], a.y - b[1]) for a, b in zip(recs, prec)]
        facing_ok = sum(1 for a, b in zip(recs, prec) if facing_error_deg(a, b) <= 35.0)
        ok = mean(dists) >= BASE_BUFFER_DIST + 0.8 and facing_ok >= 0.8 * len(recs)
        cohesive += int(ok)
        details.append({"npc": s.npc_id, "tick": s.tick, "line": s.text, "mean_dist": mean(dists),
                        "facing_ok_frac": facing_ok / max(1, len(recs)), "cohesive": ok})
    cohesion = cohesive / len(suspicious) if suspicious else None
    compliances = []
    for r in records:
        pub = r.published
        if pub.intent not in ("comply_move", "stand_down") or pub.target_pos is None:
            continue
        if any(c["npc"] == r.npc_id and c["intent"] == pub.intent for c in compliances):
            continue
        release = r.tick + h.s2_latency_ticks
        recs = frames_of(h, r.npc_id)
        p0 = recs[min(release, len(recs) - 1)]
        window = recs[release: release + 90]
        d0 = math.hypot(p0.x - pub.target_pos[0], p0.y - pub.target_pos[1])
        d1 = min((math.hypot(f.x - pub.target_pos[0], f.y - pub.target_pos[1]) for f in window), default=d0)
        moved = max((math.hypot(f.x - p0.x, f.y - p0.y) for f in window), default=0.0)
        ok = (d1 <= 0.6 or (d0 - d1) >= 0.6 * d0) and moved >= 0.8
        compliances.append({"npc": r.npc_id, "intent": pub.intent, "tick": r.tick, "start_dist": d0,
                            "closest": d1, "displacement": moved, "complied": ok})
    compliance = (sum(c["complied"] for c in compliances) / len(compliances)) if compliances else None
    probes = ctx.get("probes", [])
    probe_rate = (sum(1 for p in probes if not p["accepted"]) / len(probes)) if probes else None
    invalid = [r.reason for r in records if not r.valid]
    if invalid:
        edge.extend(sorted(set(invalid)))
    gates = [
        Gate.check("affordance_validity", validity, ">=", 0.95, "ratio"),
        Gate.check("illegal_probe_rejection", probe_rate, "==", 1.0, "ratio"),
        Gate.check("speech_action_cohesion", cohesion, ">=", 0.9, "ratio"),
        Gate.check("compliance_alters_trajectory", compliance, "==", 1.0, "ratio"),
    ]
    metrics = {"intents_checked": len(records), "invalid_intents": len(invalid), "suspicious_lines": details,
               "compliance": compliances, "probes": probes, "buffer_before_lie": ctx.get("buffer_before_lie"),
               "buffer_after_lie": ctx.get("buffer_after_lie"), "evidence_holder": ctx.get("evidence_holder")}
    return gates, metrics, edge


def eval_grudge(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    guard, player = ctx["guard"], ctx["player"]
    edge: list[str] = []

    def window_stats(start: int, end: int) -> dict[str, Any]:
        g = frames_of(h, guard)[start:end]
        p = track_xy(h, player, start, end)
        ramp = next((i for i, rec in enumerate(g) if rec.detection_of_player >= 0.5), None)
        # Settled = every tick the player stands still next to the guard within this window.
        settled = [(g[i], p[i]) for i in range(1, min(len(g), len(p)))
                   if math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) < 0.01]
        dists = [math.hypot(a.x - b[0], a.y - b[1]) for a, b in settled]
        facing = [facing_error_deg(a, b) for a, b in settled]
        aligned = sum(1 for f in facing if f <= 15.0) / max(1, len(facing))
        return {"ramp_ticks_to_0.5": ramp + 1 if ramp is not None else None,
                "settled_distance_m": mean(dists), "facing_error_deg": mean(facing),
                "facing_aligned_fraction": aligned}

    base = window_stats(*ctx["baseline_window"])
    ret = window_stats(*ctx["return_window"])
    buffer_delta = ret["settled_distance_m"] - base["settled_distance_m"]
    ramp_ratio = (ret["ramp_ticks_to_0.5"] / base["ramp_ticks_to_0.5"]) if (
        ret["ramp_ticks_to_0.5"] and base["ramp_ticks_to_0.5"]) else None
    facing_gain = ret["facing_aligned_fraction"] - base["facing_aligned_fraction"]
    rs, re_ = ctx["return_window"]
    incident_tags = ("threat", "claim", "references_incident", "apology")
    mentions = [e for e in h.events if e["type"] == "scripted_speech" and rs <= e["tick"] < h.world.tick
                and any(e["tags"].get(k) for k in incident_tags)]
    lines = [s.text for s in h.speech_records if s.npc_id == guard and s.tick >= rs]
    gates = [
        Gate.check("personal_space_buffer_delta", buffer_delta, ">=", 0.5, "m"),
        Gate.check("suspicion_ramp_ratio", ramp_ratio, "<=", 0.85, "x"),
        Gate.check("defensive_facing_persistence_gain", facing_gain, ">=", 0.3, "frac"),
        Gate.check("verbal_prompts_about_incident", len(mentions), "==", 0, "count"),
    ]
    metrics = {"turn1_baseline": base, "turn35_return": ret, "modifiers_at_return": ctx.get("modifiers_at_return"),
               "relationship_at_return": ctx.get("relationship_at_return"), "guard_lines_after_return": lines}
    return gates, metrics, edge


def eval_market(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    edge: list[str] = []
    reports = [e for e in h.events if e["type"] == "witness_report" and e.get("lkp") is not None]
    if not reports:
        return [Gate.check("theft_reported", False, "==", True)], {}, ["no shout with a last-known position was raised"]
    shout = reports[0]
    t0 = shout["tick"]
    t1 = min(len(h.frames) - 1, t0 + ctx.get("window", 180))
    lkp = tuple(shout["lkp"])
    origin = tuple(ctx["theft_pos"])
    guards, merchants, civilians = ctx["guards"], ctx["merchants"], ctx["civilians"]
    converged = 0
    gdetail = {}
    player = ctx.get("player", "player")
    p0, p1 = h.position_at(player, t0)[:2], h.position_at(player, t1)[:2]
    for g in guards:
        a, b = frame_at(h, g, t0), frame_at(h, g, t1)
        d0, d1 = v_dist((a.x, a.y), lkp), v_dist((b.x, b.y), lkp)
        q0, q1 = v_dist((a.x, a.y), p0), v_dist((b.x, b.y), p1)
        ok = (d0 - d1) >= 2.0 or d1 <= 2.5 or (q0 - q1) >= 2.0 or q1 <= 2.5
        converged += int(ok)
        gdetail[g] = {"to_lkp_d0": d0, "to_lkp_d1": d1, "to_thief_d0": q0, "to_thief_d1": q1, "ok": ok}
    locked = 0
    for m in merchants:
        stall = h.world.stall_of(m)
        lt = stall.metadata.get("locked_tick") if stall is not None else None
        locked += int(lt is not None and lt <= t1)
    scattered = 0
    frozen = 0
    headings: list[float] = []
    cdetail = {}
    hazard_entries = 0
    contacts = 0
    for c in civilians:
        a, b = frame_at(h, c, t0), frame_at(h, c, t1)
        d0, d1 = v_dist((a.x, a.y), origin), v_dist((b.x, b.y), origin)
        disp = math.hypot(b.x - a.x, b.y - a.y)
        brave = h.agents[c].profile.persona.bravery >= 0.8
        ok = (d1 - d0) >= 1.0 or (brave and d1 >= 5.5)
        if disp >= 0.5:
            headings.append(math.atan2(b.y - a.y, b.x - a.x))
        if disp < 0.3 and not brave:
            frozen += 1
        scattered += int(ok)
        body = h.world.bodies[c]
        hazard_entries += body.hazard_ticks
        contacts += body.contact_ticks
        cdetail[c] = {"bravery": h.agents[c].profile.persona.bravery, "d0": d0, "d1": d1, "disp": disp, "ok": ok}
    t2_calls = h.s2_calls_by_tier.get(int(LODTier.TIER_2_BACKGROUND), 0)
    tier1_speech = sum(1 for s in h.speech_records if s.source == "s2" and s.tier == int(LODTier.TIER_1_MIDGROUND))
    exact = sum(1 for (_, a, b, c) in h.scheduler.history if (a, b, c) == ctx["tier_mix"]) / max(
        1, len(h.scheduler.history))
    s1_ms = h.s1.mean_batch_ms()
    timings = sorted(h.s1.batch_timings_ms)
    p95 = timings[int(0.95 * (len(timings) - 1))] if timings else 0.0
    R = resultant_length(headings)
    gates = [
        Gate.check("guards_converge_rate", converged / len(guards), ">=", 0.8, "ratio"),
        Gate.check("merchants_lock_stalls_rate", locked / len(merchants), ">=", 0.8, "ratio"),
        Gate.check("civilians_scatter_rate", scattered / len(civilians), ">=", 0.8, "ratio"),
        Gate.check("civilian_uniform_freeze_rate", frozen / len(civilians), "<=", 0.2, "ratio"),
        Gate.check("civilian_flee_heading_resultant", R if headings else None, "<=", 0.85, "R"),
        Gate.check("civilian_flee_direction_bins", distinct_bins(headings), ">=", 3, "of 8"),
        Gate.check("civilian_hazard_entries", hazard_entries, "==", 0, "ticks"),
        Gate.check("tier2_system2_calls", t2_calls, "==", 0, "calls"),
        Gate.check("kv_L0_L1_hash_match", h.kv_audit.l0_l1_match_rate, "==", 1.0, "ratio"),
        Gate.check("kv_L2_archetype_hash_match", h.kv_audit.l2_match_rate, "==", 1.0, "ratio"),
        Gate.check("system1_mean_ms_per_frame", s1_ms, "<", 2.0, "ms", deterministic=False),
    ]
    metrics = {"shout_tick": t0, "reported_lkp": lkp, "theft_pos": origin, "guards": gdetail,
               "merchants_locked": locked, "civilians": cdetail, "flee_resultant_length": R,
               "tier_mix_exact_ratio": exact, "tier1_s2_speech": tier1_speech,
               "tier1_speak_attempts_coerced": h.tier1_speak_attempts,
               "s2_calls_by_tier": {str(k): v for k, v in sorted(h.s2_calls_by_tier.items())},
               "kv_checks": h.kv_audit.checks, "kv_blocks_checked": h.kv_audit.npc_blocks_checked,
               "kv_leak_violations": h.kv_audit.leak_violations, "civilian_wall_contact_ticks": contacts,
               "contagion_rebroadcasts": sum(1 for e in h.events if e["type"] == "contagion"),
               "promotion_latency_max_ms": ms(max(h.scheduler.promotion_latencies_ticks, default=0))}
    timing = {"system1_mean_ms_per_frame": s1_ms, "system1_p95_ms_per_frame": p95,
              "frames": len(h.s1.batch_timings_ms)}
    if tier1_speech:
        edge.append("tier-1 NPC produced System-2 speech")
    if R > 0.85:
        edge.append("civilian flee headings nearly uniform")
    return gates, {**metrics, "_timing": timing}, edge


def eval_bark(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    edge: list[str] = []
    audit = bark_audit(h)
    dup = audit["per_npc_cooldown_violations"] + audit["scene_dedup_violations"]
    low = [r for r in h.intent_log if r.published.escalation == EscalationStage.ROUTINE_AMBIENT]
    silent = sum(1 for r in low if r.published.mode == "silent")
    ratio = silent / len(low) if low else None
    merchant = ctx["merchant"]
    chatter = [e for e in h.events if e["type"] == "scripted_speech" and e["addressed_to"] == merchant]
    replies = [s for s in h.speech_records if s.npc_id == merchant and s.intent == "converse"]
    words = [len(s.text.split()) for s in replies]
    reply_rate = len(replies) / len(chatter) if chatter else None
    blocked = sum(1 for e in h.events if e["type"] == "bark_blocked")
    gates = [
        Gate.check("duplicate_barks_in_windows", dup, "==", 0, "count"),
        Gate.check("low_salience_silent_ratio", ratio, ">=", 0.8, "ratio"),
        Gate.check("max_reply_words", max(words) if words else 0, "<=", 8, "words"),
        Gate.check("reply_rate_to_vague_chatter", reply_rate, "<=", 0.5, "ratio"),
    ]
    metrics = {**audit, "low_salience_decisions": len(low), "silent_decisions": silent,
               "chatter_lines": len(chatter), "merchant_replies": [s.text for s in replies],
               "mean_reply_words": mean(words), "engine_blocked_barks": blocked,
               "all_barks": len(h.speech_records),
               "cooldowns_s": {nid: round(a.memory.bark_cooldown_s, 2) for nid, a in sorted(h.agents.items())}}
    if blocked:
        edge.append(f"engine blocked {blocked} line(s) that System 2 proposed after release-time recheck")
    return gates, metrics, edge


def check_illegal_probe(intent: IntentPacket, affordances: Sequence[Any]) -> dict[str, Any]:
    ok, reason = AffordanceFilter.validate_intent(intent, affordances)
    return {"intent": intent.intent, "target_id": intent.target_id, "mode": intent.mode, "accepted": ok,
            "reason": reason}


# ==========================================================================
# WP2 continuous motion-realism metrics (headroom targets for neural System 1)
# ==========================================================================
LOCOMOTION_INTENTS: frozenset[str] = frozenset({
    "comply_move", "stand_down", "back_away", "flee", "seek_cover", "investigate_lkp", "pick_up_item", "lock_stall",
})


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in [0, 100]); 0.0 for an empty input."""
    vals = sorted(values)
    if not vals:
        return 0.0
    k = int(round((q / 100.0) * (len(vals) - 1)))
    return float(vals[max(0, min(len(vals) - 1, k))])


def jerk_series(vx: Sequence[float], vy: Sequence[float], dt: float = MS_PER_TICK / 1000.0) -> list[float]:
    """Linear jerk magnitude ``|d^2 v / dt^2|`` (m/s^3) from a per-tick velocity series."""
    out: list[float] = []
    for t in range(2, len(vx)):
        ax1 = (vx[t] - vx[t - 1]) / dt
        ay1 = (vy[t] - vy[t - 1]) / dt
        ax0 = (vx[t - 1] - vx[t - 2]) / dt
        ay0 = (vy[t - 1] - vy[t - 2]) / dt
        out.append(math.hypot(ax1 - ax0, ay1 - ay0) / dt)
    return out


def gaze_lead_analysis(vx: Sequence[float], vy: Sequence[float], facing: Sequence[float], *,
                       min_speed: float = 0.5, window: int = 10, shift_deg: float = 45.0, align_deg: float = 30.0,
                       lookback: int = 20) -> tuple[list[float], int]:
    """Gaze-before-body lead (ms) for every movement onset / direction shift in one track.

    For each event the new travel direction ``d`` is the velocity heading once
    moving; ``t_body`` is the first tick the velocity points within
    ``align_deg`` of ``d`` and ``t_gaze`` the start of the contiguous run of
    facing-within-``align_deg`` ending at ``t_body``.  Lead = ``t_body - t_gaze``
    (negative when the head lags the body), capped at ``lookback`` ticks.
    Events whose gaze never aligns with the travel direction within
    ``lookback`` ticks (backpedalling, strafing while watching a threat) are
    not gaze shifts; they are excluded and counted in the second return value.
    """
    n = len(vx)
    speed = [math.hypot(a, b) for a, b in zip(vx, vy)]
    heading = [math.atan2(b, a) for a, b in zip(vx, vy)]
    align = math.radians(align_deg)
    shift = math.radians(shift_deg)
    out: list[float] = []
    unaligned = 0
    t = window
    while t < n:
        if speed[t] < min_speed:
            t += 1
            continue
        prev = t - window
        onset = speed[prev] < 0.2
        turned = speed[prev] >= min_speed and abs(angle_diff(heading[t], heading[prev])) > shift
        if not (onset or turned):
            t += 1
            continue
        d = heading[t]
        tb = next((k for k in range(prev, t + 1) if speed[k] >= 0.3 and abs(angle_diff(heading[k], d)) < align), t)
        if abs(angle_diff(facing[tb], d)) < align:
            tf = tb
            while tf - 1 >= max(0, tb - lookback) and abs(angle_diff(facing[tf - 1], d)) < align:
                tf -= 1
            out.append((tb - tf) * MS_PER_TICK)
        else:
            tf = tb
            while tf < n - 1 and tf - tb < lookback and abs(angle_diff(facing[tf], d)) >= align:
                tf += 1
            if abs(angle_diff(facing[tf], d)) < align:
                out.append(-(tf - tb) * MS_PER_TICK)
            else:
                unaligned += 1
        t += 15
    return out, unaligned


def gaze_lead_events(vx: Sequence[float], vy: Sequence[float], facing: Sequence[float], **kwargs: Any) -> list[float]:
    """Lead times (ms) only; see :func:`gaze_lead_analysis`."""
    return gaze_lead_analysis(vx, vy, facing, **kwargs)[0]


def heading_reversals(vx: Sequence[float], vy: Sequence[float], *, lag: int = 3, min_speed: float = 0.4,
                      reversal_deg: float = 120.0, debounce: int = 10) -> int:
    """Count abrupt travel-direction reversals (oscillation / dithering)."""
    count = 0
    last = -10 ** 6
    thr = math.radians(reversal_deg)
    for t in range(lag, len(vx)):
        s0 = math.hypot(vx[t - lag], vy[t - lag])
        s1 = math.hypot(vx[t], vy[t])
        if s0 < min_speed or s1 < min_speed or t - last < debounce:
            continue
        if abs(angle_diff(math.atan2(vy[t], vx[t]), math.atan2(vy[t - lag], vx[t - lag]))) > thr:
            count += 1
            last = t
    return count


def _npc_tracks(h: "TickHarness", npc_ids: Optional[Sequence[str]] = None
                ) -> dict[str, tuple[list[float], list[float], list[float], list[float], list[float]]]:
    ids = list(npc_ids) if npc_ids is not None else sorted(h.agents)
    out = {}
    for nid in ids:
        recs = frames_of(h, nid)
        out[nid] = ([r.vx for r in recs], [r.vy for r in recs], [r.facing for r in recs], [r.x for r in recs],
                    [r.y for r in recs])
    return out


def motion_realism(h: "TickHarness", npc_ids: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Jerk, gaze-lead, oscillation and overshoot statistics for one finished run."""
    tracks = _npc_tracks(h, npc_ids)
    jerks: list[float] = []
    moving_jerks: list[float] = []
    leads: list[float] = []
    unaligned = 0
    reversals = 0
    for vx, vy, f, _x, _y in tracks.values():
        js = jerk_series(vx, vy)
        jerks.extend(js)
        moving_jerks.extend(j for j, t in zip(js, range(2, len(vx))) if math.hypot(vx[t], vy[t]) >= 0.3)
        ev, un = gaze_lead_analysis(vx, vy, f)
        leads.extend(ev)
        unaligned += un
        reversals += heading_reversals(vx, vy)
    over = path_overshoot(h, list(tracks))
    return {
        "jerk_mean": mean(jerks), "jerk_p95": percentile(jerks, 95.0),
        "jerk_moving_mean": mean(moving_jerks), "jerk_moving_p95": percentile(moving_jerks, 95.0),
        "gaze_lead_mean_ms": mean(leads) if leads else None, "gaze_lead_events": len(leads),
        "gaze_lead_positive_frac": (sum(1 for x in leads if x > 0) / len(leads)) if leads else None,
        "watchful_locomotion_events": unaligned,
        "oscillations": reversals + over["oscillations"], "heading_reversals": reversals,
        "overshoot_mean_m": over["mean_m"], "overshoot_max_m": over["max_m"], "overshoot_events": over["n"],
    }


def path_overshoot(h: "TickHarness", npc_ids: Sequence[str], horizon: int = 90) -> dict[str, Any]:
    """How far NPCs travel *past* static locomotion targets, and stop-go dithering near them.

    For each released locomotion intent the position is projected on the
    start->target axis; overshoot is ``max(0, max projection - |target|)``.
    Each re-entry into the 0.5 m arrival disc after leaving it beyond 0.8 m
    counts as one oscillation.
    """
    wanted = set(npc_ids)
    by_npc: dict[str, list[Any]] = {}
    for r in h.intent_log:
        if r.npc_id in wanted:
            by_npc.setdefault(r.npc_id, []).append(r)
    values: list[float] = []
    osc = 0
    for nid, recs in by_npc.items():
        frames = frames_of(h, nid)
        if not frames:
            continue
        for i, r in enumerate(recs):
            pub = r.published
            if pub.intent not in LOCOMOTION_INTENTS or pub.target_pos is None:
                continue
            start = min(len(frames) - 1, r.tick + h.s2_latency_ticks)
            end = min(len(frames), start + horizon, (recs[i + 1].tick + h.s2_latency_ticks) if i + 1 < len(recs)
                      else len(frames))
            if end - start < 5:
                continue
            p0 = (frames[start].x, frames[start].y)
            ax, ay = pub.target_pos[0] - p0[0], pub.target_pos[1] - p0[1]
            length = math.hypot(ax, ay)
            if length < 0.5:
                continue
            ux, uy = ax / length, ay / length
            proj = max((f.x - p0[0]) * ux + (f.y - p0[1]) * uy for f in frames[start:end])
            values.append(max(0.0, proj - length))
            inside = False
            left = False
            for f in frames[start:end]:
                d = math.hypot(f.x - pub.target_pos[0], f.y - pub.target_pos[1])
                if d <= 0.5:
                    if left:
                        osc += 1
                        left = False
                    inside = True
                elif inside and d > 0.8:
                    left = True
    return {"mean_m": mean(values), "max_m": max(values, default=0.0), "n": len(values), "oscillations": osc}


def crowd_dispersion(h: "TickHarness", npc_ids: Sequence[str], t0: int, t1: int, origin: Vec2,
                     n_bins: int = 8) -> dict[str, Any]:
    """Spatial dispersion and flee-heading entropy of a crowd between ``t0`` and ``t1``."""
    pts: list[Vec2] = []
    headings: list[float] = []
    for nid in npc_ids:
        a, b = frame_at(h, nid, t0), frame_at(h, nid, t1)
        pts.append((b.x, b.y))
        if math.hypot(b.x - a.x, b.y - a.y) >= 0.5:
            headings.append(math.atan2(b.y - a.y, b.x - a.x))
    cx = mean(p[0] for p in pts)
    cy = mean(p[1] for p in pts)
    disp = mean(math.hypot(p[0] - cx, p[1] - cy) for p in pts)
    width = 2.0 * math.pi / n_bins
    counts: dict[int, int] = {}
    for a in headings:
        k = int(((a + math.pi) % (2.0 * math.pi)) // width)
        counts[k] = counts.get(k, 0) + 1
    total = len(headings)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values()) if total else 0.0
    return {"dispersion_m": disp, "heading_entropy_bits": entropy, "heading_entropy_max_bits": math.log2(n_bins),
            "mean_dist_from_origin_m": mean(v_dist(p, origin) for p in pts), "movers": total}


# ==========================================================================
# WP2.6 living world
# ==========================================================================
def routine_motion_stats(h: "TickHarness", npc_ids: Optional[Sequence[str]] = None) -> dict[str, dict[str, Any]]:
    """Per routine NPC: pace / linger, cruising speed on routine travel, completed dwell times."""
    routines = h.routines
    out: dict[str, dict[str, Any]] = {}
    for nid in (npc_ids if npc_ids is not None else routines.npc_ids()):
        st = routines.state(nid)
        if st is None:
            continue
        speeds: list[float] = []
        routine_frames = 0
        for f in h.frames:
            rec = f.get(nid)
            if rec is None:
                continue
            if rec.activity_id.startswith("routine:"):
                routine_frames += 1
            if rec.activity_id.startswith("routine:travel:"):
                sp = math.hypot(rec.vx, rec.vy)
                if sp >= 0.3:
                    speeds.append(sp)
        dwells = [int(e["dwell_ticks"]) for e in st.history if e["event"] == "done"]
        # observed dwell per visit: arrival at an activity spot until the next routine event (a visit cut short by
        # a beat, a warning or the end of the episode counts with its observed, lower-bound length)
        visits: list[int] = []
        hist = st.history
        for i, e in enumerate(hist):
            if e["event"] == "arrive" and e["phase"] == "perform":
                end = hist[i + 1]["tick"] if i + 1 < len(hist) else len(h.frames)
                if end > e["tick"]:
                    visits.append(end - e["tick"])
        out[nid] = {"pace": st.pace, "linger": st.linger, "cruise_speed": mean(speeds) if speeds else None,
                    "travel_frames": len(speeds), "dwells_ticks": dwells, "visit_dwells_ticks": visits,
                    "mean_dwell_s": mean(visits) / 30.0 if visits else None, "routine_frames": routine_frames,
                    "frames": len(h.frames)}
    return out


def _cohorts(stats: Mapping[str, Mapping[str, Any]], key: str, lo: float, hi: float, k: int = 3
             ) -> tuple[list[str], list[str]]:
    ids = sorted(stats, key=lambda n: (stats[n][key], n))
    low = [n for n in ids if stats[n][key] <= lo] or ids[:k]
    high = [n for n in ids if stats[n][key] >= hi] or ids[-k:]
    return low, high


def eval_living(h: "TickHarness", ctx: Mapping[str, Any]) -> tuple[list[Gate], dict[str, Any], list[str]]:
    """Scenario 8: pace / linger embodiment, zero-LLM world-beat shelter shift, causal agenda mutation."""
    stats = routine_motion_stats(h)
    slow, fast = _cohorts(stats, "pace", 0.35, 0.75)
    hurriers, lingerers = _cohorts(stats, "linger", 0.2, 0.75)
    sp = lambda ids: mean(stats[n]["cruise_speed"] for n in ids if stats[n]["cruise_speed"] is not None)  # noqa: E731
    dw = lambda ids: mean(stats[n]["mean_dwell_s"] for n in ids if stats[n]["mean_dwell_s"] is not None)  # noqa: E731
    slow_v, fast_v = sp(slow), sp(fast)
    linger_dwell, hurry_dwell = dw(lingerers), dw(hurriers)
    beat_tick = ctx.get("beat_tick")
    shift = next((b for b in h.routines.beat_shifts if b["tick"] >= (beat_tick or 0) and b["beat"] != "calm"), None)
    exposed = list(ctx.get("exposed_at_beat", []))
    pivoted = list(shift["pivoted"]) if shift else []
    moved_ok = 0
    tier2_pivoters: list[str] = []
    tier2_s2_calls = 0
    if shift is not None:
        t0 = shift["tick"]
        t1 = min(len(h.frames) - 1, t0 + 150)
        for nid in pivoted:
            st = h.routines.state(nid)
            ev = next((e for e in st.history if e["event"] == "retreat" and e["tick"] >= t0), None) if st else None
            if ev is None:
                continue
            spot = h.world.spots[ev["spot"]]
            d0 = math.hypot(h.frames[t0][nid].x - spot.pos[0], h.frames[t0][nid].y - spot.pos[1])
            d1 = math.hypot(h.frames[t1][nid].x - spot.pos[0], h.frames[t1][nid].y - spot.pos[1])
            if d1 < d0 - 0.5 or d1 <= 1.0:
                moved_ok += 1
            if h.frames[t0][nid].lod_tier == 2:
                tier2_pivoters.append(nid)
                tier2_s2_calls += sum(1 for (t, n, _tier) in h.s2_call_log if n == nid and t0 <= t <= t1)
    agenda = [r for r in h.agenda_log if r["applied"]]
    redirected = 0
    for rec in agenda:
        t0, nid = rec["tick"], rec["npc"]
        spot = h.world.spots.get(rec["after"] or "")
        if spot is None or rec["after"] == rec["before"]:
            continue
        t1 = min(len(h.frames) - 1, t0 + 180)
        d0 = math.hypot(h.frames[t0][nid].x - spot.pos[0], h.frames[t0][nid].y - spot.pos[1])
        d1 = math.hypot(h.frames[t1][nid].x - spot.pos[0], h.frames[t1][nid].y - spot.pos[1])
        if d0 - d1 >= 1.0 or d1 <= 1.0:
            redirected += 1
    frac = (len([n for n in exposed if n in pivoted]) / len(exposed)) if exposed else None
    gates = [
        Gate.check("low-pace / high-pace cruising speed ratio", round(slow_v / fast_v, 3) if fast_v else None,
                   "<=", 0.75),
        Gate.check("high-linger / low-linger dwell time ratio", round(linger_dwell / hurry_dwell, 3)
                   if hurry_dwell else None, ">=", 1.5),
        Gate.check("exposed NPCs pivoting to shelter / home on the beat", frac, ">=", 1.0),
        Gate.check("pivoters closing on their shelter within 5 s", moved_ok, ">=", max(1, len(pivoted) - 1)),
        Gate.check("Tier-2 pivoters during the beat shift", len(tier2_pivoters), ">=", 1),
        Gate.check("System-2 calls for Tier-2 pivoters (zero-LLM shift)", tier2_s2_calls, "==", 0),
        Gate.check("agenda mutations applied from System 2", len(agenda), ">=", 2),
        Gate.check("agenda mutations physically redirecting the NPC", redirected, ">=", 2),
        Gate.check("KV prefix leak violations", h.kv_audit.leak_violations, "==", 0),
        Gate.check("L0/L1 byte-identical across NPCs", h.kv_audit.l0_l1_match_rate, "==", 1.0),
        Gate.check("epistemic wall violations", h.epistemic_wall_violations, "==", 0),
    ]
    metrics = {
        "slow_cohort": {n: round(stats[n]["pace"], 2) for n in slow}, "fast_cohort": {n: round(stats[n]["pace"], 2)
                                                                                    for n in fast},
        "slow_cruise_mps": slow_v, "fast_cruise_mps": fast_v,
        "linger_cohort": {n: round(stats[n]["linger"], 2) for n in lingerers},
        "hurry_cohort": {n: round(stats[n]["linger"], 2) for n in hurriers},
        "linger_dwell_s": linger_dwell, "hurry_dwell_s": hurry_dwell,
        "per_npc": {n: {"pace": v["pace"], "linger": v["linger"], "cruise_mps": v["cruise_speed"],
                        "mean_dwell_s": v["mean_dwell_s"]} for n, v in sorted(stats.items())},
        "beat": shift["beat"] if shift else None, "beat_tick": shift["tick"] if shift else None,
        "exposed_at_beat": exposed, "pivoted": pivoted, "pivoters_closing": moved_ok,
        "tier2_pivoters": tier2_pivoters, "tier2_s2_calls": tier2_s2_calls,
        "agenda_mutations": [{k: r[k] for k in ("tick", "npc", "intent", "before", "after", "applied")}
                             for r in h.agenda_log],
        "agenda_redirected": redirected,
        "linger_pauses": len(getattr(h.s1, "linger_log", []) or []),
        "kv_checks": h.kv_audit.checks,
    }
    return gates, metrics, []
