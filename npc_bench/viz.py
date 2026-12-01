"""Zero-dependency, self-contained HTML5 Canvas replay exporter (30 FPS).

Usage::

    rec = ReplayRecorder(title="ambush")
    rec.attach(harness)            # before harness.run(...)
    harness.run(240)
    export_replay_html(rec.to_trace(harness), "results/replays/ambush.html")

The written file is a single HTML document: inline CSS, inline vanilla JS and
the trace embedded as JSON.  It references no CDN, font, image or network
resource and works from ``file://``.

Visualised: walls / cover / stalls / notice boards, per-archetype NPC colours,
vision cones, a **velocity vector separate from the head-gaze arrow** (so
gaze-before-body and shoulder glances are visible), LKP markers whose opacity
follows belief confidence, expanding acoustic rings for every
``BroadcastSignal``, a per-NPC ``staleness_ms`` badge and speech bubbles that
turn red and truncate on ``[INTERRUPT]``.  Controls: Play/Pause, scrub slider,
0.25x / 1x / 2x speed and layer toggles.

WP2.5: when a world canon is bound (``harness.canon``) the trace carries each NPC's character
``name``, ``role`` and faction ``tag`` (shown instead of the raw id), the world title (header bar)
and the co-present named ties, drawn as subtle dashed lines - ally green, rival red - behind a
"named ties" checkbox.

WP2.6: ``ActivitySpot`` markers (labelled boxes: solid roofed = sheltered, dashed = exposed, with
capacity), a ``world_beat`` pill in the top bar that changes colour as the beat shifts, and each
NPC's active routine purpose (``active_agenda``) in the side panel on hover / click selection.

The recorder is an engine-side pre-tick hook (visualisation needs ground
truth); it is never handed to an NPC controller.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from .types import TICK_HZ


class ReplayRecorder:
    """Pre-tick hook that snapshots bodies, LKP beliefs, staleness and tiers every tick."""

    def __init__(self, title: str = "npc-bench replay") -> None:
        self.title = title
        self.entity_ids: list[str] = []
        self.frames: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}
        self._finished = False
        self.beats: list[dict[str, Any]] = []
        self.agendas: list[dict[str, Any]] = []
        self._last_agenda: dict[str, str] = {}
        self._last_beat: Optional[str] = None

    def attach(self, h: Any) -> "ReplayRecorder":
        h.pre_tick_hooks.insert(0, self)
        return self

    def __call__(self, h: Any, t: int) -> None:
        self._snapshot(h)

    def _snapshot(self, h: Any) -> None:
        w = h.world
        if not self.entity_ids:
            self.entity_ids = sorted(w.bodies)
            self._index = {eid: i for i, eid in enumerate(self.entity_ids)}
        bodies = []
        for eid in self.entity_ids:
            b = w.bodies[eid]
            bodies.append([round(b.x, 3), round(b.y, 3), round(b.facing, 3), round(b.vx, 3), round(b.vy, 3),
                           1 if b.active else 0])
        lkps: list[list[float]] = []
        stale: list[float] = []
        tiers: list[int] = []
        acts: list[str] = []
        t = w.tick
        for eid in self.entity_ids:
            a = h.agents.get(eid)
            if a is None:
                stale.append(-1.0)
                tiers.append(-1)
                acts.append("")
                continue
            ms = a.bus.staleness_ms(t)
            stale.append(round(ms, 0) if math.isfinite(ms) else -1.0)
            tiers.append(int(a.tier))
            acts.append(a.decision.activity.activity_id if a.decision is not None else "")
            if a.view is not None:
                for target, lk in sorted(a.view.lkps.items()):
                    if target in self._index:
                        lkps.append([self._index[eid], self._index[target], round(lk.last_known_pos[0], 2),
                                     round(lk.last_known_pos[1], 2), round(lk.confidence, 3)])
        self.frames.append({"b": bodies, "l": lkps, "s": stale, "r": tiers, "a": acts})
        beat = getattr(w, "world_beat", "calm")
        if beat != self._last_beat:
            self._last_beat = beat
            note = next((n for _t, b, n in reversed(getattr(w, "beat_log", [])) if b == beat), "")
            self.beats.append({"t": len(self.frames) - 1, "beat": beat, "note": note})
        routines = getattr(h, "routines", None)
        if routines is not None:
            for eid in routines.npc_ids():
                if eid not in self._index:
                    continue
                line = routines.get_active_agenda_line(eid)
                if self._last_agenda.get(eid) != line:
                    self._last_agenda[eid] = line
                    self.agendas.append({"t": len(self.frames) - 1, "e": self._index[eid], "text": line})

    def to_trace(self, h: Any) -> dict[str, Any]:
        """Finish recording (captures the final state) and build the serialisable trace."""
        if not self._finished:
            self._snapshot(h)
            self._finished = True
        w = h.world
        idx = self._index
        static = [{"id": o.obstacle_id, "kind": o.kind, "box": [round(o.min_x, 3), round(o.min_y, 3),
                                                                 round(o.max_x, 3), round(o.max_y, 3)]}
                  for o in w.obstacles.values()]
        canon = getattr(h, "canon", None)
        entities = []
        for eid in self.entity_ids:
            b = w.bodies[eid]
            ent = {"id": eid, "arch": b.archetype.value, "fov": b.fov_deg, "view": b.view_dist,
                   "r": b.radius, "npc": eid in h.agents}
            card = canon.card(eid) if canon is not None else None
            if card is not None:
                fac = canon.world.faction(card.archetype)
                ent.update(name=card.name, role=card.role_title, tag=fac.short_tag if fac is not None else "")
            entities.append(ent)
        ties: list[dict[str, Any]] = []
        if canon is not None:
            seen: dict[tuple[int, int], dict[str, Any]] = {}
            for a, b2, kind, rel in canon.tie_pairs():
                if a not in idx or b2 not in idx or kind not in ("ally", "rival"):
                    continue
                key = (min(idx[a], idx[b2]), max(idx[a], idx[b2]))
                prev = seen.get(key)
                if prev is None:
                    seen[key] = {"a": idx[a], "b": idx[b2], "kind": kind, "rel": rel}
                elif prev["kind"] != kind:
                    prev["kind"] = "rival"          # any grudge in either direction reads as rivalry
            ties = sorted(seen.values(), key=lambda t: (t["a"], t["b"]))
        speech: list[dict[str, Any]] = []
        for eid, a in h.agents.items():
            open_start: Optional[dict[str, Any]] = None
            for ev in a.bus.speech_log:
                if ev["event"] == "start":
                    open_start = {"e": idx[eid], "t0": ev["tick"], "t1": None, "text": ev["text"], "spoken": None,
                                  "trunc": False}
                    speech.append(open_start)
                elif open_start is not None and ev["text"] == open_start["text"]:
                    open_start["t1"] = ev["tick"]
                    if ev["event"] == "interrupted":
                        open_start["spoken"] = ev["spoken"]
                        open_start["trunc"] = str(ev["reason"]).startswith("interrupt:")
                    open_start = None
        for rec in h.speech_records:
            if rec.source == "s1":
                speech.append({"e": idx[rec.npc_id], "t0": rec.tick, "t1": rec.tick + 2 * TICK_HZ, "text": rec.text,
                               "spoken": None, "trunc": False})
        for ev in h.events:
            if ev["type"] == "scripted_speech" and ev["speaker"] in idx:
                dur = max(TICK_HZ, int(len(str(ev["text"]).split()) / 2.8 * TICK_HZ))
                speech.append({"e": idx[ev["speaker"]], "t0": ev["tick"], "t1": ev["tick"] + dur, "text": ev["text"],
                               "spoken": None, "trunc": False})
        n = len(self.frames)
        for sp in speech:
            if sp["t1"] is None:
                sp["t1"] = n
        signals = [{"t": s.tick, "x": s.origin_pos[0], "y": s.origin_pos[1], "u": round(s.urgency, 3),
                    "type": s.event_type, "e": idx.get(s.emitter_id, -1)} for s in h.board.log]
        interrupts = [{"t": ev["tick"], "e": idx[ev["npc"]], "type": ev["event"]} for ev in h.events
                      if ev["type"] == "interrupt" and ev["npc"] in idx]
        meta = {"title": self.title, "scene_id": w.scene_id, "width": w.width, "height": w.height,
                "tick_hz": TICK_HZ, "n_ticks": n, "hearing_range": getattr(h, "broadcast_hearing_range", 16.0)}
        if canon is not None:
            meta["world"] = {"id": canon.world.world_id, "title": canon.world.title, "split": canon.world.split}
        spots = [{"id": sp.spot_id, "type": sp.activity_type, "x": round(sp.pos[0], 3), "y": round(sp.pos[1], 3),
                  "cap": sp.capacity, "sheltered": sp.sheltered}
                 for sp in getattr(w, "spots", {}).values()]
        agenda_events = [{"t": ev["tick"], "e": idx[ev["npc"]], "intent": ev["intent"], "before": ev["before"],
                          "after": ev["after"]} for ev in h.events if ev["type"] == "agenda_change" and ev["npc"] in idx]
        return {
            "meta": meta, "static": static, "entities": entities, "frames": self.frames, "speech": speech,
            "signals": signals, "interrupts": interrupts, "ties": ties, "spots": spots, "beats": self.beats,
            "agendas": self.agendas, "agenda_events": agenda_events,
        }


def trace_from_harness(h: Any, recorder: ReplayRecorder) -> dict[str, Any]:
    return recorder.to_trace(h)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#14161b; --panel:#1d2027; --ink:#e6e8ee; --dim:#9aa1b0; --accent:#f5c542; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px 18px; align-items:baseline; }
header h1 { font-size:15px; margin:0; font-weight:600; }
header .meta { color:var(--dim); }
header .world { color:var(--accent); font-weight:600; }
.pill { display:none; padding:2px 10px; border-radius:999px; font-weight:600; font-size:12px; color:#0f1115; }
#agenda { font-size:12px; color:var(--ink); min-height:3.2em; }
#agenda .who { color:var(--accent); font-weight:600; }
canvas { cursor:crosshair; }
#tiesLegend { display:none; }
main { display:flex; flex-wrap:wrap; gap:12px; padding:0 16px 16px; }
#stage { flex:1 1 560px; min-width:280px; }
canvas { width:100%; height:auto; background:#0f1115; border-radius:6px; display:block; }
#controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:8px; }
button { background:var(--panel); color:var(--ink); border:1px solid #333845; border-radius:5px; padding:5px 10px; cursor:pointer; font:inherit; }
button.on { border-color:var(--accent); color:var(--accent); }
input[type=range] { flex:1 1 200px; accent-color:var(--accent); }
#side { flex:0 1 260px; min-width:220px; background:var(--panel); border-radius:6px; padding:10px 12px; }
#side h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--dim); margin:10px 0 6px; }
#side h2:first-child { margin-top:0; }
.legend div { display:flex; align-items:center; gap:8px; margin:3px 0; }
.sw { width:12px; height:12px; border-radius:50%; display:inline-block; flex:none; }
.ln { width:18px; height:3px; display:inline-block; flex:none; }
label { color:var(--dim); user-select:none; }
#hud { font-variant-numeric:tabular-nums; color:var(--dim); }
#log { max-height:180px; overflow:auto; font-size:12px; color:var(--dim); }
#log .int { color:#ff6b6b; }
</style>
</head>
<body>
<header><h1>__TITLE__</h1><span class="world" id="world"></span><span class="pill" id="beat" title="world beat"></span><span class="meta" id="meta"></span></header>
<main>
<div id="stage">
  <canvas id="cv" width="900" height="900"></canvas>
  <div id="controls">
    <button id="play">Play</button>
    <button data-speed="0.25">0.25x</button><button data-speed="1" class="on">1x</button><button data-speed="2">2x</button>
    <input id="scrub" type="range" min="0" max="0" value="0" step="1" aria-label="Scrub timeline">
    <span id="hud"></span>
  </div>
  <div id="controls2" style="display:flex;flex-wrap:wrap;gap:12px;margin-top:6px">
    <label><input type="checkbox" id="tCones" checked> vision cones (bold = Tier 0/1)</label>
    <label><input type="checkbox" id="tLkp" checked> LKP markers</label>
    <label><input type="checkbox" id="tStale" checked> staleness badges</label>
    <label><input type="checkbox" id="tSpeech" checked> speech</label>
    <label><input type="checkbox" id="tTrail" checked> trails</label>
    <label id="tiesToggle" style="display:none"><input type="checkbox" id="tTies" checked> named ties</label>
    <label id="spotsToggle" style="display:none"><input type="checkbox" id="tSpots" checked> activity spots</label>
  </div>
</div>
<aside id="side">
  <h2>Archetypes</h2>
  <div class="legend" id="legend"></div>
  <h2>Glyphs</h2>
  <div class="legend">
    <div><span class="ln" style="background:#f5c542"></span>head gaze (facing)</div>
    <div><span class="ln" style="background:#d9dde7"></span>velocity vector</div>
    <div><span class="sw" style="border:2px solid #ff9f43;background:none"></span>LKP (opacity = confidence)</div>
    <div><span class="sw" style="border:2px solid #7cc6ff;background:none"></span>broadcast ring</div>
    <div><span class="ln" style="background:#ff4d4d"></span>truncated speech [INTERRUPT]</div>
  </div>
  <div class="legend" id="tiesLegend">
    <div><span class="ln" style="background:repeating-linear-gradient(90deg,#4ade80 0 4px,transparent 4px 7px)"></span>ally tie</div>
    <div><span class="ln" style="background:repeating-linear-gradient(90deg,#f87171 0 4px,transparent 4px 7px)"></span>rival tie</div>
  </div>
  <div id="agendaBox" style="display:none">
    <h2>Selected NPC (hover / click)</h2>
    <div id="agenda">hover or click an NPC to see its routine</div>
  </div>
  <div class="legend" id="spotsLegend" style="display:none">
    <div><span class="sw" style="border-radius:2px;background:rgba(125,211,252,.35);border:1.5px solid #7dd3fc"></span>sheltered spot</div>
    <div><span class="sw" style="border-radius:2px;background:rgba(250,204,21,.12);border:1.5px dashed #facc15"></span>exposed spot</div>
  </div>
  <h2>Interrupts &amp; signals</h2>
  <div id="log"></div>
</aside>
</main>
<script id="trace" type="application/json">__TRACE__</script>
<script>
(function () {
  "use strict";
  const T = JSON.parse(document.getElementById("trace").textContent);
  const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
  const scrub = document.getElementById("scrub"), hud = document.getElementById("hud"), playBtn = document.getElementById("play");
  const N = T.frames.length, HZ = T.meta.tick_hz || 30, W = T.meta.width, H = T.meta.height;
  const COLORS = { guard:"#4f8cff", merchant:"#f59e0b", civilian:"#22c55e", hostile:"#ef4444", player:"#c084fc" };
  const STATIC = { wall:"#5b6070", cover:"#8b6b3d", stall:"#c9a227", notice:"#5f86b5", door:"#7d5a50" };
  const SIG = { theft_shout:"#ff9f43", attack_shout:"#ff4d4d", threaten_shout:"#ff4d4d", panic:"#7cc6ff", hazard:"#ff7a00", brawl:"#ff4d4d" };
  document.getElementById("meta").textContent = T.meta.scene_id + " · " + N + " ticks @ " + HZ + " Hz · " + T.entities.length + " bodies";
  const TIES = T.ties || [];
  const SPOTS = T.spots || [], BEATS = T.beats || [], AGENDAS = T.agendas || [], AGEV = T.agenda_events || [];
  const BEATC = { calm:"#86efac", rain:"#7dd3fc", dusk_curfew:"#c4b5fd", police_cordon:"#fca5a5", strike_march:"#fdba74" };
  let selected = -1, hover = -1;
  if (SPOTS.length) { ["spotsToggle"].forEach(function (id) { document.getElementById(id).style.display = ""; });
    document.getElementById("spotsLegend").style.display = "block"; }
  if (AGENDAS.length) document.getElementById("agendaBox").style.display = "block";
  function beatAt(f) { let b = null; for (let i = 0; i < BEATS.length; i++) { if (BEATS[i].t <= f) b = BEATS[i]; } return b; }
  function agendaAt(e, f) { let a = null; for (let i = 0; i < AGENDAS.length; i++) { const x = AGENDAS[i]; if (x.e === e && x.t <= f) a = x; } return a; }
  if (T.meta.world) document.getElementById("world").textContent = T.meta.world.title;
  if (TIES.length) { document.getElementById("tiesToggle").style.display = ""; document.getElementById("tiesLegend").style.display = "block"; }
  function label(e) { return e.name ? (e.name + (e.tag ? " [" + e.tag + "]" : "")) : e.id; }
  const legend = document.getElementById("legend");
  Object.keys(COLORS).forEach(function (k) {
    if (!T.entities.some(function (e) { return e.arch === k; })) return;
    const d = document.createElement("div");
    d.innerHTML = '<span class="sw" style="background:' + COLORS[k] + '"></span>' + k;
    legend.appendChild(d);
  });
  const log = document.getElementById("log");
  const logItems = [];
  T.interrupts.forEach(function (i) { logItems.push([i.t, '<span class="int">t=' + i.t + " INTERRUPT " + label(T.entities[i.e]) + ": " + i.type + "</span>"]); });
  T.signals.forEach(function (s) { logItems.push([s.t, "t=" + s.t + " broadcast " + s.type + " (u=" + s.u + ")"]); });
  logItems.sort(function (a, b) { return a[0] - b[0]; });
  log.innerHTML = logItems.map(function (x) { return "<div>" + x[1] + "</div>"; }).join("") || "<div>none</div>";
  scrub.max = Math.max(0, N - 1);
  let frame = 0, playing = false, speed = 1, acc = 0, last = null;
  const opt = { cones:true, lkp:true, stale:true, speech:true, trail:true, ties:true, spots:true };
  [["tCones","cones"],["tLkp","lkp"],["tStale","stale"],["tSpeech","speech"],["tTrail","trail"],["tTies","ties"],["tSpots","spots"]].forEach(function (p) {
    document.getElementById(p[0]).addEventListener("change", function (e) { opt[p[1]] = e.target.checked; draw(); });
  });
  function S() { return cv.width / Math.max(W, H); }
  function X(x) { return x * S(); }
  function Y(y) { return cv.height - y * S(); }
  function arrow(x0, y0, x1, y1, color, width) {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke();
    const a = Math.atan2(-(y1 - y0), x1 - x0), h = 6 + width;
    ctx.beginPath(); ctx.moveTo(X(x1), Y(y1));
    ctx.lineTo(X(x1) - h * Math.cos(a - 0.45), Y(y1) - h * Math.sin(a - 0.45));
    ctx.lineTo(X(x1) - h * Math.cos(a + 0.45), Y(y1) - h * Math.sin(a + 0.45));
    ctx.closePath(); ctx.fill();
  }
  function bubble(x, y, text, red, alpha, lift) {
    ctx.save(); ctx.globalAlpha = alpha; ctx.font = "12px system-ui, sans-serif";
    const pad = 5, w = Math.min(ctx.measureText(text).width, 260) + pad * 2, h = 20;
    let bx = X(x) - w / 2, by = Y(y) - 34 - h - (lift || 0);
    bx = Math.max(2, Math.min(cv.width - w - 2, bx)); by = Math.max(2, by);
    ctx.fillStyle = red ? "#5c1616" : "#f4f5f8"; ctx.strokeStyle = red ? "#ff4d4d" : "#c9ccd6"; ctx.lineWidth = red ? 2 : 1;
    ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(bx, by, w, h, 6); else ctx.rect(bx, by, w, h); ctx.fill(); ctx.stroke();
    ctx.fillStyle = red ? "#ffd6d6" : "#14161b"; ctx.textBaseline = "middle";
    let t = text; while (ctx.measureText(t).width > 260 && t.length > 4) t = t.slice(0, -2);
    ctx.fillText(t === text ? t : t + "…", bx + pad, by + h / 2);
    ctx.restore();
  }
  function draw() {
    const f = T.frames[frame]; if (!f) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = "#1c1f27"; ctx.lineWidth = 1;
    for (let g = 0; g <= Math.max(W, H); g += 1) {
      ctx.beginPath(); ctx.moveTo(X(g), Y(0)); ctx.lineTo(X(g), Y(H)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(0), Y(g)); ctx.lineTo(X(W), Y(g)); ctx.stroke();
    }
    T.static.forEach(function (o) {
      const b = o.box; ctx.fillStyle = STATIC[o.kind] || "#5b6070";
      ctx.fillRect(X(b[0]), Y(b[3]), X(b[2]) - X(b[0]), Y(b[1]) - Y(b[3]));
    });
    // WP2.6 activity spots: roofed solid boxes = sheltered, dashed = exposed
    if (opt.spots && SPOTS.length) {
      SPOTS.forEach(function (sp) {
        const r = 0.55 * S();
        ctx.save(); ctx.lineWidth = 1.5;
        if (sp.sheltered) { ctx.fillStyle = "rgba(125,211,252,0.18)"; ctx.strokeStyle = "#7dd3fc"; ctx.setLineDash([]); }
        else { ctx.fillStyle = "rgba(250,204,21,0.07)"; ctx.strokeStyle = "#facc15"; ctx.setLineDash([4, 3]); }
        ctx.fillRect(X(sp.x) - r, Y(sp.y) - r, 2 * r, 2 * r); ctx.strokeRect(X(sp.x) - r, Y(sp.y) - r, 2 * r, 2 * r);
        if (sp.sheltered) { ctx.beginPath(); ctx.moveTo(X(sp.x) - r - 3, Y(sp.y) - r); ctx.lineTo(X(sp.x), Y(sp.y) - r - 6);
          ctx.lineTo(X(sp.x) + r + 3, Y(sp.y) - r); ctx.stroke(); }
        ctx.globalAlpha = 0.75; ctx.fillStyle = sp.sheltered ? "#bae6fd" : "#fde68a"; ctx.font = "9px system-ui, sans-serif";
        ctx.textBaseline = "top"; ctx.fillText(sp.type.replace(/_/g, " ") + " ·" + sp.cap, X(sp.x) - r, Y(sp.y) + r + 2);
        ctx.restore();
      });
    }
    // acoustic broadcast rings
    T.signals.forEach(function (s) {
      const age = (frame - s.t) / HZ; if (age < 0 || age > 3) return;
      const r = Math.min(T.meta.hearing_range || 16, age * 7);
      ctx.save(); ctx.globalAlpha = Math.max(0, 0.55 * (1 - age / 3)) * (0.4 + 0.6 * s.u);
      ctx.strokeStyle = SIG[s.type] || "#7cc6ff"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(X(s.x), Y(s.y), r * S(), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    });
    // trails
    if (opt.trail) {
      T.entities.forEach(function (e, i) {
        ctx.save(); ctx.strokeStyle = COLORS[e.arch] || "#aaa"; ctx.globalAlpha = 0.35; ctx.lineWidth = 1.5; ctx.beginPath();
        let started = false;
        for (let k = Math.max(0, frame - 45); k <= frame; k++) {
          const b = T.frames[k].b[i]; if (!b[5]) { started = false; continue; }
          if (!started) { ctx.moveTo(X(b[0]), Y(b[1])); started = true; } else ctx.lineTo(X(b[0]), Y(b[1]));
        }
        ctx.stroke(); ctx.restore();
      });
    }
    // named ally / rival ties (subtle dashed lines)
    if (opt.ties && TIES.length) {
      TIES.forEach(function (t) {
        const a = f.b[t.a], b = f.b[t.b]; if (!a || !b || !a[5] || !b[5]) return;
        ctx.save(); ctx.globalAlpha = 0.45; ctx.setLineDash([5, 5]); ctx.lineWidth = 1.5;
        ctx.strokeStyle = t.kind === "ally" ? "#4ade80" : "#f87171";
        ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); ctx.stroke(); ctx.restore();
      });
    }
    // vision cones
    if (opt.cones) {
      T.entities.forEach(function (e, i) {
        const b = f.b[i]; if (!b[5] || !e.npc) return;
        const half = (e.fov * Math.PI / 180) / 2;
        const fg = f.r[i] >= 0 && f.r[i] <= 1;
        ctx.save(); ctx.globalAlpha = fg ? 0.07 : 0.018; ctx.fillStyle = COLORS[e.arch] || "#aaa";
        ctx.beginPath(); ctx.moveTo(X(b[0]), Y(b[1]));
        ctx.arc(X(b[0]), Y(b[1]), e.view * S(), -(b[2] + half), -(b[2] - half));
        ctx.closePath(); ctx.fill(); ctx.restore();
      });
    }
    // LKP markers
    if (opt.lkp) {
      f.l.forEach(function (m) {
        const owner = T.entities[m[0]], a = Math.max(0.08, m[4]);
        ctx.save(); ctx.globalAlpha = a; ctx.strokeStyle = "#ff9f43"; ctx.lineWidth = 2;
        const x = X(m[2]), y = Y(m[3]), r = 6;
        ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke();
        ctx.setLineDash([3, 4]); ctx.globalAlpha = a * 0.5; ctx.strokeStyle = COLORS[owner.arch] || "#aaa";
        const ob = f.b[m[0]]; ctx.beginPath(); ctx.moveTo(X(ob[0]), Y(ob[1])); ctx.lineTo(x, y); ctx.stroke();
        ctx.restore();
      });
    }
    // bodies, velocity vs gaze
    T.entities.forEach(function (e, i) {
      const b = f.b[i]; if (!b[5]) return;
      const c = COLORS[e.arch] || "#aaa";
      ctx.fillStyle = c; ctx.beginPath(); ctx.arc(X(b[0]), Y(b[1]), Math.max(4, e.r * S()), 0, 2 * Math.PI); ctx.fill();
      if (f.r[i] === 0) { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.stroke(); }
      const sp = Math.hypot(b[3], b[4]);
      if (sp > 0.05) arrow(b[0], b[1], b[0] + b[3] * 0.5, b[1] + b[4] * 0.5, "#d9dde7", 2);
      arrow(b[0], b[1], b[0] + Math.cos(b[2]) * 0.85, b[1] + Math.sin(b[2]) * 0.85, "#f5c542", 2);
      ctx.fillStyle = "#c9ccd6"; ctx.font = "10px system-ui, sans-serif"; ctx.textBaseline = "top";
      ctx.fillText(label(e), X(b[0]) + 7, Y(b[1]) + 5);
      if (opt.stale && e.npc && f.s[i] >= 0) {
        const st = f.s[i], k = Math.min(1, st / 1500);
        ctx.fillStyle = "rgb(" + Math.round(80 + 175 * k) + "," + Math.round(200 - 140 * k) + ",90)";
        ctx.fillText(Math.round(st) + "ms", X(b[0]) + 7, Y(b[1]) + 16);
      }
    });
    // speech bubbles
    if (opt.speech) {
      T.speech.forEach(function (s) {
        const b = f.b[s.e]; if (!b || !b[5]) return;
        if (frame >= s.t0 && frame <= s.t1) {
          const words = s.text.split(" "), n = Math.max(1, Math.min(words.length, Math.ceil((frame - s.t0 + 1) * 2.8 / HZ)));
          bubble(b[0], b[1], words.slice(0, n).join(" "), false, 0.95);
        } else if (s.trunc && frame > s.t1 && frame <= s.t1 + 1.5 * HZ) {
          bubble(b[0], b[1], (s.spoken || "") + "— [INTERRUPT]", true, 1 - (frame - s.t1) / (1.6 * HZ), 24);
        }
      });
    }
    // selected / hovered NPC ring and its agenda
    const focus = hover >= 0 ? hover : selected;
    if (focus >= 0 && f.b[focus] && f.b[focus][5]) {
      const b = f.b[focus];
      ctx.save(); ctx.strokeStyle = "#f5c542"; ctx.lineWidth = 2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(X(b[0]), Y(b[1]), Math.max(9, 0.6 * S()), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    }
    const bt = beatAt(frame), pill = document.getElementById("beat");
    if (bt && (BEATS.length > 1 || bt.beat !== "calm" || SPOTS.length)) {
      pill.style.display = "inline-block"; pill.style.background = BEATC[bt.beat] || "#e5e7eb";
      pill.textContent = "world_beat: " + bt.beat + (bt.note ? " — " + bt.note : "");
    }
    if (AGENDAS.length) {
      const box = document.getElementById("agenda");
      if (focus >= 0) {
        const a = agendaAt(focus, frame), e = T.entities[focus];
        const ev = AGEV.filter(function (x) { return x.e === focus && x.t <= frame; }).slice(-1)[0];
        box.innerHTML = '<span class="who"></span><br><span class="txt"></span><br><span class="ev" style="color:#9aa1b0"></span>';
        box.querySelector(".who").textContent = label(e) + (e.role ? " · " + e.role : "");
        box.querySelector(".txt").textContent = a ? a.text : "(no routine)";
        box.querySelector(".ev").textContent = ev ? ("t=" + ev.t + " " + ev.intent + ": " + ev.before + " → " + ev.after) : "";
      }
    }
    scrub.value = frame;
    hud.textContent = "tick " + frame + " / " + (N - 1) + "  ·  " + (frame / HZ).toFixed(2) + " s  ·  " + speed + "x";
  }
  function pick(ev) {
    const r = cv.getBoundingClientRect(), sx = (ev.clientX - r.left) * cv.width / r.width, sy = (ev.clientY - r.top) * cv.height / r.height;
    const f = T.frames[frame]; let best = -1, bd = 14;
    T.entities.forEach(function (e, i) { const b = f.b[i]; if (!b[5] || !e.npc) return;
      const d = Math.hypot(X(b[0]) - sx, Y(b[1]) - sy); if (d < bd) { bd = d; best = i; } });
    return best;
  }
  cv.addEventListener("mousemove", function (ev) { const p = pick(ev); if (p !== hover) { hover = p; draw(); } });
  cv.addEventListener("mouseleave", function () { hover = -1; draw(); });
  cv.addEventListener("click", function (ev) { selected = pick(ev); draw(); });
  function tick(ts) {
    if (!playing) { last = null; return; }
    if (last !== null) {
      acc += (ts - last) / 1000 * speed;
      while (acc >= 1 / HZ) { acc -= 1 / HZ; if (frame < N - 1) frame++; else { playing = false; playBtn.textContent = "Play"; } }
    }
    last = ts; draw();
    if (playing) requestAnimationFrame(tick);
  }
  playBtn.addEventListener("click", function () {
    if (frame >= N - 1) frame = 0;
    playing = !playing; playBtn.textContent = playing ? "Pause" : "Play";
    if (playing) requestAnimationFrame(tick);
  });
  document.querySelectorAll("button[data-speed]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      speed = parseFloat(btn.dataset.speed);
      document.querySelectorAll("button[data-speed]").forEach(function (b) { b.classList.toggle("on", b === btn); });
      draw();
    });
  });
  scrub.addEventListener("input", function () { frame = parseInt(scrub.value, 10) || 0; draw(); });
  document.addEventListener("keydown", function (e) {
    if (e.key === " ") { e.preventDefault(); playBtn.click(); }
    else if (e.key === "ArrowRight") { frame = Math.min(N - 1, frame + 1); draw(); }
    else if (e.key === "ArrowLeft") { frame = Math.max(0, frame - 1); draw(); }
  });
  const m = /t=(\d+)/.exec(window.location.hash || "");
  if (m) frame = Math.max(0, Math.min(N - 1, parseInt(m[1], 10)));
  draw();
})();
</script>
</body>
</html>
"""


def render_replay_html(trace: Mapping[str, Any]) -> str:
    """Render a trace into a self-contained HTML document string."""
    for key in ("meta", "static", "entities", "frames", "speech", "signals"):
        if key not in trace:
            raise ValueError(f"trace is missing '{key}'")
    payload = dict(trace)
    payload.setdefault("interrupts", [])
    payload.setdefault("ties", [])
    for key in ("spots", "beats", "agendas", "agenda_events"):
        payload.setdefault(key, [])
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    blob = blob.replace("</", "<\\/").replace("<!--", "<\\!--")
    title = html.escape(str(trace["meta"].get("title", "npc-bench replay")))
    return _TEMPLATE.replace("__TITLE__", title).replace("__TRACE__", blob)


def export_replay_html(trace: Mapping[str, Any], out_path: str | Path) -> Path:
    """Write ``trace`` as a single self-contained ``.html`` replay; returns the path."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_replay_html(trace), encoding="utf-8")
    return path


__all__ = ["ReplayRecorder", "export_replay_html", "render_replay_html", "trace_from_harness"]
