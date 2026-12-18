"""A/B replay of captured engine_rs S2 payloads against a running llama-server.

usage: python3 -I scripts/ab_replay_s2_payloads.py <payloads.jsonl> <port> <label> <out.json> [n_samples]
(capture payloads with S2_DUMP_DIR=... cargo run --release --example replay_transcript)
Variants:
  asis      exact engine_rs request body (temp 0 once + n samples at the engine temp)
  no_amb    engine body with the trailing STORY/overheard block removed (heard is last)
  lean      trained Python-eval format (LEAN_L0_RPG_V3 from the DPO data + make_rpg_prompt L3),
            same legal list / intents / history / heard, Python compact GBNF
"""
import json, re, sys, time, urllib.request
from pathlib import Path

SRC, PORT, LABEL, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 6
TRAIN_L0 = json.loads((Path(__file__).resolve().parents[1] / "data" / "s2_rpg_dpo_train.jsonl").open().readline())["prompt"][0]["content"]


def py_gbnf(cmds, intents):
    cmds = list(dict.fromkeys(["none"] + cmds))
    intents = list(dict.fromkeys(intents)) or ["converse", "hold_position"]
    ca = " | ".join(f'"\\"{c}\\""' for c in cmds)
    ia = " | ".join(f'"\\"{i}\\""' for i in intents)
    return (
        'root ::= "{" "\\"reasoning\\":" rstr ",\\"mode\\":" mode ",\\"intent\\":" intent '
        '",\\"stance\\":{\\"fear\\":" num01 ",\\"trust\\":" num01 ",\\"urgency\\":" num01 '
        '",\\"aggression\\":" num01 "},\\"target_id\\":" strnull '
        '",\\"game_action\\":{\\"cmd\\":" cmd ",\\"target\\":" shortstr ",\\"value\\":" num '
        '"},\\"say\\":" saynull "}"\n'
        'mode ::= "\\"speak\\"" | "\\"silent\\""\n'
        f"intent ::= {ia}\ncmd ::= {ca}\n"
        'num01 ::= "0" ("." [0-9])? | "1"\n'
        'num ::= ("0" | [1-9] [0-9]{0,2}) ("." [0-9])?\n'
        'char ::= [^"\\\\\\x00-\\x1f] | "\\\\" ["\\\\/bfnrt]\n'
        'rstr ::= "\\"" char{1,40} "\\""\n'
        'shortstr ::= "\\"" char{0,22} "\\""\n'
        'strnull ::= "null" | shortstr\n'
        'saynull ::= "null" | "\\"" char{1,96} "\\""\n'
    )


def field(l3, key, default=""):
    m = re.search(rf"^{re.escape(key)}: (.*)$", l3, re.M)
    return m.group(1).strip() if m else default


def to_lean(body):
    user = body["messages"][1]["content"]
    l3 = user[user.index("[L3_PRIVATE_TAIL]"):]
    m = re.search(r"\[CHARACTER (\S+)\] (.+?) \((.+?)\)\n", l3)
    npc_id, name, role = m.groups()
    arch = re.search(r"\[L2_ARCHETYPE (\w+)\]", user).group(1)
    legal = field(l3, "legal_game_actions").split()
    intents = [re.sub(r"\(.*\)", "", x).strip() for x in field(l3, "intent_options").split(",") if x.strip()]
    hist = re.findall(r'turn \d+: Kael: "(.*?)" -> You: "(.*?)"\n', l3)
    heard = re.search(r'heard: Kael says: "(.*)"', l3).group(1)
    mem = field(l3, "player_memory", "stranger")
    mem = re.sub(r" \(trust=.*\)$", "", mem)
    world = re.search(r"WORLD: (.+?) —", user).group(1)
    rec = ""
    if hist:
        rec = "recent_dialogue:\n" + "\n".join(f'  Turn {i+1} | Them: "{u}" -> Me: "{me}"' for i, (u, me) in enumerate(hist)) + "\n"
    lean_user = (
        "[L1_SHARED_SCENE]\n"
        f"WORLD: {world} — rain-slick waystation and harbor crossroads at dusk.\n"
        "TENSION: Curfew bells approaching; harbor watch patrols tight after recent cargo thefts.\n"
        "LAWS: No weapons drawn in town; stolen manifests confiscated on sight; smugglers fined or arrested.\n"
        f"[L2_ARCHETYPE {arch}]\nROLE_CLASS: {arch}\n"
        "[L3_PRIVATE_TAIL]\n"
        f"[CHARACTER {npc_id}] {name} ({role})\n"
        f"role_boundary: ONLY {role} — never claim another job, trade, or rank.\n"
        f"speech_style: {field(l3, 'speech_style', 'plain_local')}\n"
        f"personal_stake: {field(l3, 'personal_stake')}\n"
        f"player_memory: {mem}\n"
        "player_motion: standing still 1.2m away, facing you (0.0 m/s)\n"
        "player_appearance: travel-worn cloak, hands empty\n"
        "active_context: ordinary encounter\n"
        f"recent_action_result: {field(l3, 'recent_action_result', 'none')}\n"
        f"legal_game_actions: {' '.join(legal)}\n"
        f"intent_options: {', '.join(intents)}\n"
        f"{rec}"
        f'heard: Stranger says: "{heard}"\n'
    )
    nb = dict(body)
    nb["messages"] = [{"role": "system", "content": TRAIN_L0}, {"role": "user", "content": lean_user}]
    nb["grammar"] = py_gbnf([c for c in legal if c != "none"], intents)
    return nb


def no_amb(body):
    nb = json.loads(json.dumps(body))
    u = nb["messages"][1]["content"]
    i = u.find("[STORY]")
    if i > 0:
        nb["messages"][1]["content"] = u[:i]
    return nb


def call(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        v = json.loads(r.read())
    ms = (time.perf_counter() - t0) * 1000
    txt = v["choices"][0]["message"].get("content") or ""
    try:
        o = json.loads(txt)
    except Exception:
        o = {"say": txt, "game_action": {"cmd": "<invalid>"}}
    return {"say": o.get("say"), "cmd": o.get("game_action", {}).get("cmd"), "reasoning": o.get("reasoning"), "ms": round(ms, 1),
            "accept": (v.get("timings") or {}).get("draft_n_accepted"), "draft_n": (v.get("timings") or {}).get("draft_n")}


rows = [json.loads(l)["request"] for l in open(SRC)]
variants = {"asis": lambda b: b, "no_amb": no_amb, "lean": to_lean}
res = {"label": LABEL, "variants": {}}
for vname, fn in variants.items():
    out = []
    for i, b in enumerate(rows):
        body = fn(b)
        heard = re.search(r'heard: \w+ says: "(.*)"', body["messages"][1]["content"]).group(1)
        greedy = call({**body, "temperature": 0.0})
        samples = [call({**body, "temperature": 0.55, "seed": 1000 + k}) for k in range(N)]
        out.append({"turn": i + 1, "heard": heard, "greedy": greedy, "samples": samples})
        print(f"[{LABEL}:{vname}] T{i+1} {heard!r:22} greedy=[{greedy['cmd']}] {greedy['say']!r} | sampled cmds={[s['cmd'] for s in samples]}", flush=True)
    allc = [t["greedy"]["cmd"] for t in out] + [s["cmd"] for t in out for s in t["samples"]]
    none_rate = sum(c == "none" for c in allc) / len(allc)
    ms = sorted(s["ms"] for t in out for s in t["samples"])
    res["variants"][vname] = {"turns": out, "none_rate": none_rate, "n": len(allc), "median_ms": ms[len(ms) // 2]}
    print(f"[{LABEL}:{vname}] none-rate {none_rate:.0%} over {len(allc)} calls, median {ms[len(ms)//2]:.0f} ms", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
