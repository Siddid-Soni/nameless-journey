//! Minimal std-only client for OpenAI-compatible *local* endpoints (`llama-server`, vLLM,
//! LM Studio, Ollama's `/v1`): `POST {base}/chat/completions` over plain HTTP/1.1.
//!
//! * Grammar enforcement: sends the per-turn compact GBNF (`grammar`, llama.cpp extension) when one
//!   is given, otherwise a JSON schema (`response_format: json_schema`) for servers without GBNF.
//!   Never both: llama-server treats them as competing constraints. This mirrors the request
//!   shape of `scripts/eval_s2_rpg_showdown.py`, which produced the WP2.7 S2 numbers.
//! * Thinking is disabled per request (`chat_template_kwargs.enable_thinking = false`) so hybrid
//!   reasoning models (Qwen3.5) answer with the JSON object straight away.
//! * Context cap: `n_ctx` (default 8192, e.g. Nemotron-3.5-Bolt-E4B in 8 GB VRAM) bounds the
//!   prompt + `max_tokens` budget client-side; over-long prompts fail fast instead of truncating.
//! * Local-only by design: no TLS. `https://` endpoints are rejected with a clear error.

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

pub const DEFAULT_N_CTX: u32 = 8192;
/// Conservative chars-per-token estimate for budget checks (no tokenizer on the client).
const CHARS_PER_TOKEN: f64 = 3.2;

#[derive(Debug, Clone)]
pub struct OpenAiCompatClient {
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub model: String,
    pub n_ctx: u32,
    pub timeout: Duration,
    pub api_key: Option<String>,
}

/// Decoding parameters for one S2 request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
}

impl Default for Sampling {
    /// Interactive dialogue defaults (WP2.7 live fix): enough entropy to escape verbatim loops,
    /// `repeat_penalty` 1.12 against slogan repetition.
    fn default() -> Self {
        Self { temperature: 0.65, top_p: 0.90, repeat_penalty: 1.12 }
    }
}

impl Sampling {
    /// Retry escalation: `+0.15` temperature per retry, capped at `0.95`.
    pub fn bumped(self, retries: u32) -> Self {
        Self { temperature: (self.temperature + 0.15 * retries as f32).min(0.95).max(self.temperature), ..self }
    }
}

#[derive(Debug, Clone)]
pub struct ChatResult {
    pub text: String,
    pub prompt_tokens_est: usize,
    pub finish_reason: String,
}

impl OpenAiCompatClient {
    /// `endpoint` like `http://127.0.0.1:8080/v1` (path defaults to `/v1`).
    pub fn new(endpoint: &str, model: &str, n_ctx: u32) -> Result<Self, String> {
        let e = endpoint.trim();
        if e.starts_with("https://") {
            return Err("https endpoints are not supported (local S2 only); use http://127.0.0.1:PORT/v1".into());
        }
        let rest = e.strip_prefix("http://").unwrap_or(e);
        let (hostport, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/v1"),
        };
        let (host, port) = match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| format!("bad port in {endpoint}"))?),
            None => (hostport.to_string(), 80),
        };
        if host.is_empty() {
            return Err(format!("bad endpoint {endpoint}"));
        }
        Ok(Self {
            host,
            port,
            base_path: path.trim_end_matches('/').to_string(),
            model: model.to_string(),
            n_ctx: if n_ctx == 0 { DEFAULT_N_CTX } else { n_ctx },
            timeout: Duration::from_secs(60),
            api_key: std::env::var("S2_API_KEY").ok().filter(|k| !k.is_empty()),
        })
    }

    pub fn estimate_tokens(text: &str) -> usize {
        ((text.chars().count() as f64) / CHARS_PER_TOKEN).ceil() as usize
    }

    /// Build the request body (exposed for tests).
    pub fn build_body(&self, system: &str, user: &str, gbnf: Option<&str>, max_tokens: usize, sampling: &Sampling) -> Result<Value, String> {
        let prompt_est = Self::estimate_tokens(system) + Self::estimate_tokens(user) + 16;
        if prompt_est + 8 >= self.n_ctx as usize {
            return Err(format!("prompt ~{prompt_est} tokens exceeds n_ctx {}", self.n_ctx));
        }
        let max_tokens = max_tokens.min(self.n_ctx as usize - prompt_est - 4).max(8);
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "repeat_penalty": sampling.repeat_penalty,
            "max_tokens": max_tokens,
            "stream": false,
            "cache_prompt": true,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        match gbnf {
            Some(g) => body["grammar"] = Value::String(g.to_string()),
            None => {
                body["response_format"] =
                    json!({"type": "json_schema", "json_schema": {"name": "npc_turn", "strict": true, "schema": s2_json_schema()}})
            }
        }
        Ok(body)
    }

    pub fn chat(&self, system: &str, user: &str, gbnf: Option<&str>, max_tokens: usize, sampling: &Sampling) -> Result<ChatResult, String> {
        let body = self.build_body(system, user, gbnf, max_tokens, sampling)?;
        let payload = serde_json::to_vec(&body).map_err(|e| e.to_string())?;
        let path = format!("{}/chat/completions", self.base_path);
        let resp = self.post(&path, &payload)?;
        dump_exchange(&body, &resp);
        let v: Value = serde_json::from_slice(&resp).map_err(|e| format!("bad JSON from endpoint: {e}"))?;
        if let Some(err) = v.get("error") {
            return Err(format!("endpoint error: {err}"));
        }
        let choice = v.get("choices").and_then(|c| c.get(0)).ok_or("no choices in response")?;
        let text = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .or_else(|| choice.get("text").and_then(|t| t.as_str()))
            .unwrap_or("")
            .to_string();
        Ok(ChatResult {
            text,
            prompt_tokens_est: Self::estimate_tokens(system) + Self::estimate_tokens(user),
            finish_reason: choice.get("finish_reason").and_then(|f| f.as_str()).unwrap_or("").to_string(),
        })
    }

    fn post(&self, path: &str, payload: &[u8]) -> Result<Vec<u8>, String> {
        let addr = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| format!("resolve {}:{}: {e}", self.host, self.port))?
            .next()
            .ok_or("no address")?;
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|e| format!("connect {addr}: {e}"))?;
        s.set_read_timeout(Some(self.timeout)).ok();
        s.set_write_timeout(Some(self.timeout)).ok();
        let auth = self
            .api_key
            .as_ref()
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nUser-Agent: npc-bench-s2/1\r\nContent-Type: application/json\r\nAccept: application/json\r\n{auth}Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            payload.len()
        );
        s.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
        s.write_all(payload).map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).map_err(|e| format!("read: {e}"))?;
        parse_http_response(&raw)
    }
}

/// Debug aid: when `S2_DUMP_DIR` is set, every request body + raw response is appended to
/// `$S2_DUMP_DIR/s2_payloads.jsonl` (one `{"request":..,"response":..}` object per line).
fn dump_exchange(body: &Value, resp: &[u8]) {
    let Ok(dir) = std::env::var("S2_DUMP_DIR") else { return };
    if dir.is_empty() {
        return;
    }
    let response: Value = serde_json::from_slice(resp).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(resp).into_owned()));
    let line = json!({"request": body, "response": response}).to_string();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(&dir).join("s2_payloads.jsonl")) {
        let _ = writeln!(f, "{line}");
    }
}

/// Split an HTTP/1.1 response, check status, and de-chunk the body if needed.
pub fn parse_http_response(raw: &[u8]) -> Result<Vec<u8>, String> {
    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("malformed HTTP response")?;
    let head = String::from_utf8_lossy(&raw[..sep]).to_string();
    let body = &raw[sep + 4..];
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .ok_or("no HTTP status")?;
    let chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body = if chunked { dechunk(body)? } else { body.to_vec() };
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {}", String::from_utf8_lossy(&body).chars().take(200).collect::<String>()));
    }
    Ok(body)
}

fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").ok_or("bad chunk header")?;
        let size_str = String::from_utf8_lossy(&b[..eol]);
        let size = usize::from_str_radix(size_str.split(';').next().unwrap_or("0").trim(), 16).map_err(|_| "bad chunk size")?;
        b = &b[eol + 2..];
        if size == 0 {
            return Ok(out);
        }
        if b.len() < size + 2 {
            return Err("truncated chunk".into());
        }
        out.extend_from_slice(&b[..size]);
        b = &b[size + 2..];
    }
}

/// Zero-whitespace compact GBNF for one S2 turn (Rust port of `build_compact_gbnf` in
/// `scripts/eval_s2_rpg_showdown.py`). `cmd` is limited to `none` plus the legal verbs that are
/// canonical (28-verb contract); `intent` to the legal affordance action types. `say` can never
/// contain `*`, so asterisk stage directions are impossible at decode time (the dialogue
/// sanitiser still runs afterwards as a second line of defence).
pub fn build_compact_gbnf(legal_cmds: &[&str], legal_intents: &[&str]) -> String {
    fn ident(s: &str) -> bool {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    }
    fn alts(items: &[&str]) -> String {
        items.iter().map(|c| format!(r#""\"{c}\"""#)).collect::<Vec<_>>().join(" | ")
    }
    let mut cmds: Vec<&str> = vec!["none"];
    for &c in legal_cmds {
        if let Some(canon) = crate::contract::canonical_verb(c)
            && !cmds.contains(&canon) {
                cmds.push(canon);
            }
    }
    let mut intents: Vec<&str> = Vec::new();
    for &i in legal_intents {
        if ident(i) && !intents.contains(&i) {
            intents.push(i);
        }
    }
    if intents.is_empty() {
        intents = vec!["converse", "hold_position"];
    }
    format!(
        concat!(
            r#"root ::= "{{" "\"reasoning\":" rstr ",\"mode\":" mode ",\"intent\":" intent ",\"stance\":{{\"fear\":" num01 ",\"trust\":" num01 ",\"urgency\":" num01 ",\"aggression\":" num01 "}},\"target_id\":" strnull ",\"game_action\":{{\"cmd\":" cmd ",\"target\":" shortstr ",\"value\":" num "}},\"say\":" saynull "}}""#,
            "\n",
            r#"mode ::= "\"speak\"" | "\"silent\"""#,
            "\nintent ::= {intents}\ncmd ::= {cmds}\n",
            r#"num01 ::= "0" ("." [0-9])? | "1""#,
            "\n",
            r#"num ::= ("0" | [1-9] [0-9]{{0,2}}) ("." [0-9])?"#,
            "\n",
            r#"char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt]"#,
            "\n",
            r#"saychar ::= [^"*\\\x00-\x1f] | "\\" ["\\/bfnrt]"#,
            "\n",
            r#"rstr ::= "\"" char{{1,60}} "\"""#,
            "\n",
            r#"shortstr ::= "\"" char{{0,32}} "\"""#,
            "\n",
            r#"strnull ::= "null" | shortstr"#,
            "\n",
            r#"saynull ::= "null" | "\"" saychar{{1,140}} "\"""#,
            "\n",
        ),
        intents = alts(&intents),
        cmds = alts(&cmds),
    )
}

/// JSON schema of the S2 turn object (mirrors the GBNF root rule).
pub fn s2_json_schema() -> Value {
    let prob = json!({"type": "number", "minimum": 0.0, "maximum": 1.0});
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["reasoning", "mode", "intent", "stance", "target_id", "game_action", "say"],
        "properties": {
            "reasoning": {"type": "string"},
            "mode": {"type": "string", "enum": ["speak", "silent"]},
            "intent": {"type": "string"},
            "stance": {"type": "object", "additionalProperties": false, "required": ["fear", "trust", "urgency", "aggression"],
                "properties": {"fear": prob, "trust": prob, "urgency": prob, "aggression": prob}},
            "target_id": {"type": ["string", "null"]},
            "game_action": {"type": "object", "additionalProperties": false, "required": ["cmd", "target", "value"],
                "properties": {"cmd": {"type": "string", "enum": crate::contract::GAME_ACTION_CMDS_V3}, "target": {"type": "string"}, "value": {"type": "number"}}},
            "say": {"type": ["string", "null"]},
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn parses_endpoints_and_rejects_tls() {
        let c = OpenAiCompatClient::new("http://127.0.0.1:8080/v1", "nemotron", 0).unwrap();
        assert_eq!((c.host.as_str(), c.port, c.base_path.as_str(), c.n_ctx), ("127.0.0.1", 8080, "/v1", 8192));
        assert!(OpenAiCompatClient::new("https://api.example.com/v1", "m", 8192).is_err());
        let small = OpenAiCompatClient::new("http://localhost:1/v1", "m", 64).unwrap();
        assert!(small.build_body("x".repeat(400).as_str(), "y", None, 32, &Sampling::default()).is_err(), "n_ctx enforced");
        let b = c.build_body("sys", "user", Some("root ::= \"{}\""), 160, &Sampling::default()).unwrap();
        assert_eq!(b["max_tokens"], 160);
        assert!((b["temperature"].as_f64().unwrap() - 0.65).abs() < 1e-6, "interactive default temperature");
        assert!((b["top_p"].as_f64().unwrap() - 0.90).abs() < 1e-6);
        assert!((b["repeat_penalty"].as_f64().unwrap() - 1.12).abs() < 1e-6);
        let greedy = c.build_body("sys", "user", None, 160, &Sampling { temperature: 0.0, ..Default::default() }).unwrap();
        assert_eq!(greedy["temperature"], 0.0, "deterministic 0.0 only when explicitly requested");
        assert!((Sampling::default().bumped(1).temperature - 0.8).abs() < 1e-6);
        assert_eq!(Sampling::default().bumped(2).temperature, 0.95);
        assert_eq!(Sampling::default().bumped(5).temperature, 0.95, "capped");
        assert!(b["grammar"].as_str().is_some());
        assert!(b.get("response_format").is_none(), "grammar and json_schema are mutually exclusive");
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
        let nb = c.build_body("sys", "user", None, 160, &Sampling::default()).unwrap();
        assert!(nb.get("grammar").is_none());
        assert_eq!(nb["response_format"]["json_schema"]["schema"]["properties"]["game_action"]["properties"]["cmd"]["enum"].as_array().unwrap().len(), 28);
    }

    #[test]
    fn compact_gbnf_restricts_verbs_intents_and_asterisks() {
        let all: Vec<&str> = crate::contract::GAME_ACTION_CMDS_V3.to_vec();
        let g = build_compact_gbnf(&all, &["converse", "trade", "bad intent\""]);
        for v in crate::contract::GAME_ACTION_CMDS_V3 {
            assert!(g.contains(&format!(r#""\"{v}\"""#)), "missing verb {v}");
        }
        assert_eq!(g.matches(r#""\"none\"""#).count(), 1);
        assert!(g.contains(r#"intent ::= "\"converse\"" | "\"trade\"""#));
        assert!(!g.contains("bad intent"));
        assert!(g.contains(r#"saychar ::= [^"*"#), "say must exclude asterisks");
        let small = build_compact_gbnf(&["open_trade", "not_a_verb", "mark_map_location"], &[]);
        assert!(small.contains(r#"cmd ::= "\"none\"" | "\"open_trade\"" | "\"lead_player_to\"""#), "{small}");
        assert!(small.contains(r#"intent ::= "\"converse\"" | "\"hold_position\"""#));
    }

    #[test]
    fn round_trip_against_local_mock_server_with_chunked_body() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = vec![0u8; 65536];
            let mut got = Vec::new();
            loop {
                let n = sock.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                if let Some(p) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&got[..p]).to_string();
                    let cl: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: ").map(|v| v.trim().parse().unwrap()))
                        .unwrap();
                    if got.len() >= p + 4 + cl {
                        let req: Value = serde_json::from_slice(&got[p + 4..p + 4 + cl]).unwrap();
                        assert!(req["grammar"].is_string());
                        break;
                    }
                }
            }
            let content = r#"{\"reasoning\": \"ok\", \"mode\": \"speak\", \"intent\": \"converse\", \"stance\": {\"fear\": 0.1, \"trust\": 0.5, \"urgency\": 0.1, \"aggression\": 0.0}, \"target_id\": \"player\", \"game_action\": {\"cmd\": \"none\", \"target\": \"\", \"value\": 0.0}, \"say\": \"Evening.\"}"#;
            let body = format!(r#"{{"choices":[{{"message":{{"content":"{content}"}},"finish_reason":"stop"}}]}}"#);
            let half = body.len() / 2;
            let chunked = format!("{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n", half, &body[..half], body.len() - half, &body[half..]);
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{chunked}");
            sock.write_all(resp.as_bytes()).unwrap();
        });
        let c = OpenAiCompatClient::new(&format!("http://127.0.0.1:{port}/v1"), "local", 8192).unwrap();
        let r = c.chat("system", "user", Some("root ::= x"), 64, &Sampling::default()).unwrap();
        server.join().unwrap();
        let v: Value = serde_json::from_str(&r.text).unwrap();
        assert_eq!(v["say"], "Evening.");
        assert_eq!(r.finish_reason, "stop");
    }
}
