//! Managed local System-2 server (`llama-server` + DFlash draft) for `--backend openai`.
//!
//! The shipped Windows build has no launcher script: when the game runs with `--backend openai`
//! and no `--s2-endpoint`, this module finds the bundled `llama/llama-server(.exe)` and the S2
//! GGUF, starts the server on a free localhost port with no console window, polls `/health` in
//! the background (the game window opens immediately; NPCs use the simple mock brain until the
//! model is ready), shows a small status banner, and kills the server when the game exits — on
//! Windows also when the game crashes (Job Object with KILL_ON_JOB_CLOSE).
//!
//! Search order (first hit wins):
//!   server  $LLAMA_SERVER | <root>/llama/llama-server[.exe] | <root>/third_party/llama_cpp/llama-b13331/llama-server
//!   model   $S2_GGUF | <root>/game/assets/runtime/<S2_GGUF_NAME> | <root>/checkpoints/exp_s2_rpg_v1/<S2_GGUF_NAME>
//!   draft   $S2_DRAFT_GGUF | <root>/game/assets/runtime/<DRAFT_GGUF_NAME> | HF cache (Anbeeld/Qwen3.5-4B-DFlash-GGUF)
//!           ($S2_NO_DRAFT=1 disables speculative decoding)

use bevy::prelude::*;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Neon's Phase-7 champion: Qwen3.5-4B RPG DPO, LoRA scaled to lambda = 0.65, Q4_K_M.
pub const S2_GGUF_NAME: &str = "qwen35_4b_rpg_dpo_cal065_q4km.gguf";
/// Anbeeld/Qwen3.5-4B-DFlash-GGUF draft model for `--spec-type draft-dflash`.
pub const DRAFT_GGUF_NAME: &str = "qwen35-4b-dflash-Q4_K_M.gguf";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(420);

#[cfg(windows)]
const SERVER_EXE: &str = "llama-server.exe";
#[cfg(not(windows))]
const SERVER_EXE: &str = "llama-server";

#[derive(Debug, Clone, PartialEq)]
pub enum SidecarState {
    Starting { since: Instant },
    Ready { after_secs: f32 },
    Failed(String),
}

/// Shared with the UI banner.
#[derive(Resource, Clone)]
pub struct S2Sidecar {
    pub state: Arc<Mutex<SidecarState>>,
    child: Arc<Mutex<Option<Child>>>,
    /// Folder holding the game and llama-server logs (shown in the failure banner).
    pub log_dir: PathBuf,
}

struct Plan {
    server: PathBuf,
    model: PathBuf,
    draft: Option<PathBuf>,
    port: u16,
    n_ctx: u32,
    log_path: PathBuf,
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name).ok().filter(|s| !s.is_empty()).map(PathBuf::from)
}

fn first_file(cands: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    cands.into_iter().find(|p| p.is_file())
}

fn server_candidates(root: &Path) -> Vec<PathBuf> {
    env_path("LLAMA_SERVER")
        .into_iter()
        .chain([root.join("llama").join(SERVER_EXE), root.join("third_party/llama_cpp/llama-b13331").join(SERVER_EXE)])
        .collect()
}

fn model_candidates(root: &Path) -> Vec<PathBuf> {
    env_path("S2_GGUF")
        .into_iter()
        .chain([root.join("game/assets/runtime").join(S2_GGUF_NAME), root.join("checkpoints/exp_s2_rpg_v1").join(S2_GGUF_NAME)])
        .collect()
}

fn draft_candidates(root: &Path) -> Vec<PathBuf> {
    if std::env::var("S2_NO_DRAFT").is_ok_and(|v| v == "1") {
        return Vec::new();
    }
    let mut cands: Vec<PathBuf> = env_path("S2_DRAFT_GGUF").into_iter().collect();
    cands.push(root.join("game/assets/runtime").join(DRAFT_GGUF_NAME));
    let hub = env_path("HF_HUB_CACHE").or_else(|| {
        env_path("HOME").or_else(|| env_path("USERPROFILE")).map(|h| h.join(".cache/huggingface/hub"))
    });
    if let Some(hub) = hub {
        let snaps = hub.join("models--Anbeeld--Qwen3.5-4B-DFlash-GGUF/snapshots");
        if let Ok(rd) = std::fs::read_dir(snaps) {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = rd
                .flatten()
                .map(|e| e.path().join(DRAFT_GGUF_NAME))
                .filter(|p| p.is_file())
                .map(|p| (p.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), p))
                .collect();
            found.sort();
            cands.extend(found.into_iter().rev().map(|(_, p)| p));
        }
    }
    cands
}

/// Log every place we looked for `what`, so a missing file is obvious in the tester's log.
fn report_search(what: &str, cands: &[PathBuf]) -> Option<PathBuf> {
    let hit = first_file(cands.iter().cloned());
    println!("[nameless-s2] {what}: {}", hit.as_ref().map_or("NOT FOUND".to_string(), |p| p.display().to_string()));
    for c in cands {
        let state = match c.metadata() {
            Ok(m) => format!("found, {:.1} MB", m.len() as f64 / 1e6),
            Err(_) => "missing".into(),
        };
        println!("[nameless-s2]     searched {} ({state})", c.display());
    }
    hit
}

fn free_port() -> Option<u16> {
    TcpListener::bind("127.0.0.1:0").ok()?.local_addr().ok().map(|a| a.port())
}

fn health_ok(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    if s.write_all(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200")
}

fn tail(path: &Path, lines: usize) -> String {
    let s = std::fs::read_to_string(path).unwrap_or_default();
    let v: Vec<&str> = s.lines().collect();
    v[v.len().saturating_sub(lines)..].join("\n")
}

/// Turn the server log (and our own error) into a one-line reason a tester can understand.
fn friendly_reason(log: &str, err: &str) -> String {
    let l = log.to_lowercase();
    let e = err.to_lowercase();
    // Windows NTSTATUS exit codes from a process that never got going.
    if e.contains("0xc0000135") || e.contains("3221225781") {
        "a required system file (DLL) is missing - install the Microsoft Visual C++ Redistributable x64".into()
    } else if e.contains("0xc000001d") || e.contains("3221225501") {
        "your processor is missing an instruction set the dialogue server needs".into()
    } else if e.contains("cannot start") {
        "llama-server.exe could not be launched (blocked by antivirus, or the install is incomplete)".into()
    } else if l.contains("unknown model architecture") {
        "the bundled llama-server is too old for this model (packaging bug - send the logs)".into()
    } else if l.contains("out of memory") || l.contains("failed to allocate") || l.contains("erroroutofdevicememory") {
        "your graphics card does not have enough memory (needs about 6 GB)".into()
    } else if l.contains("no vulkan devices") || l.contains("vk_error_incompatible_driver") || l.contains("failed to initialize vulkan") {
        "no compatible graphics driver found (update your GPU driver)".into()
    } else if l.contains("failed to load model") || l.contains("error loading model") {
        "the dialogue model file is damaged (re-run the installer)".into()
    } else if l.contains("address already in use") || l.contains("couldn't bind") {
        "the dialogue server could not open its local network port (firewall or security software?)".into()
    } else if e.contains("not healthy after") {
        "the dialogue model took too long to load (slow disk, or the GPU is busy)".into()
    } else {
        format!("the dialogue server stopped unexpectedly ({})", err.lines().next().unwrap_or("no error text"))
    }
}

impl S2Sidecar {
    /// Start the managed server when `cfg` asks for `openai` with no explicit endpoint and the
    /// bundled server + model exist. Rewrites `cfg` to point at the managed server.
    pub fn maybe_start(root: &Path, cfg: &mut crate::net::EngineConfig, log_dir: &Path) -> Option<S2Sidecar> {
        if cfg.backend != "openai" || cfg.s2_endpoint.is_some() {
            return None;
        }
        let log_path = log_dir.join("llama_server.log");
        let fail = |msg: String| {
            failure_block(&msg, "startup check failed before llama-server was launched", "-", None);
            Some(S2Sidecar {
                state: Arc::new(Mutex::new(SidecarState::Failed(msg))),
                child: Arc::new(Mutex::new(None)),
                log_dir: log_dir.to_path_buf(),
            })
        };
        println!("[nameless-s2] install root: {}", root.display());
        let server = report_search("llama-server", &server_candidates(root));
        let model = report_search("dialogue model", &model_candidates(root));
        let draft = report_search("DFlash draft (optional)", &draft_candidates(root));
        let Some(server) = server else {
            return fail(format!("{SERVER_EXE} is missing from {} (re-run the installer)", root.join("llama").display()));
        };
        let Some(model) = model else {
            return fail(format!("the dialogue model {S2_GGUF_NAME} was not downloaded (re-run the installer)"));
        };
        let Some(port) = free_port() else {
            return fail("no free localhost network port for the dialogue server".into());
        };
        let plan = Plan { server, model, draft, port, n_ctx: cfg.n_ctx.max(4096), log_path: log_path.clone() };
        cfg.s2_endpoint = Some(format!("http://127.0.0.1:{port}/v1"));
        if cfg.s2_model.is_none() {
            cfg.s2_model = plan.model.file_stem().map(|s| s.to_string_lossy().into_owned());
        }

        let sc = S2Sidecar {
            state: Arc::new(Mutex::new(SidecarState::Starting { since: Instant::now() })),
            child: Arc::new(Mutex::new(None)),
            log_dir: log_dir.to_path_buf(),
        };
        let bg = sc.clone();
        thread::Builder::new()
            .name("nameless-s2-sidecar".into())
            .spawn(move || bg.run(plan))
            .expect("spawn s2 sidecar thread");
        Some(sc)
    }

    fn set(&self, s: SidecarState) {
        if let Ok(mut g) = self.state.lock() {
            *g = s;
        }
    }

    fn run(&self, plan: Plan) {
        let t0 = Instant::now();
        // Attempt 1 with the DFlash draft; if that dies, retry once without speculative decoding.
        let attempts: Vec<Option<&PathBuf>> = match plan.draft.as_ref() {
            Some(d) => vec![Some(d), None],
            None => vec![None],
        };
        let mut last_err = String::new();
        let mut last_cmd = String::new();
        for (i, draft) in attempts.iter().enumerate() {
            last_cmd = format!("{:?}", self.command(&plan, *draft));
            match self.spawn(&plan, *draft, i > 0) {
                Ok(()) => {}
                Err(e) => {
                    last_err = e;
                    break;
                }
            }
            match self.wait_healthy(&plan, t0) {
                Ok(()) => {
                    let secs = t0.elapsed().as_secs_f32();
                    println!(
                        "[nameless-s2] dialogue server ready after {secs:.1}s on port {} ({}{})",
                        plan.port,
                        S2_GGUF_NAME,
                        if draft.is_some() { " + DFlash" } else { ", no draft" }
                    );
                    self.set(SidecarState::Ready { after_secs: secs });
                    // Stay alive: on Linux PR_SET_PDEATHSIG fires when the *thread* that spawned
                    // the server exits, and watching also catches a server crash mid-game.
                    self.watch(&plan);
                    return;
                }
                Err(e) => {
                    eprintln!(
                        "[nameless-s2] attempt {}/{} ({}) failed: {e}",
                        i + 1,
                        attempts.len(),
                        if draft.is_some() { "with DFlash draft" } else { "without draft" }
                    );
                    last_err = e;
                    self.kill();
                }
            }
        }
        let reason = friendly_reason(&tail(&plan.log_path, 200), &last_err);
        failure_block(&reason, &last_err, &last_cmd, Some(&plan.log_path));
        self.set(SidecarState::Failed(reason));
    }

    fn spawn(&self, plan: &Plan, draft: Option<&PathBuf>, append_log: bool) -> Result<(), String> {
        if let Some(dir) = plan.log_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let log = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append_log)
            .truncate(!append_log)
            .open(&plan.log_path)
            .map_err(|e| format!("cannot open {}: {e}", plan.log_path.display()))?;
        let log2 = log.try_clone().map_err(|e| e.to_string())?;
        let mut cmd = self.command(plan, draft);
        cmd.stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log2));
        println!("[nameless-s2] command: {cmd:?}");
        println!(
            "[nameless-s2] starting llama-server on port {}{} (log {})",
            plan.port,
            if draft.is_some() { " with DFlash draft" } else { " without draft" },
            plan.log_path.display()
        );
        let child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", plan.server.display()))?;
        #[cfg(windows)]
        win::kill_with_parent(&child);
        *self.child.lock().map_err(|_| "sidecar lock poisoned".to_string())? = Some(child);
        Ok(())
    }

    fn command(&self, plan: &Plan, draft: Option<&PathBuf>) -> Command {
        let mut cmd = Command::new(&plan.server);
        cmd.arg("-m").arg(&plan.model);
        cmd.args(["-c", &plan.n_ctx.to_string(), "-ngl", "99", "-fa", "on", "-np", "1", "--reasoning-budget", "0"]);
        cmd.args(["--host", "127.0.0.1", "--port", &plan.port.to_string()]);
        if let Some(d) = draft {
            cmd.arg("-md").arg(d).args(["-ngld", "99", "--spec-type", "draft-dflash"]);
        }
        let server_dir = plan.server.parent().unwrap_or(Path::new("."));
        cmd.current_dir(server_dir);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        #[cfg(unix)]
        {
            let ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{}:{ld}", server_dir.display()));
            use std::os::unix::process::CommandExt;
            // SAFETY: prctl is async-signal-safe; kills the server if the game dies without cleanup.
            unsafe {
                cmd.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    Ok(())
                });
            }
        }
        cmd
    }

    fn wait_healthy(&self, plan: &Plan, t0: Instant) -> Result<(), String> {
        loop {
            {
                let mut g = self.child.lock().map_err(|_| "sidecar lock poisoned".to_string())?;
                match g.as_mut() {
                    None => return Err("server was stopped".into()),
                    Some(c) => {
                        if let Ok(Some(status)) = c.try_wait() {
                            *g = None;
                            return Err(format!("llama-server exited during startup ({})", describe_exit(status)));
                        }
                    }
                }
            }
            if health_ok(plan.port) {
                return Ok(());
            }
            if t0.elapsed() > HEALTH_TIMEOUT {
                return Err(format!("not healthy after {}s", HEALTH_TIMEOUT.as_secs()));
            }
            thread::sleep(Duration::from_millis(500));
        }
    }

    fn watch(&self, plan: &Plan) {
        loop {
            thread::sleep(Duration::from_secs(1));
            let Ok(mut g) = self.child.lock() else { return };
            let Some(c) = g.as_mut() else { return }; // stopped by kill()
            if let Ok(Some(status)) = c.try_wait() {
                *g = None;
                drop(g);
                let err = format!("llama-server exited mid-game ({})", describe_exit(status));
                let reason = friendly_reason(&tail(&plan.log_path, 200), &err);
                failure_block(&reason, &err, "-", Some(&plan.log_path));
                self.set(SidecarState::Failed(reason));
                return;
            }
        }
    }

    /// Stop the server (idempotent).
    pub fn kill(&self) {
        if let Ok(mut g) = self.child.lock() {
            if let Some(mut c) = g.take() {
                let _ = c.kill();
                let _ = c.wait();
                println!("[nameless-s2] dialogue server stopped");
            }
        }
    }

    pub fn snapshot(&self) -> SidecarState {
        self.state.lock().map(|g| g.clone()).unwrap_or(SidecarState::Failed("status unavailable".into()))
    }
}

fn describe_exit(status: std::process::ExitStatus) -> String {
    match status.code() {
        Some(c) => format!("exit code {c} / 0x{:08X}", c as u32),
        None => format!("{status}"),
    }
}

/// One clearly delimited block in the game log with everything needed to debug a failed start.
fn failure_block(reason: &str, err: &str, cmd: &str, server_log: Option<&Path>) {
    let mut s = String::new();
    s.push_str("\n==================== DIALOGUE SERVER FAILED ====================\n");
    s.push_str(&format!("shown to player : NPC dialogue is in simple mode: {reason}\n"));
    s.push_str(&format!("error           : {err}\n"));
    s.push_str(&format!("command         : {cmd}\n"));
    if let Some(p) = server_log {
        let t = tail(p, 40);
        let t = if t.trim().is_empty() { "(empty - the server printed nothing)".to_string() } else { t };
        s.push_str(&format!("server log      : {}\n---- last 40 lines ----\n{t}\n", p.display()));
    }
    s.push_str("================================================================\n");
    eprintln!("{s}");
}

#[cfg(windows)]
mod win {
    //! Job Object with KILL_ON_JOB_CLOSE: the job handle is deliberately leaked, so Windows closes
    //! it — and kills llama-server — whenever the game process ends, crash or not.
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io_counters: [u64; 6],
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    }

    pub fn kill_with_parent(child: &std::process::Child) {
        // SAFETY: plain Win32 calls with valid pointers; the job handle intentionally outlives us.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return;
            }
            let mut info = ExtendedLimits::default();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &mut info as *mut _ as *mut c_void,
                std::mem::size_of::<ExtendedLimits>() as u32,
            );
            if ok != 0 {
                AssignProcessToJobObject(job, child.as_raw_handle() as Handle);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Status banner
// ------------------------------------------------------------------------------------------------

#[derive(Component)]
struct BannerRoot;

#[derive(Component)]
struct BannerText;

pub struct SidecarUiPlugin;

impl Plugin for SidecarUiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_banner).add_systems(Update, update_banner);
    }
}

fn spawn_banner(mut commands: Commands, sc: Option<Res<S2Sidecar>>) {
    if sc.is_none() {
        return;
    }
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(12.0),
                left: Val::Percent(50.0),
                margin: UiRect::left(Val::Px(-260.0)),
                width: Val::Px(520.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                justify_content: JustifyContent::Center,
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.08, 0.09, 0.07, 0.85)),
            GlobalZIndex(50),
            BannerRoot,
        ))
        .with_children(|p| {
            p.spawn((
                Text::new(""),
                TextFont { font_size: FontSize::Px(13.0), ..default() },
                TextColor(Color::srgb(0.95, 0.90, 0.75)),
                BannerText,
            ));
        });
}

fn banner_text(state: &SidecarState, now: Instant, log_dir: &Path) -> Option<String> {
    match state {
        SidecarState::Starting { since } => Some(format!(
            "Waking the villagers' minds... {}s (first launch can take a minute; simple replies until then)",
            now.duration_since(*since).as_secs()
        )),
        SidecarState::Ready { .. } => Some("The villagers' minds are awake.".into()),
        SidecarState::Failed(reason) => Some(format!(
            "NPC dialogue is in simple mode: {reason}.\nPlease send the logs: Start menu > The Nameless Journey > Open logs folder\n({})",
            log_dir.display()
        )),
    }
}

fn update_banner(
    sc: Option<Res<S2Sidecar>>,
    mut ready_at: Local<Option<Instant>>,
    mut roots: Query<(&mut Node, &mut BackgroundColor), With<BannerRoot>>,
    mut texts: Query<&mut Text, With<BannerText>>,
) {
    let Some(sc) = sc else { return };
    let now = Instant::now();
    let state = sc.snapshot();
    let mut visible = true;
    if let SidecarState::Ready { .. } = state {
        let t = *ready_at.get_or_insert(now);
        visible = now.duration_since(t) < Duration::from_secs(6);
    }
    // A failure stays on screen (in red) for the whole session so testers notice and report it.
    let failed = matches!(state, SidecarState::Failed(_));
    for (mut n, mut bg) in &mut roots {
        n.display = if visible { Display::Flex } else { Display::None };
        bg.0 = if failed { Color::srgba(0.45, 0.08, 0.06, 0.92) } else { Color::srgba(0.08, 0.09, 0.07, 0.85) };
    }
    if let Some(s) = banner_text(&state, now, &sc.log_dir) {
        for mut t in &mut texts {
            if t.0 != s {
                t.0 = s.clone();
            }
        }
    }
}

impl Drop for SidecarGuard {
    fn drop(&mut self) {
        self.0.kill();
    }
}

/// Kills the server when `main` returns (the `Resource` copy may outlive nothing on some exits).
pub struct SidecarGuard(pub S2Sidecar);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn friendly_reasons() {
        assert!(friendly_reason("ggml_vulkan: ErrorOutOfDeviceMemory", "").contains("memory"));
        assert!(friendly_reason("llama_model_load: error loading model: bad magic", "").contains("damaged"));
        assert!(friendly_reason("", "llama-server exited during startup (exit code -1073741515 / 0xC0000135)").contains("Visual C++"));
        assert!(friendly_reason("", "cannot start x: Access is denied").contains("antivirus"));
        assert!(friendly_reason("", "not healthy after 420s").contains("too long"));
        assert!(friendly_reason("weird", "boom").contains("(boom)"));
    }

    #[test]
    fn skips_when_endpoint_given_or_not_openai() {
        let root = std::env::temp_dir();
        let mut cfg = crate::net::EngineConfig { backend: "live".into(), ..Default::default() };
        assert!(S2Sidecar::maybe_start(&root, &mut cfg, &root).is_none());
        let mut cfg = crate::net::EngineConfig {
            backend: "openai".into(),
            s2_endpoint: Some("http://127.0.0.1:9/v1".into()),
            ..Default::default()
        };
        assert!(S2Sidecar::maybe_start(&root, &mut cfg, &root).is_none());
    }

    #[test]
    fn missing_server_reports_failed_without_touching_endpoint() {
        let root = std::env::temp_dir().join("nameless-sidecar-test-empty");
        let _ = std::fs::create_dir_all(&root);
        // SAFETY: test-only env mutation; LLAMA_SERVER is not read by other tests.
        unsafe { std::env::remove_var("LLAMA_SERVER") };
        let mut cfg = crate::net::EngineConfig { backend: "openai".into(), ..Default::default() };
        let sc = S2Sidecar::maybe_start(&root, &mut cfg, &root).expect("status object");
        assert!(matches!(sc.snapshot(), SidecarState::Failed(_)));
        assert!(cfg.s2_endpoint.is_none());
    }

    /// Needs the real llama-server + GGUFs and ~5 GB free VRAM:
    /// `cargo test --release -- --ignored sidecar_starts_real_server`
    #[test]
    #[ignore]
    fn sidecar_starts_real_server() {
        let root = crate::net::resolve_repo_root().expect("repo root");
        let logs = std::env::temp_dir().join("nameless-sidecar-real");
        let mut cfg = crate::net::EngineConfig { backend: "openai".into(), ..Default::default() };
        let sc = S2Sidecar::maybe_start(&root, &mut cfg, &logs).expect("sidecar");
        let guard = SidecarGuard(sc.clone());
        let t0 = Instant::now();
        loop {
            match sc.snapshot() {
                SidecarState::Ready { after_secs } => {
                    println!("ready after {after_secs:.1}s at {:?}", cfg.s2_endpoint);
                    break;
                }
                SidecarState::Failed(e) => panic!("sidecar failed: {e}"),
                SidecarState::Starting { .. } => {}
            }
            assert!(t0.elapsed() < Duration::from_secs(300), "timed out");
            thread::sleep(Duration::from_millis(250));
        }
        let port: u16 = cfg.s2_endpoint.as_deref().unwrap().rsplit(':').next().unwrap().trim_end_matches("/v1").parse().unwrap();
        assert!(health_ok(port));
        let log = std::fs::read_to_string(logs.join("llama_server.log")).unwrap_or_default();
        assert!(log.contains("dflash"), "expected the DFlash draft to be in use");
        drop(guard);
        thread::sleep(Duration::from_millis(500));
        assert!(!health_ok(port), "server should be gone after the guard drops");
    }
}
