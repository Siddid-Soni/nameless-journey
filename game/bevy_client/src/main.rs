//! SALTMERE: CURFEW BELL — 100% native Rust Bevy 0.20 client + in-process neural NPC engine.
//!
//! Runs the 30 Hz simulation, System-1 GRU+Bridge, and System-2 llama.cpp directly in-process
//! (zero Python, zero child processes, zero sockets). Closing the window stops the engine cleanly.
//!
//! Usage: `saltmere-curfew-bell [--backend live|fast-mock] [--fast-mock] [--live] [--python PATH]
//!         [--bridge-script PATH] [--assets-dir DIR] [--seed N] [--model PATH] [--persona-bank PATH]
//!         [--no-compile-decode] [--verbose]`
//! (env fallbacks: `SALTMERE_BACKEND`, `SALTMERE_PYTHON`, `SALTMERE_BRIDGE_SCRIPT`,
//! `SALTMERE_ASSETS_DIR`, `SALTMERE_VERBOSE`; dev flags: `SALTMERE_SKIP_TITLE`, `SALTMERE_INSPECTOR`).

#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::large_enum_variant, clippy::collapsible_if, clippy::needless_range_loop)]

mod interp;
mod net;
mod pixelart;
mod protocol;
mod sfx;
mod state;
mod ui;
mod world_render;

use bevy::asset::{AssetMetaCheck, UnapprovedPathMode};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
saltmere-curfew-bell [OPTIONS]

  --backend live|fast-mock   neural engine backend (default: live; env SALTMERE_BACKEND)
  --fast-mock                shorthand for --backend fast-mock
  --live                     shorthand for --backend live
  --python PATH              Python interpreter (default: .venv-ml for live, .venv for fast-mock, else python3)
  --bridge-script PATH       engine entry point (default: auto-detected game/backend/bridge.py)
  --assets-dir DIR           sprite/audio root (default: auto-detected game/assets/processed)
  --seed N                   world seed forwarded to the engine
  --model PATH               System-2 checkpoint override
  --persona-bank PATH        PersonaBank .pt override
  --compile-decode           enable torch.compile S2 decode (slow cold compile on Turn 1)
  --no-compile-decode        disable compiled S2 decoding (default)
  --verbose                  show engine logs in this terminal (default: target/saltmere_engine.log)";

#[derive(Debug, Default)]
struct Args {
    engine: net::EngineConfig,
    assets_dir: Option<PathBuf>,
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

fn normalize_backend(b: &str) -> Result<String, String> {
    match b {
        "live" => Ok("live".into()),
        "fast-mock" | "fast_mock" | "mock" => Ok("fast-mock".into()),
        other => Err(format!("unknown backend {other:?} (expected live or fast-mock)")),
    }
}

/// Parse CLI arguments (with env fallbacks already applied to `base`).
fn parse_args_from<I: IntoIterator<Item = String>>(argv: I, mut args: Args) -> Result<Args, String> {
    let cfg = &mut args.engine;
    let mut it = argv.into_iter();
    while let Some(raw) = it.next() {
        let (flag, inline) = match raw.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (raw.clone(), None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            inline.clone().or_else(|| it.next()).ok_or_else(|| format!("{name} needs a value"))
        };
        match flag.as_str() {
            "--backend" => cfg.backend = normalize_backend(&value("--backend")?)?,
            "--fast-mock" => cfg.backend = "fast-mock".into(),
            "--live" => cfg.backend = "live".into(),
            "--python" => cfg.python = Some(PathBuf::from(value("--python")?)),
            "--bridge-script" => cfg.bridge_script = Some(PathBuf::from(value("--bridge-script")?)),
            "--assets-dir" => args.assets_dir = Some(PathBuf::from(value("--assets-dir")?)),
            "--seed" => {
                let v = value("--seed")?;
                cfg.seed = Some(v.parse().map_err(|_| format!("--seed expects an integer, got {v:?}"))?);
            }
            "--model" => cfg.model = Some(value("--model")?),
            "--persona-bank" => cfg.persona_bank = Some(value("--persona-bank")?),
            "--no-compile-decode" => cfg.compile_decode = false,
            "--compile-decode" => cfg.compile_decode = true,
            "--verbose" | "-v" => cfg.verbose = true,
            "-h" | "--help" => return Err(String::new()),
            other => eprintln!("[saltmere] ignoring unknown argument: {other}"),
        }
    }
    Ok(args)
}

fn args_from_env() -> Result<Args, String> {
    let mut a = Args::default();
    if let Some(b) = env_nonempty("SALTMERE_BACKEND") {
        a.engine.backend = normalize_backend(&b)?;
    }
    a.engine.python = env_nonempty("SALTMERE_PYTHON").map(PathBuf::from);
    a.engine.bridge_script = env_nonempty("SALTMERE_BRIDGE_SCRIPT").map(PathBuf::from);
    a.engine.verbose = env_flag("SALTMERE_VERBOSE");
    a.assets_dir = env_nonempty("SALTMERE_ASSETS_DIR").map(PathBuf::from);
    Ok(a)
}

fn parse_args() -> Args {
    match args_from_env().and_then(|base| parse_args_from(std::env::args().skip(1), base)) {
        Ok(a) => a,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("[saltmere] {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
}

fn is_asset_root(p: &Path) -> bool {
    p.join("sprites").join("player.png").is_file()
}

/// Resolve `game/assets/processed` robustly: explicit flag/env, then relative to the executable
/// (`game/bevy_client/target/<profile>/`), then the crate's manifest dir, then the CWD.
fn resolve_assets_dir(explicit: Option<PathBuf>) -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        for anc in exe.ancestors().skip(1).take(6) {
            candidates.push(anc.join("assets").join("processed"));
            candidates.push(anc.join("game").join("assets").join("processed"));
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest.join("..").join("assets").join("processed"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("game").join("assets").join("processed"));
        candidates.push(cwd.join("assets").join("processed"));
        candidates.push(cwd.join("..").join("assets").join("processed"));
    }
    for c in &candidates {
        if is_asset_root(c) {
            return c.canonicalize().unwrap_or_else(|_| c.clone());
        }
    }
    eprintln!(
        "[saltmere] WARNING: could not find game/assets/processed (tried {} paths); sprites will be missing",
        candidates.len()
    );
    manifest.join("..").join("assets").join("processed")
}

fn main() {
    let args = parse_args();
    let assets_dir = resolve_assets_dir(args.assets_dir);
    println!("[saltmere] assets: {}", assets_dir.display());
    println!("[saltmere] backend: {}", args.engine.backend);

    let net_link = net::spawn_engine(args.engine);
    let engine = net_link.engine.clone();
    if let Some(pid) = engine.pid() {
        println!("[saltmere] engine pid {pid} ({})", net_link.engine_label);
    }

    App::new()
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: assets_dir.to_string_lossy().into_owned(),
                    meta_check: AssetMetaCheck::Never,
                    unapproved_path_mode: UnapprovedPathMode::Allow,
                    ..default()
                })
                .set(ImagePlugin::default_nearest())
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "SALTMERE: CURFEW BELL".into(),
                        resolution: WindowResolution::new(1280, 800),
                        present_mode: PresentMode::AutoVsync,
                        resizable: true,
                        ..default()
                    }),
                    ..default()
                }),
        )
        .insert_resource(ClearColor(Color::srgb(0.055, 0.07, 0.11)))
        .insert_resource(net_link)
        .insert_resource(state::UiState {
            // Dev conveniences: skip the title overlay / open the F1 inspector at launch.
            started: env_flag("SALTMERE_SKIP_TITLE"),
            inspector_open: env_flag("SALTMERE_INSPECTOR"),
            ..default()
        })
        .add_plugins((
            state::StatePlugin,
            sfx::SfxPlugin,
            world_render::WorldRenderPlugin,
            ui::UiPlugin,
        ))
        .add_systems(Last, net::shutdown_engine_on_exit)
        .run();
    // Belt and braces: the NetLink resource's Drop already did this when the World was dropped.
    engine.shutdown();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(v: &[&str]) -> Result<Args, String> {
        parse_args_from(v.iter().map(|s| s.to_string()), Args::default())
    }

    #[test]
    fn defaults_to_live_backend() {
        let a = parse(&[]).unwrap();
        assert_eq!(a.engine.backend, "live");
        assert!(!a.engine.compile_decode && !a.engine.verbose);
        assert!(a.assets_dir.is_none());
    }

    #[test]
    fn parses_engine_flags_both_styles() {
        let a = parse(&[
            "--fast-mock", "--python", "/py", "--bridge-script=/b.py", "--assets-dir", "/assets",
            "--seed=7", "--model", "ck", "--persona-bank", "pb.pt", "--no-compile-decode", "--verbose",
        ])
        .unwrap();
        let c = &a.engine;
        assert_eq!(c.backend, "fast-mock");
        assert_eq!(c.python.as_deref(), Some(Path::new("/py")));
        assert_eq!(c.bridge_script.as_deref(), Some(Path::new("/b.py")));
        assert_eq!(a.assets_dir.as_deref(), Some(Path::new("/assets")));
        assert_eq!(c.seed, Some(7));
        assert_eq!(c.model.as_deref(), Some("ck"));
        assert_eq!(c.persona_bank.as_deref(), Some("pb.pt"));
        assert!(!c.compile_decode && c.verbose);

        assert_eq!(parse(&["--fast-mock", "--live"]).unwrap().engine.backend, "live");
        assert_eq!(parse(&["--backend", "fast-mock"]).unwrap().engine.backend, "fast-mock");
    }

    #[test]
    fn rejects_bad_values() {
        assert!(parse(&["--backend", "turbo"]).is_err());
        assert!(parse(&["--seed", "x"]).is_err());
        assert!(parse(&["--python"]).is_err());
        assert_eq!(parse(&["--help"]).unwrap_err(), "");
    }
}
