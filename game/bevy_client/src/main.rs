//! The Nameless Journey — 100% native Rust Bevy 0.20 client + in-process neural NPC engine.
//!
//! Runs the 30 Hz simulation, System-1 GRU+Bridge, and System-2 directly in-process (zero Python,
//! zero child processes). Every world fact comes from `game/content/` (`--content-dir`); sprites
//! come from the content asset manifest (`assets.json`). Closing the window stops the engine.
//!
//! Usage: `nameless-journey [--backend live|openai|fast-mock] [--content-dir DIR] [--assets-dir DIR]
//!         [--seed N] [--model PATH] [--persona-bank PATH] [--s1-version auto|v2|v3] ...`
//! (env fallbacks: `NAMELESS_BACKEND`, `NAMELESS_CONTENT_DIR`, `NAMELESS_ASSETS_DIR`; dev flags:
//! `NAMELESS_SKIP_TITLE`, `NAMELESS_INSPECTOR`).

// Tester builds: no console window on Windows release; logs go to %LOCALAPPDATA%\NamelessJourney\logs.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::large_enum_variant, clippy::collapsible_if, clippy::needless_range_loop)]

mod applog;
mod interp;
mod net;
mod pixelart;
mod protocol;
mod rpg_ui;
mod sfx;
mod sidecar;
mod state;
mod ui;
mod world_render;
mod zone_art;
mod zone_render;

use bevy::asset::{AssetMetaCheck, UnapprovedPathMode};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
nameless-journey [OPTIONS]

  --backend live|fast-mock   neural engine backend (default: live; env NAMELESS_BACKEND)
  --fast-mock                shorthand for --backend fast-mock
  --live                     shorthand for --backend live
  --content-dir DIR          world content (default: game/content; env NAMELESS_CONTENT_DIR)
  --assets-dir DIR           PNG root override (default: assets.json `root`, game/assets/nameless)
  --seed N                   world seed forwarded to the engine
  --model PATH               System-2 checkpoint override
  --persona-bank PATH        PersonaBank .bin override
  --backend openai           System 2 via an OpenAI-compatible local endpoint (llama-server, vLLM, ...).
                             Without --s2-endpoint the game starts its own llama-server (bundled
                             llama/llama-server + qwen35_4b_rpg_dpo_cal065_q4km.gguf + DFlash draft)
  --local                    shorthand for --backend openai
  --s2-endpoint URL          use an already running endpoint instead (e.g. http://127.0.0.1:8080/v1)
  --s2-model NAME            model name sent to the endpoint (e.g. nemotron-3.5-bolt-e4b)
  --n-ctx N                  System-2 context cap (default 8192; fits a 4B GGUF in 8 GB VRAM)
  --s2-temp T                S2 sampling temperature (default 0.65; 0 = deterministic)
  --s2-top-p P               S2 nucleus top_p (default 0.90)
  --s2-repeat-penalty R      S2 repeat penalty (default 1.12)
  --s2-retries N             max anti-loop/contradiction retries per S2 turn (default 2; 0 disables)
  --s1-version auto|v2|v3    System-1 contract (default auto: v3 when checkpoints/exp_s1_v3/s1_winner_v3.onnx
                             exists, else frozen v2)
  --s1-model PATH            System-1 checkpoint (.onnx or .bin) override";

#[derive(Debug, Default)]
struct Args {
    engine: net::EngineConfig,
    assets_dir: Option<PathBuf>,
}

fn parse_f32(flag: &str, v: &str, lo: f32, hi: f32) -> Result<f32, String> {
    let x: f32 = v.parse().map_err(|_| format!("{flag} expects a number, got {v:?}"))?;
    if !(lo..=hi).contains(&x) {
        return Err(format!("{flag} must be within {lo}..={hi}, got {x}"));
    }
    Ok(x)
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

fn normalize_backend(b: &str) -> Result<String, String> {
    match b {
        "live" => Ok("live".into()),
        "openai" | "endpoint" | "local" => Ok("openai".into()),
        "fast-mock" | "fast_mock" | "mock" => Ok("fast-mock".into()),
        other => Err(format!("unknown backend {other:?} (expected live, openai or fast-mock)")),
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
            "--local" => cfg.backend = "openai".into(),
            "--content-dir" => cfg.content_dir = Some(PathBuf::from(value("--content-dir")?)),
            "--assets-dir" => args.assets_dir = Some(PathBuf::from(value("--assets-dir")?)),
            "--seed" => {
                let v = value("--seed")?;
                cfg.seed = Some(v.parse().map_err(|_| format!("--seed expects an integer, got {v:?}"))?);
            }
            "--model" => cfg.model = Some(value("--model")?),
            "--persona-bank" => cfg.persona_bank = Some(value("--persona-bank")?),
            "--s2-endpoint" => cfg.s2_endpoint = Some(value("--s2-endpoint")?),
            "--s2-model" => cfg.s2_model = Some(value("--s2-model")?),
            "--n-ctx" => {
                let v = value("--n-ctx")?;
                cfg.n_ctx = v.parse().map_err(|_| format!("--n-ctx expects an integer, got {v:?}"))?;
            }
            "--s2-temp" => cfg.s2_temperature = Some(parse_f32("--s2-temp", &value("--s2-temp")?, 0.0, 2.0)?),
            "--s2-top-p" => cfg.s2_top_p = Some(parse_f32("--s2-top-p", &value("--s2-top-p")?, 0.0, 1.0)?),
            "--s2-repeat-penalty" => cfg.s2_repeat_penalty = Some(parse_f32("--s2-repeat-penalty", &value("--s2-repeat-penalty")?, 0.5, 2.0)?),
            "--s2-retries" => {
                let v = value("--s2-retries")?;
                cfg.s2_retries = Some(v.parse().map_err(|_| format!("--s2-retries expects an integer, got {v:?}"))?);
            }
            "--s1-version" => {
                let v = value("--s1-version")?;
                if !matches!(v.as_str(), "auto" | "v2" | "v3" | "2" | "3") {
                    return Err(format!("--s1-version expects auto, v2 or v3, got {v:?}"));
                }
                cfg.s1_version = v;
            }
            "--s1-model" => cfg.s1_model = Some(value("--s1-model")?),
            "-h" | "--help" => return Err(String::new()),
            other => eprintln!("[nameless] ignoring unknown argument: {other}"),
        }
    }
    Ok(args)
}

fn args_from_env() -> Result<Args, String> {
    let mut a = Args::default();
    if let Some(b) = env_nonempty("NAMELESS_BACKEND") {
        a.engine.backend = normalize_backend(&b)?;
    }
    a.engine.content_dir = env_nonempty("NAMELESS_CONTENT_DIR").map(PathBuf::from);
    a.assets_dir = env_nonempty("NAMELESS_ASSETS_DIR").map(PathBuf::from);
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
            eprintln!("[nameless] {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
}

/// `canonicalize` without the Windows `\\?\` verbatim prefix: verbatim paths disable `/`
/// normalisation, so Bevy's `sprites/knight.png`-style joins would fail to load on Windows.
fn plain_canonical(p: &Path) -> PathBuf {
    let c = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    #[cfg(windows)]
    {
        let s = c.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    c
}

fn main() {
    let mut args = parse_args();
    let repo_root = net::resolve_repo_root().unwrap_or_else(|e| {
        eprintln!("[nameless] {e}");
        std::process::exit(2);
    });
    let log_dir = applog::log_dir(&repo_root);
    if let Some(p) = applog::init(&log_dir) {
        println!("[nameless] log file: {}", p.display());
    }
    applog::startup_header(&repo_root, &log_dir);
    let content_dir = match args.engine.content_dir.clone() {
        Some(d) if d.is_absolute() => d,
        Some(d) => std::env::current_dir().map(|c| c.join(&d)).unwrap_or(d),
        None => nameless_engine::content::Content::default_dir(&repo_root),
    };
    args.engine.content_dir = Some(content_dir.clone());
    let art_source = match zone_art::ArtSource::load(&repo_root, &content_dir, args.assets_dir.take()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[nameless] content error: {e}");
            std::process::exit(2);
        }
    };
    let assets_dir = plain_canonical(&art_source.root);
    println!("[nameless] content: {}", content_dir.display());
    println!("[nameless] assets: {} ({} of {} manifest PNGs present)", assets_dir.display(), art_source.present_count(), art_source.total_count());
    println!("[nameless] backend: {}", args.engine.backend);
    let title = art_source.title.clone();

    // `--backend openai` without an endpoint: start the bundled llama-server in the background.
    let sidecar = sidecar::S2Sidecar::maybe_start(&repo_root, &mut args.engine, &log_dir);
    if let Some(sc) = &sidecar {
        if let sidecar::SidecarState::Failed(why) = sc.snapshot() {
            eprintln!("[nameless] dialogue server unavailable ({why}); using the simple brain");
            args.engine.backend = "fast-mock".into();
        }
    }
    let _sidecar_guard = sidecar.clone().map(sidecar::SidecarGuard);

    let net_link = net::spawn_engine(args.engine);
    let engine = net_link.engine.clone();

    let mut app = App::new();
    if let Some(sc) = sidecar {
        app.insert_resource(sc);
    }
    app.add_plugins(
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
                        title,
                        resolution: WindowResolution::new(1280, 800),
                        present_mode: PresentMode::AutoVsync,
                        resizable: true,
                        ..default()
                    }),
                    ..default()
                }),
        )
        .insert_resource(ClearColor(Color::srgb(0.11, 0.14, 0.09)))
        .insert_resource(net_link)
        .insert_resource(art_source)
        .insert_resource(state::UiState {
            // Dev conveniences: skip the title overlay / open the F1 inspector at launch.
            started: env_flag("NAMELESS_SKIP_TITLE"),
            inspector_open: env_flag("NAMELESS_INSPECTOR"),
            ..default()
        })
        .add_plugins((
            state::StatePlugin,
            sfx::SfxPlugin,
            world_render::WorldRenderPlugin,
            zone_render::ZoneRenderPlugin,
            ui::UiPlugin,
            rpg_ui::RpgUiPlugin,
            sidecar::SidecarUiPlugin,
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
        assert!(a.assets_dir.is_none() && a.engine.content_dir.is_none());
    }

    #[test]
    fn parses_engine_flags_both_styles() {
        let a = parse(&[
            "--fast-mock", "--content-dir", "/content", "--assets-dir=/assets",
            "--seed=7", "--model", "ck", "--persona-bank", "pb.bin",
        ])
        .unwrap();
        let c = &a.engine;
        assert_eq!(c.backend, "fast-mock");
        assert_eq!(c.content_dir.as_deref(), Some(Path::new("/content")));
        assert_eq!(a.assets_dir.as_deref(), Some(Path::new("/assets")));
        assert_eq!(c.seed, Some(7));
        assert_eq!(c.model.as_deref(), Some("ck"));
        assert_eq!(c.persona_bank.as_deref(), Some("pb.bin"));

        assert_eq!(parse(&["--fast-mock", "--live"]).unwrap().engine.backend, "live");
        assert_eq!(parse(&["--backend", "fast-mock"]).unwrap().engine.backend, "fast-mock");
    }

    #[test]
    fn rejects_bad_values() {
        assert!(parse(&["--backend", "turbo"]).is_err());
        assert!(parse(&["--seed", "x"]).is_err());
        assert!(parse(&["--content-dir"]).is_err());
        assert_eq!(parse(&["--help"]).unwrap_err(), "");
        assert!(parse(&["--s2-temp", "abc"]).is_err());
        assert!(parse(&["--s2-top-p", "1.5"]).is_err());
    }

    #[test]
    fn parses_s2_sampling_overrides() {
        let o = net::s2_options(&parse(&[]).unwrap().engine);
        assert!((o.sampling.temperature - 0.65).abs() < 1e-6 && (o.sampling.top_p - 0.90).abs() < 1e-6);
        assert!((o.sampling.repeat_penalty - 1.12).abs() < 1e-6 && o.anti_loop_retries == 2);
        let a = parse(&["--s2-temp", "0", "--s2-top-p=0.8", "--s2-repeat-penalty", "1.2", "--s2-retries", "0"]).unwrap();
        let o = net::s2_options(&a.engine);
        assert_eq!(o.sampling.temperature, 0.0);
        assert!((o.sampling.top_p - 0.8).abs() < 1e-6 && (o.sampling.repeat_penalty - 1.2).abs() < 1e-6);
        assert_eq!(o.anti_loop_retries, 0);
    }
}
