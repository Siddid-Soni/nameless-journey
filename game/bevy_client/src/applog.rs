//! Log files for tester builds.
//!
//! The Windows release exe has no console (`windows_subsystem = "windows"`), so stdout/stderr are
//! redirected to `%LOCALAPPDATA%\NamelessJourney\logs\game-<timestamp>.log` (the newest 10 are
//! kept) and a panic shows a message box pointing at that folder. Elsewhere logs stay on the
//! terminal and the llama-server log goes to `<repo>/logs/`.

use std::path::{Path, PathBuf};

/// Where log files go: `$NAMELESS_LOG_DIR`, else `%LOCALAPPDATA%\NamelessJourney\logs` on Windows,
/// else `<repo_root>/logs`.
pub fn log_dir(repo_root: &Path) -> PathBuf {
    if let Some(d) = std::env::var_os("NAMELESS_LOG_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    #[cfg(windows)]
    if let Some(d) = std::env::var_os("LOCALAPPDATA").filter(|d| !d.is_empty()) {
        return PathBuf::from(d).join("NamelessJourney").join("logs");
    }
    repo_root.join("logs")
}

fn prune(dir: &Path, prefix: &str, keep: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut logs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".log")))
        .collect();
    logs.sort();
    let n = logs.len();
    for p in logs.into_iter().take(n.saturating_sub(keep)) {
        let _ = std::fs::remove_file(p);
    }
}

/// UTC timestamp `YYYYMMDD-HHMMSS` without a date crate.
fn stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Civil-from-days (Howard Hinnant).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}-{:02}{:02}{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// First lines of every log: what build this is and where it runs, so a log alone is enough to debug.
pub fn startup_header(repo_root: &Path, log_dir: &Path) {
    let build = option_env!("NAMELESS_BUILD_ID").unwrap_or("local dev build");
    println!("[nameless] ==== The Nameless Journey {} ({build}) ====", env!("CARGO_PKG_VERSION"));
    println!("[nameless] started  : {} UTC", stamp());
    println!("[nameless] platform : {} {}", std::env::consts::OS, std::env::consts::ARCH);
    println!("[nameless] exe      : {}", std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|e| format!("? ({e})")));
    println!("[nameless] root     : {}", repo_root.display());
    println!("[nameless] logs     : {}", log_dir.display());
    println!("[nameless] args     : {:?}", std::env::args().skip(1).collect::<Vec<_>>());
    let info = repo_root.join("BUILD_INFO.txt");
    if let Ok(t) = std::fs::read_to_string(&info) {
        for l in t.lines().filter(|l| !l.trim().is_empty()) {
            println!("[nameless] build    : {}", l.trim());
        }
    }
}

/// On a console-less Windows exe, send stdout/stderr to a fresh log file and install a panic
/// message box. Returns the log file path when redirected.
pub fn init(dir: &Path) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        win::init(dir)
    }
    #[cfg(not(windows))]
    {
        let _ = (dir, prune as fn(&Path, &str, usize), stamp as fn() -> String);
        None
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::os::windows::io::IntoRawHandle;
    use std::path::{Path, PathBuf};

    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const MB_ICONERROR: u32 = 0x10;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetConsoleWindow() -> *mut c_void;
        fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(hwnd: *mut c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn message_box(caption: &str, text: &str) {
        let (t, c) = (wide(text), wide(caption));
        // SAFETY: valid NUL-terminated UTF-16 buffers.
        unsafe {
            MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_ICONERROR);
        }
    }

    pub fn init(dir: &Path) -> Option<PathBuf> {
        // SAFETY: no arguments; returns null when the process has no console.
        if unsafe { !GetConsoleWindow().is_null() } {
            return None;
        }
        let _ = std::fs::create_dir_all(dir);
        super::prune(dir, "game-", 9);
        let path = dir.join(format!("game-{}.log", super::stamp()));
        let file = std::fs::File::create(&path).ok()?;
        let err = file.try_clone().ok()?;
        // SAFETY: handing owned file handles to the process std handles (never closed again).
        unsafe {
            SetStdHandle(STD_OUTPUT_HANDLE, file.into_raw_handle());
            SetStdHandle(STD_ERROR_HANDLE, err.into_raw_handle());
        }
        let logs = dir.to_path_buf();
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            message_box(
                "The Nameless Journey crashed",
                &format!(
                    "Sorry, the game crashed.\n\n{info}\n\nPlease send the newest file from this folder to the developer:\n{}\n\n(Start menu > The Nameless Journey > Open logs folder)",
                    logs.display()
                ),
            );
        }));
        Some(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_shape() {
        let s = stamp();
        assert_eq!(s.len(), 15);
        assert_eq!(&s[8..9], "-");
        assert!(s[..4].parse::<u32>().unwrap() >= 2024);
    }

    #[test]
    fn prune_keeps_newest() {
        let d = std::env::temp_dir().join(format!("nameless-prune-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for i in 0..5 {
            std::fs::write(d.join(format!("game-2026010{i}-000000.log")), "x").unwrap();
        }
        std::fs::write(d.join("llama_server.log"), "x").unwrap();
        prune(&d, "game-", 2);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, vec!["game-20260103-000000.log", "game-20260104-000000.log", "llama_server.log"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
