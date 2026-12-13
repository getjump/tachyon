use serde::Serialize;
use std::path::{Path, PathBuf};
// Only the login-shell lookup, which is Unix-only, waits on it.
#[cfg(unix)]
use std::time::Duration;

/// A GUI app started from the Finder, a desktop file or the Start menu gets
/// a minimal PATH. Ask the login shell for the user's real one, then add
/// the usual per-user install folders.
pub fn user_path() -> String {
    #[cfg(unix)]
    let shell = login_shell_path();
    #[cfg(not(unix))]
    let shell: Option<String> = None;
    compose_path(shell.as_deref())
}

/// The PATH to use until [`user_path`] has asked the login shell, which can
/// take seconds: the process's own, then the folders tools usually install
/// to (Homebrew's among them), so a lookup made in that window finds what a
/// terminal would.
pub fn static_path() -> String {
    static FALLBACK: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    FALLBACK.get_or_init(|| compose_path(None)).clone()
}

fn compose_path(shell_path: Option<&str>) -> String {
    let mut dirs: Vec<String> = Vec::new();
    if let Some(p) = shell_path {
        dirs.extend(p.split(':').map(String::from));
    }
    if let Ok(p) = std::env::var("PATH") {
        dirs.extend(std::env::split_paths(&p).map(|d| d.display().to_string()));
    }
    let home = crate::config::home();
    for extra in [
        ".local/bin",
        ".cargo/bin",
        ".bun/bin",
        ".npm-global/bin",
        ".opencode/bin",
        ".volta/bin",
    ] {
        dirs.push(home.join(extra).display().to_string());
    }
    #[cfg(target_os = "macos")]
    dirs.extend([
        "/opt/homebrew/bin".to_string(),
        "/usr/local/bin".to_string(),
    ]);
    #[cfg(unix)]
    dirs.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"].map(String::from));
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| !d.is_empty() && seen.insert(d.clone()));
    std::env::join_paths(dirs.iter().map(PathBuf::from))
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(unix)]
fn login_shell_path() -> Option<String> {
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
    let mut child = std::process::Command::new(shell)
        .args(["-l", "-c", "env"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + Duration::from_secs(4);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25))
            }
            _ => {
                let _ = child.kill();
                return None;
            }
        }
    }
    let mut out = String::new();
    use std::io::Read;
    child.stdout.take()?.read_to_string(&mut out).ok()?;
    out.lines()
        .find_map(|l| l.strip_prefix("PATH="))
        .map(str::to_string)
}

pub fn which(name: &str, path: &str) -> Option<PathBuf> {
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT".into())
            .split(';')
            .map(|e| e.to_ascii_lowercase())
            .chain(std::iter::once(String::new()))
            .collect()
    } else {
        vec![String::new()]
    };
    std::env::split_paths(path).find_map(|dir| {
        exts.iter()
            .map(|e| dir.join(format!("{name}{e}")))
            .find(|p| crate::server::executable(p))
    })
}

pub const CLI_NAME: &str = if cfg!(windows) {
    "tachyon-cli.exe"
} else {
    "tachyon-cli"
};

/// Finds `tachyon-cli`: the configured path, `$TACHYON_CLI`, next to this
/// executable, a `target/release` build in a parent folder, the engine the
/// app installed, then PATH.
pub fn find_cli(configured: &str, path: &str) -> Option<PathBuf> {
    let configured = configured.trim();
    if !configured.is_empty() {
        let p = crate::config::expand_home(configured);
        return Some(p);
    }
    if let Some(p) = std::env::var_os("TACHYON_CLI").map(PathBuf::from)
        && crate::server::executable(&p)
    {
        return Some(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sib = dir.join(CLI_NAME);
            if crate::server::executable(&sib) {
                return Some(sib);
            }
        }
        for anc in exe.ancestors().skip(1) {
            let p = anc.join("target/release").join(CLI_NAME);
            if crate::server::executable(&p) {
                return Some(p);
            }
        }
    }
    crate::engine::find().or_else(|| which("tachyon-cli", path))
}

#[derive(Clone, Debug, Serialize)]
pub struct SystemView {
    pub os: &'static str,
    pub arch: &'static str,
    pub mem_total: u64,
    pub mem_available: u64,
    pub swap_total: u64,
    pub swap_used: u64,
    pub engine_supported: bool,
    /// Memory the server holds for itself. On Linux the pages of files it
    /// maps are left out: they are `server_mapped`.
    pub server_rss: Option<u64>,
    /// Pages of mapped files the server has in memory, the cpu backend's
    /// checkpoint: page cache that the system takes back under pressure.
    /// Linux only.
    pub server_mapped: Option<u64>,
}

pub use crate::config::ENGINE_SUPPORTED;

pub struct Probe {
    sys: sysinfo::System,
}

impl Probe {
    pub fn new() -> Self {
        Self {
            sys: sysinfo::System::new(),
        }
    }

    pub fn view(&mut self, server_pid: Option<u32>) -> SystemView {
        self.sys.refresh_memory();
        let split = server_pid.and_then(own_and_mapped);
        let server_rss = split.map(|(own, _)| own).or_else(|| {
            server_pid.and_then(|pid| {
                let pid = sysinfo::Pid::from_u32(pid);
                self.sys
                    .refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
                self.sys.process(pid).map(|p| p.memory())
            })
        });
        SystemView {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            mem_total: self.sys.total_memory(),
            mem_available: self.sys.available_memory(),
            swap_total: self.sys.total_swap(),
            swap_used: self.sys.used_swap(),
            engine_supported: ENGINE_SUPPORTED,
            server_rss,
            server_mapped: split.map(|(_, mapped)| mapped),
        }
    }
}

/// A process's own resident memory and its resident pages of mapped files.
/// The resident set (`VmRSS`) counts both, so a server that maps a 30 GB
/// checkpoint would look like it holds whatever of it is in the page cache.
#[cfg(target_os = "linux")]
fn own_and_mapped(pid: u32) -> Option<(u64, u64)> {
    parse_proc_status(&std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?)
}

#[cfg(not(target_os = "linux"))]
fn own_and_mapped(_pid: u32) -> Option<(u64, u64)> {
    None
}

/// `RssAnon + RssShmem` and `RssFile` of `/proc/<pid>/status`, in bytes.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_proc_status(status: &str) -> Option<(u64, u64)> {
    let kb = |key: &str| {
        status.lines().find_map(|l| {
            let v = l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim();
            v.parse::<u64>().ok().map(|k| k * 1024)
        })
    };
    Some((
        kb("RssAnon:")? + kb("RssShmem:").unwrap_or(0),
        kb("RssFile:").unwrap_or(0),
    ))
}

pub fn reveal(path: &Path) -> Result<(), String> {
    let target = if path.exists() {
        path.to_path_buf()
    } else {
        path.ancestors()
            .find(|p| p.exists())
            .map(Path::to_path_buf)
            .ok_or_else(|| format!("{} does not exist", path.display()))?
    };
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = std::process::Command::new("open");
        if target.is_file() {
            c.arg("-R");
        }
        c
    } else if cfg!(windows) {
        std::process::Command::new("explorer")
    } else {
        std::process::Command::new("xdg-open")
    };
    cmd.arg(&target)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("cannot open {}: {e}", target.display()))
}

pub fn copy_to_clipboard(text: &str) -> Result<(), String> {
    use std::io::Write;
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("pbcopy", &[])]
    } else if cfg!(windows) {
        &[("clip", &[])]
    } else {
        &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    };
    for (bin, args) in candidates {
        let Ok(mut child) = std::process::Command::new(bin)
            .args(*args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        if child.wait().is_ok_and(|s| s.success()) {
            return Ok(());
        }
    }
    Err("no clipboard tool found (wl-copy, xclip or xsel)".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_checkpoint_pages_are_not_the_servers_own() {
        let status = "Name:\ttachyon-cli\nVmRSS:\t 8132412 kB\nRssAnon:\t  301204 kB\n\
                      RssFile:\t 7830180 kB\nRssShmem:\t    1028 kB\nVmSwap:\t       0 kB\n";
        assert_eq!(
            parse_proc_status(status),
            Some((302_232 * 1024, 7_830_180 * 1024))
        );
        assert_eq!(parse_proc_status("Name:\tx\nVmRSS:\t 10 kB\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn own_and_mapped_reads_this_process() {
        let (own, _) = own_and_mapped(std::process::id()).unwrap();
        assert!(own > 0);
    }

    #[cfg(unix)]
    #[test]
    fn which_finds_sh() {
        assert!(which("sh", "/usr/bin:/bin").is_some());
        assert!(which("definitely-not-a-binary-xyz", "/usr/bin:/bin").is_none());
    }

    /// The path used before the login shell answers still reaches the usual
    /// install folders, ahead of nothing the shell would add: a Homebrew-only
    /// engine is found at start.
    #[cfg(unix)]
    #[test]
    fn the_path_before_the_login_shell_has_the_install_folders() {
        let dirs: Vec<PathBuf> = std::env::split_paths(&static_path()).collect();
        for dir in ["/opt/homebrew/bin", "/usr/local/bin"] {
            assert!(
                dirs.contains(&PathBuf::from(dir)),
                "{dir} missing: {dirs:?}"
            );
        }
        assert!(dirs.contains(&crate::config::home().join(".local/bin")));
        // The shell's own folders come first when it did answer.
        let with_shell = compose_path(Some("/nix/bin:/usr/bin"));
        assert!(with_shell.starts_with("/nix/bin:/usr/bin"), "{with_shell}");
        let mut seen = std::collections::HashSet::new();
        assert!(
            std::env::split_paths(&with_shell).all(|d| seen.insert(d)),
            "{with_shell}"
        );
    }
}
