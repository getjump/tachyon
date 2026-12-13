use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const LOG_LINES: usize = 4000;
/// The line `tachyon-serve` prints after writing a crash bundle. It is the
/// whole prefix: the line for a failed write ("crash bundle not written")
/// must not match, or the card would show an older `latest.json`.
pub const CRASH_LINE: &str = "tachyon-engine: crash bundle written";
/// The line `tachyon-serve` prints once it reloaded the engine after a crash.
pub const RELOADED_LINE: &str = "tachyon-engine: reloaded after a crash";
const CRASH_FILE: &str = "latest.json";
/// How long a stopping server gets to write its prefix snapshots before
/// SIGKILL.
pub const STOP_GRACE: Duration = Duration::from_secs(15);
#[cfg(unix)]
pub const MODEL_LOCK: &str = "/tmp/tachyon-qwen4.lock";

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Stopped,
    Starting,
    Ready,
    Stopping,
    Failed,
    External,
}

/// An engine crash bundle, read from the folder the server writes.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Crash {
    pub version: String,
    pub backend: String,
    pub model_id: String,
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    pub panic: String,
    /// Unix seconds.
    pub at: u64,
    #[serde(default)]
    pub log: Vec<String>,
    /// The bundle file, filled by the reader (not part of the bundle).
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct View {
    pub phase: Phase,
    pub detail: String,
    pub pid: Option<u32>,
    pub base_url: String,
    pub model_id: String,
    pub uptime_s: Option<u64>,
    pub load_s: Option<f64>,
    pub owned: bool,
    pub metrics: BTreeMap<String, f64>,
    /// Why nice mode backs off right now, while it does.
    pub nice_reasons: String,
    /// The last engine crash, while it is worth showing.
    pub crash: Option<Crash>,
}

/// Exit code of a server in nice mode that gave its memory back under
/// critical memory pressure.
pub const NICE_EXIT: i32 = 75;

struct Inner {
    phase: Phase,
    detail: String,
    child: Option<Child>,
    pid: Option<u32>,
    started: Option<Instant>,
    ready_at: Option<Instant>,
    base_url: String,
    model_id: String,
    lock_held: bool,
    metrics: BTreeMap<String, f64>,
    nice_reasons: String,
    clients: BTreeMap<String, ClientStats>,
    /// Set when the server left in nice mode; taken by the poll loop.
    nice_exit: bool,
    /// Set by a start the user asked for; the poll loop tells the user once
    /// the server is ready.
    announce_ready: bool,
    generation: u64,
    crash: Option<Crash>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LogLine {
    pub n: u64,
    pub text: String,
    pub err: bool,
}

#[derive(Default)]
struct Logs {
    lines: VecDeque<LogLine>,
    next: u64,
}

pub struct Server {
    inner: Mutex<Inner>,
    logs: Mutex<Logs>,
    /// Where `tachyon-serve` writes crash bundles.
    crash_dir: Mutex<Option<PathBuf>>,
    /// What the log and the messages call the process.
    noun: &'static str,
}

/// Sees every line the process prints, stdout and stderr alike.
pub type LineHook = Arc<dyn Fn(&str) + Send + Sync>;

pub struct Spawn {
    pub binary: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub path_env: Option<String>,
    pub base_url: String,
    pub model_id: String,
    pub take_lock: bool,
    /// A line containing this marks the process ready.
    pub ready_line: &'static str,
    pub on_line: Option<LineHook>,
}

pub const SERVE_READY: &str = "tachyon serve: ready on";

impl Server {
    pub fn new() -> Arc<Self> {
        Self::named("server")
    }

    /// A supervisor whose log lines and messages call the process `noun`.
    pub fn named(noun: &'static str) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                phase: Phase::Stopped,
                detail: String::new(),
                child: None,
                pid: None,
                started: None,
                ready_at: None,
                base_url: String::new(),
                model_id: String::new(),
                lock_held: false,
                metrics: BTreeMap::new(),
                nice_reasons: String::new(),
                clients: BTreeMap::new(),
                nice_exit: false,
                announce_ready: false,
                generation: 0,
                crash: None,
            }),
            logs: Mutex::new(Logs::default()),
            crash_dir: Mutex::new(None),
            noun,
        })
    }

    pub fn view(&self) -> View {
        let i = self.inner.lock().unwrap();
        View {
            phase: i.phase,
            detail: i.detail.clone(),
            pid: i.pid,
            base_url: i.base_url.clone(),
            model_id: i.model_id.clone(),
            uptime_s: i.ready_at.map(|t| t.elapsed().as_secs()),
            load_s: match (i.started, i.ready_at) {
                (Some(s), Some(r)) => Some((r - s).as_secs_f64()),
                _ => None,
            },
            owned: i.child.is_some(),
            metrics: i.metrics.clone(),
            nice_reasons: i.nice_reasons.clone(),
            crash: i.crash.clone(),
        }
    }

    /// Where this server writes crash bundles; the desktop passes the folder
    /// in `TACHYON_CRASH_DIR` and reads it back on the bundle's log line.
    pub fn set_crash_dir(&self, dir: PathBuf) {
        *self.crash_dir.lock().unwrap() = Some(dir);
    }

    pub fn phase(&self) -> Phase {
        self.inner.lock().unwrap().phase
    }

    pub fn owns_process(&self) -> bool {
        self.inner.lock().unwrap().child.is_some()
    }

    pub fn pid(&self) -> Option<u32> {
        self.inner.lock().unwrap().pid
    }

    pub fn log(&self, text: impl Into<String>, err: bool) {
        let text = text.into();
        let crashed = text.contains(CRASH_LINE);
        let reloaded = text.contains(RELOADED_LINE);
        {
            let mut l = self.logs.lock().unwrap();
            let n = l.next;
            l.next += 1;
            l.lines.push_back(LogLine { n, text, err });
            while l.lines.len() > LOG_LINES {
                l.lines.pop_front();
            }
        }
        if crashed {
            self.load_crash();
        } else if reloaded {
            // The engine serves again: the card is history, the bundle stays
            // on disk.
            self.inner.lock().unwrap().crash = None;
        }
    }

    /// Reads the newest bundle after the server says it wrote one.
    fn load_crash(&self) {
        let Some(dir) = self.crash_dir.lock().unwrap().clone() else {
            return;
        };
        if let Some(crash) = read_crash(&dir) {
            self.inner.lock().unwrap().crash = Some(crash);
        }
    }

    /// The last `n` lines.
    pub fn tail(&self, n: usize) -> Vec<LogLine> {
        let l = self.logs.lock().unwrap();
        l.lines
            .iter()
            .skip(l.lines.len().saturating_sub(n))
            .cloned()
            .collect()
    }

    pub fn logs_since(&self, since: u64) -> (Vec<LogLine>, u64) {
        let l = self.logs.lock().unwrap();
        (
            l.lines.iter().filter(|x| x.n >= since).cloned().collect(),
            l.next,
        )
    }

    pub fn start(self: &Arc<Self>, spec: Spawn) -> Result<(), String> {
        let mut i = self.inner.lock().unwrap();
        if i.child.is_some() || matches!(i.phase, Phase::Starting | Phase::Ready | Phase::Stopping)
        {
            return Err(format!("the {} is already running", self.noun));
        }
        if i.phase == Phase::External {
            return Err(format!(
                "a server not started by this app is answering at {}",
                i.base_url
            ));
        }
        let mut lock_held = false;
        if spec.take_lock {
            take_lock()?;
            lock_held = true;
        }
        let mut cmd = Command::new(&spec.binary);
        cmd.args(&spec.args)
            .envs(spec.env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(p) = &spec.path_env {
            cmd.env("PATH", p);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if lock_held {
                    release_lock();
                }
                return Err(format!("cannot start {}: {e}", spec.binary.display()));
            }
        };
        let pid = child.id();
        if lock_held {
            // The server, not this app, holds the model: if the app dies, the
            // lock stays valid for as long as the server runs.
            write_lock_owner(pid);
        }
        i.generation += 1;
        let generation = i.generation;
        for (stream, err) in [
            (
                child
                    .stdout
                    .take()
                    .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
                false,
            ),
            (
                child
                    .stderr
                    .take()
                    .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
                true,
            ),
        ] {
            if let Some(s) = stream {
                let me = self.clone();
                let ready_line = spec.ready_line;
                let hook = spec.on_line.clone();
                std::thread::spawn(move || {
                    for line in BufReader::new(s).lines().map_while(Result::ok) {
                        if line.contains(ready_line) {
                            me.mark_ready(generation);
                        }
                        if let Some(h) = &hook {
                            h(&line);
                        }
                        me.log(line, err);
                    }
                });
            }
        }
        i.child = Some(child);
        i.pid = Some(pid);
        i.phase = Phase::Starting;
        i.detail = "loading the model".into();
        i.started = Some(Instant::now());
        i.ready_at = None;
        i.base_url = spec.base_url;
        i.model_id = spec.model_id;
        i.lock_held = lock_held;
        i.metrics.clear();
        i.crash = None;
        drop(i);
        self.log(
            format!("$ {} {}", spec.binary.display(), spec.args.join(" ")),
            false,
        );
        let me = self.clone();
        std::thread::spawn(move || me.wait_exit(generation));
        Ok(())
    }

    pub fn mark_ready(&self, generation: u64) {
        let mut i = self.inner.lock().unwrap();
        if i.generation == generation && i.phase == Phase::Starting {
            i.phase = Phase::Ready;
            i.detail.clear();
            i.ready_at = Some(Instant::now());
        }
    }

    pub fn generation(&self) -> u64 {
        self.inner.lock().unwrap().generation
    }

    fn wait_exit(&self, generation: u64) {
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let mut i = self.inner.lock().unwrap();
            if i.generation != generation {
                return;
            }
            let Some(child) = i.child.as_mut() else {
                return;
            };
            let status = match child.try_wait() {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    i.detail = format!("lost track of the {}: {e}", self.noun);
                    return;
                }
            };
            let stopping = i.phase == Phase::Stopping;
            i.child = None;
            i.pid = None;
            i.ready_at = None;
            i.metrics.clear();
            if i.lock_held {
                release_lock();
                i.lock_held = false;
            }
            let nice = !stopping && status.code() == Some(NICE_EXIT);
            if stopping || status.success() {
                i.phase = Phase::Stopped;
                i.detail.clear();
            } else if nice {
                i.phase = Phase::Stopped;
                i.nice_exit = true;
                i.detail = "gave its memory back under critical memory pressure (nice mode)".into();
            } else {
                i.phase = Phase::Failed;
                i.detail = format!("{} exited ({status}); see the log", self.noun);
            }
            drop(i);
            self.log(
                format!("{} exited: {status}", self.noun),
                !stopping && !status.success() && !nice,
            );
            return;
        }
    }

    /// SIGTERM first, so the server can write its prefix snapshots; SIGKILL
    /// after the grace period.
    pub fn stop(self: &Arc<Self>) {
        let mut i = self.inner.lock().unwrap();
        // Windows stops the child through its handle, not by pid.
        #[cfg_attr(not(unix), allow(unused_variables))]
        let Some(pid) = i.pid else {
            if matches!(i.phase, Phase::Failed) {
                i.phase = Phase::Stopped;
                i.detail.clear();
            }
            return;
        };
        if i.phase == Phase::Stopping {
            return;
        }
        i.phase = Phase::Stopping;
        i.detail = "stopping".into();
        let generation = i.generation;
        #[cfg(unix)]
        unsafe {
            libc::kill(pid as i32, libc::SIGTERM);
        }
        #[cfg(not(unix))]
        if let Some(c) = i.child.as_mut() {
            let _ = c.kill();
        }
        drop(i);
        let me = self.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + STOP_GRACE;
            while Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(200));
                let i = me.inner.lock().unwrap();
                if i.generation != generation || i.child.is_none() {
                    return;
                }
            }
            let mut i = me.inner.lock().unwrap();
            if i.generation == generation
                && let Some(c) = i.child.as_mut()
            {
                let _ = c.kill();
            }
            drop(i);
            me.log(format!("{} did not stop in time; killed", me.noun), true);
        });
    }

    /// Stops the server and waits for the process to exit; one still
    /// running at `timeout` is killed before this returns, so a caller that
    /// exits next leaves no server behind.
    pub fn stop_and_wait(self: &Arc<Self>, timeout: Duration) {
        self.stop();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline && self.owns_process() {
            std::thread::sleep(Duration::from_millis(100));
        }
        let mut i = self.inner.lock().unwrap();
        if let Some(c) = i.child.as_mut()
            && matches!(c.try_wait(), Ok(None))
        {
            let _ = c.kill();
            let _ = c.wait();
            if i.lock_held {
                release_lock();
                i.lock_held = false;
            }
            drop(i);
            self.log("server did not stop in time; killed", true);
        }
    }

    pub fn set_external(&self, base_url: Option<String>) {
        let mut i = self.inner.lock().unwrap();
        if i.child.is_some() {
            return;
        }
        match base_url {
            Some(url) => {
                if i.phase != Phase::External {
                    i.metrics.clear();
                }
                i.phase = Phase::External;
                i.base_url = url;
                i.detail = "running, not started by this app".into();
            }
            None if i.phase == Phase::External => {
                i.phase = Phase::Stopped;
                i.detail.clear();
                i.metrics.clear();
            }
            None => {}
        }
    }

    pub fn set_clients(&self, c: BTreeMap<String, ClientStats>) {
        self.inner.lock().unwrap().clients = c;
    }

    pub fn clients(&self) -> BTreeMap<String, ClientStats> {
        self.inner.lock().unwrap().clients.clone()
    }

    /// A line of this app's own in the server log.
    pub fn log_line(&self, text: String) {
        self.log(format!("[app] {text}"), false);
    }

    pub fn set_nice_reasons(&self, reasons: String) {
        self.inner.lock().unwrap().nice_reasons = reasons;
    }

    /// Whether the server exited in nice mode since the last call.
    pub fn take_nice_exit(&self) -> bool {
        std::mem::take(&mut self.inner.lock().unwrap().nice_exit)
    }

    /// Whether the next Ready is announced: true for a start the user asked
    /// for, false for one the app or a client's request made. Returns the
    /// previous value so a start that fails to spawn can put it back.
    pub fn set_ready_alert(&self, on: bool) -> bool {
        std::mem::replace(&mut self.inner.lock().unwrap().announce_ready, on)
    }

    /// Takes the ready alert; one request is announced once.
    pub fn take_ready_alert(&self) -> bool {
        std::mem::take(&mut self.inner.lock().unwrap().announce_ready)
    }

    pub fn set_metrics(&self, m: BTreeMap<String, f64>) {
        self.inner.lock().unwrap().metrics = m;
    }
}

/// The `owner` file in the lock folder: `<pid> <tag>`, the format
/// `tools/bench-guard.sh` writes and reaps by.
#[cfg(unix)]
fn lock_owner_path(lock: &Path) -> PathBuf {
    lock.join("owner")
}

#[cfg(unix)]
fn process_alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    let r = unsafe { libc::kill(pid, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// The pid recorded in a lock, if it names one.
#[cfg(unix)]
fn lock_owner(lock: &Path) -> Option<i32> {
    std::fs::read_to_string(lock_owner_path(lock))
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
        .filter(|pid| *pid > 0)
}

/// Remove a lock whose recorded owner has exited. A lock without an owner
/// file (the on-demand launcher's) is never touched.
#[cfg(unix)]
fn reap_stale_lock(lock: &Path) -> Option<i32> {
    let pid = lock_owner(lock)?;
    if process_alive(pid) {
        return None;
    }
    let _ = std::fs::remove_file(lock_owner_path(lock));
    let _ = std::fs::remove_dir(lock);
    Some(pid)
}

#[cfg(unix)]
fn take_lock_at(lock: &Path) -> Result<Option<i32>, String> {
    let reaped = reap_stale_lock(lock);
    match std::fs::create_dir(lock) {
        Ok(()) => {
            let _ = std::fs::write(
                lock_owner_path(lock),
                format!("{} desktop\n", std::process::id()),
            );
            Ok(reaped)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(match lock_owner(lock) {
            Some(pid) => format!(
                "the model lock {} is held by process {pid}, which is still running (another \
                 tachyon server or a benchmark has the model loaded)",
                lock.display()
            ),
            None => format!(
                "the model lock {} is held: another tachyon server, the on-demand launcher or a \
                 benchmark has the model loaded. If none is running, remove that folder.",
                lock.display()
            ),
        }),
        Err(e) => Err(format!(
            "cannot create the model lock {}: {e}",
            lock.display()
        )),
    }
}

fn take_lock() -> Result<(), String> {
    #[cfg(unix)]
    if let Some(pid) = take_lock_at(Path::new(MODEL_LOCK))? {
        eprintln!("tachyon-desktop: removed the model lock of exited process {pid}");
    }
    Ok(())
}

fn write_lock_owner(pid: u32) {
    #[cfg(unix)]
    let _ = std::fs::write(
        lock_owner_path(Path::new(MODEL_LOCK)),
        format!("{pid} tachyon-serve\n"),
    );
    #[cfg(not(unix))]
    let _ = pid;
}

fn release_lock() {
    #[cfg(unix)]
    {
        let _ = std::fs::remove_file(lock_owner_path(Path::new(MODEL_LOCK)));
        let _ = std::fs::remove_dir(MODEL_LOCK);
    }
}

pub fn lock_present() -> bool {
    #[cfg(unix)]
    return Path::new(MODEL_LOCK).is_dir();
    #[cfg(not(unix))]
    false
}

/// The server's counters for one client since it started
/// (`tachyon_client_*` series).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ClientStats {
    pub requests: f64,
    pub failed: f64,
    pub prompt_tokens: f64,
    pub cached_tokens: f64,
    pub output_tokens: f64,
    pub ttft_ms: f64,
}

/// The newest crash bundle in `dir`, with the file it came from.
pub fn read_crash(dir: &Path) -> Option<Crash> {
    let path = dir.join(CRASH_FILE);
    let mut crash: Crash = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
    crash.path = Some(path.display().to_string());
    Some(crash)
}

/// The per-client series of a Prometheus text page, by client name.
pub fn parse_clients(text: &str) -> BTreeMap<String, ClientStats> {
    let mut out: BTreeMap<String, ClientStats> = BTreeMap::new();
    for l in text.lines().filter(|l| l.starts_with("tachyon_client_")) {
        let Some((series, value)) = l.rsplit_once(' ') else {
            continue;
        };
        let Ok(v) = value.trim().parse::<f64>() else {
            continue;
        };
        let Some((name, labels)) = series.split_once('{') else {
            continue;
        };
        let Some(client) = labels
            .strip_prefix("client=\"")
            .and_then(|r| r.strip_suffix("\"}"))
        else {
            continue;
        };
        let client = client
            .replace("\\\"", "\"")
            .replace("\\n", "\n")
            .replace("\\\\", "\\");
        let s = out.entry(client).or_default();
        match name {
            "tachyon_client_requests_total" => s.requests = v,
            "tachyon_client_failed_total" => s.failed = v,
            "tachyon_client_prompt_tokens_total" => s.prompt_tokens = v,
            "tachyon_client_cached_tokens_total" => s.cached_tokens = v,
            "tachyon_client_output_tokens_total" => s.output_tokens = v,
            "tachyon_client_ttft_ms" => s.ttft_ms = v,
            _ => {}
        }
    }
    out
}

/// Parses the gauges of a Prometheus text page; per-client series are left
/// to [`parse_clients`].
pub fn parse_metrics(text: &str) -> BTreeMap<String, f64> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("tachyon_client_"))
        .filter_map(|l| {
            let (name, value) = l.rsplit_once(' ')?;
            let name = name.split('{').next()?.trim();
            Some((name.to_string(), value.trim().parse::<f64>().ok()?))
        })
        .filter(|(_, v)| v.is_finite())
        .collect()
}

/// `0.0.0.0:9000` is where the server listens; clients on this machine
/// reach it at `127.0.0.1:9000`.
pub fn connect_addr(addr: &str) -> String {
    if let Some(port) = addr.strip_prefix("0.0.0.0:") {
        return format!("127.0.0.1:{port}");
    }
    if let Some(port) = addr.strip_prefix("[::]:") {
        return format!("[::1]:{port}");
    }
    addr.to_string()
}

pub fn port_free(addr: &str) -> bool {
    std::net::TcpListener::bind(addr).is_ok()
}

pub fn executable(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        p.is_file() && std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        p.is_file()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn scratch_lock(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tachyon-lock-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(dir.join("owner"));
        let _ = std::fs::remove_dir(&dir);
        dir
    }

    #[cfg(unix)]
    fn exited_pid() -> i32 {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i32;
        child.wait().unwrap();
        pid
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_left_by_an_exited_process_is_reaped() {
        let lock = scratch_lock("stale");
        std::fs::create_dir(&lock).unwrap();
        let dead = exited_pid();
        std::fs::write(lock.join("owner"), format!("{dead} bench\n")).unwrap();
        assert_eq!(take_lock_at(&lock), Ok(Some(dead)));
        assert_eq!(lock_owner(&lock), Some(std::process::id() as i32));
        let _ = std::fs::remove_file(lock.join("owner"));
        let _ = std::fs::remove_dir(&lock);
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_held_by_a_live_process_names_it() {
        let lock = scratch_lock("live");
        std::fs::create_dir(&lock).unwrap();
        let me = std::process::id();
        std::fs::write(lock.join("owner"), format!("{me} bench\n")).unwrap();
        let err = take_lock_at(&lock).unwrap_err();
        assert!(err.contains(&format!("process {me}")), "{err}");
        assert!(lock.is_dir());
        let _ = std::fs::remove_file(lock.join("owner"));
        let _ = std::fs::remove_dir(&lock);
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_without_an_owner_is_left_alone() {
        let lock = scratch_lock("bare");
        std::fs::create_dir(&lock).unwrap();
        let err = take_lock_at(&lock).unwrap_err();
        assert!(err.contains("remove that folder"), "{err}");
        assert!(lock.is_dir());
        let _ = std::fs::remove_dir(&lock);
    }

    #[cfg(unix)]
    #[test]
    fn a_free_lock_is_taken_with_this_pid() {
        let lock = scratch_lock("free");
        assert_eq!(take_lock_at(&lock), Ok(None));
        assert_eq!(lock_owner(&lock), Some(std::process::id() as i32));
        let _ = std::fs::remove_file(lock.join("owner"));
        let _ = std::fs::remove_dir(&lock);
    }

    #[test]
    fn metrics_parse_skips_comments_and_labels() {
        let m = parse_metrics(
            "# HELP tachyon_ttft_ms x\n# TYPE tachyon_ttft_ms gauge\ntachyon_ttft_ms 41.5\n\
             tachyon_queue_depth{a=\"b\"} 2\nbroken\ntachyon_nan NaN\n",
        );
        assert_eq!(m.get("tachyon_ttft_ms"), Some(&41.5));
        assert_eq!(m.get("tachyon_queue_depth"), Some(&2.0));
        assert!(!m.contains_key("tachyon_nan"));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn client_series_parse_by_name() {
        let text = "# TYPE tachyon_client_requests_total counter\n\
            tachyon_client_requests_total{client=\"omp\"} 3\n\
            tachyon_client_cached_tokens_total{client=\"omp\"} 900\n\
            tachyon_client_requests_total{client=\"say \\\"hi\\\"\"} 1\n\
            tachyon_ttft_ms 5\n";
        let c = parse_clients(text);
        assert_eq!(c["omp"].requests, 3.0);
        assert_eq!(c["omp"].cached_tokens, 900.0);
        assert_eq!(c["say \"hi\""].requests, 1.0);
        assert_eq!(parse_metrics(text).len(), 1);
    }

    #[test]
    fn wildcard_listen_addresses_map_to_loopback() {
        assert_eq!(connect_addr("0.0.0.0:9000"), "127.0.0.1:9000");
        assert_eq!(connect_addr("[::]:9000"), "[::1]:9000");
        assert_eq!(connect_addr("127.0.0.1:9000"), "127.0.0.1:9000");
    }

    #[cfg(unix)]
    #[test]
    fn a_crash_bundle_is_shown_after_the_server_fails() {
        let dir =
            std::env::temp_dir().join(format!("tachyon-desktop-crash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("latest.json"),
            r#"{"version":"0.0.1","backend":"mlx","model_id":"qwen4-35b",
                "settings":{"TACHYON_BATCH":"8"},"panic":"kernel exploded",
                "at":1700000000,"log":["tachyon-engine: generation panicked: kernel exploded"]}"#,
        )
        .unwrap();
        let server = Server::new();
        server.set_crash_dir(dir.clone());
        server
            .start(Spawn {
                binary: PathBuf::from("/bin/sh"),
                args: vec![
                    "-c".into(),
                    "echo 'tachyon-engine: crash bundle written' >&2; exit 1".into(),
                ],
                env: vec![],
                path_env: None,
                base_url: "http://127.0.0.1:1".into(),
                model_id: "qwen4-35b".into(),
                take_lock: false,
                ready_line: SERVE_READY,
                on_line: None,
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.phase() != Phase::Failed && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(server.phase(), Phase::Failed);
        let crash = server.view().crash.expect("the crash is shown");
        assert_eq!(crash.panic, "kernel exploded");
        assert_eq!(
            (crash.backend.as_str(), crash.model_id.as_str()),
            ("mlx", "qwen4-35b")
        );
        assert_eq!(crash.log.len(), 1);
        assert_eq!(
            crash.path.as_deref(),
            Some(dir.join("latest.json").to_str().unwrap())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_bundle_write_or_a_reload_does_not_show_an_old_crash() {
        let dir =
            std::env::temp_dir().join(format!("tachyon-desktop-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("latest.json"),
            r#"{"version":"0.0.1","backend":"mlx","model_id":"m","panic":"old","at":1,"log":[]}"#,
        )
        .unwrap();
        let server = Server::new();
        server.set_crash_dir(dir.clone());
        server.log("tachyon-engine: crash bundle not written: disk full", true);
        assert!(server.view().crash.is_none(), "an old bundle was shown");
        server.log(
            "tachyon-engine: crash bundle written: /x/crash-1.json",
            true,
        );
        assert!(server.view().crash.is_some());
        server.log("tachyon-engine: reloaded after a crash", true);
        assert!(
            server.view().crash.is_none(),
            "the card outlived the reload"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn supervisor_runs_and_stops_a_process() {
        let server = Server::new();
        let script =
            std::env::temp_dir().join(format!("tachyon-desktop-fake-{}.sh", std::process::id()));
        std::fs::write(
            &script,
            "#!/bin/sh\necho 'tachyon serve: ready on http://127.0.0.1:1/v1 (model m)'\n\
             trap 'echo bye; exit 0' TERM\nwhile true; do sleep 0.1; done\n",
        )
        .unwrap();
        server
            .start(Spawn {
                binary: PathBuf::from("/bin/sh"),
                args: vec![script.display().to_string()],
                env: vec![],
                path_env: None,
                base_url: "http://127.0.0.1:1".into(),
                model_id: "m".into(),
                take_lock: false,
                ready_line: SERVE_READY,
                on_line: None,
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.phase() != Phase::Ready && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(server.phase(), Phase::Ready);
        assert!(
            server
                .start(Spawn {
                    binary: PathBuf::from("/bin/true"),
                    args: vec![],
                    env: vec![],
                    path_env: None,
                    base_url: String::new(),
                    model_id: String::new(),
                    take_lock: false,
                    ready_line: SERVE_READY,
                    on_line: None,
                })
                .is_err()
        );
        server.stop_and_wait(Duration::from_secs(5));
        assert_eq!(server.phase(), Phase::Stopped);
        let (lines, _) = server.logs_since(0);
        assert!(lines.iter().any(|l| l.text == "bye"));
        let _ = std::fs::remove_file(script);
    }

    #[cfg(unix)]
    #[test]
    fn a_worker_is_ready_on_its_own_line_and_its_output_reaches_the_hook() {
        let worker = Server::named("worker");
        let status = Arc::new(Mutex::new(crate::mesh::WorkerStatus::default()));
        let seen = status.clone();
        worker
            .start(Spawn {
                binary: PathBuf::from("/bin/sh"),
                args: vec![
                    "-c".into(),
                    "echo 'mesh worker: listening on 0.0.0.0:9101' >&2; \
                     echo 'mesh worker: serving layers 20..40 to 10.0.0.2:5000' >&2; \
                     trap 'exit 0' TERM; while true; do sleep 0.1; done"
                        .into(),
                ],
                env: vec![],
                path_env: None,
                base_url: String::new(),
                model_id: String::new(),
                take_lock: false,
                ready_line: crate::mesh::READY_LINE,
                on_line: Some(Arc::new(move |l: &str| seen.lock().unwrap().observe(l))),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while status.lock().unwrap().head.is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(worker.phase(), Phase::Ready);
        let s = status.lock().unwrap().clone();
        assert_eq!(
            (s.layers, s.head.as_deref()),
            (Some((20, 40)), Some("10.0.0.2:5000"))
        );
        assert!(
            worker
                .start(Spawn {
                    binary: PathBuf::from("/bin/true"),
                    args: vec![],
                    env: vec![],
                    path_env: None,
                    base_url: String::new(),
                    model_id: String::new(),
                    take_lock: false,
                    ready_line: SERVE_READY,
                    on_line: None,
                })
                .is_err_and(|e| e.contains("worker is already running"))
        );
        worker.stop_and_wait(Duration::from_secs(5));
        assert_eq!(worker.phase(), Phase::Stopped);
        assert_eq!(worker.tail(1)[0].text, "worker exited: exit status: 0");
    }

    #[test]
    fn tail_keeps_the_last_lines_not_the_first() {
        let server = Server::named("test");
        for i in 0..250 {
            server.log(format!("line {i}"), false);
        }
        let lines = server.tail(200);
        assert_eq!(lines.len(), 200);
        assert_eq!(lines[0].text, "line 50");
        assert_eq!(lines[199].text, "line 249");
    }

    #[test]
    fn a_ready_alert_is_delivered_once() {
        let server = Server::named("test");
        assert!(!server.take_ready_alert());
        assert!(!server.set_ready_alert(true));
        assert!(server.take_ready_alert());
        assert!(!server.take_ready_alert());
        // A later start that is not the user's withdraws an earlier request.
        server.set_ready_alert(true);
        assert!(server.set_ready_alert(false));
        assert!(!server.take_ready_alert());
    }
}
