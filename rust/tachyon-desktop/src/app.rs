use crate::catalog::{self, Kind, Status};
use crate::config::{self, Config, Profile, Store};
use crate::server::{self, Phase, Server, Spawn};
use crate::{
    acp, agents, connect, front, hf, mesh, settings, share, storage, sys, terminal, tern, update,
    watch,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager, State};

pub struct App {
    pub store: Store,
    pub server: Arc<Server>,
    pub downloads: hf::Downloads,
    pub probe: Mutex<sys::Probe>,
    pub data_dir: PathBuf,
    pub quitting: AtomicBool,
    path_env: OnceLock<String>,
    notices: Mutex<Vec<Notice>>,
    notice_seq: AtomicU64,
    pub chats: Mutex<std::collections::HashMap<u64, Arc<AtomicBool>>>,
    last_activity: Mutex<Instant>,
    pub guard: Mutex<watch::Guard>,
    pub history: Mutex<watch::History>,
    pub share: Mutex<Option<share::Running>>,
    pub share_error: Mutex<Option<String>>,
    /// This computer shared as a mesh worker: a process of its own, apart
    /// from the server, since it answers no HTTP.
    pub worker: Arc<Server>,
    pub worker_status: Arc<Mutex<mesh::WorkerStatus>>,
    /// The announcement of the listening worker, keyed by what it says.
    pub worker_advert: Mutex<Option<(String, Option<mesh::Advert>)>>,
    pub front: front::Front,
    pub update: Mutex<Option<update::Update>>,
    /// The last `tachyon-cli probe` answer.
    backends: Arc<Mutex<Option<ProbedBackends>>>,
    /// A background probe for the snapshot is running.
    probing: Arc<AtomicBool>,
}

/// A `tachyon-cli` binary, its mtime and what its `probe` said.
type ProbedBackends = (PathBuf, std::time::SystemTime, Option<CliProbe>);

/// The first `tachyon-cli probe` API level this app works with. A CLI is
/// raised past it (and the constant with it) when the app starts to need a
/// command or an output field that older builds lack.
pub const MIN_CLI_API: u32 = 1;

/// What `tachyon-cli probe` printed that the app reads.
#[derive(Clone, Debug, PartialEq)]
pub struct CliProbe {
    /// Absent from a build that predates the field.
    pub backends: Option<Vec<String>>,
    /// The commit the binary was built from, `unknown` outside a checkout.
    pub build: Option<String>,
    /// Absent from a build older than `MIN_CLI_API`'s introduction.
    pub api: Option<u32>,
}

impl CliProbe {
    pub fn parse(line: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        v.is_object().then(|| Self {
            backends: v["backends"].as_array().map(|list| {
                list.iter()
                    .filter_map(|b| b.as_str().map(String::from))
                    .collect()
            }),
            build: v["build"].as_str().map(String::from),
            api: v["api"].as_u64().and_then(|n| u32::try_from(n).ok()),
        })
    }

    /// Why the app cannot work with this binary, with the way out; `None`
    /// when it is new enough.
    pub fn skew(&self, cli: &Path) -> Option<String> {
        let have = match self.api {
            Some(n) if n >= MIN_CLI_API => return None,
            Some(n) => format!("API {n}"),
            None => "no API level".to_string(),
        };
        let build = self
            .build
            .as_deref()
            .map(|b| format!(" (build {b})"))
            .unwrap_or_default();
        Some(format!(
            "{} is older than this app: it reports {have}{build} and the app needs {MIN_CLI_API}. Rebuild it (`cargo build --release -p tachyon-cli`), install the engine in Settings, Engine, or pick another path there.",
            cli.display()
        ))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Notice {
    pub id: u64,
    pub level: &'static str,
    pub text: String,
    pub action: Option<&'static str>,
}

type Res<T> = Result<T, String>;

impl App {
    pub fn new(config_dir: PathBuf, data_dir: PathBuf) -> Self {
        // The server writes engine crash bundles here; the app shows them.
        let server = Server::new();
        server.set_crash_dir(data_dir.join("crashes"));
        Self {
            store: Store::load(config_dir.join("config.json")),
            server,
            downloads: hf::Downloads::default(),
            probe: Mutex::new(sys::Probe::new()),
            data_dir,
            quitting: AtomicBool::new(false),
            path_env: OnceLock::new(),
            notices: Mutex::new(Vec::new()),
            notice_seq: AtomicU64::new(1),
            chats: Mutex::new(Default::default()),
            last_activity: Mutex::new(Instant::now()),
            guard: Mutex::new(watch::Guard::new()),
            history: Mutex::new(watch::History::new(360)),
            share: Mutex::new(None),
            share_error: Mutex::new(None),
            worker: Server::named("worker"),
            worker_status: Arc::new(Mutex::new(mesh::WorkerStatus::default())),
            worker_advert: Mutex::new(None),
            front: front::Front::default(),
            update: Mutex::new(None),
            backends: Arc::new(Mutex::new(None)),
            probing: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Marks the server as in use now, for idle stop.
    pub fn touch(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    pub fn idle_for(&self) -> Duration {
        self.last_activity.lock().unwrap().elapsed()
    }

    /// The key requests to the server carry: the share token of a remote
    /// server, `local` otherwise.
    pub fn api_key(&self, cfg: &Config) -> String {
        if !remote_base(&cfg.remote_url).is_empty() && !cfg.remote_token.trim().is_empty() {
            cfg.remote_token.trim().to_string()
        } else {
            "local".into()
        }
    }

    pub fn resolve_path_env(&self) {
        let _ = self.path_env.set(sys::user_path());
    }

    /// The login shell's PATH once it is known; until then the static one,
    /// so a Homebrew-only engine is found at start rather than reported
    /// missing for the seconds the shell takes.
    pub fn path_env(&self) -> String {
        self.path_env
            .get()
            .cloned()
            .unwrap_or_else(sys::static_path)
    }

    pub fn notify(
        &self,
        level: &'static str,
        text: impl Into<String>,
        action: Option<&'static str>,
    ) {
        let id = self.notice_seq.fetch_add(1, Ordering::Relaxed);
        let mut n = self.notices.lock().unwrap();
        n.push(Notice {
            id,
            level,
            text: text.into(),
            action,
        });
        let len = n.len();
        if len > 20 {
            n.drain(..len - 20);
        }
    }

    pub fn cli(&self, cfg: &Config) -> Option<PathBuf> {
        sys::find_cli(&cfg.binary, &self.path_env())
    }

    /// Backends the `tachyon-cli` at `cli` was built with, from its `probe`
    /// output; remembered per binary until it changes. `None` when it
    /// cannot tell (an older build prints no list).
    pub fn cli_backends(&self, cli: &std::path::Path) -> Option<Vec<String>> {
        self.cli_probe(cli)?.backends
    }

    /// What `probe` of the `tachyon-cli` at `cli` reported, remembered until
    /// the binary changes. `None` when it printed no JSON object.
    pub fn cli_probe(&self, cli: &std::path::Path) -> Option<CliProbe> {
        run_cli_probe(&self.backends, cli, &self.path_env())
    }

    /// The remembered probe of `cli`. Never waits: the snapshot polls this,
    /// and a first probe takes a moment (up to [`CLI_PROBE_TIMEOUT`] when the
    /// binary hangs), so it runs on a thread of its own and a later poll sees
    /// the answer.
    pub fn cli_probe_cached(&self, cli: &Path) -> Option<CliProbe> {
        let stamp = std::fs::metadata(cli).and_then(|m| m.modified()).ok()?;
        if let Some(hit) = cached_probe(&self.backends, cli, stamp) {
            return hit;
        }
        if !self.probing.swap(true, Ordering::AcqRel) {
            let cache = Arc::clone(&self.backends);
            let probing = Arc::clone(&self.probing);
            let (cli, path_env) = (cli.to_path_buf(), self.path_env());
            std::thread::spawn(move || {
                run_cli_probe(&cache, &cli, &path_env);
                probing.store(false, Ordering::Release);
            });
        }
        None
    }

    pub fn checkpoint(&self, cfg: &Config, p: &Profile) -> PathBuf {
        match settings::value(p, "--model") {
            Some(m) => config::expand_home(m),
            None => {
                let main = catalog::find(cfg, catalog::MAIN_ID).expect("main entry");
                catalog::path(cfg, &main)
            }
        }
    }

    /// `http://host:port` of the server this app talks to.
    pub fn base_url(&self, cfg: &Config) -> String {
        let remote = remote_base(&cfg.remote_url);
        if !remote.is_empty() {
            return remote;
        }
        format!(
            "http://{}",
            server::connect_addr(&settings::addr(&cfg.profile()))
        )
    }
}

pub fn remote_base(raw: &str) -> String {
    let r = raw.trim().trim_end_matches('/');
    let r = r.strip_suffix("/v1").unwrap_or(r);
    if r.is_empty() {
        return String::new();
    }
    if r.starts_with("http://") || r.starts_with("https://") {
        r.to_string()
    } else {
        format!("http://{r}")
    }
}

/// A notice in the window and, while the window is not in front, a system
/// notification.
pub fn alert(
    app: &AppHandle,
    level: &'static str,
    text: impl Into<String>,
    action: Option<&'static str>,
) {
    let text = text.into();
    app.state::<App>().notify(level, text.clone(), action);
    let front = app
        .get_webview_window("main")
        .is_some_and(|w| w.is_visible().unwrap_or(false) && w.is_focused().unwrap_or(false));
    if !front {
        use tauri_plugin_notification::NotificationExt;
        let _ = app
            .notification()
            .builder()
            .title("Tachyon")
            .body(text)
            .show();
    }
}

fn safetensors_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}

#[derive(Serialize)]
pub struct Snapshot {
    server: server::View,
    downloads: Vec<hf::JobView>,
    system: sys::SystemView,
    cli: Option<String>,
    cli_found: bool,
    /// What the CLI's `probe` reports; `None` until the first probe ends or
    /// when an older build says nothing.
    cli_build: Option<String>,
    cli_api: Option<u32>,
    /// Why the CLI is too old for this app, with the way out.
    cli_stale: Option<String>,
    engine_installable: bool,
    profile: String,
    profiles: Vec<String>,
    remote: String,
    lock_present: bool,
    notices: Vec<Notice>,
    version: &'static str,
    guard: watch::Level,
    swap_growth: u64,
    idle_left_s: Option<u64>,
    share_url: Option<String>,
    /// The front door listens: a request starts a stopped server.
    on_demand: bool,
    /// The address clients use, which is the front door's when it listens.
    client_url: String,
    update: Option<update::Update>,
    worker: WorkerView,
}

#[tauri::command]
pub async fn snapshot(state: State<'_, App>) -> Res<Snapshot> {
    let cfg = state.store.get();
    let cli = state.cli(&cfg);
    let server = state.server.view();
    let system = state.probe.lock().unwrap().view(state.server.pid());
    // One statement per lock: a guard taken inside the struct literal would
    // live until the literal ends, and a second lock of the same mutex there
    // would wait forever.
    let (guard, swap_growth) = {
        let g = state.guard.lock().unwrap();
        (g.level, g.growth())
    };
    let share_url = state
        .share
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|r| share_url(r.port));
    let update = state.update.lock().unwrap().clone().filter(|u| u.newer);
    let notices = state.notices.lock().unwrap().clone();
    let probed = cli
        .as_deref()
        .filter(|c| server::executable(c))
        .and_then(|c| state.cli_probe_cached(c).map(|p| (c, p)));
    let cli_stale = probed.as_ref().and_then(|(c, p)| p.skew(c));
    let (cli_build, cli_api) = probed.map_or((None, None), |(_, p)| (p.build, p.api));
    Ok(Snapshot {
        server,
        downloads: state.downloads.views(),
        system,
        cli_found: cli.as_deref().is_some_and(server::executable),
        cli_build,
        cli_api,
        cli_stale,
        cli: cli.map(|p| p.display().to_string()),
        engine_installable: crate::engine::available(),
        profile: cfg.active_profile.clone(),
        profiles: cfg.profiles.keys().cloned().collect(),
        remote: remote_base(&cfg.remote_url),
        lock_present: server::lock_present()
            && !state.server.owns_process()
            && !state.worker.owns_process(),
        notices,
        version: env!("CARGO_PKG_VERSION"),
        guard,
        swap_growth,
        idle_left_s: (cfg.idle_stop_min > 0
            && state.server.owns_process()
            && state.server.phase() == Phase::Ready)
            .then(|| {
                (u64::from(cfg.idle_stop_min) * 60).saturating_sub(state.idle_for().as_secs())
            }),
        share_url,
        on_demand: front::door_open(&state),
        client_url: state.base_url(&cfg),
        update,
        worker: worker_view(&state, &cfg),
    })
}

fn share_url(port: u16) -> Option<String> {
    share::lan_ip().map(|ip| format!("http://{ip}:{port}/v1"))
}

#[tauri::command]
pub async fn notice_dismiss(state: State<'_, App>, id: u64) -> Res<()> {
    state.notices.lock().unwrap().retain(|n| n.id != id);
    Ok(())
}

#[derive(Serialize)]
pub struct LogChunk {
    lines: Vec<server::LogLine>,
    next: u64,
}

#[tauri::command]
pub async fn logs(state: State<'_, App>, since: u64) -> Res<LogChunk> {
    let (lines, next) = state.server.logs_since(since);
    Ok(LogChunk { lines, next })
}

/// The machine facts a bug report asks for, without the host name.
struct Machine {
    os: String,
    arch: String,
    chip: String,
    mem_total: u64,
}

/// The engine binary a diagnostic run found, its version, and what its
/// `probe` printed.
struct Cli {
    path: Option<PathBuf>,
    version: Option<String>,
    probe: Option<String>,
}

fn machine() -> Machine {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    Machine {
        os: sysinfo::System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_string()),
        arch: sysinfo::System::cpu_arch(),
        chip: sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|b| !b.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_string()),
        mem_total: sys.total_memory(),
    }
}

fn on_off(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// What Copy diagnostics puts on the clipboard: versions, the machine, the
/// active profile with the settings' secrets masked, and the log lines. The
/// home folder is written as `~` everywhere, so the user name in it stays
/// out of the text; other paths (a model on another disk) are left as they
/// are, which is why the text is for reading before it is pasted.
fn diagnostic_text(
    cfg: &Config,
    desktop_version: &str,
    cli: &Cli,
    machine: &Machine,
    checkpoint: Option<&str>,
    lines: &[server::LogLine],
    home: &str,
) -> String {
    let p = cfg.profile();
    let mut out = String::new();
    out.push_str("Tachyon diagnostics\n");
    out.push_str(&format!("desktop {desktop_version}\n"));
    match &cli.path {
        Some(path) => out.push_str(&format!(
            "cli {} ({})\n",
            cli.version.as_deref().unwrap_or("unknown version"),
            path.display()
        )),
        None => out.push_str("cli not found\n"),
    }
    if let Some(probe) = &cli.probe {
        out.push_str(&format!("probe {probe}\n"));
    }
    out.push_str(&format!("os {} ({})\n", machine.os, machine.arch));
    out.push_str(&format!("chip {}\n", machine.chip));
    out.push_str(&format!("memory {}\n", hf::gb(machine.mem_total)));
    out.push_str(&format!("backend {}\n", settings::backend(&p)));
    out.push_str(&format!("profile {}\n", cfg.active_profile));
    out.push_str(&format!("model {}\n", settings::model_id(&p)));
    out.push_str(&format!("addr {}\n", settings::addr(&p)));
    out.push_str(&format!(
        "remote {}\n",
        if remote_base(&cfg.remote_url).is_empty() {
            "not set"
        } else {
            "set"
        }
    ));
    out.push_str(&format!("on demand {}\n", on_off(cfg.on_demand)));
    out.push_str(&format!("memory guard {}\n", cfg.memory_guard));
    out.push_str(&format!(
        "idle stop {}\n",
        if cfg.idle_stop_min == 0 {
            "never".to_string()
        } else {
            format!("{} min", cfg.idle_stop_min)
        }
    ));
    out.push_str(&format!(
        "start on launch {}\n",
        on_off(cfg.start_server_on_launch)
    ));
    out.push_str(&format!("stop on quit {}\n", on_off(cfg.stop_on_quit)));
    out.push_str(&format!("share {}\n", on_off(cfg.share)));
    let binary = cli
        .path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "tachyon-cli".into());
    out.push_str(&format!(
        "launch {}\n",
        settings::preview(&binary, &settings::compose(&p, checkpoint), true)
    ));
    out.push_str(&format!("log ({} lines)\n", lines.len()));
    for line in lines {
        out.push_str(&line.text);
        out.push('\n');
    }
    // A home of "/" or nothing would rewrite every path.
    if home.len() > 1 {
        out = out.replace(home, "~");
    }
    out
}

type ProbeCache = Mutex<Option<ProbedBackends>>;

fn cached_probe(
    cache: &ProbeCache,
    cli: &Path,
    stamp: std::time::SystemTime,
) -> Option<Option<CliProbe>> {
    let cache = cache.lock().unwrap();
    let (path, at, probe) = cache.as_ref()?;
    (path == cli && *at == stamp).then(|| probe.clone())
}

fn run_cli_probe(cache: &ProbeCache, cli: &Path, path_env: &str) -> Option<CliProbe> {
    let stamp = std::fs::metadata(cli).and_then(|m| m.modified()).ok()?;
    if let Some(hit) = cached_probe(cache, cli, stamp) {
        return hit;
    }
    // Bounded, and not under the lock: a probe that hangs (a wrapper script,
    // a contended GPU) must not freeze every start and profile read.
    let probe = last_line_within(
        &Some(cli.to_path_buf()),
        path_env,
        "probe",
        CLI_PROBE_TIMEOUT,
    )
    .and_then(|line| CliProbe::parse(&line));
    *cache.lock().unwrap() = Some((cli.to_path_buf(), stamp, probe.clone()));
    probe
}

/// How long a diagnostic run of `tachyon-cli` may take before it is killed.
const CLI_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// The last stdout line of `tachyon-cli <arg>`, or `None` when the binary
/// is missing, fails or does not finish within [`CLI_PROBE_TIMEOUT`]. Blocks:
/// call it off the async executor.
fn last_line(cli: &Option<PathBuf>, path_env: &str, arg: &str) -> Option<String> {
    last_line_within(cli, path_env, arg, CLI_PROBE_TIMEOUT)
}

fn last_line_within(
    cli: &Option<PathBuf>,
    path_env: &str,
    arg: &str,
    timeout: Duration,
) -> Option<String> {
    use std::io::Read;
    let mut child = std::process::Command::new(cli.as_deref()?)
        .arg(arg)
        .env("PATH", path_env)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let started = Instant::now();
    let status = loop {
        match child.try_wait().ok()? {
            Some(status) => break status,
            None if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    if !status.success() {
        return None;
    }
    let mut out = Vec::new();
    child.stdout.take()?.read_to_end(&mut out).ok()?;
    Some(
        String::from_utf8_lossy(&out)
            .lines()
            .last()?
            .trim()
            .to_string(),
    )
}

/// Copy diagnostics: config, CLI probe and the server log; never the pins
/// folder, so pinned prompts stay out of a public bug report.
#[tauri::command]
pub async fn diagnostics(state: State<'_, App>) -> Res<String> {
    let cfg = state.store.get();
    let cli = state.cli(&cfg);
    let path_env = state.path_env();
    let (version, probe) = {
        let (cli, path_env) = (cli.clone(), path_env.clone());
        tauri::async_runtime::spawn_blocking(move || {
            (
                last_line(&cli, &path_env, "--version"),
                last_line(&cli, &path_env, "probe"),
            )
        })
        .await
        .unwrap_or_default()
    };
    let cli = Cli {
        path: cli,
        version,
        probe,
    };
    let p = cfg.profile();
    let checkpoint = state.checkpoint(&cfg, &p).display().to_string();
    let lines = state.server.tail(200);
    Ok(diagnostic_text(
        &cfg,
        env!("CARGO_PKG_VERSION"),
        &cli,
        &machine(),
        Some(&checkpoint),
        &lines,
        &config::home().display().to_string(),
    ))
}

#[derive(Serialize)]
pub struct StartOutcome {
    pub started: bool,
    pub warnings: Vec<String>,
}

pub fn start_server(state: &App, force: bool) -> Res<StartOutcome> {
    start_server_with(state, force, true)
}

/// A start the user did not ask for as such: the launch preference, a
/// client's request that wakes an idle server, a chat or an agent launch that
/// waits for the model itself. No ready notification for it.
pub fn start_server_quiet(state: &App, force: bool) -> Res<StartOutcome> {
    start_server_with(state, force, false)
}

fn start_server_with(state: &App, force: bool, announce: bool) -> Res<StartOutcome> {
    let cfg = state.store.get();
    let p = cfg.profile();
    if !remote_base(&cfg.remote_url).is_empty() {
        return Err(
            "A remote server is set in Settings. Clear it to run a server on this computer.".into(),
        );
    }
    if state.worker.owns_process() {
        return Err(
            "This computer is shared as a mesh worker. Stop the worker on the Server page first."
                .into(),
        );
    }
    let errors: Vec<String> = settings::validate(&p)
        .into_iter()
        .filter(|i| i.error)
        .map(|i| format!("{}: {}", i.key, i.message))
        .collect();
    if !errors.is_empty() {
        return Err(format!("Fix the profile first: {}", errors.join("; ")));
    }
    let backend = settings::backend(&p);
    let cli = state.cli(&cfg).filter(|p| server::executable(p)).ok_or(
        "tachyon-cli not found. Install the engine in Settings, Engine, or set its path there.",
    )?;
    let probe = state.cli_probe(&cli);
    // A configured path stays authoritative, so a stale one is refused
    // here instead of being swapped for another binary.
    if let Some(why) = probe.as_ref().and_then(|p| p.skew(&cli)) {
        return Err(why);
    }
    if let Some(have) = probe.and_then(|p| p.backends)
        && !have.contains(&backend)
    {
        return Err(format!(
            "This tachyon-cli has no {backend} backend (it has {}).{}",
            have.join(", "),
            if backend == "cpu" {
                " Build one with the portable feature: cargo build --release -p tachyon-cli --features portable."
            } else {
                ""
            }
        ));
    }
    // Behind the front door the server listens on a loopback port of its
    // own; the door keeps the profile's address. A door that could not bind
    // while a server held the address gets it now.
    if cfg.on_demand
        && !front::door_open(state)
        && let Some(h) = state.front.handle.get()
    {
        front::reconcile(h);
    }
    let door = front::door_open(state);
    let addr = if door {
        format!("127.0.0.1:{}", front::free_port()?)
    } else {
        settings::addr(&p)
    };
    if !door && !server::port_free(&addr) {
        return Err(format!(
            "{addr} is in use: another server is listening there. Stop it or change the listen address."
        ));
    }
    let ckpt = state.checkpoint(&cfg, &p);
    let mut launch = settings::compose(&p, Some(&ckpt.display().to_string()));
    let mut warnings = Vec::new();
    if backend != "mock" {
        if !ckpt.join("model.safetensors.index.json").is_file() {
            return Err(format!(
                "No checkpoint at {}. Download it on the Models page or pick its folder.",
                ckpt.display()
            ));
        }
        // Only mlx loads the weights into memory it owns; the cpu backend maps
        // the checkpoint and reads what does not fit from disk, so it neither
        // swaps nor takes a memory budget. The plan is the server's own: the
        // same `tachyon-cli plan` output, not a second estimate here.
        if backend == "mlx" && settings::mesh_workers(&p).is_empty() {
            match memory_plan(&cli, &launch.env, &ckpt) {
                Ok(plan) if !plan.fits => {
                    warnings.push(plan.failure.clone().unwrap_or_else(|| plan.summary.clone()))
                }
                // The free-memory advice is for a resident load; a budget
                // streams cold experts from disk and does not need the room.
                // Advice, not a refusal: the load goes on with it on screen.
                Ok(plan) => {
                    if settings::value(&p, "TACHYON_MEM_BUDGET").is_none()
                        && let Some(advice) = plan.advice
                    {
                        state.notify("warn", advice, None);
                    }
                }
                Err(why) => state.notify("warn", plan_note(&cli, &why), None),
            }
        }
    }
    if !warnings.is_empty() && !force {
        return Ok(StartOutcome {
            started: false,
            warnings,
        });
    }
    if force {
        launch.args.push("--force-load".into());
    }
    if let Some(i) = launch.args.iter().position(|a| a == "--addr") {
        launch.args[i + 1] = addr.clone();
    }
    // Where the engine writes a crash bundle; the app reads it back.
    let mut env = launch.env;
    env.push((
        "TACHYON_CRASH_DIR".to_string(),
        state.data_dir.join("crashes").display().to_string(),
    ));
    // Set before the spawn: the poll loop can see Ready within a tick of it.
    let before = state.server.set_ready_alert(announce);
    if let Err(e) = state.server.start(Spawn {
        binary: cli,
        args: launch.args,
        env,
        path_env: Some(state.path_env()),
        base_url: format!("http://{}", server::connect_addr(&addr)),
        model_id: settings::model_id(&p),
        take_lock: backend != "mock",
        ready_line: server::SERVE_READY,
        on_line: None,
    }) {
        state.server.set_ready_alert(before);
        return Err(e);
    }
    Ok(StartOutcome {
        started: true,
        warnings,
    })
}

#[derive(Serialize)]
pub struct WorkerView {
    phase: Phase,
    detail: String,
    status: mesh::WorkerStatus,
    /// What a head lists in `--mesh` for this computer.
    addr: Option<String>,
    /// This computer's copy of the model; without one the head sends the
    /// layers it assigns.
    checkpoint: Option<String>,
    /// Bytes of layers received from heads and kept.
    cache_bytes: u64,
    command: String,
    /// What keeps the worker from starting; empty when it can.
    issues: Vec<settings::Issue>,
    announced: bool,
    uptime_s: Option<u64>,
    /// The worker's last lines of output.
    log: Vec<server::LogLine>,
}

/// The worker program: `tachyon-cli worker` on an Apple Silicon Mac,
/// `tachyon-worker` (portable, CPU) elsewhere; true for the second.
fn worker_binary(state: &App, cfg: &Config) -> Res<(PathBuf, bool)> {
    let cli = state.cli(cfg).filter(|p| server::executable(p));
    if sys::ENGINE_SUPPORTED {
        return cli.map(|c| (c, false)).ok_or_else(|| {
            "tachyon-cli not found. Build it with `cargo build --release -p tachyon-cli` or set its path in Settings.".to_string()
        });
    }
    mesh::portable_worker(cli.as_deref(), &state.path_env()).map(|w| (w, true)).ok_or_else(|| {
        "tachyon-worker not found. Build it with `cargo build --release -p tachyon-portable --features mesh --bin tachyon-worker` and put it next to tachyon-cli or on PATH.".to_string()
    })
}

/// Where the worker keeps the layers heads send it.
fn mesh_cache(state: &App) -> PathBuf {
    state.data_dir.join("mesh-cache")
}

/// The checkpoint the worker loads its own layers from, if this computer
/// has one.
fn worker_checkpoint(state: &App, cfg: &Config, p: &Profile) -> Option<PathBuf> {
    Some(state.checkpoint(cfg, p)).filter(|c| c.join("model.safetensors.index.json").is_file())
}

fn worker_launch(state: &App, cfg: &Config, p: &Profile, portable: bool) -> settings::Launch {
    let ckpt = worker_checkpoint(state, cfg, p).map(|c| c.display().to_string());
    settings::compose_worker(
        p,
        ckpt.as_deref(),
        &mesh_cache(state).display().to_string(),
        portable,
    )
}

fn worker_view(state: &App, cfg: &Config) -> WorkerView {
    let p = cfg.profile();
    let v = state.worker.view();
    let ckpt = worker_checkpoint(state, cfg, &p);
    let binary = worker_binary(state, cfg);
    let portable = binary.as_ref().is_ok_and(|(_, portable)| *portable);
    let launch = worker_launch(state, cfg, &p, portable);
    let shown = match &binary {
        Ok((b, _)) => b.display().to_string(),
        Err(_) => if sys::ENGINE_SUPPORTED {
            sys::CLI_NAME
        } else {
            mesh::WORKER_NAME
        }
        .to_string(),
    };
    let mut issues = settings::validate_worker(&p);
    if let Err(e) = binary {
        issues.push(settings::Issue {
            key: "binary".into(),
            error: true,
            message: e,
        });
    }
    let status = state.worker_status.lock().unwrap().clone();
    let listen = status
        .listening
        .clone()
        .unwrap_or_else(|| settings::worker_listen(&p));
    let announced = state
        .worker_advert
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(_, a)| a.is_some());
    WorkerView {
        phase: v.phase,
        detail: v.detail,
        addr: mesh::reach_addr(&listen, share::lan_ip()),
        checkpoint: ckpt.map(|c| c.display().to_string()),
        cache_bytes: catalog::dir_size(&mesh_cache(state)),
        command: settings::preview(&shown, &launch, true),
        issues,
        announced,
        uptime_s: v.uptime_s,
        log: state.worker.tail(8),
        status,
    }
}

/// Shares this computer as a mesh worker. It takes the model lock like the
/// server, so the two never hold the model at once.
pub fn start_worker(state: &App) -> Res<()> {
    let cfg = state.store.get();
    let p = cfg.profile();
    if state.server.owns_process() {
        return Err("Stop the server first: this computer either serves the model or holds layers for another one, not both at once.".into());
    }
    let errors: Vec<String> = settings::validate_worker(&p)
        .into_iter()
        .map(|i| format!("{}: {}", i.key, i.message))
        .collect();
    if !errors.is_empty() {
        return Err(format!(
            "Fix Server settings, Mesh first: {}",
            errors.join("; ")
        ));
    }
    let (binary, portable) = worker_binary(state, &cfg)?;
    if !portable
        && let Some(have) = state.cli_backends(&binary)
        && !have.iter().any(|b| b == "mlx")
    {
        return Err(format!(
            "This tachyon-cli has no mlx backend (it has {}), so it has no worker command.",
            have.join(", ")
        ));
    }
    let listen = settings::worker_listen(&p);
    if !server::port_free(&listen) {
        return Err(format!(
            "{listen} is in use. Stop what listens there or change Address as a worker in Server settings, Mesh."
        ));
    }
    let model = worker_checkpoint(state, &cfg, &p)
        .and_then(|c| c.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    *state.worker_status.lock().unwrap() =
        mesh::WorkerStatus::new(model, if portable { "cpu" } else { "mlx" });
    let status = state.worker_status.clone();
    let launch = worker_launch(state, &cfg, &p, portable);
    state.worker.start(Spawn {
        binary,
        args: launch.args,
        env: launch.env,
        path_env: Some(state.path_env()),
        base_url: String::new(),
        model_id: String::new(),
        take_lock: true,
        ready_line: mesh::READY_LINE,
        on_line: Some(Arc::new(move |line: &str| {
            status.lock().unwrap().observe(line)
        })),
    })
}

/// Announces the worker while it listens beyond loopback, so heads find
/// it, and withdraws the announcement when it stops.
fn reconcile_worker_advert(state: &App) {
    let st = state.worker_status.lock().unwrap().clone();
    let offer = st.offer_gb.map(|g| (g * 1e9) as u64);
    let want = st
        .listening
        .as_deref()
        .filter(|l| state.worker.phase() == Phase::Ready && !settings::is_loopback(l))
        .and_then(|l| l.rsplit_once(':')?.1.parse::<u16>().ok())
        .map(|port| {
            let key = format!("{port}|{}|{}|{offer:?}", st.model, st.backend);
            (key, port)
        });
    let mut cur = state.worker_advert.lock().unwrap();
    if cur.as_ref().map(|(k, _)| k) == want.as_ref().map(|(k, _)| k) {
        return;
    }
    if let Some((_, Some(a))) = cur.take() {
        a.stop();
    }
    if let Some((key, port)) = want {
        let advert = mesh::advertise(port, &st.model, &st.backend, offer)
            .map_err(|e| {
                state
                    .worker
                    .log_line(format!("cannot announce the worker on the network: {e}"))
            })
            .ok();
        *cur = Some((key, advert));
    }
}

#[tauri::command]
pub async fn worker_start(state: State<'_, App>) -> Res<()> {
    start_worker(&state)
}

#[tauri::command]
pub async fn worker_stop(state: State<'_, App>) -> Res<()> {
    state.worker.stop();
    Ok(())
}

/// Deletes the layers heads sent this computer. A running worker may be
/// reading them, so it has to stop first.
#[tauri::command]
pub async fn worker_forget(state: State<'_, App>) -> Res<()> {
    if matches!(
        state.worker.phase(),
        Phase::Starting | Phase::Ready | Phase::Stopping
    ) {
        return Err(
            "Stop sharing as a worker first: it may be reading the received layers.".into(),
        );
    }
    let dir = mesh_cache(&state);
    match std::fs::remove_dir_all(&dir) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", dir.display()))
        }
        _ => Ok(()),
    }
}

/// Mesh workers announced on the network, this computer's own left out.
#[tauri::command]
pub async fn mesh_discover(state: State<'_, App>) -> Res<Vec<mesh::Found>> {
    let own = state
        .worker_advert
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|(_, a)| a.as_ref().map(|a| a.fullname().to_string()));
    tauri::async_runtime::spawn_blocking(move || {
        mesh::discover(Duration::from_millis(2500), own.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn server_start(app: AppHandle, force: bool) -> Res<StartOutcome> {
    // The start check runs `tachyon-cli plan`, which blocks for a moment.
    tauri::async_runtime::spawn_blocking(move || start_server(&app.state::<App>(), force))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn server_stop(state: State<'_, App>) -> Res<()> {
    state.server.stop();
    Ok(())
}

#[tauri::command]
pub async fn server_restart(app: AppHandle) -> Res<()> {
    let state = app.state::<App>();
    let server = state.server.clone();
    // The stop and the plan both block: keep them off the async runtime.
    tauri::async_runtime::spawn_blocking(move || {
        server.stop_and_wait(Duration::from_secs(20));
        start_server(&app.state::<App>(), true).map(|_| ())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
pub struct Smoke {
    text: String,
    ms: u64,
    tokens: Option<u64>,
}

#[tauri::command]
pub async fn smoke_test(state: State<'_, App>) -> Res<Smoke> {
    let cfg = state.store.get();
    let base = match state.server.phase() {
        Phase::Ready | Phase::External => state.server.view().base_url,
        _ => return Err("The server is not running.".into()),
    };
    let base = if base.is_empty() {
        state.base_url(&cfg)
    } else {
        base
    };
    let model = {
        let v = state.server.view().model_id;
        if v.is_empty() {
            settings::model_id(&cfg.profile())
        } else {
            v
        }
    };
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with one short sentence: say hello and name yourself."}],
        "max_tokens": 48,
        "reasoning_effort": "none",
        "stream": false
    });
    let t0 = Instant::now();
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(state.api_key(&cfg))
        .json(&body)
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    let v: serde_json::Value = resp.json().await.map_err(|e| format!("bad reply: {e}"))?;
    if !status.is_success() {
        return Err(v["error"]["message"]
            .as_str()
            .unwrap_or("request failed")
            .to_string());
    }
    Ok(Smoke {
        text: v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string(),
        ms: t0.elapsed().as_millis() as u64,
        tokens: v["usage"]["completion_tokens"].as_u64(),
    })
}

#[derive(Serialize)]
pub struct Prefs {
    binary: String,
    binary_resolved: Option<String>,
    models_dir: String,
    models_dir_resolved: String,
    hf_endpoint: String,
    hf_token_set: bool,
    hf_token_source: &'static str,
    remote_url: String,
    agent_cwd: String,
    terminal: String,
    stop_on_quit: bool,
    config_path: String,
    memory_guard: String,
    idle_stop_min: u32,
    start_server_on_launch: bool,
    launch_at_login: bool,
    quick_shortcut: String,
    chat_save: bool,
    screen_control: bool,
    update_check: bool,
    remote_token_set: bool,
    on_demand: bool,
    on_demand_error: Option<String>,
    releases: Option<String>,
}

#[tauri::command]
pub async fn prefs_get(app: AppHandle, state: State<'_, App>) -> Res<Prefs> {
    use tauri_plugin_autostart::ManagerExt;
    let cfg = state.store.get();
    let source = if !cfg.hf_token.trim().is_empty() {
        "app"
    } else if cfg.hf_token().is_some() {
        "environment"
    } else {
        "none"
    };
    Ok(Prefs {
        binary_resolved: state.cli(&cfg).map(|p| p.display().to_string()),
        binary: cfg.binary.clone(),
        models_dir_resolved: cfg.models_dir().display().to_string(),
        models_dir: cfg.models_dir.clone(),
        hf_endpoint: cfg.hf_endpoint.clone(),
        hf_token_set: source != "none",
        hf_token_source: source,
        remote_url: cfg.remote_url.clone(),
        agent_cwd: cfg.agent_cwd.clone(),
        terminal: cfg.terminal.clone(),
        stop_on_quit: cfg.stop_on_quit,
        config_path: state.data_dir.display().to_string(),
        memory_guard: cfg.memory_guard.clone(),
        idle_stop_min: cfg.idle_stop_min,
        start_server_on_launch: cfg.start_server_on_launch,
        launch_at_login: app.autolaunch().is_enabled().unwrap_or(false),
        quick_shortcut: cfg.quick_shortcut.clone(),
        chat_save: cfg.chat_save,
        screen_control: cfg.screen_control,
        update_check: cfg.update_check,
        remote_token_set: !cfg.remote_token.trim().is_empty(),
        on_demand: cfg.on_demand,
        on_demand_error: state.front.door_error.lock().unwrap().clone(),
        releases: update::repo(),
    })
}

/// Preferences to change; a field left out keeps its value.
#[derive(Deserialize, Default)]
#[serde(default)]
pub struct PrefsIn {
    binary: Option<String>,
    models_dir: Option<String>,
    hf_endpoint: Option<String>,
    hf_token: Option<String>,
    remote_url: Option<String>,
    remote_token: Option<String>,
    agent_cwd: Option<String>,
    terminal: Option<String>,
    stop_on_quit: Option<bool>,
    memory_guard: Option<String>,
    idle_stop_min: Option<u32>,
    start_server_on_launch: Option<bool>,
    quick_shortcut: Option<String>,
    chat_save: Option<bool>,
    screen_control: Option<bool>,
    update_check: Option<bool>,
    on_demand: Option<bool>,
}

#[tauri::command]
pub async fn prefs_set(app: AppHandle, state: State<'_, App>, prefs: PrefsIn) -> Res<()> {
    let before = state.store.get();
    if let Some(r) = &prefs.remote_url
        && !remote_base(r).is_empty()
        && state.server.owns_process()
    {
        return Err("Stop the local server before switching to a remote one.".into());
    }
    if let Some(g) = &prefs.memory_guard
        && !["warn", "stop", "off"].contains(&g.as_str())
    {
        return Err("The memory guard is warn, stop or off.".into());
    }
    if let Some(s) = &prefs.quick_shortcut
        && s.trim() != before.quick_shortcut
    {
        crate::quick::register(&app, s.trim())?;
    }
    let trim = |s: Option<String>| s.map(|v| v.trim().to_string());
    state.store.update(|c| {
        if let Some(v) = trim(prefs.binary) {
            c.binary = v;
        }
        if let Some(v) = trim(prefs.models_dir) {
            c.models_dir = v;
        }
        if let Some(v) = trim(prefs.hf_endpoint) {
            c.hf_endpoint = v;
        }
        if let Some(v) = trim(prefs.hf_token) {
            c.hf_token = v;
        }
        if let Some(v) = trim(prefs.remote_url) {
            // A token belongs to the server it was entered for: a new address
            // without a new token drops it rather than send it elsewhere.
            if remote_base(&v) != remote_base(&c.remote_url) {
                c.remote_token.clear();
            }
            c.remote_url = v;
        }
        if let Some(v) = trim(prefs.remote_token) {
            c.remote_token = v;
        }
        if let Some(v) = trim(prefs.agent_cwd) {
            c.agent_cwd = v;
        }
        if let Some(v) = trim(prefs.terminal) {
            c.terminal = v;
        }
        if let Some(v) = prefs.stop_on_quit {
            c.stop_on_quit = v;
        }
        if let Some(v) = prefs.memory_guard {
            c.memory_guard = v;
        }
        if let Some(v) = prefs.idle_stop_min {
            c.idle_stop_min = v.min(24 * 60);
        }
        if let Some(v) = prefs.start_server_on_launch {
            c.start_server_on_launch = v;
        }
        if let Some(v) = trim(prefs.quick_shortcut) {
            c.quick_shortcut = v;
        }
        if let Some(v) = prefs.chat_save {
            c.chat_save = v;
        }
        if let Some(v) = prefs.screen_control {
            c.screen_control = v;
        }
        if let Some(v) = prefs.update_check {
            c.update_check = v;
        }
        if let Some(v) = prefs.on_demand {
            // Loading on demand without unloading would keep the memory.
            if v && !c.on_demand && c.idle_stop_min == 0 {
                c.idle_stop_min = 15;
            }
            c.on_demand = v;
        }
    })?;
    if state.store.get().remote_url != before.remote_url {
        state.server.set_external(None);
    }
    if !state.store.get().chat_save {
        let _ = std::fs::remove_file(state.data_dir.join("chats.json"));
    }
    state.touch();
    front::reconcile(&app);
    reconcile_share(&app);
    Ok(())
}

#[tauri::command]
pub async fn autostart_set(app: AppHandle, on: bool) -> Res<()> {
    use tauri_plugin_autostart::ManagerExt;
    let l = app.autolaunch();
    if on { l.enable() } else { l.disable() }
        .map_err(|e| format!("cannot change launch at login: {e}"))
}

#[tauri::command]
pub fn schema() -> &'static [settings::Setting] {
    settings::SCHEMA
}

/// The memory plan `tachyon-cli plan --json` prints: the same numbers the
/// server prints before it loads.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlanView {
    pub fits: bool,
    pub summary: String,
    #[serde(default)]
    pub failure: Option<String>,
    #[serde(default)]
    pub advice: Option<String>,
}

/// Run `tachyon-cli plan --json`. Blocking: the child initializes Metal and
/// reads the shard headers, so call it from a blocking task, not an async
/// command body.
fn memory_plan(cli: &Path, env: &[(String, String)], ckpt: &Path) -> Result<PlanView, String> {
    memory_plan_within(cli, env, ckpt, PLAN_TIMEOUT)
}

/// How long `plan` may take: it initializes Metal and reads the shard headers.
const PLAN_TIMEOUT: Duration = Duration::from_secs(60);

fn memory_plan_within(
    cli: &Path,
    env: &[(String, String)],
    ckpt: &Path,
    timeout: Duration,
) -> Result<PlanView, String> {
    let mut child = Command::new(cli)
        .arg("plan")
        .arg("--model")
        .arg(ckpt)
        .arg("--json")
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run {}: {e}", cli.display()))?;
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("tachyon-cli plan did not finish in {timeout:?}"));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(format!("could not run {}: {e}", cli.display())),
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("could not run {}: {e}", cli.display()))?;
    plan_from_output(&out.stdout, &String::from_utf8_lossy(&out.stderr))
}

/// The plan JSON on stdout. `plan` prints one (`fits: false` for an error
/// too); anything else means the command itself failed, which the caller shows.
fn plan_from_output(stdout: &[u8], stderr: &str) -> Result<PlanView, String> {
    serde_json::from_slice(stdout).map_err(|_| {
        let tail = stderr.lines().rev().find(|l| !l.trim().is_empty());
        format!(
            "tachyon-cli plan printed no plan{}",
            tail.map(|l| format!(": {l}")).unwrap_or_default()
        )
    })
}

/// Why a start goes ahead without a plan: `plan::Decision::Unplanned` — a
/// check that could not run must not stop a server the loader can run. A CLI
/// older than the app does not even know `plan`; it is named, with the way out.
fn plan_note(cli: &Path, why: &str) -> String {
    if why.contains("usage: tachyon-cli") {
        format!(
            "{} is older than this app and has no `plan` command. Rebuild it (`cargo build --release -p tachyon-cli`) or pick the right one in Settings, Engine. Starting without the memory check.",
            cli.display()
        )
    } else {
        format!("The memory check could not run ({why}). Starting without it.")
    }
}

#[derive(Serialize)]
pub struct ProfileView {
    name: String,
    values: std::collections::BTreeMap<String, String>,
    issues: Vec<settings::Issue>,
    command: String,
    checkpoint: String,
    /// Expected decode speed with this profile's budget on this computer.
    speed: Option<catalog::Speed>,
    /// The server's memory plan for this profile; read on the page load and
    /// save, not on every keystroke.
    plan: Option<PlanView>,
}

fn profile_view(
    state: &App,
    cfg: &Config,
    name: &str,
    p: &Profile,
    with_plan: bool,
) -> ProfileView {
    let ckpt = state.checkpoint(cfg, p);
    let launch = settings::compose(p, Some(&ckpt.display().to_string()));
    let cli_path = state.cli(cfg);
    let cli = cli_path
        .as_ref()
        .map(|c| c.display().to_string())
        .unwrap_or_else(|| "tachyon-cli".into());
    let mut issues = settings::validate(p);
    let backend = settings::backend(p);
    if let Some(have) = state.cli(cfg).and_then(|c| state.cli_backends(&c))
        && !have.contains(&backend)
    {
        issues.push(settings::Issue {
            key: "--backend".into(),
            error: true,
            message: format!(
                "this tachyon-cli has no {backend} backend (it has {})",
                have.join(", ")
            ),
        });
    }
    let need = safetensors_bytes(&ckpt);
    // The speed table and the memory plan describe the Qwen4 checkpoint only.
    let qwen4 = need > 0
        && catalog::family(&catalog::architectures(&ckpt), &catalog::supported(p))
            .is_some_and(|family| family.memory_plan());
    let speed = qwen4
        .then(|| {
            let budget =
                settings::value(p, "TACHYON_MEM_BUDGET").and_then(|v| v.parse::<f64>().ok());
            let mem_total = state.probe.lock().unwrap().view(None).mem_total;
            catalog::speed(&backend, budget, need, mem_total)
        })
        .flatten();
    // A plan that could not be read still shows, as its reason, so the page
    // does not look the same as "no plan".
    let plan = (with_plan && qwen4 && backend == "mlx")
        .then_some(cli_path.as_deref())
        .flatten()
        .map(|cli| {
            memory_plan(cli, &launch.env, &ckpt).unwrap_or_else(|why| PlanView {
                fits: false,
                summary: format!("memory plan unavailable: {why}"),
                failure: None,
                advice: None,
            })
        });
    ProfileView {
        name: name.into(),
        values: p.values.clone(),
        issues,
        command: settings::preview(&cli, &launch, true),
        checkpoint: ckpt.display().to_string(),
        speed,
        plan,
    }
}

#[tauri::command]
pub async fn profile_get(app: AppHandle) -> Res<ProfileView> {
    // `profile_view` runs `tachyon-cli plan`, which blocks for a moment.
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<App>();
        let cfg = state.store.get();
        profile_view(
            &state,
            &cfg,
            &cfg.active_profile.clone(),
            &cfg.profile(),
            true,
        )
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn profile_check(
    state: State<'_, App>,
    values: std::collections::BTreeMap<String, String>,
) -> Res<ProfileView> {
    let cfg = state.store.get();
    let p = Profile { values };
    Ok(profile_view(
        &state,
        &cfg,
        &cfg.active_profile.clone(),
        &p,
        false,
    ))
}

#[tauri::command]
pub async fn profile_save(
    app: AppHandle,
    values: std::collections::BTreeMap<String, String>,
) -> Res<ProfileView> {
    let state = app.state::<App>();
    let values: std::collections::BTreeMap<String, String> = values
        .into_iter()
        .map(|(k, v)| (k, v.trim().to_string()))
        .filter(|(_, v)| !v.is_empty())
        .collect();
    state.store.update(|c| {
        let name = c.active_profile.clone();
        c.profiles.insert(name, Profile { values });
    })?;
    if state.server.owns_process() {
        state.notify(
            "info",
            "Saved. Restart the server to apply the new settings.",
            Some("restart"),
        );
    }
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<App>();
        let cfg = state.store.get();
        profile_view(
            &state,
            &cfg,
            &cfg.active_profile.clone(),
            &cfg.profile(),
            true,
        )
    })
    .await
    .map_err(|e| e.to_string())
}

pub fn select_profile(state: &App, name: &str) -> Res<()> {
    state.store.update(|c| {
        if c.profiles.contains_key(name) {
            c.active_profile = name.into();
            Ok(())
        } else {
            Err(format!("no profile named {name}"))
        }
    })??;
    if state.server.owns_process() {
        state.notify(
            "info",
            format!("Profile {name} selected. Restart the server to use it."),
            Some("restart"),
        );
    }
    Ok(())
}

#[tauri::command]
pub async fn profile_select(state: State<'_, App>, name: String) -> Res<()> {
    select_profile(&state, &name)
}

#[tauri::command]
pub async fn profile_create(state: State<'_, App>, name: String) -> Res<()> {
    let name = name.trim().to_string();
    if name.is_empty() || name.len() > 40 {
        return Err("Profile names are 1 to 40 characters.".into());
    }
    state.store.update(|c| {
        if c.profiles.contains_key(&name) {
            return Err(format!("{name} already exists"));
        }
        let copy = c.profile();
        c.profiles.insert(name.clone(), copy);
        c.active_profile = name.clone();
        Ok(())
    })?
}

#[tauri::command]
pub async fn profile_delete(state: State<'_, App>) -> Res<()> {
    state.store.update(|c| {
        if c.profiles.len() <= 1 {
            return Err("Keep at least one profile.".to_string());
        }
        let name = c.active_profile.clone();
        c.profiles.remove(&name);
        c.active_profile = c.profiles.keys().next().cloned().unwrap_or_default();
        Ok(())
    })?
}

#[derive(Serialize)]
pub struct ModelView {
    #[serde(flatten)]
    entry: catalog::Entry,
    path: String,
    status: Status,
    on_disk: u64,
    in_use: bool,
    download: Option<hf::JobView>,
    architectures: Vec<String>,
    supported: bool,
    located: bool,
    /// Copies in the Hugging Face cache or LM Studio, for a model not on
    /// disk at its own path.
    found: Vec<crate::caches::Found>,
}

#[tauri::command]
pub async fn models(state: State<'_, App>) -> Res<Vec<ModelView>> {
    let cfg = state.store.get();
    let p = cfg.profile();
    let jobs = state.downloads.views();
    let supported_families = catalog::supported(&p);
    let serves_model = !supported_families.is_empty();
    Ok(catalog::all(&cfg)
        .into_iter()
        .map(|e| {
            let path = catalog::path(&cfg, &e);
            let status = catalog::status(e.kind, &path);
            let in_use = serves_model
                && match e.kind.setting() {
                    Some("--model") => state.checkpoint(&cfg, &p) == path,
                    Some(key) => {
                        settings::value(&p, key).map(config::expand_home) == Some(path.clone())
                    }
                    _ => false,
                };
            let architectures = catalog::architectures(&path);
            // A partial download may not have its config.json yet; an unknown
            // architecture is not an unsupported one.
            let supported = match e.kind {
                Kind::Checkpoint => {
                    (architectures.is_empty() && status != Status::Ready)
                        || catalog::family(&architectures, &supported_families).is_some()
                }
                _ => true,
            };
            let found = if status == Status::Ready {
                Vec::new()
            } else {
                crate::caches::find(&e.repo, e.kind)
                    .into_iter()
                    .filter(|f| {
                        f.path != path
                            && (e.kind != Kind::Checkpoint
                                || catalog::family(&f.architectures, &supported_families).is_some())
                    })
                    .collect()
            };
            ModelView {
                found,
                on_disk: if status == Status::Missing {
                    0
                } else {
                    catalog::dir_size(&path)
                },
                download: jobs.iter().find(|j| j.id == e.id).cloned(),
                located: cfg.model_paths.contains_key(&e.id),
                path: path.display().to_string(),
                status,
                in_use,
                architectures,
                supported,
                entry: e,
            }
        })
        .collect())
}

#[tauri::command]
pub async fn model_download(state: State<'_, App>, id: String) -> Res<()> {
    let cfg = state.store.get();
    let e = catalog::find(&cfg, &id).ok_or("unknown model")?;
    let dest = catalog::path(&cfg, &e);
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    state
        .downloads
        .start(&e.id, &e.repo, &e.revision, dest, hub)
}

#[tauri::command]
pub async fn model_cancel(state: State<'_, App>, id: String) -> Res<()> {
    state.downloads.cancel(&id);
    Ok(())
}

#[tauri::command]
pub async fn model_dismiss(state: State<'_, App>, id: String) -> Res<()> {
    state.downloads.dismiss(&id);
    Ok(())
}

#[tauri::command]
pub async fn model_delete(state: State<'_, App>, id: String) -> Res<String> {
    let cfg = state.store.get();
    let e = catalog::find(&cfg, &id).ok_or("unknown model")?;
    if state.downloads.is_active(&id) {
        return Err("Cancel the download first.".into());
    }
    let path = catalog::path(&cfg, &e);
    let p = cfg.profile();
    if state.server.owns_process() && state.checkpoint(&cfg, &p) == path {
        return Err("The running server uses this model. Stop it first.".into());
    }
    let freed = hf::delete_downloaded(&path)?;
    state.downloads.dismiss(&id);
    Ok(format!("Freed {}.", hf::gb(freed)))
}

#[tauri::command]
pub async fn model_use(state: State<'_, App>, id: String) -> Res<()> {
    let cfg = state.store.get();
    let e = catalog::find(&cfg, &id).ok_or("unknown model")?;
    let key = e
        .kind
        .setting()
        .ok_or("This model cannot be served by tachyon.")?;
    let path = catalog::path(&cfg, &e);
    if e.kind == Kind::Checkpoint {
        catalog::architecture::require(
            &catalog::read_config(&path)?,
            &catalog::supported(&cfg.profile()),
        )?;
    }
    let path = path.display().to_string();
    state.store.update(|c| {
        let name = c.active_profile.clone();
        let prof = c.profiles.entry(name).or_default();
        let current = prof.values.get(key).cloned();
        // Choosing the active draft again clears it; the built-in main model
        // is the default, so it is not written as an override.
        if (key == "TACHYON_DFLASH" && current.as_deref() == Some(path.as_str()))
            || (key == "--model" && e.id == catalog::MAIN_ID)
        {
            prof.values.remove(key);
        } else {
            prof.values.insert(key.into(), path.clone());
        }
    })?;
    if state.server.owns_process() {
        state.notify(
            "info",
            "Restart the server to switch models.",
            Some("restart"),
        );
    }
    Ok(())
}

/// Checkpoints other apps downloaded that tachyon can serve and the
/// catalog does not list yet.
#[tauri::command]
pub async fn caches_scan(state: State<'_, App>) -> Res<Vec<crate::caches::Found>> {
    let cfg = state.store.get();
    let known: Vec<String> = catalog::all(&cfg).into_iter().map(|e| e.repo).collect();
    let supported = catalog::supported(&cfg.profile());
    let all = tauri::async_runtime::spawn_blocking(move || crate::caches::scan(&supported))
        .await
        .map_err(|e| e.to_string())?;
    Ok(all
        .into_iter()
        .filter(|f| !known.contains(&f.repo))
        .collect())
}

/// Uses a copy another app downloaded where it lies: the catalog entry of
/// its repo, or a new one, points at that folder.
#[tauri::command]
pub async fn model_adopt(state: State<'_, App>, repo: String, path: String) -> Res<String> {
    let dir = config::expand_home(path.trim());
    let config = catalog::read_config(&dir)?;
    let cfg = state.store.get();
    let existing = catalog::all(&cfg).into_iter().find(|e| e.repo == repo);
    if existing.as_ref().is_none_or(|e| e.kind == Kind::Checkpoint) {
        catalog::architecture::require(&config, &catalog::supported(&cfg.profile()))?;
    }
    let id = existing
        .as_ref()
        .map_or_else(|| repo.clone(), |e| e.id.clone());
    let path = dir.display().to_string();
    state.store.update(|c| {
        if existing.is_none() {
            c.custom_models.push(config::CustomModel {
                repo: repo.clone(),
                kind: "checkpoint".into(),
            });
        }
        c.model_paths.insert(id.clone(), path.clone());
    })?;
    Ok(id)
}

#[tauri::command]
pub async fn model_locate(state: State<'_, App>, id: String, path: String) -> Res<()> {
    let path = path.trim().to_string();
    state.store.update(|c| {
        if path.is_empty() {
            c.model_paths.remove(&id);
        } else {
            c.model_paths.insert(id.clone(), path.clone());
        }
    })
}

#[derive(Serialize)]
pub struct Added {
    repo: String,
    kind: Kind,
    architectures: Vec<String>,
    supported: bool,
}

#[tauri::command]
pub async fn model_add(state: State<'_, App>, repo: String, kind: String) -> Res<Added> {
    let repo = repo
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_matches('/')
        .to_string();
    let valid = repo.split('/').count() == 2
        && repo.split('/').all(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        });
    if !valid {
        return Err("Use the Hugging Face id, like org/model-name.".into());
    }
    let cfg = state.store.get();
    if catalog::all(&cfg).iter().any(|e| e.repo == repo) {
        return Err("Already in the list.".into());
    }
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    let conf = hub.config(&repo, "main").await?;
    let (kind, architectures, supported) = catalog::classify(&conf, &kind)?;
    let kind_name = serde_json::to_value(kind)
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    state.store.update(|c| {
        c.custom_models.push(config::CustomModel {
            repo: repo.clone(),
            kind: kind_name,
        })
    })?;
    Ok(Added {
        repo,
        kind,
        architectures,
        supported,
    })
}

#[tauri::command]
pub async fn model_forget(state: State<'_, App>, id: String) -> Res<()> {
    state.store.update(|c| {
        c.custom_models.retain(|m| m.repo != id);
        c.model_paths.remove(&id);
    })
}

/// A server that answers at the local address but was not started by this
/// app. Anything can listen there, so agents only go to it after the user
/// confirms, and they never get the MCP token.
fn foreign_server(state: &App, cfg: &Config) -> bool {
    state.server.phase() == Phase::External && remote_base(&cfg.remote_url).is_empty()
}

fn agent_target(state: &App, cfg: &Config) -> agents::Target {
    let p = cfg.profile();
    let foreign = foreign_server(state, cfg);
    let model_id = match state.server.phase() {
        Phase::Ready | Phase::Starting => state.server.view().model_id,
        _ => String::new(),
    };
    agents::Target {
        base: state.base_url(cfg),
        model_id: if model_id.is_empty() {
            settings::model_id(&p)
        } else {
            model_id
        },
        mcp: settings::switch_on(&p, "--mcp") || settings::switch_on(&p, "--mcp-control"),
        mcp_token: if foreign {
            None
        } else {
            settings::value(&p, "--mcp-token").map(String::from)
        },
        cli: state
            .cli(cfg)
            .map(|c| c.display().to_string())
            .unwrap_or_else(|| "tachyon-cli".into()),
        key: state.api_key(cfg),
    }
}

pub fn agent_list(state: &App) -> Vec<agents::Agent> {
    let cfg = state.store.get();
    let path = state.path_env();
    let t = agent_target(state, &cfg);
    let own = omp_own_profile(&t);
    let omp_dir = state.data_dir.join("agents/omp");
    agents::catalog(&t, (!own).then_some(omp_dir.as_path()), |b| {
        sys::which(b, &path).is_some()
    })
}

/// Make default put tachyon into the user's own omp profile, so the omp
/// entry runs with that profile instead of the app's separate one.
fn omp_own_profile(t: &agents::Target) -> bool {
    connect::status("omp", &config::home(), t, None).connected
}

#[tauri::command]
pub async fn agents_list(state: State<'_, App>) -> Res<Vec<agents::Agent>> {
    Ok(agent_list(&state))
}

#[derive(Serialize)]
pub struct LaunchOutcome {
    pub message: String,
    /// Set when the server was not started by this app: the launch waits
    /// for the user to confirm this text.
    pub confirm: Option<String>,
}

fn foreign_confirm(state: &App, cfg: &Config) -> String {
    format!(
        "The server at {} was not started by Tachyon. The agent will send your prompts and code to it. Open the agent anyway?",
        state.base_url(cfg)
    )
}

/// The folder an agent starts in: the one asked for, else the Agents page's
/// working folder, else home.
fn agent_cwd(cfg: &Config, cwd: Option<String>) -> Res<PathBuf> {
    let cwd = cwd
        .filter(|c| !c.trim().is_empty())
        .or_else(|| Some(cfg.agent_cwd.clone()).filter(|c| !c.trim().is_empty()))
        .map(|c| config::expand_home(c.trim()))
        .unwrap_or_else(config::home);
    if !cwd.is_dir() {
        return Err(format!("{} is not a folder.", cwd.display()));
    }
    Ok(cwd)
}

/// Opens an agent in a terminal. A stopped local server is started first,
/// and the terminal opens once it is ready.
pub fn launch_agent(
    app: &AppHandle,
    id: &str,
    cwd: Option<String>,
    trust_foreign: bool,
) -> Res<LaunchOutcome> {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let done = |message: String| LaunchOutcome {
        message,
        confirm: None,
    };
    if foreign_server(&state, &cfg) && !trust_foreign {
        return Ok(LaunchOutcome {
            message: String::new(),
            confirm: Some(foreign_confirm(&state, &cfg)),
        });
    }
    let agent = agent_list(&state)
        .into_iter()
        .find(|a| a.id == id)
        .ok_or("unknown agent")?;
    let launch = agent
        .launch
        .clone()
        .ok_or("This one is set up in its own settings.")?;
    if !agent.installed {
        return Err(format!(
            "{} is not installed (no `{}` on PATH).",
            agent.name, launch.program
        ));
    }
    if id == "omp" && launch.env.iter().any(|(k, _)| k == "PI_CODING_AGENT_DIR") {
        let omp_dir = state.data_dir.join("agents/omp");
        agents::omp_profile(&omp_dir, &agent_target(&state, &cfg))
            .map_err(|e| format!("cannot write the omp profile: {e}"))?;
        agents::hide_builtin_providers(&omp_dir);
    }
    let cwd = agent_cwd(&cfg, cwd)?;
    let scripts = state.data_dir.join("launch");
    let path = state.path_env();
    let remote = !remote_base(&cfg.remote_url).is_empty();
    match state.server.phase() {
        Phase::Ready | Phase::External => {
            let term =
                agents::open_in_terminal(&scripts, id, &cwd, &launch, Some(&path), &cfg.terminal)?;
            Ok(done(format!("{} opened in {term}.", agent.name)))
        }
        _ if remote => Err("The remote server does not answer.".into()),
        phase => {
            if phase != Phase::Starting {
                let out = start_server_quiet(&state, false)?;
                if !out.started {
                    // A page with no way to answer "Start anyway?": the
                    // notice carries that choice instead.
                    state.notify("warn", out.warnings.join(" "), Some("start-force"));
                    return Err(format!(
                        "{} Start the server from the window first.",
                        out.warnings.join(" ")
                    ));
                }
            }
            let app = app.clone();
            let name = agent.name;
            let id = id.to_string();
            let terminal = cfg.terminal.clone();
            std::thread::spawn(move || {
                let state = app.state::<App>();
                let deadline = Instant::now() + Duration::from_secs(900);
                while Instant::now() < deadline {
                    match state.server.phase() {
                        Phase::Ready => {
                            if let Err(e) = agents::open_in_terminal(
                                &scripts,
                                &id,
                                &cwd,
                                &launch,
                                Some(&path),
                                &terminal,
                            ) {
                                state.notify("error", e, None);
                            }
                            return;
                        }
                        Phase::Starting => std::thread::sleep(Duration::from_millis(300)),
                        _ => {
                            state.notify(
                                "error",
                                format!("The server stopped before {name} could start."),
                                None,
                            );
                            return;
                        }
                    }
                }
            });
            Ok(done(format!(
                "Starting the server; {} opens when the model is loaded.",
                agent.name
            )))
        }
    }
}

/// `tachyon-desktop agents`: the ACP agents that run on this server, for any
/// ACP host. Writes the omp profile the omp entry points to and a launcher
/// script per agent for hosts that cannot set its environment. Like a launch, it
/// asks before it points agents at a server this app did not start.
pub fn agent_descriptors(state: &App, trust_foreign: bool) -> Result<serde_json::Value, String> {
    let cfg = state.store.get();
    if foreign_server(state, &cfg) && !trust_foreign {
        return Err(format!(
            "The server at {} was not started by Tachyon: an agent would send your prompts and code to it. Run `agents --trust-foreign` to list the agents anyway.",
            state.base_url(&cfg)
        ));
    }
    let t = agent_target(state, &cfg);
    let omp_dir = state.data_dir.join("agents/omp");
    let found = acp_found(&state.path_env());
    if found.omp.is_some() {
        agents::omp_profile(&omp_dir, &t)
            .map_err(|e| format!("cannot write the omp profile: {e}"))?;
        agents::hide_builtin_providers(&omp_dir);
    }
    let mut doc = acp::document(&t, &omp_dir, &found);
    acp::write_launchers(&state.data_dir.join("agents/acp"), &mut doc)
        .map_err(|e| format!("cannot write the agent launchers: {e}"))?;
    Ok(doc)
}

fn acp_found(path: &str) -> acp::Found {
    acp::Found {
        omp: sys::which("omp", path),
        claude_acp: sys::which("claude-agent-acp", path),
        tern_claude: tern::dir().and_then(|d| tern::claude_adapter(&d)),
        node: sys::which("node", path),
    }
}

/// The agents the Agent page and Tachy can run, and why others cannot: the
/// ACP agents found here, then the built-in one, which needs nothing
/// installed. Writes nothing; opening one writes its profile.
pub(crate) fn acp_kinds(state: &App) -> serde_json::Value {
    let cfg = state.store.get();
    let t = agent_target(state, &cfg);
    let found = acp_found(&state.path_env());
    let doc = acp::document(&t, &state.data_dir.join("agents/omp"), &found);
    let agents: Vec<serde_json::Value> = doc["agents"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|a| serde_json::json!({ "id": a["id"], "name": a["name"] }))
        .chain([crate::builtin_agent::kind()])
        .collect();
    let cwd = agent_cwd(&cfg, None)
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    serde_json::json!({ "agents": agents, "missing": doc["missing"], "cwd": cwd })
}

#[tauri::command]
pub async fn acp_agents(state: State<'_, App>) -> Res<serde_json::Value> {
    Ok(acp_kinds(&state))
}

#[derive(Serialize)]
pub struct AcpOpened {
    /// The session, once its agent runs.
    pub(crate) key: Option<u32>,
    /// As for [`LaunchOutcome::confirm`]: nothing started.
    pub(crate) confirm: Option<String>,
    /// The agent's `agentInfo` and the session it opened.
    info: serde_json::Value,
    cwd: String,
}

/// Starts ACP agent `agent` (an id from [`acp_kinds`]) in `cwd`, after a
/// stopped local server has loaded the model, and opens a session. Its events
/// are read with [`acp_events`].
async fn acp_start(
    app: &AppHandle,
    agent: &str,
    cwd: Option<String>,
    trust_foreign: bool,
) -> Res<AcpOpened> {
    if agent == crate::builtin_agent::ID {
        let cwd = agent_cwd(&app.state::<App>().store.get(), cwd)?;
        let dir = cwd.display().to_string();
        let o = crate::builtin_agent::open(app, Some(&dir), false).await?;
        return Ok(AcpOpened {
            key: o["key"].as_u64().map(|k| k as u32),
            confirm: None,
            info: o["info"].clone(),
            cwd: dir,
        });
    }
    acp_start_with(app, agent, cwd, trust_foreign, Vec::new()).await
}

/// As [`acp_start`], with MCP servers `more` beside the agent's own.
pub(crate) async fn acp_start_with(
    app: &AppHandle,
    agent: &str,
    cwd: Option<String>,
    trust_foreign: bool,
    more: Vec<serde_json::Value>,
) -> Res<AcpOpened> {
    let state = app.state::<App>();
    let cfg = state.store.get();
    if foreign_server(&state, &cfg) && !trust_foreign {
        return Ok(AcpOpened {
            key: None,
            confirm: Some(foreign_confirm(&state, &cfg)),
            info: serde_json::Value::Null,
            cwd: String::new(),
        });
    }
    let cwd = agent_cwd(&cfg, cwd)?;
    wait_for_server(&state, &cfg).await?;
    let doc = agent_descriptors(&state, true)?;
    let entry = doc["agents"]
        .as_array()
        .and_then(|a| a.iter().find(|x| x["id"] == agent))
        .cloned()
        .ok_or_else(|| {
            let missing: Vec<&str> = doc["missing"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|m| m.as_str())
                .collect();
            format!("{agent} cannot run here. {}", missing.join(" "))
        })?;
    let strings = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| a.as_str().map(String::from))
            .collect()
    };
    let spec = crate::acp_host::Spec {
        program: entry["command"].as_str().unwrap_or_default().to_string(),
        args: strings(&entry["args"]),
        env: entry["env"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect(),
        cwd: cwd.clone(),
        path: state.path_env(),
        mcp: entry["mcpServers"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .chain(more)
            .collect(),
    };
    let meta = serde_json::json!({
        "agent": agent,
        "name": entry["name"],
        "cwd": cwd.display().to_string(),
        "title": "",
    });
    let handle = app.clone();
    let (key, info) = tauri::async_runtime::spawn_blocking(move || {
        handle.state::<crate::acp_host::Host>().start(&spec, meta)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(AcpOpened {
        key: Some(key),
        confirm: None,
        info,
        cwd: cwd.display().to_string(),
    })
}

#[tauri::command]
pub async fn acp_open(
    app: AppHandle,
    agent: String,
    cwd: Option<String>,
    trust_foreign: Option<bool>,
) -> Res<AcpOpened> {
    acp_start(&app, &agent, cwd, trust_foreign.unwrap_or(false)).await
}

/// How long a read of a session's events waits for one: short enough for a
/// phone's connection and proxies, long enough to be cheap.
const EVENTS_WAIT: Duration = Duration::from_secs(25);

/// Events of session `key` from number `after` on ([`crate::acp_host`]).
#[tauri::command]
pub async fn acp_events(app: AppHandle, key: u32, after: u64) -> Res<serde_json::Value> {
    crate::builtin_agent::wait(&app, key, after, EVENTS_WAIT).await
}

/// Every open agent session, whoever started it.
#[tauri::command]
pub async fn acp_sessions(app: AppHandle) -> Res<Vec<serde_json::Value>> {
    Ok(crate::builtin_agent::list(&app))
}

/// Starts a stopped local server for an agent and waits until it is ready.
async fn wait_for_server(state: &App, cfg: &Config) -> Res<()> {
    let remote = !remote_base(&cfg.remote_url).is_empty();
    match state.server.phase() {
        Phase::Ready | Phase::External => return Ok(()),
        _ if remote => return Err("The remote server does not answer.".into()),
        Phase::Starting => {}
        _ => {
            let out = start_server_quiet(state, false)?;
            if !out.started {
                state.notify("warn", out.warnings.join(" "), Some("start-force"));
                return Err(format!(
                    "{} Start the server from the window first.",
                    out.warnings.join(" ")
                ));
            }
        }
    }
    let deadline = Instant::now() + Duration::from_secs(900);
    while Instant::now() < deadline {
        match state.server.phase() {
            Phase::Ready => return Ok(()),
            Phase::Starting => tokio::time::sleep(Duration::from_millis(300)).await,
            _ => return Err("The server stopped before the agent could start.".into()),
        }
    }
    Err("The model did not load in 15 minutes.".into())
}

#[tauri::command]
pub async fn acp_prompt(app: AppHandle, key: u32, text: String) -> Res<()> {
    crate::builtin_agent::prompt(&app, key, &text)
}

#[tauri::command]
pub async fn acp_answer(
    app: AppHandle,
    key: u32,
    id: serde_json::Value,
    option: Option<String>,
) -> Res<()> {
    crate::builtin_agent::answer(&app, key, &id, option.as_deref())
}

#[tauri::command]
pub async fn acp_cancel(app: AppHandle, key: u32) -> Res<()> {
    crate::builtin_agent::cancel(&app, key)
}

async fn acp_set(
    app: AppHandle,
    key: u32,
    option: String,
    value: String,
) -> Res<serde_json::Value> {
    tauri::async_runtime::spawn_blocking(move || {
        crate::builtin_agent::set_option(&app, key, &option, &value)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn acp_option(
    app: AppHandle,
    key: u32,
    option: String,
    value: String,
) -> Res<serde_json::Value> {
    acp_set(app, key, option, value).await
}

#[tauri::command]
pub async fn acp_close(app: AppHandle, key: u32) -> Res<()> {
    crate::builtin_agent::close(&app, key);
    Ok(())
}

/// The folder a remote `/agent/open` may run in: the Agents page's working
/// folder (home when unset), and nothing outside it. A caller's folder is
/// honored only when it resolves inside that one; a request for a folder
/// outside is refused rather than silently replaced, so the phone shows the
/// folder that is allowed.
fn remote_agent_cwd(state: &App, asked: Option<String>) -> Res<PathBuf> {
    let cfg = state.store.get();
    let root = if cfg.agent_cwd.trim().is_empty() {
        config::home()
    } else {
        config::expand_home(cfg.agent_cwd.trim())
    };
    let root = root.canonicalize().map_err(|e| {
        format!(
            "The Agents working folder {} cannot be opened: {e}",
            root.display()
        )
    })?;
    let asked = asked.unwrap_or_default();
    let asked = asked.trim();
    let dir = match asked {
        "" => root.clone(),
        _ if asked.starts_with('~') || Path::new(asked).is_absolute() => config::expand_home(asked),
        _ => root.join(asked),
    };
    let dir = dir
        .canonicalize()
        .map_err(|e| format!("{} is not a folder: {e}", dir.display()))?;
    if !dir.starts_with(&root) {
        return Err(format!(
            "A remote agent may only run inside {}.",
            root.display()
        ));
    }
    Ok(dir)
}

/// `/agent/...` through the network share: the Agent page's commands, for
/// the phone app and the phone page. The gate lets in only the agent token,
/// and only while coding agents are shared ([`crate::gate::Access::agents`]).
/// Answers a status and a JSON body; errors are `{"error": {"message"}}` as
/// the server's own.
pub async fn agent_http(
    app: AppHandle,
    method: &str,
    path: &str,
    body: &[u8],
) -> (u16, serde_json::Value) {
    use serde_json::json;
    let fail = |status: u16, m: &str| {
        (
            status,
            json!({ "error": { "type": "agent_error", "message": m } }),
        )
    };
    let cfg = app.state::<App>().store.get();
    if !cfg.share_agents {
        return fail(
            403,
            "Coding agents are not shared from this computer. Turn them on under Share on the network.",
        );
    }
    if cfg.agent_token.is_empty() {
        return fail(
            403,
            "No agent token is set. Turn coding agents off and on again in Tachyon to make one.",
        );
    }
    let (route, query) = path.split_once('?').unwrap_or((path, ""));
    let arg = |k: &str| {
        query
            .split('&')
            .filter_map(|kv| kv.split_once('='))
            .find(|(a, _)| *a == k)
            .map(|(_, v)| v.to_string())
    };
    let b: serde_json::Value = serde_json::from_slice(body).unwrap_or(json!({}));
    let key = b["key"]
        .as_u64()
        .or_else(|| arg("key").and_then(|k| k.parse().ok()))
        .unwrap_or(0) as u32;
    let text = |k: &str| b[k].as_str().map(String::from);
    use crate::builtin_agent as agent;
    let done = |r: Res<()>| r.map(|_| json!({}));
    let r: Res<serde_json::Value> = match (method, route) {
        ("GET", "/agent/agents") => Ok(acp_kinds(&app.state::<App>())),
        ("GET", "/agent/sessions") => Ok(json!(agent::list(&app))),
        ("GET", "/agent/events") => {
            let after = arg("after").and_then(|a| a.parse().ok()).unwrap_or(0);
            agent::wait(&app, key, after, EVENTS_WAIT).await
        }
        ("POST", "/agent/open") => {
            let agent = text("agent").unwrap_or_default();
            // The phone chooses neither the folder freely nor the trust of a
            // server this app did not start: a remote launch stays inside
            // the Agents working folder and asks before using a foreign one.
            let cwd = remote_agent_cwd(&app.state::<App>(), text("cwd"));
            match cwd {
                Ok(dir) => acp_start(&app, &agent, Some(dir.display().to_string()), false)
                    .await
                    .and_then(|o| serde_json::to_value(o).map_err(|e| e.to_string())),
                Err(e) => Err(e),
            }
        }
        ("POST", "/agent/prompt") => {
            done(agent::prompt(&app, key, &text("text").unwrap_or_default()))
        }
        ("POST", "/agent/answer") => done(agent::answer(&app, key, &b["id"], b["option"].as_str())),
        ("POST", "/agent/cancel") => done(agent::cancel(&app, key)),
        ("POST", "/agent/option") => {
            let (o, v) = (
                text("option").unwrap_or_default(),
                text("value").unwrap_or_default(),
            );
            acp_set(app.clone(), key, o, v).await
        }
        ("POST", "/agent/close") => {
            agent::close(&app, key);
            Ok(json!({}))
        }
        _ => return fail(404, "No such agent request."),
    };
    match r {
        Ok(v) => (200, v),
        Err(e) => fail(400, &e),
    }
}

#[derive(Serialize)]
pub struct TernView {
    #[serde(flatten)]
    state: tern::State,
    /// The `agents.custom` entries, for adding them by hand.
    snippet: String,
}

fn tern_plan(state: &App) -> (Option<PathBuf>, Vec<serde_json::Value>, Vec<String>) {
    let cfg = state.store.get();
    let path = state.path_env();
    let tools = tern::Tools {
        omp: sys::which("omp", &path),
        node: sys::which("node", &path),
    };
    let dir = tern::dir();
    let (want, missing) = match &dir {
        Some(d) => tern::entries(
            d,
            &agent_target(state, &cfg),
            &state.data_dir.join("agents/omp"),
            &tools,
        ),
        None => (vec![], vec![]),
    };
    (dir, want, missing)
}

#[tauri::command]
pub async fn tern_state(state: State<'_, App>) -> Res<TernView> {
    let (dir, want, missing) = tern_plan(&state);
    let snippet =
        serde_json::to_string_pretty(&serde_json::json!({ "agents": { "custom": want } })).unwrap();
    Ok(TernView {
        state: tern::state(dir.as_deref(), &want, missing),
        snippet,
    })
}

/// Adds the tachyon agents to Tern's settings, or removes them.
#[tauri::command]
pub async fn tern_apply(state: State<'_, App>, remove: bool) -> Res<String> {
    let (dir, want, _) = tern_plan(&state);
    let dir = dir.ok_or("Tern's settings folder was not found. Open Tern once, then try again.")?;
    if remove {
        tern::apply(&dir, &[])?;
        return Ok("Removed the tachyon agents from Tern.".into());
    }
    if want.is_empty() {
        return Err("Nothing to add: neither omp nor Tern's Claude Code adapter was found.".into());
    }
    let cfg = state.store.get();
    let omp_dir = state.data_dir.join("agents/omp");
    agents::omp_profile(&omp_dir, &agent_target(&state, &cfg))
        .map_err(|e| format!("cannot write the omp profile: {e}"))?;
    agents::hide_builtin_providers(&omp_dir);
    tern::apply(&dir, &want)?;
    let names: Vec<&str> = want.iter().filter_map(|a| a["name"].as_str()).collect();
    Ok(format!(
        "Added {} to Tern. Pick it in a new agent chat there.",
        names.join(" and ")
    ))
}

#[tauri::command]
pub async fn agent_launch(
    app: AppHandle,
    id: String,
    cwd: Option<String>,
    trust_foreign: Option<bool>,
) -> Res<LaunchOutcome> {
    launch_agent(&app, &id, cwd, trust_foreign.unwrap_or(false))
}

/// The terminals the Agents page offers, and the one automatic picks.
#[tauri::command]
pub async fn terminals(state: State<'_, App>) -> Res<terminal::Choices> {
    Ok(terminal::choices(&state.path_env()))
}

#[tauri::command]
pub async fn connect_list(state: State<'_, App>) -> Res<Vec<connect::Status>> {
    let cfg = state.store.get();
    let t = agent_target(&state, &cfg);
    Ok(connect::AGENTS
        .iter()
        .map(|id| connect::status(id, &config::home(), &t, cfg.connected.get(*id)))
        .collect())
}

/// Makes an agent use this server by default (`on`), or puts its config back.
#[tauri::command]
pub async fn agent_connect(state: State<'_, App>, id: String, on: bool) -> Res<String> {
    let cfg = state.store.get();
    if !connect::AGENTS.contains(&id.as_str()) {
        return Err("This agent cannot be connected permanently.".into());
    }
    if on && foreign_server(&state, &cfg) {
        return Err("The running server was not started by Tachyon; start your own before making it the default.".into());
    }
    let home = config::home();
    let record = cfg.connected.get(&id).cloned();
    if on {
        let rec = connect::connect(&id, &home, &agent_target(&state, &cfg), record.as_ref())?;
        state
            .store
            .update(|c| c.connected.insert(id.clone(), rec))?;
        Ok(format!(
            "{} now uses tachyon by default. Disconnect puts its config back.",
            connect_name(&id)
        ))
    } else {
        connect::disconnect(&id, &home, record.as_ref())?;
        state.store.update(|c| c.connected.remove(&id))?;
        Ok(format!(
            "{} is back on its own settings.",
            connect_name(&id)
        ))
    }
}

fn connect_name(id: &str) -> &'static str {
    match id {
        "claude" => "Claude Code",
        "codex" => "Codex",
        "omp" => "omp",
        _ => "OpenCode",
    }
}

#[tauri::command]
pub async fn storage_get(state: State<'_, App>) -> Res<storage::Storage> {
    Ok(storage::scan(&state.store.get(), &state.data_dir))
}

#[tauri::command]
pub async fn prefix_clear(state: State<'_, App>) -> Res<String> {
    if !matches!(state.server.phase(), Phase::Stopped | Phase::Failed) {
        return Err("Stop the server first: it reads and writes these snapshots.".into());
    }
    let freed = storage::clear_prefix(&storage::prefix_dir(&state.store.get()))?;
    Ok(format!("Freed {}.", hf::gb(freed)))
}

#[tauri::command]
pub async fn pins_clear(state: State<'_, App>) -> Res<String> {
    let freed = storage::clear_pins(&front::pins_dir(&state.data_dir))?;
    Ok(format!("Freed {}.", hf::gb(freed)))
}

#[tauri::command]
pub async fn hub_search(state: State<'_, App>, query: String) -> Res<Vec<hf::Found>> {
    let cfg = state.store.get();
    let q = query.trim();
    hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token())
        .search(if q.is_empty() { "Qwen4" } else { q }, 20)
        .await
}

fn board_machine(state: &App, cfg: &Config) -> crate::board::verdict::Machine {
    let mem_total = state.probe.lock().unwrap().view(None).mem_total;
    crate::board::verdict::Machine::of(&cfg.profile(), mem_total, hf::free_space(&cfg.models_dir()))
}

/// Open-weight models ranked by public benchmarks, cached for a day, each
/// with what it does on this computer (see `verdict`), and the models no
/// engine of this build serves grouped by architecture.
#[tauri::command]
pub async fn board_get(state: State<'_, App>, refresh: bool) -> Res<crate::board::verdict::View> {
    let cfg = state.store.get();
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    let mut board = crate::board::load(&state.data_dir.join("board.json"), refresh, &hub).await;
    crate::board::apply_quants(&mut board.models);
    Ok(crate::board::verdict::view(
        board,
        board_machine(&state, &cfg),
    ))
}

/// One row of the board with the quantized builds of its repo looked up on
/// Hugging Face: the 4-bit MLX repo tachyon would download, with its size,
/// and a 4-bit GGUF for the phone. The verdict counts the real size. The
/// page asks for a row when it first shows a model tachyon serves.
#[tauri::command]
pub async fn board_quants(state: State<'_, App>, repo: String) -> Res<crate::board::verdict::Row> {
    let cfg = state.store.get();
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    let model = crate::board::quants_row(&state.data_dir.join("board.json"), &hub, &repo).await?;
    Ok(crate::board::verdict::row(
        model,
        &board_machine(&state, &cfg),
    ))
}

#[derive(Serialize)]
pub struct Probe {
    repo: String,
    architectures: Vec<String>,
    supported: bool,
    /// Quantization bits and group size from config.json; the fast kernels
    /// cover 4-bit, group 64.
    bits: Option<u64>,
    group_size: Option<u64>,
    bytes: u64,
    fit: &'static str,
    mem_total: u64,
    added: bool,
}

/// Size and architecture of a repo, and whether it fits this computer.
#[tauri::command]
pub async fn hub_probe(state: State<'_, App>, repo: String) -> Res<Probe> {
    let cfg = state.store.get();
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    let (files, conf) = tokio::join!(hub.list(&repo, "main"), hub.config(&repo, "main"));
    let bytes: u64 = files?
        .iter()
        .filter(|f| f.path.ends_with(".safetensors"))
        .map(|f| f.size)
        .sum();
    let conf = conf.ok();
    let quant = conf.as_ref().map(|c| &c["quantization"]);
    let bits = quant.and_then(|q| q["bits"].as_u64());
    let group_size = quant.and_then(|q| q["group_size"].as_u64());
    let architectures: Vec<String> = conf
        .iter()
        .flat_map(catalog::architecture::names)
        .map(String::from)
        .collect();
    let mem_total = state.probe.lock().unwrap().view(None).mem_total;
    Ok(Probe {
        supported: catalog::family(&architectures, &catalog::supported(&cfg.profile())).is_some(),
        bits,
        group_size,
        fit: catalog::fit(settings::DEFAULT_BACKEND, bytes, mem_total),
        added: catalog::all(&cfg).iter().any(|e| e.repo == repo),
        repo,
        architectures,
        bytes,
        mem_total,
    })
}

#[derive(Serialize)]
pub struct ShareView {
    on: bool,
    running: bool,
    port: u16,
    token: String,
    url: Option<String>,
    /// What a phone opens: the phone page with the token in the fragment.
    phone_url: Option<String>,
    qr: String,
    error: Option<String>,
    remote: bool,
    /// Coding agents are shared for `agent_token`; `token` alone cannot use
    /// `/agent/...`.
    agents: bool,
    /// The token that runs coding agents: separate from `token`, and not in
    /// the phone link or QR code. Empty while coding agents are off.
    agent_token: String,
}

#[tauri::command]
pub async fn share_get(state: State<'_, App>) -> Res<ShareView> {
    let cfg = state.store.get();
    let url = share_url(cfg.share_port);
    let phone_url =
        share::phone_url(cfg.share_port, &cfg.share_token).filter(|_| !cfg.share_token.is_empty());
    let running = state.share.lock().unwrap().is_some();
    let error = state.share_error.lock().unwrap().clone();
    Ok(ShareView {
        on: cfg.share,
        running,
        port: cfg.share_port,
        token: cfg.share_token.clone(),
        qr: phone_url
            .as_deref()
            .filter(|_| cfg.share)
            .map(share::qr_svg)
            .unwrap_or_default(),
        phone_url,
        url,
        error,
        remote: !remote_base(&cfg.remote_url).is_empty(),
        agents: cfg.share_agents,
        agent_token: if cfg.share_agents {
            cfg.agent_token.clone()
        } else {
            String::new()
        },
    })
}

#[tauri::command]
pub async fn share_set(
    app: AppHandle,
    state: State<'_, App>,
    on: bool,
    port: u16,
    new_token: bool,
    agents: Option<bool>,
) -> Res<()> {
    if port < 1024 {
        return Err("Use a port from 1024 up.".into());
    }
    let cfg = state.store.get();
    if on && settings::addr(&cfg.profile()).ends_with(&format!(":{port}")) {
        return Err(format!(
            "The server itself listens on port {port}; pick another one."
        ));
    }
    state.store.update(|c| {
        c.share = on;
        c.share_port = port;
        if new_token {
            c.share_token = config::random_token();
            // Revoking the share access revokes agent access with it, so a
            // phone that had the old agent token cannot keep starting agents.
            c.agent_token = config::random_token();
        } else if c.share_token.is_empty() {
            c.share_token = config::random_token();
        }
        if let Some(a) = agents {
            c.share_agents = a;
            if a && c.agent_token.is_empty() {
                c.agent_token = config::random_token();
            }
        }
    })?;
    reconcile_share(&app);
    Ok(())
}

#[tauri::command]
pub async fn clients_get(state: State<'_, App>) -> Res<Vec<front::ClientView>> {
    Ok(front::list(&state))
}

#[tauri::command]
pub async fn client_add(
    app: AppHandle,
    state: State<'_, App>,
    name: String,
) -> Res<config::ClientToken> {
    let c = front::add(&state, &name)?;
    front::reconcile(&app);
    reconcile_share(&app);
    Ok(c)
}

#[tauri::command]
pub async fn client_remove(app: AppHandle, state: State<'_, App>, name: String) -> Res<()> {
    front::remove(&state, &name)?;
    front::reconcile(&app);
    reconcile_share(&app);
    Ok(())
}

#[tauri::command]
pub async fn client_pin(state: State<'_, App>, name: String, on: bool) -> Res<()> {
    front::pin(&state, &name, on)
}

#[tauri::command]
pub async fn share_discover(state: State<'_, App>) -> Res<Vec<share::Found>> {
    let own = state
        .share
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|r| r.announced().map(String::from));
    tauri::async_runtime::spawn_blocking(move || {
        share::discover(Duration::from_millis(2500), own.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Starts, restarts or stops sharing to match the preferences and the
/// server's address.
pub fn reconcile_share(app: &AppHandle) {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let model = settings::model_id(&cfg.profile());
    let want =
        (cfg.share && remote_base(&cfg.remote_url).is_empty() && !cfg.share_token.is_empty())
            .then(|| format!("{}|{}", cfg.share_port, model));
    let mut cur = state.share.lock().unwrap();
    if cur.as_ref().map(|r| &r.key) == want.as_ref() {
        if let Some(r) = cur.as_ref() {
            r.set_access(front::access(&cfg, false));
        }
        return;
    }
    if let Some(r) = cur.take() {
        r.stop();
    }
    *state.share_error.lock().unwrap() = None;
    if let Some(key) = want {
        let up = Arc::new(front::Upstream { app: app.clone() });
        match share::start(
            key,
            cfg.share_port,
            front::access(&cfg, false),
            up,
            &model,
            true,
        ) {
            Ok(r) => *cur = Some(r),
            Err(e) => *state.share_error.lock().unwrap() = Some(e),
        }
    }
}

#[tauri::command]
pub async fn update_check(app: AppHandle, state: State<'_, App>) -> Res<update::Update> {
    let u = update::check(&app).await;
    *state.update.lock().unwrap() = Some(u.clone());
    Ok(u)
}

#[tauri::command]
pub async fn history_get(state: State<'_, App>) -> Res<Vec<watch::Sample>> {
    Ok(state.history.lock().unwrap().all())
}

#[tauri::command]
pub async fn reveal(path: String) -> Res<()> {
    sys::reveal(&config::expand_home(&path))
}

#[tauri::command]
pub async fn open_url(url: String) -> Res<()> {
    if !url.starts_with("https://") {
        return Err("only https links open".into());
    }
    let mut cmd = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(windows) {
        let mut c = std::process::Command::new("cmd");
        c.args(["/C", "start", ""]);
        c
    } else {
        std::process::Command::new("xdg-open")
    };
    cmd.arg(&url).spawn().map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn quit(app: AppHandle) -> Res<()> {
    crate::request_quit(&app);
    Ok(())
}

/// Polls the server: readiness while loading, metrics while ready, and
/// whether something else already answers at the configured address.
/// Address and API key for the server's own endpoints: the loopback port of a
/// server this app runs, else the profile's address.
fn server_endpoint(state: &App, cfg: &Config) -> (String, String) {
    let base = if state.server.owns_process() {
        state.server.view().base_url
    } else {
        state.base_url(cfg)
    };
    (base, state.api_key(cfg))
}

/// Reads the server's `/metrics`, and `/nice` while it backs off, into the
/// server state.
async fn read_metrics(state: &App, http: &reqwest::Client, base: &str, key: &str) {
    let get = |path: &str| http.get(format!("{base}{path}")).bearer_auth(key).send();
    let Ok(r) = get("/metrics").await else { return };
    let Ok(text) = r.text().await else { return };
    let m = server::parse_metrics(&text);
    state.server.set_clients(server::parse_clients(&text));
    let backing_off = m.get("tachyon_nice_level").is_some_and(|l| *l > 0.0);
    state.server.set_metrics(m);
    let mut reasons = String::new();
    if backing_off
        && let Ok(r) = get("/nice").await
        && let Ok(v) = r.json::<serde_json::Value>().await
    {
        reasons = v["reasons"].as_str().unwrap_or("").to_string();
    }
    state.server.set_nice_reasons(reasons);
}

/// Reads the metrics now instead of waiting for the poll loop's next read
/// (every 2 s), so `tachyon-desktop status` right after a request counts it.
pub async fn refresh_metrics(state: &App) {
    if !matches!(state.server.phase(), Phase::Ready | Phase::External) {
        return;
    }
    let cfg = state.store.get();
    let (base, key) = server_endpoint(state, &cfg);
    let Ok(http) = reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()
    else {
        return;
    };
    read_metrics(state, &http, &base, &key).await;
}

/// The notification a phase change deserves; `announce_ready` says the start
/// was the user's, not the launch preference.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Signal {
    Ready,
    Crash,
}

fn phase_signal(prev: Phase, now: Phase, announce_ready: bool) -> Option<Signal> {
    match now {
        Phase::Failed if prev != Phase::Failed => Some(Signal::Crash),
        Phase::Ready if prev != Phase::Ready && announce_ready => Some(Signal::Ready),
        _ => None,
    }
}

/// Downloads that finished or failed since the previous observation, once
/// each.
#[derive(Default)]
struct DownloadWatch {
    seen: BTreeMap<String, hf::Phase>,
}

impl DownloadWatch {
    fn observe(&mut self, views: &[hf::JobView]) -> Vec<hf::JobView> {
        let mut out = Vec::new();
        for v in views {
            let now = v.phase;
            if self.seen.get(&v.id).copied() != Some(now)
                && matches!(now, hf::Phase::Done | hf::Phase::Failed)
            {
                out.push(v.clone());
            }
            self.seen.insert(v.id.clone(), now);
        }
        out
    }
}

pub async fn poll(app: AppHandle) {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()
        .expect("http client");
    let mut tick: u64 = 0;
    let mut last_phase = Phase::Stopped;
    let mut activity = watch::Activity::new();
    let mut downloads = DownloadWatch::default();
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        tick += 1;
        let state = app.state::<App>();
        if state.quitting.load(Ordering::Relaxed) {
            return;
        }
        let cfg = state.store.get();
        let phase = state.server.phase();
        if phase == Phase::Ready && last_phase != Phase::Ready {
            state.touch();
            if state.server.owns_process() {
                tauri::async_runtime::spawn(front::warm(app.clone()));
            }
        }
        if state.server.take_nice_exit() {
            alert(
                &app,
                "warn",
                "The server gave its memory back: memory ran critically short and nice mode let other apps have it. Start it again once memory frees up.",
                None,
            );
        }
        let announce = if phase == Phase::Ready {
            state.server.take_ready_alert()
        } else {
            false
        };
        match phase_signal(last_phase, phase, announce) {
            Some(Signal::Ready) => {
                let loaded = state
                    .server
                    .view()
                    .load_s
                    .map(|s| format!("; the model loaded in {s:.0} s"))
                    .unwrap_or_default();
                alert(
                    &app,
                    "info",
                    format!(
                        "The server is ready{loaded}. It answers at {}/v1.",
                        state.base_url(&cfg)
                    ),
                    None,
                );
            }
            Some(Signal::Crash) => {
                state.server.take_ready_alert();
                let detail = state.server.view().detail;
                let detail = if detail.is_empty() {
                    "it exited".to_string()
                } else {
                    detail
                };
                alert(
                    &app,
                    "error",
                    format!("The server stopped unexpectedly: {detail}."),
                    None,
                );
            }
            None => {}
        }
        for job in downloads.observe(&state.downloads.views()) {
            match job.phase {
                hf::Phase::Done => alert(
                    &app,
                    "info",
                    format!("Downloaded {}. It is on the Models page.", job.repo),
                    None,
                ),
                hf::Phase::Failed => alert(
                    &app,
                    "error",
                    format!(
                        "The download of {} failed: {}.",
                        job.repo,
                        job.error.as_deref().unwrap_or("unknown error")
                    ),
                    None,
                ),
                _ => {}
            }
        }
        last_phase = phase;
        reconcile_worker_advert(&state);
        if tick.is_multiple_of(2) {
            watch_memory(&app, &state, &cfg, phase);
        }
        if tick % 2 == 1 && phase == Phase::Ready && state.server.owns_process() {
            let v = state.server.view();
            let busy = activity.busy(
                v.pid,
                &v.metrics,
                watch::finished_requests(&state.server.clients()),
            );
            let n = cfg.idle_stop_min;
            let due = {
                let mut last = state.last_activity.lock().unwrap();
                watch::idle_stop_due(&mut last, Instant::now(), busy, n)
            };
            if due {
                state.server.stop();
                let again = if front::door_open(&state) {
                    "The next request starts it again."
                } else {
                    "The chat and agent launches start it again."
                };
                alert(
                    &app,
                    "info",
                    format!(
                        "Stopped the server after {n} min without requests; its memory is free again. {again}"
                    ),
                    None,
                );
            }
        }
        if tick.is_multiple_of(10) {
            let v = state.server.view();
            let sys = state.probe.lock().unwrap().view(v.pid);
            let live = matches!(v.phase, Phase::Ready | Phase::External);
            let tps = v
                .metrics
                .get("tachyon_itl_ms")
                .copied()
                .filter(|i| live && *i > 0.0)
                .map(|i| 1000.0 / i);
            state.history.lock().unwrap().push(watch::Sample {
                t: watch::unix_now(),
                tps,
                rss: sys.server_rss,
                swap: sys.swap_used,
                used: sys.mem_total.saturating_sub(sys.mem_available),
            });
        }
        if tick.is_multiple_of(5) {
            reconcile_share(&app);
            front::reconcile(&app);
        }
        if cfg.update_check
            && update::repo().is_some()
            && (tick == 20 || tick.is_multiple_of(86_400))
        {
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                let u = update::check(&app).await;
                let prev = app.state::<App>().update.lock().unwrap().replace(u.clone());
                if u.newer && prev.and_then(|p| p.latest) != u.latest {
                    alert(&app, "info", u.message.clone(), Some("update"));
                }
            });
        }
        let owned = state.server.owns_process();
        let (base, key) = server_endpoint(&state, &cfg);
        let get = |path: &str| http.get(format!("{base}{path}")).bearer_auth(&key).send();
        match phase {
            Phase::Starting => {
                let generation = state.server.generation();
                if let Ok(r) = get("/ready").await
                    && r.status().is_success()
                {
                    state.server.mark_ready(generation);
                }
            }
            Phase::Ready | Phase::External if tick.is_multiple_of(2) => {
                read_metrics(&state, &http, &base, &key).await;
                if phase == Phase::External {
                    let alive = get("/health").await.is_ok_and(|r| r.status().is_success());
                    state.server.set_external(alive.then(|| base.clone()));
                }
            }
            // Behind the front door the profile's address is this app's own.
            Phase::Stopped | Phase::Failed
                if !owned && tick.is_multiple_of(3) && !front::door_open(&state) =>
            {
                if let Ok(r) = get("/health").await
                    && r.status().is_success()
                {
                    state.server.set_external(Some(base.clone()));
                }
            }
            _ => {}
        }
    }
}

fn watch_memory(app: &AppHandle, state: &App, cfg: &Config, phase: Phase) {
    let live = matches!(phase, Phase::Starting | Phase::Ready | Phase::External);
    if !live || cfg.memory_guard == "off" {
        state.guard.lock().unwrap().reset();
        return;
    }
    let sys = state.probe.lock().unwrap().view(None);
    let (rose, grew) = {
        let mut g = state.guard.lock().unwrap();
        let rose = g.observe(
            Instant::now(),
            sys.swap_used,
            sys.mem_available,
            sys.mem_total,
        );
        (rose, hf::gb(g.growth()))
    };
    let owned = state.server.owns_process();
    // In nice mode the server sheds and, at worst, exits by itself.
    let nice = settings::switch_on(&cfg.profile(), "--nice");
    // Only mlx holds the weights in memory a budget can bound; the cpu
    // backend's mapped checkpoint is page cache, never swapped out.
    let budget = settings::backend(&cfg.profile()) == "mlx";
    match rose {
        Some(watch::Level::Critical) if cfg.memory_guard == "stop" && owned && !nice => {
            state.server.stop();
            alert(
                app,
                "error",
                format!(
                    "Stopped the server: swap grew {grew} in a minute and the computer was about to stall.{}",
                    if budget {
                        " Set a memory budget in Server settings before starting it again."
                    } else {
                        " Close other apps before starting it again."
                    }
                ),
                None,
            );
        }
        Some(watch::Level::Critical) => alert(
            app,
            "error",
            format!(
                "Swap grew {grew} in a minute. Stop the server or close other apps now, or the computer may stall."
            ),
            owned.then_some("stop-server"),
        ),
        Some(watch::Level::Warn) => alert(
            app,
            "warn",
            format!(
                "Swap grew {grew} in a minute while the server runs. Close other apps{}.",
                if budget {
                    " or set a memory budget"
                } else {
                    ""
                }
            ),
            None,
        ),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remote_agent_stays_inside_the_working_folder() {
        let dir = std::env::temp_dir().join(format!("tachyon-agent-cwd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let root = dir.join("work");
        let inside = root.join("sub");
        let outside = dir.join("else");
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let state = App::new(dir.clone(), dir.clone());
        state
            .store
            .update(|c| c.agent_cwd = root.display().to_string())
            .unwrap();
        let real = |p: &Path| p.canonicalize().unwrap();

        // No folder asked for: the working folder itself.
        assert_eq!(remote_agent_cwd(&state, None).unwrap(), real(&root));
        // A folder inside it, absolute or relative to it.
        assert_eq!(
            remote_agent_cwd(&state, Some(inside.display().to_string())).unwrap(),
            real(&inside)
        );
        assert_eq!(
            remote_agent_cwd(&state, Some("sub".into())).unwrap(),
            real(&inside)
        );
        // A folder outside it is refused, not quietly replaced.
        let why = remote_agent_cwd(&state, Some(outside.display().to_string())).unwrap_err();
        assert!(why.contains("only run inside"), "{why}");
        // `..` cannot walk out of the root.
        let escape = root.join("..").join("else").display().to_string();
        assert!(remote_agent_cwd(&state, Some(escape)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remote_base_normalizes() {
        assert_eq!(remote_base(""), "");
        assert_eq!(remote_base("mac.local:9000"), "http://mac.local:9000");
        assert_eq!(
            remote_base("http://mac.local:9000/v1/"),
            "http://mac.local:9000"
        );
        assert_eq!(remote_base("https://x.example"), "https://x.example");
    }

    #[test]
    fn a_plan_on_stdout_is_read_and_a_silent_child_is_a_reason() {
        let ok = plan_from_output(
            br#"{"schema":1,"fits":true,"summary":"memory plan: fits"}"#,
            "",
        );
        assert!(ok.expect("plan").fits);
        // `plan` prints `fits: false` for an error too, with the reason.
        let err = plan_from_output(br#"{"fits":false,"summary":"x","failure":"no config"}"#, "")
            .expect("plan");
        assert_eq!(err.failure.as_deref(), Some("no config"));
        // A child that printed nothing (crashed, wrong binary): the stderr tail.
        let why = plan_from_output(b"", "warming up\ntachyon: panicked\n\n").unwrap_err();
        assert!(why.contains("printed no plan: tachyon: panicked"), "{why}");
        assert!(plan_from_output(b"", "").unwrap_err().ends_with("no plan"));
    }

    #[test]
    fn a_plan_too_old_to_run_is_named_with_the_way_out() {
        let cli = Path::new("/opt/engines/tachyon-cli");
        let why = plan_from_output(
            b"",
            "usage: tachyon-cli [probe|serve|report|worker|mesh-ping|ablate|mcp|knobs] (got plan)\n",
        )
        .unwrap_err();
        let note = plan_note(cli, &why);
        assert!(note.contains("/opt/engines/tachyon-cli"), "{note}");
        assert!(note.contains("older"), "{note}");
        assert!(
            note.contains("cargo build --release -p tachyon-cli"),
            "{note}"
        );
    }

    #[test]
    fn a_plan_that_crashed_keeps_the_reason_and_starts_without_it() {
        let why = plan_from_output(b"", "warming up\ntachyon: panicked\n\n").unwrap_err();
        let note = plan_note(Path::new("/opt/engines/tachyon-cli"), &why);
        assert!(note.contains("tachyon: panicked"), "{note}");
        assert!(note.contains("Starting without it"), "{note}");
        assert!(!note.contains("older"), "{note}");
    }

    #[test]
    #[cfg(unix)]
    fn a_plan_that_hangs_is_killed_with_a_reason() {
        // A stand-in CLI: `plan` is the first argument; the child ignores it.
        let dir = std::env::temp_dir().join(format!("tachyon-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cli = dir.join("tachyon-cli");
        std::fs::write(&cli, "#!/bin/sh\nsleep 5\n").unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let why = memory_plan_within(
            &cli,
            &[],
            Path::new("/nonexistent"),
            Duration::from_millis(200),
        )
        .unwrap_err();
        assert!(why.contains("did not finish in 200ms"), "{why}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn job(phase: hf::Phase, error: Option<&str>) -> hf::JobView {
        hf::JobView {
            id: "m".into(),
            repo: "org/model".into(),
            phase,
            error: error.map(str::to_string),
            current: String::new(),
            total: 10,
            done: 10,
            files_total: 2,
            files_done: 2,
            bps: 0.0,
            eta_s: None,
        }
    }

    #[test]
    fn a_download_is_announced_once_when_it_finishes_or_fails() {
        let mut watch = DownloadWatch::default();
        assert!(
            watch
                .observe(&[job(hf::Phase::Downloading, None)])
                .is_empty()
        );
        assert_eq!(watch.observe(&[job(hf::Phase::Done, None)]).len(), 1);
        assert!(watch.observe(&[job(hf::Phase::Done, None)]).is_empty());
        assert!(watch.observe(&[job(hf::Phase::Cancelled, None)]).is_empty());

        // Started and finished between two polls: still announced.
        let mut watch = DownloadWatch::default();
        assert_eq!(watch.observe(&[job(hf::Phase::Done, None)]).len(), 1);

        let mut watch = DownloadWatch::default();
        assert!(
            watch
                .observe(&[job(hf::Phase::Downloading, None)])
                .is_empty()
        );
        let failed = watch.observe(&[job(hf::Phase::Failed, Some("HTTP 404"))]);
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].error.as_deref(), Some("HTTP 404"));
    }

    #[test]
    fn only_a_user_start_ready_or_a_crash_raises_a_signal() {
        assert_eq!(
            phase_signal(Phase::Starting, Phase::Ready, true),
            Some(Signal::Ready)
        );
        assert_eq!(phase_signal(Phase::Starting, Phase::Ready, false), None);
        assert_eq!(phase_signal(Phase::Ready, Phase::Ready, true), None);
        assert_eq!(
            phase_signal(Phase::Starting, Phase::Failed, false),
            Some(Signal::Crash)
        );
        assert_eq!(
            phase_signal(Phase::Ready, Phase::Failed, false),
            Some(Signal::Crash)
        );
        assert_eq!(phase_signal(Phase::Failed, Phase::Failed, false), None);
        // A stop the user asked for, and nice mode giving memory back, are
        // not crashes.
        assert_eq!(phase_signal(Phase::Ready, Phase::Stopped, false), None);
    }

    #[test]
    fn diagnostics_mask_the_profile_secrets_and_keep_the_log_lines() {
        // The secret settings are the ones the diagnostics read; the tokens
        // kept elsewhere in the config are never read, which the last loop
        // checks against the whole text.
        let mut cfg = Config {
            hf_token: "hf-secret".into(),
            remote_token: "remote-secret".into(),
            share_token: "share-secret".into(),
            ..Config::default()
        };
        cfg.clients.push(crate::config::ClientToken {
            name: "phone".into(),
            token: "client-secret".into(),
            created: 0,
        });
        let values = &mut cfg
            .profiles
            .get_mut("Default")
            .expect("default profile")
            .values;
        values.insert("--mcp-token".into(), "mcp-secret".into());
        // A mesh run puts the token in the launch environment.
        values.insert("--mesh".into(), "worker.local:9101".into());
        values.insert("TACHYON_MESH_TOKEN".into(), "mesh-secret-0123456789".into());
        let machine = Machine {
            os: "macOS 26.1".into(),
            arch: "aarch64".into(),
            chip: "Apple M4 Pro".into(),
            mem_total: 48_000_000_000,
        };
        let lines: Vec<server::LogLine> = (0..200)
            .map(|i| server::LogLine {
                n: i,
                text: format!("line {i}"),
                err: false,
            })
            .collect();
        let cli = Cli {
            path: Some(PathBuf::from("/work/ann/bin/tachyon-cli")),
            version: Some("tachyon-cli 0.1.0".into()),
            probe: Some(r#"{"backends":["mlx"],"mlx":"0.32.5"}"#.into()),
        };
        let text = diagnostic_text(
            &cfg,
            "0.1.0",
            &cli,
            &machine,
            Some("/work/ann/models/qwen"),
            &lines,
            "/work/ann",
        );
        for secret in [
            "hf-secret",
            "remote-secret",
            "share-secret",
            "client-secret",
            "mcp-secret",
            "mesh-secret",
        ] {
            assert!(!text.contains(secret), "{secret} leaked into:\n{text}");
        }
        assert!(text.contains("TACHYON_MCP_TOKEN='***'"), "{text}");
        assert!(text.contains("TACHYON_MESH_TOKEN='***'"), "{text}");
        assert!(text.contains("\"mlx\":\"0.32.5\""), "{text}");
        assert!(text.contains("Apple M4 Pro"), "{text}");
        assert!(text.contains("48.0 GB"), "{text}");
        assert!(text.contains("line 0"), "{text}");
        assert!(text.contains("line 199"), "{text}");
        // The user name in the home folder stays out; the path keeps its tail.
        assert!(!text.contains("ann"), "{text}");
        assert!(text.contains("~/bin/tachyon-cli"), "{text}");
        assert!(text.contains("~/models/qwen"), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn a_hung_cli_probe_is_killed_and_a_working_one_answers() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("tachyon-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = |name: &str, body: &str| {
            let p = dir.join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            Some(p)
        };
        let ok = script("ok", "echo noise; echo tachyon-cli 1.2.3");
        assert_eq!(
            last_line(&ok, "/usr/bin:/bin", "--version").as_deref(),
            Some("tachyon-cli 1.2.3")
        );
        let fails = script("fails", "echo x; exit 3");
        assert_eq!(last_line(&fails, "/usr/bin:/bin", "probe"), None);
        let hung = script("hung", "exec sleep 60");
        let t0 = Instant::now();
        let short = Duration::from_millis(300);
        assert_eq!(
            last_line_within(&hung, "/usr/bin:/bin", "probe", short),
            None
        );
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert_eq!(last_line(&None, "", "probe"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_probe_without_an_api_level_is_stale_and_a_current_one_is_not() {
        let path = Path::new("/opt/tachyon/tachyon-cli");
        let old = CliProbe::parse(r#"{"backends":["mlx"],"mlx":"0.32.5"}"#).unwrap();
        assert_eq!(old.backends.as_deref(), Some(&["mlx".to_string()][..]));
        assert_eq!(old.api, None);
        let why = old.skew(path).expect("an older build is stale");
        assert!(why.contains("/opt/tachyon/tachyon-cli"), "{why}");
        assert!(why.contains("no API level"), "{why}");
        assert!(
            why.contains("cargo build --release -p tachyon-cli"),
            "{why}"
        );
        assert!(why.contains("Settings, Engine"), "{why}");

        let below = CliProbe::parse(&format!(
            r#"{{"api":{},"build":"abc123"}}"#,
            MIN_CLI_API.saturating_sub(1)
        ))
        .unwrap();
        if MIN_CLI_API > 0 {
            let why = below.skew(path).expect("a lower level is stale");
            assert!(why.contains("build abc123"), "{why}");
        }

        let now = CliProbe::parse(&format!(
            r#"{{"api":{MIN_CLI_API},"build":"unknown","backends":["mlx","mock"]}}"#
        ))
        .unwrap();
        assert_eq!(now.skew(path), None);
        assert_eq!(now.build.as_deref(), Some("unknown"));
        // A newer CLI than the app needs still works.
        let newer = CliProbe::parse(&format!(r#"{{"api":{}}}"#, MIN_CLI_API + 5)).unwrap();
        assert_eq!(newer.skew(path), None);
        // Output that is not a JSON object says nothing about the binary.
        assert_eq!(CliProbe::parse("tachyon-cli 0.0.1"), None);
        assert_eq!(CliProbe::parse("[1]"), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_probe_cache_follows_the_binary() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("tachyon-skew-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cli = dir.join("tachyon-cli");
        std::fs::write(&cli, "#!/bin/sh\necho '{\"backends\":[\"mock\"]}'\n").unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cache: ProbeCache = Mutex::new(None);
        let probe = run_cli_probe(&cache, &cli, "/usr/bin:/bin").expect("probe answers");
        assert!(probe.skew(&cli).is_some(), "an old build has no api");
        assert_eq!(
            cached_probe(
                &cache,
                &cli,
                std::fs::metadata(&cli).unwrap().modified().unwrap()
            ),
            Some(Some(probe))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
