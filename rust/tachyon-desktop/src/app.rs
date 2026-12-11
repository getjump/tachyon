use crate::catalog::{self, Kind, Status};
use crate::config::{self, Config, Profile, Store};
use crate::server::{self, Phase, Server, Spawn};
use crate::{agents, hf, settings, sys};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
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
        Self {
            store: Store::load(config_dir.join("config.json")),
            server: Server::new(),
            downloads: hf::Downloads::default(),
            probe: Mutex::new(sys::Probe::new()),
            data_dir,
            quitting: AtomicBool::new(false),
            path_env: OnceLock::new(),
            notices: Mutex::new(Vec::new()),
            notice_seq: AtomicU64::new(1),
        }
    }

    pub fn resolve_path_env(&self) {
        let _ = self.path_env.set(sys::user_path());
    }

    pub fn path_env(&self) -> String {
        self.path_env
            .get()
            .cloned()
            .unwrap_or_else(|| std::env::var("PATH").unwrap_or_default())
    }

    pub fn notify(&self, level: &'static str, text: impl Into<String>, action: Option<&'static str>) {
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
        format!("http://{}", server::connect_addr(&settings::addr(&cfg.profile())))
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
    profile: String,
    profiles: Vec<String>,
    remote: String,
    lock_present: bool,
    notices: Vec<Notice>,
    version: &'static str,
}

#[tauri::command]
pub async fn snapshot(state: State<'_, App>) -> Res<Snapshot> {
    let cfg = state.store.get();
    let cli = state.cli(&cfg);
    let server = state.server.view();
    let system = state.probe.lock().unwrap().view(state.server.pid());
    Ok(Snapshot {
        server,
        downloads: state.downloads.views(),
        system,
        cli_found: cli.as_deref().is_some_and(server::executable),
        cli: cli.map(|p| p.display().to_string()),
        profile: cfg.active_profile.clone(),
        profiles: cfg.profiles.keys().cloned().collect(),
        remote: remote_base(&cfg.remote_url),
        lock_present: server::lock_present() && !state.server.owns_process(),
        notices: state.notices.lock().unwrap().clone(),
        version: env!("CARGO_PKG_VERSION"),
    })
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

#[derive(Serialize)]
pub struct StartOutcome {
    pub started: bool,
    pub warnings: Vec<String>,
}

pub fn start_server(state: &App, force: bool) -> Res<StartOutcome> {
    let cfg = state.store.get();
    let p = cfg.profile();
    if !remote_base(&cfg.remote_url).is_empty() {
        return Err("A remote server is set in Preferences. Clear it to run a server on this computer.".into());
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
    if backend == "mlx" && !sys::ENGINE_SUPPORTED {
        return Err("The engine runs on Apple Silicon Macs. Here, use the Mock profile to wire up clients, or connect to a server on a Mac in Preferences.".into());
    }
    let cli = state
        .cli(&cfg)
        .filter(|p| server::executable(p))
        .ok_or("tachyon-cli not found. Build it with `cargo build --release -p tachyon-cli` or set its path in Preferences.")?;
    let addr = settings::addr(&p);
    if !server::port_free(&addr) {
        return Err(format!(
            "{addr} is in use: another server is listening there. Stop it or change the listen address."
        ));
    }
    let ckpt = state.checkpoint(&cfg, &p);
    let mut warnings = Vec::new();
    if backend == "mlx" {
        if !ckpt.join("model.safetensors.index.json").is_file() {
            return Err(format!(
                "No checkpoint at {}. Download it on the Models page or pick its folder.",
                ckpt.display()
            ));
        }
        let mut need = safetensors_bytes(&ckpt);
        if let Some(d) = settings::value(&p, "TACHYON_DFLASH") {
            need += safetensors_bytes(&config::expand_home(d));
        }
        if settings::value(&p, "TACHYON_MEM_BUDGET").is_none() {
            let sysv = state.probe.lock().unwrap().view(None);
            let margin = 2_000_000_000u64;
            if need + margin > sysv.mem_total {
                let suggest = (sysv.mem_total as f64 / 1e9 - 8.0).max(8.0).floor();
                warnings.push(format!(
                    "The model needs about {} and this computer has {} of memory. Set a memory budget (for example {suggest} GB) so cold experts stream from disk instead of swapping.",
                    hf::gb(need),
                    hf::gb(sysv.mem_total)
                ));
            } else if need + margin > sysv.mem_available {
                warnings.push(format!(
                    "The model needs about {} and {} is free right now. Loading it will push other apps into swap. Close some apps, or start anyway.",
                    hf::gb(need),
                    hf::gb(sysv.mem_available)
                ));
            }
        }
    }
    if !warnings.is_empty() && !force {
        return Ok(StartOutcome {
            started: false,
            warnings,
        });
    }
    let launch = settings::compose(&p, Some(&ckpt.display().to_string()));
    state.server.start(Spawn {
        binary: cli,
        args: launch.args,
        env: launch.env,
        path_env: Some(state.path_env()),
        base_url: format!("http://{}", server::connect_addr(&addr)),
        model_id: settings::model_id(&p),
        take_lock: backend == "mlx",
    })?;
    Ok(StartOutcome {
        started: true,
        warnings,
    })
}

#[tauri::command]
pub async fn server_start(state: State<'_, App>, force: bool) -> Res<StartOutcome> {
    start_server(&state, force)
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
    tauri::async_runtime::spawn_blocking(move || server.stop_and_wait(Duration::from_secs(20)))
        .await
        .map_err(|e| e.to_string())?;
    start_server(&state, true).map(|_| ())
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
    let base = if base.is_empty() { state.base_url(&cfg) } else { base };
    let model = {
        let v = state.server.view().model_id;
        if v.is_empty() { settings::model_id(&cfg.profile()) } else { v }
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
        .bearer_auth("local")
        .json(&body)
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    let v: serde_json::Value = resp.json().await.map_err(|e| format!("bad reply: {e}"))?;
    if !status.is_success() {
        return Err(v["error"]["message"].as_str().unwrap_or("request failed").to_string());
    }
    Ok(Smoke {
        text: v["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string(),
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
    stop_on_quit: bool,
    config_path: String,
}

#[tauri::command]
pub async fn prefs_get(state: State<'_, App>) -> Res<Prefs> {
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
        stop_on_quit: cfg.stop_on_quit,
        config_path: state.data_dir.display().to_string(),
    })
}

#[derive(Deserialize)]
pub struct PrefsIn {
    binary: String,
    models_dir: String,
    hf_endpoint: String,
    hf_token: Option<String>,
    remote_url: String,
    agent_cwd: String,
    stop_on_quit: bool,
}

#[tauri::command]
pub async fn prefs_set(state: State<'_, App>, prefs: PrefsIn) -> Res<()> {
    let remote = remote_base(&prefs.remote_url);
    if !remote.is_empty() && state.server.owns_process() {
        return Err("Stop the local server before switching to a remote one.".into());
    }
    state.store.update(|c| {
        c.binary = prefs.binary.trim().into();
        c.models_dir = prefs.models_dir.trim().into();
        c.hf_endpoint = prefs.hf_endpoint.trim().into();
        if let Some(t) = prefs.hf_token {
            c.hf_token = t.trim().into();
        }
        c.remote_url = prefs.remote_url.trim().into();
        c.agent_cwd = prefs.agent_cwd.trim().into();
        c.stop_on_quit = prefs.stop_on_quit;
    })?;
    state.server.set_external(None);
    Ok(())
}

#[tauri::command]
pub fn schema() -> &'static [settings::Setting] {
    settings::SCHEMA
}

#[derive(Serialize)]
pub struct ProfileView {
    name: String,
    values: std::collections::BTreeMap<String, String>,
    issues: Vec<settings::Issue>,
    command: String,
    checkpoint: String,
}

fn profile_view(state: &App, cfg: &Config, name: &str, p: &Profile) -> ProfileView {
    let ckpt = state.checkpoint(cfg, p);
    let launch = settings::compose(p, Some(&ckpt.display().to_string()));
    let cli = state
        .cli(cfg)
        .map(|c| c.display().to_string())
        .unwrap_or_else(|| "tachyon-cli".into());
    ProfileView {
        name: name.into(),
        values: p.values.clone(),
        issues: settings::validate(p),
        command: settings::preview(&cli, &launch, true),
        checkpoint: ckpt.display().to_string(),
    }
}

#[tauri::command]
pub async fn profile_get(state: State<'_, App>) -> Res<ProfileView> {
    let cfg = state.store.get();
    Ok(profile_view(&state, &cfg, &cfg.active_profile.clone(), &cfg.profile()))
}

#[tauri::command]
pub async fn profile_check(
    state: State<'_, App>,
    values: std::collections::BTreeMap<String, String>,
) -> Res<ProfileView> {
    let cfg = state.store.get();
    let p = Profile { values };
    Ok(profile_view(&state, &cfg, &cfg.active_profile.clone(), &p))
}

#[tauri::command]
pub async fn profile_save(
    state: State<'_, App>,
    values: std::collections::BTreeMap<String, String>,
) -> Res<ProfileView> {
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
        state.notify("info", "Saved. Restart the server to apply the new settings.", Some("restart"));
    }
    let cfg = state.store.get();
    Ok(profile_view(&state, &cfg, &cfg.active_profile.clone(), &cfg.profile()))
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
        state.notify("info", format!("Profile {name} selected. Restart the server to use it."), Some("restart"));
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
}

#[tauri::command]
pub async fn models(state: State<'_, App>) -> Res<Vec<ModelView>> {
    let cfg = state.store.get();
    let p = cfg.profile();
    let jobs = state.downloads.views();
    let serves_model = settings::backend(&p) != "mock";
    Ok(catalog::all(&cfg)
        .into_iter()
        .map(|e| {
            let path = catalog::path(&cfg, &e);
            let status = catalog::status(e.kind, &path);
            let in_use = serves_model && match e.kind.setting() {
                Some("--model") => state.checkpoint(&cfg, &p) == path,
                Some(key) => settings::value(&p, key).map(config::expand_home) == Some(path.clone()),
                _ => false,
            };
            let architectures = catalog::architectures(&path);
            let supported = match e.kind {
                Kind::Checkpoint => architectures.is_empty() || catalog::supported_architecture(&architectures),
                _ => true,
            };
            ModelView {
                on_disk: if status == Status::Missing { 0 } else { catalog::dir_size(&path) },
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
    state.downloads.start(&e.id, &e.repo, &e.revision, dest, hub)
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
    let key = e.kind.setting().ok_or("This model cannot be served by tachyon.")?;
    let path = catalog::path(&cfg, &e).display().to_string();
    state.store.update(|c| {
        let name = c.active_profile.clone();
        let prof = c.profiles.entry(name).or_default();
        let current = prof.values.get(key).cloned();
        if key == "TACHYON_DFLASH" && current.as_deref() == Some(path.as_str()) {
            prof.values.remove(key);
        } else if key == "--model" && e.id == catalog::MAIN_ID {
            prof.values.remove(key);
        } else {
            prof.values.insert(key.into(), path.clone());
        }
    })?;
    if state.server.owns_process() {
        state.notify("info", "Restart the server to switch models.", Some("restart"));
    }
    Ok(())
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
        && repo
            .split('/')
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)));
    if !valid {
        return Err("Use the Hugging Face id, like org/model-name.".into());
    }
    let cfg = state.store.get();
    if catalog::all(&cfg).iter().any(|e| e.repo == repo) {
        return Err("Already in the list.".into());
    }
    let hub = hf::Hub::new(cfg.hf_endpoint(), cfg.hf_token());
    let conf = hub.config(&repo, "main").await?;
    let architectures: Vec<String> = conf["architectures"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let supported = catalog::supported_architecture(&architectures);
    let kind = match kind.as_str() {
        "auto" if supported => Kind::Checkpoint,
        "auto" => Kind::Other,
        k => Kind::parse(k),
    };
    let kind_name = serde_json::to_value(kind).unwrap().as_str().unwrap().to_string();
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

fn agent_target(state: &App, cfg: &Config) -> agents::Target {
    let p = cfg.profile();
    let model_id = match state.server.phase() {
        Phase::Ready | Phase::Starting => state.server.view().model_id,
        _ => String::new(),
    };
    agents::Target {
        base: state.base_url(cfg),
        model_id: if model_id.is_empty() { settings::model_id(&p) } else { model_id },
        mcp: settings::switch_on(&p, "--mcp") || settings::switch_on(&p, "--mcp-control"),
        mcp_token: settings::value(&p, "--mcp-token").map(String::from),
        cli: state
            .cli(cfg)
            .map(|c| c.display().to_string())
            .unwrap_or_else(|| "tachyon-cli".into()),
    }
}

pub fn agent_list(state: &App) -> Vec<agents::Agent> {
    let cfg = state.store.get();
    let path = state.path_env();
    agents::catalog(&agent_target(state, &cfg), &state.data_dir.join("agents/omp"), |b| {
        sys::which(b, &path).is_some()
    })
}

#[tauri::command]
pub async fn agents_list(state: State<'_, App>) -> Res<Vec<agents::Agent>> {
    Ok(agent_list(&state))
}

/// Opens an agent in a terminal. A stopped local server is started first,
/// and the terminal opens once it is ready.
pub fn launch_agent(app: &AppHandle, id: &str, cwd: Option<String>) -> Res<String> {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let agent = agent_list(&state)
        .into_iter()
        .find(|a| a.id == id)
        .ok_or("unknown agent")?;
    let launch = agent.launch.clone().ok_or("This one is set up in its own settings.")?;
    if !agent.installed {
        return Err(format!("{} is not installed (no `{}` on PATH).", agent.name, launch.program));
    }
    if id == "omp" {
        agents::omp_profile(&state.data_dir.join("agents/omp"), &agent_target(&state, &cfg))
            .map_err(|e| format!("cannot write the omp profile: {e}"))?;
    }
    let cwd = cwd
        .filter(|c| !c.trim().is_empty())
        .or_else(|| Some(cfg.agent_cwd.clone()).filter(|c| !c.trim().is_empty()))
        .map(|c| config::expand_home(c.trim()))
        .unwrap_or_else(config::home);
    if !cwd.is_dir() {
        return Err(format!("{} is not a folder.", cwd.display()));
    }
    let scripts = state.data_dir.join("launch");
    let path = state.path_env();
    let remote = !remote_base(&cfg.remote_url).is_empty();
    match state.server.phase() {
        Phase::Ready | Phase::External => {
            agents::open_in_terminal(&scripts, id, &cwd, &launch, Some(&path))?;
            Ok(format!("{} opened in a terminal.", agent.name))
        }
        _ if remote => Err("The remote server does not answer.".into()),
        phase => {
            if phase != Phase::Starting {
                let out = start_server(&state, false)?;
                if !out.started {
                    return Err(format!("{} Start the server from the window first.", out.warnings.join(" ")));
                }
            }
            let app = app.clone();
            let name = agent.name;
            let id = id.to_string();
            std::thread::spawn(move || {
                let state = app.state::<App>();
                let deadline = Instant::now() + Duration::from_secs(900);
                while Instant::now() < deadline {
                    match state.server.phase() {
                        Phase::Ready => {
                            if let Err(e) = agents::open_in_terminal(&scripts, &id, &cwd, &launch, Some(&path)) {
                                state.notify("error", e, None);
                            }
                            return;
                        }
                        Phase::Starting => std::thread::sleep(Duration::from_millis(300)),
                        _ => {
                            state.notify("error", format!("The server stopped before {name} could start."), None);
                            return;
                        }
                    }
                }
            });
            Ok(format!("Starting the server; {} opens when the model is loaded.", agent.name))
        }
    }
}

#[tauri::command]
pub async fn agent_launch(app: AppHandle, id: String, cwd: Option<String>) -> Res<String> {
    launch_agent(&app, &id, cwd)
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
pub async fn poll(app: AppHandle) {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()
        .expect("http client");
    let mut tick: u64 = 0;
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        tick += 1;
        let state = app.state::<App>();
        if state.quitting.load(Ordering::Relaxed) {
            return;
        }
        let cfg = state.store.get();
        let phase = state.server.phase();
        let owned = state.server.owns_process();
        let base = if owned {
            state.server.view().base_url
        } else {
            state.base_url(&cfg)
        };
        let get = |path: &str| http.get(format!("{base}{path}")).send();
        match phase {
            Phase::Starting => {
                let generation = state.server.generation();
                if let Ok(r) = get("/ready").await {
                    if r.status().is_success() {
                        state.server.mark_ready(generation);
                    }
                }
            }
            Phase::Ready | Phase::External if tick % 2 == 0 => {
                if let Ok(r) = get("/metrics").await {
                    if let Ok(text) = r.text().await {
                        state.server.set_metrics(server::parse_metrics(&text));
                    }
                }
                if phase == Phase::External {
                    let alive = get("/health").await.is_ok_and(|r| r.status().is_success());
                    state.server.set_external(alive.then(|| base.clone()));
                }
            }
            Phase::Stopped | Phase::Failed if !owned && tick % 3 == 0 => {
                if let Ok(r) = get("/health").await {
                    if r.status().is_success() {
                        state.server.set_external(Some(base.clone()));
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_base_normalizes() {
        assert_eq!(remote_base(""), "");
        assert_eq!(remote_base("mac.local:9000"), "http://mac.local:9000");
        assert_eq!(remote_base("http://mac.local:9000/v1/"), "http://mac.local:9000");
        assert_eq!(remote_base("https://x.example"), "https://x.example");
    }
}
