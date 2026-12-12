//! The phone's own model: downloads it into the app's storage and runs it
//! with llama.cpp on the phone's GPU (OpenCL) or CPU, without a computer.
//! The runtime is in builds with the `ondevice` feature; without it the
//! commands answer that this build has none.

#![cfg_attr(desktop, allow(dead_code))]

use crate::chat::Event;
use crate::config;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::State;
use tauri::ipc::Channel;
use tokio::io::AsyncWriteExt;

type Res<T> = Result<T, String>;

pub struct Spec {
    pub name: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

pub const MODEL: Spec = Spec {
    name: "Qwen3.5 2B",
    file: "Qwen3.5-2B-Q4_0.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf",
    bytes: 1_214_873_856,
    sha256: "cd70221bebaee0503e0f6717e174250cd7825aa88438b3aabec9ad55731d9bb1",
};

#[derive(Clone, Default, Serialize, Deserialize)]
struct Prefs {
    /// `auto`, or a ggml device name such as `GPUOpenCL`, `HTP0` or `CPU`.
    backend: String,
}

/// Prompts that add at least this many tokens go to the GPU in `auto`.
#[cfg(feature = "ondevice")]
const PREFILL_MIN_TOKENS: usize = 96;

#[derive(Clone, Serialize)]
pub struct Run {
    device: String,
    prompt_device: String,
    prompt_tokens: usize,
    reused: usize,
    generated: usize,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
    ttft_ms: Option<u64>,
    context: usize,
    cached: usize,
}

#[derive(Clone, Serialize)]
pub struct DeviceView {
    name: String,
    kind: String,
    description: String,
}

#[derive(Serialize)]
pub struct View {
    built: bool,
    problem: Option<String>,
    model: &'static str,
    bytes: u64,
    have: u64,
    ready: bool,
    downloading: bool,
    backend: String,
    devices: Vec<DeviceView>,
    loaded: Option<String>,
    load_ms: Option<u64>,
    /// The GPU that reads long prompts for the CPU, once it is loaded.
    prefill: Option<String>,
    prefill_ms: Option<u64>,
    prefill_problem: Option<String>,
    last: Option<Run>,
}

#[derive(Clone, Serialize)]
pub struct Progress {
    have: u64,
    total: u64,
}

#[cfg(feature = "ondevice")]
struct Loaded {
    engine: tachyon_ggml::Engine,
    backend: String,
    load_ms: u64,
    prefill_ms: Option<u64>,
}

#[derive(Clone)]
pub struct Local(Arc<Inner>);

impl std::ops::Deref for Local {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.0
    }
}

pub struct Inner {
    /// Where the downloaded model lives (app storage).
    store: PathBuf,
    /// Where a model pushed over adb is picked up (the app's external files).
    pushed: Option<PathBuf>,
    prefs_path: PathBuf,
    prefs: Mutex<Prefs>,
    download: Mutex<Option<Arc<AtomicBool>>>,
    running: Mutex<Option<(u64, Arc<AtomicI32>)>>,
    last: Mutex<Option<Run>>,
    /// Changes whenever the loaded engine is dropped, so a GPU copy that
    /// finishes loading late does not attach to a newer engine.
    #[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
    epoch: AtomicU64,
    prefill_problem: Mutex<Option<String>>,
    #[cfg(feature = "ondevice")]
    engine: Mutex<Option<Loaded>>,
}

impl Local {
    pub fn new(store: PathBuf, pushed: Option<PathBuf>, prefs_path: PathBuf) -> Self {
        let prefs = std::fs::read(&prefs_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        Self(Arc::new(Inner {
            store,
            pushed,
            prefs_path,
            prefs: Mutex::new(prefs),
            download: Mutex::new(None),
            running: Mutex::new(None),
            last: Mutex::new(None),
            epoch: AtomicU64::new(0),
            prefill_problem: Mutex::new(None),
            #[cfg(feature = "ondevice")]
            engine: Mutex::new(None),
        }))
    }
}

impl Inner {
    #[cfg(feature = "ondevice")]
    fn unload(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        *self.prefill_problem.lock().unwrap() = None;
        *self.engine.lock().unwrap() = None;
    }

    fn target(&self) -> PathBuf {
        self.store.join(MODEL.file)
    }

    fn partial(&self) -> PathBuf {
        self.store.join(format!("{}.part", MODEL.file))
    }

    fn importing(&self) -> PathBuf {
        self.store.join(format!("{}.import", MODEL.file))
    }

    /// The complete model file, downloaded or pushed. A pushed file is only
    /// a candidate: [`Inner::adopt`] checks it before anything reads it.
    fn model(&self) -> Option<PathBuf> {
        let mut places = vec![self.target()];
        if let Some(p) = &self.pushed {
            places.push(p.join(MODEL.file));
        }
        places
            .into_iter()
            .find(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == MODEL.bytes))
    }

    /// The model file to load, always in the app's private storage: a file
    /// pushed into the external folder is copied in while its SHA-256 is
    /// checked, so nothing else can change it between the check and the load.
    #[cfg(feature = "ondevice")]
    fn adopt(&self, send: &dyn Fn(Event)) -> Res<PathBuf> {
        let target = self.target();
        if std::fs::metadata(&target).is_ok_and(|m| m.len() == MODEL.bytes) {
            return Ok(target);
        }
        let src = self
            .pushed
            .as_ref()
            .map(|p| p.join(MODEL.file))
            .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == MODEL.bytes))
            .ok_or("Download the model first.")?;
        send(Event::Status {
            text: "Checking the copied model file...".into(),
        });
        std::fs::create_dir_all(&self.store)
            .map_err(|e| format!("cannot create {}: {e}", self.store.display()))?;
        import(&src, &self.importing(), &target, MODEL.sha256)?;
        Ok(target)
    }

    /// Where the library that runs on the NPU is written for the NPU to load.
    #[cfg(feature = "npu")]
    fn npu_dir(&self) -> PathBuf {
        self.store.parent().unwrap_or(&self.store).join("npu")
    }

    fn backend(&self) -> String {
        let b = self.prefs.lock().unwrap().backend.clone();
        if b.is_empty() { "auto".into() } else { b }
    }

    /// Stops the local generation of chat `id`, if that is what runs.
    pub fn stop_all(&self) {
        if let Some((_, stop)) = self.running.lock().unwrap().as_ref() {
            stop.store(1, Ordering::Relaxed);
        }
    }

    pub fn stop(&self, id: u64) {
        if let Some((running, stop)) = self.running.lock().unwrap().as_ref()
            && *running == id
        {
            stop.store(1, Ordering::Relaxed);
        }
    }
}

fn problem() -> Option<String> {
    #[cfg(feature = "ondevice")]
    {
        tachyon_ggml::cpu_check().err()
    }
    #[cfg(not(feature = "ondevice"))]
    {
        Some("This build of the app has no on-device runtime.".into())
    }
}

/// The NPU is listed before it is set up, since setting it up opens a
/// session on it; that waits until a model loads there.
fn devices() -> Vec<DeviceView> {
    #[cfg(feature = "ondevice")]
    {
        if tachyon_ggml::cpu_check().is_ok() {
            #[cfg_attr(not(feature = "npu"), allow(unused_mut))]
            let mut list: Vec<DeviceView> = tachyon_ggml::devices()
                .into_iter()
                .map(|d| DeviceView {
                    name: d.name,
                    kind: d.kind,
                    description: d.description,
                })
                .collect();
            #[cfg(feature = "npu")]
            if let Some(arch) = tachyon_ggml::npu_arch()
                && !list.iter().any(|d| d.kind == "npu")
            {
                list.push(DeviceView {
                    name: tachyon_ggml::NPU_DEVICE.into(),
                    kind: "npu".into(),
                    description: format!("Hexagon v{arch}"),
                });
            }
            return list;
        }
    }
    Vec::new()
}

#[tauri::command]
pub async fn phone_local_state(local: State<'_, Local>) -> Res<View> {
    let devices = tauri::async_runtime::spawn_blocking(devices)
        .await
        .map_err(|e| e.to_string())?;
    let ready = local.model().is_some();
    let have = if ready {
        MODEL.bytes
    } else {
        std::fs::metadata(local.partial())
            .map(|m| m.len())
            .unwrap_or(0)
    };
    #[cfg(feature = "ondevice")]
    let (loaded, load_ms, prefill, prefill_ms) = match local.engine.try_lock() {
        Ok(g) => match g.as_ref() {
            Some(l) => (
                Some(l.backend.clone()),
                Some(l.load_ms),
                l.engine.prefill_device().map(String::from),
                l.prefill_ms,
            ),
            None => (None, None, None, None),
        },
        Err(_) => (None, None, None, None),
    };
    #[cfg(not(feature = "ondevice"))]
    let (loaded, load_ms, prefill, prefill_ms) = (None, None, None, None);
    Ok(View {
        built: cfg!(feature = "ondevice"),
        problem: problem(),
        model: MODEL.name,
        bytes: MODEL.bytes,
        have,
        ready,
        downloading: local.download.lock().unwrap().is_some(),
        backend: local.backend(),
        devices,
        loaded,
        load_ms,
        prefill,
        prefill_ms,
        prefill_problem: local.prefill_problem.lock().unwrap().clone(),
        last: local.last.lock().unwrap().clone(),
    })
}

#[tauri::command]
pub async fn phone_local_backend(local: State<'_, Local>, backend: String) -> Res<()> {
    let prefs = Prefs { backend };
    config::write_private(&local.prefs_path, &serde_json::to_vec(&prefs).unwrap())
        .map_err(|e| format!("cannot save the setting: {e}"))?;
    *local.prefs.lock().unwrap() = prefs;
    #[cfg(feature = "ondevice")]
    local.unload();
    Ok(())
}

/// Copies `src` to `tmp` while hashing it, then renames `tmp` to `dst` and
/// removes `src` if the hash is `sha256`; a file that does not match is
/// removed.
#[cfg(any(feature = "ondevice", test))]
fn import(
    src: &std::path::Path,
    tmp: &std::path::Path,
    dst: &std::path::Path,
    sha256: &str,
) -> Res<()> {
    use std::io::{Read, Write};
    let mut from = std::fs::File::open(src).map_err(|e| match e.kind() {
        std::io::ErrorKind::PermissionDenied => format!(
            "The app cannot read the copied model file. Make it readable with: adb shell chmod 644 {}",
            src.display()
        ),
        _ => format!("cannot open the copied model: {e}"),
    })?;
    let mut copy = || -> std::io::Result<String> {
        let mut to = std::fs::File::create(tmp)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = from.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            to.write_all(&buf[..n])?;
        }
        to.sync_all()?;
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    };
    match copy() {
        Ok(sum) if sum == sha256 => {
            std::fs::rename(tmp, dst).map_err(|e| format!("cannot keep the model: {e}"))?;
            let _ = std::fs::remove_file(src);
            Ok(())
        }
        Ok(_) => {
            let _ = std::fs::remove_file(tmp);
            let _ = std::fs::remove_file(src);
            Err("The copied model file is not the expected one, so the app removed it. Copy it again or download the model.".into())
        }
        Err(e) => {
            let _ = std::fs::remove_file(tmp);
            Err(format!("cannot copy the model: {e}"))
        }
    }
}

async fn sha256_of(path: PathBuf) -> Res<String> {
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(&path).map_err(|e| e.to_string())?;
        // Not io::copy: sha2 0.11 hashers do not implement io::Write.
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    })
    .await
    .map_err(|e| e.to_string())?
}

async fn fetch(local: &Local, cancel: &AtomicBool, on: &Channel<Progress>) -> Res<()> {
    tokio::fs::create_dir_all(&local.store)
        .await
        .map_err(|e| format!("cannot create {}: {e}", local.store.display()))?;
    let part = local.partial();
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if have > MODEL.bytes {
        have = 0;
    }
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let mut req = http.get(MODEL.url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
    let status = resp.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = tokio::fs::remove_file(&part).await;
        return Err("The partial download did not match; start the download again.".into());
    }
    if !status.is_success() {
        return Err(format!("Hugging Face answered {status}."));
    }
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)
        .await
        .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    if !resumed {
        have = 0;
    }
    let mut stream = resp.bytes_stream();
    let mut told = Instant::now();
    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            file.flush().await.ok();
            return Err("Download paused.".into());
        }
        let chunk = chunk.map_err(|e| format!("The download broke off: {}", e.without_url()))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("cannot write the model: {e}"))?;
        have += chunk.len() as u64;
        if told.elapsed() > Duration::from_millis(400) {
            told = Instant::now();
            let _ = on.send(Progress {
                have,
                total: MODEL.bytes,
            });
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    if have != MODEL.bytes {
        return Err(format!(
            "The download ended at {have} of {} bytes; try again to resume.",
            MODEL.bytes
        ));
    }
    let _ = on.send(Progress {
        have,
        total: MODEL.bytes,
    });
    let sum = sha256_of(part.clone()).await?;
    if sum != MODEL.sha256 {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(
            "The downloaded file is damaged (checksum mismatch); download it again.".into(),
        );
    }
    tokio::fs::rename(&part, local.target())
        .await
        .map_err(|e| format!("cannot finish the download: {e}"))
}

#[tauri::command]
pub async fn phone_local_download(local: State<'_, Local>, on_event: Channel<Progress>) -> Res<()> {
    if local.model().is_some() {
        return Ok(());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut d = local.download.lock().unwrap();
        if d.is_some() {
            return Err("The model is already downloading.".into());
        }
        *d = Some(cancel.clone());
    }
    let out = fetch(&local, &cancel, &on_event).await;
    *local.download.lock().unwrap() = None;
    out
}

#[tauri::command]
pub async fn phone_local_cancel(local: State<'_, Local>) -> Res<()> {
    if let Some(c) = local.download.lock().unwrap().as_ref() {
        c.store(true, Ordering::Relaxed);
    }
    Ok(())
}

#[tauri::command]
pub async fn phone_local_delete(local: State<'_, Local>) -> Res<()> {
    if local.running.lock().unwrap().is_some() {
        return Err("Stop the answer first.".into());
    }
    #[cfg(feature = "ondevice")]
    local.unload();
    let mut files = vec![local.target(), local.partial(), local.importing()];
    if let Some(p) = &local.pushed {
        files.push(p.join(MODEL.file));
    }
    for f in files {
        let _ = std::fs::remove_file(f);
    }
    *local.last.lock().unwrap() = None;
    Ok(())
}

#[derive(Deserialize)]
#[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
pub struct LocalChat {
    id: u64,
    messages: Vec<serde_json::Value>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    /// `none`, `low`, `medium` or `high`; empty or `none` answers without
    /// thinking.
    reasoning: Option<String>,
}

#[cfg(feature = "ondevice")]
fn text_of(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(feature = "ondevice")]
fn options(device: &str) -> tachyon_ggml::Options {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(6)) as u32;
    tachyon_ggml::Options {
        device: Some(device.to_string()),
        threads,
        ..tachyon_ggml::Options::default()
    }
}

#[cfg(feature = "ondevice")]
fn gpu() -> Option<String> {
    tachyon_ggml::devices()
        .into_iter()
        .find(|d| d.kind == "gpu" || d.kind == "igpu")
        .map(|d| d.name)
}

/// What the app calls a device in its messages.
#[cfg(feature = "ondevice")]
fn label(device: &str) -> &'static str {
    match device {
        "CPU" => "CPU",
        d if d.starts_with("HTP") => "NPU",
        _ => "GPU",
    }
}

/// `auto` runs everything on the NPU when the phone has one this build
/// supports: it reads prompts and generates faster than the CPU and the GPU.
/// Otherwise it answers on the CPU, which generates faster than the GPU, and
/// gives long prompts to the GPU once its copy has loaded in the background.
/// A named device runs everything there.
#[cfg(feature = "ondevice")]
fn load(local: &Local, path: &std::path::Path, backend: &str, send: &dyn Fn(Event)) -> Res<Loaded> {
    use tachyon_ggml::{Engine, Prefill};
    let gpu = gpu();
    #[cfg(feature = "npu")]
    let npu = tachyon_ggml::npu_arch().map(|_| tachyon_ggml::NPU_DEVICE.to_string());
    #[cfg(not(feature = "npu"))]
    let npu: Option<String> = None;
    let wanted = match backend {
        "auto" | "" => npu.clone().unwrap_or_else(|| "CPU".into()),
        "CPU" => "CPU".into(),
        b if Some(b) == gpu.as_deref() || Some(b) == npu.as_deref() => b.to_string(),
        _ => "CPU".into(),
    };
    let on = label(&wanted);
    send(Event::Status {
        text: format!("Loading {} on the {on}...", MODEL.name),
    });
    let t0 = Instant::now();
    let engine = {
        #[cfg(feature = "npu")]
        let ready = if on == "NPU" {
            tachyon_ggml::enable_npu(&local.npu_dir())
        } else {
            Ok(())
        };
        #[cfg(not(feature = "npu"))]
        let ready: Res<()> = Ok(());
        ready.and_then(|()| Engine::load(path, &options(&wanted)))
    };
    let loaded = match engine {
        Ok(engine) => Loaded {
            engine,
            backend: wanted,
            load_ms: t0.elapsed().as_millis() as u64,
            prefill_ms: None,
        },
        Err(e) if wanted != "CPU" => {
            send(Event::Status {
                text: format!("The {on} failed ({e}); loading on the CPU..."),
            });
            let t0 = Instant::now();
            let engine = Engine::load(path, &options("CPU"))?;
            Loaded {
                engine,
                backend: "CPU".into(),
                load_ms: t0.elapsed().as_millis() as u64,
                prefill_ms: None,
            }
        }
        Err(e) => return Err(e),
    };
    if matches!(backend, "auto" | "")
        && loaded.backend == "CPU"
        && let Some(gpu) = gpu
    {
        let local = local.clone();
        let path = path.to_path_buf();
        let epoch = local.epoch.load(Ordering::SeqCst);
        std::thread::spawn(move || {
            let t0 = Instant::now();
            match Prefill::load(&path, &options(&gpu)) {
                Ok(p) => {
                    let mut slot = local.engine.lock().unwrap();
                    if local.epoch.load(Ordering::SeqCst) == epoch
                        && let Some(l) = slot.as_mut()
                    {
                        l.engine.set_prefill(p, PREFILL_MIN_TOKENS);
                        l.prefill_ms = Some(t0.elapsed().as_millis() as u64);
                    }
                }
                Err(e) => *local.prefill_problem.lock().unwrap() = Some(e),
            }
        });
    }
    Ok(loaded)
}

#[cfg(feature = "ondevice")]
fn answer(
    local: &Local,
    path: PathBuf,
    backend: String,
    req: LocalChat,
    stop: Arc<AtomicI32>,
    send: &dyn Fn(Event),
    progress: &crate::work::Progress,
) -> Res<Run> {
    use tachyon_ggml::{Message, Sampling, Split, chatml};
    let mut slot = local.engine.lock().unwrap();
    if slot.is_none() {
        local.epoch.fetch_add(1, Ordering::SeqCst);
        *slot = Some(load(local, &path, &backend, send)?);
    }
    let loaded = slot.as_mut().unwrap();
    let engine = &mut loaded.engine;
    let messages: Vec<Message> = req
        .messages
        .iter()
        .filter_map(|m| Some(Message::new(m["role"].as_str()?, &text_of(&m["content"]))))
        .collect();
    if !messages.iter().any(|m| m.role == "user") {
        return Err("There is no question to answer.".into());
    }
    let thinking = matches!(req.reasoning.as_deref(), Some("low" | "medium" | "high"));
    let prompt = if tachyon_ggml::probe(&path)
        .map(|p| p.chatml())
        .unwrap_or(true)
    {
        chatml(&messages, thinking, true)
    } else {
        engine.template(&messages, true)?
    };
    let sampling = Sampling {
        temperature: req
            .temperature
            .map_or(if thinking { 0.6 } else { 0.7 }, |t| t as f32),
        top_p: if thinking { 0.95 } else { 0.8 },
        top_k: 20,
        min_p: 0.0,
        seed: Instant::now().elapsed().subsec_nanos() ^ std::process::id(),
    };
    let max = req
        .max_tokens
        .filter(|m| *m > 0)
        .map_or(if thinking { 4096 } else { 1024 }, |m| m as usize);
    engine.set_stopper(stop);
    progress.place(match (loaded.backend.as_str(), engine.prefill_device()) {
        ("CPU", Some(_)) => "CPU, GPU for long prompts",
        (b, _) => label(b),
    });
    let mut split = Split::new(thinking);
    let result = engine.generate(&prompt, max, &sampling, |piece| {
        progress.token();
        let (content, reasoning) = split.push(piece);
        if !content.is_empty() || !reasoning.is_empty() {
            send(Event::Delta { content, reasoning });
        }
        true
    });
    let stats = result?;
    let (content, reasoning) = split.finish();
    if !content.is_empty() || !reasoning.is_empty() {
        send(Event::Delta { content, reasoning });
    }
    Ok(Run {
        device: loaded.backend.clone(),
        prompt_device: stats
            .prefill_device
            .clone()
            .unwrap_or_else(|| loaded.backend.clone()),
        prompt_tokens: stats.prompt_tokens,
        reused: stats.reused,
        generated: stats.generated,
        prefill_tps: stats.prefill_tps(),
        decode_tps: stats.decode_tps(),
        ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
        context: engine.info.context,
        cached: engine.cached(),
    })
}

#[tauri::command]
pub async fn phone_local_chat(
    local: State<'_, Local>,
    req: LocalChat,
    on_event: Channel<Event>,
) -> Res<()> {
    let send = move |e: Event| {
        let _ = on_event.send(e);
    };
    if let Some(p) = problem() {
        send(Event::Error { message: p });
        return Ok(());
    }
    if local.model().is_none() {
        send(Event::Error {
            message: "Download the model first.".into(),
        });
        return Ok(());
    }
    let stop = Arc::new(AtomicI32::new(0));
    {
        let mut r = local.running.lock().unwrap();
        if r.is_some() {
            send(Event::Error {
                message: "The phone is still answering.".into(),
            });
            return Ok(());
        }
        *r = Some((req.id, stop.clone()));
    }
    let t0 = Instant::now();
    let backend = local.backend();
    #[cfg(feature = "ondevice")]
    let out = {
        let local = local.inner().clone();
        let send = send.clone();
        tauri::async_runtime::spawn_blocking(move || {
            let progress = crate::work::Progress::begin("Answering on this phone", true);
            let send = |e: Event| {
                if let Event::Status { text } = &e {
                    progress.status(text);
                }
                send(e)
            };
            let path = local.adopt(&send)?;
            answer(&local, path, backend, req, stop, &send, &progress)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r)
    };
    #[cfg(not(feature = "ondevice"))]
    let out: Res<Run> = {
        let _ = (backend, req, stop);
        Err("This build of the app has no on-device runtime.".into())
    };
    *local.running.lock().unwrap() = None;
    match out {
        Ok(run) => {
            send(Event::Done {
                tokens: Some(run.generated as u64),
                ms: t0.elapsed().as_millis() as u64,
                ttft_ms: run.ttft_ms,
                tps: run.decode_tps,
            });
            *local.last.lock().unwrap() = Some(run);
        }
        Err(message) => send(Event::Error { message }),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pushed_or_downloaded_model_counts_only_when_complete() {
        let dir = std::env::temp_dir().join(format!("tachyon-local-{}", std::process::id()));
        let store = dir.join("store");
        let pushed = dir.join("pushed");
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&pushed).unwrap();
        let local = Local::new(store.clone(), Some(pushed.clone()), dir.join("local.json"));
        assert!(local.model().is_none());
        std::fs::File::create(pushed.join(MODEL.file))
            .unwrap()
            .set_len(MODEL.bytes - 1)
            .unwrap();
        assert!(local.model().is_none());
        std::fs::File::create(pushed.join(MODEL.file))
            .unwrap()
            .set_len(MODEL.bytes)
            .unwrap();
        assert_eq!(local.model(), Some(pushed.join(MODEL.file)));
        assert_eq!(local.backend(), "auto");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_pushed_file_is_kept_only_when_its_hash_matches() {
        let dir = std::env::temp_dir().join(format!("tachyon-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, tmp, dst) = (dir.join("src"), dir.join("tmp"), dir.join("dst"));
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        std::fs::write(&src, b"abc").unwrap();
        assert!(import(&src, &tmp, &dst, &abc.replace('b', "c")).is_err());
        assert!(!src.exists() && !tmp.exists() && !dst.exists());
        std::fs::write(&src, b"abc").unwrap();
        import(&src, &tmp, &dst, abc).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"abc");
        assert!(!src.exists() && !tmp.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
