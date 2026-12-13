use crate::config::Profile;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Ty {
    Switch,
    Toggle,
    Choice {
        options: &'static [&'static str],
    },
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
    },
    /// A number between `min` and `max`, shown as a slider from `low` to
    /// `high`.
    Slider {
        min: f64,
        max: f64,
        step: f64,
        low: &'static str,
        high: &'static str,
    },
    Text,
    Secret,
    Path {
        dir: bool,
    },
    Json,
    List,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Setting {
    pub key: &'static str,
    pub group: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    #[serde(flatten)]
    pub ty: Ty,
    pub default: &'static str,
    pub advanced: bool,
    /// The backends that read this setting.
    pub backends: &'static [&'static str],
    /// Read by the mesh worker the Server page starts, which runs on any
    /// backend, so a profile on any backend shows and checks it.
    pub worker: bool,
}

impl Setting {
    /// Whether `backend` reads this setting. A backend this app does not
    /// know is taken to read every setting.
    pub fn applies(&self, backend: &str) -> bool {
        !BACKENDS.contains(&backend) || self.backends.contains(&backend)
    }

    /// Whether a profile on `backend` uses this setting: its server reads
    /// it, or the mesh worker started from the Server page does.
    pub fn in_use(&self, backend: &str) -> bool {
        self.worker || self.applies(backend)
    }
}

/// The choices of `--backend`.
pub const BACKENDS: &[&str] = &["mlx", "cpu", "mock"];
/// The backends that load a checkpoint.
const MODEL: &[&str] = &["mlx", "cpu"];
const MLX: &[&str] = &["mlx"];
const CPU: &[&str] = &["cpu"];

pub const DEFAULT_ADDR: &str = "127.0.0.1:9000";
/// `mlx` on Apple Silicon Macs, the plain-Rust `cpu` backend elsewhere.
pub const DEFAULT_BACKEND: &str = if crate::sys::ENGINE_SUPPORTED {
    "mlx"
} else {
    "cpu"
};
pub const DEFAULT_MODEL_ID: &str = "qwen4-35b";
/// Where this computer listens when it is shared as a mesh worker.
pub const DEFAULT_WORKER_LISTEN: &str = "0.0.0.0:9101";

const fn s(
    key: &'static str,
    group: &'static str,
    label: &'static str,
    ty: Ty,
    default: &'static str,
    help: &'static str,
) -> Setting {
    Setting {
        key,
        group,
        label,
        help,
        ty,
        default,
        advanced: false,
        backends: BACKENDS,
        worker: false,
    }
}

const fn adv(mut x: Setting) -> Setting {
    x.advanced = true;
    x
}

const fn on(backends: &'static [&'static str], mut x: Setting) -> Setting {
    x.backends = backends;
    x
}

const fn worker(mut x: Setting) -> Setting {
    x.worker = true;
    x
}

const ON_OFF: &[&str] = &["on", "off"];

pub static SCHEMA: &[Setting] = &[
    s(
        "--addr",
        "Server",
        "Listen address",
        Ty::Text,
        DEFAULT_ADDR,
        "HOST:PORT on this computer (127.0.0.1) the server listens on. Other devices connect through Share on the network, with a token.",
    ),
    s(
        "--model-id",
        "Server",
        "Model id",
        Ty::Text,
        DEFAULT_MODEL_ID,
        "Id served in /v1/models; clients must send exactly this id.",
    ),
    s(
        "--backend",
        "Server",
        "Backend",
        Ty::Choice { options: BACKENDS },
        DEFAULT_BACKEND,
        "mlx runs the model on the Apple GPU; cpu runs it in plain Rust on any OS and CPU, much slower; mock answers without a model, for wiring up clients.",
    ),
    s(
        "--reasoning",
        "Server",
        "Reasoning in Chat Completions",
        Ty::Choice {
            options: &["inline", "field", "hidden"],
        },
        "inline",
        "inline: inside think tags in content; field: reasoning_content; hidden: dropped.",
    ),
    on(
        MODEL,
        s(
            "--model",
            "Model",
            "Checkpoint folder",
            Ty::Path { dir: true },
            "",
            "Folder with config.json, model.safetensors.index.json and tokenizer.json. Empty: the selected model on the Models page.",
        ),
    ),
    on(
        MODEL,
        adv(s(
            "--tokenizer",
            "Model",
            "Tokenizer file",
            Ty::Path { dir: false },
            "",
            "Overrides <checkpoint>/tokenizer.json.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_QSA",
            "Model",
            "Sparse attention past the indexer budget",
            Ty::Toggle,
            "1",
            "Picked-key attention for long prompts, as in the reference model. Needs Metal and the indexer weights.",
        ),
    ),
    on(
        MLX,
        s(
            "TACHYON_DENSE_LONG",
            "Model",
            "Dense fallback for long prompts",
            Ty::Int {
                min: 0,
                max: 1 << 30,
            },
            "0",
            "When sparse attention is off or unavailable: 1 = unlimited, N = up to N tokens, 0 = refuse. Diverges from the reference above the budget.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_DEVICE",
            "Model",
            "Device",
            Ty::Choice {
                options: &["gpu", "cpu"],
            },
            "gpu",
            "cpu forces the MLX CPU device (slow; for debugging).",
        )),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_DEVICE_SAMPLING",
            "Model",
            "Sample on the GPU",
            Ty::Toggle,
            "1",
            "Off moves plain sampling to the host.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_ANE_PREFILL",
            "Model",
            "Neural Engine prefill",
            Ty::Toggle,
            "0",
            "Experimental: splits prefill between the GPU and the Neural Engine. Needs the Core ML models from tools/ane.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_MEM_BUDGET",
            "Memory",
            "Memory budget, GB",
            Ty::Float { min: 1.0 },
            "",
            "Plan caches to fit this budget and stream cold experts from disk. Set it on Macs with less RAM than the model needs.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_MAX_CONTEXT",
            "Memory",
            "Max context, tokens",
            Ty::Int {
                min: 512,
                max: 1 << 22,
            },
            "",
            "Longest context the budget plan must hold.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_CACHE_LIMIT_MB",
            "Memory",
            "MLX buffer cache, MB",
            Ty::Int {
                min: 0,
                max: 1 << 20,
            },
            "1024",
            "Cap on MLX's cache of freed buffers.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_WIRED_MB",
            "Memory",
            "Wired limit, MB",
            Ty::Text,
            "",
            "MLX wired limit in MB, or max for the recommended working set.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_WEIGHTS_MMAP",
            "Memory",
            "Map weights without copying",
            Ty::Toggle,
            "0",
            "Maps weights as no-copy views instead of reading them (macOS).",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_MLOCK_WEIGHTS",
            "Memory",
            "Lock weights in RAM",
            Ty::Toggle,
            "0",
            "Keeps the weights resident under memory pressure; other apps get swapped instead.",
        ),
    ),
    on(
        MLX,
        s(
            "TACHYON_IDLE_CLEAR_CACHE",
            "Memory",
            "Free buffer cache when idle",
            Ty::Toggle,
            "0",
            "Returns MLX's freed-buffer cache to the system between requests.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "MLX_MAX_MB_PER_BUFFER",
            "Memory",
            "Command buffer size cap, MB",
            Ty::Int {
                min: 1,
                max: 1 << 16,
            },
            "2048",
            "MLX command-buffer size cap.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "MLX_MAX_OPS_PER_BUFFER",
            "Memory",
            "Command buffer op cap",
            Ty::Int {
                min: 1,
                max: 1 << 16,
            },
            "60",
            "MLX command-buffer op cap.",
        )),
    ),
    on(
        MODEL,
        s(
            "--nice",
            "Nice mode",
            "Share the computer",
            Ty::Switch,
            "",
            "Back off when other apps need memory, GPU or disk: pause between steps, drop caches, wait under pressure. Under critical memory the server exits and gives its memory back.",
        ),
    ),
    on(
        MODEL,
        s(
            "TACHYON_NICE_SHARE",
            "Nice mode",
            "Share of memory",
            Ty::Float { min: 0.05 },
            "0.5",
            "Share of physical memory the server should stay under before it drops caches.",
        ),
    ),
    on(
        MODEL,
        adv(s(
            "TACHYON_NICE_HOLD_S",
            "Nice mode",
            "Longest wait per request, s",
            Ty::Int { min: 0, max: 3600 },
            "60",
            "How long a request may wait while memory is short.",
        )),
    ),
    on(
        MODEL,
        adv(s(
            "TACHYON_NICE_CALM_S",
            "Nice mode",
            "Calm period, s",
            Ty::Int { min: 1, max: 600 },
            "5",
            "Seconds of calm before the server steps back up one level.",
        )),
    ),
    on(
        MODEL,
        adv(s(
            "TACHYON_NICE_EXIT_S",
            "Nice mode",
            "Exit under critical memory, s",
            Ty::Text,
            "5",
            "Seconds of critical memory before the server exits to free its memory; off never exits.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_NICE_GPU_PRIORITY",
            "Nice mode",
            "GPU queue priority",
            Ty::Text,
            "2",
            "Metal queue priority of the server's GPU work (1 is the default); off leaves it.",
        )),
    ),
    on(
        MLX,
        s(
            "--mesh",
            "Mesh",
            "Workers",
            Ty::List,
            "",
            "Other computers that hold part of the model, HOST:PORT, comma separated, in pipeline order; Find lists the ones shared as a worker from Tachyon's Server page. Or start each with `tachyon-cli worker --listen 0.0.0.0:9101 --cache DIR` on a Mac or `tachyon-worker --listen 0.0.0.0:9101 --cache DIR` on any CPU, with the same token: this computer sends each worker the layers it assigns, and the worker keeps them. Empty: the whole model runs here.",
        ),
    ),
    on(
        MLX,
        s(
            "--mesh-balance",
            "Mesh",
            "Speed or memory",
            Ty::Slider {
                min: 0.0,
                max: 1.0,
                step: 0.05,
                low: "Speed",
                high: "Save memory",
            },
            "0",
            "Speed keeps as many layers here as fit, and the workers stay idle while the whole model fits; save memory keeps as few here as the workers can take. Each computer the layers pass through adds a network round trip to every token.",
        ),
    ),
    worker(on(
        MLX,
        s(
            "TACHYON_MESH_TOKEN",
            "Mesh",
            "Mesh token",
            Ty::Secret,
            "",
            "Shared secret of at least 16 characters, the same here and on every worker; it encrypts and authenticates the links. Generate one, then copy it to the workers.",
        ),
    )),
    worker(s(
        "--listen",
        "Mesh",
        "Address as a worker",
        Ty::Text,
        DEFAULT_WORKER_LISTEN,
        "Where this computer listens when the Server page shares it as a mesh worker. Heads connect here with the mesh token above, and their Find lists it while it is shared.",
    )),
    worker(adv(s(
        "--mem-gb",
        "Mesh",
        "Memory offered as a worker, GB",
        Ty::Float { min: 1.0 },
        "",
        "Memory this computer gives a head's layers when it is shared as a worker; default: three quarters of RAM.",
    ))),
    worker(adv(s(
        "--cache-gb",
        "Mesh",
        "Disk for received layers, GB",
        Ty::Float { min: 1.0 },
        "",
        "Disk space for the layers heads send this computer when it is shared as a worker without their checkpoint; the layers of the head used longest ago go first. Default: the memory offered as a worker.",
    ))),
    on(
        MLX,
        adv(s(
            "--mesh-mem-gb",
            "Mesh",
            "Memory offered here, GB",
            Ty::Float { min: 1.0 },
            "",
            "Memory this computer gives its share of the layers; default: three quarters of RAM.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "--mesh-split",
            "Mesh",
            "Fixed split",
            Ty::Text,
            "",
            "Layer spans for this computer and then each worker, e.g. 0..20,20..40; replaces the slider.",
        )),
    ),
    on(
        CPU,
        adv(s(
            "RAYON_NUM_THREADS",
            "CPU backend",
            "Threads",
            Ty::Int { min: 1, max: 1024 },
            "",
            "Worker threads of the cpu backend; default: all cores.",
        )),
    ),
    on(
        CPU,
        adv(s(
            "TACHYON_PORTABLE_CHUNK",
            "CPU backend",
            "Prefill chunk, tokens",
            Ty::Int {
                min: 1,
                max: 1 << 20,
            },
            "256",
            "Prompt tokens the cpu backend prefills at a time.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_PREFIX",
            "Prefix cache",
            "Prefix reuse",
            Ty::Toggle,
            "1",
            "A prompt that extends an earlier one restores a snapshot and prefills only the new tokens.",
        ),
    ),
    on(
        MLX,
        s(
            "TACHYON_PREFIX_SLOTS",
            "Prefix cache",
            "Snapshots in RAM",
            Ty::Int { min: 0, max: 1024 },
            "8",
            "How many prompt snapshots stay in memory.",
        ),
    ),
    on(
        MLX,
        s(
            "TACHYON_PREFIX_BUDGET",
            "Prefix cache",
            "RAM snapshot budget, tokens",
            Ty::Int {
                min: 0,
                max: 1 << 24,
            },
            "131072",
            "Cap on the summed token length of RAM snapshots; the newest is always kept.",
        ),
    ),
    on(
        MLX,
        s(
            "TACHYON_PREFIX_DISK",
            "Prefix cache",
            "Snapshots on disk",
            Ty::Toggle,
            "1",
            "Keeps snapshots across restarts.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_PREFIX_DISK_DIR",
            "Prefix cache",
            "Disk snapshot folder",
            Ty::Path { dir: true },
            "~/.cache/tachyon/prefix",
            "Where on-disk snapshots live.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_PREFIX_DISK_GB",
            "Prefix cache",
            "Disk snapshot budget, GB",
            Ty::Int {
                min: 0,
                max: 1 << 16,
            },
            "16",
            "Total size of on-disk snapshots.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_PREFIX_DISK_RESERVE_GB",
            "Prefix cache",
            "Keep free on disk, GB",
            Ty::Int {
                min: 0,
                max: 1 << 16,
            },
            "8",
            "Stop writing snapshots when less than this would remain free.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_PREFILL_CHUNK",
            "Prefix cache",
            "Prefill chunk, tokens",
            Ty::Int {
                min: 16,
                max: 1 << 20,
            },
            "",
            "Prefill chunk length; default comes from the memory plan.",
        )),
    ),
    on(
        MLX,
        s(
            "TACHYON_DFLASH",
            "Speculative decoding",
            "DFlash draft folder",
            Ty::Path { dir: true },
            "",
            "Enables DFlash speculative rounds with this draft model. Output stays identical to plain greedy decoding.",
        ),
    ),
    on(
        MLX,
        adv(s(
            "TACHYON_MTP",
            "Speculative decoding",
            "MTP head folder",
            Ty::Path { dir: true },
            "",
            "Enables MTP rounds with this draft head (DFlash takes precedence).",
        )),
    ),
    on(
        MODEL,
        s(
            "TACHYON_SAMPLING_DEFAULTS",
            "Sampling",
            "Sampling defaults",
            Ty::Json,
            "",
            r#"JSON used when a request sets no sampling, e.g. {"temperature":1.0,"top_p":0.95,"top_k":20}. Unset: greedy."#,
        ),
    ),
    on(
        MODEL,
        adv(s(
            "TACHYON_SAMPLING_DEFAULTS_OFF",
            "Sampling",
            "Defaults with reasoning off",
            Ty::Json,
            "",
            "Overrides of the above for requests with reasoning off.",
        )),
    ),
    on(
        MODEL,
        s(
            "TACHYON_LOOP_GUARD",
            "Sampling",
            "Reasoning loop guard",
            Ty::Toggle,
            "1",
            "Closes a reasoning block that keeps repeating itself.",
        ),
    ),
    on(
        MODEL,
        adv(s(
            "TACHYON_LOOP_ESCALATE",
            "Sampling",
            "Loop escalation penalties",
            Ty::Json,
            "",
            r#"Penalties a detected loop switches to before reasoning is closed, e.g. {"presence_penalty":1.5}."#,
        )),
    ),
    s(
        "--mcp",
        "MCP",
        "MCP endpoint",
        Ty::Switch,
        "",
        "Serves read-only MCP tools at /mcp.",
    ),
    s(
        "--mcp-control",
        "MCP",
        "MCP control tools",
        Ty::Switch,
        "",
        "Adds MCP tools that change sampling defaults, caches, switches and steering.",
    ),
    s(
        "--mcp-token",
        "MCP",
        "MCP bearer token",
        Ty::Secret,
        "",
        "Required by /mcp when set; mandatory on a non-loopback address.",
    ),
    adv(s(
        "--mcp-host",
        "MCP",
        "Extra allowed hosts",
        Ty::List,
        "",
        "Additional Host header values accepted by /mcp, comma separated.",
    )),
    on(
        MLX,
        adv(s(
            "TACHYON_MCP_DATA_DIR",
            "MCP",
            "Steering data folder",
            Ty::Path { dir: true },
            "",
            "Folder MCP steering tools may read vector files from.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "--ablation",
            "Ablation",
            "Ablation sidecar",
            Ty::Path { dir: false },
            "",
            "Directional ablation sidecar applied at runtime.",
        )),
    ),
    on(
        MLX,
        adv(s(
            "--ablation-default",
            "Ablation",
            "Apply to the plain model id",
            Ty::Choice { options: ON_OFF },
            "on",
            "Whether the plain model id uses the sidecar; the other id is always served too.",
        )),
    ),
];

pub fn find(key: &str) -> Option<&'static Setting> {
    SCHEMA.iter().find(|x| x.key == key)
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Issue {
    pub key: String,
    pub error: bool,
    pub message: String,
}

fn issue(key: &str, error: bool, message: impl Into<String>) -> Issue {
    Issue {
        key: key.into(),
        error,
        message: message.into(),
    }
}

pub fn value<'a>(p: &'a Profile, key: &str) -> Option<&'a str> {
    p.values
        .get(key)
        .map(|v| v.trim())
        .filter(|v| !v.is_empty())
}

pub fn addr(p: &Profile) -> String {
    value(p, "--addr").unwrap_or(DEFAULT_ADDR).to_string()
}

pub fn model_id(p: &Profile) -> String {
    value(p, "--model-id")
        .unwrap_or(DEFAULT_MODEL_ID)
        .to_string()
}

pub fn backend(p: &Profile) -> String {
    value(p, "--backend").unwrap_or(DEFAULT_BACKEND).to_string()
}

pub fn switch_on(p: &Profile, key: &str) -> bool {
    matches!(value(p, key), Some("1" | "true" | "on"))
}

pub fn is_loopback(addr: &str) -> bool {
    let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host == "localhost" || host.starts_with("127.") || host == "::1"
}

pub fn validate(p: &Profile) -> Vec<Issue> {
    let mut out = Vec::new();
    let b = backend(p);
    let read = |key: &str| find(key).is_none_or(|s| s.in_use(&b));
    for (key, raw) in &p.values {
        let v = raw.trim();
        if v.is_empty() {
            continue;
        }
        let Some(setting) = find(key) else {
            out.push(issue(
                key,
                false,
                "not a known setting; passed through as is",
            ));
            continue;
        };
        // Reported once below, whatever the value: the backend never sees it.
        if !setting.in_use(&b) {
            continue;
        }
        match setting.ty {
            Ty::Toggle => {
                if v != "0" && v != "1" {
                    out.push(issue(key, true, "must be 0 or 1"));
                }
            }
            Ty::Switch => {}
            Ty::Choice { options } => {
                if !options.contains(&v) {
                    out.push(issue(
                        key,
                        true,
                        format!("must be one of {}", options.join(", ")),
                    ));
                }
            }
            Ty::Int { min, max } => match v.parse::<i64>() {
                Ok(n) if n < min || n > max => {
                    out.push(issue(key, true, format!("must be between {min} and {max}")))
                }
                Ok(_) => {}
                Err(_) => out.push(issue(key, true, "must be a whole number")),
            },
            Ty::Float { min } => match v.parse::<f64>() {
                Ok(n) if n.is_finite() && n >= min => {}
                _ => out.push(issue(key, true, format!("must be a number >= {min}"))),
            },
            Ty::Slider { min, max, .. } => match v.parse::<f64>() {
                Ok(n) if (min..=max).contains(&n) => {}
                _ => out.push(issue(
                    key,
                    true,
                    format!("must be a number from {min} to {max}"),
                )),
            },
            Ty::Json => match serde_json::from_str::<serde_json::Value>(v) {
                Ok(serde_json::Value::Object(_)) => {}
                Ok(_) => out.push(issue(key, true, "must be a JSON object")),
                Err(e) => out.push(issue(key, true, format!("invalid JSON: {e}"))),
            },
            Ty::Path { .. } => {
                if !crate::config::expand_home(v).exists() {
                    out.push(issue(key, false, "path does not exist"));
                }
            }
            Ty::Text | Ty::Secret | Ty::List => {}
        }
    }
    for key in ["TACHYON_NICE_EXIT_S", "TACHYON_NICE_GPU_PRIORITY"] {
        if read(key)
            && let Some(v) = value(p, key)
            && v != "off"
            && v.parse::<u32>().is_err()
        {
            out.push(issue(key, true, "must be a whole number or off"));
        }
    }
    if backend(p) == "mlx" && !crate::sys::ENGINE_SUPPORTED {
        out.push(issue(
            "--backend",
            true,
            "mlx needs an Apple Silicon Mac; use cpu on this computer",
        ));
    }
    if read("TACHYON_WIRED_MB")
        && let Some(w) = value(p, "TACHYON_WIRED_MB")
        && w != "max"
        && w.parse::<u64>().is_err()
    {
        out.push(issue(
            "TACHYON_WIRED_MB",
            true,
            "must be a number of MB or max",
        ));
    }
    let a = addr(p);
    match a.rsplit_once(':').map(|(_, port)| port.parse::<u16>()) {
        Some(Ok(port)) if port > 0 => {}
        _ => out.push(issue("--addr", true, "must be HOST:PORT")),
    }
    match host_port(&worker_listen(p)) {
        None => out.push(issue("--listen", true, "must be HOST:PORT")),
        Some((_, port)) if host_port(&a).is_some_and(|(_, own)| own == port) => out.push(issue(
            "--listen",
            false,
            format!("the server listens on port {port} too; a worker cannot start while it does"),
        )),
        Some(_) => {}
    }
    if !is_loopback(&a) {
        out.push(issue(
            "--addr",
            true,
            "must be on this computer (127.0.0.1); to reach the server from other devices turn on Share on the network",
        ));
    }
    if read("--ablation-default")
        && value(p, "--ablation-default").is_some()
        && value(p, "--ablation").is_none()
    {
        out.push(issue(
            "--ablation-default",
            true,
            "needs an ablation sidecar",
        ));
    }
    validate_mesh(p, &mut out);
    // Last, so an error on the same key is the one a row shows.
    for (key, raw) in &p.values {
        if let Some(s) = find(key)
            && !raw.trim().is_empty()
            && !s.in_use(&b)
        {
            out.push(issue(key, false, ignored(s, &b)));
        }
    }
    out
}

/// Why a value set for `s` does nothing on `backend`.
fn ignored(s: &Setting, backend: &str) -> String {
    let why = match (s.key, backend) {
        ("TACHYON_MEM_BUDGET", "cpu") => {
            "the cpu backend maps the checkpoint and reads what does not fit in memory from disk"
                .to_string()
        }
        _ => format!("it applies to {}", s.backends.join(" and ")),
    };
    format!("ignored by the {backend} backend and left out of the command: {why}")
}

/// `HOST:PORT` split into a non-empty host and a non-zero port.
fn host_port(s: &str) -> Option<(&str, u16)> {
    let (h, port) = s.rsplit_once(':')?;
    let port = port.parse::<u16>().ok().filter(|n| *n > 0)?;
    (!h.is_empty()).then_some((h, port))
}

pub fn worker_listen(p: &Profile) -> String {
    value(p, "--listen")
        .unwrap_or(DEFAULT_WORKER_LISTEN)
        .to_string()
}

/// Worker addresses of the mesh; empty when the model runs here alone.
pub fn mesh_workers(p: &Profile) -> Vec<&str> {
    value(p, "--mesh")
        .map(|v| v.split([',', ' ']).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default()
}

const MESH_KEYS: &[&str] = &[
    "--mesh-balance",
    "--mesh-mem-gb",
    "--mesh-split",
    "TACHYON_MESH_TOKEN",
];
/// Settings of this computer as a mesh worker; `serve` never gets them.
const WORKER_KEYS: &[&str] = &["--listen", "--mem-gb", "--cache-gb"];
const MIN_MESH_TOKEN: usize = 16;

fn validate_mesh(p: &Profile, out: &mut Vec<Issue>) {
    let workers = mesh_workers(p);
    if workers.is_empty() {
        return;
    }
    if let Some(w) = workers.iter().find(|w| host_port(w).is_none()) {
        out.push(issue("--mesh", true, format!("{w} is not HOST:PORT")));
    }
    if value(p, "TACHYON_MESH_TOKEN").is_none_or(|t| t.len() < MIN_MESH_TOKEN) {
        out.push(issue(
            "TACHYON_MESH_TOKEN",
            true,
            format!("the mesh needs a token of at least {MIN_MESH_TOKEN} characters, the same on every worker"),
        ));
    }
    if backend(p) != "mlx" {
        out.push(issue("--backend", true, "the mesh runs on the mlx backend"));
    }
    if value(p, "--ablation").is_some() {
        out.push(issue(
            "--ablation",
            true,
            "needs the whole model on one computer; clear the mesh workers",
        ));
    }
    if value(p, "--mesh-split").is_some() && value(p, "--mesh-balance").is_some() {
        out.push(issue(
            "--mesh-balance",
            false,
            "ignored: the fixed split decides",
        ));
    }
}

/// What keeps this computer from starting as a mesh worker: its own
/// settings and the token. The rest of the profile does not matter here.
pub fn validate_worker(p: &Profile) -> Vec<Issue> {
    let mut out: Vec<Issue> = validate(p)
        .into_iter()
        .filter(|i| i.error && WORKER_KEYS.contains(&i.key.as_str()))
        .collect();
    if value(p, "TACHYON_MESH_TOKEN").is_none_or(|t| t.len() < MIN_MESH_TOKEN) {
        out.push(issue(
            "TACHYON_MESH_TOKEN",
            true,
            format!("a worker needs the head's mesh token, at least {MIN_MESH_TOKEN} characters"),
        ));
    }
    out
}

/// `tachyon-cli worker` arguments and environment that share this computer
/// as a mesh worker; `portable` makes them `tachyon-worker`'s, which has no
/// subcommand. `checkpoint` is this computer's copy, if it has one; the
/// layers of a head with another checkpoint go to `cache`. The token goes to
/// the environment only.
pub fn compose_worker(
    p: &Profile,
    checkpoint: Option<&str>,
    cache: &str,
    portable: bool,
) -> Launch {
    let mut args: Vec<String> = Vec::new();
    if !portable {
        args.push("worker".into());
    }
    args.extend(["--listen".into(), worker_listen(p)]);
    if let Some(c) = checkpoint {
        args.extend(["--model".into(), c.into()]);
    }
    args.extend(["--cache".into(), cache.into()]);
    for key in ["--cache-gb", "--mem-gb"] {
        if let Some(g) = value(p, key) {
            args.extend([key.into(), g.into()]);
        }
    }
    let env = value(p, "TACHYON_MESH_TOKEN")
        .map(|t| vec![("TACHYON_MESH_TOKEN".to_string(), t.to_string())])
        .unwrap_or_default();
    Launch { args, env }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Launch {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// Turns a profile into `tachyon-cli` arguments and environment. Unset
/// values are left out so the server's own defaults apply, and so are
/// settings the profile's backend does not read; `--addr`,
/// `--model-id` and the checkpoint are always explicit so this app and the
/// server agree on them.
pub fn compose(p: &Profile, checkpoint: Option<&str>) -> Launch {
    let mut args = vec!["serve".to_string()];
    let mut env = Vec::new();
    args.push("--addr".into());
    args.push(addr(p));
    args.push("--model-id".into());
    args.push(model_id(p));
    let model = value(p, "--model")
        .map(str::to_string)
        .or_else(|| checkpoint.map(str::to_string));
    if backend(p) != "mock"
        && let Some(m) = model
    {
        args.push("--model".into());
        args.push(crate::config::expand_home(&m).display().to_string());
    }
    let b = backend(p);
    let mesh = !mesh_workers(p).is_empty() && find("--mesh").is_some_and(|s| s.applies(&b));
    let split = value(p, "--mesh-split").is_some();
    for (key, raw) in &p.values {
        let v = raw.trim();
        if v.is_empty()
            || matches!(key.as_str(), "--addr" | "--model-id" | "--model")
            || WORKER_KEYS.contains(&key.as_str())
        {
            continue;
        }
        if MESH_KEYS.contains(&key.as_str()) && (!mesh || (split && key == "--mesh-balance")) {
            continue;
        }
        let setting = find(key);
        // Keys the backend does not read stay out; `validate` says so.
        if setting.is_some_and(|s| !s.applies(&b)) {
            continue;
        }
        if let Some(var) = secret_env(key) {
            env.push((var.to_string(), v.to_string()));
            continue;
        }
        if key.starts_with("--") {
            match setting.map(|x| x.ty) {
                Some(Ty::Switch) => {
                    if switch_on(p, key) {
                        args.push(key.clone());
                    }
                }
                Some(Ty::List) => {
                    for item in v.split([',', ' ']).filter(|x| !x.is_empty()) {
                        args.push(key.clone());
                        args.push(item.to_string());
                    }
                }
                Some(Ty::Path { .. }) => {
                    args.push(key.clone());
                    args.push(crate::config::expand_home(v).display().to_string());
                }
                _ => {
                    args.push(key.clone());
                    args.push(v.to_string());
                }
            }
        } else {
            let v = match setting.map(|x| x.ty) {
                Some(Ty::Path { .. }) => crate::config::expand_home(v).display().to_string(),
                _ => v.to_string(),
            };
            env.push((key.clone(), v));
        }
    }
    if mesh && !split && value(p, "--mesh-balance").is_none() {
        args.push("--mesh-balance".into());
        args.push(find("--mesh-balance").map_or("0", |x| x.default).into());
    }
    Launch { args, env }
}

/// Secret flags the engine also reads from the environment. They are passed
/// there, so the value never shows in the process list or the log.
fn secret_env(key: &str) -> Option<&'static str> {
    match key {
        "--mcp-token" => Some("TACHYON_MCP_TOKEN"),
        _ => None,
    }
}

pub fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=@,+%".contains(c))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', r"'\''"))
    }
}

pub fn preview(binary: &str, launch: &Launch, mask_secrets: bool) -> String {
    let mut parts = Vec::new();
    for (k, v) in &launch.env {
        let secret = ["--mcp-token"]
            .iter()
            .any(|f| secret_env(f) == Some(k.as_str()))
            || find(k).is_some_and(|x| x.ty == Ty::Secret);
        if secret && mask_secrets {
            parts.push(format!("{k}='***'"));
        } else {
            parts.push(format!("{k}={}", shell_quote(v)));
        }
    }
    parts.push(shell_quote(binary));
    let mut hide_next = false;
    for a in &launch.args {
        if hide_next && mask_secrets {
            parts.push("'***'".into());
        } else {
            parts.push(shell_quote(a));
        }
        hide_next = find(a).is_some_and(|x| x.ty == Ty::Secret);
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(pairs: &[(&str, &str)]) -> Profile {
        Profile {
            values: pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        }
    }

    #[test]
    fn compose_keeps_defaults_out_and_explicit_routing_in() {
        let p = profile(&[
            ("--backend", "mlx"),
            ("TACHYON_PREFIX", "0"),
            ("TACHYON_MEM_BUDGET", ""),
            ("--mcp", "1"),
            ("--mcp-control", "0"),
            ("--mcp-host", "a.local, b.local"),
            ("--reasoning", "field"),
        ]);
        let l = compose(&p, Some("/m/qwen"));
        assert_eq!(
            l.args,
            [
                "serve",
                "--addr",
                DEFAULT_ADDR,
                "--model-id",
                DEFAULT_MODEL_ID,
                "--model",
                "/m/qwen",
                "--backend",
                "mlx",
                "--mcp",
                "--mcp-host",
                "a.local",
                "--mcp-host",
                "b.local",
                "--reasoning",
                "field",
            ]
        );
        assert_eq!(l.env, [("TACHYON_PREFIX".to_string(), "0".to_string())]);
    }

    #[test]
    fn nice_mode_is_a_flag_with_checked_values() {
        let p = profile(&[
            ("--nice", "1"),
            ("TACHYON_NICE_EXIT_S", "off"),
            ("TACHYON_NICE_SHARE", "0.4"),
        ]);
        let l = compose(&p, Some("/m/qwen"));
        assert!(l.args.iter().any(|a| a == "--nice"));
        assert!(
            l.env
                .contains(&("TACHYON_NICE_EXIT_S".into(), "off".into()))
        );
        assert!(validate(&p).iter().all(|i| !i.error));
        let bad = profile(&[("--backend", "mlx"), ("TACHYON_NICE_GPU_PRIORITY", "high")]);
        assert!(
            validate(&bad)
                .iter()
                .any(|i| i.key == "TACHYON_NICE_GPU_PRIORITY" && i.error)
        );
    }

    #[test]
    fn cpu_backend_gets_the_checkpoint() {
        let l = compose(&profile(&[("--backend", "cpu")]), Some("/m/qwen"));
        assert!(l.args.windows(2).any(|w| w == ["--backend", "cpu"]));
        assert!(l.args.windows(2).any(|w| w == ["--model", "/m/qwen"]));
    }

    #[test]
    fn mock_backend_never_gets_a_checkpoint() {
        let l = compose(&profile(&[("--backend", "mock")]), Some("/m/qwen"));
        assert!(!l.args.contains(&"--model".to_string()));
        assert!(l.args.windows(2).any(|w| w == ["--backend", "mock"]));
    }

    #[test]
    fn validate_flags_bad_values_and_cross_rules() {
        let p = profile(&[
            ("--backend", "mlx"),
            ("TACHYON_PREFIX", "yes"),
            ("TACHYON_SAMPLING_DEFAULTS", "[1]"),
            ("TACHYON_PREFIX_SLOTS", "x"),
            ("--addr", "0.0.0.0:9000"),
            ("--mcp", "1"),
            ("--ablation-default", "off"),
            ("TACHYON_WIRED_MB", "lots"),
        ]);
        let keys: Vec<_> = validate(&p)
            .into_iter()
            .filter(|i| i.error)
            .map(|i| i.key)
            .collect();
        for k in [
            "TACHYON_PREFIX",
            "TACHYON_SAMPLING_DEFAULTS",
            "TACHYON_PREFIX_SLOTS",
            "--addr",
            "--ablation-default",
            "TACHYON_WIRED_MB",
        ] {
            assert!(keys.contains(&k.to_string()), "{k} missing from {keys:?}");
        }
        assert!(
            validate(&profile(&[("--addr", "127.0.0.1:9000"), ("--mcp", "1")]))
                .iter()
                .all(|i| !i.error)
        );
    }

    #[test]
    fn secrets_go_to_the_environment_and_stay_masked() {
        let l = compose(
            &profile(&[("--mcp", "1"), ("--mcp-token", "s3cret")]),
            Some("/m/qwen"),
        );
        assert!(
            l.args
                .iter()
                .all(|a| !a.contains("s3cret") && a != "--mcp-token")
        );
        assert!(
            l.env
                .contains(&("TACHYON_MCP_TOKEN".to_string(), "s3cret".to_string()))
        );
        let shown = preview("/bin/tachyon-cli", &l, true);
        assert!(!shown.contains("s3cret"));
        assert!(shown.contains("TACHYON_MCP_TOKEN='***'"));
    }

    #[test]
    fn mesh_needs_workers_and_a_token_and_always_gets_a_balance() {
        let alone = compose(
            &profile(&[("--mesh-balance", "0.5"), ("TACHYON_MESH_TOKEN", "t")]),
            Some("/m"),
        );
        assert!(!alone.args.iter().any(|a| a.starts_with("--mesh")));
        assert!(alone.env.is_empty(), "no mesh, no token in the environment");

        let token = &"t".repeat(20);
        let p = profile(&[
            ("--backend", "mlx"),
            ("--mesh", "a:9101, b:9101"),
            ("TACHYON_MESH_TOKEN", token),
        ]);
        // mlx needs Apple Silicon; elsewhere the backend row is the one error.
        let errors: Vec<_> = validate(&p)
            .into_iter()
            .filter(|i| i.error)
            .map(|i| i.key)
            .collect();
        let expected: &[&str] = if crate::sys::ENGINE_SUPPORTED {
            &[]
        } else {
            &["--backend"]
        };
        assert_eq!(errors, expected);
        let l = compose(&p, Some("/m"));
        let tail = l
            .args
            .iter()
            .skip_while(|a| !a.starts_with("--mesh"))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            tail,
            [
                "--mesh",
                "a:9101",
                "--mesh",
                "b:9101",
                "--mesh-balance",
                "0"
            ]
        );
        assert!(
            l.env
                .contains(&("TACHYON_MESH_TOKEN".to_string(), token.to_string()))
        );
        assert!(!preview("/bin/tachyon-cli", &l, true).contains(token));

        let split = profile(&[
            ("--backend", "mlx"),
            ("--mesh", "a:9101"),
            ("--mesh-split", "0..20,20..40"),
            ("--mesh-balance", "1"),
            ("TACHYON_MESH_TOKEN", token),
        ]);
        let l = compose(&split, Some("/m"));
        assert!(!l.args.iter().any(|a| a == "--mesh-balance"));
        assert!(
            validate(&split)
                .iter()
                .any(|i| i.key == "--mesh-balance" && !i.error)
        );

        let bad = profile(&[
            ("--backend", "mlx"),
            ("--mesh", "a"),
            ("--mesh-balance", "2"),
            ("TACHYON_MESH_TOKEN", "short"),
        ]);
        let keys: Vec<_> = validate(&bad)
            .into_iter()
            .filter(|i| i.error)
            .map(|i| i.key)
            .collect();
        for k in ["--mesh", "--mesh-balance", "TACHYON_MESH_TOKEN"] {
            assert!(keys.iter().any(|x| x == k), "{k} not flagged: {keys:?}");
        }
    }

    #[test]
    fn worker_compose_passes_only_its_own_settings_and_hides_the_token() {
        let token = &"w".repeat(32);
        let p = profile(&[
            ("--listen", "0.0.0.0:9200"),
            ("--mem-gb", "24"),
            ("TACHYON_MESH_TOKEN", token),
            ("--mesh", "a:9101"),
            ("--reasoning", "field"),
            ("TACHYON_PREFIX", "0"),
        ]);
        let l = compose_worker(&p, Some("/m/qwen"), "/d/mesh-cache", false);
        assert_eq!(
            l.args,
            [
                "worker",
                "--listen",
                "0.0.0.0:9200",
                "--model",
                "/m/qwen",
                "--cache",
                "/d/mesh-cache",
                "--mem-gb",
                "24"
            ]
        );
        assert_eq!(
            l.env,
            [("TACHYON_MESH_TOKEN".to_string(), token.to_string())]
        );
        let shown = preview("/bin/tachyon-cli", &l, true);
        assert!(!shown.contains(token.as_str()), "{shown}");
        assert!(shown.contains("TACHYON_MESH_TOKEN='***'"));

        let bare = profile(&[("TACHYON_MESH_TOKEN", token), ("--cache-gb", "50")]);
        let portable = compose_worker(&bare, None, "/d/c", true);
        assert_eq!(
            portable.args,
            [
                "--listen",
                DEFAULT_WORKER_LISTEN,
                "--cache",
                "/d/c",
                "--cache-gb",
                "50"
            ]
        );

        let serve = compose(&p, Some("/m/qwen"));
        assert!(
            !serve
                .args
                .iter()
                .any(|a| a == "--listen" || a == "--mem-gb" || a == "0.0.0.0:9200"),
            "{:?}",
            serve.args
        );
        let serve = compose(&bare, Some("/m/qwen"));
        assert!(
            !serve.args.iter().any(|a| a == "--cache-gb"),
            "{:?}",
            serve.args
        );
        assert!(
            serve
                .env
                .iter()
                .all(|(k, _)| k != "--mem-gb" && k != "--listen")
        );
    }

    #[test]
    fn worker_validation_needs_a_token_and_its_own_settings_only() {
        let token = &"w".repeat(16);
        let ok = profile(&[
            ("TACHYON_MESH_TOKEN", token),
            ("TACHYON_SAMPLING_DEFAULTS", "[1]"),
        ]);
        assert!(
            validate_worker(&ok).is_empty(),
            "{:?}",
            validate_worker(&ok)
        );
        assert!(
            validate(&ok)
                .iter()
                .any(|i| i.key == "TACHYON_SAMPLING_DEFAULTS" && i.error)
        );

        let none = validate_worker(&profile(&[]));
        assert_eq!(
            none.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(),
            ["TACHYON_MESH_TOKEN"]
        );
        assert!(
            validate_worker(&profile(&[("TACHYON_MESH_TOKEN", "short")]))
                .iter()
                .any(|i| i.key == "TACHYON_MESH_TOKEN")
        );

        let bad = profile(&[
            ("TACHYON_MESH_TOKEN", token),
            ("--listen", "9101"),
            ("--mem-gb", "0.5"),
        ]);
        let mut keys: Vec<_> = validate_worker(&bad).into_iter().map(|i| i.key).collect();
        keys.sort();
        assert_eq!(keys, ["--listen", "--mem-gb"]);
        assert!(
            validate_worker(&profile(&[
                ("TACHYON_MESH_TOKEN", token),
                ("--listen", ":9101")
            ]))
            .iter()
            .any(|i| i.key == "--listen")
        );

        let clash = profile(&[("--addr", "0.0.0.0:9101"), ("TACHYON_MESH_TOKEN", token)]);
        let i = validate(&clash)
            .into_iter()
            .find(|i| i.key == "--listen")
            .expect("port clash noted");
        assert!(!i.error, "the server may still start: {i:?}");
        assert!(validate_worker(&clash).is_empty());
    }

    #[test]
    fn preview_masks_secrets_and_quotes() {
        let l = Launch {
            args: vec!["serve".into(), "--mcp-token".into(), "s3cret".into()],
            env: vec![("TACHYON_SAMPLING_DEFAULTS".into(), r#"{"top_k":20}"#.into())],
        };
        let shown = preview("/bin/tachyon-cli", &l, true);
        assert!(!shown.contains("s3cret"));
        assert!(shown.starts_with(r#"TACHYON_SAMPLING_DEFAULTS='{"top_k":20}'"#));
        assert!(preview("/bin/tachyon-cli", &l, false).ends_with("s3cret"));
    }

    #[test]
    fn loopback_detection() {
        assert!(is_loopback("127.0.0.1:9000"));
        assert!(is_loopback("localhost:1"));
        assert!(is_loopback("[::1]:9000"));
        assert!(!is_loopback("0.0.0.0:9000"));
        assert!(!is_loopback("192.168.1.2:9000"));
    }

    #[test]
    fn keys_the_backend_ignores_warn_and_stay_out_of_the_command() {
        let p = profile(&[
            ("--backend", "cpu"),
            ("TACHYON_MEM_BUDGET", "8"),
            ("TACHYON_CACHE_LIMIT_MB", "lots"),
            ("TACHYON_WIRED_MB", "lots"),
            ("--ablation-default", "off"),
            ("TACHYON_PREFIX", "0"),
            ("--mesh-balance", "0.5"),
            ("RAYON_NUM_THREADS", "4"),
            ("TACHYON_SAMPLING_DEFAULTS", r#"{"temperature":0.6}"#),
            ("--nice", "1"),
        ]);
        let issues = validate(&p);
        assert!(issues.iter().all(|i| !i.error), "{issues:?}");
        let warned: Vec<_> = issues.iter().map(|i| i.key.as_str()).collect();
        assert_eq!(
            warned,
            [
                "--ablation-default",
                "--mesh-balance",
                "TACHYON_CACHE_LIMIT_MB",
                "TACHYON_MEM_BUDGET",
                "TACHYON_PREFIX",
                "TACHYON_WIRED_MB"
            ]
        );
        let budget = issues
            .iter()
            .find(|i| i.key == "TACHYON_MEM_BUDGET")
            .unwrap();
        assert!(
            budget
                .message
                .contains("reads what does not fit in memory from disk"),
            "{}",
            budget.message
        );
        let l = compose(&p, Some("/m/qwen"));
        let keys: Vec<_> = l.env.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["RAYON_NUM_THREADS", "TACHYON_SAMPLING_DEFAULTS"]);
        assert_eq!(
            l.args[5..],
            ["--model", "/m/qwen", "--backend", "cpu", "--nice"]
        );

        let mlx = profile(&[
            ("--backend", "mlx"),
            ("TACHYON_PORTABLE_CHUNK", "64"),
            ("TACHYON_MEM_BUDGET", "8"),
        ]);
        assert!(
            validate(&mlx)
                .iter()
                .any(|i| i.key == "TACHYON_PORTABLE_CHUNK" && !i.error)
        );
        assert!(!validate(&mlx).iter().any(|i| i.key == "TACHYON_MEM_BUDGET"));
        assert_eq!(
            compose(&mlx, None).env,
            [("TACHYON_MEM_BUDGET".to_string(), "8".to_string())]
        );

        let mock = profile(&[
            ("--backend", "mock"),
            ("--nice", "1"),
            ("--tokenizer", "/t.json"),
            ("--mcp", "1"),
        ]);
        let warned: Vec<_> = validate(&mock)
            .into_iter()
            .filter(|i| !i.error)
            .map(|i| i.key)
            .collect();
        assert_eq!(warned, ["--nice", "--tokenizer"]);
        assert_eq!(
            compose(&mock, Some("/m")).args[5..],
            ["--backend", "mock", "--mcp"]
        );
    }

    #[test]
    fn a_mesh_left_on_a_cpu_profile_is_refused_and_never_composed() {
        let token = &"t".repeat(20);
        let p = profile(&[
            ("--backend", "cpu"),
            ("--mesh", "a:9101"),
            ("TACHYON_MESH_TOKEN", token),
        ]);
        assert!(validate(&p).iter().any(|i| i.key == "--backend" && i.error));
        let l = compose(&p, Some("/m"));
        assert!(
            !l.args.iter().any(|a| a.starts_with("--mesh")),
            "{:?}",
            l.args
        );
        assert!(l.env.is_empty());
    }

    #[test]
    fn worker_settings_are_shown_and_checked_on_every_backend_and_kept_from_serve() {
        let token = &"t".repeat(20);
        for b in BACKENDS {
            let p = profile(&[
                ("--backend", b),
                ("TACHYON_MESH_TOKEN", token),
                ("--listen", "0.0.0.0:9101"),
                ("--mem-gb", "0.5"),
                ("--cache-gb", "4"),
            ]);
            let issues = validate(&p);
            assert!(
                issues.iter().any(|i| i.key == "--mem-gb" && i.error),
                "{b}: {issues:?}"
            );
            assert!(
                !issues.iter().any(|i| i.message.contains("ignored")),
                "{b}: {issues:?}"
            );
            for k in ["TACHYON_MESH_TOKEN", "--listen", "--mem-gb", "--cache-gb"] {
                assert!(find(k).is_some_and(|s| s.in_use(b)), "{b}: {k}");
            }
            let l = compose(&p, Some("/m"));
            assert!(l.env.is_empty(), "{b}: {:?}", l.env);
            assert!(
                !l.args
                    .iter()
                    .any(|a| ["--listen", "--mem-gb", "--cache-gb"].contains(&a.as_str())),
                "{b}: {:?}",
                l.args
            );
        }
        assert!(
            !find("TACHYON_MESH_TOKEN").unwrap().applies("cpu"),
            "only an mlx head reads it in serve"
        );
    }

    #[test]
    fn every_setting_names_backends_it_can_run_on() {
        for s in SCHEMA {
            assert!(
                !s.backends.is_empty() && s.backends.iter().all(|b| BACKENDS.contains(b)),
                "{}",
                s.key
            );
            assert!(s.applies("neon-i8"), "an unknown backend reads {}", s.key);
        }
    }

    /// Every environment variable and flag in the schema must still be read
    /// by the engine sources, so a rename there fails here instead of
    /// silently doing nothing.
    #[test]
    fn schema_matches_engine_sources() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut text = String::new();
        fn walk(dir: &std::path::Path, out: &mut String) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for e in rd.flatten() {
                let p = e.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if p.is_dir() {
                    if name != "target" && name != "tachyon-desktop" && !name.starts_with('.') {
                        walk(&p, out);
                    }
                } else if matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("rs" | "cc" | "h" | "mm")
                ) {
                    out.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
                }
            }
        }
        walk(&root, &mut text);
        if !text.contains("fn serve(") {
            eprintln!("engine sources not found next to this crate; skipping");
            return;
        }
        let missing: Vec<_> = SCHEMA
            .iter()
            // Read by the MLX and rayon libraries, not by tachyon's sources.
            .filter(|x| !x.key.starts_with("MLX_") && !x.key.starts_with("RAYON_"))
            .filter(|x| !text.contains(&format!("\"{}\"", x.key)))
            .map(|x| x.key)
            .collect();
        assert!(
            missing.is_empty(),
            "settings not found in engine sources: {missing:?}"
        );
    }

    /// The cpu rows of the Settings page match what `tachyon-cli serve
    /// --backend cpu` can run: a build with only the `portable` feature,
    /// which leaves out every item gated on `mlx` or `mesh`. A setting marked
    /// for cpu must be read there; a setting marked otherwise must not be,
    /// unless it is listed below as read without effect.
    #[test]
    fn cpu_settings_match_the_cpu_build() {
        use std::path::Path;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut text = String::new();
        let mut done: Vec<String> = Vec::new();
        let mut queue = vec!["tachyon-cli".to_string(), "tachyon-portable".to_string()];
        while let Some(krate) = queue.pop() {
            if done.contains(&krate) {
                continue;
            }
            let src = root.join(&krate).join("src");
            let entry = if src.join("lib.rs").is_file() {
                src.join("lib.rs")
            } else {
                src.join("main.rs")
            };
            module_text(&entry, &mut text);
            queue.extend(path_deps(&root.join(&krate).join("Cargo.toml")));
            done.push(krate);
        }
        if !text.contains("fn serve(") {
            eprintln!("engine sources not found next to this crate; skipping");
            return;
        }
        let inert = [
            (
                "TACHYON_MEM_BUDGET",
                "`plan` and `doctor` read it; the cpu backend takes no budget",
            ),
            (
                "TACHYON_DEVICE_SAMPLING",
                "the portable graph has no device sampling",
            ),
            (
                "TACHYON_IDLE_CLEAR_CACHE",
                "only the mlx idle tick of tachyon-cli acts on it",
            ),
            (
                "TACHYON_NICE_GPU_PRIORITY",
                "it sets the priority of the MLX GPU queue",
            ),
            (
                "TACHYON_MCP_DATA_DIR",
                "its vectors feed interventions, which the portable graph refuses",
            ),
            (
                "TACHYON_PREFIX_DISK",
                "only `doctor` reads it here; the cpu backend has no prefix snapshots",
            ),
            (
                "TACHYON_PREFIX_DISK_DIR",
                "only `doctor` reads it here; the cpu backend has no prefix snapshots",
            ),
            (
                "TACHYON_PREFIX_DISK_RESERVE_GB",
                "only `doctor` reads it here; the cpu backend has no prefix snapshots",
            ),
            (
                "TACHYON_MAX_CONTEXT",
                "the crash bundle allow-list names it; portable serve never reads it",
            ),
            (
                "MLX_MAX_MB_PER_BUFFER",
                "set by tachyon_core::mlx_env before MLX initialises; the cpu backend never calls it",
            ),
            (
                "MLX_MAX_OPS_PER_BUFFER",
                "set by tachyon_core::mlx_env before MLX initialises; the cpu backend never calls it",
            ),
            (
                "--ablation",
                "parsed, then refused unless the backend is mlx",
            ),
            ("--ablation-default", "parsed with --ablation"),
        ];
        let wrong: Vec<_> = SCHEMA
            .iter()
            // Read by the rayon library, not by tachyon's sources.
            .filter(|s| !s.key.starts_with("RAYON_"))
            // Read by the workers the Server page starts, never by serve.
            .filter(|s| !WORKER_KEYS.contains(&s.key))
            .filter(|s| {
                let found = text.contains(&format!("\"{}\"", s.key));
                let no_effect = inert.iter().any(|(k, _)| *k == s.key);
                !matches!(
                    (s.applies("cpu"), found, no_effect),
                    (true, true, false) | (false, false, false) | (false, true, true)
                )
            })
            .map(|s| s.key)
            .collect();
        assert!(
            wrong.is_empty(),
            "backends of these settings disagree with the cpu build: {wrong:?}"
        );
    }

    /// The backends of each `TACHYON_*` setting agree with the engine's knob
    /// registry, which words them differently: `any` is every engine backend
    /// (mock runs none), `portable` is cpu, and the mesh head runs on mlx.
    #[test]
    fn backends_match_the_knob_registry() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-core/src/knobs.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            eprintln!("knob registry not found next to this crate; skipping");
            return;
        };
        let knobs: Vec<serde_json::Value> = serde_json::from_str(&text).expect("knobs.json");
        // Read on every backend, but its vectors only feed interventions,
        // which the cpu backend refuses.
        let narrower = ["TACHYON_MCP_DATA_DIR"];
        let mut wrong = Vec::new();
        for s in SCHEMA.iter().filter(|s| s.key.starts_with("TACHYON_")) {
            let Some(k) = knobs.iter().find(|k| k["name"] == s.key) else {
                wrong.push(format!("{} is not in the registry", s.key));
                continue;
            };
            let mut want: Vec<&str> = k["backends"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|b| b.as_str())
                .flat_map(|b| match b {
                    "any" => &["mlx", "cpu"][..],
                    "portable" => &["cpu"][..],
                    "mlx" | "mesh" => &["mlx"][..],
                    _ => &[][..],
                })
                .copied()
                .collect();
            want.sort();
            want.dedup();
            let mut have = s.backends.to_vec();
            have.sort();
            if (have == want) == narrower.contains(&s.key) {
                wrong.push(format!("{}: {have:?}, registry {want:?}", s.key));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Workspace crates a manifest depends on, optional ones and dev or
    /// build dependencies left out.
    fn path_deps(manifest: &std::path::Path) -> Vec<String> {
        let toml = std::fs::read_to_string(manifest).unwrap_or_default();
        let mut section = "";
        let mut out = Vec::new();
        for line in toml.lines().map(str::trim) {
            if line.starts_with('[') {
                section = line;
            } else if section.ends_with("dependencies]")
                && !section.contains("dev-")
                && !section.contains("build-")
                && line.starts_with("tachyon-")
                && !line.contains("optional = true")
            {
                out.extend(line.split(['.', ' ', '=']).next().map(String::from));
            }
        }
        out
    }

    /// Appends a module file, and the module files it declares, as the
    /// `portable`-only build sees them. The knob registry is left out: it
    /// names variables (the ones that replaced removed ones, too) without
    /// reading them for any effect.
    fn module_text(file: &std::path::Path, out: &mut String) {
        if file.ends_with("tachyon-core/src/knobs.rs") {
            return;
        }
        let Ok(src) = std::fs::read_to_string(file) else {
            return;
        };
        let text = strip_cfg(&src);
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let dir = match (stem, file.parent()) {
            ("lib" | "main" | "mod", Some(parent)) => parent.to_path_buf(),
            _ => file.with_extension(""),
        };
        for line in text.lines() {
            let l = line.trim_start();
            let l = l
                .strip_prefix("pub(crate) ")
                .or_else(|| l.strip_prefix("pub "))
                .unwrap_or(l);
            let Some((name, _)) = l.strip_prefix("mod ").and_then(|r| r.split_once(';')) else {
                continue;
            };
            let name = name.trim();
            if let Some(f) = [
                dir.join(format!("{name}.rs")),
                dir.join(name).join("mod.rs"),
            ]
            .into_iter()
            .find(|f| f.is_file())
            {
                module_text(&f, out);
            }
        }
        out.push_str(&text);
    }

    /// `src` without the items whose `#[cfg(...)]` is false in a build with
    /// only the `portable` feature on.
    fn strip_cfg(src: &str) -> String {
        let b = src.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if let Some(end) = literal_end(b, i) {
                out.extend_from_slice(&b[i..end]);
                i = end;
                continue;
            }
            let attrs = [(&b"#![cfg("[..], true), (&b"#[cfg("[..], false)];
            if let Some((attr, inner)) = attrs.into_iter().find(|(a, _)| b[i..].starts_with(a)) {
                let end = group_end(b, i + attr.len() - 5);
                if cfg_holds(&src[i + attr.len()..end - 2]) == Some(false) {
                    if inner {
                        return String::new();
                    }
                    i = item_end(b, end);
                    continue;
                }
            }
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Whether a cfg predicate holds with only the `portable` feature on;
    /// `None` when it depends on the target.
    fn cfg_holds(pred: &str) -> Option<bool> {
        let pred = pred.trim();
        let args = |rest: &str| -> Option<Vec<Option<bool>>> {
            let inner = rest.strip_suffix(')')?;
            let mut depth = 0;
            let mut parts = vec![String::new()];
            for c in inner.chars() {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    ',' if depth == 0 => {
                        parts.push(String::new());
                        continue;
                    }
                    _ => {}
                }
                parts.last_mut()?.push(c);
            }
            Some(
                parts
                    .iter()
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| cfg_holds(p))
                    .collect(),
            )
        };
        if let Some(rest) = pred.strip_prefix("not(") {
            return args(rest)?.first().copied().flatten().map(|v| !v);
        }
        if let Some(rest) = pred.strip_prefix("all(") {
            let v = args(rest)?;
            return if v.contains(&Some(false)) {
                Some(false)
            } else if v.iter().all(|x| *x == Some(true)) {
                Some(true)
            } else {
                None
            };
        }
        if let Some(rest) = pred.strip_prefix("any(") {
            let v = args(rest)?;
            return if v.contains(&Some(true)) {
                Some(true)
            } else if v.iter().all(|x| *x == Some(false)) {
                Some(false)
            } else {
                None
            };
        }
        if let Some((name, value)) = pred.split_once('=') {
            return (name.trim() == "feature")
                .then(|| value.trim().trim_matches('"') == "portable");
        }
        (pred == "test").then_some(false)
    }

    /// Index after the bracket group that opens at `open`.
    fn group_end(b: &[u8], open: usize) -> usize {
        let mut depth = 0;
        let mut i = open;
        while i < b.len() {
            if let Some(end) = literal_end(b, i) {
                i = end;
                continue;
            }
            match b[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return i + 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        b.len()
    }

    /// Index after the item, statement, field or match arm that starts at
    /// `i`, past any further attributes and comments.
    fn item_end(b: &[u8], mut i: usize) -> usize {
        loop {
            while b.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            if b[i..].starts_with(b"//") || b[i..].starts_with(b"/*") {
                i = literal_end(b, i).unwrap_or(b.len());
            } else if b[i..].starts_with(b"#[") {
                i = group_end(b, i + 1);
            } else {
                break;
            }
        }
        while i < b.len() {
            if let Some(end) = literal_end(b, i) {
                i = end;
                continue;
            }
            match b[i] {
                b'(' | b'[' => i = group_end(b, i),
                b'{' => return group_end(b, i),
                b';' | b',' => return i + 1,
                b')' | b']' | b'}' => return i,
                _ => i += 1,
            }
        }
        b.len()
    }

    /// Index after the comment, string or char literal that starts at `i`.
    fn literal_end(b: &[u8], i: usize) -> Option<usize> {
        let find = |from: usize, pat: &[u8]| {
            let at = b.get(from..)?.windows(pat.len()).position(|w| w == pat)?;
            Some(from + at + pat.len())
        };
        let after_ident = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => Some(find(i, b"\n").unwrap_or(b.len())),
            b'/' if b.get(i + 1) == Some(&b'*') => Some(find(i + 2, b"*/").unwrap_or(b.len())),
            b'"' => {
                let mut j = i + 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                Some((j + 1).min(b.len()))
            }
            b'r' | b'b' if !after_ident => {
                let mut j = i + match (b[i], b.get(i + 1)) {
                    (b'r', _) => 1,
                    (b'b', Some(b'r')) => 2,
                    _ => return None,
                };
                let hashes = b[j..].iter().take_while(|&&c| c == b'#').count();
                j += hashes;
                if b.get(j) != Some(&b'"') {
                    return None;
                }
                let close: Vec<u8> = std::iter::once(b'"')
                    .chain(std::iter::repeat_n(b'#', hashes))
                    .collect();
                Some(find(j + 1, &close).unwrap_or(b.len()))
            }
            b'\'' if b.get(i + 1) == Some(&b'\\') => Some(find(i + 3, b"'").unwrap_or(b.len())),
            b'\'' => {
                let n = match *b.get(i + 1)? {
                    c if c < 0x80 => 1,
                    c if c >= 0xF0 => 4,
                    c if c >= 0xE0 => 3,
                    _ => 2,
                };
                (b.get(i + 1 + n) == Some(&b'\'')).then_some(i + 2 + n)
            }
            _ => None,
        }
    }
}
