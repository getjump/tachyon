use crate::config::Profile;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Ty {
    Switch,
    Toggle,
    Choice { options: &'static [&'static str] },
    Int { min: i64, max: i64 },
    Float { min: f64 },
    /// A number between `min` and `max`, shown as a slider from `low` to
    /// `high`.
    Slider { min: f64, max: f64, step: f64, low: &'static str, high: &'static str },
    Text,
    Secret,
    Path { dir: bool },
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
}

pub const DEFAULT_ADDR: &str = "127.0.0.1:9000";
/// `mlx` on Apple Silicon Macs, the plain-Rust `cpu` backend elsewhere.
pub const DEFAULT_BACKEND: &str = if crate::sys::ENGINE_SUPPORTED { "mlx" } else { "cpu" };
pub const DEFAULT_MODEL_ID: &str = "qwen4-35b";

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
    }
}

const fn adv(mut x: Setting) -> Setting {
    x.advanced = true;
    x
}

const ON_OFF: &[&str] = &["on", "off"];

pub static SCHEMA: &[Setting] = &[
    s("--addr", "Server", "Listen address", Ty::Text, DEFAULT_ADDR,
      "HOST:PORT on this computer (127.0.0.1) the server listens on. Other devices connect through Share on the network, with a token."),
    s("--model-id", "Server", "Model id", Ty::Text, DEFAULT_MODEL_ID,
      "Id served in /v1/models; clients must send exactly this id."),
    s("--backend", "Server", "Backend", Ty::Choice { options: &["mlx", "cpu", "mock"] }, DEFAULT_BACKEND,
      "mlx runs the model on the Apple GPU; cpu runs it in plain Rust on any OS and CPU, much slower; mock answers without a model, for wiring up clients."),
    s("--reasoning", "Server", "Reasoning in Chat Completions", Ty::Choice { options: &["inline", "field", "hidden"] }, "inline",
      "inline: inside think tags in content; field: reasoning_content; hidden: dropped."),

    s("--model", "Model", "Checkpoint folder", Ty::Path { dir: true }, "",
      "Folder with config.json, model.safetensors.index.json and tokenizer.json. Empty: the selected model on the Models page."),
    adv(s("--tokenizer", "Model", "Tokenizer file", Ty::Path { dir: false }, "",
      "Overrides <checkpoint>/tokenizer.json.")),
    s("TACHYON_QSA", "Model", "Sparse attention past the indexer budget", Ty::Toggle, "1",
      "Picked-key attention for long prompts, as in the reference model. Needs Metal and the indexer weights."),
    s("TACHYON_DENSE_LONG", "Model", "Dense fallback for long prompts", Ty::Int { min: 0, max: 1 << 30 }, "0",
      "When sparse attention is off or unavailable: 1 = unlimited, N = up to N tokens, 0 = refuse. Diverges from the reference above the budget."),
    adv(s("TACHYON_DEVICE", "Model", "Device", Ty::Choice { options: &["gpu", "cpu"] }, "gpu",
      "cpu forces the MLX CPU device (slow; for debugging).")),
    adv(s("TACHYON_DEVICE_SAMPLING", "Model", "Sample on the GPU", Ty::Toggle, "1",
      "Off moves plain sampling to the host.")),
    adv(s("TACHYON_ANE_PREFILL", "Model", "Neural Engine prefill", Ty::Toggle, "0",
      "Experimental: splits prefill between the GPU and the Neural Engine. Needs the Core ML models from tools/ane.")),

    s("TACHYON_MEM_BUDGET", "Memory", "Memory budget, GB", Ty::Float { min: 1.0 }, "",
      "Plan caches to fit this budget and stream cold experts from disk. Set it on Macs with less RAM than the model needs."),
    adv(s("TACHYON_MAX_CONTEXT", "Memory", "Max context, tokens", Ty::Int { min: 512, max: 1 << 22 }, "",
      "Longest context the budget plan must hold.")),
    s("TACHYON_CACHE_LIMIT_MB", "Memory", "MLX buffer cache, MB", Ty::Int { min: 0, max: 1 << 20 }, "1024",
      "Cap on MLX's cache of freed buffers."),
    adv(s("TACHYON_WIRED_MB", "Memory", "Wired limit, MB", Ty::Text, "",
      "MLX wired limit in MB, or max for the recommended working set.")),
    adv(s("TACHYON_WEIGHTS_MMAP", "Memory", "Map weights without copying", Ty::Toggle, "0",
      "Maps weights as no-copy views instead of reading them (macOS).")),
    s("TACHYON_MLOCK_WEIGHTS", "Memory", "Lock weights in RAM", Ty::Toggle, "0",
      "Keeps the weights resident under memory pressure; other apps get swapped instead."),
    s("TACHYON_IDLE_CLEAR_CACHE", "Memory", "Free buffer cache when idle", Ty::Toggle, "0",
      "Returns MLX's freed-buffer cache to the system between requests."),
    adv(s("MLX_MAX_MB_PER_BUFFER", "Memory", "Command buffer size cap, MB", Ty::Int { min: 1, max: 1 << 16 }, "2048",
      "MLX command-buffer size cap.")),
    adv(s("MLX_MAX_OPS_PER_BUFFER", "Memory", "Command buffer op cap", Ty::Int { min: 1, max: 1 << 16 }, "60",
      "MLX command-buffer op cap.")),

    s("--nice", "Nice mode", "Share the computer", Ty::Switch, "",
      "Back off when other apps need memory, GPU or disk: pause between steps, drop caches, wait under pressure. Under critical memory the server exits and gives its memory back."),
    s("TACHYON_NICE_SHARE", "Nice mode", "Share of memory", Ty::Float { min: 0.05 }, "0.5",
      "Share of physical memory the server should stay under before it drops caches."),
    adv(s("TACHYON_NICE_HOLD_S", "Nice mode", "Longest wait per request, s", Ty::Int { min: 0, max: 3600 }, "60",
      "How long a request may wait while memory is short.")),
    adv(s("TACHYON_NICE_CALM_S", "Nice mode", "Calm period, s", Ty::Int { min: 1, max: 600 }, "5",
      "Seconds of calm before the server steps back up one level.")),
    adv(s("TACHYON_NICE_EXIT_S", "Nice mode", "Exit under critical memory, s", Ty::Text, "5",
      "Seconds of critical memory before the server exits to free its memory; off never exits.")),
    adv(s("TACHYON_NICE_GPU_PRIORITY", "Nice mode", "GPU queue priority", Ty::Text, "2",
      "Metal queue priority of the server's GPU work (1 is the default); off leaves it.")),

    s("--mesh", "Mesh", "Workers", Ty::List, "",
      "Other computers that hold part of the model, HOST:PORT, comma separated. Start each with `tachyon-cli worker --listen 0.0.0.0:9101` on a Mac or `tachyon-worker --listen 0.0.0.0:9101 --model DIR` on any CPU, with the same token and a copy of the checkpoint. Empty: the whole model runs here."),
    s("--mesh-balance", "Mesh", "Speed or memory", Ty::Slider { min: 0.0, max: 1.0, step: 0.05, low: "Speed", high: "Save memory" }, "0",
      "Speed keeps as many layers here as fit, and the workers stay idle while the whole model fits; save memory keeps as few here as the workers can take. Each computer the layers pass through adds a network round trip to every token."),
    s("TACHYON_MESH_TOKEN", "Mesh", "Mesh token", Ty::Secret, "",
      "Shared secret of at least 16 characters, the same here and on every worker; it encrypts and authenticates the links. Generate one, then copy it to the workers."),
    adv(s("--mesh-mem-gb", "Mesh", "Memory offered here, GB", Ty::Float { min: 1.0 }, "",
      "Memory this computer gives its share of the layers; default: three quarters of RAM.")),
    adv(s("--mesh-split", "Mesh", "Fixed split", Ty::Text, "",
      "Layer spans for this computer and then each worker, e.g. 0..20,20..40; replaces the slider.")),

    adv(s("RAYON_NUM_THREADS", "CPU backend", "Threads", Ty::Int { min: 1, max: 1024 }, "",
      "Worker threads of the cpu backend; default: all cores.")),
    adv(s("TACHYON_PORTABLE_CHUNK", "CPU backend", "Prefill chunk, tokens", Ty::Int { min: 1, max: 1 << 20 }, "256",
      "Prompt tokens the cpu backend prefills at a time.")),

    s("TACHYON_PREFIX", "Prefix cache", "Prefix reuse", Ty::Toggle, "1",
      "A prompt that extends an earlier one restores a snapshot and prefills only the new tokens."),
    s("TACHYON_PREFIX_SLOTS", "Prefix cache", "Snapshots in RAM", Ty::Int { min: 0, max: 1024 }, "8",
      "How many prompt snapshots stay in memory."),
    s("TACHYON_PREFIX_BUDGET", "Prefix cache", "RAM snapshot budget, tokens", Ty::Int { min: 0, max: 1 << 24 }, "131072",
      "Cap on the summed token length of RAM snapshots; the newest is always kept."),
    s("TACHYON_PREFIX_DISK", "Prefix cache", "Snapshots on disk", Ty::Toggle, "1",
      "Keeps snapshots across restarts."),
    adv(s("TACHYON_PREFIX_DISK_DIR", "Prefix cache", "Disk snapshot folder", Ty::Path { dir: true }, "~/.cache/tachyon/prefix",
      "Where on-disk snapshots live.")),
    s("TACHYON_PREFIX_DISK_GB", "Prefix cache", "Disk snapshot budget, GB", Ty::Int { min: 0, max: 1 << 16 }, "16",
      "Total size of on-disk snapshots."),
    adv(s("TACHYON_PREFIX_DISK_RESERVE_GB", "Prefix cache", "Keep free on disk, GB", Ty::Int { min: 0, max: 1 << 16 }, "8",
      "Stop writing snapshots when less than this would remain free.")),
    adv(s("TACHYON_PREFILL_CHUNK", "Prefix cache", "Prefill chunk, tokens", Ty::Int { min: 16, max: 1 << 20 }, "",
      "Prefill chunk length; default comes from the memory plan.")),

    s("TACHYON_DFLASH", "Speculative decoding", "DFlash draft folder", Ty::Path { dir: true }, "",
      "Enables DFlash speculative rounds with this draft model. Output stays identical to plain greedy decoding."),
    adv(s("TACHYON_MTP", "Speculative decoding", "MTP head folder", Ty::Path { dir: true }, "",
      "Enables MTP rounds with this draft head (DFlash takes precedence).")),

    s("TACHYON_SAMPLING_DEFAULTS", "Sampling", "Sampling defaults", Ty::Json, "",
      r#"JSON used when a request sets no sampling, e.g. {"temperature":1.0,"top_p":0.95,"top_k":20}. Unset: greedy."#),
    adv(s("TACHYON_SAMPLING_DEFAULTS_OFF", "Sampling", "Defaults with reasoning off", Ty::Json, "",
      "Overrides of the above for requests with reasoning off.")),
    s("TACHYON_LOOP_GUARD", "Sampling", "Reasoning loop guard", Ty::Toggle, "1",
      "Closes a reasoning block that keeps repeating itself."),
    adv(s("TACHYON_LOOP_ESCALATE", "Sampling", "Loop escalation penalties", Ty::Json, "",
      r#"Penalties a detected loop switches to before reasoning is closed, e.g. {"presence_penalty":1.5}."#)),

    s("--mcp", "MCP", "MCP endpoint", Ty::Switch, "",
      "Serves read-only MCP tools at /mcp."),
    s("--mcp-control", "MCP", "MCP control tools", Ty::Switch, "",
      "Adds MCP tools that change sampling defaults, caches, switches and steering."),
    s("--mcp-token", "MCP", "MCP bearer token", Ty::Secret, "",
      "Required by /mcp when set; mandatory on a non-loopback address."),
    adv(s("--mcp-host", "MCP", "Extra allowed hosts", Ty::List, "",
      "Additional Host header values accepted by /mcp, comma separated.")),
    adv(s("TACHYON_MCP_DATA_DIR", "MCP", "Steering data folder", Ty::Path { dir: true }, "",
      "Folder MCP steering tools may read vector files from.")),

    adv(s("--ablation", "Ablation", "Ablation sidecar", Ty::Path { dir: false }, "",
      "Directional ablation sidecar applied at runtime.")),
    adv(s("--ablation-default", "Ablation", "Apply to the plain model id", Ty::Choice { options: ON_OFF }, "on",
      "Whether the plain model id uses the sidecar; the other id is always served too.")),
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
    p.values.get(key).map(|v| v.trim()).filter(|v| !v.is_empty())
}

pub fn addr(p: &Profile) -> String {
    value(p, "--addr").unwrap_or(DEFAULT_ADDR).to_string()
}

pub fn model_id(p: &Profile) -> String {
    value(p, "--model-id").unwrap_or(DEFAULT_MODEL_ID).to_string()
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
    for (key, raw) in &p.values {
        let v = raw.trim();
        if v.is_empty() {
            continue;
        }
        let Some(setting) = find(key) else {
            out.push(issue(key, false, "not a known setting; passed through as is"));
            continue;
        };
        match setting.ty {
            Ty::Toggle => {
                if v != "0" && v != "1" {
                    out.push(issue(key, true, "must be 0 or 1"));
                }
            }
            Ty::Switch => {}
            Ty::Choice { options } => {
                if !options.contains(&v) {
                    out.push(issue(key, true, format!("must be one of {}", options.join(", "))));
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
                _ => out.push(issue(key, true, format!("must be a number from {min} to {max}"))),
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
        if let Some(v) = value(p, key)
            && v != "off"
            && v.parse::<u32>().is_err()
        {
            out.push(issue(key, true, "must be a whole number or off"));
        }
    }
    if backend(p) == "mlx" && !crate::sys::ENGINE_SUPPORTED {
        out.push(issue("--backend", true, "mlx needs an Apple Silicon Mac; use cpu on this computer"));
    }
    if backend(p) == "cpu" && value(p, "TACHYON_MEM_BUDGET").is_some() {
        out.push(issue(
            "TACHYON_MEM_BUDGET",
            false,
            "the cpu backend ignores it: it maps the checkpoint and reads what does not fit in memory from disk",
        ));
    }
    if let Some(w) = value(p, "TACHYON_WIRED_MB") {
        if w != "max" && w.parse::<u64>().is_err() {
            out.push(issue("TACHYON_WIRED_MB", true, "must be a number of MB or max"));
        }
    }
    let a = addr(p);
    match a.rsplit_once(':').map(|(_, port)| port.parse::<u16>()) {
        Some(Ok(port)) if port > 0 => {}
        _ => out.push(issue("--addr", true, "must be HOST:PORT")),
    }
    if !is_loopback(&a) {
        out.push(issue(
            "--addr",
            true,
            "must be on this computer (127.0.0.1); to reach the server from other devices turn on Share on the network",
        ));
    }
    if value(p, "--ablation-default").is_some() && value(p, "--ablation").is_none() {
        out.push(issue("--ablation-default", true, "needs an ablation sidecar"));
    }
    validate_mesh(p, &mut out);
    out
}

/// Worker addresses of the mesh; empty when the model runs here alone.
pub fn mesh_workers(p: &Profile) -> Vec<&str> {
    value(p, "--mesh")
        .map(|v| v.split([',', ' ']).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default()
}

const MESH_KEYS: &[&str] = &["--mesh-balance", "--mesh-mem-gb", "--mesh-split", "TACHYON_MESH_TOKEN"];
const MIN_MESH_TOKEN: usize = 16;

fn validate_mesh(p: &Profile, out: &mut Vec<Issue>) {
    let workers = mesh_workers(p);
    if workers.is_empty() {
        return;
    }
    for w in &workers {
        let port = w.rsplit_once(':').map(|(h, port)| (h, port.parse::<u16>()));
        if !matches!(port, Some((h, Ok(n))) if !h.is_empty() && n > 0) {
            out.push(issue("--mesh", true, format!("{w} is not HOST:PORT")));
            break;
        }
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
        out.push(issue("--ablation", true, "needs the whole model on one computer; clear the mesh workers"));
    }
    if value(p, "--mesh-split").is_some() && value(p, "--mesh-balance").is_some() {
        out.push(issue("--mesh-balance", false, "ignored: the fixed split decides"));
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Launch {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// Turns a profile into `tachyon-cli` arguments and environment. Unset
/// values are left out so the server's own defaults apply; `--addr`,
/// `--model-id` and the checkpoint are always explicit so this app and the
/// server agree on them.
pub fn compose(p: &Profile, checkpoint: Option<&str>) -> Launch {
    let mut args = vec!["serve".to_string()];
    let mut env = Vec::new();
    args.push("--addr".into());
    args.push(addr(p));
    args.push("--model-id".into());
    args.push(model_id(p));
    let model = value(p, "--model").map(str::to_string).or_else(|| checkpoint.map(str::to_string));
    if backend(p) != "mock" {
        if let Some(m) = model {
            args.push("--model".into());
            args.push(crate::config::expand_home(&m).display().to_string());
        }
    }
    let mesh = !mesh_workers(p).is_empty();
    let split = value(p, "--mesh-split").is_some();
    for (key, raw) in &p.values {
        let v = raw.trim();
        if v.is_empty() || matches!(key.as_str(), "--addr" | "--model-id" | "--model") {
            continue;
        }
        if MESH_KEYS.contains(&key.as_str()) && (!mesh || (split && key == "--mesh-balance")) {
            continue;
        }
        let setting = find(key);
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
        let secret = ["--mcp-token"].iter().any(|f| secret_env(f) == Some(k.as_str()))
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
            values: pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        }
    }

    #[test]
    fn compose_keeps_defaults_out_and_explicit_routing_in() {
        let p = profile(&[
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
                "serve", "--addr", DEFAULT_ADDR, "--model-id", DEFAULT_MODEL_ID, "--model", "/m/qwen",
                "--mcp", "--mcp-host", "a.local", "--mcp-host", "b.local", "--reasoning", "field",
            ]
        );
        assert_eq!(l.env, [("TACHYON_PREFIX".to_string(), "0".to_string())]);
    }

    #[test]
    fn nice_mode_is_a_flag_with_checked_values() {
        let p = profile(&[("--nice", "1"), ("TACHYON_NICE_EXIT_S", "off"), ("TACHYON_NICE_SHARE", "0.4")]);
        let l = compose(&p, Some("/m/qwen"));
        assert!(l.args.iter().any(|a| a == "--nice"));
        assert!(l.env.contains(&("TACHYON_NICE_EXIT_S".into(), "off".into())));
        assert!(validate(&p).iter().all(|i| !i.error));
        let bad = profile(&[("TACHYON_NICE_GPU_PRIORITY", "high")]);
        assert!(validate(&bad).iter().any(|i| i.key == "TACHYON_NICE_GPU_PRIORITY" && i.error));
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
            ("TACHYON_PREFIX", "yes"),
            ("TACHYON_SAMPLING_DEFAULTS", "[1]"),
            ("TACHYON_PREFIX_SLOTS", "x"),
            ("--addr", "0.0.0.0:9000"),
            ("--mcp", "1"),
            ("--ablation-default", "off"),
            ("TACHYON_WIRED_MB", "lots"),
        ]);
        let keys: Vec<_> = validate(&p).into_iter().filter(|i| i.error).map(|i| i.key).collect();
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
        assert!(validate(&profile(&[("--addr", "127.0.0.1:9000"), ("--mcp", "1")])).iter().all(|i| !i.error));
    }

    #[test]
    fn secrets_go_to_the_environment_and_stay_masked() {
        let l = compose(&profile(&[("--mcp", "1"), ("--mcp-token", "s3cret")]), Some("/m/qwen"));
        assert!(l.args.iter().all(|a| !a.contains("s3cret") && a != "--mcp-token"));
        assert!(l.env.contains(&("TACHYON_MCP_TOKEN".to_string(), "s3cret".to_string())));
        let shown = preview("/bin/tachyon-cli", &l, true);
        assert!(!shown.contains("s3cret"));
        assert!(shown.contains("TACHYON_MCP_TOKEN='***'"));
    }

    #[test]
    fn mesh_needs_workers_and_a_token_and_always_gets_a_balance() {
        let alone = compose(&profile(&[("--mesh-balance", "0.5"), ("TACHYON_MESH_TOKEN", "t")]), Some("/m"));
        assert!(!alone.args.iter().any(|a| a.starts_with("--mesh")));
        assert!(alone.env.is_empty(), "no mesh, no token in the environment");

        let token = &"t".repeat(20);
        let p = profile(&[("--mesh", "a:9101, b:9101"), ("TACHYON_MESH_TOKEN", token)]);
        // The mesh runs on mlx, which needs Apple Silicon; elsewhere the
        // default backend is cpu and the backend row is the one error.
        let errors: Vec<_> = validate(&p).into_iter().filter(|i| i.error).map(|i| i.key).collect();
        let expected: &[&str] = if crate::sys::ENGINE_SUPPORTED { &[] } else { &["--backend"] };
        assert_eq!(errors, expected);
        let l = compose(&p, Some("/m"));
        let tail = l.args.iter().skip_while(|a| !a.starts_with("--mesh")).cloned().collect::<Vec<_>>();
        assert_eq!(tail, ["--mesh", "a:9101", "--mesh", "b:9101", "--mesh-balance", "0"]);
        assert!(l.env.contains(&("TACHYON_MESH_TOKEN".to_string(), token.to_string())));
        assert!(!preview("/bin/tachyon-cli", &l, true).contains(token));

        let split = profile(&[("--mesh", "a:9101"), ("--mesh-split", "0..20,20..40"), ("--mesh-balance", "1"), ("TACHYON_MESH_TOKEN", token)]);
        let l = compose(&split, Some("/m"));
        assert!(!l.args.iter().any(|a| a == "--mesh-balance"));
        assert!(validate(&split).iter().any(|i| i.key == "--mesh-balance" && !i.error));

        let bad = profile(&[("--mesh", "a"), ("--mesh-balance", "2"), ("TACHYON_MESH_TOKEN", "short")]);
        let keys: Vec<_> = validate(&bad).into_iter().filter(|i| i.error).map(|i| i.key).collect();
        for k in ["--mesh", "--mesh-balance", "TACHYON_MESH_TOKEN"] {
            assert!(keys.iter().any(|x| x == k), "{k} not flagged: {keys:?}");
        }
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

    /// Every environment variable and flag in the schema must still be read
    /// by the engine sources, so a rename there fails here instead of
    /// silently doing nothing.
    #[test]
    fn schema_matches_engine_sources() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut text = String::new();
        fn walk(dir: &std::path::Path, out: &mut String) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if p.is_dir() {
                    if name != "target" && name != "tachyon-desktop" && !name.starts_with('.') {
                        walk(&p, out);
                    }
                } else if matches!(p.extension().and_then(|x| x.to_str()), Some("rs" | "cc" | "h" | "mm")) {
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
        assert!(missing.is_empty(), "settings not found in engine sources: {missing:?}");
    }
}
