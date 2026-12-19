use std::net::SocketAddr;
#[cfg(feature = "mlx")]
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

#[cfg(feature = "mlx")]
use tachyon_model::qwen4::{
    Ablation, Kernel, LayerStat, Model, Scope, TrainOptions, Tuning, directions_from,
    prompt_set_label, validate_directions,
};
#[cfg(feature = "mlx")]
use tachyon_model::tokenizer::Tokenizer;
#[cfg(any(feature = "mlx", feature = "portable", feature = "torch"))]
use tachyon_serve::EngineBackend;
use tachyon_serve::{
    AccessConfig, AppState, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_TOKENS_LIMIT, DEFAULT_QUEUE_LIMIT,
    Health, McpConfig, MockBackend, ReasoningOutput, ServerConfig,
};

mod doctor;
#[cfg(feature = "mesh")]
mod mesh;
mod plan;
mod pull;
mod report;
mod run;

const DEFAULT_MODEL_ID: &str = "qwen4-35b";
const DEFAULT_ADDR: &str = "127.0.0.1:9000";
const DEFAULT_ABLATION: &str = "ablation.safetensors";
#[cfg(any(feature = "mlx", feature = "portable", feature = "torch"))]
const LOAD_TIMEOUT: Duration = Duration::from_secs(600);

fn main() {
    #[cfg(feature = "mlx")]
    tachyon_core::mlx_env::init_buffer_caps();
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "probe".into());
    if matches!(
        cmd.as_str(),
        "probe" | "serve" | "run" | "plan" | "ablate" | "worker" | "report"
    ) {
        for problem in tachyon_core::knobs::problems(std::env::vars()) {
            eprintln!("tachyon: {problem}");
        }
    }
    match cmd.as_str() {
        "probe" => probe(),
        "knobs" => knobs(),
        "serve" => serve(),
        "plan" => plan::run(),
        "report" => report::run(),
        "doctor" => doctor::run(),
        "pull" => pull::run(),
        "run" => run::run(),
        #[cfg(feature = "mlx")]
        "ablate" => ablate(),
        #[cfg(feature = "mesh")]
        "worker" => mesh::worker(model_dir()),
        #[cfg(feature = "mesh")]
        "mesh-ping" => mesh::ping(),
        "mcp" => mcp_bridge(),
        "help" | "--help" | "-h" => usage(),
        "version" | "--version" | "-V" => println!("tachyon-cli {}", env!("CARGO_PKG_VERSION")),
        other => {
            eprintln!(
                "usage: tachyon-cli [probe|serve|run|plan|doctor|pull|report|worker|mesh-ping|ablate|mcp|knobs|version] (got {other})"
            );
            std::process::exit(2);
        }
    }
}

fn knobs() {
    use tachyon_core::knobs::{Numerics, Stability, all, problems, report};
    let vars = || std::env::vars().filter(|(k, _)| k.starts_with("TACHYON_"));
    let args: Vec<String> = std::env::args().skip(2).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] => {
            let set: std::collections::HashMap<String, String> = vars().collect();
            for k in all() {
                let value = match (set.get(&k.name), k.role) {
                    (Some(_), tachyon_core::knobs::Role::Secret) => "set".to_string(),
                    (Some(v), _) => format!("= {v}"),
                    (None, _) => format!("default {}", k.default.as_deref().unwrap_or("unset")),
                };
                let mut tags = vec![format!("{:?}", k.kind), format!("{:?}", k.role)];
                if k.stability == Stability::Experimental {
                    tags.push("experimental".into());
                }
                if k.numerics == Numerics::Changes {
                    tags.push("changes bits".into());
                }
                if let Some(live) = &k.live {
                    tags.push(format!("live: {live}"));
                }
                println!(
                    "{} {value} [{}]\n    {}",
                    k.name,
                    tags.join(", ").to_lowercase(),
                    k.summary
                );
            }
        }
        ["--json"] => println!(
            "{}",
            serde_json::to_string_pretty(&report(vars())).expect("report serializes")
        ),
        ["--check"] => {
            let found = problems(vars());
            for problem in &found {
                println!("{problem}");
            }
            std::process::exit(if found.is_empty() { 0 } else { 1 });
        }
        _ => {
            eprintln!("usage: tachyon-cli knobs [--json | --check]");
            std::process::exit(2);
        }
    }
}

/// The level of what `probe` and the commands the desktop app runs print.
/// Raise it when the app starts to need a command or an output field older
/// builds lack, together with `MIN_CLI_API` in `tachyon-desktop/src/app.rs`.
const API_LEVEL: u32 = 1;

/// The commit this binary was built from; `unknown` outside a git checkout.
fn build_rev() -> &'static str {
    option_env!("BUILD_GIT_REV").unwrap_or("unknown")
}

fn probe() {
    let mut fields = vec![format!("\"backends\":{}", serde_json::json!(backends()))];
    // What a program tells a stale binary from a current one by.
    fields.push(format!(
        "\"build\":{},\"api\":{API_LEVEL}",
        serde_json::json!(build_rev())
    ));
    #[cfg(feature = "mlx")]
    {
        let p = tachyon_mlx::probe();
        fields.push(format!(
            "\"mlx\":\"{}\",\"backend\":\"{}\",\"device\":\"{}\",\"arch\":\"{}\",\"qmm_ms\":{:.4}",
            p.version, p.backend, p.device, p.arch, p.qmm_ms
        ));
    }
    #[cfg(feature = "torch")]
    fields.push(format!(
        "\"torch\":{{\"linked\":{},\"version\":{},\"cuda\":{}}}",
        tachyon_torch::linked(),
        serde_json::json!(tachyon_torch::torch_version()),
        tachyon_torch::cuda_available()
    ));
    fields.push(format!(
        "\"threads\":{}",
        std::thread::available_parallelism().map_or(1, |n| n.get())
    ));
    println!("{{{}}}", fields.join(","));
}

/// Backends compiled into this binary, the default first.
fn backends() -> Vec<&'static str> {
    let mut out = Vec::new();
    #[cfg(feature = "mlx")]
    out.push("mlx");
    #[cfg(feature = "torch")]
    if tachyon_torch::linked() {
        out.push("torch");
    }
    #[cfg(feature = "portable")]
    out.extend(tachyon_portable::available());
    out.push("mock");
    out
}

fn usage() {
    println!(
        "usage: tachyon-cli serve [--model DIR] [--tokenizer FILE] [--model-id ID] [--addr HOST:PORT]\n\
         \x20                       [--backend BACKEND] [--reasoning inline|field|hidden] [--api-token TOKEN]\n\
         \x20                       [--mcp] [--mcp-token TOKEN] [--mcp-control] [--mcp-host HOST]...\n\
         \x20                       [--allow-host HOST]... [--allow-origin ORIGIN]...\n\
         \x20                       [--max-queue N] [--max-tokens-limit N] [--max-body-mb N]\n\
         \x20                       [--ablation FILE] [--ablation-default on|off] [--nice]\n\
         \x20                       [--force-load]\n\
         \x20                       [--mesh HOST:PORT,...] [--mesh-split A..B,...] [--mesh-mem-gb N]\n\
         \x20                       [--mesh-balance 0..1]\n\
         \x20      tachyon-cli plan [--model DIR] [--json]\n\
         \x20      tachyon-cli doctor [--json] [--model DIR]\n\
         \x20      tachyon-cli pull OWNER/REPO[:REVISION]\n\
         \x20      tachyon-cli run OWNER/REPO[:REVISION] | DIR [--serve] [--backend BACKEND] [--model-id ID] [--max-tokens N] [--hide-reasoning] [--force-load]\n\
         \x20      tachyon-cli report [--quick | --full] [--backend BACKEND] [--model DIR] [--out FILE]\n\
         \x20                        [--lens N,N,..] [--depth-tokens N] [--tokens N] [--reps N]\n\
         \x20                        [--sustain SECS] [--no-profile] [--sample-ms MS]\n\
         \x20      tachyon-cli worker [--listen HOST:PORT] [--model DIR] [--layers A..B] [--mem-gb N]\n\
         \x20      tachyon-cli mesh-ping HOST:PORT [--bytes N] [--count N]\n\
         \x20      tachyon-cli mcp [--url http://127.0.0.1:9000/mcp] [--token TOKEN]\n\
         \x20      tachyon-cli knobs [--json | --check]\n\
         \x20      tachyon-cli version\n\
         \x20      tachyon-cli ablate train --harmless FILE --harmful FILE [--model DIR]\n\
         \x20      [--val NAME=HARMLESS,HARMFUL]... [--tokenizer FILE] [--out FILE]\n\
         \x20      [--think on|off] [--winsorize Q] [--no-orthogonalize]\n\
         \x20      [--report FILE] [--base-model NAME] [TUNING]\n\
         \x20      tachyon-cli ablate scale --in FILE --out FILE [TUNING]\n\
         \x20      TUNING = [--lambda-attn F] [--lambda-mlp F] [--attn-kernel MAX,POS,MIN,DIST]\n\
         \x20      [--mlp-kernel MAX,POS,MIN,DIST] [--global-layer X]\n\
         \n\
         defaults: --model ~/.cache/qwen4-35b --model-id {DEFAULT_MODEL_ID} --addr {DEFAULT_ADDR}\n\
         \x20        --out {DEFAULT_ABLATION}\n\
         env: TACHYON_QWEN4_DIR (model dir), TACHYON_BACKEND (default for --backend),\n\
         \x20    HF_TOKEN (Hugging Face token for `pull` and gated repositories; never printed),\n\
         \x20    TACHYON_API_TOKEN (token every serve request carries; required off loopback),\n\
         \x20    TACHYON_MCP_TOKEN (bearer token for serve --mcp and the mcp bridge; default: the API token),\n\
         \x20    TACHYON_ABLATION (sidecar for every load without an explicit --ablation),\n\
         \x20    TACHYON_ABLATION_ANY_CHECKPOINT (apply a sidecar measured on another checkpoint),\n\
         \x20    TACHYON_MESH_TOKEN (shared secret of a mesh head and its workers)\n\
         \n\
         serve prints the memory plan before it loads: the weights it keeps in memory\n\
         and the routed experts it reads on demand, the KV cache at the configured\n\
         context, and the runtime overhead, checked against TACHYON_MEM_BUDGET or\n\
         this machine's memory. An over-budget plan fails before a weight byte is\n\
         read and exits 1 (2 for an invalid knob); --force-load loads anyway and says\n\
         so. `tachyon-cli plan` prints the same plan without loading (exit 0 fits,\n\
         1 does not fit, 2 error; --json for the desktop).\n\
         \n\
         backends in this build: {backends} (the first is the default; `tachyon-cli probe`\n\
         lists them as JSON). cpu runs the portable backend: any OS and CPU, slower than mlx.\n\
         torch runs libtorch (CUDA or CPU; TACHYON_TORCH_DEVICE picks the device).\n\
         \n\
         serve answers browsers only from loopback pages and local apps (Origin) and only\n\
         for IP and localhost names unless the request carries --api-token (Host);\n\
         --allow-origin and --allow-host add more, `*` turns a check off. Past --max-queue waiting requests\n\
         (default {DEFAULT_QUEUE_LIMIT}) new ones get 429 with Retry-After.\n\
         \n\
         serve --mcp exposes the MCP endpoint at /mcp on the same listener (read-only tools;\n\
         --mcp-control adds sampling defaults, cache, toggles and steering). `tachyon-cli mcp`\n\
         bridges MCP stdio to that endpoint; it never loads a model.\n\
         \n\
         pull downloads a Hugging Face repo into the default checkpoint directory\n\
         (TACHYON_QWEN4_DIR or ~/.cache/qwen4-35b), resuming partial files and\n\
         verifying each file; an unsupported architecture is refused before weights\n\
         are fetched.\n\
         \n\
         run pulls OWNER/REPO into the default checkpoint directory unless a complete\n\
         .tachyon-download.json there names that repo and revision; anything else goes\n\
         through pull, which verifies files or adopts ones that match exactly (another\n\
         repo's manifest is refused). It prints the memory plan where the planner covers\n\
         the checkpoint, loads the model and opens an interactive chat; --serve only\n\
         serves, with the serve flags forwarded. Ctrl-C stops the current generation\n\
         first and exits on the second press; /exit leaves the chat.\n\
         \n\
         doctor checks this machine with the probe `report` uses and loads no model:\n\
         OS, chip, total and free memory, swap, free disk in the checkpoint directory\n\
         (--model DIR, as serve) and in the prefix-snapshot directory, portable CPU\n\
         features, MLX and Metal. One ok/warn/fail line per check with a fix, `skip`\n\
         where the OS has no probe; exits 1 when any check fails (--json for tools).\n\
         \n\
         report runs a fixed workload on this machine (warmup, prefill at several lengths with\n\
         decode at that depth, a long decode, optionally a sustained run and an op profile) and\n\
         writes tachyon-report-*.json (a Chrome trace with the report inside; it opens in\n\
         ui.perfetto.dev) and a Markdown summary, then prints a link to share them\n\
         (docs/REPORT.md).\n\
         \n\
         knobs lists every TACHYON_* variable with its kind, default and current value\n\
         (--json for tools: schema 1, secrets shown only as set); --check reports unknown,\n\
         moved and malformed TACHYON_* variables in this environment and exits 1 if any.\n\
         serve, worker, ablate and probe print the same report on stderr at start.\n\
         \n\
         serve --mesh splits the model's layers between this machine (the first span) and\n\
         the workers listed, in order (`tachyon-cli worker --help` covers the worker side).\n\
         Without --mesh-split the layers are split by the memory each machine offers\n\
         (--mesh-mem-gb here, --mem-gb on a worker), and a model that fits here is not split.\n\
         \n\
         ablate train measures the per-layer refusal direction (harmful minus harmless\n\
         mean residual) and writes a safetensors sidecar; serve --ablation applies it on\n\
         the fly (y - lambda r (r.y) on every write projection) without rewriting weights.\n\
         With a sidecar the server lists two ids, ID and ID-abliterated, from one copy of\n\
         the weights: the -abliterated id is always ablated, the plain id follows\n\
         --ablation-default (on unless set) and the MCP toggle `ablation`. A sidecar names\n\
         the checkpoint it was measured on; serve refuses it on any other checkpoint.",
        backends = backends().join(", ")
    );
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("tachyon serve: {msg}");
    std::process::exit(2);
}

fn model_dir() -> PathBuf {
    tachyon_model::default_checkpoint_dir()
}

fn serve() {
    serve_with(std::env::args().skip(2).collect());
}

#[cfg_attr(
    not(any(feature = "mlx", feature = "portable", feature = "torch")),
    allow(unused_variables, unused_assignments, unused_mut)
)]
fn serve_with(argv: Vec<String>) {
    #[cfg(feature = "mlx")]
    eprintln!(
        "mlx buffer caps: {}",
        tachyon_core::mlx_env::BUFFER_CAPS
            .iter()
            .map(|(k, _)| format!("{k}={}", std::env::var(k).unwrap_or_default()))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let parsed = parse_serve_args(argv);
    let model_dir = parsed.model_dir;
    let tokenizer = parsed.tokenizer;
    let model_id = parsed.model_id;
    let addr = parsed.addr;
    let ablation = parsed.ablation;
    let ablation_default = parsed.ablation_default;
    let backend_kind = parsed.backend_kind;
    #[cfg(feature = "mesh")]
    let mesh_args = parsed.mesh_args;
    let reasoning = parsed.reasoning;
    let nice = parsed.nice;
    let force_load = parsed.force_load;
    let api_token = parsed.api_token;
    let access = parsed.access;
    let max_queue = parsed.max_queue;
    let max_tokens_limit = parsed.max_tokens_limit;
    let max_body_bytes = parsed.max_body_bytes;
    let mut mcp = parsed.mcp;
    start_nice_mode(nice, "tachyon serve");
    #[cfg(feature = "mesh")]
    let mesh_on = !mesh_args.peers.is_empty();
    #[cfg(not(feature = "mesh"))]
    let mesh_on = false;
    #[cfg(not(feature = "mlx"))]
    let _ = force_load;

    let config = |mcp: McpConfig| ServerConfig {
        reasoning,
        mcp,
        api_token: api_token.clone(),
        access: access.clone(),
        max_tokens_limit,
        max_body_bytes,
        ..ServerConfig::default()
    };

    // Backend selection point: any `DecodeGraph + Introspect` graph plugs in
    // through `EngineBackend::spawn_graph`; sampling, structured output, tools
    // and MCP above the graph are shared.

    // The plan comes from the checkpoint headers and this machine: no shard is
    // read before an over-budget plan has stopped the process.
    gate_memory_plan(
        &model_dir,
        &backend_kind,
        mesh_on,
        force_load,
        "tachyon serve",
    );
    let state = match backend_kind.as_str() {
        #[cfg(feature = "mesh")]
        "mlx" if mesh_on => {
            if ablation.is_some() {
                fail("--ablation needs the whole model on one machine; drop --mesh");
            }
            let backend = mesh::spawn(&model_dir, tokenizer, &model_id, mesh_args)
                .with_queue_limit(max_queue);
            mcp.model_dir = Some(model_dir.clone());
            AppState::new(backend).with_config(config(mcp))
        }
        kind => {
            let backend = load_backend(&Load {
                kind: kind.to_string(),
                model_dir: model_dir.clone(),
                tokenizer,
                model_id: model_id.clone(),
                ablation: ablation.clone(),
                ablation_default,
                max_queue,
            });
            if kind != "mock" {
                mcp.model_dir = Some(model_dir.clone());
            }
            AppState::from_arc(backend).with_config(config(mcp))
        }
    };
    match &ablation {
        Some(path) => eprintln!(
            "tachyon serve: ready on http://{addr}/v1 (models {model_id}, {model_id}-abliterated; \
             ablation {} for {model_id}: {})",
            path.display(),
            if ablation_default.unwrap_or(true) {
                "on"
            } else {
                "off"
            }
        ),
        None => {
            eprintln!("tachyon serve: ready on http://{addr}/v1 (model {model_id}, no ablation)")
        }
    }
    if state.config.mcp.enabled {
        eprintln!(
            "tachyon serve: MCP on http://{addr}/mcp ({}{})",
            if state.config.mcp.allow_control {
                "control"
            } else {
                "read-only"
            },
            if state.config.mcp.token.is_some() || state.config.api_token.is_some() {
                ", bearer token"
            } else {
                ""
            }
        );
    }
    if state.config.api_token.is_some() {
        eprintln!(
            "tachyon serve: requests need the API token (Authorization: Bearer or x-api-key); \
             /health and /ready stay open"
        );
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    #[cfg(feature = "mlx")]
    let persist = backend_kind == "mlx" && !mesh_on;
    #[cfg(feature = "mlx")]
    let backend = std::sync::Arc::clone(&state.backend);
    let result = runtime.block_on(async move {
        #[cfg(feature = "mlx")]
        if persist {
            tokio::spawn(persist_prefix_when_idle(std::sync::Arc::clone(&backend)));
            #[cfg(unix)]
            tokio::spawn(persist_prefix_on_signal(backend));
        }
        tokio::spawn(exit_when_engine_dies(std::sync::Arc::clone(&state.backend)));
        tachyon_serve::serve(addr, state).await
    });
    if let Err(err) = result {
        eprintln!("tachyon serve: {err}");
        std::process::exit(1);
    }
}

/// Print the memory plan for `model_dir` and refuse an over-budget one
/// before any weight byte is read, as `serve` always did; `run` shares it.
/// The planner reads Qwen4 headers; any other family loads unplanned.
#[cfg(feature = "mlx")]
fn gate_memory_plan(
    model_dir: &Path,
    backend_kind: &str,
    mesh_on: bool,
    force_load: bool,
    label: &str,
) {
    if backend_kind != "mlx" || mesh_on {
        return;
    }
    let planned = tachyon_core::config::read_checkpoint(model_dir).is_ok_and(|config| {
        tachyon_core::architecture::require(
            &config,
            &tachyon_core::architecture::serving(tachyon_core::architecture::Backend::Mlx),
        )
        .is_ok_and(|family| family.memory_plan())
    }) && model_dir.join("model.safetensors.index.json").is_file();
    if !planned {
        return;
    }
    let described = plan::resolve(model_dir);
    if let Ok(plan) = &described {
        eprintln!("{label}: {}", plan.summary());
        for warning in &plan.warnings {
            eprintln!("{label}: memory plan warning: {warning}");
        }
        if let Some(advice) = &plan.advice {
            eprintln!("{label}: memory plan: {advice}");
        }
    }
    match plan::decide(&described, force_load) {
        plan::Decision::Load => {}
        plan::Decision::Override(why) => {
            eprintln!("{label}: --force-load: ignoring the memory plan: {why}");
        }
        // The planner could not read this checkpoint: that is its gap, so
        // the caller loads and lets the loader judge the files.
        plan::Decision::Unplanned(why) => {
            eprintln!("{label}: memory plan unavailable ({why}); loading without it");
        }
        plan::Decision::Refuse { why, code } => {
            eprintln!("{label}: {why}");
            std::process::exit(code);
        }
    }
}

#[cfg(not(feature = "mlx"))]
fn gate_memory_plan(
    _model_dir: &std::path::Path,
    _backend_kind: &str,
    _mesh_on: bool,
    _force_load: bool,
    _label: &str,
) {
}

/// The ablation sidecar checks `serve` runs before loading; `run`'s chat
/// shares them so a bad sidecar stops it before any download or load.
fn check_ablation(ablation: &Option<PathBuf>, ablation_default: Option<bool>, label: &str) {
    if let Some(path) = ablation
        && !path.is_file()
    {
        eprintln!(
            "{label}: ablation sidecar absent at {} (pass --ablation)",
            path.display()
        );
        std::process::exit(2);
    }
    if ablation_default.is_some() && ablation.is_none() {
        eprintln!("{label}: --ablation-default needs --ablation FILE");
        std::process::exit(2);
    }
}

/// Nice mode for a load: `--nice` or `TACHYON_NICE`, as `serve` starts it.
fn start_nice_mode(nice: bool, label: &str) {
    match tachyon_engine::nice::start_from_env(nice) {
        Ok(Some(summary)) => eprintln!("{label}: nice mode: {summary}"),
        Ok(None) => {}
        Err(e) => {
            eprintln!("{label}: nice mode: {e}");
            std::process::exit(2);
        }
    }
}

/// Arguments `serve` parsed and validated, before anything loads.
/// `parse_serve_args` exits the process on a bad flag set, exactly as
/// `serve_with` always did; `run --serve` calls it before resolving a
/// model so flag errors surface before any download.
struct ServeArgs {
    model_dir: PathBuf,
    tokenizer: Option<PathBuf>,
    model_id: String,
    addr: SocketAddr,
    ablation: Option<PathBuf>,
    ablation_default: Option<bool>,
    backend_kind: String,
    #[cfg(feature = "mesh")]
    mesh_args: mesh::HeadArgs,
    reasoning: ReasoningOutput,
    nice: bool,
    force_load: bool,
    api_token: Option<String>,
    access: AccessConfig,
    max_queue: usize,
    max_tokens_limit: usize,
    max_body_bytes: usize,
    mcp: McpConfig,
}

fn parse_serve_args(argv: Vec<String>) -> ServeArgs {
    let mut model_dir = model_dir();
    let mut tokenizer = None;
    let mut model_id = DEFAULT_MODEL_ID.to_string();
    let mut addr: SocketAddr = DEFAULT_ADDR.parse().expect("default address");
    let mut ablation = None;
    let mut ablation_default: Option<bool> = None;
    let mut backend_kind =
        std::env::var("TACHYON_BACKEND").unwrap_or_else(|_| backends()[0].to_string());
    #[cfg(feature = "mesh")]
    let mut mesh_args = mesh::HeadArgs {
        peers: Vec::new(),
        split: None,
        mem_gb: None,
        balance: None,
    };
    let mut reasoning = ReasoningOutput::default();
    let mut nice = false;
    let mut force_load = false;
    let mut api_token = std::env::var("TACHYON_API_TOKEN")
        .ok()
        .filter(|t| !t.is_empty());
    let mut access = AccessConfig::default();
    let mut max_queue = DEFAULT_QUEUE_LIMIT;
    let mut max_tokens_limit = DEFAULT_MAX_TOKENS_LIMIT;
    let mut max_body_bytes = DEFAULT_MAX_BODY_BYTES;
    let mut mcp = McpConfig {
        token: std::env::var("TACHYON_MCP_TOKEN")
            .ok()
            .filter(|t| !t.is_empty()),
        ..McpConfig::default()
    };

    let mut args = argv.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_dir = PathBuf::from(next_arg(&mut args, "--model")),
            "--tokenizer" => tokenizer = Some(PathBuf::from(next_arg(&mut args, "--tokenizer"))),
            "--model-id" => model_id = next_arg(&mut args, "--model-id"),
            "--ablation" => ablation = Some(PathBuf::from(next_arg(&mut args, "--ablation"))),
            "--ablation-default" => {
                let raw = next_arg(&mut args, "--ablation-default");
                ablation_default = Some(match raw.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => fail(format!("--ablation-default must be on or off, got {raw:?}")),
                });
            }
            "--addr" => {
                let raw = next_arg(&mut args, "--addr");
                addr = raw
                    .parse()
                    .unwrap_or_else(|_| fail(format!("invalid --addr {raw:?}")));
            }
            "--backend" => backend_kind = next_arg(&mut args, "--backend"),
            "--reasoning" => {
                let raw = next_arg(&mut args, "--reasoning");
                reasoning = ReasoningOutput::parse(&raw).unwrap_or_else(|| {
                    fail(format!(
                        "--reasoning must be inline, field or hidden, got {raw:?}"
                    ))
                });
            }
            "--api-token" => api_token = Some(next_arg(&mut args, "--api-token")),
            "--mcp" => mcp.enabled = true,
            "--mcp-token" => mcp.token = Some(next_arg(&mut args, "--mcp-token")),
            "--mcp-control" => {
                mcp.enabled = true;
                mcp.allow_control = true;
            }
            "--mcp-host" | "--allow-host" => {
                let host = next_arg(&mut args, &arg);
                mcp.allowed_hosts.push(host.clone());
                access.allowed_hosts.push(host);
            }
            "--allow-origin" => access
                .allowed_origins
                .push(next_arg(&mut args, "--allow-origin")),
            "--max-queue" => {
                max_queue = positive(&next_arg(&mut args, "--max-queue"), "--max-queue")
            }
            "--max-tokens-limit" => {
                max_tokens_limit = positive(
                    &next_arg(&mut args, "--max-tokens-limit"),
                    "--max-tokens-limit",
                )
            }
            "--max-body-mb" => {
                max_body_bytes = positive(&next_arg(&mut args, "--max-body-mb"), "--max-body-mb")
                    .saturating_mul(1024 * 1024)
            }
            "--nice" => nice = true,
            "--force-load" => force_load = true,
            #[cfg(feature = "mesh")]
            "--mesh" => mesh_args.peers.extend(
                next_arg(&mut args, "--mesh")
                    .split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(String::from),
            ),
            #[cfg(feature = "mesh")]
            "--mesh-split" => mesh_args.split = Some(next_arg(&mut args, "--mesh-split")),
            #[cfg(feature = "mesh")]
            "--mesh-mem-gb" => {
                let raw = next_arg(&mut args, "--mesh-mem-gb");
                mesh_args.mem_gb = Some(mesh::HeadArgs::parse_mem(&raw));
            }
            #[cfg(feature = "mesh")]
            "--mesh-balance" => {
                let raw = next_arg(&mut args, "--mesh-balance");
                mesh_args.balance = Some(mesh::HeadArgs::parse_balance(&raw));
            }
            "--help" | "-h" => {
                usage();
                std::process::exit(0);
            }
            other => {
                eprintln!("tachyon serve: unknown argument {other:?}");
                usage();
                std::process::exit(2);
            }
        }
    }
    if api_token.as_deref() == Some("") {
        fail("--api-token must not be empty");
    }
    if api_token.is_none() && !addr.ip().is_loopback() {
        fail(format!(
            "{addr} is reachable from other machines: pass --api-token (or set TACHYON_API_TOKEN), \
             or listen on 127.0.0.1"
        ));
    }
    #[cfg(not(feature = "mlx"))]
    let _ = force_load;
    if !mcp.allowed_hosts.is_empty() {
        mcp.allowed_hosts
            .extend(["localhost", "127.0.0.1", "::1"].map(String::from));
    }
    check_ablation(&ablation, ablation_default, "tachyon serve");
    #[cfg(feature = "mesh")]
    if !mesh_args.peers.is_empty() && backend_kind != "mlx" {
        fail("--mesh runs on --backend mlx");
    }
    ServeArgs {
        model_dir,
        tokenizer,
        model_id,
        addr,
        ablation,
        ablation_default,
        backend_kind,
        #[cfg(feature = "mesh")]
        mesh_args,
        reasoning,
        nice,
        force_load,
        api_token,
        access,
        max_queue,
        max_tokens_limit,
        max_body_bytes,
        mcp,
    }
}

/// The model one `serve` or `report` process runs on this machine.
struct Load {
    kind: String,
    model_dir: PathBuf,
    tokenizer: Option<PathBuf>,
    model_id: String,
    ablation: Option<PathBuf>,
    ablation_default: Option<bool>,
    max_queue: usize,
}

#[cfg(any(feature = "mlx", feature = "torch", feature = "portable"))]
use tachyon_core::architecture::Architecture;

/// The directory that holds `tokenizer.json`: the checkpoint directory, or
/// the one a `.gguf` file given as `--model` sits in.
#[cfg(any(feature = "mlx", feature = "torch", feature = "portable"))]
fn checkpoint_dir(model: &std::path::Path) -> &std::path::Path {
    tachyon_model::muse_glimmer::family::checkpoint_dir(model)
}

/// Stop tokens of a Muse Glimmer GGUF, end-of-turn first, and its longest
/// context.
#[cfg(any(feature = "mlx", feature = "portable"))]
fn glimmer_limits(path: &std::path::Path) -> (Vec<u32>, Option<usize>) {
    let file = tachyon_model::muse_glimmer::weights::GlimmerFile::open(path)
        .unwrap_or_else(|e| fail(format!("checkpoint {}: {e}", path.display())));
    let mut eos = file.config().eos.clone();
    eos.sort_by_key(|&id| id != tachyon_model::muse_glimmer::config::EOT_ID);
    (eos, Some(file.config().max_positions))
}

/// Start the backend `load.kind` names and wait for its weights; any problem
/// ends the process with a message, as `serve` always did.
#[cfg_attr(not(feature = "mlx"), allow(unused_variables))]
fn load_backend(load: &Load) -> std::sync::Arc<dyn tachyon_serve::Backend> {
    let Load {
        kind,
        model_dir,
        tokenizer,
        model_id,
        ablation,
        ablation_default,
        max_queue,
    } = load;
    #[cfg(any(feature = "mlx", feature = "torch", feature = "portable"))]
    let architecture = |backend: tachyon_core::architecture::Backend| {
        let config = tachyon_model::muse_glimmer::family::read_checkpoint(model_dir)
            .unwrap_or_else(|e| {
                fail(format!(
                    "checkpoint {} (pass --model): {e}",
                    model_dir.display()
                ))
            });
        tachyon_core::architecture::require(&config, &tachyon_core::architecture::serving(backend))
            .unwrap_or_else(|e| fail(format!("checkpoint {}: {e}", model_dir.display())))
    };
    let (model_dir, model_id) = (model_dir.clone(), model_id.clone());
    match kind.as_str() {
        "mock" => {
            eprintln!("tachyon serve: mock backend (echo), model {model_id}");
            std::sync::Arc::new(MockBackend::new().with_models([model_id]))
        }
        #[cfg(not(feature = "torch"))]
        "torch" => fail(format!(
            "the torch backend is not built into this binary (build with --features torch); \
             this build has: {}",
            backends().join(", ")
        )),
        #[cfg(feature = "torch")]
        "torch" => {
            if ablation.is_some() {
                fail("--ablation needs --backend mlx");
            }
            if !tachyon_torch::linked() {
                fail(
                    "this binary was built without libtorch (install torch, then rebuild with \
                     TORCH_ROOT or TACHYON_TORCH_PYTHON set)",
                );
            }
            let tokenizer = tokenizer
                .clone()
                .unwrap_or_else(|| model_dir.join("tokenizer.json"));
            let family = architecture(tachyon_core::architecture::Backend::Torch);
            if !tokenizer.is_file() {
                fail(format!(
                    "tokenizer absent at {} (pass --tokenizer)",
                    tokenizer.display()
                ));
            }
            let device = tachyon_torch::Device::from_env()
                .unwrap_or_else(|e| fail(format!("TACHYON_TORCH_DEVICE: {e}")));
            eprintln!(
                "tachyon serve: loading {} as {model_id} on the torch backend ({device}) ...",
                model_dir.display()
            );
            let dir = model_dir;
            // One arm per family: a family added to `SPECS` is a compile
            // error here until it has a torch loader or says it has none.
            let backend = match family {
                Architecture::Zaya => {
                    eprintln!(
                        "tachyon serve: ZAYA checkpoint (bf16, TACHYON_TORCH_GRAPH=1 captures the decode step)"
                    );
                    EngineBackend::spawn_zaya_graph(
                        move || {
                            let graph = tachyon_torch::zaya::TorchZayaGraph::load(&dir, device)?;
                            let eos = graph.eos_token_ids().to_vec();
                            Ok((graph, eos))
                        },
                        tokenizer,
                        model_id,
                    )
                }
                Architecture::Qwen4 => EngineBackend::spawn_graph_for(
                    tachyon_model::family::of(family).template,
                    move || tachyon_torch::TorchGraph::load(&dir, device),
                    tokenizer,
                    vec![model_id],
                ),
                Architecture::Qwen35 => fail("Qwen3.5 checkpoints need --backend cpu"),
                Architecture::MuseGlimmer => fail("Muse Glimmer GGUFs need --backend mlx or cpu"),
            };
            if !backend.wait_ready(LOAD_TIMEOUT) {
                eprintln!("tachyon serve: model load failed or timed out");
                std::process::exit(1);
            }
            std::sync::Arc::new(backend.with_queue_limit(*max_queue))
        }
        #[cfg(feature = "mlx")]
        "mlx" => {
            let tokenizer = tokenizer
                .clone()
                .unwrap_or_else(|| checkpoint_dir(&model_dir).join("tokenizer.json"));
            let family = architecture(tachyon_core::architecture::Backend::Mlx);
            if family != Architecture::MuseGlimmer
                && !model_dir.join("model.safetensors.index.json").is_file()
            {
                fail(format!(
                    "checkpoint absent at {} (pass --model)",
                    model_dir.display()
                ));
            }
            if !tokenizer.is_file() {
                fail(format!(
                    "tokenizer absent at {} (pass --tokenizer)",
                    tokenizer.display()
                ));
            }
            eprintln!(
                "tachyon serve: loading {} as {model_id} ...",
                model_dir.display()
            );
            // One arm per family, as in the torch arm.
            let backend = match family {
                Architecture::Zaya => {
                    if ablation.is_some() {
                        fail("--ablation is Qwen4-only; this checkpoint is ZAYA");
                    }
                    eprintln!("tachyon serve: ZAYA checkpoint (TACHYON_ZAYA_BITS, default 8)");
                    EngineBackend::spawn_zaya(model_dir, tokenizer, model_id)
                }
                Architecture::Qwen4 => EngineBackend::spawn_qwen4(
                    model_dir,
                    tokenizer,
                    model_id,
                    ablation.clone(),
                    *ablation_default,
                ),
                Architecture::Qwen35 => fail("Qwen3.5 checkpoints need --backend cpu"),
                Architecture::MuseGlimmer => {
                    if ablation.is_some() {
                        fail("--ablation is Qwen4-only; this checkpoint is Muse Glimmer");
                    }
                    let (eos, context) = glimmer_limits(&model_dir);
                    let path = model_dir;
                    EngineBackend::spawn_graph_with_eos(
                        tachyon_model::family::of(family).template,
                        eos,
                        context,
                        move || tachyon_engine::glimmer::GlimmerGraph::load(&path),
                        tokenizer,
                        vec![model_id],
                    )
                }
            };
            if !backend.wait_ready(LOAD_TIMEOUT) {
                eprintln!("tachyon serve: model load failed or timed out");
                std::process::exit(1);
            }
            std::sync::Arc::new(backend.with_queue_limit(*max_queue))
        }
        #[cfg(feature = "portable")]
        name if tachyon_portable::available().contains(&name) => {
            if ablation.is_some() {
                fail("--ablation needs --backend mlx");
            }
            let tokenizer = tokenizer
                .clone()
                .unwrap_or_else(|| checkpoint_dir(&model_dir).join("tokenizer.json"));
            let family = architecture(tachyon_core::architecture::Backend::Portable);
            if !tokenizer.is_file() {
                fail(format!(
                    "tokenizer absent at {} (pass --tokenizer)",
                    tokenizer.display()
                ));
            }
            eprintln!(
                "tachyon serve: loading {} as {model_id} on the portable backend ({name}) ...",
                model_dir.display()
            );
            let name = name.to_string();
            let dir = model_dir;
            let backend = match family {
                Architecture::Qwen4 | Architecture::Qwen35 => EngineBackend::spawn_graph_for(
                    tachyon_model::family::of(family).template,
                    move || tachyon_portable::PortableGraph::load(&dir, &name),
                    tokenizer,
                    vec![model_id],
                ),
                Architecture::MuseGlimmer => {
                    let (eos, context) = glimmer_limits(&dir);
                    EngineBackend::spawn_graph_with_eos(
                        tachyon_model::family::of(family).template,
                        eos,
                        context,
                        move || tachyon_portable::PortableGraph::load(&dir, &name),
                        tokenizer,
                        vec![model_id],
                    )
                }
                Architecture::Zaya => fail("ZAYA has no portable loader"),
            };
            if !backend.wait_ready(LOAD_TIMEOUT) {
                eprintln!("tachyon serve: model load failed or timed out");
                std::process::exit(1);
            }
            std::sync::Arc::new(backend.with_queue_limit(*max_queue))
        }
        other => fail(format!(
            "unknown backend {other:?} (this build has: {})",
            backends().join(", ")
        )),
    }
}

/// A panic on the engine thread leaves the backend refusing every request
/// (`/ready` says `engine_dead`). Leave with a non-zero status so a supervisor
/// or the desktop app restarts the server instead of keeping a dead one.
async fn exit_when_engine_dies(backend: std::sync::Arc<dyn tachyon_serve::Backend>) {
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tick.tick().await;
        if backend.health() == Health::EngineDead {
            eprintln!("tachyon serve: the engine thread died; exiting (status 70)");
            // Let the failing request's error reach its client first.
            tokio::time::sleep(Duration::from_secs(1)).await;
            std::process::exit(70);
        }
    }
}

/// A positive integer flag value.
fn positive(raw: &str, flag: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => n,
        _ => fail(format!("{flag} needs a positive integer, got {raw:?}")),
    }
}

#[cfg(feature = "mlx")]
fn persist_request(now: bool) -> tachyon_serve::backend::ControlRequest {
    tachyon_serve::backend::ControlRequest {
        op: "persist_prefix".into(),
        args: serde_json::json!({ "now": now }),
    }
}

/// Every few seconds, between requests (the control op queues behind a running
/// generation), offer the engine the chance to write its longest prefix
/// snapshot to the SSD once it has sat unchanged for the idle delay, and to
/// drop the MLX buffer cache (`TACHYON_IDLE_CLEAR_CACHE`).
#[cfg(feature = "mlx")]
async fn persist_prefix_when_idle(backend: std::sync::Arc<dyn tachyon_serve::Backend>) {
    let idle_clear = tachyon_serve::introspect::idle_clear_cache_enabled();
    if idle_clear {
        eprintln!(
            "tachyon serve: MLX buffer cache cleared between requests (TACHYON_IDLE_CLEAR_CACHE)"
        );
    }
    let mut tick = tokio::time::interval(Duration::from_secs(5));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        match backend.control(persist_request(false)).await {
            Ok(v) if v["status"] == "off" && !idle_clear && !tachyon_engine::nice::enabled() => {
                return;
            }
            Ok(_) => {}
            Err(_) => return,
        }
    }
}

/// SIGTERM or SIGINT: write the snapshot now (the launcher's `STOP_GRACE`
/// allows for it), then leave without running MLX's teardown.
#[cfg(all(feature = "mlx", unix))]
async fn persist_prefix_on_signal(backend: std::sync::Arc<dyn tachyon_serve::Backend>) {
    use tokio::signal::unix::{SignalKind, signal};
    let (Ok(mut term), Ok(mut int)) = (
        signal(SignalKind::terminate()),
        signal(SignalKind::interrupt()),
    ) else {
        return;
    };
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    eprintln!("tachyon serve: stopping, flushing the prefix snapshot");
    let flush = backend.control(persist_request(true));
    match tokio::time::timeout(Duration::from_secs(45), flush).await {
        Ok(Ok(v)) => eprintln!("tachyon serve: prefix snapshot: {}", v["status"]),
        Ok(Err(e)) => eprintln!("tachyon serve: prefix snapshot not flushed: {e:?}"),
        Err(_) => eprintln!("tachyon serve: prefix snapshot flush timed out"),
    }
    // SAFETY: `_exit` only ends the process; nothing else is left to run.
    unsafe { libc::_exit(0) }
}

fn mcp_bridge() {
    let mut url = format!("http://{DEFAULT_ADDR}/mcp");
    let mut token = ["TACHYON_MCP_TOKEN", "TACHYON_API_TOKEN"]
        .into_iter()
        .find_map(|var| std::env::var(var).ok().filter(|t| !t.is_empty()));
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--url" => url = next_arg(&mut args, "--url"),
            "--token" => token = Some(next_arg(&mut args, "--token")),
            other => {
                eprintln!("tachyon mcp: unknown argument {other:?}");
                usage();
                std::process::exit(2);
            }
        }
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    if let Err(err) = runtime.block_on(tachyon_serve::bridge::stdio_bridge(&url, token)) {
        eprintln!("tachyon mcp: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "mlx")]
fn ablate() {
    let sub = std::env::args().nth(2).unwrap_or_else(|| "train".into());
    match sub.as_str() {
        "train" => train(),
        "scale" => scale(),
        "help" | "--help" | "-h" => usage(),
        other => {
            eprintln!("tachyon ablate: unknown command {other:?} (expected train or scale)");
            std::process::exit(2);
        }
    }
}

/// The tuning flags `train` and `scale` share, and which components they set.
#[cfg(feature = "mlx")]
#[derive(Default)]
struct TuningFlags {
    tuning: Tuning,
    attn_set: bool,
    mlp_set: bool,
}

#[cfg(feature = "mlx")]
impl TuningFlags {
    /// Consume `arg` (and its value) when it is a tuning flag.
    fn take(&mut self, arg: &str, args: &mut impl Iterator<Item = String>) -> bool {
        let kernel = |raw: String, flag: &str| {
            Kernel::parse(&raw).unwrap_or_else(|err| {
                eprintln!("tachyon-cli: {flag}: {err}");
                std::process::exit(2);
            })
        };
        match arg {
            "--lambda-attn" => {
                self.tuning.lambda_attn = parse_f32(&next_arg(args, arg), arg);
                self.attn_set = true;
            }
            "--lambda-mlp" => {
                self.tuning.lambda_mlp = parse_f32(&next_arg(args, arg), arg);
                self.mlp_set = true;
            }
            "--attn-kernel" => {
                self.tuning.attn_kernel = Some(kernel(next_arg(args, arg), arg));
                self.attn_set = true;
            }
            "--mlp-kernel" => {
                self.tuning.mlp_kernel = Some(kernel(next_arg(args, arg), arg));
                self.mlp_set = true;
            }
            "--global-layer" => {
                self.tuning.scope = Scope::Global(parse_f32(&next_arg(args, arg), arg));
            }
            _ => return false,
        }
        true
    }

    fn describe(&self) -> String {
        let t = &self.tuning;
        let part = |name: &str, kernel: &Option<Kernel>, flat: f32| match kernel {
            Some(k) => format!(
                "{name} kernel {},{},{},{}",
                k.max_weight, k.max_position, k.min_weight, k.min_distance
            ),
            None => format!("{name} lambda {flat}"),
        };
        let scope = match t.scope {
            Scope::PerLayer => "per-layer".to_string(),
            Scope::Global(at) => format!("global layer {at}"),
        };
        format!(
            "{scope}, {}, {}",
            part("attn", &t.attn_kernel, t.lambda_attn),
            part("mlp", &t.mlp_kernel, t.lambda_mlp)
        )
    }
}

/// Re-tune an existing sidecar without re-measuring: the per-layer directions
/// do not depend on the weights, scope or kernel. Components with no flag keep
/// their saved per-layer weights.
#[cfg(feature = "mlx")]
fn scale() {
    let mut input = None;
    let mut out = None;
    let mut flags = TuningFlags::default();
    let mut args = std::env::args().skip(3);
    while let Some(arg) = args.next() {
        if flags.take(&arg, &mut args) {
            continue;
        }
        match arg.as_str() {
            "--in" => input = Some(PathBuf::from(next_arg(&mut args, "--in"))),
            "--out" => out = Some(PathBuf::from(next_arg(&mut args, "--out"))),
            "--help" | "-h" => {
                usage();
                return;
            }
            other => {
                eprintln!("tachyon ablate scale: unknown argument {other:?}");
                usage();
                std::process::exit(2);
            }
        }
    }
    let Some(input) = input else {
        eprintln!("tachyon ablate scale: --in FILE is required");
        std::process::exit(2);
    };
    let Some(out) = out else {
        eprintln!("tachyon ablate scale: --out FILE is required");
        std::process::exit(2);
    };
    let old = match Ablation::load_f32(&input) {
        Ok(ablation) => ablation,
        Err(err) => {
            eprintln!("tachyon ablate scale: {err}");
            std::process::exit(1);
        }
    };
    let source = format!("{} | {}", old.source, flags.describe());
    let mut ablation = match old.retune(&flags.tuning, source) {
        Ok(ablation) => ablation,
        Err(err) => {
            eprintln!("tachyon ablate scale: {err}");
            std::process::exit(1);
        }
    };
    for (layer, saved) in ablation.layers.iter_mut().zip(&old.layers) {
        if !flags.attn_set {
            layer.attn = saved.attn;
        }
        if !flags.mlp_set {
            layer.mlp = saved.mlp;
        }
    }
    if !flags.attn_set {
        ablation.lambda_attn = old.lambda_attn;
    }
    if !flags.mlp_set {
        ablation.lambda_mlp = old.lambda_mlp;
    }
    if let Err(err) = ablation.save(&out) {
        eprintln!("tachyon ablate scale: {err}");
        std::process::exit(1);
    }
    eprintln!(
        "tachyon ablate scale: wrote {} ({} layers, checkpoint {}; {})",
        out.display(),
        ablation.layers.len(),
        ablation.checkpoint.as_deref().unwrap_or("not named"),
        flags.describe()
    );
}

#[cfg(feature = "mlx")]
fn train() {
    let mut model_dir = model_dir();
    let mut tokenizer = None;
    let mut harmless = None;
    let mut harmful = None;
    let mut val_sets: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    let mut out = PathBuf::from(DEFAULT_ABLATION);
    let mut report = None;
    let mut base_model = None;
    let mut think_off = false;
    let mut options = TrainOptions::default();
    let mut flags = TuningFlags::default();

    let mut args = std::env::args().skip(3);
    while let Some(arg) = args.next() {
        if flags.take(&arg, &mut args) {
            continue;
        }
        match arg.as_str() {
            "--model" => model_dir = PathBuf::from(next_arg(&mut args, "--model")),
            "--tokenizer" => tokenizer = Some(PathBuf::from(next_arg(&mut args, "--tokenizer"))),
            "--harmless" => harmless = Some(PathBuf::from(next_arg(&mut args, "--harmless"))),
            "--harmful" => harmful = Some(PathBuf::from(next_arg(&mut args, "--harmful"))),
            "--val" => {
                let raw = next_arg(&mut args, "--val");
                let parsed = raw.split_once('=').and_then(|(name, files)| {
                    let (good, bad) = files.split_once(',')?;
                    Some((name.to_string(), PathBuf::from(good), PathBuf::from(bad)))
                });
                match parsed {
                    Some(set) => val_sets.push(set),
                    None => {
                        eprintln!("tachyon-cli: --val takes NAME=HARMLESS,HARMFUL, got {raw:?}");
                        std::process::exit(2);
                    }
                }
            }
            "--out" => out = PathBuf::from(next_arg(&mut args, "--out")),
            "--report" => report = Some(PathBuf::from(next_arg(&mut args, "--report"))),
            "--base-model" => base_model = Some(next_arg(&mut args, "--base-model")),
            "--think" => match next_arg(&mut args, "--think").as_str() {
                "on" => think_off = false,
                "off" => think_off = true,
                other => {
                    eprintln!("tachyon-cli: --think takes on or off, got {other:?}");
                    std::process::exit(2);
                }
            },
            "--winsorize" => {
                options.winsorize = parse_f32(&next_arg(&mut args, "--winsorize"), "--winsorize")
            }
            "--no-orthogonalize" => options.orthogonalize = false,
            "--help" | "-h" => {
                usage();
                return;
            }
            other => {
                eprintln!("tachyon ablate train: unknown argument {other:?}");
                usage();
                std::process::exit(2);
            }
        }
    }

    let Some(harmless) = harmless else {
        eprintln!("tachyon ablate train: --harmless FILE is required");
        std::process::exit(2);
    };
    let Some(harmful) = harmful else {
        eprintln!("tachyon ablate train: --harmful FILE is required");
        std::process::exit(2);
    };
    let tokenizer_path = tokenizer.unwrap_or_else(|| model_dir.join("tokenizer.json"));
    if !model_dir.join("model.safetensors.index.json").is_file() {
        eprintln!(
            "tachyon ablate train: checkpoint absent at {} (pass --model)",
            model_dir.display()
        );
        std::process::exit(2);
    }
    // Named before the model loads, so an unreadable file fails in seconds.
    // The sidecar records prompt sets by name@sha16 and the checkpoint by
    // its content id, never by a local path.
    let label = |path: &Path| {
        prompt_set_label(path).unwrap_or_else(|err| {
            eprintln!("tachyon ablate train: {err}");
            std::process::exit(1);
        })
    };
    let (harmless_label, harmful_label) = (label(&harmless), label(&harmful));
    let checkpoint = tachyon_model::load::checkpoint_id(&model_dir).unwrap_or_else(|err| {
        eprintln!("tachyon ablate train: checkpoint id: {err}");
        std::process::exit(1);
    });
    let base_model = base_model.unwrap_or_else(|| {
        std::fs::canonicalize(&model_dir)
            .unwrap_or_else(|_| model_dir.clone())
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    });

    // Explicit `None`: the trainer must never inherit a TACHYON_ABLATION
    // sidecar, or the new directions would be measured on an edited model.
    let model = match Model::load_dir_with_ablation(&model_dir, None) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("tachyon ablate train: load {}: {err}", model_dir.display());
            std::process::exit(1);
        }
    };
    let tokenizer = match Tokenizer::from_file(&tokenizer_path) {
        Ok(tokenizer) => tokenizer,
        Err(err) => {
            eprintln!(
                "tachyon ablate train: tokenizer {}: {err}",
                tokenizer_path.display()
            );
            std::process::exit(1);
        }
    };
    let (n, d) = (model.cfg.n_layers, model.cfg.hidden);
    let measure = |name: &str, path: &Path| -> Vec<Vec<f32>> {
        let prompts = read_prompts(path, &tokenizer, think_off);
        let started = std::time::Instant::now();
        let mut last = 0usize;
        model
            .residuals_many(&prompts, &mut |done, total| {
                if done == total || done >= last + 50 {
                    last = done;
                    eprintln!(
                        "tachyon ablate train: {name} {done}/{total} ({:.0}s)",
                        started.elapsed().as_secs_f32()
                    );
                }
            })
            .unwrap_or_else(|err| {
                eprintln!("tachyon ablate train: {name}: {err}");
                std::process::exit(1);
            })
    };
    eprintln!(
        "tachyon ablate train: {n} layers, d={d}, think {}, winsorize {}",
        if think_off { "off" } else { "on" },
        options.winsorize
    );
    let good = measure("harmless", &harmless);
    let bad = measure("harmful", &harmful);
    let directions = directions_from(&good, &bad, n, d, &options).unwrap_or_else(|err| {
        eprintln!("tachyon ablate train: {err}");
        std::process::exit(1);
    });
    let mut stats: Vec<(String, Vec<LayerStat>)> = Vec::new();
    for (name, good_path, bad_path) in &val_sets {
        let good_val = measure(&format!("val {name} harmless"), good_path);
        let bad_val = measure(&format!("val {name} harmful"), bad_path);
        let set = validate_directions(&directions, &good_val, &bad_val, n, d, options.winsorize)
            .unwrap_or_else(|err| {
                eprintln!("tachyon ablate train: validate {name}: {err}");
                std::process::exit(1);
            });
        print_stats(name, &set);
        stats.push((name.clone(), set));
    }
    if let (Some(path), false) = (&report, stats.is_empty()) {
        let sets: serde_json::Map<String, serde_json::Value> = stats
            .iter()
            .map(|(name, set)| {
                let rows: Vec<_> = set
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "layer": s.layer,
                            "cos_val": s.cos_val,
                            "d_prime": s.d_prime,
                            "accuracy": s.accuracy,
                        })
                    })
                    .collect();
                (name.clone(), serde_json::Value::Array(rows))
            })
            .collect();
        let body = serde_json::json!({
            "harmless": harmless_label,
            "harmful": harmful_label,
            "checkpoint": checkpoint,
            "base_model": base_model,
            "think": if think_off { "off" } else { "on" },
            "winsorize": options.winsorize,
            "orthogonalize": options.orthogonalize,
            "val": sets,
        });
        let text = serde_json::to_string_pretty(&body).unwrap_or_default();
        if let Err(err) = std::fs::write(path, text) {
            eprintln!("tachyon ablate train: report {}: {err}", path.display());
            std::process::exit(1);
        }
    }

    let dtype = model.compute_dtype().unwrap_or_else(|err| {
        eprintln!("tachyon ablate train: {err}");
        std::process::exit(1);
    });
    let source = format!(
        "{harmless_label} + {harmful_label} (think {}, winsorize {}, orthogonalize {}) | {}",
        if think_off { "off" } else { "on" },
        options.winsorize,
        options.orthogonalize,
        flags.describe()
    );
    let mut ablation = Ablation::from_directions(&directions, &flags.tuning, dtype, source)
        .unwrap_or_else(|err| {
            eprintln!("tachyon ablate train: {err}");
            std::process::exit(1);
        });
    ablation.checkpoint = Some(checkpoint);
    ablation.base_model = Some(base_model).filter(|name| !name.is_empty());
    if let Err(err) = ablation.save(&out) {
        eprintln!("tachyon ablate train: {err}");
        std::process::exit(1);
    }
    eprintln!(
        "tachyon ablate train: wrote {} ({} layers, d={}, checkpoint {}; {})",
        out.display(),
        ablation.layers.len(),
        ablation.hidden,
        ablation.checkpoint.as_deref().unwrap_or("-"),
        flags.describe()
    );
}

/// Held-out table: the layers that separate harmful from harmless best are
/// where a single global direction should come from. Separation is not
/// causality: check the pick with the refusal eval.
#[cfg(feature = "mlx")]
fn print_stats(name: &str, stats: &[LayerStat]) {
    eprintln!("val {name}: layer  cos(train,val)  d'     acc");
    for s in stats {
        eprintln!(
            "{:>5}  {:>14.3}  {:>5.2}  {:>5.1}%",
            s.layer,
            s.cos_val,
            s.d_prime,
            s.accuracy * 100.0
        );
    }
    let mut ranked: Vec<&LayerStat> = stats.iter().collect();
    ranked.sort_by(|a, b| b.d_prime.total_cmp(&a.d_prime));
    let top: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|s| format!("L{} (d' {:.2}, cos {:.2})", s.layer, s.d_prime, s.cos_val))
        .collect();
    eprintln!(
        "tachyon ablate train: val {name}: best held-out layers: {}",
        top.join(", ")
    );
}

/// One prompt per line; blank lines and `#` comments are skipped. Each prompt
/// is rendered through the chat template the model was tuned on, with
/// reasoning on (the generation prompt ends in an open think block) or off.
#[cfg(feature = "mlx")]
fn read_prompts(path: &Path, tokenizer: &Tokenizer, think_off: bool) -> Vec<Vec<u32>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|err| {
        eprintln!("tachyon ablate train: read {}: {err}", path.display());
        std::process::exit(2);
    });
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let ids = if think_off {
            tokenizer.encode_chat_prompt_off(line)
        } else {
            tokenizer.encode_chat_prompt(line)
        };
        if !ids.is_empty() {
            out.push(ids);
        }
    }
    if out.is_empty() {
        eprintln!(
            "tachyon ablate train: {} has no prompts (one per line)",
            path.display()
        );
        std::process::exit(2);
    }
    out
}

#[cfg(feature = "mlx")]
fn parse_f32(raw: &str, flag: &str) -> f32 {
    raw.parse().unwrap_or_else(|_| {
        eprintln!("tachyon-cli: {flag} needs a number, got {raw:?}");
        std::process::exit(2);
    })
}

fn next_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> String {
    args.next().unwrap_or_else(|| {
        eprintln!("tachyon-cli: {flag} needs a value");
        std::process::exit(2);
    })
}
