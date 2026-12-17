//! `tachyon-cli report`: run a fixed, versioned workload on this machine with
//! the backend `serve` would use, and write one file that says what the
//! machine is, how fast each phase ran, how that changed over time and where
//! a decode step spends its time. The file is a Chrome trace (it opens in
//! ui.perfetto.dev) with the report under `tachyon_report`; a Markdown summary
//! sits next to it, and the command prints a link that opens the
//! device-report issue form. docs/REPORT.md describes the fields.

pub(crate) mod device;
mod sampler;
mod share;
mod trace;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use serde_json::{Value, json};
use tachyon_serve::Backend;
use tachyon_serve::backend::{
    ControlRequest, Delta, GenerateRequest, Message, Role, Sampling, Thinking,
};

use trace::{TID_REQUESTS, Trace, fnv1a, median, percentile, round2};

/// Version of the `tachyon_report` object.
pub const SCHEMA: u32 = 1;
/// Version of the prompts and scenario order; reports compare only within one.
pub const WORKLOAD: &str = "v1";

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub preset: String,
    pub backend: String,
    /// Prompt lengths of the prefill scenarios, tokens.
    pub lens: Vec<usize>,
    /// Tokens decoded after each prefill (decode speed at that depth).
    pub depth_tokens: usize,
    /// Tokens of the long decode scenario.
    pub decode_tokens: usize,
    pub reps: usize,
    /// Seconds of back-to-back decode after the scenarios (throttling).
    pub sustain_s: u64,
    pub sample_ms: u64,
    pub profile: bool,
    pub profile_reps: usize,
}

impl Settings {
    /// The workload of `preset` (`quick`, `standard`, `full`); the CPU
    /// backends run a lighter one, since they are 10-100x slower.
    pub fn preset(preset: &str, backend: &str) -> Option<Self> {
        let cpu = !matches!(backend, "mlx" | "mock");
        let (lens, depth, decode, reps, sustain) = match (preset, cpu) {
            ("quick", false) => (vec![128], 16, 64, 1, 0),
            ("standard", false) => (vec![128, 512, 2048], 32, 256, 3, 0),
            ("full", false) => (vec![128, 512, 2048, 8192], 64, 512, 5, 120),
            ("quick", true) => (vec![64], 8, 16, 1, 0),
            ("standard", true) => (vec![128, 512], 16, 64, 2, 0),
            ("full", true) => (vec![128, 512, 2048], 32, 128, 3, 60),
            _ => return None,
        };
        Some(Self {
            preset: preset.into(),
            backend: backend.into(),
            lens,
            depth_tokens: depth,
            decode_tokens: decode,
            reps,
            sustain_s: sustain,
            sample_ms: 250,
            profile: preset != "quick",
            profile_reps: if preset == "full" { 20 } else { 10 },
        })
    }

    fn json(&self) -> Value {
        json!({
            "preset": self.preset,
            "backend": self.backend,
            "lens": self.lens,
            "depth_tokens": self.depth_tokens,
            "decode_tokens": self.decode_tokens,
            "reps": self.reps,
            "sustain_s": self.sustain_s,
            "sample_ms": self.sample_ms,
            "profile": self.profile,
            "profile_reps": self.profile_reps,
            "sampling": "greedy, thinking off",
        })
    }
}

struct Args {
    settings: Settings,
    model_dir: PathBuf,
    tokenizer: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn usage_exit(msg: &str) -> ! {
    eprintln!("tachyon report: {msg}");
    eprintln!(
        "usage: tachyon-cli report [--quick | --full] [--backend BACKEND] [--model DIR] [--tokenizer FILE]\n\
         \x20                        [--out FILE] [--lens N,N,..] [--depth-tokens N] [--tokens N] [--reps N]\n\
         \x20                        [--sustain SECS] [--no-profile] [--sample-ms MS]"
    );
    std::process::exit(2);
}

fn parse_num<T: std::str::FromStr>(raw: &str, flag: &str) -> T {
    raw.parse()
        .unwrap_or_else(|_| usage_exit(&format!("{flag} takes a number, got {raw:?}")))
}

fn parse_args(raw: impl Iterator<Item = String>) -> Args {
    let mut preset = "standard".to_string();
    let mut backend =
        std::env::var("TACHYON_BACKEND").unwrap_or_else(|_| crate::backends()[0].to_string());
    let mut model_dir = crate::model_dir();
    let mut tokenizer = None;
    let mut out = None;
    let mut lens: Option<Vec<usize>> = None;
    let mut depth = None;
    let mut tokens = None;
    let mut reps = None;
    let mut sustain = None;
    let mut sample_ms = None;
    let mut no_profile = false;
    let mut args = raw;
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| crate::next_arg(&mut args, flag);
        match arg.as_str() {
            "--quick" => preset = "quick".into(),
            "--full" => preset = "full".into(),
            "--backend" => backend = value("--backend"),
            "--model" => model_dir = PathBuf::from(value("--model")),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value("--tokenizer"))),
            "--out" => out = Some(PathBuf::from(value("--out"))),
            "--lens" => {
                let raw = value("--lens");
                lens = Some(
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| parse_num(s, "--lens"))
                        .collect(),
                );
            }
            "--depth-tokens" => depth = Some(parse_num(&value("--depth-tokens"), "--depth-tokens")),
            "--tokens" => tokens = Some(parse_num(&value("--tokens"), "--tokens")),
            "--reps" => reps = Some(parse_num(&value("--reps"), "--reps")),
            "--sustain" => sustain = Some(parse_num(&value("--sustain"), "--sustain")),
            "--sample-ms" => sample_ms = Some(parse_num(&value("--sample-ms"), "--sample-ms")),
            "--no-profile" => no_profile = true,
            "--help" | "-h" => usage_exit("run a fixed workload and write a device report"),
            other => usage_exit(&format!("unknown argument {other:?}")),
        }
    }
    let mut settings = Settings::preset(&preset, &backend).expect("known preset");
    if let Some(v) = lens {
        settings.lens = v;
    }
    settings.depth_tokens = depth.unwrap_or(settings.depth_tokens).max(1);
    settings.decode_tokens = tokens.unwrap_or(settings.decode_tokens).max(2);
    settings.reps = reps.unwrap_or(settings.reps).max(1);
    settings.sustain_s = sustain.unwrap_or(settings.sustain_s);
    settings.sample_ms = sample_ms.unwrap_or(settings.sample_ms).clamp(20, 10_000);
    if no_profile {
        settings.profile = false;
    }
    if settings.lens.iter().any(|&l| l < 16) {
        usage_exit("--lens values must be at least 16 tokens");
    }
    Args {
        settings,
        model_dir,
        tokenizer,
        out,
    }
}

/// One generation of the workload, timed from the client side of the
/// backend, plus the engine's own record of it.
#[derive(Clone, Debug, Default)]
struct Run {
    scenario: String,
    kind: &'static str,
    rep: usize,
    start_s: f64,
    /// Seconds from the request to the first streamed text.
    ttft_s: Option<f64>,
    total_s: f64,
    /// Times of the streamed text chunks, seconds since the report started.
    chunks: Vec<f64>,
    prompt_tokens: u32,
    cached_tokens: u32,
    output_tokens: u32,
    finish: String,
    text: String,
    /// The engine's trace of this request (`traces` control op), if any.
    engine: Value,
    error: Option<String>,
}

impl Run {
    fn gaps_ms(&self) -> Vec<f64> {
        self.chunks
            .windows(2)
            .map(|w| (w[1] - w[0]) * 1e3)
            .collect()
    }

    /// Engine-measured TTFT when the engine reports one.
    fn ttft_ms(&self) -> Option<f64> {
        self.engine["ttft_ms"]
            .as_f64()
            .or(self.ttft_s.map(|t| t * 1e3))
    }

    fn client_decode_tok_s(&self) -> Option<f64> {
        let first = self.ttft_s?;
        let span = self.total_s - first;
        (self.output_tokens > 1 && span > 0.0).then(|| (self.output_tokens - 1) as f64 / span)
    }

    fn decode_tok_s(&self) -> Option<f64> {
        self.engine["decode_tok_s"]
            .as_f64()
            .filter(|v| *v > 0.0)
            .or(self.client_decode_tok_s())
    }

    fn prefill_tok_s(&self) -> Option<f64> {
        let ms = self.ttft_ms()?;
        let fresh = self.prompt_tokens.saturating_sub(self.cached_tokens);
        (ms > 0.0 && fresh > 0).then(|| fresh as f64 / (ms / 1e3))
    }

    fn json(&self) -> Value {
        let mut gaps = self.gaps_ms();
        gaps.sort_by(f64::total_cmp);
        let p = |q: f64| percentile(&gaps, q).map(round2);
        json!({
            "scenario": self.scenario,
            "kind": self.kind,
            "rep": self.rep,
            "start_s": round2(self.start_s),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "finish": self.finish,
            "client": {
                "ttft_ms": self.ttft_s.map(|t| round2(t * 1e3)),
                "total_ms": round2(self.total_s * 1e3),
                "decode_tok_s": self.client_decode_tok_s().map(round2),
                "e2e_tok_s": (self.total_s > 0.0)
                    .then(|| round2(self.output_tokens as f64 / self.total_s)),
                "chunks": self.chunks.len(),
                "gap_ms": {"p50": p(50.0), "p90": p(90.0), "p99": p(99.0), "max": gaps.last().copied().map(round2)},
            },
            "ttft_ms": self.ttft_ms().map(round2),
            "prefill_tok_s": self.prefill_tok_s().map(round2),
            "decode_tok_s": self.decode_tok_s().map(round2),
            "text_hash": fnv1a(self.text.as_bytes()),
            "engine": self.engine,
            "error": self.error,
        })
    }
}

/// Words of the synthetic prompts: common, so the tokenizer gives about one
/// token each, and fixed, so every machine reads the same text.
const WORDS: [&str; 64] = [
    "time", "river", "light", "stone", "market", "garden", "window", "letter", "morning", "north",
    "paper", "silver", "number", "engine", "village", "forest", "bridge", "winter", "music",
    "doctor", "harbor", "island", "orange", "pocket", "station", "summer", "table", "valley",
    "yellow", "answer", "basket", "candle", "dinner", "family", "ground", "hammer", "kitchen",
    "ladder", "mirror", "needle", "ocean", "pencil", "rabbit", "school", "ticket", "uncle",
    "wagon", "yard", "animal", "button", "circle", "desert", "feather", "guitar", "honey",
    "jacket", "lemon", "machine", "planet", "quiet", "rocket", "simple", "travel", "wonder",
];

/// `words` words of deterministic text in short sentences.
fn filler(seed: u64, words: usize) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    let mut out = String::with_capacity(words * 7);
    let mut in_sentence = 0;
    let mut sentence_len = 8 + next() % 7;
    for i in 0..words {
        let w = WORDS[next() % WORDS.len()];
        if in_sentence == 0 {
            if i > 0 {
                out.push(' ');
            }
            let mut c = w.chars();
            if let Some(f) = c.next() {
                out.extend(f.to_uppercase());
                out.push_str(c.as_str());
            }
        } else {
            out.push(' ');
            out.push_str(w);
        }
        in_sentence += 1;
        if in_sentence == sentence_len || i + 1 == words {
            out.push('.');
            in_sentence = 0;
            sentence_len = 8 + next() % 7;
        }
    }
    out
}

fn notes_prompt(seed: u64, words: usize) -> Vec<Message> {
    vec![Message::new(
        Role::User,
        format!(
            "Notes {seed:04x}:\n{}\n\nIn one short sentence, what are these notes about?",
            filler(seed, words)
        ),
    )]
}

fn decode_prompt(seed: u64) -> Vec<Message> {
    vec![Message::new(
        Role::User,
        format!(
            "Request {seed:04x}. Write the numbers from one to five hundred in English words, \
             separated by commas, and nothing else."
        ),
    )]
}

struct Session {
    backend: Arc<dyn Backend>,
    rt: tokio::runtime::Runtime,
    t0: Instant,
    model_id: String,
    trace: Trace,
    seed: u64,
}

impl Session {
    fn control(&self, op: &str, args: Value) -> Result<Value, String> {
        self.rt
            .block_on(self.backend.control(ControlRequest {
                op: op.into(),
                args,
            }))
            .map_err(|e| e.to_string())
    }

    fn next_seed(&mut self) -> u64 {
        self.seed += 1;
        self.seed
    }

    fn generate(
        &mut self,
        kind: &'static str,
        scenario: String,
        rep: usize,
        messages: Vec<Message>,
        max_tokens: usize,
    ) -> Run {
        let req = GenerateRequest {
            model: self.model_id.clone(),
            messages,
            max_tokens,
            sampling: Sampling {
                temperature: Some(0.0),
                seed: Some(1),
                ..Sampling::default()
            },
            thinking: Some(Thinking::disabled()),
            request_id: format!("report-{}", self.seed),
            ..GenerateRequest::default()
        };
        let t0 = self.t0;
        let start = Instant::now();
        let mut run = Run {
            scenario,
            kind,
            rep,
            start_s: t0.elapsed().as_secs_f64(),
            ..Run::default()
        };
        let backend = Arc::clone(&self.backend);
        self.rt.block_on(async {
            let mut stream = match backend.stream(req) {
                Ok(s) => s,
                Err(e) => {
                    run.error = Some(e.to_string());
                    return;
                }
            };
            while let Some(item) = stream.next().await {
                match item {
                    Ok(Delta::Text(t)) => {
                        if t.is_empty() {
                            continue;
                        }
                        if run.ttft_s.is_none() {
                            run.ttft_s = Some(start.elapsed().as_secs_f64());
                        }
                        run.chunks.push(t0.elapsed().as_secs_f64());
                        run.text.push_str(&t);
                    }
                    Ok(Delta::Logprobs(_)) => {}
                    Ok(Delta::Done {
                        finish_reason,
                        usage,
                    }) => {
                        run.finish = format!("{finish_reason:?}").to_lowercase();
                        run.prompt_tokens = usage.input_tokens;
                        run.cached_tokens = usage.cached_tokens;
                        run.output_tokens = usage.output_tokens;
                    }
                    Err(e) => {
                        run.error = Some(e.to_string());
                        break;
                    }
                }
            }
        });
        run.total_s = start.elapsed().as_secs_f64();
        if run.error.is_none()
            && let Ok(v) = self.control("traces", json!({"limit": 1}))
        {
            run.engine = v["traces"][0].clone();
        }
        self.record(&run);
        run
    }

    fn record(&mut self, run: &Run) {
        let args = json!({
            "scenario": run.scenario,
            "rep": run.rep,
            "prompt_tokens": run.prompt_tokens,
            "output_tokens": run.output_tokens,
            "ttft_ms": run.ttft_ms().map(round2),
            "decode_tok_s": run.decode_tok_s().map(round2),
            "path": run.engine["path"],
            "error": run.error,
        });
        let start = trace::us(run.start_s);
        let end = trace::us(run.start_s + run.total_s).max(start);
        self.trace
            .span_us(TID_REQUESTS, &run.scenario, start, end, args);
        if let Some(ttft) = run.ttft_s {
            let first = trace::us(run.start_s + ttft).clamp(start, end);
            self.trace.span_us(
                TID_REQUESTS,
                "prefill",
                start,
                first,
                json!({"tokens": run.prompt_tokens}),
            );
            self.trace.span_us(
                TID_REQUESTS,
                "decode",
                first,
                end,
                json!({"tokens": run.output_tokens}),
            );
        }
        for w in run.chunks.windows(2) {
            self.trace.counter(
                "chunk_gap_ms",
                w[1],
                json!({"gap": round2((w[1] - w[0]) * 1e3)}),
            );
        }
    }
}

fn say(run: &Run, done: usize, total: usize) {
    match &run.error {
        Some(e) => eprintln!(
            "tachyon report: [{done}/{total}] {} failed: {e}",
            run.scenario
        ),
        None => eprintln!(
            "tachyon report: [{done}/{total}] {} rep {}: {} prompt tok, TTFT {} ms, decode {} tok/s",
            run.scenario,
            run.rep + 1,
            run.prompt_tokens,
            run.ttft_ms().map_or("-".into(), |v| format!("{v:.0}")),
            run.decode_tok_s().map_or("-".into(), |v| format!("{v:.2}")),
        ),
    }
}

/// Token count of a notes prompt of `words` words: `intercept + slope * words`,
/// fitted on two warmup requests.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    intercept: f64,
    slope: f64,
}

impl Fit {
    fn from(a: (usize, u32), b: (usize, u32)) -> Self {
        let dw = b.0 as f64 - a.0 as f64;
        let slope = (f64::from(b.1) - f64::from(a.1)) / dw;
        if !(0.2..=4.0).contains(&slope) {
            return Self {
                intercept: 24.0,
                slope: 1.2,
            };
        }
        Self {
            intercept: f64::from(a.1) - slope * a.0 as f64,
            slope,
        }
    }

    fn words_for(&self, tokens: usize) -> usize {
        ((tokens as f64 - self.intercept) / self.slope)
            .round()
            .max(4.0) as usize
    }
}

fn aggregate(runs: &[Run]) -> Vec<Value> {
    let mut order: Vec<&str> = Vec::new();
    for r in runs {
        if r.kind != "warmup" && !order.contains(&r.scenario.as_str()) {
            order.push(&r.scenario);
        }
    }
    order
        .into_iter()
        .map(|scenario| {
            let group: Vec<&Run> = runs
                .iter()
                .filter(|r| r.scenario == scenario && r.error.is_none())
                .collect();
            let col = |f: &dyn Fn(&Run) -> Option<f64>| -> Vec<f64> {
                group.iter().filter_map(|r| f(r)).collect()
            };
            let ttft = col(&|r| r.ttft_ms());
            let prefill = col(&|r| r.prefill_tok_s());
            let decode = col(&|r| r.decode_tok_s());
            let prompt = col(&|r| Some(f64::from(r.prompt_tokens)));
            let output = col(&|r| Some(f64::from(r.output_tokens)));
            let mut gaps: Vec<f64> = group.iter().flat_map(|r| r.gaps_ms()).collect();
            gaps.sort_by(f64::total_cmp);
            let fold = |v: &[f64], f: fn(f64, f64) -> f64| v.iter().copied().reduce(f);
            let decode_med = median(&decode);
            let spread = match (fold(&decode, f64::min), fold(&decode, f64::max), decode_med) {
                (Some(lo), Some(hi), Some(m)) if decode.len() > 1 && m > 0.0 => {
                    Some(round2((hi - lo) / m * 100.0))
                }
                _ => None,
            };
            let hashes: Vec<String> = group.iter().map(|r| fnv1a(r.text.as_bytes())).collect();
            let deterministic = (group.len() > 1 && group[0].kind != "sustain")
                .then(|| hashes.iter().all(|h| *h == hashes[0]));
            let drift = (group.first().map(|r| r.kind) == Some("sustain") && decode.len() >= 4)
                .then(|| {
                    let q = decode.len() / 4;
                    let head = decode[..q].iter().sum::<f64>() / q as f64;
                    let tail = decode[decode.len() - q..].iter().sum::<f64>() / q as f64;
                    round2((tail - head) / head * 100.0)
                });
            json!({
                "scenario": scenario,
                "kind": group.first().map(|r| r.kind),
                "n": group.len(),
                "failed": runs.iter().filter(|r| r.scenario == scenario && r.error.is_some()).count(),
                "prompt_tokens": median(&prompt),
                "output_tokens": median(&output),
                "ttft_ms": median(&ttft).map(round2),
                "ttft_ms_min": fold(&ttft, f64::min).map(round2),
                "ttft_ms_max": fold(&ttft, f64::max).map(round2),
                "prefill_tok_s": median(&prefill).map(round2),
                "decode_tok_s": decode_med.map(round2),
                "decode_tok_s_min": fold(&decode, f64::min).map(round2),
                "decode_tok_s_max": fold(&decode, f64::max).map(round2),
                "decode_spread_pct": spread,
                "gap_ms_p50": percentile(&gaps, 50.0).map(round2),
                "gap_ms_p90": percentile(&gaps, 90.0).map(round2),
                "gap_ms_p99": percentile(&gaps, 99.0).map(round2),
                "deterministic": deterministic,
                "drift_pct": drift,
                "path": group.first().map(|r| r.engine["path"].clone()),
            })
        })
        .collect()
}

/// Name, size and quantization of the checkpoint, without its path.
fn model_facts(dir: &Path, model_id: &str) -> Value {
    let mut files = 0u64;
    let mut bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.filter_map(Result::ok) {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") || name.ends_with(".gguf") {
                files += 1;
                bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    let config = std::fs::read(dir.join("config.json")).ok();
    let cfg: Value = config
        .as_deref()
        .and_then(|b| serde_json::from_slice(b).ok())
        .unwrap_or(Value::Null);
    let q = cfg
        .get("quantization")
        .or_else(|| cfg.get("quantization_config"));
    let quant = q.and_then(|q| {
        let bits = q["bits"].as_u64()?;
        Some(match q["group_size"].as_u64() {
            Some(g) => format!("{bits}-bit g{g}"),
            None => format!("{bits}-bit"),
        })
    });
    let mut fingerprint = config.unwrap_or_default();
    if let Ok(index) = std::fs::read(dir.join("model.safetensors.index.json")) {
        fingerprint.extend_from_slice(&index);
    }
    json!({
        "id": model_id,
        "dir_name": dir.file_name().map(|n| n.to_string_lossy().into_owned()),
        "model_type": cfg["model_type"],
        "architecture": cfg["architectures"][0],
        "quant": quant,
        "weight_files": files,
        "weight_bytes": bytes,
        "config_hash": (!fingerprint.is_empty()).then(|| fnv1a(&fingerprint)),
    })
}

/// `YYYY-MM-DDTHH:MM:SSZ` and `YYYYMMDD-HHMMSS` for `secs` since the epoch.
fn utc(secs: u64) -> (String, String) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (h, m, s) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mo <= 2);
    (
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z"),
        format!("{y:04}{mo:02}{d:02}-{h:02}{m:02}{s:02}"),
    )
}

fn warnings(report: &Value, runs: &[Run], aggregates: &[Value]) -> Vec<String> {
    let mut w = Vec::new();
    if report["build"]["profile"] == "debug" {
        w.push("debug build: timings are not representative (build with --release)".into());
    }
    let power = &report["device"]["power"];
    if power["source"] == "battery" {
        w.push("on battery power: clocks may be limited".into());
    }
    if power["power_mode"] == "low" {
        w.push("low power mode is on: clocks are limited".into());
    }
    let start = &report["system"]["at_start"];
    let logical = report["device"]["cpu"]["logical"].as_f64().unwrap_or(1.0);
    if let Some(load) = start["load1"].as_f64()
        && load > (logical / 2.0).max(2.0)
    {
        w.push(format!(
            "the machine was busy at start (load {load:.1} on {logical} threads)"
        ));
    }
    if start["pressure"].as_u64().is_some_and(|p| p >= 2) {
        w.push("memory pressure was already raised at start: close large apps".into());
    }
    let m = &report["system"]["measured"];
    if m["max_thermal"].as_u64().is_some_and(|t| t >= 2) {
        w.push("thermal pressure reached heavy during the run: numbers are throttled".into());
    }
    if m["max_pressure"].as_u64().is_some_and(|p| p >= 2) {
        w.push("memory pressure reached warning or critical during the run".into());
    }
    if m["swapouts"].as_u64().is_some_and(|s| s > 0) {
        w.push("the system swapped during the run: memory-bound numbers".into());
    }
    if let (Some(a), Some(b)) = (
        start["swap_used"].as_u64(),
        m["max_swap_used_bytes"].as_u64(),
    ) && b > a + (64 << 20)
    {
        w.push("swap use grew during the run: memory-bound numbers".into());
    }
    for a in aggregates {
        if a["deterministic"] == false {
            w.push(format!(
                "greedy output differed between repetitions of {}: nondeterminism",
                a["scenario"].as_str().unwrap_or("?")
            ));
        }
        if a["drift_pct"].as_f64().is_some_and(|d| d < -5.0) {
            w.push(format!(
                "decode slowed by {:.1}% over the sustained run: throttling",
                -a["drift_pct"].as_f64().unwrap_or(0.0)
            ));
        }
    }
    let failed = runs.iter().filter(|r| r.error.is_some()).count();
    if failed > 0 {
        w.push(format!("{failed} request(s) failed; see runs[].error"));
    }
    w
}

pub fn run() {
    let args = parse_args(std::env::args().skip(2));
    let settings = args.settings.clone();
    let t0 = Instant::now();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (created_iso, created_stamp) = utc(created);
    let private = device::private_strings();
    let backends = crate::backends();

    eprintln!(
        "tachyon report: {} workload on backend {} ({} prompt lengths x {} reps, decode {} tokens{})",
        settings.preset,
        settings.backend,
        settings.lens.len(),
        settings.reps,
        settings.decode_tokens,
        if settings.sustain_s > 0 {
            format!(", sustain {} s", settings.sustain_s)
        } else {
            String::new()
        }
    );
    eprintln!("tachyon report: keep the machine otherwise idle and on AC power until it ends");

    #[cfg_attr(not(feature = "mlx"), allow(unused_mut))]
    let mut device = device::facts();
    #[cfg(feature = "mlx")]
    if settings.backend == "mlx" {
        let p = tachyon_mlx::probe();
        device["mlx"] = json!({
            "version": p.version,
            "backend": p.backend,
            "device": p.device,
            "arch": p.arch,
            "qmm_ms": p.qmm_ms,
        });
    }
    let at_start = sampler::snapshot(t0.elapsed().as_secs_f64());
    let sampler = sampler::Sampler::start(t0, Duration::from_millis(settings.sample_ms));

    let model_id = crate::DEFAULT_MODEL_ID.to_string();
    let load_start = t0.elapsed().as_secs_f64();
    let backend = crate::load_backend(&crate::Load {
        kind: settings.backend.clone(),
        model_dir: args.model_dir.clone(),
        tokenizer: args.tokenizer.clone(),
        model_id: model_id.clone(),
        ablation: None,
        ablation_default: None,
        lora: None,
        max_queue: tachyon_serve::DEFAULT_QUEUE_LIMIT,
    });
    let load_s = t0.elapsed().as_secs_f64() - load_start;
    let after_load = sampler::snapshot(t0.elapsed().as_secs_f64());
    eprintln!("tachyon report: loaded in {load_s:.1} s");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let mut session = Session {
        backend,
        rt,
        t0,
        model_id: model_id.clone(),
        trace: Trace::new(),
        seed: u64::from(created as u32 & 0xffff) << 8,
    };
    session.trace.span(
        TID_REQUESTS,
        "load",
        load_start,
        load_s,
        json!({"backend": settings.backend}),
    );
    let runtime_before = session
        .control("runtime_stats", json!({}))
        .unwrap_or_else(|e| json!({"unavailable": e}));

    let total = 3 + settings.reps * (settings.lens.len() + 1);
    let mut runs: Vec<Run> = Vec::new();
    let mut done = 0;
    let mut step = |runs: &mut Vec<Run>, run: Run| {
        done += 1;
        say(&run, done, total);
        let warmup_failed = run.kind == "warmup" && run.error.is_some();
        runs.push(run);
        if warmup_failed {
            eprintln!("tachyon report: the backend fails the warmup requests; stopping");
            std::process::exit(1);
        }
    };

    // Warmups: the first pays for kernel compilation and allocation (its TTFT
    // is the cold one); the other two fit prompt length to token count.
    let seed = session.next_seed();
    let cold = session.generate(
        "warmup",
        "first request".into(),
        0,
        vec![Message::new(Role::User, format!("Say hi ({seed:04x})."))],
        8,
    );
    step(&mut runs, cold);
    let (wa, wb) = (64usize, 320usize);
    let seed = session.next_seed();
    let a = session.generate("warmup", "fit short".into(), 0, notes_prompt(seed, wa), 8);
    let a_tokens = a.prompt_tokens;
    step(&mut runs, a);
    let seed = session.next_seed();
    let b = session.generate("warmup", "fit long".into(), 0, notes_prompt(seed, wb), 8);
    let b_tokens = b.prompt_tokens;
    step(&mut runs, b);
    let fit = Fit::from((wa, a_tokens), (wb, b_tokens));

    let measure_start = t0.elapsed().as_secs_f64();
    for rep in 0..settings.reps {
        for &len in &settings.lens {
            let seed = session.next_seed();
            let run = session.generate(
                "prefill",
                format!("prefill {len}"),
                rep,
                notes_prompt(seed, fit.words_for(len)),
                settings.depth_tokens,
            );
            step(&mut runs, run);
        }
        let seed = session.next_seed();
        let run = session.generate(
            "decode",
            format!("decode {}", settings.decode_tokens),
            rep,
            decode_prompt(seed),
            settings.decode_tokens,
        );
        step(&mut runs, run);
    }
    if settings.sustain_s > 0 {
        let until = Instant::now() + Duration::from_secs(settings.sustain_s);
        let mut rep = 0;
        while Instant::now() < until {
            let seed = session.next_seed();
            let run = session.generate(
                "sustain",
                "sustain".into(),
                rep,
                decode_prompt(seed),
                settings.decode_tokens,
            );
            done += 1;
            say(&run, done, done);
            let failed = run.error.is_some();
            runs.push(run);
            rep += 1;
            if failed {
                break;
            }
        }
    }
    let measure_end = t0.elapsed().as_secs_f64();

    let profile = if settings.profile {
        eprintln!("tachyon report: profiling the parts of a decode step ...");
        let p_start = t0.elapsed().as_secs_f64();
        let v = session
            .control("profile", json!({"reps": settings.profile_reps}))
            .unwrap_or_else(|e| json!({"unavailable": e}));
        let p_s = t0.elapsed().as_secs_f64() - p_start;
        session
            .trace
            .span(TID_REQUESTS, "op profile", p_start, p_s, json!({}));
        v
    } else {
        json!({"skipped": true})
    };
    let runtime_after = session
        .control("runtime_stats", json!({}))
        .unwrap_or_else(|e| json!({"unavailable": e}));
    let samples = sampler.finish();
    let end_s = t0.elapsed().as_secs_f64();
    session.trace.samples(&samples);

    let aggregates = aggregate(&runs);
    let sample_output: String = runs
        .iter()
        .rev()
        .find(|r| r.kind == "decode" && r.error.is_none())
        .map(|r| r.text.chars().take(400).collect())
        .unwrap_or_default();
    let mut report = json!({
        "schema": SCHEMA,
        "workload": WORKLOAD,
        "created_utc": created_iso,
        "settings": settings.json(),
        "build": device::build(&backends),
        "device": device,
        "knobs": device::knobs_set(),
        "model": if settings.backend == "mock" {
            json!({"id": model_id, "dir_name": "mock"})
        } else {
            model_facts(&args.model_dir, &model_id)
        },
        "load": {
            "seconds": round2(load_s),
            "footprint_bytes": after_load.footprint,
            "rss_bytes": after_load.rss,
        },
        "runtime": {"before": runtime_before, "after": runtime_after},
        "cold_ttft_ms": runs.first().and_then(Run::ttft_ms).map(round2),
        "aggregates": aggregates,
        "runs": runs.iter().map(Run::json).collect::<Vec<_>>(),
        "profile": profile,
        "system": {
            "at_start": at_start.json(),
            "measured": sampler::summarize(&samples, measure_start, measure_end),
            "whole": sampler::summarize(&samples, 0.0, end_s),
            "peak_rss_bytes": sampler::peak_rss(),
        },
        "sample_output": sample_output,
    });
    report["warnings"] = json!(warnings(&report, &runs, &aggregates));
    device::redact(&mut report, &private);
    let mut events = Value::Array(session.trace.into_events());
    device::redact(&mut events, &private);

    let summary = share::markdown(&report);
    let url = share::issue_url(&report, &summary);
    let file = json!({
        "tachyon_report": report,
        "displayTimeUnit": "ms",
        "traceEvents": events,
    });
    let json_path = args.out.clone().unwrap_or_else(|| {
        PathBuf::from(format!(
            "tachyon-report-{}-{created_stamp}.json",
            settings.backend
        ))
    });
    let md_path = json_path.with_extension("md");
    let text = serde_json::to_string(&file).expect("report serializes");
    if let Err(e) = std::fs::write(&json_path, &text) {
        eprintln!("tachyon report: cannot write {}: {e}", json_path.display());
        std::process::exit(1);
    }
    if let Err(e) = std::fs::write(&md_path, &summary) {
        eprintln!("tachyon report: cannot write {}: {e}", md_path.display());
    }
    println!("{summary}");
    println!(
        "report:  {} ({:.1} MB; open it in https://ui.perfetto.dev for the timeline)",
        json_path.display(),
        text.len() as f64 / 1e6
    );
    println!("summary: {}", md_path.display());
    println!();
    println!(
        "Share it to help tune tachyon for this hardware: the file holds no user, host or path\n\
         names (check it first if you like), then open the link below, attach the .json and submit.\n\
         {url}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_scale_down_on_cpu_backends() {
        let gpu = Settings::preset("standard", "mlx").unwrap();
        let cpu = Settings::preset("standard", "cpu").unwrap();
        assert!(gpu.lens.len() > cpu.lens.len());
        assert!(gpu.decode_tokens > cpu.decode_tokens);
        assert!(Settings::preset("full", "mlx").unwrap().sustain_s > 0);
        assert!(!Settings::preset("quick", "mlx").unwrap().profile);
        assert!(Settings::preset("bogus", "mlx").is_none());
    }

    #[test]
    fn flags_override_the_preset() {
        let raw = [
            "--quick",
            "--backend",
            "mock",
            "--lens",
            "64,256",
            "--reps",
            "2",
            "--no-profile",
        ];
        let a = parse_args(raw.iter().map(|s| s.to_string()));
        assert_eq!(a.settings.preset, "quick");
        assert_eq!(a.settings.backend, "mock");
        assert_eq!(a.settings.lens, vec![64, 256]);
        assert_eq!(a.settings.reps, 2);
        assert!(!a.settings.profile);
    }

    #[test]
    fn filler_is_deterministic_and_has_the_asked_length() {
        let a = filler(7, 100);
        assert_eq!(a, filler(7, 100));
        assert_ne!(a, filler(8, 100));
        assert_eq!(a.split_whitespace().count(), 100);
        assert!(a.ends_with('.'));
        assert!(a.chars().next().unwrap().is_uppercase());
    }

    #[test]
    fn the_fit_inverts_the_token_count() {
        let fit = Fit::from((64, 100), (320, 420));
        assert!((fit.slope - 1.25).abs() < 1e-9);
        assert_eq!(fit.words_for(420), 320);
        let bad = Fit::from((64, 10), (320, 10));
        assert_eq!(bad.slope, 1.2);
    }

    #[test]
    fn utc_formats_known_instants() {
        assert_eq!(utc(0).0, "1970-01-01T00:00:00Z");
        assert_eq!(utc(1_709_251_199).0, "2024-02-29T23:59:59Z");
        assert_eq!(utc(1_709_251_199).1, "20240229-235959");
    }

    fn run(scenario: &str, kind: &'static str, decode: f64, text: &str) -> Run {
        Run {
            scenario: scenario.into(),
            kind,
            ttft_s: Some(0.1),
            total_s: 1.1,
            chunks: vec![0.1, 0.2, 0.35],
            prompt_tokens: 100,
            output_tokens: 11,
            text: text.into(),
            engine: json!({"ttft_ms": 90.0, "decode_tok_s": decode, "path": "greedy_fast"}),
            ..Run::default()
        }
    }

    #[test]
    fn aggregates_prefer_engine_numbers_and_flag_nondeterminism() {
        let runs = vec![
            run("first request", "warmup", 5.0, "x"),
            run("prefill 128", "prefill", 10.0, "a"),
            run("prefill 128", "prefill", 12.0, "a"),
            run("decode 64", "decode", 20.0, "b"),
            run("decode 64", "decode", 20.0, "c"),
        ];
        let agg = aggregate(&runs);
        assert_eq!(agg.len(), 2, "warmups are left out");
        assert_eq!(agg[0]["scenario"], "prefill 128");
        assert_eq!(agg[0]["decode_tok_s"], 11.0);
        assert_eq!(agg[0]["ttft_ms"], 90.0);
        assert_eq!(agg[0]["prefill_tok_s"], 1111.11);
        assert_eq!(agg[0]["deterministic"], true);
        assert_eq!(agg[0]["gap_ms_p50"], 100.0);
        assert_eq!(agg[1]["deterministic"], false);
        let client = runs[1].client_decode_tok_s().unwrap();
        assert!((client - 10.0).abs() < 1e-9);
    }
}
