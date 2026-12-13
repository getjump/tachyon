//! Interleaved A/B benchmark harness.
//!
//! Timing uses [`std::time::Instant`]/[`std::time::Duration`] only; there is no
//! external timing crate. The caller supplies a runner closure, so this crate
//! never touches a model.
//!
//! Measurement rules encoded here (see `CONTRIBUTING.md`, "Performance claims"):
//!
//! - arms are interleaved (`A B A B ...`) so thermal drift hits both equally;
//! - every arm must generate the same number of tokens — the mixed 32/128 table
//!   is not a gate;
//! - a fixed cooldown separates consecutive measurements;
//! - a run is identified by its token hash so regressions are visible.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::{Duration, Instant};

/// Pause between consecutive measurements (thermal / memory equalisation).
pub const COOLDOWN: Duration = Duration::from_secs(2);

/// One benchmark arm: the label the runner sees and the generation shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchConfig {
    /// Stable arm name; also the value passed to the runner.
    pub label: String,
    /// Tokens to generate per run. Interleaved arms must agree.
    pub max_tokens: u32,
    /// Discarded runs before measurement.
    pub warmup: usize,
    /// Measured runs per arm.
    pub reps: usize,
}

/// One measured generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    pub label: String,
    /// Generated token ids, in order.
    pub tokens: Vec<u32>,
    /// Time to first token, seconds from request start.
    pub ttft_s: f64,
    /// Inter-token latency percentiles, milliseconds, over the `n - 1` gaps.
    pub itl_ms_p50: f64,
    pub itl_ms_p95: f64,
    pub itl_ms_p99: f64,
    /// Wall time from request start to last token, seconds.
    pub total_s: f64,
    /// Peak resident set (or device peak memory), megabytes, as measured by the runner.
    pub peak_rss_mb: f64,
    /// FNV-1a 64 over the little-endian bytes of `tokens`; stable across platforms.
    pub token_hash: u64,
}

impl RunResult {
    /// Build a result from one measured run.
    ///
    /// `itl` holds the gaps between successive tokens (the time to the first
    /// token is `ttft`), so a run of `n` tokens has `n - 1` entries.
    pub fn from_run(
        label: impl Into<String>,
        tokens: Vec<u32>,
        ttft: Duration,
        itl: &[Duration],
        total: Duration,
        peak_rss_mb: f64,
    ) -> Self {
        let (itl_ms_p50, itl_ms_p95, itl_ms_p99) = itl_percentiles_ms(itl);
        Self {
            token_hash: token_hash(&tokens),
            label: label.into(),
            tokens,
            ttft_s: ttft.as_secs_f64(),
            itl_ms_p50,
            itl_ms_p95,
            itl_ms_p99,
            total_s: total.as_secs_f64(),
            peak_rss_mb,
        }
    }
}

/// Records token arrival times with [`Instant`] and builds a [`RunResult`].
///
/// The runner calls [`RunTimer::start`] before the first prefill, then
/// [`RunTimer::mark`] once per streamed token (wrapper, not hot path).
#[derive(Debug)]
pub struct RunTimer {
    start: Instant,
    last: Instant,
    first_token: Option<Instant>,
    gaps: Vec<Duration>,
    marks: usize,
}

impl RunTimer {
    pub fn start() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: now,
            first_token: None,
            gaps: Vec::new(),
            marks: 0,
        }
    }

    /// Record one generated token. Returns the gap since the previous token,
    /// or `None` for the first token (that gap is TTFT).
    pub fn mark(&mut self) -> Option<Duration> {
        let now = Instant::now();
        let gap = match self.first_token {
            // First token: TTFT is measured from `start`, not from `last`.
            None => {
                self.first_token = Some(now);
                None
            }
            Some(_) => {
                let gap = now.saturating_duration_since(self.last);
                self.gaps.push(gap);
                Some(gap)
            }
        };
        self.last = now;
        self.marks += 1;
        gap
    }

    /// Time to first token; zero when nothing has been marked.
    pub fn ttft(&self) -> Duration {
        self.first_token
            .map_or(Duration::ZERO, |first| first - self.start)
    }

    /// Time from start to the last mark.
    pub fn total(&self) -> Duration {
        self.last - self.start
    }

    /// Number of tokens marked.
    pub fn marks(&self) -> usize {
        self.marks
    }

    /// Finish the run; panics if `tokens` does not match the marks recorded.
    pub fn finish(self, label: impl Into<String>, tokens: Vec<u32>, peak_rss_mb: f64) -> RunResult {
        assert_eq!(
            tokens.len(),
            self.marks,
            "RunTimer::finish: {} marks for {} tokens",
            self.marks,
            tokens.len()
        );
        RunResult::from_run(
            label,
            tokens,
            self.ttft(),
            &self.gaps,
            self.total(),
            peak_rss_mb,
        )
    }
}

/// A full bench artifact, ready for JSON capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub configs: Vec<BenchConfig>,
    pub results: Vec<RunResult>,
}

/// Rejection reasons for a benchmark plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchError {
    Empty,
    ZeroMaxTokens(String),
    ZeroReps(String),
    DuplicateLabel(String),
    MixedMaxTokens {
        first: String,
        first_max_tokens: u32,
        other: String,
        other_max_tokens: u32,
    },
    MixedReps {
        first: String,
        first_reps: usize,
        other: String,
        other_reps: usize,
    },
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BenchError::Empty => f.write_str("bench plan has no arms"),
            BenchError::ZeroMaxTokens(label) => {
                write!(f, "arm {label:?} has max_tokens = 0")
            }
            BenchError::ZeroReps(label) => write!(f, "arm {label:?} has reps = 0"),
            BenchError::DuplicateLabel(label) => write!(f, "duplicate arm label {label:?}"),
            BenchError::MixedMaxTokens {
                first,
                first_max_tokens,
                other,
                other_max_tokens,
            } => write!(
                f,
                "mixed max_tokens across labels: {first} = {first_max_tokens}, {other} = {other_max_tokens}"
            ),
            BenchError::MixedReps {
                first,
                first_reps,
                other,
                other_reps,
            } => write!(
                f,
                "mixed reps across labels: {first} = {first_reps}, {other} = {other_reps}"
            ),
        }
    }
}

impl std::error::Error for BenchError {}

/// Validate a plan before any model work: unique labels, positive shapes, and
/// one `max_tokens`/`reps` shared by every arm.
pub fn validate_configs(configs: &[BenchConfig]) -> Result<(), BenchError> {
    let first = configs.first().ok_or(BenchError::Empty)?;
    if first.max_tokens == 0 {
        return Err(BenchError::ZeroMaxTokens(first.label.clone()));
    }
    if first.reps == 0 {
        return Err(BenchError::ZeroReps(first.label.clone()));
    }
    for (i, cfg) in configs.iter().enumerate() {
        if cfg.max_tokens == 0 {
            return Err(BenchError::ZeroMaxTokens(cfg.label.clone()));
        }
        if cfg.reps == 0 {
            return Err(BenchError::ZeroReps(cfg.label.clone()));
        }
        if cfg.max_tokens != first.max_tokens {
            return Err(BenchError::MixedMaxTokens {
                first: first.label.clone(),
                first_max_tokens: first.max_tokens,
                other: cfg.label.clone(),
                other_max_tokens: cfg.max_tokens,
            });
        }
        if cfg.reps != first.reps {
            return Err(BenchError::MixedReps {
                first: first.label.clone(),
                first_reps: first.reps,
                other: cfg.label.clone(),
                other_reps: cfg.reps,
            });
        }
        if configs[..i].iter().any(|prev| prev.label == cfg.label) {
            return Err(BenchError::DuplicateLabel(cfg.label.clone()));
        }
    }
    Ok(())
}

/// Warm up every arm, then run `reps` interleaved rounds (default 2 s cooldown).
pub fn run_suite(
    configs: &[BenchConfig],
    mut f: impl FnMut(&str) -> RunResult,
) -> Result<Vec<RunResult>, BenchError> {
    validate_configs(configs)?;
    for cfg in configs {
        for _ in 0..cfg.warmup {
            let _ = f(&cfg.label);
        }
    }
    let labels: Vec<String> = configs.iter().map(|cfg| cfg.label.clone()).collect();
    Ok(run_interleaved(&labels, configs[0].reps, f))
}

/// Interleaved A/B measurement with the standard [`COOLDOWN`] between runs.
///
/// Panics on an empty or duplicate arm list, `reps == 0`, a runner that returns
/// the wrong label, an empty generation, or arms generating different token
/// counts (mixed `max_tokens`).
pub fn run_interleaved(
    labels: &[String],
    reps: usize,
    f: impl FnMut(&str) -> RunResult,
) -> Vec<RunResult> {
    run_interleaved_with_cooldown(labels, reps, COOLDOWN, f)
}

/// [`run_interleaved`] with an explicit cooldown; pass [`Duration::ZERO`] in
/// tests. The cooldown is slept before every measurement after the first.
pub fn run_interleaved_with_cooldown(
    labels: &[String],
    reps: usize,
    cooldown: Duration,
    mut f: impl FnMut(&str) -> RunResult,
) -> Vec<RunResult> {
    assert!(!labels.is_empty(), "run_interleaved: no labels");
    assert!(reps > 0, "run_interleaved: reps must be > 0");
    for (i, label) in labels.iter().enumerate() {
        assert!(
            !labels[..i].iter().any(|prev| prev == label),
            "run_interleaved: duplicate label {label:?}"
        );
    }

    let mut results = Vec::with_capacity(labels.len() * reps);
    let mut expected_tokens: Option<(String, usize)> = None;
    let mut measured = 0usize;

    for _ in 0..reps {
        for label in labels {
            if measured > 0 {
                std::thread::sleep(cooldown);
            }
            measured += 1;
            let result = f(label);
            assert_eq!(
                result.label, *label,
                "run_interleaved: runner returned label {:?} for {label:?}",
                result.label
            );
            assert!(
                !result.tokens.is_empty(),
                "run_interleaved: arm {label:?} generated no tokens"
            );
            match &expected_tokens {
                Some((first_label, first_len)) => assert!(
                    result.tokens.len() == *first_len,
                    "run_interleaved: mixed max_tokens across labels: {first_label} = {first_len}, {label} = {}",
                    result.tokens.len()
                ),
                None => expected_tokens = Some((label.clone(), result.tokens.len())),
            }
            results.push(result);
        }
    }
    results
}

/// FNV-1a 64 over the little-endian bytes of `tokens`.
pub fn token_hash(tokens: &[u32]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

/// Inter-token latency percentiles, milliseconds, over `itl`.
pub fn itl_percentiles_ms(itl: &[Duration]) -> (f64, f64, f64) {
    let ms: Vec<f64> = itl.iter().map(|gap| gap.as_secs_f64() * 1_000.0).collect();
    (
        percentile(&ms, 50.0),
        percentile(&ms, 95.0),
        percentile(&ms, 99.0),
    )
}

/// Nearest-rank percentile over `values` (`p` clamped to `0..=100`), using the
/// Python `round` (ties-to-even) index so it matches the golden harness.
/// Returns `0.0` for an empty slice.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p = p.clamp(0.0, 100.0);
    let index = ((sorted.len() - 1) as f64 * p / 100.0).round_ties_even() as usize;
    sorted[index]
}

/// Process memory `(resident, footprint)` in bytes; `(0, 0)` when unknown.
///
/// macOS: `ri_resident_size` and `ri_phys_footprint` from `proc_pid_rusage`
/// (footprint is what Activity Monitor shows). Linux: `VmRSS` for both, from
/// `/proc/self/status`; device memory is not included on either.
pub fn footprint() -> (u64, u64) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        }
        let mut buf = [0u64; 64];
        let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 2, buf.as_mut_ptr()) };
        if rc != 0 {
            return (0, 0);
        }
        (buf[2 + 6], buf[2 + 7])
    }
    #[cfg(not(target_os = "macos"))]
    {
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<u64>().ok())
            })
            .map_or(0, |kb| kb * 1024);
        (rss, rss)
    }
}

/// Host preflight shared by every benchmark entry point: the probes in
/// `src/bin` and the kernel probes in `tachyon-mlx/examples`.
///
/// The rules live in `tools/bench-guard.sh`: a probe refuses to start while
/// another model process holds the host or free memory is below the plan
/// (`--force` overrides it), and samples swap-outs and GPU utilization while
/// it runs. The run's result JSON (see [`Guard`]) carries the preflight
/// record, the override, the samples and an explicit `invalid` flag: more than
/// 256 MiB of swap-outs marks the run invalid, matching CONTRIBUTING.md.
///
/// `--result-json PATH` (or `TACHYON_BENCH_RESULT_JSON`) names the result
/// file, `runs/<bin>.json` by default. `TACHYON_BENCH_GUARD` points at the
/// script when the checkout is not the crate's parent; `TACHYON_BENCH_PLAN_MB`
/// replaces a probe's memory plan; `TACHYON_BENCH_FORCE=1` is `--force`. The
/// deprecated `TACHYON_BENCH_FORCE_MEMORY` (once `qwen4_dflash`'s own switch)
/// sets the plan to 0: only the free-memory check is skipped, the busy-host
/// checks stay and the record shows `plan_mb: 0`. A probe reads its other arguments through
/// [`guard::args`], which drops the guard's own flags.
///
/// The preflight only looks (`bench-guard.sh check` takes no lock), so it does
/// not by itself stop a second probe started in the same model-load window.
/// Start a probe through `tools/bench-guard.sh run -- PROBE`, which holds the
/// lock for the whole run; the probe's own check recognises that wrapper as
/// the owner.
pub mod guard {
    use serde::{Deserialize, Serialize};
    use serde_json::{Map, Value};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    /// Qwen4-35B-A3B checkpoint footprint; the probes load it before measuring.
    pub const PLAN_MB: u64 = 32 * 1024;
    /// A run that swapped more is invalid (CONTRIBUTING.md, "Performance claims").
    pub const SWAP_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
    /// Schema tag of the result JSON.
    pub const RESULT_SCHEMA: &str = "tachyon-bench-result/1";
    const SAMPLE_PERIOD: Duration = Duration::from_secs(5);

    /// The preflight record the script prints before a probe loads.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct Preflight {
        pub ok: bool,
        pub forced: bool,
        pub plan_mb: u64,
        pub free_mb: Option<u64>,
        pub busy: Option<String>,
        pub refusals: Vec<String>,
        pub swapouts: u64,
        pub page_size: u64,
        pub gpu_util: Option<f64>,
    }

    /// One host sample while the probe runs.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct Sample {
        pub swapouts: u64,
        pub page_size: u64,
        pub gpu_util: Option<f64>,
        pub free_mb: Option<u64>,
    }

    /// A sample with the time since the probe started, as the result JSON
    /// lists it (the same shape the Python harnesses embed).
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct TimedSample {
        pub t_s: f64,
        pub swapouts: u64,
        pub gpu_util: Option<f64>,
    }

    /// The `guard` block of the result JSON; the same fields as
    /// `tools/bench_guard.record` writes for the Python harnesses.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct GuardBlock {
        pub checked: bool,
        pub forced: bool,
        pub plan_mb: u64,
        pub free_mb: Option<u64>,
        pub busy: Option<String>,
        pub refusals: Vec<String>,
        pub samples: Vec<TimedSample>,
        pub swapouts_delta: u64,
        pub swapout_bytes: u64,
        pub gpu_util_p50: Option<f64>,
        pub gpu_util_max: Option<f64>,
        pub invalid: bool,
        pub invalid_reason: Option<String>,
    }

    fn script() -> PathBuf {
        if let Some(path) = std::env::var_os("TACHYON_BENCH_GUARD") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/bench-guard.sh")
    }

    /// The guard's own flags taken out of `argv` (without the program name):
    /// `--force`, and `--result-json PATH`. Returns the other arguments, the
    /// override flag and the result path.
    pub fn split_args(argv: &[String]) -> (Vec<String>, bool, Option<PathBuf>) {
        let mut rest = Vec::new();
        let mut force = false;
        let mut result = None;
        let mut it = argv.iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--force" => force = true,
                "--result-json" => result = it.next().map(PathBuf::from),
                other => match other.strip_prefix("--result-json=") {
                    Some(path) => result = Some(PathBuf::from(path)),
                    None => rest.push(arg.clone()),
                },
            }
        }
        (rest, force, result)
    }

    fn argv() -> Vec<String> {
        std::env::args().skip(1).collect()
    }

    /// The probe's arguments without the guard's flags. A probe with its own
    /// argument parser reads them from here so `--force` is never an unknown
    /// argument to it.
    pub fn args() -> impl Iterator<Item = String> {
        split_args(&argv()).0.into_iter()
    }

    fn force() -> bool {
        split_args(&argv()).1 || std::env::var("TACHYON_BENCH_FORCE").is_ok_and(|v| v == "1")
    }

    fn result_path(bench: &str) -> PathBuf {
        split_args(&argv())
            .2
            .or_else(|| std::env::var_os("TACHYON_BENCH_RESULT_JSON").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("runs").join(format!("{bench}.json")))
    }

    fn bench_name() -> String {
        std::env::current_exe()
            .ok()
            .and_then(|path| path.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "bench".into())
    }

    fn call(args: &[&str]) -> Option<(String, String)> {
        let out = Command::new(script()).args(args).output().ok()?;
        Some((
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    /// The memory plan a probe checks: `TACHYON_BENCH_PLAN_MB` when it parses,
    /// else the probe's own default. The deprecated
    /// `TACHYON_BENCH_FORCE_MEMORY` (once `qwen4_dflash`'s own switch) still
    /// skips only the free-memory check: the plan becomes 0, which the record
    /// shows, while the busy-host checks stay.
    pub fn plan_mb(default_plan_mb: u64, env_plan: Option<&str>, force_memory: bool) -> u64 {
        if force_memory {
            return 0;
        }
        env_plan
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(default_plan_mb)
    }

    /// Run the preflight for a probe that needs `default_plan_mb` of memory;
    /// panics (before any model load) when it refuses.
    pub fn preflight(default_plan_mb: u64) -> Preflight {
        let plan = plan_mb(
            default_plan_mb,
            std::env::var("TACHYON_BENCH_PLAN_MB").ok().as_deref(),
            std::env::var_os("TACHYON_BENCH_FORCE_MEMORY").is_some(),
        );
        let plan = plan.to_string();
        let mut args = vec!["check", "--json", "--plan-mb", plan.as_str()];
        if force() {
            args.push("--force");
        }
        let (stdout, stderr) = call(&args).unwrap_or_else(|| {
            panic!(
                "bench guard: cannot run {} (set TACHYON_BENCH_GUARD)",
                script().display()
            )
        });
        let record: Preflight = serde_json::from_str(stdout.trim()).unwrap_or_else(|err| {
            panic!(
                "bench guard: bad record from {}: {err}\n{stderr}",
                script().display()
            )
        });
        if !record.ok {
            panic!(
                "bench guard: refusing: {}; rerun with --force to override",
                record.refusals.join("; ")
            );
        }
        eprintln!(
            "GUARD_JSON {}",
            serde_json::to_string(&record).expect("guard record")
        );
        record
    }

    /// One host sample, through the same script the shell wrapper uses.
    pub fn sample() -> Option<Sample> {
        let (stdout, _) = call(&["sample", "--json"])?;
        serde_json::from_str(stdout.trim()).ok()
    }

    /// Swap-out bytes between two samples.
    pub fn swap_bytes(start: &Sample, end: &Sample) -> u64 {
        end.swapouts.saturating_sub(start.swapouts) * end.page_size
    }

    /// The `guard` block for a finished run: swap delta from the first sample
    /// to the highest one, GPU utilization, and the invalid flag (past
    /// [`SWAP_LIMIT_BYTES`]). `samples` must not be empty.
    pub fn summarize(record: &Preflight, samples: Vec<TimedSample>, page_size: u64) -> GuardBlock {
        let start = samples.first().map_or(0, |one| one.swapouts);
        let peak = samples.iter().map(|one| one.swapouts).max().unwrap_or(0);
        let delta = peak.saturating_sub(start);
        let bytes = delta * page_size;
        let empty = samples.is_empty();
        let invalid = empty || bytes > SWAP_LIMIT_BYTES;
        let mut gpu: Vec<f64> = samples.iter().filter_map(|one| one.gpu_util).collect();
        gpu.sort_by(f64::total_cmp);
        GuardBlock {
            checked: true,
            forced: record.forced,
            plan_mb: record.plan_mb,
            free_mb: record.free_mb,
            busy: record.busy.clone(),
            refusals: record.refusals.clone(),
            gpu_util_p50: gpu.get(gpu.len() / 2).copied(),
            gpu_util_max: gpu.last().copied(),
            samples,
            swapouts_delta: delta,
            swapout_bytes: bytes,
            invalid,
            invalid_reason: invalid.then(|| {
                if empty {
                    "no readable host samples".to_string()
                } else {
                    format!("swapped {} MiB during the run", bytes / (1024 * 1024))
                }
            }),
        }
    }

    /// The result JSON: what ran, whether the run is valid, the guard block and
    /// whatever the probe attached with [`Guard::note`]. `completed` is false
    /// when the probe panicked before it finished.
    pub fn result_json(
        bench: &str,
        args: &[String],
        completed: bool,
        guard: &GuardBlock,
        results: Map<String, Value>,
    ) -> Value {
        serde_json::json!({
            "schema": RESULT_SCHEMA,
            "bench": bench,
            "args": args,
            "completed": completed,
            // A run is valid only when it finished and did not swap.
            "invalid": guard.invalid || !completed,
            "valid": !guard.invalid && completed,
            "invalid_reason": guard.invalid_reason.clone().or_else(
                || (!completed).then(|| "the run did not finish".to_string())),
            "guard": guard,
            "results": results,
        })
    }

    /// Write `value` to `path`, through a temporary file in the same directory.
    pub fn write_json(path: &Path, value: &Value) -> std::io::Result<()> {
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(value)? + "\n")?;
        std::fs::rename(&tmp, path)
    }

    /// A preflighted probe: samples the host until it drops, then writes the
    /// result JSON and prints `GUARD_JSON`, so a swap-tainted or forced run is
    /// visibly marked in the file the probe leaves behind.
    pub struct Guard {
        bench: String,
        record: Preflight,
        started: Instant,
        samples: Arc<Mutex<Vec<TimedSample>>>,
        notes: Mutex<Map<String, Value>>,
        stop: mpsc::Sender<()>,
        thread: Option<JoinHandle<()>>,
        path: PathBuf,
    }

    fn timed(started: Instant, one: &Sample) -> TimedSample {
        TimedSample {
            t_s: (started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
            swapouts: one.swapouts,
            gpu_util: one.gpu_util,
        }
    }

    impl Guard {
        /// Preflight the host for a probe that needs `plan_mb` of memory and
        /// start sampling; panics when the guard refuses.
        pub fn start_with_plan(plan_mb: u64) -> Self {
            let record = preflight(plan_mb);
            let started = Instant::now();
            let samples = Arc::new(Mutex::new(Vec::new()));
            let first = sample();
            if let Some(one) = &first {
                samples.lock().unwrap().push(timed(started, one));
            }
            let (stop, rx) = mpsc::channel();
            let thread = {
                let samples = Arc::clone(&samples);
                std::thread::spawn(move || {
                    loop {
                        match rx.recv_timeout(SAMPLE_PERIOD) {
                            Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                            Err(RecvTimeoutError::Timeout) => {
                                if let Some(one) = sample() {
                                    samples.lock().unwrap().push(timed(started, &one));
                                }
                            }
                        }
                    }
                })
            };
            let bench = bench_name();
            Self {
                path: result_path(&bench),
                bench,
                record,
                started,
                samples,
                notes: Mutex::new(Map::new()),
                stop,
                thread: Some(thread),
            }
        }

        /// Attach a measurement to the result JSON (`results.<key>`).
        pub fn note(&self, key: &str, value: Value) {
            self.notes.lock().unwrap().insert(key.into(), value);
        }

        /// Where the result JSON goes.
        pub fn result_path(&self) -> &Path {
            &self.path
        }
    }

    /// Preflight the host for a probe that loads the 32 GB checkpoint and
    /// start sampling; the returned [`Guard`] writes the result on drop.
    pub fn start() -> Guard {
        Guard::start_with_plan(PLAN_MB)
    }

    /// As [`start`], for a probe that loads no model (a kernel probe): it
    /// still refuses a busy host, with no memory plan.
    pub fn start_with_plan(plan_mb: u64) -> Guard {
        Guard::start_with_plan(plan_mb)
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.stop.send(());
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let end = sample();
            let page = end.as_ref().map_or(0, |one| one.page_size);
            if let Some(one) = &end {
                self.samples.lock().unwrap().push(timed(self.started, one));
            }
            let samples = self.samples.lock().map(|s| s.clone()).unwrap_or_default();
            let block = summarize(&self.record, samples, page.max(1));
            let completed = !std::thread::panicking();
            let notes = self.notes.lock().map(|n| n.clone()).unwrap_or_default();
            let result = result_json(
                &self.bench,
                &split_args(&argv()).0,
                completed,
                &block,
                notes,
            );
            match write_json(&self.path, &result) {
                Ok(()) => eprintln!("guard: result written to {}", self.path.display()),
                Err(err) => eprintln!("guard: cannot write {}: {err}", self.path.display()),
            }
            eprintln!(
                "GUARD_JSON {}",
                serde_json::to_string(&block).expect("guard record")
            );
            if let Some(reason) = &block.invalid_reason {
                eprintln!("guard: run invalid: {reason}");
                // Mark the run for direct invocations too; the shell wrapper
                // exits 4 on the same rule.
                if completed {
                    std::process::exit(4);
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn sample(swapouts: u64) -> Sample {
            Sample {
                swapouts,
                page_size: 16384,
                gpu_util: None,
                free_mb: None,
            }
        }

        fn record(forced: bool) -> Preflight {
            Preflight {
                ok: true,
                forced,
                plan_mb: 32768,
                free_mb: Some(1000),
                busy: forced.then(|| "model process 1 is running".to_string()),
                refusals: if forced {
                    vec!["model process 1 is running".into()]
                } else {
                    vec![]
                },
                swapouts: 0,
                page_size: 16384,
                gpu_util: None,
            }
        }

        fn timed_at(t_s: f64, swapouts: u64, gpu_util: Option<f64>) -> TimedSample {
            TimedSample {
                t_s,
                swapouts,
                gpu_util,
            }
        }

        #[test]
        fn swap_limit_is_256_mib() {
            assert_eq!(swap_bytes(&sample(10), &sample(10)), 0);
            assert!(swap_bytes(&sample(10), &sample(10 + 16384)) <= SWAP_LIMIT_BYTES);
            assert!(swap_bytes(&sample(10), &sample(10 + 16385)) > SWAP_LIMIT_BYTES);
        }

        #[test]
        fn quiet_run_is_valid() {
            let block = summarize(
                &record(false),
                vec![timed_at(0.0, 10, Some(5.0)), timed_at(5.0, 10, Some(95.0))],
                16384,
            );
            assert!(!block.invalid);
            assert_eq!(block.invalid_reason, None);
            assert_eq!((block.swapouts_delta, block.swapout_bytes), (0, 0));
            assert_eq!(block.gpu_util_max, Some(95.0));
            let result = result_json("qwen4_speed", &[], true, &block, Map::new());
            assert_eq!(result["valid"], true);
            assert_eq!(result["invalid"], false);
            assert_eq!(result["schema"], RESULT_SCHEMA);
            assert_eq!(result["guard"]["checked"], true);
            assert_eq!(result["guard"]["forced"], false);
            assert_eq!(result["guard"]["samples"].as_array().unwrap().len(), 2);
        }

        #[test]
        fn swapped_run_is_marked_invalid_in_the_json() {
            let block = summarize(
                &record(false),
                vec![timed_at(0.0, 10, None), timed_at(5.0, 10 + 16385, None)],
                16384,
            );
            assert!(block.invalid);
            assert_eq!(block.swapout_bytes, 16385 * 16384);
            let result = result_json("qwen4_speed", &[], true, &block, Map::new());
            assert_eq!(result["invalid"], true);
            assert_eq!(result["valid"], false);
            assert_eq!(result["guard"]["invalid"], true);
            assert!(
                result["invalid_reason"]
                    .as_str()
                    .unwrap()
                    .contains("swapped 256 MiB")
            );
        }

        #[test]
        fn the_peak_counts_not_the_last_sample() {
            let block = summarize(
                &record(false),
                vec![
                    timed_at(0.0, 10, None),
                    timed_at(5.0, 10 + 20000, None),
                    timed_at(10.0, 10 + 20000, None),
                ],
                16384,
            );
            assert!(block.invalid);
        }

        #[test]
        fn the_override_is_recorded() {
            let block = summarize(&record(true), vec![timed_at(0.0, 1, None)], 16384);
            let result = result_json("qwen4_dflash", &[], true, &block, Map::new());
            assert_eq!(result["guard"]["forced"], true);
            assert_eq!(result["guard"]["refusals"][0], "model process 1 is running");
            assert_eq!(result["guard"]["busy"], "model process 1 is running");
            assert_eq!(result["guard"]["plan_mb"], 32768);
            // Forcing past a busy host does not by itself invalidate the run.
            assert_eq!(result["invalid"], false);
        }

        #[test]
        fn an_unfinished_run_is_invalid() {
            let block = summarize(&record(false), vec![timed_at(0.0, 1, None)], 16384);
            let result = result_json("qwen4_speed", &[], false, &block, Map::new());
            assert_eq!(result["completed"], false);
            assert_eq!(result["invalid"], true);
            assert_eq!(result["valid"], false);
            assert_eq!(result["invalid_reason"], "the run did not finish");
        }

        #[test]
        fn notes_and_args_land_in_the_json() {
            let block = summarize(&record(false), vec![timed_at(0.0, 1, None)], 16384);
            let mut notes = Map::new();
            notes.insert("decode_tok_s".into(), serde_json::json!(41.5));
            let args = vec!["--tokens".to_string(), "32".to_string()];
            let result = result_json("qwen4_speed", &args, true, &block, notes);
            assert_eq!(result["results"]["decode_tok_s"], 41.5);
            assert_eq!(result["args"], serde_json::json!(["--tokens", "32"]));
            assert_eq!(result["bench"], "qwen4_speed");
        }

        #[test]
        fn write_json_creates_the_directory() {
            let dir = std::env::temp_dir().join(format!("guard-test-{}", std::process::id()));
            let path = dir.join("runs").join("bench.json");
            let block = summarize(&record(false), vec![timed_at(0.0, 1, None)], 16384);
            let value = result_json("b", &[], true, &block, Map::new());
            write_json(&path, &value).unwrap();
            let back: Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert_eq!(back, value);
            assert!(!path.with_extension("json.tmp").exists());
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn split_args_drops_only_the_guard_flags() {
            let argv: Vec<String> = ["--tokens", "8", "--force", "--result-json", "out.json", "x"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let (rest, force, path) = split_args(&argv);
            assert_eq!(rest, ["--tokens", "8", "x"]);
            assert!(force);
            assert_eq!(path, Some(PathBuf::from("out.json")));
            let (rest, force, path) = split_args(&["--result-json=a.json".to_string()]);
            assert!(rest.is_empty() && !force);
            assert_eq!(path, Some(PathBuf::from("a.json")));
            let (rest, force, path) = split_args(&["plan.json".to_string()]);
            assert_eq!((rest.len(), force, path), (1, false, None));
        }

        #[test]
        fn force_memory_skips_only_the_memory_plan() {
            assert_eq!(plan_mb(20_000, None, false), 20_000);
            assert_eq!(plan_mb(20_000, Some("512"), false), 512);
            assert_eq!(plan_mb(20_000, Some("lots"), false), 20_000);
            assert_eq!(plan_mb(20_000, Some("512"), true), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic fake runner: same tokens, same controlled ITL gaps.
    fn synthetic(label: &str, n: u32) -> RunResult {
        let tokens: Vec<u32> = (0..n).map(|i| 100 + i).collect();
        let itl: Vec<Duration> = [10_u64, 20, 30, 40, 50]
            .iter()
            .map(|ms| Duration::from_millis(*ms))
            .collect();
        RunResult::from_run(
            label,
            tokens,
            Duration::from_millis(100),
            &itl,
            Duration::from_millis(600),
            512.0,
        )
    }

    fn labels(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn interleaved_order_reps_and_percentiles() {
        let labels = labels(&["base", "cand"]);
        let mut calls = Vec::new();
        let results = run_interleaved_with_cooldown(&labels, 3, Duration::ZERO, |label| {
            calls.push(label.to_string());
            synthetic(label, 6)
        });

        assert_eq!(calls, ["base", "cand", "base", "cand", "base", "cand"]);
        assert_eq!(results.len(), 6);
        let seen: Vec<&str> = results.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(seen, ["base", "cand", "base", "cand", "base", "cand"]);
        assert_eq!(results.iter().filter(|r| r.label == "base").count(), 3);
        assert_eq!(results.iter().filter(|r| r.label == "cand").count(), 3);

        // Sorted gaps: 10, 20, 30, 40, 50 ms.
        for result in &results {
            assert!((result.itl_ms_p50 - 30.0).abs() < 1e-9);
            assert!((result.itl_ms_p95 - 50.0).abs() < 1e-9);
            assert!((result.itl_ms_p99 - 50.0).abs() < 1e-9);
            assert!((result.ttft_s - 0.1).abs() < 1e-9);
            assert!((result.total_s - 0.6).abs() < 1e-9);
            assert_eq!(result.peak_rss_mb, 512.0);
        }
    }

    #[test]
    fn token_hashes_are_stable_across_arms_and_reps() {
        let labels = labels(&["a", "b"]);
        let results =
            run_interleaved_with_cooldown(&labels, 2, Duration::ZERO, |label| synthetic(label, 7));

        let want = token_hash(&(0..7).map(|i| 100 + i).collect::<Vec<_>>());
        assert_ne!(want, 0);
        assert!(results.iter().all(|r| r.token_hash == want));
        assert_eq!(token_hash(&[1, 2, 3]), token_hash(&[1, 2, 3]));
        assert_ne!(token_hash(&[1, 2, 3]), token_hash(&[1, 2, 4]));
    }

    #[test]
    #[should_panic(expected = "mixed max_tokens")]
    fn rejects_mixed_max_tokens_from_runner() {
        let labels = labels(&["short", "long"]);
        let _ = run_interleaved_with_cooldown(&labels, 1, Duration::ZERO, |label| {
            synthetic(label, if label == "short" { 4 } else { 8 })
        });
    }

    #[test]
    fn validate_configs_rejects_mixed_max_tokens() {
        let plan = [
            BenchConfig {
                label: "a".into(),
                max_tokens: 32,
                warmup: 1,
                reps: 5,
            },
            BenchConfig {
                label: "b".into(),
                max_tokens: 128,
                warmup: 1,
                reps: 5,
            },
        ];
        let err = validate_configs(&plan).unwrap_err();
        assert!(matches!(err, BenchError::MixedMaxTokens { .. }));
        assert!(err.to_string().contains("max_tokens"));
    }

    #[test]
    fn validate_configs_accepts_uniform_plan() {
        let plan = [
            BenchConfig {
                label: "a".into(),
                max_tokens: 128,
                warmup: 1,
                reps: 5,
            },
            BenchConfig {
                label: "b".into(),
                max_tokens: 128,
                warmup: 0,
                reps: 5,
            },
        ];
        validate_configs(&plan).unwrap();
        assert_eq!(COOLDOWN, Duration::from_secs(2));
    }

    #[test]
    fn percentile_matches_python_rounding() {
        assert_eq!(percentile(&[], 50.0), 0.0);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.0), 1.0);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0, 5.0], 100.0), 5.0);
        // Ties-to-even: index round(0.5) == 0, matching Python's round().
        assert_eq!(percentile(&[1.0, 2.0], 50.0), 1.0);
    }
}
