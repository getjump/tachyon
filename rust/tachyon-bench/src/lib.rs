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
