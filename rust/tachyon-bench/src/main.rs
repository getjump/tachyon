//! Prints a JSON schema example for `tachyon-bench` output.
//!
//! No model is loaded: this is documentation for downstream golden/run artifacts.

use std::time::Duration;
use tachyon_bench::{BenchConfig, BenchReport, RunResult};

fn main() {
    let configs = vec![
        BenchConfig {
            label: "baseline".into(),
            max_tokens: 128,
            warmup: 1,
            reps: 5,
        },
        BenchConfig {
            label: "candidate".into(),
            max_tokens: 128,
            warmup: 1,
            reps: 5,
        },
    ];

    // Same generation shape and a plausible ITL profile; values are illustrative.
    let itl = [
        Duration::from_micros(16_400),
        Duration::from_micros(16_900),
        Duration::from_micros(16_200),
        Duration::from_micros(18_100),
    ];
    let results: Vec<RunResult> = configs
        .iter()
        .enumerate()
        .map(|(arm, cfg)| {
            RunResult::from_run(
                cfg.label.clone(),
                (0..cfg.max_tokens).map(|token| 1_000 + token).collect(),
                Duration::from_millis(140),
                &itl,
                Duration::from_millis(2_400 + arm as u64),
                31_200.0 + arm as f64,
            )
        })
        .collect();

    let report = BenchReport { configs, results };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("bench report is serializable")
    );
}
