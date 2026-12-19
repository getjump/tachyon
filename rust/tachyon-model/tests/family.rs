//! Shared contract test for every registered model family.
//!
//! The template cases and the golden config/logits schema run always; the
//! golden logits run when the family's `TACHYON_RUN_*` environment variable
//! is `1` (the Qwen4 checkpoint is 32 GB, ZAYA's 19 GB; run one process at a
//! time). With the variable set, a missing checkpoint or loader fails the
//! test; only an unset variable skips it.

use std::path::Path;

use serde_json::Value;
use tachyon_core::architecture::Architecture;
use tachyon_model::family::{FAMILIES, Family, GoldenRow};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn read_json(family: &Family, name: &str) -> Value {
    let path = family.golden_path(Path::new(ROOT), name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// `Architecture::all()` is derived from `SPECS`, so a family registered
/// there without a `FAMILIES` entry (loader, renderer, goldens) fails here.
#[test]
fn families_cover_every_architecture_exactly_once() {
    for architecture in Architecture::all() {
        let entries = FAMILIES
            .iter()
            .filter(|f| f.architecture == architecture)
            .count();
        assert_eq!(
            entries, 1,
            "{architecture:?} has {entries} FAMILIES entries"
        );
        assert_eq!(
            tachyon_model::family::of(architecture).architecture,
            architecture
        );
    }
    assert_eq!(FAMILIES.len(), Architecture::all().count());
    let mut ids: Vec<_> = FAMILIES.iter().map(|f| f.id()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), FAMILIES.len(), "duplicate family ids");
}

#[test]
fn every_family_renders_its_template_cases() {
    for family in FAMILIES {
        let cases = read_json(family, family.template_cases);
        for case in cases.as_array().expect("cases") {
            let name = case["name"].as_str().expect("case name");
            let got = family
                .render_case(case)
                .unwrap_or_else(|e| panic!("{} {name}: {e}", family.id()));
            assert_eq!(
                got,
                case["text"].as_str().expect("case text"),
                "{} {name}",
                family.id()
            );
        }
    }
}

#[test]
fn every_family_parses_its_golden_checkpoint() {
    for family in FAMILIES {
        let config = read_json(family, family.config);
        assert_eq!(
            tachyon_core::architecture::require(&config, &[family.architecture]).unwrap(),
            family.architecture,
            "{}: architecture names",
            family.id()
        );
        let geometry = family
            .golden_config(Path::new(ROOT))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(geometry.vocab > 0 && geometry.layers > 0 && geometry.hidden > 0);
        assert!(geometry.top_k > 0 && geometry.experts >= geometry.top_k);
        assert!(!geometry.eos.is_empty());

        let goldens = family
            .goldens(Path::new(ROOT))
            .unwrap_or_else(|e| panic!("{e}"));
        let vocab = geometry.vocab;
        for (label, ids) in [
            ("prompt_ids", &goldens.prompt_ids),
            ("logits_ids", &goldens.logits_ids),
            ("tokens", &goldens.tokens),
        ] {
            assert!(
                ids.iter().all(|&id| (id as usize) < vocab),
                "{}: {label} outside the {vocab} vocab",
                family.id()
            );
        }
        let shared = goldens.prompt_ids.len().min(goldens.logits_ids.len());
        assert_eq!(&goldens.prompt_ids[..shared], &goldens.logits_ids[..shared]);
        let mut seen = std::collections::BTreeSet::new();
        for row in &goldens.rows {
            assert!(
                seen.insert(row.pos),
                "{}: duplicate row {}",
                family.id(),
                row.pos
            );
            assert!(row.ids.iter().all(|&id| (id as usize) < vocab));
            assert!(!row.ids.is_empty());
        }
    }
}

fn logsumexp(values: &[f32]) -> f64 {
    let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    peak + values
        .iter()
        .map(|&v| (v as f64 - peak).exp())
        .sum::<f64>()
        .ln()
}

/// Compare one row of our logits with the reference: the argmax must be one
/// of the reference top-k within `margin` of its top-1, and the top-k logits
/// within `logit` when the family has a bound. Returns a log line.
fn check_row(
    id: &str,
    row: &GoldenRow,
    ours: &[f32],
    margin: f32,
    logit: Option<f32>,
) -> Result<String, String> {
    let picked = argmax(ours);
    let top = row.logits[0];
    let accepted = row
        .ids
        .iter()
        .zip(&row.logits)
        .any(|(&token, &value)| token as usize == picked && top - value <= margin);
    if !accepted {
        return Err(format!(
            "{id} pos {}: argmax {picked} is not within {margin} of the reference top-1 {}",
            row.pos, row.ids[0]
        ));
    }
    let worst = row
        .ids
        .iter()
        .zip(&row.logits)
        .map(|(&token, &value)| (ours[token as usize] - value).abs())
        .fold(0f32, f32::max);
    if let Some(limit) = logit
        && worst > limit
    {
        return Err(format!(
            "{id} pos {}: top-{} logit drift {worst} > {limit}",
            row.pos,
            row.ids.len()
        ));
    }
    let mut line = format!(
        "{id} pos {}: argmax {picked} vs reference {}; top-{} max |dlogit| {worst:.4}",
        row.pos,
        row.ids[0],
        row.ids.len()
    );
    if let Some(want) = row.logsumexp {
        line.push_str(&format!(
            "; logsumexp diff {:.4}",
            (logsumexp(ours) - want).abs()
        ));
    }
    Ok(line)
}

fn synthetic_row() -> (GoldenRow, Vec<f32>) {
    let row = GoldenRow {
        pos: 3,
        ids: vec![2, 0, 4],
        logits: vec![5.0, 4.5, 1.0],
        logsumexp: None,
    };
    (row, vec![4.5, 0.0, 5.0, 0.0, 1.0])
}

#[test]
fn check_row_gates_argmax_and_logit_drift() {
    let (row, ours) = synthetic_row();
    check_row("t", &row, &ours, 0.0, Some(1e-6)).unwrap();

    // Token 0 wins: outside a zero margin, inside a 0.5 margin of the top-1.
    let mut flipped = ours.clone();
    flipped[0] = 5.1;
    assert!(check_row("t", &row, &flipped, 0.0, None).is_err());
    check_row("t", &row, &flipped, 0.5, None).unwrap();

    // An argmax outside the reference top-k is never accepted.
    let mut stray = ours.clone();
    stray[1] = 9.0;
    assert!(check_row("t", &row, &stray, 100.0, None).is_err());

    // Drift gates only when the family has a bound.
    let mut drifted = ours.clone();
    drifted[4] = 1.5;
    assert!(check_row("t", &row, &drifted, 0.0, Some(0.1)).is_err());
    check_row("t", &row, &drifted, 0.0, None).unwrap();
}

#[test]
fn check_row_reports_logsumexp_when_recorded() {
    let (mut row, ours) = synthetic_row();
    row.logsumexp = Some(logsumexp(&ours));
    let line = check_row("t", &row, &ours, 0.0, None).unwrap();
    assert!(line.contains("logsumexp diff 0.0000"), "{line}");
}

#[cfg(feature = "mlx")]
#[test]
fn every_family_matches_its_golden_logits() {
    for family in FAMILIES {
        if std::env::var(family.run_env).as_deref() != Ok("1") {
            eprintln!(
                "{}: skipped, set {}=1 to load the checkpoint",
                family.id(),
                family.run_env
            );
            continue;
        }
        // The variable is an explicit opt-in: a missing piece is a failure,
        // not a skip.
        let dir = family.checkpoint_dir();
        let present = dir.join("model.safetensors.index.json").is_file()
            || (family.id() == "glimmer"
                && tachyon_model::muse_glimmer::weights::GlimmerFile::resolve(&dir).is_ok());
        assert!(
            present,
            "{}: {}=1 but no checkpoint at {}",
            family.id(),
            family.run_env,
            dir.display()
        );
        let load = family.load.unwrap_or_else(|| {
            panic!(
                "{}: {}=1 but no loader in this build",
                family.id(),
                family.run_env
            )
        });
        let mut model = load(&dir).unwrap_or_else(|e| panic!("{}: load: {e}", family.id()));
        let tol = (family.tolerances)(model.bits());
        let geometry = family
            .golden_config(Path::new(ROOT))
            .unwrap_or_else(|e| panic!("{e}"));
        let vocab = geometry.vocab;
        let goldens = family
            .goldens(Path::new(ROOT))
            .unwrap_or_else(|e| panic!("{e}"));

        let rows = model
            .prefill(&goldens.logits_ids)
            .unwrap_or_else(|e| panic!("{}: prefill: {e}", family.id()));
        assert_eq!(
            rows.len(),
            goldens.logits_ids.len() * vocab,
            "{}: prefill rows",
            family.id()
        );
        for row in &goldens.rows {
            let start = row.pos * vocab;
            let ours = &rows[start..start + vocab];
            let shifted: Vec<f32>;
            let ours = if goldens.logprobs {
                let lse = logsumexp(ours) as f32;
                shifted = ours.iter().map(|v| v - lse).collect();
                &shifted[..]
            } else {
                ours
            };
            let line = check_row(family.id(), row, ours, tol.argmax_margin, tol.logit)
                .unwrap_or_else(|e| panic!("{e}"));
            eprintln!("{line}");
        }

        let first = model
            .prefill(&goldens.prompt_ids)
            .unwrap_or_else(|e| panic!("{}: prompt prefill: {e}", family.id()));
        let mut got = vec![argmax(&first[first.len() - vocab..]) as u32];
        let steps = goldens.tokens.len().min(8);
        assert!(steps > 0, "{}: golden has no greedy tokens", family.id());
        for &fed in &goldens.tokens[..steps.saturating_sub(1)] {
            let row = model
                .step(fed)
                .unwrap_or_else(|e| panic!("{}: step: {e}", family.id()));
            got.push(argmax(&row) as u32);
        }
        let same = got
            .iter()
            .zip(&goldens.tokens)
            .filter(|(a, b)| a == b)
            .count();
        let rate = same as f64 / steps as f64;
        eprintln!(
            "{}: greedy {same}/{steps} teacher-forced, first miss {:?}",
            family.id(),
            got.iter().zip(&goldens.tokens).position(|(a, b)| a != b)
        );
        assert!(
            rate >= tol.greedy,
            "{}: greedy agreement {rate} < {}",
            family.id(),
            tol.greedy
        );
    }
}
