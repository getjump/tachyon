//! `tachyon-cli pull OWNER/REPO[:REVISION]`: download a model from Hugging
//! Face into the default checkpoint directory, resuming partial files and
//! verifying each one. The architecture is checked from `config.json` before
//! any weights are fetched, and `HF_TOKEN` (when set) authenticates gated
//! repositories without being printed.

use std::path::PathBuf;
use std::time::Duration;

#[cfg(any(
    feature = "mlx",
    feature = "torch",
    feature = "portable",
    feature = "mesh"
))]
use tachyon_core::architecture::Backend;
use tachyon_core::architecture::{self, Architecture};
use tachyon_hf::{Hub, Job, Phase};

const ENDPOINT: &str = "https://huggingface.co";
const USAGE: &str = "usage: tachyon-cli pull OWNER/REPO[:REVISION]";

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .map(|e| e.trim().trim_end_matches('/').to_string())
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| ENDPOINT.to_string())
}

/// `HF_TOKEN` when set (never printed), as `run` sends it for a pull.
pub(crate) fn token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Download `repo` at `revision` into `dest`, as `pull` does; `run` calls
/// this when the checkpoint is missing.
pub(crate) async fn pull_repo(repo: &str, revision: &str, dest: PathBuf) -> Result<String, String> {
    pull(&endpoint(), repo, revision, dest, token()).await
}

/// Split `OWNER/REPO[:REVISION]` into the repo id and revision (`main` when
/// absent). Refuses anything that is not a two-segment Hugging Face id.
pub fn parse_spec(spec: &str) -> Result<(String, String), String> {
    let (repo, revision) = match spec.split_once(':') {
        Some((repo, revision)) => (repo, revision),
        None => (spec, "main"),
    };
    let valid_repo = repo.split('/').count() == 2
        && repo.split('/').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        });
    if !valid_repo {
        return Err(format!(
            "use the Hugging Face id, like org/model-name or org/model-name:revision (got {spec:?})"
        ));
    }
    if revision.is_empty() {
        return Err(format!("missing revision in {spec:?}"));
    }
    Ok((repo.to_string(), revision.to_string()))
}

#[cfg(any(
    feature = "mlx",
    feature = "torch",
    feature = "portable",
    feature = "mesh"
))]
fn extend_supported(out: &mut Vec<Architecture>, backend: Backend) {
    for family in architecture::serving(backend) {
        if !out.contains(&family) {
            out.push(family);
        }
    }
}

/// Architectures a backend compiled into this binary can serve.
#[cfg_attr(
    not(any(
        feature = "mlx",
        feature = "torch",
        feature = "portable",
        feature = "mesh"
    )),
    allow(unused_mut)
)]
fn supported_architectures() -> Vec<Architecture> {
    let mut out = Vec::new();
    #[cfg(feature = "mlx")]
    extend_supported(&mut out, Backend::Mlx);
    #[cfg(feature = "torch")]
    extend_supported(&mut out, Backend::Torch);
    #[cfg(feature = "portable")]
    extend_supported(&mut out, Backend::Portable);
    #[cfg(feature = "mesh")]
    extend_supported(&mut out, Backend::Mesh);
    out
}

pub fn run() {
    let mut args = std::env::args().skip(2);
    let spec = match (args.next(), args.next()) {
        (Some(arg), None) if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            return;
        }
        (Some(spec), None) => spec,
        (None, _) => {
            eprintln!("tachyon pull: missing OWNER/REPO[:REVISION]");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
        (Some(_), Some(extra)) => {
            eprintln!("tachyon pull: unexpected argument {extra:?}");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    let (repo, revision) = parse_spec(&spec).unwrap_or_else(|e| {
        eprintln!("tachyon pull: {e}");
        eprintln!("{USAGE}");
        std::process::exit(2);
    });
    let token = std::env::var("HF_TOKEN")
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty());
    let dest = crate::model_dir();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    match runtime.block_on(pull(&endpoint(), &repo, &revision, dest, token)) {
        Ok(message) => println!("tachyon pull: {message}"),
        Err(e) => {
            eprintln!("tachyon pull: {e}");
            std::process::exit(1);
        }
    }
}

async fn pull(
    endpoint: &str,
    repo: &str,
    revision: &str,
    dest: PathBuf,
    token: Option<String>,
) -> Result<String, String> {
    let hub = Hub::new(endpoint.to_string(), token);
    // Check the architecture from config.json before listing or fetching any
    // weights: an unsupported model leaves the destination untouched.
    let config = hub.config(repo, revision).await?;
    let family = architecture::require(&config, &supported_architectures())
        .map_err(|e| format!("{repo}: {e}"))?;
    let job = Job::new(repo, repo, revision, dest.clone());
    let running = job.clone();
    let mut runner = tokio::spawn(async move {
        tachyon_hf::execute(&running, &hub).await;
    });
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            result = &mut runner => {
                result.map_err(|e| format!("download task failed: {e}"))?;
                break;
            }
            _ = ticker.tick() => {
                let v = job.view();
                if v.phase == Phase::Downloading {
                    let pct = if v.total > 0 {
                        100.0 * v.done as f64 / v.total as f64
                    } else {
                        0.0
                    };
                    eprintln!(
                        "tachyon pull: {}/{} files, {:.1}% ({} / {})",
                        v.files_done,
                        v.files_total,
                        pct,
                        tachyon_hf::gb(v.done),
                        tachyon_hf::gb(v.total)
                    );
                }
            }
        }
    }
    let v = job.view();
    match v.phase {
        Phase::Done => Ok(format!(
            "pulled {repo} ({revision}, {}) into {} ({} files, {})",
            family.id(),
            dest.display(),
            v.files_done,
            tachyon_hf::gb(v.total)
        )),
        Phase::Failed => Err(v.error.unwrap_or_else(|| "download failed".into())),
        Phase::Cancelled => Err("cancelled".into()),
        _ => Err("download did not finish".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_splits_repo_and_revision() {
        assert_eq!(
            parse_spec("mlx-community/Qwen4-35B-A3B-4bit").unwrap(),
            (
                "mlx-community/Qwen4-35B-A3B-4bit".to_string(),
                "main".to_string()
            )
        );
        assert_eq!(
            parse_spec("org/model:refs/pr/1").unwrap(),
            ("org/model".to_string(), "refs/pr/1".to_string())
        );
        for bad in [
            "",
            "model",
            "a/b/c",
            "org/",
            "/model",
            "org/model:",
            "org/mod el",
        ] {
            assert!(parse_spec(bad).is_err(), "{bad:?} should be refused");
        }
    }

    #[test]
    #[cfg_attr(
        not(any(
            feature = "mlx",
            feature = "torch",
            feature = "portable",
            feature = "mesh"
        )),
        allow(unused_variables)
    )]
    fn supported_architectures_cover_compiled_backends() {
        let supported = supported_architectures();
        #[cfg(feature = "mlx")]
        assert!(supported.contains(&Architecture::Qwen4));
        #[cfg(feature = "mlx")]
        assert!(supported.contains(&Architecture::Zaya));
        #[cfg(feature = "portable")]
        assert!(supported.contains(&Architecture::Qwen35));
        #[cfg(any(
            feature = "mlx",
            feature = "torch",
            feature = "portable",
            feature = "mesh"
        ))]
        assert!(!supported.is_empty());
    }
}
