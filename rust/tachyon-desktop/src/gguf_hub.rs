//! Hugging Face for the phone's own models: repos with GGUF files, the GGUF
//! files of one repo with their size and SHA-256 at a pinned commit. The
//! desktop's `hf` module lists MLX checkpoints; a phone runs single GGUF
//! files, so this one is apart and much smaller.

#![cfg_attr(desktop, allow(dead_code))]

use serde::{Deserialize, Serialize};
use std::time::Duration;

type Res<T> = Result<T, String>;

pub const ENDPOINT: &str = "https://huggingface.co";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Found {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
}

/// A GGUF file of a repo, as the phone can download and check it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct File {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub quant: String,
    /// Filled in by the caller, which knows the phone's memory.
    pub fit: &'static str,
}

/// What a repo holds for the phone, pinned to one commit.
#[derive(Clone, Debug, Serialize)]
pub struct Repo {
    pub repo: String,
    pub revision: String,
    pub architecture: String,
    pub params: u64,
    pub license: String,
    pub files: Vec<File>,
}

#[derive(Deserialize)]
struct Info {
    sha: String,
    #[serde(default)]
    gated: serde_json::Value,
    #[serde(default)]
    gguf: Option<GgufInfo>,
    #[serde(default, rename = "cardData")]
    card: Option<Card>,
}

#[derive(Deserialize)]
struct GgufInfo {
    #[serde(default)]
    architecture: String,
    #[serde(default)]
    total: u64,
}

#[derive(Deserialize)]
struct Card {
    #[serde(default)]
    license: serde_json::Value,
    #[serde(default)]
    license_name: Option<String>,
}

#[derive(Deserialize)]
struct TreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!("tachyon-phone/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()
        .expect("http client")
}

/// `owner/name` with the characters Hugging Face allows in either part.
pub fn valid_repo(repo: &str) -> bool {
    let ok = |s: &str| {
        !s.is_empty()
            && !s.starts_with('.')
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    matches!(repo.split_once('/'), Some((o, n)) if ok(o) && ok(n))
}

pub fn file_url(repo: &str, revision: &str, path: &str) -> String {
    let path: Vec<String> = path.split('/').map(encode_segment).collect();
    format!(
        "{ENDPOINT}/{repo}/resolve/{}/{}",
        encode_segment(revision),
        path.join("/")
    )
}

fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn next_link(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (url, rest) = part.split_once(';')?;
        rest.contains("rel=\"next\"").then(|| {
            url.trim()
                .trim_start_matches('<')
                .trim_end_matches('>')
                .to_string()
        })
    })
}

fn status_error(status: reqwest::StatusCode, repo: &str) -> String {
    match status.as_u16() {
        401 | 403 => format!(
            "{repo} needs a Hugging Face account; the phone app downloads only public repos."
        ),
        404 => format!("{repo} was not found on Hugging Face."),
        429 => "Hugging Face asks to slow down; try again in a minute.".into(),
        s => format!("Hugging Face answered {s} for {repo}."),
    }
}

pub use tachyon_hf::{base_name, quant_of, runnable};

pub async fn search(http: &reqwest::Client, query: &str) -> Res<Vec<Found>> {
    let resp = http
        .get(format!("{ENDPOINT}/api/models"))
        .query(&[
            ("search", query),
            ("filter", "gguf"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", "20"),
        ])
        .send()
        .await
        .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
    if !resp.status().is_success() {
        return Err(format!(
            "The search failed: Hugging Face answered {}.",
            resp.status()
        ));
    }
    resp.json()
        .await
        .map_err(|e| format!("Unexpected search reply: {e}"))
}

/// The repo's runnable GGUF files at its current commit, smallest first.
pub async fn repo(http: &reqwest::Client, repo: &str) -> Res<Repo> {
    if !valid_repo(repo) {
        return Err(format!(
            "{repo} is not a Hugging Face repo name (owner/name)."
        ));
    }
    let resp = http
        .get(format!("{ENDPOINT}/api/models/{repo}"))
        .send()
        .await
        .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
    if !resp.status().is_success() {
        return Err(status_error(resp.status(), repo));
    }
    let info: Info = resp
        .json()
        .await
        .map_err(|e| format!("{repo}: unexpected reply: {e}"))?;
    if !matches!(
        info.gated,
        serde_json::Value::Bool(false) | serde_json::Value::Null
    ) {
        return Err(format!(
            "{repo} is gated: it needs a Hugging Face account that accepted its terms, and the phone app downloads only public repos."
        ));
    }
    let mut url = format!(
        "{ENDPOINT}/api/models/{repo}/tree/{}?recursive=true",
        encode_segment(&info.sha)
    );
    let mut files = Vec::new();
    loop {
        let resp = http
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
        if !resp.status().is_success() {
            return Err(status_error(resp.status(), repo));
        }
        let next = resp
            .headers()
            .get(reqwest::header::LINK)
            .and_then(|v| v.to_str().ok())
            .and_then(next_link);
        let items: Vec<TreeItem> = resp
            .json()
            .await
            .map_err(|e| format!("{repo}: unexpected file list: {e}"))?;
        files.extend(
            items
                .into_iter()
                .filter(|i| i.kind == "file" && runnable(&i.path))
                .filter_map(|i| {
                    let lfs = i.lfs?;
                    Some(File {
                        fit: "",
                        quant: quant_of(&i.path),
                        path: i.path,
                        bytes: lfs.size,
                        sha256: lfs.oid,
                    })
                }),
        );
        match next {
            Some(n) => url = n,
            None => break,
        }
    }
    files.sort_by_key(|f| f.bytes);
    let license = info.card.map_or_else(String::new, |c| {
        c.license_name.unwrap_or_else(|| match c.license {
            serde_json::Value::String(s) => s,
            _ => String::new(),
        })
    });
    let (architecture, params) = info
        .gguf
        .map_or((String::new(), 0), |g| (g.architecture, g.total));
    Ok(Repo {
        repo: repo.to_string(),
        revision: info.sha,
        architecture,
        params,
        license,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizations_come_from_the_file_name() {
        assert_eq!(quant_of("Qwen3.5-2B-Q4_0.gguf"), "Q4_0");
        assert_eq!(quant_of("Llama-3.2-3B-Instruct-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(quant_of("sub/dir/model.IQ4_XS.gguf"), "IQ4_XS");
        assert_eq!(quant_of("Qwen3.5-4B-UD-Q4_K_XL.gguf"), "Q4_K_XL");
        assert_eq!(quant_of("gemma-3-1b-it-BF16.gguf"), "BF16");
        assert_eq!(quant_of("model-q8_0.gguf"), "Q8_0");
        assert_eq!(quant_of("LFM2-1.2B-F16.gguf"), "F16");
        assert_eq!(quant_of("plain.gguf"), "");
        // Not a word of its own.
        assert_eq!(quant_of("XQ4_0Y.gguf"), "");
    }

    #[test]
    fn only_whole_gguf_models_are_runnable() {
        assert!(runnable("Qwen3.5-2B-Q4_0.gguf"));
        assert!(runnable("Q4_K_M/Model-Q4_K_M.gguf"));
        assert!(!runnable("mmproj-F16.gguf"));
        assert!(!runnable("BF16/Model-BF16-00001-of-00002.gguf"));
        assert!(!runnable("README.md"));
        assert!(!runnable("model.safetensors"));
    }

    #[test]
    fn repo_names_and_urls() {
        assert!(valid_repo("unsloth/Qwen3.5-2B-GGUF"));
        assert!(!valid_repo("unsloth"));
        assert!(!valid_repo("a/b/c"));
        assert!(!valid_repo("../x"));
        assert!(!valid_repo("a/.."));
        assert!(!valid_repo("a/b?c"));
        assert_eq!(
            file_url("o/r", "abc", "Q4 0/m.gguf"),
            "https://huggingface.co/o/r/resolve/abc/Q4%200/m.gguf"
        );
        assert_eq!(base_name("a/b/c.gguf"), "c.gguf");
        assert_eq!(
            next_link("<https://x/next>; rel=\"next\"").as_deref(),
            Some("https://x/next")
        );
    }
}
