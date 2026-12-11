//! Looks for a newer release on GitHub. Installing in place needs signed
//! release builds and the Tauri updater; until releases are signed, the app
//! points at the release page instead.

use serde::Serialize;

/// The GitHub repository releases come from (`owner/name`): set at build
/// time or at run time with `TACHYON_RELEASES_REPO`.
pub fn repo() -> Option<String> {
    std::env::var("TACHYON_RELEASES_REPO")
        .ok()
        .or(option_env!("TACHYON_RELEASES_REPO").map(String::from))
        .map(|r| r.trim().trim_matches('/').to_string())
        .filter(|r| r.split('/').count() == 2 && r.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c)))
}

#[derive(Clone, Debug, Serialize)]
pub struct Update {
    pub current: String,
    pub latest: Option<String>,
    pub newer: bool,
    pub notes: String,
    pub url: Option<String>,
    pub message: String,
}

/// `v1.2.3`, `1.2.3-rc1` into comparable numbers; pre-release tags count as
/// lower than the release.
pub fn version(v: &str) -> Option<(u64, u64, u64, bool)> {
    let v = v.trim().trim_start_matches(['v', 'V']);
    let (core, pre) = match v.split_once('-') {
        Some((c, _)) => (c, true),
        None => (v, false),
    };
    let mut it = core.split('.').map(|p| p.parse::<u64>());
    let t = (it.next()?.ok()?, it.next().unwrap_or(Ok(0)).ok()?, it.next().unwrap_or(Ok(0)).ok()?);
    Some((t.0, t.1, t.2, !pre))
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    matches!((version(latest), version(current)), (Some(a), Some(b)) if a > b)
}

pub async fn check() -> Update {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let mut u = Update { current: current.clone(), latest: None, newer: false, notes: String::new(), url: None, message: String::new() };
    let Some(repo) = repo() else {
        u.message = "This build has no release channel (TACHYON_RELEASES_REPO is not set).".into();
        return u;
    };
    let resp = reqwest::Client::builder()
        .user_agent(concat!("tachyon-desktop/", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .expect("http client")
        .get(format!("https://api.github.com/repos/{repo}/releases/latest"))
        .header("accept", "application/vnd.github+json")
        .send()
        .await;
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            u.message = format!("Cannot reach GitHub: {e}");
            return u;
        }
    };
    if resp.status().as_u16() == 404 {
        u.message = "No release is published yet.".into();
        return u;
    }
    if !resp.status().is_success() {
        u.message = format!("GitHub answered {}.", resp.status());
        return u;
    }
    let v: serde_json::Value = resp.json().await.unwrap_or_default();
    let tag = v["tag_name"].as_str().unwrap_or("").to_string();
    u.newer = is_newer(&tag, &current);
    u.notes = v["body"].as_str().unwrap_or("").chars().take(1500).collect();
    u.url = v["html_url"].as_str().filter(|s| s.starts_with("https://github.com/")).map(String::from);
    u.message = if u.newer { format!("Version {tag} is available.") } else { format!("Tachyon {current} is the latest.") };
    u.latest = Some(tag).filter(|t| !t.is_empty());
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare() {
        assert!(is_newer("v0.1.0", "0.0.1"));
        assert!(is_newer("0.0.2", "0.0.1"));
        assert!(!is_newer("v0.0.1", "0.0.1"));
        assert!(is_newer("0.0.1", "0.0.1-rc1"));
        assert!(!is_newer("0.0.1-rc2", "0.0.1"));
        assert!(!is_newer("nightly", "0.0.1"));
    }
}
