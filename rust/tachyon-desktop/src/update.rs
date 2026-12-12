//! Looks for a newer release on GitHub. A build that carries the release
//! key installs it in place with the Tauri updater; any other build points
//! at the release page.

use serde::Serialize;
use tauri::{AppHandle, Manager};

/// The GitHub repository releases come from (`owner/name`): set at build
/// time or at run time with `TACHYON_RELEASES_REPO`.
pub fn repo() -> Option<String> {
    std::env::var("TACHYON_RELEASES_REPO")
        .ok()
        .or(option_env!("TACHYON_RELEASES_REPO").map(String::from))
        .map(|r| r.trim().trim_matches('/').to_string())
        .filter(|r| {
            r.split('/').count() == 2
                && r.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c))
        })
}

pub fn pubkey() -> Option<&'static str> {
    option_env!("TACHYON_UPDATE_PUBKEY")
        .map(str::trim)
        .filter(|k| !k.is_empty())
}

#[derive(Clone, Debug, Serialize)]
pub struct Update {
    pub current: String,
    pub latest: Option<String>,
    pub newer: bool,
    pub notes: String,
    pub url: Option<String>,
    pub message: String,
    pub installable: bool,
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
    let t = (
        it.next()?.ok()?,
        it.next().unwrap_or(Ok(0)).ok()?,
        it.next().unwrap_or(Ok(0)).ok()?,
    );
    Some((t.0, t.1, t.2, !pre))
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    matches!((version(latest), version(current)), (Some(a), Some(b)) if a > b)
}

pub async fn check(app: &AppHandle) -> Update {
    #[cfg(desktop)]
    if let Some(u) = check_feed(app).await {
        return u;
    }
    let _ = app;
    check_api().await
}

#[cfg(desktop)]
fn updater(app: &AppHandle) -> Option<Result<tauri_plugin_updater::Updater, String>> {
    use tauri_plugin_updater::UpdaterExt;
    let (repo, _) = (repo()?, pubkey()?);
    let feed = format!("https://github.com/{repo}/releases/latest/download/latest.json");
    Some(
        feed.parse()
            .map_err(|e| format!("{e}"))
            .and_then(|url| {
                app.updater_builder()
                    .endpoints(vec![url])
                    .map_err(|e| e.to_string())
            })
            .and_then(|b| b.build().map_err(|e| e.to_string())),
    )
}

#[cfg(desktop)]
async fn check_feed(app: &AppHandle) -> Option<Update> {
    let repo = repo()?;
    let current = env!("CARGO_PKG_VERSION").to_string();
    let found = match updater(app)? {
        Ok(u) => u.check().await,
        Err(_) => return None,
    };
    let mut u = Update {
        current: current.clone(),
        latest: None,
        newer: false,
        notes: String::new(),
        url: None,
        message: String::new(),
        installable: false,
    };
    match found {
        Ok(Some(up)) => {
            u.url = Some(format!(
                "https://github.com/{repo}/releases/tag/v{}",
                up.version
            ));
            u.notes = up
                .body
                .clone()
                .unwrap_or_default()
                .chars()
                .take(1500)
                .collect();
            u.message = format!("Version {} is available.", up.version);
            u.latest = Some(up.version.clone());
            u.newer = true;
            u.installable = true;
            Some(u)
        }
        Ok(None) => {
            u.latest = Some(current.clone());
            u.message = format!("Tachyon {current} is the latest.");
            Some(u)
        }
        Err(_) => None,
    }
}

#[tauri::command]
pub async fn update_install(app: AppHandle) -> Result<(), String> {
    #[cfg(desktop)]
    {
        let updater = updater(&app).ok_or("This build cannot install updates.")??;
        let update = updater
            .check()
            .await
            .map_err(|e| e.to_string())?
            .ok_or("Tachyon is up to date.")?;
        let bytes = update
            .download(|_, _| {}, || {})
            .await
            .map_err(|e| format!("download: {e}"))?;
        let state = app.state::<crate::app::App>();
        if state.server.owns_process() {
            let a = app.clone();
            tauri::async_runtime::spawn_blocking(move || {
                a.state::<crate::app::App>()
                    .server
                    .stop_and_wait(std::time::Duration::from_secs(20));
            })
            .await
            .map_err(|e| e.to_string())?;
        }
        update.install(bytes).map_err(|e| format!("install: {e}"))?;
        state
            .quitting
            .store(true, std::sync::atomic::Ordering::SeqCst);
        crate::control::forget(&app);
        app.restart();
    }
    #[cfg(not(desktop))]
    {
        let _ = app;
        Err("Updates are installed by the app store.".into())
    }
}

async fn check_api() -> Update {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let mut u = Update {
        current: current.clone(),
        latest: None,
        newer: false,
        notes: String::new(),
        url: None,
        message: String::new(),
        installable: false,
    };
    let Some(repo) = repo() else {
        u.message = "This build has no release channel (TACHYON_RELEASES_REPO is not set).".into();
        return u;
    };
    let resp = reqwest::Client::builder()
        .user_agent(concat!("tachyon-desktop/", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .expect("http client")
        .get(format!(
            "https://api.github.com/repos/{repo}/releases/latest"
        ))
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
    u.notes = v["body"]
        .as_str()
        .unwrap_or("")
        .chars()
        .take(1500)
        .collect();
    u.url = v["html_url"]
        .as_str()
        .filter(|s| s.starts_with("https://github.com/"))
        .map(String::from);
    u.message = if u.newer {
        format!("Version {tag} is available.")
    } else {
        format!("Tachyon {current} is the latest.")
    };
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
