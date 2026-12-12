use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use serde::Serialize;
use tauri::State;
use tokio::io::AsyncWriteExt;

use crate::app::App;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

static BUSY: AtomicBool = AtomicBool::new(false);
static PROGRESS: Mutex<Progress> = Mutex::new(Progress {
    phase: String::new(),
    done: 0,
    total: 0,
    error: None,
});

#[derive(Clone, Debug, Default, Serialize)]
pub struct Progress {
    pub phase: String,
    pub done: u64,
    pub total: u64,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EngineView {
    pub version: &'static str,
    pub target: Option<&'static str>,
    pub available: bool,
    pub cli: Option<String>,
    pub managed: Option<String>,
    pub managed_version: Option<String>,
    pub progress: Progress,
}

pub fn target() -> Option<&'static str> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some("aarch64-apple-darwin")
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        Some("x86_64-apple-darwin")
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        Some("x86_64-unknown-linux-gnu")
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "aarch64"
    )) {
        Some("aarch64-unknown-linux-gnu")
    } else if cfg!(all(windows, target_arch = "x86_64")) {
        Some("x86_64-pc-windows-msvc")
    } else if cfg!(all(windows, target_arch = "aarch64")) {
        Some("aarch64-pc-windows-msvc")
    } else {
        None
    }
}

pub fn archive_name(version: &str, target: &str) -> String {
    let ext = if target.contains("windows") {
        "zip"
    } else {
        "tar.gz"
    };
    format!("tachyon-{version}-{target}.{ext}")
}

pub fn available() -> bool {
    target().is_some() && crate::update::repo().is_some() && crate::update::pubkey().is_some()
}

fn root() -> Option<PathBuf> {
    crate::control::data_dir().map(|d| d.join("engine"))
}

fn bin_in(dir: &Path) -> PathBuf {
    dir.join("bin").join(crate::sys::CLI_NAME)
}

pub fn installed() -> Vec<(String, PathBuf)> {
    let Some(rd) = root().and_then(|r| std::fs::read_dir(r).ok()) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = rd
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            crate::update::version(&name)?;
            let bin = bin_in(&e.path());
            crate::server::executable(&bin).then_some((name, bin))
        })
        .collect();
    found.sort_by_key(|(v, _)| std::cmp::Reverse((v == VERSION, crate::update::version(v))));
    found
}

pub fn find() -> Option<PathBuf> {
    installed().into_iter().next().map(|(_, bin)| bin)
}

pub fn verify(data: &[u8], signature: &str, pubkey: &str) -> Result<(), String> {
    use base64::Engine as _;
    let text = |b64: &str, what: &str| -> Result<String, String> {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|e| format!("{what}: {e}"))?;
        String::from_utf8(raw).map_err(|e| format!("{what}: {e}"))
    };
    let key = minisign_verify::PublicKey::decode(&text(pubkey, "release key")?)
        .map_err(|e| format!("release key: {e}"))?;
    let sig = minisign_verify::Signature::decode(&text(signature, "signature")?)
        .map_err(|e| format!("signature: {e}"))?;
    key.verify(data, &sig, true)
        .map_err(|_| "the engine archive does not match its signature".to_string())
}

fn unpack(archive: &Path, into: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(into).map_err(|e| e.to_string())?;
    if archive.extension().is_some_and(|e| e == "zip") {
        let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
            let rel = entry
                .enclosed_name()
                .ok_or("the engine archive has an unsafe path")?;
            let out = into.join(rel);
            if entry.is_dir() {
                std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                continue;
            }
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut dst = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut dst).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            if let Some(mode) = entry.unix_mode() {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&out, std::fs::Permissions::from_mode(mode & 0o755))
                    .map_err(|e| e.to_string())?;
            }
        }
    } else {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
        tar.set_preserve_permissions(true);
        for entry in tar.entries().map_err(|e| e.to_string())? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            if !entry.unpack_in(into).map_err(|e| e.to_string())? {
                return Err("the engine archive has an unsafe path".into());
            }
        }
    }
    Ok(())
}

fn set_progress(f: impl FnOnce(&mut Progress)) {
    f(&mut PROGRESS.lock().unwrap());
}

pub async fn install(version: &str) -> Result<PathBuf, String> {
    let repo = crate::update::repo().ok_or("This build has no release channel.")?;
    let pubkey = crate::update::pubkey().ok_or("This build has no release key.")?;
    let target = target().ok_or("No engine is built for this system.")?;
    let root = root().ok_or("No app data folder.")?;
    if BUSY.swap(true, Ordering::SeqCst) {
        return Err("The engine is already being installed.".into());
    }
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            BUSY.store(false, Ordering::SeqCst);
        }
    }
    let _done = Done;
    set_progress(|p| {
        *p = Progress {
            phase: "downloading".into(),
            ..Progress::default()
        }
    });
    let result = fetch_and_unpack(&repo, pubkey, target, &root, version).await;
    set_progress(|p| match &result {
        Ok(_) => p.phase = "done".into(),
        Err(e) => {
            p.phase = "failed".into();
            p.error = Some(e.clone());
        }
    });
    result
}

async fn fetch_and_unpack(
    repo: &str,
    pubkey: &str,
    target: &str,
    root: &Path,
    version: &str,
) -> Result<PathBuf, String> {
    let name = archive_name(version, target);
    let url = format!("https://github.com/{repo}/releases/download/v{version}/{name}");
    let work = root.join(".download");
    tokio::fs::create_dir_all(&work)
        .await
        .map_err(|e| e.to_string())?;
    let http = reqwest::Client::builder()
        .user_agent(concat!("tachyon-desktop/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| e.to_string())?;
    let get = |u: String| {
        let http = http.clone();
        async move {
            let resp = http
                .get(&u)
                .send()
                .await
                .map_err(|e| format!("cannot reach GitHub: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("{u}: GitHub answered {}", resp.status()));
            }
            Ok(resp)
        }
    };
    let signature = get(format!("{url}.sig"))
        .await?
        .text()
        .await
        .map_err(|e| e.to_string())?;
    let resp = get(url).await?;
    set_progress(|p| p.total = resp.content_length().unwrap_or(0));
    let part = work.join(format!("{name}.part"));
    let mut out = tokio::fs::File::create(&part)
        .await
        .map_err(|e| e.to_string())?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("download: {e}"))?;
        out.write_all(&chunk).await.map_err(|e| e.to_string())?;
        set_progress(|p| p.done += chunk.len() as u64);
    }
    out.flush().await.map_err(|e| e.to_string())?;
    drop(out);
    set_progress(|p| p.phase = "checking".into());
    let data = tokio::fs::read(&part).await.map_err(|e| e.to_string())?;
    verify(&data, &signature, pubkey)?;
    drop(data);
    let archive = work.join(&name);
    tokio::fs::rename(&part, &archive)
        .await
        .map_err(|e| e.to_string())?;
    set_progress(|p| p.phase = "unpacking".into());
    let staging = work.join(format!("unpack-{version}"));
    let _ = std::fs::remove_dir_all(&staging);
    let (a, s) = (archive.clone(), staging.clone());
    tauri::async_runtime::spawn_blocking(move || unpack(&a, &s))
        .await
        .map_err(|e| e.to_string())??;
    let top = staging.join(format!("tachyon-{version}-{target}"));
    if !crate::server::executable(&bin_in(&top)) {
        return Err("the engine archive has no tachyon-cli".into());
    }
    let dest = root.join(version);
    let _ = std::fs::remove_dir_all(&dest);
    std::fs::rename(&top, &dest).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&work);
    for (v, _) in installed() {
        if v != version {
            let _ = std::fs::remove_dir_all(root.join(v));
        }
    }
    Ok(bin_in(&dest))
}

fn view(state: &App) -> EngineView {
    let managed = installed().into_iter().next();
    EngineView {
        version: VERSION,
        target: target(),
        available: available(),
        cli: state
            .cli(&state.store.get())
            .map(|p| p.display().to_string()),
        managed: managed.as_ref().map(|(_, p)| p.display().to_string()),
        managed_version: managed.map(|(v, _)| v),
        progress: PROGRESS.lock().unwrap().clone(),
    }
}

#[tauri::command]
pub async fn engine_get(state: State<'_, App>) -> Result<EngineView, String> {
    Ok(view(&state))
}

#[tauri::command]
pub async fn engine_install(state: State<'_, App>) -> Result<EngineView, String> {
    install(VERSION).await?;
    Ok(view(&state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_names_match_the_release() {
        assert_eq!(
            archive_name("0.1.0", "aarch64-apple-darwin"),
            "tachyon-0.1.0-aarch64-apple-darwin.tar.gz"
        );
        assert_eq!(
            archive_name("0.1.0", "x86_64-pc-windows-msvc"),
            "tachyon-0.1.0-x86_64-pc-windows-msvc.zip"
        );
    }

    const TEST_KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IEE0QUIzQkZDQ0FGRjkzODUKUldTRmsvL0svRHVycEJuczVQbTh2NDIzdmF0NDV0c2Q5RWJDRjlDYkVwbVFYZ2tPZU91YWxGVkcK";
    const TEST_SIG: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZ25hdHVyZSBmcm9tIHRhdXJpIHNlY3JldCBrZXkKUlVTRmsvL0svRHVycEI0UGhGQVBJMWx6THBpaVNsQ3JGQi9SbFFVajk3cDhQSGtDWDdQMVY3a3FZMklzNWVnS0JqbTNMZGlQN0xxa3h3dGllWEJCdHBsOG9pYlhFYUNETEEwPQp0cnVzdGVkIGNvbW1lbnQ6IHRpbWVzdGFtcDoxNzk3MDE5ODA5CWZpbGU6cGF5bG9hZC50eHQKRzgvTnhkaWNSM2hORVVQSlVKYkEzeU8vdjN6QVZsUmVsQmZDQ3F1UVVnNlI2blhYY0FWeUhaUGtOZkd2dXNSS3R0M2RtdmtGcDF0Q1JSQittQSthQlE9PQo=";

    #[cfg(unix)]
    #[test]
    fn unpacks_a_release_archive_with_its_modes() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("tachyon-engine-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("e.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(
                std::fs::File::create(&archive).unwrap(),
                flate2::Compression::fast(),
            );
            let mut b = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            h.set_size(3);
            h.set_mode(0o755);
            h.set_cksum();
            b.append_data(&mut h, "tachyon-0.1.0-t/bin/tachyon-cli", &b"#!\n"[..])
                .unwrap();
            b.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.join("out");
        unpack(&archive, &out).unwrap();
        let bin = bin_in(&out.join("tachyon-0.1.0-t"));
        assert_eq!(
            std::fs::metadata(&bin).unwrap().permissions().mode() & 0o777,
            0o755
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn checks_a_tauri_signature() {
        assert_eq!(
            verify(b"tachyon engine signature fixture\n", TEST_SIG, TEST_KEY),
            Ok(())
        );
        assert!(verify(b"tachyon engine signature fixturE\n", TEST_SIG, TEST_KEY).is_err());
        assert!(verify(b"data", "not base64!", TEST_KEY).is_err());
    }
}
