//! The phone app: a client of a tachyon server that a desktop app shares on
//! the network. It finds servers over mDNS, pairs with the share token, keeps
//! the link in the app's private storage and passes chat and status requests
//! on with the token. The token never reaches the page: the webview asks for
//! "the linked server" and this side adds the credentials. A model on the
//! phone itself is `local`. Command names carry a `phone_` prefix because `tauri::command`
//! exports one macro per name for the whole crate, and the desktop commands
//! (`chat_send`, ...) live in the same crate.

#![cfg_attr(desktop, allow(dead_code))]

use crate::chat::{self, Event};
use crate::{config, share};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::State;
use tauri::ipc::Channel;

type Res<T> = Result<T, String>;

/// The server this phone is paired with.
#[derive(Clone, Serialize, Deserialize)]
struct Link {
    name: String,
    base: String,
    token: String,
}

#[derive(Clone, Serialize)]
pub struct LinkView {
    name: String,
    base: String,
}

pub struct Phone {
    path: PathBuf,
    link: Mutex<Option<Link>>,
    chats: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    http: reqwest::Client,
}

impl Phone {
    pub fn load(path: PathBuf) -> Self {
        let link = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .expect("http client");
        Self {
            path,
            link: Mutex::new(link),
            chats: Mutex::new(HashMap::new()),
            http,
        }
    }

    fn link(&self) -> Res<Link> {
        self.link
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| "Not connected to a server.".to_string())
    }

    fn save(&self, link: Option<Link>) -> Res<()> {
        match &link {
            Some(l) => config::write_private(&self.path, &serde_json::to_vec(l).unwrap())
                .map_err(|e| format!("cannot save the link: {e}"))?,
            None => {
                let _ = std::fs::remove_file(&self.path);
            }
        }
        *self.link.lock().unwrap() = link;
        Ok(())
    }
}

/// `scheme://host:port` of what a person typed or scanned: a bare address, a
/// base URL with `/v1`, a link with a fragment.
pub fn base_of(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let full = if raw.contains("://") {
        raw.to_string()
    } else {
        format!("http://{raw}")
    };
    let url = reqwest::Url::parse(&full).ok()?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none_or(str::is_empty) {
        return None;
    }
    Some(url.origin().ascii_serialization())
}

fn message_of(body: &[u8], fallback: String) -> String {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(String::from))
        .unwrap_or(fallback)
}

/// Android 17 and later let an app reach the local network (the computer's LAN
/// address, mDNS) only with the "Local network" permission; without it the
/// sockets time out as if the computer were away. True when that permission is
/// the likely reason a LAN call failed.
fn lan_blocked() -> bool {
    #[cfg(target_os = "android")]
    {
        crate::device::call("setupState", serde_json::Value::Null)
            .map(|s| s["localNetwork"] == false)
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "android"))]
    false
}

const LAN_DENIED: &str = "Android is blocking the local network for this app. Allow \"Local network\" in Setup (menu, Setup), then try again.";

/// Whether `base` is an address on the phone's own network, where that permission applies.
fn is_lan(base: &str) -> bool {
    let Some(host) = reqwest::Url::parse(base)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
    else {
        return false;
    };
    match host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => ip.is_private() || ip.is_link_local(),
        Ok(std::net::IpAddr::V6(ip)) => ip.is_unique_local() || ip.is_unicast_link_local(),
        Err(_) => host.ends_with(".local"),
    }
}

/// Asks the server for its model id with the token; this is also the check
/// that an address and a token belong together.
async fn check(http: &reqwest::Client, base: &str, token: &str) -> Res<String> {
    let resp = http
        .get(format!("{base}/v1/models"))
        .bearer_auth(token)
        .send()
        .await
        .map_err(|e| format!("Cannot reach {base}: {}", e.without_url()))?;
    let status = resp.status();
    let body = resp.bytes().await.unwrap_or_default();
    if status == reqwest::StatusCode::UNAUTHORIZED {
        return Err(
            "The server refused the token. Use the current token of the sharing app.".into(),
        );
    }
    if !status.is_success() {
        return Err(message_of(&body, format!("The server answered {status}.")));
    }
    serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v["data"][0]["id"].as_str().map(String::from))
        .ok_or_else(|| {
            "That address answers, but it does not look like a tachyon server.".to_string()
        })
}

#[tauri::command]
pub async fn phone_link(phone: State<'_, Phone>) -> Res<Option<LinkView>> {
    Ok(phone.link.lock().unwrap().as_ref().map(|l| LinkView {
        name: l.name.clone(),
        base: l.base.clone(),
    }))
}

/// Pairs with a server: the address and token must work together before they
/// are kept.
#[tauri::command]
pub async fn phone_connect(
    phone: State<'_, Phone>,
    url: String,
    token: String,
    name: Option<String>,
) -> Res<LinkView> {
    let base =
        base_of(&url).ok_or("Enter the address of the computer, for example 192.168.1.20:9001.")?;
    let token = token.trim().to_string();
    if token.is_empty() {
        return Err("Enter the token shown by the sharing app.".into());
    }
    if let Err(e) = check(&phone.http, &base, &token).await {
        // Only a failure to reach the address can be the permission: a refused
        // token or a wrong server means the packets arrived.
        if e.starts_with("Cannot reach")
            && is_lan(&base)
            && tokio::task::spawn_blocking(lan_blocked)
                .await
                .unwrap_or(false)
        {
            return Err(LAN_DENIED.into());
        }
        return Err(e);
    }
    let name = name
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| base.split("://").nth(1).unwrap_or(&base).to_string());
    phone.save(Some(Link {
        name: name.clone(),
        base: base.clone(),
        token,
    }))?;
    Ok(LinkView { name, base })
}

#[tauri::command]
pub async fn phone_forget(phone: State<'_, Phone>) -> Res<()> {
    phone.save(None)
}

#[derive(Serialize)]
pub struct Seen {
    name: String,
    base: String,
    model: String,
}

/// Tachyon servers announced on the network.
#[tauri::command]
pub async fn phone_find() -> Res<Vec<Seen>> {
    let found =
        tauri::async_runtime::spawn_blocking(|| share::discover(Duration::from_millis(2500), None))
            .await
            .map_err(|e| e.to_string())??;
    // mDNS finds nothing, without an error, when Android drops its packets.
    if found.is_empty()
        && tokio::task::spawn_blocking(lan_blocked)
            .await
            .unwrap_or(false)
    {
        return Err(LAN_DENIED.into());
    }
    Ok(found
        .into_iter()
        .filter_map(|f| {
            Some(Seen {
                base: base_of(&f.url)?,
                name: f.name,
                model: f.model,
            })
        })
        .collect())
}

#[derive(Serialize)]
pub struct Reply {
    status: u16,
    body: String,
}

/// Status pages of the linked server. Only these paths are passed on.
#[tauri::command]
pub async fn phone_get(phone: State<'_, Phone>, path: String) -> Res<Reply> {
    if !matches!(
        path.as_str(),
        "/health" | "/ready" | "/metrics" | "/v1/models"
    ) {
        return Err(format!("{path} is not a status page."));
    }
    let link = phone.link()?;
    let resp = phone
        .http
        .get(format!("{}{path}", link.base))
        .bearer_auth(&link.token)
        .timeout(Duration::from_secs(4))
        .send()
        .await
        .map_err(|e| format!("Cannot reach {}: {}", link.base, e.without_url()))?;
    Ok(Reply {
        status: resp.status().as_u16(),
        body: resp.text().await.unwrap_or_default(),
    })
}

#[derive(Deserialize)]
pub struct ChatReq {
    id: u64,
    model: Option<String>,
    messages: Vec<serde_json::Value>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    /// `none`, `low`, `medium` or `high`; empty keeps the server default.
    reasoning: Option<String>,
}

#[tauri::command]
pub async fn phone_chat(
    phone: State<'_, Phone>,
    req: ChatReq,
    on_event: Channel<Event>,
) -> Res<()> {
    let cancel = Arc::new(AtomicBool::new(false));
    phone.chats.lock().unwrap().insert(req.id, cancel.clone());
    let send = |e: Event| {
        let _ = on_event.send(e);
    };
    let out = async {
        let link = phone.link()?;
        let model = match req.model.as_deref().filter(|m| !m.is_empty()) {
            Some(m) => m.to_string(),
            None => check(&phone.http, &link.base, &link.token).await?,
        };
        let mut body = serde_json::json!({ "model": model, "messages": req.messages });
        if let Some(t) = req.temperature {
            body["temperature"] = t.into();
        }
        if let Some(m) = req.max_tokens.filter(|m| *m > 0) {
            body["max_tokens"] = m.into();
        }
        if let Some(r) = req.reasoning.as_deref().filter(|r| !r.is_empty()) {
            body["reasoning_effort"] = r.into();
        }
        let t0 = Instant::now();
        let progress = crate::work::Progress::begin(format!("Answering on {}", link.name), false);
        let stats = chat::stream(&link.base, &link.token, "phone", body, &cancel, |c, r| {
            progress.token();
            send(Event::Delta {
                content: c.into(),
                reasoning: r.into(),
            })
        })
        .await?;
        drop(progress);
        send(Event::Done {
            tokens: Some(stats.tokens()),
            ms: t0.elapsed().as_millis() as u64,
            ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
            tps: stats.decode_tps(),
        });
        Ok::<(), String>(())
    }
    .await;
    phone.chats.lock().unwrap().remove(&req.id);
    if let Err(message) = out {
        send(Event::Error { message });
    }
    Ok(())
}

/// `/agent/...` on the linked computer, with the token: the Agent tab, which
/// runs a coding agent there. `body` goes as JSON with a `POST`; `GET` has
/// none. Returns the answer's JSON, or its error message.
#[tauri::command]
pub async fn phone_agent(
    phone: State<'_, Phone>,
    method: String,
    path: String,
    body: Option<serde_json::Value>,
) -> Res<serde_json::Value> {
    if !path.starts_with("/agent/") {
        return Err(format!("{path} is not an agent request."));
    }
    let link = phone.link()?;
    // Opening may wait for the model to load; reading events waits for one.
    let wait = match path.split('?').next() {
        Some("/agent/open") => 20 * 60,
        Some("/agent/events") => 45,
        _ => 90,
    };
    let url = format!("{}{path}", link.base);
    let req = match method.as_str() {
        "GET" => phone.http.get(url),
        "POST" => phone
            .http
            .post(url)
            .json(&body.unwrap_or_else(|| serde_json::json!({}))),
        m => return Err(format!("{m} is not an agent request.")),
    };
    let resp = req
        .bearer_auth(&link.token)
        .timeout(Duration::from_secs(wait))
        .send()
        .await
        .map_err(|e| format!("Cannot reach {}: {}", link.name, e.without_url()))?;
    let status = resp.status();
    let v: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if status.is_success() {
        Ok(v)
    } else {
        Err(v["error"]["message"]
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| format!("{} answered {status}.", link.name)))
    }
}

#[tauri::command]
pub async fn phone_stop(
    phone: State<'_, Phone>,
    local: State<'_, crate::local::Local>,
    id: u64,
) -> Res<()> {
    if let Some(c) = phone.chats.lock().unwrap().get(&id) {
        c.store(true, Ordering::Relaxed);
    }
    local.stop(id);
    Ok(())
}

#[cfg(mobile)]
pub fn run() {
    use tauri::Manager;
    // The plugins go on the builder, not into `setup`: their Kotlin side is
    // registered before the first page load, so the webview's navigation hook
    // never waits on a plugin that is still being added.
    let builder = tauri::Builder::default().plugin(tauri_plugin_barcode_scanner::init());
    #[cfg(target_os = "android")]
    let builder = builder
        .plugin(crate::work::init())
        .plugin(crate::device::init());
    builder
        .setup(|app| {
            let handle = app.handle().clone();
            crate::work::on_stop(move || {
                if let Some(phone) = handle.try_state::<Phone>() {
                    for cancel in phone.chats.lock().unwrap().values() {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                if let Some(local) = handle.try_state::<crate::local::Local>() {
                    local.stop_all();
                }
            });
            let config = app.path().app_config_dir()?;
            app.manage(Phone::load(config.join("phone.json")));
            #[cfg(feature = "ondevice")]
            tachyon_ggml::set_kernel_cache(&app.path().app_cache_dir()?.join("opencl"));
            let models = app.path().app_data_dir()?.join("models");
            let local = crate::local::Local::new(models, app.path().download_dir().ok(), &config);
            let cloud = crate::cloud::Cloud::new(&config, crate::cloud::system_keys(&config));
            local.set_cloud(cloud.clone());
            tauri::async_runtime::spawn({
                let cloud = cloud.clone();
                async move { cloud.heal().await }
            });
            let device = phone_device(cloud.clone());
            app.manage(cloud);
            let agents = crate::phone_agent::Agents::new(
                std::sync::Arc::new(crate::phone_agent::PhoneModel(local.clone())),
                device.clone(),
                app.path().app_data_dir()?.join("workspace"),
            );
            #[cfg(target_os = "android")]
            tauri::async_runtime::spawn(crate::pet::run(agents.clone(), device));
            app.manage(agents);
            app.manage(local);
            let voices =
                crate::voice::Voices::new(app.path().app_data_dir()?.join("voice"), &config);
            // Tachy's bubble runs the voices in Kotlin (`TachyVoice.kt`): it gets their files.
            #[cfg(target_os = "android")]
            voices.on_change(|engine| {
                std::thread::spawn(move || {
                    if let Err(e) = crate::device::call("voiceSet", engine) {
                        eprintln!("tachy voice: {e}");
                    }
                });
            });
            app.manage(voices);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            phone_link,
            phone_connect,
            phone_forget,
            phone_find,
            phone_get,
            phone_chat,
            phone_agent,
            phone_stop,
            crate::local::phone_local_state,
            crate::local::phone_local_backend,
            crate::local::phone_local_context,
            crate::local::phone_local_download,
            crate::local::phone_local_cancel,
            crate::local::phone_local_delete,
            crate::local::phone_local_use,
            crate::local::phone_local_add,
            crate::local::phone_hub_search,
            crate::local::phone_hub_files,
            crate::local::phone_local_chat,
            crate::phone_agent::phone_local_agent,
            crate::pet::phone_pet,
            crate::device::phone_setup,
            crate::device::phone_dictate,
            crate::voice::voice_sample,
            crate::voice::voice_state,
            crate::voice::voice_download,
            crate::voice::voice_cancel,
            crate::voice::voice_delete,
            crate::voice::voice_use,
            crate::cloud::cloud_state,
            crate::cloud::cloud_key,
            crate::cloud::cloud_server,
            crate::cloud::cloud_remove,
            crate::cloud::cloud_list,
            crate::cloud::cloud_pick,
            crate::cloud::cloud_talk_set,
            crate::cloud::cloud_talk_key,
            crate::cloud::cloud_screen_set
        ])
        .run(tauri::generate_context!())
        .expect("failed to run the app");
}

/// The plugin's commands, and `screenLook`: the screenshot the accessibility
/// service takes, as the model chosen to look sees it ([`crate::look`]).
fn phone_device(cloud: crate::cloud::Cloud) -> crate::phone_agent::Device {
    std::sync::Arc::new(move |cmd: &str, a: serde_json::Value| {
        if cmd != "screenLook" {
            return crate::device::call(cmd, a);
        }
        use base64::Engine as _;
        let model = crate::look::eyes(&cloud)?;
        let v = crate::device::call("screenShot", serde_json::Value::Null)?;
        let jpeg = base64::engine::general_purpose::STANDARD
            .decode(v["jpeg"].as_str().unwrap_or_default())
            .map_err(|e| format!("The screenshot came back broken: {e}"))?;
        let shot = crate::look::Shot {
            jpeg,
            width: v["width"].as_u64().unwrap_or(0) as u32,
            height: v["height"].as_u64().unwrap_or(0) as u32,
            what: v["what"]
                .as_str()
                .unwrap_or("the phone's screen")
                .to_string(),
        };
        let question = a["question"].as_str().unwrap_or_default();
        // The agent calls its device on a blocking thread of the runtime: it may wait here.
        let seen =
            tauri::async_runtime::block_on(crate::look::ask(&cloud, &model, shot, question))?;
        Ok(serde_json::json!({ "screen": seen }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// The permission message is for addresses on the phone's network only: a
    /// public server failing is not Android's doing.
    #[test]
    fn only_local_addresses_are_blamed_on_the_permission() {
        for lan in [
            "http://192.168.1.20:9001",
            "http://10.0.2.2:9001",
            "http://172.20.10.2:9001",
            "http://169.254.3.4:9001",
            "http://mac.local:9001",
            "http://[fd00::5]:9001",
            "http://[fe80::1]:9001",
        ] {
            assert!(is_lan(lan), "{lan}");
        }
        for far in [
            "http://8.8.8.8:9001",
            "http://example.com:9001",
            "http://127.0.0.1:9001",
            "http://[2001:db8::1]:9001",
        ] {
            assert!(!is_lan(far), "{far}");
        }
    }

    #[test]
    fn addresses_reduce_to_an_origin() {
        assert_eq!(
            base_of("192.168.1.20:9001").as_deref(),
            Some("http://192.168.1.20:9001")
        );
        assert_eq!(
            base_of("http://mac.local:9001/v1/").as_deref(),
            Some("http://mac.local:9001")
        );
        assert_eq!(
            base_of(" http://10.0.2.2:9001/#token=abc ").as_deref(),
            Some("http://10.0.2.2:9001")
        );
        assert_eq!(
            base_of("https://x.example/v1").as_deref(),
            Some("https://x.example")
        );
        assert_eq!(base_of("mac.local").as_deref(), Some("http://mac.local"));
        assert_eq!(base_of(""), None);
        assert_eq!(base_of("ftp://host"), None);
        assert_eq!(base_of("http://"), None);
    }

    /// One answer per connection, whatever is asked.
    fn stub(status: &str, body: &str) -> String {
        let answer = format!(
            "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let mut b = [0u8; 2048];
                let _ = s.read(&mut b);
                let _ = s.write_all(answer.as_bytes());
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn check_tells_a_bad_token_from_a_wrong_server() {
        let http = reqwest::Client::new();
        let ok = stub("200 OK", r#"{"data":[{"id":"qwen4-35b"}]}"#);
        assert_eq!(check(&http, &ok, "t").await.unwrap(), "qwen4-35b");
        let denied = stub("401 Unauthorized", "{}");
        assert!(
            check(&http, &denied, "t")
                .await
                .unwrap_err()
                .contains("refused the token")
        );
        let down = stub(
            "502 Bad Gateway",
            r#"{"error":{"message":"The tachyon server is not running."}}"#,
        );
        assert_eq!(
            check(&http, &down, "t").await.unwrap_err(),
            "The tachyon server is not running."
        );
        let other = stub("200 OK", "hi");
        assert!(
            check(&http, &other, "t")
                .await
                .unwrap_err()
                .contains("does not look like")
        );
        assert!(
            check(&http, "http://127.0.0.1:1", "t")
                .await
                .unwrap_err()
                .starts_with("Cannot reach")
        );
    }

    #[test]
    fn the_link_survives_a_restart_and_forgetting_removes_it() {
        let dir = std::env::temp_dir().join(format!("tachyon-phone-{}", std::process::id()));
        let path = dir.join("phone.json");
        let phone = Phone::load(path.clone());
        assert!(phone.link().is_err());
        phone
            .save(Some(Link {
                name: "mac".into(),
                base: "http://10.0.0.2:9001".into(),
                token: "t".into(),
            }))
            .unwrap();
        assert_eq!(
            Phone::load(path.clone()).link().unwrap().base,
            "http://10.0.0.2:9001"
        );
        phone.save(None).unwrap();
        assert!(Phone::load(path).link().is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
