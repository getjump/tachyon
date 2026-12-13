//! The phone's built-in agent ([`crate::phone_agent`]) on the computer: it
//! answers with a cloud model (BYOK) or the Tachyon server's model, works on
//! files in the folder the Agent page names, and, for Tachy, sees and uses
//! the Mac's screen ([`crate::mac_screen`]). It runs in the app, not as a
//! child process, so a cloud key never leaves the app.
//!
//! The Agent page, Tachy and the network share reach the app's ACP agents
//! and this one through the functions here: a session key above
//! [`COMPUTER_KEYS`] is one of this agent's, any other one of
//! [`crate::acp_host::Host`].

use crate::acp_host::Host;
use crate::chat::Event;
use crate::phone_agent::{Agents, COMPUTER_KEYS, Device, Model, Place, Sink, Usage};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Manager};

type Res<T> = Result<T, String>;

/// Its id among the Agent page's agents.
pub const ID: &str = "tachyon-builtin";
/// The model choice for the Tachyon server's model.
const SERVER: &str = "server";

/// The agent, as the app keeps it.
pub fn agents(app: &AppHandle, config: &Path, data: &Path) -> Agents {
    let model = Arc::new(DeskModel::new(app.clone(), config.join("agent-model.json")));
    app.manage(Next(model.clone()));
    Agents::new_on(
        Place::Computer,
        model,
        screen(app.clone()),
        data.join("agent"),
    )
}

/// What the next session starts with, kept beside the model choice.
struct Next(Arc<DeskModel>);

/// The choices of a session not open yet, as the Agent page and Tachy show
/// them before the first message: the model, which every session of this
/// agent shares, and the level the next one starts thinking at (the one
/// picked last).
pub fn choices(app: &AppHandle) -> Value {
    let level = app.state::<Next>().0.thinking.lock().unwrap().clone();
    app.state::<Agents>().choices(&level)
}

/// Sets one of [`choices`]; the choices after it.
pub fn choose(app: &AppHandle, option: &str, value: &str) -> Res<Value> {
    match option {
        "model" => app.state::<Agents>().choose(value)?,
        "thinking" => app.state::<Next>().0.think(value)?,
        o => return Err(format!("The Tachyon agent has no option {o}.")),
    }
    Ok(choices(app))
}

#[tauri::command]
pub async fn builtin_choices(app: AppHandle) -> Res<Value> {
    Ok(choices(&app))
}

#[tauri::command]
pub async fn builtin_choose(app: AppHandle, option: String, value: String) -> Res<Value> {
    choose(&app, &option, &value)
}

/// Its entry on the Agent page and in Tachy's choice of agent; the model is
/// a choice of its sessions.
pub fn kind() -> Value {
    json!({ "id": ID, "name": "Tachyon agent" })
}

fn ours(key: u32) -> bool {
    key > COMPUTER_KEYS
}

/// Opens a session of this agent: `pet` for Tachy, with the screen.
pub async fn open(app: &AppHandle, cwd: Option<&str>, pet: bool) -> Res<Value> {
    let thinking = app.state::<Next>().0.thinking.lock().unwrap().clone();
    app.state::<Agents>()
        .open(&json!({ "cwd": cwd, "pet": pet, "now": now(), "thinking": thinking }))
        .await
}

pub async fn wait(app: &AppHandle, key: u32, after: u64, limit: Duration) -> Res<Value> {
    if ours(key) {
        app.state::<Agents>().events(key, after, limit).await
    } else {
        app.state::<Host>().wait(key, after, limit).await
    }
}

/// Every open session, both kinds, the newest first.
pub fn list(app: &AppHandle) -> Vec<Value> {
    let mut all: Vec<Value> = app.state::<Host>().list();
    if let Some(a) = app.state::<Agents>().list().as_array() {
        all.extend(a.iter().cloned());
    }
    all.sort_by_key(|m| {
        std::cmp::Reverse((
            m["started"].as_u64().unwrap_or(0),
            m["key"].as_u64().unwrap_or(0),
        ))
    });
    all
}

pub fn prompt(app: &AppHandle, key: u32, text: &str) -> Res<()> {
    prompt_with(app, key, text, false)
}

/// A prompt whose text came from something other than the user typing in
/// Tachyon: a voice request (`tachy_ask`). In that turn an `open_app` or a
/// `screen_type` asks again even if the user allowed the tool before.
pub fn prompt_untrusted(app: &AppHandle, key: u32, text: &str) -> Res<()> {
    prompt_with(app, key, text, true)
}

fn prompt_with(app: &AppHandle, key: u32, text: &str, untrusted: bool) -> Res<()> {
    if ours(key) {
        if untrusted {
            app.state::<Agents>().prompt_untrusted(key, text)
        } else {
            app.state::<Agents>().prompt(key, text)
        }
    } else {
        // An ACP agent asks for its own permissions; the flag cannot reach it.
        app.state::<Host>().prompt(key, text)
    }
}

/// `option` None declines.
pub fn answer(app: &AppHandle, key: u32, id: &Value, option: Option<&str>) -> Res<()> {
    if ours(key) {
        app.state::<Agents>()
            .answer(key, id, option.unwrap_or("reject_once"))
    } else {
        app.state::<Host>().answer(key, id, option)
    }
}

pub fn cancel(app: &AppHandle, key: u32) -> Res<()> {
    if ours(key) {
        app.state::<Agents>().cancel(key)
    } else {
        app.state::<Host>().cancel(key)
    }
}

/// The session's config options after the change. Blocks on an ACP agent.
pub fn set_option(app: &AppHandle, key: u32, option: &str, value: &str) -> Res<Value> {
    if ours(key) {
        let out = app.state::<Agents>().option(key, option, value)?;
        if option == "thinking" {
            app.state::<Next>().0.think(value)?;
        }
        Ok(out)
    } else {
        app.state::<Host>().set_option(key, option, value)
    }
}

pub fn close(app: &AppHandle, key: u32) {
    if ours(key) {
        let _ = app.state::<Agents>().close(key);
    } else {
        app.state::<Host>().close(key);
    }
}

/// The local time, as the agent's prompt gives it.
fn now() -> String {
    #[cfg(unix)]
    // SAFETY: `tm` and `buf` are local; strftime writes at most `buf.len()`.
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return String::new();
        }
        let mut buf = [0u8; 64];
        let n = libc::strftime(
            buf.as_mut_ptr().cast(),
            buf.len(),
            c"%Y-%m-%d %H:%M %Z".as_ptr(),
            &tm,
        );
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
    #[cfg(not(unix))]
    String::new()
}

/// The screen tools, as `mac-mcp` serves them to other agents.
fn screen(app: AppHandle) -> Device {
    Arc::new(move |cmd: &str, a: Value| -> Res<Value> {
        use crate::mac_screen as m;
        let element = a["element"].as_u64().map(|n| n as usize);
        let text = |k: &str| a[k].as_str().unwrap_or_default().to_string();
        let done = match (cmd, a["action"].as_str().unwrap_or_default()) {
            ("screen", _) => return Ok(json!({ "screen": m::read()? })),
            // A blocking thread of the runtime (the agent's `spawn_blocking`): it may wait here.
            ("screenLook", _) => {
                let cloud = app.state::<crate::cloud::Cloud>().inner().clone();
                let seen = tauri::async_runtime::block_on(m::look(
                    &cloud,
                    &text("question"),
                    &text("part"),
                ))?;
                return Ok(json!({ "screen": seen }));
            }
            ("screenAct", "click" | "tap") => {
                m::click(element.ok_or("Which element? Give its number.")?)
            }
            ("screenAct", "type") => {
                if !app.state::<crate::app::App>().store.get().screen_control {
                    return Err(m::SCREEN_CONTROL_OFF.into());
                }
                m::type_text(
                    element,
                    &text("text"),
                    a["enter"].as_bool().unwrap_or(false),
                )
            }
            ("screenAct", "scroll") => m::scroll(&text("direction"), element),
            ("screenAct", "key") => m::key(&text("key")),
            ("screenAct", "open_app") => {
                if !app.state::<crate::app::App>().store.get().screen_control {
                    return Err(m::SCREEN_CONTROL_OFF.into());
                }
                m::open_app(&text("name"))
            }
            (c, a) => Err(format!("The computer cannot {c} {a}.")),
        }?;
        // Each action answers with the screen after it already.
        Ok(json!({ "screen": done }))
    })
}

/// The models the agent answers with: the picked cloud models and the
/// Tachyon server's. The choice is kept in `path`, with the thinking level
/// the next session starts at.
struct DeskModel {
    app: AppHandle,
    path: PathBuf,
    chosen: Mutex<String>,
    thinking: Mutex<String>,
    running: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>>,
}

impl DeskModel {
    fn new(app: AppHandle, path: PathBuf) -> Self {
        let kept = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .unwrap_or_default();
        let text = |k: &str| kept[k].as_str().unwrap_or_default().to_string();
        Self {
            app,
            path,
            chosen: Mutex::new(text("model")),
            thinking: Mutex::new(text("thinking")),
            running: Arc::default(),
        }
    }

    fn keep(&self) -> Res<()> {
        let model = self.chosen.lock().unwrap().clone();
        let thinking = self.thinking.lock().unwrap().clone();
        std::fs::write(
            &self.path,
            json!({ "model": model, "thinking": thinking }).to_string(),
        )
        .map_err(|e| format!("cannot keep the agent's choices: {e}"))
    }

    fn think(&self, level: &str) -> Res<()> {
        let level = crate::phone_agent::level(Some(level))
            .ok_or_else(|| format!("Thinking has no level {level}."))?;
        *self.thinking.lock().unwrap() = level.to_string();
        self.keep()
    }

    fn cloud(&self) -> crate::cloud::Cloud {
        self.app.state::<crate::cloud::Cloud>().inner().clone()
    }

    fn server_name(&self) -> String {
        let state = self.app.state::<crate::app::App>();
        let id = state.server.view().model_id;
        let id = if id.is_empty() {
            crate::settings::model_id(&state.store.get().profile())
        } else {
            id
        };
        format!("{id} (Tachyon server)")
    }
}

impl Model for DeskModel {
    fn answer(
        &self,
        id: u64,
        messages: Vec<Value>,
        thinking: &str,
        send: Sink,
    ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>> {
        let model = self.current();
        let app = self.app.clone();
        let cloud = self.cloud();
        let thinking = thinking.to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        self.running.lock().unwrap().insert(id, cancel.clone());
        let running = self.running.clone();
        Box::pin(async move {
            let delta = |c: &str, r: &str| {
                send(Event::Delta {
                    content: c.into(),
                    reasoning: r.into(),
                })
            };
            let out = if crate::cloud::is_cloud(&model) {
                let ask = crate::cloud::Ask {
                    messages,
                    thinking,
                    max_tokens: None,
                    temperature: None,
                };
                cloud
                    .answer(&model, ask, &cancel, delta)
                    .await
                    .map(|s| (s, cloud.context(&model).unwrap_or(0) as usize))
            } else {
                async {
                    let status = |t: &str| send(Event::Status { text: t.into() });
                    let (base, key, name) =
                        crate::chat::ensure_server(&app, &cancel, status).await?;
                    let mut body = json!({ "model": name, "messages": messages });
                    match thinking.as_str() {
                        "" => {}
                        "off" => body["reasoning_effort"] = "none".into(),
                        l => body["reasoning_effort"] = l.into(),
                    }
                    let s = crate::chat::stream(&base, &key, "agent", body, &cancel, delta).await?;
                    Ok((s, 0))
                }
                .await
            };
            running.lock().unwrap().remove(&id);
            let (s, context) = out?;
            let prompt = s.prompt_tokens.unwrap_or(0) as usize;
            Ok(Usage {
                prompt,
                read: prompt.saturating_sub(s.cached_tokens.unwrap_or(0) as usize),
                generated: s.tokens() as usize,
                context,
                finish: crate::local::finish(s.finish.as_deref()),
            })
        })
    }

    fn stop(&self, id: u64) {
        if let Some(c) = self.running.lock().unwrap().get(&id) {
            c.store(true, Ordering::SeqCst);
        }
    }

    fn missing(&self) -> Option<String> {
        None
    }

    fn name(&self) -> String {
        let current = self.current();
        self.models()
            .into_iter()
            .find(|(id, _)| *id == current)
            .map(|(_, name)| name)
            .unwrap_or(current)
    }

    fn models(&self) -> Vec<(String, String)> {
        let mut all = vec![(SERVER.to_string(), self.server_name())];
        all.extend(self.cloud().models());
        all
    }

    /// The chosen model while it is still picked, else the server's.
    fn current(&self) -> String {
        let chosen = self.chosen.lock().unwrap().clone();
        if crate::cloud::is_cloud(&chosen)
            && self.cloud().models().iter().any(|(id, _)| *id == chosen)
        {
            chosen
        } else {
            SERVER.into()
        }
    }

    fn choose(&self, id: &str) -> Res<()> {
        if !self.models().iter().any(|(m, _)| m == id) {
            return Err(format!("There is no model {id}."));
        }
        *self.chosen.lock().unwrap() = id.to_string();
        self.keep()
    }

    fn levels(&self) -> Vec<String> {
        let current = self.current();
        self.cloud()
            .levels(&current)
            .unwrap_or_else(|| crate::cloud::USUAL.map(String::from).to_vec())
    }
}
