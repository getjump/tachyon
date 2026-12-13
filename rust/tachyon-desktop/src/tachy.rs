//! Tachy on the computer: the phone's creature in a small transparent window
//! over every app (`ui/tachy.html`), talking to a coding agent the way the
//! Agent page does (an ACP session through `acp_host`) with the Mac's screen
//! as tools (`mac_mcp`), and with a voice (`voice_engine`): it can listen all
//! the time or while held, and reads its answers aloud sentence by sentence.

use crate::builtin_agent as agent;
use crate::voice::{Kind, Voices};
use crate::voice_engine::{Ear, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use tauri::ipc::Channel;
use tauri::{AppHandle, Emitter, Manager, State};

type Res<T> = Result<T, String>;

pub const LABEL: &str = "tachy";
/// The Model choice that opens Preferences, where cloud models are added.
const CLOUD: &str = "+cloud";
const SMALL: (f64, f64) = (112.0, 112.0);
const LARGE: (f64, f64) = (380.0, 600.0);
const SLEEP_AFTER: Duration = Duration::from_secs(180);
const DONE_FOR: Duration = Duration::from_millis(3600);
/// Said before the first message of a session, so the agent knows where it
/// is and that it is heard, not read.
const BRIEF: &str = "You are Tachy, a small helper that lives on the user's computer. Your answers are read aloud: keep them short and plain, without tables. The mac tools (screen_read, screen_click, screen_type, screen_key, screen_scroll, open_app) see and use the computer's screen: read the screen before you act on it, and say what you did. Answer in the language the user speaks.\n\nThe user says: ";
/// Words that stop the answer when said alone.
const STOP_WORDS: &[&str] = &["стоп", "хватит", "отмена", "stop", "cancel"];

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Prefs {
    /// Always listening (the microphone button).
    listening: bool,
    /// The microphone button was used: until then listening all the time
    /// is on whenever a listening voice is there.
    listening_chosen: bool,
    /// Answers are not read aloud.
    muted: bool,
    /// The agent to talk to, an id of `acp_kinds`.
    agent: Option<String>,
    hidden: bool,
}

#[derive(Default)]
struct Live {
    key: Option<u32>,
    items: Vec<Value>,
    answer: Option<usize>,
    tools: HashMap<String, usize>,
    ask: Option<usize>,
    busy: bool,
    working: bool,
    tool: String,
    options: Vec<Value>,
    open: bool,
    hearing: bool,
    held: bool,
    speaking: bool,
    level: f32,
    note: String,
    news: bool,
    last: Option<Instant>,
    done_at: Option<Instant>,
    /// Bytes of the current answer already sent to the voice.
    spoken: usize,
    shown_state: String,
    shown_at: Option<Instant>,
    next_id: u64,
}

impl Live {
    fn push(&mut self, mut item: Value) -> usize {
        self.next_id += 1;
        item["id"] = format!("i{}", self.next_id).into();
        self.items.push(item);
        // The window keeps the recent talk only.
        if self.items.len() > 80 {
            let cut = self.items.len() - 80;
            self.items.drain(..cut);
            let shift = |i: &mut Option<usize>| *i = i.and_then(|x| x.checked_sub(cut));
            shift(&mut self.answer);
            shift(&mut self.ask);
            self.tools.retain(|_, v| {
                if *v >= cut {
                    *v -= cut;
                    true
                } else {
                    false
                }
            });
        }
        self.items.len() - 1
    }

    /// Folds an event of the session into the talk.
    fn take(&mut self, e: &Value, say: &mut Vec<String>) {
        let u = &e["update"];
        match e["kind"].as_str().unwrap_or_default() {
            "opened" => {
                self.options = e["info"]["session"]["configOptions"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
            }
            "prompt" => {
                let t = e["text"].as_str().unwrap_or_default();
                let t = t.strip_prefix(BRIEF).unwrap_or(t);
                self.push(json!({ "kind": "user", "text": t }));
                self.busy = true;
                self.working = false;
                self.answer = None;
                self.spoken = 0;
                self.done_at = None;
            }
            "update" => match u["sessionUpdate"].as_str().unwrap_or_default() {
                "agent_message_chunk" => {
                    let chunk = u["content"]["text"].as_str().unwrap_or_default();
                    let i = match self.answer {
                        Some(i) => i,
                        None => {
                            self.spoken = 0;
                            let i =
                                self.push(json!({ "kind": "answer", "text": "", "done": false }));
                            self.answer = Some(i);
                            i
                        }
                    };
                    let mut t = self.items[i]["text"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    t.push_str(chunk);
                    self.items[i]["text"] = t.into();
                    self.working = false;
                }
                "tool_call" => {
                    let id = u["toolCallId"].as_str().unwrap_or_default().to_string();
                    let title = u["title"].as_str().unwrap_or("A tool").to_string();
                    let status = u["status"].as_str().unwrap_or("pending");
                    self.close_answer(say);
                    let i = self.push(json!({ "kind": "tool", "title": title, "status": status }));
                    self.tools.insert(id, i);
                    self.working = true;
                    self.tool = title;
                }
                "tool_call_update" => {
                    let id = u["toolCallId"].as_str().unwrap_or_default();
                    if let Some(&i) = self.tools.get(id) {
                        if let Some(s) = u["status"].as_str() {
                            self.items[i]["status"] = s.into();
                            if s == "completed" || s == "failed" {
                                self.working = false;
                            }
                        }
                        if let Some(t) = u["title"].as_str() {
                            self.items[i]["title"] = t.into();
                        }
                    }
                }
                "config_option_update" => {
                    if let Some(o) = u["configOptions"].as_array() {
                        self.options = o.clone();
                    }
                }
                _ => {}
            },
            "permission" => {
                let options: Vec<Value> = e["options"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|o| json!({ "id": o["optionId"], "name": o["name"], "kind": o["kind"] }))
                    .collect();
                let title = e["toolCall"]["title"]
                    .as_str()
                    .unwrap_or("A tool wants to run");
                let i = self.push(
                    json!({ "kind": "ask", "ask": e["id"], "title": title, "options": options }),
                );
                self.ask = Some(i);
            }
            "answered" => {
                if let Some(i) = self.ask.take() {
                    let title = self.items[i]["title"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    let what = if e["option"].is_null() {
                        "Declined"
                    } else {
                        "Answered"
                    };
                    let id = self.items[i]["id"].clone();
                    self.items[i] =
                        json!({ "id": id, "kind": "note", "text": format!("{what}: {title}") });
                }
            }
            "turn" => {
                self.close_answer(say);
                self.busy = false;
                self.working = false;
                self.ask = None;
                self.done_at = Some(Instant::now());
                self.last = self.done_at;
                if !self.open {
                    self.news = true;
                }
                if let Some(err) = e["error"].as_str() {
                    self.push(json!({ "kind": "note", "text": err }));
                }
            }
            // The Tachyon agent's own: what it does now (loading the model), and
            // what went wrong outside a turn.
            "status" => match e["text"].as_str().filter(|t| !t.is_empty()) {
                Some(t) => {
                    self.tool = t.to_string();
                    self.working = true;
                }
                None => self.working = false,
            },
            "note" if e["level"] == "err" => {
                self.push(json!({ "kind": "note", "text": e["text"] }));
            }
            "exit" => {
                self.busy = false;
                self.working = false;
                self.key = None;
                self.push(json!({ "kind": "note", "text": "The agent stopped; the next message starts it again." }));
            }
            _ => {}
        }
    }

    /// Ends the answer being written: what is left of it is read aloud.
    fn close_answer(&mut self, say: &mut Vec<String>) {
        if let Some(i) = self.answer.take() {
            self.items[i]["done"] = true.into();
            let text = self.items[i]["text"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            let rest = text.get(self.spoken..).unwrap_or_default().to_string();
            self.spoken = text.len();
            say.push(rest);
        }
    }

    /// Reads the whole sentences of the answer being written that are not
    /// read yet.
    fn read_along(&mut self, say: &mut Vec<String>) {
        let Some(i) = self.answer else { return };
        let text = self.items[i]["text"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        if let Some(end) = sentences_end(&text, self.spoken) {
            let part = text[self.spoken..end].to_string();
            self.spoken = end;
            say.push(part);
        }
    }
}

pub struct Inner {
    app: AppHandle,
    prefs_path: PathBuf,
    prefs: Mutex<Prefs>,
    live: Mutex<Live>,
    voice: OnceLock<Engine>,
    cwd: PathBuf,
    /// Dictation into the main window (`voice_dictate`): while set, what the
    /// microphone hears goes there, not to Tachy.
    dictation: Mutex<Option<Channel<Value>>>,
    /// A voice conversation runs in the panel (`tachy_talk`): it hears the
    /// user and says the answers itself, so Tachy's own ears and voice rest.
    talk: AtomicBool,
}

#[derive(Clone)]
pub struct Tachy(Arc<Inner>);

impl std::ops::Deref for Tachy {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.0
    }
}

struct Ears(Weak<Inner>);

impl Ears {
    fn with(&self, f: impl FnOnce(&Tachy)) {
        if let Some(i) = self.0.upgrade() {
            f(&Tachy(i));
        }
    }
}

impl Ear for Ears {
    fn level(&self, level: f32) {
        self.with(|t| {
            t.live.lock().unwrap().level = level;
            t.show_soon();
        });
    }
    fn hearing(&self, on: bool) {
        self.with(|t| {
            if let Some(d) = t.dictation.lock().unwrap().as_ref() {
                let _ = d.send(json!({ "hearing": on }));
            }
            {
                let mut l = t.live.lock().unwrap();
                l.hearing = on;
                l.last = Some(Instant::now());
            }
            if on {
                t.engine().hush();
            }
            t.show();
        });
    }
    fn heard(&self, text: String) {
        self.with(|t| {
            if let Some(d) = t.dictation.lock().unwrap().as_ref() {
                let _ = d.send(json!({ "text": text }));
                return;
            }
            if t.talk.load(Ordering::SeqCst) {
                return;
            }
            let t = t.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(e) = t.say(&text).await {
                    t.note(&e);
                }
            });
        });
    }
    fn speaking(&self, on: bool) {
        self.with(|t| {
            t.live.lock().unwrap().speaking = on;
            t.show();
        });
    }
    fn failed(&self, why: String) {
        self.with(|t| {
            if let Some(d) = t.dictation.lock().unwrap().take() {
                let _ = d.send(json!({ "error": why }));
            }
            t.note(&why)
        });
    }
    fn mouth(&self, level: f32) {
        self.with(|t| {
            let _ = t.app.emit_to(LABEL, "tachy-mouth", level);
        });
    }
    fn let_go(&self) {
        self.with(|t| {
            if let Some(d) = t.dictation.lock().unwrap().take() {
                let _ = d.send(json!({ "done": true }));
            }
        });
    }
}

/// Starts Tachy: its state, its voice and, unless hidden, its window.
pub fn start(app: &AppHandle, voices: &Voices) -> tauri::Result<()> {
    let config = app.path().app_config_dir()?;
    let data = app.path().app_data_dir()?;
    let prefs_path = config.join("tachy.json");
    let prefs: Prefs = std::fs::read(&prefs_path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let t = Tachy(Arc::new(Inner {
        app: app.clone(),
        prefs_path,
        prefs: Mutex::new(prefs.clone()),
        live: Mutex::new(Live::default()),
        voice: OnceLock::new(),
        cwd: data.join("tachy"),
        dictation: Mutex::new(None),
        talk: AtomicBool::new(false),
    }));
    let engine = Engine::new(Arc::new(Ears(Arc::downgrade(&t.0))));
    let _ = t.voice.set(engine.clone());
    let e = engine.clone();
    let tw = Arc::downgrade(&t.0);
    voices.on_change(move |config| {
        e.load(config);
        let Some(tw) = tw.upgrade().map(Tachy) else {
            return;
        };
        // A listening voice just downloaded (or there at start): Tachy
        // listens, unless the user said otherwise with the button.
        let default = {
            let p = tw.prefs.lock().unwrap();
            !p.listening_chosen && !p.listening && e.can_listen()
        };
        if default {
            tw.save(|p| p.listening = true);
            e.set_open(true);
        }
    });
    if prefs.listening {
        engine.set_open(true);
    }
    app.manage(t.clone());
    if !prefs.hidden {
        create(app)?;
    }
    tauri::async_runtime::spawn(tick(t));
    Ok(())
}

fn create(app: &AppHandle) -> tauri::Result<()> {
    if app.get_webview_window(LABEL).is_some() {
        return Ok(());
    }
    let (w, h) = SMALL;
    let mut b =
        tauri::WebviewWindowBuilder::new(app, LABEL, tauri::WebviewUrl::App("tachy.html".into()))
            .title("Tachy")
            .inner_size(w, h)
            .resizable(false)
            .decorations(false)
            .always_on_top(true)
            .skip_taskbar(true)
            .shadow(false)
            // Graphite over any desktop, as the panel floats over other apps.
            .theme(Some(tauri::Theme::Dark))
            .visible_on_all_workspaces(true);
    #[cfg(not(target_os = "linux"))]
    {
        b = b.transparent(true);
    }
    if let Ok(Some(m)) = app.primary_monitor() {
        let s = m.scale_factor();
        let size = m.size().to_logical::<f64>(s);
        b = b.position(size.width - w - 24.0, size.height - h - 96.0);
    }
    let _w = b.build()?;
    #[cfg(target_os = "macos")]
    float_apart(app, &_w);
    Ok(())
}

/// Keeps the panel out of the Window menu, the Dock's list of windows,
/// Mission Control and Cmd-`, so it floats over the desktop like a part of
/// it: `skip_taskbar` does nothing on macOS. AppKit wants the main thread.
#[cfg(target_os = "macos")]
fn float_apart(app: &AppHandle, w: &tauri::WebviewWindow) {
    use std::ffi::{c_char, c_void};
    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *const c_void;
        fn objc_msgSend();
    }
    // NSWindowCollectionBehavior bits.
    const MANAGED: u64 = 1 << 2;
    const TRANSIENT: u64 = 1 << 3;
    const STATIONARY: u64 = 1 << 4;
    const IN_CYCLE: u64 = 1 << 5;
    const IGNORES_CYCLE: u64 = 1 << 6;
    type Get = unsafe extern "C" fn(*mut c_void, *const c_void) -> u64;
    type Set = unsafe extern "C" fn(*mut c_void, *const c_void, u64);
    type SetFlag = unsafe extern "C" fn(*mut c_void, *const c_void, bool);
    let Ok(ns) = w.ns_window() else {
        return;
    };
    let ns = ns as usize;
    let _ = app.run_on_main_thread(move || unsafe {
        let ns = ns as *mut c_void;
        let send = objc_msgSend as unsafe extern "C" fn();
        let get = std::mem::transmute::<unsafe extern "C" fn(), Get>(send);
        let set = std::mem::transmute::<unsafe extern "C" fn(), Set>(send);
        let set_flag = std::mem::transmute::<unsafe extern "C" fn(), SetFlag>(send);
        let now = get(ns, sel_registerName(c"collectionBehavior".as_ptr()));
        let behavior = now & !(MANAGED | TRANSIENT | IN_CYCLE) | STATIONARY | IGNORES_CYCLE;
        set(
            ns,
            sel_registerName(c"setCollectionBehavior:".as_ptr()),
            behavior,
        );
        set_flag(
            ns,
            sel_registerName(c"setExcludedFromWindowsMenu:".as_ptr()),
            true,
        );
    });
}

/// Puts Tachy's window on the screen when it is hidden, without keeping
/// that as the choice.
fn reveal(app: &AppHandle) {
    match app.get_webview_window(LABEL) {
        Some(w) => {
            if !w.is_visible().unwrap_or(true) {
                let _ = w.show();
            }
        }
        None => {
            if let Err(e) = create(app) {
                eprintln!("tachy window: {e}");
            }
        }
    }
}

/// Shows Tachy's window, or hides it; the choice is kept.
pub fn toggle(app: &AppHandle) {
    let Some(t) = app.try_state::<Tachy>() else {
        return;
    };
    let hidden = match app.get_webview_window(LABEL) {
        Some(w) if w.is_visible().unwrap_or(false) => {
            let _ = w.hide();
            true
        }
        Some(w) => {
            let _ = w.show();
            false
        }
        None => {
            if let Err(e) = create(app) {
                eprintln!("tachy window: {e}");
            }
            false
        }
    };
    t.save(|p| p.hidden = hidden);
}

impl Tachy {
    fn engine(&self) -> &Engine {
        self.voice.get().expect("Tachy's voice starts with it")
    }

    fn save(&self, f: impl FnOnce(&mut Prefs)) {
        let mut p = self.prefs.lock().unwrap();
        f(&mut p);
        if let Some(dir) = self.prefs_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(
            &self.prefs_path,
            serde_json::to_vec_pretty(&*p).unwrap_or_default(),
        );
    }

    fn note(&self, text: &str) {
        self.live.lock().unwrap().note = text.to_string();
        self.show();
    }

    fn state(&self, l: &Live) -> &'static str {
        let now = Instant::now();
        if l.ask.is_some() {
            "asking"
        } else if l.hearing || l.held {
            "listening"
        } else if l.speaking {
            "speaking"
        } else if l.working {
            "working"
        } else if l.busy {
            "thinking"
        } else if l.done_at.is_some_and(|d| now - d < DONE_FOR) {
            "done"
        } else if l.last.is_none_or(|t| now - t > SLEEP_AFTER)
            && !self.prefs.lock().unwrap().listening
        {
            "sleeping"
        } else {
            "idle"
        }
    }

    fn view(&self) -> Value {
        let p = self.prefs.lock().unwrap().clone();
        let l = self.live.lock().unwrap();
        let state = self.state(&l);
        let status = if !l.note.is_empty() {
            l.note.clone()
        } else {
            match state {
                "asking" => "Needs your OK".into(),
                "listening" => "Listening".into(),
                "speaking" => "Speaking".into(),
                "working" => l.tool.clone(),
                "thinking" => "Thinking".into(),
                _ if p.listening => "Listening for you".into(),
                _ => String::new(),
            }
        };
        let agent = self.agent_choice(&l);
        let builtin = agent["value"] == agent::ID;
        // The Tachyon agent's model and thinking can be picked before the
        // first message opens its session.
        let session = if l.options.is_empty() && builtin {
            agent::choices(&self.app)
                .as_array()
                .cloned()
                .unwrap_or_default()
        } else {
            l.options.clone()
        };
        let mut options = vec![agent];
        options.extend(
            session
                .iter()
                .filter(|o| o["type"] == "select" || o["options"].is_array())
                .map(|o| {
                    let mut values: Vec<Value> = o["options"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|v| json!({ "value": v["value"], "name": v["name"] }))
                        .collect();
                    if builtin && o["id"] == "model" {
                        values.push(json!({ "value": CLOUD, "name": "Cloud models..." }));
                    }
                    json!({
                        "id": o["id"], "name": o["name"], "value": o["currentValue"],
                        "values": values,
                    })
                }),
        );
        options.extend(self.voice_choices());
        #[cfg(target_os = "macos")]
        options.extend(self.eyes_choice());
        json!({
            "state": state, "status": status, "open": l.open,
            "listening": p.listening, "muted": p.muted, "level": l.level,
            "heard": if l.hearing { "…" } else { "" },
            "items": l.items, "working": l.busy,
            // The agent is the first choice, not a name beside them.
            "choices": { "options": options },
            "news": l.news,
        })
    }

    fn agent_choice(&self, l: &Live) -> Value {
        let state = self.app.state::<crate::app::App>();
        let kinds = crate::app::acp_kinds(&state);
        let values: Vec<Value> = kinds["agents"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|a| json!({ "value": a["id"], "name": a["name"] }))
            .collect();
        let current = self.prefs.lock().unwrap().agent.clone().or_else(|| {
            values
                .first()
                .and_then(|v| v["value"].as_str().map(String::from))
        });
        let _ = l;
        json!({ "id": "agent", "name": "Agent", "value": current, "values": values })
    }

    /// The cloud model that sees the screen as a picture (`screen_look`).
    #[cfg(target_os = "macos")]
    fn eyes_choice(&self) -> Option<Value> {
        let cloud = self.app.try_state::<crate::cloud::Cloud>()?;
        let mut values = vec![json!({ "value": "", "name": "None" })];
        values.extend(
            cloud
                .screen_models()
                .into_iter()
                .map(|(id, name)| json!({ "value": id, "name": name })),
        );
        values.push(json!({ "value": CLOUD, "name": "Cloud models..." }));
        Some(
            json!({ "id": "screen-model", "name": "Eyes", "value": cloud.screen_model(), "values": values }),
        )
    }

    fn voice_choices(&self) -> Vec<Value> {
        let Some(voices) = self.app.try_state::<Voices>() else {
            return Vec::new();
        };
        let view = voices.view();
        let list = view["voices"].as_array().cloned().unwrap_or_default();
        let pick = |kind: &str, none: &str| {
            let mut values = vec![json!({ "value": "", "name": none })];
            let mut current = String::new();
            for v in list.iter().filter(|v| v["kind"] == kind) {
                let name = v["name"].as_str().unwrap_or_default();
                let label = if v["present"] == true {
                    name.to_string()
                } else {
                    format!(
                        "{name} · {} MB",
                        v["bytes"].as_u64().unwrap_or(0) / 1_000_000
                    )
                };
                values.push(json!({ "value": v["id"], "name": label }));
                if v["chosen"] == true {
                    current = v["id"].as_str().unwrap_or_default().to_string();
                }
            }
            (values, current)
        };
        let (listen, l) = pick("listen", "None");
        let (speak, s) = pick("speak", "System");
        vec![
            json!({ "id": "voice-listen", "name": "Ears", "value": l, "values": listen }),
            json!({ "id": "voice-speak", "name": "Voice", "value": s, "values": speak }),
        ]
    }

    fn show(&self) {
        let view = self.view();
        {
            let mut l = self.live.lock().unwrap();
            l.shown_state = view["state"].as_str().unwrap_or_default().to_string();
            l.shown_at = Some(Instant::now());
        }
        let _ = self.app.emit_to(LABEL, "tachy", view);
    }

    /// For the microphone's loudness, which changes a hundred times a second.
    fn show_soon(&self) {
        let due = self
            .live
            .lock()
            .unwrap()
            .shown_at
            .is_none_or(|t| t.elapsed() > Duration::from_millis(66));
        if due {
            self.show();
        }
    }

    /// Sends `text` to the agent, opening a session first if there is none.
    pub async fn say(&self, text: &str) -> Res<()> {
        self.say_in(text, false).await
    }

    /// Sends a request from a voice conversation: its turn asks before it
    /// opens an app or types on the word of content nobody typed.
    pub async fn say_untrusted(&self, text: &str) -> Res<()> {
        self.say_in(text, true).await
    }

    async fn say_in(&self, text: &str, untrusted: bool) -> Res<()> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(());
        }
        let plain: String = text
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if STOP_WORDS.contains(&plain.as_str()) {
            return self.stop();
        }
        self.engine().hush();
        {
            let mut l = self.live.lock().unwrap();
            l.note.clear();
            l.last = Some(Instant::now());
            if l.busy {
                drop(l);
                self.note("Still working on the last message: stop it first.");
                return Ok(());
            }
        }
        let alive = self.live.lock().unwrap().key.filter(|k| {
            agent::list(&self.app)
                .iter()
                .any(|s| s["key"] == *k && s["ended"] != true)
        });
        let (key, brief) = match alive {
            Some(k) => (k, false),
            None => {
                self.note("Waking up");
                let kind = self.agent_choice(&self.live.lock().unwrap())["value"]
                    .as_str()
                    .map(String::from)
                    .ok_or("No agent can run here: install omp or Claude Code's ACP adapter (Integrations page).")?;
                std::fs::create_dir_all(&self.cwd).map_err(|e| e.to_string())?;
                let cwd = self.cwd.display().to_string();
                let key = if kind == agent::ID {
                    // Its prompt is Tachy's own, with the screen tools in it.
                    let opened = agent::open(&self.app, Some(&cwd), true).await?;
                    opened["key"].as_u64().map(|k| k as u32)
                } else {
                    let opened = crate::app::acp_start_with(
                        &self.app,
                        &kind,
                        Some(cwd),
                        false,
                        // The screen tools exist on macOS only.
                        #[cfg(target_os = "macos")]
                        vec![crate::mac_mcp::acp_server(
                            &self
                                .app
                                .path()
                                .app_config_dir()
                                .map_err(|e| e.to_string())?,
                        )],
                        #[cfg(not(target_os = "macos"))]
                        Vec::new(),
                    )
                    .await?;
                    if let Some(c) = opened.confirm {
                        return Err(c);
                    }
                    opened.key
                };
                let key = key.ok_or("The agent did not start.")?;
                {
                    let mut l = self.live.lock().unwrap();
                    l.key = Some(key);
                    l.note.clear();
                }
                tauri::async_runtime::spawn(follow(self.clone(), key));
                (key, kind != agent::ID)
            }
        };
        let message = if brief {
            format!("{BRIEF}{text}")
        } else {
            text.to_string()
        };
        if untrusted {
            agent::prompt_untrusted(&self.app, key, &message)
        } else {
            agent::prompt(&self.app, key, &message)
        }
    }

    fn stop(&self) -> Res<()> {
        self.engine().hush();
        if let Some(k) = self.live.lock().unwrap().key {
            let _ = agent::cancel(&self.app, k);
        }
        Ok(())
    }

    fn read(&self, text: &str) {
        if self.prefs.lock().unwrap().muted || self.talk.load(Ordering::SeqCst) {
            return;
        }
        let clean = speakable(text);
        if !clean.trim().is_empty() {
            self.engine().say(&clean);
        }
    }
}

/// The end of the last whole sentence of `text` after byte `from`: a stop
/// followed by white space, or a line break, outside a code block.
fn sentences_end(text: &str, from: usize) -> Option<usize> {
    let tail = text.get(from..)?;
    let mut end = None;
    let mut fence = text[..from].matches("```").count() % 2 == 1;
    let mut chars = tail.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if tail[i..].starts_with("```") {
            fence = !fence;
            if !fence {
                end = Some(from + i + 3);
            }
            continue;
        }
        if fence {
            continue;
        }
        let next_space = chars.peek().is_some_and(|(_, n)| n.is_whitespace());
        if c == '\n' || (matches!(c, '.' | '!' | '?' | '…' | ';') && next_space) {
            end = Some(from + i + c.len_utf8());
        }
    }
    end
}

/// What of Markdown is worth saying: no code, links as their text, no URLs
/// and no markup characters.
fn speakable(text: &str) -> String {
    let mut out = String::new();
    let mut fence = false;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            fence = !fence;
            continue;
        }
        if fence {
            continue;
        }
        out.push_str(line);
    }
    // [text](url) -> text
    let mut s = String::new();
    let mut rest = out.as_str();
    while let Some(open) = rest.find('[') {
        let after = &rest[open..];
        match (after.find("]("), after.find(')')) {
            (Some(m), Some(c)) if m < c => {
                s.push_str(&rest[..open]);
                s.push_str(&after[1..m]);
                rest = &after[c + 1..];
            }
            _ => {
                s.push_str(&rest[..open + 1]);
                rest = &rest[open + 1..];
            }
        }
    }
    s.push_str(rest);
    s.split_whitespace()
        .filter(|w| !w.starts_with("http://") && !w.starts_with("https://"))
        .map(|w| {
            w.chars()
                .filter(|c| !matches!(c, '*' | '_' | '`' | '#' | '>' | '|' | '~'))
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Follows session `key` until it ends or Tachy moves on to another.
async fn follow(t: Tachy, key: u32) {
    let mut after = 0;
    loop {
        if t.live.lock().unwrap().key != Some(key) {
            return;
        }
        let r = match agent::wait(&t.app, key, after, Duration::from_secs(25)).await {
            Ok(r) => r,
            Err(_) => {
                let mut l = t.live.lock().unwrap();
                if l.key == Some(key) {
                    l.key = None;
                    l.busy = false;
                }
                drop(l);
                t.show();
                return;
            }
        };
        after = r["next"].as_u64().unwrap_or(after);
        let events = r["events"].as_array().cloned().unwrap_or_default();
        if !events.is_empty() {
            {
                let mut l = t.live.lock().unwrap();
                if l.key != Some(key) {
                    return;
                }
                let mut say = Vec::new();
                for e in &events {
                    l.take(e, &mut say);
                }
                l.read_along(&mut say);
                drop(l);
                for part in say {
                    t.read(&part);
                }
            }
            t.show();
        }
        if r["ended"] == true {
            let mut l = t.live.lock().unwrap();
            if l.key == Some(key) {
                l.key = None;
                l.busy = false;
            }
            return;
        }
        // Tokens come one by one: let a few gather before the next repaint.
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
}

/// Repaints when time alone changes the state (done, then idle, then asleep).
async fn tick(t: Tachy) {
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let changed = {
            let l = t.live.lock().unwrap();
            t.state(&l) != l.shown_state
        };
        if changed {
            t.show();
        }
    }
}

fn layout(app: &AppHandle, open: bool) -> Res<()> {
    let w = app
        .get_webview_window(LABEL)
        .ok_or("Tachy's window is closed.")?;
    let scale = w.scale_factor().map_err(|e| e.to_string())?;
    let pos = w
        .outer_position()
        .map_err(|e| e.to_string())?
        .to_logical::<f64>(scale);
    let size = w
        .outer_size()
        .map_err(|e| e.to_string())?
        .to_logical::<f64>(scale);
    let (nw, nh) = if open { LARGE } else { SMALL };
    // The creature stays where it is: the window grows up and to the left.
    let x = (pos.x + size.width - nw).max(0.0);
    let y = (pos.y + size.height - nh).max(0.0);
    set_frame(app, &w, x, y, nw, nh)?;
    if open {
        let _ = w.set_focus();
    }
    Ok(())
}

/// Moves and resizes in one step: two native calls let the creature jump a
/// frame between them. macOS sets the whole frame at once; elsewhere there
/// is no single call.
/// AppKit counts y up from the bottom of the primary screen, the window
/// position down from its top.
#[cfg(any(target_os = "macos", test))]
fn appkit_y(screen_h: f64, top: f64, height: f64) -> f64 {
    screen_h - (top + height)
}

#[cfg(target_os = "macos")]
fn set_frame(
    app: &AppHandle,
    w: &tauri::WebviewWindow,
    x: f64,
    y: f64,
    nw: f64,
    nh: f64,
) -> Res<()> {
    use std::ffi::{c_char, c_void};
    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *const c_void;
        fn objc_msgSend();
    }
    #[repr(C)]
    struct Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    }
    type SetFrame = unsafe extern "C" fn(*mut c_void, *const c_void, Rect, bool, bool);
    // AppKit's origin is the bottom left of the primary screen.
    let screen_h = app
        .primary_monitor()
        .ok()
        .flatten()
        .map(|m| m.size().to_logical::<f64>(m.scale_factor()).height)
        .ok_or("no screen")?;
    let ns = w.ns_window().map_err(|e| e.to_string())? as usize;
    let (tx, rx) = std::sync::mpsc::channel();
    app.run_on_main_thread(move || unsafe {
        let send = objc_msgSend as unsafe extern "C" fn();
        let set = std::mem::transmute::<unsafe extern "C" fn(), SetFrame>(send);
        let frame = Rect {
            x,
            y: appkit_y(screen_h, y, nh),
            w: nw,
            h: nh,
        };
        set(
            ns as *mut c_void,
            sel_registerName(c"setFrame:display:animate:".as_ptr()),
            frame,
            true,
            false,
        );
        let _ = tx.send(());
    })
    .map_err(|e| e.to_string())?;
    // The page waits for this to put the panel up, so the frame is final first.
    let _ = rx.recv_timeout(Duration::from_millis(500));
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn set_frame(
    _app: &AppHandle,
    w: &tauri::WebviewWindow,
    x: f64,
    y: f64,
    nw: f64,
    nh: f64,
) -> Res<()> {
    w.set_size(tauri::LogicalSize::new(nw, nh))
        .map_err(|e| e.to_string())?;
    w.set_position(tauri::LogicalPosition::new(x, y))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn tachy_ready(t: State<'_, Tachy>) -> Res<Value> {
    // A page that has just loaded holds no voice session: a flag left by a
    // session that died with the page would keep Tachy deaf.
    t.talk.store(false, Ordering::SeqCst);
    Ok(t.view())
}

#[tauri::command]
pub async fn tachy_say(t: State<'_, Tachy>, text: String) -> Res<()> {
    let t = t.inner().clone();
    let out = t.say(&text).await;
    t.show();
    out
}

#[tauri::command]
pub async fn tachy_answer(t: State<'_, Tachy>, id: Value, option: Option<String>) -> Res<()> {
    // `id` is the card's; the agent's request id is kept on the card.
    let (key, ask) = {
        let l = t.live.lock().unwrap();
        let ask = l
            .items
            .iter()
            .find(|i| i["id"] == id && i["kind"] == "ask")
            .map(|i| i["ask"].clone())
            .ok_or("That question was already answered.")?;
        (l.key.ok_or("The session has ended.")?, ask)
    };
    agent::answer(&t.app, key, &ask, option.as_deref())
}

/// A voice conversation in the panel starts or ends ([`Inner::talk`]).
#[tauri::command]
pub async fn tachy_talk(t: State<'_, Tachy>, on: bool) -> Res<()> {
    t.talk.store(on, Ordering::SeqCst);
    if on {
        t.engine().hush();
    }
    Ok(())
}

/// What a voice conversation, in the panel or the main window, hands to
/// Tachy's agent: sent as if said, and answered with the agent's words once
/// its turn ends.
#[tauri::command]
pub async fn tachy_ask(t: State<'_, Tachy>, text: String) -> Res<String> {
    let t = t.inner().clone();
    let before = {
        let l = t.live.lock().unwrap();
        if l.busy {
            return Ok("Tachy is still busy with the last request.".into());
        }
        l.next_id
    };
    t.say_untrusted(&text).await?;
    // Asked from the main window too: its cards and questions must be seen.
    reveal(&t.app);
    t.show();
    let mine = |i: &Value| {
        i["kind"] == "user"
            && i["id"]
                .as_str()
                .and_then(|id| id.strip_prefix('i'))
                .and_then(|n| n.parse::<u64>().ok())
                .is_some_and(|n| n > before)
    };
    let started = Instant::now();
    loop {
        {
            let l = t.live.lock().unwrap();
            let at = l.items.iter().rposition(mine);
            match at {
                Some(at) if !l.busy => {
                    let words: Vec<&str> = l.items[at + 1..]
                        .iter()
                        .filter_map(|i| match i["kind"].as_str() {
                            Some("answer" | "note") => i["text"].as_str(),
                            _ => None,
                        })
                        // A permission the user gave is no news to them.
                        .filter(|t| !t.starts_with("Answered: "))
                        .collect();
                    let words = words.join("\n");
                    let words = words.trim();
                    return Ok(if words.is_empty() {
                        "Tachy finished without saying anything.".into()
                    } else {
                        words.chars().take(6000).collect()
                    });
                }
                // Not sent: Tachy said why in its panel.
                None if started.elapsed() > Duration::from_secs(30) => {
                    return Ok(if l.note.is_empty() {
                        "Tachy did not take the request.".into()
                    } else {
                        l.note.clone()
                    });
                }
                _ if l.key.is_none() && at.is_some() => {
                    return Ok("Tachy's agent stopped.".into());
                }
                _ => {}
            }
        }
        if !t.talk.load(Ordering::SeqCst) {
            return Ok("The voice conversation ended.".into());
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// The main window, from the panel, on `page` when given.
#[tauri::command]
pub async fn tachy_open_app(app: AppHandle, page: Option<String>) -> Res<()> {
    crate::show_main(&app);
    if let Some(p) = page {
        app.emit_to("main", "go", p).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub async fn tachy_stop(t: State<'_, Tachy>) -> Res<()> {
    t.stop()
}

#[tauri::command]
pub async fn tachy_new(t: State<'_, Tachy>) -> Res<()> {
    t.engine().hush();
    let key = {
        let mut l = t.live.lock().unwrap();
        let key = l.key.take();
        let (open, next_id) = (l.open, l.next_id);
        *l = Live {
            open,
            next_id,
            last: Some(Instant::now()),
            ..Live::default()
        };
        key
    };
    if let Some(k) = key {
        agent::close(&t.app, k);
    }
    t.show();
    Ok(())
}

#[tauri::command]
pub async fn tachy_option(t: State<'_, Tachy>, option: String, value: String) -> Res<()> {
    let t = t.inner().clone();
    match option.as_str() {
        "agent" => {
            t.save(|p| p.agent = Some(value));
            // The next message opens a session with the new agent.
            if let Some(k) = t.live.lock().unwrap().key.take() {
                agent::close(&t.app, k);
            }
        }
        "voice-listen" | "voice-speak" => {
            let kind = if option == "voice-listen" {
                Kind::Listen
            } else {
                Kind::Speak
            };
            let voices = t.app.state::<Voices>().inner().clone();
            if value.is_empty() {
                voices.choose(kind, None)?;
            } else {
                let v = crate::voice::find(&value)?;
                if voices.present(v) {
                    voices.choose(kind, Some(v.id))?;
                } else {
                    let name = v.name;
                    let tell = t.clone();
                    let on = tauri::ipc::Channel::new(move |body| {
                        if let tauri::ipc::InvokeResponseBody::Json(s) = body
                            && let Ok(p) = serde_json::from_str::<Value>(&s)
                        {
                            let (have, total) = (
                                p["have"].as_f64().unwrap_or(0.0),
                                p["total"].as_f64().unwrap_or(1.0),
                            );
                            tell.note(&format!(
                                "Downloading {name}: {:.0}%",
                                100.0 * have / total.max(1.0)
                            ));
                        }
                        Ok(())
                    });
                    let out = voices.download(v, &on).await;
                    t.note("");
                    out?;
                }
            }
        }
        "model" | "screen-model" if value == CLOUD => {
            crate::show_main(&t.app);
            let _ = t.app.emit_to("main", "go", "prefs");
        }
        "screen-model" => {
            t.app.state::<crate::cloud::Cloud>().set_screen(&value)?;
            t.show();
        }
        _ => {
            let (key, builtin) = {
                let l = t.live.lock().unwrap();
                (l.key, t.agent_choice(&l)["value"] == agent::ID)
            };
            match key {
                Some(key) => {
                    let options = agent::set_option(&t.app, key, &option, &value)?;
                    if let Some(o) = options.as_array() {
                        t.live.lock().unwrap().options = o.clone();
                    }
                }
                // The session the first message opens starts with it.
                None if builtin => {
                    agent::choose(&t.app, &option, &value)?;
                }
                None => {
                    return Err(
                        "Say something first: the agent starts with the first message.".into(),
                    );
                }
            }
        }
    }
    t.show();
    Ok(())
}

#[tauri::command]
pub async fn tachy_mic(t: State<'_, Tachy>, on: bool) -> Res<()> {
    t.save(|p| {
        p.listening = on;
        p.listening_chosen = true;
    });
    t.engine().set_open(on);
    t.live.lock().unwrap().last = Some(Instant::now());
    t.show();
    Ok(())
}

#[tauri::command]
pub async fn tachy_sound(t: State<'_, Tachy>, on: bool) -> Res<()> {
    t.save(|p| p.muted = !on);
    if !on {
        t.engine().hush();
    }
    t.show();
    Ok(())
}

#[tauri::command]
pub async fn tachy_listen(t: State<'_, Tachy>, on: bool) -> Res<()> {
    t.live.lock().unwrap().held = on;
    t.engine().hold(on);
    t.show();
    Ok(())
}

/// Dictation into an input of the main window, through Tachy's ears: the
/// microphone opens and each phrase comes to `on_event` as `{text}` (also
/// `{hearing}`) until [`voice_dictate_stop`]; `{done}` or `{error}` ends it.
#[tauri::command]
pub async fn voice_dictate(t: State<'_, Tachy>, on_event: Channel<Value>) -> Res<()> {
    if !t.engine().can_listen() {
        return Err("Dictation needs a listening voice: download one in Settings, Voice.".into());
    }
    if let Some(old) = t.dictation.lock().unwrap().replace(on_event) {
        let _ = old.send(json!({ "done": true }));
    }
    t.engine().hold(true);
    Ok(())
}

#[tauri::command]
pub async fn voice_dictate_stop(t: State<'_, Tachy>) -> Res<()> {
    let open = t.engine().mic_on();
    t.engine().hold(false);
    // A closed microphone has nothing left to say.
    if !open && let Some(d) = t.dictation.lock().unwrap().take() {
        let _ = d.send(json!({ "done": true }));
    }
    Ok(())
}

#[tauri::command]
pub async fn tachy_layout(app: AppHandle, t: State<'_, Tachy>, open: bool) -> Res<()> {
    layout(&app, open)?;
    {
        let mut l = t.live.lock().unwrap();
        l.open = open;
        if open {
            l.news = false;
            l.last = Some(Instant::now());
        }
    }
    t.show();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_is_flipped_to_appkit_s_bottom_left_origin() {
        // A 600 high window at the top of a 900 high screen sits 300 above its bottom.
        assert_eq!(appkit_y(900.0, 0.0, 600.0), 300.0);
        assert_eq!(appkit_y(900.0, 788.0, 112.0), 0.0);
    }

    #[test]
    fn whole_sentences_are_read_as_they_come_and_code_never() {
        let t = "Hello there. How are";
        assert_eq!(sentences_end(t, 0), Some("Hello there.".len()));
        assert_eq!(sentences_end(t, "Hello there.".len()), None);
        let t = "Run this:\n```\nls -la. rm x.\n```\nDone. Next";
        let end = sentences_end(t, 0).unwrap();
        assert_eq!(&t[..end], "Run this:\n```\nls -la. rm x.\n```\nDone.");
        // A stop inside an open code block ends nothing.
        assert_eq!(sentences_end("```\nx. y. ", 0), None);
        assert_eq!(sentences_end("Привет! Как", 0), Some("Привет!".len()));
    }

    #[test]
    fn the_tachyon_agent_s_status_shows_and_its_errors_stay() {
        let mut l = Live::default();
        let mut say = Vec::new();
        l.take(&json!({ "kind": "prompt", "text": "Open Notes" }), &mut say);
        l.take(
            &json!({ "kind": "status", "text": "Loading the model..." }),
            &mut say,
        );
        assert!(l.working);
        assert_eq!(l.tool, "Loading the model...");
        l.take(&json!({ "kind": "status", "text": "" }), &mut say);
        assert!(!l.working);
        l.take(
            &json!({ "kind": "note", "level": "", "text": "MCP x: 2 tools." }),
            &mut say,
        );
        l.take(
            &json!({ "kind": "note", "level": "err", "text": "MCP y: no answer." }),
            &mut say,
        );
        let notes: Vec<&Value> = l.items.iter().filter(|i| i["kind"] == "note").collect();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0]["text"], "MCP y: no answer.");
    }

    #[test]
    fn a_turn_becomes_cards_and_its_sentences_are_read_once() {
        let mut l = Live::default();
        let mut say = Vec::new();
        let chunk = |t: &str| json!({ "kind": "update", "update": { "sessionUpdate": "agent_message_chunk", "content": { "text": t } } });
        l.take(
            &json!({ "kind": "prompt", "text": format!("{BRIEF}Open Notes") }),
            &mut say,
        );
        assert!(l.busy);
        assert_eq!(l.items[0]["text"], "Open Notes");
        l.take(&chunk("Opening No"), &mut say);
        l.read_along(&mut say);
        assert!(say.is_empty(), "half a sentence is not read: {say:?}");
        l.take(&chunk("tes now. I will"), &mut say);
        l.read_along(&mut say);
        assert_eq!(say, ["Opening Notes now."]);
        l.take(
            &json!({ "kind": "update", "update": { "sessionUpdate": "tool_call", "toolCallId": "t1", "title": "open_app", "status": "pending" } }),
            &mut say,
        );
        // A tool ends the answer before it: the rest is read.
        assert_eq!(say, ["Opening Notes now.", " I will"]);
        assert!(l.working);
        l.take(
            &json!({ "kind": "permission", "id": 7, "toolCall": { "title": "open_app Notes" },
                     "options": [{ "optionId": "a", "name": "Allow", "kind": "allow_once" }] }),
            &mut say,
        );
        let ask = &l.items[l.ask.unwrap()];
        assert_eq!(
            (ask["kind"].as_str(), ask["ask"].as_i64()),
            (Some("ask"), Some(7))
        );
        assert_eq!(ask["options"][0]["id"], "a");
        l.take(
            &json!({ "kind": "answered", "id": 7, "option": "a" }),
            &mut say,
        );
        assert!(l.ask.is_none());
        l.take(
            &json!({ "kind": "update", "update": { "sessionUpdate": "tool_call_update", "toolCallId": "t1", "status": "completed" } }),
            &mut say,
        );
        assert_eq!(l.items[2]["status"], "completed");
        assert!(!l.working);
        l.take(&chunk("Done"), &mut say);
        l.take(
            &json!({ "kind": "turn", "stopReason": "end_turn" }),
            &mut say,
        );
        assert_eq!(say.last().map(String::as_str), Some("Done"));
        assert!(!l.busy && l.news && l.done_at.is_some());
        let kinds: Vec<&str> = l
            .items
            .iter()
            .map(|i| i["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["user", "answer", "tool", "note", "answer"]);
        let ids: std::collections::HashSet<_> = l.items.iter().map(|i| i["id"].clone()).collect();
        assert_eq!(ids.len(), l.items.len(), "card ids are unique");
    }

    #[test]
    fn markdown_is_read_as_plain_words() {
        assert_eq!(
            speakable(
                "**Done**: see [the docs](https://x.y/z) or https://a.b\n```\ncode\n```\n# Next"
            ),
            "Done: see the docs or Next"
        );
    }
}
