//! The phone's own agent: the model on the phone answers in a loop and calls
//! tools between answers: files in the agent's folder, web pages, MCP servers
//! the user connects, and the phone itself (location, battery, speech).
//! Sessions keep the same numbered event log as agents on a computer
//! (`acp_host`), with the same event kinds and ACP's `session/update` shapes,
//! and answer the same calls as a computer's `/agent` API, so the Agent tab
//! shows both alike.
//!
//! The model writes tool calls as Qwen3.5's chat template asks
//! (`<tool_call><function=NAME><parameter=P>value</parameter>...`), the
//! tools are described in the system prompt as that template puts them, and
//! results go back as `<tool_response>` blocks in a user turn, so the prompt
//! is the one the model was trained on.

use crate::chat::Event;
use crate::journal::Journal;
use crate::mcp_client::Mcp;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;

type Res<T> = Result<T, String>;

pub const AGENT_ID: &str = "phone";
const CLOSED: &str = "That agent session is closed.";
/// Model calls in one turn before the agent stops and says so.
const MAX_STEPS: usize = 16;
/// Characters of a tool's result the model reads.
const FOR_MODEL: usize = 6000;
/// A message or tool result longer than this goes into a JavaScript
/// variable, and the model reads its start and the variable's name (the
/// recursive language model's way): a small context holds the work on a long
/// text instead of the text.
const LONG: usize = 3000;
/// How much of such a text the model reads.
const PREVIEW: usize = 1500;
/// JavaScript time one run_js call may take, the model's answers to llm()
/// not counted.
const JS_TIME: Duration = Duration::from_secs(20);
/// The most of a file or page a tool reads into a variable.
const MAX_TEXT: usize = 2 << 20;
/// Characters of a tool's result the transcript shows.
const FOR_PAGE: usize = 4000;
const EVENTS_WAIT: Duration = Duration::from_secs(25);

/// What one answer took: tokens of the prompt (and how many of them the
/// model had to read, the rest coming from its cache), tokens generated, and
/// the context they fill; zero where the model does not say.
#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub prompt: usize,
    pub read: usize,
    pub generated: usize,
    pub context: usize,
    /// Why the answer ended when not just done: `length`, `content_filter`.
    pub finish: &'static str,
}

/// One answer of the model: streams `Status` and `Delta` events to the sink.
pub trait Model: Send + Sync {
    /// `thinking`: one of [`Model::levels`] ([`THINKING`] names them), or empty.
    fn answer(
        &self,
        id: u64,
        messages: Vec<Value>,
        thinking: &str,
        send: Sink,
    ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>>;
    fn stop(&self, id: u64);
    /// Why the agent cannot answer yet, such as no model on the phone.
    fn missing(&self) -> Option<String>;
    fn name(&self) -> String;
    /// The models it can answer with, as `(id, name)`: the ones on the
    /// phone. None, and sessions offer no choice of model.
    fn models(&self) -> Vec<(String, String)> {
        Vec::new()
    }
    /// The id of the model it answers with.
    fn current(&self) -> String {
        String::new()
    }
    /// Answers with model `id` from the next message on.
    fn choose(&self, _id: &str) -> Res<()> {
        Err("There is no other model to choose.".into())
    }
    /// The thinking levels the current model takes, least first; empty when
    /// it has none to choose.
    fn levels(&self) -> Vec<String> {
        crate::cloud::USUAL.map(String::from).to_vec()
    }
}

/// Every level of the composer's Thinking choice; each model takes some
/// ([`Model::levels`]). The phone's own: [`crate::local::Think`].
const THINKING: [(&str, &str); 8] = crate::cloud::LEVELS;

/// `v` as one of [`THINKING`]'s levels, if it is one.
pub(crate) fn level(v: Option<&str>) -> Option<&'static str> {
    THINKING
        .iter()
        .find(|(l, _)| Some(*l) == v)
        .map(|(l, _)| *l)
}

/// The composer's choices: the phone's model, which every session shares,
/// and `thinking`, how long answers think.
fn choices(model: &dyn Model, thinking: &str) -> Value {
    let mut out = Vec::new();
    let models = model.models();
    if !models.is_empty() {
        out.push(json!({
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": model.current(),
            "options": models.iter().map(|(v, n)| json!({ "value": v, "name": n })).collect::<Vec<_>>(),
        }));
    }
    // Only the levels this model takes; none at all when it has no choice.
    let levels = model.levels();
    if levels.len() > 1 {
        out.push(json!({
            "id": "thinking",
            "name": "Thinking",
            "category": "thought_level",
            "type": "select",
            "currentValue": crate::cloud::fit(thinking, &levels),
            "options": THINKING
                .iter()
                .filter(|(v, _)| levels.iter().any(|l| l == v))
                .map(|(v, n)| json!({ "value": v, "name": n }))
                .collect::<Vec<_>>(),
        }));
    }
    Value::Array(out)
}

pub type Sink = Arc<dyn Fn(Event) + Send + Sync>;

/// The phone's model, through [`crate::local::generate`].
pub struct PhoneModel(pub crate::local::Local);

impl Model for PhoneModel {
    fn answer(
        &self,
        id: u64,
        messages: Vec<Value>,
        thinking: &str,
        send: Sink,
    ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>> {
        let local = self.0.clone();
        let think = crate::local::Think::of(Some(thinking));
        // An agent's answer is a tool call or a reply: more room than a
        // chat's when it does not think.
        let max = if think.on() { think.max_tokens() } else { 2048 };
        let reasoning = thinking.to_string();
        Box::pin(async move {
            let req = crate::local::LocalChat {
                id,
                messages,
                temperature: None,
                max_tokens: Some(max as u32),
                reasoning: Some(reasoning),
            };
            let run = crate::local::generate(&local, req, move |e| send(e)).await?;
            let (prompt, reused, context) = run.prompt();
            Ok(Usage {
                prompt,
                read: prompt.saturating_sub(reused),
                generated: run.generated(),
                context,
                finish: run.finish(),
            })
        })
    }
    fn stop(&self, id: u64) {
        self.0.stop(id);
    }
    fn missing(&self) -> Option<String> {
        self.0
            .missing()
            .map(|m| format!("{m} The agent answers with it (Models page)."))
    }
    fn name(&self) -> String {
        self.0.chosen().1
    }
    fn models(&self) -> Vec<(String, String)> {
        self.0.downloaded()
    }
    fn current(&self) -> String {
        self.0.chosen().0
    }
    fn choose(&self, id: &str) -> Res<()> {
        self.0.choose(id)
    }
    fn levels(&self) -> Vec<String> {
        self.0.levels()
    }
}

/// How the phone does what the device tools ask; the Android plugin in the
/// app, something else in tests.
pub type Device = Arc<dyn Fn(&str, Value) -> Res<Value> + Send + Sync>;

#[derive(Clone)]
pub struct Agents(Arc<Inner>);

/// The first session key of an agent on a computer, above those of the
/// app's ACP agents ([`crate::acp_host`]), so one key names one session.
pub const COMPUTER_KEYS: u32 = 1 << 20;

/// Where the agent runs: its tools and how its prompt speaks of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// The phone app: the phone's screen, location, battery and speech.
    Phone,
    /// The computer's app (`src/builtin_agent.rs`): its screen through
    /// [`Device`] for Tachy, no phone tools.
    #[cfg_attr(not(desktop), allow(dead_code))]
    Computer,
}

struct Inner {
    model: Arc<dyn Model>,
    device: Device,
    dir: PathBuf,
    place: Place,
    http: reqwest::Client,
    next: AtomicU32,
    open: Mutex<HashMap<u32, Arc<Session>>>,
}

struct Session {
    key: u32,
    dir: PathBuf,
    log: Journal,
    meta: Mutex<Value>,
    busy: AtomicBool,
    closed: AtomicBool,
    cancel: Arc<AtomicBool>,
    /// The session's JavaScript: values stay between run_js calls.
    repl: crate::repl::Repl,
    /// Long texts waiting to become JavaScript variables at the next run_js,
    /// and how many have been named.
    vars: Mutex<Vec<(String, String)>>,
    named: AtomicU32,
    /// The model answer running, for Stop.
    answering: AtomicU64,
    /// One of [`THINKING`]'s levels.
    thinking: Mutex<&'static str>,
    system: String,
    history: Mutex<Vec<Value>>,
    tools: Vec<ToolDef>,
    servers: Vec<(String, Mcp)>,
    asks: Mutex<HashMap<String, oneshot::Sender<Option<String>>>>,
    /// Tools the user allowed for the rest of the session.
    allowed: Mutex<HashSet<String>>,
    /// This turn has read content the user did not type (screen, web, files,
    /// a voice request): a consequential screen action asks again.
    tainted: AtomicBool,
    calls: AtomicU64,
}

#[derive(Clone, Debug)]
struct ToolDef {
    name: String,
    description: String,
    schema: Value,
    kind: &'static str,
    /// Asks the user before each call, unless allowed for the session.
    ask: bool,
    /// For an MCP tool: the server's index and the tool's own name.
    mcp: Option<(usize, String)>,
}

fn builtin(
    name: &str,
    description: &str,
    kind: &'static str,
    ask: bool,
    props: Value,
    required: &[&str],
) -> ToolDef {
    ToolDef {
        name: name.into(),
        description: description.into(),
        schema: json!({ "type": "object", "properties": props, "required": required }),
        kind,
        ask,
        mcp: None,
    }
}

fn builtins() -> Vec<ToolDef> {
    let s = |d: &str| json!({ "type": "string", "description": d });
    vec![
        builtin(
            "list_files",
            "List the files and folders in a folder of your workspace.",
            "search",
            false,
            json!({ "path": s("Folder, relative to the workspace; \".\" for its top") }),
            &[],
        ),
        builtin(
            "read_file",
            "Read a text file from your workspace.",
            "read",
            false,
            json!({ "path": s("File, relative to the workspace"),
                    "first_line": { "type": "integer", "description": "First line to read, from 1" } }),
            &["path"],
        ),
        builtin(
            "write_file",
            "Create or replace a text file in your workspace.",
            "edit",
            false,
            json!({ "path": s("File, relative to the workspace"), "content": s("The whole new text of the file") }),
            &["path", "content"],
        ),
        builtin(
            "edit_file",
            "Replace one exact piece of text in a file of your workspace.",
            "edit",
            false,
            json!({ "path": s("File, relative to the workspace"), "old_text": s("Text in the file now; it must occur once"),
                    "new_text": s("Text to put in its place") }),
            &["path", "old_text", "new_text"],
        ),
        builtin(
            "delete_file",
            "Delete a file from your workspace.",
            "delete",
            true,
            json!({ "path": s("File, relative to the workspace") }),
            &["path"],
        ),
        builtin(
            "fetch_url",
            "Fetch a web page or file over HTTP(S) and return its text.",
            "fetch",
            true,
            json!({ "url": s("The address, starting with http:// or https://") }),
            &["url"],
        ),
        builtin(
            "phone_location",
            "Where the phone is now: latitude, longitude and accuracy.",
            "other",
            true,
            json!({}),
            &[],
        ),
        builtin(
            "phone_status",
            "The phone's battery level, whether it charges, and its model.",
            "read",
            false,
            json!({}),
            &[],
        ),
        builtin(
            "speak",
            "Say a short text out loud through the phone's speaker, only when the user's message asks to hear something. Never use it to give your answer: the user reads answers on the screen.",
            "other",
            false,
            json!({ "text": s("What to say") }),
            &["text"],
        ),
        builtin(
            "run_js",
            "Run JavaScript in this session's sandbox and get what it prints and the value of its last expression. Values stay between calls: use var or plain assignment (let and const cannot be declared twice). Long texts from the user and from tools are in variables such as prompt and $1: work on them here instead of reading them whole. Functions: print(...); readFile(path), writeFile(path, text), listFiles(path) in your workspace; llm(prompt) asks the model with a fresh context and returns its answer, for parts of a long text, whose answers you then combine; finish(text) ends your turn with text as your answer. No network and no phone access.",
            "execute",
            false,
            json!({ "code": s("The JavaScript to run") }),
            &["code"],
        ),
        builtin(
            "calculate",
            "Work out an arithmetic expression exactly: + - * / % ^, parentheses, sqrt, abs, round, floor, ceil, ln, log10, sin, cos, tan, pi, e.",
            "think",
            false,
            json!({ "expression": s("For example (17*23 + 4) / 3") }),
            &["expression"],
        ),
    ]
}

/// Tachy's tools: the screen of whatever app is open, through the app's
/// accessibility service (`TachyService.kt`). A tap or typing asks first; each
/// action answers with the screen after it, so the model sees what it did.
fn screen_tools() -> Vec<ToolDef> {
    let n = |d: &str| json!({ "type": "integer", "description": d });
    let s = |d: &str| json!({ "type": "string", "description": d });
    // A place by percents: for what has no element (a map, a game, a picture).
    let pc = |d: &str| json!({ "type": "number", "minimum": 0, "maximum": 100, "description": d });
    vec![
        builtin(
            "screen_read",
            "See what is on the phone's screen now: the app, and its buttons, fields and texts, each with a number for the other screen functions.",
            "read",
            false,
            json!({}),
            &[],
        ),
        builtin(
            "screen_look",
            "See the phone's screen as a picture, for what screen_read cannot show: pictures, videos, games, maps, or how something looks. A model that sees images looks at a screenshot and answers the question, or describes the screen; it gives positions as percents from the left and the top, for screen_tap and screen_swipe. The screenshot goes to that model's provider.",
            "read",
            false,
            json!({ "question": s("What to find out from the picture; leave out for a description") }),
            &[],
        ),
        builtin(
            "screen_tap",
            "Tap an element of the screen by its number from the last screen, or, where there is no element (a map, a game, a picture), a place given as percents of the screen from the top left. With long true, press and hold, as for a menu.",
            "other",
            true,
            json!({ "element": n("The element's number, as in [12]"),
                    "x": pc("Instead of an element: percents of the screen's width from the left"),
                    "y": pc("Instead of an element: percents of the screen's height from the top"),
                    "long": { "type": "boolean", "description": "Press and hold" } }),
            &[],
        ),
        builtin(
            "screen_type",
            "Type text into a text field of the screen, replacing what is in it, or after it with mode add. With enter true, then press the keyboard's action key (send, search, go). A field that takes no typing gets the text pasted.",
            "other",
            true,
            json!({ "element": n("The field's number; leave out for the field in focus"),
                    "text": s("The text to type"),
                    "mode": { "type": "string", "enum": ["replace", "add"], "description": "replace (the default) or add after the text there" },
                    "enter": { "type": "boolean", "description": "Press the action key after typing" } }),
            &["text"],
        ),
        builtin(
            "screen_swipe",
            "Move a finger across the screen from one place to another, given as percents of the screen from the top left: to turn pages, pull to refresh, or swipe in a game. With hold true, press and hold first, then move: to drag an icon, a slider or a map.",
            "other",
            true,
            json!({ "from_x": pc("Where it starts: percents of the width from the left"),
                    "from_y": pc("Where it starts: percents of the height from the top"),
                    "to_x": pc("Where it ends: percents of the width from the left"),
                    "to_y": pc("Where it ends: percents of the height from the top"),
                    "hold": { "type": "boolean", "description": "Press and hold before moving, to drag" },
                    "ms": n("How long the move takes, in milliseconds; 300 by default") }),
            &["from_x", "from_y", "to_x", "to_y"],
        ),
        builtin(
            "screen_pinch",
            "Zoom in or out with two fingers, as on a map or a photo, around a place given as percents of the screen (the middle by default).",
            "other",
            false,
            json!({ "zoom": { "type": "string", "enum": ["in", "out"] },
                    "x": pc("Percents of the width from the left"),
                    "y": pc("Percents of the height from the top") }),
            &["zoom"],
        ),
        builtin(
            "screen_scroll",
            "Scroll the screen, or a list on it, to see more.",
            "other",
            false,
            json!({ "direction": { "type": "string", "enum": ["down", "up", "left", "right"] },
                    "element": n("A list's number; leave out for the main list") }),
            &["direction"],
        ),
        builtin(
            "screen_key",
            "Press a key of the phone: back, home, recents (the open apps), notifications, quick_settings, enter (the keyboard's action key: send, search, go), screenshot (saved to the gallery) or lock (turns the screen off).",
            "other",
            false,
            json!({ "key": { "type": "string", "enum": ["back", "home", "recents", "notifications", "quick_settings", "enter", "screenshot", "lock"] } }),
            &["key"],
        ),
        builtin(
            "open_app",
            "Open an app of the phone by its name, as on the home screen.",
            "other",
            false,
            json!({ "name": s("The app's name, such as Chrome or Settings") }),
            &["name"],
        ),
    ]
}

/// The tools of a Tachy session: the screen, and those of the phone agent a
/// helper over other apps needs, so the prompt stays short.
fn pet_tools() -> Vec<ToolDef> {
    let keep = [
        "calculate",
        "run_js",
        "fetch_url",
        "phone_location",
        "phone_status",
        "speak",
    ];
    let mut tools = screen_tools();
    tools.extend(
        builtins()
            .into_iter()
            .filter(|t| keep.contains(&t.name.as_str())),
    );
    tools
}

/// The tools of a session on a computer: the phone agent's, less those of
/// the phone itself.
fn computer_tools() -> Vec<ToolDef> {
    builtins()
        .into_iter()
        .filter(|t| !matches!(t.name.as_str(), "phone_location" | "phone_status" | "speak"))
        .map(|mut t| {
            // The workspace is a folder of the user's there, not the app's own.
            t.ask |= matches!(t.kind, "edit" | "delete");
            t
        })
        .collect()
}

/// The computer's screen, as `tachyon-desktop mac-mcp` offers it to other
/// agents (`src/mac_mcp.rs`).
fn computer_screen_tools() -> Vec<ToolDef> {
    let s = |d: &str| json!({ "type": "string", "description": d });
    let n = |d: &str| json!({ "type": "integer", "minimum": 1, "description": d });
    vec![
        builtin(
            "screen_read",
            "See the computer's screen: every window on it, the front one first, with its app and its buttons, fields, links and texts, each with a number for the other screen functions.",
            "read",
            false,
            json!({}),
            &[],
        ),
        builtin(
            "screen_look",
            "See the screen as a picture, for what screen_read cannot show: pictures, videos, games, drawings, or how something looks. A model that sees images looks at a screenshot and answers the question, or describes the screen; it gives positions as percents from the left and the top. The screenshot goes to that model's provider.",
            "read",
            false,
            json!({ "question": s("What to find out from the picture; leave out for a description"),
                    "part": { "type": "string", "enum": ["screen", "window"],
                              "description": "The whole screen (the display the front window is on), or the front window alone, larger" } }),
            &[],
        ),
        builtin(
            "screen_click",
            "Press an element on the screen by its number from the last screen.",
            "other",
            true,
            json!({ "element": n("The element's number, as in [12]") }),
            &["element"],
        ),
        builtin(
            "screen_type",
            "Type text into a field, replacing what is in it; without an element, at the cursor. With enter true, then press Return.",
            "other",
            true,
            json!({ "element": n("The field's number; leave out to type at the cursor"),
                    "text": s("The text to type"),
                    "enter": { "type": "boolean", "description": "Press Return after typing" } }),
            &["text"],
        ),
        builtin(
            "screen_key",
            "Press a key or a shortcut: return, escape, tab, the arrows, f1 to f12, or one such as cmd+c or cmd+shift+t.",
            "other",
            true,
            json!({ "key": s("The key or the shortcut") }),
            &["key"],
        ),
        builtin(
            "screen_scroll",
            "Scroll the front window, or an element on the screen, to see more.",
            "other",
            false,
            json!({ "direction": { "type": "string", "enum": ["down", "up", "left", "right"] },
                    "element": n("An element's number; leave out for the window") }),
            &["direction"],
        ),
        builtin(
            "open_app",
            "Open an app of the computer by its name.",
            "other",
            false,
            json!({ "name": s("The app's name, such as Safari or Notes") }),
            &["name"],
        ),
    ]
}

/// Tachy's tools on a computer: its screen and a few of the agent's.
fn computer_pet_tools() -> Vec<ToolDef> {
    let keep = [
        "calculate",
        "run_js",
        "fetch_url",
        "list_files",
        "read_file",
    ];
    let mut tools = computer_screen_tools();
    tools.extend(
        builtins()
            .into_iter()
            .filter(|t| keep.contains(&t.name.as_str())),
    );
    tools
}

/// [`system_prompt`] for a computer: the same tools part, its own words after.
fn computer_prompt(tools: &[ToolDef], dir: &Path, now: &str, pet: bool) -> String {
    let at = if now.is_empty() {
        String::new()
    } else {
        format!(" The time now: {now}.")
    };
    let mut s = tools_prompt(tools);
    if pet {
        s.push_str(&format!(
            "\n\nYou are Tachy, a small helper that floats over the apps on the user's computer. You can see its screen, every window on it, and use it like the user: screen_read shows the windows' elements with numbers; click, type, press keys, scroll and open apps with the other screen functions, one step at a time. What screen_read does not show as text, such as a picture, a video, a game or how something looks, screen_look sees in a screenshot. Every action answers with the screen after it: read it before the next step. When the user asks to do something on the computer, do it, then say in a sentence what you did. Before anything that sends a message, pays, deletes or changes a setting, ask the user unless they asked for exactly that. Never type a password or a code: ask the user to type it. Keep answers short, one or two sentences, in the user's language.{at}"
        ));
    } else {
        s.push_str(&format!(
            "\n\nYou are an assistant on the user's computer. Use the functions when the task needs them: they work on files in your workspace, fetch web pages, run JavaScript and use the MCP servers the session has. A long text is not shown to you whole: you get its start and a JavaScript variable that holds it, and work on it with run_js. Paths are relative to your workspace ({}). Keep answers short and in the user's language.{at}",
            dir.display()
        ));
    }
    s
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// JSON as Python's `json.dumps` writes it (`", "` and `": "`), which is how
/// the chat template renders tools for the model.
fn py_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let parts: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), py_json(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

/// The system prompt: the tools as Qwen3.5's template lists them, then what
/// the agent is for.
/// The functions part of the system prompt, as Qwen3.5's chat template
/// writes it.
fn tools_prompt(tools: &[ToolDef]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.push('\n');
        s.push_str(&format!(
            "{{\"type\": \"function\", \"function\": {{\"name\": {}, \"description\": {}, \"parameters\": {}}}}}",
            Value::from(t.name.as_str()),
            Value::from(t.description.as_str()),
            py_json(&t.schema)
        ));
    }
    s.push_str("\n</tools>");
    s.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    s
}

fn system_prompt(tools: &[ToolDef], dir: &Path, now: &str, pet: bool) -> String {
    let mut s = tools_prompt(tools);
    if pet {
        s.push_str(&format!(
            "\n\nYou are Tachy, a small helper that floats over the apps on the user's phone, on a model that runs on the phone itself. You can see the screen and use it like the user: screen_read shows the open app's elements with numbers; tap, type, scroll, press keys and open apps with the other screen functions, one step at a time. Where there is no element (a map, a game, a picture), screen_look sees the screen as a picture and gives places as percents, and screen_tap, screen_swipe and screen_pinch take such places. Every action answers with the screen after it: read it before the next step. When the user asks to do something on the phone, do it, then say in a sentence what you did. Before anything that sends a message, pays, deletes or changes a setting, ask the user unless they asked for exactly that. Never type a password or a code: ask the user to type it. Keep answers short, one or two sentences, in the user's language.{}",
            if now.is_empty() { String::new() } else { format!(" The time on the phone: {now}.") }
        ));
        return s;
    }
    s.push_str(&format!(
        "\n\nYou are an assistant that runs on the user's phone, on a model on the phone itself. Use the functions when the task needs them: they work on files in your workspace, fetch web pages, run JavaScript, use the MCP servers the user connected, and ask the phone where it is, about its battery, or to speak. A long text is not shown to you whole: you get its start and a JavaScript variable that holds it, and work on it with run_js. Paths are relative to your workspace ({}). Keep answers short and in the user's language.{}",
        dir.display(),
        if now.is_empty() { String::new() } else { format!(" The time on the phone: {now}.") }
    ));
    s
}

/// A tool call the model wrote.
#[derive(Debug, PartialEq)]
struct Call {
    name: String,
    args: Value,
}

/// The tool calls in an answer, in Qwen3.5's XML form or the JSON form of
/// earlier Qwen models. A call cut off at the end still counts.
fn parse_calls(text: &str, tools: &[ToolDef]) -> Vec<Call> {
    let mut out = Vec::new();
    for block in text.split("<tool_call>").skip(1) {
        let body = block.split("</tool_call>").next().unwrap_or(block);
        if let Some(f) = body.find("<function=") {
            let rest = &body[f + 10..];
            let Some(end) = rest.find('>') else { continue };
            let name = rest[..end].trim().to_string();
            let schema = tools
                .iter()
                .find(|t| t.name == name)
                .map(|t| &t.schema["properties"]);
            let mut args = serde_json::Map::new();
            for p in rest[end + 1..].split("<parameter=").skip(1) {
                let Some(close) = p.find('>') else { continue };
                let key = p[..close].trim().to_string();
                let mut value = &p[close + 1..];
                for stop in ["</parameter>", "</function>"] {
                    if let Some(i) = value.find(stop) {
                        value = &value[..i];
                    }
                }
                let value = value.strip_prefix('\n').unwrap_or(value);
                let value = value.strip_suffix('\n').unwrap_or(value);
                let string = schema
                    .and_then(|s| s[&key]["type"].as_str())
                    .is_none_or(|t| t == "string");
                let v = if string {
                    Value::String(value.to_string())
                } else {
                    serde_json::from_str(value.trim())
                        .unwrap_or_else(|_| Value::String(value.to_string()))
                };
                args.insert(key, v);
            }
            out.push(Call {
                name,
                args: Value::Object(args),
            });
        } else if let Ok(v) = serde_json::from_str::<Value>(body.trim())
            && let Some(name) = v["name"].as_str()
        {
            let args = match &v["arguments"] {
                Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
                Value::Null => json!({}),
                a => a.clone(),
            };
            out.push(Call {
                name: name.into(),
                args,
            });
        }
    }
    out
}

/// What of a streamed answer the user reads: the text before its first tool
/// call. Holds back an end that may be the start of `<tool_call>`.
#[derive(Default)]
struct Shown {
    text: String,
    sent: usize,
    cut: bool,
}

const TAG: &str = "<tool_call>";

impl Shown {
    fn push(&mut self, piece: &str) -> String {
        if self.cut {
            return String::new();
        }
        self.text.push_str(piece);
        if let Some(i) = self.text[self.sent..].find(TAG).map(|i| i + self.sent) {
            self.cut = true;
            let out = self.text[self.sent..i].to_string();
            self.sent = i;
            return out;
        }
        let held = (1..TAG.len())
            .rev()
            .find(|n| self.text.ends_with(&TAG[..*n]))
            .unwrap_or(0);
        let end = self.text.len() - held;
        let out = self.text[self.sent..end].to_string();
        self.sent = end;
        out
    }

    fn finish(&mut self) -> String {
        if self.cut {
            return String::new();
        }
        let out = self.text[self.sent..].to_string();
        self.sent = self.text.len();
        out
    }
}

/// The start of `s` for a title, on one line.
/// What a turn does, in the phone's log (`adb logcat -s tachyon`): names,
/// sizes and errors, never the user's words.
fn trace(line: impl FnOnce() -> String) {
    if cfg!(target_os = "android") {
        crate::device::log(&line());
    }
}

/// A value as the model sent it, without the quotes of a string.
fn bare(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_string)
}

fn short(s: &str, n: usize) -> String {
    let one = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match one.char_indices().nth(n) {
        None => one,
        Some((i, _)) => format!("{}...", &one[..i]),
    }
}

fn clip(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        None => s.to_string(),
        Some((i, _)) => format!(
            "{}\n... ({} more characters)",
            &s[..i],
            s[i..].chars().count()
        ),
    }
}

/// `rel` inside `dir`: no absolute paths, no `..`.
fn inside(dir: &Path, rel: &str) -> Res<PathBuf> {
    let rel = rel.trim();
    let p = Path::new(if rel.is_empty() { "." } else { rel });
    let mut out = dir.to_path_buf();
    for c in p.components() {
        match c {
            Component::Normal(n) => out.push(n),
            Component::CurDir => {}
            _ => {
                return Err(format!(
                    "{rel} is outside the workspace; use a path relative to it."
                ));
            }
        }
    }
    Ok(out)
}

/// The text of an HTML page, roughly: no scripts, styles or tags.
fn html_text(html: &str) -> String {
    let mut s = html.to_string();
    for tag in ["script", "style", "noscript", "svg"] {
        loop {
            let lower = s.to_ascii_lowercase();
            let Some(a) = lower.find(&format!("<{tag}")) else {
                break;
            };
            let close = format!("</{tag}>");
            let b = lower[a..]
                .find(&close)
                .map_or(s.len(), |i| a + i + close.len());
            s.replace_range(a..b, " ");
        }
    }
    let mut out = String::with_capacity(s.len() / 2);
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' if in_tag => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    let out = out
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    let mut lines: Vec<String> = Vec::new();
    for l in out.lines() {
        let l = l.split_whitespace().collect::<Vec<_>>().join(" ");
        if !l.is_empty() {
            lines.push(l);
        }
    }
    lines.join("\n")
}

/// The value of an arithmetic expression. A small model gets sums wrong and
/// would otherwise look them up on the web.
fn calc(expr: &str) -> Res<f64> {
    struct P<'a> {
        s: &'a [u8],
        i: usize,
    }
    impl P<'_> {
        fn eat(&mut self, c: u8) -> bool {
            while self.s.get(self.i).is_some_and(|c| c.is_ascii_whitespace()) {
                self.i += 1;
            }
            if self.s.get(self.i) == Some(&c) {
                self.i += 1;
                true
            } else {
                false
            }
        }
        fn sum(&mut self) -> Res<f64> {
            let mut v = self.product()?;
            loop {
                if self.eat(b'+') {
                    v += self.product()?;
                } else if self.eat(b'-') {
                    v -= self.product()?;
                } else {
                    return Ok(v);
                }
            }
        }
        fn product(&mut self) -> Res<f64> {
            let mut v = self.power()?;
            loop {
                if self.eat(b'*') {
                    v *= self.power()?;
                } else if self.eat(b'/') {
                    v /= self.power()?;
                } else if self.eat(b'%') {
                    v %= self.power()?;
                } else {
                    return Ok(v);
                }
            }
        }
        // `^` binds tighter than a sign before it, as in -2^2 = -4.
        fn power(&mut self) -> Res<f64> {
            if self.eat(b'-') {
                return Ok(-self.power()?);
            }
            if self.eat(b'+') {
                return self.power();
            }
            let base = self.atom()?;
            if self.eat(b'^') {
                return Ok(base.powf(self.power()?));
            }
            Ok(base)
        }
        fn close(&mut self) -> Res<()> {
            if self.eat(b')') {
                Ok(())
            } else {
                Err("a ( is not closed".into())
            }
        }
        fn atom(&mut self) -> Res<f64> {
            if self.eat(b'(') {
                let v = self.sum()?;
                self.close()?;
                return Ok(v);
            }
            let start = self.i;
            while self
                .s
                .get(self.i)
                .is_some_and(|c| c.is_ascii_digit() || *c == b'.' || *c == b'_')
            {
                self.i += 1;
            }
            if self.i > start {
                let n = String::from_utf8_lossy(&self.s[start..self.i]).replace('_', "");
                return n.parse().map_err(|_| format!("{n} is not a number"));
            }
            while self
                .s
                .get(self.i)
                .is_some_and(|c| c.is_ascii_alphanumeric())
            {
                self.i += 1;
            }
            let name = String::from_utf8_lossy(&self.s[start..self.i]).to_ascii_lowercase();
            let f: fn(f64) -> f64 = match name.as_str() {
                "pi" => return Ok(std::f64::consts::PI),
                "e" => return Ok(std::f64::consts::E),
                "" => return Err("a number is missing".into()),
                "sqrt" => f64::sqrt,
                "abs" => f64::abs,
                "round" => f64::round,
                "floor" => f64::floor,
                "ceil" => f64::ceil,
                "ln" => f64::ln,
                "log10" | "log" => f64::log10,
                "sin" => f64::sin,
                "cos" => f64::cos,
                "tan" => f64::tan,
                n => return Err(format!("the calculator does not know {n}")),
            };
            if !self.eat(b'(') {
                return Err(format!("{name} needs parentheses"));
            }
            let v = self.sum()?;
            self.close()?;
            Ok(f(v))
        }
    }
    let mut p = P {
        s: expr.as_bytes(),
        i: 0,
    };
    let v = p.sum()?;
    let rest = expr[p.i.min(expr.len())..].trim();
    if !rest.is_empty() {
        return Err(format!("cannot read the expression from \"{rest}\""));
    }
    Ok(v)
}

/// A number as people write it: no `.0` on a whole number.
fn number(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// `s` in letters, digits, `_` and `-`, which any function name may hold.
fn slug(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    out.trim_matches('_').to_string()
}

/// The name of an MCP tool among the agent's: the server's, then its own.
fn tool_name(server: &str, tool: &str) -> String {
    let mut n = format!("{}_{}", slug(server), slug(tool));
    n.truncate(64);
    n
}

/// Server entries the page sends: `{url, token}` objects or lines
/// `URL [TOKEN]`.
fn servers_from(v: &Value) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    for e in v.as_array().into_iter().flatten() {
        let (url, token) = match e {
            Value::String(line) => {
                let mut w = line.split_whitespace();
                (
                    w.next().unwrap_or_default().to_string(),
                    w.next().map(String::from),
                )
            }
            o => (
                o["url"].as_str().unwrap_or_default().trim().to_string(),
                o["token"].as_str().map(String::from),
            ),
        };
        if url.starts_with("http://") || url.starts_with("https://") {
            out.push((url, token.filter(|t| !t.is_empty())));
        }
    }
    out
}

/// A server that gives no name goes by its host's first label; one at an IP
/// address by `mcp`.
fn server_label(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(String::from))
        .filter(|h| !h.starts_with('[') && h.parse::<std::net::IpAddr>().is_err())
        .and_then(|h| h.split('.').next().map(slug))
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| "mcp".into())
}

fn options() -> Value {
    json!([
        { "optionId": "allow_once", "name": "Allow", "kind": "allow_once" },
        { "optionId": "allow_always", "name": "Always allow", "kind": "allow_always" },
        { "optionId": "reject_once", "name": "Deny", "kind": "reject_once" },
    ])
}

impl Session {
    fn emit(&self, ev: Value) {
        self.log.emit(ev);
    }

    fn update(&self, u: Value) {
        self.emit(json!({ "kind": "update", "update": u }));
    }

    fn state(&self) -> (bool, bool) {
        (
            self.busy.load(Ordering::SeqCst),
            self.closed.load(Ordering::SeqCst),
        )
    }

    /// The choices the composer offers, with this session's thinking.
    fn config(&self, model: &dyn Model) -> Value {
        choices(model, &self.thinking.lock().unwrap())
    }

    /// Asks the user about a call; `true` to go ahead. `fresh` asks even a
    /// tool the user allowed before: the call follows untrusted content.
    async fn allow(&self, def: &ToolDef, id: &str, title: &str, args: &Value, fresh: bool) -> bool {
        if !fresh && (!def.ask || self.allowed.lock().unwrap().contains(&def.name)) {
            return true;
        }
        let (tx, rx) = oneshot::channel();
        let ask = format!("ask-{id}");
        self.asks.lock().unwrap().insert(ask.clone(), tx);
        if self.cancel.load(Ordering::SeqCst) {
            self.asks.lock().unwrap().remove(&ask);
            return false;
        }
        self.emit(json!({
            "kind": "permission",
            "id": ask,
            "toolCall": { "toolCallId": id, "title": title, "kind": def.kind, "rawInput": args },
            "options": options(),
        }));
        match rx.await.ok().flatten().as_deref() {
            Some("allow_always") => {
                self.allowed.lock().unwrap().insert(def.name.clone());
                true
            }
            Some("allow_once") => true,
            _ => false,
        }
    }
}

/// A tool whose result can carry text someone else wrote: the screen, the
/// web, files on disk, or JavaScript that read them. After one, a turn is
/// tainted.
fn untrusted_result(name: &str) -> bool {
    matches!(
        name,
        "screen_read" | "screen_look" | "fetch_url" | "read_file" | "list_files" | "run_js"
    )
}

fn title_of(def: &ToolDef, args: &Value) -> String {
    let p = args["path"].as_str().unwrap_or(".");
    match def.name.as_str() {
        "list_files" => format!("List {p}"),
        "read_file" => format!("Read {p}"),
        "write_file" => format!("Write {p}"),
        "edit_file" => format!("Edit {p}"),
        "delete_file" => format!("Delete {p}"),
        "fetch_url" => format!("Fetch {}", args["url"].as_str().unwrap_or("?")),
        "phone_location" => "Location of the phone".into(),
        "phone_status" => "Battery and phone".into(),
        "speak" => format!("Say \"{}\"", short(args["text"].as_str().unwrap_or(""), 60)),
        "calculate" => format!(
            "Calculate {}",
            short(args["expression"].as_str().unwrap_or(""), 60)
        ),
        "screen_read" => "Look at the screen".into(),
        "screen_look" => match args["question"].as_str().map(str::trim) {
            Some(q) if !q.is_empty() => format!("See on the screen: {}", short(q, 50)),
            _ => "See the screen as a picture".into(),
        },
        "screen_tap" => {
            let how = if args["long"] == true {
                "Long-press"
            } else {
                "Tap"
            };
            match args.get("element").filter(|e| !e.is_null()) {
                Some(e) => format!("{how} [{}]", e.to_string().trim_matches('"')),
                None => format!("{how} at ({}%, {}%)", bare(&args["x"]), bare(&args["y"])),
            }
        }
        "screen_swipe" => format!(
            "{} from ({}%, {}%) to ({}%, {}%)",
            if args["hold"] == true {
                "Drag"
            } else {
                "Swipe"
            },
            bare(&args["from_x"]),
            bare(&args["from_y"]),
            bare(&args["to_x"]),
            bare(&args["to_y"])
        ),
        "screen_pinch" => format!("Zoom {}", args["zoom"].as_str().unwrap_or("in")),
        "screen_type" => format!(
            "Type \"{}\"",
            short(args["text"].as_str().unwrap_or(""), 50)
        ),
        "screen_scroll" => format!("Scroll {}", args["direction"].as_str().unwrap_or("down")),
        "screen_key" => format!("Press {}", args["key"].as_str().unwrap_or("?")),
        "open_app" => format!("Open {}", args["name"].as_str().unwrap_or("?")),
        "run_js" => {
            let code = args["code"].as_str().unwrap_or("");
            let first = code.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
            format!("JavaScript: {}", short(first, 60))
        }
        n => n.replacen('_', ": ", 1),
    }
}

/// What a finished call gives the model and the transcript.
#[derive(Default)]
struct Outcome {
    text: String,
    ok: bool,
    /// A diff for the transcript in place of the text.
    diff: Option<Value>,
    /// What the transcript shows, when not the text: run_js's code and output.
    page: Option<String>,
    /// finish(text) in run_js: the turn ends with this answer.
    finish: Option<String>,
}

impl Outcome {
    fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ok: true,
            ..Self::default()
        }
    }
    fn err(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }
}

impl Inner {
    async fn run_tool(&self, s: &Arc<Session>, def: &ToolDef, args: &Value) -> Outcome {
        let arg = |k: &str| args[k].as_str().unwrap_or_default().to_string();
        let file = |k: &str| inside(&s.dir, &arg(k));
        let r: Res<Outcome> = async {
            match (def.mcp.as_ref(), def.name.as_str()) {
                (Some((i, tool)), _) => {
                    let (_, mcp) = &s.servers[*i];
                    let (text, error) = mcp.call(tool, args.clone()).await?;
                    Ok(if error { Outcome::err(text) } else { Outcome::ok(text) })
                }
                (None, "list_files") => {
                    let dir = file("path")?;
                    let mut names: Vec<String> = std::fs::read_dir(&dir)
                        .map_err(|e| format!("cannot list {}: {e}", arg("path")))?
                        .flatten()
                        .map(|e| {
                            let n = e.file_name().to_string_lossy().to_string();
                            match e.metadata() {
                                Ok(m) if m.is_dir() => format!("{n}/"),
                                Ok(m) => format!("{n} ({} bytes)", m.len()),
                                Err(_) => n,
                            }
                        })
                        .collect();
                    names.sort();
                    Ok(Outcome::ok(if names.is_empty() { "(empty)".into() } else { names.join("\n") }))
                }
                (None, "read_file") => {
                    let path = file("path")?;
                    if std::fs::metadata(&path).map_err(|e| format!("cannot read {}: {e}", arg("path")))?.len() > MAX_TEXT as u64 {
                        return Err(format!("{} is over 2 MB; read parts of it with readFile in run_js.", arg("path")));
                    }
                    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", arg("path")))?;
                    let first = args["first_line"].as_u64().unwrap_or(1).max(1) as usize;
                    let rest: Vec<&str> = text.lines().skip(first - 1).collect();
                    Ok(Outcome::ok(if rest.is_empty() { "(nothing from that line on)".into() } else { rest.join("\n") }))
                }
                (None, "write_file") => {
                    let path = file("path")?;
                    let old = std::fs::read_to_string(&path).ok();
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    let content = arg("content");
                    std::fs::write(&path, &content).map_err(|e| format!("cannot write {}: {e}", arg("path")))?;
                    Ok(Outcome {
                        diff: Some(json!({ "type": "diff", "path": path, "oldText": old, "newText": content })),
                        ..Outcome::ok(format!("Wrote {} ({} bytes).", arg("path"), content.len()))
                    })
                }
                (None, "edit_file") => {
                    let path = file("path")?;
                    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", arg("path")))?;
                    let (old, new) = (arg("old_text"), arg("new_text"));
                    match text.matches(old.as_str()).count() {
                        0 => return Err(format!("old_text is not in {}; read the file and copy the text exactly.", arg("path"))),
                        1 => {}
                        n => return Err(format!("old_text occurs {n} times in {}; include more of the text around it.", arg("path"))),
                    }
                    let edited = text.replacen(old.as_str(), &new, 1);
                    std::fs::write(&path, &edited).map_err(|e| format!("cannot write {}: {e}", arg("path")))?;
                    Ok(Outcome {
                        diff: Some(json!({ "type": "diff", "path": path, "oldText": text, "newText": edited })),
                        ..Outcome::ok(format!("Edited {}.", arg("path")))
                    })
                }
                (None, "delete_file") => {
                    std::fs::remove_file(file("path")?).map_err(|e| format!("cannot delete {}: {e}", arg("path")))?;
                    Ok(Outcome::ok(format!("Deleted {}.", arg("path"))))
                }
                (None, "fetch_url") => self.fetch(&arg("url")).await.map(Outcome::ok),
                (None, "calculate") => calc(&arg("expression")).map(|v| Outcome::ok(number(v))),
                (None, "run_js") => Ok(self.run_js(s, &arg("code")).await),
                (None, "phone_location" | "phone_status" | "speak") => {
                    let device = self.device.clone();
                    let cmd = match def.name.as_str() {
                        "phone_location" => "location",
                        "phone_status" => "status",
                        _ => "speak",
                    };
                    let a = json!({ "text": arg("text") });
                    let v = tokio::task::spawn_blocking(move || device(cmd, a)).await.map_err(|e| e.to_string())??;
                    Ok(Outcome::ok(if v.is_null() || v == json!({}) { "Done.".into() } else { v.to_string() }))
                }
                (None, "screen_read" | "screen_look" | "screen_tap" | "screen_click" | "screen_type" | "screen_scroll" | "screen_swipe" | "screen_pinch" | "screen_key" | "open_app") => {
                    let device = self.device.clone();
                    let element = args["element"].as_u64().or_else(|| {
                        args["element"].as_str().and_then(|v| v.trim().trim_matches(|c| c == '[' || c == ']').parse().ok())
                    });
                    let enter = args["enter"].as_bool().unwrap_or_else(|| args["enter"].as_str().is_some_and(|v| v.trim() == "true"));
                    let (cmd, a) = match def.name.as_str() {
                        "screen_read" => ("screen", json!({})),
                        "screen_look" => ("screenLook", json!({ "question": arg("question"), "part": arg("part") })),
                        n => (
                            "screenAct",
                            {
                                // The gestures' places, `long`, `hold` and `mode` go as the model sent them.
                                let mut a = if args.is_object() { args.clone() } else { json!({}) };
                                for (k, v) in [
                                    ("action", json!(n.trim_start_matches("screen_"))),
                                    ("element", json!(element)),
                                    ("text", json!(arg("text"))),
                                    ("enter", json!(enter)),
                                    ("direction", json!(arg("direction"))),
                                    ("key", json!(arg("key"))),
                                    ("name", json!(arg("name"))),
                                ] {
                                    a[k] = v;
                                }
                                a
                            },
                        ),
                    };
                    let v = tokio::task::spawn_blocking(move || device(cmd, a)).await.map_err(|e| e.to_string())??;
                    let done = v["done"].as_str().unwrap_or_default();
                    let screen = v["screen"].as_str().unwrap_or_default();
                    Ok(Outcome::ok(match (done.is_empty(), screen.is_empty()) {
                        (_, true) => done.to_string(),
                        (true, false) => screen.to_string(),
                        (false, false) => format!("{done}\n\nThe screen now:\n{screen}"),
                    }))
                }
                (None, n) => Err(format!("There is no function {n}.")),
            }
        }
        .await;
        r.unwrap_or_else(Outcome::err)
    }

    async fn fetch(&self, url: &str) -> Res<String> {
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("Only http:// and https:// addresses can be fetched.".into());
        }
        let resp = self
            .http
            .get(url)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| format!("cannot fetch {url}: {}", e.without_url()))?;
        let status = resp.status();
        let html = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("html"));
        let mut body = Vec::new();
        let mut resp = resp;
        while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
            body.extend_from_slice(&chunk);
            if body.len() > 2 << 20 {
                break;
            }
        }
        let text = String::from_utf8_lossy(&body);
        let text = if html {
            html_text(&text)
        } else {
            text.into_owned()
        };
        Ok(format!(
            "HTTP {}\n\n{}",
            status.as_u16(),
            clip(&text, MAX_TEXT)
        ))
    }

    /// run_js: the session's JavaScript, with the long texts named since the
    /// last call, and llm() answered by the same model with a fresh context.
    async fn run_js(&self, s: &Arc<Session>, code: &str) -> Outcome {
        let model = self.model.clone();
        let rt = tokio::runtime::Handle::current();
        let ss = s.clone();
        let llm: crate::repl::LlmFn = Arc::new(move |prompt: String| {
            if ss.cancel.load(Ordering::SeqCst) {
                return Err("Stopped.".into());
            }
            let id =
                (1u64 << 62) | ((ss.key as u64) << 24) | ss.calls.fetch_add(1, Ordering::SeqCst);
            ss.answering.store(id, Ordering::SeqCst);
            ss.emit(json!({ "kind": "status", "text": "The model reads a part (llm)" }));
            let out = Arc::new(Mutex::new(String::new()));
            let o = out.clone();
            let sink: Sink = Arc::new(move |e: Event| {
                if let Event::Delta { content, .. } = e {
                    o.lock().unwrap().push_str(&content);
                }
            });
            // The JavaScript thread is not one of the runtime's, so it may wait here.
            let r = rt.block_on(model.answer(
                id,
                vec![json!({ "role": "user", "content": prompt })],
                "off",
                sink,
            ));
            ss.emit(json!({ "kind": "status", "text": "" }));
            r.map(|_| out.lock().unwrap().trim().to_string())
        });
        let vars = std::mem::take(&mut *s.vars.lock().unwrap());
        let out = s
            .repl
            .run(crate::repl::Job {
                code: code.to_string(),
                vars,
                dir: s.dir.clone(),
                cancel: s.cancel.clone(),
                llm,
                limit: JS_TIME,
            })
            .await;
        let mut text = String::new();
        if !out.printed.is_empty() {
            text.push_str(&out.printed);
        }
        if let Some(v) = &out.value {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!("=> {v}"));
        }
        if let Some(e) = &out.error {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(e);
        }
        if text.is_empty() {
            text = if out.finished.is_some() {
                "Finished.".into()
            } else {
                "(no output)".into()
            };
        }
        let calls = if out.llm_calls > 0 {
            format!("\n\n({} llm calls)", out.llm_calls)
        } else {
            String::new()
        };
        Outcome {
            page: Some(format!("{}\n----\n{text}{calls}", code.trim_end())),
            ok: out.error.is_none(),
            finish: out.finished,
            ..Outcome::ok(text)
        }
    }

    /// The text the model reads for a long message or result: its start and
    /// the name of the variable that holds it all.
    fn name_long(s: &Session, text: String, also: Option<&str>) -> String {
        if text.chars().count() <= LONG {
            return text;
        }
        let n = s.named.fetch_add(1, Ordering::SeqCst) + 1;
        let name = format!("${n}");
        let len = text.chars().count();
        let start: String = text.chars().take(PREVIEW).collect();
        let mut vars = s.vars.lock().unwrap();
        if let Some(a) = also {
            vars.retain(|(k, _)| k != a);
            vars.push((a.to_string(), text.clone()));
        }
        vars.push((name.clone(), text));
        let names = also.map_or(name.clone(), |a| format!("{a} (and {name})"));
        format!(
            "{start}\n\n[{len} characters in all; this is the start. The whole text is in the JavaScript variable {names}: in run_js, look into it ({name}.length, {name}.slice(1500, 4500), {name}.split(\"\\n\"), {name}.match(/.../g)) or give parts of it to llm(question + part) and combine the answers.]"
        )
    }

    /// One user message: model answers and tool calls until the model
    /// answers without a call.
    async fn turn(self: Arc<Self>, s: Arc<Session>, text: String, untrusted: bool) {
        // A voice request starts tainted; a typed one starts clean and may
        // turn tainted when a tool brings in screen or web text.
        s.tainted.store(untrusted, Ordering::SeqCst);
        let text = Self::name_long(&s, text, Some("prompt"));
        s.history
            .lock()
            .unwrap()
            .push(json!({ "role": "user", "content": text }));
        let mut stop = "end_turn";
        let mut error = None;
        let t0 = std::time::Instant::now();
        let (mut read, mut generated) = (0, 0);
        // The calls of the last step that failed: (name, arguments).
        let mut failed: Vec<(String, String)> = Vec::new();
        for step in 0..=MAX_STEPS {
            if step == MAX_STEPS {
                stop = "max_turn_requests";
                break;
            }
            if s.cancel.load(Ordering::SeqCst) {
                stop = "cancelled";
                break;
            }
            let mut messages = vec![json!({ "role": "system", "content": s.system })];
            messages.extend(s.history.lock().unwrap().iter().cloned());
            let id = (1u64 << 62) | ((s.key as u64) << 24) | s.calls.fetch_add(1, Ordering::SeqCst);
            s.answering.store(id, Ordering::SeqCst);
            let content = Arc::new(Mutex::new((String::new(), Shown::default())));
            let thought = Arc::new(Mutex::new(String::new()));
            let sink: Sink = {
                let s = s.clone();
                let content = content.clone();
                let thought = thought.clone();
                Arc::new(move |e: Event| match e {
                    Event::Status { text } => s.emit(json!({ "kind": "status", "text": text })),
                    Event::Delta {
                        content: c,
                        reasoning,
                    } => {
                        if !reasoning.is_empty() {
                            thought.lock().unwrap().push_str(&reasoning);
                            s.update(json!({ "sessionUpdate": "agent_thought_chunk", "content": { "type": "text", "text": reasoning } }));
                        }
                        if !c.is_empty() {
                            let shown = {
                                let mut g = content.lock().unwrap();
                                g.0.push_str(&c);
                                g.1.push(&c)
                            };
                            if !shown.is_empty() {
                                s.update(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": shown } }));
                            }
                        }
                    }
                    _ => {}
                })
            };
            // The session's level, as near as the model now chosen takes.
            let thinking = crate::cloud::fit(*s.thinking.lock().unwrap(), &self.model.levels());
            let r = self.model.answer(id, messages, &thinking, sink).await;
            let (answer, rest) = {
                let mut g = content.lock().unwrap();
                let rest = g.1.finish();
                (g.0.clone(), rest)
            };
            if !rest.is_empty() {
                s.update(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": rest } }));
            }
            s.emit(json!({ "kind": "status", "text": "" }));
            let u = match r {
                Ok(u) => u,
                Err(e) => {
                    trace(|| format!("agent {}: step {step}: model error: {e}", s.key));
                    error = Some(e);
                    break;
                }
            };
            let mut answer = answer;
            let mut calls = parse_calls(&answer, &s.tools);
            // A cloud model may write its call while still thinking and stop
            // there: the call is the step it meant, and history keeps it.
            let thought = std::mem::take(&mut *thought.lock().unwrap());
            if calls.is_empty()
                && answer.trim().is_empty()
                && let Some(i) = thought.find("<tool_call>")
            {
                calls = parse_calls(&thought[i..], &s.tools);
                if !calls.is_empty() {
                    answer = thought[i..].to_string();
                }
            }
            trace(|| {
                let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
                format!(
                    "agent {}: step {step}: {} chars, calls {names:?}, finish {}, prompt {} of {}",
                    s.key,
                    answer.len(),
                    u.finish,
                    u.prompt,
                    u.context
                )
            });
            // A model that only thought, or stopped at once, would otherwise end
            // the turn in silence.
            if answer.trim().is_empty() && !s.cancel.load(Ordering::SeqCst) {
                let why = match u.finish {
                    "length" => "The model reached its length limit before it answered",
                    "content_filter" => "The provider withheld the answer",
                    _ => "The model gave no answer",
                };
                s.update(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text",
                    "text": format!("({why}. Ask again, or try another model or thinking level.)") } }));
            }
            read += u.read;
            generated += u.generated;
            // Size 0 (a cloud model whose window is not known) hides the meter
            // rather than leaving the last model's numbers on it.
            s.update(json!({ "sessionUpdate": "usage_update", "used": u.prompt + u.generated, "size": u.context }));
            s.history
                .lock()
                .unwrap()
                .push(json!({ "role": "assistant", "content": answer }));
            if s.cancel.load(Ordering::SeqCst) {
                stop = "cancelled";
                break;
            }
            if calls.is_empty() {
                break;
            }
            let mut results = Vec::new();
            let mut finish = None;
            let mut failed_now = Vec::new();
            for call in calls {
                let n = s.calls.fetch_add(1, Ordering::SeqCst);
                let id = format!("t{}-{n}", s.key);
                let Some(def) = s.tools.iter().find(|t| t.name == call.name).cloned() else {
                    trace(|| format!("agent {}: no function {}", s.key, call.name));
                    results.push(format!(
                        "There is no function {}. The functions are listed in <tools>.",
                        call.name
                    ));
                    continue;
                };
                let title = title_of(&def, &call.args);
                let locations = call.args["path"]
                    .as_str()
                    .and_then(|p| inside(&s.dir, p).ok())
                    .map(|p| json!([{ "path": p }]))
                    .unwrap_or(json!([]));
                s.update(json!({
                    "sessionUpdate": "tool_call", "toolCallId": id, "title": title, "kind": def.kind,
                    "status": "pending", "rawInput": call.args, "locations": locations,
                }));
                if s.cancel.load(Ordering::SeqCst) {
                    break;
                }
                // A consequential screen action that follows text the user did
                // not type (screen, web, files, voice) asks again, even a tool
                // already allowed for the session.
                let fresh = s.tainted.load(Ordering::SeqCst)
                    && matches!(def.name.as_str(), "open_app" | "screen_type");
                if !s.allow(&def, &id, &title, &call.args, fresh).await {
                    let why = if s.cancel.load(Ordering::SeqCst) {
                        "Stopped."
                    } else {
                        "The user declined this call."
                    };
                    trace(|| format!("agent {}: {}: {why}", s.key, def.name));
                    s.update(json!({ "sessionUpdate": "tool_call_update", "toolCallId": id, "status": "failed",
                        "content": [{ "type": "content", "content": { "type": "text", "text": why } }] }));
                    results.push(why.to_string());
                    continue;
                }
                s.update(json!({ "sessionUpdate": "tool_call_update", "toolCallId": id, "status": "in_progress" }));
                let out = self.run_tool(&s, &def, &call.args).await;
                if out.ok && untrusted_result(&def.name) {
                    s.tainted.store(true, Ordering::SeqCst);
                }
                trace(|| match out.ok {
                    true => format!("agent {}: {}: ok", s.key, def.name),
                    false => format!(
                        "agent {}: {} failed: {}",
                        s.key,
                        def.name,
                        short(&out.text, 300)
                    ),
                });
                let content = match &out.diff {
                    Some(d) if out.ok => json!([d]),
                    _ => {
                        let page = out.page.as_deref().unwrap_or(&out.text);
                        json!([{ "type": "content", "content": { "type": "text", "text": clip(page, FOR_PAGE) } }])
                    }
                };
                s.update(
                    json!({ "sessionUpdate": "tool_call_update", "toolCallId": id,
                    "status": if out.ok { "completed" } else { "failed" }, "content": content }),
                );
                if out.finish.is_some() {
                    finish = out.finish;
                }
                // A screen is read and acted on at once: never a variable.
                let screen = def.name.starts_with("screen_") || def.name == "open_app";
                let mut text = if screen {
                    clip(&out.text, FOR_MODEL)
                } else {
                    clip(&Self::name_long(&s, out.text, None), FOR_MODEL)
                };
                if !out.ok {
                    let key = (call.name.clone(), call.args.to_string());
                    // A small model repeats a failing call word for word until
                    // the turn runs out; say so where it reads.
                    if failed.contains(&key) {
                        text.push_str("\n\nThis is the same call that failed just before, with the same error. Change the call, try another way, or tell the user what went wrong.");
                    }
                    failed_now.push(key);
                }
                results.push(text);
            }
            failed = failed_now;
            if s.cancel.load(Ordering::SeqCst) {
                stop = "cancelled";
                break;
            }
            let back = results
                .iter()
                .map(|r| format!("<tool_response>\n{r}\n</tool_response>"))
                .collect::<Vec<_>>()
                .join("\n");
            s.history
                .lock()
                .unwrap()
                .push(json!({ "role": "user", "content": back }));
            if let Some(answer) = finish {
                s.update(json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": answer } }));
                s.history
                    .lock()
                    .unwrap()
                    .push(json!({ "role": "assistant", "content": answer }));
                break;
            }
        }
        s.busy.store(false, Ordering::SeqCst);
        s.cancel.store(false, Ordering::SeqCst);
        trace(|| {
            format!(
                "agent {}: turn {stop} in {} ms",
                s.key,
                t0.elapsed().as_millis()
            )
        });
        let mut ev = json!({
            "kind": "turn", "stopReason": stop,
            "usage": { "inputTokens": read, "outputTokens": generated },
            "ms": t0.elapsed().as_millis() as u64, "at": now_secs(),
        });
        if let Some(e) = error {
            ev["error"] = e.into();
        }
        s.emit(ev);
    }
}

impl Agents {
    pub fn new(model: Arc<dyn Model>, device: Device, dir: PathBuf) -> Self {
        Self::new_on(Place::Phone, model, device, dir)
    }

    pub fn new_on(place: Place, model: Arc<dyn Model>, device: Device, dir: PathBuf) -> Self {
        Self(Arc::new(Inner {
            model,
            device,
            dir,
            place,
            http: reqwest::Client::builder()
                .user_agent(concat!("tachyon-phone/", env!("CARGO_PKG_VERSION")))
                .connect_timeout(Duration::from_secs(10))
                .build()
                .expect("http client"),
            next: AtomicU32::new(match place {
                Place::Phone => 0,
                Place::Computer => COMPUTER_KEYS,
            }),
            open: Mutex::new(HashMap::new()),
        }))
    }

    fn get(&self, key: u32) -> Res<Arc<Session>> {
        self.0
            .open
            .lock()
            .unwrap()
            .get(&key)
            .cloned()
            .ok_or_else(|| CLOSED.to_string())
    }

    fn kinds(&self) -> Value {
        let missing: Vec<String> = self.0.model.missing().into_iter().collect();
        json!({
            "agents": [{ "id": AGENT_ID, "name": format!("Phone agent ({})", self.0.model.name()) }],
            "missing": missing,
            "cwd": self.0.dir.display().to_string(),
        })
    }

    pub(crate) fn list(&self) -> Value {
        let mut all: Vec<Value> = self
            .0
            .open
            .lock()
            .unwrap()
            .values()
            .map(|s| {
                let mut m = s.meta.lock().unwrap().clone();
                let (busy, ended) = s.state();
                m["busy"] = busy.into();
                m["ended"] = ended.into();
                m
            })
            .collect();
        all.sort_by_key(|m| std::cmp::Reverse(m["key"].as_u64()));
        Value::Array(all)
    }

    pub(crate) async fn open(&self, body: &Value) -> Res<Value> {
        if let Some(m) = self.0.model.missing() {
            return Err(m);
        }
        // A computer's Agent page opens a session in the folder it names.
        let dir = match (self.0.place, body["cwd"].as_str()) {
            (Place::Computer, Some(c)) if Path::new(c).is_absolute() => PathBuf::from(c),
            _ => self.0.dir.clone(),
        };
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot make the workspace: {e}"))?;
        let pet = body["pet"].as_bool().unwrap_or(false);
        let place = self.0.place;
        let mut tools = match (place, pet) {
            (Place::Phone, true) => pet_tools(),
            (Place::Phone, false) => builtins(),
            (Place::Computer, true) => computer_pet_tools(),
            (Place::Computer, false) => computer_tools(),
        };
        let mut servers = Vec::new();
        let mut notes = Vec::new();
        for (url, token) in servers_from(&body["mcp"]) {
            let mcp = Mcp::new(&url, token);
            match tokio::time::timeout(Duration::from_secs(20), mcp.tools()).await {
                Ok(Ok(list)) => {
                    let i = servers.len();
                    let mut label = mcp
                        .name()
                        .map(|n| slug(&n))
                        .filter(|n| !n.is_empty())
                        .unwrap_or_else(|| server_label(&url));
                    if servers.iter().any(|(l, _)| *l == label) {
                        label = format!("{label}{}", i + 1);
                    }
                    for t in &list {
                        tools.push(ToolDef {
                            name: tool_name(&label, &t.name),
                            description: t.description.clone(),
                            schema: t.schema.clone(),
                            kind: "other",
                            ask: true,
                            mcp: Some((i, t.name.clone())),
                        });
                    }
                    let n = list.len();
                    notes.push((
                        "",
                        format!("MCP {label}: {n} tool{}.", if n == 1 { "" } else { "s" }),
                    ));
                    servers.push((label, mcp));
                }
                Ok(Err(e)) => notes.push(("err", format!("MCP {url}: {e}"))),
                Err(_) => notes.push(("err", format!("MCP {url}: no answer in 20 seconds."))),
            }
        }
        let now = body["now"].as_str().unwrap_or_default();
        let key = self.0.next.fetch_add(1, Ordering::SeqCst) + 1;
        let name = match (place, pet) {
            (_, true) => format!("Tachy ({})", self.0.model.name()),
            (Place::Phone, false) => format!("Phone agent ({})", self.0.model.name()),
            (Place::Computer, false) => format!("Tachyon agent ({})", self.0.model.name()),
        };
        let s = Arc::new(Session {
            key,
            system: match place {
                Place::Phone => system_prompt(&tools, &dir, now, pet),
                Place::Computer => computer_prompt(&tools, &dir, now, pet),
            },
            dir: dir.clone(),
            log: Journal::default(),
            meta: Mutex::new(json!({
                "key": key, "agent": AGENT_ID, "name": name, "cwd": dir.display().to_string(),
                "title": if pet { "Tachy" } else { "" }, "started": now_secs(), "pet": pet,
            })),
            busy: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            cancel: Arc::new(AtomicBool::new(false)),
            repl: crate::repl::Repl::new(),
            vars: Mutex::new(Vec::new()),
            named: AtomicU32::new(0),
            answering: AtomicU64::new(0),
            // The composer's last level, so a new session thinks as the last one did.
            thinking: Mutex::new(level(body["thinking"].as_str()).unwrap_or("off")),
            history: Mutex::new(Vec::new()),
            tools,
            servers,
            asks: Mutex::new(HashMap::new()),
            allowed: Mutex::new(HashSet::new()),
            tainted: AtomicBool::new(false),
            calls: AtomicU64::new(0),
        });
        let info = json!({
            "agent": { "name": name, "version": env!("CARGO_PKG_VERSION") },
            "session": { "sessionId": format!("phone-{key}"), "configOptions": s.config(&*self.0.model) },
        });
        s.emit(json!({ "kind": "opened", "info": info }));
        for (level, text) in notes {
            s.emit(json!({ "kind": "note", "level": level, "text": text }));
        }
        self.0.open.lock().unwrap().insert(key, s);
        Ok(json!({ "key": key, "confirm": null, "info": info, "cwd": dir.display().to_string() }))
    }

    pub(crate) fn prompt(&self, key: u32, text: &str) -> Res<()> {
        self.prompt_in(key, text, false)
    }

    /// A prompt whose text came from a voice conversation rather than the
    /// user typing; the turn it starts asks before a consequential screen
    /// action even if that tool was allowed before.
    pub(crate) fn prompt_untrusted(&self, key: u32, text: &str) -> Res<()> {
        self.prompt_in(key, text, true)
    }

    fn prompt_in(&self, key: u32, text: &str, untrusted: bool) -> Res<()> {
        let s = self.get(key)?;
        if text.trim().is_empty() {
            return Err("There is nothing to send.".into());
        }
        if s.busy.swap(true, Ordering::SeqCst) {
            return Err("The agent is still working on the last message.".into());
        }
        {
            let mut meta = s.meta.lock().unwrap();
            if meta["title"] == "" {
                meta["title"] = text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(60)
                    .collect::<String>()
                    .into();
            }
        }
        s.emit(json!({ "kind": "prompt", "text": text }));
        let inner = self.0.clone();
        tauri::async_runtime::spawn(inner.turn(s, text.to_string(), untrusted));
        Ok(())
    }

    pub(crate) fn answer(&self, key: u32, id: &Value, option: &str) -> Res<()> {
        let s = self.get(key)?;
        let id = id.as_str().unwrap_or_default();
        let tx = s
            .asks
            .lock()
            .unwrap()
            .remove(id)
            .ok_or("That question was already answered.")?;
        let _ = tx.send(Some(option.to_string()));
        s.emit(json!({ "kind": "answered", "id": id, "option": option }));
        Ok(())
    }

    pub(crate) fn cancel(&self, key: u32) -> Res<()> {
        let s = self.get(key)?;
        if !s.busy.load(Ordering::SeqCst) {
            return Ok(());
        }
        s.cancel.store(true, Ordering::SeqCst);
        self.0.model.stop(s.answering.load(Ordering::SeqCst));
        let asks: Vec<(String, oneshot::Sender<Option<String>>)> =
            s.asks.lock().unwrap().drain().collect();
        for (id, tx) in asks {
            let _ = tx.send(None);
            s.emit(json!({ "kind": "answered", "id": id, "option": null }));
        }
        Ok(())
    }

    pub(crate) fn option(&self, key: u32, option: &str, value: &str) -> Res<Value> {
        let s = self.get(key)?;
        match option {
            "thinking" => {
                *s.thinking.lock().unwrap() =
                    level(Some(value)).ok_or_else(|| format!("Thinking has no level {value}."))?;
            }
            "model" => {
                if s.busy.load(Ordering::SeqCst) {
                    return Err("Stop the answer first.".into());
                }
                // Every session hears of it, this one too.
                self.choose(value)?;
                return Ok(s.config(&*self.0.model));
            }
            o => return Err(format!("The phone agent has no option {o}.")),
        }
        let c = s.config(&*self.0.model);
        s.update(json!({ "sessionUpdate": "config_option_update", "configOptions": c }));
        Ok(c)
    }

    /// Switches the phone's model, which every open session shares.
    pub(crate) fn choose(&self, id: &str) -> Res<()> {
        self.0.model.choose(id)?;
        let all: Vec<Arc<Session>> = self.0.open.lock().unwrap().values().cloned().collect();
        for o in all {
            let c = o.config(&*self.0.model);
            o.update(json!({ "sessionUpdate": "config_option_update", "configOptions": c }));
        }
        Ok(())
    }

    /// The choices for a session not open yet, as Tachy's panel shows them.
    pub(crate) fn choices(&self, thinking: &str) -> Value {
        choices(&*self.0.model, thinking)
    }

    pub(crate) fn close(&self, key: u32) -> Res<()> {
        let _ = self.cancel(key);
        let s = self.0.open.lock().unwrap().remove(&key).ok_or(CLOSED)?;
        s.closed.store(true, Ordering::SeqCst);
        s.emit(json!({ "kind": "exit", "code": null, "stderr": "" }));
        Ok(())
    }

    pub(crate) async fn events(&self, key: u32, after: u64, limit: Duration) -> Res<Value> {
        let s = self.get(key)?;
        Ok(s.log.wait(after, limit, || s.state()).await)
    }

    /// The calls of a computer's `/agent` API, answered on the phone.
    pub async fn http(&self, method: &str, path: &str, body: &Value) -> Res<Value> {
        let (route, query) = path.split_once('?').unwrap_or((path, ""));
        let q = |k: &str| -> Option<u64> {
            query
                .split('&')
                .find_map(|p| p.strip_prefix(&format!("{k}=")))
                .and_then(|v| v.parse().ok())
        };
        let key = || -> Res<u32> {
            body["key"]
                .as_u64()
                .or_else(|| q("key"))
                .map(|k| k as u32)
                .ok_or_else(|| "Which session?".to_string())
        };
        let done = |r: Res<()>| r.map(|_| json!({}));
        match (method, route) {
            ("GET", "/agent/agents") => Ok(self.kinds()),
            ("GET", "/agent/sessions") => Ok(self.list()),
            ("GET", "/agent/events") => {
                self.events(key()?, q("after").unwrap_or(0), EVENTS_WAIT)
                    .await
            }
            ("POST", "/agent/open") => self.open(body).await,
            ("POST", "/agent/prompt") => {
                done(self.prompt(key()?, body["text"].as_str().unwrap_or_default()))
            }
            ("POST", "/agent/answer") => done(self.answer(
                key()?,
                &body["id"],
                body["option"].as_str().unwrap_or_default(),
            )),
            ("POST", "/agent/cancel") => done(self.cancel(key()?)),
            ("POST", "/agent/option") => self.option(
                key()?,
                body["option"].as_str().unwrap_or_default(),
                body["value"].as_str().unwrap_or_default(),
            ),
            ("POST", "/agent/close") => done(self.close(key()?)),
            _ => Err(format!("The phone agent has no {method} {route}.")),
        }
    }
}

#[tauri::command]
pub async fn phone_local_agent(
    agents: tauri::State<'_, Agents>,
    method: String,
    path: String,
    body: Option<Value>,
) -> Res<Value> {
    agents
        .http(&method, &path, &body.unwrap_or(json!({})))
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tachyon-agent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_calls_in_the_template_s_form_and_the_json_form() {
        let tools = builtins();
        let text = "I'll look.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nnotes/a.md\n</parameter>\n<parameter=first_line>\n3\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=write_file>\n<parameter=path>\nb.txt\n</parameter>\n<parameter=content>\nline 1\n\nline 3\n</parameter>\n</function>\n</tool_call>";
        let calls = parse_calls(text, &tools);
        assert_eq!(
            calls[0],
            Call {
                name: "read_file".into(),
                args: json!({ "path": "notes/a.md", "first_line": 3 })
            }
        );
        assert_eq!(calls[1].args["content"], "line 1\n\nline 3");
        let j = parse_calls(
            "<tool_call>\n{\"name\": \"phone_status\", \"arguments\": {}}\n</tool_call>",
            &tools,
        );
        assert_eq!(
            j,
            [Call {
                name: "phone_status".into(),
                args: json!({})
            }]
        );
        // Cut off by the token limit: what is there still counts.
        let cut = parse_calls(
            "<tool_call>\n<function=list_files>\n<parameter=path>\n.",
            &tools,
        );
        assert_eq!(cut[0].args["path"], ".");
        assert!(parse_calls("no calls here", &tools).is_empty());
    }

    #[test]
    fn the_reader_sees_the_answer_up_to_the_first_call_even_split_across_pieces() {
        let mut s = Shown::default();
        let mut out = String::new();
        for p in [
            "Sure",
            ", reading <to",
            "ol_c",
            "all>\n<function=x>",
            " more",
        ] {
            out.push_str(&s.push(p));
        }
        out.push_str(&s.finish());
        assert_eq!(out, "Sure, reading ");
        let mut s = Shown::default();
        let mut out = s.push("a < b <t");
        out.push_str(&s.finish());
        assert_eq!(out, "a < b <t");
    }

    #[test]
    fn the_calculator_follows_the_usual_rules() {
        let n = |e: &str| number(calc(e).unwrap());
        assert_eq!(n("17*23"), "391");
        assert_eq!(n("2 + 3 * 4 ^ 2 / (1 + 1)"), "26");
        assert_eq!(n("-2^2"), "-4");
        assert_eq!(n("2^3^2"), "512");
        assert_eq!(n("sqrt(16) + abs(-1.5)"), "5.5");
        assert_eq!(n("1_000 % 7"), "6");
        for bad in ["2 +", "(1", "rm(1)", "1 2", ""] {
            assert!(calc(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn servers_go_by_a_name_a_function_may_hold() {
        assert_eq!(server_label("https://tools.example.com/mcp"), "tools");
        assert_eq!(server_label("http://127.0.0.1:8080/mcp"), "mcp");
        assert_eq!(server_label("http://[::1]/mcp"), "mcp");
        assert_eq!(
            tool_name("My Server", "get.weather"),
            "My_Server_get_weather"
        );
    }

    #[test]
    fn paths_stay_in_the_workspace() {
        let d = Path::new("/w");
        assert_eq!(inside(d, "a/b.txt").unwrap(), Path::new("/w/a/b.txt"));
        assert_eq!(inside(d, "").unwrap(), Path::new("/w"));
        assert!(inside(d, "../x").is_err());
        assert!(inside(d, "/etc/passwd").is_err());
        assert!(inside(d, "a/../../x").is_err());
    }

    #[test]
    fn tools_are_listed_as_the_template_lists_them() {
        let p = system_prompt(&builtins()[..1], Path::new("/w"), "", false);
        assert!(p.starts_with("# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"list_files\", \"description\": \"List the files and folders in a folder of your workspace.\", \"parameters\": {\"properties\": {\"path\": {\"description\": "));
        assert!(p.contains("</tools>\n\nIf you choose to call a function ONLY reply"));
        assert_eq!(
            html_text(
                "<html><style>x{}</style><p>Hi &amp; <b>bye</b></p>\n<script>evil()</script></html>"
            ),
            "Hi & bye"
        );
        assert_eq!(
            servers_from(&json!(["https://h.example/mcp tok", "nope", { "url": "http://x/mcp" }])),
            vec![
                (
                    String::from("https://h.example/mcp"),
                    Some(String::from("tok"))
                ),
                (String::from("http://x/mcp"), None)
            ]
        );
    }

    /// A model that answers from a script, one answer per call; an answer
    /// that starts `think:` comes as its thinking.
    struct Scripted(Mutex<Vec<&'static str>>, Mutex<Vec<Vec<Value>>>);

    impl Model for Scripted {
        fn answer(
            &self,
            _id: u64,
            messages: Vec<Value>,
            _t: &str,
            send: Sink,
        ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>> {
            self.1.lock().unwrap().push(messages);
            let next = self.0.lock().unwrap().remove(0);
            Box::pin(async move {
                let (thinks, next) = match next.strip_prefix("think:") {
                    Some(t) => (true, t),
                    None => (false, next),
                };
                for piece in next.split_inclusive(' ') {
                    let (content, reasoning) = if thinks {
                        (String::new(), piece.into())
                    } else {
                        (piece.into(), String::new())
                    };
                    send(Event::Delta { content, reasoning });
                }
                Ok(Usage::default())
            })
        }
        fn stop(&self, _id: u64) {}
        fn missing(&self) -> Option<String> {
            None
        }
        fn name(&self) -> String {
            "scripted".into()
        }
    }

    /// Two models on the phone; records the level each answer thinks at.
    struct Two(Mutex<String>, Mutex<Vec<String>>);

    impl Model for Two {
        fn answer(
            &self,
            _id: u64,
            _messages: Vec<Value>,
            thinking: &str,
            send: Sink,
        ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>> {
            self.1.lock().unwrap().push(thinking.into());
            Box::pin(async move {
                send(Event::Delta {
                    content: "ok".into(),
                    reasoning: String::new(),
                });
                Ok(Usage::default())
            })
        }
        fn stop(&self, _id: u64) {}
        fn missing(&self) -> Option<String> {
            None
        }
        fn name(&self) -> String {
            self.0.lock().unwrap().to_uppercase()
        }
        fn models(&self) -> Vec<(String, String)> {
            vec![("a".into(), "A".into()), ("b".into(), "B".into())]
        }
        fn current(&self) -> String {
            self.0.lock().unwrap().clone()
        }
        fn choose(&self, id: &str) -> Res<()> {
            *self.0.lock().unwrap() = id.into();
            Ok(())
        }
    }

    fn option<'a>(config: &'a Value, id: &str) -> &'a Value {
        config
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["id"] == id)
            .unwrap()
    }

    /// The composer picks the phone's model, for every session, and how long
    /// this session thinks; a new session starts at the level it was given.
    #[test]
    fn the_composer_picks_the_model_and_how_long_to_think() {
        let model = Arc::new(Two(Mutex::new("a".into()), Mutex::new(Vec::new())));
        let agents = Agents::new(
            model.clone(),
            Arc::new(|_, _| Ok(json!({}))),
            scratch("choices"),
        );
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let open = |body: Value| {
                let agents = agents.clone();
                async move { agents.http("POST", "/agent/open", &body).await.unwrap() }
            };
            let one = open(json!({ "thinking": "medium" })).await;
            let two = open(json!({})).await;
            let c = &one["info"]["session"]["configOptions"];
            assert_eq!(option(c, "model")["currentValue"], "a");
            assert_eq!(option(c, "model")["options"].as_array().unwrap().len(), 2);
            assert_eq!(option(c, "thinking")["currentValue"], "medium");
            assert_eq!(
                option(c, "thinking")["options"].as_array().unwrap().len(),
                4
            );
            assert_eq!(
                option(&two["info"]["session"]["configOptions"], "thinking")["currentValue"],
                "off"
            );
            let (k1, k2) = (one["key"].as_u64().unwrap(), two["key"].as_u64().unwrap());

            let set = |key: u64, option: &str, value: &str| {
                let agents = agents.clone();
                let body = json!({ "key": key, "option": option, "value": value });
                async move { agents.http("POST", "/agent/option", &body).await }
            };
            let c = set(k1, "model", "b").await.unwrap();
            assert_eq!(option(&c, "model")["currentValue"], "b");
            assert_eq!(model.current(), "b");
            // The other session hears that the phone's model changed.
            let r = agents
                .http(
                    "GET",
                    &format!("/agent/events?key={k2}&after=0"),
                    &json!({}),
                )
                .await
                .unwrap();
            let last = r["events"]
                .as_array()
                .unwrap()
                .iter()
                .rev()
                .find(|e| e["update"]["sessionUpdate"] == "config_option_update")
                .expect("an update in the other session");
            assert_eq!(
                option(&last["update"]["configOptions"], "model")["currentValue"],
                "b"
            );
            assert!(set(k1, "thinking", "huge").await.is_err());
            set(k2, "thinking", "high").await.unwrap();

            for (key, text) in [(k1, "hi"), (k2, "hey")] {
                agents
                    .http(
                        "POST",
                        "/agent/prompt",
                        &json!({ "key": key, "text": text }),
                    )
                    .await
                    .unwrap();
                let mut after = 0;
                loop {
                    let r = agents
                        .http(
                            "GET",
                            &format!("/agent/events?key={key}&after={after}"),
                            &json!({}),
                        )
                        .await
                        .unwrap();
                    after = r["next"].as_u64().unwrap();
                    if kinds(&r).last().is_some_and(|k| k == "turn") {
                        break;
                    }
                }
            }
        });
        assert_eq!(*model.1.lock().unwrap(), vec!["medium", "high"]);
    }

    /// Gestures reach the phone with their places as the model sent them,
    /// and screen_look goes to the device as `screenLook`.
    #[test]
    fn tachy_on_the_phone_pinches_where_it_is_told_and_looks() {
        let home = scratch("phone-gestures");
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "<tool_call>\n<function=screen_pinch>\n<parameter=zoom>\nout\n</parameter>\n<parameter=x>\n30\n</parameter>\n<parameter=y>\n40.5\n</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=screen_look>\n<parameter=question>\nwhat game\n</parameter>\n</function>\n</tool_call>",
                "Zoomed out on chess.",
            ]),
            Mutex::new(Vec::new()),
        ));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let device: Device = {
            let asked = asked.clone();
            Arc::new(move |cmd, a| {
                asked.lock().unwrap().push((cmd.to_string(), a));
                Ok(json!({ "done": "Zoomed out.", "screen": "App: Chess" }))
            })
        };
        let agents = Agents::new(model.clone(), device, home);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let key = agents.open(&json!({ "pet": true })).await.unwrap()["key"]
                .as_u64()
                .unwrap() as u32;
            agents.prompt(key, "zoom out and tell me the game").unwrap();
            let (mut after, mut seen) = (0, Vec::new());
            while seen.last().is_none_or(|k| k != "turn") {
                let r = agents
                    .events(key, after, Duration::from_secs(5))
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                seen.extend(kinds(&r));
            }
        });
        let asked = asked.lock().unwrap();
        assert_eq!(asked.len(), 2, "{asked:?}");
        let (cmd, a) = &asked[0];
        assert_eq!(cmd, "screenAct");
        assert_eq!(a["action"], "pinch");
        assert_eq!(a["zoom"], "out");
        assert_eq!(a["x"].as_f64(), Some(30.0));
        assert_eq!(a["y"].as_f64(), Some(40.5));
        assert_eq!(asked[1].0, "screenLook");
        assert_eq!(asked[1].1["question"], "what game");
        let calls = model.1.lock().unwrap();
        let system = calls[0][0]["content"].as_str().unwrap();
        for tool in [
            "screen_swipe",
            "screen_pinch",
            "screen_look",
            "quick_settings",
        ] {
            assert!(system.contains(tool), "{tool}");
        }
    }

    fn kinds(ev: &Value) -> Vec<String> {
        ev["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| match e["kind"].as_str().unwrap() {
                "update" => e["update"]["sessionUpdate"].as_str().unwrap().to_string(),
                k => k.to_string(),
            })
            .collect()
    }

    /// The recursive way through a long message: the model reads its start,
    /// works on the variable in JavaScript, asks itself about a part with
    /// llm() and ends the turn with finish().
    #[test]
    fn a_long_message_is_a_variable_the_model_works_on_in_javascript() {
        let dir = scratch("rlm");
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "<tool_call>\n<function=run_js>\n<parameter=code>\nvar head = llm(\"sum up: \" + prompt.slice(0, 10));\nfinish(\"length \" + prompt.length + \", \" + head)\n</parameter>\n</function>\n</tool_call>",
                "all x",
            ]),
            Mutex::new(Vec::new()),
        ));
        let agents = Agents::new(model.clone(), Arc::new(|_, _| Ok(json!({}))), dir);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let key = agents
                .http("POST", "/agent/open", &json!({}))
                .await
                .unwrap()["key"]
                .as_u64()
                .unwrap();
            let long = "x".repeat(5000);
            agents
                .http(
                    "POST",
                    "/agent/prompt",
                    &json!({ "key": key, "text": long }),
                )
                .await
                .unwrap();
            let mut after = 0;
            let mut text = String::new();
            loop {
                let r = agents
                    .http(
                        "GET",
                        &format!("/agent/events?key={key}&after={after}"),
                        &json!({}),
                    )
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                for e in r["events"].as_array().unwrap() {
                    if e["update"]["sessionUpdate"] == "agent_message_chunk" {
                        text.push_str(e["update"]["content"]["text"].as_str().unwrap());
                    }
                }
                if kinds(&r).last().is_some_and(|k| k == "turn") {
                    break;
                }
            }
            assert_eq!(text, "length 5000, all x");
        });
        let calls = model.1.lock().unwrap();
        // The model read the start and the name, not the 5000 characters.
        let first = calls[0].last().unwrap()["content"].as_str().unwrap();
        assert!(
            first.len() < 2200 && first.contains("prompt (and $1)"),
            "{first}"
        );
        // llm() is a fresh context: the part and nothing else.
        assert_eq!(
            calls[1],
            vec![json!({ "role": "user", "content": "sum up: xxxxxxxxxx" })]
        );
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn a_turn_calls_tools_asks_where_it_must_and_feeds_results_back() {
        let dir = scratch("turn");
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "Writing it. <tool_call>\n<function=write_file>\n<parameter=path>\nnote.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=phone_location>\n</function>\n</tool_call>",
                "Saved, and you are at 1, 2.",
            ]),
            Mutex::new(Vec::new()),
        ));
        let device: Device = Arc::new(|cmd, _| {
            assert_eq!(cmd, "location");
            Ok(json!({ "latitude": 1, "longitude": 2 }))
        });
        let agents = Agents::new(model.clone(), device, dir.clone());
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let opened = agents
                .http("POST", "/agent/open", &json!({}))
                .await
                .unwrap();
            let key = opened["key"].as_u64().unwrap();
            agents
                .http(
                    "POST",
                    "/agent/prompt",
                    &json!({ "key": key, "text": "save hello and where am I" }),
                )
                .await
                .unwrap();
            // The location asks first.
            let mut after = 0;
            let mut seen = Vec::new();
            let ask = loop {
                let r = agents
                    .http(
                        "GET",
                        &format!("/agent/events?key={key}&after={after}"),
                        &json!({}),
                    )
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                seen.extend(kinds(&r));
                if let Some(a) = r["events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["kind"] == "permission")
                {
                    break a.clone();
                }
            };
            assert_eq!(ask["toolCall"]["kind"], "other");
            agents
                .http(
                    "POST",
                    "/agent/answer",
                    &json!({ "key": key, "id": ask["id"], "option": "allow_once" }),
                )
                .await
                .unwrap();
            loop {
                let r = agents
                    .http(
                        "GET",
                        &format!("/agent/events?key={key}&after={after}"),
                        &json!({}),
                    )
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                seen.extend(kinds(&r));
                if seen.last().is_some_and(|k| k == "turn") {
                    break;
                }
            }
            let shown: Vec<&str> = seen
                .iter()
                .map(String::as_str)
                .filter(|k| *k != "status")
                .collect();
            assert_eq!(
                shown,
                [
                    "opened",
                    "prompt",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    // after each answer, even with no known window (size 0)
                    "usage_update",
                    "tool_call",
                    "tool_call_update",
                    "tool_call_update",
                    "usage_update",
                    "tool_call",
                    "permission",
                    "answered",
                    "tool_call_update",
                    "tool_call_update",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "agent_message_chunk",
                    "usage_update",
                    "turn",
                ]
            );
            assert_eq!(
                std::fs::read_to_string(dir.join("note.txt")).unwrap(),
                "hello"
            );
            let sessions = agents
                .http("GET", "/agent/sessions", &json!({}))
                .await
                .unwrap();
            assert_eq!(
                (sessions[0]["title"].as_str(), sessions[0]["busy"].as_bool()),
                (Some("save hello and where am I"), Some(false))
            );
            agents
                .http("POST", "/agent/close", &json!({ "key": key }))
                .await
                .unwrap();
            let gone = agents
                .http(
                    "GET",
                    &format!("/agent/events?key={key}&after=0"),
                    &json!({}),
                )
                .await;
            assert_eq!(gone.unwrap_err(), CLOSED);
        });
        // The model saw the results as the template puts them.
        let calls = model.1.lock().unwrap();
        let last = &calls[2];
        assert_eq!(last[0]["role"], "system");
        assert_eq!(last[2]["role"], "assistant");
        assert_eq!(
            last[3]["content"],
            "<tool_response>\nWrote note.txt (5 bytes).\n</tool_response>"
        );
        assert_eq!(
            last[5]["content"],
            "<tool_response>\n{\"latitude\":1,\"longitude\":2}\n</tool_response>"
        );
    }

    #[test]
    fn a_call_written_while_thinking_is_made() {
        let dir = scratch("thought-call");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "a").unwrap();
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "think:Let me look. <tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>",
                "One file.",
            ]),
            Mutex::new(Vec::new()),
        ));
        let device: Device = Arc::new(|_, _| Ok(json!({})));
        let agents = Agents::new(model.clone(), device, dir.clone());
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let said = rt.block_on(async {
            let opened = agents
                .http("POST", "/agent/open", &json!({}))
                .await
                .unwrap();
            let key = opened["key"].as_u64().unwrap();
            let body = json!({ "key": key, "text": "what is here" });
            agents.http("POST", "/agent/prompt", &body).await.unwrap();
            let (mut after, mut said, mut seen) = (0, String::new(), Vec::new());
            while seen.last().is_none_or(|k| k != "turn") {
                let path = format!("/agent/events?key={key}&after={after}");
                let r = agents.http("GET", &path, &json!({})).await.unwrap();
                after = r["next"].as_u64().unwrap();
                seen.extend(kinds(&r));
                for e in r["events"].as_array().unwrap() {
                    if e["update"]["sessionUpdate"] == "agent_message_chunk" {
                        said.push_str(e["update"]["content"]["text"].as_str().unwrap_or(""));
                    }
                }
            }
            assert!(seen.iter().any(|k| k == "tool_call"), "{seen:?}");
            said
        });
        assert_eq!(said, "One file.");
        // The next answer sees the call it made, then its result.
        let calls = model.1.lock().unwrap();
        assert!(
            calls[1][2]["content"]
                .as_str()
                .unwrap()
                .starts_with("<tool_call>")
        );
        assert!(calls[1][3]["content"].as_str().unwrap().contains("a.txt"));
    }

    /// A model with the given thinking levels and nothing else.
    struct Levels(Vec<&'static str>);

    impl Model for Levels {
        fn answer(
            &self,
            _id: u64,
            _messages: Vec<Value>,
            _t: &str,
            _send: Sink,
        ) -> Pin<Box<dyn Future<Output = Res<Usage>> + Send>> {
            Box::pin(async { Ok(Usage::default()) })
        }
        fn stop(&self, _id: u64) {}
        fn missing(&self) -> Option<String> {
            None
        }
        fn name(&self) -> String {
            "levels".into()
        }
        fn levels(&self) -> Vec<String> {
            self.0.iter().map(|l| l.to_string()).collect()
        }
    }

    #[test]
    fn the_composer_offers_only_the_levels_the_model_takes() {
        let ds = choices(&Levels(vec!["off", "low", "high", "max"]), "medium");
        let t = &ds[0];
        assert_eq!(t["currentValue"], "low");
        let offered: Vec<&str> = t["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["value"].as_str().unwrap())
            .collect();
        assert_eq!(offered, ["off", "low", "high", "max"]);
        // No choice at all for a model that has none, or only one.
        assert_eq!(choices(&Levels(vec![]), "high"), json!([]));
        assert_eq!(choices(&Levels(vec!["on"]), "high"), json!([]));
    }

    #[test]
    fn stop_answers_open_questions_and_ends_the_turn() {
        let dir = scratch("stop");
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "<tool_call>\n<function=fetch_url>\n<parameter=url>\nhttps://example.invalid/\n</parameter>\n</function>\n</tool_call>",
            ]),
            Mutex::new(Vec::new()),
        ));
        let agents = Agents::new(model, Arc::new(|_, _| Ok(json!({}))), dir);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let key = agents
                .http("POST", "/agent/open", &json!({}))
                .await
                .unwrap()["key"]
                .as_u64()
                .unwrap();
            agents
                .http(
                    "POST",
                    "/agent/prompt",
                    &json!({ "key": key, "text": "fetch it" }),
                )
                .await
                .unwrap();
            let mut after = 0;
            loop {
                let r = agents
                    .http(
                        "GET",
                        &format!("/agent/events?key={key}&after={after}"),
                        &json!({}),
                    )
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                if kinds(&r).iter().any(|k| k == "permission") {
                    break;
                }
            }
            agents
                .http("POST", "/agent/cancel", &json!({ "key": key }))
                .await
                .unwrap();
            let mut seen = Vec::new();
            loop {
                let r = agents
                    .http(
                        "GET",
                        &format!("/agent/events?key={key}&after={after}"),
                        &json!({}),
                    )
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                for e in r["events"].as_array().unwrap() {
                    seen.push(e.clone());
                }
                if seen.last().is_some_and(|e| e["kind"] == "turn") {
                    break;
                }
            }
            assert_eq!(seen.first().unwrap()["kind"], "answered");
            assert_eq!(seen.last().unwrap()["stopReason"], "cancelled");
        });
    }

    #[test]
    fn on_a_computer_writes_ask_and_the_phone_s_own_tools_are_gone() {
        let tools = computer_tools();
        let ask = |n: &str| tools.iter().find(|t| t.name == n).map(|t| t.ask);
        assert_eq!(ask("phone_location"), None);
        assert_eq!(ask("speak"), None);
        assert_eq!(ask("read_file"), Some(false));
        assert_eq!(ask("write_file"), Some(true));
        assert_eq!(ask("edit_file"), Some(true));
        assert_eq!(ask("delete_file"), Some(true));
        let pet: Vec<String> = computer_pet_tools().into_iter().map(|t| t.name).collect();
        assert!(pet.contains(&"screen_click".to_string()), "{pet:?}");
        assert!(pet.contains(&"screen_look".to_string()), "{pet:?}");
        assert!(!pet.contains(&"screen_tap".to_string()), "{pet:?}");
        assert!(!pet.contains(&"write_file".to_string()), "{pet:?}");
    }

    #[test]
    fn tachy_on_a_computer_reads_its_screen_in_the_folder_it_is_given() {
        let home = scratch("computer-home");
        let folder = scratch("computer-folder");
        let model = Arc::new(Scripted(
            Mutex::new(vec![
                "<tool_call>\n<function=screen_read>\n</function>\n</tool_call>",
                "Notes is open.",
            ]),
            Mutex::new(Vec::new()),
        ));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let device: Device = {
            let asked = asked.clone();
            Arc::new(move |cmd, _| {
                asked.lock().unwrap().push(cmd.to_string());
                Ok(json!({ "screen": "App: Notes" }))
            })
        };
        let agents = Agents::new_on(Place::Computer, model.clone(), device, home);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let said = rt.block_on(async {
            let opened = agents
                .open(&json!({ "pet": true, "cwd": folder.display().to_string() }))
                .await
                .unwrap();
            assert_eq!(opened["cwd"], folder.display().to_string());
            let key = opened["key"].as_u64().unwrap() as u32;
            assert!(key > COMPUTER_KEYS, "{key}");
            agents.prompt(key, "what is open").unwrap();
            let (mut after, mut said, mut seen) = (0, String::new(), Vec::new());
            while seen.last().is_none_or(|k| k != "turn") {
                let r = agents
                    .events(key, after, Duration::from_secs(5))
                    .await
                    .unwrap();
                after = r["next"].as_u64().unwrap();
                seen.extend(kinds(&r));
                for e in r["events"].as_array().unwrap() {
                    if e["update"]["sessionUpdate"] == "agent_message_chunk" {
                        said.push_str(e["update"]["content"]["text"].as_str().unwrap_or(""));
                    }
                }
            }
            said
        });
        assert_eq!(said, "Notes is open.");
        assert_eq!(*asked.lock().unwrap(), ["screen"]);
        let calls = model.1.lock().unwrap();
        let system = calls[0][0]["content"].as_str().unwrap();
        assert!(system.contains("user's computer"), "{system}");
        assert!(!system.contains("user's phone"), "{system}");
        assert!(
            calls[1]
                .iter()
                .any(|m| m.to_string().contains("App: Notes"))
        );
    }
}
