//! An MCP server over stdio that lets a coding agent see and operate the Mac
//! (`tachyon-desktop mac-mcp`). The tools mirror the phone's screen tools; the
//! agent reads the screen as numbered elements and acts on them by number.

use serde_json::{Value, json};
use std::io::{BufRead, Write};

use crate::mac_screen;

/// What the tools do. A trait so the protocol layer is tested without a screen.
pub trait Screen {
    fn read(&self) -> Result<String, String>;
    fn click(&self, element: usize) -> Result<String, String>;
    fn type_text(&self, element: Option<usize>, text: &str, enter: bool) -> Result<String, String>;
    fn key(&self, key: &str) -> Result<String, String>;
    fn scroll(&self, direction: &str, element: Option<usize>) -> Result<String, String>;
    fn open_app(&self, name: &str) -> Result<String, String>;
    fn look(&self, question: &str, part: &str) -> Result<String, String>;
    /// Why every tool refuses to run, if screen control is off.
    fn disabled(&self) -> Option<String> {
        None
    }
}

/// The refusal of a helper no Tachyon app started.
#[cfg(target_os = "macos")]
const NOT_FROM_APP: &str = "tachyon-mac-mcp refused to start: only the Tachyon desktop app may start this screen server. Turn on Settings, Screen control and let Tachyon start it.";

/// `config` is the app's config folder, where the model that looks at the
/// screen is chosen (`cloud.json`); the key comes from the Keychain.
struct MacScreen {
    config: Option<std::path::PathBuf>,
}

impl Screen for MacScreen {
    fn read(&self) -> Result<String, String> {
        mac_screen::read()
    }
    fn click(&self, element: usize) -> Result<String, String> {
        mac_screen::click(element)
    }
    fn type_text(&self, element: Option<usize>, text: &str, enter: bool) -> Result<String, String> {
        mac_screen::type_text(element, text, enter)
    }
    fn key(&self, key: &str) -> Result<String, String> {
        mac_screen::key(key)
    }
    fn scroll(&self, direction: &str, element: Option<usize>) -> Result<String, String> {
        mac_screen::scroll(direction, element)
    }
    fn open_app(&self, name: &str) -> Result<String, String> {
        mac_screen::open_app(name)
    }
    fn look(&self, question: &str, part: &str) -> Result<String, String> {
        let dir = self
            .config
            .as_ref()
            .ok_or("This server was started without --config, so it has no model to look with.")?;
        // Read now: the choice may have changed since this server started.
        let cloud = crate::cloud::Cloud::new(dir, crate::cloud::system_keys(dir));
        tauri::async_runtime::block_on(mac_screen::look(&cloud, question, part))
    }
    fn disabled(&self) -> Option<String> {
        let on = self
            .config
            .as_deref()
            .is_some_and(crate::config::screen_control_enabled);
        (!on).then(|| mac_screen::SCREEN_CONTROL_OFF.to_string())
    }
}

/// The `session/new` entry that makes an ACP agent spawn this server.
#[cfg(target_os = "macos")]
pub fn acp_server(config: &std::path::Path) -> Value {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "tachyon-desktop".into());
    json!({ "name": "mac", "command": exe,
            "args": ["mac-mcp", "--config", config.to_string_lossy()], "env": [] })
}

/// Serves requests from stdin until it closes. Only stderr takes logs: stdout
/// is the protocol channel. A refusal exits with 1.
pub fn serve(args: &[String]) -> i32 {
    // The screen tools are the user's Accessibility grant: any local process
    // running as them could otherwise start this helper and drive the screen.
    #[cfg(target_os = "macos")]
    if !mac_screen::launched_by_app() {
        eprintln!("{NOT_FROM_APP}");
        return 1;
    }
    let config = args
        .iter()
        .position(|a| a == "--config")
        .and_then(|i| args.get(i + 1))
        .map(std::path::PathBuf::from);
    let screen = MacScreen { config };
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut out = std::io::stdout().lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // Bytes, not lines: a stray invalid byte gets a parse error, not the end.
        match input.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = String::from_utf8_lossy(&buf);
        if line.trim().is_empty() {
            continue;
        }
        if let Some(reply) = handle(&screen, &line)
            && writeln!(out, "{reply}").and_then(|_| out.flush()).is_err()
        {
            break;
        }
    }
    eprintln!("tachyon-mac: stdin closed");
    0
}

fn tools() -> Value {
    let n = |d: &str| json!({ "type": "integer", "minimum": 1, "description": d });
    let s = |d: &str| json!({ "type": "string", "description": d });
    json!([
        {
            "name": "screen_read",
            "description": "See what is on the Mac's screen now: every window on it, the front one first, with its app and its buttons, fields and texts, each with a number for the other screen functions. Tachyon's own windows are left out.",
            "inputSchema": { "type": "object", "properties": {} },
        },
        {
            "name": "screen_click",
            "description": "Click an element of the screen by its number from the last screen.",
            "inputSchema": {
                "type": "object",
                "properties": { "element": n("The element's number, as in [12]") },
                "required": ["element"],
            },
        },
        {
            "name": "screen_type",
            "description": "Type text into a text field of the screen, replacing what is in it. With enter true, then press Return. Without an element, the text goes where the cursor is.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "element": n("The field's number; leave out for the field in focus"),
                    "text": s("The text to type"),
                    "enter": { "type": "boolean", "description": "Press Return after typing" },
                },
                "required": ["text"],
            },
        },
        {
            "name": "screen_key",
            "description": "Press a key or a shortcut of the Mac's keyboard: return, escape, tab, space, delete, up, down, left, right, or a combination such as cmd+c, cmd+shift+t.",
            "inputSchema": {
                "type": "object",
                "properties": { "key": s("The key, or modifiers joined with +, such as cmd+shift+t") },
                "required": ["key"],
            },
        },
        {
            "name": "screen_scroll",
            "description": "Scroll the screen, or a list on it, to see more.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "direction": { "type": "string", "enum": ["down", "up", "left", "right"] },
                    "element": n("A list's number; leave out for the window"),
                },
                "required": ["direction"],
            },
        },
        {
            "name": "open_app",
            "description": "Open an app of the Mac by its name, as in the Applications folder.",
            "inputSchema": {
                "type": "object",
                "properties": { "name": s("The app's name, such as Safari or System Settings") },
                "required": ["name"],
            },
        },
        {
            "name": "screen_look",
            "description": "See the Mac's screen as a picture, for what screen_read cannot show: pictures, videos, games, drawings, or how something looks. The model the user chose in Tachyon to look at the screen sees a screenshot and answers the question, or describes the screen; it gives positions as percents from the left and the top. The screenshot goes to that model's provider.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": s("What to find out from the picture; leave out for a description"),
                    "part": { "type": "string", "enum": ["screen", "window"],
                              "description": "The whole screen (the display the front window is on), or the front window alone, larger" },
                },
            },
        },
    ])
}

fn ok(id: &Value, result: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string()
}

fn err(id: &Value, code: i64, message: &str) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }).to_string()
}

fn text_result(r: Result<String, String>) -> Value {
    let (text, is_error) = match r {
        Ok(t) => (t, false),
        Err(e) => (e, true),
    };
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

/// An element number: models sometimes send it as a string.
fn element_arg(args: &Value) -> Result<Option<usize>, String> {
    match args.get("element") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .filter(|&i| i >= 1)
            .map(|i| Some(i as usize))
            .ok_or_else(|| "element must be a whole number from 1".to_string()),
        Some(Value::String(s)) => s
            .trim()
            .trim_matches(['[', ']'])
            .parse::<usize>()
            .ok()
            .filter(|&i| i >= 1)
            .map(Some)
            .ok_or_else(|| "element must be a whole number from 1".to_string()),
        Some(_) => Err("element must be a whole number from 1".into()),
    }
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} is required and must be a string"))
}

/// `None` for an unknown tool, which is a protocol error, not a tool failure.
fn call(screen: &dyn Screen, name: &str, args: &Value) -> Option<Result<String, String>> {
    const NAMES: [&str; 7] = [
        "screen_read",
        "screen_click",
        "screen_type",
        "screen_key",
        "screen_scroll",
        "open_app",
        "screen_look",
    ];
    if !NAMES.contains(&name) {
        return None;
    }
    // Read on every call: the Settings switch takes effect without a restart.
    if let Some(why) = screen.disabled() {
        return Some(Err(why));
    }
    let run = || -> Result<String, String> {
        match name {
            "screen_read" => screen.read(),
            "screen_click" => {
                let n = element_arg(args)?.ok_or("element is required")?;
                screen.click(n)
            }
            "screen_type" => {
                let text = str_arg(args, "text")?;
                let enter = args.get("enter").and_then(Value::as_bool).unwrap_or(false);
                screen.type_text(element_arg(args)?, text, enter)
            }
            "screen_key" => screen.key(str_arg(args, "key")?),
            "screen_scroll" => {
                let d = str_arg(args, "direction")?;
                if !["down", "up", "left", "right"].contains(&d) {
                    return Err("direction must be down, up, left or right".into());
                }
                screen.scroll(d, element_arg(args)?)
            }
            "open_app" => screen.open_app(str_arg(args, "name")?),
            "screen_look" => {
                let text = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or_default();
                screen.look(text("question"), text("part"))
            }
            _ => unreachable!(),
        }
    };
    Some(run())
}

/// One request line to its reply line; `None` for notifications.
fn handle(screen: &dyn Screen, line: &str) -> Option<String> {
    let msg: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Some(err(&Value::Null, -32700, &format!("Parse error: {e}"))),
    };
    let Some(method) = msg.get("method").and_then(Value::as_str) else {
        // A response or garbage from the client; there is nothing to answer.
        return msg
            .get("id")
            .filter(|_| msg.get("result").is_none() && msg.get("error").is_none())
            .map(|id| err(id, -32600, "Invalid request"));
    };
    // No id means a notification, which never gets a reply.
    let id = msg.get("id")?;
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    Some(match method {
        "initialize" => {
            let version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2025-06-18");
            ok(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "tachyon-mac", "version": env!("CARGO_PKG_VERSION") },
                }),
            )
        }
        "ping" => ok(id, json!({})),
        "tools/list" => ok(id, json!({ "tools": tools() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match call(screen, name, &args) {
                Some(r) => ok(id, text_result(r)),
                None => err(id, -32602, &format!("Unknown tool: {name}")),
            }
        }
        _ => err(id, -32601, &format!("Method not found: {method}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Fake {
        calls: Mutex<Vec<String>>,
        off: bool,
    }

    impl Fake {
        fn log(&self, s: String) -> Result<String, String> {
            self.calls.lock().unwrap().push(s.clone());
            if s.starts_with("key fail") {
                Err("boom".into())
            } else {
                Ok(format!("done {s}"))
            }
        }
    }

    impl Screen for Fake {
        fn read(&self) -> Result<String, String> {
            self.log("read".into())
        }
        fn click(&self, e: usize) -> Result<String, String> {
            self.log(format!("click {e}"))
        }
        fn type_text(&self, e: Option<usize>, t: &str, enter: bool) -> Result<String, String> {
            self.log(format!("type {e:?} {t} {enter}"))
        }
        fn key(&self, k: &str) -> Result<String, String> {
            self.log(format!("key {k}"))
        }
        fn scroll(&self, d: &str, e: Option<usize>) -> Result<String, String> {
            self.log(format!("scroll {d} {e:?}"))
        }
        fn open_app(&self, n: &str) -> Result<String, String> {
            self.log(format!("open {n}"))
        }
        fn look(&self, q: &str, part: &str) -> Result<String, String> {
            self.log(format!("look {q} {part}"))
        }
        fn disabled(&self) -> Option<String> {
            self.off.then(|| mac_screen::SCREEN_CONTROL_OFF.to_string())
        }
    }

    fn rpc(f: &Fake, v: Value) -> Option<Value> {
        handle(f, &v.to_string()).map(|s| serde_json::from_str(&s).unwrap())
    }

    fn call_tool(f: &Fake, name: &str, args: Value) -> Value {
        rpc(
            f,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}}),
        )
        .unwrap()
    }

    #[test]
    fn initialize_echoes_the_clients_version() {
        let r = rpc(
            &Fake::default(),
            json!({"jsonrpc":"2.0","id":7,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}),
        )
        .unwrap();
        assert_eq!(r["id"], 7);
        assert_eq!(r["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(r["result"]["serverInfo"]["name"], "tachyon-mac");
        assert!(r["result"]["capabilities"]["tools"].is_object());
    }

    #[test]
    fn notifications_get_no_reply() {
        let f = Fake::default();
        assert!(
            rpc(
                &f,
                json!({"jsonrpc":"2.0","method":"notifications/initialized"})
            )
            .is_none()
        );
        assert!(rpc(&f, json!({"jsonrpc":"2.0","method":"nonsense/other"})).is_none());
    }

    #[test]
    fn ping_and_unknown_method() {
        let f = Fake::default();
        let r = rpc(&f, json!({"jsonrpc":"2.0","id":"a","method":"ping"})).unwrap();
        assert_eq!(r["id"], "a");
        assert!(r["result"].is_object());
        let r = rpc(
            &f,
            json!({"jsonrpc":"2.0","id":2,"method":"resources/list"}),
        )
        .unwrap();
        assert_eq!(r["error"]["code"], -32601);
    }

    #[test]
    fn parse_error_has_null_id() {
        let r: Value = serde_json::from_str(&handle(&Fake::default(), "{nope").unwrap()).unwrap();
        assert_eq!(r["error"]["code"], -32700);
        assert!(r["id"].is_null());
    }

    #[test]
    fn lists_the_six_tools_with_schemas() {
        let r = rpc(
            &Fake::default(),
            json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        )
        .unwrap();
        let names: Vec<&str> = r["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                assert_eq!(t["inputSchema"]["type"], "object");
                t["name"].as_str().unwrap()
            })
            .collect();
        assert_eq!(
            names,
            [
                "screen_read",
                "screen_click",
                "screen_type",
                "screen_key",
                "screen_scroll",
                "open_app",
                "screen_look"
            ]
        );
    }

    #[test]
    fn calls_reach_the_backend() {
        let f = Fake::default();
        let r = call_tool(&f, "screen_click", json!({"element": 3}));
        assert_eq!(r["result"]["isError"], false);
        assert_eq!(r["result"]["content"][0]["text"], "done click 3");
        call_tool(
            &f,
            "screen_type",
            json!({"element": "[4]", "text": "hi", "enter": true}),
        );
        call_tool(&f, "screen_type", json!({"text": "x"}));
        call_tool(&f, "screen_scroll", json!({"direction": "down"}));
        call_tool(&f, "screen_key", json!({"key": "cmd+c"}));
        call_tool(&f, "open_app", json!({"name": "Safari"}));
        call_tool(
            &f,
            "screen_look",
            json!({"question": "what game", "part": "window"}),
        );
        call_tool(&f, "screen_read", json!({}));
        assert_eq!(
            *f.calls.lock().unwrap(),
            [
                "click 3",
                "type Some(4) hi true",
                "type None x false",
                "scroll down None",
                "key cmd+c",
                "open Safari",
                "look what game window",
                "read"
            ]
        );
    }

    #[test]
    fn backend_failure_is_a_tool_error() {
        let r = call_tool(&Fake::default(), "screen_key", json!({"key": "fail"}));
        assert_eq!(r["result"]["isError"], true);
        assert_eq!(r["result"]["content"][0]["text"], "boom");
    }

    #[test]
    fn every_tool_refuses_while_screen_control_is_off() {
        let f = Fake {
            off: true,
            ..Default::default()
        };
        for (name, args) in [
            ("screen_read", json!({})),
            ("screen_click", json!({"element": 1})),
            ("screen_type", json!({"text": "x"})),
            ("screen_key", json!({"key": "return"})),
            ("screen_scroll", json!({"direction": "down"})),
            ("open_app", json!({"name": "Safari"})),
            ("screen_look", json!({"question": "what"})),
        ] {
            let r = call_tool(&f, name, args);
            assert_eq!(r["result"]["isError"], true, "{name}");
            assert_eq!(
                r["result"]["content"][0]["text"],
                mac_screen::SCREEN_CONTROL_OFF,
                "{name}"
            );
        }
        assert!(
            f.calls.lock().unwrap().is_empty(),
            "nothing reached the screen"
        );
    }

    #[test]
    fn bad_arguments_are_tool_errors_and_never_reach_the_backend() {
        let f = Fake::default();
        for (name, args) in [
            ("screen_click", json!({})),
            ("screen_click", json!({"element": 0})),
            ("screen_click", json!({"element": -2})),
            ("screen_type", json!({"element": 1})),
            ("screen_scroll", json!({"direction": "sideways"})),
            ("open_app", json!({"name": 5})),
        ] {
            let r = call_tool(&f, name, args);
            assert_eq!(r["result"]["isError"], true, "{name}");
        }
        assert!(f.calls.lock().unwrap().is_empty());
    }

    #[test]
    fn unknown_tool_is_a_protocol_error() {
        let r = call_tool(&Fake::default(), "screen_tap", json!({}));
        assert_eq!(r["error"]["code"], -32602);
    }

    // `acp_server` exists only on macOS: the screen control it names is the
    // Mac's.
    #[cfg(target_os = "macos")]
    #[test]
    fn acp_entry_names_the_subcommand() {
        let e = acp_server(std::path::Path::new("/conf"));
        assert_eq!(e["name"], "mac");
        // The folder holds the choice of the model that looks at the screen.
        assert_eq!(e["args"], json!(["mac-mcp", "--config", "/conf"]));
        assert_eq!(e["env"], json!([]));
        assert!(e["command"].as_str().is_some_and(|c| !c.is_empty()));
    }
}
