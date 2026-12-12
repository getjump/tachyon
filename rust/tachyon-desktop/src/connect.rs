//! Makes an agent use tachyon by default, by writing its own config, and
//! takes it back. Each change keeps a copy of the file as it was
//! (`<file>.before-tachyon`, written once) and a record of the values it
//! replaced, so disconnecting restores them and leaves later edits alone.
//!
//! - Claude Code: the `env` block of `~/.claude/settings.json`.
//! - Codex: `model_provider` and `model` at the top of `~/.codex/config.toml`
//!   (lines it replaces are commented out and come back on disconnect) and a
//!   `[model_providers.tachyon]` table, both between marker comments.
//! - OpenCode: `provider.tachyon` and `model` in `opencode.json`. A config
//!   with comments (`.jsonc`) is left alone; the snippet covers it.

use crate::agents::{self, Target};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

pub const AGENTS: [&str; 3] = ["claude", "codex", "opencode"];
const BEGIN: &str = "# >>> tachyon: added by the Tachyon app, remove it there";
const END: &str = "# <<< tachyon";
const PARKED: &str = " # parked by tachyon";

pub fn file(id: &str, home: &Path) -> Option<PathBuf> {
    match id {
        "claude" => Some(home.join(".claude/settings.json")),
        "codex" => Some(
            std::env::var_os("CODEX_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".codex"))
                .join("config.toml"),
        ),
        "opencode" => {
            let dir = std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".config"))
                .join("opencode");
            let jsonc = dir.join("opencode.jsonc");
            Some(if jsonc.exists() && !dir.join("opencode.json").exists() {
                jsonc
            } else {
                dir.join("opencode.json")
            })
        }
        _ => None,
    }
}

fn backup(path: &Path) -> Result<(), String> {
    let mut b = path.as_os_str().to_owned();
    b.push(".before-tachyon");
    let b = PathBuf::from(b);
    if path.exists() && !b.exists() {
        std::fs::copy(path, &b).map_err(|e| format!("cannot back up {}: {e}", path.display()))?;
    }
    Ok(())
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    backup(path)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tachyon-tmp");
    let tmp = PathBuf::from(tmp);
    crate::config::replace_owner_only(path, &tmp, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn read_json(path: &Path) -> Result<Value, String> {
    match std::fs::read_to_string(path) {
        Ok(t) if t.trim().is_empty() => Ok(json!({})),
        Ok(t) => serde_json::from_str(&t).map_err(|_| {
            format!("{} has comments or is not plain JSON, so Tachyon does not rewrite it. Copy the snippet instead.", path.display())
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(json!({})),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

/// `/a/b` style paths into nested objects, created on the way.
fn slot<'a>(root: &'a mut Value, path: &str) -> Option<(&'a mut Map<String, Value>, String)> {
    let mut parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    let last = parts.pop()?.to_string();
    let mut cur = root;
    for p in parts {
        let obj = cur.as_object_mut()?;
        cur = obj.entry(p).or_insert_with(|| json!({}));
    }
    Some((cur.as_object_mut()?, last))
}

/// The JSON values an agent gets, by path.
fn json_values(id: &str, t: &Target) -> Vec<(String, Value)> {
    match id {
        "claude" => agents::claude_env(t)
            .into_iter()
            .map(|(k, v)| (format!("/env/{k}"), v))
            .collect(),
        "opencode" => {
            let c = agents::opencode_config(t);
            let mut v = vec![
                (
                    "/provider/tachyon".to_string(),
                    c["provider"]["tachyon"].clone(),
                ),
                ("/model".into(), c["model"].clone()),
            ];
            if let Some(m) = c.pointer("/mcp/tachyon") {
                v.push(("/mcp/tachyon".into(), m.clone()));
            }
            v
        }
        _ => vec![],
    }
}

fn codex_top(t: &Target) -> String {
    format!(
        "{BEGIN}\nmodel_provider = \"tachyon\"\nmodel = \"{}\"\n{END}\n",
        t.model_id
    )
}

fn codex_table(t: &Target) -> String {
    let auth = if t.key == "local" {
        String::new()
    } else {
        format!(
            "http_headers = {{ \"Authorization\" = \"Bearer {}\" }}\n",
            t.key
        )
    };
    format!(
        "{BEGIN}\n[model_providers.tachyon]\nname = \"tachyon\"\nbase_url = \"{}/v1\"\nwire_api = \"responses\"\n{auth}{END}\n",
        t.base
    )
}

/// Removes the marked blocks and brings parked lines back.
pub fn codex_strip(text: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in text.lines() {
        if line == BEGIN {
            inside = true;
        } else if inside {
            inside = line != END;
        } else if let Some(orig) = line.strip_prefix("# ").and_then(|l| l.strip_suffix(PARKED)) {
            out.push_str(orig);
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn is_table(line: &str) -> bool {
    line.trim_start().starts_with('[')
}

fn top_key(line: &str) -> Option<&str> {
    let l = line.trim_start();
    if l.starts_with('#') {
        return None;
    }
    let (k, _) = l.split_once('=')?;
    Some(k.trim())
}

pub fn codex_apply(text: &str, t: &Target) -> Result<String, String> {
    let clean = codex_strip(text);
    if clean
        .lines()
        .any(|l| l.trim() == "[model_providers.tachyon]")
    {
        return Err(
            "config.toml already defines [model_providers.tachyon]. Remove it or edit it by hand."
                .into(),
        );
    }
    let mut out = codex_top(t);
    let mut top = true;
    for line in clean.lines() {
        if is_table(line) {
            top = false;
        }
        if top && matches!(top_key(line), Some("model" | "model_provider")) {
            out.push_str(&format!("# {line}{PARKED}\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !out.ends_with("\n\n") {
        out.push('\n');
    }
    out.push_str(&codex_table(t));
    Ok(out)
}

fn codex_connected(text: &str, t: &Target) -> Option<bool> {
    text.contains(BEGIN)
        .then(|| text.contains(&codex_top(t)) && text.contains(&codex_table(t)))
}

#[derive(serde::Serialize, Clone, Debug)]
pub struct Status {
    pub id: &'static str,
    pub file: String,
    pub connected: bool,
    /// Connected, but to another address, model or key.
    pub stale: bool,
    /// Why it cannot be connected, if it cannot.
    pub blocked: Option<String>,
}

pub fn status(id: &'static str, home: &Path, t: &Target, record: Option<&Value>) -> Status {
    let path = file(id, home).unwrap_or_default();
    let mut s = Status {
        id,
        file: path.display().to_string(),
        connected: false,
        stale: false,
        blocked: None,
    };
    if id == "codex" {
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                if let Some(fresh) = codex_connected(&text, t) {
                    s.connected = true;
                    s.stale = !fresh;
                }
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => s.blocked = Some(e.to_string()),
            Err(_) => {}
        }
        return s;
    }
    match read_json(&path) {
        Ok(v) => {
            if record.is_some() {
                s.connected = true;
                s.stale = json_values(id, t)
                    .iter()
                    .any(|(p, want)| v.pointer(p) != Some(want));
            }
        }
        Err(e) => s.blocked = Some(e),
    }
    s
}

/// Writes the agent's config. Returns the record to keep for disconnecting.
pub fn connect(id: &str, home: &Path, t: &Target, record: Option<&Value>) -> Result<Value, String> {
    let path = file(id, home).ok_or("unknown agent")?;
    if id == "codex" {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        write(&path, &codex_apply(&text, t)?)?;
        return Ok(json!({ "file": path.display().to_string() }));
    }
    let mut v = read_json(&path)?;
    if !v.is_object() {
        return Err(format!("{} is not a JSON object.", path.display()));
    }
    let mut prev: Map<String, Value> = record
        .and_then(|r| r["prev"].as_object().cloned())
        .unwrap_or_default();
    for (p, want) in json_values(id, t) {
        let (obj, key) = slot(&mut v, &p)
            .ok_or_else(|| format!("{} has an unexpected shape at {p}.", path.display()))?;
        let old = obj.insert(key, want);
        prev.entry(p).or_insert(old.unwrap_or(Value::Null));
    }
    write(&path, &(serde_json::to_string_pretty(&v).unwrap() + "\n"))?;
    Ok(json!({ "file": path.display().to_string(), "prev": prev }))
}

/// Puts back what `connect` replaced.
pub fn disconnect(id: &str, home: &Path, record: Option<&Value>) -> Result<(), String> {
    let path = file(id, home).ok_or("unknown agent")?;
    if id == "codex" {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        return write(&path, &codex_strip(&text));
    }
    let mut v = read_json(&path)?;
    let prev = record
        .and_then(|r| r["prev"].as_object())
        .cloned()
        .unwrap_or_default();
    for (p, old) in prev {
        if let Some((obj, key)) = slot(&mut v, &p) {
            if old.is_null() {
                obj.remove(&key);
            } else {
                obj.insert(key, old);
            }
        }
    }
    for parent in ["/env", "/provider", "/mcp"] {
        if v.pointer(parent)
            .and_then(Value::as_object)
            .is_some_and(Map::is_empty)
        {
            v.as_object_mut().map(|o| o.remove(&parent[1..]));
        }
    }
    write(&path, &(serde_json::to_string_pretty(&v).unwrap() + "\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(base: &str) -> Target {
        Target {
            base: base.into(),
            model_id: "qwen4-35b".into(),
            mcp: false,
            mcp_token: None,
            cli: "tachyon-cli".into(),
            key: "local".into(),
        }
    }

    #[test]
    fn codex_parks_top_level_model_and_restores_it() {
        let orig = "model = \"gpt-5.5\"\nsandbox_mode = \"workspace-write\"\n\n[projects.\"/x\"]\nmodel = \"keep\"\n";
        let t = target("http://127.0.0.1:9000");
        let done = codex_apply(orig, &t).unwrap();
        assert!(done.starts_with(BEGIN));
        assert!(done.contains("# model = \"gpt-5.5\" # parked by tachyon"));
        assert!(done.contains("[projects.\"/x\"]\nmodel = \"keep\""));
        assert!(done.contains("base_url = \"http://127.0.0.1:9000/v1\""));
        assert_eq!(codex_connected(&done, &t), Some(true));
        assert_eq!(
            codex_connected(&done, &target("http://127.0.0.1:9100")),
            Some(false)
        );
        assert_eq!(codex_apply(&done, &t).unwrap(), done);
        assert_eq!(codex_strip(&done).trim_end(), orig.trim_end());
        assert!(codex_apply("[model_providers.tachyon]\nname = \"x\"\n", &t).is_err());
    }

    #[test]
    fn json_agents_round_trip() {
        let home = std::env::temp_dir().join(format!("tachyon-connect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let path = file("claude", &home).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let orig = json!({ "model": "opus", "env": { "CLAUDE_CODE_SUBAGENT_MODEL": "sonnet", "MINE": "1" } });
        std::fs::write(&path, orig.to_string()).unwrap();
        let t = target("http://127.0.0.1:9000");
        let rec = connect("claude", &home, &t, None).unwrap();
        let v = read_json(&path).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000");
        assert_eq!(v["env"]["CLAUDE_CODE_SUBAGENT_MODEL"], "qwen4-35b");
        assert_eq!(v["env"]["MINE"], "1");
        assert!(!status("claude", &home, &t, Some(&rec)).stale);
        assert!(
            status(
                "claude",
                &home,
                &target("http://127.0.0.1:9100"),
                Some(&rec)
            )
            .stale
        );
        let rec = connect(
            "claude",
            &home,
            &target("http://127.0.0.1:9100"),
            Some(&rec),
        )
        .unwrap();
        assert_eq!(rec["prev"]["/env/CLAUDE_CODE_SUBAGENT_MODEL"], "sonnet");
        disconnect("claude", &home, Some(&rec)).unwrap();
        assert_eq!(read_json(&path).unwrap(), orig);
        assert!(path.with_extension("json.before-tachyon").exists());

        let oc = file("opencode", &home).unwrap();
        let rec = connect("opencode", &home, &t, None).unwrap();
        assert_eq!(read_json(&oc).unwrap()["model"], "tachyon/qwen4-35b");
        disconnect("opencode", &home, Some(&rec)).unwrap();
        assert_eq!(read_json(&oc).unwrap(), json!({}));
        std::fs::write(&oc, "{ // mine\n}").unwrap();
        assert!(connect("opencode", &home, &t, None).is_err());
        let _ = std::fs::remove_dir_all(&home);
    }
}
