//! Tern (a terminal with an agent chat) runs coding agents over ACP. Its
//! `settings.json` lists extra agents under `agents.custom`, each a command,
//! its arguments and its environment. This module adds agents there that
//! point at the tachyon server, and removes them again; every other setting
//! and custom agent is kept as it is.

use crate::acp::{self, CLAUDE_ID, OMP_ID};
use crate::agents::Target;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

const OURS: [&str; 2] = [OMP_ID, CLAUDE_ID];

/// Tern's data folder: the one holding `settings.json`.
pub fn dir() -> Option<PathBuf> {
    let base = dirs::config_dir()?;
    ["Tern", "tern"]
        .iter()
        .map(|n| base.join(n))
        .find(|d| d.is_dir())
}

pub fn app_installed() -> bool {
    cfg!(target_os = "macos") && Path::new("/Applications/Tern.app").exists() || dir().is_some()
}

/// The ACP adapter for Claude Code that Tern installs from its Agents page.
pub fn claude_adapter(tern: &Path) -> Option<PathBuf> {
    let root = tern.join("agents/claude");
    let bin = std::fs::read_to_string(root.join("installed.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("bin").and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| {
            "node_modules/@agentclientprotocol/claude-agent-acp/dist/index.js".into()
        });
    let p = root.join(bin);
    p.is_file().then_some(p)
}

pub struct Tools {
    pub omp: Option<PathBuf>,
    pub node: Option<PathBuf>,
}

/// The custom agents for this server, and a note for each one that could not
/// be made.
pub fn entries(
    tern: &Path,
    t: &Target,
    omp_dir: &Path,
    tools: &Tools,
) -> (Vec<Value>, Vec<String>) {
    let mut out = Vec::new();
    let mut missing = Vec::new();
    match &tools.omp {
        Some(omp) => out.push(acp::omp(omp, t, omp_dir)),
        None => missing.push("omp is not on PATH.".to_string()),
    }
    match (claude_adapter(tern), &tools.node) {
        (Some(adapter), Some(node)) => {
            out.push(acp::claude(node, &[adapter.display().to_string()], t))
        }
        (None, _) => {
            missing.push("Install the Claude Code adapter on Tern's Agents page first.".to_string())
        }
        (_, None) => missing.push("node is not on PATH.".to_string()),
    }
    (out, missing)
}

fn read(path: &Path) -> Result<Value, String> {
    match std::fs::read_to_string(path) {
        Ok(text) if text.trim().is_empty() => Ok(json!({})),
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("{} is not valid JSON: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(json!({})),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

fn custom(v: &Value) -> Vec<Value> {
    v.pointer("/agents/custom")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn is_ours(a: &Value) -> bool {
    a.get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| OURS.contains(&id))
}

#[derive(Serialize)]
pub struct State {
    pub found: bool,
    /// Our agents present in Tern's settings, by name.
    pub added: Vec<String>,
    /// Present but pointing at another address, model or program.
    pub stale: bool,
    pub missing: Vec<String>,
    pub error: Option<String>,
}

pub fn state(tern: Option<&Path>, want: &[Value], missing: Vec<String>) -> State {
    let Some(tern) = tern else {
        return State {
            found: app_installed(),
            added: vec![],
            stale: false,
            missing,
            error: None,
        };
    };
    match read(&tern.join("settings.json")) {
        Ok(v) => {
            let have: Vec<Value> = custom(&v).into_iter().filter(is_ours).collect();
            let stale = !have.is_empty()
                && (have.len() != want.len() || have.iter().any(|h| !want.contains(h)));
            State {
                found: true,
                added: have
                    .iter()
                    .filter_map(|a| a.get("name").and_then(Value::as_str).map(String::from))
                    .collect(),
                stale,
                missing,
                error: None,
            }
        }
        Err(e) => State {
            found: true,
            added: vec![],
            stale: false,
            missing,
            error: Some(e),
        },
    }
}

/// Puts `want` in place of our agents (an empty `want` removes them) and
/// writes the file atomically. The first change keeps a copy of the file as
/// it was, next to it.
pub fn apply(tern: &Path, want: &[Value]) -> Result<(), String> {
    let path = tern.join("settings.json");
    let mut v = read(&path)?;
    if !v.is_object() {
        return Err(format!("{} is not a JSON object.", path.display()));
    }
    let mut list: Vec<Value> = custom(&v).into_iter().filter(|a| !is_ours(a)).collect();
    list.extend(want.iter().cloned());
    let root = v.as_object_mut().unwrap();
    let agents = root
        .entry("agents")
        .or_insert_with(|| Value::Object(Map::new()));
    if !agents.is_object() {
        return Err("Tern's `agents` setting is not an object.".into());
    }
    agents
        .as_object_mut()
        .unwrap()
        .insert("custom".into(), Value::Array(list));
    let backup = tern.join("settings.json.before-tachyon");
    if path.exists() && !backup.exists() {
        std::fs::copy(&path, &backup)
            .map_err(|e| format!("cannot back up {}: {e}", path.display()))?;
    }
    let text = serde_json::to_string_pretty(&v).unwrap() + "\n";
    let tmp = tern.join(".settings.json.tachyon-tmp");
    crate::config::replace_owner_only(&path, &tmp, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target {
            base: "http://127.0.0.1:9000".into(),
            model_id: "qwen4-35b".into(),
            mcp: false,
            mcp_token: None,
            cli: "tachyon-cli".into(),
            key: "local".into(),
        }
    }

    fn fixture() -> (PathBuf, Vec<Value>) {
        let dir = std::env::temp_dir().join(format!(
            "tachyon-tern-{}-{}",
            std::process::id(),
            rand_suffix()
        ));
        let adapter =
            dir.join("agents/claude/node_modules/@agentclientprotocol/claude-agent-acp/dist");
        std::fs::create_dir_all(&adapter).unwrap();
        std::fs::write(adapter.join("index.js"), "").unwrap();
        let tools = Tools {
            omp: Some("/bin/omp".into()),
            node: Some("/bin/node".into()),
        };
        let (want, missing) = entries(&dir, &target(), Path::new("/data/omp"), &tools);
        assert!(missing.is_empty(), "{missing:?}");
        (dir, want)
    }

    fn rand_suffix() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    }

    #[test]
    fn apply_keeps_other_settings_and_agents_and_removes_cleanly() {
        let (dir, want) = fixture();
        let original = json!({
            "theme": "Dark",
            "agents": { "auto_acp": true, "custom": [{ "id": "mine", "name": "Mine", "command": "/x", "args": [], "env": {} }] }
        });
        std::fs::write(
            dir.join("settings.json"),
            serde_json::to_string(&original).unwrap(),
        )
        .unwrap();

        apply(&dir, &want).unwrap();
        let v = read(&dir.join("settings.json")).unwrap();
        assert_eq!(v["theme"], "Dark");
        assert_eq!(v["agents"]["auto_acp"], true);
        let ids: Vec<_> = custom(&v)
            .iter()
            .map(|a| a["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids, ["mine", OMP_ID, CLAUDE_ID]);
        assert!(dir.join("settings.json.before-tachyon").exists());
        let s = state(Some(&dir), &want, vec![]);
        assert_eq!(s.added.len(), 2);
        assert!(!s.stale);

        apply(&dir, &want).unwrap();
        assert_eq!(custom(&read(&dir.join("settings.json")).unwrap()).len(), 3);

        let moved = entries(
            &dir,
            &Target {
                base: "http://127.0.0.1:9100".into(),
                ..target()
            },
            Path::new("/data/omp"),
            &Tools {
                omp: Some("/bin/omp".into()),
                node: Some("/bin/node".into()),
            },
        )
        .0;
        assert!(state(Some(&dir), &moved, vec![]).stale);

        apply(&dir, &[]).unwrap();
        let v = read(&dir.join("settings.json")).unwrap();
        assert_eq!(custom(&v).len(), 1);
        assert_eq!(v["theme"], "Dark");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn claude_points_at_the_server_and_omp_runs_acp() {
        let (dir, want) = fixture();
        let claude = want.iter().find(|a| a["id"] == CLAUDE_ID).unwrap();
        assert_eq!(claude["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000");
        assert_eq!(claude["env"]["ANTHROPIC_API_KEY"], "");
        let omp = want.iter().find(|a| a["id"] == OMP_ID).unwrap();
        assert_eq!(omp["args"][0], "--mode");
        assert_eq!(omp["args"][1], "acp");
        assert_eq!(omp["env"]["PI_CODING_AGENT_DIR"], "/data/omp");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn invalid_settings_are_not_overwritten() {
        let (dir, want) = fixture();
        std::fs::write(dir.join("settings.json"), "{ not json").unwrap();
        assert!(apply(&dir, &want).is_err());
        assert_eq!(
            std::fs::read_to_string(dir.join("settings.json")).unwrap(),
            "{ not json"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
