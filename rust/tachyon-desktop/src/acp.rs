//! ACP agents that run on this server, described for any ACP host: Tern, an
//! editor, a gateway that serves a phone. An entry is a program, its
//! arguments and the variables to add to its environment, the shape ACP hosts
//! start agents from. `tachyon-desktop agents --json` prints the list, and
//! Tern's entries come from the same functions, so the two never drift.

use crate::agents::Target;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// Version of the `agents --json` document. Fields may be added within a
/// version; removing one or changing what it means raises the version.
pub const VERSION: u32 = 1;

pub const OMP_ID: &str = "tachyon-omp";
pub const CLAUDE_ID: &str = "tachyon-claude";

/// omp in ACP mode, reading the tachyon profile in `omp_dir`
/// ([`crate::agents::omp_profile`]).
pub fn omp(omp: &Path, t: &Target, omp_dir: &Path) -> Value {
    json!({
        "id": OMP_ID,
        "name": "omp (tachyon)",
        "command": omp.display().to_string(),
        "args": ["--mode", "acp", "--model", format!("tachyon/{}", t.model_id)],
        "env": { "PI_CODING_AGENT_DIR": omp_dir.display().to_string() },
    })
}

/// Claude Code through its ACP adapter, started as `command args`. An empty
/// `ANTHROPIC_API_KEY` keeps a key from the user's shell from taking over.
pub fn claude(command: &Path, args: &[String], t: &Target) -> Value {
    let mut env: Map<String, Value> = crate::agents::claude_env(t).into_iter().collect();
    env.insert("ANTHROPIC_API_KEY".into(), "".into());
    json!({
        "id": CLAUDE_ID,
        "name": "Claude Code (tachyon)",
        "command": command.display().to_string(),
        "args": args,
        "env": env,
    })
}

/// Programs found on this computer.
pub struct Found {
    pub omp: Option<PathBuf>,
    /// `claude-agent-acp` on PATH (`npm i -g @agentclientprotocol/claude-agent-acp`).
    pub claude_acp: Option<PathBuf>,
    /// The adapter script Tern installs from its Agents page, run with `node`.
    pub tern_claude: Option<PathBuf>,
    pub node: Option<PathBuf>,
}

/// The document `agents --json` prints: the server the agents use, the agents
/// that can run here, and a note for each one that cannot.
pub fn document(t: &Target, omp_dir: &Path, found: &Found) -> Value {
    let mut agents = Vec::new();
    let mut missing: Vec<&str> = Vec::new();
    match &found.omp {
        Some(p) => agents.push(omp(p, t, omp_dir)),
        None => missing.push("omp is not on PATH."),
    }
    match (&found.claude_acp, &found.tern_claude, &found.node) {
        (Some(bin), _, _) => agents.push(claude(bin, &[], t)),
        (None, Some(script), Some(node)) => agents.push(claude(node, &[script.display().to_string()], t)),
        (None, Some(_), None) => missing.push("Claude Code: node is not on PATH, and its ACP adapter needs it."),
        (None, None, _) => missing.push(
            "Claude Code: no ACP adapter. Install @agentclientprotocol/claude-agent-acp, or add Claude Code on Tern's Agents page.",
        ),
    }
    for a in &mut agents {
        a["protocol"] = "acp".into();
    }
    json!({
        "version": VERSION,
        "server": { "url": format!("{}/v1", t.base), "model": t.model_id },
        "agents": agents,
        "missing": missing,
    })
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

    fn found() -> Found {
        Found { omp: None, claude_acp: None, tern_claude: None, node: None }
    }

    #[test]
    fn entries_keep_the_documented_fields() {
        let f = Found { omp: Some("/bin/omp".into()), claude_acp: Some("/bin/claude-agent-acp".into()), ..found() };
        let doc = document(&target(), Path::new("/data/omp"), &f);
        assert_eq!(doc["version"], 1);
        assert_eq!(doc["server"], json!({ "url": "http://127.0.0.1:9000/v1", "model": "qwen4-35b" }));
        assert_eq!(doc["missing"], json!([]));
        let agents = doc["agents"].as_array().unwrap();
        assert_eq!(agents.len(), 2);
        for a in agents {
            let mut keys: Vec<&str> = a.as_object().unwrap().keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(keys, ["args", "command", "env", "id", "name", "protocol"]);
            assert_eq!(a["protocol"], "acp");
            assert!(a["env"].as_object().unwrap().values().all(Value::is_string), "{a}");
        }
        assert_eq!(agents[0]["args"], json!(["--mode", "acp", "--model", "tachyon/qwen4-35b"]));
        assert_eq!(agents[0]["env"]["PI_CODING_AGENT_DIR"], "/data/omp");
    }

    #[test]
    fn claude_adapter_on_path_wins_over_terns_copy() {
        let f = Found {
            claude_acp: Some("/bin/claude-agent-acp".into()),
            tern_claude: Some("/tern/index.js".into()),
            node: Some("/bin/node".into()),
            ..found()
        };
        let doc = document(&target(), Path::new("/data/omp"), &f);
        let c = doc["agents"].as_array().unwrap().iter().find(|a| a["id"] == CLAUDE_ID).unwrap().clone();
        assert_eq!(c["command"], "/bin/claude-agent-acp");
        assert_eq!(c["args"], json!([]));
        assert_eq!(c["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000");
        assert_eq!(c["env"]["ANTHROPIC_MODEL"], "qwen4-35b");
        assert_eq!(c["env"]["ANTHROPIC_API_KEY"], "");
    }

    #[test]
    fn terns_adapter_runs_with_node_and_notes_explain_the_rest() {
        let f = Found { tern_claude: Some("/tern/index.js".into()), node: Some("/bin/node".into()), ..found() };
        let doc = document(&target(), Path::new("/data/omp"), &f);
        assert_eq!(doc["agents"][0]["command"], "/bin/node");
        assert_eq!(doc["agents"][0]["args"], json!(["/tern/index.js"]));
        assert_eq!(doc["missing"], json!(["omp is not on PATH."]));

        let doc = document(&target(), Path::new("/data/omp"), &Found { tern_claude: Some("/tern/index.js".into()), ..found() });
        assert_eq!(doc["agents"], json!([]));
        assert_eq!(doc["missing"].as_array().unwrap().len(), 2);
        assert!(doc["missing"][1].as_str().unwrap().contains("node"));
    }
}
