use crate::settings::shell_quote;
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Target {
    /// `http://host:port`, no trailing slash, no `/v1`.
    pub base: String,
    pub model_id: String,
    pub mcp: bool,
    pub mcp_token: Option<String>,
    pub cli: String,
    /// API key the server expects: `local` for this computer, the share
    /// token for a server shared by another Tachyon app.
    pub key: String,
}

impl Target {
    fn v1(&self) -> String {
        format!("{}/v1", self.base)
    }
    fn mcp_url(&self) -> String {
        format!("{}/mcp", self.base)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Snippet {
    pub title: String,
    pub lang: &'static str,
    pub text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Launch {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub unset: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Agent {
    pub id: &'static str,
    pub name: &'static str,
    pub wire: &'static str,
    pub note: String,
    pub binary: Option<&'static str>,
    pub installed: bool,
    pub launch: Option<Launch>,
    pub snippets: Vec<Snippet>,
}

fn snip(title: &str, lang: &'static str, text: impl Into<String>) -> Snippet {
    Snippet {
        title: title.into(),
        lang,
        text: text.into(),
    }
}

pub fn command_line(l: &Launch) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (k, v) in &l.env {
        parts.push(format!("{k}={}", shell_quote(v)));
    }
    parts.push(shell_quote(&l.program));
    parts.extend(l.args.iter().map(|a| shell_quote(a)));
    let line = parts.join(" ");
    if l.unset.is_empty() {
        line
    } else {
        format!(
            "env {} {line}",
            l.unset
                .iter()
                .map(|u| format!("-u {u}"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}

/// The `tachyon` entry of omp's `providers:` map, each line indented by
/// `pad`. `x-tachyon-session` carries omp's session id, so the server keys
/// its prefix cache per session.
pub fn omp_provider(t: &Target, pad: &str) -> String {
    let auth = if t.key == "local" {
        "auth: none".to_string()
    } else {
        format!("apiKey: {}", t.key)
    };
    let entry = format!(
        "tachyon:\n  baseUrl: {v1}\n  api: openai-completions\n  {auth}\n  models:\n    - id: {id}\n      name: {id} (tachyon)\n      api: openai-completions\n      reasoning: true\n      input: [text]\n      supportsTools: true\n      cost:\n        input: 0\n        output: 0\n        cacheRead: 0\n        cacheWrite: 0\n      contextWindow: 32768\n      maxTokens: 8192\n      compat:\n        sessionHeader: x-tachyon-session\n",
        v1 = t.v1(),
        id = t.model_id
    );
    entry.lines().map(|l| format!("{pad}{l}\n")).collect()
}

pub fn omp_profile(dir: &Path, t: &Target) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let models = format!("providers:\n{}", omp_provider(t, "  "));
    crate::config::write_private(&dir.join("models.yml"), models.as_bytes())?;
    let cfg = dir.join("config.yml");
    if !cfg.exists() {
        std::fs::write(
            cfg,
            format!(
                "defaultThinkingLevel: high\nmodelRoles:\n  default: tachyon/{id}\n  smol: tachyon/{id}:low\ntools:\n  format: qwen3\ntask:\n  maxConcurrency: 1\n",
                id = t.model_id
            ),
        )?;
    }
    Ok(())
}

/// Hides the providers of omp's built-in catalog in this profile. The agent
/// answers with the model this server runs, and a provider without a key only
/// fills the model picker (anthropic alone lists twenty Claude names, none of
/// which works here). The list is read from omp's own catalog rather than
/// copied here, and written once: a provider a later omp release adds stays
/// visible until `disabledProviders` is cleared.
pub fn hide_builtin_providers(dir: &Path) {
    if std::fs::read_to_string(dir.join("config.yml"))
        .is_ok_and(|s| s.contains("disabledProviders"))
    {
        return;
    }
    let run = |args: &[&str]| {
        std::process::Command::new("omp")
            .args(args)
            .env("PI_CODING_AGENT_DIR", dir)
            .stdin(std::process::Stdio::null())
            .output()
    };
    let Ok(out) = run(&["models", "--json"]) else {
        return;
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
        return;
    };
    let Some(models) = v["models"].as_array() else {
        return;
    };
    let mut others: Vec<String> = models
        .iter()
        .filter_map(|m| m["provider"].as_str())
        .filter(|p| *p != "tachyon")
        .map(str::to_string)
        .collect();
    others.sort();
    others.dedup();
    if others.is_empty() {
        return;
    }
    let list = serde_json::to_string(&others).unwrap_or_default();
    let _ = run(&["config", "set", "disabledProviders", &list]);
}

pub fn opencode_config(t: &Target) -> serde_json::Value {
    let mut cfg = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "tachyon": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "tachyon",
                "options": { "baseURL": t.v1(), "apiKey": t.key },
                "models": { t.model_id.clone(): { "name": t.model_id.clone() } }
            }
        },
        "model": format!("tachyon/{}", t.model_id),
    });
    if t.mcp {
        let mut remote =
            serde_json::json!({ "type": "remote", "url": t.mcp_url(), "enabled": true });
        if let Some(tok) = &t.mcp_token {
            remote["headers"] = serde_json::json!({ "Authorization": format!("Bearer {tok}") });
        }
        cfg["mcp"] = serde_json::json!({ "tachyon": remote });
    }
    cfg
}

/// The environment Claude Code needs for this server. Launches also pass it
/// with `--settings`, so an `env` block in the user's own settings cannot
/// send the session elsewhere.
pub fn claude_env(t: &Target) -> Vec<(String, serde_json::Value)> {
    let id = &t.model_id;
    [
        ("ANTHROPIC_BASE_URL", t.base.as_str()),
        ("ANTHROPIC_AUTH_TOKEN", t.key.as_str()),
        ("ANTHROPIC_MODEL", id),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", id),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", id),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", id),
        ("CLAUDE_CODE_SUBAGENT_MODEL", id),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), serde_json::Value::from(v)))
    .collect()
}

fn mcp_bridge_json(t: &Target) -> String {
    let mut args = vec!["mcp".to_string(), "--url".into(), t.mcp_url()];
    if let Some(tok) = &t.mcp_token {
        args.push("--token".into());
        args.push(tok.clone());
    }
    serde_json::to_string_pretty(&serde_json::json!({
        "mcpServers": { "tachyon": { "command": t.cli, "args": args } }
    }))
    .unwrap()
}

/// `omp_dir` is the separate omp profile the omp entry runs with, or `None`
/// when Make default put tachyon in the user's own profile.
pub fn catalog(t: &Target, omp_dir: Option<&Path>, found: impl Fn(&str) -> bool) -> Vec<Agent> {
    let mut out = Vec::new();
    let token_header = t
        .mcp_token
        .as_ref()
        .map(|tok| format!(" --header \"Authorization: Bearer {tok}\""))
        .unwrap_or_default();

    let id = t.model_id.clone();
    let mut claude_snips = vec![snip(
        "Environment",
        "bash",
        format!(
            "export ANTHROPIC_BASE_URL={base}\nexport ANTHROPIC_AUTH_TOKEN={key}\nexport ANTHROPIC_MODEL={id}\nexport ANTHROPIC_DEFAULT_OPUS_MODEL={id}\nexport ANTHROPIC_DEFAULT_SONNET_MODEL={id}\nexport ANTHROPIC_DEFAULT_HAIKU_MODEL={id}\nexport CLAUDE_CODE_SUBAGENT_MODEL={id}\nexport CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\nunset ANTHROPIC_API_KEY\nclaude",
            base = t.base,
            key = t.key
        ),
    )];
    if t.mcp {
        claude_snips.push(snip(
            "Add the MCP tools",
            "bash",
            format!(
                "claude mcp add --transport http tachyon {}{token_header}",
                t.mcp_url()
            ),
        ));
    }
    out.push(Agent {
        id: "claude",
        name: "Claude Code",
        wire: "Anthropic Messages",
        note: "Every model tier points at the local model; nothing in ~/.claude changes.".into(),
        binary: Some("claude"),
        installed: found("claude"),
        launch: Some({
            let env = claude_env(t);
            let settings = serde_json::json!({ "env": env.iter().cloned().collect::<serde_json::Map<String, serde_json::Value>>() });
            Launch {
                program: "claude".into(),
                args: vec!["--settings".into(), settings.to_string()],
                env: env.into_iter().map(|(k, v)| (k, v.as_str().unwrap_or("").to_string())).collect(),
                unset: vec!["ANTHROPIC_API_KEY".into()],
            }
        }),
        snippets: claude_snips,
    });

    let codex_args = vec![
        "-c".to_string(),
        "model_provider=\"tachyon\"".into(),
        "-c".into(),
        format!("model=\"{id}\""),
        "-c".into(),
        "model_providers.tachyon.name=\"tachyon\"".into(),
        "-c".into(),
        format!("model_providers.tachyon.base_url=\"{}\"", t.v1()),
        "-c".into(),
        "model_providers.tachyon.wire_api=\"responses\"".into(),
        "-c".into(),
        "model_providers.tachyon.env_key=\"TACHYON_API_KEY\"".into(),
    ];
    let mut codex_snips = vec![snip(
        "~/.codex/config.toml",
        "toml",
        format!(
            "model_provider = \"tachyon\"\nmodel = \"{id}\"\n\n[model_providers.tachyon]\nname = \"tachyon\"\nbase_url = \"{}\"\nwire_api = \"responses\"\nenv_key = \"TACHYON_API_KEY\"",
            t.v1()
        ),
    )];
    if t.mcp {
        let bearer = if t.mcp_token.is_some() {
            " --bearer-token-env-var TACHYON_MCP_TOKEN"
        } else {
            ""
        };
        codex_snips.push(snip(
            "Add the MCP tools",
            "bash",
            format!("codex mcp add tachyon --url {}{bearer}", t.mcp_url()),
        ));
    }
    let codex_launch = Launch {
        program: "codex".into(),
        args: codex_args,
        env: vec![("TACHYON_API_KEY".into(), t.key.clone())],
        unset: vec![],
    };
    codex_snips.insert(
        0,
        snip(
            "One-off, no config change",
            "bash",
            command_line(&codex_launch),
        ),
    );
    out.push(Agent {
        id: "codex",
        name: "Codex CLI",
        wire: "OpenAI Responses",
        note: "Codex speaks only the Responses API; the provider is passed with -c, so config.toml stays as it is.".into(),
        binary: Some("codex"),
        installed: found("codex"),
        launch: Some(codex_launch),
        snippets: codex_snips,
    });

    let oc = opencode_config(t);
    let oc_text = serde_json::to_string(&oc).unwrap();
    out.push(Agent {
        id: "opencode",
        name: "OpenCode",
        wire: "OpenAI Chat",
        note: "The config is passed in OPENCODE_CONFIG_CONTENT; your opencode.json is untouched."
            .into(),
        binary: Some("opencode"),
        installed: found("opencode"),
        launch: Some(Launch {
            program: "opencode".into(),
            args: vec![],
            env: vec![("OPENCODE_CONFIG_CONTENT".into(), oc_text)],
            unset: vec![],
        }),
        snippets: vec![snip(
            "opencode.json",
            "json",
            serde_json::to_string_pretty(&oc).unwrap(),
        )],
    });

    out.push(Agent {
        id: "omp",
        name: "omp",
        wire: "OpenAI Chat",
        note: match omp_dir {
            Some(dir) => format!(
                "Runs with its own profile in {}, separate from ~/.omp.",
                dir.display()
            ),
            None => {
                "Runs with your own omp profile, where Make default added the tachyon provider."
                    .into()
            }
        },
        binary: Some("omp"),
        installed: found("omp"),
        launch: Some(Launch {
            program: "omp".into(),
            args: vec!["--model".into(), format!("tachyon/{id}")],
            env: omp_dir
                .map(|d| vec![("PI_CODING_AGENT_DIR".into(), d.display().to_string())])
                .unwrap_or_default(),
            unset: vec![],
        }),
        snippets: vec![snip(
            "Provider (models.yml)",
            "yaml",
            format!("providers:\n{}", omp_provider(t, "  ")),
        )],
    });

    out.push(Agent {
        id: "aider",
        name: "Aider",
        wire: "OpenAI Chat",
        note: "Plain OpenAI-compatible settings through the environment.".into(),
        binary: Some("aider"),
        installed: found("aider"),
        launch: Some(Launch {
            program: "aider".into(),
            args: vec![
                "--model".into(),
                format!("openai/{id}"),
                "--no-show-model-warnings".into(),
            ],
            env: vec![
                ("OPENAI_API_BASE".into(), t.v1()),
                ("OPENAI_API_KEY".into(), t.key.clone()),
            ],
            unset: vec![],
        }),
        snippets: vec![snip(
            "Environment",
            "bash",
            format!(
                "export OPENAI_API_BASE={}\nexport OPENAI_API_KEY={}\naider --model openai/{id}",
                t.v1(),
                t.key
            ),
        )],
    });

    let mut editor_snips = vec![
        snip(
            "Continue (config.yaml)",
            "yaml",
            format!(
                "models:\n  - name: tachyon\n    provider: openai\n    model: {id}\n    apiBase: {}\n    apiKey: {}",
                t.v1(),
                t.key
            ),
        ),
        snip(
            "Zed (settings.json)",
            "json",
            format!(
                "\"language_models\": {{\n  \"openai_compatible\": {{\n    \"tachyon\": {{\n      \"api_url\": \"{}\",\n      \"available_models\": [{{ \"name\": \"{id}\", \"max_tokens\": 32768 }}]\n    }}\n  }}\n}}",
                t.v1()
            ),
        ),
        snip(
            "Cline, Roo, any OpenAI-compatible client",
            "text",
            format!(
                "Provider: OpenAI Compatible\nBase URL: {}\nAPI key: {}\nModel: {id}",
                t.v1(),
                t.key
            ),
        ),
    ];
    if t.mcp {
        editor_snips.push(snip(
            "Claude Desktop, Cursor (MCP over stdio)",
            "json",
            mcp_bridge_json(t),
        ));
    }
    out.push(Agent {
        id: "editors",
        name: "Editors and other clients",
        wire: "OpenAI Chat",
        note: "Paste into the client's settings.".into(),
        binary: None,
        installed: true,
        launch: None,
        snippets: editor_snips,
    });
    out
}

/// Writes a launcher script and opens it in a terminal window: `terminal`
/// is the Preferences choice (see [`crate::terminal`]). Returns the name of
/// the terminal that opened it.
pub fn open_in_terminal(
    scripts_dir: &Path,
    name: &str,
    cwd: &Path,
    launch: &Launch,
    path_env: Option<&str>,
    terminal: &str,
) -> Result<String, String> {
    std::fs::create_dir_all(scripts_dir).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    let script = {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(scripts_dir, std::fs::Permissions::from_mode(0o700));
        let script = scripts_dir.join(format!("{name}.command"));
        let mut body = String::from("#!/bin/sh\n");
        if let Some(p) = path_env {
            body.push_str(&format!("export PATH={}\n", shell_quote(p)));
        }
        for u in &launch.unset {
            body.push_str(&format!("unset {u}\n"));
        }
        for (k, v) in &launch.env {
            body.push_str(&format!("export {k}={}\n", shell_quote(v)));
        }
        body.push_str(&format!(
            "cd {} || exit 1\n",
            shell_quote(&cwd.display().to_string())
        ));
        let mut cmd = vec![shell_quote(&launch.program)];
        cmd.extend(launch.args.iter().map(|a| shell_quote(a)));
        body.push_str(&format!("exec {}\n", cmd.join(" ")));
        crate::config::write_private(&script, body.as_bytes()).map_err(|e| e.to_string())?;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
        script
    };
    #[cfg(windows)]
    let script = {
        let script = scripts_dir.join(format!("{name}.cmd"));
        let mut body = String::from("@echo off\r\n");
        for u in &launch.unset {
            body.push_str(&format!("set {u}=\r\n"));
        }
        for (k, v) in &launch.env {
            body.push_str(&format!("set \"{k}={v}\"\r\n"));
        }
        body.push_str(&format!("cd /d \"{}\"\r\n", cwd.display()));
        let mut cmd = vec![launch.program.clone()];
        cmd.extend(launch.args.iter().map(|a| {
            if a.contains(' ') || a.contains('"') {
                format!("\"{}\"", a.replace('"', "\\\""))
            } else {
                a.clone()
            }
        }));
        body.push_str(&format!("{}\r\n", cmd.join(" ")));
        std::fs::write(&script, body).map_err(|e| e.to_string())?;
        script
    };
    let path = path_env
        .map(str::to_string)
        .unwrap_or_else(|| std::env::var("PATH").unwrap_or_default());
    crate::terminal::open(&script, cwd, terminal, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(mcp: bool) -> Target {
        Target {
            base: "http://127.0.0.1:9000".into(),
            model_id: "qwen4-35b".into(),
            mcp,
            mcp_token: mcp.then(|| "t0k".into()),
            cli: "/opt/tachyon-cli".into(),
            key: "local".into(),
        }
    }

    #[test]
    fn catalog_points_every_agent_at_the_server() {
        let agents = catalog(&target(true), Some(Path::new("/data/omp")), |b| {
            b == "claude"
        });
        let claude = agents.iter().find(|a| a.id == "claude").unwrap();
        assert!(claude.installed);
        let l = claude.launch.as_ref().unwrap();
        assert!(
            l.env
                .contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:9000".into()))
        );
        assert_eq!(l.unset, ["ANTHROPIC_API_KEY"]);
        assert_eq!(l.args[0], "--settings");
        let s: serde_json::Value = serde_json::from_str(&l.args[1]).unwrap();
        assert_eq!(s["env"]["CLAUDE_CODE_SUBAGENT_MODEL"], "qwen4-35b");
        assert!(
            claude
                .snippets
                .iter()
                .any(|s| s.text.contains("Bearer t0k"))
        );
        let codex = agents.iter().find(|a| a.id == "codex").unwrap();
        assert!(!codex.installed);
        let args = &codex.launch.as_ref().unwrap().args;
        assert!(args.contains(
            &"model_providers.tachyon.base_url=\"http://127.0.0.1:9000/v1\"".to_string()
        ));
        assert!(args.contains(&"model_providers.tachyon.wire_api=\"responses\"".to_string()));
        let editors = agents.iter().find(|a| a.id == "editors").unwrap();
        assert!(
            editors
                .snippets
                .iter()
                .any(|s| s.text.contains("/opt/tachyon-cli"))
        );
    }

    #[test]
    fn opencode_config_has_provider_and_optional_mcp() {
        let c = opencode_config(&target(false));
        assert_eq!(
            c["provider"]["tachyon"]["options"]["baseURL"],
            "http://127.0.0.1:9000/v1"
        );
        assert_eq!(c["model"], "tachyon/qwen4-35b");
        assert!(c.get("mcp").is_none());
        let c = opencode_config(&target(true));
        assert_eq!(
            c["mcp"]["tachyon"]["headers"]["Authorization"],
            "Bearer t0k"
        );
    }

    #[test]
    fn command_line_quotes_and_unsets() {
        let l = Launch {
            program: "codex".into(),
            args: vec!["-c".into(), "model=\"m\"".into()],
            env: vec![("K".into(), "a b".into())],
            unset: vec!["X".into()],
        };
        assert_eq!(command_line(&l), "env -u X K='a b' codex -c 'model=\"m\"'");
    }

    #[test]
    fn omp_profile_keeps_user_config() {
        let dir = std::env::temp_dir().join(format!("tachyon-desktop-omp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        omp_profile(&dir, &target(false)).unwrap();
        std::fs::write(dir.join("config.yml"), "mine: true\n").unwrap();
        omp_profile(&dir, &target(false)).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("config.yml")).unwrap(),
            "mine: true\n"
        );
        assert!(
            std::fs::read_to_string(dir.join("models.yml"))
                .unwrap()
                .contains("http://127.0.0.1:9000/v1")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
