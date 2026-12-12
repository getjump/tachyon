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
//! - omp: a `tachyon` provider in `models.yml` of its profile
//!   (`$PI_CODING_AGENT_DIR`, else `~/.omp/agent`) between marker comments,
//!   the user's own `tachyon` provider commented out until disconnect, and
//!   the `default` role in `config.yml`, put back on disconnect if it is
//!   still tachyon's (omp rewrites that file itself, so it holds no markers).

use crate::agents::{self, Target};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

pub const AGENTS: [&str; 4] = ["claude", "codex", "opencode", "omp"];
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
        "omp" => Some(omp_dir(home).join("models.yml")),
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

/// Removes the marked blocks and brings parked lines back (Codex's TOML
/// and omp's YAML alike: both comment with `#`).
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

/// omp's profile folder: `$PI_CODING_AGENT_DIR`, else `~/.omp/agent`.
fn omp_dir(home: &Path) -> PathBuf {
    std::env::var_os("PI_CODING_AGENT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".omp/agent"))
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn blank_or_comment(line: &str) -> bool {
    let l = line.trim();
    l.is_empty() || l.starts_with('#')
}

/// The value of `key:` when the unindented `line` is that key, without a
/// trailing comment or quotes; empty for a key that opens a block.
fn yaml_value(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.strip_prefix(':')?;
    if !(rest.is_empty() || rest.starts_with([' ', '\t'])) {
        return None;
    }
    let v = rest.trim();
    let v = if v.starts_with('#') {
        ""
    } else {
        v.split(" #").next().unwrap_or(v).trim()
    };
    Some(v.trim_matches(|c| c == '"' || c == '\'').to_string())
}

/// A top-level block mapping `key:` of a YAML file: its line, the end of its
/// block and the indent of its entries. Comment lines belong to the block.
fn section(lines: &[&str], key: &str, file: &str) -> Result<Option<(usize, usize, usize)>, String> {
    let Some(i) = lines
        .iter()
        .position(|l| indent(l) == 0 && yaml_value(l, key).is_some())
    else {
        return Ok(None);
    };
    if !yaml_value(lines[i], key).unwrap_or_default().is_empty() {
        return Err(format!(
            "{file} writes `{key}` on one line, so Tachyon does not rewrite it. Copy the snippet instead."
        ));
    }
    let end = (i + 1..lines.len())
        .find(|&j| !blank_or_comment(lines[j]) && indent(lines[j]) == 0)
        .unwrap_or(lines.len());
    let child = (i + 1..end)
        .find(|&j| !blank_or_comment(lines[j]))
        .map(|j| indent(lines[j]))
        .unwrap_or(2);
    Ok(Some((i, end, child)))
}

/// The line of the entry `key:` in a section.
fn entry(lines: &[&str], (i, end, child): (usize, usize, usize), key: &str) -> Option<usize> {
    (i + 1..end)
        .find(|&j| indent(lines[j]) == child && yaml_value(lines[j].trim_start(), key).is_some())
}

/// `models.yml` with tachyon's provider first under `providers:`, between
/// the markers. An entry `tachyon:` of the user's own is parked.
pub fn omp_models_apply(text: &str, t: &Target) -> Result<String, String> {
    let clean = codex_strip(text);
    let lines: Vec<&str> = clean.lines().collect();
    let Some(sec) = section(&lines, "providers", "models.yml")? else {
        let mut out = clean.clone();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "{BEGIN}\nproviders:\n{}{END}\n",
            agents::omp_provider(t, "  ")
        ));
        return Ok(out);
    };
    let (i, end, child) = sec;
    let park = entry(&lines, sec, "tachyon").map(|k| {
        let stop = (k + 1..end)
            .find(|&j| !lines[j].trim().is_empty() && indent(lines[j]) <= child)
            .unwrap_or(end);
        k..stop
    });
    let mut out = String::new();
    for (j, line) in lines.iter().enumerate() {
        if park.as_ref().is_some_and(|r| r.contains(&j)) {
            out.push_str(&format!("# {line}{PARKED}\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
        if j == i {
            out.push_str(&format!(
                "{BEGIN}\n{}{END}\n",
                agents::omp_provider(t, &" ".repeat(child))
            ));
        }
    }
    Ok(out)
}

/// omp's `default` role in `config.yml`.
pub fn omp_role(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let sec = section(&lines, "modelRoles", "config.yml").ok()??;
    entry(&lines, sec, "default").and_then(|d| yaml_value(lines[d].trim_start(), "default"))
}

/// A role value is tachyon's when it names `set`, with or without an effort
/// suffix (`:high`).
fn is_role(v: &str, set: &str) -> bool {
    v == set || v.strip_prefix(set).is_some_and(|r| r.starts_with(':'))
}

/// `config.yml` with the `default` role set to `want`, and the value it
/// replaced.
pub fn omp_role_apply(text: &str, want: &str) -> Result<(String, Option<String>), String> {
    let lines: Vec<&str> = text.lines().collect();
    let Some(sec) = section(&lines, "modelRoles", "config.yml")? else {
        let mut out = text.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!("modelRoles:\n  default: {want}\n"));
        return Ok((out, None));
    };
    let line = format!("{}default: {want}", " ".repeat(sec.2));
    let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    let prev = match entry(&lines, sec, "default") {
        Some(d) => {
            let old = yaml_value(lines[d].trim_start(), "default");
            out[d] = line;
            old
        }
        None => {
            out.insert(sec.0 + 1, line);
            None
        }
    };
    Ok((out.join("\n") + "\n", prev))
}

/// Puts back the `default` role `prev` (or removes it) while it is still
/// `set`; a role the user changed since stays.
pub fn omp_role_restore(text: &str, set: &str, prev: Option<&str>) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let Ok(Some(sec)) = section(&lines, "modelRoles", "config.yml") else {
        return text.to_string();
    };
    let Some(d) = entry(&lines, sec, "default") else {
        return text.to_string();
    };
    if !yaml_value(lines[d].trim_start(), "default").is_some_and(|v| is_role(&v, set)) {
        return text.to_string();
    }
    let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    match prev {
        Some(p) => out[d] = format!("{}default: {p}", " ".repeat(sec.2)),
        None => {
            out.remove(d);
            if !(sec.0 + 1..sec.1 - 1).any(|j| !blank_or_comment(&out[j])) {
                out.remove(sec.0);
            }
        }
    }
    out.join("\n") + "\n"
}

fn read_or_empty(path: &Path) -> Result<String, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

fn omp_status(dir: &Path, t: &Target, s: &mut Status) {
    let read = |name: &str| read_or_empty(&dir.join(name));
    let (models, config) = match (read("models.yml"), read("config.yml")) {
        (Ok(m), Ok(c)) => (m, c),
        (Err(e), _) | (_, Err(e)) => {
            s.blocked = Some(e);
            return;
        }
    };
    let applied = omp_models_apply(&models, t);
    if models.contains(BEGIN) {
        s.connected = true;
        let want = format!("tachyon/{}", t.model_id);
        s.stale = applied.as_deref() != Ok(models.as_str())
            || !omp_role(&config).is_some_and(|v| is_role(&v, &want));
    } else if let Err(e) = applied.and_then(|_| omp_role_apply(&config, "x")) {
        s.blocked = Some(e);
    }
}

fn omp_connect(dir: &Path, t: &Target, record: Option<&Value>) -> Result<Value, String> {
    let (mp, cp) = (dir.join("models.yml"), dir.join("config.yml"));
    let models = omp_models_apply(&read_or_empty(&mp)?, t)?;
    let want = format!("tachyon/{}", t.model_id);
    let (config, replaced) = omp_role_apply(&read_or_empty(&cp)?, &want)?;
    let prev = match record {
        Some(r) if r.get("prev_default").is_some() => r["prev_default"].clone(),
        _ => replaced.map(Value::from).unwrap_or(Value::Null),
    };
    write(&mp, &models)?;
    write(&cp, &config)?;
    Ok(json!({ "file": mp.display().to_string(), "set": want, "prev_default": prev }))
}

fn omp_disconnect(dir: &Path, record: Option<&Value>) -> Result<(), String> {
    let (mp, cp) = (dir.join("models.yml"), dir.join("config.yml"));
    let models =
        std::fs::read_to_string(&mp).map_err(|e| format!("cannot read {}: {e}", mp.display()))?;
    write(&mp, &codex_strip(&models))?;
    if let (Some(set), Ok(config)) = (
        record.and_then(|r| r["set"].as_str()),
        std::fs::read_to_string(&cp),
    ) {
        let back = omp_role_restore(
            &config,
            set,
            record.and_then(|r| r["prev_default"].as_str()),
        );
        if back != config {
            write(&cp, &back)?;
        }
    }
    Ok(())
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
    if id == "omp" {
        omp_status(&omp_dir(home), t, &mut s);
        return s;
    }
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
    if id == "omp" {
        return omp_connect(&omp_dir(home), t, record);
    }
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
    if id == "omp" {
        return omp_disconnect(&omp_dir(home), record);
    }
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

    #[test]
    fn omp_parks_own_provider_and_restores_it() {
        let t = target("http://127.0.0.1:9000");
        let orig = "# mine\nproviders:\n  other:\n    baseUrl: http://x\n  # notes on mine\n  tachyon:\n    baseUrl: http://127.0.0.1:9010/v1\n    models:\n      - id: qwen4-35b\n\n  # next one\n  succ:\n    baseUrl: https://y\nmodelOverrides: {}\n";
        let done = omp_models_apply(orig, &t).unwrap();
        assert!(done.contains(&format!(
            "providers:\n{BEGIN}\n  tachyon:\n    baseUrl: http://127.0.0.1:9000/v1\n"
        )));
        assert!(done.contains("#   tachyon: # parked by tachyon\n#     baseUrl: http://127.0.0.1:9010/v1 # parked by tachyon\n"));
        assert!(done.contains("\n  # notes on mine\n#   tachyon:"));
        assert!(done.contains("\n  # next one\n  succ:\n"));
        assert!(done.contains("sessionHeader: x-tachyon-session"));
        assert_eq!(omp_models_apply(&done, &t).unwrap(), done);
        assert_ne!(
            omp_models_apply(&done, &target("http://127.0.0.1:9100")).unwrap(),
            done
        );
        assert_eq!(codex_strip(&done), orig);
        let four = omp_models_apply("providers:\n    a:\n        k: v\n", &t).unwrap();
        assert!(four.contains(&format!("{BEGIN}\n    tachyon:\n      baseUrl:")));
        let fresh = omp_models_apply("", &t).unwrap();
        assert!(fresh.starts_with(&format!("{BEGIN}\nproviders:\n  tachyon:\n")));
        assert_eq!(codex_strip(&fresh), "");
        assert!(omp_models_apply("providers: {}\n", &t).is_err());
    }

    #[test]
    fn omp_default_role_round_trip() {
        let orig = "defaultThinkingLevel: auto\nmodelRoles:\n  smol: a/b:low\n  default: x/y:auto # mine\n  slow: c/d\nretry: {}\n";
        let (done, prev) = omp_role_apply(orig, "tachyon/m").unwrap();
        assert_eq!(prev.as_deref(), Some("x/y:auto"));
        assert!(done.contains("\n  default: tachyon/m\n  slow: c/d\n"));
        assert_eq!(omp_role(&done).as_deref(), Some("tachyon/m"));
        assert_eq!(
            omp_role_restore(&done, "tachyon/m", prev.as_deref()),
            orig.replace(" # mine", "")
        );
        let changed = done.replace("tachyon/m", "z/w");
        assert_eq!(
            omp_role_restore(&changed, "tachyon/m", prev.as_deref()),
            changed
        );
        assert_eq!(
            omp_role_restore(
                "modelRoles:\n  default: tachyon/m:high\n",
                "tachyon/m",
                Some("p/q")
            ),
            "modelRoles:\n  default: p/q\n"
        );
        let (added, none) = omp_role_apply("a: 1\n", "tachyon/m").unwrap();
        assert_eq!(
            (added.as_str(), none),
            ("a: 1\nmodelRoles:\n  default: tachyon/m\n", None)
        );
        assert_eq!(omp_role_restore(&added, "tachyon/m", None), "a: 1\n");
        let (inserted, _) = omp_role_apply("modelRoles:\n  smol: a/b\n", "tachyon/m").unwrap();
        assert_eq!(inserted, "modelRoles:\n  default: tachyon/m\n  smol: a/b\n");
        assert_eq!(
            omp_role_restore(&inserted, "tachyon/m", None),
            "modelRoles:\n  smol: a/b\n"
        );
        assert!(omp_role_apply("modelRoles: {default: a}\n", "t").is_err());
    }

    #[test]
    fn omp_files_round_trip() {
        let dir = std::env::temp_dir().join(format!("tachyon-connect-omp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let models = "providers:\n  tachyon:\n    baseUrl: http://127.0.0.1:9010/v1\n";
        let config = "modelRoles:\n  default: tachyon/qwen4-35b\n  smol: a/b\n";
        std::fs::write(dir.join("models.yml"), models).unwrap();
        std::fs::write(dir.join("config.yml"), config).unwrap();
        let t = target("http://127.0.0.1:9000");
        let new = |id| Status {
            id,
            file: String::new(),
            connected: false,
            stale: false,
            blocked: None,
        };
        let mut s = new("omp");
        omp_status(&dir, &t, &mut s);
        assert!(!s.connected && s.blocked.is_none());
        let rec = omp_connect(&dir, &t, None).unwrap();
        assert_eq!(rec["prev_default"], "tachyon/qwen4-35b");
        let mut s = new("omp");
        omp_status(&dir, &t, &mut s);
        assert!(s.connected && !s.stale);
        let mut s = new("omp");
        omp_status(&dir, &target("http://127.0.0.1:9100"), &mut s);
        assert!(s.connected && s.stale);
        let rec = omp_connect(&dir, &target("http://127.0.0.1:9100"), Some(&rec)).unwrap();
        assert_eq!(rec["prev_default"], "tachyon/qwen4-35b");
        omp_disconnect(&dir, Some(&rec)).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("models.yml")).unwrap(),
            models
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("config.yml")).unwrap(),
            config
        );
        assert!(dir.join("models.yml.before-tachyon").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
