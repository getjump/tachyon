use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

pub const DEFAULT_PROFILE: &str = "Default";
pub const DEFAULT_SHORTCUT: &str = "CmdOrCtrl+Shift+Space";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub binary: String,
    pub models_dir: String,
    pub hf_token: String,
    pub hf_endpoint: String,
    pub remote_url: String,
    pub agent_cwd: String,
    /// Terminal for agents: empty for automatic, a known id, or a command
    /// with `{script}` (see `terminal.rs`).
    pub terminal: String,
    pub stop_on_quit: bool,
    pub active_profile: String,
    pub profiles: BTreeMap<String, Profile>,
    pub model_paths: BTreeMap<String, String>,
    pub custom_models: Vec<CustomModel>,
    /// `warn`, `stop` or `off`: what fast swap growth does while a server runs.
    pub memory_guard: String,
    /// Minutes without requests before a server this app started stops; 0 keeps it.
    pub idle_stop_min: u32,
    pub start_server_on_launch: bool,
    /// Global shortcut for the quick prompt; empty turns it off.
    pub quick_shortcut: String,
    pub chat_save: bool,
    /// Lets the screen tools work: Tachy's own and the `mac-mcp` helper an
    /// outside agent is given. Off by default.
    pub screen_control: bool,
    pub share: bool,
    /// Coding agents may run on this computer through `/agent/...` (the
    /// Agent page's API, for the phone), for `agent_token` rather than
    /// `share_token`.
    pub share_agents: bool,
    pub share_port: u16,
    pub share_token: String,
    /// The token that may run coding agents through the network share. It is
    /// separate from `share_token`, so the QR link (chat only) never carries
    /// permission to start agents on this computer.
    pub agent_token: String,
    /// Named clients and their tokens, for the network share and the
    /// per-client usage.
    pub clients: Vec<ClientToken>,
    /// This app listens on the server's address and starts the server on
    /// the first request that needs the model.
    pub on_demand: bool,
    /// Bearer token for a remote server shared by another Tachyon app.
    pub remote_token: String,
    pub update_check: bool,
    /// Agent configs changed to use tachyon, by agent id.
    pub connected: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Profile {
    pub values: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientToken {
    pub name: String,
    pub token: String,
    /// Unix seconds.
    #[serde(default)]
    pub created: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CustomModel {
    pub repo: String,
    pub kind: String,
}

impl Default for Config {
    fn default() -> Self {
        let mut profiles = BTreeMap::new();
        for (name, values) in presets() {
            profiles.insert(
                name.to_string(),
                Profile {
                    values: values
                        .iter()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect(),
                },
            );
        }
        Self {
            binary: String::new(),
            models_dir: String::new(),
            hf_token: String::new(),
            hf_endpoint: String::new(),
            remote_url: String::new(),
            agent_cwd: String::new(),
            terminal: String::new(),
            stop_on_quit: true,
            active_profile: DEFAULT_PROFILE.into(),
            profiles,
            model_paths: BTreeMap::new(),
            custom_models: Vec::new(),
            memory_guard: "warn".into(),
            idle_stop_min: 0,
            start_server_on_launch: false,
            quick_shortcut: DEFAULT_SHORTCUT.into(),
            chat_save: false,
            screen_control: false,
            share: false,
            share_agents: false,
            share_port: 9001,
            share_token: String::new(),
            agent_token: String::new(),
            clients: Vec::new(),
            on_demand: false,
            remote_token: String::new(),
            update_check: true,
            connected: BTreeMap::new(),
        }
    }
}

pub const ENGINE_SUPPORTED: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

pub fn presets() -> Vec<(&'static str, Vec<(&'static str, &'static str)>)> {
    let mut agents = vec![(
        "TACHYON_SAMPLING_DEFAULTS",
        r#"{"temperature":1.0,"top_p":0.95,"top_k":20}"#,
    )];
    // The prefix budget and the buffer cache are the mlx engine's; the cpu
    // backend reads only the sampling defaults.
    if ENGINE_SUPPORTED {
        agents.extend([
            ("TACHYON_PREFIX_BUDGET", "196608"),
            ("TACHYON_IDLE_CLEAR_CACHE", "1"),
            ("TACHYON_CACHE_LIMIT_MB", "256"),
        ]);
    }
    let mut out = vec![
        (DEFAULT_PROFILE, vec![]),
        ("Coding agents", agents),
        ("Mock (no model)", vec![("--backend", "mock")]),
    ];
    // Both knobs are the mlx engine's. The cpu backend reads what does not
    // fit in memory from disk and has no prefix slots, so there the profile
    // would be Default under another name.
    if ENGINE_SUPPORTED {
        out.insert(
            2,
            (
                "Low memory",
                vec![("TACHYON_MEM_BUDGET", "20"), ("TACHYON_PREFIX_SLOTS", "2")],
            ),
        );
    }
    out
}

impl Config {
    pub fn profile(&self) -> Profile {
        self.profiles
            .get(&self.active_profile)
            .cloned()
            .unwrap_or_default()
    }

    pub fn models_dir(&self) -> PathBuf {
        if !self.models_dir.trim().is_empty() {
            return expand_home(self.models_dir.trim());
        }
        home().join(".cache")
    }

    pub fn hf_endpoint(&self) -> String {
        let e = self.hf_endpoint.trim().trim_end_matches('/');
        if e.is_empty() {
            std::env::var("HF_ENDPOINT")
                .ok()
                .map(|v| v.trim_end_matches('/').to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "https://huggingface.co".into())
        } else {
            e.to_string()
        }
    }

    pub fn hf_token(&self) -> Option<String> {
        let t = self.hf_token.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
        if let Ok(t) = std::env::var("HF_TOKEN")
            && !t.trim().is_empty()
        {
            return Some(t.trim().to_string());
        }
        let hf_home = std::env::var_os("HF_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join(".cache/huggingface"));
        std::fs::read_to_string(hf_home.join("token"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

/// 256 bits from the OS random source that seeds `RandomState`, as hex.
pub fn random_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    (0..4)
        .map(|i| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(i);
            format!("{:016x}", h.finish())
        })
        .collect()
}

pub fn home() -> PathBuf {
    dirs::home_dir().unwrap_or_default()
}

/// The `screen_control` switch in the config at `dir`, false when the file
/// or the switch is missing. The `mac-mcp` helper reads it on every call, so
/// it follows Settings without restarting an agent.
pub fn screen_control_enabled(dir: &Path) -> bool {
    #[derive(serde::Deserialize, Default)]
    struct Gate {
        #[serde(default)]
        screen_control: bool,
    }
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Gate>(&b).ok())
        .is_some_and(|g| g.screen_control)
}

pub fn expand_home(p: &str) -> PathBuf {
    if p == "~" {
        return home();
    }
    if let Some(rest) = p.strip_prefix("~/") {
        return home().join(rest);
    }
    PathBuf::from(p)
}

pub struct Store {
    path: PathBuf,
    cfg: RwLock<Config>,
}

impl Store {
    pub fn load(path: PathBuf) -> Self {
        let cfg = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Config>(&b).ok())
            .unwrap_or_default();
        let mut cfg = cfg;
        if cfg.profiles.is_empty() {
            cfg.profiles = Config::default().profiles;
        }
        if !cfg.profiles.contains_key(&cfg.active_profile) {
            cfg.active_profile = cfg.profiles.keys().next().cloned().unwrap_or_default();
        }
        // A config from before the agent token kept only the share token;
        // give a share that already runs agents its own token, so the QR
        // link keeps working for chat but no longer grants agent launches.
        if cfg.share_agents && cfg.agent_token.is_empty() {
            cfg.agent_token = random_token();
            if let Ok(bytes) = serde_json::to_vec_pretty(&cfg) {
                let _ = write_private(&path, &bytes);
            }
        }
        Self {
            path,
            cfg: RwLock::new(cfg),
        }
    }

    pub fn get(&self) -> Config {
        self.cfg.read().unwrap().clone()
    }

    pub fn update<R>(&self, f: impl FnOnce(&mut Config) -> R) -> Result<R, String> {
        let mut guard = self.cfg.write().unwrap();
        let mut next = guard.clone();
        let out = f(&mut next);
        write_private(&self.path, &serde_json::to_vec_pretty(&next).unwrap())
            .map_err(|e| format!("cannot save {}: {e}", self.path.display()))?;
        *guard = next;
        Ok(out)
    }
}

pub fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

/// Replaces `path` with `bytes` through `tmp` and a rename, owner-only: a
/// new file gets mode 0600 and an existing one keeps only its owner bits.
/// For agent configs, which can hold an API key. The mode is set before
/// anything is written.
pub fn replace_owner_only(path: &Path, tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(tmp)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o700)
            .unwrap_or(0o600);
        f.set_permissions(std::fs::Permissions::from_mode(mode | 0o600))?;
    }
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_set_mlx_knobs_only_where_the_mlx_engine_runs() {
        const MLX_ONLY: [&str; 5] = [
            "TACHYON_MEM_BUDGET",
            "TACHYON_PREFIX_SLOTS",
            "TACHYON_PREFIX_BUDGET",
            "TACHYON_IDLE_CLEAR_CACHE",
            "TACHYON_CACHE_LIMIT_MB",
        ];
        let keys: Vec<&str> = presets()
            .into_iter()
            .flat_map(|(_, v)| v.into_iter().map(|(k, _)| k))
            .collect();
        for key in MLX_ONLY {
            assert_eq!(keys.contains(&key), ENGINE_SUPPORTED, "{key}");
        }
        assert!(keys.contains(&"TACHYON_SAMPLING_DEFAULTS"));
    }

    #[test]
    fn store_round_trips_and_repairs_active_profile() {
        let dir = std::env::temp_dir().join(format!("tachyon-desktop-cfg-{}", std::process::id()));
        let path = dir.join("config.json");
        let store = Store::load(path.clone());
        assert_eq!(store.get().active_profile, DEFAULT_PROFILE);
        store
            .update(|c| {
                c.active_profile = "gone".into();
                c.hf_endpoint = "https://mirror.example/".into();
            })
            .unwrap();
        let again = Store::load(path);
        assert_ne!(again.get().active_profile, "gone");
        assert!(
            again
                .get()
                .profiles
                .contains_key(&again.get().active_profile)
        );
        assert_eq!(again.get().hf_endpoint(), "https://mirror.example");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_old_config_with_agents_on_gets_its_own_token() {
        let dir = std::env::temp_dir().join(format!("tachyon-agent-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            r#"{"share":true,"share_agents":true,"share_token":"share"}"#,
        )
        .unwrap();
        let cfg = Store::load(path.clone()).get();
        assert_eq!(cfg.share_token, "share");
        assert_eq!(cfg.agent_token.len(), 64);
        assert!(cfg.agent_token.chars().all(|c| c.is_ascii_hexdigit()));
        // The new token is saved, so the next start keeps the same one.
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            saved["agent_token"].as_str(),
            Some(cfg.agent_token.as_str())
        );
        assert_eq!(Store::load(path.clone()).get().agent_token, cfg.agent_token);

        // A share that does not run agents gets no agent token.
        let off = dir.join("off.json");
        std::fs::write(&off, r#"{"share":true,"share_agents":false}"#).unwrap();
        assert!(Store::load(off).get().agent_token.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn screen_control_is_read_from_the_config_and_is_off_without_one() {
        let dir = std::env::temp_dir().join(format!("tachyon-screen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!screen_control_enabled(&dir), "no file, no screen control");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"screen_control":true}"#).unwrap();
        assert!(screen_control_enabled(&dir));
        std::fs::write(dir.join("config.json"), r#"{"chat_save":true}"#).unwrap();
        assert!(
            !screen_control_enabled(&dir),
            "a config without the key keeps it off"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn replaced_files_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("tachyon-desktop-mode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let new = dir.join("new.json");
        replace_owner_only(&new, &dir.join("new.tmp"), b"{}").unwrap();
        assert_eq!(mode(&new), 0o600);
        let shared = dir.join("shared.toml");
        std::fs::write(&shared, "a = 1\n").unwrap();
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o644)).unwrap();
        let tmp = dir.join("shared.tmp");
        std::fs::write(&tmp, "stale").unwrap();
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o666)).unwrap();
        replace_owner_only(&shared, &tmp, b"key = \"x\"\n").unwrap();
        assert_eq!(mode(&shared), 0o600);
        assert_eq!(std::fs::read_to_string(&shared).unwrap(), "key = \"x\"\n");
        let _ = std::fs::remove_dir_all(dir);
    }
}
