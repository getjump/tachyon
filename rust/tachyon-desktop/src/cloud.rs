//! Cloud models with the user's own key ("bring your own key"): providers
//! that speak OpenAI's Chat Completions, offered in the model choosers beside
//! the models on the device.
//!
//! Keys live in the system's key store: the macOS Keychain, the Android
//! Keystore (through the device plugin), elsewhere a file only the user can
//! read. `cloud.json` holds which providers are set up and which of their
//! models the choosers show, never a key. Nothing goes to a provider until the
//! user picks one of its models.

use crate::chat::{self, Stats};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Res<T> = Result<T, String>;

/// The prefix of a cloud model's id in the model choosers:
/// `cloud:<provider>/<model>`.
pub const PREFIX: &str = "cloud:";

pub fn is_cloud(id: &str) -> bool {
    id.starts_with(PREFIX)
}

/// Every thinking level a chooser may offer, least first, with its name.
/// `on` is thinking whose effort the model does not let one choose.
pub const LEVELS: [(&str, &str); 8] = [
    ("off", "Off"),
    ("on", "On"),
    ("minimal", "Minimal"),
    ("low", "Low"),
    ("medium", "Medium"),
    ("high", "High"),
    ("xhigh", "Extra high"),
    ("max", "Max"),
];

/// The levels of a model that does not say which it has: the phone's own.
pub const USUAL: [&str; 4] = ["off", "low", "medium", "high"];

fn rank(level: &str) -> usize {
    LEVELS.iter().position(|(l, _)| *l == level).unwrap_or(0)
}

/// `want` as one of `levels`: itself, or the nearest (the lower of two as
/// near); empty when the model offers none.
pub fn fit(want: &str, levels: &[String]) -> String {
    let w = rank(want) as isize;
    levels
        .iter()
        .min_by_key(|l| ((rank(l) as isize - w).abs(), rank(l)))
        .cloned()
        .unwrap_or_default()
}

/// How a provider is asked to think; each API has its own way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Thinking {
    /// OpenRouter: `reasoning: {effort}`, where `none` turns it off.
    Reasoning,
    /// `reasoning_effort`, sent only to turn thinking up: some models answer
    /// 400 to `none`, so off leaves the model's default.
    Effort,
    /// DeepSeek: `thinking: {type}` and its own effort levels.
    DeepSeek,
    /// Not asked: Anthropic's compatible endpoint ignores the effort.
    Ignored,
}

pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    /// The API root that `/chat/completions` and `/models` follow.
    pub api: &'static str,
    /// Where the user makes a key.
    pub keys: &'static str,
    thinking: Thinking,
}

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "openrouter",
        name: "OpenRouter",
        api: "https://openrouter.ai/api/v1",
        keys: "https://openrouter.ai/keys",
        thinking: Thinking::Reasoning,
    },
    Preset {
        id: "openai",
        name: "OpenAI",
        api: "https://api.openai.com/v1",
        keys: "https://platform.openai.com/api-keys",
        thinking: Thinking::Effort,
    },
    Preset {
        id: "anthropic",
        name: "Anthropic",
        api: "https://api.anthropic.com/v1",
        keys: "https://console.anthropic.com/settings/keys",
        thinking: Thinking::Ignored,
    },
    Preset {
        id: "groq",
        name: "Groq",
        api: "https://api.groq.com/openai/v1",
        keys: "https://console.groq.com/keys",
        thinking: Thinking::Effort,
    },
    Preset {
        id: "deepseek",
        name: "DeepSeek",
        api: "https://api.deepseek.com",
        keys: "https://platform.deepseek.com/api_keys",
        thinking: Thinking::DeepSeek,
    },
];

fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

/// A model the choosers show.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pick {
    pub id: String,
    pub name: String,
    /// The model's context window in tokens, as its provider lists it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    /// The thinking levels the model takes, least first ([`LEVELS`]), as its
    /// provider lists them; empty when it has none to choose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<String>>,
    /// Whether the model takes pictures, as its provider lists it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
}

/// A provider set up by the user: a preset, or a server of their own.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Entry {
    id: String,
    /// A server of the user's own: its name and API root.
    name: String,
    api: String,
    models: Vec<Pick>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    providers: Vec<Entry>,
    realtime: Talk,
    /// The cloud model that looks at the computer's screen as a picture
    /// (`screen_look`); empty for none.
    screen: String,
}

/// Talking with OpenAI's realtime models: speech in and out over WebRTC from
/// the page (`ui/realtime.js`), which gets a short-lived key, never the
/// user's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Talk {
    pub model: String,
    pub voice: String,
}

impl Default for Talk {
    fn default() -> Self {
        Self {
            // A third of the full model's price per audio token.
            model: TALK_MODELS[0].0.into(),
            voice: "marin".into(),
        }
    }
}

pub const TALK_MODELS: &[(&str, &str)] = &[
    ("gpt-realtime-2.1-mini", "GPT Realtime 2.1 mini"),
    ("gpt-realtime-2.1", "GPT Realtime 2.1"),
];

/// OpenAI recommends the first two for the best quality.
pub const TALK_VOICES: &[&str] = &[
    "marin", "cedar", "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse",
];

/// How long the page's key may wait before it connects; the session it
/// opens then runs on its own (up to an hour).
const TALK_KEY_SECONDS: u32 = 60;

/// A model the provider lists.
#[derive(Clone, Debug, Serialize)]
pub struct Listed {
    pub id: String,
    pub name: String,
    pub context: Option<u64>,
    /// As [`Pick::levels`]; None when the list does not say.
    pub levels: Option<Vec<String>>,
    /// As [`Pick::vision`]; None when the list does not say.
    pub vision: Option<bool>,
}

/// Where the keys are kept. Calls may block (the Android plugin, a Keychain
/// prompt): run them off the async runtime.
pub trait Keys: Send + Sync {
    fn get(&self, provider: &str) -> Res<Option<String>>;
    fn set(&self, provider: &str, key: Option<&str>) -> Res<()>;
    /// Whether a key is there, without reading it (no Keychain prompt).
    fn has(&self, provider: &str) -> bool {
        matches!(self.get(provider), Ok(Some(_)))
    }
    /// For the settings: where the keys are.
    fn place(&self) -> &'static str;
}

/// The keys in a file only the user can read, where the system has no key
/// store this app uses.
#[cfg_attr(any(target_os = "macos", target_os = "android"), allow(dead_code))]
pub struct FileKeys(pub PathBuf);

#[cfg_attr(any(target_os = "macos", target_os = "android"), allow(dead_code))]
impl FileKeys {
    fn read(&self) -> serde_json::Map<String, Value> {
        std::fs::read(&self.0)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }
}

impl Keys for FileKeys {
    fn get(&self, provider: &str) -> Res<Option<String>> {
        Ok(self
            .read()
            .get(provider)
            .and_then(|v| v.as_str())
            .filter(|k| !k.is_empty())
            .map(String::from))
    }
    fn set(&self, provider: &str, key: Option<&str>) -> Res<()> {
        let mut all = self.read();
        match key {
            Some(k) => all.insert(provider.into(), k.into()),
            None => all.remove(provider),
        };
        crate::config::write_private(&self.0, &serde_json::to_vec(&all).unwrap())
            .map_err(|e| format!("cannot save the key: {e}"))
    }
    fn place(&self) -> &'static str {
        "a file in the app's settings that only you can read"
    }
}

/// The keys in the Android Keystore: `Secrets.kt` encrypts them with a key
/// that never leaves it.
#[cfg(target_os = "android")]
pub struct DeviceKeys;

#[cfg(target_os = "android")]
impl Keys for DeviceKeys {
    fn get(&self, provider: &str) -> Res<Option<String>> {
        let v = crate::device::call("secretGet", json!({ "name": format!("cloud.{provider}") }))?;
        Ok(v["value"]
            .as_str()
            .filter(|k| !k.is_empty())
            .map(String::from))
    }
    fn set(&self, provider: &str, key: Option<&str>) -> Res<()> {
        crate::device::call(
            "secretSet",
            json!({ "name": format!("cloud.{provider}"), "value": key }),
        )
        .map(|_| ())
    }
    fn place(&self) -> &'static str {
        "the Android Keystore"
    }
}

#[cfg(target_os = "macos")]
pub use keychain::Keychain;

/// The macOS Keychain through Security.framework: an item per provider,
/// readable by this app without asking (another app gets the system prompt).
#[cfg(target_os = "macos")]
mod keychain {
    use super::{Keys, Res};
    use std::ffi::c_void;

    type CFTypeRef = *const c_void;
    type OSStatus = i32;
    const UTF8: u32 = 0x0800_0100;
    const NOT_FOUND: OSStatus = -25300;
    /// The item's name in Keychain Access.
    const SERVICE: &str = "Tachyon cloud key";

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFTypeDictionaryKeyCallBacks: u8;
        static kCFTypeDictionaryValueCallBacks: u8;
        static kCFBooleanTrue: CFTypeRef;
        fn CFDictionaryCreate(
            alloc: CFTypeRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            n: isize,
            key_cb: *const c_void,
            value_cb: *const c_void,
        ) -> CFTypeRef;
        fn CFDataCreate(alloc: CFTypeRef, bytes: *const u8, len: isize) -> CFTypeRef;
        fn CFDataGetBytePtr(d: CFTypeRef) -> *const u8;
        fn CFDataGetLength(d: CFTypeRef) -> isize;
        fn CFStringCreateWithBytes(
            alloc: CFTypeRef,
            bytes: *const u8,
            len: isize,
            enc: u32,
            external: u8,
        ) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        static kSecClass: CFTypeRef;
        static kSecClassGenericPassword: CFTypeRef;
        static kSecAttrService: CFTypeRef;
        static kSecAttrAccount: CFTypeRef;
        static kSecValueData: CFTypeRef;
        static kSecReturnData: CFTypeRef;
        static kSecMatchLimit: CFTypeRef;
        static kSecMatchLimitOne: CFTypeRef;
        fn SecItemAdd(attrs: CFTypeRef, result: *mut CFTypeRef) -> OSStatus;
        fn SecItemCopyMatching(query: CFTypeRef, result: *mut CFTypeRef) -> OSStatus;
        fn SecItemUpdate(query: CFTypeRef, attrs: CFTypeRef) -> OSStatus;
        fn SecItemDelete(query: CFTypeRef) -> OSStatus;
    }

    /// An owned Core Foundation object.
    struct Cf(CFTypeRef);

    impl Drop for Cf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) }
            }
        }
    }

    fn string(s: &str) -> Cf {
        Cf(unsafe {
            CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, UTF8, 0)
        })
    }

    fn data(b: &[u8]) -> Cf {
        Cf(unsafe { CFDataCreate(std::ptr::null(), b.as_ptr(), b.len() as isize) })
    }

    fn dict(pairs: &[(CFTypeRef, CFTypeRef)]) -> Cf {
        let keys: Vec<CFTypeRef> = pairs.iter().map(|p| p.0).collect();
        let values: Vec<CFTypeRef> = pairs.iter().map(|p| p.1).collect();
        Cf(unsafe {
            CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                pairs.len() as isize,
                &raw const kCFTypeDictionaryKeyCallBacks as *const c_void,
                &raw const kCFTypeDictionaryValueCallBacks as *const c_void,
            )
        })
    }

    fn failed(what: &str, status: OSStatus) -> String {
        format!("The Keychain did not {what} the key (error {status}).")
    }

    pub struct Keychain;

    impl Keychain {
        /// The item of `provider`, with `extra` pairs of the query.
        fn with<T>(
            provider: &str,
            extra: &[(CFTypeRef, CFTypeRef)],
            f: impl FnOnce(&Cf) -> T,
        ) -> T {
            let service = string(SERVICE);
            let account = string(provider);
            let mut pairs = unsafe {
                vec![
                    (kSecClass, kSecClassGenericPassword),
                    (kSecAttrService, service.0),
                    (kSecAttrAccount, account.0),
                ]
            };
            pairs.extend_from_slice(extra);
            f(&dict(&pairs))
        }
    }

    impl Keys for Keychain {
        fn get(&self, provider: &str) -> Res<Option<String>> {
            let extra = unsafe {
                [
                    (kSecReturnData, kCFBooleanTrue),
                    (kSecMatchLimit, kSecMatchLimitOne),
                ]
            };
            let mut out: CFTypeRef = std::ptr::null();
            let status = Self::with(provider, &extra, |q| unsafe {
                SecItemCopyMatching(q.0, &mut out)
            });
            let out = Cf(out);
            match status {
                0 => {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            CFDataGetBytePtr(out.0),
                            CFDataGetLength(out.0) as usize,
                        )
                    };
                    Ok(Some(String::from_utf8_lossy(bytes).into_owned()))
                }
                NOT_FOUND => Ok(None),
                s => Err(failed("read", s)),
            }
        }

        fn set(&self, provider: &str, key: Option<&str>) -> Res<()> {
            let Some(key) = key else {
                let status = Self::with(provider, &[], |q| unsafe { SecItemDelete(q.0) });
                return match status {
                    0 | NOT_FOUND => Ok(()),
                    s => Err(failed("delete", s)),
                };
            };
            let value = data(key.as_bytes());
            let update = dict(&[(unsafe { kSecValueData }, value.0)]);
            let status = Self::with(provider, &[], |q| unsafe { SecItemUpdate(q.0, update.0) });
            match status {
                0 => Ok(()),
                NOT_FOUND => {
                    let extra = [(unsafe { kSecValueData }, value.0)];
                    let status = Self::with(provider, &extra, |q| unsafe {
                        SecItemAdd(q.0, std::ptr::null_mut())
                    });
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(failed("save", status))
                    }
                }
                s => Err(failed("save", s)),
            }
        }

        fn has(&self, provider: &str) -> bool {
            // Without the data: an item another build of the app made answers
            // without the access prompt.
            let extra = unsafe { [(kSecMatchLimit, kSecMatchLimitOne)] };
            Self::with(provider, &extra, |q| unsafe {
                SecItemCopyMatching(q.0, std::ptr::null_mut())
            }) == 0
        }

        fn place(&self) -> &'static str {
            "the macOS Keychain"
        }
    }
}

/// The system's key store for this build; `config` holds the fallback file.
pub fn system_keys(config: &Path) -> Box<dyn Keys> {
    #[cfg(target_os = "macos")]
    {
        let _ = config;
        Box::new(Keychain)
    }
    #[cfg(target_os = "android")]
    {
        let _ = config;
        Box::new(DeviceKeys)
    }
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    {
        Box::new(FileKeys(config.join("cloud-keys.json")))
    }
}

/// What one answer needs to reach its provider.
struct Target {
    provider: String,
    provider_name: String,
    api: String,
    key: Option<String>,
    model: String,
    thinking: Thinking,
}

#[derive(Clone)]
pub struct Cloud(Arc<Inner>);

struct Inner {
    path: PathBuf,
    saved: Mutex<Saved>,
    keys: Box<dyn Keys>,
    http: reqwest::Client,
}

impl Cloud {
    /// `config` holds `cloud.json`.
    pub fn new(config: &Path, keys: Box<dyn Keys>) -> Self {
        let path = config.join("cloud.json");
        let saved = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .build()
            .unwrap_or_default();
        Self(Arc::new(Inner {
            path,
            saved: Mutex::new(saved),
            keys,
            http,
        }))
    }

    fn save(&self, saved: Saved) -> Res<()> {
        crate::config::write_private(&self.0.path, &serde_json::to_vec_pretty(&saved).unwrap())
            .map_err(|e| format!("cannot save the cloud settings: {e}"))?;
        *self.0.saved.lock().unwrap() = saved;
        Ok(())
    }

    /// The providers for the settings: presets first, then the user's own
    /// servers, each with whether a key is there and the models picked.
    /// Blocks on the key store.
    pub fn view(&self) -> Value {
        let saved = self.0.saved.lock().unwrap().clone();
        let models = |id: &str| -> Vec<Pick> {
            saved
                .providers
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.models.clone())
                .unwrap_or_default()
        };
        let mut out: Vec<Value> = PRESETS
            .iter()
            .map(|p| {
                json!({ "id": p.id, "name": p.name, "api": p.api, "keys": p.keys, "own": false,
                        "key": self.0.keys.has(p.id), "models": models(p.id) })
            })
            .collect();
        for e in saved.providers.iter().filter(|e| preset(&e.id).is_none()) {
            out.push(
                json!({ "id": e.id, "name": e.name, "api": e.api, "keys": "", "own": true,
                             "key": self.0.keys.has(&e.id), "models": e.models }),
            );
        }
        let talk = json!({
            "model": saved.realtime.model,
            "voice": saved.realtime.voice,
            "models": TALK_MODELS.iter().map(|(id, name)| json!({ "id": id, "name": name })).collect::<Vec<_>>(),
            "voices": TALK_VOICES,
            "ready": self.0.keys.has("openai"),
        });
        let mut v = json!({ "providers": out, "place": self.0.keys.place(), "talk": talk });
        // The screens that can be looked at (`crate::look`): the Mac's and the phone's.
        if cfg!(any(target_os = "macos", target_os = "android")) {
            v["screen"] = json!({
                "model": saved.screen,
                "models": self.screen_models().into_iter()
                    .map(|(id, name)| json!({ "id": id, "name": name })).collect::<Vec<_>>(),
            });
        }
        v
    }

    fn known(&self, provider: &str) -> Res<()> {
        let own = self
            .0
            .saved
            .lock()
            .unwrap()
            .providers
            .iter()
            .any(|e| e.id == provider);
        if preset(provider).is_some() || own {
            Ok(())
        } else {
            Err(format!("There is no provider {provider}."))
        }
    }

    /// Saves the key of `provider`; none or empty removes it. Blocks.
    pub fn set_key(&self, provider: &str, key: Option<&str>) -> Res<()> {
        self.known(provider)?;
        let key = key.map(str::trim).filter(|k| !k.is_empty());
        self.0.keys.set(provider, key)
    }

    /// Adds a server of the user's own (LM Studio, a llama.cpp server, a
    /// company gateway) by the root its `/chat/completions` follows.
    pub fn add_server(&self, name: &str, api: &str) -> Res<String> {
        let api = api.trim().trim_end_matches('/');
        if !(api.starts_with("http://") || api.starts_with("https://")) {
            return Err("The address starts with http:// or https://, for example http://192.168.1.5:1234/v1.".into());
        }
        let mut saved = self.0.saved.lock().unwrap().clone();
        let id = (1..)
            .map(|n| format!("own-{n}"))
            .find(|id| !saved.providers.iter().any(|e| &e.id == id))
            .unwrap();
        let name = name.trim();
        saved.providers.push(Entry {
            id: id.clone(),
            name: if name.is_empty() {
                api.to_string()
            } else {
                name.to_string()
            },
            api: api.to_string(),
            models: Vec::new(),
        });
        self.save(saved)?;
        Ok(id)
    }

    /// Forgets a provider's key and picked models; a server of the user's
    /// own goes from the list. Blocks.
    pub fn remove(&self, provider: &str) -> Res<()> {
        self.known(provider)?;
        self.0.keys.set(provider, None)?;
        let mut saved = self.0.saved.lock().unwrap().clone();
        saved.providers.retain(|e| e.id != provider);
        self.save(saved)
    }

    /// The models the choosers show for `provider`.
    pub fn pick(&self, provider: &str, models: Vec<Pick>) -> Res<()> {
        self.known(provider)?;
        let mut saved = self.0.saved.lock().unwrap().clone();
        let models: Vec<Pick> = models
            .into_iter()
            .filter(|m| !m.id.trim().is_empty())
            .map(|m| Pick {
                name: if m.name.trim().is_empty() {
                    m.id.clone()
                } else {
                    m.name
                },
                id: m.id,
                context: m.context,
                levels: m.levels.map(|l| {
                    l.into_iter()
                        .filter(|l| LEVELS.iter().any(|(x, _)| x == l))
                        .collect()
                }),
                vision: m.vision,
            })
            .collect();
        match saved.providers.iter_mut().find(|e| e.id == provider) {
            Some(e) => e.models = models,
            None => saved.providers.push(Entry {
                id: provider.to_string(),
                models,
                ..Entry::default()
            }),
        }
        self.save(saved)
    }

    /// The picked models of every provider, as `(id, name)` for the choosers.
    pub fn models(&self) -> Vec<(String, String)> {
        let saved = self.0.saved.lock().unwrap();
        let mut out = Vec::new();
        for e in &saved.providers {
            let provider = preset(&e.id).map_or(e.name.as_str(), |p| p.name);
            for m in &e.models {
                out.push((
                    format!("{PREFIX}{}/{}", e.id, m.id),
                    format!("{} ({provider})", plain(&m.name)),
                ));
            }
        }
        out
    }

    /// The thinking levels model `id` takes, least first; None when not
    /// known, for the usual ones ([`USUAL`]).
    pub fn levels(&self, id: &str) -> Option<Vec<String>> {
        let (provider, model) = id.strip_prefix(PREFIX)?.split_once('/')?;
        let listed = {
            let saved = self.0.saved.lock().unwrap();
            saved
                .providers
                .iter()
                .find(|e| e.id == provider)
                .and_then(|e| e.models.iter().find(|m| m.id == model))
                .and_then(|m| m.levels.clone())
        };
        listed.or_else(|| match preset(provider)?.thinking {
            // The effort would be ignored: nothing to choose.
            Thinking::Ignored => Some(Vec::new()),
            // As `body` asks DeepSeek's own API.
            Thinking::DeepSeek => Some(["off", "low", "high"].map(String::from).to_vec()),
            Thinking::Reasoning | Thinking::Effort => None,
        })
    }

    /// The context window of the picked model `id`, when its provider said.
    pub fn context(&self, id: &str) -> Option<u64> {
        let (provider, model) = id.strip_prefix(PREFIX)?.split_once('/')?;
        let saved = self.0.saved.lock().unwrap();
        let e = saved.providers.iter().find(|e| e.id == provider)?;
        e.models
            .iter()
            .find(|m| m.id == model)?
            .context
            .filter(|c| *c > 0)
    }

    /// The name of cloud model `id`, if it is one of the picked ones.
    pub fn name(&self, id: &str) -> Option<String> {
        self.models()
            .into_iter()
            .find(|(m, _)| m == id)
            .map(|(_, n)| n)
    }

    /// Where `id` answers, with its key. Blocks on the key store.
    fn target(&self, id: &str) -> Res<Target> {
        let rest = id
            .strip_prefix(PREFIX)
            .ok_or("That is not a cloud model.")?;
        let (provider, model) = rest.split_once('/').ok_or("That is not a cloud model.")?;
        if self.name(id).is_none() {
            return Err("That cloud model is no longer picked; choose another.".into());
        }
        let saved = self.0.saved.lock().unwrap().clone();
        let entry = saved.providers.iter().find(|e| e.id == provider);
        let (provider_name, api, thinking) = match preset(provider) {
            Some(p) => (p.name.to_string(), p.api.to_string(), p.thinking),
            None => {
                let e = entry.ok_or("That provider is no longer set up.")?;
                (e.name.clone(), e.api.clone(), Thinking::Effort)
            }
        };
        let key = self.0.keys.get(provider)?;
        if key.is_none() && preset(provider).is_some() {
            return Err(format!(
                "Add your {provider_name} key first (Cloud models)."
            ));
        }
        Ok(Target {
            provider: provider.to_string(),
            provider_name,
            api,
            key,
            model: model.to_string(),
            thinking,
        })
    }

    fn get(&self, t: &Target, path: &str) -> reqwest::RequestBuilder {
        let r = self.0.http.get(format!("{}{path}", t.api));
        match &t.key {
            Some(k) => r.bearer_auth(k),
            None => r,
        }
    }

    /// The models `provider` offers, checking its key on the way.
    pub async fn list(&self, provider: &str) -> Res<Vec<Listed>> {
        self.known(provider)?;
        let saved = self.0.saved.lock().unwrap().clone();
        let (name, api) = match preset(provider) {
            Some(p) => (p.name.to_string(), p.api.to_string()),
            None => {
                let e = saved
                    .providers
                    .iter()
                    .find(|e| e.id == provider)
                    .ok_or("no such provider")?;
                (e.name.clone(), e.api.clone())
            }
        };
        // The key store may block (the Android plugin): read it off the runtime.
        let (me, p) = (self.clone(), provider.to_string());
        let key = tokio::task::spawn_blocking(move || me.0.keys.get(&p))
            .await
            .map_err(|e| e.to_string())??;
        if key.is_none() && preset(provider).is_some() {
            return Err(format!("Add your {name} key first."));
        }
        let t = Target {
            provider: provider.to_string(),
            provider_name: name.clone(),
            api,
            key,
            model: String::new(),
            thinking: Thinking::Effort,
        };
        // OpenRouter lists its models to anyone: its key has a page of its own.
        if t.provider == "openrouter" {
            check(&name, self.get(&t, "/key")).await?;
        }
        let path = if t.provider == "anthropic" {
            "/models?limit=1000"
        } else {
            "/models"
        };
        let v = check(&name, self.get(&t, path)).await?;
        let out = listed(&v);
        self.refresh(provider, &out);
        Ok(out)
    }

    /// The picks of `provider` take what its list says now of their window
    /// and thinking levels: picks saved before the app read them get them.
    fn refresh(&self, provider: &str, listed: &[Listed]) {
        let mut saved = self.0.saved.lock().unwrap().clone();
        let Some(e) = saved.providers.iter_mut().find(|e| e.id == provider) else {
            return;
        };
        let mut changed = false;
        for m in &mut e.models {
            if let Some(l) = listed.iter().find(|l| l.id == m.id) {
                let (context, levels, vision) = (
                    l.context.or(m.context),
                    l.levels.clone().or(m.levels.take()),
                    l.vision.or(m.vision),
                );
                changed |= context != m.context || levels != m.levels || vision != m.vision;
                (m.context, m.levels, m.vision) = (context, levels, vision);
            }
        }
        if changed && let Err(e) = self.save(saved) {
            crate::device::log(&format!("cloud: {e}"));
        }
    }

    /// Picks saved before the app read OpenRouter's thinking levels get them,
    /// once, from its list. Only the phone asks at start: on the computer the
    /// key's read could prompt for the Keychain.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    pub async fn heal(&self) {
        let stale = {
            let saved = self.0.saved.lock().unwrap();
            saved
                .providers
                .iter()
                .any(|e| e.id == "openrouter" && e.models.iter().any(|m| m.levels.is_none()))
        };
        if stale && let Err(e) = self.list("openrouter").await {
            crate::device::log(&format!("cloud: the levels of OpenRouter's models: {e}"));
        }
    }

    async fn prepare(&self, id: &str, mut ask: Ask) -> Res<(Target, Value)> {
        // A level the model does not take becomes the nearest it does: off
        // for a model that must think is a 400 from OpenRouter.
        if !ask.thinking.is_empty()
            && let Some(levels) = self.levels(id)
        {
            ask.thinking = fit(&ask.thinking, &levels);
        }
        let me = self.clone();
        let owned = id.to_string();
        let t = tokio::task::spawn_blocking(move || me.target(&owned))
            .await
            .map_err(|e| e.to_string())??;
        let body = body(&t, ask);
        Ok((t, body))
    }

    #[cfg(desktop)]
    pub(crate) async fn search_plan(&self, id: &str, ask: Ask) -> Res<chat::search::Plan> {
        let (t, body) = self.prepare(id, ask).await?;
        let req = if t.provider == "anthropic" {
            self.0
                .http
                .post(format!("{}/messages", t.api))
                .header("anthropic-version", "2023-06-01")
                .header("x-api-key", t.key.ok_or("Missing Anthropic key.")?)
        } else {
            self.chat_post(&t)
        };
        chat::search::Plan::new(req, body, &t.provider)
    }

    fn chat_post(&self, t: &Target) -> reqwest::RequestBuilder {
        let mut req = self.0.http.post(format!("{}/chat/completions", t.api));
        if let Some(k) = &t.key {
            req = req.bearer_auth(k);
        }
        req
    }

    /// One answer of cloud model `id`, streamed to `on_delta` like the local
    /// server's.
    pub async fn answer(
        &self,
        id: &str,
        ask: Ask,
        cancel: &AtomicBool,
        on_delta: impl FnMut(&str, &str),
    ) -> Res<Stats> {
        let (t, body) = self.prepare(id, ask).await?;
        chat::stream_request(self.chat_post(&t), body, cancel, on_delta)
            .await
            .map_err(|e| format!("{}: {e}", t.provider_name))
    }
}

/// What one answer asks of a cloud model.
pub struct Ask {
    pub messages: Vec<Value>,
    /// Empty for the provider's default, `none` or `off`, `low`, `medium` or
    /// `high`.
    pub thinking: String,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
}

/// A model's name without a maker it repeats: OpenRouter's "DeepSeek:
/// DeepSeek V4" reads "DeepSeek V4", while "OpenAI: GPT-6" stays.
fn plain(name: &str) -> &str {
    match name.split_once(": ") {
        Some((maker, rest)) if rest.to_lowercase().starts_with(&maker.to_lowercase()) => rest,
        _ => name,
    }
}

/// The request body for `t`, in the dialect of its provider.
fn body(t: &Target, ask: Ask) -> Value {
    let Ask {
        messages,
        thinking,
        max_tokens,
        temperature,
    } = ask;
    let thinking = thinking.as_str();
    let mut b = json!({ "model": t.model, "messages": messages });
    if let Some(m) = max_tokens.filter(|m| *m > 0) {
        // OpenAI's reasoning models refuse `max_tokens`.
        let field = if t.provider == "openai" {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        b[field] = m.into();
    } else if t.provider == "anthropic" {
        // Anthropic needs a length; current Claude models all allow this much.
        b["max_tokens"] = 8192.into();
    }
    // OpenAI's reasoning models take only their default temperature, and
    // Anthropic's newer ones answer 400 to any sampling value.
    if !matches!(t.provider.as_str(), "openai" | "anthropic")
        && let Some(x) = temperature
    {
        b["temperature"] = x.into();
    }
    let level = match thinking {
        "none" | "off" => None,
        l if LEVELS.iter().any(|(x, _)| *x == l) => Some(l),
        _ => return b,
    };
    match (t.thinking, level) {
        // OpenRouter answers 400 to `effort: none` for a model that must
        // think; the choosers do not offer off for one (`levels`).
        (Thinking::Reasoning, None) => b["reasoning"] = json!({ "enabled": false }),
        (Thinking::Reasoning, Some("on")) => b["reasoning"] = json!({ "enabled": true }),
        (Thinking::Reasoning, Some(l)) => b["reasoning"] = json!({ "effort": l }),
        (Thinking::Effort, Some(l)) if l != "on" => b["reasoning_effort"] = l.into(),
        (Thinking::DeepSeek, None) => b["thinking"] = json!({ "type": "disabled" }),
        (Thinking::DeepSeek, Some(l)) => {
            b["thinking"] = json!({ "type": "enabled" });
            b["reasoning_effort"] = (match l {
                "minimal" | "low" => "low",
                "max" => "max",
                _ => "high",
            })
            .into();
        }
        (Thinking::Effort, _) | (Thinking::Ignored, _) => {}
    }
    b
}

/// Sends `req` and returns its JSON, or the provider's own complaint.
async fn check(provider: &str, req: reqwest::RequestBuilder) -> Res<Value> {
    let resp = req
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| format!("{provider} does not answer: {e}"))?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or_default();
    if status.is_success() {
        return Ok(v);
    }
    let said = v["error"]["message"].as_str().unwrap_or_default();
    Err(match status.as_u16() {
        401 | 403 => format!("{provider} did not accept the key ({status}). {said}"),
        _ => format!("{provider} answered {status}. {said}"),
    }
    .trim()
    .to_string())
}

/// The thinking levels OpenRouter lists for model `m`, least first: its
/// `reasoning.supported_efforts`, without off when `mandatory`, and only on
/// and off when it lists no efforts.
fn levels_of(m: &Value, says: bool) -> Option<Vec<String>> {
    let r = &m["reasoning"];
    if !r.is_object() {
        return says.then(Vec::new);
    }
    let mut out: Vec<String> = match r["supported_efforts"].as_array() {
        Some(e) => LEVELS
            .iter()
            .map(|(l, _)| *l)
            .filter(|l| {
                let wire = if *l == "off" { "none" } else { l };
                *l != "on" && e.iter().any(|x| x.as_str() == Some(wire))
            })
            .map(String::from)
            .collect(),
        None => vec!["off".into(), "on".into()],
    };
    if r["mandatory"].as_bool() == Some(true) {
        out.retain(|l| l != "off");
    } else if !out.iter().any(|l| l == "off") {
        out.insert(0, "off".into());
    }
    Some(out)
}

/// The models of a `/models` answer, whichever provider's shape it has.
fn listed(v: &Value) -> Vec<Listed> {
    // A list that says how its models think (OpenRouter's) says it of each:
    // a model without it there has no thinking to choose.
    let says = v["data"]
        .as_array()
        .is_some_and(|d| d.iter().any(|m| m["reasoning"].is_object()));
    let mut out: Vec<Listed> = v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let id = m["id"].as_str()?.to_string();
            let name = m["name"]
                .as_str()
                .or(m["display_name"].as_str())
                .unwrap_or(&id)
                .to_string();
            let context = m["context_length"]
                .as_u64()
                .or(m["context_window"].as_u64())
                .or(m["max_input_tokens"].as_u64());
            let levels = levels_of(m, says);
            // OpenRouter's shape; the others do not say.
            let vision = m["architecture"]["input_modalities"]
                .as_array()
                .map(|a| a.iter().any(|x| x == "image"));
            Some(Listed {
                id,
                name,
                context,
                levels,
                vision,
            })
        })
        .collect();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

impl Cloud {
    /// The model that looks at the screen; empty for none.
    pub fn screen_model(&self) -> String {
        let id = self.0.saved.lock().unwrap().screen.clone();
        // A model no longer picked looks no more.
        if self.name(&id).is_some() {
            id
        } else {
            String::new()
        }
    }

    /// The picked models that may look at a picture: all but those their
    /// provider lists as text only.
    pub fn screen_models(&self) -> Vec<(String, String)> {
        let saved = self.0.saved.lock().unwrap();
        let text_only: Vec<String> = saved
            .providers
            .iter()
            .flat_map(|e| {
                e.models
                    .iter()
                    // DeepSeek's own API takes no pictures at all.
                    .filter(|m| m.vision == Some(false) || e.id == "deepseek")
                    .map(move |m| format!("{PREFIX}{}/{}", e.id, m.id))
            })
            .collect();
        drop(saved);
        self.models()
            .into_iter()
            .filter(|(id, _)| !text_only.contains(id))
            .collect()
    }

    pub fn set_screen(&self, id: &str) -> Res<()> {
        if !id.is_empty() && !self.screen_models().iter().any(|(m, _)| m == id) {
            return Err("That model is not picked, or does not take pictures.".into());
        }
        let mut saved = self.0.saved.lock().unwrap().clone();
        saved.screen = id.to_string();
        self.save(saved)
    }

    /// What cloud model `id` says of a JPEG picture, asked `prompt`.
    pub async fn see(&self, id: &str, prompt: &str, jpeg: &[u8]) -> Res<String> {
        use base64::Engine as _;
        let url = format!(
            "data:image/jpeg;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(jpeg)
        );
        let ask = Ask {
            messages: vec![json!({ "role": "user", "content": [
                { "type": "text", "text": prompt },
                { "type": "image_url", "image_url": { "url": url } },
            ] })],
            thinking: String::new(),
            max_tokens: Some(2000),
            temperature: None,
        };
        let mut out = String::new();
        let never = AtomicBool::new(false);
        let answer = self.answer(id, ask, &never, |text, _| out.push_str(text));
        tokio::time::timeout(Duration::from_secs(120), answer)
            .await
            .map_err(|_| "The model took too long to look at the screen.".to_string())??;
        let out = out.trim();
        if out.is_empty() {
            Err("The model said nothing about the picture.".into())
        } else {
            Ok(out.to_string())
        }
    }

    pub fn set_talk(&self, model: &str, voice: &str) -> Res<()> {
        if !TALK_MODELS.iter().any(|(id, _)| *id == model) {
            return Err(format!("There is no realtime model {model}."));
        }
        if !TALK_VOICES.contains(&voice) {
            return Err(format!("There is no voice {voice}."));
        }
        let mut saved = self.0.saved.lock().unwrap().clone();
        saved.realtime = Talk {
            model: model.into(),
            voice: voice.into(),
        };
        self.save(saved)
    }

    /// A key for one realtime session, made with the user's OpenAI key: the
    /// page connects with it within a minute and it is good for nothing
    /// else. `instructions` steer the voice, the chat so far included.
    pub async fn talk_key(&self, instructions: &str) -> Res<Value> {
        let me = self.clone();
        let key = tokio::task::spawn_blocking(move || me.0.keys.get("openai"))
            .await
            .map_err(|e| e.to_string())??
            .ok_or(
                "Add your OpenAI key under Cloud models first: the voice conversation runs there.",
            )?;
        let talk = self.0.saved.lock().unwrap().realtime.clone();
        let api = preset("openai").unwrap().api;
        let req = self
            .0
            .http
            .post(format!("{api}/realtime/client_secrets"))
            .bearer_auth(key)
            .json(&talk_body(&talk, instructions));
        let v = check("OpenAI", req).await?;
        let value = v["value"].as_str().ok_or("OpenAI sent no session key.")?;
        Ok(json!({
            "value": value,
            "expires_at": v["expires_at"],
            "model": talk.model,
            "voice": talk.voice,
        }))
    }
}

/// The session a realtime key opens: the user's speech transcribed for the
/// chat, turns found by meaning rather than by silence alone.
fn talk_body(talk: &Talk, instructions: &str) -> Value {
    let mut session = json!({
        "type": "realtime",
        "model": talk.model,
        "audio": {
            "input": {
                "transcription": { "model": "gpt-transcribe" },
                "turn_detection": { "type": "semantic_vad" },
            },
            "output": { "voice": talk.voice },
        },
    });
    if !instructions.trim().is_empty() {
        session["instructions"] = instructions.into();
    }
    json!({
        "expires_after": { "anchor": "created_at", "seconds": TALK_KEY_SECONDS },
        "session": session,
    })
}

// --- commands, the same on the computer and the phone ---

type St<'a> = tauri::State<'a, Cloud>;

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Res<T> + Send + 'static) -> Res<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn cloud_state(cloud: St<'_>) -> Res<Value> {
    let c = cloud.inner().clone();
    blocking(move || Ok(c.view())).await
}

#[tauri::command]
pub async fn cloud_key(cloud: St<'_>, provider: String, key: Option<String>) -> Res<()> {
    let c = cloud.inner().clone();
    blocking(move || c.set_key(&provider, key.as_deref())).await
}

#[tauri::command]
pub async fn cloud_server(cloud: St<'_>, name: String, api: String) -> Res<String> {
    cloud.add_server(&name, &api)
}

#[tauri::command]
pub async fn cloud_remove(cloud: St<'_>, provider: String) -> Res<()> {
    let c = cloud.inner().clone();
    blocking(move || c.remove(&provider)).await
}

#[tauri::command]
pub async fn cloud_list(cloud: St<'_>, provider: String) -> Res<Vec<Listed>> {
    cloud.list(&provider).await
}

#[tauri::command]
pub async fn cloud_talk_set(cloud: St<'_>, model: String, voice: String) -> Res<()> {
    cloud.set_talk(&model, &voice)
}

/// The model that looks at the screen (`crate::look`); "" for none.
#[tauri::command]
pub async fn cloud_screen_set(cloud: St<'_>, model: String) -> Res<()> {
    cloud.set_screen(&model)
}

/// A short-lived key for one voice conversation (`ui/realtime.js`).
#[tauri::command]
pub async fn cloud_talk_key(cloud: St<'_>, instructions: Option<String>) -> Res<Value> {
    cloud
        .talk_key(instructions.as_deref().unwrap_or_default())
        .await
}

#[tauri::command]
pub async fn cloud_pick(cloud: St<'_>, provider: String, models: Vec<Pick>) -> Res<()> {
    cloud.pick(&provider, models)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tachyon-cloud-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cloud(name: &str) -> Cloud {
        let dir = scratch(name);
        Cloud::new(&dir, Box::new(FileKeys(dir.join("keys.json"))))
    }

    fn target(provider: &str) -> Target {
        let p = preset(provider).unwrap();
        Target {
            provider: provider.into(),
            provider_name: p.name.into(),
            api: p.api.into(),
            key: Some("k".into()),
            model: "m".into(),
            thinking: p.thinking,
        }
    }

    #[test]
    fn each_provider_is_asked_to_think_in_its_own_dialect() {
        let ask = |thinking: &str, max_tokens, temperature| Ask {
            messages: vec![json!({ "role": "user", "content": "hi" })],
            thinking: thinking.into(),
            max_tokens,
            temperature,
        };
        // Off by the switch, not `effort: none`: a model that must think
        // answers 400 to that, and the choosers do not offer it off.
        let or = |l: &str| body(&target("openrouter"), ask(l, None, None))["reasoning"].clone();
        assert_eq!(or("off"), json!({ "enabled": false }));
        assert_eq!(or("on"), json!({ "enabled": true }));
        assert_eq!(or("max"), json!({ "effort": "max" }));
        assert_eq!(or("minimal"), json!({ "effort": "minimal" }));
        assert_eq!(
            body(&target("deepseek"), ask("max", None, None))["reasoning_effort"],
            "max"
        );
        let oa = body(&target("openai"), ask("high", Some(64), Some(0.2)));
        assert_eq!(
            (
                oa["reasoning_effort"].as_str(),
                oa["max_completion_tokens"].as_u64()
            ),
            (Some("high"), Some(64))
        );
        assert!(oa.get("max_tokens").is_none() && oa.get("temperature").is_none());
        assert_eq!(
            body(&target("groq"), ask("", None, Some(0.2)))["temperature"],
            0.2
        );
        // Off leaves the model's default: some refuse `none`.
        assert!(
            body(&target("openai"), ask("off", None, None))
                .get("reasoning_effort")
                .is_none()
        );
        let ds = body(&target("deepseek"), ask("medium", None, None));
        assert_eq!(
            (
                ds["thinking"]["type"].as_str(),
                ds["reasoning_effort"].as_str()
            ),
            (Some("enabled"), Some("high"))
        );
        let an = body(&target("anthropic"), ask("high", Some(10), Some(0.5)));
        assert!(an.get("temperature").is_none() && an.get("reasoning_effort").is_none());
        assert_eq!(an["max_tokens"], 10);
        // Anthropic needs a length even when the caller leaves it to the provider.
        assert_eq!(
            body(&target("anthropic"), ask("", None, None))["max_tokens"],
            8192
        );
        assert!(
            body(&target("openrouter"), ask("", None, None))
                .get("max_tokens")
                .is_none()
        );
        // The provider's default when nothing is chosen.
        assert!(
            body(&target("openrouter"), ask("", None, None))
                .get("reasoning")
                .is_none()
        );
    }

    #[test]
    fn keys_stay_out_of_the_settings_file_and_picks_reach_the_choosers() {
        let c = cloud("keys");
        c.set_key("openrouter", Some("  sk-or-secret \n")).unwrap();
        assert_eq!(
            c.0.keys.get("openrouter").unwrap().as_deref(),
            Some("sk-or-secret")
        );
        c.pick(
            "openrouter",
            vec![Pick {
                id: "anthropic/claude-sonnet-5-5".into(),
                name: "Claude Sonnet 5.5".into(),
                context: Some(1_000_000),
                levels: None,
                vision: None,
            }],
        )
        .unwrap();
        let file = std::fs::read_to_string(&c.0.path).unwrap();
        assert!(!file.contains("sk-or-secret"), "{file}");
        let id = "cloud:openrouter/anthropic/claude-sonnet-5-5";
        assert_eq!(
            plain("DeepSeek: DeepSeek V4.1 Flash"),
            "DeepSeek V4.1 Flash"
        );
        assert_eq!(plain("OpenAI: GPT-6"), "OpenAI: GPT-6");
        // The window the provider listed fills the agent's context meter.
        assert_eq!(c.context(id), Some(1_000_000));
        assert_eq!(c.context("cloud:openrouter/other"), None);
        assert_eq!(
            c.models(),
            vec![(id.to_string(), "Claude Sonnet 5.5 (OpenRouter)".to_string())]
        );
        let t = c.target(id).unwrap();
        assert_eq!(
            (t.model.as_str(), t.api.as_str()),
            (
                "anthropic/claude-sonnet-5-5",
                "https://openrouter.ai/api/v1"
            )
        );
        // A reloaded app sees the same.
        let again = Cloud::new(
            c.0.path.parent().unwrap(),
            Box::new(FileKeys(c.0.path.with_file_name("keys.json"))),
        );
        assert_eq!(again.models().len(), 1);
        c.remove("openrouter").unwrap();
        assert!(c.models().is_empty() && c.0.keys.get("openrouter").unwrap().is_none());
    }

    #[test]
    fn a_preset_needs_its_key_and_an_own_server_may_go_without() {
        let c = cloud("own");
        c.pick(
            "openai",
            vec![Pick {
                id: "gpt-6.2-sol".into(),
                name: String::new(),
                context: None,
                levels: None,
                vision: None,
            }],
        )
        .unwrap();
        let e = c.target("cloud:openai/gpt-6.2-sol").err().unwrap();
        assert!(e.contains("OpenAI key"), "{e}");
        assert!(c.add_server("LM Studio", "192.168.1.5:1234").is_err());
        let id = c
            .add_server("LM Studio", "http://192.168.1.5:1234/v1/")
            .unwrap();
        c.pick(
            &id,
            vec![Pick {
                id: "qwen".into(),
                name: String::new(),
                context: None,
                levels: None,
                vision: None,
            }],
        )
        .unwrap();
        let t = c.target(&format!("cloud:{id}/qwen")).unwrap();
        // The screen looks with a picked model that may take pictures only.
        c.pick(
            &id,
            vec![
                Pick {
                    id: "qwen".into(),
                    vision: Some(false),
                    ..Pick::default()
                },
                Pick {
                    id: "qwen-vl".into(),
                    vision: None,
                    ..Pick::default()
                },
            ],
        )
        .unwrap();
        let ids: Vec<String> = c.screen_models().into_iter().map(|(m, _)| m).collect();
        assert!(ids.contains(&format!("cloud:{id}/qwen-vl")), "{ids:?}");
        assert!(!ids.contains(&format!("cloud:{id}/qwen")), "{ids:?}");
        assert!(c.set_screen(&format!("cloud:{id}/qwen")).is_err());
        c.set_screen(&format!("cloud:{id}/qwen-vl")).unwrap();
        assert_eq!(c.screen_model(), format!("cloud:{id}/qwen-vl"));
        c.pick(&id, Vec::new()).unwrap();
        assert_eq!(c.screen_model(), "", "an unpicked model looks no more");
        assert_eq!(
            (t.api.as_str(), t.key.is_none()),
            ("http://192.168.1.5:1234/v1", true)
        );
        assert!(c.target("cloud:openai/not-picked").is_err());
    }

    /// Writes, reads and deletes one item of the real Keychain.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore]
    fn the_keychain_keeps_and_forgets_a_key() {
        let k = Keychain;
        let who = "__tachyon_test__";
        k.set(who, Some("first")).unwrap();
        k.set(who, Some("second")).unwrap();
        assert!(k.has(who));
        assert_eq!(k.get(who).unwrap().as_deref(), Some("second"));
        k.set(who, None).unwrap();
        assert!(!k.has(who) && k.get(who).unwrap().is_none());
        k.set(who, None).unwrap();
    }

    #[test]
    fn a_voice_session_keeps_its_choice_and_asks_for_a_short_key() {
        let c = cloud("talk");
        assert_eq!(c.0.saved.lock().unwrap().realtime, Talk::default());
        assert!(c.set_talk("gpt-realtime-9", "marin").is_err());
        assert!(c.set_talk("gpt-realtime-2.1", "nobody").is_err());
        c.set_talk("gpt-realtime-2.1", "cedar").unwrap();
        let again = Cloud::new(
            c.0.path.parent().unwrap(),
            Box::new(FileKeys(c.0.path.with_file_name("keys.json"))),
        );
        let talk = again.0.saved.lock().unwrap().realtime.clone();
        assert_eq!(
            (talk.model.as_str(), talk.voice.as_str()),
            ("gpt-realtime-2.1", "cedar")
        );
        let b = talk_body(&talk, "Answer in Russian.");
        assert_eq!(b["expires_after"]["seconds"], TALK_KEY_SECONDS);
        assert_eq!(b["session"]["audio"]["output"]["voice"], "cedar");
        assert_eq!(b["session"]["instructions"], "Answer in Russian.");
        assert!(
            talk_body(&talk, " ")["session"]
                .get("instructions")
                .is_none()
        );
    }

    #[test]
    fn a_model_offers_the_thinking_levels_its_provider_lists() {
        let v = json!({ "data": [
            // As OpenRouter lists DeepSeek V4.1 Flash.
            { "id": "ds", "reasoning": { "mandatory": false, "default_enabled": true,
                "supported_efforts": ["max", "high", "low", "none"], "default_effort": "high" } },
            { "id": "gem", "reasoning": { "mandatory": true,
                "supported_efforts": ["high", "medium", "low", "minimal"] } },
            { "id": "must", "reasoning": { "mandatory": true } },
            { "id": "may", "reasoning": { "mandatory": false } },
            { "id": "plain" }
        ]});
        let l = listed(&v);
        let of = |id: &str| {
            l.iter()
                .find(|m| m.id == id)
                .unwrap()
                .levels
                .clone()
                .unwrap()
        };
        assert_eq!(of("ds"), ["off", "low", "high", "max"]);
        assert_eq!(of("gem"), ["minimal", "low", "medium", "high"]);
        assert_eq!(of("must"), ["on"]);
        assert_eq!(of("may"), ["off", "on"]);
        assert!(of("plain").is_empty());
        // A list that does not say how its models think says nothing of any.
        assert_eq!(listed(&json!({ "data": [{ "id": "x" }] }))[0].levels, None);
        // OpenRouter says which models take pictures; the others do not.
        let v = json!({ "data": [
            { "id": "see", "architecture": { "input_modalities": ["text", "image"] } },
            { "id": "read", "architecture": { "input_modalities": ["text"] } },
            { "id": "x" }
        ]});
        let vision: Vec<Option<bool>> = listed(&v).into_iter().map(|m| m.vision).collect();
        assert_eq!(vision, [Some(false), Some(true), None]);
    }

    #[test]
    fn a_level_a_model_lacks_becomes_the_nearest_it_has() {
        let l = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(fit("medium", &l(&["off", "low", "high", "max"])), "low");
        assert_eq!(fit("high", &l(&["off", "low", "high", "max"])), "high");
        assert_eq!(
            fit("off", &l(&["minimal", "low", "medium", "high"])),
            "minimal"
        );
        assert_eq!(fit("high", &l(&["off", "on"])), "on");
        assert_eq!(fit("low", &l(&[])), "");
    }

    #[test]
    fn model_lists_of_every_shape_read_the_same() {
        let v = json!({ "data": [
            { "id": "b", "name": "B model", "context_length": 200000 },
            { "id": "a", "display_name": "A model", "max_input_tokens": 1000000 },
            { "id": "c", "context_window": 131072 },
            { "object": "model" }
        ]});
        let l = listed(&v);
        assert_eq!(
            l.iter()
                .map(|m| (m.id.as_str(), m.name.as_str(), m.context))
                .collect::<Vec<_>>(),
            vec![
                ("a", "A model", Some(1000000)),
                ("b", "B model", Some(200000)),
                ("c", "c", Some(131072))
            ]
        );
    }
}
