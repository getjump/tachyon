//! The phone's own models: a short list of GGUF files that run well on a
//! phone, plus any GGUF file of a public Hugging Face repo, and MLX
//! checkpoints for tachyon's own runtime. They download into the app's
//! storage, pinned to a commit and checked against their SHA-256, and run
//! without a computer: GGUF files with llama.cpp on the phone's NPU, GPU or
//! CPU, checkpoints with tachyon's portable runtime on the CPU. llama.cpp is
//! in builds with the `ondevice` feature and tachyon's runtime in builds with
//! `tachyon`; without them the commands answer that this build has none.

#![cfg_attr(desktop, allow(dead_code))]

use crate::chat::Event;
use crate::config;
use crate::gguf_hub;
use crate::text_only;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::State;
use tauri::ipc::Channel;
use tokio::io::AsyncWriteExt;

#[cfg(feature = "tachyon")]
mod tachyon;
#[cfg(feature = "tachyon")]
use tachyon::answer_tachyon;

type Res<T> = Result<T, String>;

/// A GGUF file the phone can download and run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// `repo/path`.
    pub id: String,
    pub name: String,
    pub repo: String,
    /// The commit the file is pinned to.
    pub revision: String,
    /// The file's path in the repo.
    pub path: String,
    /// The file's name in the app's storage.
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub params: u64,
    #[serde(default)]
    pub architecture: String,
    /// [`TACHYON`] for an MLX checkpoint tachyon's runtime runs; empty for a
    /// GGUF file llama.cpp runs.
    #[serde(default)]
    pub runtime: String,
    /// Small files a checkpoint needs besides its weights.
    #[serde(default)]
    pub extra: Vec<Extra>,
    /// The weights of a checkpoint published in several files, each kept
    /// whole; `path` is then their index. Empty for one weights file.
    #[serde(default)]
    pub shards: Vec<Extra>,
}

/// A file of a checkpoint downloaded whole into its folder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Extra {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

/// [`Model::runtime`] of a checkpoint for tachyon's portable runtime. Its
/// `file` is a folder; `bytes` and `sha256` are those of the text-only copy
/// of its weights ([`text_only`]).
pub const TACHYON: &str = "tachyon";

impl Model {
    pub fn tachyon(&self) -> bool {
        self.runtime == TACHYON
    }

    /// The bytes the weights take: the one file, or the index and shards.
    pub fn size(&self) -> u64 {
        self.bytes + self.shards.iter().map(|s| s.bytes).sum::<u64>()
    }
}

struct Known {
    name: &'static str,
    repo: &'static str,
    revision: &'static str,
    path: &'static str,
    bytes: u64,
    sha256: &'static str,
    license: &'static str,
    params: u64,
    architecture: &'static str,
    runtime: &'static str,
    /// Path, size and SHA-256 of each [`Extra`].
    extra: &'static [(&'static str, u64, &'static str)],
    /// Path, size and SHA-256 of each shard ([`Model::shards`]).
    shards: &'static [(&'static str, u64, &'static str)],
}

/// Models known to run on phones. The GGUF files are all Q4_0: the format
/// the CPU (KleidiAI), GPU (Adreno OpenCL) and NPU (Hexagon) kernels of
/// llama.cpp are made for. The MLX checkpoints are 4-bit, for tachyon's
/// runtime. Sizes, hashes and commits are Hugging Face's, except a
/// checkpoint's weights in one file, pinned as the app's text-only copy; a
/// checkpoint in several files keeps them whole.
const KNOWN: &[Known] = &[
    Known {
        name: "Qwen3.5 2B",
        repo: "unsloth/Qwen3.5-2B-GGUF",
        revision: "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        path: "Qwen3.5-2B-Q4_0.gguf",
        bytes: 1_214_873_856,
        sha256: "cd70221bebaee0503e0f6717e174250cd7825aa88438b3aabec9ad55731d9bb1",
        license: "apache-2.0",
        params: 1_881_825_088,
        architecture: "qwen35",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "Qwen3.5 0.8B",
        repo: "unsloth/Qwen3.5-0.8B-GGUF",
        revision: "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
        path: "Qwen3.5-0.8B-Q4_0.gguf",
        bytes: 507_154_688,
        sha256: "444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c",
        license: "apache-2.0",
        params: 752_393_024,
        architecture: "qwen35",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "Qwen3.5 4B",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
        path: "Qwen3.5-4B-Q4_0.gguf",
        bytes: 2_583_221_408,
        sha256: "298fcb5fe7a77ccc79745ae24751560c5ac56874caff4bb39b1f2055bd72b8bb",
        license: "apache-2.0",
        params: 4_205_751_296,
        architecture: "qwen35",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "Gemma 3 1B",
        repo: "unsloth/gemma-3-1b-it-GGUF",
        revision: "f0b45be0aac41bd6a100a4b5734cad5f67255bfb",
        path: "gemma-3-1b-it-Q4_0.gguf",
        bytes: 721_918_496,
        sha256: "27ee88e03be02e9ba73def9a819d570d8ad73716e50769e87f374ae394b0276e",
        license: "gemma",
        params: 999_885_952,
        architecture: "gemma3",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "LFM2 1.2B",
        repo: "LiquidAI/LFM2-1.2B-GGUF",
        revision: "5399e76c648f4eb8c053feb1ab747277dea5bf8b",
        path: "LFM2-1.2B-Q4_0.gguf",
        bytes: 695_749_568,
        sha256: "2cd9650c6ca71dca428cccb552b65ebc027f6c86c48e530a9d414fd67b33530b",
        license: "lfm1.0",
        params: 1_170_340_608,
        architecture: "lfm2",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "Llama 3.2 3B",
        repo: "unsloth/Llama-3.2-3B-Instruct-GGUF",
        revision: "e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31",
        path: "Llama-3.2-3B-Instruct-Q4_0.gguf",
        bytes: 1_921_909_184,
        sha256: "18eafaccbd0a63d9f2f5bd9d76e718ff57d8fc6e147d1f753f3975ac4a8938f0",
        license: "llama3.2",
        params: 3_212_749_888,
        architecture: "llama",
        runtime: "",
        shards: &[],
        extra: &[],
    },
    Known {
        name: "Qwen3.5 0.8B",
        repo: "mlx-community/Qwen3.5-0.8B-4bit",
        revision: "da28692b5f139cb0ec58a356b437486b7dac7462",
        path: text_only::WEIGHTS,
        bytes: 424_026_856,
        sha256: "908129db3a1020341160a8add60bffe9189d960634fb020529126529c368a1f1",
        license: "apache-2.0",
        params: 752_393_024,
        architecture: "qwen3_5",
        runtime: TACHYON,
        shards: &[],
        extra: &[
            (
                "config.json",
                3112,
                "ba7770da23eae5ebd6827571f086e331956b33f4442a9e876fb4aa10969a6772",
            ),
            (
                "tokenizer.json",
                19_989_343,
                "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
            ),
        ],
    },
    Known {
        name: "Qwen3.5 2B",
        repo: "mlx-community/Qwen3.5-2B-4bit",
        revision: "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
        path: text_only::WEIGHTS,
        bytes: 1_059_404_944,
        sha256: "26da1b00465830b7b6a3b219dbe565f4db83f4dde178246fec7cac84d83514c4",
        license: "apache-2.0",
        params: 1_881_825_088,
        architecture: "qwen3_5",
        runtime: TACHYON,
        shards: &[],
        extra: &[
            (
                "config.json",
                3113,
                "beb7fc5a6e0405fe332821cf1a8ef7b69bb390a8c8933171647de5579debf949",
            ),
            (
                "tokenizer.json",
                19_989_343,
                "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
            ),
        ],
    },
    // Larger than a phone's memory. tachyon maps the weights and reads the
    // routed experts a step picks from storage as it needs them
    // (`docs/BACKENDS.md`), so it runs, slowly. The vision tower (0.9 GB)
    // stays in the shards: cutting it out would rewrite every shard.
    Known {
        name: "Qwen4 35B-A3B",
        repo: "mlx-community/Qwen4-35B-A3B-4bit",
        revision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
        path: "model.safetensors.index.json",
        bytes: 251_324,
        sha256: "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d",
        license: "apache-2.0",
        // The name's count; the index's metadata counts packed words.
        params: 35_000_000_000,
        architecture: "qwen4_moe",
        runtime: TACHYON,
        extra: &[
            (
                "config.json",
                4765,
                "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db",
            ),
            (
                "tokenizer.json",
                13_305_274,
                "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
            ),
        ],
        shards: &[
            (
                "model-00001-of-00007.safetensors",
                4_840_536_296,
                "5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46",
            ),
            (
                "model-00002-of-00007.safetensors",
                5_040_107_375,
                "6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd",
            ),
            (
                "model-00003-of-00007.safetensors",
                5_309_039_490,
                "677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd",
            ),
            (
                "model-00004-of-00007.safetensors",
                5_269_865_294,
                "cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229",
            ),
            (
                "model-00005-of-00007.safetensors",
                5_266_925_558,
                "cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2",
            ),
            (
                "model-00006-of-00007.safetensors",
                5_360_164_735,
                "27fecdee1a97dc43e943c2541e0989b3e23c1c977df691f3a7332986e0ce62bc",
            ),
            (
                "model-00007-of-00007.safetensors",
                1_068_319_037,
                "dc74cdf43a2e5f072801154001fe05b290117a73d8d6def012bfe8b3ade488a3",
            ),
        ],
    },
];

/// The model a phone uses until another is chosen.
pub const DEFAULT: &str = "unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_0.gguf";

fn known() -> Vec<Model> {
    let files = |list: &[(&str, u64, &str)]| -> Vec<Extra> {
        list.iter()
            .map(|&(path, bytes, sha256)| Extra {
                path: path.into(),
                bytes,
                sha256: sha256.into(),
            })
            .collect()
    };
    KNOWN
        .iter()
        .map(|k| {
            let tachyon = k.runtime == TACHYON;
            Model {
                id: format!("{}/{}", k.repo, k.path),
                name: k.name.into(),
                repo: k.repo.into(),
                revision: k.revision.into(),
                path: k.path.into(),
                file: if tachyon {
                    k.repo.replace('/', "--")
                } else {
                    gguf_hub::base_name(k.path).into()
                },
                bytes: k.bytes,
                sha256: k.sha256.into(),
                quant: if tachyon {
                    "4-bit".into()
                } else {
                    gguf_hub::quant_of(k.path)
                },
                license: k.license.into(),
                params: k.params,
                architecture: k.architecture.into(),
                runtime: k.runtime.into(),
                extra: files(k.extra),
                shards: files(k.shards),
            }
        })
        .collect()
}

/// A readable name from a file name: `Qwen3.5-9B-Q4_K_M.gguf` is
/// `Qwen3.5-9B`.
fn name_of(path: &str, quant: &str) -> String {
    let base = gguf_hub::base_name(path);
    let stem = base.strip_suffix(".gguf").unwrap_or(base);
    let lower = stem.to_ascii_lowercase();
    let q = quant.to_ascii_lowercase();
    let cut = (!q.is_empty())
        .then(|| lower.rfind(&q))
        .flatten()
        .unwrap_or(stem.len());
    let name = stem[..cut].trim_end_matches(['-', '_', '.']);
    let name = name
        .strip_suffix("-UD")
        .or_else(|| name.strip_suffix("-ud"))
        .unwrap_or(name);
    if name.is_empty() { stem } else { name }.to_string()
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Prefs {
    /// `auto`, or a ggml device name such as `GPUOpenCL`, `HTP0` or `CPU`.
    backend: String,
    /// The id of the model chats run on; empty is [`DEFAULT`].
    #[serde(default)]
    model: String,
    /// Tokens a chat may fill; one of [`CONTEXTS`], else [`CONTEXT`].
    #[serde(default)]
    context: u32,
}

/// The context a chat gets unless the user picks another.
pub const CONTEXT: usize = 8192;

/// The contexts the user can pick. The cache grows with the context: on
/// llama.cpp it is allocated when the model loads, on tachyon's runtime as
/// the chat fills it.
pub const CONTEXTS: [usize; 5] = [4096, 8192, 16384, 32768, 65536];

/// Prompts that add at least this many tokens go to the GPU in `auto`.
#[cfg(feature = "ondevice")]
const PREFILL_MIN_TOKENS: usize = 96;

/// Space a download leaves free on the phone.
const FREE_SPACE_MARGIN: u64 = 256 << 20;

#[derive(Clone, Serialize)]
pub struct Run {
    device: String,
    prompt_device: String,
    prompt_tokens: usize,
    reused: usize,
    generated: usize,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
    ttft_ms: Option<u64>,
    context: usize,
    cached: usize,
    /// A cloud model's reason for ending, when it was not just done:
    /// `length` or `content_filter` ([`finish`]).
    #[serde(skip)]
    finish: &'static str,
}

/// A provider's `finish_reason`, as far as the agent tells the user why an
/// answer was empty.
pub(crate) fn finish(reason: Option<&str>) -> &'static str {
    match reason {
        Some("length") => "length",
        Some("content_filter") => "content_filter",
        _ => "",
    }
}

#[derive(Serialize)]
pub struct CloudView {
    id: String,
    name: String,
    /// Its thinking levels, least first ([`crate::cloud::Cloud::levels`]).
    levels: Vec<String>,
}

#[derive(Clone, Serialize)]
pub struct DeviceView {
    name: String,
    kind: String,
    description: String,
}

#[derive(Serialize)]
pub struct ModelView {
    id: String,
    name: String,
    repo: String,
    quant: String,
    license: String,
    params: u64,
    architecture: String,
    /// [`TACHYON`], or empty for llama.cpp.
    runtime: String,
    bytes: u64,
    have: u64,
    ready: bool,
    builtin: bool,
    /// `fits`, `tight`, `too_big`, or empty when the phone's memory is
    /// unknown.
    fit: &'static str,
}

#[derive(Serialize)]
pub struct View {
    built: bool,
    /// The build has tachyon's runtime.
    tachyon: bool,
    /// The active model's [`Model::runtime`].
    runtime: String,
    problem: Option<String>,
    /// The id, name and state of the model chats run on.
    active: String,
    model: String,
    bytes: u64,
    have: u64,
    ready: bool,
    /// The model that is downloading, if one is.
    download: Option<String>,
    models: Vec<ModelView>,
    /// The picked cloud models (`crate::cloud`); `runtime` is `cloud` when
    /// one of them is chosen.
    cloud: Vec<CloudView>,
    memory: Option<u64>,
    storage_free: Option<u64>,
    backend: String,
    /// The context chats get and the ones to pick from.
    context: usize,
    contexts: &'static [usize],
    devices: Vec<DeviceView>,
    loaded: Option<String>,
    load_ms: Option<u64>,
    /// The GPU that reads long prompts for the CPU, once it is loaded.
    prefill: Option<String>,
    prefill_ms: Option<u64>,
    prefill_problem: Option<String>,
    last: Option<Run>,
}

#[derive(Clone, Serialize)]
pub struct Progress {
    id: String,
    have: u64,
    total: u64,
}

#[cfg(feature = "ondevice")]
struct Loaded {
    engine: tachyon_ggml::Engine,
    /// The id of the model it holds.
    model: String,
    backend: String,
    load_ms: u64,
    prefill_ms: Option<u64>,
}

/// A checkpoint loaded in tachyon's runtime.
#[cfg(feature = "tachyon")]
struct Portable {
    graph: tachyon_portable::PortableGraph,
    tokenizer: tachyon_model::tokenizer::Tokenizer,
    /// Ids that end an answer: the config's and ChatML's end markers.
    stops: Vec<u32>,
    model: String,
    load_ms: u64,
}

/// The chat that is answering, its stop flag (llama.cpp's) and its cancel
/// flag (tachyon's).
type Running = (u64, Arc<AtomicI32>, Arc<AtomicBool>);

#[derive(Clone)]
pub struct Local(Arc<Inner>);

impl std::ops::Deref for Local {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.0
    }
}

pub struct Inner {
    /// Where downloaded models live (app storage).
    store: PathBuf,
    /// Where a model pushed over adb is picked up (the app's external files).
    pushed: Option<PathBuf>,
    prefs_path: PathBuf,
    prefs: Mutex<Prefs>,
    /// Models added from Hugging Face, besides [`KNOWN`].
    added_path: PathBuf,
    added: Mutex<Vec<Model>>,
    download: Mutex<Option<(String, Arc<AtomicBool>)>>,
    running: Mutex<Option<Running>>,
    last: Mutex<Option<Run>>,
    /// Changes whenever the loaded engine is dropped, so a GPU copy that
    /// finishes loading late does not attach to a newer engine.
    #[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
    epoch: AtomicU64,
    prefill_problem: Mutex<Option<String>>,
    http: reqwest::Client,
    /// Models in the cloud with the user's key (`crate::cloud`), offered
    /// beside the phone's.
    cloud: std::sync::OnceLock<crate::cloud::Cloud>,
    #[cfg(feature = "ondevice")]
    engine: Mutex<Option<Loaded>>,
    #[cfg(feature = "tachyon")]
    portable: Mutex<Option<Portable>>,
}

fn read_json<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

impl Local {
    /// `config` holds the settings (`local.json`) and the added models
    /// (`models.json`).
    pub fn new(store: PathBuf, pushed: Option<PathBuf>, config: &Path) -> Self {
        let prefs_path = config.join("local.json");
        let added_path = config.join("models.json");
        Self(Arc::new(Inner {
            store,
            pushed,
            prefs: Mutex::new(read_json(&prefs_path)),
            prefs_path,
            added: Mutex::new(read_json(&added_path)),
            added_path,
            download: Mutex::new(None),
            running: Mutex::new(None),
            last: Mutex::new(None),
            epoch: AtomicU64::new(0),
            prefill_problem: Mutex::new(None),
            http: gguf_hub::client(),
            cloud: std::sync::OnceLock::new(),
            #[cfg(feature = "ondevice")]
            engine: Mutex::new(None),
            #[cfg(feature = "tachyon")]
            portable: Mutex::new(None),
        }))
    }

    pub fn set_cloud(&self, cloud: crate::cloud::Cloud) {
        let _ = self.0.cloud.set(cloud);
    }
}

impl Inner {
    #[cfg(feature = "ondevice")]
    fn unload(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        *self.prefill_problem.lock().unwrap() = None;
        *self.engine.lock().unwrap() = None;
        #[cfg(feature = "tachyon")]
        {
            *self.portable.lock().unwrap() = None;
        }
    }

    fn models(&self) -> Vec<Model> {
        let mut all = known();
        // A build without tachyon's runtime cannot run its checkpoints.
        all.retain(|m| cfg!(feature = "tachyon") || !m.tachyon());
        all.extend(self.added.lock().unwrap().iter().cloned());
        all
    }

    fn find(&self, id: &str) -> Res<Model> {
        self.models()
            .into_iter()
            .find(|m| m.id == id)
            .ok_or_else(|| "That model is not in the list.".to_string())
    }

    /// The phone's model chats run on: the chosen one while it is in the
    /// list, the default while a cloud model is chosen.
    pub fn active(&self) -> Model {
        let id = self.prefs.lock().unwrap().model.clone();
        let all = self.models();
        all.iter()
            .find(|m| m.id == id)
            .or_else(|| all.iter().find(|m| m.id == DEFAULT))
            .cloned()
            .expect("the default model is known")
    }

    /// The cloud model chats run on, when one is chosen and still picked, as
    /// `(id, name)`.
    pub fn cloud_choice(&self) -> Option<(String, String)> {
        let id = self.prefs.lock().unwrap().model.clone();
        if !crate::cloud::is_cloud(&id) {
            return None;
        }
        let name = self.cloud.get()?.name(&id)?;
        Some((id, name))
    }

    /// The thinking levels of the model chats run on, least first.
    pub fn levels(&self) -> Vec<String> {
        self.cloud_choice()
            .and_then(|(id, _)| self.cloud.get()?.levels(&id))
            .unwrap_or_else(|| crate::cloud::USUAL.map(String::from).to_vec())
    }

    /// The model chats run on, on the phone or in the cloud, as `(id, name)`.
    pub fn chosen(&self) -> (String, String) {
        self.cloud_choice().unwrap_or_else(|| {
            let m = self.active();
            (m.id, m.name)
        })
    }

    /// What to do before the chosen model can answer, if anything.
    pub fn missing(&self) -> Option<String> {
        if self.cloud_choice().is_some() {
            return None;
        }
        let m = self.active();
        self.present(&m)
            .is_none()
            .then(|| format!("Download {} first.", m.name))
    }

    /// Chats and the agent answer with model `id` from the next message on.
    pub fn choose(&self, id: &str) -> Res<()> {
        let id = if crate::cloud::is_cloud(id) {
            self.cloud
                .get()
                .and_then(|c| c.name(id))
                .ok_or("That cloud model is not picked; add it under Cloud models.")?;
            id.to_string()
        } else {
            self.find(id)?.id
        };
        if id == self.prefs.lock().unwrap().model {
            return Ok(());
        }
        if self.running.lock().unwrap().is_some() {
            return Err("Stop the answer first.".into());
        }
        let prefs = Prefs {
            model: id,
            ..self.prefs.lock().unwrap().clone()
        };
        self.save_prefs(prefs)?;
        #[cfg(feature = "ondevice")]
        self.unload();
        *self.last.lock().unwrap() = None;
        Ok(())
    }

    /// The models that can answer, as `(id, name)`: the phone's downloaded
    /// ones in the list's order, then the picked cloud ones.
    pub fn downloaded(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .models()
            .into_iter()
            .filter(|m| self.present(m).is_some())
            .map(|m| (m.id, m.name))
            .collect();
        out.extend(self.cloud.get().map(|c| c.models()).unwrap_or_default());
        out
    }

    fn save_prefs(&self, prefs: Prefs) -> Res<()> {
        config::write_private(&self.prefs_path, &serde_json::to_vec(&prefs).unwrap())
            .map_err(|e| format!("cannot save the setting: {e}"))?;
        *self.prefs.lock().unwrap() = prefs;
        Ok(())
    }

    fn save_added(&self, added: Vec<Model>) -> Res<()> {
        config::write_private(&self.added_path, &serde_json::to_vec(&added).unwrap())
            .map_err(|e| format!("cannot save the model list: {e}"))?;
        *self.added.lock().unwrap() = added;
        Ok(())
    }

    /// A checkpoint's folder.
    fn folder(&self, m: &Model) -> PathBuf {
        self.store.join(&m.file)
    }

    /// The model file, or a checkpoint's weights.
    fn target(&self, m: &Model) -> PathBuf {
        if m.tachyon() && m.shards.is_empty() {
            self.folder(m).join(text_only::WEIGHTS)
        } else if m.tachyon() {
            self.folder(m).join(gguf_hub::base_name(&m.path))
        } else {
            self.store.join(&m.file)
        }
    }

    fn partial(&self, m: &Model) -> PathBuf {
        with_suffix(&self.target(m), ".part")
    }

    fn importing(&self, m: &Model) -> PathBuf {
        with_suffix(&self.target(m), ".import")
    }

    /// A file pushed over adb keeps its name on Hugging Face. Checkpoints
    /// only download.
    fn pushed_file(&self, m: &Model) -> Option<PathBuf> {
        if m.tachyon() {
            return None;
        }
        self.pushed
            .as_ref()
            .map(|p| p.join(gguf_hub::base_name(&m.path)))
    }

    fn extra_path(&self, m: &Model, x: &Extra) -> PathBuf {
        self.folder(m).join(gguf_hub::base_name(&x.path))
    }

    /// Where a checkpoint in several files pushed over adb is picked up: a
    /// folder named like its repo (`Qwen4-35B-A3B-4bit/`), as `hf download
    /// --local-dir` leaves it.
    fn pushed_folder(&self, m: &Model) -> Option<PathBuf> {
        if m.shards.is_empty() {
            return None;
        }
        let name = m.repo.rsplit('/').next()?;
        self.pushed.as_ref().map(|p| p.join(name))
    }

    /// Every file of a checkpoint in several files, each kept whole: the
    /// index, the small files and the shards.
    fn whole_files(&self, m: &Model) -> Vec<Extra> {
        let index = Extra {
            path: m.path.clone(),
            bytes: m.bytes,
            sha256: m.sha256.clone(),
        };
        std::iter::once(index)
            .chain(m.extra.iter().cloned())
            .chain(m.shards.iter().cloned())
            .collect()
    }

    /// A complete copy of file `x` of `m`: the app's, else a pushed one.
    fn located(&self, m: &Model, x: &Extra) -> Option<PathBuf> {
        let name = gguf_hub::base_name(&x.path);
        std::iter::once(self.extra_path(m, x))
            .chain(self.pushed_folder(m).map(|p| p.join(name)))
            .find(|p| complete(p, x.bytes))
    }

    /// The complete model file, downloaded or pushed. A pushed file is only
    /// a candidate: [`Inner::adopt`] checks it before anything reads it. A
    /// checkpoint also needs its extra files.
    pub fn present(&self, m: &Model) -> Option<PathBuf> {
        if !m.shards.is_empty() {
            let files = self.whole_files(m);
            return files
                .iter()
                .all(|x| self.located(m, x).is_some())
                .then(|| self.folder(m));
        }
        if m.tachyon()
            && !m
                .extra
                .iter()
                .all(|x| complete(&self.extra_path(m, x), x.bytes))
        {
            return None;
        }
        std::iter::once(self.target(m))
            .chain(self.pushed_file(m))
            .find(|p| complete(p, m.bytes))
    }

    fn have(&self, m: &Model) -> u64 {
        if self.present(m).is_some() {
            m.size()
        } else if !m.shards.is_empty() {
            // The index and shards here; ready only once present.
            let index = self.whole_files(m).swap_remove(0);
            let here: u64 = std::iter::once(&index)
                .chain(&m.shards)
                .map(|x| match self.located(m, x) {
                    Some(_) => x.bytes,
                    None => std::fs::metadata(with_suffix(&self.extra_path(m, x), ".part"))
                        .map_or(0, |f| f.len().min(x.bytes)),
                })
                .sum();
            here.min(m.size() - 1)
        } else {
            std::fs::metadata(self.partial(m)).map_or(0, |f| f.len())
        }
    }

    /// The model file to load, always in the app's private storage: a file
    /// pushed into the external folder is copied in while its SHA-256 is
    /// checked, so nothing else can change it between the check and the load.
    #[cfg(feature = "ondevice")]
    fn adopt(&self, m: &Model, send: &dyn Fn(Event)) -> Res<PathBuf> {
        let target = self.target(m);
        if std::fs::metadata(&target).is_ok_and(|f| f.len() == m.bytes) {
            return Ok(target);
        }
        let src = self
            .pushed_file(m)
            .filter(|p| std::fs::metadata(p).is_ok_and(|f| f.len() == m.bytes))
            .ok_or("Download the model first.")?;
        send(Event::Status {
            text: "Checking the copied model file...".into(),
        });
        std::fs::create_dir_all(&self.store)
            .map_err(|e| format!("cannot create {}: {e}", self.store.display()))?;
        import(&src, &self.importing(m), &target, &m.sha256)?;
        Ok(target)
    }

    /// Moves the pushed files of a checkpoint in several files into the
    /// app's storage, each checked against its SHA-256 on the way, as
    /// [`Inner::adopt`] does for one file.
    #[cfg(any(feature = "tachyon", test))]
    fn adopt_checkpoint(&self, m: &Model, send: &dyn Fn(Event)) -> Res<()> {
        let Some(pushed) = self.pushed_folder(m) else {
            return Ok(());
        };
        let files = self.whole_files(m);
        let waiting: Vec<&Extra> = files
            .iter()
            .filter(|x| !complete(&self.extra_path(m, x), x.bytes))
            .collect();
        if waiting.is_empty() {
            return Ok(());
        }
        let folder = self.folder(m);
        std::fs::create_dir_all(&folder)
            .map_err(|e| format!("cannot create {}: {e}", folder.display()))?;
        for (i, x) in waiting.iter().enumerate() {
            let src = pushed.join(gguf_hub::base_name(&x.path));
            if !complete(&src, x.bytes) {
                return Err(format!("Download {} first.", m.name));
            }
            send(Event::Status {
                text: format!(
                    "Checking the copied model, file {} of {}...",
                    i + 1,
                    waiting.len()
                ),
            });
            let dst = self.extra_path(m, x);
            import(&src, &with_suffix(&dst, ".import"), &dst, &x.sha256)?;
        }
        // Empty now; anything else pushed there stays.
        let _ = std::fs::remove_dir(&pushed);
        Ok(())
    }

    /// Where the library that runs on the NPU is written for the NPU to load.
    #[cfg(feature = "npu")]
    fn npu_dir(&self) -> PathBuf {
        self.store.parent().unwrap_or(&self.store).join("npu")
    }

    fn backend(&self) -> String {
        let b = self.prefs.lock().unwrap().backend.clone();
        if b.is_empty() { "auto".into() } else { b }
    }

    /// The context chats get, in tokens.
    pub fn context(&self) -> usize {
        let c = self.prefs.lock().unwrap().context as usize;
        if CONTEXTS.contains(&c) { c } else { CONTEXT }
    }

    /// Stops the local generation of chat `id`, if that is what runs.
    pub fn stop_all(&self) {
        if let Some((_, stop, cancel)) = self.running.lock().unwrap().as_ref() {
            stop.store(1, Ordering::Relaxed);
            cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn stop(&self, id: u64) {
        if let Some((running, stop, cancel)) = self.running.lock().unwrap().as_ref()
            && *running == id
        {
            stop.store(1, Ordering::Relaxed);
            cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Whether `p` is a file of `bytes` bytes.
fn complete(p: &Path, bytes: u64) -> bool {
    std::fs::metadata(p).is_ok_and(|f| f.len() == bytes)
}

/// `path` with `suffix` added to its file name.
pub(crate) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

fn problem() -> Option<String> {
    #[cfg(feature = "ondevice")]
    {
        tachyon_ggml::cpu_check().err()
    }
    #[cfg(not(feature = "ondevice"))]
    {
        Some("This build of the app has no on-device runtime.".into())
    }
}

/// The NPU is listed before it is set up, since setting it up opens a
/// session on it; that waits until a model loads there.
fn devices() -> Vec<DeviceView> {
    #[cfg(feature = "ondevice")]
    {
        if tachyon_ggml::cpu_check().is_ok() {
            #[cfg_attr(not(feature = "npu"), allow(unused_mut))]
            let mut list: Vec<DeviceView> = tachyon_ggml::devices()
                .into_iter()
                .map(|d| DeviceView {
                    name: d.name,
                    kind: d.kind,
                    description: d.description,
                })
                .collect();
            #[cfg(feature = "npu")]
            if let Some(arch) = tachyon_ggml::npu_arch()
                && !list.iter().any(|d| d.kind == "npu")
            {
                list.push(DeviceView {
                    name: tachyon_ggml::NPU_DEVICE.into(),
                    kind: "npu".into(),
                    description: format!("Hexagon v{arch}"),
                });
            }
            return list;
        }
    }
    Vec::new()
}

/// Free bytes on the file system that holds `path`.
#[cfg(unix)]
// The `statvfs` fields are u32 on some targets and u64 on others.
#[allow(clippy::useless_conversion)]
pub(crate) fn free_space(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    let c = std::ffi::CString::new(probe.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    Some(u64::from(s.f_bavail).saturating_mul(u64::from(s.f_frsize)))
}

#[cfg(not(unix))]
pub(crate) fn free_space(_: &Path) -> Option<u64> {
    None
}

/// How a model of `bytes` sits in a phone with `memory` bytes of RAM at a
/// context of `context` tokens: `fits`, `tight` or `too_big`. An estimate:
/// the weights, the context's cache and the runtime's buffers (about 15% and
/// 300 MB at 8192 tokens, the cache part growing with the context), against
/// the share of the RAM Android leaves an app in the foreground before it
/// starts to close others. tachyon maps a checkpoint (`mapped`), so one too
/// big for that still runs, reading from storage: `streams`.
fn fit(bytes: u64, memory: Option<u64>, context: usize, mapped: bool) -> &'static str {
    let Some(memory) = memory else { return "" };
    let need = bytes as f64 * 1.15 + 300e6 * context as f64 / CONTEXT as f64;
    let memory = memory as f64;
    if need <= memory * 0.40 {
        "fits"
    } else if need <= memory * 0.60 {
        "tight"
    } else if mapped {
        "streams"
    } else {
        "too_big"
    }
}

#[tauri::command]
pub async fn phone_local_state(local: State<'_, Local>) -> Res<View> {
    let devices = tauri::async_runtime::spawn_blocking(devices)
        .await
        .map_err(|e| e.to_string())?;
    let memory = crate::work::phone_memory().map(|(_, total)| total);
    let active = local.active();
    let models: Vec<ModelView> = local
        .models()
        .into_iter()
        .map(|m| {
            let have = local.have(&m);
            let size = m.size();
            ModelView {
                builtin: KNOWN.iter().any(|k| m.repo == k.repo && m.path == k.path),
                ready: have == size,
                fit: fit(size, memory, local.context(), m.tachyon()),
                have,
                id: m.id,
                name: m.name,
                repo: m.repo,
                quant: m.quant,
                license: m.license,
                params: m.params,
                architecture: m.architecture,
                bytes: size,
                runtime: m.runtime,
            }
        })
        .collect();
    #[cfg(feature = "ondevice")]
    let (loaded, load_ms, prefill, prefill_ms) = match local.engine.try_lock() {
        Ok(g) => match g.as_ref() {
            Some(l) => (
                Some(l.backend.clone()),
                Some(l.load_ms),
                l.engine.prefill_device().map(String::from),
                l.prefill_ms,
            ),
            None => (None, None, None, None),
        },
        Err(_) => (None, None, None, None),
    };
    #[cfg(not(feature = "ondevice"))]
    let (loaded, load_ms, prefill, prefill_ms) = (None, None, None, None);
    #[cfg(feature = "tachyon")]
    let (loaded, load_ms) = match local.portable.try_lock().ok().as_deref() {
        Some(Some(p)) => (Some(TACHYON.to_string()), Some(p.load_ms)),
        _ => (loaded, load_ms),
    };
    let have = local.have(&active);
    let cloud = local.cloud_choice();
    let cloud_models = local
        .cloud
        .get()
        .map(|c| c.models())
        .unwrap_or_default()
        .into_iter()
        .map(|(id, name)| CloudView {
            levels: local
                .cloud
                .get()
                .and_then(|c| c.levels(&id))
                .unwrap_or_else(|| crate::cloud::USUAL.map(String::from).to_vec()),
            id,
            name,
        })
        .collect();
    Ok(View {
        built: cfg!(feature = "ondevice"),
        tachyon: cfg!(feature = "tachyon"),
        runtime: if cloud.is_some() {
            "cloud".into()
        } else {
            active.runtime.clone()
        },
        problem: if cloud.is_some() { None } else { problem() },
        ready: cloud.is_some() || have == active.size(),
        have,
        bytes: active.size(),
        model: cloud.as_ref().map_or(active.name, |c| c.1.clone()),
        active: cloud.map_or(active.id, |c| c.0),
        cloud: cloud_models,
        download: local
            .download
            .lock()
            .unwrap()
            .as_ref()
            .map(|(id, _)| id.clone()),
        models,
        memory,
        storage_free: free_space(&local.store),
        backend: local.backend(),
        context: local.context(),
        contexts: &CONTEXTS,
        devices,
        loaded,
        load_ms,
        prefill,
        prefill_ms,
        prefill_problem: local.prefill_problem.lock().unwrap().clone(),
        last: local.last.lock().unwrap().clone(),
    })
}

#[tauri::command]
pub async fn phone_local_backend(local: State<'_, Local>, backend: String) -> Res<()> {
    let prefs = Prefs {
        backend,
        ..local.prefs.lock().unwrap().clone()
    };
    local.save_prefs(prefs)?;
    #[cfg(feature = "ondevice")]
    local.unload();
    Ok(())
}

/// Chats get `context` tokens from the next message on. llama.cpp sizes
/// its cache when it loads, so a loaded GGUF model loads again then;
/// tachyon's runtime only checks the length.
#[tauri::command]
pub async fn phone_local_context(local: State<'_, Local>, context: u32) -> Res<()> {
    if !CONTEXTS.contains(&(context as usize)) {
        return Err(format!("The context must be one of {CONTEXTS:?} tokens."));
    }
    if local.running.lock().unwrap().is_some() {
        return Err("Stop the answer first.".into());
    }
    let prefs = Prefs {
        context,
        ..local.prefs.lock().unwrap().clone()
    };
    local.save_prefs(prefs)?;
    #[cfg(feature = "ondevice")]
    if local.engine.lock().unwrap().is_some() {
        local.unload();
    }
    Ok(())
}

/// Chats run on model `id` from the next message on.
#[tauri::command]
pub async fn phone_local_use(local: State<'_, Local>, id: String) -> Res<()> {
    local.choose(&id)
}

/// Copies `src` to `tmp` while hashing it, then renames `tmp` to `dst` and
/// removes `src` if the hash is `sha256`; a file that does not match is
/// removed.
#[cfg(any(feature = "ondevice", test))]
fn import(src: &Path, tmp: &Path, dst: &Path, sha256: &str) -> Res<()> {
    use std::io::{Read, Write};
    let mut from = std::fs::File::open(src).map_err(|e| match e.kind() {
        std::io::ErrorKind::PermissionDenied => format!(
            "The app cannot read the copied model file. Make it readable with: adb shell chmod 644 {}",
            src.display()
        ),
        _ => format!("cannot open the copied model: {e}"),
    })?;
    let mut copy = || -> std::io::Result<String> {
        let mut to = std::fs::File::create(tmp)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = from.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            to.write_all(&buf[..n])?;
        }
        to.sync_all()?;
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    };
    match copy() {
        Ok(sum) if sum == sha256 => {
            std::fs::rename(tmp, dst).map_err(|e| format!("cannot keep the model: {e}"))?;
            let _ = std::fs::remove_file(src);
            Ok(())
        }
        Ok(_) => {
            let _ = std::fs::remove_file(tmp);
            let _ = std::fs::remove_file(src);
            Err("The copied model file is not the expected one, so the app removed it. Copy it again or download the model.".into())
        }
        Err(e) => {
            let _ = std::fs::remove_file(tmp);
            Err(format!("cannot copy the model: {e}"))
        }
    }
}

async fn sha256_of(path: PathBuf) -> Res<String> {
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(&path).map_err(|e| e.to_string())?;
        // Not io::copy: sha2 0.11 hashers do not implement io::Write.
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Downloads a checkpoint's extra files whole, then the text-only copy of
/// its weights ([`text_only`]), resuming a partial copy.
async fn fetch_checkpoint(
    local: &Local,
    m: &Model,
    cancel: &AtomicBool,
    on: &Channel<Progress>,
) -> Res<()> {
    if !m.shards.is_empty() {
        return fetch_whole(local, m, cancel, on).await;
    }
    let folder = local.folder(m);
    tokio::fs::create_dir_all(&folder)
        .await
        .map_err(|e| format!("cannot create {}: {e}", folder.display()))?;
    let part = local.partial(m);
    let have = tokio::fs::metadata(&part).await.map_or(0, |f| f.len());
    let extras: u64 = m.extra.iter().map(|x| x.bytes).sum();
    let need = m.bytes.saturating_sub(have) + extras + FREE_SPACE_MARGIN;
    if let Some(free) = free_space(&local.store)
        && free < need
    {
        return Err(format!(
            "The phone has {:.1} GB free; the download needs {:.1} GB.",
            free as f64 / 1e9,
            need as f64 / 1e9
        ));
    }
    for x in &m.extra {
        let dst = local.extra_path(m, x);
        if std::fs::metadata(&dst).is_ok_and(|f| f.len() == x.bytes) {
            continue;
        }
        let resp = local
            .http
            .get(gguf_hub::file_url(&m.repo, &m.revision, &x.path))
            .send()
            .await
            .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
        if !resp.status().is_success() {
            return Err(format!("Hugging Face answered {}.", resp.status()));
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| format!("The download broke off: {}", e.without_url()))?;
        let sum: String = Sha256::digest(&body)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if body.len() as u64 != x.bytes || sum != x.sha256 {
            return Err(format!(
                "{} of {} is not the expected file; download it again.",
                x.path, m.name
            ));
        }
        let tmp = with_suffix(&dst, ".part");
        tokio::fs::write(&tmp, &body)
            .await
            .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        tokio::fs::rename(&tmp, &dst)
            .await
            .map_err(|e| format!("cannot finish the download: {e}"))?;
    }
    let url = gguf_hub::file_url(&m.repo, &m.revision, &m.path);
    text_only::download(
        &local.http,
        &url,
        &part,
        Some(m.bytes),
        cancel,
        |have, total| {
            let _ = on.send(Progress {
                id: m.id.clone(),
                have,
                total,
            });
        },
    )
    .await?;
    let sum = sha256_of(part.clone()).await?;
    if sum != m.sha256 {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(
            "The downloaded file is damaged (checksum mismatch); download it again.".into(),
        );
    }
    tokio::fs::rename(&part, local.target(m))
        .await
        .map_err(|e| format!("cannot finish the download: {e}"))
}

/// Downloads a checkpoint in several files: each file whole, resuming a
/// partial one, checked against its SHA-256. Files pushed over adb count.
async fn fetch_whole(
    local: &Local,
    m: &Model,
    cancel: &AtomicBool,
    on: &Channel<Progress>,
) -> Res<()> {
    let folder = local.folder(m);
    tokio::fs::create_dir_all(&folder)
        .await
        .map_err(|e| format!("cannot create {}: {e}", folder.display()))?;
    let files = local.whole_files(m);
    let need: u64 = files
        .iter()
        .filter(|x| local.located(m, x).is_none())
        .map(|x| {
            let part = with_suffix(&local.extra_path(m, x), ".part");
            x.bytes - std::fs::metadata(part).map_or(0, |f| f.len().min(x.bytes))
        })
        .sum::<u64>()
        + FREE_SPACE_MARGIN;
    if let Some(free) = free_space(&local.store)
        && free < need
    {
        return Err(format!(
            "The phone has {:.1} GB free; the download needs {:.1} GB.",
            free as f64 / 1e9,
            need as f64 / 1e9
        ));
    }
    let size = m.size();
    let mut done = 0;
    for x in &files {
        // The small files are not in the model's size.
        let counted = !m.extra.contains(x);
        if local.located(m, x).is_none() {
            let url = gguf_hub::file_url(&m.repo, &m.revision, &x.path);
            let report = counted.then_some((m.id.as_str(), done, size));
            fetch_file(
                &local.http,
                &url,
                &local.extra_path(m, x),
                x.bytes,
                &x.sha256,
                report,
                cancel,
                on,
            )
            .await?;
        }
        if counted {
            done += x.bytes;
        }
    }
    Ok(())
}

async fn fetch(local: &Local, m: &Model, cancel: &AtomicBool, on: &Channel<Progress>) -> Res<()> {
    if m.tachyon() {
        return fetch_checkpoint(local, m, cancel, on).await;
    }
    tokio::fs::create_dir_all(&local.store)
        .await
        .map_err(|e| format!("cannot create {}: {e}", local.store.display()))?;
    let part = local.partial(m);
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|f| f.len())
        .unwrap_or(0);
    if have > m.bytes {
        have = 0;
    }
    let need = m.bytes - have + FREE_SPACE_MARGIN;
    if let Some(free) = free_space(&local.store)
        && free < need
    {
        return Err(format!(
            "The phone has {:.1} GB free; the download needs {:.1} GB.",
            free as f64 / 1e9,
            need as f64 / 1e9
        ));
    }
    let url = gguf_hub::file_url(&m.repo, &m.revision, &m.path);
    let target = local.target(m);
    fetch_file(
        &local.http,
        &url,
        &target,
        m.bytes,
        &m.sha256,
        Some((&m.id, 0, m.bytes)),
        cancel,
        on,
    )
    .await
}

/// Downloads `url` to `dst` through `dst.part`, resuming a partial file, and
/// keeps it only if it has `bytes` bytes and SHA-256 `sha256`. `report`
/// (id, bytes before this file, total) sends progress.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn fetch_file(
    http: &reqwest::Client,
    url: &str,
    dst: &Path,
    bytes: u64,
    sha256: &str,
    report: Option<(&str, u64, u64)>,
    cancel: &AtomicBool,
    on: &Channel<Progress>,
) -> Res<()> {
    let part = with_suffix(dst, ".part");
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|f| f.len())
        .unwrap_or(0);
    if have > bytes {
        have = 0;
    }
    let mut req = http.get(url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Cannot reach Hugging Face: {}", e.without_url()))?;
    let status = resp.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = tokio::fs::remove_file(&part).await;
        return Err("The partial download did not match; start the download again.".into());
    }
    if !status.is_success() {
        return Err(format!("Hugging Face answered {status}."));
    }
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)
        .await
        .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
    if !resumed {
        have = 0;
    }
    let tell = |have: u64| {
        if let Some((id, before, total)) = report {
            let _ = on.send(Progress {
                id: id.to_string(),
                have: before + have,
                total,
            });
        }
    };
    let mut stream = resp.bytes_stream();
    let mut told = Instant::now();
    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            file.flush().await.ok();
            return Err("Download paused.".into());
        }
        let chunk = chunk.map_err(|e| format!("The download broke off: {}", e.without_url()))?;
        if have + chunk.len() as u64 > bytes {
            drop(file);
            let _ = tokio::fs::remove_file(&part).await;
            return Err("Hugging Face sent more than the file's size; download it again.".into());
        }
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("cannot write the model: {e}"))?;
        have += chunk.len() as u64;
        if told.elapsed() > Duration::from_millis(400) {
            told = Instant::now();
            tell(have);
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    if have != bytes {
        return Err(format!(
            "The download ended at {have} of {bytes} bytes; try again to resume."
        ));
    }
    tell(have);
    let sum = sha256_of(part.clone()).await?;
    if sum != sha256 {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(
            "The downloaded file is damaged (checksum mismatch); download it again.".into(),
        );
    }
    tokio::fs::rename(&part, dst)
        .await
        .map_err(|e| format!("cannot finish the download: {e}"))
}

/// Downloads model `id`, resuming a partial file. One model downloads at a
/// time.
#[tauri::command]
pub async fn phone_local_download(
    local: State<'_, Local>,
    id: String,
    on_event: Channel<Progress>,
) -> Res<()> {
    let m = local.find(&id)?;
    if local.present(&m).is_some() {
        return Ok(());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut d = local.download.lock().unwrap();
        if let Some((other, _)) = d.as_ref() {
            return Err(if *other == m.id {
                "The model is already downloading.".into()
            } else {
                "Another model is downloading; pause it first.".into()
            });
        }
        *d = Some((m.id.clone(), cancel.clone()));
    }
    let out = fetch(&local, &m, &cancel, &on_event).await;
    *local.download.lock().unwrap() = None;
    out
}

#[tauri::command]
pub async fn phone_local_cancel(local: State<'_, Local>) -> Res<()> {
    if let Some((_, c)) = local.download.lock().unwrap().as_ref() {
        c.store(true, Ordering::Relaxed);
    }
    Ok(())
}

/// Deletes model `id`'s files; a model added from Hugging Face also leaves
/// the list.
#[tauri::command]
pub async fn phone_local_delete(local: State<'_, Local>, id: String) -> Res<()> {
    let m = local.find(&id)?;
    if local.running.lock().unwrap().is_some() {
        return Err("Stop the answer first.".into());
    }
    if local
        .download
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(d, _)| *d == m.id)
    {
        return Err("Pause the download first.".into());
    }
    if local.active().id == m.id {
        #[cfg(feature = "ondevice")]
        local.unload();
        *local.last.lock().unwrap() = None;
    }
    if m.tachyon() {
        let _ = std::fs::remove_dir_all(local.folder(&m));
        if let Some(p) = local.pushed_folder(&m) {
            let _ = std::fs::remove_dir_all(p);
        }
    } else {
        let mut files = vec![local.target(&m), local.partial(&m), local.importing(&m)];
        files.extend(local.pushed_file(&m));
        for f in files {
            let _ = std::fs::remove_file(f);
        }
    }
    let added = local.added.lock().unwrap().clone();
    if added.iter().any(|a| a.id == m.id) {
        local.save_added(added.into_iter().filter(|a| a.id != m.id).collect())?;
    }
    Ok(())
}

#[tauri::command]
pub async fn phone_hub_search(local: State<'_, Local>, query: String) -> Res<Vec<gguf_hub::Found>> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    gguf_hub::search(&local.http, q).await
}

#[tauri::command]
pub async fn phone_hub_files(local: State<'_, Local>, repo: String) -> Res<gguf_hub::Repo> {
    let mut r = gguf_hub::repo(&local.http, repo.trim()).await?;
    let memory = crate::work::phone_memory().map(|(_, total)| total);
    for f in &mut r.files {
        f.fit = fit(f.bytes, memory, local.context(), false);
    }
    Ok(r)
}

/// Adds the GGUF file `path` of `repo` to the list, pinned to the repo's
/// current commit, and returns its id. The size and hash come from Hugging
/// Face here, not from the page.
#[tauri::command]
pub async fn phone_local_add(local: State<'_, Local>, repo: String, path: String) -> Res<String> {
    let id = format!("{repo}/{path}");
    if local.find(&id).is_ok() {
        return Ok(id);
    }
    let info = gguf_hub::repo(&local.http, &repo).await?;
    let f = info
        .files
        .into_iter()
        .find(|f| f.path == path)
        .ok_or_else(|| format!("{repo} has no runnable GGUF file {path}."))?;
    let base = gguf_hub::base_name(&f.path);
    if base.starts_with('.') || base.contains('\\') {
        return Err(format!("{path} is not a file the phone can run."));
    }
    let m = Model {
        id: id.clone(),
        name: name_of(&f.path, &f.quant),
        file: format!("{}--{base}", repo.replace('/', "--")),
        repo,
        revision: info.revision,
        path: f.path,
        bytes: f.bytes,
        sha256: f.sha256,
        quant: f.quant,
        license: info.license,
        params: info.params,
        architecture: info.architecture,
        runtime: String::new(),
        shards: Vec::new(),
        extra: Vec::new(),
    };
    let mut added = local.added.lock().unwrap().clone();
    added.push(m);
    local.save_added(added)?;
    Ok(id)
}

#[derive(Deserialize)]
#[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
pub struct LocalChat {
    pub id: u64,
    pub messages: Vec<serde_json::Value>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    /// `none`, `low`, `medium` or `high`; empty or `none` answers without
    /// thinking.
    pub reasoning: Option<String>,
}

#[cfg(feature = "ondevice")]
fn text_of(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// How long a model thinks before it answers, by the level picked on the
/// chat page or in the agent's composer. Qwen's models only think or don't,
/// so a level is a budget of reasoning tokens: at `low` or `medium` the
/// thinking is closed with [`ANSWER_NOW`] once it reaches the budget, and
/// the model answers from what it has; at `high` it thinks until it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Think {
    Off,
    Upto(usize),
    Free,
}

impl Think {
    /// `none`, empty or unknown is `Off`.
    pub fn of(level: Option<&str>) -> Self {
        match level {
            Some("low") => Self::Upto(512),
            Some("medium") => Self::Upto(2048),
            Some("high") => Self::Free,
            _ => Self::Off,
        }
    }

    pub fn on(self) -> bool {
        self != Self::Off
    }

    pub fn budget(self) -> Option<usize> {
        match self {
            Self::Upto(n) => Some(n),
            _ => None,
        }
    }

    /// The tokens an answer may take by default: the reasoning and the
    /// answer after it.
    pub fn max_tokens(self) -> usize {
        match self {
            Self::Off => 1024,
            Self::Upto(n) => n + 2048,
            Self::Free => 8192,
        }
    }
}

/// What ends a thinking that reached its budget: Qwen's own wording for a
/// cut-short reasoning, then the end of the block.
#[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
const ANSWER_NOW: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// A Qwen-style ChatML template with `<think>` blocks, which the app renders
/// itself so a chat's turns extend each other. Other templates, ChatML ones
/// without thinking included, go through llama.cpp.
fn thinks(chat_template: &str) -> bool {
    chat_template.contains("<|im_start|>") && chat_template.contains("<think>")
}

#[cfg(feature = "ondevice")]
fn options(device: &str, context: usize) -> tachyon_ggml::Options {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(6)) as u32;
    tachyon_ggml::Options {
        device: Some(device.to_string()),
        threads,
        context: context as u32,
        ..tachyon_ggml::Options::default()
    }
}

#[cfg(feature = "ondevice")]
fn gpu() -> Option<String> {
    tachyon_ggml::devices()
        .into_iter()
        .find(|d| d.kind == "gpu" || d.kind == "igpu")
        .map(|d| d.name)
}

/// What the app calls a device in its messages.
#[cfg(feature = "ondevice")]
fn label(device: &str) -> &'static str {
    match device {
        "CPU" => "CPU",
        d if d.starts_with("HTP") => "NPU",
        _ => "GPU",
    }
}

/// `auto` runs everything on the NPU when the phone has one this build
/// supports: it reads prompts and generates faster than the CPU and the GPU.
/// Otherwise it answers on the CPU, which generates faster than the GPU, and
/// gives long prompts to the GPU once its copy has loaded in the background.
/// A named device runs everything there.
#[cfg(feature = "ondevice")]
fn load(
    local: &Local,
    model: &Model,
    path: &Path,
    backend: &str,
    send: &dyn Fn(Event),
) -> Res<Loaded> {
    use tachyon_ggml::{Engine, Prefill};
    let context = local.context();
    let gpu = gpu();
    #[cfg(feature = "npu")]
    let npu = tachyon_ggml::npu_arch().map(|_| tachyon_ggml::NPU_DEVICE.to_string());
    #[cfg(not(feature = "npu"))]
    let npu: Option<String> = None;
    let wanted = match backend {
        "auto" | "" => npu.clone().unwrap_or_else(|| "CPU".into()),
        "CPU" => "CPU".into(),
        b if Some(b) == gpu.as_deref() || Some(b) == npu.as_deref() => b.to_string(),
        _ => "CPU".into(),
    };
    let on = label(&wanted);
    send(Event::Status {
        text: format!("Loading {} on the {on}...", model.name),
    });
    let t0 = Instant::now();
    let engine = {
        #[cfg(feature = "npu")]
        let ready = if on == "NPU" {
            tachyon_ggml::enable_npu(&local.npu_dir())
        } else {
            Ok(())
        };
        #[cfg(not(feature = "npu"))]
        let ready: Res<()> = Ok(());
        ready.and_then(|()| Engine::load(path, &options(&wanted, context)))
    };
    let loaded = match engine {
        Ok(engine) => Loaded {
            engine,
            model: model.id.clone(),
            backend: wanted,
            load_ms: t0.elapsed().as_millis() as u64,
            prefill_ms: None,
        },
        Err(e) if wanted != "CPU" => {
            send(Event::Status {
                text: format!("The {on} failed ({e}); loading on the CPU..."),
            });
            let t0 = Instant::now();
            let engine = Engine::load(path, &options("CPU", context))?;
            Loaded {
                engine,
                model: model.id.clone(),
                backend: "CPU".into(),
                load_ms: t0.elapsed().as_millis() as u64,
                prefill_ms: None,
            }
        }
        Err(e) => return Err(e),
    };
    if matches!(backend, "auto" | "")
        && loaded.backend == "CPU"
        && let Some(gpu) = gpu
    {
        let local = local.clone();
        let path = path.to_path_buf();
        let epoch = local.epoch.load(Ordering::SeqCst);
        std::thread::spawn(move || {
            let t0 = Instant::now();
            match Prefill::load(&path, &options(&gpu, context)) {
                Ok(p) => {
                    let mut slot = local.engine.lock().unwrap();
                    if local.epoch.load(Ordering::SeqCst) == epoch
                        && let Some(l) = slot.as_mut()
                    {
                        l.engine.set_prefill(p, PREFILL_MIN_TOKENS);
                        l.prefill_ms = Some(t0.elapsed().as_millis() as u64);
                    }
                }
                Err(e) => *local.prefill_problem.lock().unwrap() = Some(e),
            }
        });
    }
    Ok(loaded)
}

#[cfg(feature = "ondevice")]
#[allow(clippy::too_many_arguments)]
fn answer(
    local: &Local,
    model: &Model,
    path: PathBuf,
    backend: String,
    req: LocalChat,
    stop: Arc<AtomicI32>,
    send: &dyn Fn(Event),
    progress: &crate::work::Progress,
) -> Res<Run> {
    use tachyon_ggml::{Message, Sampling, Split, chatml};
    if local
        .engine
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|l| l.model != model.id)
    {
        local.unload();
    }
    let mut slot = local.engine.lock().unwrap();
    if slot.is_none() {
        local.epoch.fetch_add(1, Ordering::SeqCst);
        *slot = Some(load(local, model, &path, &backend, send)?);
    }
    let loaded = slot.as_mut().unwrap();
    let engine = &mut loaded.engine;
    let messages: Vec<Message> = req
        .messages
        .iter()
        .filter_map(|m| Some(Message::new(m["role"].as_str()?, &text_of(&m["content"]))))
        .collect();
    if !messages.iter().any(|m| m.role == "user") {
        return Err("There is no question to answer.".into());
    }
    let qwen = tachyon_ggml::probe(&path).map_or(true, |p| thinks(&p.chat_template));
    let think = if qwen {
        Think::of(req.reasoning.as_deref())
    } else {
        Think::Off
    };
    let thinking = think.on();
    let mut prompt = if qwen {
        chatml(&messages, thinking, true)
    } else {
        engine.template(&messages, true)?
    };
    let sampling = Sampling {
        temperature: req
            .temperature
            .map_or(if thinking { 0.6 } else { 0.7 }, |t| t as f32),
        top_p: if thinking { 0.95 } else { 0.8 },
        top_k: 20,
        min_p: 0.0,
        seed: Instant::now().elapsed().subsec_nanos() ^ std::process::id(),
    };
    let max = req
        .max_tokens
        .filter(|m| *m > 0)
        .map_or(think.max_tokens(), |m| m as usize);
    engine.set_stopper(stop);
    progress.place(match (loaded.backend.as_str(), engine.prefill_device()) {
        ("CPU", Some(_)) => "CPU, GPU for long prompts",
        (b, _) => label(b),
    });
    // A prompt from the model's own template opens no `<think>` block; a
    // model that thinks anyway starts its answer with one, which `Split`
    // finds.
    let mut split = Split::new(thinking);
    let mut budget = think.budget();
    let mut stats: Option<tachyon_ggml::Stats> = None;
    loop {
        let done = stats.as_ref().map_or(0, |s| s.generated);
        let mut said = String::new();
        let mut thought = 0usize;
        let mut cut = false;
        let pass = engine.generate(&prompt, max.saturating_sub(done), &sampling, |piece| {
            progress.token();
            said.push_str(piece);
            thought += usize::from(split.thinking());
            let (content, reasoning) = split.push(piece);
            if !content.is_empty() || !reasoning.is_empty() {
                send(Event::Delta { content, reasoning });
            }
            cut = budget.is_some_and(|b| split.thinking() && thought >= b);
            !cut
        })?;
        stats = Some(match stats {
            None => pass,
            Some(mut s) => {
                s.generated += pass.generated;
                s.decode += pass.decode;
                s.stopped = pass.stopped;
                s.truncated = pass.truncated;
                s
            }
        });
        if !cut || stats.as_ref().is_some_and(|s| s.generated >= max) {
            break;
        }
        // The engine keeps what it read and wrote, so the next pass reads
        // only the closing words.
        budget = None;
        let (content, reasoning) = split.push(ANSWER_NOW);
        if !content.is_empty() || !reasoning.is_empty() {
            send(Event::Delta { content, reasoning });
        }
        prompt = format!("{prompt}{said}{ANSWER_NOW}");
    }
    let stats = stats.expect("one pass ran");
    let (content, reasoning) = split.finish();
    if !content.is_empty() || !reasoning.is_empty() {
        send(Event::Delta { content, reasoning });
    }
    Ok(Run {
        device: loaded.backend.clone(),
        prompt_device: stats
            .prefill_device
            .clone()
            .unwrap_or_else(|| loaded.backend.clone()),
        prompt_tokens: stats.prompt_tokens,
        reused: stats.reused,
        generated: stats.generated,
        prefill_tps: stats.prefill_tps(),
        decode_tps: stats.decode_tps(),
        ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
        context: engine.info.context,
        cached: engine.cached(),
        finish: "",
    })
}

/// One answer of the phone's model, streamed to `send` as `Status` and
/// `Delta` events. The chat page and the phone's agent both answer through
/// it, one answer at a time; [`Local::stop`] with `req.id` stops it.
pub async fn generate<F>(local: &Local, req: LocalChat, send: F) -> Res<Run>
where
    F: Fn(Event) + Clone + Send + Sync + 'static,
{
    if let Some((id, _)) = local.cloud_choice() {
        return answer_cloud(local, &id, req, send).await;
    }
    if let Some(p) = problem() {
        return Err(p);
    }
    let model = local.active();
    if local.present(&model).is_none() {
        return Err(format!("Download {} first.", model.name));
    }
    let stop = Arc::new(AtomicI32::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut r = local.running.lock().unwrap();
        if r.is_some() {
            return Err("The phone is still answering.".into());
        }
        *r = Some((req.id, stop.clone(), cancel.clone()));
    }
    let backend = local.backend();
    #[cfg(feature = "ondevice")]
    let out = {
        let local = local.clone();
        tauri::async_runtime::spawn_blocking(move || {
            let progress = crate::work::Progress::begin("Answering on this phone", true);
            let send = |e: Event| {
                if let Event::Status { text } = &e {
                    progress.status(text);
                }
                send(e)
            };
            if model.tachyon() {
                #[cfg(feature = "tachyon")]
                return local.adopt_checkpoint(&model, &send).and_then(|()| {
                    answer_tachyon(&local, &model, req, stop, cancel, &send, &progress)
                });
                #[cfg(not(feature = "tachyon"))]
                return Err("This build of the app has no tachyon runtime.".into());
            }
            let _ = cancel;
            let path = local.adopt(&model, &send)?;
            answer(&local, &model, path, backend, req, stop, &send, &progress)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r)
    };
    #[cfg(not(feature = "ondevice"))]
    let out: Res<Run> = {
        let _ = (backend, req, stop, cancel, model, send);
        Err("This build of the app has no on-device runtime.".into())
    };
    *local.running.lock().unwrap() = None;
    if let Ok(run) = &out {
        *local.last.lock().unwrap() = Some(run.clone());
    }
    out
}

impl Run {
    pub fn generated(&self) -> usize {
        self.generated
    }

    /// Why a cloud answer ended, when not just done ([`finish`]).
    pub fn finish(&self) -> &'static str {
        self.finish
    }

    /// The prompt's tokens, those of them the cache already held, and the
    /// context they fill.
    pub fn prompt(&self) -> (usize, usize, usize) {
        (self.prompt_tokens, self.reused, self.context)
    }
}

/// An answer of cloud model `id`, in the phone's answer slot, so Stop and
/// "still answering" work the same.
async fn answer_cloud<F>(local: &Local, id: &str, req: LocalChat, send: F) -> Res<Run>
where
    F: Fn(Event) + Clone + Send + Sync + 'static,
{
    let cloud = local
        .cloud
        .get()
        .cloned()
        .ok_or("The cloud models are not set up.")?;
    let stop = Arc::new(AtomicI32::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut r = local.running.lock().unwrap();
        if r.is_some() {
            return Err("The phone is still answering.".into());
        }
        *r = Some((req.id, stop, cancel.clone()));
    }
    // The notification keeps the answer going while the app is in the background.
    let progress = crate::work::Progress::begin("Answering in the cloud", true);
    let window = cloud.context(id).unwrap_or(0) as usize;
    let out = cloud
        .answer(
            id,
            crate::cloud::Ask {
                messages: req.messages,
                thinking: req.reasoning.unwrap_or_default(),
                // The phone's limits are for its own model: a cloud model that
                // thinks anyway would spend them on thinking and say nothing.
                // Its provider's default length applies instead.
                max_tokens: None,
                temperature: req.temperature,
            },
            &cancel,
            |content, reasoning| {
                send(Event::Delta {
                    content: content.into(),
                    reasoning: reasoning.into(),
                })
            },
        )
        .await;
    drop(progress);
    *local.running.lock().unwrap() = None;
    let stats = match out {
        Ok(s) => s,
        Err(e) => {
            crate::device::log(&format!("answer {id}: {e}"));
            return Err(e);
        }
    };
    let prompt = stats.prompt_tokens.unwrap_or(0) as usize;
    let generated = stats.tokens() as usize;
    let run = Run {
        device: "cloud".into(),
        prompt_device: "cloud".into(),
        prompt_tokens: prompt,
        reused: stats.cached_tokens.unwrap_or(0) as usize,
        generated,
        prefill_tps: None,
        decode_tps: stats.decode_tps(),
        ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
        // The model's window when its provider listed one; 0 hides the meter.
        context: window,
        cached: 0,
        finish: finish(stats.finish.as_deref()),
    };
    crate::device::log(&format!(
        "answer {id}: prompt {prompt} tokens, {generated} generated, ttft {:?}, ended {:?}",
        run.ttft_ms, stats.finish
    ));
    *local.last.lock().unwrap() = Some(run.clone());
    Ok(run)
}

#[tauri::command]
pub async fn phone_local_chat(
    local: State<'_, Local>,
    req: LocalChat,
    on_event: Channel<Event>,
) -> Res<()> {
    let send = move |e: Event| {
        let _ = on_event.send(e);
    };
    let t0 = Instant::now();
    let model = local.chosen().0;
    match generate(&local, req, send.clone()).await {
        Ok(run) => {
            // The speed, for `adb logcat -s tachyon` too: measured in the app,
            // a model in its private storage can be timed without the UI.
            crate::device::log(&format!(
                "answer {model}: prompt {} tokens ({} reused), {} generated, prefill {:.1} tok/s, \
                 decode {:.2} tok/s, first token {} ms, context {}, total {} ms",
                run.prompt_tokens,
                run.reused,
                run.generated,
                run.prefill_tps.unwrap_or(0.0),
                run.decode_tps.unwrap_or(0.0),
                run.ttft_ms.unwrap_or(0),
                run.context,
                t0.elapsed().as_millis(),
            ));
            send(Event::Done {
                tokens: Some(run.generated as u64),
                ms: t0.elapsed().as_millis() as u64,
                ttft_ms: run.ttft_ms,
                tps: run.decode_tps,
            })
        }
        Err(message) => send(Event::Error { message }),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tachyon-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_pushed_or_downloaded_model_counts_only_when_complete() {
        let dir = scratch("local");
        let store = dir.join("store");
        let pushed = dir.join("pushed");
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&pushed).unwrap();
        let local = Local::new(store.clone(), Some(pushed.clone()), &dir);
        let m = local.active();
        assert_eq!(m.id, DEFAULT);
        assert_eq!(m.file, "Qwen3.5-2B-Q4_0.gguf");
        assert!(local.present(&m).is_none());
        std::fs::File::create(pushed.join(&m.file))
            .unwrap()
            .set_len(m.bytes - 1)
            .unwrap();
        assert!(local.present(&m).is_none());
        std::fs::File::create(pushed.join(&m.file))
            .unwrap()
            .set_len(m.bytes)
            .unwrap();
        assert_eq!(local.present(&m), Some(pushed.join(&m.file)));
        assert_eq!(local.have(&m), m.bytes);
        assert_eq!(local.backend(), "auto");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_chosen_model_and_added_models_survive_a_restart() {
        let dir = scratch("models");
        let local = Local::new(dir.join("store"), None, &dir);
        let added = Model {
            id: "o/r/x/M-Q4_K_M.gguf".into(),
            name: "M".into(),
            repo: "o/r".into(),
            revision: "abc".into(),
            path: "x/M-Q4_K_M.gguf".into(),
            file: "o--r--M-Q4_K_M.gguf".into(),
            bytes: 10,
            sha256: "00".into(),
            quant: "Q4_K_M".into(),
            license: String::new(),
            params: 0,
            architecture: "llama".into(),
            runtime: String::new(),
            extra: Vec::new(),
            shards: Vec::new(),
        };
        local.save_added(vec![added.clone()]).unwrap();
        local
            .save_prefs(Prefs {
                backend: "CPU".into(),
                model: added.id.clone(),
                context: 32768,
            })
            .unwrap();
        let again = Local::new(dir.join("store"), None, &dir);
        assert_eq!(again.active(), added);
        assert_eq!(again.context(), 32768);
        // A size the app does not offer, from an older or edited file.
        std::fs::write(
            dir.join("local.json"),
            br#"{"backend":"CPU","context":12345}"#,
        )
        .unwrap();
        assert_eq!(Local::new(dir.join("store"), None, &dir).context(), CONTEXT);
        assert_eq!(again.backend(), "CPU");
        let listed = KNOWN
            .iter()
            .filter(|k| cfg!(feature = "tachyon") || k.runtime != TACHYON)
            .count();
        assert_eq!(again.models().len(), listed + 1);
        // A chosen model that left the list falls back to the default.
        again.save_added(Vec::new()).unwrap();
        assert_eq!(again.active().id, DEFAULT);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn settings_from_before_the_model_list_still_load() {
        let dir = scratch("prefs");
        std::fs::write(dir.join("local.json"), br#"{"backend":"GPUOpenCL"}"#).unwrap();
        let local = Local::new(dir.join("store"), None, &dir);
        assert_eq!(local.backend(), "GPUOpenCL");
        assert_eq!(local.active().id, DEFAULT);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn known_models_are_pinned_with_distinct_files() {
        let all = known();
        assert!(all.iter().any(|m| m.id == DEFAULT));
        assert!(all.iter().any(Model::tachyon));
        for m in &all {
            assert_eq!(m.sha256.len(), 64, "{}", m.id);
            assert_eq!(m.revision.len(), 40, "{}", m.id);
            assert!(m.bytes > 0, "{}", m.id);
            assert!(gguf_hub::valid_repo(&m.repo), "{}", m.id);
            assert_eq!(all.iter().filter(|o| o.file == m.file).count(), 1);
            assert_eq!(all.iter().filter(|o| o.id == m.id).count(), 1);
            if m.tachyon() {
                if m.shards.is_empty() {
                    assert_eq!(m.path, text_only::WEIGHTS, "{}", m.id);
                } else {
                    assert_eq!(m.path, "model.safetensors.index.json", "{}", m.id);
                }
                for x in m.extra.iter().chain(&m.shards) {
                    assert_eq!(x.sha256.len(), 64, "{} {}", m.id, x.path);
                    assert!(x.bytes > 0, "{} {}", m.id, x.path);
                }
                assert!(m.extra.iter().any(|x| x.path == "tokenizer.json"));
                assert!(m.extra.iter().any(|x| x.path == "config.json"));
            } else {
                assert_eq!(m.quant, "Q4_0", "{}", m.id);
                assert!(gguf_hub::runnable(&m.path), "{}", m.id);
                assert!(m.extra.is_empty(), "{}", m.id);
                assert!(m.shards.is_empty(), "{}", m.id);
            }
        }
    }

    /// A checkpoint in several files, its files `abc` each.
    fn sharded() -> Model {
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let file = |path: &str| Extra {
            path: path.into(),
            bytes: 3,
            sha256: abc.into(),
        };
        Model {
            id: "o/R-4bit/model.safetensors.index.json".into(),
            name: "R".into(),
            repo: "o/R-4bit".into(),
            revision: "abc".into(),
            path: "model.safetensors.index.json".into(),
            file: "o--R-4bit".into(),
            bytes: 3,
            sha256: abc.into(),
            quant: "4-bit".into(),
            license: String::new(),
            params: 0,
            architecture: "qwen4_moe".into(),
            runtime: TACHYON.into(),
            extra: vec![file("config.json"), file("tokenizer.json")],
            shards: vec![
                file("model-00001-of-00002.safetensors"),
                file("model-00002-of-00002.safetensors"),
            ],
        }
    }

    #[test]
    fn a_checkpoint_in_several_files_is_pushed_then_checked_into_the_app() {
        let dir = scratch("sharded");
        let local = Local::new(dir.join("store"), Some(dir.join("pushed")), &dir);
        let m = sharded();
        assert_eq!(m.size(), 9);
        assert_eq!(
            local.target(&m),
            local.folder(&m).join("model.safetensors.index.json")
        );
        let pushed = local.pushed_folder(&m).unwrap();
        assert_eq!(pushed, dir.join("pushed").join("R-4bit"));
        std::fs::create_dir_all(&pushed).unwrap();
        let files = local.whole_files(&m);
        assert_eq!(files.len(), 5);
        // All but the last shard: not ready, and not counted as complete.
        for x in &files[..4] {
            std::fs::write(pushed.join(&x.path), b"abc").unwrap();
        }
        assert!(local.present(&m).is_none());
        assert_eq!(local.have(&m), 6);
        std::fs::write(pushed.join(&files[4].path), b"abc").unwrap();
        assert_eq!(local.present(&m), Some(local.folder(&m)));
        assert_eq!(local.have(&m), 9);
        let said = std::sync::Mutex::new(Vec::new());
        local
            .adopt_checkpoint(&m, &|e| said.lock().unwrap().push(e))
            .unwrap();
        assert_eq!(said.lock().unwrap().len(), 5);
        for x in &files {
            assert_eq!(std::fs::read(local.extra_path(&m, x)).unwrap(), b"abc");
        }
        assert!(!pushed.exists(), "the emptied push folder goes");
        assert_eq!(local.present(&m), Some(local.folder(&m)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_pushed_shard_that_does_not_match_is_dropped() {
        let dir = scratch("sharded-bad");
        let local = Local::new(dir.join("store"), Some(dir.join("pushed")), &dir);
        let m = sharded();
        let pushed = local.pushed_folder(&m).unwrap();
        std::fs::create_dir_all(&pushed).unwrap();
        for x in local.whole_files(&m) {
            std::fs::write(pushed.join(&x.path), b"abc").unwrap();
        }
        std::fs::write(pushed.join(&m.shards[1].path), b"abd").unwrap();
        assert!(local.adopt_checkpoint(&m, &|_| {}).is_err());
        assert!(!pushed.join(&m.shards[1].path).exists());
        assert!(local.present(&m).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_checkpoint_counts_only_with_its_extra_files() {
        let dir = scratch("checkpoint");
        let local = Local::new(dir.join("store"), Some(dir.join("pushed")), &dir);
        let m = known().into_iter().find(Model::tachyon).unwrap();
        assert!(local.pushed_file(&m).is_none());
        let folder = local.folder(&m);
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(local.target(&m), folder.join("model.safetensors"));
        assert_eq!(local.partial(&m), folder.join("model.safetensors.part"));
        std::fs::File::create(local.target(&m))
            .unwrap()
            .set_len(m.bytes)
            .unwrap();
        assert!(local.present(&m).is_none());
        for x in &m.extra {
            std::fs::File::create(local.extra_path(&m, x))
                .unwrap()
                .set_len(x.bytes)
                .unwrap();
        }
        assert_eq!(local.present(&m), Some(local.target(&m)));
        assert_eq!(local.have(&m), m.bytes);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Levels are budgets of reasoning; an unknown level does not think.
    #[test]
    fn a_thinking_level_is_a_budget() {
        assert_eq!(Think::of(None), Think::Off);
        assert_eq!(Think::of(Some("none")), Think::Off);
        assert_eq!(Think::of(Some("lots")), Think::Off);
        assert_eq!(Think::of(Some("low")).budget(), Some(512));
        assert_eq!(Think::of(Some("medium")).budget(), Some(2048));
        assert_eq!(Think::of(Some("high")).budget(), None);
        assert!(Think::of(Some("high")).on() && !Think::Off.on());
        // A budget leaves room for the answer after it.
        assert!(Think::of(Some("medium")).max_tokens() > 2048);
        assert!(ANSWER_NOW.trim_end().ends_with("</think>"));
    }

    #[test]
    fn names_and_fit() {
        assert_eq!(name_of("Qwen3.5-9B-Q4_K_M.gguf", "Q4_K_M"), "Qwen3.5-9B");
        assert_eq!(
            name_of("sub/Qwen3.5-4B-UD-Q4_K_XL.gguf", "Q4_K_XL"),
            "Qwen3.5-4B"
        );
        assert_eq!(name_of("model.q8_0.gguf", "Q8_0"), "model");
        assert_eq!(name_of("plain.gguf", ""), "plain");
        let gb = 1_000_000_000;
        assert_eq!(fit(gb, None, CONTEXT, false), "");
        assert_eq!(fit(gb, Some(12 * gb), CONTEXT, false), "fits");
        assert_eq!(fit(2 * gb + gb / 2, Some(6 * gb), CONTEXT, false), "tight");
        assert_eq!(fit(4 * gb, Some(6 * gb), CONTEXT, false), "too_big");
        // A long context's cache can tip a model over.
        assert_eq!(fit(2 * gb, Some(6 * gb), 65536, false), "too_big");
        // tachyon maps its checkpoints: too big only means slow.
        assert_eq!(fit(32 * gb, Some(16 * gb), CONTEXT, true), "streams");
        assert_eq!(fit(gb, Some(16 * gb), CONTEXT, true), "fits");
    }

    #[test]
    fn only_qwen_style_templates_get_the_apps_chatml() {
        assert!(thinks("<|im_start|>assistant\n<think>\n"));
        assert!(!thinks("<|im_start|>user\n{{ content }}<|im_end|>"));
        assert!(!thinks("<start_of_turn>user\n"));
    }

    #[test]
    fn a_pushed_file_is_kept_only_when_its_hash_matches() {
        let dir = scratch("import");
        let (src, tmp, dst) = (dir.join("src"), dir.join("tmp"), dir.join("dst"));
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        std::fs::write(&src, b"abc").unwrap();
        assert!(import(&src, &tmp, &dst, &abc.replace('b', "c")).is_err());
        assert!(!src.exists() && !tmp.exists() && !dst.exists());
        std::fs::write(&src, b"abc").unwrap();
        import(&src, &tmp, &dst, abc).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"abc");
        assert!(!src.exists() && !tmp.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
