use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

/// Written next to the downloaded files; lists the repo, revision and every
/// completed file so a later run can resume and `delete_downloaded` knows
/// what this crate put there.
pub const MANIFEST: &str = ".tachyon-download.json";

const PARALLEL_FILES: usize = 4;
const MAX_ATTEMPTS: u32 = 8;
const FREE_SPACE_MARGIN: u64 = 1 << 30;

#[derive(Clone, Debug, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    /// SHA-256 of an LFS file's content (the LFS object id).
    pub sha256: Option<String>,
    /// Git blob SHA-1 of a regular file's content, from the tree API `oid`.
    pub git_oid: Option<String>,
}

#[derive(Deserialize)]
struct TreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    oid: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    #[serde(default)]
    size: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Found {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default, rename(deserialize = "lastModified"))]
    pub updated: String,
}

#[derive(Clone)]
pub struct Hub {
    client: reqwest::Client,
    endpoint: String,
    token: Option<String>,
}

impl Hub {
    pub fn new(endpoint: String, token: Option<String>) -> Self {
        let client = reqwest::Client::builder()
            .user_agent(concat!("tachyon/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(60))
            .build()
            .expect("http client");
        Self {
            client,
            endpoint,
            token,
        }
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let req = self.client.get(url);
        match &self.token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    pub fn file_url(&self, repo: &str, revision: &str, path: &str) -> String {
        let path: Vec<String> = path.split('/').map(encode_segment).collect();
        format!(
            "{}/{repo}/resolve/{}/{}",
            self.endpoint,
            encode_segment(revision),
            path.join("/")
        )
    }

    pub async fn list(&self, repo: &str, revision: &str) -> Result<Vec<RemoteFile>, String> {
        let mut url = format!(
            "{}/api/models/{repo}/tree/{}?recursive=true",
            self.endpoint,
            encode_segment(revision)
        );
        let mut out = Vec::new();
        loop {
            let resp = self
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("cannot reach {}: {e}", self.endpoint))?;
            if !resp.status().is_success() {
                return Err(status_error(resp.status().as_u16(), repo));
            }
            let next = resp
                .headers()
                .get(reqwest::header::LINK)
                .and_then(|v| v.to_str().ok())
                .and_then(next_link);
            let items: Vec<TreeItem> = resp
                .json()
                .await
                .map_err(|e| format!("{repo}: unexpected file list: {e}"))?;
            for it in items.into_iter().filter(|i| i.kind == "file") {
                let (size, sha256, git_oid) = match it.lfs {
                    Some(l) => (if l.size > 0 { l.size } else { it.size }, Some(l.oid), None),
                    None => (it.size, None, (!it.oid.is_empty()).then_some(it.oid)),
                };
                out.push(RemoteFile {
                    path: it.path,
                    size,
                    sha256,
                    git_oid,
                });
            }
            match next {
                Some(n) => url = n,
                None => break,
            }
        }
        Ok(out)
    }

    /// Model repos matching `query` that have MLX weights, most downloaded first.
    pub async fn search(&self, query: &str, limit: u32) -> Result<Vec<Found>, String> {
        let resp = self
            .get(&format!("{}/api/models", self.endpoint))
            .query(&[
                ("search", query),
                ("filter", "mlx"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", &limit.to_string()),
            ])
            .send()
            .await
            .map_err(|e| format!("cannot reach {}: {e}", self.endpoint))?;
        if !resp.status().is_success() {
            return Err(format!("search failed: {}", resp.status()));
        }
        resp.json()
            .await
            .map_err(|e| format!("unexpected search reply: {e}"))
    }

    pub async fn config(&self, repo: &str, revision: &str) -> Result<serde_json::Value, String> {
        let resp = self
            .get(&self.file_url(repo, revision, "config.json"))
            .send()
            .await
            .map_err(|e| format!("cannot reach {}: {e}", self.endpoint))?;
        if !resp.status().is_success() {
            return Err(status_error(resp.status().as_u16(), repo));
        }
        resp.json()
            .await
            .map_err(|e| format!("{repo}: config.json: {e}"))
    }

    /// `GET {endpoint}/api/{path}` as JSON with `query` (a key may repeat,
    /// as `expand[]` does), through the same mirror and token as downloads.
    pub async fn api(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<serde_json::Value, ApiError> {
        let resp = self
            .get(&format!("{}/api/{path}", self.endpoint))
            .query(query)
            .send()
            .await
            .map_err(|e| ApiError {
                status: None,
                message: format!("cannot reach {}: {e}", self.endpoint),
            })?;
        let status = resp.status();
        if !status.is_success() {
            return Err(ApiError {
                status: Some(status.as_u16()),
                message: status_error(status.as_u16(), path),
            });
        }
        resp.json().await.map_err(|e| ApiError {
            status: None,
            message: format!("{path}: unexpected reply: {e}"),
        })
    }
}

/// A failed [`Hub::api`] call: the HTTP status when the server answered.
#[derive(Clone, Debug)]
pub struct ApiError {
    pub status: Option<u16>,
    pub message: String,
}

fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn next_link(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (url, rest) = part.split_once(';')?;
        rest.contains("rel=\"next\"").then(|| {
            url.trim()
                .trim_start_matches('<')
                .trim_end_matches('>')
                .to_string()
        })
    })
}

pub fn status_error(status: u16, repo: &str) -> String {
    match status {
        401 => format!("{repo}: not found, or private and needs a Hugging Face token"),
        403 => format!(
            "{repo}: access denied; accept the model's terms on Hugging Face with the account of your token"
        ),
        404 => format!("{repo}: not found"),
        429 => "Hugging Face rate limit; try again in a minute".into(),
        s => format!("{repo}: HTTP {s}"),
    }
}

/// The 4-bit MLX conversion of a repo that tachyon loads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mlx4 {
    pub repo: String,
    /// Bytes of its `.safetensors` files.
    pub bytes: u64,
}

/// A single-file 4-bit GGUF of a repo: what the phone's ggml runtime loads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gguf4 {
    pub repo: String,
    pub file: String,
    pub quant: String,
    pub bytes: u64,
}

/// The quantized builds of one repo found on Hugging Face.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quants {
    pub mlx4: Option<Mlx4>,
    pub gguf4: Option<Gguf4>,
}

/// Candidates whose files are listed before giving up on one kind.
const QUANT_TRIES: usize = 3;
/// How long a lookup stays in memory.
const QUANTS_TTL: Duration = Duration::from_secs(3600);
/// What a conversion's name may add to the base model's name (compared as
/// lowercase letters and digits): a fine-tune or a text-only cut adds more,
/// and is not the same model.
const MLX_NAME_PARTS: &[&str] = &["mlx", "4bit", "dwq"];
const GGUF_NAME_PARTS: &[&str] = &["gguf"];
/// Quantizations of a GGUF the phone is offered, best first.
const GGUF_QUANTS: &[&str] = &["Q4_0", "Q4_K_M", "Q4_K_S", "Q4_K_XL", "Q4_1"];

static QUANTS: std::sync::LazyLock<Mutex<std::collections::HashMap<String, (Instant, Quants)>>> =
    std::sync::LazyLock::new(Default::default);

/// Lowercase ASCII letters and digits only, for comparing model names.
pub fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// What the candidate's repo name adds to the base repo's, when it is the
/// base's name (alone or after its owner, as `bartowski/Qwen_Qwen3-8B-GGUF`
/// does) followed by more.
fn name_rest(base: &str, candidate: &str) -> Option<String> {
    let (owner, name) = base.split_once('/')?;
    let c = norm(candidate.split_once('/')?.1);
    let b = norm(name);
    c.strip_prefix(&b)
        .or_else(|| c.strip_prefix(&norm(owner))?.strip_prefix(&b))
        .map(String::from)
}

/// Whether `rest` is made of `parts` only.
fn only_parts(mut rest: &str, parts: &[&str]) -> bool {
    'next: while !rest.is_empty() {
        for p in parts {
            if let Some(r) = rest.strip_prefix(p) {
                rest = r;
                continue 'next;
            }
        }
        return false;
    }
    true
}

fn tags(m: &serde_json::Value) -> Vec<&str> {
    m["tags"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t.as_str())
        .collect()
}

/// The 4-bit MLX conversions of `base` among its quantizations (the reply of
/// `models?filter=base_model:quantized:<base>` with tags, downloads and
/// config), best first: `mlx-community`, then LM Studio's, then the plain
/// conversion over a distilled one, then the most downloaded. Only a repo
/// named after the base model with nothing but conversion words added
/// counts (a fine-tune, a text-only cut or an `oQ4e` mix is not the same
/// model), and its config must say 4 bits, else its name and tags must.
pub fn rank_mlx4(base: &str, list: &serde_json::Value) -> Vec<String> {
    // mlx-community, LM Studio, plain over distilled, downloads.
    type Rank = (bool, bool, bool, u64);
    let mut found: Vec<(Rank, &str)> = list
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let id = m["id"].as_str()?;
            let rest = name_rest(base, id).filter(|r| only_parts(r, MLX_NAME_PARTS))?;
            let owner = id.split('/').next()?;
            let tags = tags(m);
            let mlx = tags.contains(&"mlx") || rest.contains("mlx") || owner == "mlx-community";
            let bits = m["config"]["quantization_config"]["bits"]
                .as_u64()
                .or_else(|| m["config"]["quantization"]["bits"].as_u64())
                .or_else(|| (rest.contains("4bit") || tags.contains(&"4-bit")).then_some(4));
            (mlx && bits == Some(4)).then(|| {
                (
                    (
                        owner == "mlx-community",
                        owner == "lmstudio-community",
                        !rest.contains("dwq"),
                        m["downloads"].as_u64().unwrap_or(0),
                    ),
                    id,
                )
            })
        })
        .collect();
    found.sort_by_key(|a| std::cmp::Reverse(a.0));
    found.into_iter().map(|(_, id)| id.to_string()).collect()
}

/// The GGUF conversions of `base` among its quantizations, most downloaded
/// first.
pub fn rank_gguf(base: &str, list: &serde_json::Value) -> Vec<String> {
    let mut found: Vec<(u64, &str)> = list
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let id = m["id"].as_str()?;
            name_rest(base, id).filter(|r| only_parts(r, GGUF_NAME_PARTS))?;
            tags(m)
                .contains(&"gguf")
                .then(|| (m["downloads"].as_u64().unwrap_or(0), id))
        })
        .collect();
    found.sort_by_key(|a| std::cmp::Reverse(a.0));
    found.into_iter().map(|(_, id)| id.to_string()).collect()
}

/// The last path segment.
pub fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A file the phone can run on its own: one GGUF file, not a shard of a
/// split model and not the vision projector of a multimodal one.
pub fn runnable(path: &str) -> bool {
    let name = base_name(path).to_ascii_lowercase();
    if !name.ends_with(".gguf") || name.contains("mmproj") {
        return false;
    }
    // `model-00001-of-00003.gguf`
    let stem = &name[..name.len() - 5];
    !stem.rsplit_once("-of-").is_some_and(|(a, b)| {
        b.bytes().all(|c| c.is_ascii_digit()) && a.ends_with(|c: char| c.is_ascii_digit())
    })
}

const QUANT_NAMES: &[&str] = &[
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M",
    "IQ4_XS", "IQ4_NL", "Q2_K_XL", "Q2_K_L", "Q2_K_S", "Q2_K", "Q3_K_XL", "Q3_K_S", "Q3_K_M",
    "Q3_K_L", "Q3_K", "Q4_K_XL", "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q4_K", "Q4_0_4_4", "Q4_0_4_8",
    "Q4_0_8_8", "Q4_0", "Q4_1", "Q5_K_XL", "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q5_K", "Q5_0", "Q5_1",
    "Q6_K_XL", "Q6_K_L", "Q6_K", "Q8_K_XL", "Q8_0", "MXFP4", "TQ1_0", "TQ2_0", "BF16", "F16",
    "F32",
];

/// The quantization a file name states, such as `Q4_0` or `Q4_K_M`: the
/// longest known one it contains, as a whole word.
pub fn quant_of(path: &str) -> String {
    let name = base_name(path).to_ascii_uppercase();
    let name = name.strip_suffix(".GGUF").unwrap_or(&name);
    let word = |at: usize, len: usize| {
        let before = name[..at].chars().next_back();
        let after = name[at + len..].chars().next();
        before.is_none_or(|c| !c.is_ascii_alphanumeric())
            && after.is_none_or(|c| !c.is_ascii_alphanumeric())
    };
    QUANT_NAMES
        .iter()
        .filter(|q| name.match_indices(*q).any(|(at, _)| word(at, q.len())))
        .max_by_key(|q| q.len())
        .map(|q| q.to_string())
        .unwrap_or_default()
}

/// The 4-bit file of a GGUF repo the phone can load on its own, by
/// [`GGUF_QUANTS`] order, the one at the top of the repo before one in a
/// folder, the smaller of two of one kind. Draft and speculation heads that
/// repos keep beside the model (`MTP/`, `dflash-`) are not the model.
pub fn pick_gguf4(repo: &str, files: &[RemoteFile]) -> Option<Gguf4> {
    let rank = |q: &str| GGUF_QUANTS.iter().position(|x| *x == q);
    let helper = |path: &str| {
        let p = path.to_ascii_lowercase();
        ["mtp", "dflash", "draft", "eagle"]
            .iter()
            .any(|h| p.contains(h))
    };
    files
        .iter()
        .filter(|f| runnable(&f.path) && !helper(&f.path))
        .filter_map(|f| {
            let quant = quant_of(&f.path);
            Some((rank(&quant)?, f, quant))
        })
        .min_by_key(|(rank, f, _)| (*rank, f.path.contains('/'), f.size))
        .map(|(_, f, quant)| Gguf4 {
            repo: repo.to_string(),
            file: f.path.clone(),
            quant,
            bytes: f.size,
        })
}

/// A lookup made within the last hour.
pub fn cached_quants(repo: &str) -> Option<Quants> {
    let cache = QUANTS.lock().unwrap();
    let (at, q) = cache.get(&repo.to_ascii_lowercase())?;
    (at.elapsed() < QUANTS_TTL).then(|| q.clone())
}

impl Hub {
    /// The quantizations of `base` that Hugging Face lists (those whose card
    /// names it as their base), most downloaded first.
    async fn derivatives(&self, base: &str) -> Result<serde_json::Value, String> {
        let filter = format!("base_model:quantized:{base}");
        self.api(
            "models",
            &[
                ("filter", filter.as_str()),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", "100"),
                ("expand[]", "tags"),
                ("expand[]", "downloads"),
                ("expand[]", "config"),
            ],
        )
        .await
        .map_err(|e| e.message)
    }

    /// `mlx-community` repos named like `base`: its conversions often do not
    /// name the model they came from, and a model with many derivatives
    /// pushes the rest off the first page.
    async fn community(&self, base: &str) -> Result<serde_json::Value, String> {
        let name = base.split_once('/').map_or(base, |(_, n)| n);
        self.api(
            "models",
            &[
                ("search", name),
                ("author", "mlx-community"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", "100"),
                ("expand[]", "tags"),
                ("expand[]", "downloads"),
                ("expand[]", "config"),
            ],
        )
        .await
        .map_err(|e| e.message)
    }

    /// The quantized builds of `base`: one request lists its derivatives,
    /// then the files of the chosen repos give the exact sizes. A second
    /// request looks among the `mlx-community` repos when the first found no
    /// 4-bit conversion. Kept in memory for an hour.
    pub async fn quants(&self, base: &str) -> Result<Quants, String> {
        if let Some(q) = cached_quants(base) {
            return Ok(q);
        }
        let list = self.derivatives(base).await?;
        let mut mlx = rank_mlx4(base, &list);
        if mlx.is_empty() {
            mlx = rank_mlx4(base, &self.community(base).await?);
        }
        let mut q = Quants::default();
        let mut failed = None;
        for repo in mlx.iter().take(QUANT_TRIES) {
            match self.list(repo, "main").await {
                Ok(files) => {
                    let bytes = files
                        .iter()
                        .filter(|f| f.path.ends_with(".safetensors"))
                        .map(|f| f.size)
                        .sum();
                    if bytes > 0 {
                        q.mlx4 = Some(Mlx4 {
                            repo: repo.clone(),
                            bytes,
                        });
                        break;
                    }
                }
                Err(e) => failed = Some(e),
            }
        }
        // A listing that failed is not an answer: none found would be cached
        // and shown as "no 4-bit weights exist".
        if q.mlx4.is_none()
            && let Some(e) = failed
        {
            return Err(e);
        }
        for repo in rank_gguf(base, &list).iter().take(QUANT_TRIES) {
            // A gated or unlistable repo is skipped: the phone cannot take it.
            if let Ok(files) = self.list(repo, "main").await
                && let Some(g) = pick_gguf4(repo, &files)
            {
                q.gguf4 = Some(g);
                break;
            }
        }
        QUANTS
            .lock()
            .unwrap()
            .insert(base.to_ascii_lowercase(), (Instant::now(), q.clone()));
        Ok(q)
    }
}

/// A repo path is used as a relative path under the destination folder:
/// refuse anything that could step outside it.
pub fn safe_relative(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Listing,
    Downloading,
    Done,
    Failed,
    Cancelled,
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Manifest {
    repo: String,
    revision: String,
    complete: bool,
    files: BTreeMap<String, FileRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct FileRecord {
    size: u64,
    sha256: Option<String>,
    #[serde(default)]
    git_oid: Option<String>,
}

struct Rate {
    at: Instant,
    bytes: u64,
    bps: f64,
}

pub struct Job {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub dest: PathBuf,
    phase: Mutex<Phase>,
    error: Mutex<Option<String>>,
    current: Mutex<String>,
    total: AtomicU64,
    done: AtomicU64,
    files_total: AtomicU64,
    files_done: AtomicU64,
    cancel: AtomicBool,
    rate: Mutex<Rate>,
    manifest: tokio::sync::Mutex<()>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobView {
    pub id: String,
    pub repo: String,
    pub phase: Phase,
    pub error: Option<String>,
    pub current: String,
    pub total: u64,
    pub done: u64,
    pub files_total: u64,
    pub files_done: u64,
    pub bps: f64,
    pub eta_s: Option<u64>,
}

impl Job {
    /// A job that has not started yet: listing the repository and checking
    /// its files. Run it with [`execute`].
    pub fn new(id: &str, repo: &str, revision: &str, dest: PathBuf) -> Arc<Job> {
        Arc::new(Job {
            id: id.into(),
            repo: repo.into(),
            revision: revision.into(),
            dest,
            phase: Mutex::new(Phase::Listing),
            error: Mutex::new(None),
            current: Mutex::new(String::new()),
            total: AtomicU64::new(0),
            done: AtomicU64::new(0),
            files_total: AtomicU64::new(0),
            files_done: AtomicU64::new(0),
            cancel: AtomicBool::new(false),
            rate: Mutex::new(Rate {
                at: Instant::now(),
                bytes: 0,
                bps: 0.0,
            }),
            manifest: tokio::sync::Mutex::new(()),
        })
    }

    /// Ask a running job to stop; it ends in [`Phase::Cancelled`].
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn set_phase(&self, p: Phase) {
        *self.phase.lock().unwrap() = p;
    }

    pub fn phase(&self) -> Phase {
        *self.phase.lock().unwrap()
    }

    pub fn view(&self) -> JobView {
        let done = self.done.load(Ordering::Relaxed);
        let total = self.total.load(Ordering::Relaxed);
        let phase = self.phase();
        let bps = {
            let mut r = self.rate.lock().unwrap();
            let dt = r.at.elapsed().as_secs_f64();
            if dt >= 0.5 {
                let inst = done.saturating_sub(r.bytes) as f64 / dt;
                r.bps = if r.bps == 0.0 {
                    inst
                } else {
                    0.3 * inst + 0.7 * r.bps
                };
                r.at = Instant::now();
                r.bytes = done;
            }
            if phase == Phase::Downloading {
                r.bps
            } else {
                0.0
            }
        };
        let eta_s = (bps > 1.0 && total > done).then(|| ((total - done) as f64 / bps) as u64);
        JobView {
            id: self.id.clone(),
            repo: self.repo.clone(),
            phase,
            error: self.error.lock().unwrap().clone(),
            current: self.current.lock().unwrap().clone(),
            total,
            done,
            files_total: self.files_total.load(Ordering::Relaxed),
            files_done: self.files_done.load(Ordering::Relaxed),
            bps,
            eta_s,
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// Run `job` to completion, updating its phase, error and progress. Cancelling
/// it (through [`Job::cancel`]) ends it in [`Phase::Cancelled`].
pub async fn execute(job: &Arc<Job>, hub: &Hub) {
    let result = run(job, hub).await;
    match result {
        Ok(()) => job.set_phase(Phase::Done),
        Err(_) if job.cancelled() => job.set_phase(Phase::Cancelled),
        Err(e) => {
            *job.error.lock().unwrap() = Some(e);
            job.set_phase(Phase::Failed);
        }
    }
    job.current.lock().unwrap().clear();
}

fn load_manifest(dest: &Path) -> Option<Manifest> {
    std::fs::read(dest.join(MANIFEST))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
}

fn save_manifest(dest: &Path, m: &Manifest) -> Result<(), String> {
    let tmp = dest.join(format!("{MANIFEST}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(m).unwrap())
        .and_then(|_| std::fs::rename(&tmp, dest.join(MANIFEST)))
        .map_err(|e| format!("cannot write {}: {e}", dest.join(MANIFEST).display()))
}

fn part_path(final_path: &Path) -> PathBuf {
    let mut s = final_path.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

fn file_len(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

#[cfg(unix)]
fn same_file(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(windows)]
fn same_file(a: &Path, b: &Path) -> bool {
    // `GetFinalPathNameByHandleW` behind `canonicalize` resolves links and
    // normalizes the path; compare case-insensitively like the filesystem.
    let normalize = |p: &Path| {
        std::fs::canonicalize(p)
            .ok()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
    };
    matches!(
        (normalize(a), normalize(b)),
        (Some(a), Some(b)) if a == b
    )
}

#[cfg(not(any(unix, windows)))]
fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(any(windows, test))]
fn strip_verbatim_prefix(text: &str) -> String {
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        text.to_string()
    }
}

#[cfg(windows)]
fn plain_path(path: &Path) -> PathBuf {
    PathBuf::from(strip_verbatim_prefix(&path.to_string_lossy()))
}

#[cfg(not(windows))]
fn plain_path(path: &Path) -> PathBuf {
    path.to_path_buf()
}

#[cfg(windows)]
fn path_is_under(path: &Path, base: &Path) -> bool {
    let p = plain_path(path).to_string_lossy().to_ascii_lowercase();
    let b = plain_path(base)
        .to_string_lossy()
        .trim_end_matches(['\\', '/'])
        .to_ascii_lowercase();
    !b.is_empty() && (p == b || p.starts_with(&format!("{b}\\")) || p.starts_with(&format!("{b}/")))
}

#[cfg(not(windows))]
fn path_is_under(path: &Path, base: &Path) -> bool {
    path.starts_with(base)
}

pub fn free_space(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    // Windows canonicalize returns a verbatim path (`\\?\C:\...`); sysinfo
    // reports plain mount points (`C:\`), so normalize both sides.
    let probe = plain_path(&probe.canonicalize().ok()?);
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|d| path_is_under(&probe, d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

pub fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn is_model_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".part") || lower == MANIFEST || lower == format!("{MANIFEST}.tmp") {
        return false;
    }
    if matches!(
        lower.as_str(),
        "config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "generation_config.json"
            | "model.safetensors.index.json"
            | "pytorch_model.bin.index.json"
    ) {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some(
            "safetensors"
                | "gguf"
                | "bin"
                | "pt"
                | "pth"
                | "ckpt"
                | "onnx"
                | "npz"
                | "h5"
                | "msgpack"
                | "ggml"
                | "mlmodel"
                | "tflite"
        )
    )
}

fn collect_model_files(
    root: &Path,
    dir: &Path,
    visited: &mut BTreeSet<PathBuf>,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let canonical =
        std::fs::canonicalize(dir).map_err(|e| format!("cannot resolve {}: {e}", dir.display()))?;
    if !visited.insert(canonical) {
        return Ok(());
    }
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        let path = entry.path();
        // Follow symlinks (Hugging Face cache snapshots are all links) and
        // stop at a directory already visited.
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !is_model_file(&path) => {
                continue;
            }
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        if meta.is_dir() {
            collect_model_files(root, &path, visited, out)?;
        } else if meta.is_file() && is_model_file(&path) {
            let rel = path.strip_prefix(root).map_err(|e| e.to_string())?;
            out.push((rel.to_string_lossy().replace('\\', "/"), path));
        }
    }
    Ok(())
}

fn unmanaged_error(dest: &Path, why: &str) -> String {
    format!(
        "{} is not empty and has no {} manifest, and it {why}; move its files aside or use an empty directory",
        dest.display(),
        MANIFEST
    )
}

/// A directory without a manifest may be a desktop resume or an interrupted
/// download. Adopt model files that match the repository exactly; refuse any
/// that do not, and ignore harmless files such as `.DS_Store` or `.part`.
async fn adopt_existing(
    dest: &Path,
    files: &[RemoteFile],
) -> Result<BTreeMap<String, FileRecord>, String> {
    let mut found = Vec::new();
    let mut visited = BTreeSet::new();
    collect_model_files(dest, dest, &mut visited, &mut found)?;
    let by_path: BTreeMap<&str, &RemoteFile> = files.iter().map(|f| (f.path.as_str(), f)).collect();
    let mut adopted = BTreeMap::new();
    for (rel, path) in found {
        let Some(f) = by_path.get(rel.as_str()) else {
            return Err(unmanaged_error(
                dest,
                &format!("has {rel}, which is not in the repository"),
            ));
        };
        let len = file_len(&path);
        if len != f.size {
            return Err(unmanaged_error(
                dest,
                &format!("has {rel} with {len} bytes, expected {}", f.size),
            ));
        }
        let hash = match (&f.sha256, &f.git_oid) {
            (Some(expected), _) => Some((expected.as_str(), true)),
            (None, Some(expected)) => Some((expected.as_str(), false)),
            (None, None) => None,
        };
        if let Some((expected, lfs)) = hash {
            let p = path.clone();
            let got = tokio::task::spawn_blocking(move || {
                if lfs {
                    sha256_file(&p)
                } else {
                    git_blob_oid(&p)
                }
            })
            .await
            .map_err(|e| e.to_string())??;
            if !got.eq_ignore_ascii_case(expected) {
                return Err(unmanaged_error(
                    dest,
                    &format!("has {rel} with different content"),
                ));
            }
        }
        adopted.insert(
            rel,
            FileRecord {
                size: f.size,
                sha256: f.sha256.clone(),
                git_oid: f.git_oid.clone(),
            },
        );
    }
    Ok(adopted)
}

async fn run(job: &Arc<Job>, hub: &Hub) -> Result<(), String> {
    let files: Vec<RemoteFile> = hub
        .list(&job.repo, &job.revision)
        .await?
        .into_iter()
        .filter(|f| f.path != ".gitattributes")
        .collect();
    if let Some(bad) = files.iter().find(|f| !safe_relative(&f.path)) {
        return Err(format!("refusing unsafe file path {:?}", bad.path));
    }
    let mut manifest = match load_manifest(&job.dest) {
        Some(m) if m.repo != job.repo => {
            return Err(format!(
                "{} already holds {}; pick another folder",
                job.dest.display(),
                m.repo
            ));
        }
        Some(m) => m,
        None => {
            let adopted = if job.dest.exists() {
                adopt_existing(&job.dest, &files).await?
            } else {
                BTreeMap::new()
            };
            Manifest {
                repo: job.repo.clone(),
                revision: job.revision.clone(),
                files: adopted,
                ..Default::default()
            }
        }
    };
    let same_revision = manifest.revision == job.revision;
    let total: u64 = files.iter().map(|f| f.size).sum();
    job.total.store(total, Ordering::Relaxed);
    job.files_total.store(files.len() as u64, Ordering::Relaxed);
    let mut pending = Vec::new();
    let mut need = 0u64;
    let mut done = 0u64;
    for f in &files {
        let target = job.dest.join(&f.path);
        let record = FileRecord {
            size: f.size,
            sha256: f.sha256.clone(),
            git_oid: f.git_oid.clone(),
        };
        let verified = f.sha256.is_some() || f.git_oid.is_some();
        if manifest.files.get(&f.path) == Some(&record)
            && file_len(&target) == f.size
            && (verified || same_revision)
        {
            done += f.size;
            job.files_done.fetch_add(1, Ordering::Relaxed);
        } else {
            let have = file_len(&part_path(&target)).min(f.size);
            done += have;
            need += f.size - have;
            pending.push(f.clone());
        }
    }
    job.done.store(done, Ordering::Relaxed);
    {
        let mut r = job.rate.lock().unwrap();
        r.bytes = done;
        r.at = Instant::now();
    }
    if let Some(free) = free_space(&job.dest)
        && need + FREE_SPACE_MARGIN > free
    {
        return Err(format!(
            "needs {} free on the disk of {}, {} available",
            gb(need + FREE_SPACE_MARGIN),
            job.dest.display(),
            gb(free)
        ));
    }
    std::fs::create_dir_all(&job.dest)
        .map_err(|e| format!("cannot create {}: {e}", job.dest.display()))?;
    manifest.complete = false;
    manifest.revision = job.revision.clone();
    save_manifest(&job.dest, &manifest)?;
    job.set_phase(Phase::Downloading);

    let manifest = Arc::new(Mutex::new(manifest));
    let results: Vec<Result<(), String>> = futures_util::stream::iter(pending)
        .map(|f| {
            let manifest = manifest.clone();
            async move {
                let record = download_file(job, hub, &f).await?;
                let _guard = job.manifest.lock().await;
                let m = {
                    let mut m = manifest.lock().unwrap();
                    m.files.insert(f.path.clone(), record);
                    m.clone()
                };
                save_manifest(&job.dest, &m)?;
                job.files_done.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        })
        .buffer_unordered(PARALLEL_FILES)
        .collect()
        .await;
    if job.cancelled() {
        return Err("cancelled".into());
    }
    if let Some(Err(e)) = results.into_iter().find(|r| r.is_err()) {
        return Err(e);
    }
    let mut m = manifest.lock().unwrap();
    let current: BTreeSet<&str> = files.iter().map(|f| f.path.as_str()).collect();
    let stale: Vec<String> = m
        .files
        .keys()
        .filter(|path| !current.contains(path.as_str()))
        .cloned()
        .collect();
    for path in stale {
        if safe_relative(&path) {
            let target = job.dest.join(&path);
            let case_collision = files.iter().any(|f| {
                f.path != path
                    && f.path.to_lowercase() == path.to_lowercase()
                    && same_file(&target, &job.dest.join(&f.path))
            });
            if case_collision {
                // On a case-insensitive filesystem a file renamed only by
                // letter case resolves to the same file as its new name.
                m.files.remove(&path);
                continue;
            }
            let part = part_path(&target);
            for p in [&target, &part] {
                match std::fs::remove_file(p) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(format!("cannot remove stale {}: {e}", p.display()));
                    }
                }
            }
        }
        m.files.remove(&path);
    }
    m.complete = true;
    save_manifest(&job.dest, &m)
}

async fn download_file(job: &Job, hub: &Hub, f: &RemoteFile) -> Result<FileRecord, String> {
    let target = job.dest.join(&f.path);
    let part = part_path(&target);
    if let Some(dir) = target.parent() {
        tokio::fs::create_dir_all(dir)
            .await
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let url = hub.file_url(&job.repo, &job.revision, &f.path);
    let mut attempts = 0u32;
    loop {
        if job.cancelled() {
            return Err("cancelled".into());
        }
        let mut have = file_len(&part);
        if have > f.size {
            let _ = tokio::fs::remove_file(&part).await;
            job.done.fetch_sub(f.size.min(have), Ordering::Relaxed);
            have = 0;
        }
        if have < f.size || f.size == 0 {
            *job.current.lock().unwrap() = f.path.clone();
            match fetch(job, hub, &url, &part, have, f.size).await {
                Ok(()) => {}
                Err(Fetch::Fatal(e)) => return Err(e),
                Err(Fetch::Retry(e)) => {
                    attempts += 1;
                    if attempts >= MAX_ATTEMPTS {
                        return Err(format!("{}: {e}", f.path));
                    }
                    let wait = Duration::from_secs((1u64 << attempts.min(5)).min(30));
                    tokio::time::sleep(wait).await;
                    continue;
                }
            }
        }
        let len = file_len(&part);
        if len != f.size {
            attempts += 1;
            if attempts >= MAX_ATTEMPTS {
                return Err(format!("{}: size {len}, expected {}", f.path, f.size));
            }
            continue;
        }
        let hash = match (&f.sha256, &f.git_oid) {
            (Some(expected), _) => Some((expected.as_str(), true)),
            (None, Some(expected)) => Some((expected.as_str(), false)),
            (None, None) => None,
        };
        if let Some((expected, lfs)) = hash {
            *job.current.lock().unwrap() = format!("checking {}", f.path);
            let p = part.clone();
            let got = tokio::task::spawn_blocking(move || {
                if lfs {
                    sha256_file(&p)
                } else {
                    git_blob_oid(&p)
                }
            })
            .await
            .map_err(|e| e.to_string())??;
            if !got.eq_ignore_ascii_case(expected) {
                let _ = tokio::fs::remove_file(&part).await;
                job.done.fetch_sub(f.size, Ordering::Relaxed);
                attempts += 1;
                if attempts >= 3 {
                    return Err(format!("{}: checksum mismatch", f.path));
                }
                continue;
            }
        }
        tokio::fs::rename(&part, &target)
            .await
            .map_err(|e| format!("cannot move {} into place: {e}", f.path))?;
        return Ok(FileRecord {
            size: f.size,
            sha256: f.sha256.clone(),
            git_oid: f.git_oid.clone(),
        });
    }
}

enum Fetch {
    Retry(String),
    Fatal(String),
}

async fn fetch(
    job: &Job,
    hub: &Hub,
    url: &str,
    part: &Path,
    have: u64,
    size: u64,
) -> Result<(), Fetch> {
    let mut req = hub.get(url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req.send().await.map_err(|e| Fetch::Retry(e.to_string()))?;
    let status = resp.status().as_u16();
    let append = match status {
        206 => true,
        200 => {
            if have > 0 {
                job.done.fetch_sub(have, Ordering::Relaxed);
            }
            false
        }
        416 if have == size => return Ok(()),
        408 | 429 | 500..=599 => return Err(Fetch::Retry(format!("HTTP {status}"))),
        s => return Err(Fetch::Fatal(status_error(s, &job.repo))),
    };
    let mut opts = tokio::fs::OpenOptions::new();
    opts.create(true);
    if append {
        opts.append(true);
    } else {
        opts.write(true).truncate(true);
    }
    let file = opts
        .open(part)
        .await
        .map_err(|e| Fetch::Fatal(format!("cannot write {}: {e}", part.display())))?;
    let mut out = tokio::io::BufWriter::with_capacity(1 << 20, file);
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if job.cancelled() {
            let _ = out.flush().await;
            return Err(Fetch::Fatal("cancelled".into()));
        }
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                let _ = out.flush().await;
                return Err(Fetch::Retry(e.to_string()));
            }
        };
        out.write_all(&chunk)
            .await
            .map_err(|e| Fetch::Fatal(format!("write failed: {e}")))?;
        job.done.fetch_add(chunk.len() as u64, Ordering::Relaxed);
    }
    out.flush()
        .await
        .map_err(|e| Fetch::Fatal(format!("write failed: {e}")))?;
    out.into_inner()
        .sync_all()
        .await
        .map_err(|e| Fetch::Fatal(format!("write failed: {e}")))?;
    Ok(())
}

fn sha256_file(p: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Git blob SHA-1 of a file, matching the `oid` the Hugging Face tree API
/// reports for files that are not stored as LFS objects.
fn git_blob_oid(p: &Path) -> Result<String, String> {
    use sha1::{Digest as Sha1Digest, Sha1};
    use std::io::Read;
    let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut h = Sha1::new();
    Sha1Digest::update(&mut h, format!("blob {len}\0").as_bytes());
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        Sha1Digest::update(&mut h, &buf[..n]);
    }
    Ok(Sha1Digest::finalize(h)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Removes a model this app downloaded: only the files its manifest lists,
/// their partial downloads and the manifest, then any folders left empty.
pub fn delete_downloaded(dest: &Path) -> Result<u64, String> {
    let m = load_manifest(dest).ok_or_else(|| {
        format!(
            "{} was not downloaded by this app; remove it yourself if you no longer need it",
            dest.display()
        )
    })?;
    let mut freed = 0;
    let mut names: Vec<String> = m.files.keys().cloned().collect();
    if let Ok(rd) = std::fs::read_dir(dest) {
        for e in rd.flatten() {
            if let Some(n) = e.file_name().to_str()
                && n.ends_with(".part")
            {
                names.push(n.trim_end_matches(".part").to_string());
            }
        }
    }
    for name in names.iter().filter(|n| safe_relative(n)) {
        let p = dest.join(name);
        for q in [p.clone(), part_path(&p)] {
            freed += file_len(&q);
            let _ = std::fs::remove_file(&q);
        }
    }
    let _ = std::fs::remove_file(dest.join(MANIFEST));
    remove_empty_dirs(dest);
    Ok(freed)
}

fn remove_empty_dirs(dir: &Path) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                remove_empty_dirs(&e.path());
            }
        }
    }
    let _ = std::fs::remove_dir(dir);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_header_pagination() {
        let h = r#"<https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=xyz>; rel="next""#;
        assert_eq!(
            next_link(h).as_deref(),
            Some("https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=xyz")
        );
        assert_eq!(next_link(r#"<https://x>; rel="prev""#), None);
    }

    #[test]
    fn urls_encode_segments_not_slashes() {
        let hub = Hub::new("https://hf.example".into(), None);
        assert_eq!(
            hub.file_url("org/repo", "main", "sub dir/model-00001.safetensors"),
            "https://hf.example/org/repo/resolve/main/sub%20dir/model-00001.safetensors"
        );
    }

    #[test]
    fn unsafe_paths_are_refused() {
        assert!(safe_relative("model.safetensors"));
        assert!(safe_relative("a/b.json"));
        assert!(!safe_relative("../x"));
        assert!(!safe_relative("/etc/passwd"));
        assert!(!safe_relative("a/../../x"));
        assert!(!safe_relative(""));
    }

    #[test]
    fn delete_removes_only_manifest_files() {
        let dir = std::env::temp_dir().join(format!("tachyon-desktop-del-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.bin"), "aaaa").unwrap();
        std::fs::write(dir.join("sub/b.bin"), "bb").unwrap();
        std::fs::write(dir.join("c.bin.part"), "c").unwrap();
        std::fs::write(dir.join("keep.txt"), "mine").unwrap();
        let mut m = Manifest::default();
        for (n, s) in [("a.bin", 4), ("sub/b.bin", 2)] {
            m.files.insert(
                n.into(),
                FileRecord {
                    size: s,
                    sha256: None,
                    git_oid: None,
                },
            );
        }
        save_manifest(&dir, &m).unwrap();
        assert_eq!(delete_downloaded(&dir).unwrap(), 7);
        assert!(dir.join("keep.txt").is_file());
        assert!(!dir.join("sub").exists());
        assert!(!dir.join("a.bin").exists());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(delete_downloaded(&dir).is_err());
    }

    #[test]
    fn sha256_matches_known_vector() {
        let p = std::env::temp_dir().join(format!("tachyon-desktop-sha-{}", std::process::id()));
        std::fs::write(&p, "abc").unwrap();
        assert_eq!(
            sha256_file(&p).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn git_blob_oid_matches_git() {
        let p = std::env::temp_dir().join(format!("tachyon-hf-oid-{}", std::process::id()));
        std::fs::write(&p, "abc").unwrap();
        assert_eq!(
            git_blob_oid(&p).unwrap(),
            "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"
        );
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn windows_verbatim_prefixes_become_plain_paths() {
        assert_eq!(strip_verbatim_prefix(r"\\?\C:\models"), r"C:\models");
        assert_eq!(
            strip_verbatim_prefix(r"\\?\UNC\server\share\models"),
            r"\\server\share\models"
        );
        assert_eq!(strip_verbatim_prefix("/models"), "/models");
    }

    /// One entry of `models?filter=base_model:quantized:<repo>` with tags,
    /// downloads and config, as the API answered for Qwen/Qwen4-35B-A3B
    /// (trimmed to the fields read).
    fn derivative(id: &str, downloads: u64, tags: &[&str], bits: Option<u64>) -> serde_json::Value {
        let config = match bits {
            Some(b) => serde_json::json!({"quantization_config": {"bits": b}}),
            None => serde_json::json!({}),
        };
        serde_json::json!({"id": id, "downloads": downloads, "tags": tags, "config": config})
    }

    fn qwen4_derivatives() -> serde_json::Value {
        serde_json::json!([
            derivative("unsloth/Qwen4-35B-A3B-GGUF", 28_462_711, &["gguf"], None),
            derivative("Qwen/Qwen4-35B-A3B-FP8", 196_379, &[], None),
            derivative(
                "lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
                1_009_876,
                &["mlx", "4-bit"],
                Some(4)
            ),
            derivative(
                "lmstudio-community/Qwen4-35B-A3B-MLX-6bit",
                959_398,
                &["mlx"],
                Some(6)
            ),
            derivative(
                "lmstudio-community/Qwen4-35B-A3B-MLX-8bit",
                945_151,
                &["mlx", "8-bit"],
                Some(8)
            ),
            derivative(
                "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
                112_580,
                &["mlx", "4-bit"],
                Some(4)
            ),
            derivative(
                "unsloth/Qwen4-35B-A3B-MLX-4bit",
                112_378,
                &["4-bit"],
                Some(4)
            ),
            derivative(
                "mlx-community/Qwen4-35B-A3B-4bit",
                46_952,
                &["mlx", "4-bit"],
                Some(4)
            ),
            derivative(
                "mlx-community/Qwen4-35B-A3B-4bit-text",
                17_383,
                &["mlx", "4-bit"],
                Some(4)
            ),
            derivative(
                "mlx-community/Qwen4-35B-A3B-8bit",
                8_664,
                &["mlx", "8-bit"],
                Some(8)
            ),
            derivative(
                "lukey03/Qwen4-35B-A3B-abliterated-MLX-4bit",
                8_919,
                &["mlx", "4-bit"],
                Some(4)
            ),
        ])
    }

    #[test]
    fn the_4bit_mlx_pick_is_the_plain_community_conversion() {
        let ranked = rank_mlx4("Qwen/Qwen4-35B-A3B", &qwen4_derivatives());
        // mlx-community first although a LM Studio build has 20x the
        // downloads; no 8-bit or 6-bit build, no text-only cut, no oQ mix,
        // no fine-tune; a repo without the `mlx` tag still counts when its
        // name says MLX.
        assert_eq!(
            ranked,
            [
                "mlx-community/Qwen4-35B-A3B-4bit",
                "lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
                "unsloth/Qwen4-35B-A3B-MLX-4bit"
            ]
        );
    }

    #[test]
    fn the_config_decides_the_bits_over_the_name() {
        let list = serde_json::json!([
            derivative("mlx-community/Qwen3-8B-4bit", 5, &["mlx", "4-bit"], Some(8)),
            derivative("x/Qwen3-8B-MLX-4bit", 4, &["mlx"], None),
            derivative("y/Qwen3-8B-MLX", 3, &["mlx"], None),
        ]);
        // The first says 8 bits in its config; the second states 4 only in
        // its name; the third nothing.
        assert_eq!(rank_mlx4("Qwen/Qwen3-8B", &list), ["x/Qwen3-8B-MLX-4bit"]);
        // Distilled (DWQ) conversions rank after the plain one.
        let dwq = serde_json::json!([
            derivative("mlx-community/Qwen3-8B-4bit-DWQ", 900, &["mlx"], Some(4)),
            derivative("mlx-community/Qwen3-8B-4bit", 9, &["mlx"], Some(4)),
        ]);
        assert_eq!(
            rank_mlx4("Qwen/Qwen3-8B", &dwq),
            [
                "mlx-community/Qwen3-8B-4bit",
                "mlx-community/Qwen3-8B-4bit-DWQ"
            ]
        );
        assert!(rank_mlx4("Qwen/Qwen3-8B", &serde_json::json!([])).is_empty());
    }

    #[test]
    fn gguf_repos_are_conversions_of_the_model_itself() {
        let list = serde_json::json!([
            derivative("Qwen/Qwen3-8B-GGUF", 946_405, &["gguf"], None),
            derivative("unsloth/Qwen3-8B-GGUF", 234_117, &["gguf"], None),
            derivative("unsloth/Qwen3-8B-128K-GGUF", 8_359, &["gguf"], None),
            derivative("bartowski/Qwen_Qwen3-8B-GGUF", 86_593, &["gguf"], None),
            derivative("Aldaris/Qwen3-8B-Q4_K_M-GGUF", 10_817, &["gguf"], None),
            derivative("w3joe/Qwen3-8B-abliterated", 4_005, &["gguf"], None),
            derivative(
                "mlx-community/Qwen3-8B-4bit",
                31_681,
                &["mlx", "4-bit"],
                Some(4)
            ),
        ]);
        assert_eq!(
            rank_gguf("Qwen/Qwen3-8B", &list),
            [
                "Qwen/Qwen3-8B-GGUF",
                "unsloth/Qwen3-8B-GGUF",
                "bartowski/Qwen_Qwen3-8B-GGUF"
            ]
        );
    }

    #[test]
    fn the_gguf_file_is_a_whole_4bit_one() {
        let file = |path: &str, size| RemoteFile {
            path: path.into(),
            size,
            sha256: None,
            git_oid: None,
        };
        let files = [
            file("Qwen3-8B-Q8_0.gguf", 8_700_000_000),
            file("Qwen3-8B-Q4_K_M.gguf", 5_030_000_000),
            file("Qwen3-8B-Q4_0.gguf", 4_800_000_000),
            file("mmproj-F16.gguf", 900_000_000),
            file("README.md", 4_000),
            // Speculation heads kept beside the model, smaller and of the
            // same quantization (unsloth/Qwen4-35B-A3B-GGUF has them).
            file("MTP/mtp-Qwen3-8B-Q4_0.gguf", 240_000_000),
            file("dflash-Qwen3-8B-Q4_0.gguf", 300_000_000),
            // A copy in a folder loses to the one at the top.
            file("UD/Qwen3-8B-Q4_0.gguf", 4_700_000_000),
        ];
        let g = pick_gguf4("Qwen/Qwen3-8B-GGUF", &files).unwrap();
        assert_eq!(
            (g.file.as_str(), g.quant.as_str(), g.bytes),
            ("Qwen3-8B-Q4_0.gguf", "Q4_0", 4_800_000_000)
        );
        // Shards are not runnable on their own, and 8-bit is not 4-bit.
        let big = [
            file("Q4_K_M/Big-Q4_K_M-00001-of-00003.gguf", 40_000_000_000),
            file("Big-Q8_0.gguf", 70_000_000_000),
        ];
        assert_eq!(pick_gguf4("o/Big-GGUF", &big), None);
        // Of two of one kind the smaller wins.
        let two = [file("a-Q4_K_M.gguf", 6), file("a-Q4_K_M-v2.gguf", 5)];
        assert_eq!(pick_gguf4("o/a", &two).unwrap().bytes, 5);
    }
}
