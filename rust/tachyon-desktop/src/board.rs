//! Best open models: public benchmark results joined per open-weight model.
//!
//! Sources, fetched at most once a day and cached in the app data folder:
//! - the OpenRouter model catalog: the open-weight flag, the Hugging Face repo
//!   id and the Artificial Analysis indices it carries;
//! - the Epoch AI benchmarking hub (CC BY 4.0): independent runs and
//!   collected external results, one CSV per benchmark in a zip;
//! - the LMArena text leaderboard (CC BY 4.0), overall category.
//!
//! Rows are keyed by the Hugging Face repo id. Sources that only carry a
//! display name join a row when the normalized name matches exactly one
//! repo; otherwise they make a row of their own, and one search on Hugging
//! Face by name gives it a repo when the match is confident (the same name
//! under the model's own organization).

use crate::hf::{Gguf4, Mlx4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

#[path = "verdict.rs"]
pub mod verdict;

/// Seconds a cached board stays fresh.
pub const TTL: u64 = 24 * 3600;
/// Seconds a board with failed lookups stays.
const RETRY: u64 = 15 * 60;
/// Seconds a rebuilt board keeps what the one before looked up about a repo
/// or a name: an architecture and a size hardly change.
const KEEP: u64 = 7 * 24 * 3600;

/// Layout of the cached board. A cache of another version is rebuilt, since
/// the rows lack what the verdicts read.
const VERSION: u32 = 3;

/// Hugging Face API calls in flight while the rows are looked up.
const HF_PARALLEL: usize = 8;

/// Repos the name search reads per row.
const SEARCH_LIMIT: &str = "40";

const OPENROUTER: &str = "https://openrouter.ai/api/v1/models";
const EPOCH_ZIP: &str = "https://epoch.ai/data/benchmark_data.zip";
const ARENA_ROWS: &str = "https://datasets-server.huggingface.co/rows?dataset=lmarena-ai/leaderboard-dataset&config=text&split=latest";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    pub key: String,
    pub label: String,
    /// coding, reasoning, agentic or chat.
    pub group: String,
    /// `%`, `elo` or `index`.
    pub unit: String,
    pub source: String,
    pub url: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Model {
    pub key: String,
    pub hf: Option<String>,
    pub name: String,
    pub org: String,
    /// Parameters in billions, total and active (MoE), read from the name.
    /// Names are unreliable (Llama-4 Scout's "17B" is its active share, the
    /// model has 108B), so this only labels the active share and stands in
    /// for `weights` when a row has no repo.
    pub params_b: Option<f64>,
    pub active_b: Option<f64>,
    pub context: Option<u64>,
    pub license: Option<String>,
    pub scores: BTreeMap<String, f64>,
    /// What Hugging Face says about the repo; none without a repo, or when
    /// the lookup failed.
    #[serde(default)]
    pub weights: Option<Weights>,
    /// The repo in `hf` was found by searching the name, not given by a
    /// source: a confident match (see [`match_repo`]), but a guess.
    #[serde(default)]
    pub matched: bool,
    /// When the name was searched on Hugging Face (unix seconds); none while
    /// it was not, or when the search failed. A search that found nothing is
    /// not repeated for [`KEEP`].
    #[serde(default)]
    pub searched_at: u64,
}

/// A repo's size and architecture, from one call to the Hugging Face API
/// (and, for a family tachyon serves, the quantized builds from one more).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    /// False when the API answered 401, 403 or 404: the repo is private,
    /// gated or gone, and nothing else here is known.
    #[serde(default)]
    pub public: bool,
    /// `config.json` `architectures`.
    #[serde(default)]
    pub archs: Vec<String>,
    /// Parameters, counted as the safetensors header counts them (packed
    /// 4-bit tensors by their values).
    #[serde(default)]
    pub params: Option<u64>,
    /// Bytes of the checkpoint as published, from the dtype map.
    #[serde(default)]
    pub bytes: Option<u64>,
    /// The repo's storage as Hugging Face counts it; the only size of a repo
    /// that has no safetensors header (an upper bound).
    #[serde(default)]
    pub stored: Option<u64>,
    /// Whether the search for quantized builds ran, so that none found means
    /// none exist. Filled from the in-memory lookups of
    /// [`crate::hf::Hub::quants`], never stored in the cache.
    #[serde(default)]
    pub quants_checked: bool,
    #[serde(default)]
    pub mlx4: Option<Mlx4>,
    #[serde(default)]
    pub gguf4: Option<Gguf4>,
    /// The planner's inputs, for a family with a memory plan.
    #[serde(default)]
    pub sizing: Option<verdict::Sizing>,
    /// When the board looked the repo up (unix seconds).
    #[serde(default)]
    pub at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub name: String,
    pub url: String,
    pub license: String,
    pub rows: usize,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Board {
    pub at: u64,
    #[serde(default)]
    pub version: u32,
    pub sources: Vec<Source>,
    pub metrics: Vec<Metric>,
    pub models: Vec<Model>,
    /// Lookups on Hugging Face that failed while it was built.
    #[serde(default)]
    pub incomplete: usize,
}

fn metric(key: &str, label: &str, group: &str, unit: &str, source: &str, url: &str) -> Metric {
    Metric {
        key: key.into(),
        label: label.into(),
        group: group.into(),
        unit: unit.into(),
        source: source.into(),
        url: url.into(),
    }
}

/// Epoch files read, the score column and the factor to percent (0 for Elo).
const EPOCH: &[(&str, &str, &str, &str, &str, f64)] = &[
    (
        "swe_bench_verified",
        "swe_bench_verified",
        "mean_score",
        "SWE-bench Verified",
        "coding",
        100.0,
    ),
    (
        "terminal_bench",
        "terminalbench_external",
        "Accuracy mean",
        "Terminal-Bench",
        "agentic",
        100.0,
    ),
    (
        "aider_polyglot",
        "aider_polyglot_external",
        "Percent correct",
        "Aider polyglot",
        "coding",
        1.0,
    ),
    (
        "webdev_arena",
        "webdev_arena_external",
        "Arena Score",
        "WebDev Arena",
        "coding",
        0.0,
    ),
    (
        "gpqa_diamond",
        "gpqa_diamond",
        "mean_score",
        "GPQA Diamond",
        "reasoning",
        100.0,
    ),
    (
        "hle",
        "hle_external",
        "Accuracy",
        "Humanity's Last Exam",
        "reasoning",
        100.0,
    ),
    (
        "aime",
        "otis_mock_aime_2024_2025",
        "mean_score",
        "AIME (OTIS mock)",
        "reasoning",
        100.0,
    ),
    (
        "math_level_5",
        "math_level_5",
        "mean_score",
        "MATH level 5",
        "reasoning",
        100.0,
    ),
    (
        "livebench",
        "live_bench_external",
        "Global average",
        "LiveBench",
        "reasoning",
        1.0,
    ),
];

pub fn metrics() -> Vec<Metric> {
    let aa = |k, l, g| {
        metric(
            k,
            l,
            g,
            "index",
            "Artificial Analysis, via OpenRouter",
            "https://artificialanalysis.ai",
        )
    };
    let mut m = vec![
        aa("aa_intelligence", "AA Intelligence", "reasoning"),
        aa("aa_coding", "AA Coding", "coding"),
        aa("aa_agentic", "AA Agentic", "agentic"),
        metric(
            "arena_text",
            "LMArena text",
            "chat",
            "elo",
            "LMArena (CC BY 4.0)",
            "https://lmarena.ai/leaderboard",
        ),
    ];
    for (key, _, _, label, group, factor) in EPOCH {
        let unit = if *factor == 0.0 { "elo" } else { "%" };
        m.push(metric(
            key,
            label,
            group,
            unit,
            "Epoch AI (CC BY 4.0)",
            "https://epoch.ai/benchmarks",
        ));
    }
    m
}

/// Lowercase letters and digits only: the join key for display names.
pub fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Drops a reasoning-effort or mode suffix: `_xhigh`, ` (Max)`, ` (thinking)`.
fn base_name(s: &str) -> &str {
    let s = s.rsplit('/').next().unwrap_or(s).trim();
    let s = match s.rfind(" (") {
        Some(i) if s.ends_with(')') => &s[..i],
        _ => s,
    };
    match s.rsplit_once('_') {
        Some((head, tail))
            if ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
                .contains(&tail.to_ascii_lowercase().as_str()) =>
        {
            head
        }
        _ => s,
    }
}

/// Total and active parameters in billions from names such as `35B-A3B`,
/// `Mistral-Large-4-1T-A52B` or `LFM3-1.7B`.
pub fn params(name: &str) -> (Option<f64>, Option<f64>) {
    let (mut total, mut active) = (None, None);
    for tok in name.split(['-', '_', ' ', '/']) {
        let t = tok.to_ascii_uppercase();
        let (is_active, body) = match t.strip_prefix('A') {
            Some(rest) if rest.starts_with(|c: char| c.is_ascii_digit()) => (true, rest),
            _ => (false, t.as_str()),
        };
        let (num, scale) = match body.chars().last() {
            Some('B') => (&body[..body.len() - 1], 1.0),
            Some('T') => (&body[..body.len() - 1], 1000.0),
            _ => continue,
        };
        let Ok(v) = num.parse::<f64>() else { continue };
        // Also skips NaN.
        if v.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        if is_active {
            active.get_or_insert(v * scale);
        } else {
            total.get_or_insert(v * scale);
        }
    }
    (total, active)
}

/// Rows being joined, with the name keys that point at them.
#[derive(Default)]
struct Join {
    models: Vec<Model>,
    by_key: HashMap<String, usize>,
    names: HashMap<String, HashSet<usize>>,
}

impl Join {
    fn index_names(&mut self, i: usize, names: &[&str]) {
        for n in names {
            let k = norm(base_name(n));
            if k.len() >= 3 {
                self.names.entry(k).or_default().insert(i);
            }
        }
    }

    fn add_repo(&mut self, hf: &str, name: &str, alt: &[&str]) -> usize {
        let key = hf.to_ascii_lowercase();
        if let Some(&i) = self.by_key.get(&key) {
            return i;
        }
        let i = self.models.len();
        let (org, repo) = hf.split_once('/').unwrap_or(("", hf));
        let (params_b, active_b) = params(repo);
        self.models.push(Model {
            key: key.clone(),
            hf: Some(hf.to_string()),
            name: name.to_string(),
            org: org.to_string(),
            params_b,
            active_b,
            ..Default::default()
        });
        self.by_key.insert(key, i);
        let mut names = vec![repo, name];
        names.extend_from_slice(alt);
        self.index_names(i, &names);
        i
    }

    /// The row for a display name: the one repo it matches, else a row of
    /// its own keyed by the name.
    fn find(&mut self, names: &[&str], org: &str) -> usize {
        let mut hits: HashSet<usize> = HashSet::new();
        for n in names {
            if let Some(s) = self.names.get(&norm(base_name(n))) {
                hits.extend(s);
            }
        }
        if hits.len() == 1 {
            return *hits.iter().next().unwrap();
        }
        let first = names
            .iter()
            .find(|n| !n.trim().is_empty())
            .copied()
            .unwrap_or("?");
        let name = base_name(first).to_string();
        let key = format!("name:{}", norm(&name));
        if let Some(&i) = self.by_key.get(&key) {
            return i;
        }
        let i = self.models.len();
        let (params_b, active_b) = params(&name);
        self.models.push(Model {
            key: key.clone(),
            name: name.clone(),
            org: org.to_string(),
            params_b,
            active_b,
            ..Default::default()
        });
        self.by_key.insert(key, i);
        if hits.is_empty() {
            self.index_names(i, &[&name]);
        }
        i
    }

    /// Keeps the best value a model reached on a metric, over effort settings.
    fn score(&mut self, i: usize, metric: &str, v: f64) {
        if !v.is_finite() {
            return;
        }
        let s = self.models[i].scores.entry(metric.to_string()).or_insert(v);
        if v > *s {
            *s = v;
        }
    }
}

fn add_openrouter(j: &mut Join, v: &serde_json::Value) -> usize {
    let mut n = 0;
    for m in v["data"].as_array().into_iter().flatten() {
        let (Some(true), Some(hf)) = (m["is_open_weight"].as_bool(), m["hugging_face_id"].as_str())
        else {
            continue;
        };
        if hf.trim().is_empty() {
            continue;
        }
        let display = m["name"].as_str().unwrap_or(hf);
        let name = display.split_once(": ").map(|(_, r)| r).unwrap_or(display);
        let id_tail = m["id"]
            .as_str()
            .and_then(|s| s.rsplit('/').next())
            .unwrap_or("");
        let i = j.add_repo(hf, name, &[id_tail]);
        if let Some(c) = m["context_length"].as_u64() {
            j.models[i].context = Some(c);
        }
        let aa = &m["benchmarks"]["artificial_analysis"];
        for (key, field) in [
            ("aa_intelligence", "intelligence_index"),
            ("aa_coding", "coding_index"),
            ("aa_agentic", "agentic_index"),
        ] {
            if let Some(x) = aa[field].as_f64() {
                j.score(i, key, x);
            }
        }
        n += 1;
    }
    n
}

/// A small CSV reader: quoted fields, doubled quotes, CRLF.
pub fn csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let (mut row, mut field, mut quoted) = (Vec::new(), String::new(), false);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', true) => quoted = false,
            ('"', false) if field.is_empty() => quoted = true,
            (',', false) => row.push(std::mem::take(&mut field)),
            ('\r', false) => {}
            ('\n', false) => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn records(text: &str) -> Vec<HashMap<String, String>> {
    let mut rows = csv(text).into_iter();
    let Some(head) = rows.next() else {
        return Vec::new();
    };
    rows.map(|r| head.iter().cloned().zip(r).collect())
        .collect()
}

fn add_epoch(j: &mut Join, zip_bytes: &[u8]) -> Result<usize, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(zip_bytes))
        .map_err(|e| format!("Epoch archive: {e}"))?;
    let mut read = |name: &str| -> Option<String> {
        use std::io::Read;
        let mut f = zip.by_name(name).ok()?;
        let mut s = String::new();
        f.read_to_string(&mut s).ok()?;
        Some(s)
    };
    let meta = read("model_metadata.csv").ok_or("Epoch archive has no model_metadata.csv")?;
    let mut open: HashMap<String, (String, String, String)> = HashMap::new();
    for r in records(&meta) {
        let v = r.get("model_version").cloned().unwrap_or_default();
        if !v.is_empty()
            && r.get("accessibility")
                .is_some_and(|a| a.starts_with("Open weights"))
        {
            let g = |k: &str| r.get(k).cloned().unwrap_or_default();
            open.insert(v, (g("display_name"), g("model_group"), g("organization")));
        }
    }
    let mut n = 0;
    for (key, file, col, _, _, factor) in EPOCH {
        let Some(text) = read(&format!("{file}.csv")) else {
            continue;
        };
        for r in records(&text) {
            let Some(version) = r.get("Model version") else {
                continue;
            };
            let Some((display, group, org)) = open.get(version) else {
                continue;
            };
            let Some(v) = r
                .get(*col)
                .and_then(|s| s.trim().trim_end_matches('%').parse::<f64>().ok())
            else {
                continue;
            };
            let org = org.split(',').next().unwrap_or("").trim().to_string();
            let i = j.find(&[version, display, group], &org);
            j.score(i, key, if *factor == 0.0 { v } else { v * factor });
            n += 1;
        }
    }
    Ok(n)
}

fn add_arena(j: &mut Join, rows: &[serde_json::Value]) -> usize {
    let mut n = 0;
    for r in rows {
        let r = &r["row"];
        let license = r["license"].as_str().unwrap_or("");
        if license.is_empty() || license.eq_ignore_ascii_case("proprietary") {
            continue;
        }
        let (Some(name), Some(rating)) = (r["model_name"].as_str(), r["rating"].as_f64()) else {
            continue;
        };
        let i = j.find(&[name], r["organization"].as_str().unwrap_or(""));
        j.score(i, "arena_text", rating);
        if j.models[i].license.is_none() {
            j.models[i].license = Some(license.to_string());
        }
        n += 1;
    }
    n
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!("tachyon-desktop/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(90))
        .build()
        .expect("http client")
}

async fn get(c: &reqwest::Client, url: &str) -> Result<reqwest::Response, String> {
    let r = c
        .get(url)
        .send()
        .await
        .map_err(|e| format!("cannot reach {url}: {e}"))?;
    if !r.status().is_success() {
        return Err(format!("{url}: {}", r.status()));
    }
    Ok(r)
}

/// The overall-category rows of the text leaderboard, which come first in
/// the split, sorted by rating.
async fn arena_rows(c: &reqwest::Client) -> Result<Vec<serde_json::Value>, String> {
    let mut out = Vec::new();
    for page in 0..10 {
        let v: serde_json::Value =
            get(c, &format!("{ARENA_ROWS}&offset={}&length=100", page * 100))
                .await?
                .json()
                .await
                .map_err(|e| format!("LMArena: {e}"))?;
        let rows = v["rows"].as_array().cloned().unwrap_or_default();
        let len = rows.len();
        let overall: Vec<_> = rows
            .into_iter()
            .filter(|r| r["row"]["category"] == "overall")
            .collect();
        let done = overall.len() < len || len < 100;
        out.extend(overall);
        if done {
            break;
        }
    }
    Ok(out)
}

/// Parameter types by bytes per value. Packed integers (MLX, GPTQ and FP4
/// quants) hold 4-bit values, which the safetensors header counts by value.
/// Index and mask tensors are not weights.
fn dtype_bytes(dtype: &str) -> Option<f64> {
    Some(match dtype {
        "F64" => 8.0,
        "F32" => 4.0,
        "F16" | "BF16" | "I16" | "U16" => 2.0,
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" => 1.0,
        "U8" | "U32" | "I32" => 0.5,
        _ => return None,
    })
}

/// What `GET /api/models/{repo}?expand[]=safetensors&expand[]=config&expand[]=usedStorage`
/// says.
pub fn parse_weights(v: &serde_json::Value) -> Weights {
    let (mut params, mut bytes, mut any) = (0u64, 0f64, false);
    for (dtype, n) in v["safetensors"]["parameters"]
        .as_object()
        .into_iter()
        .flatten()
    {
        if let (Some(n), Some(width)) = (n.as_u64(), dtype_bytes(dtype)) {
            params += n;
            bytes += n as f64 * width;
            any = true;
        }
    }
    Weights {
        public: true,
        archs: v["config"]["architectures"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| a.as_str().map(String::from))
            .collect(),
        params: any.then_some(params),
        bytes: any.then_some(bytes as u64),
        stored: v["usedStorage"].as_u64(),
        ..Default::default()
    }
}

/// A row's weights from the API's answer. The API answers 401 for a repo
/// that is missing or private as well as for a gated one; any other failure
/// (rate limit, network) leaves the row unlooked-up for the next build.
fn weights_from(r: Result<serde_json::Value, crate::hf::ApiError>) -> Option<Weights> {
    match r {
        Ok(v) => Some(parse_weights(&v)),
        Err(e) if matches!(e.status, Some(401 | 403 | 404)) => Some(Weights::default()),
        Err(_) => None,
    }
}

/// Hugging Face organizations by the name a source gives the maker, where
/// the name is not the start of the organization's (`Alibaba` publishes as
/// `Qwen`). Both sides are lowercase letters and digits.
const ORG_ALIASES: &[(&str, &[&str])] = &[
    ("alibaba", &["qwen"]),
    ("meta", &["facebook"]),
    ("ai2", &["allenai"]),
    ("zhipu", &["zaiorg", "thudm"]),
    ("zai", &["zaiorg"]),
    ("tsinghua", &["thudm", "zaiorg"]),
    ("ant", &["inclusionai"]),
    ("antgroup", &["inclusionai"]),
];

/// Whether the Hugging Face organization `hf_org` is the maker a source
/// calls `org`: its name, or the first word of it, starts the organization's.
fn org_matches(org: &str, hf_org: &str) -> bool {
    let hf = norm(hf_org);
    let first = org
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find(|w| !w.is_empty())
        .map(norm)
        .unwrap_or_default();
    [norm(org), first].iter().filter(|k| k.len() >= 3).any(|k| {
        hf.starts_with(k.as_str())
            || ORG_ALIASES
                .iter()
                .any(|(a, hfs)| a == k && hfs.contains(&hf.as_str()))
    })
}

/// The repo a name search (`models?search=`) found for a model called
/// `name` by `org`, when it is a confident match: a repo whose name is the
/// model's (ignoring case and punctuation) under that maker's own
/// organization. A copy under another organization, a quantization or a
/// fine-tune has another name or owner and does not count; of several
/// matches the most downloaded wins.
pub fn match_repo(name: &str, org: &str, found: &serde_json::Value) -> Option<String> {
    let want = norm(base_name(name));
    if want.len() < 4 {
        return None;
    }
    found
        .as_array()?
        .iter()
        .filter_map(|m| {
            let id = m["id"].as_str()?;
            let (owner, repo) = id.split_once('/')?;
            (norm(repo) == want && org_matches(org, owner))
                .then(|| (m["downloads"].as_u64().unwrap_or(0), id))
        })
        .max_by_key(|(downloads, _)| *downloads)
        .map(|(_, id)| id.to_string())
}

/// What a board remembers of an earlier one, so that a rebuild asks Hugging
/// Face only about what is new or failed: hundreds of lookups would meet its
/// rate limit (500 requests in 5 minutes without a token). What is older than
/// [`KEEP`] is asked again.
fn carry(models: &mut Vec<Model>, prev: &Board, now: u64) {
    if prev.version != VERSION {
        return;
    }
    let young = |at: u64| at > 0 && now.saturating_sub(at) < KEEP;
    // Rows looked up by name keep the key their name gave them, and the repo
    // the search found (or that it found none).
    let named: HashMap<String, &Model> = prev
        .models
        .iter()
        .filter(|m| young(m.searched_at))
        .map(|m| (format!("name:{}", norm(&m.name)), m))
        .collect();
    let mut found = Vec::new();
    for (i, m) in models
        .iter_mut()
        .enumerate()
        .filter(|(_, m)| m.hf.is_none())
    {
        if let Some(p) = named.get(&m.key) {
            m.searched_at = p.searched_at;
            if p.matched {
                found.push((i, p.hf.clone()));
            }
        }
    }
    apply_matches(models, found);
    // A repo the API refused (private or gated) is asked again: a token may
    // have been set since.
    let by_key: HashMap<&str, &Model> = prev.models.iter().map(|m| (m.key.as_str(), m)).collect();
    for m in models.iter_mut().filter(|m| m.hf.is_some()) {
        if let Some(w) = by_key.get(m.key.as_str()).and_then(|p| p.weights.as_ref())
            && w.public
            && young(w.at)
        {
            m.weights = Some(w.clone());
        }
    }
}

/// Gives the rows that no source carried a repo for one by a search on
/// Hugging Face by name, `HF_PARALLEL` at a time. A row that turns out to be
/// a repo another row already has is merged into it (the best score of each
/// metric stays). A search that fails leaves its row as it was; their number
/// is returned.
async fn resolve(hub: &crate::hf::Hub, models: &mut Vec<Model>) -> usize {
    use futures_util::StreamExt;
    let todo: Vec<(usize, String, String)> = models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.hf.is_none() && m.searched_at == 0 && !m.org.trim().is_empty())
        .map(|(i, m)| (i, m.name.clone(), m.org.clone()))
        .collect();
    let mut found: Vec<(usize, Result<Option<String>, ()>)> = futures_util::stream::iter(todo)
        .map(|(i, name, org)| async move {
            let query = base_name(&name).replace(' ', "-");
            let list = hub
                .api(
                    "models",
                    &[
                        ("search", query.as_str()),
                        ("sort", "downloads"),
                        ("direction", "-1"),
                        ("limit", SEARCH_LIMIT),
                    ],
                )
                .await;
            (i, list.map(|l| match_repo(&name, &org, &l)).map_err(|_| ()))
        })
        .buffer_unordered(HF_PARALLEL)
        .collect()
        .await;
    found.sort_by_key(|(i, _)| *i);
    let failed = found.iter().filter(|(_, r)| r.is_err()).count();
    // Answered, with a match or without: not searched again for a while
    // (see `carry`).
    let now = crate::watch::unix_now();
    for (i, _) in found.iter().filter(|(_, r)| r.is_ok()) {
        models[*i].searched_at = now;
    }
    apply_matches(
        models,
        found
            .into_iter()
            .map(|(i, r)| (i, r.ok().flatten()))
            .collect(),
    );
    failed
}

/// Puts the repos found for rows (by index) on them; a row whose repo is
/// another row's is merged into that one.
fn apply_matches(models: &mut Vec<Model>, found: Vec<(usize, Option<String>)>) {
    let mut merged = HashSet::new();
    for (i, repo) in found {
        let Some(repo) = repo else { continue };
        let key = repo.to_ascii_lowercase();
        if let Some(j) = models.iter().position(|m| m.key == key) {
            let from = std::mem::take(&mut models[i].scores);
            let (context, license) = (models[i].context, models[i].license.take());
            let to = &mut models[j];
            for (k, v) in from {
                let s = to.scores.entry(k).or_insert(v);
                if v > *s {
                    *s = v;
                }
            }
            to.context = to.context.or(context);
            to.license = to.license.take().or(license);
            merged.insert(i);
        } else {
            let (params_b, active_b) = params(repo.rsplit('/').next().unwrap_or(&repo));
            let m = &mut models[i];
            m.params_b = m.params_b.or(params_b);
            m.active_b = m.active_b.or(active_b);
            m.key = key;
            m.matched = true;
            m.hf = Some(repo);
        }
    }
    let mut at = 0;
    models.retain(|_| {
        at += 1;
        !merged.contains(&(at - 1))
    });
}

/// Looks every row with a repo up on Hugging Face, `HF_PARALLEL` at a time:
/// size and architecture for all, then for a family with a memory plan the
/// config the planner needs. The quantized builds are looked up per row,
/// when the board is read ([`quants_row`]). Returns how many rows a failed
/// request (rate limit, network) left without what they need.
async fn enrich(hub: &crate::hf::Hub, models: &mut [Model]) -> usize {
    use futures_util::StreamExt;
    let repos: Vec<(usize, String)> = models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.weights.is_none())
        .filter_map(|(i, m)| Some((i, m.hf.clone()?)))
        .collect();
    let found: Vec<(usize, Option<Weights>)> = futures_util::stream::iter(repos)
        .map(|(i, repo)| async move {
            let r = hub
                .api(
                    &format!("models/{repo}"),
                    &[
                        ("expand[]", "safetensors"),
                        ("expand[]", "config"),
                        ("expand[]", "usedStorage"),
                    ],
                )
                .await;
            (i, weights_from(r))
        })
        .buffer_unordered(HF_PARALLEL)
        .collect()
        .await;
    let now = crate::watch::unix_now();
    for (i, w) in found {
        models[i].weights = w.map(|w| Weights { at: now, ..w });
    }
    let planned: Vec<(usize, String)> = models
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let w = m
                .weights
                .as_ref()
                .filter(|w| w.public && w.sizing.is_none())?;
            verdict::served_family(&w.archs)?
                .memory_plan()
                .then(|| (i, m.hf.clone().unwrap_or_default()))
        })
        .collect();
    let configs = futures_util::stream::iter(planned)
        .map(|(i, repo)| async move {
            let conf = hub.config(&repo, "main").await.ok();
            (i, conf.as_ref().and_then(verdict::sizing_from_config))
        })
        .buffer_unordered(HF_PARALLEL)
        .collect::<Vec<_>>()
        .await;
    for (i, sizing) in configs {
        if let Some(w) = models[i].weights.as_mut() {
            w.sizing = sizing;
        }
    }
    models
        .iter()
        .filter(|m| {
            m.hf.is_some()
                && m.weights.as_ref().is_none_or(|w| {
                    w.public
                        && w.sizing.is_none()
                        && verdict::served_family(&w.archs).is_some_and(|f| f.memory_plan())
                })
        })
        .count()
}

/// Puts the quantized builds looked up so far (see
/// [`crate::hf::Hub::quants`]) on their rows, so that a verdict counts the
/// real size of the weights it would download.
pub fn apply_quants(models: &mut [Model]) {
    for m in models {
        let (Some(repo), Some(w)) = (&m.hf, m.weights.as_mut()) else {
            continue;
        };
        if let Some(q) = crate::hf::cached_quants(repo) {
            w.quants_checked = true;
            w.mlx4 = q.mlx4;
            w.gguf4 = q.gguf4;
        }
    }
}

/// The row of the cached board with this repo, with its quantized builds
/// looked up (one request to list them, then the files of the chosen repos);
/// kept in memory, so the next board read has them. `repo` must be a row of
/// the cached board, so that the command cannot be pointed at any repo.
pub async fn quants_row(
    path: &std::path::Path,
    hub: &crate::hf::Hub,
    repo: &str,
) -> Result<Model, String> {
    let board = read_cache(path)
        .filter(|b| b.version == VERSION)
        .ok_or("The board is not loaded yet.")?;
    let mut row = board
        .models
        .into_iter()
        .find(|m| {
            m.hf.as_deref()
                .is_some_and(|h| h.eq_ignore_ascii_case(repo))
        })
        .ok_or_else(|| format!("{repo} is not on the board."))?;
    hub.quants(repo).await?;
    apply_quants(std::slice::from_mut(&mut row));
    Ok(row)
}

/// Fetches every source and joins them. A source that fails is reported in
/// `sources` and the rest still make rows.
async fn fetch() -> (Vec<Model>, Vec<Source>) {
    let c = client();
    let mut j = Join::default();
    let mut sources = Vec::new();
    let mut src = |name: &str, url: &str, license: &str, r: Result<usize, String>| {
        let (rows, error) = match r {
            Ok(n) => (n, None),
            Err(e) => (0, Some(e)),
        };
        sources.push(Source {
            name: name.into(),
            url: url.into(),
            license: license.into(),
            rows,
            error,
        });
    };
    let (or, epoch, arena) = tokio::join!(
        async {
            get(&c, OPENROUTER)
                .await?
                .json::<serde_json::Value>()
                .await
                .map_err(|e| format!("OpenRouter: {e}"))
        },
        async {
            get(&c, EPOCH_ZIP)
                .await?
                .bytes()
                .await
                .map_err(|e| format!("Epoch: {e}"))
        },
        arena_rows(&c),
    );
    // The catalog with repo ids goes first so name-only sources can join it.
    src(
        "OpenRouter models (Artificial Analysis indices)",
        "https://openrouter.ai/models",
        "Artificial Analysis data, shown with attribution",
        or.map(|v| add_openrouter(&mut j, &v)),
    );
    src(
        "Epoch AI benchmarking hub",
        "https://epoch.ai/benchmarks",
        "CC BY 4.0",
        epoch.and_then(|b| add_epoch(&mut j, &b)),
    );
    src(
        "LMArena text leaderboard",
        "https://lmarena.ai/leaderboard",
        "CC BY 4.0",
        arena.map(|rows| add_arena(&mut j, &rows)),
    );
    let models: Vec<Model> = j
        .models
        .into_iter()
        .filter(|m| !m.scores.is_empty())
        .collect();
    (models, sources)
}

/// The board: every source joined (see [`fetch`]), what `prev` already knows
/// carried over, then the rows looked up on Hugging Face: a repo for the rows
/// without one, then each repo's size and architecture. `hub` applies the
/// endpoint mirror and token.
pub async fn build(hub: &crate::hf::Hub, prev: Option<&Board>) -> Board {
    let (mut models, sources) = fetch().await;
    if let Some(prev) = prev {
        carry(&mut models, prev, crate::watch::unix_now());
    }
    let mut incomplete = resolve(hub, &mut models).await;
    incomplete += enrich(hub, &mut models).await;
    Board {
        at: crate::watch::unix_now(),
        version: VERSION,
        sources,
        metrics: metrics(),
        models,
        incomplete,
    }
}

static BUILDING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn read_cache(path: &std::path::Path) -> Option<Board> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// Whether a cached board is still good: a day, but only [`RETRY`] seconds
/// when Hugging Face turned some lookups down (rate limit, network), so that
/// a board built in a bad minute is not kept all day.
fn fresh(b: &Board, now: u64) -> bool {
    let ttl = if b.incomplete > 0 { RETRY } else { TTL };
    b.version == VERSION && now.saturating_sub(b.at) < ttl
}

/// The cached board when it is fresh, else a new one. A rebuild that finds
/// no models keeps the old board and reports the failures in its sources.
pub async fn load(path: &std::path::Path, refresh: bool, hub: &crate::hf::Hub) -> Board {
    let _one = BUILDING.lock().await;
    let cached = read_cache(path);
    if let Some(b) = &cached
        && !refresh
        && fresh(b, crate::watch::unix_now())
    {
        return b.clone();
    }
    let fresh = build(hub, cached.as_ref()).await;
    if fresh.models.is_empty() {
        if let Some(mut old) = cached {
            for (o, f) in old.sources.iter_mut().zip(&fresh.sources) {
                o.error = f.error.clone();
            }
            return old;
        }
        return fresh;
    }
    if let Ok(bytes) = serde_json::to_vec(&fresh) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
    fresh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_parameters_from_names() {
        assert_eq!(params("Qwen4-35B-A3B"), (Some(35.0), Some(3.0)));
        assert_eq!(
            params("Mistral-Large-4-1T-A52B"),
            (Some(1000.0), Some(52.0))
        );
        assert_eq!(params("LFM3-1.7B"), (Some(1.7), None));
        assert_eq!(params("GLM-5.4"), (None, None));
    }

    #[test]
    fn strips_effort_and_mode_suffixes() {
        assert_eq!(base_name("qwen3.8-27b_xhigh"), "qwen3.8-27b");
        assert_eq!(base_name("GLM-5.3 (Max)"), "GLM-5.3");
        assert_eq!(base_name("accounts/fireworks/models/glm-4p6"), "glm-4p6");
        assert_eq!(norm("Kimi K3.1 Pro"), norm("Kimi-K3.1-Pro"));
    }

    #[test]
    fn counts_a_repos_parameters_and_bytes_from_the_dtype_map() {
        // Qwen4-35B-A3B as the API returns it: bf16 weights and a few index
        // tensors that are not parameters.
        let w = parse_weights(&serde_json::json!({
            "config": {"architectures": ["Qwen4MoeForConditionalGeneration"]},
            "safetensors": {"parameters": {"BF16": 56_823_261_808u64, "I64": 35}},
            "usedStorage": 123_414_920_324u64
        }));
        assert!(w.public);
        assert_eq!(w.archs, ["Qwen4MoeForConditionalGeneration"]);
        assert_eq!(w.params, Some(56_823_261_808));
        assert_eq!(w.bytes, Some(113_646_523_616));
        assert_eq!(w.stored, Some(123_414_920_324));
        // FP8 weights are a byte each; packed 4-bit values half a byte.
        let fp8 = parse_weights(&serde_json::json!({"safetensors": {"parameters":
            {"BF16": 3_325_241_968u64, "F8_E4M3": 53_498_019_840u64, "I64": 35}}}));
        assert_eq!(fp8.params, Some(56_823_261_808));
        assert_eq!(fp8.bytes, Some(6_650_483_936 + 53_498_019_840));
        let packed = parse_weights(&serde_json::json!({"safetensors": {"parameters":
            {"U32": 55_495_313_152u64, "BF16": 469_260_144u64}}}));
        assert_eq!(packed.bytes, Some(27_747_656_576 + 938_520_288));
        // A repo without a safetensors header keeps only its storage.
        let bare = parse_weights(&serde_json::json!({"usedStorage": 1_060_000_000_000u64}));
        assert_eq!((bare.params, bare.bytes), (None, None));
        assert_eq!(bare.stored, Some(1_060_000_000_000));
    }

    #[test]
    fn a_repo_the_api_hides_is_not_public_and_a_failure_is_not_an_answer() {
        let err = |status| {
            Err(crate::hf::ApiError {
                status,
                message: String::new(),
            })
        };
        for status in [401, 403, 404] {
            let w = weights_from(err(Some(status))).unwrap();
            assert!(!w.public, "{status}");
        }
        assert_eq!(weights_from(err(Some(429))), None);
        assert_eq!(weights_from(err(None)), None);
    }

    /// Entries of `models?search=<name>&sort=downloads` as the API answered,
    /// trimmed to the fields read.
    fn found(ids: &[(&str, u64)]) -> serde_json::Value {
        ids.iter()
            .map(|(id, downloads)| serde_json::json!({"id": id, "downloads": downloads}))
            .collect()
    }

    #[test]
    fn a_name_matches_the_repo_under_the_makers_own_organization() {
        let qwen = found(&[
            ("Qwen/Qwen3-8B", 5_301_858),
            ("Qwen/Qwen3-VL-8B-Instruct", 3_181_137),
            ("lmstudio-community/Qwen3.8-27B-MLX-8bit", 1_787_989),
            ("Qwen/Qwen3-8B-Base", 1_133_321),
            ("Qwen/Qwen3-8B-GGUF", 946_405),
        ]);
        // Case and punctuation do not matter; the maker is named by its
        // parent company.
        assert_eq!(
            match_repo("qwen3 8b", "Alibaba", &qwen).as_deref(),
            Some("Qwen/Qwen3-8B")
        );
        assert_eq!(
            match_repo("Qwen3-8B (thinking)", "alibaba", &qwen).as_deref(),
            Some("Qwen/Qwen3-8B")
        );
        let kimi = found(&[
            ("nvidia/Kimi-K2-Thinking-NVFP4", 357_604),
            ("moonshotai/Kimi-K2-Thinking", 55_982),
            ("mlx-community/Kimi-K2-Thinking", 1_590),
        ]);
        assert_eq!(
            match_repo("kimi-k2-thinking", "Moonshot", &kimi).as_deref(),
            Some("moonshotai/Kimi-K2-Thinking")
        );
        let llama = found(&[
            ("meta-llama/Llama-3.2-1B-Instruct", 1_475_555),
            ("unsloth/Llama-3.2-1B-Instruct", 286_950),
        ]);
        assert_eq!(
            match_repo("Llama-3.2-1B-Instruct", "Meta AI", &llama).as_deref(),
            Some("meta-llama/Llama-3.2-1B-Instruct")
        );
    }

    #[test]
    fn a_guess_is_not_a_match() {
        let llama = found(&[
            ("unsloth/Llama-3.2-1B-Instruct", 286_950),
            ("mlx-community/Llama-3.2-1B-Instruct-4bit", 352_118),
            ("bartowski/Llama-3.2-1B-Instruct-GGUF", 309_689),
        ]);
        // The exact name, but a copy under another organization.
        assert_eq!(match_repo("Llama-3.2-1B-Instruct", "Meta", &llama), None);
        // The right organization, another name: Mistral's repo is
        // `Mistral-Small-3.1-24B-Instruct-2503`, the board's is shorter.
        let mistral = found(&[("mistralai/Mistral-Small-3.1-24B-Instruct-2503", 185_361)]);
        assert_eq!(
            match_repo("mistral-small-3.1-2503", "Mistral AI", &mistral),
            None
        );
        // A fine-tune or distill of the model under its maker is another model.
        let distills = found(&[
            ("deepseek-ai/DeepSeek-V3-Distill-Qwen-32B", 704_091),
            ("deepseek-ai/DeepSeek-V3-0324-Qwen3-8B", 409_558),
        ]);
        assert_eq!(match_repo("DeepSeek-V3", "DeepSeek", &distills), None);
        // Without a maker there is nothing to check the owner against; a
        // short or empty name matches nothing.
        let qwen = found(&[("Qwen/Qwen3-8B", 5)]);
        assert_eq!(match_repo("Qwen3-8B", "", &qwen), None);
        assert_eq!(
            match_repo("V3", "DeepSeek", &found(&[("deepseek-ai/V3", 1)])),
            None
        );
        assert_eq!(
            match_repo("Qwen3-8B", "Alibaba", &serde_json::json!({})),
            None
        );
        // The most downloaded of two matches wins.
        let two = found(&[("Qwen/Qwen3-8B", 5), ("Qwen/Qwen3_8B", 9)]);
        assert_eq!(
            match_repo("Qwen3-8B", "Qwen", &two).as_deref(),
            Some("Qwen/Qwen3_8B")
        );
    }

    #[test]
    fn a_found_repo_becomes_the_rows_or_merges_into_the_row_that_has_it() {
        let row = |key: &str, hf: Option<&str>, scores: &[(&str, f64)]| Model {
            key: key.into(),
            hf: hf.map(String::from),
            name: key.into(),
            org: "Alibaba".into(),
            scores: scores.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            ..Default::default()
        };
        let mut models = vec![
            row(
                "qwen/qwen3-8b",
                Some("Qwen/Qwen3-8B"),
                &[("aa_intelligence", 20.0)],
            ),
            row(
                "name:qwen38b",
                None,
                &[("aa_intelligence", 22.0), ("gpqa_diamond", 60.0)],
            ),
            row("name:qwen330ba3b", None, &[("arena_text", 1400.0)]),
            row("name:unmatched", None, &[("arena_text", 1300.0)]),
        ];
        apply_matches(
            &mut models,
            vec![
                (1, Some("Qwen/Qwen3-8B".into())),
                (2, Some("Qwen/Qwen3-30B-A3B".into())),
                (3, None),
            ],
        );
        // The second row was the first one: one row, the better score of each metric.
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].scores["aa_intelligence"], 22.0);
        assert_eq!(models[0].scores["gpqa_diamond"], 60.0);
        assert!(!models[0].matched);
        // The third got a repo, and the size its name states.
        assert_eq!(models[1].hf.as_deref(), Some("Qwen/Qwen3-30B-A3B"));
        assert_eq!(models[1].key, "qwen/qwen3-30b-a3b");
        assert!(models[1].matched);
        assert_eq!(
            (models[1].params_b, models[1].active_b),
            (Some(30.0), Some(3.0))
        );
        assert!(models[2].hf.is_none() && !models[2].matched);
    }

    /// The cache a build before this one wrote has none of the new fields.
    #[test]
    fn an_old_cached_board_still_reads_and_is_rebuilt() {
        let old = r#"{"at": 1, "sources": [], "metrics": [], "models": [
            {"key": "qwen/qwen4-35b-a3b", "hf": "Qwen/Qwen4-35B-A3B", "name": "Qwen4 35B A3B",
             "org": "Qwen", "params_b": 35.0, "active_b": 3.0, "context": 1048576,
             "license": null, "scores": {"aa_intelligence": 25.0}, "serves": true, "fit": null}]}"#;
        let b: Board = serde_json::from_str(old).unwrap();
        assert_eq!(b.version, 0);
        assert!(b.version != VERSION);
        assert_eq!(b.models[0].weights, None);
        assert_eq!(b.models[0].params_b, Some(35.0));
    }

    #[test]
    fn parses_quoted_csv() {
        let rows = csv("a,b,c\n\"x, y\",\"say \"\"hi\"\"\",3\r\n");
        assert_eq!(rows[1], vec!["x, y", "say \"hi\"", "3"]);
    }

    #[test]
    fn joins_names_to_repos_and_keeps_the_best_effort() {
        let mut j = Join::default();
        let or = serde_json::json!({"data": [
            {"is_open_weight": true, "hugging_face_id": "zai-org/GLM-5.4", "name": "Z.ai: GLM 5.4", "id": "z-ai/glm-5.4",
             "context_length": 200000, "benchmarks": {"artificial_analysis": {"intelligence_index": 42}}},
            {"is_open_weight": false, "hugging_face_id": null, "name": "Closed"}
        ]});
        assert_eq!(add_openrouter(&mut j, &or), 1);
        let a = j.find(&["glm-5.4_high"], "");
        let b = j.find(&["GLM-5.4 (Max)"], "");
        assert_eq!(a, b);
        assert_eq!(j.models[a].hf.as_deref(), Some("zai-org/GLM-5.4"));
        assert!(j.models[a].weights.is_none());
        j.score(a, "gpqa_diamond", 70.0);
        j.score(a, "gpqa_diamond", 75.0);
        j.score(a, "gpqa_diamond", 72.0);
        assert_eq!(j.models[a].scores["gpqa_diamond"], 75.0);
        let other = j.find(&["Mistral Small"], "Mistral");
        assert!(j.models[other].hf.is_none());
        assert_eq!(j.find(&["Mistral Small"], "Mistral"), other);
    }

    /// Fetches the live sources: `cargo test -- --ignored live_sources --nocapture`.
    #[tokio::test]
    #[ignore = "network"]
    async fn live_sources() {
        let hub = crate::hf::Hub::new("https://huggingface.co".into(), None);
        let b = build(&hub, None).await;
        for s in &b.sources {
            println!("{}: {} rows {:?}", s.name, s.rows, s.error);
            assert!(s.error.is_none(), "{}: {:?}", s.name, s.error);
        }
        let with_hf = b.models.iter().filter(|m| m.hf.is_some()).count();
        println!("{} models, {} with a repo", b.models.len(), with_hf);
        for k in [
            "aa_intelligence",
            "gpqa_diamond",
            "swe_bench_verified",
            "arena_text",
        ] {
            let mut top: Vec<_> = b
                .models
                .iter()
                .filter_map(|m| {
                    m.scores
                        .get(k)
                        .map(|v| (*v, m.name.as_str(), m.hf.as_deref()))
                })
                .collect();
            top.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!(
                "{k}: {} rows; top {:?}",
                top.len(),
                &top[..top.len().min(5)]
            );
        }
        assert!(with_hf > 50);
    }

    /// How many rows the name search gives a repo and what the verdicts become,
    /// on a 51.5 GB Mac: `cargo test --lib -- --ignored live_resolution
    /// --nocapture`. With `BOARD_VIEW=<file>` the page's JSON is written there.
    #[tokio::test]
    #[ignore = "network"]
    async fn live_resolution() {
        let hub = crate::hf::Hub::new("https://huggingface.co".into(), None);
        let (mut models, _) = fetch().await;
        enrich(&hub, &mut models).await;
        let mach = verdict::Machine {
            mem_total: 51_500_000_000,
            disk_free: Some(25_000_000_000),
            backend: "mlx".into(),
            mesh: None,
            workers: 0,
        };
        let count = |models: &[Model]| {
            let mut c = BTreeMap::<String, usize>::new();
            for m in models {
                *c.entry(format!("{:?}", verdict::verdict(m, &mach).state))
                    .or_default() += 1;
            }
            c
        };
        println!("before: {} rows {:?}", models.len(), count(&models));
        resolve(&hub, &mut models).await;
        enrich(&hub, &mut models).await;
        println!("after: {} rows {:?}", models.len(), count(&models));
        for m in models.iter().filter(|m| m.matched) {
            println!("  {} [{}] -> {}", m.name, m.org, m.hf.as_deref().unwrap());
        }
        let served: Vec<String> = models
            .iter()
            .filter(|m| verdict::verdict(m, &mach).family.is_some())
            .filter_map(|m| m.hf.clone())
            .collect();
        for repo in &served {
            match hub.quants(repo).await {
                Ok(q) => println!("  {repo}: mlx4 {:?} gguf4 {:?}", q.mlx4, q.gguf4),
                Err(e) => println!("  {repo}: {e}"),
            }
        }
        apply_quants(&mut models);
        println!("with quants: {:?}", count(&models));
        let found = models
            .iter()
            .filter(|m| m.weights.as_ref().is_some_and(|w| w.mlx4.is_some()))
            .count();
        println!(
            "{} served rows, {found} with a 4-bit MLX build",
            served.len()
        );
        if let Ok(path) = std::env::var("BOARD_VIEW") {
            let board = Board {
                at: crate::watch::unix_now(),
                version: VERSION,
                sources: vec![],
                metrics: metrics(),
                models,
                incomplete: 0,
            };
            let view = verdict::view(board, mach);
            std::fs::write(path, serde_json::to_vec(&view).unwrap()).unwrap();
        }
    }

    #[test]
    fn a_rebuild_keeps_what_the_last_board_looked_up_for_a_week() {
        let now = 10 * KEEP;
        let weights = |at, public| {
            Some(Weights {
                at,
                public,
                ..Default::default()
            })
        };
        let named = |name: &str, hf: Option<&str>, searched_at| Model {
            key: hf.map_or_else(|| format!("name:{}", norm(name)), str::to_ascii_lowercase),
            hf: hf.map(String::from),
            name: name.into(),
            org: "Alibaba".into(),
            matched: hf.is_some(),
            searched_at,
            ..Default::default()
        };
        let prev = Board {
            at: now - 3600,
            version: VERSION,
            sources: vec![],
            metrics: vec![],
            incomplete: 0,
            models: vec![
                // Found by name an hour ago, its repo looked up too.
                Model {
                    weights: weights(now - 3600, true),
                    ..named("qwen3 8b", Some("Qwen/Qwen3-8B"), now - 3600)
                },
                // Searched, nothing found.
                named("nothing", None, now - 3600),
                // Searched too long ago.
                named("stale", None, now - KEEP - 1),
                // A repo looked up a week ago, one that was refused, and one fresh.
                Model {
                    weights: weights(now - KEEP, true),
                    ..named("old", Some("a/old"), 0)
                },
                Model {
                    weights: weights(now - 60, false),
                    ..named("gated", Some("a/gated"), 0)
                },
                Model {
                    weights: weights(now - 60, true),
                    ..named("new", Some("a/new"), 0)
                },
            ],
        };
        let mut models = vec![
            named("qwen3 8b", None, 0),
            named("nothing", None, 0),
            named("stale", None, 0),
            named("old", Some("a/old"), 0),
            named("gated", Some("a/gated"), 0),
            named("new", Some("a/new"), 0),
        ];
        carry(&mut models, &prev, now);
        assert_eq!(models[0].hf.as_deref(), Some("Qwen/Qwen3-8B"));
        assert!(models[0].matched && models[0].weights.is_some());
        // Searched: not again. Stale or never: again.
        assert_eq!(models[1].searched_at, now - 3600);
        assert_eq!(models[2].searched_at, 0);
        assert!(models[3].weights.is_none(), "older than a week");
        assert!(models[4].weights.is_none(), "refused: asked again");
        assert!(models[5].weights.is_some());
        // A board of another layout teaches nothing.
        let mut again = vec![named("qwen3 8b", None, 0)];
        carry(
            &mut again,
            &Board {
                version: VERSION - 1,
                ..prev
            },
            now,
        );
        assert!(again[0].hf.is_none());
    }

    #[test]
    fn a_board_with_failed_lookups_is_rebuilt_in_minutes_not_a_day() {
        let board = |incomplete, version| Board {
            at: 1_000,
            version,
            sources: vec![],
            metrics: vec![],
            models: vec![],
            incomplete,
        };
        let hour = 3600;
        assert!(fresh(&board(0, VERSION), 1_000 + hour));
        assert!(!fresh(&board(0, VERSION), 1_000 + TTL));
        assert!(fresh(&board(3, VERSION), 1_000 + RETRY - 1));
        assert!(!fresh(&board(3, VERSION), 1_000 + hour));
        // A board of another layout is never good.
        assert!(!fresh(&board(0, VERSION - 1), 1_001));
    }
}
