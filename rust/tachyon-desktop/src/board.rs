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
//! repo; otherwise they make a row of their own without a repo id.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

/// Seconds a cached board stays fresh.
pub const TTL: u64 = 24 * 3600;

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
    pub params_b: Option<f64>,
    pub active_b: Option<f64>,
    pub context: Option<u64>,
    pub license: Option<String>,
    pub scores: BTreeMap<String, f64>,
    /// A Qwen4 MoE repo: tachyon serves its MLX 4-bit quants.
    #[serde(default)]
    pub serves: bool,
    /// `fits`, `budget` or `too_big` at 4-bit on this computer; set per call.
    #[serde(default)]
    pub fit: Option<String>,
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
    pub sources: Vec<Source>,
    pub metrics: Vec<Metric>,
    pub models: Vec<Model>,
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
        let serves = org.eq_ignore_ascii_case("qwen")
            && repo.to_ascii_lowercase().starts_with("qwen4-")
            && active_b.is_some();
        self.models.push(Model {
            key: key.clone(),
            hf: Some(hf.to_string()),
            serves,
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

/// Fetches every source and joins them. A source that fails is reported in
/// `sources` and the rest still make a board.
pub async fn build() -> Board {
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
    let models = j
        .models
        .into_iter()
        .filter(|m| !m.scores.is_empty())
        .collect();
    Board {
        at: crate::watch::unix_now(),
        sources,
        metrics: metrics(),
        models,
    }
}

/// Bytes of a 4-bit MLX quant: 4 bits per weight plus a bf16 scale and bias
/// per group of 64.
pub fn bytes_at_4bit(params_b: f64) -> u64 {
    (params_b * 1e9 * 4.5 / 8.0) as u64
}

/// Sets each model's fit with `backend` on a computer with `mem_total` bytes.
/// Streaming experts from disk is tachyon's, so only the models it serves
/// get `budget`.
pub fn mark_fit(board: &mut Board, backend: &str, mem_total: u64) {
    for m in &mut board.models {
        m.fit = m.params_b.map(|p| {
            let f = crate::catalog::fit(backend, bytes_at_4bit(p), mem_total);
            if f == "budget" && !m.serves {
                "too_big"
            } else {
                f
            }
            .to_string()
        });
    }
}

static BUILDING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn read_cache(path: &std::path::Path) -> Option<Board> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The cached board when it is fresh, else a new one. A rebuild that finds
/// no models keeps the old board and reports the failures in its sources.
pub async fn load(path: &std::path::Path, refresh: bool) -> Board {
    let _one = BUILDING.lock().await;
    let cached = read_cache(path);
    if let Some(b) = &cached
        && !refresh
        && crate::watch::unix_now().saturating_sub(b.at) < TTL
    {
        return b.clone();
    }
    let fresh = build().await;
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
    fn marks_fit_and_what_tachyon_serves() {
        let mut j = Join::default();
        let q = j.add_repo("Qwen/Qwen4-35B-A3B", "Qwen4 35B A3B", &[]);
        let big = j.add_repo("Qwen/Qwen4-397B-A17B", "Qwen4 397B", &[]);
        let dense = j.add_repo("org/Dense-120B", "Dense 120B", &[]);
        assert!(j.models[q].serves && j.models[big].serves && !j.models[dense].serves);
        let mut b = Board {
            at: 0,
            sources: vec![],
            metrics: vec![],
            models: j.models,
        };
        mark_fit(&mut b, "mlx", 48_000_000_000);
        let fit: Vec<_> = b.models.iter().map(|m| m.fit.as_deref()).collect();
        assert_eq!(fit, [Some("fits"), Some("too_big"), Some("too_big")]);
        mark_fit(&mut b, "mlx", 128_000_000_000);
        assert_eq!(b.models[1].fit.as_deref(), Some("budget"));
        assert_eq!(b.models[2].fit.as_deref(), Some("fits"));
        // A 16 GB computer on the cpu backend: the 35B streams from disk.
        mark_fit(&mut b, "cpu", 16_000_000_000);
        let fit: Vec<_> = b.models.iter().map(|m| m.fit.as_deref()).collect();
        assert_eq!(fit, [Some("budget"), Some("too_big"), Some("too_big")]);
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
        assert!(!j.models[a].serves);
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
        let b = build().await;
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
}
