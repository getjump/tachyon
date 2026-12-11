use crate::catalog::MANIFEST;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

const PARALLEL_FILES: usize = 4;
const MAX_ATTEMPTS: u32 = 8;
const FREE_SPACE_MARGIN: u64 = 1 << 30;

#[derive(Clone, Debug, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Deserialize)]
struct TreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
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
            .user_agent(concat!("tachyon-desktop/", env!("CARGO_PKG_VERSION")))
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
                let (size, sha256) = match it.lfs {
                    Some(l) => (if l.size > 0 { l.size } else { it.size }, Some(l.oid)),
                    None => (it.size, None),
                };
                out.push(RemoteFile {
                    path: it.path,
                    size,
                    sha256,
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

#[derive(Default)]
pub struct Downloads {
    jobs: Mutex<BTreeMap<String, Arc<Job>>>,
}

impl Downloads {
    pub fn start(
        &self,
        id: &str,
        repo: &str,
        revision: &str,
        dest: PathBuf,
        hub: Hub,
    ) -> Result<(), String> {
        let mut jobs = self.jobs.lock().unwrap();
        if jobs
            .get(id)
            .is_some_and(|j| matches!(j.phase(), Phase::Listing | Phase::Downloading))
        {
            return Err("already downloading".into());
        }
        let job = Arc::new(Job {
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
        });
        jobs.insert(id.into(), job.clone());
        tauri::async_runtime::spawn(async move {
            let result = run(&job, &hub).await;
            match result {
                Ok(()) => job.set_phase(Phase::Done),
                Err(_) if job.cancelled() => job.set_phase(Phase::Cancelled),
                Err(e) => {
                    *job.error.lock().unwrap() = Some(e);
                    job.set_phase(Phase::Failed);
                }
            }
            job.current.lock().unwrap().clear();
        });
        Ok(())
    }

    pub fn cancel(&self, id: &str) {
        if let Some(j) = self.jobs.lock().unwrap().get(id) {
            j.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn dismiss(&self, id: &str) {
        let mut jobs = self.jobs.lock().unwrap();
        if jobs
            .get(id)
            .is_some_and(|j| !matches!(j.phase(), Phase::Listing | Phase::Downloading))
        {
            jobs.remove(id);
        }
    }

    pub fn is_active(&self, id: &str) -> bool {
        self.jobs
            .lock()
            .unwrap()
            .get(id)
            .is_some_and(|j| matches!(j.phase(), Phase::Listing | Phase::Downloading))
    }

    pub fn views(&self) -> Vec<JobView> {
        self.jobs
            .lock()
            .unwrap()
            .values()
            .map(|j| j.view())
            .collect()
    }

    pub fn cancel_all(&self) {
        for j in self.jobs.lock().unwrap().values() {
            j.cancel.store(true, Ordering::Relaxed);
        }
    }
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

pub fn free_space(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    let probe = probe.canonicalize().ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|d| probe.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

pub fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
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
    std::fs::create_dir_all(&job.dest)
        .map_err(|e| format!("cannot create {}: {e}", job.dest.display()))?;
    let mut manifest = match load_manifest(&job.dest) {
        Some(m) if m.repo != job.repo => {
            return Err(format!(
                "{} already holds {}; pick another folder",
                job.dest.display(),
                m.repo
            ));
        }
        Some(m) => m,
        None => Manifest {
            repo: job.repo.clone(),
            revision: job.revision.clone(),
            ..Default::default()
        },
    };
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
        };
        if manifest.files.get(&f.path) == Some(&record) && file_len(&target) == f.size {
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
    if let Some(free) = free_space(&job.dest) {
        if need + FREE_SPACE_MARGIN > free {
            return Err(format!(
                "needs {} free on the disk of {}, {} available",
                gb(need + FREE_SPACE_MARGIN),
                job.dest.display(),
                gb(free)
            ));
        }
    }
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
        if let Some(expected) = &f.sha256 {
            *job.current.lock().unwrap() = format!("checking {}", f.path);
            let p = part.clone();
            let got = tokio::task::spawn_blocking(move || sha256_file(&p))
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
            if let Some(n) = e.file_name().to_str() {
                if n.ends_with(".part") {
                    names.push(n.trim_end_matches(".part").to_string());
                }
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
}
