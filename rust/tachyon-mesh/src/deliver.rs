//! Layers for a worker that holds no copy of the checkpoint. The head sends
//! the parts of its checkpoint the span it assigns needs; the worker keeps
//! them in a cache under the head's checkpoint fingerprint and loads its
//! stage from there as from a checkpoint of its own.
//!
//! A part is `config` (the head's `config.json`), `other` (every tensor
//! outside the decoder layers except the vision tower, which no stage
//! loads) or `layer.N` (the tensors of decoder layer N). The head builds
//! `other` and each `layer.N` as a safetensors file of those tensors, their
//! bytes as in its shards, so a part is the same bytes on every request and
//! an interrupted one resumes where it stopped. A worker asks only for the
//! parts of the span the head assigned it, and the head sends no others.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::link::Link;
use crate::plan::{gb, layer_of, shard_header, shards};
use crate::wire::Msg;

/// Bytes per [`Msg::Chunk`].
const CHUNK: usize = 8 << 20;
const VISION: &str = "model.vision_tower.";
const INDEX: &str = "model.safetensors.index.json";
/// Touched whenever a head uses a cached checkpoint: the eviction order.
const USED: &str = ".used";

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// The parts a stage holding `span` loads, in the order a worker fetches
/// them.
pub fn parts(span: &Range<usize>) -> Vec<String> {
    let mut v = vec!["config".to_string(), "other".to_string()];
    v.extend(span.clone().map(|i| format!("layer.{i}")));
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Config,
    Other,
    Layer(usize),
}

impl Part {
    /// Only the exact names [`parts`] makes; `layer.07` or a path is none.
    fn parse(name: &str) -> Option<Self> {
        match name {
            "config" => Some(Part::Config),
            "other" => Some(Part::Other),
            _ => {
                let i: usize = name.strip_prefix("layer.")?.parse().ok()?;
                (format!("layer.{i}") == name).then_some(Part::Layer(i))
            }
        }
    }

    /// The file a worker keeps this part in.
    fn file(self) -> String {
        match self {
            Part::Config => "config.json".into(),
            Part::Other => "other.safetensors".into(),
            Part::Layer(i) => format!("layer-{i:04}.safetensors"),
        }
    }
}

/// A head's checkpoint fingerprint names a folder on the worker, so it must
/// be what [`crate::plan::fingerprint`] makes: lowercase hex.
fn check_fingerprint(fp: &str) -> io::Result<()> {
    if (8..=64).contains(&fp.len())
        && fp
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        Ok(())
    } else {
        Err(invalid(format!("checkpoint fingerprint {fp:?} is not hex")))
    }
}

struct Entry {
    file: String,
    dtype: Value,
    shape: Value,
    /// Absolute offset of the tensor's bytes in `file`.
    at: u64,
    len: u64,
}

/// One part as the head sends it: a file as it is, or a safetensors header
/// followed by tensor bytes read from the shards.
enum Layout {
    File(PathBuf),
    Tensors {
        header: Vec<u8>,
        segments: Vec<(String, u64, u64)>,
    },
}

/// The head's checkpoint, as the parts it can send.
pub struct Source {
    dir: PathBuf,
    n_layers: usize,
    meta: Option<Value>,
    tensors: BTreeMap<String, Entry>,
}

impl Source {
    /// Read the shard headers of the checkpoint in `dir` (no tensor data).
    pub fn open(dir: &Path, n_layers: usize) -> Result<Self, tachyon_core::Error> {
        let err = |path: &Path, e: &dyn std::fmt::Display| {
            tachyon_core::Error::Io(format!("{}: {e}", path.display()))
        };
        let mut meta = None;
        let mut tensors = BTreeMap::new();
        for file in shards(dir)? {
            if Path::new(&file).file_name().and_then(|n| n.to_str()) != Some(file.as_str()) {
                return Err(err(
                    dir,
                    &format!("shard {file:?} is not a plain file name"),
                ));
            }
            let path = dir.join(&file);
            let header = shard_header(&path)?;
            let base = 8 + header.len() as u64;
            let v: Value = serde_json::from_slice(&header).map_err(|e| err(&path, &e))?;
            let obj = v
                .as_object()
                .ok_or_else(|| err(&path, &"header is not an object"))?;
            for (name, t) in obj {
                if name == "__metadata__" {
                    meta.get_or_insert_with(|| t.clone());
                    continue;
                }
                let (a, b) = t["data_offsets"]
                    .as_array()
                    .and_then(|a| Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?)))
                    .filter(|(a, b)| a <= b)
                    .ok_or_else(|| err(&path, &format!("{name}: no data_offsets")))?;
                tensors.insert(
                    name.clone(),
                    Entry {
                        file: file.clone(),
                        dtype: t["dtype"].clone(),
                        shape: t["shape"].clone(),
                        at: base + a,
                        len: b - a,
                    },
                );
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            n_layers,
            meta,
            tensors,
        })
    }

    fn layout(&self, part: Part) -> io::Result<Layout> {
        let keep = |name: &str| match part {
            Part::Config => false,
            Part::Other => layer_of(name).is_none() && !name.starts_with(VISION),
            Part::Layer(i) => layer_of(name) == Some(i),
        };
        match part {
            Part::Config => return Ok(Layout::File(self.dir.join("config.json"))),
            Part::Layer(i) if i >= self.n_layers => {
                return Err(invalid(format!("layer {i} is not in 0..{}", self.n_layers)));
            }
            _ => {}
        }
        let mut obj = Map::new();
        if let Some(m) = &self.meta {
            obj.insert("__metadata__".into(), m.clone());
        }
        let mut segments = Vec::new();
        let mut off = 0u64;
        for (name, e) in self.tensors.iter().filter(|(n, _)| keep(n)) {
            obj.insert(
                name.clone(),
                json!({ "dtype": e.dtype, "shape": e.shape, "data_offsets": [off, off + e.len] }),
            );
            segments.push((e.file.clone(), e.at, e.len));
            off += e.len;
        }
        let mut text = serde_json::to_vec(&Value::Object(obj)).map_err(io::Error::other)?;
        while text.len() % 8 != 0 {
            text.push(b' ');
        }
        let mut header = (text.len() as u64).to_le_bytes().to_vec();
        header.extend(text);
        Ok(Layout::Tensors { header, segments })
    }

    fn size(&self, part: Part) -> io::Result<u64> {
        Ok(match self.layout(part)? {
            Layout::File(p) => fs::metadata(p)?.len(),
            Layout::Tensors { header, segments } => {
                header.len() as u64 + segments.iter().map(|s| s.2).sum::<u64>()
            }
        })
    }

    /// Pass the part's bytes from `from` on to `out` in pieces of at most
    /// [`CHUNK`]; return the SHA-256 of the whole part.
    fn write(
        &self,
        part: Part,
        from: u64,
        out: &mut dyn FnMut(Vec<u8>) -> io::Result<()>,
    ) -> io::Result<Vec<u8>> {
        let mut feed = Feed {
            from,
            pos: 0,
            hash: Sha256::new(),
            buf: Vec::with_capacity(CHUNK),
            out,
        };
        let mut piece = vec![0u8; CHUNK];
        let mut copy = |feed: &mut Feed, path: &Path, at: u64, len: u64| -> io::Result<()> {
            let mut f = File::open(path)?;
            f.seek(SeekFrom::Start(at))?;
            let mut left = len;
            while left > 0 {
                let n = left.min(CHUNK as u64) as usize;
                f.read_exact(&mut piece[..n])?;
                feed.take(&piece[..n])?;
                left -= n as u64;
            }
            Ok(())
        };
        match self.layout(part)? {
            Layout::File(path) => {
                let len = fs::metadata(&path)?.len();
                copy(&mut feed, &path, 0, len)?;
            }
            Layout::Tensors { header, segments } => {
                feed.take(&header)?;
                for (file, at, len) in segments {
                    copy(&mut feed, &self.dir.join(file), at, len)?;
                }
            }
        }
        if from > feed.pos {
            return Err(invalid(format!(
                "byte {from} is past the end ({})",
                feed.pos
            )));
        }
        feed.flush()?;
        Ok(feed.hash.finalize().to_vec())
    }

    /// Answer a worker's [`Msg::SizeOf`] or [`Msg::Fetch`] for the span the
    /// head assigned it. A part outside the span is refused and ends the
    /// link.
    pub fn answer(
        &self,
        link: &mut Link,
        msg: Msg,
        span: &Range<usize>,
        sent: &mut Progress,
    ) -> io::Result<()> {
        let allowed = |name: &str| {
            Part::parse(name).filter(|p| match p {
                Part::Layer(i) => span.contains(i),
                _ => true,
            })
        };
        let peer = link.peer;
        let refuse = |link: &mut Link, name: &str| {
            let why = format!(
                "part {name:?} is not one of layers {}..{}",
                span.start, span.end
            );
            let _ = link.send(&Msg::Error(why.clone()));
            invalid(format!("worker {peer} asked for {why}"))
        };
        match msg {
            Msg::SizeOf(names) => {
                let mut sizes = Vec::with_capacity(names.len());
                for name in &names {
                    let Some(part) = allowed(name) else {
                        return Err(refuse(link, name));
                    };
                    match self.size(part) {
                        Ok(n) => sizes.push(n),
                        Err(e) => {
                            let _ = link.send(&Msg::Error(format!("part {name}: {e}")));
                            return Err(e);
                        }
                    }
                }
                if names.iter().all(|n| n == "config") {
                    sent.start(0);
                } else {
                    sent.start(sizes.iter().sum());
                    eprintln!(
                        "mesh: sending layers {}..{} to worker {peer}: {:.1} GB",
                        span.start,
                        span.end,
                        gb(sent.total)
                    );
                }
                link.send(&Msg::Sizes(sizes))
            }
            Msg::Fetch { part: name, from } => {
                let Some(part) = allowed(&name) else {
                    return Err(refuse(link, &name));
                };
                sent.done += from;
                let sum = self.write(part, from, &mut |bytes| {
                    let n = bytes.len() as u64;
                    link.send(&Msg::Chunk(bytes))?;
                    if let Some(done) = sent.add(n) {
                        eprintln!(
                            "mesh: worker {peer} has {:.1} of {:.1} GB",
                            gb(done),
                            gb(sent.total)
                        );
                    }
                    Ok(())
                });
                match sum {
                    Ok(sum) => link.send(&Msg::Sum(sum)),
                    Err(e) => {
                        let _ = link.send(&Msg::Error(format!("part {name}: {e}")));
                        Err(e)
                    }
                }
            }
            other => Err(invalid(format!("not a part request: {}", other.name()))),
        }
    }
}

struct Feed<'a> {
    from: u64,
    pos: u64,
    hash: Sha256,
    buf: Vec<u8>,
    out: &'a mut dyn FnMut(Vec<u8>) -> io::Result<()>,
}

impl Feed<'_> {
    fn take(&mut self, data: &[u8]) -> io::Result<()> {
        self.hash.update(data);
        let start = self.pos;
        self.pos += data.len() as u64;
        if self.pos <= self.from {
            return Ok(());
        }
        let mut data = &data[self.from.saturating_sub(start) as usize..];
        while !data.is_empty() {
            let n = (CHUNK - self.buf.len()).min(data.len());
            self.buf.extend_from_slice(&data[..n]);
            data = &data[n..];
            if self.buf.len() == CHUNK {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let full = std::mem::replace(&mut self.buf, Vec::with_capacity(CHUNK));
        (self.out)(full)
    }
}

/// Bytes sent or received for one span, reported at every tenth.
#[derive(Default)]
pub struct Progress {
    total: u64,
    done: u64,
    reported: u64,
    started: Option<Instant>,
}

impl Progress {
    fn start(&mut self, total: u64) {
        *self = Self {
            total,
            started: Some(Instant::now()),
            ..Self::default()
        };
    }

    /// Count `n` more bytes; the new total when it crosses a tenth.
    fn add(&mut self, n: u64) -> Option<u64> {
        self.done += n;
        let tenth = (self.total / 10).max(1);
        (self.done / tenth > self.reported / tenth || self.done >= self.total)
            .then(|| {
                self.reported = self.done;
                self.done
            })
            .filter(|_| self.total > 0)
    }

    fn seconds(&self) -> f64 {
        self.started.map_or(0.0, |t| t.elapsed().as_secs_f64())
    }
}

/// The worker's store of parts, one folder per head checkpoint.
pub struct Cache {
    root: PathBuf,
    cap: u64,
}

fn tree_bytes(path: &Path) -> u64 {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => fs::read_dir(path)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| tree_bytes(&e.path()))
                    .sum()
            })
            .unwrap_or(0),
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

fn used_at(dir: &Path) -> SystemTime {
    fs::metadata(dir.join(USED))
        .or_else(|_| fs::metadata(dir))
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn sha256_file(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(h.finalize().to_vec());
        }
        h.update(&buf[..n]);
    }
}

impl Cache {
    /// A cache in `root` holding at most `cap` bytes.
    pub fn new(root: PathBuf, cap: u64) -> io::Result<Self> {
        fs::create_dir_all(&root)?;
        Ok(Self { root, cap })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    /// Have every part `span` needs from the head's checkpoint
    /// `fingerprint`, fetching the missing ones over `link`; return the
    /// folder to load the stage from and the model's layer count. The
    /// config comes first, so that a span past the model's layers is refused
    /// before anything else.
    pub fn fill(
        &self,
        link: &mut Link,
        fingerprint: &str,
        span: &Range<usize>,
        peer: &str,
    ) -> io::Result<(PathBuf, usize)> {
        check_fingerprint(fingerprint)?;
        let dir = self.root.join(fingerprint);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join(USED), b"")?;
        let config = dir.join(Part::Config.file());
        if !config.is_file() {
            self.receive(link, &dir, &["config".to_string()], span, None)?;
        }
        let n_layers = match layer_count(&config) {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_file(&config);
                return Err(e);
            }
        };
        if span.end > n_layers {
            return Err(invalid(format!(
                "layers {}..{} do not exist; the head's model has {n_layers}",
                span.start, span.end
            )));
        }
        let missing: Vec<String> = parts(span)
            .into_iter()
            .filter(|p| Part::parse(p).is_some_and(|p| !dir.join(p.file()).is_file()))
            .collect();
        if !missing.is_empty() {
            self.receive(link, &dir, &missing, span, Some(peer))?;
        }
        let files: Vec<String> = parts(span)
            .iter()
            .filter_map(|p| Part::parse(p))
            .filter(|p| *p != Part::Config)
            .map(Part::file)
            .collect();
        write_index(&dir, &files)?;
        Ok((dir, n_layers))
    }

    /// Fetch `missing` into `dir`, after making room for them; `report`
    /// names the head in the progress lines, `None` prints none.
    fn receive(
        &self,
        link: &mut Link,
        dir: &Path,
        missing: &[String],
        span: &Range<usize>,
        report: Option<&str>,
    ) -> io::Result<()> {
        link.send(&Msg::SizeOf(missing.to_vec()))?;
        let sizes = match link.recv()? {
            Msg::Sizes(s) if s.len() == missing.len() => s,
            Msg::Error(e) => return Err(io::Error::other(format!("head: {e}"))),
            other => return Err(invalid(format!("head answered {}", other.name()))),
        };
        let total = sizes
            .iter()
            .try_fold(0u64, |a, &s| a.checked_add(s))
            .ok_or_else(|| invalid("the head's part sizes overflow".to_string()))?;
        let partial: u64 = missing
            .iter()
            .zip(&sizes)
            .map(|(p, &size)| {
                let f = Part::parse(p).expect("made by parts()").file();
                fs::metadata(dir.join(format!("{f}.part")))
                    .map_or(0, |m| m.len())
                    .min(size)
            })
            .sum();
        let keep: BTreeSet<String> = parts(span)
            .iter()
            .filter_map(|p| Part::parse(p))
            .flat_map(|p| [p.file(), format!("{}.part", p.file())])
            .chain([INDEX.to_string(), USED.to_string()])
            .collect();
        let fingerprint = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        self.make_room(fingerprint, &keep, total - partial, span)?;
        if let Some(peer) = report {
            eprintln!(
                "mesh worker: receiving layers {}..{} from {peer}: {:.1} GB",
                span.start,
                span.end,
                gb(total)
            );
        }
        let mut got = Progress::default();
        got.start(total);
        got.add(partial);
        for (name, &size) in missing.iter().zip(&sizes) {
            fetch(link, dir, name, size, &mut got, report.is_some())?;
        }
        if let Some(peer) = report {
            eprintln!(
                "mesh worker: received layers {}..{} from {peer} in {:.1} s",
                span.start,
                span.end,
                got.seconds()
            );
        }
        Ok(())
    }

    /// The checkpoints this cache holds: folders named by a fingerprint that
    /// carry the [`USED`] marker. Anything else under the root is not the
    /// cache's, so it is neither counted against the cap nor dropped.
    fn entries(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.root)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| check_fingerprint(n).is_ok())
                            && fs::symlink_metadata(p).is_ok_and(|m| m.is_dir())
                            && p.join(USED).is_file()
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Drop cached checkpoints of other heads, least recently used first,
    /// then this checkpoint's parts outside `keep`, until `need` more bytes
    /// fit under the cap.
    fn make_room(
        &self,
        fingerprint: &str,
        keep: &BTreeSet<String>,
        need: u64,
        span: &Range<usize>,
    ) -> io::Result<()> {
        let fits = |used: u64| used.checked_add(need).is_some_and(|t| t <= self.cap);
        let entries = self.entries();
        let mut used: u64 = entries.iter().map(|p| tree_bytes(p)).sum();
        if fits(used) {
            return Ok(());
        }
        let mut others: Vec<(SystemTime, PathBuf)> = entries
            .into_iter()
            .filter(|p| p.file_name().and_then(|n| n.to_str()) != Some(fingerprint))
            .map(|p| (used_at(&p), p))
            .collect();
        others.sort();
        for (_, dir) in others {
            if fits(used) {
                break;
            }
            used = used.saturating_sub(tree_bytes(&dir));
            fs::remove_dir_all(&dir)?;
            eprintln!(
                "mesh worker: dropped the cached layers of checkpoint {} to make room",
                dir.file_name().and_then(|n| n.to_str()).unwrap_or("?")
            );
        }
        let own = self.root.join(fingerprint);
        let mut spare: Vec<(SystemTime, PathBuf)> = fs::read_dir(&own)?
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_str().is_none_or(|n| !keep.contains(n)))
            .map(|e| {
                let t = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                (t, e.path())
            })
            .collect();
        spare.sort();
        for (_, file) in spare {
            if fits(used) {
                break;
            }
            used = used.saturating_sub(tree_bytes(&file));
            fs::remove_file(&file)?;
        }
        if !fits(used) {
            return Err(io::Error::other(format!(
                "layers {}..{} need {:.1} GB more than the cache limit of {:.1} GB allows",
                span.start,
                span.end,
                gb(used.saturating_add(need).saturating_sub(self.cap)),
                gb(self.cap)
            )));
        }
        Ok(())
    }
}

/// Fetch one part into `<file>.part`, resuming what an earlier attempt left,
/// check its checksum and move it into place.
fn fetch(
    link: &mut Link,
    dir: &Path,
    name: &str,
    size: u64,
    got: &mut Progress,
    report: bool,
) -> io::Result<()> {
    let file = Part::parse(name).expect("made by parts()").file();
    let tmp = dir.join(format!("{file}.part"));
    let mut from = fs::metadata(&tmp).map_or(0, |m| m.len());
    if from > size {
        fs::remove_file(&tmp)?;
        from = 0;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(&tmp)?;
    link.send(&Msg::Fetch {
        part: name.to_string(),
        from,
    })?;
    let mut at = from;
    while at < size {
        match link.recv()? {
            Msg::Chunk(bytes) => {
                let n = bytes.len() as u64;
                if at.checked_add(n).is_none_or(|end| end > size) {
                    return Err(invalid(format!(
                        "the head sent part {name} past its {size} bytes"
                    )));
                }
                f.write_all(&bytes)?;
                at += n;
                if let (Some(done), true) = (got.add(n), report) {
                    eprintln!(
                        "mesh worker: received {:.1} of {:.1} GB",
                        gb(done),
                        gb(got.total)
                    );
                }
            }
            Msg::Error(e) => return Err(io::Error::other(format!("head: {e}"))),
            other => {
                return Err(invalid(format!(
                    "head sent {} inside part {name}",
                    other.name()
                )));
            }
        }
    }
    let sum = match link.recv()? {
        Msg::Sum(s) => s,
        Msg::Error(e) => return Err(io::Error::other(format!("head: {e}"))),
        other => {
            return Err(invalid(format!(
                "head sent {} after part {name}",
                other.name()
            )));
        }
    };
    f.sync_all()?;
    drop(f);
    if sha256_file(&tmp)? != sum {
        fs::remove_file(&tmp)?;
        return Err(invalid(format!(
            "part {name} arrived damaged; the next head sends it again"
        )));
    }
    fs::rename(&tmp, dir.join(file))
}

/// `num_hidden_layers` of a `config.json`, from `text_config` when the model
/// has one.
fn layer_count(config: &Path) -> io::Result<usize> {
    let v: Value = serde_json::from_slice(&fs::read(config)?)
        .map_err(|e| invalid(format!("the head's config.json: {e}")))?;
    v.get("text_config")
        .unwrap_or(&v)
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .ok_or_else(|| invalid("the head's config.json has no num_hidden_layers".into()))
}

/// The weight index of `files` in `dir`, as a checkpoint's: the loader
/// sees the span's parts only, not the other layers the cache keeps.
fn write_index(dir: &Path, files: &[String]) -> io::Result<()> {
    let mut map = Map::new();
    for file in files {
        let header = shard_header(&dir.join(&file)).map_err(|e| invalid(e.to_string()))?;
        let v: Value =
            serde_json::from_slice(&header).map_err(|e| invalid(format!("{file}: {e}")))?;
        for name in v.as_object().into_iter().flat_map(|o| o.keys()) {
            if name != "__metadata__" {
                map.insert(name.clone(), Value::String(file.to_string()));
            }
        }
    }
    let text = serde_json::to_vec_pretty(&json!({ "metadata": {}, "weight_map": map }))
        .map_err(io::Error::other)?;
    let tmp = dir.join(format!("{INDEX}.tmp"));
    fs::write(&tmp, text)?;
    fs::rename(&tmp, dir.join(INDEX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tachyon-deliver-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// A safetensors file of `tensors` (name, bytes), all u8 vectors.
    fn shard(path: &Path, tensors: &[(&str, Vec<u8>)]) {
        let mut obj = Map::new();
        obj.insert("__metadata__".into(), json!({ "format": "mlx" }));
        let mut off = 0;
        for (name, b) in tensors {
            obj.insert(
                name.to_string(),
                json!({ "dtype": "U8", "shape": [b.len()], "data_offsets": [off, off + b.len()] }),
            );
            off += b.len();
        }
        let text = serde_json::to_vec(&Value::Object(obj)).unwrap();
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend(text);
        for (_, b) in tensors {
            out.extend(b);
        }
        fs::write(path, out).unwrap();
    }

    /// Three layers over two shards, an embedding, a head and a vision tower.
    fn checkpoint(dir: &Path) {
        fs::write(dir.join("config.json"), br#"{"num_hidden_layers": 3}"#).unwrap();
        let a = [
            ("model.embed_tokens.weight", vec![1u8; 10]),
            ("model.layers.0.w", vec![2; 7]),
            ("model.layers.1.w", vec![3; 5]),
            ("model.vision_tower.blocks.0.w", vec![4; 9]),
        ];
        let b = [
            ("model.layers.1.v", vec![5u8; 4]),
            ("model.layers.2.w", vec![6; 3]),
            ("lm_head.weight", vec![7; 6]),
        ];
        shard(&dir.join("model-1.safetensors"), &a);
        shard(&dir.join("model-2.safetensors"), &b);
        let mut map = Map::new();
        for (n, _) in &a {
            map.insert(n.to_string(), json!("model-1.safetensors"));
        }
        for (n, _) in &b {
            map.insert(n.to_string(), json!("model-2.safetensors"));
        }
        fs::write(
            dir.join(INDEX),
            serde_json::to_vec(&json!({ "weight_map": map })).unwrap(),
        )
        .unwrap();
    }

    fn bytes_of(src: &Source, part: Part, from: u64) -> (Vec<u8>, Vec<u8>) {
        let mut out = Vec::new();
        let sum = src
            .write(part, from, &mut |b| {
                out.extend(b);
                Ok(())
            })
            .unwrap();
        (out, sum)
    }

    /// Tensor name -> bytes of a safetensors file in memory.
    fn tensors_of(file: &[u8]) -> BTreeMap<String, Vec<u8>> {
        let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        assert_eq!(n % 8, 0, "the header is padded to 8 bytes");
        let v: Value = serde_json::from_slice(&file[8..8 + n]).unwrap();
        let data = &file[8 + n..];
        let mut end = 0;
        let mut out = BTreeMap::new();
        for (name, t) in v.as_object().unwrap() {
            if name == "__metadata__" {
                assert_eq!(t, &json!({ "format": "mlx" }));
                continue;
            }
            let a = t["data_offsets"][0].as_u64().unwrap() as usize;
            let b = t["data_offsets"][1].as_u64().unwrap() as usize;
            end = end.max(b);
            out.insert(name.clone(), data[a..b].to_vec());
        }
        assert_eq!(end, data.len(), "the data has no gap and no tail");
        out
    }

    #[test]
    fn part_names_are_exact() {
        assert_eq!(Part::parse("layer.3"), Some(Part::Layer(3)));
        assert_eq!(Part::parse("other"), Some(Part::Other));
        for bad in [
            "layer.03",
            "layer.+3",
            "layer.-1",
            "layer.",
            "../config",
            "layer.3/x",
            "Config",
        ] {
            assert_eq!(Part::parse(bad), None, "{bad}");
        }
        assert_eq!(Part::Layer(12).file(), "layer-0012.safetensors");
        assert_eq!(parts(&(2..4)), ["config", "other", "layer.2", "layer.3"]);
        for bad in ["../x", "ABCDEF0123456789", "abc", "0123456789abcdef/..", ""] {
            assert!(check_fingerprint(bad).is_err(), "{bad}");
        }
        check_fingerprint("0123456789abcdef").unwrap();
    }

    #[test]
    fn a_part_holds_its_tensors_byte_for_byte_and_resumes() {
        let dir = scratch("src");
        checkpoint(&dir);
        let src = Source::open(&dir, 3).unwrap();

        let (layer1, sum) = bytes_of(&src, Part::Layer(1), 0);
        let t = tensors_of(&layer1);
        assert_eq!(
            t.keys().collect::<Vec<_>>(),
            ["model.layers.1.v", "model.layers.1.w"]
        );
        assert_eq!(t["model.layers.1.w"], vec![3; 5]);
        assert_eq!(t["model.layers.1.v"], vec![5; 4]);
        assert_eq!(sum, Sha256::digest(&layer1).to_vec());
        assert_eq!(src.size(Part::Layer(1)).unwrap(), layer1.len() as u64);

        let (other, _) = bytes_of(&src, Part::Other, 0);
        let t = tensors_of(&other);
        assert_eq!(
            t.keys().collect::<Vec<_>>(),
            ["lm_head.weight", "model.embed_tokens.weight"]
        );

        let (config, _) = bytes_of(&src, Part::Config, 0);
        assert_eq!(config, fs::read(dir.join("config.json")).unwrap());

        let (tail, sum2) = bytes_of(&src, Part::Layer(1), 17);
        assert_eq!(tail, layer1[17..]);
        assert_eq!(sum2, sum, "the checksum covers the whole part");
        assert!(
            src.write(Part::Layer(1), layer1.len() as u64 + 1, &mut |_| Ok(()))
                .is_err()
        );
        assert!(src.layout(Part::Layer(3)).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_full_cache_drops_other_checkpoints_least_recently_used_first() {
        let root = scratch("cache");
        let put = |fp: &str, file: &str, n: usize| {
            fs::create_dir_all(root.join(fp)).unwrap();
            fs::write(root.join(fp).join(file), vec![0u8; n]).unwrap();
            fs::write(root.join(fp).join(USED), b"").unwrap();
        };
        fs::create_dir_all(root.join("photos")).unwrap();
        fs::write(root.join("photos/a.jpg"), vec![0u8; 500]).unwrap();
        fs::create_dir_all(root.join("dddddddd")).unwrap();
        fs::write(root.join("dddddddd/layer-0000.safetensors"), vec![0u8; 500]).unwrap();
        put("aaaaaaaa", "layer-0000.safetensors", 100);
        std::thread::sleep(std::time::Duration::from_millis(20));
        put("bbbbbbbb", "layer-0000.safetensors", 100);
        put("cccccccc", "layer-0001.safetensors", 50);
        put("cccccccc", "layer-0009.safetensors", 50);
        let cache = Cache::new(root.clone(), 350).unwrap();
        let keep: BTreeSet<String> =
            ["layer-0001.safetensors".to_string(), USED.to_string()].into();

        cache.make_room("cccccccc", &keep, 50, &(1..2)).unwrap();
        assert!(
            root.join("aaaaaaaa").exists(),
            "350 bytes fit without dropping, and what is not the cache's is not counted"
        );

        cache.make_room("cccccccc", &keep, 120, &(1..2)).unwrap();
        assert!(
            !root.join("aaaaaaaa").exists(),
            "the older checkpoint goes first"
        );
        assert!(root.join("bbbbbbbb").exists());

        cache.make_room("cccccccc", &keep, 290, &(1..2)).unwrap();
        assert!(!root.join("bbbbbbbb").exists());
        assert!(
            !root.join("cccccccc/layer-0009.safetensors").exists(),
            "a layer outside the span goes last"
        );
        assert!(root.join("cccccccc/layer-0001.safetensors").exists());

        let e = cache
            .make_room("cccccccc", &keep, 310, &(1..2))
            .unwrap_err();
        assert!(e.to_string().contains("cache limit"), "{e}");
        let e = cache
            .make_room("cccccccc", &keep, u64::MAX, &(1..2))
            .unwrap_err();
        assert!(e.to_string().contains("cache limit"), "{e}");
        assert!(
            root.join("photos/a.jpg").exists() && root.join("dddddddd").exists(),
            "a folder without the cache's marker is never dropped"
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_head_sends_only_the_span_it_assigned() {
        use std::net::TcpListener;
        use std::time::Duration;

        let dir = scratch("span");
        checkpoint(&dir);
        let src = Source::open(&dir, 3).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let worker = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let info = crate::wire::WorkerInfo {
                backend: "test".into(),
                host: "here".into(),
                fingerprint: String::new(),
                n_layers: 0,
                span: None,
                mem_bytes: 0,
                cache: true,
            };
            let (mut link, _, _) =
                Link::accept(stream, b"t", &info, Duration::from_secs(5)).unwrap();
            link.send(&Msg::SizeOf(vec!["layer.1".into()])).unwrap();
            let first = link.recv().unwrap();
            link.send(&Msg::SizeOf(vec!["layer.0".into()])).unwrap();
            (first, link.recv().unwrap())
        });
        let pending = Link::connect(&addr, b"t", Duration::from_secs(5)).unwrap();
        let mut link = pending.assign("0123456789abcdef", (1, 2)).unwrap();
        let mut sent = Progress::default();
        for _ in 0..2 {
            let msg = link.recv().unwrap();
            if let Err(e) = src.answer(&mut link, msg, &(1..2), &mut sent) {
                assert!(
                    e.to_string()
                        .contains("\"layer.0\" is not one of layers 1..2"),
                    "{e}"
                );
            }
        }
        let (first, second) = worker.join().unwrap();
        assert_eq!(first, Msg::Sizes(vec![src.size(Part::Layer(1)).unwrap()]));
        assert!(matches!(second, Msg::Error(e) if e.contains("not one of layers 1..2")));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_index_lists_the_span_parts_only() {
        let dir = scratch("index");
        checkpoint(&dir);
        let src = Source::open(&dir, 3).unwrap();
        let out = scratch("index-out");
        for part in [Part::Other, Part::Layer(1), Part::Layer(2)] {
            fs::write(out.join(part.file()), bytes_of(&src, part, 0).0).unwrap();
        }
        let files = [Part::Other.file(), Part::Layer(2).file()];
        write_index(&out, &files).unwrap();
        let v: Value = serde_json::from_slice(&fs::read(out.join(INDEX)).unwrap()).unwrap();
        let map = v["weight_map"].as_object().unwrap();
        assert_eq!(
            map.keys().collect::<Vec<_>>(),
            [
                "lm_head.weight",
                "model.embed_tokens.weight",
                "model.layers.2.w"
            ]
        );
        assert_eq!(map["model.layers.2.w"], "layer-0002.safetensors");
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_dir_all(&out).unwrap();
    }
}
