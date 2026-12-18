//! Prefix snapshots on SSD, so the first turn after a restart loads a cache
//! instead of re-prefilling it.
//!
//! One file per snapshot, `<key>.pfx` in the store directory (default
//! `~/.cache/tachyon/prefix`, `TACHYON_PREFIX_DISK_DIR`):
//!
//! ```text
//! "TCHYPFX\0"  u32 FORMAT_VERSION  u64 identity  u64 n_tokens  u32 tokens[n]
//! u64 n_splits  u32 splits[m]  zero pad to 16 KiB  <CacheImage>
//! u64 checksum(everything above)
//! ```
//!
//! The image starts on a [`DATA_ALIGN`] (16 KiB) boundary and keeps every
//! tensor's data on one too (format 4, which also carries int8 KV images), so a restore maps the file and hands
//! each tensor to MLX as a no-copy view of its pages: only the headers are
//! parsed on the CPU and the checksum is the one pass over the data. Files of format 2 and older, whose tensors sit at
//! arbitrary offsets, are refused like any other version mismatch (their keys
//! also differ, since the format is part of the identity) and age out of the
//! store. A mapping that cannot be served in place falls back to reading the
//! file into host memory, with one stderr line saying why.
//!
//! The key hashes the model identity (checkpoint dir, config, ablation, the
//! numerics-relevant knobs, chunk size, MLX release, GPU architecture, a
//! build-time hash of the model/kernel/bridge sources, format and numerics
//! revision), the
//! token ids and the chunk plan's split points below the snapshot end (see
//! [`crate::prefill::ChunkPlan::continues`]), so a prompt finds its longest
//! stored prefix by hashing its own plan boundaries and listing the
//! directory: no index file to keep consistent. A file is never trusted:
//! magic, version, identity, the token ids, the split points and the checksum
//! are verified before any array is built, and a file that fails is deleted.
//!
//! MLX arrays stay on the MLX thread: [`CacheImage`] is the host copy handed
//! to the writer thread, which writes `.tmp-*`, renames it into place and
//! evicts the least recently used files (mtime, refreshed on a restore) past
//! the size budget. A published file is never written again (eviction and
//! rejection only unlink it), which is what makes the shared read-only
//! mapping of a restore safe: a truncated mapped file would fault (SIGBUS).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use tachyon_mlx::MappedFile;
use tachyon_model::qwen4::cache::{CacheImage, DATA_ALIGN, pad_to_align};
use tachyon_model::qwen4::{Cache, Qwen4Config};

use crate::prefill::ChunkPlan;

/// File layout version (2: the split points after the tokens; 3: the image
/// and every tensor's data on 16 KiB boundaries, for mapped restores; 4: the
/// KV image mode byte and int8 KV fields).
pub const FORMAT_VERSION: u32 = 4;
/// Bump when a change makes a cache computed by an older build differ in bits
/// from a fresh prefill (kernels, chunking, numerics defaults).
/// 2: default chunk 1024 and chunk plans with split points.
pub const NUMERICS_REV: u32 = 2;

const MAGIC: &[u8; 8] = b"TCHYPFX\0";
const EXT: &str = "pfx";
const TMP_PREFIX: &str = ".tmp-";
const IO_BUF: usize = 8 << 20;
const MAX_TOKENS: u64 = 1 << 26;

/// Knobs that change the bits of a prefill (kernel choice, reduction order,
/// device); their values are part of the identity. Every variable the model
/// and MLX crates read is either here or in `NOT_NUMERICS_ENV` of the tests,
/// which fail on an unclassified one.
const NUMERICS_ENV: &[&str] = &[
    "TACHYON_QSA",
    "TACHYON_DENSE_LONG",
    "TACHYON_FUSED",
    "TACHYON_KV_BITS",
    "TACHYON_PLE_HOST",
    "TACHYON_VERIFY_EXACT",
    "TACHYON_ROWS_PAD",
    "TACHYON_DEVICE",
    "TACHYON_PREFILL_CHUNK",
    "TACHYON_PREFIX_DISK_SALT",
];

/// A fast non-cryptographic 64-bit checksum: four multiply lanes over 32-byte
/// blocks. It catches truncation and bit rot, nothing adversarial.
#[derive(Clone)]
pub struct Checksum {
    lanes: [u64; 4],
    buf: [u8; 32],
    filled: usize,
    total: u64,
}

const P1: u64 = 0x9E37_79B9_7F4A_7C15;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

impl Default for Checksum {
    fn default() -> Self {
        Self {
            lanes: [P1, P2, P1 ^ P2, P1.rotate_left(17)],
            buf: [0; 32],
            filled: 0,
            total: 0,
        }
    }
}

impl Checksum {
    fn absorb(&mut self, block: &[u8]) {
        for (i, lane) in self.lanes.iter_mut().enumerate() {
            let w = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
            *lane = (*lane ^ w)
                .wrapping_mul(P1)
                .rotate_left(29)
                .wrapping_mul(P2);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.filled > 0 {
            let take = (32 - self.filled).min(data.len());
            self.buf[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled < 32 {
                return;
            }
            let block = self.buf;
            self.absorb(&block);
            self.filled = 0;
        }
        while data.len() >= 32 {
            self.absorb(&data[..32]);
            data = &data[32..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.filled = data.len();
    }

    pub fn finish(&self) -> u64 {
        let mut s = self.clone();
        let tail = s.buf[..s.filled].to_vec();
        for b in tail {
            s.lanes[0] = (s.lanes[0] ^ b as u64).wrapping_mul(P1).rotate_left(11);
        }
        let mut h = s.total.wrapping_mul(P2);
        for lane in s.lanes {
            h = (h ^ lane).wrapping_mul(P1).rotate_left(31);
        }
        mix(h)
    }
}

struct HashWrite<W> {
    inner: W,
    sum: Checksum,
}

impl<W: Write> Write for HashWrite<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.sum.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashRead<R> {
    inner: R,
    sum: Checksum,
    /// Time spent in the checksum (for the restore line).
    spent: Duration,
}

impl<R: Read> Read for HashRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        let t = Instant::now();
        self.sum.update(&buf[..n]);
        self.spent += t.elapsed();
        Ok(n)
    }
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x ^ (x >> 32)
}

/// Hash of a byte string with [`Checksum`].
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut c = Checksum::default();
    c.update(bytes);
    c.finish()
}

/// The hash of a file's content, streamed; `None` when it cannot be read.
pub fn hash_file(path: &Path) -> Option<u64> {
    let mut f = File::open(path).ok()?;
    let mut c = Checksum::default();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            return Some(c.finish());
        }
        c.update(&buf[..n]);
    }
}

fn splits_hash(splits: &[usize]) -> u64 {
    let mut h = mix(P2 ^ splits.len() as u64);
    for s in splits {
        h = mix(h ^ (*s as u64).wrapping_add(P2));
    }
    h
}

fn finish_key(state: u64, len: usize, splits: &[usize]) -> u64 {
    mix(mix(state ^ len as u64) ^ splits_hash(splits))
}

/// Keys of the prefixes of `tokens` that end on a boundary of `plan`, up to
/// `max_len` (inclusive), one pass: `(len, key)` in increasing length.
pub fn plan_keys(
    identity: u64,
    tokens: &[u32],
    plan: &ChunkPlan,
    max_len: usize,
) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    let mut s = mix(identity ^ 0x5EED);
    let end = max_len.min(tokens.len());
    let mut i = 0;
    for p in plan.boundaries() {
        if p > end {
            break;
        }
        for t in &tokens[i..p] {
            s = mix(s ^ (*t as u64).wrapping_add(P1));
        }
        i = p;
        out.push((p, finish_key(s, p, plan.splits_below(p))));
    }
    out
}

/// The key of exactly `tokens`, computed under the split points `splits`
/// (those below its end).
pub fn key_of(identity: u64, tokens: &[u32], splits: &[usize]) -> u64 {
    let mut s = mix(identity ^ 0x5EED);
    for t in tokens {
        s = mix(s ^ (*t as u64).wrapping_add(P1));
    }
    finish_key(s, tokens.len(), splits)
}

/// Free bytes on the filesystem holding `dir`; `u64::MAX` when unknown.
fn free_bytes(dir: &Path) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
            return u64::MAX;
        };
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is NUL-terminated and `st` is a writable statvfs.
        if unsafe { libc::statvfs(path.as_ptr(), &mut st) } == 0 {
            return (st.f_bavail as u64).saturating_mul(st.f_frsize as u64);
        }
    }
    u64::MAX
}

/// Write options for a snapshot or temp file: owner read/write only.
fn private_options() -> fs::OpenOptions {
    let mut o = fs::OpenOptions::new();
    o.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o
}

/// Create the store directory with mode 0700.
fn make_private_dir(dir: &Path) -> io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(dir)
}

/// Why `path` must not be trusted: not owned by this user, or (for a file)
/// readable/writable by others, or (for a directory) writable by others.
/// `None` when it is fine.
fn untrusted(path: &Path, is_dir: bool) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = match fs::metadata(path) {
            Ok(m) => m,
            Err(e) => return Some(e.to_string()),
        };
        // SAFETY: geteuid has no preconditions.
        let uid = unsafe { libc::geteuid() };
        if meta.uid() != uid {
            return Some(format!("owned by uid {}, not {uid}", meta.uid()));
        }
        let mode = meta.mode() & 0o777;
        let wide = if is_dir { mode & 0o022 } else { mode & 0o077 };
        if wide != 0 {
            return Some(format!("mode {mode:o} is wider than allowed"));
        }
    }
    let _ = (path, is_dir);
    None
}

fn file_name(key: u64) -> String {
    format!("{key:016x}.{EXT}")
}

fn parse_name(name: &str) -> Option<u64> {
    let stem = name.strip_suffix(&format!(".{EXT}"))?;
    if stem.len() != 16 {
        return None;
    }
    u64::from_str_radix(stem, 16).ok()
}

/// Write one snapshot file atomically; returns the bytes written.
fn write_file(
    dir: &Path,
    key: u64,
    identity: u64,
    tokens: &[u32],
    splits: &[usize],
    image: &CacheImage,
) -> io::Result<u64> {
    let tmp = dir.join(format!("{TMP_PREFIX}{}-{key:016x}", std::process::id()));
    let result = (|| -> io::Result<u64> {
        let _ = fs::remove_file(&tmp);
        let file = private_options().create_new(true).open(&tmp)?;
        let mut w = HashWrite {
            inner: BufWriter::with_capacity(IO_BUF, file),
            sum: Checksum::default(),
        };
        w.write_all(MAGIC)?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())?;
        w.write_all(&identity.to_le_bytes())?;
        w.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for t in tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        w.write_all(&(splits.len() as u64).to_le_bytes())?;
        for s in splits {
            let s = u32::try_from(*s)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "split point"))?;
            w.write_all(&s.to_le_bytes())?;
        }
        let pad = pad_to_align(header_len(tokens.len(), splits.len()));
        w.write_all(&vec![0u8; pad as usize])?;
        image.write(&mut w)?;
        let sum = w.sum.finish();
        w.inner.write_all(&sum.to_le_bytes())?;
        w.inner.flush()?;
        let file = w.inner.into_inner().map_err(|e| e.into_error())?;
        let size = file.metadata()?.len();
        drop(file);
        fs::rename(&tmp, dir.join(file_name(key)))?;
        Ok(size)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Bytes of the frame header before its padding.
fn header_len(tokens: usize, splits: usize) -> u64 {
    8 + 4 + 8 + 8 + 4 * tokens as u64 + 8 + 4 * splits as u64
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// Verify the frame header of a file of `size` bytes against the expected
/// identity, tokens and split points, and consume the padding after it;
/// returns where the image starts. A file named for other tokens counts as
/// damaged (the key is a 64-bit hash, so a genuine collision is not worth
/// reading the rest of the file to tell apart).
fn read_header(
    r: &mut dyn Read,
    size: u64,
    identity: u64,
    tokens: &[u32],
    splits: &[usize],
) -> io::Result<u64> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("magic"));
    }
    let mut w4 = [0u8; 4];
    r.read_exact(&mut w4)?;
    if u32::from_le_bytes(w4) != FORMAT_VERSION {
        return Err(bad("format version"));
    }
    let mut w8 = [0u8; 8];
    r.read_exact(&mut w8)?;
    if u64::from_le_bytes(w8) != identity {
        return Err(bad("identity"));
    }
    r.read_exact(&mut w8)?;
    let n = u64::from_le_bytes(w8);
    if n > MAX_TOKENS || n * 4 > size {
        return Err(bad("token count"));
    }
    let mut raw = vec![0u8; n as usize * 4];
    r.read_exact(&mut raw)?;
    let same = raw.len() == tokens.len() * 4
        && raw
            .as_chunks::<4>()
            .0
            .iter()
            .zip(tokens)
            .all(|(c, t)| u32::from_le_bytes(*c) == *t);
    if !same {
        return Err(bad("tokens"));
    }
    r.read_exact(&mut w8)?;
    if u64::from_le_bytes(w8) != splits.len() as u64 {
        return Err(bad("split count"));
    }
    for want in splits {
        r.read_exact(&mut w4)?;
        if u32::from_le_bytes(w4) as usize != *want {
            return Err(bad("split points"));
        }
    }
    let len = header_len(tokens.len(), splits.len());
    let pad = pad_to_align(len);
    let mut skip = [0u8; DATA_ALIGN as usize];
    r.read_exact(&mut skip[..pad as usize])?;
    Ok(len + pad)
}

/// What a restore spent its time on, for the restore line.
#[derive(Default)]
struct Phases {
    mapped: bool,
    bytes: u64,
    /// Reading the whole file, header checks and checksum included.
    read: Duration,
    checksum: Duration,
    /// Mapping the file and parsing the image headers (mapped restores).
    map: Duration,
    /// Building the MLX arrays.
    arrays: Duration,
}

impl std::fmt::Display for Phases {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        write!(
            f,
            "{} {:.2} GB: read {:.1} ms (checksum {:.1} ms of it), ",
            if self.mapped { "mapped" } else { "copied" },
            self.bytes as f64 / 1e9,
            ms(self.read),
            ms(self.checksum)
        )?;
        if self.mapped {
            write!(f, "map {:.1} ms, ", ms(self.map))?;
        }
        write!(f, "arrays {:.1} ms", ms(self.arrays))
    }
}

/// Read and verify one snapshot file against the expected identity, tokens
/// and split points ([`read_header`]), copying its arrays to host memory. An
/// `Err` means the file is damaged or foreign and should go.
#[cfg(test)]
fn read_file(
    path: &Path,
    identity: u64,
    tokens: &[u32],
    splits: &[usize],
) -> io::Result<CacheImage> {
    read_file_timed(path, identity, tokens, splits, &mut Phases::default())
}

fn read_file_timed(
    path: &Path,
    identity: u64,
    tokens: &[u32],
    splits: &[usize],
    phases: &mut Phases,
) -> io::Result<CacheImage> {
    let started = Instant::now();
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut r = HashRead {
        inner: BufReader::with_capacity(IO_BUF, file),
        sum: Checksum::default(),
        spent: Duration::ZERO,
    };
    let header = read_header(&mut r, size, identity, tokens, splits)?;
    let image = CacheImage::read(&mut r, size.saturating_sub(header + 8))?;
    let got = r.sum.finish();
    let mut tail = [0u8; 8];
    r.inner.read_exact(&mut tail)?;
    if u64::from_le_bytes(tail) != got {
        return Err(bad("checksum"));
    }
    let mut extra = [0u8; 1];
    if r.inner.read(&mut extra)? != 0 {
        return Err(bad("trailing bytes"));
    }
    phases.bytes = size;
    phases.read = started.elapsed();
    phases.checksum = r.spent;
    Ok(image)
}

/// Why a mapped restore did not produce an image.
enum MapError {
    /// The file could not be mapped: read it instead.
    Unmapped(String),
    /// The file is damaged or foreign: it goes.
    Bad(io::Error),
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

/// [`Checksum`] of the first `len` bytes of `file` and the time spent in it:
/// a reader thread fills three [`IO_BUF`] buffers in turn with cached reads
/// while this thread checksums the previous one, so a warm file costs about
/// the checksum alone and a cold one about the SSD read.
fn checksum_file(file: &File, len: u64) -> io::Result<(u64, Duration)> {
    const BUFS: usize = 3;
    let (full_tx, full_rx) = mpsc::sync_channel::<io::Result<(Vec<u8>, usize)>>(BUFS);
    let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(BUFS);
    for _ in 0..BUFS.min(len.div_ceil(IO_BUF as u64) as usize) {
        free_tx
            .send(vec![0u8; IO_BUF])
            .expect("room for every buffer");
    }
    std::thread::scope(move |s| {
        s.spawn(move || {
            let mut off = 0u64;
            while off < len {
                let Ok(mut buf) = free_rx.recv() else { return };
                let n = (len - off).min(buf.len() as u64) as usize;
                let got = read_at(file, &mut buf[..n], off).map(|()| (buf, n));
                let failed = got.is_err();
                if full_tx.send(got).is_err() || failed {
                    return;
                }
                off += n as u64;
            }
        });
        let mut sum = Checksum::default();
        let mut spent = Duration::ZERO;
        let mut done = 0u64;
        while done < len {
            let (buf, n) = full_rx
                .recv()
                .map_err(|_| io::Error::other("the reader thread stopped"))??;
            let t = Instant::now();
            sum.update(&buf[..n]);
            spent += t.elapsed();
            done += n as u64;
            let _ = free_tx.send(buf);
        }
        // Dropping both ends here (before the scope joins) stops a reader
        // that is still waiting.
        drop((free_tx, full_rx));
        Ok((sum.finish(), spent))
    })
}

/// The mapped counterpart of [`read_file`]: the same checks, then the file
/// mapped and its image parsed in place, each tensor recorded by its file
/// offset ([`CacheImage::read_mapped`]) for no-copy arrays.
///
/// The checksum runs over cached reads ([`checksum_file`]), not over the
/// mapping: the kernel reads ahead at SSD speed and leaves the pages in the
/// page cache, where the mapping finds them. Faulting a cold mapping in page
/// by page is 2.5-11x slower, `madvise` or not. Both passes use one
/// open file, so the bytes verified are the bytes mapped even if the name is
/// replaced meanwhile; the mapping must have the size that was verified.
fn map_file(
    path: &Path,
    identity: u64,
    tokens: &[u32],
    splits: &[usize],
    phases: &mut Phases,
) -> Result<(MappedFile, CacheImage), MapError> {
    let started = Instant::now();
    let file = File::open(path).map_err(|e| MapError::Unmapped(e.to_string()))?;
    let size = file
        .metadata()
        .map_err(|e| MapError::Unmapped(e.to_string()))?
        .len();
    // The header first, so a file for other tokens goes without a full read.
    let header = read_header(
        &mut BufReader::with_capacity(1 << 16, &file),
        size,
        identity,
        tokens,
        splits,
    )
    .map_err(MapError::Bad)?;
    if size < header + 8 {
        return Err(MapError::Bad(bad("truncated")));
    }
    let body = size - 8;
    let (got, spent) = checksum_file(&file, body).map_err(MapError::Bad)?;
    let mut tail = [0u8; 8];
    read_at(&file, &mut tail, body).map_err(MapError::Bad)?;
    if u64::from_le_bytes(tail) != got {
        return Err(MapError::Bad(bad("checksum")));
    }
    phases.mapped = true;
    phases.bytes = size;
    phases.read = started.elapsed();
    phases.checksum = spent;

    let t = Instant::now();
    let map = MappedFile::from_file(&file).map_err(|e| MapError::Unmapped(e.to_string()))?;
    let bytes = map.bytes();
    if bytes.len() as u64 != size {
        return Err(MapError::Bad(bad("the file changed while it was read")));
    }
    let (image, used) = CacheImage::read_mapped(&bytes[header as usize..body as usize], header)
        .map_err(MapError::Bad)?;
    if header + used as u64 != body {
        return Err(MapError::Bad(bad("trailing bytes")));
    }
    phases.map = t.elapsed();
    Ok((map, image))
}

/// Delete least recently used snapshot files until the directory fits
/// `budget`; `keep` is never deleted. Returns the bytes left.
pub fn evict(dir: &Path, budget: u64, keep: Option<u64>) -> u64 {
    let mut files: Vec<(SystemTime, u64, PathBuf, Option<u64>)> = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let key = parse_name(name);
        if key.is_none() {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        files.push((mtime, meta.len(), entry.path(), key));
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.0);
    for (_, size, path, key) in files {
        if total <= budget {
            break;
        }
        if key == keep {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total -= size;
        }
    }
    total
}

fn sweep_stale_tmp(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(|n| n.starts_with(TMP_PREFIX)) {
            continue;
        }
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(3600));
        if old {
            let _ = fs::remove_file(entry.path());
        }
    }
}

enum Job {
    Write {
        key: u64,
        identity: u64,
        tokens: Vec<u32>,
        splits: Vec<usize>,
        image: CacheImage,
    },
    Flush(mpsc::Sender<()>),
}

#[derive(Default)]
struct WriterStats {
    written: AtomicU64,
    bytes: AtomicU64,
    last_ms: AtomicU64,
    failed: AtomicU64,
}

/// Counters for the runtime report.
#[derive(Clone, Debug, Default)]
pub struct DiskStats {
    pub written: u64,
    pub written_bytes: u64,
    pub last_write_ms: u64,
    pub write_failures: u64,
    pub restored: u64,
    pub last_restore_tokens: usize,
    pub last_restore_ms: u64,
    pub rejected: u64,
}

/// What [`PrefixDisk::poll`] decided about the longest snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poll {
    /// Already stored (its mtime was refreshed).
    OnDisk,
    /// Seen, but it must stay unchanged for the idle delay first.
    Waiting,
    /// The writer is still busy with the previous snapshot.
    Busy,
    /// The snapshot is over `TACHYON_PREFIX_DISK_GB` (default 16), or the
    /// volume would keep less than `TACHYON_PREFIX_DISK_RESERVE_GB`
    /// (default 8) free once it is written.
    NoRoom,
    /// Export it and call [`PrefixDisk::submit`].
    Write,
}

/// A restored snapshot.
pub struct Restored {
    pub tokens: usize,
    pub cache: Cache,
}

pub struct PrefixDisk {
    dir: PathBuf,
    budget: u64,
    base: u64,
    idle: Duration,
    /// Free space that must remain after a write.
    reserve: u64,
    tx: Option<SyncSender<Job>>,
    writer: Option<JoinHandle<()>>,
    stats: Arc<WriterStats>,
    pending: Option<(u64, Instant)>,
    restored: u64,
    rejected: u64,
    last_restore: (usize, u64),
    /// Restore through a file mapping (default) or by reading the file.
    mapped: bool,
}

impl PrefixDisk {
    /// The store for the checkpoint in `model_dir`; `None` when
    /// `TACHYON_PREFIX_DISK=0` or the directory cannot be made.
    /// `ablation_file` is the sidecar whose content is part of the identity.
    pub fn from_env(
        model_dir: &Path,
        cfg: &Qwen4Config,
        ablation_file: Option<&Path>,
    ) -> Option<Self> {
        if std::env::var("TACHYON_PREFIX_DISK").is_ok_and(|v| v == "0") {
            return None;
        }
        let dir = std::env::var_os("TACHYON_PREFIX_DISK_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/tachyon/prefix"))
            })?;
        let budget_gb = std::env::var("TACHYON_PREFIX_DISK_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(16.0)
            .max(0.0);
        let idle_s = std::env::var("TACHYON_PREFIX_DISK_IDLE_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(if crate::nice::enabled() || crate::nice::requested() {
                0.0
            } else {
                30.0
            })
            .max(0.0);
        let base = model_identity(model_dir, cfg, ablation_file);
        Self::open(
            dir,
            (budget_gb * 1e9) as u64,
            base,
            Duration::from_secs_f64(idle_s),
        )
    }

    pub fn open(dir: PathBuf, budget: u64, base: u64, idle: Duration) -> Option<Self> {
        if let Err(e) = make_private_dir(&dir) {
            eprintln!("tachyon: prefix disk store off: {}: {e}", dir.display());
            return None;
        }
        if let Some(why) = untrusted(&dir, true) {
            eprintln!("tachyon: prefix disk store off: {}: {why}", dir.display());
            return None;
        }
        sweep_stale_tmp(&dir);
        let stats = Arc::new(WriterStats::default());
        let (tx, rx) = mpsc::sync_channel::<Job>(0);
        let writer_dir = dir.clone();
        let writer_stats = Arc::clone(&stats);
        let writer = std::thread::Builder::new()
            .name("tachyon-prefix-writer".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Flush(ack) => {
                            let _ = ack.send(());
                        }
                        Job::Write {
                            key,
                            identity,
                            tokens,
                            splits,
                            image,
                        } => {
                            let started = Instant::now();
                            match write_file(&writer_dir, key, identity, &tokens, &splits, &image)
                            {
                                Ok(bytes) => {
                                    let ms = started.elapsed().as_millis() as u64;
                                    writer_stats.written.fetch_add(1, Ordering::Relaxed);
                                    writer_stats.bytes.fetch_add(bytes, Ordering::Relaxed);
                                    writer_stats.last_ms.store(ms, Ordering::Relaxed);
                                    eprintln!(
                                        "tachyon: prefix snapshot {} tokens, {:.2} GB written in {:.1} s",
                                        tokens.len(),
                                        bytes as f64 / 1e9,
                                        ms as f64 / 1e3
                                    );
                                    evict(&writer_dir, budget, Some(key));
                                }
                                Err(e) => {
                                    writer_stats.failed.fetch_add(1, Ordering::Relaxed);
                                    eprintln!("tachyon: prefix snapshot write failed: {e}");
                                }
                            }
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            dir,
            budget,
            base,
            idle,
            reserve: (std::env::var("TACHYON_PREFIX_DISK_RESERVE_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(8.0)
                .max(0.0)
                * 1e9) as u64,
            tx: Some(tx),
            writer: Some(writer),
            stats,
            pending: None,
            restored: 0,
            rejected: 0,
            last_restore: (0, 0),
            mapped: true,
        })
    }

    /// Restore through a file mapping (no copy) or by reading the file.
    pub fn set_mapped(&mut self, on: bool) {
        self.mapped = on;
    }

    /// Free space that must remain after a write (default 8 GB).
    pub fn set_reserve(&mut self, bytes: u64) {
        self.reserve = bytes;
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn contains(&self, identity: u64, tokens: &[u32], splits: &[usize]) -> bool {
        self.dir
            .join(file_name(key_of(identity, tokens, splits)))
            .is_file()
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// The identity for the runtime state: the checkpoint identity plus what
    /// can change while the process lives (ablation, fused path, top-k) and
    /// the effective prefill chunk size (its default is not in the env).
    pub fn identity(&self, ablation_on: bool, fused: bool, top_k: usize, chunk: usize) -> u64 {
        let state =
            mix(self.base ^ (ablation_on as u64) << 1 ^ (fused as u64) << 2 ^ (top_k as u64) << 8);
        mix(state ^ (chunk as u64).wrapping_mul(P2))
    }

    fn keys_on_disk(&self) -> HashSet<u64> {
        let mut set = HashSet::new();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                if let Some(key) = entry.file_name().to_str().and_then(parse_name) {
                    set.insert(key);
                }
            }
        }
        set
    }

    /// The longest stored snapshot that is a strict prefix of `tokens` ending
    /// on a boundary of `plan` with `plan`'s split points below it, and
    /// longer than `longer_than`, as `(len, key)`.
    pub fn best(
        &self,
        identity: u64,
        tokens: &[u32],
        plan: &ChunkPlan,
        longer_than: usize,
    ) -> Option<(usize, u64)> {
        if tokens.len() < 2 {
            return None;
        }
        let on_disk = self.keys_on_disk();
        if on_disk.is_empty() {
            return None;
        }
        plan_keys(identity, tokens, plan, tokens.len() - 1)
            .into_iter()
            .rev()
            .take_while(|(len, _)| *len > longer_than)
            .find(|(_, key)| on_disk.contains(key))
    }

    /// Load the snapshot `key` for `tokens[..len]`, computed under the split
    /// points `splits` (those below `len`), and build its cache. A file that
    /// fails verification or does not match the model is deleted.
    pub fn load(
        &mut self,
        cfg: &Qwen4Config,
        identity: u64,
        tokens: &[u32],
        splits: &[usize],
        len: usize,
        key: u64,
    ) -> Option<Restored> {
        let started = Instant::now();
        let path = self.dir.join(file_name(key));
        if let Some(why) = untrusted(&path, false) {
            self.rejected += 1;
            eprintln!("tachyon: prefix snapshot {} skipped: {why}", path.display());
            return None;
        }
        let mut phases = Phases::default();
        let mut cache = None;
        if self.mapped {
            match map_file(&path, identity, &tokens[..len], splits, &mut phases) {
                Ok((map, image)) => {
                    if image.len() != len {
                        self.reject(&path, "cache length differs from the token count");
                        return None;
                    }
                    let t = Instant::now();
                    match Cache::from_mapped_image(cfg, image, &map) {
                        Ok(c) => {
                            phases.arrays = t.elapsed();
                            cache = Some(c);
                        }
                        Err(e) => eprintln!(
                            "tachyon: prefix snapshot {}: mapped restore off ({e}); reading it",
                            path.display()
                        ),
                    }
                }
                Err(MapError::Bad(e)) => {
                    self.reject(&path, &e.to_string());
                    return None;
                }
                Err(MapError::Unmapped(why)) => eprintln!(
                    "tachyon: prefix snapshot {}: mapped restore off ({why}); reading it",
                    path.display()
                ),
            }
        }
        let cache = match cache {
            Some(cache) => cache,
            None => {
                phases = Phases::default();
                let image =
                    match read_file_timed(&path, identity, &tokens[..len], splits, &mut phases) {
                        Ok(image) => image,
                        Err(e) => {
                            self.reject(&path, &e.to_string());
                            return None;
                        }
                    };
                if image.len() != len {
                    self.reject(&path, "cache length differs from the token count");
                    return None;
                }
                let t = Instant::now();
                match Cache::from_image(cfg, image) {
                    Ok(cache) => {
                        phases.arrays = t.elapsed();
                        cache
                    }
                    Err(e) => {
                        self.reject(&path, &e.to_string());
                        return None;
                    }
                }
            }
        };
        if let Ok(f) = File::open(&path) {
            let _ = f.set_modified(SystemTime::now());
        }
        let ms = started.elapsed().as_millis() as u64;
        self.restored += 1;
        self.last_restore = (len, ms);
        eprintln!(
            "tachyon: prefix snapshot {len} tokens restored from disk in {:.1} s ({phases})",
            ms as f64 / 1e3
        );
        Some(Restored { tokens: len, cache })
    }

    fn reject(&mut self, path: &Path, why: &str) {
        self.rejected += 1;
        eprintln!("tachyon: prefix snapshot {} dropped: {why}", path.display());
        let _ = fs::remove_file(path);
    }

    /// Decide what to do about the longest snapshot `tokens` (computed under
    /// the split points `splits`; its image is `need` bytes, the caller's
    /// estimate). `now` skips the idle delay (shutdown). The delay restarts
    /// whenever the candidate changes, so a busy session keeps deferring and
    /// an idle one writes.
    ///
    /// The budget and free-space test runs here, on `need` alone, so an
    /// oversized snapshot is refused before it is exported: [`Self::submit`]
    /// repeats the test on the exact image as a backstop.
    pub fn poll(
        &mut self,
        identity: u64,
        tokens: &[u32],
        splits: &[usize],
        need: u64,
        now: bool,
    ) -> (u64, Poll) {
        let key = key_of(identity, tokens, splits);
        let path = self.dir.join(file_name(key));
        if path.is_file() {
            if let Ok(f) = File::open(&path) {
                let _ = f.set_modified(SystemTime::now());
            }
            // Only this key's wait ends: another candidate keeps its own.
            if self.pending.is_some_and(|(k, _)| k == key) {
                self.pending = None;
            }
            return (key, Poll::OnDisk);
        }
        if !now {
            match self.pending {
                Some((k, _)) if k == key => {}
                _ => self.pending = Some((key, Instant::now())),
            }
            if self
                .pending
                .is_some_and(|(_, since)| since.elapsed() < self.idle)
            {
                return (key, Poll::Waiting);
            }
        }
        if need > self.budget || free_bytes(&self.dir) < need.saturating_add(self.reserve) {
            return (key, Poll::NoRoom);
        }
        (key, Poll::Write)
    }

    /// Hand an exported snapshot to the writer thread. Without `block` a busy
    /// writer returns the job back (`Err(Poll::Busy)`), and an image over the
    /// budget or too large for the free space is refused (`Err(Poll::NoRoom)`)
    /// instead of exported.
    pub fn submit(
        &mut self,
        key: u64,
        identity: u64,
        tokens: &[u32],
        splits: &[usize],
        image: CacheImage,
        block: bool,
    ) -> Result<(), Poll> {
        let need = image.nbytes() as u64;
        if need > self.budget || free_bytes(&self.dir) < need.saturating_add(self.reserve) {
            self.pending = None;
            eprintln!(
                "tachyon: prefix snapshot of {:.2} GB not written: over the budget or the volume is nearly full",
                need as f64 / 1e9
            );
            return Err(Poll::NoRoom);
        }
        let job = Job::Write {
            key,
            identity,
            tokens: tokens.to_vec(),
            splits: splits.to_vec(),
            image,
        };
        let Some(tx) = &self.tx else {
            return Ok(());
        };
        let sent = if block {
            tx.send(job).map_err(|_| Poll::Busy)
        } else {
            tx.try_send(job).map_err(|e| match e {
                TrySendError::Full(_) | TrySendError::Disconnected(_) => Poll::Busy,
            })
        };
        if sent.is_ok() {
            self.pending = None;
        }
        sent
    }

    /// Wait until every submitted snapshot is on disk.
    pub fn flush(&self) {
        if let Some(tx) = &self.tx {
            let (ack, done) = mpsc::channel();
            if tx.send(Job::Flush(ack)).is_ok() {
                let _ = done.recv();
            }
        }
    }

    pub fn stats(&self) -> DiskStats {
        DiskStats {
            written: self.stats.written.load(Ordering::Relaxed),
            written_bytes: self.stats.bytes.load(Ordering::Relaxed),
            last_write_ms: self.stats.last_ms.load(Ordering::Relaxed),
            write_failures: self.stats.failed.load(Ordering::Relaxed),
            restored: self.restored,
            last_restore_tokens: self.last_restore.0,
            last_restore_ms: self.last_restore.1,
            rejected: self.rejected,
        }
    }
}

impl Drop for PrefixDisk {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

/// Checkpoint identity: directory, config, weight index and shard sizes,
/// ablation sidecar, the numerics knobs, format and numerics revision.
fn model_identity(dir: &Path, cfg: &Qwen4Config, ablation_file: Option<&Path>) -> u64 {
    model_identity_rev(dir, cfg, ablation_file, NUMERICS_REV)
}

fn model_identity_rev(
    dir: &Path,
    cfg: &Qwen4Config,
    ablation_file: Option<&Path>,
    numerics_rev: u32,
) -> u64 {
    let mut c = Checksum::default();
    let canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    c.update(canon.to_string_lossy().as_bytes());
    c.update(format!("{cfg:?}").as_bytes());
    c.update(&fs::read(dir.join("model.safetensors.index.json")).unwrap_or_default());
    let mut shards: Vec<(String, u64)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            name.ends_with(".safetensors")
                .then(|| (name, e.metadata().map_or(0, |m| m.len())))
        })
        .collect();
    shards.sort();
    c.update(format!("{shards:?}").as_bytes());
    match ablation_file {
        Some(p) => c.update(&hash_file(p).unwrap_or(0).to_le_bytes()),
        None => c.update(b"no-ablation"),
    }
    for name in NUMERICS_ENV {
        c.update(name.as_bytes());
        c.update(std::env::var(name).unwrap_or_default().as_bytes());
        c.update(b"\0");
    }
    // The ANE prefill changes the bits of every chunk it takes; a snapshot is only valid under the same models. Mixed in only
    // when on, so the flag-off identity (and the snapshots already on disk) stay as they were.
    if tachyon_model::qwen4::ane::flag_from_env() {
        c.update(b"ane-prefill\0");
        for name in ["TACHYON_ANE_DIR", "TACHYON_ANE_RATIO", "TACHYON_ANE_S"] {
            c.update(name.as_bytes());
            c.update(std::env::var(name).unwrap_or_default().as_bytes());
            c.update(b"\0");
        }
    }
    // `TACHYON_PREFIX_LIVE` lets a prefill go on from a reply's decode rows, so
    // its snapshots differ from a cold prefill's; mixed in only when on, as above.
    if std::env::var("TACHYON_PREFIX_LIVE").is_ok_and(|v| v.trim() == "1") {
        c.update(b"prefix-live\0");
    }
    // A snapshot holds the bits one MLX release and our kernels produced on
    // one GPU; another release (0.32.4 -> 0.32.5 changed bits), another GPU
    // or a change to the model, kernel or bridge sources may not reproduce
    // them, so none of those may restore it.
    c.update(tachyon_mlx::mlx_version().as_bytes());
    c.update(b"\0");
    c.update(tachyon_mlx::gpu_architecture().as_bytes());
    c.update(b"\0");
    c.update(env!("TACHYON_NUMERICS_SRC").as_bytes());
    c.update(&FORMAT_VERSION.to_le_bytes());
    c.update(&numerics_rev.to_le_bytes());
    c.finish()
}

const _: fn() = || {
    fn is_send<T: Send>() {}
    is_send::<CacheImage>();
};

#[cfg(test)]
mod tests;
