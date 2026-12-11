//! Bounded host row cache (`TACHYON_PLE_CACHE_MB` > 0) against the legacy mmap
//! path (`=0`) and against the file bytes themselves.
//!
//! The mode is read when a table opens, so every table is built under
//! `ENV_LOCK`; tests in this binary run on parallel threads.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use tachyon_core::DType;
use tachyon_mlx::{HostColumn, HostRows, MlxArray, async_eval, eval, memory_set_cache_limit};

static ENV_LOCK: Mutex<()> = Mutex::new(());

const PARTS: [u64; 3] = [30_000, 50_000, 20_000];
const TOTAL: u64 = 100_000;
const ROW_BYTES: [u64; 3] = [40, 8, 8];
const DTYPES: [DType; 3] = [DType::U32, DType::U32, DType::F16];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Fixture {
    dir: PathBuf,
    paths: Vec<PathBuf>,
    columns: Vec<HostColumn>,
    /// File contents, to compute the expected rows independently.
    files: Vec<Vec<u8>>,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("tachyon-ple-cache-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut files: Vec<Vec<u8>> = vec![Vec::new(), Vec::new()];
        let mut columns = Vec::new();
        for c in 0..3usize {
            let mut parts = Vec::new();
            for (p, rows) in PARTS.iter().enumerate() {
                let file = (p + c) % 2;
                let pad = (rng.next() % 97) as usize;
                files[file].extend((0..pad).map(|_| rng.next() as u8));
                let offset = files[file].len() as u64;
                let len = (rows * ROW_BYTES[c]) as usize;
                if c == 1 {
                    // Small u32 words: exact in f32, so GPU sums are checkable.
                    for _ in 0..len / 4 {
                        files[file].extend(((rng.next() >> 24) as u32 % 3).to_le_bytes());
                    }
                } else {
                    files[file].extend((0..len).map(|_| (rng.next() >> 24) as u8));
                }
                parts.push((file as u32, offset));
            }
            columns.push(HostColumn {
                parts,
                row_bytes: ROW_BYTES[c],
                dtype: DTYPES[c],
            });
        }
        let paths: Vec<PathBuf> = (0..2).map(|i| dir.join(format!("shard{i}.bin"))).collect();
        for (path, bytes) in paths.iter().zip(&files) {
            std::fs::File::create(path)
                .unwrap()
                .write_all(bytes)
                .unwrap();
        }
        Self {
            dir,
            paths,
            columns,
            files,
        }
    }

    fn open(&self, cache_mb: u32, readers: u32) -> HostRows {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: serialized by ENV_LOCK; no other thread reads these
        // variables outside `HostRows::new`, which this lock also guards.
        unsafe {
            std::env::set_var("TACHYON_PLE_CACHE_MB", cache_mb.to_string());
            std::env::set_var("TACHYON_PLE_READERS", readers.to_string());
        }
        HostRows::new(&self.paths, &PARTS, &self.columns).unwrap()
    }

    /// Expected bytes of column `c` for `rows`, straight from the files.
    fn expect(&self, c: usize, rows: &[i32]) -> Vec<u8> {
        let rb = ROW_BYTES[c] as usize;
        let mut out = vec![0u8; rows.len() * rb];
        for (i, &r) in rows.iter().enumerate() {
            if r < 0 || r as u64 >= TOTAL {
                continue;
            }
            let mut r = r as u64;
            let mut p = 0;
            while r >= PARTS[p] {
                r -= PARTS[p];
                p += 1;
            }
            let (file, off) = self.columns[c].parts[p];
            let at = off as usize + r as usize * rb;
            out[i * rb..(i + 1) * rb].copy_from_slice(&self.files[file as usize][at..at + rb]);
        }
        out
    }

    fn check(&self, rows: &HostRows, idx: &[i32], what: &str) {
        let shape = [idx.len()];
        let cols = rows.gather_host(idx, &shape).unwrap();
        assert_eq!(cols.len(), 3);
        for (c, col) in cols.iter().enumerate() {
            eval(std::slice::from_ref(col)).unwrap();
            assert_eq!(
                col.to_bytes().unwrap(),
                self.expect(c, idx),
                "{what}: column {c}"
            );
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn random_rows(rng: &mut Rng, n: usize) -> Vec<i32> {
    (0..n).map(|_| (rng.next() % TOTAL) as i32).collect()
}

fn unique(idx: &[i32]) -> u64 {
    let mut v: Vec<i32> = idx
        .iter()
        .copied()
        .filter(|&r| r >= 0 && (r as u64) < TOTAL)
        .collect();
    v.sort_unstable();
    v.dedup();
    v.len() as u64
}

#[test]
fn cache_matches_legacy_and_files_on_adversarial_sets() {
    let fx = Fixture::new("adv");
    let mut rng = Rng(7);
    let legacy = fx.open(0, 0);
    assert!(!legacy.stats().unwrap().cached);
    let mut sets: Vec<(&str, Vec<i32>)> = Vec::new();
    sets.push(("random", random_rows(&mut rng, 4096)));
    sets.push((
        "out of range",
        vec![
            -1,
            i32::MIN,
            TOTAL as i32,
            TOTAL as i32 + 5,
            i32::MAX,
            0,
            TOTAL as i32 - 1,
            -7,
            12,
            12,
        ],
    ));
    sets.push(("one row repeated", vec![4242; 500]));
    let mut dups = random_rows(&mut rng, 64);
    dups.extend(dups.clone());
    dups.extend(dups.clone());
    sets.push(("duplicates", dups));
    sets.push((
        "part edges",
        vec![0, 29_999, 30_000, 79_999, 80_000, 99_999, 1, 30_001],
    ));
    sets.push(("empty", vec![]));
    sets.push(("decode batch", random_rows(&mut rng, 16)));
    // Larger than a 1 MB budget (about 18k slots of 56 B).
    sets.push((
        "bigger than budget",
        (0..40_000).map(|i| (i * 2 + 1) % TOTAL as i32).collect(),
    ));
    for (cache_mb, readers) in [(256, 16), (256, 0), (256, 3), (1, 4), (1, 0)] {
        let rows = fx.open(cache_mb, readers);
        assert!(rows.stats().unwrap().cached);
        for (name, idx) in &sets {
            let what = format!("cache {cache_mb} MB, {readers} readers, {name}");
            fx.check(&rows, idx, &what);
            fx.check(&rows, idx, &(what.clone() + " (second pass)"));
            // Same bytes as the legacy path.
            let shape = [idx.len()];
            let a = legacy.gather_host(idx, &shape).unwrap();
            let b = rows.gather_host(idx, &shape).unwrap();
            for (x, y) in a.iter().zip(&b) {
                eval(&[x.clone(), y.clone()]).unwrap();
                assert_eq!(
                    x.to_bytes().unwrap(),
                    y.to_bytes().unwrap(),
                    "{what}: vs legacy"
                );
            }
        }
        // GPU-index (CPU stream node) path as well.
        let idx = &sets[0].1;
        let dev = MlxArray::from_bytes(
            &[idx.len()],
            DType::I32,
            &idx.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        for (c, col) in rows.gather(&dev).unwrap().iter().enumerate() {
            eval(std::slice::from_ref(col)).unwrap();
            assert_eq!(
                col.to_bytes().unwrap(),
                fx.expect(c, idx),
                "gather() column {c}"
            );
        }
    }
}

#[test]
fn all_miss_then_all_hit_counters() {
    let fx = Fixture::new("stats");
    let rows = fx.open(256, 8);
    let mut rng = Rng(99);
    let mut idx = random_rows(&mut rng, 5000);
    idx.extend([-3, TOTAL as i32 + 1]);
    idx.extend_from_slice(&idx[..100].to_vec());
    let uniq = unique(&idx);
    let in_range = idx
        .iter()
        .filter(|&&r| r >= 0 && (r as u64) < TOTAL)
        .count() as u64;
    fx.check(&rows, &idx, "all miss");
    let s1 = rows.stats().unwrap();
    assert_eq!(s1.misses, uniq, "a duplicate in one batch reads once");
    assert_eq!(s1.lookups, in_range);
    assert_eq!(s1.bytes_read, uniq * 56);
    // Every row of the batch fits the 256 MB budget; none is read again.
    // (A set can still evict among 8 ways when 9+ rows collide: tolerate a
    // handful of re-reads, not a full second pass.)
    fx.check(&rows, &idx, "all hit");
    let s2 = rows.stats().unwrap();
    assert!(
        s2.misses - s1.misses < uniq / 50,
        "hit pass re-read {} rows",
        s2.misses - s1.misses
    );
    assert!(s2.hit_rate().unwrap() > 0.5);
    // Budget smaller than a batch: still correct, and reads stay bounded.
    let small = fx.open(1, 4);
    let big: Vec<i32> = (0..60_000).collect();
    fx.check(&small, &big, "budget < batch");
    assert_eq!(small.stats().unwrap().misses, 60_000);
}

#[test]
fn prefetch_warms_without_changing_bytes() {
    let fx = Fixture::new("prefetch");
    let rows = fx.open(256, 8);
    let mut rng = Rng(5);
    let idx = random_rows(&mut rng, 3000);
    rows.prefetch(&idx).unwrap();
    // Wait for the background read to land (bounded).
    let want = unique(&idx);
    for _ in 0..400 {
        if rows.stats().unwrap().misses >= want {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(rows.stats().unwrap().lookups, 0, "prefetch is not a lookup");
    let before = rows.stats().unwrap().misses;
    fx.check(&rows, &idx, "after prefetch");
    assert!(rows.stats().unwrap().misses - before < want / 50);
    let legacy = fx.open(0, 0);
    legacy.prefetch(&idx).unwrap();
}

#[test]
fn concurrent_gathers_agree_with_the_files() {
    let fx = Fixture::new("conc");
    for (mb, readers) in [(256, 8), (1, 8)] {
        let rows = fx.open(mb, readers);
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let (rows, fx) = (&rows, &fx);
                s.spawn(move || {
                    let mut rng = Rng(1000 + t);
                    for it in 0..60 {
                        // Overlapping hot rows plus fresh ones.
                        let mut idx = random_rows(&mut rng, 400);
                        idx.extend((0..100).map(|i| ((i * 37 + it) % 500) as i32));
                        fx.check(rows, &idx, &format!("thread {t} iter {it} ({mb} MB)"));
                    }
                });
            }
        });
    }
}

fn stress(fx: &Fixture, rows: &HostRows, label: &str) {
    const N: usize = 2048;
    let previous = memory_set_cache_limit(0);
    let mut pending: Vec<(Vec<i32>, MlxArray)> = Vec::new();
    for it in 0..600u64 {
        let start = ((it * 977) % (TOTAL - N as u64)) as i32;
        let want: Vec<i32> = (start..start + N as i32).collect();
        // Indices made on the GPU, like the model's: the CPU-stream node.
        let idx =
            MlxArray::arange(start as f64, (start + N as i32) as f64, 1.0, DType::I32).unwrap();
        let mut cols = rows.gather(&idx).unwrap().into_iter();
        let (_w, small, _b) = (
            cols.next().unwrap(),
            cols.next().unwrap(),
            cols.next().unwrap(),
        );
        // Only the GPU reduction keeps the rows; the host drops them now.
        let sum = small
            .astype(DType::F32)
            .unwrap()
            .sum(&[0, 1], false)
            .unwrap();
        drop((small, idx));
        async_eval(&[&sum]).unwrap();
        pending.push((want, sum));
        if pending.len() == 8 {
            for (want, sum) in pending.drain(..) {
                eval(std::slice::from_ref(&sum)).unwrap();
                let expect: f32 = fx
                    .expect(1, &want)
                    .chunks(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()) as f32)
                    .sum();
                assert_eq!(sum.to_vec_f32().unwrap(), vec![expect], "{label}");
            }
        }
    }
    memory_set_cache_limit(previous);
}

#[test]
fn zero_cache_stress_on_every_path() {
    let fx = Fixture::new("stress");
    for (mb, readers) in [(256, 16), (1, 4), (0, 0)] {
        let rows = fx.open(mb, readers);
        stress(&fx, &rows, &format!("{mb} MB cache"));
    }
}
