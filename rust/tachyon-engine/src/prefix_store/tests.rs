use super::*;
use tachyon_core::DType;
use tachyon_mlx::MlxArray;

const CONFIG: &str = include_str!("../../../tachyon-model/src/qwen4/golden/qwen4_35b_config.json");

fn cfg() -> Qwen4Config {
    Qwen4Config::from_json_str(CONFIG).expect("config")
}

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn array(shape: &[usize], dtype: DType, seed: u64) -> MlxArray {
    let n = shape.iter().product();
    MlxArray::from_f32(shape, &values(n, seed))
        .unwrap()
        .astype(dtype)
        .unwrap()
}

/// A cache of `len` tokens with arbitrary but fixed contents in every slot.
fn synthetic_cache(cfg: &Qwen4Config, len: usize, heads: usize, head_dim: usize) -> Cache {
    let mut cache = Cache::new(cfg);
    cache.len = len;
    for (i, layer) in cache.layers.iter_mut().enumerate() {
        let seed = 100 * i as u64 + 1;
        if let Some(kv) = &mut layer.kv {
            let k = array(&[1, heads, len, head_dim], DType::BF16, seed);
            let v = array(&[1, heads, len, head_dim], DType::BF16, seed + 1);
            kv.append(&k, &v).unwrap();
            kv.indexer.tail = Some(array(&[1, 3, 16], DType::BF16, seed + 2));
            kv.indexer.blocks = Some(array(&[1, len / 4, 16], DType::BF16, seed + 3));
            kv.indexer.len = len;
        }
        if let Some(g) = &mut layer.gdn {
            g.conv = Some(array(&[1, 3, 24], DType::BF16, seed + 4));
            g.recurrent = Some(array(&[1, 4, 8, 8], DType::F32, seed + 5));
        }
        if let Some(p) = &mut layer.ple {
            p.history = vec![7, 8, 9];
            p.conv = Some(array(&[1, 5, 12], DType::BF16, seed + 6));
        }
    }
    cache
}

fn dump(cache: &Cache) -> Vec<(String, Vec<usize>, Vec<u8>)> {
    let mut out = Vec::new();
    let mut add = |a: &MlxArray| out.push((a.dtype(), a.shape(), a.to_bytes().unwrap()));
    for layer in &cache.layers {
        if let Some(kv) = &layer.kv {
            if let Some((k, v)) = kv.views().unwrap() {
                add(&k);
                add(&v);
            }
            kv.indexer.arrays().into_iter().for_each(&mut add);
        }
        if let Some(g) = &layer.gdn {
            g.conv.iter().chain(g.recurrent.iter()).for_each(&mut add);
        }
        if let Some(p) = &layer.ple {
            p.conv.iter().for_each(&mut add);
        }
    }
    out
}

fn same(a: &Cache, b: &Cache) {
    assert_eq!(a.len, b.len);
    assert_eq!(a.layers.len(), b.layers.len());
    for (x, y) in a.layers.iter().zip(&b.layers) {
        if let (Some(p), Some(q)) = (&x.kv, &y.kv) {
            assert_eq!(p.len(), q.len());
            assert_eq!(p.indexer.len, q.indexer.len);
        }
        if let (Some(p), Some(q)) = (&x.ple, &y.ple) {
            assert_eq!(p.history, q.history);
            assert_eq!(p.histories, q.histories);
        }
    }
    assert!(dump(a) == dump(b), "cache arrays differ bit for bit");
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("tachyon-prefix-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| i * 7 % 1000 + 1).collect()
}

/// A snapshot image size for the poll gate: small against the test volume and
/// the 1 GB stores the tests open.
const NEED: u64 = 1 << 20;

#[test]
fn checksum_ignores_write_boundaries_and_sees_a_flipped_bit() {
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
    let mut whole = Checksum::default();
    whole.update(&data);
    let mut parts = Checksum::default();
    for piece in data.chunks(7) {
        parts.update(piece);
    }
    assert_eq!(whole.finish(), parts.finish());
    let mut flipped = data.clone();
    flipped[500] ^= 1;
    assert_ne!(hash_bytes(&data), hash_bytes(&flipped));
    assert_ne!(hash_bytes(&data), hash_bytes(&data[..999]));
}

#[test]
fn plan_keys_match_the_key_of_each_boundary_and_separate_identities() {
    let t = tokens(40);
    let grid = ChunkPlan::new(39, 8, &[]);
    let keys = plan_keys(5, &t, &grid, 39);
    assert_eq!(
        keys.iter().map(|k| k.0).collect::<Vec<_>>(),
        vec![8, 16, 24, 32, 39]
    );
    for (len, key) in &keys {
        assert_eq!(*key, key_of(5, &t[..*len], &[]));
        assert_ne!(*key, key_of(6, &t[..*len], &[]));
    }
    assert_eq!(plan_keys(5, &t, &grid, 30).len(), 3, "up to max_len");
    let mut other = t.clone();
    other[3] += 1;
    assert_ne!(key_of(5, &t[..8], &[]), key_of(5, &other[..8], &[]));

    // With split points each key also hashes the splits below its end, so
    // the same tokens computed under another plan get another key.
    let split = ChunkPlan::new(39, 8, &[5, 30]);
    let keys = plan_keys(5, &t, &split, 39);
    assert_eq!(
        keys.iter().map(|k| k.0).collect::<Vec<_>>(),
        vec![5, 13, 21, 29, 30, 38, 39]
    );
    for (len, key) in &keys {
        assert_eq!(*key, key_of(5, &t[..*len], split.splits_below(*len)));
    }
    assert_eq!(
        keys[0].1,
        key_of(5, &t[..5], &[]),
        "nothing below the first split"
    );
    assert_ne!(key_of(5, &t[..30], &[5]), key_of(5, &t[..30], &[]));
    assert_ne!(key_of(5, &t[..30], &[5]), key_of(5, &t[..30], &[6]));
}

#[test]
fn the_identity_covers_the_numerics_revision_and_the_chunk_size() {
    assert_eq!(
        NUMERICS_REV, 2,
        "bumped for chunk plans and the 1024 default"
    );
    assert_eq!(
        FORMAT_VERSION, 4,
        "the split points are in the file, tensor data on 16 KiB boundaries"
    );
    let cfg = cfg();
    let dir = temp_dir("ident");
    let a = model_identity_rev(&dir, &cfg, None, NUMERICS_REV);
    assert_eq!(a, model_identity(&dir, &cfg, None));
    assert_ne!(a, model_identity_rev(&dir, &cfg, None, NUMERICS_REV - 1));
    let disk = PrefixDisk::open(dir.join("store"), 1 << 20, a, Duration::from_secs(0)).unwrap();
    assert_ne!(
        disk.identity(false, true, 8, 1024),
        disk.identity(false, true, 8, 256)
    );
    assert_ne!(
        disk.identity(false, true, 8, 1024),
        disk.identity(false, true, 8, 2048)
    );
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cache_survives_the_file_bit_for_bit() {
    let cfg = cfg();
    let cache = synthetic_cache(&cfg, 64, 2, 32);
    let t = tokens(64);
    let dir = temp_dir("roundtrip");
    let image = cache.to_image().unwrap();
    assert!(image.nbytes() > 64 * 2 * 32 * 2 * 2 * 10);
    write_file(&dir, 9, 77, &t, &[13, 40], &image).unwrap();
    let back = read_file(&dir.join(file_name(9)), 77, &t, &[13, 40]).unwrap();
    let restored = Cache::from_image(&cfg, back).unwrap();
    same(&cache, &restored);
    // The restored cache keeps appending like the original.
    let mut restored = restored;
    let mut cache = cache;
    let k = array(&[1, 2, 5, 32], DType::BF16, 999);
    let v = array(&[1, 2, 5, 32], DType::BF16, 998);
    let layer = |c: &mut Cache| -> usize { c.layers.iter().position(|l| l.kv.is_some()).unwrap() };
    let (i, j) = (layer(&mut cache), layer(&mut restored));
    let (ka, va) = cache.layers[i].kv.as_mut().unwrap().append(&k, &v).unwrap();
    let (kb, vb) = restored.layers[j]
        .kv
        .as_mut()
        .unwrap()
        .append(&k, &v)
        .unwrap();
    assert_eq!(ka.to_bytes().unwrap(), kb.to_bytes().unwrap());
    assert_eq!(va.to_bytes().unwrap(), vb.to_bytes().unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_int8_cache_shorter_than_one_block_survives_the_image() {
    let cfg = cfg();
    for len in [0usize, 100, 255] {
        let mut cache = Cache::new_span_bits(&cfg, 0..cfg.n_layers, true);
        cache.len = len;
        if len > 0 {
            for (i, layer) in cache.layers.iter_mut().enumerate() {
                let seed = 500 + 10 * i as u64;
                if let Some(kv) = &mut layer.kv {
                    let k = array(&[1, 2, len, 32], DType::BF16, seed);
                    let v = array(&[1, 2, len, 32], DType::BF16, seed + 1);
                    kv.append(&k, &v).unwrap();
                    kv.indexer.tail = Some(array(&[1, 3, 16], DType::BF16, seed + 2));
                    kv.indexer.blocks = Some(array(&[1, len / 4, 16], DType::BF16, seed + 3));
                    kv.indexer.len = len;
                }
                if let Some(g) = &mut layer.gdn {
                    g.conv = Some(array(&[1, 3, 24], DType::BF16, seed + 4));
                    g.recurrent = Some(array(&[1, 4, 8, 8], DType::F32, seed + 5));
                }
                if let Some(p) = &mut layer.ple {
                    p.history = vec![7, 8, 9];
                    p.conv = Some(array(&[1, 5, 12], DType::BF16, seed + 6));
                }
            }
        }
        let image = cache.to_image().unwrap();
        let mut bytes = Vec::new();
        image.write(&mut bytes).unwrap();
        let back =
            tachyon_model::qwen4::cache::CacheImage::read(&mut &bytes[..], bytes.len() as u64)
                .unwrap();
        let restored = Cache::from_image(&cfg, back).unwrap();
        assert!(
            restored
                .layers
                .iter()
                .filter_map(|l| l.kv.as_ref())
                .all(|kv| kv.is_quantized()),
            "len {len} lost quant mode"
        );
        same(&cache, &restored);
        if len > 0 {
            let mut restored = restored;
            let mut cache = cache;
            let k = array(&[1, 2, 5, 32], DType::BF16, 999);
            let v = array(&[1, 2, 5, 32], DType::BF16, 998);
            let layer =
                |c: &mut Cache| -> usize { c.layers.iter().position(|l| l.kv.is_some()).unwrap() };
            let (i, j) = (layer(&mut cache), layer(&mut restored));
            let (ka, va) = cache.layers[i].kv.as_mut().unwrap().append(&k, &v).unwrap();
            let (kb, vb) = restored.layers[j]
                .kv
                .as_mut()
                .unwrap()
                .append(&k, &v)
                .unwrap();
            assert_eq!(ka.to_bytes().unwrap(), kb.to_bytes().unwrap());
            assert_eq!(va.to_bytes().unwrap(), vb.to_bytes().unwrap());
        }
    }
    // Disk path: a 255-token int8 snapshot must restore instead of being deleted.
    let len = 255;
    let mut cache = Cache::new_span_bits(&cfg, 0..cfg.n_layers, true);
    cache.len = len;
    for (i, layer) in cache.layers.iter_mut().enumerate() {
        let seed = 700 + 10 * i as u64;
        if let Some(kv) = &mut layer.kv {
            let k = array(&[1, 2, len, 32], DType::BF16, seed);
            let v = array(&[1, 2, len, 32], DType::BF16, seed + 1);
            kv.append(&k, &v).unwrap();
        }
    }
    let t = tokens(len);
    let dir = temp_dir("int8-short");
    write_file(&dir, 9, 77, &t, &[13, 40], &cache.to_image().unwrap()).unwrap();
    let back = read_file(&dir.join(file_name(9)), 77, &t, &[13, 40]).unwrap();
    let restored = Cache::from_image(&cfg, back).unwrap();
    same(&cache, &restored);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_int8_cache_survives_the_file_bit_for_bit() {
    let cfg = cfg();
    let len = 300;
    let mut cache = Cache::new_span_bits(&cfg, 0..cfg.n_layers, true);
    cache.len = len;
    for (i, layer) in cache.layers.iter_mut().enumerate() {
        let seed = 300 * i as u64 + 1;
        if let Some(kv) = &mut layer.kv {
            let k = array(&[1, 2, len, 32], DType::BF16, seed);
            let v = array(&[1, 2, len, 32], DType::BF16, seed + 1);
            kv.append(&k, &v).unwrap();
            kv.indexer.tail = Some(array(&[1, 3, 16], DType::BF16, seed + 2));
            kv.indexer.blocks = Some(array(&[1, len / 4, 16], DType::BF16, seed + 3));
            kv.indexer.len = len;
        }
        if let Some(g) = &mut layer.gdn {
            g.conv = Some(array(&[1, 3, 24], DType::BF16, seed + 4));
            g.recurrent = Some(array(&[1, 4, 8, 8], DType::F32, seed + 5));
        }
        if let Some(p) = &mut layer.ple {
            p.history = vec![7, 8, 9];
            p.conv = Some(array(&[1, 5, 12], DType::BF16, seed + 6));
        }
    }
    assert!(
        cache
            .layers
            .iter()
            .filter_map(|l| l.kv.as_ref())
            .all(|kv| kv.is_quantized())
    );
    let t = tokens(len);
    let dir = temp_dir("int8-roundtrip");
    let image = cache.to_image().unwrap();
    write_file(&dir, 9, 77, &t, &[13, 40], &image).unwrap();
    let back = read_file(&dir.join(file_name(9)), 77, &t, &[13, 40]).unwrap();
    let restored = Cache::from_image(&cfg, back).unwrap();
    assert!(
        restored
            .layers
            .iter()
            .filter_map(|l| l.kv.as_ref())
            .all(|kv| kv.is_quantized())
    );
    same(&cache, &restored);
    // Appending past the restored tail block stays identical to the source.
    let mut restored = restored;
    let mut cache = cache;
    let k = array(&[1, 2, 5, 32], DType::BF16, 999);
    let v = array(&[1, 2, 5, 32], DType::BF16, 998);
    let layer = |c: &mut Cache| -> usize { c.layers.iter().position(|l| l.kv.is_some()).unwrap() };
    let (i, j) = (layer(&mut cache), layer(&mut restored));
    let (ka, va) = cache.layers[i].kv.as_mut().unwrap().append(&k, &v).unwrap();
    let (kb, vb) = restored.layers[j]
        .kv
        .as_mut()
        .unwrap()
        .append(&k, &v)
        .unwrap();
    assert_eq!(ka.to_bytes().unwrap(), kb.to_bytes().unwrap());
    assert_eq!(va.to_bytes().unwrap(), vb.to_bytes().unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_snapshot_with_spare_buffer_capacity_saves_only_the_live_length() {
    let cfg = cfg();
    let mut cache = synthetic_cache(&cfg, 10, 2, 8);
    let first = cache.layers.iter().position(|l| l.kv.is_some()).unwrap();
    let kv = cache.layers[first].kv.as_mut().unwrap();
    assert!(kv.capacity() > kv.len(), "KvBuf grows in steps");
    let image = cache.to_image().unwrap();
    let dir = temp_dir("capacity");
    write_file(&dir, 1, 1, &tokens(10), &[], &image).unwrap();
    let back = read_file(&dir.join(file_name(1)), 1, &tokens(10), &[]).unwrap();
    let restored = Cache::from_image(&cfg, back).unwrap();
    let kv = restored.layers[first].kv.as_ref().unwrap();
    // Paged blocks round capacity up to one block, never the spare capacity
    // of the source buffer.
    assert_eq!(
        (kv.len(), kv.capacity()),
        (10, tachyon_model::qwen4::cache::KV_BLOCK)
    );
    same(&cache, &restored);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn damaged_and_foreign_files_are_refused() {
    let cfg = cfg();
    let cache = synthetic_cache(&cfg, 32, 2, 8);
    let t = tokens(32);
    let dir = temp_dir("damage");
    let image = cache.to_image().unwrap();
    write_file(&dir, 3, 11, &t, &[7], &image).unwrap();
    let path = dir.join(file_name(3));
    let good = fs::read(&path).unwrap();

    assert!(read_file(&path, 12, &t, &[7]).is_err(), "other identity");
    assert!(
        read_file(&path, 11, &tokens(31), &[7]).is_err(),
        "other tokens"
    );
    let mut other = t.clone();
    other[10] += 1;
    assert!(read_file(&path, 11, &other, &[7]).is_err());
    assert!(
        read_file(&path, 11, &t, &[]).is_err(),
        "computed under a split"
    );
    assert!(read_file(&path, 11, &t, &[8]).is_err(), "another split");
    assert!(read_file(&path, 11, &t, &[7, 9]).is_err(), "more splits");

    for at in [
        0usize,
        9,
        20,
        40,
        good.len() / 2,
        good.len() - 20,
        good.len() - 1,
    ] {
        let mut bad = good.clone();
        bad[at] ^= 0x40;
        fs::write(&path, &bad).unwrap();
        assert!(read_file(&path, 11, &t, &[7]).is_err(), "flip at {at}");
    }
    for cut in [0usize, 7, 30, good.len() / 2, good.len() - 1] {
        fs::write(&path, &good[..cut]).unwrap();
        assert!(read_file(&path, 11, &t, &[7]).is_err(), "cut at {cut}");
    }
    let mut longer = good.clone();
    longer.push(0);
    fs::write(&path, &longer).unwrap();
    assert!(read_file(&path, 11, &t, &[7]).is_err(), "trailing byte");
    fs::write(&path, &good).unwrap();
    assert!(read_file(&path, 11, &t, &[7]).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cache_from_another_model_is_refused() {
    let cfg = cfg();
    let cache = synthetic_cache(&cfg, 16, 2, 8);
    let image = cache.to_image().unwrap();
    let mut other = cfg.clone();
    other.n_layers -= 1;
    assert!(Cache::from_image(&other, image).is_err());
}

#[test]
fn eviction_drops_the_least_recently_used_and_keeps_the_new_file() {
    let dir = temp_dir("evict");
    let touch = |key: u64, age_s: u64| {
        let path = dir.join(file_name(key));
        fs::write(&path, vec![0u8; 100]).unwrap();
        let f = File::options().write(true).open(&path).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(age_s))
            .unwrap();
    };
    touch(1, 300);
    touch(2, 200);
    touch(3, 100);
    touch(4, 400);
    fs::write(dir.join("notes.txt"), b"not a snapshot").unwrap();
    let left = evict(&dir, 250, None);
    assert_eq!(left, 200);
    assert!(!dir.join(file_name(4)).exists() && !dir.join(file_name(1)).exists());
    assert!(dir.join(file_name(2)).exists() && dir.join(file_name(3)).exists());
    assert!(dir.join("notes.txt").exists());
    // The file just written survives even when it is the oldest.
    let left = evict(&dir, 100, Some(2));
    assert_eq!(left, 100);
    assert!(dir.join(file_name(2)).exists() && !dir.join(file_name(3)).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_store_finds_the_longest_aligned_prefix_and_restores_it() {
    let _g = map_guard();
    let cfg = cfg();
    let dir = temp_dir("store");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 42, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    let ident = disk.identity(false, true, 8, 16);
    assert_ne!(
        ident,
        disk.identity(true, true, 8, 16),
        "ablation is part of the identity"
    );
    assert_ne!(ident, disk.identity(false, false, 8, 16), "fused path too");
    assert_ne!(ident, disk.identity(false, true, 4, 16), "and top-k");
    assert_ne!(
        ident,
        disk.identity(false, true, 8, 32),
        "and the chunk size"
    );

    let snap = tokens(64);
    let cache = synthetic_cache(&cfg, 64, 2, 8);
    let (key, poll) = disk.poll(ident, &snap, &[], NEED, false);
    assert_eq!(poll, Poll::Write, "zero idle delay writes at once");
    disk.submit(key, ident, &snap, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    assert_eq!(disk.poll(ident, &snap, &[], NEED, false).1, Poll::OnDisk);
    assert_eq!(
        disk.poll(ident, &snap, &[16], NEED, false).1,
        Poll::Write,
        "another plan"
    );
    assert_eq!(disk.stats().written, 1);

    let mut prompt = snap.clone();
    prompt.extend(tokens(30).iter().map(|t| t + 1));
    let head = prompt.len() - 1;
    let grid = |chunk| ChunkPlan::new(head, chunk, &[]);
    assert_eq!(
        disk.best(ident, &prompt, &grid(16), 0).map(|b| b.0),
        Some(64)
    );
    assert_eq!(
        disk.best(ident, &prompt, &grid(16), 64),
        None,
        "must beat the RAM hit"
    );
    assert_eq!(
        disk.best(ident, &prompt, &grid(32), 0).map(|b| b.0),
        Some(64)
    );
    assert_eq!(
        disk.best(ident, &prompt, &grid(48), 0),
        None,
        "64 is not on a 48 grid"
    );
    // A split point at 64 makes it a boundary of a 48 plan, but the snapshot
    // was computed without splits below 64: still the same chunks.
    let split64 = ChunkPlan::new(head, 48, &[64]);
    assert_eq!(
        disk.best(ident, &prompt, &split64, 0).map(|b| b.0),
        Some(64)
    );
    // A split below 64 changes the chunks under it: no hit.
    let split20 = ChunkPlan::new(head, 16, &[20]);
    assert_eq!(disk.best(ident, &prompt, &split20, 0), None);
    let short = ChunkPlan::new(snap.len() - 1, 16, &[]);
    assert_eq!(
        disk.best(ident, &snap, &short, 0),
        None,
        "a strict prefix only"
    );
    assert_eq!(
        disk.best(ident + 1, &prompt, &grid(16), 0),
        None,
        "other identity"
    );
    let mut diverged = prompt.clone();
    diverged[40] += 1;
    assert_eq!(disk.best(ident, &diverged, &grid(16), 0), None);

    let (len, key) = disk.best(ident, &prompt, &grid(16), 0).unwrap();
    let restored = disk.load(&cfg, ident, &prompt, &[], len, key).unwrap();
    assert_eq!(restored.tokens, 64);
    same(&cache, &restored.cache);

    fs::write(dir.join(file_name(key)), b"garbage").unwrap();
    assert!(disk.load(&cfg, ident, &prompt, &[], len, key).is_none());
    assert!(
        !dir.join(file_name(key)).exists(),
        "a damaged file is deleted"
    );
    assert_eq!(disk.stats().rejected, 1);
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

/// The store separates snapshots by the chunk in their disk identity: a
/// file written under a halved chunk's (8) identity is invisible to the
/// configured chunk's (16) restore. (The engine writes only
/// configured-chunk snapshots; see `persist_choice` in decode.rs.)
#[test]
fn a_snapshot_persists_under_its_own_chunk_identity() {
    let _g = map_guard();
    let cfg = cfg();
    let dir = temp_dir("ownchunk");
    let mut disk = PrefixDisk::open(dir.clone(), 1073741824, 42, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    let snap_ident = disk.identity(false, true, 8, 8);
    let configured = disk.identity(false, true, 8, 16);
    let snap = tokens(64);
    let cache = synthetic_cache(&cfg, 64, 2, 8);
    let (key, poll) = disk.poll(snap_ident, &snap, &[], NEED, false);
    assert_eq!(poll, Poll::Write, "zero idle delay writes at once");
    disk.submit(key, snap_ident, &snap, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    assert!(disk.contains(snap_ident, &snap, &[]));
    assert!(
        !disk.contains(configured, &snap, &[]),
        "not on disk under the configured chunk's identity"
    );
    let mut prompt = snap.clone();
    prompt.extend(tokens(30).iter().map(|t| t + 1));
    let head = prompt.len() - 1;
    assert_eq!(
        disk.best(configured, &prompt, &ChunkPlan::new(head, 16, &[]), 0),
        None,
        "the configured plan must not restore the shrunk chunk's rows"
    );
    assert_eq!(
        disk.best(snap_ident, &prompt, &ChunkPlan::new(head, 8, &[]), 0)
            .map(|b| b.0),
        Some(64),
        "its own chunk plan does"
    );
}

#[test]
fn the_idle_delay_restarts_when_the_longest_snapshot_changes() {
    let dir = temp_dir("idle");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_millis(150)).unwrap();
    disk.set_reserve(0);
    let a = tokens(32);
    let b = tokens(48);
    assert_eq!(disk.poll(1, &a, &[], NEED, false).1, Poll::Waiting);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        disk.poll(1, &b, &[], NEED, false).1,
        Poll::Waiting,
        "a new candidate restarts the clock"
    );
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(disk.poll(1, &b, &[], NEED, false).1, Poll::Waiting);
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(disk.poll(1, &b, &[], NEED, false).1, Poll::Write);
    assert_eq!(
        disk.poll(1, &a, &[], NEED, true).1,
        Poll::Write,
        "shutdown does not wait"
    );
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_file_already_on_disk_does_not_restart_another_candidates_wait() {
    // The engine polls the longest snapshot (on disk) and then the system
    // head on every idle tick; the first poll must leave the head's clock.
    let dir = temp_dir("two");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_millis(150)).unwrap();
    disk.set_reserve(0);
    let longest = tokens(48);
    let head = tokens(32);
    fs::write(dir.join(file_name(key_of(1, &longest, &[]))), b"x").unwrap();
    assert_eq!(disk.poll(1, &head, &[], NEED, false).1, Poll::Waiting);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(disk.poll(1, &longest, &[], NEED, false).1, Poll::OnDisk);
    assert_eq!(disk.poll(1, &head, &[], NEED, false).1, Poll::Waiting);
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(disk.poll(1, &longest, &[], NEED, false).1, Poll::OnDisk);
    assert_eq!(disk.poll(1, &head, &[], NEED, false).1, Poll::Write);
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn poll_and_submit_agree_on_room() {
    let cfg = cfg();
    let dir = temp_dir("agree");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    let cache = synthetic_cache(&cfg, 16, 2, 8);
    let t = tokens(16);
    let image = cache.to_image().unwrap();
    let need = image.nbytes() as u64;
    assert_eq!(disk.poll(1, &t, &[], need, true).1, Poll::Write);
    assert_eq!(disk.submit(7, 1, &t, &[], image, true), Ok(()));
    // The gate and the exact test refuse together once the volume would not
    // keep the reserve.
    disk.set_reserve(u64::MAX);
    let image = cache.to_image().unwrap();
    let need = image.nbytes() as u64;
    assert_eq!(disk.poll(1, &t, &[], need, true).1, Poll::NoRoom);
    assert_eq!(disk.submit(7, 1, &t, &[], image, true), Err(Poll::NoRoom));
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_volume_short_on_space_gets_no_snapshot() {
    let cfg = cfg();
    let dir = temp_dir("room");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).unwrap();
    let t = tokens(16);
    disk.set_reserve(u64::MAX);
    assert_eq!(disk.poll(1, &t, &[], NEED, true).1, Poll::NoRoom);
    // The submit test is the same one, on the exact image.
    let image = synthetic_cache(&cfg, 16, 2, 8).to_image().unwrap();
    assert_eq!(disk.submit(9, 1, &t, &[], image, true), Err(Poll::NoRoom));
    disk.set_reserve(0);
    assert_eq!(disk.poll(1, &t, &[], NEED, true).1, Poll::Write);
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_snapshot_larger_than_the_budget_is_not_written() {
    let cfg = cfg();
    let dir = temp_dir("budget");
    let mut disk = PrefixDisk::open(dir.clone(), 100, 1, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    let t = tokens(16);
    let image = synthetic_cache(&cfg, 16, 2, 8).to_image().unwrap();
    let need = image.nbytes() as u64;
    assert!(need > disk.budget());
    // The gate refuses it before the export, so the idle tick does not copy
    // the cache out every time.
    assert_eq!(disk.poll(5, &t, &[], need, true).1, Poll::NoRoom);
    assert_eq!(disk.submit(5, 1, &t, &[], image, true), Err(Poll::NoRoom));
    disk.flush();
    assert!(!dir.join(file_name(5)).exists());
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

/// Write and read cost at the size of a 50k-token coding-agent snapshot:
/// `cargo test --release -p tachyon-engine --lib disk_cost -- --ignored --nocapture`
#[test]
#[ignore]
fn disk_cost_at_50k_tokens() {
    let cfg = cfg();
    let len = 50_176;
    let (heads, head_dim) = (2, 256);
    let t0 = Instant::now();
    let cache = synthetic_cache(&cfg, len, heads, head_dim);
    for a in cache.arrays() {
        a.eval().unwrap();
    }
    println!("build synthetic cache: {:.2} s", t0.elapsed().as_secs_f64());
    let t = tokens(len);
    let dir = temp_dir("cost");

    let t0 = Instant::now();
    let image = cache.to_image().unwrap();
    let export = t0.elapsed().as_secs_f64();
    let gb = image.nbytes() as f64 / 1e9;
    println!("export to host (MLX thread): {export:.3} s for {gb:.2} GB");

    let t0 = Instant::now();
    let bytes = write_file(&dir, 1, 1, &t, &[], &image).unwrap();
    let write = t0.elapsed().as_secs_f64();
    println!(
        "write file (writer thread): {write:.3} s, {:.2} GB/s, {:.2} GB on disk",
        bytes as f64 / 1e9 / write,
        bytes as f64 / 1e9
    );

    let t0 = Instant::now();
    let back = read_file(&dir.join(file_name(1)), 1, &t, &[]).unwrap();
    let read = t0.elapsed().as_secs_f64();
    println!(
        "read + verify file: {read:.3} s, {:.2} GB/s (page cache warm)",
        bytes as f64 / 1e9 / read
    );

    let t0 = Instant::now();
    let restored = Cache::from_image(&cfg, back).unwrap();
    for a in restored.arrays() {
        a.eval().unwrap();
    }
    println!("rebuild MLX arrays: {:.3} s", t0.elapsed().as_secs_f64());
    same(&cache, &restored);
    let _ = fs::remove_dir_all(&dir);
}

/// `cargo test --release -p tachyon-engine --lib checksum_speed -- --ignored --nocapture`
#[test]
#[ignore]
fn checksum_speed() {
    let data = vec![0x5Au8; 1 << 30];
    let t0 = Instant::now();
    let h = hash_bytes(&data);
    let s = t0.elapsed().as_secs_f64();
    println!("checksum 1 GiB: {s:.3} s ({:.2} GB/s) {h:x}", 1.07 / s);
}

#[cfg(unix)]
#[test]
fn store_files_are_private_and_loose_ones_are_refused() {
    let _g = map_guard();
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let cfg = cfg();
    let dir = temp_dir("perm").join("store");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    assert_eq!(mode(&dir), 0o700);
    let cache = synthetic_cache(&cfg, 32, 2, 8);
    let t = tokens(32);
    let ident = disk.identity(false, true, 8, 1024);
    let key = key_of(ident, &t, &[]);
    disk.submit(key, ident, &t, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    let path = dir.join(file_name(key));
    assert_eq!(mode(&path), 0o600);
    let mut prompt = t.clone();
    prompt.push(1);
    assert!(disk.load(&cfg, ident, &prompt, &[], 32, key).is_some());

    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(disk.load(&cfg, ident, &prompt, &[], 32, key).is_none());
    assert!(path.exists(), "skipped, not deleted");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(disk.load(&cfg, ident, &prompt, &[], 32, key).is_some());
    drop(disk);

    fs::set_permissions(&dir, fs::Permissions::from_mode(0o770)).unwrap();
    assert!(PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).is_none());
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let _ = fs::remove_dir_all(dir.parent().unwrap());
}

/// Tests that count live snapshot mappings (a process-wide counter) or map
/// files hold this, so the counts are their own.
fn map_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// The last array lets go of the mapping when its command buffer completes,
/// on a Metal thread: wait a moment for the count to settle.
fn maps_settle_at(want: u64) -> u64 {
    let t0 = Instant::now();
    while tachyon_mlx::snapshot_maps_live() != want && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    tachyon_mlx::snapshot_maps_live()
}

#[test]
fn a_mapped_restore_is_byte_identical_to_the_read_path() {
    let _g = map_guard();
    let cfg = cfg();
    let cache = synthetic_cache(&cfg, 40, 2, 16);
    let t = tokens(40);
    let dir = temp_dir("mapped");
    write_file(&dir, 5, 21, &t, &[9], &cache.to_image().unwrap()).unwrap();
    let path = dir.join(file_name(5));
    let read = Cache::from_image(&cfg, read_file(&path, 21, &t, &[9]).unwrap()).unwrap();

    let base = tachyon_mlx::snapshot_maps_live();
    let mut phases = Phases::default();
    let (map, image) = match map_file(&path, 21, &t, &[9], &mut phases) {
        Ok(v) => v,
        Err(MapError::Bad(e)) => panic!("rejected: {e}"),
        Err(MapError::Unmapped(e)) => panic!("not mapped: {e}"),
    };
    assert!(phases.mapped && phases.bytes == fs::metadata(&path).unwrap().len());
    let mapped = Cache::from_mapped_image(&cfg, image, &map).unwrap();
    drop(map);
    assert_eq!(
        tachyon_mlx::snapshot_maps_live(),
        base + 1,
        "the arrays hold the file"
    );
    same(&read, &mapped);
    same(&cache, &mapped);

    // It appends like the read-path cache: the first append copies the
    // mapped buffers into fresh ones (never written in place).
    let before = fs::read(&path).unwrap();
    let (mut a, mut b) = (read, mapped);
    let first = a.layers.iter().position(|l| l.kv.is_some()).unwrap();
    a.reserve(64);
    b.reserve(64);
    let k = array(&[1, 2, 3, 16], DType::BF16, 501);
    let v = array(&[1, 2, 3, 16], DType::BF16, 502);
    let (ka, va) = a.layers[first].kv.as_mut().unwrap().append(&k, &v).unwrap();
    let (kb, vb) = b.layers[first].kv.as_mut().unwrap().append(&k, &v).unwrap();
    assert_eq!(ka.to_bytes().unwrap(), kb.to_bytes().unwrap());
    assert_eq!(va.to_bytes().unwrap(), vb.to_bytes().unwrap());
    drop((ka, va, kb, vb));
    assert_eq!(
        fs::read(&path).unwrap(),
        before,
        "the file is never written"
    );
    drop(b);
    assert_eq!(maps_settle_at(base), base);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_file_is_rejected_through_the_mapped_path() {
    let _g = map_guard();
    let cfg = cfg();
    let cache = synthetic_cache(&cfg, 32, 2, 8);
    let t = tokens(32);
    let dir = temp_dir("mapped-damage");
    write_file(&dir, 3, 11, &t, &[7], &cache.to_image().unwrap()).unwrap();
    let path = dir.join(file_name(3));
    let good = fs::read(&path).unwrap();
    let base = tachyon_mlx::snapshot_maps_live();
    let rejected = |want: &str| match map_file(&path, 11, &t, &[7], &mut Phases::default()) {
        Err(MapError::Bad(_)) => {}
        Err(MapError::Unmapped(e)) => panic!("{want}: not mapped: {e}"),
        Ok(_) => panic!("{want}: accepted"),
    };
    // Header and tensor-header bytes, padding, tensor data, the checksum.
    let data = good.len() / 2;
    for at in [
        0usize,
        9,
        20,
        40,
        16384 + 3,
        data,
        good.len() - 20,
        good.len() - 1,
    ] {
        let mut bad = good.clone();
        bad[at] ^= 0x40;
        fs::write(&path, &bad).unwrap();
        rejected(&format!("flip at {at}"));
    }
    for cut in [7usize, 30, 16384, data, good.len() - 1] {
        fs::write(&path, &good[..cut]).unwrap();
        rejected(&format!("cut at {cut}"));
    }
    let mut longer = good.clone();
    longer.push(0);
    fs::write(&path, &longer).unwrap();
    rejected("trailing byte");
    fs::write(&path, b"").unwrap();
    rejected("empty file");
    assert_eq!(maps_settle_at(base), base, "no mapping outlives a refusal");

    // Through the store: the damaged file is deleted, like on the read path.
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    disk.set_mapped(true);
    let ident = disk.identity(false, true, 8, 1024);
    let key = key_of(ident, &t, &[]);
    disk.submit(key, ident, &t, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    let path = dir.join(file_name(key));
    let mut bad = fs::read(&path).unwrap();
    let at = bad.len() - 100;
    bad[at] ^= 1;
    fs::write(&path, &bad).unwrap();
    let mut prompt = t.clone();
    prompt.push(1);
    assert!(disk.load(&cfg, ident, &prompt, &[], 32, key).is_none());
    assert!(!path.exists(), "a damaged file is deleted");
    assert_eq!(disk.stats().rejected, 1);
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_evicted_snapshot_is_unmapped_when_its_arrays_go() {
    let _g = map_guard();
    let cfg = cfg();
    let dir = temp_dir("mapped-release");
    let mut disk = PrefixDisk::open(dir.clone(), 1 << 30, 1, Duration::from_secs(0)).unwrap();
    disk.set_reserve(0);
    disk.set_mapped(true);
    let cache = synthetic_cache(&cfg, 48, 2, 8);
    let t = tokens(48);
    let ident = disk.identity(false, true, 8, 1024);
    let key = key_of(ident, &t, &[]);
    disk.submit(key, ident, &t, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    let mut prompt = t.clone();
    prompt.push(1);
    let base = tachyon_mlx::snapshot_maps_live();
    let restored = disk.load(&cfg, ident, &prompt, &[], 48, key).unwrap();
    assert_eq!(
        tachyon_mlx::snapshot_maps_live(),
        base + 1,
        "restored through a mapping"
    );
    // A RAM snapshot shares the arrays (`remember_prefix` after a restore).
    let ram = restored.cache.try_clone().unwrap();
    evict(&dir, 0, None);
    assert!(!dir.join(file_name(key)).exists(), "evicted while in use");
    same(&cache, &restored.cache);
    drop(restored);
    assert_eq!(
        tachyon_mlx::snapshot_maps_live(),
        base + 1,
        "the RAM snapshot holds it"
    );
    same(&cache, &ram);
    drop(ram);
    assert_eq!(maps_settle_at(base), base, "unmapped with the last array");

    // The read path maps nothing.
    disk.set_mapped(false);
    disk.submit(key, ident, &t, &[], cache.to_image().unwrap(), true)
        .unwrap();
    disk.flush();
    let restored = disk.load(&cfg, ident, &prompt, &[], 48, key).unwrap();
    assert_eq!(tachyon_mlx::snapshot_maps_live(), base);
    same(&cache, &restored.cache);
    drop(disk);
    let _ = fs::remove_dir_all(&dir);
}

/// Variables the model and MLX crates read that leave the bits of a prefilled
/// state alone: speed, memory and cache knobs (the expert cache is bit-exact),
/// paths, logs, timing probes and test gates, decode-time drafting, and
/// switches the identity covers another way (the ablation sidecar by content,
/// the ANE knobs when the ANE prefill is on, the chunk the budget picks).
/// ZAYA has no snapshot keyed by this identity.
const NOT_NUMERICS_ENV: &[&str] = &[
    "TACHYON_ABLATION",
    "TACHYON_ABLATION_ANY_CHECKPOINT",
    "TACHYON_ANE_DIR",
    "TACHYON_ANE_PREFILL",
    "TACHYON_ANE_RATIO",
    "TACHYON_ANE_S",
    "TACHYON_CACHE_LIMIT_MB",
    "TACHYON_DET_LAYERS",
    "TACHYON_DET_VERBOSE",
    // Drafters: the model only checks whether one is named (expert warm-up
    // after its load); a DFlash prefill is the plain prefill with captures,
    // and the draft's precision changes acceptance, not the target's bits.
    "TACHYON_DFLASH",
    "TACHYON_DFLASH_BITS",
    "TACHYON_MAX_CONTEXT",
    "TACHYON_MEM_BUDGET",
    "TACHYON_MLOCK_WEIGHTS",
    "TACHYON_MOE_HALF_LIFE",
    "TACHYON_MOE_LOOKAHEAD",
    "TACHYON_MOE_LOOKAHEAD_K",
    "TACHYON_MOE_POLICY",
    "TACHYON_MOE_PREFETCH_MB",
    "TACHYON_MOE_SIDE",
    "TACHYON_MOE_SORTED",
    "TACHYON_MOE_SPECULATE",
    "TACHYON_MOE_SPEC_LAG",
    "TACHYON_MOE_SPEC_MISS",
    "TACHYON_MOE_TRACE",
    "TACHYON_MOE_WARM",
    // An MTP prefill does not use the prefix store.
    "TACHYON_MTP",
    "TACHYON_PLE_CACHE_MB",
    "TACHYON_PLE_READERS",
    "TACHYON_PREFIX_SLOTS",
    "TACHYON_PROFILE_BUILD_LOG",
    "TACHYON_QSA_DUMP",
    "TACHYON_QWEN4_DIR",
    "TACHYON_ROUTE_COUNTS",
    "TACHYON_RUN_QWEN35",
    "TACHYON_RUN_QWEN4",
    "TACHYON_RUN_ZAYA",
    "TACHYON_SORTED_DISTS",
    "TACHYON_SORTED_ONLY",
    "TACHYON_SORTED_S",
    "TACHYON_TOKENIZER",
    // Where the rows verify splits its graph for the GPU: evaluation
    // boundaries change no kernel, and verify runs at decode, not prefill.
    "TACHYON_VERIFY_EVAL_LAYERS",
    "TACHYON_WEIGHTS_ALIGNED",
    "TACHYON_WEIGHTS_MMAP",
    "TACHYON_WIRED_MB",
    "TACHYON_ZAYA_BITS",
    "TACHYON_ZAYA_DIR",
    "TACHYON_ZAYA_EXPERT_BITS",
    "TACHYON_ZAYA_GROUP",
    "TACHYON_ZAYA_HEAD_BITS",
];

/// Every `"TACHYON_..."` string literal in the Rust, C++ and Objective-C
/// sources under `dir` (the MLX bridge reads some in C++).
fn env_literals(dir: &Path, out: &mut std::collections::BTreeSet<String>) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            env_literals(&path, out);
        } else if path.extension().is_some_and(|e| {
            ["rs", "cc", "cpp", "h", "hpp", "m", "mm"].contains(&e.to_str().unwrap_or(""))
        }) {
            file_literals(&path, out);
        }
    }
}

fn file_literals(path: &Path, out: &mut std::collections::BTreeSet<String>) {
    let text = fs::read_to_string(path).unwrap();
    for (at, _) in text.match_indices("\"TACHYON_") {
        let name: String = text[at + 1..]
            .chars()
            .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
            .collect();
        if text[at + 1 + name.len()..].starts_with('"') {
            out.insert(name);
        }
    }
}

#[test]
fn every_model_variable_is_classified_for_the_prefix_identity() {
    let rust = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut read = std::collections::BTreeSet::new();
    env_literals(&rust.join("tachyon-model/src"), &mut read);
    env_literals(&rust.join("tachyon-mlx/src"), &mut read);
    // The model's memory plan lives in tachyon-core, without MLX, so the
    // desktop can run it too; the model reads its variables through it.
    file_literals(&rust.join("tachyon-core/src/memory_plan.rs"), &mut read);
    read.remove("TACHYON_NUMERICS_SRC");
    let unclassified: Vec<_> = read
        .iter()
        .filter(|v| !NUMERICS_ENV.contains(&v.as_str()) && !NOT_NUMERICS_ENV.contains(&v.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "add each to NUMERICS_ENV (prefix_store.rs) if it can change the bits of a prefill, \
         else to NOT_NUMERICS_ENV: {unclassified:?}"
    );
    let both: Vec<_> = NUMERICS_ENV
        .iter()
        .filter(|v| NOT_NUMERICS_ENV.contains(v))
        .collect();
    assert!(both.is_empty(), "classified both ways: {both:?}");
    let stale: Vec<_> = NOT_NUMERICS_ENV
        .iter()
        .filter(|v| !read.contains(**v))
        .collect();
    assert!(
        stale.is_empty(),
        "no longer read by the model or MLX crates: {stale:?}"
    );
}
