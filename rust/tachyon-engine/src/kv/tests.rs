//! Prefix-cache unit and property-style invariant tests.
//!
//! Geometry: 2 KV layers, 2 KV heads, head_dim 32, bf16, 8 tokens per block.
//! Every fixture therefore uses 8-token block boundaries, and the pool sizes
//! below are chosen so a failing refcount shows up as a free-list change.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::cache::{BlockId, BlockPool, BlockTable, CacheError, CoW, KvLayout};

use super::{PREFIX_HASH_SEED, PrefixCache, hash_tokens};

fn layout() -> KvLayout {
    KvLayout::new(2, 2, 32, 2, 8).unwrap()
}

fn mk_pool(blocks: usize) -> Rc<RefCell<BlockPool>> {
    Rc::new(RefCell::new(BlockPool::new(&layout(), blocks).unwrap()))
}

fn table(pool: &Rc<RefCell<BlockPool>>, capacity_tokens: usize) -> BlockTable {
    BlockTable::from_pool(Rc::clone(pool), capacity_tokens).unwrap()
}

fn filled(pool: &Rc<RefCell<BlockPool>>, tokens: usize) -> BlockTable {
    let mut t = table(pool, 512);
    t.append(tokens).unwrap();
    t
}

fn free(pool: &Rc<RefCell<BlockPool>>) -> usize {
    pool.borrow().free_blocks()
}

#[test]
fn hash_chain_is_deterministic_and_position_sensitive() {
    let hash = hash_tokens(PREFIX_HASH_SEED, &[1, 2, 3]);
    assert_eq!(hash, hash_tokens(PREFIX_HASH_SEED, &[1, 2, 3]));
    assert_ne!(hash, hash_tokens(PREFIX_HASH_SEED, &[1, 2, 4]));
    assert_ne!(hash, PREFIX_HASH_SEED);
    assert_ne!(hash_tokens(hash, &[4]), hash);
    assert_eq!(hash_tokens(hash, &[]), hash);
}

#[test]
fn insert_registers_prefix_without_copying() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();

    cache.insert(0x1234, &src, 24).unwrap(); // 3 blocks

    let entry = cache.entry(0x1234, 24).unwrap();
    assert_eq!(entry.hash(), 0x1234);
    assert_eq!(entry.tokens(), 24);
    assert_eq!(entry.blocks(), &src.blocks()[..3]);
    assert_eq!(cache.blocks_held(), 3);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.stats().inserts(), 1);

    // No block allocated by registration: the source already owns all five.
    assert_eq!(pool.borrow().in_use_blocks(), 5);
    assert_eq!(free(&pool), 11);
    assert_eq!(pool.borrow().ref_count(src.blocks()[0]).unwrap(), 2);

    // A peek is not a hit, and exact `(hash, tokens)` keys do not alias.
    assert!(cache.entry(0x1234, 25).is_none());
    assert_eq!(cache.stats().hits(), 0);
}

#[test]
fn prefix_hit_is_zero_copy() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40);
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();
    cache.insert(0x99, &src, 32).unwrap();

    let before = free(&pool);
    let child = cache.fork_prefix(0x99, 32).unwrap().unwrap();

    assert_eq!(child.len(), 32);
    assert_eq!(child.blocks(), &src.blocks()[..4]);
    assert_eq!(free(&pool), before, "a hit must not allocate");
    assert_eq!(pool.borrow().in_use_blocks(), 5);

    let stats = cache.stats();
    assert_eq!(stats.hits(), 1);
    assert_eq!(stats.reused_tokens(), 32);
    assert_eq!(stats.blocks_saved(), 4);
    // Three owners of block 0: source, cache entry, fork.
    assert_eq!(pool.borrow().ref_count(src.blocks()[0]).unwrap(), 3);
}

#[test]
fn cow_on_shared_partial_tail() {
    let pool = mk_pool(16);
    let src = filled(&pool, 20); // 3 blocks, last one half full
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();
    cache.insert(0x77, &src, 20).unwrap();

    let mut child = cache.fork_prefix(0x77, 20).unwrap().unwrap();
    let shared = src.block_at(19).unwrap();
    assert_eq!(child.block_at(19).unwrap(), shared);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 3);

    let before = free(&pool);
    let cow = child.ensure_writable(19).unwrap();
    let CoW::Copied { from, to } = cow else {
        panic!("expected a shared block, got {cow:?}");
    };
    assert_eq!(from, shared);
    assert_ne!(to, shared);
    assert_eq!(free(&pool), before - 1);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2); // source + entry
    assert_eq!(pool.borrow().ref_count(to).unwrap(), 1);

    // The source and the cache entry keep the original bytes.
    assert_eq!(src.block_at(19).unwrap(), shared);
    assert_eq!(child.block_at(19).unwrap(), to);
    assert_eq!(child.len(), 20);
    assert_eq!(child.ensure_writable(19).unwrap(), CoW::Exclusive);

    // Appending inside the copied block needs no allocation; crossing the
    // boundary allocates one block for the child only.
    child.append(1).unwrap();
    assert_eq!(child.len(), 21);
    assert_eq!(child.blocks().len(), 3);
    assert_eq!(free(&pool), before - 1);

    child.append(8).unwrap();
    assert_eq!(child.len(), 29);
    assert_eq!(child.blocks().len(), 4);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2);
    assert_eq!(src.block_at(19).unwrap(), shared);
}

#[test]
fn fork_isolation_parent_blocks_untouched() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40);
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();
    cache.insert(0x55, &src, 24).unwrap();

    let parent_blocks: Vec<BlockId> = src.blocks().to_vec();
    let entry_blocks: Vec<BlockId> = cache.entry(0x55, 24).unwrap().blocks().to_vec();
    let mut child = cache.fork_prefix(0x55, 24).unwrap().unwrap();

    child.ensure_writable(23).unwrap();
    child.append(5).unwrap();
    child.rollback(2).unwrap();
    child.reset();

    assert_eq!(src.blocks(), &parent_blocks[..]);
    assert_eq!(cache.entry(0x55, 24).unwrap().blocks(), &entry_blocks[..]);
    assert_eq!(src.len(), 40);
}

#[test]
fn eviction_releases_only_unreferenced_blocks() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();
    cache.insert(0xE1, &src, 24).unwrap();
    let child = cache.fork_prefix(0xE1, 24).unwrap().unwrap();

    let before = free(&pool);
    assert_eq!(before, 11);

    assert_eq!(cache.evict_lru(3), 3);
    assert!(cache.is_empty());
    assert_eq!(cache.blocks_held(), 0);
    // The source and the fork still own every block, so nothing is freed.
    assert_eq!(free(&pool), before);

    let stats = cache.stats();
    assert_eq!(stats.evictions(), 1);
    assert_eq!(stats.evicted_blocks(), 3);

    drop(child);
    assert_eq!(free(&pool), before);
    drop(src);
    assert_eq!(free(&pool), 16);
}

#[test]
fn lru_evicts_least_recently_used_entry() {
    let pool = mk_pool(24);
    let a = filled(&pool, 32); // 4 blocks
    let b = filled(&pool, 32); // 4 blocks
    let mut cache = PrefixCache::new(Rc::clone(&pool), 8).unwrap();

    cache.insert(0xAA, &a, 32).unwrap();
    cache.insert(0xBB, &b, 32).unwrap();
    // Touch A so B becomes the LRU entry.
    let _hit = cache.fork_prefix(0xAA, 32).unwrap().unwrap();

    cache.insert(0xCC, &a, 32).unwrap(); // 4 blocks, evicts one entry

    assert!(cache.entry(0xBB, 32).is_none());
    assert!(cache.entry(0xAA, 32).is_some());
    assert!(cache.entry(0xCC, 32).is_some());
    assert_eq!(cache.blocks_held(), 8);
    assert_eq!(cache.stats().evictions(), 1);
}

#[test]
fn capacity_and_validation_errors_are_values() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks

    match PrefixCache::new(Rc::clone(&pool), 0) {
        Ok(_) => panic!("zero-block cache must be rejected"),
        Err(err) => assert_eq!(err, CacheError::InvalidLayout("prefix cache_blocks = 0")),
    }

    let mut cache = PrefixCache::new(Rc::clone(&pool), 2).unwrap();
    assert_eq!(
        cache.insert(1, &src, 24).unwrap_err(),
        CacheError::CapacityExceeded {
            requested: 3,
            limit: 2,
        }
    );
    assert!(cache.is_empty());
    assert_eq!(cache.blocks_held(), 0);
    assert_eq!(cache.evict_lru(8), 0);

    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();
    assert_eq!(
        cache.insert(1, &src, 0).unwrap_err(),
        CacheError::InvalidLayout("prefix tokens = 0")
    );
    assert_eq!(
        cache.insert(1, &src, 41).unwrap_err(),
        CacheError::TokenOutOfRange { token: 41, len: 40 }
    );

    let other = mk_pool(4);
    let foreign = filled(&other, 8);
    assert_eq!(
        cache.insert(1, &foreign, 8).unwrap_err(),
        CacheError::InvalidLayout("prefix source pool mismatch")
    );

    assert!(cache.fork_prefix(404, 8).unwrap().is_none());
    assert_eq!(cache.stats().misses(), 1);
    assert_eq!(cache.stats().hit_rate(), Some(0.0));
}

#[test]
fn replacing_entry_keeps_budget_and_refcounts() {
    let pool = mk_pool(16);
    let mut src = filled(&pool, 40);
    let mut cache = PrefixCache::new(Rc::clone(&pool), 8).unwrap();

    cache.insert(7, &src, 24).unwrap();
    assert_eq!(pool.borrow().ref_count(src.blocks()[0]).unwrap(), 2);
    assert_eq!(cache.blocks_held(), 3);

    src.rollback(16).unwrap(); // keep 24 tokens
    cache.insert(7, &src, 24).unwrap();

    assert_eq!(cache.blocks_held(), 3);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.stats().inserts(), 2);
    assert_eq!(pool.borrow().ref_count(src.blocks()[0]).unwrap(), 2);
    assert_eq!(free(&pool), 13); // 3 blocks live, 2 rolled back
}

#[test]
fn clear_and_drop_release_cache_refs() {
    let pool = mk_pool(8);
    let src = filled(&pool, 16); // 2 blocks
    {
        let mut cache = PrefixCache::new(Rc::clone(&pool), 8).unwrap();
        cache.insert(1, &src, 8).unwrap();
        cache.insert(2, &src, 16).unwrap();
        assert_eq!(cache.blocks_held(), 3);
        assert_eq!(free(&pool), 6);

        cache.clear();
        assert_eq!(cache.blocks_held(), 0);
        assert_eq!(free(&pool), 6); // source still owns both blocks
        assert_eq!(pool.borrow().ref_count(src.blocks()[0]).unwrap(), 1);
    }
    drop(src);
    assert_eq!(free(&pool), 8);
}

#[test]
fn chained_hashes_hit_every_block_boundary() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks
    let tokens: Vec<u32> = (0..40).collect();
    let mut cache = PrefixCache::new(Rc::clone(&pool), 16).unwrap();

    assert_eq!(
        cache.insert_chain(&src, PREFIX_HASH_SEED, &tokens).unwrap(),
        5
    );
    assert_eq!(cache.len(), 5);
    assert_eq!(cache.blocks_held(), 15); // 1 + 2 + 3 + 4 + 5

    let mut hash = PREFIX_HASH_SEED;
    hash = hash_tokens(hash, &tokens[..8]);
    let child = cache.fork_prefix(hash, 8).unwrap().unwrap();
    assert_eq!(child.blocks(), &src.blocks()[..1]);
    assert_eq!(child.len(), 8);
    assert_eq!(cache.stats().hits(), 1);

    assert_eq!(
        cache
            .insert_chain(&src, PREFIX_HASH_SEED, &tokens[..39])
            .unwrap_err(),
        CacheError::InvalidLayout("prefix token ids mismatch")
    );
}

/// Small deterministic PRNG for the property-style invariant sweeps.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound.max(1)
    }
}

/// Every live block's pool refcount must equal the number of owners that list
/// it: live tables, forks, and cache entries.
fn check_owners(
    pool: &Rc<RefCell<BlockPool>>,
    cache: &PrefixCache,
    tables: &[Option<BlockTable>],
    forks: &[BlockTable],
) {
    let mut expected: HashMap<BlockId, u32> = HashMap::new();
    for table in tables.iter().flatten().chain(forks.iter()) {
        for &id in table.blocks() {
            *expected.entry(id).or_insert(0) += 1;
        }
    }
    let keys: Vec<(u64, usize)> = cache.keys().collect();
    let mut held = 0;
    for key in keys {
        let entry = cache.entry(key.0, key.1).expect("key must resolve");
        held += entry.blocks().len();
        for &id in entry.blocks() {
            *expected.entry(id).or_insert(0) += 1;
        }
    }
    assert_eq!(held, cache.blocks_held());

    let pool = pool.borrow();
    for (id, &refs) in &expected {
        assert_eq!(
            pool.ref_count(*id).unwrap(),
            refs,
            "refcount mismatch for {id:?}"
        );
    }
    assert_eq!(expected.len(), pool.in_use_blocks());
    assert_eq!(
        pool.free_blocks() + pool.in_use_blocks(),
        pool.capacity_blocks()
    );
}

#[test]
fn property_refcounts_match_all_owners() {
    for seed in [1u64, 0x9E37_79B9_7F4A_7C15, 0xDEAD_BEEF] {
        let pool = mk_pool(64);
        let mut rng = Rng(seed);
        let mut cache = PrefixCache::new(Rc::clone(&pool), 48).unwrap();
        let mut tables: Vec<Option<BlockTable>> = (0..3).map(|_| Some(table(&pool, 512))).collect();
        let mut forks: Vec<BlockTable> = Vec::new();

        for _step in 0..500 {
            let idx = rng.below(3) as usize;
            if tables[idx].is_none() {
                tables[idx] = Some(table(&pool, 512));
            }
            match rng.below(8) {
                0 => {
                    let n = 1 + rng.below(16) as usize;
                    let _ = tables[idx].as_mut().unwrap().append(n);
                }
                1 => {
                    let table = tables[idx].as_mut().unwrap();
                    let n = 1 + rng.below(table.len().max(1) as u64) as usize;
                    let n = n.min(table.len());
                    let _ = table.rollback(n);
                }
                2 => {
                    let table = tables[idx].as_ref().unwrap();
                    let tokens = ((1 + rng.below(8)) as usize) * 8;
                    if tokens <= table.len() {
                        let _ = cache.insert(rng.next(), table, tokens);
                    }
                }
                3 => {
                    let table = tables[idx].as_ref().unwrap();
                    let ids = vec![rng.next() as u32; table.len()];
                    let _ = cache.insert_chain(table, rng.next(), &ids);
                }
                4 => {
                    let keys: Vec<(u64, usize)> = cache.keys().collect();
                    if !keys.is_empty() {
                        let (hash, tokens) = keys[rng.below(keys.len() as u64) as usize];
                        if let Ok(Some(mut fork)) = cache.fork_prefix(hash, tokens) {
                            if rng.below(2) == 0 {
                                let _ = fork.ensure_writable(tokens - 1);
                            }
                            if rng.below(2) == 0 {
                                let _ = fork.append(1 + rng.below(8) as usize);
                            }
                            forks.push(fork);
                            if forks.len() > 4 {
                                forks.remove(0);
                            }
                        }
                    }
                }
                5 => {
                    let _ = cache.evict_lru(rng.below(12) as usize);
                }
                6 => {
                    let keys: Vec<(u64, usize)> = cache.keys().collect();
                    if !keys.is_empty() {
                        let (hash, tokens) = keys[rng.below(keys.len() as u64) as usize];
                        cache.remove(hash, tokens);
                    }
                }
                _ => tables[idx] = None,
            }
            check_owners(&pool, &cache, &tables, &forks);
        }

        drop(forks);
        drop(tables);
        drop(cache);
        assert_eq!(free(&pool), 64, "seed {seed} leaked pool blocks");
    }
}

#[test]
fn property_cow_after_fork_isolates_every_prefix_length() {
    for tokens in 1..=48usize {
        let pool = mk_pool(96);
        let src = filled(&pool, 96); // 12 blocks
        let mut cache = PrefixCache::new(Rc::clone(&pool), 96).unwrap();
        cache.insert(tokens as u64, &src, tokens).unwrap();

        let mut child = cache.fork_prefix(tokens as u64, tokens).unwrap().unwrap();
        let parent_blocks: Vec<BlockId> = src.blocks().to_vec();

        let tail = tokens - 1;
        let shared = src.block_at(tail).unwrap();
        let cow = child.ensure_writable(tail).unwrap();
        assert!(
            matches!(cow, CoW::Copied { from, .. } if from == shared),
            "prefix {tokens}: expected copy-on-write, got {cow:?}"
        );
        assert_ne!(child.block_at(tail).unwrap(), shared);
        assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2); // source + entry

        // The parent's geometry is untouched by the child's allocation and by
        // any later append that crosses a block boundary.
        child.append(8).unwrap();
        assert_eq!(src.blocks(), &parent_blocks[..]);
        assert_eq!(child.len(), tokens + 8);
        assert_eq!(
            cache.entry(tokens as u64, tokens).unwrap().blocks(),
            &parent_blocks[..(tokens.div_ceil(8))]
        );
    }
}
