//! Radix prefix-cache unit and property-style invariant tests.
//!
//! Geometry is the same fixture as the hash cache tests: 2 KV layers, 2 KV
//! heads, head_dim 32, bf16, 8 tokens per block.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use crate::cache::{BlockPool, BlockTable, CacheError, CoW, KvLayout};

use super::super::PREFIX_HASH_SEED;
use super::{RadixCache, RadixError, SsdSpan, Tier};

fn layout() -> KvLayout {
    KvLayout::new(2, 2, 32, 2, 8).unwrap()
}

fn mk_pool(blocks: usize) -> Rc<RefCell<BlockPool>> {
    Rc::new(RefCell::new(BlockPool::new(&layout(), blocks).unwrap()))
}

fn filled(pool: &Rc<RefCell<BlockPool>>, tokens: usize) -> BlockTable {
    let mut table = BlockTable::from_pool(Rc::clone(pool), 512).unwrap();
    table.append(tokens).unwrap();
    table
}

fn free(pool: &Rc<RefCell<BlockPool>>) -> usize {
    pool.borrow().free_blocks()
}

fn span(pool: &Rc<RefCell<BlockPool>>, blocks: usize) -> SsdSpan {
    SsdSpan::new(0, blocks as u64 * pool.borrow().block_bytes() as u64)
}

#[test]
fn longest_prefix_match_ignores_shorter_payloads() {
    let pool = mk_pool(64);
    let src = filled(&pool, 96); // 12 blocks
    let mut cache = RadixCache::new(Rc::clone(&pool), 64, 1 << 20).unwrap();
    let tokens: Vec<u32> = (100..196).collect();

    cache.insert(&tokens[..8], &src, 8).unwrap();
    cache.insert(&tokens[..16], &src, 16).unwrap();
    cache.insert(&tokens[..24], &src, 24).unwrap();

    // A query longer than the longest cached prefix returns the deepest
    // payload, not a miss and not the shortest one.
    let matched = cache.match_prefix(&tokens[..20]).unwrap();
    assert_eq!(matched.tokens(), 16);
    assert_eq!(matched.tier(), Tier::Ram);
    assert_eq!(cache.blocks(matched).unwrap(), &src.blocks()[..2]);

    // Exactly on a payload boundary.
    assert_eq!(cache.match_prefix(&tokens[..24]).unwrap().tokens(), 24);
    // Shorter than the first payload: no prefix was cached.
    assert!(cache.match_prefix(&tokens[..7]).is_none());
    // Divergent tail still matches the shared prefix.
    let mut divergent = tokens[..8].to_vec();
    divergent.push(9);
    assert_eq!(cache.match_prefix(&divergent).unwrap().tokens(), 8);

    let fork = cache.fork_prefix(&tokens[..20]).unwrap().unwrap();
    assert_eq!(fork.len(), 16);
    assert_eq!(fork.blocks(), &src.blocks()[..2]);
    assert_eq!(cache.stats().splits(), 0);
    cache.check_invariants().unwrap();

    // Caching fewer tokens than the path length keys only the prefix.
    let other: Vec<u32> = (500..516).collect();
    cache.insert(&other, &src, 8).unwrap();
    assert_eq!(cache.match_prefix(&other).unwrap().tokens(), 8);
    assert_eq!(cache.len(), 4);
}

#[test]
fn branch_split_shares_common_prefix() {
    let pool = mk_pool(32);
    let src = filled(&pool, 48);
    let mut cache = RadixCache::new(Rc::clone(&pool), 32, 1 << 20).unwrap();

    let first = [1u32, 2, 3, 4, 5, 6];
    let second = [1u32, 2, 9, 9, 9];
    cache.insert(&first, &src, first.len()).unwrap();
    cache.insert(&second, &src, second.len()).unwrap();

    assert_eq!(cache.stats().splits(), 1);
    assert_eq!(cache.node_count(), 4); // root + [1,2] + [3..6] + [9,9,9]
    assert_eq!(cache.len(), 2);

    let matched = cache.match_prefix(&[1, 2, 9, 9, 9, 7]).unwrap();
    assert_eq!(matched.tokens(), 5);
    let node = &cache.nodes[matched.node];
    assert_eq!(node.tokens, vec![9, 9, 9]);
    assert_eq!(node.depth, 5);
    // The split node itself is a pure branch: no payload.
    let branch = cache
        .nodes
        .iter()
        .find(|node| node.tokens == vec![1, 2])
        .expect("split branch must exist");
    assert!(branch.payload.is_none());
    assert_eq!(branch.children.len(), 2);

    // A payload can live on an internal node created by a split.
    cache.insert(&[1, 2], &src, 2).unwrap();
    assert_eq!(cache.match_prefix(&[1, 2]).unwrap().tokens(), 2);
    assert_eq!(cache.node_count(), 4);
    cache.check_invariants().unwrap();
}

#[test]
fn shared_partial_tail_copies_on_write_after_fork() {
    let pool = mk_pool(16);
    let src = filled(&pool, 20); // 3 blocks, last half full
    let mut cache = RadixCache::new(Rc::clone(&pool), 16, 1 << 20).unwrap();
    let path: Vec<u32> = (0..20).collect();
    cache.insert(&path, &src, 20).unwrap();

    let matched = cache.match_prefix(&path).unwrap();
    let shared = cache.blocks(matched).unwrap()[2];
    let mut child = cache.fork_prefix(&path).unwrap().unwrap();
    assert_eq!(child.block_at(19).unwrap(), shared);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 3); // source + entry + fork

    let before = free(&pool);
    let cow = child.ensure_writable(19).unwrap();
    assert!(matches!(cow, CoW::Copied { from, .. } if from == shared));
    assert_ne!(child.block_at(19).unwrap(), shared);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2);
    assert_eq!(free(&pool), before - 1);

    // The cached payload and the source keep the original geometry.
    let matched = cache.match_prefix(&path).unwrap();
    assert_eq!(cache.blocks(matched).unwrap()[2], shared);
    assert_eq!(src.block_at(19).unwrap(), shared);

    child.append(8).unwrap();
    assert_eq!(child.len(), 28);
    assert_eq!(src.len(), 20);
    assert_eq!(cache.match_prefix(&path).unwrap().tokens(), 20);
    cache.check_invariants().unwrap();
}

#[test]
fn tier_promotion_and_demotion_round_trip() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks
    let mut cache = RadixCache::new(Rc::clone(&pool), 8, 1 << 20).unwrap();
    let path: Vec<u32> = (0..24).collect();

    let first = cache.insert(&path, &src, 24).unwrap();
    assert_eq!(cache.ram_blocks_held(), 3);
    assert_eq!(cache.ssd_bytes_held(), 0);

    let cold = span(&pool, 3);
    let second = cache.demote(&path, cold, first).unwrap();
    assert_ne!(second, first);
    assert_eq!(cache.ram_blocks_held(), 0);
    assert_eq!(cache.ssd_bytes_held(), cold.bytes() as usize);
    assert_eq!(cache.match_prefix(&path).unwrap().tier(), Tier::Ssd);
    assert!(
        cache.fork_prefix(&path).unwrap().is_none(),
        "ssd is not resident"
    );
    assert_eq!(cache.stats().demotions(), 1);

    // The descriptor epoch is checked before promotion.
    let err = cache.promote(&path, &src, first).unwrap_err();
    assert_eq!(
        err,
        RadixError::StaleEpoch {
            expected: first,
            actual: second
        }
    );

    let third = cache.promote(&path, &src, second).unwrap();
    assert_ne!(third, second);
    assert_eq!(cache.ram_blocks_held(), 3);
    assert_eq!(cache.ssd_bytes_held(), 0);
    let matched = cache.match_prefix(&path).unwrap();
    assert_eq!(matched.tier(), Tier::Ram);
    assert_eq!(matched.epoch(), third);
    assert_eq!(cache.blocks(matched).unwrap(), &src.blocks()[..3]);
    assert_eq!(cache.stats().promotions(), 1);

    let fork = cache.fork_prefix(&path).unwrap().unwrap();
    assert_eq!(fork.len(), 24);
    assert_eq!(fork.blocks(), &src.blocks()[..3]);
    cache.check_invariants().unwrap();
}

#[test]
fn eviction_order_is_ram_lru_then_ssd() {
    let pool = mk_pool(32);
    let src = filled(&pool, 96);
    let mut cache = RadixCache::new(Rc::clone(&pool), 8, 1 << 20).unwrap();

    let a: Vec<u32> = (0..8).collect();
    let b: Vec<u32> = (100..108).collect();
    let c: Vec<u32> = (200..216).collect();
    cache.insert(&a, &src, 8).unwrap();
    cache.insert(&b, &src, 8).unwrap();
    cache.lookup(&a); // A is now more recent than B.
    cache.insert_ssd(&c, SsdSpan::new(4096, 8192)).unwrap();

    assert_eq!(cache.evict_lru_entries(1), 1);
    assert!(cache.match_prefix(&b).is_none(), "B is the RAM LRU entry");
    assert!(cache.match_prefix(&a).is_some());
    assert!(
        cache.match_prefix(&c).is_some(),
        "SSD survives RAM pressure"
    );

    assert_eq!(cache.evict_lru_entries(1), 1);
    assert!(
        cache.match_prefix(&a).is_none(),
        "RAM tier drains before SSD"
    );
    assert!(cache.match_prefix(&c).is_some());
    assert_eq!(cache.evict_lru_entries(1), 1);
    assert!(cache.match_prefix(&c).is_none(), "SSD is drained last");
    assert_eq!(cache.stats().evictions(), 3);

    // Per-tier eviction never crosses tiers.
    cache.insert(&a, &src, 8).unwrap();
    cache.insert_ssd(&b, SsdSpan::new(0, 4096)).unwrap();
    cache.insert(&c, &src, 8).unwrap();
    assert_eq!(cache.evict_tier(Tier::Ssd, 4096), 4096);
    assert!(cache.match_prefix(&b).is_none());
    assert!(cache.match_prefix(&c).is_some());
    assert_eq!(cache.evict_tier(Tier::Ram, 1), 1);
    assert!(cache.match_prefix(&a).is_none());
    assert!(cache.match_prefix(&c).is_some());
    cache.check_invariants().unwrap();
}

#[test]
fn stale_epoch_is_rejected_after_reinsert() {
    let pool = mk_pool(16);
    let src = filled(&pool, 16);
    let mut cache = RadixCache::new(Rc::clone(&pool), 16, 1 << 20).unwrap();
    let path: Vec<u32> = (0..8).collect();

    let first = cache.insert(&path, &src, 8).unwrap();
    assert_eq!(cache.match_prefix(&path).unwrap().epoch(), first);
    assert!(cache.remove(&path));
    let second = cache.insert(&path, &src, 8).unwrap();
    assert_ne!(second, first);

    let err = match cache.fork_prefix_checked(&path, first) {
        Err(err) => err,
        Ok(_) => panic!("stale epoch must be rejected"),
    };
    assert_eq!(
        err,
        RadixError::StaleEpoch {
            expected: first,
            actual: second
        }
    );
    assert_eq!(cache.stats().stale_epochs(), 1);

    let child = cache.fork_prefix_checked(&path, second).unwrap().unwrap();
    assert_eq!(child.len(), 8);

    // A demoted payload is not resident even with a current epoch.
    let dense: Vec<u32> = (40..56).collect();
    let epoch = cache.insert(&dense, &src, 16).unwrap();
    let cold = span(&pool, 2);
    let promoted = cache.demote(&dense, cold, epoch).unwrap();
    let err = match cache.fork_prefix_checked(&dense, promoted) {
        Err(err) => err,
        Ok(_) => panic!("ssd payload must not be forkable"),
    };
    assert_eq!(
        err,
        RadixError::NotResident {
            tokens: 16,
            epoch: promoted
        }
    );
    cache.check_invariants().unwrap();
}

#[test]
fn removing_a_payload_compresses_the_path() {
    let pool = mk_pool(16);
    let src = filled(&pool, 32);
    let mut cache = RadixCache::new(Rc::clone(&pool), 16, 1 << 20).unwrap();
    let tokens: Vec<u32> = (0..32).collect();

    cache.insert(&tokens[..8], &src, 8).unwrap();
    cache.insert(&tokens[..16], &src, 16).unwrap();
    assert_eq!(cache.node_count(), 3); // root + depth 8 + depth 16

    assert!(cache.remove(&tokens[..8]));
    assert_eq!(cache.node_count(), 2, "unary payload-less node is merged");
    let matched = cache.match_prefix(&tokens[..16]).unwrap();
    assert_eq!(matched.tokens(), 16);
    assert_eq!(cache.nodes[matched.node].tokens, tokens[..16]);
    assert!(!cache.remove(&[9, 9, 9]));
    cache.check_invariants().unwrap();
}

#[test]
fn capacity_and_validation_errors_are_values() {
    let pool = mk_pool(16);
    let src = filled(&pool, 40); // 5 blocks
    let tokens: Vec<u32> = (0..24).collect();

    match RadixCache::new(Rc::clone(&pool), 0, 1 << 20) {
        Ok(_) => panic!("zero-block radix cache must be rejected"),
        Err(err) => assert_eq!(err, CacheError::InvalidLayout("radix max_ram_blocks = 0")),
    }

    let mut cache = RadixCache::new(Rc::clone(&pool), 2, 4096).unwrap();
    assert_eq!(
        cache.insert(&tokens, &src, 24).unwrap_err(),
        CacheError::CapacityExceeded {
            requested: 3,
            limit: 2,
        }
    );
    assert_eq!(
        cache.insert(&tokens, &src, 0).unwrap_err(),
        CacheError::InvalidLayout("radix prefix tokens = 0")
    );
    assert_eq!(
        cache.insert(&tokens[..8], &src, 9).unwrap_err(),
        CacheError::TokenOutOfRange { token: 9, len: 8 }
    );
    let long: Vec<u32> = (0..48).collect();
    assert_eq!(
        cache.insert(&long, &src, 48).unwrap_err(),
        CacheError::TokenOutOfRange { token: 48, len: 40 }
    );
    let other = mk_pool(4);
    let foreign = filled(&other, 8);
    assert_eq!(
        cache.insert(&tokens[..8], &foreign, 8).unwrap_err(),
        CacheError::InvalidLayout("radix source pool mismatch")
    );
    assert_eq!(
        cache
            .insert_ssd(&tokens[..8], SsdSpan::new(0, 8192))
            .unwrap_err(),
        CacheError::CapacityExceeded {
            requested: 8192,
            limit: 4096,
        }
    );
    assert_eq!(
        cache.insert_ssd(&[], SsdSpan::new(0, 1)).unwrap_err(),
        CacheError::InvalidLayout("radix path = 0")
    );
    assert_eq!(
        cache
            .insert_ssd(&tokens[..8], SsdSpan::new(0, 0))
            .unwrap_err(),
        CacheError::InvalidLayout("radix ssd span bytes = 0")
    );
    assert!(cache.is_empty());
    assert_eq!(cache.ram_blocks_held(), 0);
    assert!(cache.lookup(&tokens).is_none());
    assert_eq!(cache.stats().misses(), 1);
}

#[test]
fn clear_releases_both_tiers_and_the_trie() {
    let pool = mk_pool(16);
    let src = filled(&pool, 32); // 4 blocks
    let mut cache = RadixCache::new(Rc::clone(&pool), 16, 1 << 20).unwrap();
    let tokens: Vec<u32> = (0..32).collect();

    cache.insert(&tokens[..16], &src, 16).unwrap();
    let fork = cache.fork_prefix(&tokens[..16]).unwrap().unwrap();
    cache
        .insert_ssd(&tokens[..24], SsdSpan::new(0, 8192))
        .unwrap();
    assert_eq!(cache.len(), 2);

    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.node_count(), 1);
    assert_eq!(cache.ram_blocks_held(), 0);
    assert_eq!(cache.ssd_bytes_held(), 0);
    assert_eq!(cache.stats().inserts(), 1, "stats survive clear");
    cache.check_invariants().unwrap();

    drop(fork);
    drop(src);
    assert_eq!(free(&pool), 16);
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

fn random_path(rng: &mut Rng) -> Vec<u32> {
    let len = 1 + rng.below(24) as usize;
    (0..len).map(|_| rng.below(6) as u32).collect()
}

/// Deepest cached path that is a prefix of `query`, brute-forced.
fn expected_match(cache: &RadixCache, query: &[u32]) -> Option<(usize, Tier, u64)> {
    cache
        .payload_paths()
        .into_iter()
        .filter(|(path, _, _)| query.starts_with(path))
        .max_by_key(|(path, _, _)| path.len())
        .map(|(path, tier, epoch)| (path.len(), tier, epoch))
}

fn check_budgets(cache: &RadixCache) {
    let mut ram = 0usize;
    let mut ssd = 0usize;
    let mut epochs = BTreeSet::new();
    for node in &cache.nodes {
        let Some(payload) = &node.payload else {
            continue;
        };
        assert!(
            epochs.insert(payload.epoch),
            "epoch {} reused",
            payload.epoch
        );
        match payload.tier {
            Tier::Ram => ram += payload.blocks(),
            Tier::Ssd => ssd += payload.bytes(),
        }
    }
    assert_eq!(ram, cache.ram_blocks_held());
    assert_eq!(ssd, cache.ssd_bytes_held());
}

#[test]
fn property_random_token_paths_keep_the_radix_invariant() {
    for seed in [1u64, 0x9E37_79B9_7F4A_7C15, 0xDEAD_BEEF] {
        let pool = mk_pool(128);
        let src = filled(&pool, 96); // 12 blocks
        let mut cache = RadixCache::new(Rc::clone(&pool), 96, 1 << 20).unwrap();
        let mut rng = Rng(seed);

        for _step in 0..400 {
            let path = random_path(&mut rng);
            match rng.below(10) {
                0..=2 => {
                    let n = 1 + rng.below(path.len() as u64) as usize;
                    let _ = cache.insert(&path[..n], &src, n);
                }
                3 => {
                    let bytes = 1 + rng.below(1 << 16);
                    let _ = cache.insert_ssd(&path, SsdSpan::new(rng.below(1 << 20), bytes));
                }
                4 => {
                    let _ = cache.lookup(&path);
                    if let Some(matched) = cache.match_prefix(&path) {
                        if matched.tier() == Tier::Ram {
                            let mut fork = cache.fork_prefix(&path).unwrap().unwrap();
                            let tail = matched.tokens() - 1;
                            if rng.below(2) == 0 {
                                let _ = fork.ensure_writable(tail);
                            }
                            if rng.below(2) == 0 {
                                let _ = fork.append(1 + rng.below(8) as usize);
                            }
                            drop(fork);
                        }
                    }
                }
                5 => {
                    let live = cache.payload_paths();
                    let cold: Vec<_> = live
                        .into_iter()
                        .filter(|(_, tier, _)| *tier == Tier::Ssd)
                        .collect();
                    if !cold.is_empty() {
                        let (path, _, epoch) = &cold[rng.below(cold.len() as u64) as usize];
                        let _ = cache.promote(path, &src, *epoch);
                    }
                }
                6 => {
                    let live = cache.payload_paths();
                    let hot: Vec<_> = live
                        .into_iter()
                        .filter(|(_, tier, _)| *tier == Tier::Ram)
                        .collect();
                    if !hot.is_empty() {
                        let (path, _, epoch) = &hot[rng.below(hot.len() as u64) as usize];
                        let cold = SsdSpan::new(rng.below(1 << 20), 1 + rng.below(1 << 15));
                        let _ = cache.demote(path, cold, *epoch);
                    }
                }
                7 => {
                    let _ = cache.evict_tier(Tier::Ram, rng.below(24) as usize);
                }
                8 => {
                    let _ = cache.evict_tier(Tier::Ssd, rng.below(1 << 16) as usize);
                }
                _ => {
                    let live = cache.payload_paths();
                    if !live.is_empty() {
                        let (path, _, _) = &live[rng.below(live.len() as u64) as usize];
                        cache.remove(path);
                    }
                }
            }

            cache
                .check_invariants()
                .unwrap_or_else(|reason| panic!("seed {seed}: {reason}"));
            check_budgets(&cache);

            // The trie's longest-prefix answer must match a brute-force scan
            // over every cached path.
            let query = random_path(&mut rng);
            let got = cache
                .match_prefix(&query)
                .map(|matched| (matched.tokens(), matched.tier(), matched.epoch()));
            assert_eq!(got, expected_match(&cache, &query), "seed {seed}");

            if let Some(matched) = cache.match_prefix(&query) {
                if matched.tier() == Tier::Ram {
                    let payload = cache.nodes[matched.node]
                        .payload
                        .as_ref()
                        .expect("match resolves");
                    let table = payload.table.as_ref().expect("ram payload holds a table");
                    assert_eq!(cache.blocks(matched).unwrap(), table.blocks());
                }
            }
        }

        cache.clear();
        cache.check_invariants().unwrap();
        drop(src);
        assert_eq!(free(&pool), 128, "seed {seed} leaked pool blocks");
    }
}

#[test]
fn seeded_hash_helpers_are_not_required_for_radix_keys() {
    // The radix tree is keyed by tokens, so two distinct token paths never
    // alias even when a caller reuses one hash seed.
    let pool = mk_pool(16);
    let src = filled(&pool, 16);
    let mut cache = RadixCache::new(Rc::clone(&pool), 16, 1 << 20).unwrap();
    let a: Vec<u32> = (0..8).collect();
    let b: Vec<u32> = (8..16).collect();
    cache.insert(&a, &src, 8).unwrap();
    cache.insert(&b, &src, 8).unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.match_prefix(&a).unwrap().tokens(), 8);
    assert_eq!(cache.match_prefix(&b).unwrap().tokens(), 8);
    assert!(cache.match_prefix(&[0, 1, 2, 3, 4, 5, 6, 9]).is_none());
    // The hash seed constant stays available for the hash cache next door.
    assert_ne!(PREFIX_HASH_SEED, 0);
    cache.check_invariants().unwrap();
}
