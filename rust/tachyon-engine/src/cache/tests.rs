//! Cache unit tests: layout math, capacity, refcounts, COW, provenance.

use std::cell::RefCell;
use std::rc::Rc;

use tachyon_core::config::LinearAttnConfig;

use super::*;

/// 10 full-attention layers, GQA 2 KV heads, head_dim 128, bf16, block 32.
fn kv_layout() -> KvLayout {
    KvLayout::new(10, 2, 128, 2, 32).unwrap()
}

fn gdn() -> GdnStateLayout {
    GdnStateLayout::from_linear_attn(
        &LinearAttnConfig {
            num_key_heads: 4,
            num_value_heads: 8,
            key_head_dim: 128,
            value_head_dim: 128,
            conv_kernel_dim: 4,
        },
        2,
        4,
    )
    .unwrap()
}

fn ple() -> PleStateLayout {
    PleStateLayout {
        conv_dim: 64,
        conv_width: 3,
        conv_dtype_bytes: 2,
        ngram_dim: 8,
        ngram_width: 4,
        ngram_dtype_bytes: 4,
    }
}

fn state_layout() -> StateLayout {
    StateLayout::new(10, 4, gdn(), ple()).unwrap()
}

#[test]
fn kv_layout_math() {
    let l = kv_layout();
    assert_eq!(l.bytes_per_token().unwrap(), 10_240);
    assert_eq!(l.bytes_per_block().unwrap(), 327_680);
    assert_eq!(l.blocks_for_tokens(8000).unwrap(), 250);
    assert_eq!(l.blocks_for_tokens(8001).unwrap(), 251);
    assert_eq!(l.bytes_for_tokens(8000).unwrap(), 81_920_000);
    assert_eq!(l.bytes_for_tokens(8192).unwrap(), 83_886_080);
    assert_eq!(l.slab_shape(256).unwrap(), [256, 10, 2, 32, 128]);
    assert_eq!(l.slab_bytes(256).unwrap(), 83_886_080);
}

#[test]
fn kv_layout_errors() {
    assert!(matches!(
        KvLayout::new(0, 2, 128, 2, 32),
        Err(CacheError::InvalidLayout(_))
    ));
    assert!(matches!(
        KvLayout::new(1, 0, 128, 2, 32),
        Err(CacheError::InvalidLayout(_))
    ));
    assert!(matches!(
        KvLayout::new(1, 1, 0, 2, 32),
        Err(CacheError::InvalidLayout(_))
    ));
    assert!(matches!(
        KvLayout::new(1, 1, 8, 0, 32),
        Err(CacheError::InvalidLayout(_))
    ));
    assert!(matches!(
        KvLayout::new(1, 1, 8, 2, 0),
        Err(CacheError::InvalidLayout(_))
    ));

    // Hostile dims: checked math returns an error instead of panicking.
    let huge = KvLayout::new(usize::MAX, 2, 128, 2, 32).unwrap();
    assert!(matches!(
        huge.bytes_per_token(),
        Err(CacheError::ArithmeticOverflow(_))
    ));
    assert!(matches!(
        kv_layout().bytes_for_tokens(usize::MAX),
        Err(CacheError::ArithmeticOverflow(_))
    ));
    assert!(matches!(
        kv_layout().slab_bytes(usize::MAX),
        Err(CacheError::ArithmeticOverflow(_))
    ));
}

#[test]
fn capacity_8k_zero_reallocation() {
    let l = kv_layout();
    let mut table = BlockTable::new(&l, 8192).unwrap();
    let block_capacity = table.blocks_capacity();
    let reserved = table.reserved_bytes();
    assert!(block_capacity >= 256);
    assert_eq!(reserved, 83_886_080);

    // One token at a time: the harshest allocation pattern.
    for _ in 0..8000 {
        table.append(1).unwrap();
    }

    assert_eq!(table.len(), 8000);
    assert_eq!(table.block_count(), 250);
    assert_eq!(table.blocks_capacity(), block_capacity);
    assert_eq!(table.reserved_bytes(), reserved);
    assert_eq!(table.free_blocks(), 256 - 250);

    let slot = table.slot(7999).unwrap();
    assert_eq!(slot.block.index(), 249);
    assert_eq!(slot.offset, 31);
    assert_eq!(table.block_at(7999).unwrap(), slot.block);

    // Physical footprint of the live sequence and of the full reservation.
    assert_eq!(
        table.block_count() * l.bytes_per_block().unwrap(),
        81_920_000
    );
    assert_eq!(l.bytes_for_tokens(8192).unwrap(), 83_886_080);
}

#[test]
fn append_capacity_overflow() {
    let mut table = BlockTable::new(&kv_layout(), 64).unwrap();
    assert_eq!(table.append(0).unwrap(), 0);
    assert_eq!(table.append(64).unwrap(), 2);
    assert_eq!(table.len(), 64);
    match table.append(1) {
        Err(CacheError::CapacityExceeded { requested, limit }) => {
            assert_eq!(requested, 65);
            assert_eq!(limit, 64);
        }
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
    assert_eq!(table.len(), 64);
    // The failed append left the sequence and pool untouched.
    assert_eq!(table.block_count(), 2);
    assert_eq!(table.free_blocks(), 0);
}

#[test]
fn rollback_releases_blocks() {
    let mut table = BlockTable::new(&kv_layout(), 256).unwrap();
    assert_eq!(table.append(100).unwrap(), 4);
    assert_eq!(table.free_blocks(), 4);

    assert_eq!(table.rollback(10).unwrap(), 1);
    assert_eq!(table.len(), 90);
    assert_eq!(table.block_count(), 3);
    assert_eq!(table.free_blocks(), 5);

    assert_eq!(table.rollback(90).unwrap(), 3);
    assert_eq!(table.len(), 0);
    assert_eq!(table.block_count(), 0);
    assert_eq!(table.free_blocks(), 8);

    assert!(matches!(
        table.rollback(1),
        Err(CacheError::RollbackUnderflow {
            requested: 1,
            len: 0
        })
    ));

    // Re-grow after rollback: same blocks are available again.
    assert_eq!(table.append(100).unwrap(), 4);
    assert_eq!(table.block_count(), 4);
}

#[test]
fn rollback_keeps_partial_block() {
    let mut table = BlockTable::new(&kv_layout(), 256).unwrap();
    table.append(100).unwrap();
    table.rollback(10).unwrap();

    let slot = table.slot(89).unwrap();
    assert_eq!(slot.block.index(), 2);
    assert_eq!(slot.offset, 25);
    assert!(matches!(
        table.slot(90),
        Err(CacheError::TokenOutOfRange { token: 90, len: 90 })
    ));
}

#[test]
fn fork_refcounts_and_release() {
    let mut a = BlockTable::new(&kv_layout(), 128).unwrap();
    a.append(100).unwrap();
    assert_eq!(a.block_count(), 4);

    let b = a.fork().unwrap();
    assert_eq!(b.len(), 100);
    assert_eq!(b.block_count(), 4);
    assert_eq!(b.blocks(), a.blocks());

    let pool = a.pool_handle();
    for id in a.blocks() {
        let block = pool.borrow().block(*id).unwrap();
        assert_eq!(block.id(), *id);
        assert_eq!(block.ref_count(), 2);
        assert!(block.is_live());
    }

    drop(b);
    for id in a.blocks() {
        assert_eq!(pool.borrow().ref_count(*id).unwrap(), 1);
    }

    // Dropping the parent releases the pool.
    drop(a);
    assert_eq!(pool.borrow().in_use_blocks(), 0);
}

#[test]
fn cow_on_shared_block() {
    let mut a = BlockTable::new(&kv_layout(), 256).unwrap();
    a.append(100).unwrap();
    let mut b = a.fork().unwrap();

    let shared = a.block_at(95).unwrap();
    match a.ensure_writable(95).unwrap() {
        CoW::Copied { from, to } => {
            assert_eq!(from, shared);
            assert_ne!(to, shared);
            assert_eq!(a.block_at(95).unwrap(), to);
        }
        other => panic!("expected COW copy, got {other:?}"),
    }

    // b still sees the old block; a owns the copy exclusively.
    assert_eq!(b.block_at(95).unwrap(), shared);
    let pool = a.pool_handle();
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 1);
    assert_eq!(pool.borrow().ref_count(a.block_at(95).unwrap()).unwrap(), 1);
    assert_eq!(a.ensure_writable(95).unwrap(), CoW::Exclusive);
    assert_eq!(b.ensure_writable(95).unwrap(), CoW::Exclusive);
}

#[test]
fn fork_prefix_shares_only_prefix() {
    let mut a = BlockTable::new(&kv_layout(), 256).unwrap();
    a.append(100).unwrap();

    let mut f = a.fork_prefix(50).unwrap();
    assert_eq!(f.len(), 50);
    assert_eq!(f.block_count(), 2);

    let pool = a.pool_handle();
    let a_blocks = a.blocks().to_vec();
    assert_eq!(pool.borrow().ref_count(a_blocks[0]).unwrap(), 2);
    assert_eq!(pool.borrow().ref_count(a_blocks[1]).unwrap(), 2);
    assert_eq!(pool.borrow().ref_count(a_blocks[2]).unwrap(), 1);
    assert_eq!(pool.borrow().ref_count(a_blocks[3]).unwrap(), 1);

    // Extending inside the shared tail block does not allocate.
    assert_eq!(f.append(14).unwrap(), 0);
    assert_eq!(f.len(), 64);
    assert_eq!(f.block_count(), 2);
    assert_eq!(f.block_at(50).unwrap(), a.block_at(50).unwrap());

    // First write to the shared tail copies it.
    match f.ensure_writable(50).unwrap() {
        CoW::Copied { .. } => {}
        other => panic!("expected COW copy, got {other:?}"),
    }
    assert_eq!(a.len(), 100);
    assert_eq!(pool.borrow().ref_count(a.block_at(50).unwrap()).unwrap(), 1);

    assert!(matches!(
        a.fork_prefix(101),
        Err(CacheError::TokenOutOfRange {
            token: 101,
            len: 100
        })
    ));
}

#[test]
fn view_ranges() {
    let mut table = BlockTable::new(&kv_layout(), 256).unwrap();
    table.append(100).unwrap();

    let full = table.view(0..100).unwrap();
    assert_eq!(full.num_blocks(), 4);
    assert_eq!(full.first_offset(), 0);
    assert_eq!(full.first_block_tokens(), 32);
    assert_eq!(full.last_block_tokens(), 4);
    assert_eq!(full.start_token(), 0);
    assert_eq!(full.end_token(), 100);
    assert_eq!(full.block_ids(), &table.blocks()[0..4]);

    let mid = table.view(8..40).unwrap();
    assert_eq!(mid.num_blocks(), 2);
    assert_eq!(mid.first_offset(), 8);
    assert_eq!(mid.first_block_tokens(), 24);
    assert_eq!(mid.last_block_tokens(), 8);
    assert_eq!(mid.len(), 32);

    let empty = table.view(100..100).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.num_blocks(), 0);
    assert_eq!(empty.block_ids(), &[]);
    assert_eq!(empty.last_block_tokens(), 0);

    assert!(matches!(
        table.view(0..101),
        Err(CacheError::InvalidRange {
            start: 0,
            end: 101,
            len: 100
        })
    ));
    assert!(matches!(
        table.view(10..5),
        Err(CacheError::InvalidRange { .. })
    ));
}

#[test]
fn pool_out_of_blocks_and_stale_ids() {
    let l = kv_layout();
    let pool = Rc::new(RefCell::new(BlockPool::new(&l, 2).unwrap()));

    let mut a = BlockTable::from_pool(Rc::clone(&pool), 64).unwrap();
    a.append(64).unwrap();
    assert_eq!(a.block_count(), 2);

    let mut b = BlockTable::from_pool(Rc::clone(&pool), 64).unwrap();
    match b.append(1) {
        Err(CacheError::OutOfBlocks { free, needed }) => {
            assert_eq!(free, 0);
            assert_eq!(needed, 1);
        }
        other => panic!("expected OutOfBlocks, got {other:?}"),
    }
    assert_eq!(b.len(), 0);

    // Direct pool behaviour: slots are recycled with a new epoch.
    assert!(matches!(
        pool.borrow_mut().alloc(),
        Err(CacheError::OutOfBlocks { .. })
    ));

    drop(a);
    let id = {
        let mut p = pool.borrow_mut();
        let id = p.alloc().unwrap();
        assert_eq!(p.release(id).unwrap(), 0);
        assert!(matches!(
            p.ref_count(id),
            Err(CacheError::StaleBlock { .. })
        ));
        assert!(matches!(p.retain(id), Err(CacheError::StaleBlock { .. })));
        id
    };

    let reused = pool.borrow_mut().alloc().unwrap();
    assert_eq!(reused.index(), id.index());
    assert_ne!(reused.epoch(), id.epoch());
    assert_eq!(pool.borrow().ref_count(reused).unwrap(), 1);

    assert!(matches!(
        BlockPool::new(&l, 0),
        Err(CacheError::InvalidLayout(_))
    ));
}

#[test]
fn state_layout_math() {
    let g = gdn();
    assert_eq!(g.conv_dim, 2_048);
    assert_eq!(g.conv_width, 3);
    assert_eq!(g.conv_bytes().unwrap(), 12_288);
    assert_eq!(g.recurrent_bytes().unwrap(), 524_288);
    assert_eq!(g.bytes_per_layer().unwrap(), 536_576);

    let p = ple();
    assert_eq!(p.conv_bytes().unwrap(), 384);
    assert_eq!(p.ngram_bytes().unwrap(), 128);
    assert_eq!(p.bytes_per_layer().unwrap(), 512);

    let layout = state_layout();
    assert_eq!(layout.total_bytes().unwrap(), 5_367_808);

    let regions = layout.regions().unwrap();
    assert_eq!(regions.len(), 28);
    assert_eq!(
        regions[0],
        StateRegionDesc {
            kind: StateKind::GdnConv,
            layer: 0,
            offset: 0,
            len: 12_288,
        }
    );
    assert_eq!(regions[1].offset, 12_288);
    assert_eq!(regions[2].offset, 536_576);
    assert_eq!(regions[27].offset + regions[27].len, 5_367_808);
}

#[test]
fn state_byte_checked_writes() {
    let layout = state_layout();
    let mut state = ByteState::from_layout(&layout).unwrap();
    assert_eq!(state.len(), 5_367_808);
    assert_eq!(state.region_count(), 28);
    assert_eq!(state.region_len(RegionId(0)).unwrap(), 12_288);
    assert_eq!(state.region_bounds(RegionId(1)).unwrap(), (12_288, 524_288));
    assert_eq!(
        state.region_kind(RegionId(1)).unwrap(),
        (StateKind::GdnRecurrent, 0)
    );
    assert_eq!(state.find(StateKind::PleNgram, 3).unwrap(), RegionId(27));
    assert!(matches!(
        state.find(StateKind::GdnConv, 10),
        Err(CacheError::MissingRegion { .. })
    ));

    state.write(RegionId(0), 12_286, &[1, 2]).unwrap();
    let mut out = [0u8; 2];
    state.read(RegionId(0), 12_286, &mut out).unwrap();
    assert_eq!(out, [1, 2]);
    assert_eq!(&state.region_bytes(RegionId(0)).unwrap()[12_286..], &[1, 2]);

    // A write at the very end of a region may not spill into its neighbour.
    assert!(matches!(
        state.write(RegionId(0), 12_287, &[1, 2]),
        Err(CacheError::RegionOutOfBounds {
            region: 0,
            offset: 12_287,
            len: 2,
            region_len: 12_288,
        })
    ));
    assert!(matches!(
        state.read(RegionId(0), 12_288, &mut out),
        Err(CacheError::RegionOutOfBounds { .. })
    ));
    // Neighbour still zero: the failed write touched nothing.
    assert_eq!(state.region_bytes(RegionId(1)).unwrap()[0], 0);

    state.fill(RegionId(1), 7).unwrap();
    assert!(
        state
            .region_bytes(RegionId(1))
            .unwrap()
            .iter()
            .all(|&b| b == 7)
    );
    state.clear();
    assert!(
        state
            .region_bytes(RegionId(1))
            .unwrap()
            .iter()
            .all(|&b| b == 0)
    );

    assert!(matches!(
        state.region_len(RegionId(99)),
        Err(CacheError::RegionNotFound { region: 99 })
    ));
    assert!(matches!(
        state.find(StateKind::PleConv, 4),
        Err(CacheError::MissingRegion { .. })
    ));
}

#[test]
fn state_rejects_overlap_and_overflow() {
    let desc = |offset, len| StateRegionDesc {
        kind: StateKind::PleConv,
        layer: 0,
        offset,
        len,
    };
    assert!(matches!(
        ByteState::from_regions(&[desc(0, 8), desc(4, 8)]),
        Err(CacheError::RegionOverlap {
            first: 0,
            second: 1,
            at: 4,
        })
    ));
    assert!(matches!(
        ByteState::from_regions(&[desc(8, 4), desc(0, 4)]),
        Err(CacheError::RegionOverlap { .. })
    ));
    assert!(ByteState::from_regions(&[]).unwrap().is_empty());

    // conv_kernel_dim = 0 has no history window.
    assert!(matches!(
        GdnStateLayout::from_linear_attn(
            &LinearAttnConfig {
                num_key_heads: 4,
                num_value_heads: 8,
                key_head_dim: 128,
                value_head_dim: 128,
                conv_kernel_dim: 0,
            },
            2,
            4,
        ),
        Err(CacheError::InvalidLayout(_))
    ));

    let huge = GdnStateLayout {
        conv_dim: usize::MAX,
        conv_width: 2,
        conv_dtype_bytes: 2,
        recurrent_heads: 1,
        key_dim: 1,
        value_dim: 1,
        recurrent_dtype_bytes: 4,
    };
    assert!(matches!(
        StateLayout::new(1, 0, huge, ple()),
        Err(CacheError::ArithmeticOverflow(_))
    ));
    assert!(matches!(
        GdnStateLayout {
            conv_dim: usize::MAX,
            conv_width: 2,
            conv_dtype_bytes: 2,
            recurrent_heads: 1,
            key_dim: 1,
            value_dim: 1,
            recurrent_dtype_bytes: 4,
        }
        .conv_bytes(),
        Err(CacheError::ArithmeticOverflow(_))
    ));
}
