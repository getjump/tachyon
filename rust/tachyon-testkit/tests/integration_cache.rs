//! Integration: block pool, block table refcounts, copy-on-write, rollback.

use std::cell::RefCell;
use std::rc::Rc;

use tachyon_engine::cache::{BlockPool, BlockTable, CacheError, CoW, KvLayout, Slot};

fn layout(block_tokens: usize) -> KvLayout {
    KvLayout::new(1, 1, 8, 2, block_tokens).unwrap()
}

fn table(capacity: usize) -> (BlockTable, Rc<RefCell<BlockPool>>) {
    let table = BlockTable::new(&layout(4), capacity).unwrap();
    let pool = table.pool_handle();
    (table, pool)
}

#[test]
fn append_and_rollback_accounting() {
    let (mut table, pool) = table(16);
    assert!(table.is_empty());
    assert_eq!(table.append(0).unwrap(), 0);
    assert_eq!(table.append(4).unwrap(), 1);
    assert_eq!(table.len(), 4);
    assert_eq!(table.block_count(), 1);
    assert_eq!(pool.borrow().free_blocks(), 3);

    assert_eq!(table.append(3).unwrap(), 1);
    assert_eq!(table.len(), 7);
    assert_eq!(table.block_count(), 2);
    assert_eq!(pool.borrow().in_use_blocks(), 2);

    assert_eq!(table.append(9).unwrap(), 2);
    assert_eq!(table.len(), 16);
    assert_eq!(table.block_count(), 4);
    assert_eq!(pool.borrow().free_blocks(), 0);

    assert_eq!(
        table.append(1).unwrap_err(),
        CacheError::CapacityExceeded {
            requested: 17,
            limit: 16
        }
    );
    assert_eq!(table.len(), 16);

    assert_eq!(table.rollback(1).unwrap(), 0);
    assert_eq!(table.len(), 15);
    assert_eq!(table.block_count(), 4);

    assert_eq!(table.rollback(15).unwrap(), 4);
    assert_eq!(table.len(), 0);
    assert_eq!(table.block_count(), 0);
    assert!(table.blocks().is_empty());
    assert_eq!(pool.borrow().free_blocks(), 4);

    assert_eq!(
        table.rollback(1).unwrap_err(),
        CacheError::RollbackUnderflow {
            requested: 1,
            len: 0
        }
    );
}

#[test]
fn slot_and_view_geometry() {
    let (mut table, _pool) = table(32);
    table.append(10).unwrap();
    let blocks = table.blocks().to_vec();
    assert_eq!(blocks.len(), 3);
    assert_eq!(
        table.slot(0).unwrap(),
        Slot {
            block: blocks[0],
            offset: 0
        }
    );
    assert_eq!(
        table.slot(6).unwrap(),
        Slot {
            block: blocks[1],
            offset: 2
        }
    );
    assert_eq!(table.block_at(9).unwrap(), blocks[2]);
    assert_eq!(
        table.slot(10).unwrap_err(),
        CacheError::TokenOutOfRange { token: 10, len: 10 }
    );

    let view = table.view(2..10).unwrap();
    assert_eq!(view.block_ids(), &blocks[..]);
    assert_eq!(view.num_blocks(), 3);
    assert_eq!(view.len(), 8);
    assert_eq!(view.start_token(), 2);
    assert_eq!(view.end_token(), 10);
    assert_eq!(view.first_offset(), 2);
    assert_eq!(view.first_block_tokens(), 2);
    assert_eq!(view.last_block_tokens(), 2);

    let middle = table.view(4..8).unwrap();
    assert_eq!(middle.block_ids(), &blocks[1..2]);
    assert_eq!(middle.first_block_tokens(), 4);
    assert_eq!(middle.last_block_tokens(), 4);

    let empty = table.view(3..3).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.num_blocks(), 0);
    assert_eq!(empty.last_block_tokens(), 0);

    assert!(matches!(
        table.view(5..3).unwrap_err(),
        CacheError::InvalidRange {
            start: 5,
            end: 3,
            len: 10
        }
    ));
    assert!(matches!(
        table.view(0..11).unwrap_err(),
        CacheError::InvalidRange {
            start: 0,
            end: 11,
            ..
        }
    ));
}

#[test]
fn fork_shares_blocks_and_cow_copies_the_shared_tail() {
    let (mut parent, pool) = table(32);
    parent.append(7).unwrap();
    let parent_blocks = parent.blocks().to_vec();
    assert_eq!(pool.borrow().in_use_blocks(), 2);

    let mut child = parent.fork().unwrap();
    assert_eq!(child.len(), 7);
    assert_eq!(child.blocks(), parent_blocks.as_slice());
    for id in &parent_blocks {
        assert_eq!(pool.borrow().ref_count(*id).unwrap(), 2);
    }
    let free_after_fork = pool.borrow().free_blocks();

    // Extending inside the shared tail block needs no allocation.
    assert_eq!(child.append(1).unwrap(), 0);
    assert_eq!(child.len(), 8);
    assert_eq!(pool.borrow().free_blocks(), free_after_fork);

    // Writing token 7 lives in the shared block 1; it must be copied.
    let shared = child.blocks()[1];
    match child.ensure_writable(7).unwrap() {
        CoW::Copied { from, to } => {
            assert_eq!(from, shared);
            assert_ne!(to, shared);
            assert_eq!(child.blocks()[1], to);
            assert_eq!(pool.borrow().ref_count(from).unwrap(), 1);
            assert_eq!(pool.borrow().ref_count(to).unwrap(), 1);
            assert_eq!(
                pool.borrow().free_blocks(),
                free_after_fork.saturating_sub(1)
            );
        }
        CoW::Exclusive => panic!("shared tail block must be copied"),
    }
    assert_eq!(parent.blocks(), parent_blocks.as_slice());

    assert_eq!(child.ensure_writable(7).unwrap(), CoW::Exclusive);

    drop(child);
    for id in &parent_blocks {
        assert_eq!(pool.borrow().ref_count(*id).unwrap(), 1);
    }
}

#[test]
fn fork_prefix_keeps_only_prefix_blocks() {
    let (mut table, pool) = table(32);
    table.append(10).unwrap();
    let blocks = table.blocks().to_vec();

    let child = table.fork_prefix(5).unwrap();
    assert_eq!(child.len(), 5);
    assert_eq!(child.block_count(), 2);
    assert_eq!(child.blocks(), &blocks[..2]);
    for id in &blocks[..2] {
        assert_eq!(pool.borrow().ref_count(*id).unwrap(), 2);
    }
    assert_eq!(pool.borrow().ref_count(blocks[2]).unwrap(), 1);

    drop(child);
    assert_eq!(pool.borrow().ref_count(blocks[0]).unwrap(), 1);
    assert_eq!(pool.borrow().ref_count(blocks[1]).unwrap(), 1);

    let err = table
        .fork_prefix(11)
        .err()
        .expect("prefix past the end must fail");
    assert!(matches!(
        err,
        CacheError::TokenOutOfRange { token: 11, len: 10 }
    ));
    assert!(table.fork_prefix(0).unwrap().is_empty());
}

#[test]
fn pool_exhaustion_is_reported_and_sequence_is_unchanged() {
    let pool = Rc::new(RefCell::new(BlockPool::new(&layout(4), 1).unwrap()));
    let mut table = BlockTable::from_pool(Rc::clone(&pool), 16).unwrap();
    table.append(4).unwrap();
    let err = table.append(1).unwrap_err();
    assert!(matches!(
        err,
        CacheError::OutOfBlocks { free: 0, needed: 1 }
    ));
    assert_eq!(table.len(), 4);
    assert_eq!(table.block_count(), 1);

    assert_eq!(
        pool.borrow_mut().alloc().unwrap_err(),
        CacheError::OutOfBlocks { free: 0, needed: 1 }
    );
}

#[test]
fn copy_on_write_exhaustion_leaves_the_shared_block_intact() {
    let pool = Rc::new(RefCell::new(BlockPool::new(&layout(4), 2).unwrap()));
    let mut parent = BlockTable::from_pool(Rc::clone(&pool), 8).unwrap();
    parent.append(4).unwrap();
    let mut child = parent.fork().unwrap();
    let shared = child.blocks()[0];

    // Burn the one remaining block on an unrelated sequence.
    let mut other = BlockTable::from_pool(Rc::clone(&pool), 8).unwrap();
    other.append(1).unwrap();
    assert_eq!(pool.borrow().free_blocks(), 0);

    let err = child.ensure_writable(0).unwrap_err();
    assert!(matches!(
        err,
        CacheError::OutOfBlocks { free: 0, needed: 1 }
    ));
    assert_eq!(child.blocks()[0], shared);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2);

    drop(other);
    assert_eq!(
        child.ensure_writable(0).unwrap(),
        CoW::Copied {
            from: shared,
            to: child.blocks()[0]
        }
    );
}

#[test]
fn stale_and_recycled_block_ids_are_rejected() {
    let mut pool = BlockPool::new(&layout(4), 1).unwrap();
    let id = pool.alloc().unwrap();
    assert_eq!(pool.retain(id), Ok(2));
    assert_eq!(pool.release(id), Ok(1));
    assert_eq!(pool.release(id), Ok(0));
    assert_eq!(
        pool.ref_count(id).unwrap_err(),
        CacheError::StaleBlock {
            index: id.index(),
            epoch: id.epoch()
        }
    );

    let reused = pool.alloc().unwrap();
    assert_eq!(reused.index(), id.index());
    assert_ne!(reused.epoch(), id.epoch());
    assert!(pool.retain(id).is_err());
    assert_eq!(pool.ref_count(reused), Ok(1));
}

#[test]
fn reset_and_drop_release_all_blocks() {
    let (mut table, pool) = table(32);
    table.append(8).unwrap();
    assert_eq!(pool.borrow().in_use_blocks(), 2);
    table.reset();
    assert_eq!(pool.borrow().in_use_blocks(), 0);
    assert_eq!(table.len(), 0);

    table.append(4).unwrap();
    assert_eq!(pool.borrow().in_use_blocks(), 1);
    drop(table);
    assert_eq!(pool.borrow().in_use_blocks(), 0);
}

#[test]
fn block_vector_never_reallocates_inside_capacity() {
    let (mut table, _pool) = table(8_192);
    let cap = table.blocks_capacity();
    for _ in 0..2_048 {
        table.append(4).unwrap();
    }
    assert_eq!(table.len(), 8_192);
    assert_eq!(table.blocks_capacity(), cap);
}
