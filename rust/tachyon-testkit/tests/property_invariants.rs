//! Property tests: block-table invariants, KV shape math, sampler determinism,
//! and per-region byte-state bounds.

use std::collections::HashSet;

use proptest::prelude::*;
use tachyon_engine::cache::{
    BlockTable, ByteState, CacheError, GdnStateLayout, KvLayout, PleStateLayout, RegionId,
    StateLayout,
};
use tachyon_model::sampling::argmax;

fn naive_argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_value {
            best_value = v;
            best = i;
        }
    }
    best as u32
}

proptest! {
    /// Random append/rollback/fork/CoW sequences keep the pool and the block
    /// vector in a consistent state.
    #[test]
    fn block_table_invariants(ops in prop::collection::vec((0u8..5, 0usize..12), 0..80)) {
        let layout = KvLayout::new(2, 2, 8, 2, 4).unwrap();
        let mut table = BlockTable::new(&layout, 64).unwrap();
        let blocks_capacity = table.blocks_capacity();
        let block_tokens = table.block_tokens();

        for (op, amount) in ops {
            match op {
                0 => {
                    let before_len = table.len();
                    let before_blocks = table.block_count();
                    match table.append(amount) {
                        Ok(allocated) => {
                            prop_assert_eq!(table.len(), before_len + amount);
                            prop_assert_eq!(table.block_count(), table.len().div_ceil(block_tokens));
                            prop_assert_eq!(
                                allocated,
                                table.block_count() - before_blocks
                            );
                        }
                        Err(_) => {
                            prop_assert!(before_len + amount > table.capacity_tokens());
                            prop_assert_eq!(table.len(), before_len);
                            prop_assert_eq!(table.block_count(), before_blocks);
                        }
                    }
                }
                1 => {
                    let n = amount % (table.len() + 1);
                    let before_blocks = table.block_count();
                    let before_len = table.len();
                    let released = table.rollback(n).unwrap();
                    prop_assert_eq!(table.len(), before_len - n);
                    prop_assert_eq!(table.block_count(), table.len().div_ceil(block_tokens));
                    prop_assert_eq!(released, before_blocks - table.block_count());
                }
                2 => {
                    let child = table.fork().unwrap();
                    prop_assert_eq!(child.len(), table.len());
                    prop_assert_eq!(child.blocks(), table.blocks());
                    drop(child);
                }
                3 => {
                    let prefix = table.len() / 2;
                    let child = table.fork_prefix(prefix).unwrap();
                    prop_assert_eq!(child.len(), prefix);
                    prop_assert!(child.blocks().len() <= table.blocks().len());
                    prop_assert_eq!(
                        child.blocks(),
                        &table.blocks()[..child.blocks().len()]
                    );
                    drop(child);
                }
                _ => {
                    if table.len() > 0 {
                        let token = amount % table.len();
                        let before_len = table.len();
                        table.ensure_writable(token).unwrap();
                        prop_assert_eq!(table.len(), before_len);
                    }
                }
            }

            prop_assert_eq!(table.block_count(), table.len().div_ceil(block_tokens));
            prop_assert!(table.block_count() <= blocks_capacity);
            prop_assert_eq!(table.blocks_capacity(), blocks_capacity);

            let pool = table.pool_handle();
            let pool = pool.borrow();
            prop_assert_eq!(
                pool.in_use_blocks() + pool.free_blocks(),
                pool.capacity_blocks()
            );
            let mut seen = HashSet::new();
            for &id in table.blocks() {
                prop_assert!(seen.insert(id.index()), "duplicate live block {:?}", id);
                prop_assert_eq!(pool.ref_count(id).unwrap(), 1);
            }
            prop_assert_eq!(pool.in_use_blocks(), table.block_count());

            if table.len() > 0 {
                let sample = [
                    amount % table.len(),
                    0,
                    table.len() - 1,
                    (amount * 7) % table.len(),
                ];
                for token in sample {
                    let slot = table.slot(token).unwrap();
                    prop_assert_eq!(slot.block, table.blocks()[token / block_tokens]);
                    prop_assert_eq!(slot.offset, token % block_tokens);
                }
            }
            let view = table.view(0..table.len()).unwrap();
            prop_assert_eq!(view.len(), table.len());
            prop_assert_eq!(view.block_ids().len(), table.block_count());
        }
    }

    #[test]
    fn kv_shape_math(
        layers in 1usize..32,
        kv_heads in 1usize..32,
        head_dim in 1usize..64,
        dtype_bytes in 1usize..9,
        block_tokens in 1usize..64,
    ) {
        let layout = KvLayout::new(layers, kv_heads, head_dim, dtype_bytes, block_tokens).unwrap();
        let per_token = layers * kv_heads * head_dim * dtype_bytes * 2;
        prop_assert_eq!(layout.bytes_per_token().unwrap(), per_token);
        prop_assert_eq!(layout.bytes_per_block().unwrap(), per_token * block_tokens);

        for tokens in [0, 1, block_tokens, block_tokens + 1, 7 * block_tokens - 1] {
            let blocks = tokens.div_ceil(block_tokens);
            prop_assert_eq!(layout.blocks_for_tokens(tokens).unwrap(), blocks);
            prop_assert_eq!(layout.bytes_for_tokens(tokens).unwrap(), blocks * per_token * block_tokens);
        }

        let max_blocks = 1 + block_tokens % 17;
        let shape = layout.slab_shape(max_blocks).unwrap();
        prop_assert_eq!(
            shape,
            [max_blocks, layers, kv_heads, block_tokens, head_dim]
        );
        prop_assert_eq!(
            layout.slab_bytes(max_blocks).unwrap(),
            shape.iter().product::<usize>() * dtype_bytes * 2
        );
    }

    #[test]
    fn sampler_determinism(logits in prop::collection::vec(any::<f32>(), 0..128)) {
        let expected = naive_argmax(&logits);
        for _ in 0..8 {
            prop_assert_eq!(argmax(&logits), expected);
        }
    }

    #[test]
    fn cache_state_regions_are_isolated(
        gdn_layers in 0usize..4,
        ple_layers in 0usize..4,
        conv_dim in 1usize..10,
        conv_width in 1usize..10,
        conv_bytes in 1usize..5,
        recurrent_heads in 1usize..5,
        key_dim in 1usize..5,
        value_dim in 1usize..5,
        recurrent_bytes in 1usize..5,
        ple_conv_dim in 1usize..10,
        ple_conv_width in 1usize..10,
        ple_conv_bytes in 1usize..5,
        ngram_dim in 1usize..10,
        ngram_width in 1usize..10,
        ngram_bytes in 1usize..5,
        writes in prop::collection::vec((0usize..16, 0usize..16, 0usize..16, 0u8..255), 0..16),
    ) {
        let gdn = GdnStateLayout {
            conv_dim,
            conv_width,
            conv_dtype_bytes: conv_bytes,
            recurrent_heads,
            key_dim,
            value_dim,
            recurrent_dtype_bytes: recurrent_bytes,
        };
        let ple = PleStateLayout {
            conv_dim: ple_conv_dim,
            conv_width: ple_conv_width,
            conv_dtype_bytes: ple_conv_bytes,
            ngram_dim,
            ngram_width,
            ngram_dtype_bytes: ngram_bytes,
        };
        let layout = StateLayout::new(gdn_layers, ple_layers, gdn, ple).unwrap();
        let mut state = ByteState::from_layout(&layout).unwrap();
        prop_assert_eq!(state.len(), layout.total_bytes().unwrap());

        // Regions tile the buffer exactly: contiguous and non-overlapping.
        let mut end = 0usize;
        for desc in layout.regions().unwrap() {
            prop_assert_eq!(desc.offset, end);
            end += desc.len;
        }
        prop_assert_eq!(end, state.len());

        let count = state.region_count();
        for (region, offset, len, byte) in writes {
            if count == 0 {
                continue;
            }
            let region = RegionId((region % count) as u32);
            let (absolute, region_len) = state.region_bounds(region).unwrap();
            let offset = offset % (region_len + 1);
            let len = len.min(region_len - offset);
            let src: Vec<u8> = (0..len).map(|i| byte.wrapping_add(i as u8)).collect();
            let before = state.as_bytes().to_vec();

            state.write(region, offset, &src).unwrap();
            prop_assert_eq!(&state.as_bytes()[absolute + offset..absolute + offset + len], &src[..]);
            for (i, (&now, &was)) in state.as_bytes().iter().zip(before.iter()).enumerate() {
                if i < absolute + offset || i >= absolute + offset + len {
                    prop_assert_eq!(now, was, "write leaked outside its region");
                }
            }

            // One byte past the region boundary is rejected and changes nothing.
            let snapshot = state.as_bytes().to_vec();
            let past = vec![byte; region_len - offset + 1];
            let rejected = matches!(
                state.write(region, offset, &past),
                Err(CacheError::RegionOutOfBounds { .. })
            );
            prop_assert!(rejected);
            prop_assert_eq!(state.as_bytes(), snapshot.as_slice());
        }
    }
}
