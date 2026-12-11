//! Unit: KV/state layout math and checked byte-state regions.

use tachyon_core::config::LinearAttnConfig;
use tachyon_engine::cache::{
    ByteState, CacheError, GdnStateLayout, KvLayout, PleStateLayout, RegionId, StateKind,
    StateLayout, StateRegionDesc,
};

fn gdn_layout() -> GdnStateLayout {
    GdnStateLayout::from_linear_attn(
        &LinearAttnConfig {
            num_key_heads: 2,
            num_value_heads: 4,
            key_head_dim: 16,
            value_head_dim: 16,
            conv_kernel_dim: 4,
        },
        2,
        4,
    )
    .unwrap()
}

fn ple_layout() -> PleStateLayout {
    PleStateLayout {
        conv_dim: 8,
        conv_width: 3,
        conv_dtype_bytes: 2,
        ngram_dim: 4,
        ngram_width: 5,
        ngram_dtype_bytes: 2,
    }
}

#[test]
fn kv_layout_rejects_zero_geometry() {
    let cases = [
        (0, 1, 1, 1, 1),
        (1, 0, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 1, 1, 0),
    ];
    for (layers, heads, dim, bytes, block) in cases {
        assert!(
            KvLayout::new(layers, heads, dim, bytes, block).is_err(),
            "accepted zero geometry {layers}/{heads}/{dim}/{bytes}/{block}"
        );
    }
}

#[test]
fn kv_layout_byte_math() {
    let layout = KvLayout::new(3, 2, 16, 2, 4).unwrap();
    assert_eq!(layout.bytes_per_token().unwrap(), 3 * 2 * 16 * 2 * 2);
    assert_eq!(layout.bytes_per_block().unwrap(), 384 * 4);
    assert_eq!(layout.blocks_for_tokens(0).unwrap(), 0);
    assert_eq!(layout.blocks_for_tokens(1).unwrap(), 1);
    assert_eq!(layout.blocks_for_tokens(4).unwrap(), 1);
    assert_eq!(layout.blocks_for_tokens(5).unwrap(), 2);
    assert_eq!(layout.bytes_for_tokens(5).unwrap(), 2 * 1536);
    assert_eq!(layout.slab_shape(7).unwrap(), [7, 3, 2, 4, 16]);
    assert_eq!(layout.slab_bytes(7).unwrap(), 7 * 1536);
    assert!(layout.slab_shape(0).is_err());
}

#[test]
fn gdn_layout_from_linear_attention_config() {
    let gdn = gdn_layout();
    assert_eq!(gdn.conv_dim, 2 * 32 + 64);
    assert_eq!(gdn.conv_width, 3);
    assert_eq!(gdn.conv_bytes().unwrap(), 128 * 3 * 2);
    assert_eq!(gdn.recurrent_bytes().unwrap(), 4 * 16 * 16 * 4);
    assert_eq!(
        gdn.bytes_per_layer().unwrap(),
        gdn.conv_bytes().unwrap() + gdn.recurrent_bytes().unwrap()
    );

    let zero_width = LinearAttnConfig {
        conv_kernel_dim: 0,
        ..LinearAttnConfig {
            num_key_heads: 2,
            num_value_heads: 4,
            key_head_dim: 16,
            value_head_dim: 16,
            conv_kernel_dim: 4,
        }
    };
    assert!(GdnStateLayout::from_linear_attn(&zero_width, 2, 4).is_err());
    assert!(
        GdnStateLayout::from_linear_attn(
            &LinearAttnConfig {
                num_key_heads: 0,
                num_value_heads: 4,
                key_head_dim: 16,
                value_head_dim: 16,
                conv_kernel_dim: 4,
            },
            2,
            4
        )
        .is_err()
    );
    assert!(
        GdnStateLayout::from_linear_attn(
            &LinearAttnConfig {
                num_key_heads: 2,
                num_value_heads: 4,
                key_head_dim: 16,
                value_head_dim: 16,
                conv_kernel_dim: 4,
            },
            0,
            4
        )
        .is_err()
    );
}

#[test]
fn ple_layout_byte_math() {
    let ple = ple_layout();
    assert_eq!(ple.conv_bytes().unwrap(), 8 * 3 * 2);
    assert_eq!(ple.ngram_bytes().unwrap(), 4 * 5 * 2);
    assert_eq!(
        ple.bytes_per_layer().unwrap(),
        ple.conv_bytes().unwrap() + ple.ngram_bytes().unwrap()
    );
}

#[test]
fn state_layout_regions_are_ordered_and_gapless() {
    let layout = StateLayout::new(2, 1, gdn_layout(), ple_layout()).unwrap();
    let regions = layout.regions().unwrap();
    assert_eq!(regions.len(), (2 + 1) * 2);
    assert_eq!(
        layout.total_bytes().unwrap(),
        2 * gdn_layout().bytes_per_layer().unwrap() + ple_layout().bytes_per_layer().unwrap()
    );

    let mut end = 0;
    for (i, desc) in regions.iter().enumerate() {
        assert_eq!(desc.offset, end, "region {i} is not contiguous");
        end += desc.len;
        if i < 4 {
            assert!(matches!(
                desc.kind,
                StateKind::GdnConv | StateKind::GdnRecurrent
            ));
        } else {
            assert!(matches!(
                desc.kind,
                StateKind::PleConv | StateKind::PleNgram
            ));
        }
    }
    assert_eq!(end, layout.total_bytes().unwrap());
    assert_eq!(regions[0].kind, StateKind::GdnConv);
    assert_eq!(regions[1].kind, StateKind::GdnRecurrent);
    assert_eq!(regions[0].layer, 0);
    assert_eq!(regions[1].layer, 0);
    assert_eq!(regions[2].layer, 1);
    assert_eq!(regions[4].kind, StateKind::PleConv);
    assert_eq!(regions[5].kind, StateKind::PleNgram);
}

#[test]
fn byte_state_read_write_fill_and_clear() {
    let layout = StateLayout::new(1, 1, gdn_layout(), ple_layout()).unwrap();
    let mut state = ByteState::from_layout(&layout).unwrap();
    assert_eq!(state.len(), layout.total_bytes().unwrap());
    assert_eq!(state.region_count(), 4);

    let conv = state.find(StateKind::GdnConv, 0).unwrap();
    let recurrent = state.find(StateKind::GdnRecurrent, 0).unwrap();
    let (offset, len) = state.region_bounds(conv).unwrap();
    assert_eq!((offset, len), (0, gdn_layout().conv_bytes().unwrap()));
    assert_eq!(state.region_kind(conv).unwrap(), (StateKind::GdnConv, 0));

    state.fill(conv, 0xAA).unwrap();
    assert!(state.region_bytes(conv).unwrap().iter().all(|&b| b == 0xAA));
    assert!(
        state
            .region_bytes(recurrent)
            .unwrap()
            .iter()
            .all(|&b| b == 0)
    );

    let payload = [1u8, 2, 3, 4];
    state.write(conv, 2, &payload).unwrap();
    let mut read = [0u8; 4];
    state.read(conv, 2, &mut read).unwrap();
    assert_eq!(read, payload);

    state.clear();
    assert!(state.as_bytes().iter().all(|&b| b == 0));

    assert!(state.region_bytes_mut(recurrent).is_ok());
    assert_eq!(state.find(StateKind::PleNgram, 0).unwrap(), RegionId(3));
    assert_eq!(
        state.find(StateKind::PleNgram, 7).unwrap_err(),
        CacheError::MissingRegion {
            kind: "ple_ngram",
            layer: 7
        }
    );
    assert_eq!(
        state.region_len(RegionId(99)).unwrap_err(),
        CacheError::RegionNotFound { region: 99 }
    );
}

#[test]
fn byte_state_bounds_are_checked_per_region() {
    let layout = StateLayout::new(1, 0, gdn_layout(), ple_layout()).unwrap();
    let mut state = ByteState::from_layout(&layout).unwrap();
    let conv = state.find(StateKind::GdnConv, 0).unwrap();
    let recurrent = state.find(StateKind::GdnRecurrent, 0).unwrap();
    let conv_len = state.region_len(conv).unwrap();

    let before = state.as_bytes().to_vec();
    let too_long = vec![7u8; conv_len + 1];
    let err = state.write(conv, 0, &too_long).unwrap_err();
    assert!(matches!(
        err,
        CacheError::RegionOutOfBounds {
            region: 0,
            offset: 0,
            len,
            region_len,
        } if len == conv_len + 1 && region_len == conv_len
    ));
    assert_eq!(
        state.as_bytes(),
        before.as_slice(),
        "failed write must not mutate"
    );

    let crossing = vec![9u8; 3];
    assert!(matches!(
        state.write(conv, conv_len - 1, &crossing).unwrap_err(),
        CacheError::RegionOutOfBounds { .. }
    ));
    assert!(state.write(recurrent, 0, &[1]).is_ok());
    assert_eq!(
        state.as_bytes()[conv_len],
        1,
        "write stayed inside its region"
    );

    let mut dst = [0u8; 2];
    assert!(matches!(
        state.read(conv, conv_len - 1, &mut dst).unwrap_err(),
        CacheError::RegionOutOfBounds { .. }
    ));
}

#[test]
fn byte_state_rejects_overlapping_or_overflowing_regions() {
    let overlapping = [
        StateRegionDesc {
            kind: StateKind::GdnConv,
            layer: 0,
            offset: 0,
            len: 8,
        },
        StateRegionDesc {
            kind: StateKind::GdnRecurrent,
            layer: 0,
            offset: 4,
            len: 8,
        },
    ];
    let err = ByteState::from_regions(&overlapping)
        .err()
        .expect("overlap must be rejected");
    assert!(matches!(err, CacheError::RegionOverlap { .. }));

    let overflowing = [StateRegionDesc {
        kind: StateKind::PleConv,
        layer: 0,
        offset: usize::MAX - 1,
        len: 8,
    }];
    let err = ByteState::from_regions(&overflowing)
        .err()
        .expect("overflow must be rejected");
    assert!(matches!(err, CacheError::ArithmeticOverflow(_)));
}

#[test]
fn zero_layer_state_layout_is_empty_but_valid() {
    let layout = StateLayout::new(0, 0, gdn_layout(), ple_layout()).unwrap();
    assert_eq!(layout.total_bytes().unwrap(), 0);
    assert!(layout.regions().unwrap().is_empty());
    let state = ByteState::from_layout(&layout).unwrap();
    assert!(state.is_empty());
    assert_eq!(state.len(), 0);
}
