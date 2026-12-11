//! KV and state layouts.
//!
//! All sizes are host-side arithmetic. No MLX array is allocated here; this
//! fixes the geometry an allocator would use to pass block ids to Metal.
//!
//! KV bytes per token for one full-attention layer:
//!
//! ```text
//! 2 (K and V) * kv_heads * head_dim * dtype_bytes
//! ```
//!
//! and per block multiply by `block_tokens` (every physical block is full size,
//! including the last, partially filled block of a sequence).
//!
//! GDN state per linear-attention layer is two regions:
//!
//! ```text
//! conv:      [2 * key_dim + value_dim, conv_width]
//! recurrent: [num_value_heads, key_head_dim, value_head_dim]
//! ```
//!
//! where `key_dim = num_key_heads * key_head_dim`,
//! `value_dim = num_value_heads * value_head_dim`,
//! `conv_width = conv_kernel_dim - 1` (the kernel's history window).
//!
//! PLE state per PLE layer is a conv window plus an n-gram window:
//!
//! ```text
//! conv:  [ple_conv_dim, ple_conv_width]
//! ngram: [ple_ngram_dim, ple_ngram_width]
//! ```

use tachyon_core::config::LinearAttnConfig;

use super::error::{CacheError, CacheResult};

/// KV geometry for the full-attention layers of one model.
///
/// `layers` counts **KV-bearing** layers only (Hybrid Qwen4 has one full
/// attention layer per `full_attention_interval`); linear-attention layers keep
/// GDN state, not a KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    /// Full-attention layers that own K/V.
    pub layers: usize,
    /// Key/value heads (GQA).
    pub kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Element width of the KV slab (2 for bf16/f16, 1 for q8).
    pub dtype_bytes: usize,
    /// Tokens per physical block.
    pub block_tokens: usize,
}

impl KvLayout {
    pub fn new(
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        dtype_bytes: usize,
        block_tokens: usize,
    ) -> CacheResult<Self> {
        if layers == 0 {
            return Err(CacheError::InvalidLayout("kv layers = 0"));
        }
        if kv_heads == 0 {
            return Err(CacheError::InvalidLayout("kv_heads = 0"));
        }
        if head_dim == 0 {
            return Err(CacheError::InvalidLayout("head_dim = 0"));
        }
        if dtype_bytes == 0 {
            return Err(CacheError::InvalidLayout("kv dtype_bytes = 0"));
        }
        if block_tokens == 0 {
            return Err(CacheError::InvalidLayout("block_tokens = 0"));
        }
        Ok(Self {
            layers,
            kv_heads,
            head_dim,
            dtype_bytes,
            block_tokens,
        })
    }

    /// Bytes of one token's K and V across all full-attention layers.
    pub fn bytes_per_token(&self) -> CacheResult<usize> {
        self.layers
            .checked_mul(self.kv_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(self.dtype_bytes))
            .and_then(|v| v.checked_mul(2))
            .ok_or(CacheError::ArithmeticOverflow("kv bytes per token"))
    }

    /// Bytes of one physical block (K and V, all layers).
    pub fn bytes_per_block(&self) -> CacheResult<usize> {
        self.bytes_per_token()?
            .checked_mul(self.block_tokens)
            .ok_or(CacheError::ArithmeticOverflow("kv bytes per block"))
    }

    /// Physical blocks needed for `tokens` tokens: `ceil(tokens / block_tokens)`.
    pub fn blocks_for_tokens(&self, tokens: usize) -> CacheResult<usize> {
        Ok(tokens.div_ceil(self.block_tokens))
    }

    /// Physical bytes held by `tokens` tokens (rounded up to whole blocks).
    ///
    /// This is the slab footprint, not the logical bytes: a 1-token sequence
    /// still reserves one full block.
    pub fn bytes_for_tokens(&self, tokens: usize) -> CacheResult<usize> {
        self.blocks_for_tokens(tokens)?
            .checked_mul(self.bytes_per_block()?)
            .ok_or(CacheError::ArithmeticOverflow("kv bytes for tokens"))
    }

    /// Shape of the K slab (the V slab is identical):
    /// `[max_blocks, layers, kv_heads, block_tokens, head_dim]`.
    ///
    /// One slab of this shape per K and V, with the first axis as the
    /// `BlockId` index.
    pub fn slab_shape(&self, max_blocks: usize) -> CacheResult<[usize; 5]> {
        if max_blocks == 0 {
            return Err(CacheError::InvalidLayout("max_blocks = 0"));
        }
        Ok([
            max_blocks,
            self.layers,
            self.kv_heads,
            self.block_tokens,
            self.head_dim,
        ])
    }

    /// Bytes reserved by a `max_blocks`-slot K+V slab.
    pub fn slab_bytes(&self, max_blocks: usize) -> CacheResult<usize> {
        self.bytes_per_block()?
            .checked_mul(max_blocks)
            .ok_or(CacheError::ArithmeticOverflow("kv slab bytes"))
    }
}

/// GDN (gated-delta) state geometry for one linear-attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnStateLayout {
    /// Causal-conv channels: `2 * key_dim + value_dim`.
    pub conv_dim: usize,
    /// Retained history tokens: `conv_kernel_dim - 1`.
    pub conv_width: usize,
    /// Element width of the conv buffer.
    pub conv_dtype_bytes: usize,
    /// Recurrent-state heads (`num_value_heads`).
    pub recurrent_heads: usize,
    /// Recurrent key width (`key_head_dim`).
    pub key_dim: usize,
    /// Recurrent value width (`value_head_dim`).
    pub value_dim: usize,
    /// Element width of the recurrent buffer (fp32 in the reference model).
    pub recurrent_dtype_bytes: usize,
}

impl GdnStateLayout {
    /// Derive from the model's linear-attention config.
    ///
    /// Qwen GDN convolves over `[q | k | v]`, so the channel count is
    /// `2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim`.
    pub fn from_linear_attn(
        cfg: &LinearAttnConfig,
        conv_dtype_bytes: usize,
        recurrent_dtype_bytes: usize,
    ) -> CacheResult<Self> {
        if conv_dtype_bytes == 0 {
            return Err(CacheError::InvalidLayout("gdn conv_dtype_bytes = 0"));
        }
        if recurrent_dtype_bytes == 0 {
            return Err(CacheError::InvalidLayout("gdn recurrent_dtype_bytes = 0"));
        }
        if cfg.num_key_heads == 0
            || cfg.key_head_dim == 0
            || cfg.num_value_heads == 0
            || cfg.value_head_dim == 0
        {
            return Err(CacheError::InvalidLayout("gdn heads/dims = 0"));
        }
        let conv_width = cfg
            .conv_kernel_dim
            .checked_sub(1)
            .ok_or(CacheError::InvalidLayout("gdn conv_kernel_dim = 0"))?;
        let key_dim = cfg
            .num_key_heads
            .checked_mul(cfg.key_head_dim)
            .ok_or(CacheError::ArithmeticOverflow("gdn key_dim"))?;
        let value_dim = cfg
            .num_value_heads
            .checked_mul(cfg.value_head_dim)
            .ok_or(CacheError::ArithmeticOverflow("gdn value_dim"))?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(value_dim))
            .ok_or(CacheError::ArithmeticOverflow("gdn conv_dim"))?;
        Ok(Self {
            conv_dim,
            conv_width,
            conv_dtype_bytes,
            recurrent_heads: cfg.num_value_heads,
            key_dim: cfg.key_head_dim,
            value_dim: cfg.value_head_dim,
            recurrent_dtype_bytes,
        })
    }

    /// Bytes of the conv window: `conv_dim * conv_width * conv_dtype_bytes`.
    pub fn conv_bytes(&self) -> CacheResult<usize> {
        self.conv_dim
            .checked_mul(self.conv_width)
            .and_then(|v| v.checked_mul(self.conv_dtype_bytes))
            .ok_or(CacheError::ArithmeticOverflow("gdn conv bytes"))
    }

    /// Bytes of the recurrent state:
    /// `recurrent_heads * key_dim * value_dim * recurrent_dtype_bytes`.
    pub fn recurrent_bytes(&self) -> CacheResult<usize> {
        self.recurrent_heads
            .checked_mul(self.key_dim)
            .and_then(|v| v.checked_mul(self.value_dim))
            .and_then(|v| v.checked_mul(self.recurrent_dtype_bytes))
            .ok_or(CacheError::ArithmeticOverflow("gdn recurrent bytes"))
    }

    /// Bytes of one layer's GDN state (conv + recurrent).
    pub fn bytes_per_layer(&self) -> CacheResult<usize> {
        self.conv_bytes()?
            .checked_add(self.recurrent_bytes()?)
            .ok_or(CacheError::ArithmeticOverflow("gdn state bytes"))
    }
}

/// PLE state geometry for one PLE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleStateLayout {
    /// PLE conv channels.
    pub conv_dim: usize,
    /// Retained conv history tokens.
    pub conv_width: usize,
    /// Element width of the conv buffer.
    pub conv_dtype_bytes: usize,
    /// Rows of the n-gram history buffer.
    pub ngram_dim: usize,
    /// Retained n-gram tokens.
    pub ngram_width: usize,
    /// Element width of the n-gram buffer.
    pub ngram_dtype_bytes: usize,
}

impl PleStateLayout {
    pub fn conv_bytes(&self) -> CacheResult<usize> {
        self.conv_dim
            .checked_mul(self.conv_width)
            .and_then(|v| v.checked_mul(self.conv_dtype_bytes))
            .ok_or(CacheError::ArithmeticOverflow("ple conv bytes"))
    }

    pub fn ngram_bytes(&self) -> CacheResult<usize> {
        self.ngram_dim
            .checked_mul(self.ngram_width)
            .and_then(|v| v.checked_mul(self.ngram_dtype_bytes))
            .ok_or(CacheError::ArithmeticOverflow("ple ngram bytes"))
    }

    /// Bytes of one layer's PLE state (conv + ngram).
    pub fn bytes_per_layer(&self) -> CacheResult<usize> {
        self.conv_bytes()?
            .checked_add(self.ngram_bytes()?)
            .ok_or(CacheError::ArithmeticOverflow("ple state bytes"))
    }
}

/// Region kinds stored in a [`ByteState`](super::ByteState).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// GDN causal-conv window.
    GdnConv,
    /// GDN recurrent (delta-rule) state.
    GdnRecurrent,
    /// PLE conv window.
    PleConv,
    /// PLE n-gram history.
    PleNgram,
}

impl StateKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            StateKind::GdnConv => "gdn_conv",
            StateKind::GdnRecurrent => "gdn_recurrent",
            StateKind::PleConv => "ple_conv",
            StateKind::PleNgram => "ple_ngram",
        }
    }
}

/// One flat region inside a byte state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateRegionDesc {
    pub kind: StateKind,
    /// Slot index inside the kind's group (`0..gdn_layers` / `0..ple_layers`).
    pub layer: usize,
    /// Absolute byte offset inside the state buffer.
    pub offset: usize,
    pub len: usize,
}

/// Full per-sequence state geometry: every GDN layer slot plus every PLE layer
/// slot, laid out back to back with no gaps and no overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateLayout {
    /// Number of linear-attention layers that own GDN state.
    pub gdn_layers: usize,
    /// Number of PLE layers that own PLE state.
    pub ple_layers: usize,
    pub gdn: GdnStateLayout,
    pub ple: PleStateLayout,
}

impl StateLayout {
    /// Validate that both halves are computable and the total fits `usize`.
    pub fn new(
        gdn_layers: usize,
        ple_layers: usize,
        gdn: GdnStateLayout,
        ple: PleStateLayout,
    ) -> CacheResult<Self> {
        let layout = Self {
            gdn_layers,
            ple_layers,
            gdn,
            ple,
        };
        layout.total_bytes()?;
        Ok(layout)
    }

    /// Flat regions in write order: per GDN layer `conv` then `recurrent`, then
    /// per PLE layer `conv` then `ngram`.
    pub fn regions(&self) -> CacheResult<Vec<StateRegionDesc>> {
        let count = self
            .gdn_layers
            .checked_add(self.ple_layers)
            .and_then(|v| v.checked_mul(2))
            .ok_or(CacheError::ArithmeticOverflow("state region count"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| CacheError::AllocationFailed {
                bytes: count.saturating_mul(std::mem::size_of::<StateRegionDesc>()),
            })?;

        let gdn_conv = self.gdn.conv_bytes()?;
        let gdn_rec = self.gdn.recurrent_bytes()?;
        let ple_conv = self.ple.conv_bytes()?;
        let ple_ngram = self.ple.ngram_bytes()?;
        let mut offset = 0usize;
        for layer in 0..self.gdn_layers {
            for (kind, len) in [
                (StateKind::GdnConv, gdn_conv),
                (StateKind::GdnRecurrent, gdn_rec),
            ] {
                out.push(StateRegionDesc {
                    kind,
                    layer,
                    offset,
                    len,
                });
                offset = offset
                    .checked_add(len)
                    .ok_or(CacheError::ArithmeticOverflow("state region offset"))?;
            }
        }
        for layer in 0..self.ple_layers {
            for (kind, len) in [
                (StateKind::PleConv, ple_conv),
                (StateKind::PleNgram, ple_ngram),
            ] {
                out.push(StateRegionDesc {
                    kind,
                    layer,
                    offset,
                    len,
                });
                offset = offset
                    .checked_add(len)
                    .ok_or(CacheError::ArithmeticOverflow("state region offset"))?;
            }
        }
        Ok(out)
    }

    /// Total bytes of one sequence's GDN + PLE state.
    pub fn total_bytes(&self) -> CacheResult<usize> {
        let gdn = self
            .gdn_layers
            .checked_mul(self.gdn.bytes_per_layer()?)
            .ok_or(CacheError::ArithmeticOverflow("gdn state total"))?;
        let ple = self
            .ple_layers
            .checked_mul(self.ple.bytes_per_layer()?)
            .ok_or(CacheError::ArithmeticOverflow("ple state total"))?;
        gdn.checked_add(ple)
            .ok_or(CacheError::ArithmeticOverflow("state total"))
    }
}
