//! A tiny synthetic Muse Glimmer GGUF for tests of every lane: the real
//! tensor names, types and layout rules, random weights, no tokenizer. The
//! writer is independent of the parser in `tachyon-formats`.

use std::path::{Path, PathBuf};

use super::config::GlimmerConfig;

const F32: u32 = 0;
const Q4_K: u32 = 12;

/// xorshift64*: deterministic across platforms.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// `blocks` random `Q4_K` super-blocks (144 bytes each). The two `f16` scales
/// are finite and small; the 6-bit scales, mins and the nibbles are random.
pub fn random_q4_k(rng: &mut Rng, blocks: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks * 144);
    for _ in 0..blocks {
        for _ in 0..2 {
            let exponent = 4 + rng.next_u64() % 8;
            let bits = (exponent << 10) | (rng.next_u64() & 0x3ff);
            out.extend_from_slice(&(bits as u16).to_le_bytes());
        }
        for _ in 0..140 {
            out.push(rng.next_u64() as u8);
        }
    }
    out
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

/// Builds GGUF v3 bytes. Metadata keeps insertion order.
pub struct GgufBuilder {
    kv: Vec<(String, Vec<u8>)>,
    tensors: Vec<Tensor>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        GgufBuilder {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn put(&mut self, key: &str, type_id: u32, payload: &[u8]) -> &mut Self {
        let mut v = type_id.to_le_bytes().to_vec();
        v.extend_from_slice(payload);
        self.kv.retain(|(k, _)| k != key);
        self.kv.push((key.to_owned(), v));
        self
    }

    pub fn u32(&mut self, key: &str, value: u32) -> &mut Self {
        self.put(key, 4, &value.to_le_bytes())
    }

    pub fn f32(&mut self, key: &str, value: f32) -> &mut Self {
        self.put(key, 6, &value.to_le_bytes())
    }

    pub fn string(&mut self, key: &str, value: &str) -> &mut Self {
        let mut p = (value.len() as u64).to_le_bytes().to_vec();
        p.extend_from_slice(value.as_bytes());
        self.put(key, 8, &p)
    }

    pub fn bools(&mut self, key: &str, values: &[bool]) -> &mut Self {
        let mut p = 7u32.to_le_bytes().to_vec();
        p.extend_from_slice(&(values.len() as u64).to_le_bytes());
        p.extend(values.iter().map(|&b| u8::from(b)));
        self.put(key, 9, &p)
    }

    pub fn remove_key(&mut self, key: &str) -> &mut Self {
        self.kv.retain(|(k, _)| k != key);
        self
    }

    /// `dims` in GGUF order (fastest varying first); `ggml_type` is the raw id
    /// (0 for `F32`, 12 for `Q4_K`). Replaces a tensor of the same name.
    pub fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> &mut Self {
        self.remove_tensor(name);
        self.tensors.push(Tensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
        self
    }

    pub fn remove_tensor(&mut self, name: &str) -> &mut Self {
        self.tensors.retain(|t| t.name != name);
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (key, value) in &self.kv {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(value);
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for t in &self.tensors {
            offsets.push(offset);
            offset += (t.data.len() as u64).next_multiple_of(32);
        }
        for (t, offset) in self.tensors.iter().zip(&offsets) {
            out.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            out.extend_from_slice(t.name.as_bytes());
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32), 0);
        for t in &self.tensors {
            out.extend_from_slice(&t.data);
            out.resize(out.len().next_multiple_of(32), 0);
        }
        out
    }
}

/// Geometry of the tiny checkpoint: 4 layers (every 4th is full attention),
/// hidden 256, 2 heads of 128, 1 KV head, vocabulary 32.
pub fn tiny_config() -> GlimmerConfig {
    GlimmerConfig {
        vocab: 32,
        hidden: 256,
        intermediate: 512,
        layers: 4,
        heads: 2,
        kv_heads: 1,
        head_dim: 128,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        rope_theta: 500000.0,
        sliding_window: 8,
        full_attention: vec![false, false, false, true],
        logit_scale: 0.196_116_13,
        logit_softcap: 20.0,
        max_positions: 64,
        bos: 1,
        eos: vec![2, 3],
    }
}

/// A complete tiny checkpoint as a builder, so a test can drop or retype a
/// tensor before [`GgufBuilder::build`].
pub fn tiny_builder(seed: u64) -> GgufBuilder {
    let c = tiny_config();
    let mut rng = Rng::new(seed);
    let mut b = GgufBuilder::new();
    b.string("general.architecture", "muse-glimmer")
        .u32("muse-glimmer.block_count", c.layers as u32)
        .u32("muse-glimmer.context_length", c.max_positions as u32)
        .u32("muse-glimmer.embedding_length", c.hidden as u32)
        .u32("muse-glimmer.feed_forward_length", c.intermediate as u32)
        .u32("muse-glimmer.attention.head_count", c.heads as u32)
        .u32("muse-glimmer.attention.head_count_kv", c.kv_heads as u32)
        .f32("muse-glimmer.rope.freq_base", c.rope_theta)
        .f32("muse-glimmer.attention.layer_norm_rms_epsilon", c.rms_eps)
        .u32("muse-glimmer.attention.key_length", c.head_dim as u32)
        .u32("muse-glimmer.attention.value_length", c.head_dim as u32)
        .f32("muse-glimmer.final_logit_softcapping", c.logit_softcap)
        .f32("muse-glimmer.logit_scale", c.logit_scale)
        .u32(
            "muse-glimmer.attention.sliding_window",
            c.sliding_window as u32,
        )
        .bools(
            "muse-glimmer.attention.sliding_window_pattern",
            &c.full_attention.iter().map(|f| !f).collect::<Vec<_>>(),
        )
        .u32("tokenizer.ggml.bos_token_id", c.bos)
        .u32("tokenizer.ggml.eos_token_id", c.eos[0])
        .u32("tokenizer.ggml.eot_token_id", c.eos[1]);

    let (h, qd, kd, ff) = (
        c.hidden,
        c.heads * c.head_dim,
        c.kv_heads * c.head_dim,
        c.intermediate,
    );
    let mut matrix = |b: &mut GgufBuilder, name: String, rows: usize, cols: usize| {
        let data = random_q4_k(&mut rng, rows * cols / 256);
        b.tensor(&name, &[cols as u64, rows as u64], Q4_K, data);
    };
    matrix(&mut b, "token_embd.weight".into(), c.vocab, h);
    matrix(&mut b, "output.weight".into(), c.vocab, h);
    for l in 0..c.layers {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        matrix(&mut b, p("attn_q"), qd, h);
        matrix(&mut b, p("attn_k"), kd, h);
        matrix(&mut b, p("attn_v"), kd, h);
        matrix(&mut b, p("attn_gate"), qd, h);
        matrix(&mut b, p("attn_output"), h, qd);
        matrix(&mut b, p("ffn_gate"), ff, h);
        matrix(&mut b, p("ffn_up"), ff, h);
        matrix(&mut b, p("ffn_down"), h, ff);
    }
    let mut vector = |b: &mut GgufBuilder, name: String, len: usize| {
        let mut data = Vec::with_capacity(len * 4);
        for _ in 0..len {
            data.extend_from_slice(&(1.0 + 0.1 * rng.unit()).to_le_bytes());
        }
        b.tensor(&name, &[len as u64], F32, data);
    };
    vector(&mut b, "output_norm.weight".into(), h);
    for l in 0..c.layers {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        for norm in [
            "attn_norm",
            "post_attention_norm",
            "post_ffw_norm",
            "ffn_norm",
        ] {
            vector(&mut b, p(norm), h);
        }
        vector(&mut b, p("attn_q_norm"), c.head_dim);
        vector(&mut b, p("attn_k_norm"), c.head_dim);
    }
    b
}

/// The tiny checkpoint as bytes.
pub fn tiny_gguf(seed: u64) -> Vec<u8> {
    tiny_builder(seed).build()
}

/// Writes the tiny checkpoint to `dir/tiny-glimmer.gguf`.
pub fn write_tiny_gguf(dir: &Path, seed: u64) -> std::io::Result<PathBuf> {
    let path = dir.join("tiny-glimmer.gguf");
    std::fs::write(&path, tiny_gguf(seed))?;
    Ok(path)
}
