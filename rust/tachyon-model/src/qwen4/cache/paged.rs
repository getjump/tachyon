//! Paged attention over the block-table KV cache.
//!
//! A decode step reads the layer's slab through the sequence's block table:
//! the bf16/f16/f32 kernels in `qwen4/paged_attention.metal` are MLX's own
//! vector SDPA kernels (`sdpa_vector` and the two-pass pair) with the
//! key/value address taken from the table instead of a contiguous buffer, so
//! their bits are the same as MLX SDPA over the gathered rows. The int8
//! kernels (`single_i8`, `two_pass_1_i8`, `gather_i8`) dequantize rows with
//! their scales on the fly and are not bit-identical to MLX SDPA over the
//! dequantized rows. Prefill and the opt-in `TACHYON_VERIFY_EXACT=0` batched
//! verification path still gather their rows once per chunk; batched decode,
//! single-position decode and exact verification rows read the table directly.

use std::cell::RefCell;
use std::collections::HashMap;

use tachyon_core::{DType, Error};
use tachyon_mlx::{MetalKernel, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg};

use crate::qwen4::cache::KV_BLOCK;

type R<T> = Result<T, Error>;

const KERNEL_SOURCE: &str = include_str!("../paged_attention.metal");

/// One of the five kernel bodies of `paged_attention.metal`.
fn body(name: &str) -> &'static str {
    let marker = format!("// @@kernel: {name}");
    let start = KERNEL_SOURCE
        .find(&marker)
        .unwrap_or_else(|| panic!("paged_attention.metal: missing {marker}"));
    let rest = &KERNEL_SOURCE[start + marker.len()..];
    let end = rest.find("// @@kernel:").unwrap_or(rest.len());
    &rest[..end]
}

thread_local! {
    static KERNELS: RefCell<HashMap<String, MetalKernel>> = RefCell::new(HashMap::new());
}

fn with_kernel<T>(
    key: String,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    source: &str,
    f: impl FnOnce(&MetalKernel) -> R<T>,
) -> R<T> {
    KERNELS.with(|cell| {
        let mut map = cell.borrow_mut();
        if !map.contains_key(&key) {
            let options = MetalKernelOptions {
                header: "#include <metal_stdlib>\nusing namespace metal;\n".into(),
                ensure_row_contiguous: false,
                ..MetalKernelOptions::default()
            };
            let kernel = tachyon_mlx::metal_kernel(name, inputs, outputs, source, &options)?;
            map.insert(key.clone(), kernel);
        }
        f(map.get(&key).expect("kernel inserted"))
    })
}

fn dtype_supported(d: &str) -> bool {
    matches!(d, "bfloat16" | "float16" | "float32")
}

fn to_dtype(d: &str) -> DType {
    match d {
        "bfloat16" => DType::BF16,
        "float16" => DType::F16,
        "float32" => DType::F32,
        _ => unreachable!(),
    }
}

fn meta(len: usize) -> R<MlxArray> {
    MlxArray::from_bytes(&[1], DType::I32, &(len as i32).to_le_bytes())
}

/// Whether a decode of `q` over a slab cache of `len` positions uses the
/// paged kernel. The kernel reproduces MLX's vector SDPA for head_dim
/// 128/256 GQA except head_dim 128 at 8192+ keys with GQA ratios 8, 12 or
/// 16: MLX dispatches `sdpa_vector_2pass_1_gqa` there and its bits differ
/// (ZAYA's ratio 4 matches). Other geometries use the gathered fallback.
fn supported(q: &MlxArray, k_slab: &MlxArray, v_slab: &MlxArray, len: usize) -> bool {
    if !tachyon_mlx::metal_available() {
        return false;
    }
    let qs = q.shape();
    let ks = k_slab.shape();
    let vs = v_slab.shape();
    qs.len() == 4
        && qs[0] == 1
        && qs[2] == 1
        && ks.len() == 5
        && vs.len() == 5
        && ks[0] == vs[0]
        && ks[1] == 1
        && vs[1] == 1
        && ks[2] == vs[2]
        && ks[3] == KV_BLOCK
        && vs[3] == KV_BLOCK
        && ks[4] == qs[3]
        && vs[4] == qs[3]
        && (qs[3] == 128 || qs[3] == 256)
        && ks[2] > 0
        && qs[1].is_multiple_of(ks[2])
        && !(qs[3] == 128 && len >= 8192 && matches!(qs[1] / ks[2], 8 | 12 | 16))
        && dtype_supported(&q.dtype())
        && q.dtype() == k_slab.dtype()
        && q.dtype() == v_slab.dtype()
}

/// The `blocks` split MLX's `sdpa_vector_2pass` picks for this device.
fn two_pass_blocks(n_keys: usize, gqa_factor: usize, q_len: usize) -> usize {
    let arch = tachyon_mlx::gpu_architecture();
    let devc = arch.chars().last().unwrap_or(' ');
    let n_simds = gqa_factor * q_len;
    let mut blocks = if devc == 's' {
        let mut b = 64;
        if n_keys > 1024 && n_simds > 4 {
            if n_keys <= 8192 {
                b = 128;
            } else if n_keys <= 32768 {
                b = 256;
            } else if n_keys <= 65536 {
                b = 512;
            } else {
                b = 1024;
            }
        }
        b
    } else if devc == 'd' {
        let mut b = 128;
        if n_simds <= 2 && n_keys > 8192 {
            b = 256;
        } else if n_simds >= 6 {
            if (16384..65536).contains(&n_keys) {
                b = 512;
            } else if n_keys >= 65536 {
                b = 1024;
            }
        }
        b
    } else if n_simds >= 4 {
        64
    } else {
        32
    };
    if let Ok(v) = std::env::var("MLX_SDPA_BLOCKS")
        && let Ok(b) = v.parse::<usize>()
        && b > 0
    {
        blocks = b.div_ceil(32) * 32;
    }
    blocks
}

/// One-position dense decode `out = softmax(scale q k^T) v` over a block-table
/// slab. `table` holds the sequence's physical block ids, `len` its valid
/// positions. `None` when this geometry takes the gathered fallback.
pub(crate) fn dense_decode(
    q: &MlxArray,
    k_slab: &MlxArray,
    v_slab: &MlxArray,
    table: &MlxArray,
    len: usize,
    scale: f32,
) -> R<Option<MlxArray>> {
    if len == 0 || !supported(q, k_slab, v_slab, len) {
        return Ok(None);
    }
    let q = q.contiguous()?;
    let qs = q.shape();
    let ks = k_slab.shape();
    let (hq, hkv, dim) = (qs[1], ks[2], qs[3]);
    let dtype = to_dtype(&q.dtype());
    let gqa = hq / hkv;
    let meta = meta(len)?;
    let scale_bits = scale.to_bits() as i32;
    let arch = tachyon_mlx::gpu_architecture();
    let devc = arch.chars().last().unwrap_or(' ');
    let two_pass = ((devc == 'd' || devc == 's') && len >= 1024) || (hkv < hq && len >= 4096);
    if !two_pass {
        let cache_key = format!(
            "single_{}_{}_{}_{}_{}",
            q.dtype(),
            dim,
            dim,
            KV_BLOCK,
            scale_bits
        );
        let source = body("single");
        let kernel_name = "tachyon_paged_sdpa_single";
        let inputs = ["queries", "k_slab", "v_slab", "table", "meta"];
        let outputs = ["out"];
        return with_kernel(
            cache_key,
            kernel_name,
            &inputs,
            &outputs,
            source,
            |kernel| {
                let mut out = kernel.apply(
                    &[&q, k_slab, v_slab, table, &meta],
                    &[MetalOutput {
                        shape: vec![1, hq, 1, dim],
                        dtype,
                    }],
                    [(hq * 1024) as i32, 1, 1],
                    [1024, 1, 1],
                    &[
                        ("T", TemplateArg::DType(dtype)),
                        ("D", TemplateArg::Int(dim as i32)),
                        ("V", TemplateArg::Int(dim as i32)),
                        ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                        ("SCALE_BITS", TemplateArg::Int(scale_bits)),
                    ],
                    None,
                    false,
                )?;
                Ok(out.pop())
            },
        );
    }
    let blocks = two_pass_blocks(len, gqa, 1);
    let cache_key = format!(
        "2p1_{}_{}_{}_{}_{}_{}",
        q.dtype(),
        dim,
        dim,
        KV_BLOCK,
        blocks,
        scale_bits
    );
    let source = body("two_pass_1");
    let kernel_name = "tachyon_paged_sdpa_2pass_1";
    let inputs = ["queries", "k_slab", "v_slab", "table", "meta"];
    let outputs = ["out", "sums", "maxs"];
    let parts = with_kernel(
        cache_key,
        kernel_name,
        &inputs,
        &outputs,
        source,
        |kernel| {
            kernel.apply(
                &[&q, k_slab, v_slab, table, &meta],
                &[
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks, dim],
                        dtype,
                    },
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks],
                        dtype: DType::F32,
                    },
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks],
                        dtype: DType::F32,
                    },
                ],
                [(hkv * 32) as i32, gqa as i32, blocks as i32],
                [32, gqa as i32, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("D", TemplateArg::Int(dim as i32)),
                    ("V", TemplateArg::Int(dim as i32)),
                    ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                    ("SCALE_BITS", TemplateArg::Int(scale_bits)),
                ],
                None,
                false,
            )
        },
    )?;
    let (partials, sums, maxs) = (&parts[0], &parts[1], &parts[2]);
    let cache_key = format!("2p2_{}_{}_{}", q.dtype(), dim, blocks);
    let source = body("two_pass_2");
    let kernel_name = "tachyon_paged_sdpa_2pass_2";
    let inputs = ["partials", "sums", "maxs"];
    let outputs = ["out"];
    with_kernel(
        cache_key,
        kernel_name,
        &inputs,
        &outputs,
        source,
        |kernel| {
            let mut out = kernel.apply(
                &[partials, sums, maxs],
                &[MetalOutput {
                    shape: vec![1, hq, 1, dim],
                    dtype,
                }],
                [(hq * 1024) as i32, 1, 1],
                [1024, 1, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("D", TemplateArg::Int(dim as i32)),
                    ("V", TemplateArg::Int(dim as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
                None,
                false,
            )?;
            Ok(out.pop())
        },
    )
}

fn meta2(len: usize, n_i8: usize) -> R<MlxArray> {
    let mut bytes = Vec::with_capacity(8);
    bytes.extend_from_slice(&(len as i32).to_le_bytes());
    bytes.extend_from_slice(&(n_i8 as i32).to_le_bytes());
    MlxArray::from_bytes(&[2], DType::I32, &bytes)
}

fn supported_i8(
    q: &MlxArray,
    k_i8: &MlxArray,
    v_i8: &MlxArray,
    k_scales: &MlxArray,
    v_scales: &MlxArray,
    k_tail: &MlxArray,
    v_tail: &MlxArray,
) -> bool {
    if !tachyon_mlx::metal_available() {
        return false;
    }
    let qs = q.shape();
    let ks = k_i8.shape();
    let ts = k_tail.shape();
    let ss = k_scales.shape();
    qs.len() == 4
        && qs[0] == 1
        && qs[2] == 1
        && ks.len() == 5
        && ts.len() == 5
        && ss.len() == 3
        && v_i8.shape() == ks
        && v_tail.shape() == ts
        && v_scales.shape() == ss
        && ks[1] == 1
        && ts[1] == 1
        && ks[2] == ts[2]
        && ks[3] == KV_BLOCK
        && ts[3] == KV_BLOCK
        && ks[4] == qs[3]
        && ts[4] == qs[3]
        && ss == [ks[0], 1, ks[2]]
        && (qs[3] == 128 || qs[3] == 256)
        && ks[2] > 0
        && qs[1].is_multiple_of(ks[2])
        && dtype_supported(&q.dtype())
        && q.dtype() == k_tail.dtype()
        && q.dtype() == v_tail.dtype()
        && k_i8.dtype() == "int8"
        && v_i8.dtype() == "int8"
        && k_scales.dtype() == "float32"
        && v_scales.dtype() == "float32"
}

/// One-position dense decode over an int8 paged cache plus its plain tail
/// block. `table` holds physical rows (int8 slab rows for logical blocks below
/// `n_i8`, plain tail rows after). `None` when the geometry takes the gathered
/// fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_decode_i8(
    q: &MlxArray,
    k_i8: &MlxArray,
    v_i8: &MlxArray,
    k_scales: &MlxArray,
    v_scales: &MlxArray,
    k_tail: &MlxArray,
    v_tail: &MlxArray,
    table: &MlxArray,
    len: usize,
    n_i8: usize,
    scale: f32,
) -> R<Option<MlxArray>> {
    if len == 0
        || !supported_i8(q, k_i8, v_i8, k_scales, v_scales, k_tail, v_tail)
        || n_i8 > len.div_ceil(KV_BLOCK)
    {
        return Ok(None);
    }
    let q = q.contiguous()?;
    let qs = q.shape();
    let ks = k_i8.shape();
    let (hq, hkv, dim) = (qs[1], ks[2], qs[3]);
    let dtype = to_dtype(&q.dtype());
    let gqa = hq / hkv;
    let meta = meta2(len, n_i8)?;
    let scale_bits = scale.to_bits() as i32;
    let arch = tachyon_mlx::gpu_architecture();
    let devc = arch.chars().last().unwrap_or(' ');
    let two_pass = ((devc == 'd' || devc == 's') && len >= 1024) || (hkv < hq && len >= 4096);
    if !two_pass {
        let cache_key = format!(
            "single_i8_{}_{}_{}_{}",
            q.dtype(),
            dim,
            KV_BLOCK,
            scale_bits
        );
        let source = body("single_i8");
        let kernel_name = "tachyon_paged_sdpa_single_i8";
        let inputs = [
            "queries", "k_i8", "v_i8", "k_scales", "v_scales", "k_tail", "v_tail", "table", "meta",
        ];
        let outputs = ["out"];
        return with_kernel(
            cache_key,
            kernel_name,
            &inputs,
            &outputs,
            source,
            |kernel| {
                let mut out = kernel.apply(
                    &[
                        &q, k_i8, v_i8, k_scales, v_scales, k_tail, v_tail, table, &meta,
                    ],
                    &[MetalOutput {
                        shape: vec![1, hq, 1, dim],
                        dtype,
                    }],
                    [(hq * 1024) as i32, 1, 1],
                    [1024, 1, 1],
                    &[
                        ("T", TemplateArg::DType(dtype)),
                        ("S", TemplateArg::DType(DType::I8)),
                        ("D", TemplateArg::Int(dim as i32)),
                        ("V", TemplateArg::Int(dim as i32)),
                        ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                        ("SCALE_BITS", TemplateArg::Int(scale_bits)),
                    ],
                    None,
                    false,
                )?;
                Ok(out.pop())
            },
        );
    }
    let blocks = two_pass_blocks(len, gqa, 1);
    let cache_key = format!(
        "2p1_i8_{}_{}_{}_{}_{}",
        q.dtype(),
        dim,
        KV_BLOCK,
        blocks,
        scale_bits
    );
    let source = body("two_pass_1_i8");
    let kernel_name = "tachyon_paged_sdpa_2pass_1_i8";
    let inputs = [
        "queries", "k_i8", "v_i8", "k_scales", "v_scales", "k_tail", "v_tail", "table", "meta",
    ];
    let outputs = ["out", "sums", "maxs"];
    let parts = with_kernel(
        cache_key,
        kernel_name,
        &inputs,
        &outputs,
        source,
        |kernel| {
            kernel.apply(
                &[
                    &q, k_i8, v_i8, k_scales, v_scales, k_tail, v_tail, table, &meta,
                ],
                &[
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks, dim],
                        dtype,
                    },
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks],
                        dtype: DType::F32,
                    },
                    MetalOutput {
                        shape: vec![1, hq, 1, blocks],
                        dtype: DType::F32,
                    },
                ],
                [(hkv * 32) as i32, gqa as i32, blocks as i32],
                [32, gqa as i32, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("S", TemplateArg::DType(DType::I8)),
                    ("D", TemplateArg::Int(dim as i32)),
                    ("V", TemplateArg::Int(dim as i32)),
                    ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                    ("SCALE_BITS", TemplateArg::Int(scale_bits)),
                ],
                None,
                false,
            )
        },
    )?;
    let (partials, sums, maxs) = (&parts[0], &parts[1], &parts[2]);
    let cache_key = format!("2p2_{}_{}_{}", q.dtype(), dim, blocks);
    let source = body("two_pass_2");
    let kernel_name = "tachyon_paged_sdpa_2pass_2";
    let inputs = ["partials", "sums", "maxs"];
    let outputs = ["out"];
    with_kernel(
        cache_key,
        kernel_name,
        &inputs,
        &outputs,
        source,
        |kernel| {
            let mut out = kernel.apply(
                &[partials, sums, maxs],
                &[MetalOutput {
                    shape: vec![1, hq, 1, dim],
                    dtype,
                }],
                [(hq * 1024) as i32, 1, 1],
                [1024, 1, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("D", TemplateArg::Int(dim as i32)),
                    ("V", TemplateArg::Int(dim as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                ],
                None,
                false,
            )?;
            Ok(out.pop())
        },
    )
}

const GATHER_I8_SOURCE: &str = r#"
    uint lane = thread_position_in_grid.x;
    uint p = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint picks = tok_shape[2];
    int N = meta[0];
    int NQ = meta[1];
    int t = clamp(int(tok[p * tok_strides[2]]), 0, N - 1);
    int lb = t / BLOCK;
    int pos = t - lb * BLOCK;
    int pb = table[lb];
    size_t o = (size_t(h) * picks + p) * DIM;
    device T* ko = k_out + o;
    device T* vo = v_out + o;
    if (lb < NQ) {
      float ks = k_scales[int64_t(pb) * k_scales_strides[0] +
          int64_t(h) * k_scales_strides[2]];
      float vs = v_scales[int64_t(pb) * v_scales_strides[0] +
          int64_t(h) * v_scales_strides[2]];
      const device S* kr = k_i8 + int64_t(pb) * k_i8_strides[0] +
          int64_t(h) * k_i8_strides[2] + int64_t(pos) * k_i8_strides[3];
      const device S* vr = v_i8 + int64_t(pb) * v_i8_strides[0] +
          int64_t(h) * v_i8_strides[2] + int64_t(pos) * v_i8_strides[3];
      for (uint d = lane; d < DIM; d += LANES) {
        ko[d] = static_cast<T>(static_cast<float>(kr[d]) * ks);
        vo[d] = static_cast<T>(static_cast<float>(vr[d]) * vs);
      }
    } else {
      const device T* kr = k_tail + int64_t(pb) * k_tail_strides[0] +
          int64_t(h) * k_tail_strides[2] + int64_t(pos) * k_tail_strides[3];
      const device T* vr = v_tail + int64_t(pb) * v_tail_strides[0] +
          int64_t(h) * v_tail_strides[2] + int64_t(pos) * v_tail_strides[3];
      for (uint d = lane; d < DIM; d += LANES) {
        ko[d] = kr[d];
        vo[d] = vr[d];
      }
    }
"#;

/// Gather picked rows from an int8 paged cache plus its plain tail block into
/// contiguous dequantized `[1, kv_heads, picks, dim]` arrays of `q`'s dtype.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_paged_i8(
    q: &MlxArray,
    k_i8: &MlxArray,
    v_i8: &MlxArray,
    k_scales: &MlxArray,
    v_scales: &MlxArray,
    k_tail: &MlxArray,
    v_tail: &MlxArray,
    table: &MlxArray,
    len: usize,
    n_i8: usize,
    tok: &MlxArray,
) -> R<Option<(MlxArray, MlxArray)>> {
    if !tachyon_mlx::metal_available() || len == 0 {
        return Ok(None);
    }
    let ks = k_i8.shape();
    let ts = tok.shape();
    if !supported_i8(q, k_i8, v_i8, k_scales, v_scales, k_tail, v_tail)
        || ts.len() != 3
        || ts[0] != 1
        || ts[1] != 1
        || tok.dtype() != "int32"
        || ts[2] == 0
    {
        return Ok(None);
    }
    let (heads, dim, picks) = (ks[2], ks[4], ts[2]);
    let dtype = to_dtype(&q.dtype());
    let meta = meta2(len, n_i8)?;
    let cache_key = format!("gather_i8_{}_{}_{}", q.dtype(), dim, KV_BLOCK);
    let inputs = [
        "k_i8", "v_i8", "k_scales", "v_scales", "k_tail", "v_tail", "table", "meta", "tok",
    ];
    let outputs = ["k_out", "v_out"];
    let out = with_kernel(
        cache_key,
        "tachyon_paged_gather_rows_i8",
        &inputs,
        &outputs,
        GATHER_I8_SOURCE,
        |kernel| {
            kernel.apply(
                &[
                    k_i8, v_i8, k_scales, v_scales, k_tail, v_tail, table, &meta, tok,
                ],
                &[
                    MetalOutput {
                        shape: vec![1, heads, picks, dim],
                        dtype,
                    },
                    MetalOutput {
                        shape: vec![1, heads, picks, dim],
                        dtype,
                    },
                ],
                [GATHER_LANES as i32, picks as i32, heads as i32],
                [GATHER_LANES as i32, GATHER_ROWS.min(picks) as i32, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("S", TemplateArg::DType(DType::I8)),
                    ("DIM", TemplateArg::Int(dim as i32)),
                    ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                    ("LANES", TemplateArg::Int(GATHER_LANES as i32)),
                ],
                None,
                false,
            )
        },
    )?;
    let mut out = out.into_iter();
    match (out.next(), out.next()) {
        (Some(k), Some(v)) => Ok(Some((k, v))),
        _ => Err(Error::Mlx("paged int8 gather returned no outputs".into())),
    }
}

/// Body of the paged row gather: copy the picked rows `tok` out of the slab
/// through the block table, the same elements `gather_rows` copies from a
/// contiguous cache.
const GATHER_SOURCE: &str = r#"
    uint lane = thread_position_in_grid.x;
    uint p = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint picks = tok_shape[2];
    int N = meta[0];
    int t = clamp(int(tok[p * tok_strides[2]]), 0, N - 1);
    int lb = t / BLOCK;
    int pos = t - lb * BLOCK;
    int pb = table[lb];
    const device T* kr = k_slab + int64_t(pb) * k_slab_strides[0] +
        int64_t(h) * k_slab_strides[2] + int64_t(pos) * k_slab_strides[3];
    const device T* vr = v_slab + int64_t(pb) * v_slab_strides[0] +
        int64_t(h) * v_slab_strides[2] + int64_t(pos) * v_slab_strides[3];
    int64_t kd = k_slab_strides[4];
    int64_t vd = v_slab_strides[4];
    size_t o = (size_t(h) * picks + p) * DIM;
    device T* ko = k_out + o;
    device T* vo = v_out + o;
    if (kd == 1 && vd == 1) {
        #pragma clang loop unroll(full)
        for (uint d = lane; d < DIM; d += LANES) {
            ko[d] = kr[d];
            vo[d] = vr[d];
        }
    } else {
        for (uint d = lane; d < DIM; d += LANES) {
            ko[d] = kr[d * kd];
            vo[d] = vr[d * vd];
        }
    }
"#;

const GATHER_LANES: usize = 64;
const GATHER_ROWS: usize = 4;

/// Gather the picked rows `tok` (`[1, 1, picks]`, int32) from a block-table
/// slab into contiguous `[1, kv_heads, picks, dim]` arrays. `None` when the
/// geometry does not take the kernel.
pub(crate) fn gather_paged(
    k_slab: &MlxArray,
    v_slab: &MlxArray,
    table: &MlxArray,
    len: usize,
    tok: &MlxArray,
) -> R<Option<(MlxArray, MlxArray)>> {
    if !tachyon_mlx::metal_available() || len == 0 {
        return Ok(None);
    }
    let ks = k_slab.shape();
    let ts = tok.shape();
    if ks.len() != 5
        || ks[1] != 1
        || ks[3] != KV_BLOCK
        || !dtype_supported(&k_slab.dtype())
        || k_slab.dtype() != v_slab.dtype()
        || ts.len() != 3
        || ts[0] != 1
        || ts[1] != 1
        || tok.dtype() != "int32"
        || ts[2] == 0
    {
        return Ok(None);
    }
    let (heads, dim, picks) = (ks[2], ks[4], ts[2]);
    let dtype = to_dtype(&k_slab.dtype());
    let meta = meta(len)?;
    let cache_key = format!("gather_{}_{}_{}", k_slab.dtype(), dim, KV_BLOCK);
    let inputs = ["k_slab", "v_slab", "table", "meta", "tok"];
    let outputs = ["k_out", "v_out"];
    let out = with_kernel(
        cache_key,
        "tachyon_paged_gather_rows",
        &inputs,
        &outputs,
        GATHER_SOURCE,
        |kernel| {
            kernel.apply(
                &[k_slab, v_slab, table, &meta, tok],
                &[
                    MetalOutput {
                        shape: vec![1, heads, picks, dim],
                        dtype,
                    },
                    MetalOutput {
                        shape: vec![1, heads, picks, dim],
                        dtype,
                    },
                ],
                [GATHER_LANES as i32, picks as i32, heads as i32],
                [GATHER_LANES as i32, GATHER_ROWS.min(picks) as i32, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("DIM", TemplateArg::Int(dim as i32)),
                    ("BLOCK", TemplateArg::Int(KV_BLOCK as i32)),
                    ("LANES", TemplateArg::Int(GATHER_LANES as i32)),
                ],
                None,
                false,
            )
        },
    )?;
    let mut out = out.into_iter();
    match (out.next(), out.next()) {
        (Some(k), Some(v)) => Ok(Some((k, v))),
        _ => Err(Error::Mlx("paged gather returned no outputs".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MLX's head_dim 128 large-context GQA dispatch differs at ratios 8, 12
    /// and 16; those geometries must take the gathered fallback.
    #[test]
    fn head_dim_128_large_gqa_ratios_fall_back() {
        if !tachyon_mlx::metal_available() {
            return;
        }
        let hkv = 2usize;
        let k = MlxArray::zeros(&[1, 1, hkv, KV_BLOCK, 128], DType::BF16).unwrap();
        let v = MlxArray::zeros(&[1, 1, hkv, KV_BLOCK, 128], DType::BF16).unwrap();
        for ratio in [4usize, 8, 12, 16] {
            let q = MlxArray::zeros(&[1, ratio * hkv, 1, 128], DType::BF16).unwrap();
            let expected = !matches!(ratio, 8 | 12 | 16);
            assert_eq!(
                supported(&q, &k, &v, 8192),
                expected,
                "ratio {ratio} at 8192 keys"
            );
            assert!(
                supported(&q, &k, &v, 8191),
                "ratio {ratio} below 8192 keys stays paged"
            );
        }
        let q = MlxArray::zeros(&[1, 8 * hkv, 1, 256], DType::BF16).unwrap();
        let k = MlxArray::zeros(&[1, 1, hkv, KV_BLOCK, 256], DType::BF16).unwrap();
        let v = MlxArray::zeros(&[1, 1, hkv, KV_BLOCK, 256], DType::BF16).unwrap();
        assert!(supported(&q, &k, &v, 8192), "head_dim 256 stays paged");
    }
}
