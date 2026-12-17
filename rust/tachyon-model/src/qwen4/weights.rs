//! Checkpoint tensors -> MLX arrays for the Qwen4 graph.
//!
//! Every tensor is copied once out of the mmapped shard (`Store::read_view`)
//! into an [`MlxArray`] of the stored dtype, so the 4-bit packed weights,
//! bf16 scales/biases and bf16 norms reach the device unchanged. Two
//! exceptions: with `TACHYON_WEIGHTS_MMAP=1` on macOS every large
//! single-segment tensor is a no-copy view over the shard mapping instead,
//! and [`Loader::host_rows`]: the PLE n-gram tables (11.5 GB, 16 rows
//! read a token) stay in the shard mappings and are read in place.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use tachyon_core::{DType, Error, QuantSpec};
use tachyon_mlx::{HostColumn, HostRows, MlxArray};

use crate::load::aligned::Sidecar;
use crate::load::{Fold, LoadError, Store, WeightMap};

use super::lora::Lora;
use super::moe_cache::ExpertCache;
use super::ops::shape_i64;

pub type R<T> = Result<T, Error>;

/// Name -> tensor lookup over the loader's map plus the byte reader of the store.
pub struct Loader<'a> {
    store: &'a Store,
    map: &'a WeightMap,
    /// `TACHYON_MEM_BUDGET`: routed experts live in the cache, not here.
    moe_cache: Option<Rc<RefCell<ExpertCache>>>,
    /// PEFT LoRA adapter merged into each targeted linear at load.
    lora: Option<Rc<Lora>>,
    /// Serve large tensors as no-copy views over the shard mappings.
    mmap: bool,
    /// Aligned copies of the tensors the shards store at awkward addresses.
    sidecar: Option<Sidecar>,
    stats: MmapStats,
}

/// What `Loader::array` did with each large tensor, in bytes.
#[derive(Default)]
struct MmapStats {
    direct: Cell<u64>,
    sidecar: Cell<u64>,
    copied_misaligned: Cell<u64>,
    copied_refused: Cell<u64>,
    copied_small: Cell<u64>,
}

/// Tensors below this many bytes are copied: norms, routers and gates are
/// tiny, and a mapped buffer costs a Metal object plus page rounding.
pub const MMAP_MIN_BYTES: u64 = 1 << 20;

/// `TACHYON_WEIGHTS_MMAP=1` on macOS; every other target keeps the copy.
pub fn weights_mmap_enabled() -> bool {
    cfg!(target_os = "macos") && std::env::var("TACHYON_WEIGHTS_MMAP").is_ok_and(|v| v == "1")
}

impl<'a> Loader<'a> {
    pub fn new(store: &'a Store, map: &'a WeightMap) -> Self {
        Self {
            store,
            map,
            moe_cache: None,
            lora: None,
            mmap: false,
            sidecar: None,
            stats: MmapStats::default(),
        }
        .with_mmap(weights_mmap_enabled())
    }

    /// Override the `TACHYON_WEIGHTS_MMAP` default (tests, benches). Turning
    /// it on opens the aligned sidecar named by `TACHYON_WEIGHTS_ALIGNED`
    /// (default `<checkpoint>/.tachyon-aligned`) if there is one.
    pub fn with_mmap(mut self, on: bool) -> Self {
        self.mmap = on && cfg!(target_os = "macos");
        self.sidecar = None;
        if self.mmap {
            let dir = aligned_dir(self.store);
            match Sidecar::open(&dir, self.store) {
                Ok(found) => self.sidecar = found,
                Err(e) => eprintln!("weights-mmap: ignoring sidecar {}: {e}", dir.display()),
            }
        }
        self
    }

    /// Source ranges `(shard, offset, len)` that `array` would serve in
    /// place were it not for their address: single-segment, large and not a
    /// multiple of the dtype size. This is what the sidecar must contain.
    pub fn misaligned_segments(&self) -> Vec<(usize, u64, u64)> {
        self.map
            .tensors
            .values()
            .filter(|v| v.fold == Fold::None && v.segments.len() == 1)
            .filter(|v| v.nbytes() >= MMAP_MIN_BYTES)
            .filter(|v| v.segments[0].offset % v.dtype.bytes() as u64 != 0)
            .map(|v| (v.segments[0].file, v.segments[0].offset, v.segments[0].len))
            .collect()
    }

    /// Attach the hot-set expert cache; every `SwitchLinear` then loads a
    /// zero-expert placeholder instead of the 18.12 GB of routed experts.
    pub fn with_moe_cache(mut self, cache: Option<Rc<RefCell<ExpertCache>>>) -> Self {
        self.moe_cache = cache;
        self
    }

    /// Attach a PEFT LoRA adapter; every targeted `linear` is merged and
    /// requantized at load. The expert hot-set cache reads base weights
    /// directly, so a LoRA adapter is refused together with `TACHYON_MEM_BUDGET`.
    pub fn with_lora(mut self, lora: Option<Rc<Lora>>) -> Self {
        self.lora = lora;
        self
    }

    pub(crate) fn moe_cache(&self) -> Option<&Rc<RefCell<ExpertCache>>> {
        self.moe_cache.as_ref()
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.get(name).is_some()
    }

    /// Upload one tensor, keeping its dtype and shape.
    pub fn array(&self, name: &str) -> R<MlxArray> {
        let view = self
            .map
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("missing tensor {name}")))?;
        if view.fold != Fold::None {
            return Err(Error::InvalidConfig(format!(
                "{name}: folded norm values are not supported by the Qwen4 sanitize path"
            )));
        }
        if self.mmap
            && let Some(array) = self.try_map(name, view)
        {
            return Ok(array);
        }
        let bytes = self
            .store
            .read_view(view)
            .map_err(|e| load_error(name, e))?;
        MlxArray::from_bytes(&view.shape, view.dtype, &bytes)
    }

    /// A no-copy view of `view`, or `None` (with the reason counted) when the
    /// tensor has to be copied.
    fn try_map(&self, name: &str, view: &crate::load::TensorView) -> Option<MlxArray> {
        let bytes = view.nbytes();
        if view.segments.len() != 1 || bytes < MMAP_MIN_BYTES {
            bump(&self.stats.copied_small, bytes);
            return None;
        }
        let seg = &view.segments[0];
        let shard = self.store.shards.get(seg.file)?;
        let itemsize = view.dtype.bytes() as u64;
        let (path, offset, counter) = if seg.offset.is_multiple_of(itemsize) {
            (shard.path.clone(), seg.offset, &self.stats.direct)
        } else {
            let found = self
                .sidecar
                .as_ref()
                .map(|s| s.locate(seg.file, seg.offset, seg.len));
            match found {
                Some(Ok(Some((data, dst)))) => (data.to_path_buf(), dst, &self.stats.sidecar),
                Some(Err(e)) => {
                    warn_mmap_fallback(name, &Error::Io(e.to_string()));
                    bump(&self.stats.copied_refused, bytes);
                    return None;
                }
                _ => {
                    bump(&self.stats.copied_misaligned, bytes);
                    return None;
                }
            }
        };
        match MlxArray::from_mapped_file(&path, offset, &view.shape, view.dtype) {
            Ok(array) => {
                bump(counter, bytes);
                Some(array)
            }
            Err(e) => {
                warn_mmap_fallback(name, &e);
                bump(&self.stats.copied_refused, bytes);
                None
            }
        }
    }

    fn optional(&self, name: &str) -> R<Option<MlxArray>> {
        if self.has(name) {
            Ok(Some(self.array(name)?))
        } else {
            Ok(None)
        }
    }

    /// A quantized linear layer (`name.weight` / `.scales` / `.biases`).
    /// With a LoRA adapter attached, a targeted linear is dequantized, its
    /// delta `B @ A * scale` added in f32, and the result requantized with
    /// the same quant spec.
    pub fn linear(&self, name: &str, spec: &QuantSpec) -> R<QuantLinear> {
        let weight = self.array(&format!("{name}.weight"))?;
        let scales = self.array(&format!("{name}.scales"))?;
        let biases = self.optional(&format!("{name}.biases"))?;
        let (weight, scales, biases) = match &self.lora {
            Some(lora) if lora.has(name) => {
                let target = dtype_of_name(&scales.dtype())?;
                let delta = lora.delta(name, target)?.ok_or_else(|| {
                    Error::InvalidConfig(format!("lora: missing delta for {name}"))
                })?;
                merge_quantized(weight, scales, biases, spec, &delta)?
            }
            _ => (weight, scales, biases),
        };
        Ok(QuantLinear {
            weight,
            scales,
            biases,
            group_size: spec.group_size as i32,
            bits: spec.bits as i32,
            mode: spec.mode.clone(),
        })
    }

    /// A quantized embedding table (`name.weight` / `.scales` / `.biases`).
    pub fn embedding(&self, name: &str, spec: &QuantSpec) -> R<QuantEmbedding> {
        let weight = self.array(&format!("{name}.weight"))?;
        let scales = self.array(&format!("{name}.scales"))?;
        let biases = self.optional(&format!("{name}.biases"))?;
        Ok(QuantEmbedding {
            weight,
            scales,
            biases,
            group_size: spec.group_size as i32,
            bits: spec.bits as i32,
            mode: spec.mode.clone(),
        })
    }

    /// The rows of `name.weight` / `.scales` / `.biases` left in the mmapped
    /// shards instead of being copied into MLX; [`HostRows::gather`] reads
    /// only the rows an index array names.
    pub fn host_rows(&self, name: &str) -> R<HostRows> {
        let mut columns = Vec::new();
        let mut part_rows: Option<Vec<u64>> = None;
        for suffix in ["weight", "scales", "biases"] {
            let full = format!("{name}.{suffix}");
            let Some(view) = self.map.get(&full) else {
                if suffix == "biases" {
                    continue;
                }
                return Err(Error::InvalidConfig(format!("missing tensor {full}")));
            };
            if view.fold != Fold::None || view.shape.is_empty() {
                return Err(Error::InvalidConfig(format!(
                    "{full}: host rows need an unfolded tensor with a row axis"
                )));
            }
            let row_bytes = (view.shape[1..].iter().product::<usize>() * view.dtype.bytes()) as u64;
            let mut rows = Vec::with_capacity(view.segments.len());
            let mut parts = Vec::with_capacity(view.segments.len());
            for seg in &view.segments {
                if row_bytes == 0 || seg.len % row_bytes != 0 {
                    return Err(Error::InvalidConfig(format!(
                        "{full}: segment of {} bytes is not whole rows of {row_bytes}",
                        seg.len
                    )));
                }
                rows.push(seg.len / row_bytes);
                parts.push((seg.file as u32, seg.offset));
            }
            if rows.iter().sum::<u64>() != view.shape[0] as u64 {
                return Err(Error::InvalidConfig(format!(
                    "{full}: segments hold {} rows, shape says {}",
                    rows.iter().sum::<u64>(),
                    view.shape[0]
                )));
            }
            match &part_rows {
                None => part_rows = Some(rows),
                Some(r) if *r == rows => {}
                Some(_) => {
                    return Err(Error::InvalidConfig(format!(
                        "{full}: parts differ from the weight's"
                    )));
                }
            }
            columns.push(HostColumn {
                parts,
                row_bytes,
                dtype: view.dtype,
            });
        }
        let paths: Vec<_> = self.store.shards.iter().map(|s| s.path.clone()).collect();
        HostRows::new(&paths, &part_rows.unwrap_or_default(), &columns)
    }
}

fn bump(c: &Cell<u64>, n: u64) {
    c.set(c.get() + n);
}

fn aligned_dir(store: &Store) -> PathBuf {
    std::env::var_os("TACHYON_WEIGHTS_ALIGNED")
        .map(PathBuf::from)
        .unwrap_or_else(|| store.dir.join(".tachyon-aligned"))
}

impl Drop for Loader<'_> {
    /// One line per load: where the weight bytes went. A large
    /// `copied_misaligned` means the sidecar is missing; see
    /// `qwen4_prepare_aligned`.
    fn drop(&mut self) {
        if !self.mmap {
            return;
        }
        let gb = |c: &Cell<u64>| c.get() as f64 / 1e9;
        eprintln!(
            "weights-mmap: mapped {:.2} GB (shards {:.2}, sidecar {:.2}); copied {:.2} GB (misaligned, no sidecar {:.2}; refused {:.2}; small {:.2})",
            gb(&self.stats.direct) + gb(&self.stats.sidecar),
            gb(&self.stats.direct),
            gb(&self.stats.sidecar),
            gb(&self.stats.copied_misaligned)
                + gb(&self.stats.copied_refused)
                + gb(&self.stats.copied_small),
            gb(&self.stats.copied_misaligned),
            gb(&self.stats.copied_refused),
            gb(&self.stats.copied_small),
        );
    }
}

/// A refused mapping falls back to the copy; say so once so a silent
/// regression of the anonymous footprint is visible.
fn warn_mmap_fallback(name: &str, e: &Error) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!("weights-mmap: {name}: {e}; copying (further fallbacks are silent)");
    });
}

fn load_error(name: &str, e: LoadError) -> Error {
    Error::Io(format!("{name}: {e}"))
}

/// One quantized weight matrix: packed `weight`, `scales`, optional `biases`.
pub struct QuantLinear {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
}

impl QuantLinear {
    /// `x @ dequant(weight).T`, exactly `mx.quantized_matmul(..., transpose=True)`.
    pub fn forward(&self, x: &MlxArray) -> R<MlxArray> {
        if let Some(y) = super::qmm::forward(self, x)? {
            return Ok(y);
        }
        if let Some(y) = self.forward_padded(x)? {
            return Ok(y);
        }
        self.forward_plain(x)
    }

    fn forward_plain(&self, x: &MlxArray) -> R<MlxArray> {
        tachyon_mlx::qmm(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            self.group_size,
            self.bits,
            &self.mode,
        )
    }

    /// With `TACHYON_ROWS_PAD=P`, a product of at most 16 rows is batch
    /// invariant: fewer than `P` rows run as `P` (the row repeated, or zeros
    /// below), so a decode step and a K-row verification give each row the
    /// same bits ([`super::invariant`]).
    fn forward_padded(&self, x: &MlxArray) -> R<Option<MlxArray>> {
        if !super::invariant::on() {
            return Ok(None);
        }
        super::invariant::qmm(&self.quant(), x)
    }

    pub(crate) fn quant(&self) -> super::invariant::Quant<'_> {
        super::invariant::Quant {
            weight: &self.weight,
            scales: &self.scales,
            biases: self.biases.as_ref(),
            group_size: self.group_size,
            bits: self.bits,
            mode: &self.mode,
        }
    }

    pub fn forward_t(&self, x: &MlxArray) -> R<MlxArray> {
        tachyon_mlx::qmm(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            false,
            self.group_size,
            self.bits,
            &self.mode,
        )
    }

    /// A second handle on the same arrays (shared, not copied).
    pub fn try_clone(&self) -> R<Self> {
        Ok(Self {
            weight: self.weight.try_clone()?,
            scales: self.scales.try_clone()?,
            biases: self.biases.as_ref().map(MlxArray::try_clone).transpose()?,
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
        })
    }

    /// Requantize in place: dequantize the *current* packing, widen it to
    /// bf16 and quantize affine at `(group_size, bits)`, replacing
    /// `weight`, `scales`, `biases` and the spec fields.
    ///
    /// The source is the packing this layer already holds (the checkpoint's
    /// 4-bit at load time), so this is a double quantization — packed ->
    /// bf16 -> packed — not a fresh cut from an original bf16 checkpoint.
    /// MLX keeps the new `scales`/`biases` in the values' dtype (bf16 in,
    /// bf16 out — the checkpoint's own layout). The transient is one bf16
    /// weight matrix; the caller (`Model::requantize`) walks one linear at
    /// a time and evaluates each before moving on.
    pub fn requant(&mut self, group_size: i32, bits: i32) -> R<()> {
        let values = self.weight.dequantize(
            &self.scales,
            self.biases.as_ref(),
            self.group_size,
            self.bits,
            &self.mode,
        )?;
        let values = values.astype(DType::BF16)?;
        let (weight, scales, biases) = tachyon_mlx::quantize(&values, group_size, bits, "affine")?;
        self.weight = weight;
        self.scales = scales;
        self.biases = biases;
        self.group_size = group_size;
        self.bits = bits;
        self.mode = "affine".into();
        Ok(())
    }

    /// Bytes of the packed `weight`, `scales` and `biases` as they are
    /// resident on the device: measured array sizes, not an estimate from
    /// `bits`. MLX packs 3-bit tightly (256 inputs become 24 uint32) and
    /// the scales keep the source dtype, so only the arrays know.
    pub fn packed_bytes(&self) -> R<u64> {
        let biases = match &self.biases {
            Some(biases) => array_bytes(biases)?,
            None => 0,
        };
        Ok(array_bytes(&self.weight)? + array_bytes(&self.scales)? + biases)
    }
}

/// Add a LoRA delta to a quantized weight and requantize it with the same
/// spec. Both 2-D linears and 3-D expert stacks are flattened to 2-D for
/// `dequantize` / `quantize`, then reshaped back to the base shapes.
pub(crate) fn merge_quantized(
    weight: MlxArray,
    scales: MlxArray,
    biases: Option<MlxArray>,
    spec: &QuantSpec,
    delta: &MlxArray,
) -> R<(MlxArray, MlxArray, Option<MlxArray>)> {
    let w_shape = weight.shape();
    let s_shape = scales.shape();
    let b_shape = biases.as_ref().map(MlxArray::shape);
    if w_shape.is_empty() || s_shape.is_empty() {
        return Err(Error::InvalidConfig(
            "lora merge: scalar weight or scales".into(),
        ));
    }
    let group = spec.group_size as usize;
    let rows = w_shape[..w_shape.len() - 1]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| Error::InvalidConfig("lora merge: weight shape overflow".into()))?;
    let in_dim = *s_shape.last().unwrap() * group;
    let w2 = reshape(&weight, &[rows, w_shape[w_shape.len() - 1]])?;
    let s2 = reshape(&scales, &[rows, s_shape[s_shape.len() - 1]])?;
    let b2 = match (&biases, &b_shape) {
        (Some(b), Some(shape)) => Some(reshape(b, &[rows, shape[shape.len() - 1]])?),
        (Some(_), None) => None,
        (None, _) => None,
    };
    let values = w2.dequantize(
        &s2,
        b2.as_ref(),
        spec.group_size as i32,
        spec.bits as i32,
        &spec.mode,
    )?;
    let d_shape = delta.shape();
    let d_rows = d_shape[..d_shape.len() - 1]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| Error::InvalidConfig("lora merge: delta shape overflow".into()))?;
    if d_rows != rows || d_shape.last().copied() != Some(in_dim) {
        return Err(Error::InvalidConfig(format!(
            "lora merge: delta shape {d_shape:?} does not match base weight shape {w_shape:?} \
             (dequantized [{rows}, {in_dim}])"
        )));
    }
    let delta2 = if d_shape.len() == 2 {
        delta.try_clone()?
    } else {
        reshape(delta, &[rows, in_dim])?
    };
    let target = dtype_of_name(&values.dtype())?;
    let values = if target == DType::F32 {
        values
    } else {
        values.astype(DType::F32)?
    };
    let delta2 = if delta.dtype() == "float32" {
        delta2
    } else {
        delta2.astype(DType::F32)?
    };
    let merged = values.add(&delta2)?;
    let merged = if target == DType::F32 {
        merged
    } else {
        merged.astype(target)?
    };
    let (wq, sq, bq) = tachyon_mlx::quantize(
        &merged,
        spec.group_size as i32,
        spec.bits as i32,
        &spec.mode,
    )?;
    let reshape_like = |array: MlxArray, shape: &[usize]| -> R<MlxArray> {
        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = array.shape()[1];
        reshape(&array, &out_shape)
    };
    let wq = reshape_like(wq, &w_shape)?;
    let sq = reshape_like(sq, &s_shape)?;
    let bq = match (bq, &b_shape) {
        (Some(b), Some(shape)) => Some(reshape_like(b, shape)?),
        (b, None) => b,
        (None, Some(_)) => None,
    };
    // Materialize the packed result before the temporaries go out of scope.
    let mut eval = vec![wq.try_clone()?, sq.try_clone()?];
    if let Some(b) = &bq {
        eval.push(b.try_clone()?);
    }
    tachyon_mlx::eval(&eval)?;
    Ok((wq, sq, bq))
}

/// `numel * itemsize` of one resident array; an unknown dtype is an error,
/// not a guess.
fn array_bytes(a: &MlxArray) -> R<u64> {
    let itemsize = match a.dtype().as_str() {
        "uint32" | "int32" | "float32" => 4,
        "bfloat16" | "float16" => 2,
        "uint8" | "bool" => 1,
        other => {
            return Err(Error::InvalidConfig(format!(
                "packed bytes: unsupported dtype {other}"
            )));
        }
    };
    let numel: usize = a.shape().iter().product();
    Ok(numel as u64 * itemsize as u64)
}

/// A quantized embedding table.
pub struct QuantEmbedding {
    pub weight: MlxArray,
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
}

impl QuantEmbedding {
    /// `mx.dequantize(weight[ids], scales[ids], biases[ids])` like
    /// `nn.QuantizedEmbedding`: the pack is gathered, then dequantized.
    pub fn forward(&self, ids: &MlxArray) -> R<MlxArray> {
        let weight = self.weight.take(ids, 0)?;
        let scales = self.scales.take(ids, 0)?;
        let biases = match &self.biases {
            Some(b) => Some(b.take(ids, 0)?),
            None => None,
        };
        self.dequantize(&weight, &scales, biases.as_ref())
    }

    pub fn dequantize(
        &self,
        weight: &MlxArray,
        scales: &MlxArray,
        biases: Option<&MlxArray>,
    ) -> R<MlxArray> {
        weight.dequantize(scales, biases, self.group_size, self.bits, &self.mode)
    }

    /// `nn.QuantizedEmbedding.as_linear`, for a tied lm_head.
    pub fn as_linear(&self, x: &MlxArray) -> R<MlxArray> {
        if super::invariant::on() {
            let q = super::invariant::Quant {
                weight: &self.weight,
                scales: &self.scales,
                biases: self.biases.as_ref(),
                group_size: self.group_size,
                bits: self.bits,
                mode: &self.mode,
            };
            if let Some(y) = super::invariant::qmm(&q, x)? {
                return Ok(y);
            }
        }
        tachyon_mlx::qmm(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            true,
            self.group_size,
            self.bits,
            &self.mode,
        )
    }
}

/// Little-endian bytes of an i32 tensor, for `from_bytes` ids/indices.
pub fn i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// i32 index array of the given shape (one shape step at a time).
pub fn i32_array(shape: &[usize], values: &[i32]) -> R<MlxArray> {
    let expected: usize = shape.iter().product();
    if values.len() != expected {
        return Err(Error::InvalidConfig(format!(
            "i32 array {shape:?} holds {} values, needs {expected}",
            values.len()
        )));
    }
    let bytes = i32_bytes(values);
    MlxArray::from_bytes(shape, DType::I32, &bytes)
}

/// `mx.reshape` with usize dims.
pub fn reshape(a: &MlxArray, shape: &[usize]) -> R<MlxArray> {
    a.reshape(&shape_i64(shape))
}

pub(crate) fn dtype_of_name(name: &str) -> R<DType> {
    match name {
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        "float32" => Ok(DType::F32),
        other => Err(Error::InvalidConfig(format!(
            "unsupported activation dtype {other}"
        ))),
    }
}

#[cfg(test)]
mod requant_tests {
    use super::*;
    use crate::qwen4::moe::{synthetic_linear, synthetic_switch, synthetic_values};

    /// Requantizing is a double quantization of the values the layer already
    /// holds. MLX's affine `quantize` uses `scale = (min - max) / 2^bits`
    /// (bf16-rounded) with `bias = max` and the index clamped to
    /// `2^bits - 1`, so a stored value moves by at most one step of the new
    /// grid — `(max - min) / 2^bits` — plus the bf16 storage of the result.
    #[test]
    fn requant_stays_within_one_step_of_its_source() {
        for (group, bits) in [(64, 4), (128, 3), (128, 4)] {
            let mut lin = synthetic_linear(64, 256, 64, 4, 5);
            let source = lin
                .weight
                .dequantize(
                    &lin.scales,
                    lin.biases.as_ref(),
                    lin.group_size,
                    lin.bits,
                    &lin.mode,
                )
                .expect("stored values")
                .to_vec_f32()
                .expect("stored values f32");
            lin.requant(group, bits).expect("requant");
            assert_eq!(
                (lin.group_size, lin.bits, lin.mode.as_str()),
                (group, bits, "affine")
            );
            let requant = lin
                .weight
                .dequantize(
                    &lin.scales,
                    lin.biases.as_ref(),
                    lin.group_size,
                    lin.bits,
                    &lin.mode,
                )
                .expect("re-packed values")
                .to_vec_f32()
                .expect("re-packed values f32");
            assert_eq!(requant.len(), source.len());
            let group = group as usize;
            for (index, chunk) in source.chunks(group).enumerate() {
                let min = chunk.iter().copied().fold(f32::INFINITY, f32::min);
                let max = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let step = (max - min) / (1 << bits) as f32;
                for (offset, value) in chunk.iter().enumerate() {
                    let err = (requant[index * group + offset] - value).abs();
                    // `+ 1e-2`: the scale is bf16-rounded and the grid
                    // points are stored bf16.
                    assert!(
                        err <= step + 1e-2,
                        "requant({group}, {bits}) moved a stored value by \
                         {err}, one step {step}"
                    );
                }
            }
        }
    }

    /// The linear still multiplies after a requant, with the output shape
    /// the 4-bit packing produced for the same input.
    #[test]
    fn requant_keeps_the_forward_shape() {
        let mut lin = synthetic_linear(64, 256, 64, 4, 6);
        let x = MlxArray::from_f32(&[1, 256], &synthetic_values(256, 7))
            .expect("input")
            .astype(DType::BF16)
            .expect("input bf16");
        let before = lin.forward(&x).expect("4-bit forward");
        lin.requant(128, 3).expect("requant");
        let after = lin.forward(&x).expect("3-bit forward");
        assert_eq!(before.shape(), after.shape());
    }

    /// Packed bytes come from the resident arrays: exact for the known 4-bit
    /// layout, strictly smaller once the same weights are re-packed at 3.
    #[test]
    fn packed_bytes_follow_the_packing() {
        let mut lin = synthetic_linear(64, 256, 64, 4, 8);
        // [64, 32] uint32 packing plus [64, 4] float32 scales and biases:
        // `synthetic_linear` quantizes from f32, so MLX keeps f32 scales
        // (requanting bf16 values, as the checkpoint has, keeps bf16).
        assert_eq!(
            lin.packed_bytes().expect("bytes"),
            64 * 32 * 4 + 2 * 64 * 4 * 4
        );
        lin.requant(128, 3).expect("requant");
        let after = lin.packed_bytes().expect("bytes after");
        assert!(
            after < 64 * 32 * 4,
            "3-bit g128 packing {after} is not smaller than the 4-bit weight alone"
        );
    }

    fn dequant(weight: &MlxArray, scales: &MlxArray, biases: Option<&MlxArray>) -> Vec<f32> {
        weight
            .dequantize(scales, biases, 64, 4, "affine")
            .expect("dequantize")
            .to_vec_f32()
            .expect("f32")
    }

    /// Merging a 2-D LoRA delta: dequant(base) + delta is requantized with the
    /// same 4-bit g64 affine spec, within one quantization step of the target.
    #[test]
    fn merge_quantized_adds_delta_2d() {
        let (out, input) = (64usize, 128usize);
        let mut lin = synthetic_linear(out, input, 64, 4, 11);
        let base = dequant(&lin.weight, &lin.scales, lin.biases.as_ref());
        let delta = MlxArray::from_f32(
            &[out, input],
            &synthetic_values(out * input, 12)
                .into_iter()
                .map(|v| v * 0.2)
                .collect::<Vec<_>>(),
        )
        .expect("delta");
        let delta_values = delta.to_vec_f32().expect("delta f32");
        let spec = QuantSpec::affine_4bit_g64();
        let (weight, scales, biases) = merge_quantized(
            lin.weight.try_clone().unwrap(),
            lin.scales.try_clone().unwrap(),
            lin.biases
                .as_ref()
                .map(MlxArray::try_clone)
                .transpose()
                .unwrap(),
            &spec,
            &delta,
        )
        .expect("merge");
        assert_eq!(weight.shape(), lin.weight.shape());
        assert_eq!(scales.shape(), lin.scales.shape());
        assert!(biases.is_some());
        let merged = dequant(&weight, &scales, biases.as_ref());
        for (group_index, target) in base.chunks(64).zip(delta_values.chunks(64)).enumerate() {
            let _ = group_index;
            let target: Vec<f32> = target.0.iter().zip(target.1).map(|(b, d)| b + d).collect();
            let min = target.iter().copied().fold(f32::INFINITY, f32::min);
            let max = target.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let step = (max - min) / 16.0;
            for (i, want) in target.iter().enumerate() {
                let got = merged[group_index * 64 + i];
                assert!(
                    (got - want).abs() <= step + 1e-3,
                    "group {group_index} value {i}: got {got}, want {want}, step {step}"
                );
            }
        }
        // The merged packing still multiplies.
        let x = MlxArray::from_f32(&[1, input], &synthetic_values(input, 13))
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        lin.weight = weight;
        lin.scales = scales;
        lin.biases = biases;
        assert_eq!(lin.forward(&x).unwrap().shape(), vec![1, out]);
    }

    /// Merging a 3-D expert stack: flattened for dequantize/quantize and
    /// reshaped back to [E, out, packed].
    #[test]
    fn merge_quantized_adds_delta_3d_experts() {
        let (experts, out, input) = (4usize, 32usize, 128usize);
        let switch = synthetic_switch(experts, out, input, 64, 4, 21);
        let base = dequant(&switch.w.weight, &switch.w.scales, switch.w.biases.as_ref());
        let delta = MlxArray::from_f32(
            &[experts, out, input],
            &synthetic_values(experts * out * input, 22)
                .into_iter()
                .map(|v| v * 0.1)
                .collect::<Vec<_>>(),
        )
        .expect("delta");
        let delta_values = delta.to_vec_f32().expect("delta f32");
        let spec = QuantSpec::affine_4bit_g64();
        let (weight, scales, biases) = merge_quantized(
            switch.w.weight.try_clone().unwrap(),
            switch.w.scales.try_clone().unwrap(),
            switch
                .w
                .biases
                .as_ref()
                .map(MlxArray::try_clone)
                .transpose()
                .unwrap(),
            &spec,
            &delta,
        )
        .expect("merge");
        assert_eq!(weight.shape(), vec![experts, out, input / 8]);
        assert_eq!(scales.shape(), vec![experts, out, input / 64]);
        assert_eq!(biases.as_ref().unwrap().shape(), scales.shape());
        let merged = dequant(&weight, &scales, biases.as_ref());
        assert_eq!(merged.len(), base.len());
        for expert in 0..experts {
            for row in 0..out {
                for group in 0..input / 64 {
                    let base_at = (expert * out + row) * input + group * 64;
                    let target: Vec<f32> = (0..64)
                        .map(|i| base[base_at + i] + delta_values[base_at + i])
                        .collect();
                    let min = target.iter().copied().fold(f32::INFINITY, f32::min);
                    let max = target.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let step = (max - min) / 16.0;
                    for i in 0..64 {
                        let got = merged[base_at + i];
                        assert!(
                            (got - target[i]).abs() <= step + 1e-3,
                            "expert {expert} row {row} group {group} i {i}: \
                             got {got}, want {}, step {step}",
                            target[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn merge_quantized_rejects_shape_mismatch() {
        let lin = synthetic_linear(64, 128, 64, 4, 31);
        let delta = MlxArray::zeros(&[64, 64], DType::F32).unwrap();
        let err = merge_quantized(
            lin.weight,
            lin.scales,
            lin.biases,
            &QuantSpec::affine_4bit_g64(),
            &delta,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("does not match base weight shape"), "{err}");
    }
}
