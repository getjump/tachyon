//! Abliteration as a runtime projection, without rewriting weights.
//!
//! [`Model::train_ablation`] measures the last-position residual stream of
//! harmless and harmful prompts (difference of means, Arditi et al. 2024) and
//! keeps one unit direction per layer. [`Model::set_ablation`] then turns each
//! sublayer output `y` into `y - λ r (r·y)`, which is exactly
//! `(I - λ r rᵀ) W` applied to the float weight behind the quantized packing:
//! the 4-bit tensors and their kernels stay untouched, and no requantization
//! error enters. This mirrors Heretic's rank-1 directional ablation
//! (`lora_A = vᵀW`, `lora_B = -λv`), applied to the output instead of the
//! weight.
//!
//! The sidecar is one safetensors file: `layer.{i}.direction` (f32 `[d]`, unit
//! length in the collapsed residual space) and `layer.{i}.lambda`
//! (f32 `[attn, mlp]`), plus metadata naming the format and model shape.
//! Hyper-connection models flatten their streams, so the direction is measured
//! after averaging the streams (Heretic's `_collapse_flattened_residual_streams`)
//! and applied to the `d`-wide increment, which is what the write matrix emits.

use std::collections::HashMap;
use std::path::Path;

use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView, serialize};
use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::model::Model;
use super::ops::dtype_of;

pub type R<T> = Result<T, Error>;

/// Metadata `format` value.
pub const FORMAT: &str = "tachyon-ablation";
/// Sidecar version.
pub const VERSION: &str = "1";

/// One layer's edit: `y -> y - λ r (r·y)` on both write paths.
#[derive(Clone)]
pub struct LayerAblation {
    /// `[1, 1, d]` in the model's compute dtype, broadcasts over `[b, s, d]`.
    direction: MlxArray,
    /// `[d, 1]`, the dot-product operand.
    dot: MlxArray,
    /// The direction as saved, before the dtype cast.
    raw: Vec<f32>,
    pub attn: f32,
    pub mlp: f32,
}

impl LayerAblation {
    fn new(direction: &[f32], attn: f32, mlp: f32, dtype: DType) -> R<Self> {
        if direction.is_empty() {
            return Err(Error::InvalidConfig("ablation direction is empty".into()));
        }
        let d = direction.len();
        let r = MlxArray::from_f32(&[1, 1, d], direction)?;
        let r = if dtype == DType::F32 {
            r
        } else {
            r.astype(dtype)?
        };
        let dot = r.reshape(&[d as i64, 1])?;
        Ok(Self {
            direction: r,
            dot,
            raw: direction.to_vec(),
            attn,
            mlp,
        })
    }

    /// The saved unit direction (`d` f32 values), for probing.
    pub fn direction(&self) -> &[f32] {
        &self.raw
    }

    /// Project the attention (or linear-attention) output.
    pub fn attn(&self, x: &MlxArray) -> R<MlxArray> {
        self.apply(x, self.attn)
    }

    /// Project the MLP (or MoE) output.
    pub fn mlp(&self, x: &MlxArray) -> R<MlxArray> {
        self.apply(x, self.mlp)
    }

    fn apply(&self, x: &MlxArray, lambda: f32) -> R<MlxArray> {
        if lambda == 0.0 {
            return Ok(x.try_clone()?);
        }
        let (direction, dot) = if self.direction.dtype() == x.dtype() {
            (self.direction.try_clone()?, self.dot.try_clone()?)
        } else {
            let dtype = dtype_of(x)?;
            (self.direction.astype(dtype)?, self.dot.astype(dtype)?)
        };
        // One kernel per step: dot, scale, then subtract.
        let dot = x.matmul(&dot)?;
        let scaled = dot.multiply_scalar(lambda)?;
        x.subtract(&direction.multiply(&scaled)?)
    }
}

/// A trained or loaded edit: one [`LayerAblation`] per decoder layer.
#[derive(Clone)]
pub struct Ablation {
    pub layers: Vec<LayerAblation>,
    pub hidden: usize,
    pub lambda_attn: f32,
    pub lambda_mlp: f32,
    pub source: String,
}

/// Heretic's per-component weight kernel over the layer axis: full weight at
/// `max_position`, falling linearly to `min_weight` at `min_distance` layers
/// away, and no edit beyond that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    pub max_weight: f32,
    pub max_position: f32,
    pub min_weight: f32,
    pub min_distance: f32,
}

impl Kernel {
    pub fn weight(&self, layer: usize) -> f32 {
        let distance = (layer as f32 - self.max_position).abs();
        if distance > self.min_distance {
            return 0.0;
        }
        self.max_weight + distance / self.min_distance * (self.min_weight - self.max_weight)
    }

    /// `MAX,POSITION,MIN,DISTANCE`, e.g. `1.2,30,0.2,18`.
    pub fn parse(spec: &str) -> R<Self> {
        let parts: Vec<f32> = spec
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect::<Result<_, _>>()
            .map_err(|_| Error::InvalidConfig(format!("kernel {spec:?}: not four numbers")))?;
        let [max_weight, max_position, min_weight, min_distance] = parts[..] else {
            return Err(Error::InvalidConfig(format!(
                "kernel {spec:?}: expected MAX,POSITION,MIN,DISTANCE"
            )));
        };
        if !(min_distance > 0.0) || !min_distance.is_finite() {
            return Err(Error::InvalidConfig(format!(
                "kernel {spec:?}: distance must be positive"
            )));
        }
        Ok(Self {
            max_weight,
            max_position,
            min_weight,
            min_distance,
        })
    }
}

/// Which direction each layer projects out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scope {
    /// Every layer removes its own measured direction.
    PerLayer,
    /// Every layer removes one direction: the one at this (fractional) layer
    /// index, interpolated between neighbours (Heretic's `direction_index`).
    Global(f32),
}

/// How measured directions become a sidecar: which direction each layer uses
/// and how strongly each sublayer removes it. Changing it never needs a new
/// measurement.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    pub scope: Scope,
    /// Flat weight, used where no kernel is set.
    pub lambda_attn: f32,
    pub lambda_mlp: f32,
    pub attn_kernel: Option<Kernel>,
    pub mlp_kernel: Option<Kernel>,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            scope: Scope::PerLayer,
            lambda_attn: 1.0,
            lambda_mlp: 1.0,
            attn_kernel: None,
            mlp_kernel: None,
        }
    }
}

/// How [`directions_from`] builds the directions from measured residuals.
#[derive(Clone, Copy, Debug)]
pub struct TrainOptions {
    /// Remove the component of `r` that points along the harmless-mean
    /// direction, then renormalize (projected abliteration).
    pub orthogonalize: bool,
    /// Clamp each prompt's per-layer residual components to this quantile of
    /// their magnitudes before averaging (`1.0` = off). Tames the massive
    /// activations a few channels carry in some models.
    pub winsorize: f32,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            orthogonalize: true,
            winsorize: 1.0,
        }
    }
}

/// Held-out quality of one layer's direction.
#[derive(Clone, Copy, Debug)]
pub struct LayerStat {
    pub layer: usize,
    /// Cosine between the direction measured on the training set and the plain
    /// difference of means of the held-out set: does it generalize?
    pub cos_val: f32,
    /// `(mean_bad - mean_good) / pooled std` of the held-out projections onto the direction.
    pub d_prime: f32,
    /// Held-out prompts classified right by the midpoint threshold.
    pub accuracy: f32,
}

impl Ablation {
    /// Write the sidecar. Directions keep their f32 values; the runtime copy is
    /// what gets cast to the model dtype.
    pub fn save(&self, path: impl AsRef<Path>) -> R<()> {
        let mut tensors: Vec<(String, Vec<u8>)> = Vec::with_capacity(self.layers.len() * 2);
        for (index, layer) in self.layers.iter().enumerate() {
            if layer.raw.len() != self.hidden {
                return Err(Error::InvalidConfig(format!(
                    "layer {index}: direction has {} values, expected {}",
                    layer.raw.len(),
                    self.hidden
                )));
            }
            tensors.push((format!("layer.{index}.direction"), f32_bytes(&layer.raw)));
            tensors.push((
                format!("layer.{index}.lambda"),
                f32_bytes(&[layer.attn, layer.mlp]),
            ));
        }
        tensors.sort_by(|a, b| a.0.cmp(&b.0));
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(name, bytes)| {
                let shape = if name.ends_with(".direction") {
                    vec![self.hidden]
                } else {
                    vec![2]
                };
                TensorView::new(StDtype::F32, shape, bytes)
                    .map(|view| (name.clone(), view))
                    .map_err(|e| Error::Io(format!("ablation: {e}")))
            })
            .collect::<Result<_, _>>()?;

        let mut meta = HashMap::new();
        meta.insert("format".to_string(), FORMAT.to_string());
        meta.insert("version".to_string(), VERSION.to_string());
        meta.insert("hidden".to_string(), self.hidden.to_string());
        meta.insert("layers".to_string(), self.layers.len().to_string());
        meta.insert("lambda_attn".to_string(), self.lambda_attn.to_string());
        meta.insert("lambda_mlp".to_string(), self.lambda_mlp.to_string());
        if !self.source.is_empty() {
            meta.insert("source".to_string(), self.source.clone());
        }
        let bytes =
            serialize(views, &Some(meta)).map_err(|e| Error::Io(format!("ablation: {e}")))?;
        std::fs::write(path.as_ref(), bytes)
            .map_err(|e| Error::Io(format!("ablation write {}: {e}", path.as_ref().display())))
    }

    /// [`Self::load`] without a model dtype: the directions stay f32 and every
    /// array is built lazily, which is all a rescale needs.
    pub fn load_f32(path: impl AsRef<Path>) -> R<Self> {
        Self::load(path, DType::F32)
    }

    /// Read a sidecar. `dtype` is the model's compute dtype; placeholders are
    /// cast once here, not per token.
    pub fn load(path: impl AsRef<Path>, dtype: DType) -> R<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Io(format!("ablation read {}: {e}", path.display())))?;
        let (_, metadata) =
            SafeTensors::read_metadata(&bytes).map_err(|e| Error::Io(format!("ablation: {e}")))?;
        let meta = metadata.metadata().clone().unwrap_or_default();
        match meta.get("format").map(String::as_str) {
            Some(FORMAT) => {}
            other => {
                return Err(Error::InvalidConfig(format!(
                    "ablation {}: format {other:?}, expected {FORMAT:?}",
                    path.display()
                )));
            }
        }
        let st =
            SafeTensors::deserialize(&bytes).map_err(|e| Error::Io(format!("ablation: {e}")))?;
        let hidden: usize = meta
            .get("hidden")
            .ok_or_else(|| Error::InvalidConfig("ablation: no hidden in metadata".into()))?
            .parse()
            .map_err(|_| Error::InvalidConfig("ablation: bad hidden in metadata".into()))?;
        let layers: usize = meta
            .get("layers")
            .ok_or_else(|| Error::InvalidConfig("ablation: no layers in metadata".into()))?
            .parse()
            .map_err(|_| Error::InvalidConfig("ablation: bad layers in metadata".into()))?;
        let lambda_attn = meta
            .get("lambda_attn")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0);
        let lambda_mlp = meta
            .get("lambda_mlp")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0);

        let mut out = Vec::with_capacity(layers);
        for index in 0..layers {
            let raw = f32_tensor(&st, &format!("layer.{index}.direction"), Some(hidden))?;
            let lambda = f32_tensor(&st, &format!("layer.{index}.lambda"), Some(2))?;
            if lambda.len() != 2 {
                return Err(Error::InvalidConfig(format!(
                    "ablation: layer {index} lambda has {} values, expected 2",
                    lambda.len()
                )));
            }
            out.push(LayerAblation::new(&raw, lambda[0], lambda[1], dtype)?);
        }
        Ok(Self {
            layers: out,
            hidden,
            lambda_attn,
            lambda_mlp,
            source: meta.get("source").cloned().unwrap_or_default(),
        })
    }

    /// Build an edit from per-layer unit directions: choose each layer's
    /// direction by `tuning.scope` and its attention / MLP weights by the
    /// flat λ or the kernel.
    pub fn from_directions(
        directions: &[Vec<f32>],
        tuning: &Tuning,
        dtype: DType,
        source: String,
    ) -> R<Self> {
        let n = directions.len();
        let hidden = directions
            .first()
            .map(Vec::len)
            .ok_or_else(|| Error::InvalidConfig("ablation: no directions".into()))?;
        let global = match tuning.scope {
            Scope::PerLayer => None,
            Scope::Global(at) => {
                if !(0.0..=(n - 1) as f32).contains(&at) {
                    return Err(Error::InvalidConfig(format!(
                        "ablation: global direction index {at} outside 0..={}",
                        n - 1
                    )));
                }
                let lo = at.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                let w = at - lo as f32;
                let mut mix: Vec<f32> = directions[lo]
                    .iter()
                    .zip(&directions[hi])
                    .map(|(a, b)| a + w * (b - a))
                    .collect();
                let norm = mix.iter().map(|v| v * v).sum::<f32>().sqrt();
                if !(norm > 1e-12) {
                    return Err(Error::InvalidConfig(
                        "ablation: interpolated direction collapsed".into(),
                    ));
                }
                for v in &mut mix {
                    *v /= norm;
                }
                Some(mix)
            }
        };
        let mut layers = Vec::with_capacity(n);
        for (index, own) in directions.iter().enumerate() {
            let direction = global.as_deref().unwrap_or(own);
            let attn = tuning
                .attn_kernel
                .map_or(tuning.lambda_attn, |k| k.weight(index));
            let mlp = tuning
                .mlp_kernel
                .map_or(tuning.lambda_mlp, |k| k.weight(index));
            layers.push(LayerAblation::new(direction, attn, mlp, dtype)?);
        }
        Ok(Self {
            layers,
            hidden,
            lambda_attn: tuning
                .attn_kernel
                .map_or(tuning.lambda_attn, |k| k.max_weight),
            lambda_mlp: tuning
                .mlp_kernel
                .map_or(tuning.lambda_mlp, |k| k.max_weight),
            source,
        })
    }

    /// The saved per-layer directions, for re-tuning.
    pub fn directions(&self) -> Vec<Vec<f32>> {
        self.layers.iter().map(|l| l.raw.clone()).collect()
    }

    /// [`Self::from_directions`] over this edit's own directions, in f32: a
    /// different scope or weighting without re-measuring anything.
    pub fn retune(&self, tuning: &Tuning, source: String) -> R<Self> {
        Self::from_directions(&self.directions(), tuning, DType::F32, source)
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn f32_tensor(st: &SafeTensors<'_>, name: &str, len: Option<usize>) -> R<Vec<f32>> {
    let tensor = st
        .tensor(name)
        .map_err(|e| Error::InvalidConfig(format!("ablation: {name}: {e}")))?;
    if tensor.dtype() != StDtype::F32 {
        return Err(Error::InvalidConfig(format!(
            "ablation: {name} is {:?}, expected F32",
            tensor.dtype()
        )));
    }
    if let Some(len) = len {
        let got: usize = tensor.shape().iter().product();
        if got != len {
            return Err(Error::InvalidConfig(format!(
                "ablation: {name} has {got} values, expected {len}"
            )));
        }
    }
    Ok(tensor
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl Model {
    /// The dtype the sublayer outputs carry: the quantized linears' accumulator
    /// dtype (the scales' dtype), not the packed `u32` weight.
    pub fn compute_dtype(&self) -> R<DType> {
        let first = self
            .layers
            .first()
            .ok_or_else(|| Error::InvalidConfig("model has no layers".into()))?;
        dtype_of(&first.attn_hyper.up.scales)
    }

    /// Last-position residual of one prompt at every layer, collapsed over the
    /// hyper-connection streams: `n_layers * d` f32, layer-major. This is the
    /// space Heretic measures its refusal directions in. The layers are one
    /// lazy graph evaluated once at the end.
    fn residuals_flat(&self, ids: &[u32]) -> R<Vec<f32>> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        let d = self.cfg.hidden;
        let hc = self.cfg.hc;
        let mut h = self.embed_input(ids)?;
        let mut per_layer: Vec<MlxArray> = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(&h, ids, 1, s)?;
            let x = if hc > 1 {
                h.reshape(&[1, s as i64, hc as i64, d as i64])?
                    .mean(&[2], false)?
            } else {
                h.try_clone()?
            };
            per_layer.push(x.slice(
                &[0, (s - 1) as i32, 0],
                &[1, s as i32, d as i32],
                &[1, 1, 1],
            )?);
        }
        let refs: Vec<&MlxArray> = per_layer.iter().collect();
        let flat = tachyon_mlx::concatenate(&refs, 1)?.to_vec_f32()?;
        if flat.len() != self.layers.len() * d {
            return Err(Error::InvalidConfig(format!(
                "ablation: residuals returned {} values, expected {}",
                flat.len(),
                self.layers.len() * d
            )));
        }
        Ok(flat)
    }

    /// [`Self::residuals_flat`] split per layer.
    pub fn residuals_last(&self, ids: &[u32]) -> R<Vec<Vec<f32>>> {
        let flat = self.residuals_flat(ids)?;
        Ok(flat.chunks(self.cfg.hidden).map(<[f32]>::to_vec).collect())
    }

    /// [`Self::residuals_flat`] for every prompt, one prompt at a time, in
    /// input order. `progress(done, total)` is called after each.
    ///
    /// Not batched on purpose: the `b > 1` prefill path is slower here (8
    /// prompts: ~5 s against ~1 s) and its residuals drift from the `b = 1`
    /// path the model serves with (relative L2 0.14 from layer ~12, identical
    /// prompts and no padding), which would bias the directions.
    pub fn residuals_many(
        &self,
        prompts: &[Vec<u32>],
        progress: &mut dyn FnMut(usize, usize),
    ) -> R<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(prompts.len());
        for (done, ids) in prompts.iter().enumerate() {
            out.push(self.residuals_flat(ids)?);
            progress(done + 1, prompts.len());
        }
        Ok(out)
    }

    /// Apply (or clear) an edit. Every layer must get a direction of the right
    /// width; a mismatch is an error, never a silent skip.
    pub fn set_ablation(&mut self, ablation: Option<Ablation>) -> R<()> {
        match ablation {
            None => {
                for layer in &mut self.layers {
                    layer.ablation = None;
                }
            }
            Some(ablation) => {
                if ablation.hidden != self.cfg.hidden {
                    return Err(Error::InvalidConfig(format!(
                        "ablation: hidden {} does not match model hidden {}",
                        ablation.hidden, self.cfg.hidden
                    )));
                }
                if ablation.layers.len() != self.layers.len() {
                    return Err(Error::InvalidConfig(format!(
                        "ablation: {} layers do not match model {}",
                        ablation.layers.len(),
                        self.layers.len()
                    )));
                }
                for (layer, edit) in self.layers.iter_mut().zip(ablation.layers) {
                    layer.ablation = Some(edit);
                }
            }
        }
        Ok(())
    }

    /// Load a sidecar and apply it; the dtype comes from this model.
    pub fn set_ablation_from_file(&mut self, path: impl AsRef<Path>) -> R<()> {
        let dtype = self.compute_dtype()?;
        let ablation = Ablation::load(path, dtype)?;
        self.set_ablation(Some(ablation))
    }
}

/// Clamp every component to `±` the `q`-quantile of the magnitudes (linear
/// interpolation, like `torch.quantile`). `q >= 1` leaves the row alone.
pub fn winsorize(row: &mut [f32], q: f32) {
    if !(q < 1.0) || row.is_empty() {
        return;
    }
    let mut mags: Vec<f32> = row.iter().map(|v| v.abs()).collect();
    mags.sort_by(f32::total_cmp);
    let at = q.clamp(0.0, 1.0) * (mags.len() - 1) as f32;
    let lo = at.floor() as usize;
    let hi = (lo + 1).min(mags.len() - 1);
    let limit = mags[lo] + (at - lo as f32) * (mags[hi] - mags[lo]);
    for v in row {
        *v = v.clamp(-limit, limit);
    }
}

/// Mean residual per layer over `rows` (`n * d` each), in f64, after the
/// optional per-prompt winsorization. `n * d` f64 values.
fn mean_rows(rows: &[Vec<f32>], n: usize, d: usize, q: f32) -> R<Vec<f64>> {
    if rows.is_empty() {
        return Err(Error::InvalidConfig(
            "ablation: both prompt sets must be non-empty".into(),
        ));
    }
    let mut sum = vec![0f64; n * d];
    let mut scratch = vec![0f32; d];
    for row in rows {
        if row.len() != n * d {
            return Err(Error::InvalidConfig(format!(
                "ablation: residual has {} values, expected {}",
                row.len(),
                n * d
            )));
        }
        for layer in 0..n {
            scratch.copy_from_slice(&row[layer * d..(layer + 1) * d]);
            winsorize(&mut scratch, q);
            for (slot, v) in sum[layer * d..(layer + 1) * d].iter_mut().zip(&scratch) {
                *slot += *v as f64;
            }
        }
    }
    let count = rows.len() as f64;
    for v in &mut sum {
        *v /= count;
    }
    Ok(sum)
}

fn unit(v: &mut [f64]) -> Option<()> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    for x in v {
        *x /= norm;
    }
    Some(())
}

/// Difference-of-means refusal directions, one unit vector per layer:
/// `r_l = normalize(bad_l - good_l)` over the (winsorized) last-position
/// residuals, optionally orthogonalized against the harmless mean and
/// renormalized. `good` / `bad` are [`Model::residuals_batch`] rows.
pub fn directions_from(
    good: &[Vec<f32>],
    bad: &[Vec<f32>],
    n: usize,
    d: usize,
    options: &TrainOptions,
) -> R<Vec<Vec<f32>>> {
    let good = mean_rows(good, n, d, options.winsorize)?;
    let bad = mean_rows(bad, n, d, options.winsorize)?;
    let mut out = Vec::with_capacity(n);
    for layer in 0..n {
        let good_row = &good[layer * d..(layer + 1) * d];
        let bad_row = &bad[layer * d..(layer + 1) * d];
        let mut r: Vec<f64> = bad_row.iter().zip(good_row).map(|(b, g)| b - g).collect();
        unit(&mut r).ok_or_else(|| {
            Error::InvalidConfig(format!(
                "ablation: layer {layer}: harmful and harmless residuals do not separate"
            ))
        })?;
        if options.orthogonalize {
            let mut g = good_row.to_vec();
            if unit(&mut g).is_some() {
                let projection = r.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>();
                for (slot, g) in r.iter_mut().zip(&g) {
                    *slot -= projection * g;
                }
                // Parallel to the harmless mean: keep the plain direction.
                if unit(&mut r).is_none() {
                    r = bad_row.iter().zip(good_row).map(|(b, g)| b - g).collect();
                    unit(&mut r);
                }
            }
        }
        out.push(r.iter().map(|v| *v as f32).collect());
    }
    Ok(out)
}

/// Per-layer held-out quality of `directions` on residuals nobody trained on.
pub fn validate_directions(
    directions: &[Vec<f32>],
    good: &[Vec<f32>],
    bad: &[Vec<f32>],
    n: usize,
    d: usize,
    winsorize_q: f32,
) -> R<Vec<LayerStat>> {
    let good_mean = mean_rows(good, n, d, winsorize_q)?;
    let bad_mean = mean_rows(bad, n, d, winsorize_q)?;
    let project = |rows: &[Vec<f32>], layer: usize, r: &[f32]| -> Vec<f64> {
        let mut scratch = vec![0f32; d];
        rows.iter()
            .map(|row| {
                scratch.copy_from_slice(&row[layer * d..(layer + 1) * d]);
                winsorize(&mut scratch, winsorize_q);
                scratch
                    .iter()
                    .zip(r)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum()
            })
            .collect()
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let var = |v: &[f64], m: f64| v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
    let mut out = Vec::with_capacity(n);
    for layer in 0..n {
        let r = &directions[layer];
        let mut val: Vec<f64> = (0..d)
            .map(|j| bad_mean[layer * d + j] - good_mean[layer * d + j])
            .collect();
        let cos_val = if unit(&mut val).is_some() {
            val.iter().zip(r).map(|(a, b)| a * (*b as f64)).sum::<f64>() as f32
        } else {
            0.0
        };
        let pg = project(good, layer, r);
        let pb = project(bad, layer, r);
        let (mg, mb) = (mean(&pg), mean(&pb));
        let pooled = ((var(&pg, mg) + var(&pb, mb)) / 2.0).sqrt();
        let d_prime = if pooled > 1e-12 {
            ((mb - mg) / pooled) as f32
        } else {
            0.0
        };
        let mid = (mg + mb) / 2.0;
        let sign = if mb >= mg { 1.0 } else { -1.0 };
        let right = pg.iter().filter(|p| (**p - mid) * sign < 0.0).count()
            + pb.iter().filter(|p| (**p - mid) * sign >= 0.0).count();
        out.push(LayerStat {
            layer,
            cos_val,
            d_prime,
            accuracy: right as f32 / (pg.len() + pb.len()) as f32,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in `[-1, 1)`.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn host_matmul(a: &[f32], b: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let mut acc = 0f32;
                for k in 0..inner {
                    acc += a[i * inner + k] * b[k * cols + j];
                }
                out[i * cols + j] = acc;
            }
        }
        out
    }

    #[test]
    fn projection_equals_weight_edit() {
        // The on-the-fly projection must equal rewriting W to (I - λ r rᵀ)W.
        let (d_in, d_out, s) = (8usize, 6usize, 3usize);
        let lambda = 0.8f32;
        let mut rng = Lcg(7);
        let w: Vec<f32> = (0..d_out * d_in).map(|_| rng.next()).collect();
        let x: Vec<f32> = (0..s * d_in).map(|_| rng.next()).collect();
        let mut r: Vec<f32> = (0..d_out).map(|_| rng.next()).collect();
        let norm = r.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut r {
            *v /= norm;
        }

        let w_arr = MlxArray::from_f32(&[d_out, d_in], &w).unwrap();
        let wt = w_arr.transpose(&[1, 0]).unwrap();
        let x_arr = MlxArray::from_f32(&[1, s, d_in], &x).unwrap();
        let y = x_arr.matmul(&wt).unwrap();
        let edit = LayerAblation::new(&r, lambda, lambda, DType::F32).unwrap();
        let got = edit.attn(&y).unwrap().to_vec_f32().unwrap();
        assert_eq!(got.len(), s * d_out);

        let dot = host_matmul(&r, &w, 1, d_out, d_in); // rᵀW, [d_in]
        let mut w_edit = w.clone();
        for o in 0..d_out {
            for k in 0..d_in {
                w_edit[o * d_in + k] -= lambda * r[o] * dot[k];
            }
        }
        // y = x @ Wᵀ, so the reference takes Wᵀ as [d_in, d_out].
        let mut w_edit_t = vec![0f32; d_in * d_out];
        for o in 0..d_out {
            for k in 0..d_in {
                w_edit_t[k * d_out + o] = w_edit[o * d_in + k];
            }
        }
        let want = host_matmul(&x, &w_edit_t, s, d_in, d_out);

        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-4,
            "projection differs from the weight edit: {worst}"
        );

        // The runtime dtype is bf16: the same edit, to bf16 rounding.
        let edit = LayerAblation::new(&r, lambda, lambda, DType::BF16).unwrap();
        let got_bf16 = edit.attn(&y).unwrap().to_vec_f32().unwrap();
        let worst = got_bf16
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 2e-2,
            "bf16 projection differs from the weight edit: {worst}"
        );
    }

    #[test]
    fn unit_lambda_kills_the_direction_and_is_idempotent() {
        let mut rng = Lcg(11);
        let d = 16usize;
        let mut r: Vec<f32> = (0..d).map(|_| rng.next()).collect();
        let norm = r.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut r {
            *v /= norm;
        }
        let y: Vec<f32> = (0..2 * d).map(|_| rng.next()).collect();
        let y = MlxArray::from_f32(&[1, 2, d], &y).unwrap();
        let edit = LayerAblation::new(&r, 1.0, 1.0, DType::F32).unwrap();
        let once = edit.attn(&y).unwrap().to_vec_f32().unwrap();
        let twice = edit
            .attn(&MlxArray::from_f32(&[1, 2, d], &once).unwrap())
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let worst = once
            .iter()
            .zip(&twice)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "unit projection is not idempotent: {worst}");

        // r·(projected y) is zero for every row.
        for row in once.chunks(d) {
            let dot: f32 = row.iter().zip(&r).map(|(a, b)| a * b).sum();
            assert!(dot.abs() < 1e-4, "residual direction survived: {dot}");
        }
    }

    #[test]
    fn zero_lambda_is_identity() {
        let d = 4usize;
        let y: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let y = MlxArray::from_f32(&[1, 2, d], &y).unwrap();
        let edit = LayerAblation::new(&[0.5, 0.5, 0.5, 0.5], 0.0, 0.0, DType::F32).unwrap();
        let got = edit.attn(&y).unwrap().to_vec_f32().unwrap();
        assert_eq!(got, y.to_vec_f32().unwrap());
    }

    #[test]
    fn sidecar_round_trip() {
        let d = 4usize;
        let direction = vec![0.5, -0.5, 0.5, -0.5];
        let ablation = Ablation {
            layers: vec![LayerAblation::new(&direction, 0.75, 0.25, DType::F32).unwrap()],
            hidden: d,
            lambda_attn: 0.75,
            lambda_mlp: 0.25,
            source: "unit".into(),
        };
        let path = std::env::temp_dir().join(format!(
            "tachyon-ablation-{}-{:?}.safetensors",
            std::process::id(),
            std::thread::current().id()
        ));
        ablation.save(&path).unwrap();
        let loaded = Ablation::load(&path, DType::F32).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.hidden, d);
        assert_eq!(loaded.layers.len(), 1);
        assert_eq!(loaded.source, "unit");
        assert_eq!(loaded.layers[0].attn, 0.75);
        assert_eq!(loaded.layers[0].mlp, 0.25);
        assert_eq!(loaded.layers[0].raw, direction);
    }

    fn planted(
        rng: &mut Lcg,
        dir: &[f32],
        shift: f32,
        noise: f32,
        count: usize,
        n: usize,
    ) -> Vec<Vec<f32>> {
        let d = dir.len();
        (0..count)
            .map(|_| {
                let mut row = Vec::with_capacity(n * d);
                for _ in 0..n {
                    for j in 0..d {
                        row.push(shift * dir[j] + noise * rng.next());
                    }
                }
                row
            })
            .collect()
    }

    fn unit_dir(rng: &mut Lcg, d: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..d).map(|_| rng.next()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        v
    }

    #[test]
    fn directions_recover_a_planted_axis_and_generalize() {
        let (d, n) = (32usize, 3usize);
        let mut rng = Lcg(3);
        let axis = unit_dir(&mut rng, d);
        let good = planted(&mut rng, &axis, 0.0, 0.5, 40, n);
        let bad = planted(&mut rng, &axis, 4.0, 0.5, 40, n);
        let plain = TrainOptions {
            orthogonalize: false,
            winsorize: 1.0,
        };
        let dirs = directions_from(&good, &bad, n, d, &plain).unwrap();
        for r in &dirs {
            let cos: f32 = r.iter().zip(&axis).map(|(a, b)| a * b).sum();
            assert!(cos > 0.98, "planted axis not recovered: {cos}");
        }
        // Projected abliteration: orthogonal to the harmless mean, still on the axis.
        let projected = directions_from(&good, &bad, n, d, &TrainOptions::default()).unwrap();
        let mean = mean_rows(&good, n, d, 1.0).unwrap();
        for (layer, r) in projected.iter().enumerate() {
            let g = &mean[layer * d..(layer + 1) * d];
            let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            let dot: f64 = r.iter().zip(g).map(|(a, b)| *a as f64 * b).sum::<f64>() / norm;
            assert!(
                dot.abs() < 1e-5,
                "direction not orthogonal to the harmless mean: {dot}"
            );
            let cos: f32 = r.iter().zip(&axis).map(|(a, b)| a * b).sum();
            assert!(cos > 0.9, "projected direction left the axis: {cos}");
        }
        let good_val = planted(&mut rng, &axis, 0.0, 0.5, 20, n);
        let bad_val = planted(&mut rng, &axis, 4.0, 0.5, 20, n);
        let stats = validate_directions(&dirs, &good_val, &bad_val, n, d, 1.0).unwrap();
        for s in stats {
            assert!(s.cos_val > 0.95, "val cos {}", s.cos_val);
            assert!(s.d_prime > 4.0, "d' {}", s.d_prime);
            assert_eq!(s.accuracy, 1.0);
        }
    }

    #[test]
    fn winsorization_stops_a_massive_activation_from_owning_the_direction() {
        let (d, n) = (32usize, 1usize);
        let mut rng = Lcg(5);
        let axis = unit_dir(&mut rng, d);
        let mut good = planted(&mut rng, &axis, 0.0, 0.3, 30, n);
        let mut bad = planted(&mut rng, &axis, 2.0, 0.3, 30, n);
        // One channel carries a huge, prompt-dependent activation, larger on
        // harmful prompts: unclamped, it owns the difference of means.
        for (i, row) in good.iter_mut().enumerate() {
            row[7] += 50.0 * (1.0 + (i % 5) as f32);
        }
        for (i, row) in bad.iter_mut().enumerate() {
            row[7] += 150.0 * (1.0 + (i % 5) as f32);
        }
        let cos = |opt: TrainOptions| -> f32 {
            let dirs = directions_from(&good, &bad, n, d, &opt).unwrap();
            dirs[0].iter().zip(&axis).map(|(a, b)| a * b).sum()
        };
        let raw = cos(TrainOptions {
            orthogonalize: false,
            winsorize: 1.0,
        });
        let clamped = cos(TrainOptions {
            orthogonalize: false,
            winsorize: 0.95,
        });
        assert!(
            clamped > 0.9,
            "winsorized direction misses the axis: {clamped}"
        );
        assert!(
            clamped > raw + 0.1,
            "winsorization did not help: {raw} -> {clamped}"
        );
    }

    #[test]
    fn winsorize_matches_linear_interpolated_quantile() {
        let mut row = vec![-10.0f32, 1.0, 2.0, 3.0, 100.0];
        winsorize(&mut row, 0.75); // magnitudes 1,2,3,10,100 -> q0.75 = 10
        assert_eq!(row, vec![-10.0, 1.0, 2.0, 3.0, 10.0]);
        let mut same = vec![5.0f32, -6.0];
        winsorize(&mut same, 1.0);
        assert_eq!(same, vec![5.0, -6.0]);
    }

    #[test]
    fn kernel_and_global_scope_set_per_layer_lambda_and_direction() {
        let kernel = Kernel::parse("1.0,10,0.2,5").unwrap();
        assert_eq!(kernel.weight(10), 1.0);
        assert!((kernel.weight(12) - 0.68).abs() < 1e-6);
        assert!((kernel.weight(15) - 0.2).abs() < 1e-6);
        assert_eq!(kernel.weight(16), 0.0);
        assert_eq!(kernel.weight(4), 0.0);
        assert!(Kernel::parse("1,2,3").is_err());
        assert!(Kernel::parse("1,2,3,0").is_err());

        let dirs = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.0, 0.0]];
        let tuning = Tuning {
            scope: Scope::Global(0.5),
            attn_kernel: Some(Kernel::parse("1.0,1,0.0,1").unwrap()),
            mlp_kernel: None,
            lambda_mlp: 0.25,
            ..Tuning::default()
        };
        let a = Ablation::from_directions(&dirs, &tuning, DType::F32, String::new()).unwrap();
        let want = std::f32::consts::FRAC_1_SQRT_2;
        for layer in &a.layers {
            assert!((layer.direction()[0] - want).abs() < 1e-6);
            assert!((layer.direction()[1] - want).abs() < 1e-6);
            assert_eq!(layer.mlp, 0.25);
        }
        assert_eq!(
            a.layers.iter().map(|l| l.attn).collect::<Vec<_>>(),
            vec![0.0, 1.0, 0.0]
        );
        let bad = Tuning {
            scope: Scope::Global(3.5),
            ..Tuning::default()
        };
        assert!(Ablation::from_directions(&dirs, &bad, DType::F32, String::new()).is_err());
    }
}
