//! Checkpoint key normalization and logical weight map.
//!
//! Input: raw checkpoint names with `(file, byte range)` from [`Store`].
//! Output: the logical map the graph consumes, still zero-copy:
//!
//! - `model.vision_tower.*` is dropped from a multimodal checkpoint;
//! - `model.language_model.*` collapses to `model.*`;
//! - fused `.gate_up_proj` tensors become contiguous `.gate_proj` / `.up_proj`
//!   byte ranges (axis 0 for 2-D, axis 1 for expert-stacked 3-D);
//! - PLE n-gram embedding parts (`...ngram_embedding.<i>.<suffix>`) merge into
//!   one entry with one segment per part;
//! - norm weights can be marked `fold = AddOne` for families whose checkpoint
//!   stores `w` but whose model uses `1 + w` (off for Qwen4).

use std::collections::BTreeMap;

use tachyon_core::DType;

use super::{LoadError, Store};

/// How a consumer must interpret the stored values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fold {
    /// Use the values as-is.
    #[default]
    None,
    /// Actual parameter is `1 + w` (tiny norm tensors; never bulk weights).
    AddOne,
}

/// One contiguous byte range of one file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Index into [`Store::shards`].
    pub file: usize,
    /// Absolute byte offset in that file.
    pub offset: u64,
    pub len: u64,
}

/// A logical tensor: shape/dtype plus the byte ranges that hold it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorView {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub segments: Vec<Segment>,
    pub fold: Fold,
}

impl TensorView {
    pub fn nbytes(&self) -> u64 {
        self.segments.iter().map(|s| s.len).sum()
    }

    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }

    /// Split a fused tensor into two halves along `axis`, in place in the file
    /// (`[gate; up]` order). Only a single-segment, contiguous view can split.
    pub fn split_halves(&self, axis: usize) -> Result<(Self, Self), LoadError> {
        if self.segments.len() != 1 {
            return Err(LoadError::Layout(format!(
                "cannot split a view stitched from {} segments",
                self.segments.len()
            )));
        }
        if axis >= self.shape.len() {
            return Err(LoadError::Layout(format!(
                "split axis {axis} out of range for shape {:?}",
                self.shape
            )));
        }
        let n = self.shape[axis];
        if n == 0 || n % 2 != 0 {
            return Err(LoadError::Layout(format!(
                "fused axis {axis} length {n} is not even"
            )));
        }
        let tail = dims_product(&self.shape[axis + 1..])? * self.dtype.bytes() as u64;
        let block = tail * n as u64;
        let half = block / 2;
        let outer = dims_product(&self.shape[..axis])?;
        let seg = self.segments[0];
        if seg.len != outer * block {
            return Err(LoadError::Layout(format!(
                "split view covers {} bytes, shape needs {}",
                seg.len,
                outer * block
            )));
        }

        let mut low = Vec::with_capacity(outer as usize);
        let mut high = Vec::with_capacity(outer as usize);
        for outer_idx in 0..outer {
            let base = seg.offset + outer_idx * block;
            low.push(Segment {
                file: seg.file,
                offset: base,
                len: half,
            });
            high.push(Segment {
                file: seg.file,
                offset: base + half,
                len: half,
            });
        }

        let mut shape = self.shape.clone();
        shape[axis] = n / 2;
        Ok((
            Self {
                dtype: self.dtype,
                shape: shape.clone(),
                segments: low,
                fold: self.fold,
            },
            Self {
                dtype: self.dtype,
                shape,
                segments: high,
                fold: self.fold,
            },
        ))
    }

    /// Split an expert-stacked tensor along axis 0 into one view per expert.
    pub fn split_experts(&self) -> Result<Vec<Self>, LoadError> {
        if self.segments.len() != 1 {
            return Err(LoadError::Layout(format!(
                "cannot split a view stitched from {} segments",
                self.segments.len()
            )));
        }
        let Some(&experts) = self.shape.first() else {
            return Err(LoadError::Layout("cannot split a scalar".into()));
        };
        let block = dims_product(&self.shape[1..])? * self.dtype.bytes() as u64;
        let seg = self.segments[0];
        if seg.len != block * experts as u64 {
            return Err(LoadError::Layout(format!(
                "expert view covers {} bytes, shape needs {}",
                seg.len,
                block * experts as u64
            )));
        }
        let shape = self.shape[1..].to_vec();
        Ok((0..experts)
            .map(|e| Self {
                dtype: self.dtype,
                shape: shape.clone(),
                segments: vec![Segment {
                    file: seg.file,
                    offset: seg.offset + e as u64 * block,
                    len: block,
                }],
                fold: self.fold,
            })
            .collect())
    }
}

fn dims_product(dims: &[usize]) -> Result<u64, LoadError> {
    dims.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d as u64)
            .ok_or_else(|| LoadError::Layout(format!("shape {dims:?} overflows u64")))
    })
}

#[derive(Clone, Debug)]
pub struct SanitizeOptions {
    pub strip_vision: bool,
    pub map_language_prefix: bool,
    pub split_gate_up: bool,
    /// Gemma-style checkpoints store `w` where the model needs `1 + w`.
    pub fold_plus_one_norms: bool,
    pub merge_ngram_parts: bool,
}

impl Default for SanitizeOptions {
    fn default() -> Self {
        Self {
            strip_vision: true,
            map_language_prefix: true,
            split_gate_up: true,
            fold_plus_one_norms: false,
            merge_ngram_parts: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WeightMap {
    pub tensors: BTreeMap<String, TensorView>,
    /// Bytes reachable through the map (vision excluded, merges unchanged).
    pub total_bytes: u64,
    /// Raw tensors considered after vision removal.
    pub source_tensors: usize,
    pub skipped_vision: usize,
    pub skipped_vision_bytes: u64,
    /// n-gram embeddings merged into one entry.
    pub merged: usize,
}

impl WeightMap {
    pub fn get(&self, name: &str) -> Option<&TensorView> {
        self.tensors.get(name)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

pub fn sanitize(store: &Store, opts: &SanitizeOptions) -> Result<WeightMap, LoadError> {
    let mut tensors: BTreeMap<String, TensorView> = BTreeMap::new();
    let mut groups: BTreeMap<(String, String), Vec<(usize, TensorView)>> = BTreeMap::new();
    let mut source_tensors = 0usize;
    let mut skipped_vision = 0usize;
    let mut skipped_vision_bytes = 0u64;

    for (raw_name, &file) in &store.raw {
        let info =
            store.shards[file]
                .tensors
                .get(raw_name)
                .ok_or_else(|| LoadError::MissingTensor {
                    name: raw_name.clone(),
                    shard: store.shards[file].path.clone(),
                })?;
        if opts.strip_vision && is_vision(raw_name) {
            skipped_vision += 1;
            skipped_vision_bytes += info.len;
            continue;
        }
        source_tensors += 1;

        let view = single_segment(info, file);
        if opts.merge_ngram_parts {
            if let Some((prefix, part, suffix)) = parse_ngram(raw_name) {
                groups
                    .entry((prefix, suffix))
                    .or_default()
                    .push((part, view));
                continue;
            }
        }

        let name = if opts.map_language_prefix {
            canonical_language_name(raw_name)
        } else {
            raw_name.clone()
        };
        insert_view(&mut tensors, name, view, opts)?;
    }

    let mut merged = 0usize;
    for ((prefix, suffix), mut parts) in groups {
        parts.sort_by_key(|(part, _)| *part);
        let name = format!("{prefix}{suffix}");
        insert_view(
            &mut tensors,
            name,
            merge_ngram(&prefix, &suffix, &parts)?,
            opts,
        )?;
        merged += 1;
    }

    let total_bytes = tensors.values().map(TensorView::nbytes).sum();
    Ok(WeightMap {
        tensors,
        total_bytes,
        source_tensors,
        skipped_vision,
        skipped_vision_bytes,
        merged,
    })
}

fn single_segment(info: &super::TensorInfo, file: usize) -> TensorView {
    TensorView {
        dtype: info.dtype,
        shape: info.shape.clone(),
        segments: vec![Segment {
            file,
            offset: info.offset,
            len: info.len,
        }],
        fold: Fold::None,
    }
}

fn insert_view(
    tensors: &mut BTreeMap<String, TensorView>,
    name: String,
    view: TensorView,
    opts: &SanitizeOptions,
) -> Result<(), LoadError> {
    if opts.split_gate_up {
        if let Some((base, suffix)) = split_fused_suffix(&name) {
            let axis = match view.shape.len() {
                2 => 0,
                3 => 1,
                other => {
                    return Err(LoadError::Layout(format!(
                        "{name}: fused gate/up with {other} dims"
                    )));
                }
            };
            let (gate, up) = view.split_halves(axis)?;
            insert(tensors, format!("{base}.gate_proj.{suffix}"), gate)?;
            insert(tensors, format!("{base}.up_proj.{suffix}"), up)?;
            return Ok(());
        }
    }

    if opts.fold_plus_one_norms && is_unit_offset_norm(&name) {
        return insert(
            tensors,
            name,
            TensorView {
                fold: Fold::AddOne,
                ..view
            },
        );
    }
    insert(tensors, name, view)
}

fn insert(
    tensors: &mut BTreeMap<String, TensorView>,
    name: String,
    view: TensorView,
) -> Result<(), LoadError> {
    if tensors.contains_key(&name) {
        return Err(LoadError::Duplicate(name));
    }
    tensors.insert(name, view);
    Ok(())
}

fn merge_ngram(
    prefix: &str,
    suffix: &str,
    parts: &[(usize, TensorView)],
) -> Result<TensorView, LoadError> {
    let Some((_, first)) = parts.first() else {
        return Err(LoadError::Layout(format!("{prefix}{suffix}: no parts")));
    };
    for (expected, (part, _)) in parts.iter().enumerate() {
        if *part != expected {
            return Err(LoadError::Layout(format!(
                "{prefix}{suffix}: ngram parts {:?} are not 0..{}",
                parts.iter().map(|(p, _)| *p).collect::<Vec<_>>(),
                parts.len()
            )));
        }
    }

    let mut shape = first.shape.clone();
    let tail = first.shape.get(1..).unwrap_or(&[]).to_vec();
    let mut rows = 0usize;
    let mut segments = Vec::with_capacity(parts.len());
    for (_, view) in parts {
        if view.dtype != first.dtype || view.shape.get(1..).unwrap_or(&[]) != tail.as_slice() {
            return Err(LoadError::Layout(format!(
                "{prefix}{suffix}: part has dtype {:?} shape {:?}, expected {:?} {:?}*",
                view.dtype, view.shape, first.dtype, tail
            )));
        }
        if view.segments.len() != 1 {
            return Err(LoadError::Layout(format!(
                "{prefix}{suffix}: part is not contiguous"
            )));
        }
        rows = rows
            .checked_add(view.shape[0])
            .ok_or_else(|| LoadError::Layout(format!("{prefix}{suffix}: row overflow")))?;
        segments.push(view.segments[0]);
    }

    if shape.is_empty() {
        return Err(LoadError::Layout(format!("{prefix}{suffix}: scalar part")));
    }
    shape[0] = rows;
    Ok(TensorView {
        dtype: first.dtype,
        shape,
        segments,
        fold: Fold::None,
    })
}

fn is_vision(name: &str) -> bool {
    name.starts_with("model.vision_tower.") || name.starts_with("vision_tower.")
}

fn canonical_language_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = name.strip_prefix("language_model.") {
        format!("model.{rest}")
    } else {
        name.to_string()
    }
}

/// `...mp.switch_mlp.gate_up_proj.weight` -> (`...mp.switch_mlp`, `weight`).
fn split_fused_suffix(name: &str) -> Option<(&str, &str)> {
    let (base, suffix) = name.rsplit_once('.')?;
    if !matches!(suffix, "weight" | "scales" | "biases") {
        return None;
    }
    Some((base.strip_suffix(".gate_up_proj")?, suffix))
}

/// `...ngram_embedding.7.weight` -> (`...ngram_embedding.`, 7, `weight`).
fn parse_ngram(name: &str) -> Option<(String, usize, String)> {
    const MARKER: &str = ".ngram_embedding.";
    let at = name.find(MARKER)?;
    let after = &name[at + MARKER.len()..];
    let (part, suffix) = after.split_once('.')?;
    if suffix.is_empty() {
        return None;
    }
    Some((
        name[..at + MARKER.len()].to_string(),
        part.parse().ok()?,
        suffix.to_string(),
    ))
}

fn is_unit_offset_norm(name: &str) -> bool {
    let Some((base, suffix)) = name.rsplit_once('.') else {
        return false;
    };
    if suffix != "weight" {
        return false;
    }
    let last = base.rsplit('.').next().unwrap_or(base);
    last.eq_ignore_ascii_case("norm")
        || last.eq_ignore_ascii_case("norm1")
        || last.eq_ignore_ascii_case("norm2")
        || last.to_ascii_lowercase().ends_with("layernorm")
        || last.to_ascii_lowercase().ends_with("_norm")
}
