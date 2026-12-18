//! Checkpoint introspection for the MCP weight tools: names, shapes, dtypes,
//! quantization, statistics and bounded slices, read straight from the
//! safetensors files with positional reads. Runs off the engine thread and
//! never touches MLX.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use tachyon_core::fs::FileAt;

use serde_json::{Value, json};
use tachyon_core::DType;
use tachyon_model::load::{Store, TensorInfo, load_dir};

use crate::engine::f16_to_f32;

/// Values a statistics pass reads before it switches to evenly spaced rows.
pub const DEFAULT_STAT_ELEMENTS: usize = 4 << 20;
pub const MAX_STAT_ELEMENTS: usize = 64 << 20;
/// Values one slice may return.
pub const MAX_SLICE_VALUES: usize = 4096;
pub const MAX_LIST: usize = 500;
pub const MAX_BINS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Quant {
    bits: u32,
    group_size: usize,
}

/// A tensor seen as rows of its last logical axis.
struct Layout<'a> {
    info: &'a TensorInfo,
    path: &'a Path,
    rows: usize,
    cols: usize,
    logical: Vec<usize>,
    quant: Option<QuantParts<'a>>,
}

struct QuantParts<'a> {
    q: Quant,
    scales: (&'a TensorInfo, &'a Path),
    biases: Option<(&'a TensorInfo, &'a Path)>,
}

pub struct Weights {
    store: Store,
    default_quant: Option<Quant>,
    overrides: BTreeMap<String, Quant>,
}

fn quant_of(v: &Value) -> Option<Quant> {
    Some(Quant {
        bits: v.get("bits")?.as_u64()? as u32,
        group_size: v.get("group_size")?.as_u64()? as usize,
    })
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn decode(dtype: DType, bytes: &[u8], out: &mut Vec<f32>) {
    match dtype {
        DType::F32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        DType::F16 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        DType::BF16 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        DType::I32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
        ),
        DType::U32 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
        ),
        DType::I8 => out.extend(bytes.iter().map(|&b| (b as i8) as f32)),
    }
}

fn dtype_name(d: DType) -> &'static str {
    match d {
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F32 => "float32",
        DType::I8 => "int8",
        DType::I32 => "int32",
        DType::U32 => "uint32",
    }
}

/// Streaming moments; the histogram needs a second pass over the same rows.
#[derive(Default)]
struct Moments {
    count: u64,
    finite: u64,
    sum: f64,
    sum_sq: f64,
    min: f32,
    max: f32,
    abs_max: f32,
    nan: u64,
    inf: u64,
    zeros: u64,
}

impl Moments {
    fn new() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            ..Self::default()
        }
    }

    fn push(&mut self, v: f32) {
        self.count += 1;
        if v.is_nan() {
            self.nan += 1;
            return;
        }
        if v.is_infinite() {
            self.inf += 1;
            return;
        }
        self.finite += 1;
        self.sum += f64::from(v);
        self.sum_sq += f64::from(v) * f64::from(v);
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        self.abs_max = self.abs_max.max(v.abs());
        if v == 0.0 {
            self.zeros += 1;
        }
    }

    fn json(&self) -> Value {
        let n = self.finite.max(1) as f64;
        let mean = self.sum / n;
        let var = (self.sum_sq / n - mean * mean).max(0.0);
        json!({
            "count": self.count,
            "min": if self.finite > 0 { f64::from(self.min) } else { 0.0 },
            "max": if self.finite > 0 { f64::from(self.max) } else { 0.0 },
            "mean": mean,
            "std": var.sqrt(),
            "l2": self.sum_sq.sqrt(),
            "abs_max": f64::from(self.abs_max),
            "zeros": self.zeros,
            "nan": self.nan,
            "inf": self.inf,
        })
    }
}

impl Weights {
    /// Read every shard header and the quantization spec of `dir`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let store = load_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut default_quant = None;
        let mut overrides = BTreeMap::new();
        if let Ok(text) = std::fs::read_to_string(dir.join("config.json")) {
            let root: Value =
                serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
            let spec = root
                .get("quantization")
                .or_else(|| root.get("quantization_config"));
            if let Some(Value::Object(map)) = spec {
                default_quant = quant_of(&Value::Object(map.clone()));
                for (k, v) in map {
                    if let Some(q) = v.is_object().then(|| quant_of(v)).flatten() {
                        overrides.insert(k.clone(), q);
                    }
                }
            }
        }
        Ok(Self {
            store,
            default_quant,
            overrides,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.store.dir
    }

    fn tensor(&self, name: &str) -> Option<(&TensorInfo, &Path)> {
        let (shard, info) = self.store.locate(name)?;
        Some((info, shard.path.as_path()))
    }

    fn module(name: &str) -> Option<&str> {
        name.strip_suffix(".weight")
    }

    fn is_companion(&self, name: &str) -> bool {
        ["scales", "biases"].iter().any(|suffix| {
            name.strip_suffix(suffix)
                .and_then(|m| m.strip_suffix('.'))
                .is_some_and(|m| self.store.raw.contains_key(&format!("{m}.weight")))
        })
    }

    fn quant_for(&self, name: &str) -> Option<Quant> {
        let module = Self::module(name)?;
        let (info, _) = self.tensor(name)?;
        if info.dtype != DType::U32 || !self.store.raw.contains_key(&format!("{module}.scales")) {
            return None;
        }
        self.overrides
            .get(module)
            .copied()
            .or(self.default_quant)
            .or(Some(Quant {
                bits: 4,
                group_size: 64,
            }))
    }

    fn layout(&self, name: &str) -> Result<Layout<'_>, String> {
        let (info, path) = self
            .tensor(name)
            .ok_or_else(|| format!("no tensor named '{name}' (see list_weights)"))?;
        let mut logical = info.shape.clone();
        if logical.is_empty() {
            logical.push(1);
        }
        let quant = match self.quant_for(name) {
            None => None,
            Some(q) => {
                if !matches!(q.bits, 2 | 4 | 8) {
                    return Err(format!(
                        "{}-bit packing is not supported for dequantization",
                        q.bits
                    ));
                }
                let module = Self::module(name).unwrap_or(name);
                let scales = self
                    .tensor(&format!("{module}.scales"))
                    .ok_or("missing scales")?;
                let biases = self.tensor(&format!("{module}.biases"));
                let last = logical.last_mut().expect("non-empty shape");
                *last = *last * 32 / q.bits as usize;
                Some(QuantParts { q, scales, biases })
            }
        };
        let cols = *logical.last().expect("non-empty shape");
        let rows = logical[..logical.len() - 1]
            .iter()
            .product::<usize>()
            .max(1);
        Ok(Layout {
            info,
            path,
            rows,
            cols,
            logical,
            quant,
        })
    }

    pub fn list(
        &self,
        filter: Option<&str>,
        offset: usize,
        limit: usize,
        companions: bool,
    ) -> Value {
        let filter = filter.map(str::to_lowercase);
        let matched: Vec<&String> = self
            .store
            .raw
            .keys()
            .filter(|n| {
                filter
                    .as_ref()
                    .is_none_or(|f| n.to_lowercase().contains(f.as_str()))
            })
            .filter(|n| companions || !self.is_companion(n))
            .collect();
        let limit = limit.clamp(1, MAX_LIST);
        let entries: Vec<Value> = matched
            .iter()
            .skip(offset)
            .take(limit)
            .map(|name| {
                let (info, _) = self.tensor(name).expect("listed tensor exists");
                let mut entry = json!({
                    "name": name,
                    "dtype": dtype_name(info.dtype),
                    "shape": info.shape,
                    "bytes": info.len,
                });
                if let Some(q) = self.quant_for(name) {
                    let mut logical = info.shape.clone();
                    if let Some(last) = logical.last_mut() {
                        *last = *last * 32 / q.bits.max(1) as usize;
                    }
                    entry["quant"] =
                        json!({"mode": "affine", "bits": q.bits, "group_size": q.group_size});
                    entry["logical_shape"] = json!(logical);
                }
                entry
            })
            .collect();
        json!({
            "dir": self.store.dir.display().to_string(),
            "total_tensors": self.store.raw.len(),
            "matched": matched.len(),
            "offset": offset,
            "returned": entries.len(),
            "next_offset": (offset + entries.len() < matched.len()).then_some(offset + entries.len()),
            "checkpoint_bytes": self.store.tensor_bytes(),
            "tensors": entries,
        })
    }

    fn read_rows(
        &self,
        l: &Layout<'_>,
        files: &mut Files,
        row: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        match &l.quant {
            None => {
                let es = l.info.dtype.bytes();
                let mut buf = vec![0u8; l.cols * es];
                files.read(l.path, l.info.offset + (row * l.cols * es) as u64, &mut buf)?;
                decode(l.info.dtype, &buf, out);
            }
            Some(parts) => {
                let q = parts.q;
                let words = l.cols * q.bits as usize / 32;
                let mut buf = vec![0u8; words * 4];
                files.read(l.path, l.info.offset + (row * words * 4) as u64, &mut buf)?;
                let groups = l.cols.div_ceil(q.group_size);
                let side =
                    |part: (&TensorInfo, &Path), files: &mut Files| -> Result<Vec<f32>, String> {
                        let es = part.0.dtype.bytes();
                        let mut b = vec![0u8; groups * es];
                        files.read(part.1, part.0.offset + (row * groups * es) as u64, &mut b)?;
                        let mut v = Vec::with_capacity(groups);
                        decode(part.0.dtype, &b, &mut v);
                        Ok(v)
                    };
                let scales = side(parts.scales, files)?;
                let biases = match parts.biases {
                    Some(b) => side(b, files)?,
                    None => vec![0.0; groups],
                };
                let per_word = 32 / q.bits as usize;
                let mask = (1u32 << q.bits) - 1;
                for j in 0..l.cols {
                    let w = j / per_word;
                    let word = u32::from_le_bytes([
                        buf[w * 4],
                        buf[w * 4 + 1],
                        buf[w * 4 + 2],
                        buf[w * 4 + 3],
                    ]);
                    let v = (word >> ((j % per_word) as u32 * q.bits)) & mask;
                    let g = j / q.group_size;
                    out.push(scales[g] * v as f32 + biases[g]);
                }
            }
        }
        Ok(())
    }

    /// Statistics (and a histogram) of the logical, dequantized values.
    pub fn stats(&self, name: &str, bins: usize, max_elements: usize) -> Result<Value, String> {
        let l = self.layout(name)?;
        let bins = bins.clamp(1, MAX_BINS);
        let budget = max_elements.clamp(l.cols.max(1), MAX_STAT_ELEMENTS);
        let take = (budget / l.cols.max(1)).clamp(1, l.rows);
        let rows: Vec<usize> = if take >= l.rows {
            (0..l.rows).collect()
        } else {
            (0..take).map(|i| i * l.rows / take).collect()
        };
        let mut files = Files::default();
        let mut m = Moments::new();
        let mut buf = Vec::with_capacity(l.cols);
        for &r in &rows {
            buf.clear();
            self.read_rows(&l, &mut files, r, &mut buf)?;
            buf.iter().for_each(|&v| m.push(v));
        }
        let (lo, hi) = (m.min, m.max);
        let mut hist = vec![0u64; bins];
        if m.finite > 0 {
            let width = if hi > lo {
                (hi - lo) / bins as f32
            } else {
                1.0
            };
            for &r in &rows {
                buf.clear();
                self.read_rows(&l, &mut files, r, &mut buf)?;
                for &v in buf.iter().filter(|v| v.is_finite()) {
                    let b = (((v - lo) / width) as usize).min(bins - 1);
                    hist[b] += 1;
                }
            }
        }
        let mut out = json!({
            "name": name,
            "dtype": dtype_name(l.info.dtype),
            "stored_shape": l.info.shape,
            "logical_shape": l.logical,
            "rows": l.rows,
            "row_len": l.cols,
            "rows_read": rows.len(),
            "sampled": rows.len() < l.rows,
            "stats": m.json(),
            "histogram": {"min": lo, "max": hi, "bins": hist},
        });
        if let Some(parts) = &l.quant {
            out["quant"] =
                json!({"mode": "affine", "bits": parts.q.bits, "group_size": parts.q.group_size});
        }
        Ok(out)
    }

    /// `rows` x `cols` dequantized values starting at (`row`, `col`).
    pub fn slice(
        &self,
        name: &str,
        row: usize,
        rows: usize,
        col: usize,
        cols: usize,
    ) -> Result<Value, String> {
        let l = self.layout(name)?;
        if row >= l.rows || col >= l.cols {
            return Err(format!(
                "start ({row}, {col}) is outside the {} x {} row view",
                l.rows, l.cols
            ));
        }
        let cols = cols.clamp(1, l.cols - col);
        let rows = rows.clamp(1, l.rows - row);
        if rows * cols > MAX_SLICE_VALUES {
            return Err(format!(
                "{rows} x {cols} values exceed the {MAX_SLICE_VALUES}-value slice limit"
            ));
        }
        let mut files = Files::default();
        let mut buf = Vec::with_capacity(l.cols);
        let mut values = Vec::with_capacity(rows);
        for r in row..row + rows {
            buf.clear();
            self.read_rows(&l, &mut files, r, &mut buf)?;
            values.push(buf[col..col + cols].to_vec());
        }
        Ok(json!({
            "name": name,
            "logical_shape": l.logical,
            "row_view": [l.rows, l.cols],
            "row": row,
            "col": col,
            "values": values,
        }))
    }
}

/// Open shard files once per call.
#[derive(Default)]
struct Files {
    open: BTreeMap<PathBuf, File>,
}

impl Files {
    fn read(&mut self, path: &Path, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        if !self.open.contains_key(path) {
            let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            self.open.insert(path.to_path_buf(), f);
        }
        self.open[path]
            .read_exact_at(buf, offset)
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}
