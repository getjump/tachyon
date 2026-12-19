//! Host-side reader of a Muse Glimmer GGUF, shared by the MLX and portable
//! loaders. Tensors are converted one at a time, so peak memory stays at the
//! loaded model plus one tensor.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use tachyon_core::Error;
use tachyon_formats::dequant::f16_to_f32;
use tachyon_formats::{GgmlType, GgufFile};

use super::config::GlimmerConfig;

const QK_K: usize = 256;
const Q4_K_BLOCK_BYTES: usize = 144;

/// A matrix in MLX's 4-bit affine layout: `w = scale * q + bias` per group of
/// [`Q4Affine::GROUP`] columns. `Q4_K` blocks convert to it without
/// requantizing: the codes are copied, scale is `d * ls`, bias `-dmin * lm`.
#[derive(Clone, Debug, PartialEq)]
pub struct Q4Affine {
    pub rows: usize,
    pub cols: usize,
    /// Row-major, eight codes a word, the first code in the low bits.
    pub codes: Vec<u32>,
    /// `rows * cols / GROUP` values, row-major.
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
}

impl Q4Affine {
    pub const GROUP: usize = 32;

    /// Converts the payload of a `Q4_K` tensor of `rows` rows and `cols`
    /// columns (`cols` a multiple of 256). The result dequantizes to the same
    /// `f32` values as the reference decoder in `tachyon-formats`.
    pub fn from_q4_k(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, Error> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::from_q4_k_threads(bytes, rows, cols, threads)
    }

    /// [`Q4Affine::from_q4_k`] on exactly `threads` threads (at least one).
    pub fn from_q4_k_threads(
        bytes: &[u8],
        rows: usize,
        cols: usize,
        threads: usize,
    ) -> Result<Self, Error> {
        if cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(quant(&format!(
                "Q4_K needs columns in multiples of {QK_K}, got {cols}"
            )));
        }
        let row_bytes = cols / QK_K * Q4_K_BLOCK_BYTES;
        let expected = rows.checked_mul(row_bytes);
        if expected != Some(bytes.len()) {
            return Err(quant(&format!(
                "Q4_K payload is {} bytes, a {rows}x{cols} matrix needs {expected:?}",
                bytes.len()
            )));
        }
        let mut out = Q4Affine {
            rows,
            cols,
            codes: vec![0; rows * cols / 8],
            scales: vec![0.0; rows * cols / Self::GROUP],
            biases: vec![0.0; rows * cols / Self::GROUP],
        };
        let threads = threads.clamp(1, rows.max(1));
        let per = rows.div_ceil(threads).max(1);
        let (code_row, group_row) = (cols / 8, cols / Self::GROUP);
        let work = |rows_src: &[u8], codes: &mut [u32], scales: &mut [f32], biases: &mut [f32]| {
            let (blocks, _) = rows_src.as_chunks::<Q4_K_BLOCK_BYTES>();
            let per_row = cols / QK_K;
            for (i, block) in blocks.iter().enumerate() {
                let (row, blk) = (i / per_row, i % per_row);
                convert_block(
                    block,
                    &mut codes[row * code_row + blk * 32..][..32],
                    &mut scales[row * group_row + blk * 8..][..8],
                    &mut biases[row * group_row + blk * 8..][..8],
                );
            }
        };
        if threads == 1 {
            work(bytes, &mut out.codes, &mut out.scales, &mut out.biases);
        } else {
            std::thread::scope(|scope| {
                let parts = bytes
                    .chunks(per * row_bytes)
                    .zip(out.codes.chunks_mut(per * code_row))
                    .zip(out.scales.chunks_mut(per * group_row))
                    .zip(out.biases.chunks_mut(per * group_row));
                for (((src, codes), scales), biases) in parts {
                    scope.spawn(move || work(src, codes, scales, biases));
                }
            });
        }
        Ok(out)
    }

    /// `rows * cols` weights, row-major.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for i in 0..self.rows * self.cols {
            let code = (self.codes[i / 8] >> (4 * (i % 8))) & 0xf;
            let group = i / Self::GROUP;
            out.push(self.scales[group] * code as f32 + self.biases[group]);
        }
        out
    }
}

/// One super-block: 8 groups of 32 columns, 32 code words, 8 scales and biases.
fn convert_block(block: &[u8], codes: &mut [u32], scales: &mut [f32], biases: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let packed = &block[4..16];
    let qs = &block[16..];
    for j in 0..8 {
        let (sc, m) = scale_min(packed, j);
        scales[j] = d * f32::from(sc);
        biases[j] = -(dmin * f32::from(m));
    }
    for g in 0..4 {
        let q = &qs[32 * g..32 * g + 32];
        for w in 0..4 {
            let (mut lo, mut hi) = (0u32, 0u32);
            for (i, &byte) in q[8 * w..8 * w + 8].iter().enumerate() {
                lo |= u32::from(byte & 0xf) << (4 * i);
                hi |= u32::from(byte >> 4) << (4 * i);
            }
            codes[8 * g + w] = lo;
            codes[8 * g + 4 + w] = hi;
        }
    }
}

/// `get_scale_min_k4` of ggml: the 6-bit scale and min of sub-block `j`.
fn scale_min(packed: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 0x3f, packed[j + 4] & 0x3f)
    } else {
        (
            (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
        )
    }
}

struct Entry {
    kind: GgmlType,
    /// Rows first (the reverse of the GGUF order).
    shape: Vec<usize>,
    start: usize,
    len: usize,
}

/// An open GGUF checkpoint. Tensor names are the GGUF ones
/// (`blk.3.attn_q.weight`).
pub struct GlimmerFile {
    map: Mmap,
    config: GlimmerConfig,
    tensors: HashMap<String, Entry>,
}

impl GlimmerFile {
    /// `path` is a `.gguf` file or a directory that holds exactly one model
    /// GGUF (`mmproj-*` and `dflash-*` files are ignored). The header, the
    /// geometry and the name, type and shape of every tensor the graph reads
    /// are checked here, so a bad file fails before any weight is converted.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let path = Self::resolve(path)?;
        let file = File::open(&path).map_err(|e| io(&path, e))?;
        // SAFETY: the map is read-only and private; the loader does not
        // outlive a concurrent truncation of the file any worse than a read.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| io(&path, e))?;
        let (config, tensors) = {
            let gguf =
                GgufFile::parse(&map).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
            if gguf.endianness() != tachyon_formats::Endianness::Little {
                return Err(Error::Io(format!("{}: big-endian GGUF", path.display())));
            }
            let config = GlimmerConfig::from_gguf(&gguf)?;
            let tensors = gguf
                .tensors()
                .iter()
                .map(|t| {
                    let shape: Vec<usize> = t.dims().iter().rev().map(|&d| d as usize).collect();
                    let entry = Entry {
                        kind: t.ggml_type(),
                        shape,
                        start: gguf.data_offset() + t.offset() as usize,
                        len: t.n_bytes() as usize,
                    };
                    (t.name().to_owned(), entry)
                })
                .collect();
            (config, tensors)
        };
        let file = GlimmerFile {
            map,
            config,
            tensors,
        };
        file.check_layout()?;
        Ok(file)
    }

    /// The `.gguf` file `path` names: itself, or the one model GGUF of a
    /// directory.
    pub fn resolve(path: &Path) -> Result<PathBuf, Error> {
        resolve(path)
    }

    /// `general.architecture` of the GGUF at `path` (see [`Self::resolve`]),
    /// without checking the tensors.
    pub fn architecture(path: &Path) -> Result<String, Error> {
        let path = resolve(path)?;
        let file = File::open(&path).map_err(|e| io(&path, e))?;
        // SAFETY: as in `open`.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| io(&path, e))?;
        let gguf =
            GgufFile::parse(&map).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        gguf.get_metadata("general.architecture")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                Error::InvalidConfig(format!("{}: no general.architecture", path.display()))
            })
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    /// Rows first: `[rows, cols]` for a matrix, `[len]` for a vector.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|e| e.shape.as_slice())
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// A `Q4_K` matrix.
    pub fn matrix(&self, name: &str) -> Result<Q4Affine, Error> {
        let e = self.entry(name, GgmlType::Q4K)?;
        let [rows, cols] = e.shape[..] else {
            return Err(quant(&format!(
                "{name} has shape {:?}, not a matrix",
                e.shape
            )));
        };
        Q4Affine::from_q4_k(self.bytes(e), rows, cols)
            .map_err(|err| quant(&format!("{name}: {err}")))
    }

    /// An `F32` vector.
    pub fn vector(&self, name: &str) -> Result<Vec<f32>, Error> {
        let e = self.entry(name, GgmlType::F32)?;
        if e.shape.len() != 1 {
            return Err(quant(&format!(
                "{name} has shape {:?}, not a vector",
                e.shape
            )));
        }
        let (words, _) = self.bytes(e).as_chunks::<4>();
        Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    fn entry(&self, name: &str, kind: GgmlType) -> Result<&Entry, Error> {
        let e = self.tensors.get(name).ok_or_else(|| {
            Error::InvalidConfig(format!("muse-glimmer: tensor {name} is missing"))
        })?;
        if e.kind != kind {
            return Err(quant(&format!("{name} is {:?}, expected {kind:?}", e.kind)));
        }
        Ok(e)
    }

    fn bytes(&self, e: &Entry) -> &[u8] {
        &self.map[e.start..e.start + e.len]
    }

    fn check_layout(&self) -> Result<(), Error> {
        let c = &self.config;
        let (h, qd, kd) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut expect = vec![
            (
                "token_embd.weight".to_owned(),
                GgmlType::Q4K,
                vec![c.vocab, h],
            ),
            ("output.weight".to_owned(), GgmlType::Q4K, vec![c.vocab, h]),
            ("output_norm.weight".to_owned(), GgmlType::F32, vec![h]),
        ];
        for l in 0..c.layers {
            let mut add = |suffix: &str, kind, shape: Vec<usize>| {
                expect.push((format!("blk.{l}.{suffix}.weight"), kind, shape));
            };
            for norm in [
                "attn_norm",
                "post_attention_norm",
                "post_ffw_norm",
                "ffn_norm",
            ] {
                add(norm, GgmlType::F32, vec![h]);
            }
            add("attn_q_norm", GgmlType::F32, vec![c.head_dim]);
            add("attn_k_norm", GgmlType::F32, vec![c.head_dim]);
            add("attn_q", GgmlType::Q4K, vec![qd, h]);
            add("attn_k", GgmlType::Q4K, vec![kd, h]);
            add("attn_v", GgmlType::Q4K, vec![kd, h]);
            add("attn_gate", GgmlType::Q4K, vec![qd, h]);
            add("attn_output", GgmlType::Q4K, vec![h, qd]);
            add("ffn_gate", GgmlType::Q4K, vec![c.intermediate, h]);
            add("ffn_up", GgmlType::Q4K, vec![c.intermediate, h]);
            add("ffn_down", GgmlType::Q4K, vec![h, c.intermediate]);
        }
        for (name, kind, shape) in expect {
            let e = self.entry(&name, kind)?;
            if e.shape != shape {
                return Err(quant(&format!(
                    "{name} has shape {:?}, expected {shape:?}",
                    e.shape
                )));
            }
        }
        Ok(())
    }
}

fn resolve(path: &Path) -> Result<PathBuf, Error> {
    if !path.is_dir() {
        return Ok(path.to_owned());
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(path).map_err(|e| io(path, e))? {
        let p = entry.map_err(|e| io(path, e))?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".gguf")
            && !lower.starts_with("mmproj-")
            && !lower.starts_with("dflash-")
        {
            found.push(p);
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(Error::Io(format!(
            "{}: no model .gguf file",
            path.display()
        ))),
        n => Err(Error::Io(format!(
            "{}: {n} model .gguf files, expected one",
            path.display()
        ))),
    }
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

fn quant(msg: &str) -> Error {
    Error::InvalidQuant(format!("muse-glimmer: {msg}"))
}
