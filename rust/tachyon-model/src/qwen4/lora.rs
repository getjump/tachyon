//! PEFT LoRA adapters for Qwen4, merged into the quantized weights at load.
//!
//! The adapter is the PEFT 0.22 / Unsloth layout for Qwen4-35B-A3B:
//!
//! - 2-D LoRA pairs for the full-attention projections
//!   (`self_attn.{q,k,v,o}_proj`) and the shared expert
//!   (`mlp.shared_expert.{gate,up,down}_proj`);
//! - fused 3-D expert LoRA for `mlp.experts.gate_up_proj` and
//!   `mlp.experts.down_proj`, stored as `lora_A [E*r, in]` (grouped by
//!   expert) and `lora_B [out, E*r]` (rank-major by default, or grouped by
//!   expert).
//!
//! Every tensor is streamed out of the mmapped `adapter_model.safetensors` on
//! demand. [`super::weights::Loader::linear`] dequantizes the base weight,
//! adds the per-module delta `B @ A * scale`, and requantizes with the
//! checkpoint's own quant spec. The graph therefore stays unchanged: all
//! fused and MoE kernels see a normal quantized weight.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use safetensors::tensor::{Dtype as StDtype, SafeTensors};
use serde_json::Value;
use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::weights::reshape;

pub type R<T> = Result<T, Error>;

/// Environment variable naming an adapter directory when `--lora` is absent.
pub const LORA_ENV: &str = "TACHYON_LORA";

/// Experts per chunk while building a fused expert delta: bounds the
/// transient f32 size of the batched `B @ A` product.
const EXPERT_CHUNK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLayout {
    /// `lora_B` columns are `[rank, expert]`: reshape `[out, r, E]`, then
    /// permute to `[E, out, r]`.
    RankMajor,
    /// `lora_B` columns are `[expert, rank]`: reshape `[out, E, r]`, then
    /// permute to `[E, out, r]`.
    GroupedByExpert,
}

impl ExpertLayout {
    fn parse(raw: &str, what: &str) -> R<Self> {
        match raw {
            "rank_major" => Ok(Self::RankMajor),
            "grouped_by_expert" => Ok(Self::GroupedByExpert),
            other => Err(Error::InvalidConfig(format!(
                "lora: unsupported {what} {other:?} (expected rank_major or grouped_by_expert)"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateUpPart {
    Gate,
    Up,
}

#[derive(Debug)]
enum ModuleSource {
    Linear {
        a: String,
        b: String,
    },
    ExpertGateUp {
        a: String,
        b: String,
        part: GateUpPart,
        layout: ExpertLayout,
        num_experts: usize,
    },
    ExpertDown {
        a: String,
        b: String,
        layout: ExpertLayout,
        num_experts: usize,
    },
}

#[derive(Clone, Debug)]
struct StoredTensor {
    dtype: StDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// One opened adapter directory: config, mmapped tensors, module map.
#[derive(Debug)]
pub struct Lora {
    dir: std::path::PathBuf,
    rank: usize,
    scale: f32,
    mmap: Mmap,
    tensors: BTreeMap<String, StoredTensor>,
    modules: BTreeMap<String, ModuleSource>,
}

impl Lora {
    /// Open `dir` and validate `adapter_config.json` and
    /// `adapter_model.safetensors` against the Qwen4 layout. `expected_experts`
    /// is the checkpoint's expert count (`cfg.n_experts`), used when the
    /// adapter does not record `num_experts` itself.
    pub fn open(dir: impl AsRef<Path>, expected_experts: usize) -> R<Self> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("adapter_config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path).map_err(|e| {
            Error::InvalidConfig(format!("lora {}: adapter_config.json: {e}", dir.display()))
        })?;
        let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| {
            Error::InvalidConfig(format!("lora {}: adapter_config.json: {e}", dir.display()))
        })?;
        let (rank, scale) = parse_config(&cfg, dir)?;

        let model_path = dir.join("adapter_model.safetensors");
        let file = File::open(&model_path).map_err(|e| {
            Error::InvalidConfig(format!(
                "lora {}: adapter_model.safetensors: {e}",
                dir.display()
            ))
        })?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            Error::Io(format!(
                "lora {}: map adapter_model.safetensors: {e}",
                dir.display()
            ))
        })?;
        let (header_len, metadata) = SafeTensors::read_metadata(&mmap[..]).map_err(|e| {
            Error::InvalidConfig(format!(
                "lora {}: adapter_model.safetensors: {e}",
                dir.display()
            ))
        })?;
        let data_start = 8 + header_len;
        let mut tensors = BTreeMap::new();
        for (name, info) in metadata.tensors() {
            let start = data_start
                .checked_add(info.data_offsets.0)
                .ok_or_else(|| Error::InvalidConfig(format!("lora: {name}: offset overflow")))?;
            let end = data_start
                .checked_add(info.data_offsets.1)
                .ok_or_else(|| Error::InvalidConfig(format!("lora: {name}: offset overflow")))?;
            if end > mmap.len() || start > end {
                return Err(Error::InvalidConfig(format!(
                    "lora: {name}: byte range {start}..{end} outside {} bytes",
                    mmap.len()
                )));
            }
            if info.dtype != StDtype::F32 {
                return Err(Error::InvalidConfig(format!(
                    "lora: {name} has dtype {:?}, expected F32",
                    info.dtype
                )));
            }
            tensors.insert(
                name.clone(),
                StoredTensor {
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    start,
                    end,
                },
            );
        }

        let layout_cfg = parse_unsloth_config(&cfg, expected_experts)?;
        let modules = build_modules(&tensors, rank, &layout_cfg, expected_experts)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            rank,
            scale,
            mmap,
            tensors,
            modules,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Number of quantized base modules this adapter changes.
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Whether the adapter has a delta for the tachyon linear `name`
    /// (`model.layers.N.self_attn.q_proj`, `model.layers.N.mlp.shared_expert.gate_proj`,
    /// `model.layers.N.mlp.switch_mlp.gate_proj`, ...).
    pub fn has(&self, name: &str) -> bool {
        self.modules.contains_key(name)
    }

    /// The delta `B @ A * scale` for `name`, in `dtype` (the base weight's
    /// dequantized dtype), or `None` when the adapter does not target it.
    pub fn delta(&self, name: &str, dtype: DType) -> R<Option<MlxArray>> {
        let Some(source) = self.modules.get(name) else {
            return Ok(None);
        };
        let delta = match source {
            ModuleSource::Linear { a, b } => {
                let a = self.tensor_f32(a)?;
                let b = self.tensor_f32(b)?;
                let d = b.matmul(&a)?.multiply_scalar(self.scale)?;
                cast_eval(d, dtype)?
            }
            ModuleSource::ExpertGateUp {
                a,
                b,
                part,
                layout,
                num_experts,
            } => {
                let a = self.tensor_f32(a)?;
                let b = self.tensor_f32(b)?;
                let (rows, cols) = (b.shape()[0], b.shape()[1]);
                if rows % 2 != 0 {
                    return Err(Error::InvalidConfig(format!(
                        "lora: {name}: gate_up lora_B has {rows} output rows, expected 2*I"
                    )));
                }
                let half = rows / 2;
                let (lo, hi) = match part {
                    GateUpPart::Gate => (0, half),
                    GateUpPart::Up => (half, rows),
                };
                let b_part = b
                    .slice(&[lo as i32, 0], &[hi as i32, cols as i32], &[1, 1])?
                    .contiguous()?;
                self.expert_delta(&a, &b_part, *layout, *num_experts, hi - lo, dtype)?
            }
            ModuleSource::ExpertDown {
                a,
                b,
                layout,
                num_experts,
            } => {
                let a = self.tensor_f32(a)?;
                let b = self.tensor_f32(b)?;
                let out = b.shape()[0];
                self.expert_delta(&a, &b, *layout, *num_experts, out, dtype)?
            }
        };
        Ok(Some(delta))
    }

    /// `B [out, E*r] @ A [E*r, in]` per expert, in chunks of experts so the
    /// f32 transient stays bounded.
    fn expert_delta(
        &self,
        a: &MlxArray,
        b: &MlxArray,
        layout: ExpertLayout,
        num_experts: usize,
        out_dim: usize,
        dtype: DType,
    ) -> R<MlxArray> {
        let rank = self.rank;
        let in_dim = a.shape()[1];
        let a3 = reshape(a, &[num_experts, rank, in_dim])?;
        let b3 = match layout {
            ExpertLayout::RankMajor => {
                reshape(b, &[out_dim, rank, num_experts])?.transpose(&[2, 0, 1])?
            }
            ExpertLayout::GroupedByExpert => {
                reshape(b, &[out_dim, num_experts, rank])?.transpose(&[1, 0, 2])?
            }
        };
        let chunk = EXPERT_CHUNK.min(num_experts).max(1);
        let mut parts = Vec::with_capacity(num_experts.div_ceil(chunk));
        for e0 in (0..num_experts).step_by(chunk) {
            let e1 = (e0 + chunk).min(num_experts);
            let a_e = a3.slice(
                &[e0 as i32, 0, 0],
                &[e1 as i32, rank as i32, in_dim as i32],
                &[1, 1, 1],
            )?;
            let b_e = b3.slice(
                &[e0 as i32, 0, 0],
                &[e1 as i32, out_dim as i32, rank as i32],
                &[1, 1, 1],
            )?;
            let d = b_e.matmul(&a_e)?.multiply_scalar(self.scale)?;
            parts.push(cast_eval(d, dtype)?);
        }
        let refs: Vec<&MlxArray> = parts.iter().collect();
        tachyon_mlx::concatenate(&refs, 0)
    }

    fn tensor_f32(&self, name: &str) -> R<MlxArray> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("lora: missing tensor {name}")))?;
        if info.dtype != StDtype::F32 {
            return Err(Error::InvalidConfig(format!(
                "lora: {name} has dtype {:?}, expected F32",
                info.dtype
            )));
        }
        let bytes = self
            .mmap
            .get(info.start..info.end)
            .ok_or_else(|| Error::InvalidConfig(format!("lora: {name}: bytes outside mapping")))?;
        MlxArray::from_bytes(&info.shape, DType::F32, bytes)
    }
}

fn cast_eval(array: MlxArray, dtype: DType) -> R<MlxArray> {
    let out = if dtype == DType::F32 {
        array
    } else {
        array.astype(dtype)?
    };
    out.eval()?;
    Ok(out)
}

fn parse_config(cfg: &Value, dir: &Path) -> R<(usize, f32)> {
    let ctx = |msg: String| Error::InvalidConfig(format!("lora {}: {msg}", dir.display()));
    if let Some(kind) = cfg.get("peft_type").and_then(Value::as_str)
        && !kind.eq_ignore_ascii_case("LORA")
    {
        return Err(ctx(format!(
            "unsupported peft_type {kind:?} (only LORA adapters)"
        )));
    }
    let truthy = |key: &str| cfg.get(key).and_then(Value::as_bool).unwrap_or(false);
    if truthy("use_dora") {
        return Err(ctx("DoRA adapters are not supported".into()));
    }
    if truthy("fan_in_fan_out") {
        return Err(ctx("fan_in_fan_out adapters are not supported".into()));
    }
    if truthy("lora_bias") {
        return Err(ctx("lora_bias adapters are not supported".into()));
    }
    if let Some(bias) = cfg.get("bias").and_then(Value::as_str)
        && bias != "none"
    {
        return Err(ctx(format!("bias {bias:?} adapters are not supported")));
    }
    for key in ["rank_pattern", "alpha_pattern"] {
        if cfg
            .get(key)
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty())
        {
            return Err(ctx(format!("{key} is not supported")));
        }
    }
    if cfg
        .get("modules_to_save")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        return Err(ctx("modules_to_save is not supported".into()));
    }
    let rank = cfg
        .get("r")
        .and_then(Value::as_u64)
        .ok_or_else(|| ctx("missing integer r".into()))? as usize;
    if rank == 0 {
        return Err(ctx("r must be positive".into()));
    }
    let alpha = cfg
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .unwrap_or(rank as f64) as f32;
    let scale = if truthy("use_rslora") {
        alpha / (rank as f32).sqrt()
    } else {
        alpha / rank as f32
    };
    Ok((rank, scale))
}

struct LayoutConfig {
    gate_up: (ExpertLayout, usize),
    down: (ExpertLayout, usize),
}

fn parse_unsloth_config(cfg: &Value, expected_experts: usize) -> R<LayoutConfig> {
    let root = cfg
        .get("unsloth_fused_expert_lora")
        .and_then(Value::as_object);
    let default_layout = root
        .and_then(|m| m.get("lora_B_layout"))
        .and_then(Value::as_str)
        .unwrap_or("rank_major");
    if let Some(a) = root
        .and_then(|m| m.get("lora_A_layout"))
        .and_then(Value::as_str)
        && a != "grouped_by_expert"
    {
        return Err(Error::InvalidConfig(format!(
            "lora: unsupported lora_A_layout {a:?} (expected grouped_by_expert)"
        )));
    }
    let top_experts = root
        .and_then(|m| m.get("num_experts"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let params = root
        .and_then(|m| m.get("parameters"))
        .and_then(Value::as_object);
    let resolve = |param: &str| -> R<(ExpertLayout, usize)> {
        let entry = params.and_then(|m| {
            m.iter()
                .find(|(k, _)| k.as_str() == param || k.ends_with(&format!(".{param}")))
                .map(|(_, v)| v)
        });
        if let Some(a) = entry
            .and_then(|v| v.get("lora_A_layout"))
            .and_then(Value::as_str)
            && a != "grouped_by_expert"
        {
            return Err(Error::InvalidConfig(format!(
                "lora: unsupported lora_A_layout {a:?} for {param} (expected grouped_by_expert)"
            )));
        }
        let layout = entry
            .and_then(|v| v.get("lora_B_layout"))
            .and_then(Value::as_str)
            .unwrap_or(default_layout);
        let layout = ExpertLayout::parse(layout, &format!("lora_B_layout for {param}"))?;
        let experts = entry
            .and_then(|v| v.get("num_experts"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .or(top_experts)
            .unwrap_or(expected_experts);
        if experts == 0 {
            return Err(Error::InvalidConfig(format!(
                "lora: num_experts for {param} must be positive"
            )));
        }
        if expected_experts > 0 && experts != expected_experts {
            return Err(Error::InvalidConfig(format!(
                "lora: {param} num_experts {experts} does not match the checkpoint's {expected_experts}"
            )));
        }
        Ok((layout, experts))
    };
    Ok(LayoutConfig {
        gate_up: resolve("gate_up_proj")?,
        down: resolve("down_proj")?,
    })
}

fn build_modules(
    tensors: &BTreeMap<String, StoredTensor>,
    rank: usize,
    layouts: &LayoutConfig,
    expected_experts: usize,
) -> R<BTreeMap<String, ModuleSource>> {
    // Adapter module base name -> (A tensor, B tensor).
    let mut pairs: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    for key in tensors.keys() {
        let (base, side) = parse_adapter_key(key)?;
        let entry = pairs.entry(base).or_default();
        if side {
            entry.1 = Some(key.clone());
        } else {
            entry.0 = Some(key.clone());
        }
    }

    let mut modules = BTreeMap::new();
    for (base, (a, b)) in pairs {
        let (a, b) = match (a, b) {
            (Some(a), Some(b)) => (a, b),
            (a, _b) => {
                return Err(Error::InvalidConfig(format!(
                    "lora: module {base}: missing {} tensor",
                    if a.is_none() { "lora_A" } else { "lora_B" }
                )));
            }
        };
        let a_shape = &tensors[&a].shape;
        let b_shape = &tensors[&b].shape;
        let is_expert = base.ends_with(".mlp.experts.base_layer")
            || base.ends_with(".mlp.experts")
            || base.ends_with(".mlp.experts.gate_up_proj")
            || base.ends_with(".mlp.experts.down_proj");
        if !is_expert {
            check_linear_shapes(&base, &a, a_shape, &b, b_shape, rank)?;
            modules.insert(base, ModuleSource::Linear { a, b });
            continue;
        }
        let (layer, kind) = if let Some(prefix) = base
            .strip_suffix(".mlp.experts.base_layer")
            .or_else(|| base.strip_suffix(".mlp.experts.gate_up_proj"))
        {
            (prefix, "gate_up")
        } else if let Some(prefix) = base
            .strip_suffix(".mlp.experts")
            .or_else(|| base.strip_suffix(".mlp.experts.down_proj"))
        {
            (prefix, "down")
        } else {
            unreachable!("is_expert matched")
        };
        let (layout, num_experts) = match kind {
            "gate_up" => layouts.gate_up,
            _ => layouts.down,
        };
        if expected_experts > 0 && num_experts != expected_experts {
            return Err(Error::InvalidConfig(format!(
                "lora: {base}: num_experts {num_experts} does not match the checkpoint's {expected_experts}"
            )));
        }
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(Error::InvalidConfig(format!(
                "lora: {base}: expert lora_A {a_shape:?} and lora_B {b_shape:?} must be 2-D"
            )));
        }
        let total_rank = num_experts * rank;
        if a_shape[0] != total_rank {
            return Err(Error::InvalidConfig(format!(
                "lora: {a}: lora_A has {} rows, expected E*r = {num_experts}*{rank} = {total_rank}",
                a_shape[0]
            )));
        }
        if b_shape[1] != total_rank {
            return Err(Error::InvalidConfig(format!(
                "lora: {b}: lora_B has {} columns, expected E*r = {num_experts}*{rank} = {total_rank}",
                b_shape[1]
            )));
        }
        let switch = format!("{layer}.mlp.switch_mlp");
        match kind {
            "gate_up" => {
                if b_shape[0] % 2 != 0 {
                    return Err(Error::InvalidConfig(format!(
                        "lora: {b}: gate_up lora_B has {} output rows, expected 2*I",
                        b_shape[0]
                    )));
                }
                for (part, suffix) in [(GateUpPart::Gate, "gate_proj"), (GateUpPart::Up, "up_proj")]
                {
                    modules.insert(
                        format!("{switch}.{suffix}"),
                        ModuleSource::ExpertGateUp {
                            a: a.clone(),
                            b: b.clone(),
                            part,
                            layout,
                            num_experts,
                        },
                    );
                }
            }
            _ => {
                modules.insert(
                    format!("{switch}.down_proj"),
                    ModuleSource::ExpertDown {
                        a,
                        b,
                        layout,
                        num_experts,
                    },
                );
            }
        }
    }
    if modules.is_empty() {
        return Err(Error::InvalidConfig(
            "lora: adapter_model.safetensors has no supported LoRA tensors".into(),
        ));
    }
    Ok(modules)
}

fn check_linear_shapes(
    base: &str,
    a: &str,
    a_shape: &[usize],
    b: &str,
    b_shape: &[usize],
    rank: usize,
) -> R<()> {
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(Error::InvalidConfig(format!(
            "lora: {base}: lora_A {a_shape:?} and lora_B {b_shape:?} must be 2-D"
        )));
    }
    if a_shape[0] != rank || b_shape[1] != rank {
        return Err(Error::InvalidConfig(format!(
            "lora: {base}: shapes {a_shape:?} ({a}) and {b_shape:?} ({b}) do not have rank {rank} \
             (expected lora_A [r, in], lora_B [out, r])"
        )));
    }
    Ok(())
}

/// `(module base name, is_lora_B)` for one adapter tensor key, after
/// normalizing the PEFT / checkpoint prefixes and rejecting unknown keys.
fn parse_adapter_key(key: &str) -> R<(String, bool)> {
    let rest = key.strip_prefix("base_model.model.").unwrap_or(key);
    let rest = if let Some(r) = rest.strip_prefix("model.language_model.") {
        format!("model.{r}")
    } else if let Some(r) = rest.strip_prefix("language_model.") {
        format!("model.{r}")
    } else {
        rest.to_string()
    };
    let (base, is_b) = if let Some(base) = rest
        .strip_suffix(".lora_A.weight")
        .or_else(|| rest.strip_suffix(".lora_A.default.weight"))
    {
        (base, false)
    } else if let Some(base) = rest
        .strip_suffix(".lora_B.weight")
        .or_else(|| rest.strip_suffix(".lora_B.default.weight"))
    {
        (base, true)
    } else {
        return Err(Error::InvalidConfig(format!(
            "lora: unsupported adapter tensor {key:?} (expected .lora_A.weight or .lora_B.weight)"
        )));
    };
    let supported = (base.starts_with("model.layers.")
        && (base.ends_with(".self_attn.q_proj")
            || base.ends_with(".self_attn.k_proj")
            || base.ends_with(".self_attn.v_proj")
            || base.ends_with(".self_attn.o_proj")
            || base.ends_with(".mlp.shared_expert.gate_proj")
            || base.ends_with(".mlp.shared_expert.up_proj")
            || base.ends_with(".mlp.shared_expert.down_proj")
            || base.ends_with(".mlp.experts.base_layer")
            || base.ends_with(".mlp.experts")
            || base.ends_with(".mlp.experts.gate_up_proj")
            || base.ends_with(".mlp.experts.down_proj")))
        || base.starts_with("lm_head");
    if !supported {
        return Err(Error::InvalidConfig(format!(
            "lora: unsupported adapter tensor {key:?}: module {base:?} is not a supported Qwen4 LoRA target"
        )));
    }
    Ok((base.to_string(), is_b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tachyon-lora-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_adapter(dir: &Path, config: &str, tensors: Vec<(&str, Vec<usize>, Vec<f32>)>) {
        std::fs::write(dir.join("adapter_config.json"), config).unwrap();
        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .map(|(name, shape, values)| {
                let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                (name.to_string(), shape, bytes)
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape, bytes)| {
                (
                    name.clone(),
                    TensorView::new(StDtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let bytes = serialize(views, None).unwrap();
        std::fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
    }

    fn config(r: usize, alpha: f32, experts: usize) -> String {
        format!(
            r#"{{"peft_type":"LORA","r":{r},"lora_alpha":{alpha},
                "target_modules":"q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj",
                "target_parameters":["mlp.experts.gate_up_proj","mlp.experts.down_proj"],
                "unsloth_fused_expert_lora":{{"lora_A_layout":"grouped_by_expert",
                "lora_B_layout":"rank_major","num_experts":{experts}}}}}"#
        )
    }

    /// A synthetic rank-2, 2-expert adapter: verify the 2-D pair, the
    /// gate/up split, rank-major expert pairing and grouped-by-expert layout.
    #[test]
    fn delta_mapping_and_shapes() {
        let dir = temp_dir("mapping");
        let r = 2;
        let e = 2;
        let hidden = 4;
        let inter = 3;
        let out = 5;
        // Linear q_proj: A [r, in=4], B [out=5, r].
        let qa: Vec<f32> = (0..r * hidden).map(|i| (i + 1) as f32).collect();
        let qb: Vec<f32> = (0..out * r).map(|i| (i + 10) as f32).collect();
        // Expert gate_up: A [E*r, hidden], B [2I=6, E*r].
        // Put one distinct value per (expert, rank) so a layout swap changes
        // the result: B rows [0..I] are gate, [I..2I] are up.
        let ea: Vec<f32> = (0..e * r * hidden).map(|i| (i + 1) as f32 * 0.1).collect();
        let mut eb = vec![0.0f32; 2 * inter * e * r];
        for row in 0..2 * inter {
            for rank in 0..r {
                for expert in 0..e {
                    let col = rank * e + expert; // rank_major
                    eb[row * e * r + col] = (row * 100 + rank * 10 + expert + 1) as f32;
                }
            }
        }
        // Down: A [E*r, I], B [hidden, E*r] rank_major.
        let da: Vec<f32> = (0..e * r * inter).map(|i| (i + 3) as f32 * 0.2).collect();
        let db: Vec<f32> = (0..hidden * e * r)
            .map(|i| (i % 7 + 1) as f32 * 0.5)
            .collect();
        write_adapter(
            &dir,
            &config(r, r as f32, e),
            vec![
                (
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![r, hidden],
                    qa.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![out, r],
                    qb.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight",
                    vec![e * r, hidden],
                    ea.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight",
                    vec![2 * inter, e * r],
                    eb.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight",
                    vec![e * r, inter],
                    da.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight",
                    vec![hidden, e * r],
                    db.clone(),
                ),
            ],
        );
        let lora = Lora::open(&dir, e).unwrap();
        assert_eq!(lora.rank(), r);
        assert!((lora.scale() - 1.0).abs() < 1e-6);
        assert_eq!(lora.len(), 4, "q_proj + gate_proj + up_proj + down_proj");

        // 2-D linear delta.
        let q = lora
            .delta("model.layers.0.self_attn.q_proj", DType::F32)
            .unwrap()
            .unwrap();
        assert_eq!(q.shape(), vec![out, hidden]);
        let qv = q.to_vec_f32().unwrap();
        for row in 0..out {
            for col in 0..hidden {
                let want: f32 = (0..r).map(|k| qb[row * r + k] * qa[k * hidden + col]).sum();
                assert!((qv[row * hidden + col] - want).abs() < 1e-4);
            }
        }

        // Expert gate/up split and rank-major pairing.
        for (name, is_gate) in [
            ("model.layers.0.mlp.switch_mlp.gate_proj", true),
            ("model.layers.0.mlp.switch_mlp.up_proj", false),
        ] {
            let d = lora.delta(name, DType::F32).unwrap().unwrap();
            assert_eq!(d.shape(), vec![e, inter, hidden]);
            let dv = d.to_vec_f32().unwrap();
            for expert in 0..e {
                for row in 0..inter {
                    let b_row = if is_gate { row } else { inter + row };
                    for col in 0..hidden {
                        let want: f32 = (0..r)
                            .map(|k| {
                                let b = eb[b_row * e * r + k * e + expert];
                                let a = ea[(expert * r + k) * hidden + col];
                                b * a
                            })
                            .sum();
                        let got = dv[(expert * inter + row) * hidden + col];
                        assert!(
                            (got - want).abs() < 1e-3,
                            "{name} expert {expert} row {row} col {col}: {got} != {want}"
                        );
                    }
                }
            }
        }

        // Expert down pairing.
        let d = lora
            .delta("model.layers.0.mlp.switch_mlp.down_proj", DType::F32)
            .unwrap()
            .unwrap();
        assert_eq!(d.shape(), vec![e, hidden, inter]);
        let dv = d.to_vec_f32().unwrap();
        for expert in 0..e {
            for row in 0..hidden {
                for col in 0..inter {
                    let want: f32 = (0..r)
                        .map(|k| {
                            let b = db[row * e * r + k * e + expert];
                            let a = da[(expert * r + k) * inter + col];
                            b * a
                        })
                        .sum();
                    let got = dv[(expert * hidden + row) * inter + col];
                    assert!((got - want).abs() < 1e-3);
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn grouped_by_expert_layout_and_scale() {
        let dir = temp_dir("grouped");
        let r = 2;
        let e = 2;
        let hidden = 2;
        let inter = 2;
        let config = r#"{"peft_type":"LORA","r":2,"lora_alpha":4,
            "unsloth_fused_expert_lora":{"lora_A_layout":"grouped_by_expert",
            "lora_B_layout":"grouped_by_expert","num_experts":2}}"#;
        let ea: Vec<f32> = (0..e * r * hidden).map(|i| (i + 1) as f32).collect();
        let mut eb = vec![0.0f32; 2 * inter * e * r];
        for row in 0..2 * inter {
            for expert in 0..e {
                for rank in 0..r {
                    let col = expert * r + rank; // grouped_by_expert
                    eb[row * e * r + col] = (row * 10 + expert * 2 + rank + 1) as f32;
                }
            }
        }
        write_adapter(
            &dir,
            config,
            vec![
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight",
                    vec![e * r, hidden],
                    ea.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight",
                    vec![2 * inter, e * r],
                    eb.clone(),
                ),
            ],
        );
        let lora = Lora::open(&dir, e).unwrap();
        assert_eq!(lora.scale(), 2.0);
        let d = lora
            .delta("model.layers.0.mlp.switch_mlp.up_proj", DType::F32)
            .unwrap()
            .unwrap();
        let dv = d.to_vec_f32().unwrap();
        for expert in 0..e {
            for row in 0..inter {
                let b_row = inter + row;
                for col in 0..hidden {
                    let want: f32 = 2.0
                        * (0..r)
                            .map(|k| {
                                let b = eb[b_row * e * r + expert * r + k];
                                let a = ea[(expert * r + k) * hidden + col];
                                b * a
                            })
                            .sum::<f32>();
                    let got = dv[(expert * inter + row) * hidden + col];
                    assert!((got - want).abs() < 1e-4, "{got} != {want}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loader_linear_merges_adapter_into_bf16_quantized_base() {
        use crate::load::{SanitizeOptions, load_file, sanitize};
        use crate::qwen4::weights::Loader;
        use std::rc::Rc;
        use tachyon_core::QuantSpec;

        let dir = temp_dir("wiring");
        let adapter_dir = dir.join("adapter");
        std::fs::create_dir_all(&adapter_dir).unwrap();
        let (out, input, group) = (64usize, 128usize, 64usize);
        let values: Vec<f32> = (0..out * input)
            .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.5)
            .collect();
        let w = MlxArray::from_f32(&[out, input], &values)
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        let (weight, scales, biases) =
            tachyon_mlx::quantize(&w, group as i32, 4, "affine").unwrap();
        let biases = biases.unwrap();
        let base_values = weight
            .dequantize(&scales, Some(&biases), group as i32, 4, "affine")
            .unwrap()
            .to_vec_f32()
            .unwrap();

        let st = |dtype: &str| match dtype {
            "uint32" => StDtype::U32,
            "bfloat16" => StDtype::BF16,
            other => panic!("unexpected dtype {other}"),
        };
        let mut base_owned: Vec<(String, Vec<usize>, StDtype, Vec<u8>)> = Vec::new();
        for (suffix, array) in [
            ("weight", &weight),
            ("scales", &scales),
            ("biases", &biases),
        ] {
            base_owned.push((
                format!("model.language_model.layers.0.self_attn.q_proj.{suffix}"),
                array.shape(),
                st(&array.dtype()),
                array.to_bytes().unwrap(),
            ));
        }
        let base_views: Vec<(String, TensorView<'_>)> = base_owned
            .iter()
            .map(|(name, shape, dtype, bytes)| {
                (
                    name.clone(),
                    TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let base_bytes = serialize(base_views, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), base_bytes).unwrap();

        // A rank-2, alpha-2 adapter on q_proj (scale 1).
        let r = 2;
        let a: Vec<f32> = (0..r * input).map(|i| (i % 5 + 1) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..out * r).map(|i| (i % 7 + 1) as f32 * 0.01).collect();
        write_adapter(
            &adapter_dir,
            r#"{"peft_type":"LORA","r":2,"lora_alpha":2}"#,
            vec![
                (
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![r, input],
                    a.clone(),
                ),
                (
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![out, r],
                    b.clone(),
                ),
            ],
        );

        let store = load_file(dir.join("model.safetensors")).unwrap();
        let map = sanitize(&store, &SanitizeOptions::default()).unwrap();
        let lora = Lora::open(&adapter_dir, 1).unwrap();
        assert!(!lora.has("model.layers.0.self_attn.k_proj"));
        let loader = Loader::new(&store, &map).with_lora(Some(Rc::new(lora)));
        let spec = QuantSpec::affine_4bit_g64();
        let merged = loader
            .linear("model.layers.0.self_attn.q_proj", &spec)
            .unwrap();
        assert_eq!(merged.weight.shape(), weight.shape());
        assert_eq!(merged.scales.shape(), scales.shape());
        assert_eq!(merged.scales.dtype(), "bfloat16");
        let merged_values = merged
            .weight
            .dequantize(
                &merged.scales,
                merged.biases.as_ref(),
                merged.group_size,
                merged.bits,
                &merged.mode,
            )
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for (group_index, (base, merged)) in base_values
            .chunks(group)
            .zip(merged_values.chunks(group))
            .enumerate()
        {
            let target: Vec<f32> = (0..group)
                .map(|i| {
                    let row = (group_index * group + i) / input;
                    let col = (group_index * group + i) % input;
                    let delta: f32 = (0..r).map(|k| b[row * r + k] * a[k * input + col]).sum();
                    base[i] + delta
                })
                .collect();
            let min = target.iter().copied().fold(f32::INFINITY, f32::min);
            let max = target.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let step = (max - min) / 16.0;
            for i in 0..group {
                assert!(
                    (merged[i] - target[i]).abs() <= step + 0.02,
                    "group {group_index} i {i}: got {}, want {}, step {step}",
                    merged[i],
                    target[i]
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_unsupported_keys_and_features() {
        let dir = temp_dir("reject");
        write_adapter(
            &dir,
            &config(2, 2.0, 2),
            vec![(
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
                vec![2, 2],
                vec![1.0; 4],
            )],
        );
        let err = Lora::open(&dir, 2).unwrap_err().to_string();
        assert!(err.contains("unsupported adapter tensor"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();

        let dir = temp_dir("dora");
        write_adapter(
            &dir,
            r#"{"peft_type":"LORA","r":2,"lora_alpha":2,"use_dora":true}"#,
            vec![(
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                vec![2, 2],
                vec![1.0; 4],
            )],
        );
        let err = Lora::open(&dir, 2).unwrap_err().to_string();
        assert!(err.contains("DoRA"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
