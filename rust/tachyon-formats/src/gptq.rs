//! GPTQ checkpoint planner.
//!
//! A GPTQ linear stores `qweight` (`[in_features, out_features / pack]`, `I32`),
//! `qzeros` (`[in_features / group, out_features / pack]`, `I32`) and `scales`
//! (`[in_features / group, out_features]`, `F16`/`F32`), plus an optional
//! act-order `g_idx` (`[in_features]`, `I32`) and `bias`.
//!
//! The target is MLX affine: weight `[out_features, in_features * bits / 32]`
//! (`U32`, transposed), scales and biases `[out_features, groups]` (`F16`).
//! When `g_idx` is present it is read (it is layout metadata, not a weight) and
//! must be sorted with each group holding exactly `group_size` rows, which is
//! what makes the repack bit-exact.

use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::layout::{
    check_bits, check_group, check_group_divisible, expect_dtype, expect_rank, expect_shape,
    float_target, group_by_suffix, module_tensor, mul, read_i32s, require,
};
use crate::repack::{
    EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, QuantTarget, RepackPlan,
    TargetDtype, TargetSpec,
};
use crate::safetensors::{SafeTensors, StDtype};

/// GPTQ quantization parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptqConfig {
    pub bits: u8,
    pub group_size: u32,
    pub desc_act: bool,
    pub sym: bool,
}

impl Default for GptqConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 128,
            desc_act: false,
            sym: true,
        }
    }
}

impl GptqConfig {
    /// Parse `config.json` or `quantize_config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_raw(&RawQuantConfig::parse(bytes)?)
    }

    pub(crate) fn from_raw(raw: &RawQuantConfig) -> Result<Self, FormatError> {
        if let Some(method) = &raw.quant_method {
            if method != "gptq" {
                return Err(FormatError::ConfigMismatch {
                    field: "quant_method",
                    expected: "gptq".to_owned(),
                    found: method.clone(),
                });
            }
        }
        let bits = raw.integer_bits("bits")?.unwrap_or(4);
        check_bits(bits)?;
        let group_size = raw.group_size_u32()?.unwrap_or(128);
        check_group(group_size)?;
        Ok(Self {
            bits,
            group_size,
            desc_act: raw.desc_act.unwrap_or(false),
            sym: raw.sym.unwrap_or(true),
        })
    }
}

/// Build a repack plan for a GPTQ checkpoint.
pub fn plan(st: &SafeTensors<'_>, config: &GptqConfig) -> Result<RepackPlan, FormatError> {
    check_bits(config.bits)?;
    check_group(config.group_size)?;
    let pack = 32 / u64::from(config.bits);
    let modules = group_by_suffix(st, &["qweight", "qzeros", "scales", "g_idx", "bias"]);
    let mut plans = Vec::new();

    for (module, roles) in modules {
        let Some(weight_name) = roles.get("qweight") else {
            continue;
        };
        let qweight = require(st, module, "qweight", &roles)?;
        let qzeros = require(st, module, "qzeros", &roles)?;
        let scales = require(st, module, "scales", &roles)?;

        expect_rank(qweight, 2)?;
        expect_dtype(qweight, &[StDtype::I32], "I32")?;
        expect_rank(qzeros, 2)?;
        expect_dtype(qzeros, &[StDtype::I32], "I32")?;
        expect_rank(scales, 2)?;
        expect_dtype(scales, &[StDtype::F16, StDtype::F32], "F16 or F32")?;

        let in_features = qweight.shape()[0];
        let packed_columns = qweight.shape()[1];
        let out_features = scales.shape()[1];
        if in_features == 0 || packed_columns == 0 || out_features == 0 {
            return Err(FormatError::PlanInvalid {
                what: "GPTQ tensor has a zero dimension",
            });
        }
        if out_features % pack != 0 || packed_columns != out_features / pack {
            return Err(FormatError::BitsIncompatible {
                module: module.to_owned(),
                bits: config.bits,
                in_features,
                packed_columns,
            });
        }
        check_group_divisible(module, in_features, config.group_size)?;
        let groups = in_features / u64::from(config.group_size);

        expect_shape(qzeros, &[groups, packed_columns])?;
        expect_shape(scales, &[groups, out_features])?;

        let mut row_order = None;
        if let Some(g_idx_name) = roles.get("g_idx") {
            let g_idx = st
                .tensor(g_idx_name)
                .ok_or_else(|| FormatError::MissingTensor {
                    module: module.to_owned(),
                    role: "g_idx",
                })?;
            expect_rank(g_idx, 1)?;
            expect_shape(g_idx, &[in_features])?;
            let values = read_i32s(st, g_idx)?;
            row_order = Some(group_row_order(module, &values, groups, config.group_size)?);
        } else if config.desc_act {
            return Err(FormatError::ConfigMissing { field: "g_idx" });
        }
        let weight_permutation = match &row_order {
            Some(order)
                if order
                    .iter()
                    .enumerate()
                    .all(|(at, &row)| row as usize == at) =>
            {
                Permutation::Transpose2d
            }
            Some(order) => Permutation::TransposeGather {
                indices: order.clone(),
            },
            None => Permutation::Transpose2d,
        };

        let weight_elements = mul(in_features, out_features, "GPTQ weight elements")?;
        let group_elements = mul(groups, out_features, "GPTQ group elements")?;
        let packed_width = mul(in_features, u64::from(config.bits), "GPTQ packed width")? / 32;

        let mut entries = Vec::with_capacity(4);
        entries.push(PlanEntry {
            source: weight_name.to_string(),
            role: EntryRole::Weight,
            source_dtype: qweight.dtype(),
            source_shape: qweight.shape().to_vec(),
            source_bytes: qweight.n_bytes(),
            logical_shape: vec![in_features, out_features],
            logical_elements: weight_elements,
            target_name: module_tensor(module, "weight"),
            target: TargetSpec {
                dtype: TargetDtype::U32,
                shape: vec![out_features, packed_width],
                bits_per_element: config.bits,
            },
            permutation: weight_permutation,
        });
        entries.push(PlanEntry {
            source: scales.name().to_owned(),
            role: EntryRole::Scales,
            source_dtype: scales.dtype(),
            source_shape: scales.shape().to_vec(),
            source_bytes: scales.n_bytes(),
            logical_shape: vec![groups, out_features],
            logical_elements: group_elements,
            target_name: module_tensor(module, "scales"),
            target: TargetSpec {
                dtype: float_target(scales.dtype()),
                shape: vec![out_features, groups],
                bits_per_element: float_target(scales.dtype()).bit_width(),
            },
            permutation: Permutation::Transpose2d,
        });
        entries.push(PlanEntry {
            source: qzeros.name().to_owned(),
            role: EntryRole::ZeroPoints,
            source_dtype: qzeros.dtype(),
            source_shape: qzeros.shape().to_vec(),
            source_bytes: qzeros.n_bytes(),
            logical_shape: vec![groups, out_features],
            logical_elements: group_elements,
            target_name: module_tensor(module, "biases"),
            target: TargetSpec {
                dtype: float_target(scales.dtype()),
                shape: vec![out_features, groups],
                bits_per_element: float_target(scales.dtype()).bit_width(),
            },
            permutation: Permutation::Transpose2d,
        });
        if let Some(g_idx) = roles.get("g_idx") {
            let tensor = st.tensor(g_idx).ok_or_else(|| FormatError::MissingTensor {
                module: module.to_owned(),
                role: "g_idx",
            })?;
            entries.push(carried_entry(
                tensor,
                EntryRole::GroupIndex,
                module_tensor(module, "g_idx"),
                TargetDtype::U32,
                vec![in_features],
                32,
            ));
        }
        if let Some(bias) = roles.get("bias") {
            let tensor = st.tensor(bias).ok_or_else(|| FormatError::MissingTensor {
                module: module.to_owned(),
                role: "bias",
            })?;
            expect_rank(tensor, 1)?;
            expect_shape(tensor, &[out_features])?;
            expect_dtype(tensor, &[StDtype::F16, StDtype::F32], "F16 or F32")?;
            entries.push(carried_entry(
                tensor,
                EntryRole::Bias,
                module_tensor(module, "bias"),
                float_target(tensor.dtype()),
                vec![out_features],
                float_target(tensor.dtype()).bit_width(),
            ));
        }

        plans.push(ModulePlan {
            name: module.to_owned(),
            in_features,
            out_features,
            group_size: config.group_size,
            bits: config.bits,
            mode: PlanMode::ExactRepack(QuantTarget::Affine {
                group: config.group_size,
                bits: config.bits,
            }),
            entries,
        });
    }

    if plans.is_empty() {
        return Err(FormatError::UnknownFormat);
    }
    RepackPlan::new(Format::Gptq, plans, None)
}

/// Source tensor carried into the target under a new dtype.
pub(crate) fn carried_entry(
    tensor: &crate::safetensors::StTensor<'_>,
    role: EntryRole,
    target_name: String,
    target_dtype: TargetDtype,
    shape: Vec<u64>,
    bits_per_element: u8,
) -> PlanEntry {
    PlanEntry {
        source: tensor.name().to_owned(),
        role,
        source_dtype: tensor.dtype(),
        source_shape: tensor.shape().to_vec(),
        source_bytes: tensor.n_bytes(),
        logical_shape: shape.clone(),
        logical_elements: shape
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .unwrap_or(0),
        target_name,
        target: TargetSpec {
            dtype: target_dtype,
            shape,
            bits_per_element,
        },
        permutation: Permutation::Identity,
    }
}

/// Validate `g_idx` and return the stable row order that groups equal indices.
fn group_row_order(
    module: &str,
    values: &[i32],
    groups: u64,
    group_size: u32,
) -> Result<Vec<u32>, FormatError> {
    let mut counts = vec![
        0u64;
        usize::try_from(groups).map_err(|_| FormatError::Overflow {
            what: "group count",
        })?
    ];
    for &value in values {
        if value < 0 || value as u64 >= groups {
            return Err(FormatError::GroupIndexInvalid {
                module: module.to_owned(),
                index: i64::from(value),
                groups,
            });
        }
        counts[value as usize] += 1;
    }
    for (group, &count) in counts.iter().enumerate() {
        if count != u64::from(group_size) {
            return Err(FormatError::GroupCountMismatch {
                module: module.to_owned(),
                group: group as u64,
                expected: u64::from(group_size),
                found: count,
            });
        }
    }
    let mut order: Vec<u32> = (0..values.len() as u32).collect();
    order.sort_by_key(|&row| values[row as usize]);
    Ok(order)
}
