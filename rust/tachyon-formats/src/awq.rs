//! AWQ checkpoint planner.
//!
//! AWQ stores the same `qweight`/`qzeros`/`scales` triple as GPTQ but without
//! act-order `g_idx`. A linear's tensors are `qweight`
//! (`[in_features, out_features / pack]`, `I32`), `qzeros`
//! (`[in_features / group, out_features / pack]`, `I32`) and `scales`
//! (`[in_features / group, out_features]`, `F16`/`F32`), plus optional `bias`.
//!
//! The target is MLX affine with the same transposed layout as GPTQ. The
//! repack is weight-exact for the group sizes AWQ writes (128 by default).

use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::gptq::carried_entry;
use crate::layout::{
    check_bits, check_group, check_group_divisible, expect_dtype, expect_rank, expect_shape,
    float_target, group_by_suffix, module_tensor, mul, require,
};
use crate::repack::{
    EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, QuantTarget, RepackPlan,
    TargetDtype, TargetSpec,
};
use crate::safetensors::{SafeTensors, StDtype};

/// AWQ quantization parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwqConfig {
    pub bits: u8,
    pub group_size: u32,
    /// Whether the checkpoint stores non-symmetric zero points.
    pub zero_point: bool,
}

impl Default for AwqConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 128,
            zero_point: true,
        }
    }
}

impl AwqConfig {
    /// Parse `config.json` or `quantize_config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_raw(&RawQuantConfig::parse(bytes)?)
    }

    pub(crate) fn from_raw(raw: &RawQuantConfig) -> Result<Self, FormatError> {
        if let Some(method) = &raw.quant_method {
            if method != "awq" {
                return Err(FormatError::ConfigMismatch {
                    field: "quant_method",
                    expected: "awq".to_owned(),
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
            zero_point: raw.zero_point.unwrap_or(true),
        })
    }
}

/// Build a repack plan for an AWQ checkpoint.
pub fn plan(st: &SafeTensors<'_>, config: &AwqConfig) -> Result<RepackPlan, FormatError> {
    check_bits(config.bits)?;
    check_group(config.group_size)?;
    let pack = 32 / u64::from(config.bits);
    let modules = group_by_suffix(st, &["qweight", "qzeros", "scales", "bias"]);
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
                what: "AWQ tensor has a zero dimension",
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

        let weight_elements = mul(in_features, out_features, "AWQ weight elements")?;
        let group_elements = mul(groups, out_features, "AWQ group elements")?;
        let packed_width = mul(in_features, u64::from(config.bits), "AWQ packed width")? / 32;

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
            permutation: Permutation::Transpose2d,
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
    RepackPlan::new(Format::Awq, plans, None)
}
