//! EXL2 checkpoint planner.
//!
//! EXL2 stores a linear as `q_weight` (`I16`, `[out, in * bits / 16]`),
//! `q_scale` (`F16`, `[out, groups]`), `q_perm`/`q_invperm` (`I32`, `[in]`) and
//! `group_map` (`I32`, `[groups]`), plus optional `q_scale_max` and `bias`. The
//! bit rate is per tensor and is recovered from the packed column count.
//!
//! The policy is decode-then-requantize, so the target is
//! MLX affine 4-bit at the configured group size. The planner reads the three
//! index tensors and validates that `q_perm`/`q_invperm` are mutually inverse
//! bijections; it never reads `q_weight`.

use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::gptq::carried_entry;
use crate::layout::{
    check_group, check_group_divisible, check_permutation, expect_dtype, expect_rank, expect_shape,
    float_target, gather_indices, group_by_suffix, module_tensor, mul, read_i32s, require,
};
use crate::repack::{
    EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, QuantTarget, RepackPlan,
    TargetDtype, TargetSpec,
};
use crate::safetensors::{SafeTensors, StDtype};

/// EXL2 quantization parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exl2Config {
    /// Average bits per weight from `config.json`; per-tensor rates are read
    /// from each `q_weight` shape and only sanity-checked against this.
    pub bits: Option<f64>,
    pub group_size: u32,
}

impl Default for Exl2Config {
    fn default() -> Self {
        Self {
            bits: None,
            group_size: 32,
        }
    }
}

impl Exl2Config {
    /// Parse `config.json`; a missing quantization section is accepted because
    /// the tensor shapes carry the bit rate.
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_raw(&RawQuantConfig::parse(bytes)?)
    }

    pub(crate) fn from_raw(raw: &RawQuantConfig) -> Result<Self, FormatError> {
        if let Some(method) = &raw.quant_method {
            if method != "exl2" {
                return Err(FormatError::ConfigMismatch {
                    field: "quant_method",
                    expected: "exl2".to_owned(),
                    found: method.clone(),
                });
            }
        }
        if let Some(bits) = raw.bits {
            if !(2.0..=8.0).contains(&bits) {
                return Err(FormatError::ConfigMismatch {
                    field: "bits",
                    expected: "2.0..=8.0".to_owned(),
                    found: bits.to_string(),
                });
            }
        }
        let group_size = raw.group_size_u32()?.unwrap_or(32);
        check_group(group_size)?;
        Ok(Self {
            bits: raw.bits,
            group_size,
        })
    }
}

/// Build a repack plan for an EXL2 checkpoint.
pub fn plan(st: &SafeTensors<'_>, config: &Exl2Config) -> Result<RepackPlan, FormatError> {
    check_group(config.group_size)?;
    let modules = group_by_suffix(
        st,
        &[
            "q_weight",
            "q_scale",
            "q_perm",
            "q_invperm",
            "group_map",
            "q_scale_max",
            "bias",
        ],
    );
    let mut plans = Vec::new();

    for (module, roles) in modules {
        let Some(weight_name) = roles.get("q_weight") else {
            continue;
        };
        let q_weight = require(st, module, "q_weight", &roles)?;
        let q_scale = require(st, module, "q_scale", &roles)?;
        let q_perm = require(st, module, "q_perm", &roles)?;
        let q_invperm = require(st, module, "q_invperm", &roles)?;
        let group_map = require(st, module, "group_map", &roles)?;

        expect_rank(q_weight, 2)?;
        expect_dtype(q_weight, &[StDtype::I16], "I16")?;
        expect_rank(q_scale, 2)?;
        expect_dtype(q_scale, &[StDtype::F16], "F16")?;
        expect_rank(q_perm, 1)?;
        expect_dtype(q_perm, &[StDtype::I32], "I32")?;
        expect_rank(q_invperm, 1)?;
        expect_dtype(q_invperm, &[StDtype::I32], "I32")?;
        expect_rank(group_map, 1)?;
        expect_dtype(group_map, &[StDtype::I32], "I32")?;

        let out_features = q_weight.shape()[0];
        let packed_columns = q_weight.shape()[1];
        let in_features = q_perm.n_elements();
        if in_features == 0 || out_features == 0 || packed_columns == 0 {
            return Err(FormatError::PlanInvalid {
                what: "EXL2 tensor has a zero dimension",
            });
        }
        expect_shape(q_perm, &[in_features])?;
        expect_shape(q_invperm, &[in_features])?;

        let packed_bits = packed_columns
            .checked_mul(16)
            .ok_or(FormatError::Overflow {
                what: "EXL2 packed bit count",
            })?;
        if packed_bits % in_features != 0 {
            return Err(FormatError::BitsIncompatible {
                module: module.to_owned(),
                bits: 0,
                in_features,
                packed_columns,
            });
        }
        let bits = packed_bits / in_features;
        if !(2..=8).contains(&bits) {
            return Err(FormatError::UnsupportedBits { bits: bits as u8 });
        }

        check_group_divisible(module, in_features, config.group_size)?;
        let groups = in_features / u64::from(config.group_size);
        expect_shape(q_scale, &[out_features, groups])?;
        expect_shape(group_map, &[groups])?;

        let perm_values = read_i32s(st, q_perm)?;
        let invperm_values = read_i32s(st, q_invperm)?;
        check_permutation(q_perm.name(), &perm_values, in_features)?;
        check_permutation(q_invperm.name(), &invperm_values, in_features)?;
        for (index, &value) in invperm_values.iter().enumerate() {
            let forward = perm_values[value as usize];
            if forward as usize != index {
                return Err(FormatError::PermutationMismatch {
                    name: module.to_owned(),
                });
            }
        }
        let group_values = read_i32s(st, group_map)?;
        for (at, &value) in group_values.iter().enumerate() {
            if value < 0 || value as u64 >= groups {
                return Err(FormatError::GroupIndexInvalid {
                    module: module.to_owned(),
                    index: i64::from(value),
                    groups,
                });
            }
            let _ = at;
        }

        let weight_elements = mul(out_features, in_features, "EXL2 weight elements")?;
        let scale_elements = mul(out_features, groups, "EXL2 scale elements")?;
        let packed_width = mul(in_features, 4, "EXL2 target packed width")? / 32;

        let mut entries = Vec::with_capacity(7);
        entries.push(PlanEntry {
            source: weight_name.to_string(),
            role: EntryRole::Weight,
            source_dtype: q_weight.dtype(),
            source_shape: q_weight.shape().to_vec(),
            source_bytes: q_weight.n_bytes(),
            logical_shape: vec![out_features, in_features],
            logical_elements: weight_elements,
            target_name: module_tensor(module, "weight"),
            target: TargetSpec {
                dtype: TargetDtype::U32,
                shape: vec![out_features, packed_width],
                bits_per_element: 4,
            },
            permutation: Permutation::Gather {
                axis: 1,
                indices: gather_indices(&invperm_values),
            },
        });
        entries.push(PlanEntry {
            source: q_scale.name().to_owned(),
            role: EntryRole::Scales,
            source_dtype: q_scale.dtype(),
            source_shape: q_scale.shape().to_vec(),
            source_bytes: q_scale.n_bytes(),
            logical_shape: vec![out_features, groups],
            logical_elements: scale_elements,
            target_name: module_tensor(module, "scales"),
            target: TargetSpec {
                dtype: TargetDtype::F16,
                shape: vec![out_features, groups],
                bits_per_element: 16,
            },
            permutation: Permutation::Identity,
        });
        entries.push(carried_entry(
            q_perm,
            EntryRole::Permutation,
            module_tensor(module, "q_perm"),
            TargetDtype::U32,
            vec![in_features],
            32,
        ));
        entries.push(carried_entry(
            q_invperm,
            EntryRole::InversePermutation,
            module_tensor(module, "q_invperm"),
            TargetDtype::U32,
            vec![in_features],
            32,
        ));
        entries.push(carried_entry(
            group_map,
            EntryRole::GroupMap,
            module_tensor(module, "group_map"),
            TargetDtype::U32,
            vec![groups],
            32,
        ));
        if let Some(scale_max) = roles.get("q_scale_max") {
            let tensor = st
                .tensor(scale_max)
                .ok_or_else(|| FormatError::MissingTensor {
                    module: module.to_owned(),
                    role: "q_scale_max",
                })?;
            expect_rank(tensor, 1)?;
            expect_shape(tensor, &[out_features])?;
            expect_dtype(tensor, &[StDtype::F16], "F16")?;
            entries.push(carried_entry(
                tensor,
                EntryRole::ScaleMax,
                module_tensor(module, "q_scale_max"),
                float_target(tensor.dtype()),
                vec![out_features],
                float_target(tensor.dtype()).bit_width(),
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
            bits: bits as u8,
            mode: PlanMode::Requantize(QuantTarget::Affine {
                group: config.group_size,
                bits: 4,
            }),
            entries,
        });
    }

    if plans.is_empty() {
        return Err(FormatError::UnknownFormat);
    }
    RepackPlan::new(Format::Exl2, plans, None)
}
