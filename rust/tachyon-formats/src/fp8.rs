//! FP8 checkpoint planner.
//!
//! An FP8 linear stores `weight` in `F8_E4M3` or `F8_E5M2` plus a
//! `weight_scale`/`scale_weight` tensor: per tensor, per output channel, or per
//! block when `weight_block_size` is declared. The policy is an exact
//! dequantize to `F16`: every FP8 value, including E5M2 subnormals, is
//! representable in `F16`, so no quantization step and no drift is involved.

use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::gptq::carried_entry;
use crate::layout::{
    expect_dtype, expect_rank, expect_shape, float_target, group_by_suffix, module_tensor, mul,
    require,
};
use crate::repack::{
    EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, RepackPlan, TargetDtype,
    TargetSpec,
};
use crate::safetensors::{SafeTensors, StDtype};

/// The FP8 encoding of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Format {
    E4M3,
    E5M2,
}

impl Fp8Format {
    pub const fn dtype(self) -> StDtype {
        match self {
            Fp8Format::E4M3 => StDtype::F8E4M3,
            Fp8Format::E5M2 => StDtype::F8E5M2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Fp8Format::E4M3 => "e4m3",
            Fp8Format::E5M2 => "e5m2",
        }
    }
}

/// FP8 quantization parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp8Config {
    /// Declared encoding; the tensor dtype is authoritative and must agree.
    pub fmt: Option<Fp8Format>,
    /// Block shape `[rows, cols]` when scales are per block rather than per
    /// tensor or per output channel.
    pub weight_block_size: Option<[u64; 2]>,
}

impl Fp8Config {
    /// Parse `config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_raw(&RawQuantConfig::parse(bytes)?)
    }

    pub(crate) fn from_raw(raw: &RawQuantConfig) -> Result<Self, FormatError> {
        if let Some(method) = &raw.quant_method {
            if method != "fp8" {
                return Err(FormatError::ConfigMismatch {
                    field: "quant_method",
                    expected: "fp8".to_owned(),
                    found: method.clone(),
                });
            }
        }
        let fmt = match raw.fmt.as_deref() {
            None => None,
            Some("e4m3" | "e4m3fn") => Some(Fp8Format::E4M3),
            Some("e5m2") => Some(Fp8Format::E5M2),
            Some(other) => {
                return Err(FormatError::UnsupportedQuantType {
                    field: "fmt",
                    value: other.to_owned(),
                });
            }
        };
        let weight_block_size = match &raw.weight_block_size {
            None => None,
            Some(dims) if dims.len() == 2 && dims[0] > 0 && dims[1] > 0 => Some([dims[0], dims[1]]),
            Some(_) => {
                return Err(FormatError::InvalidField {
                    field: "weight_block_size",
                    what: "must hold two positive integers",
                });
            }
        };
        Ok(Self {
            fmt,
            weight_block_size,
        })
    }
}

/// Build a repack plan for an FP8 checkpoint.
pub fn plan(st: &SafeTensors<'_>, config: &Fp8Config) -> Result<RepackPlan, FormatError> {
    let modules = group_by_suffix(st, &["weight", "weight_scale", "scale_weight", "bias"]);
    let mut plans = Vec::new();

    for (module, roles) in modules {
        let Some(weight_name) = roles.get("weight") else {
            continue;
        };
        let weight = require(st, module, "weight", &roles)?;
        if !weight.dtype().is_fp8() {
            // A module with a non-FP8 weight is not part of the FP8 set.
            continue;
        }
        let format = match weight.dtype() {
            StDtype::F8E4M3 => Fp8Format::E4M3,
            StDtype::F8E5M2 => Fp8Format::E5M2,
            _ => unreachable!("checked is_fp8 above"),
        };
        if let Some(declared) = config.fmt {
            if declared != format {
                return Err(FormatError::ConfigMismatch {
                    field: "fmt",
                    expected: declared.name().to_owned(),
                    found: format.name().to_owned(),
                });
            }
        }

        let scale_name = match (roles.get("weight_scale"), roles.get("scale_weight")) {
            (Some(name), None) | (None, Some(name)) => *name,
            (Some(_), Some(second)) => {
                return Err(FormatError::UnexpectedTensor {
                    name: (*second).to_owned(),
                });
            }
            (None, None) => {
                return Err(FormatError::MissingTensor {
                    module: module.to_owned(),
                    role: "weight_scale",
                });
            }
        };
        let scale = st
            .tensor(scale_name)
            .ok_or_else(|| FormatError::MissingTensor {
                module: module.to_owned(),
                role: "weight_scale",
            })?;
        expect_rank(weight, 2)?;
        expect_dtype(
            scale,
            &[StDtype::F32, StDtype::F16, StDtype::Bf16],
            "F32, F16 or BF16",
        )?;
        let out_features = weight.shape()[0];
        let in_features = weight.shape()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FormatError::PlanInvalid {
                what: "FP8 weight has a zero dimension",
            });
        }
        let scale_elements = scale.n_elements();
        let (valid, expected) = match config.weight_block_size {
            Some([block_rows, block_cols]) => {
                let rows = out_features.div_ceil(block_rows);
                let cols = in_features.div_ceil(block_cols);
                let expected = rows.checked_mul(cols).ok_or(FormatError::Overflow {
                    what: "FP8 block scale count",
                })?;
                (scale_elements == expected, vec![rows, cols])
            }
            None => (
                scale_elements == 1 || scale_elements == out_features,
                vec![1],
            ),
        };
        if !valid {
            return Err(FormatError::ShapeMismatch {
                name: scale.name().to_owned(),
                expected,
                found: scale.shape().to_vec(),
            });
        }

        let weight_elements = mul(out_features, in_features, "FP8 weight elements")?;

        let mut entries = Vec::with_capacity(3);
        entries.push(PlanEntry {
            source: weight_name.to_string(),
            role: EntryRole::Weight,
            source_dtype: weight.dtype(),
            source_shape: weight.shape().to_vec(),
            source_bytes: weight.n_bytes(),
            logical_shape: vec![out_features, in_features],
            logical_elements: weight_elements,
            target_name: module_tensor(module, "weight"),
            target: TargetSpec {
                dtype: TargetDtype::F16,
                shape: vec![out_features, in_features],
                bits_per_element: 16,
            },
            permutation: Permutation::Identity,
        });
        entries.push(PlanEntry {
            source: scale.name().to_owned(),
            role: EntryRole::Scales,
            source_dtype: scale.dtype(),
            source_shape: scale.shape().to_vec(),
            source_bytes: scale.n_bytes(),
            logical_shape: scale.shape().to_vec(),
            logical_elements: scale_elements,
            target_name: module_tensor(module, "weight_scale"),
            target: TargetSpec {
                dtype: float_target(scale.dtype()),
                shape: scale.shape().to_vec(),
                bits_per_element: float_target(scale.dtype()).bit_width(),
            },
            permutation: Permutation::Identity,
        });
        if let Some(bias) = roles.get("bias") {
            let tensor = st.tensor(bias).ok_or_else(|| FormatError::MissingTensor {
                module: module.to_owned(),
                role: "bias",
            })?;
            expect_rank(tensor, 1)?;
            expect_dtype(tensor, &[StDtype::F16, StDtype::F32], "F16 or F32")?;
            expect_shape(tensor, &[out_features])?;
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
            group_size: 1,
            bits: 8,
            mode: PlanMode::Dequantize {
                to: TargetDtype::F16,
            },
            entries,
        });
    }

    if plans.is_empty() {
        return Err(FormatError::UnknownFormat);
    }
    RepackPlan::new(Format::Fp8, plans, None)
}
