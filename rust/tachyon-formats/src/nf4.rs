//! bitsandbytes NF4 checkpoint planner.
//!
//! An NF4 linear stores `weight` (`U8`, `[out, in / 2]`, two nibbles per byte),
//! `weight.absmax` (`F32`, one absolute maximum per 64-element block),
//! optionally `weight.quant_map` (`F32`, 16 codebook entries) and, with double
//! quantization, an opaque `weight.quant_state.bitsandbytes__nf4` blob.
//!
//! The blob is a serialized `QuantState`, not a tensor layout this crate
//! decodes; it is bounds-checked and carried. The policy is decode-then-
//! requantize, so the target is MLX affine 4-bit at the native 64-element
//! block size and the repack is bounded, not bit-exact.

use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::gptq::carried_entry;
use crate::layout::{expect_dtype, expect_rank, expect_shape, float_target, module_tensor, mul};
use crate::repack::{
    EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, QuantTarget, RepackPlan,
    TargetDtype, TargetSpec,
};
use crate::safetensors::{SafeTensors, StDtype};

/// bitsandbytes NF4 block size.
pub const NF4_BLOCK_SIZE: u64 = 64;

/// Cap on the opaque `quant_state` blob.
pub const MAX_QUANT_STATE: u64 = 1 << 20;

/// NF4 quantization parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nf4Config {
    /// Whether the checkpoint also quantizes the absmax table.
    pub double_quant: bool,
}

impl Nf4Config {
    /// Parse `config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_raw(&RawQuantConfig::parse(bytes)?)
    }

    pub(crate) fn from_raw(raw: &RawQuantConfig) -> Result<Self, FormatError> {
        if let Some(method) = &raw.quant_method {
            if method != "bitsandbytes" && method != "bnb" {
                return Err(FormatError::ConfigMismatch {
                    field: "quant_method",
                    expected: "bitsandbytes".to_owned(),
                    found: method.clone(),
                });
            }
        }
        if let Some(kind) = &raw.quant_type {
            if kind != "nf4" {
                return Err(FormatError::UnsupportedQuantType {
                    field: "quant_type",
                    value: kind.clone(),
                });
            }
        }
        if let Some(bits) = raw.bits {
            if bits != 4.0 {
                return Err(FormatError::ConfigMismatch {
                    field: "bits",
                    expected: "4".to_owned(),
                    found: bits.to_string(),
                });
            }
        }
        Ok(Self {
            double_quant: raw.double_quant.unwrap_or(false),
        })
    }
}

/// Build a repack plan for an NF4 checkpoint.
pub fn plan(st: &SafeTensors<'_>, config: &Nf4Config) -> Result<RepackPlan, FormatError> {
    let mut plans = Vec::new();

    for tensor in st.tensors() {
        let name = tensor.name();
        let Some(module) = name.strip_suffix(".weight") else {
            continue;
        };
        if tensor.dtype() != StDtype::U8 {
            continue;
        }
        let Some(absmax_name) = companion(st, module, &["weight.absmax", "absmax"]) else {
            continue;
        };
        let absmax = st
            .tensor(absmax_name)
            .ok_or_else(|| FormatError::MissingTensor {
                module: module.to_owned(),
                role: "absmax",
            })?;
        expect_rank(tensor, 2)?;
        expect_dtype(absmax, &[StDtype::F32, StDtype::F16], "F32 or F16")?;

        let out_features = tensor.shape()[0];
        let in_bytes = tensor.shape()[1];
        let in_features = in_bytes.checked_mul(2).ok_or(FormatError::Overflow {
            what: "NF4 input features",
        })?;
        if out_features == 0 || in_features == 0 {
            return Err(FormatError::PlanInvalid {
                what: "NF4 weight has a zero dimension",
            });
        }
        let elements = out_features
            .checked_mul(in_features)
            .ok_or(FormatError::Overflow {
                what: "NF4 element count",
            })?;
        if elements % NF4_BLOCK_SIZE != 0 {
            return Err(FormatError::PlanInvalid {
                what: "NF4 element count is not a multiple of the 64-element block",
            });
        }
        let blocks = elements / NF4_BLOCK_SIZE;
        if absmax.n_elements() != blocks {
            return Err(FormatError::ShapeMismatch {
                name: absmax.name().to_owned(),
                expected: vec![blocks],
                found: absmax.shape().to_vec(),
            });
        }

        let quant_map_name = companion(st, module, &["weight.quant_map", "quant_map"]);
        let quant_map = match quant_map_name {
            Some(map_name) => {
                let map = st
                    .tensor(map_name)
                    .ok_or_else(|| FormatError::MissingTensor {
                        module: module.to_owned(),
                        role: "quant_map",
                    })?;
                expect_dtype(map, &[StDtype::F32], "F32")?;
                if map.n_elements() != 16 {
                    return Err(FormatError::ShapeMismatch {
                        name: map.name().to_owned(),
                        expected: vec![16],
                        found: map.shape().to_vec(),
                    });
                }
                Some(map)
            }
            None => None,
        };

        let quant_state_name = companion(
            st,
            module,
            &[
                "weight.quant_state.bitsandbytes__nf4",
                "quant_state.bitsandbytes__nf4",
            ],
        );
        let quant_state = match quant_state_name {
            Some(state_name) => {
                let state = st
                    .tensor(state_name)
                    .ok_or_else(|| FormatError::MissingTensor {
                        module: module.to_owned(),
                        role: "quant_state",
                    })?;
                expect_dtype(state, &[StDtype::U8], "U8")?;
                if state.n_bytes() == 0 || state.n_bytes() > MAX_QUANT_STATE {
                    return Err(FormatError::QuantStateTooLarge {
                        name: state.name().to_owned(),
                        len: state.n_bytes(),
                        max: MAX_QUANT_STATE,
                    });
                }
                Some(state)
            }
            None => None,
        };
        if config.double_quant && quant_state.is_none() {
            return Err(FormatError::ConfigMissing {
                field: "quant_state.bitsandbytes__nf4",
            });
        }

        let mut entries = Vec::with_capacity(5);
        entries.push(PlanEntry {
            source: name.to_owned(),
            role: EntryRole::Weight,
            source_dtype: tensor.dtype(),
            source_shape: tensor.shape().to_vec(),
            source_bytes: tensor.n_bytes(),
            logical_shape: vec![out_features, in_features],
            logical_elements: elements,
            target_name: module_tensor(module, "weight"),
            target: TargetSpec {
                dtype: TargetDtype::U32,
                shape: vec![
                    out_features,
                    mul(in_features, 4, "NF4 target packed width")? / 32,
                ],
                bits_per_element: 4,
            },
            permutation: Permutation::Identity,
        });
        entries.push(PlanEntry {
            source: absmax.name().to_owned(),
            role: EntryRole::AbsMax,
            source_dtype: absmax.dtype(),
            source_shape: absmax.shape().to_vec(),
            source_bytes: absmax.n_bytes(),
            logical_shape: absmax.shape().to_vec(),
            logical_elements: blocks,
            target_name: module_tensor(module, "absmax"),
            target: TargetSpec {
                dtype: float_target(absmax.dtype()),
                shape: absmax.shape().to_vec(),
                bits_per_element: float_target(absmax.dtype()).bit_width(),
            },
            permutation: Permutation::Identity,
        });
        if let Some(map) = quant_map {
            entries.push(PlanEntry {
                source: map.name().to_owned(),
                role: EntryRole::QuantMap,
                source_dtype: map.dtype(),
                source_shape: map.shape().to_vec(),
                source_bytes: map.n_bytes(),
                logical_shape: map.shape().to_vec(),
                logical_elements: 16,
                target_name: module_tensor(module, "quant_map"),
                target: TargetSpec {
                    dtype: float_target(map.dtype()),
                    shape: map.shape().to_vec(),
                    bits_per_element: float_target(map.dtype()).bit_width(),
                },
                permutation: Permutation::Identity,
            });
        }
        if let Some(state) = quant_state {
            entries.push(PlanEntry {
                source: state.name().to_owned(),
                role: EntryRole::QuantState,
                source_dtype: state.dtype(),
                source_shape: state.shape().to_vec(),
                source_bytes: state.n_bytes(),
                logical_shape: state.shape().to_vec(),
                logical_elements: state.n_elements(),
                target_name: module_tensor(module, "quant_state"),
                target: TargetSpec {
                    dtype: TargetDtype::U8,
                    shape: state.shape().to_vec(),
                    bits_per_element: 8,
                },
                permutation: Permutation::Identity,
            });
        }
        if let Some(bias_name) = companion(st, module, &["bias"]) {
            let bias = st
                .tensor(bias_name)
                .ok_or_else(|| FormatError::MissingTensor {
                    module: module.to_owned(),
                    role: "bias",
                })?;
            expect_rank(bias, 1)?;
            expect_dtype(bias, &[StDtype::F16, StDtype::F32], "F16 or F32")?;
            expect_shape(bias, &[out_features])?;
            entries.push(carried_entry(
                bias,
                EntryRole::Bias,
                module_tensor(module, "bias"),
                float_target(bias.dtype()),
                vec![out_features],
                float_target(bias.dtype()).bit_width(),
            ));
        }

        plans.push(ModulePlan {
            name: module.to_owned(),
            in_features,
            out_features,
            group_size: NF4_BLOCK_SIZE as u32,
            bits: 4,
            mode: PlanMode::Requantize(QuantTarget::Affine {
                group: NF4_BLOCK_SIZE as u32,
                bits: 4,
            }),
            entries,
        });
    }

    if plans.is_empty() {
        return Err(FormatError::UnknownFormat);
    }
    RepackPlan::new(Format::Nf4, plans, None)
}

fn companion<'s, 'a>(st: &'s SafeTensors<'a>, module: &str, suffixes: &[&str]) -> Option<&'a str> {
    for suffix in suffixes {
        let name = format!("{module}.{suffix}");
        if let Some(tensor) = st.tensor(&name) {
            return Some(tensor.name());
        }
    }
    None
}
