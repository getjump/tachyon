//! Format detection and plan dispatch.
//!
//! A quantization config's `quant_method` wins when present. Without one,
//! tensor signatures decide; GPTQ and AWQ share the same `qweight`/`qzeros`
//! naming, so an unlabeled checkpoint is reported as
//! [`FormatError::AmbiguousFormat`] instead of guessing. That is deliberate:
//! the two differ in activation ordering and a wrong guess changes weights.

use crate::awq::{self, AwqConfig};
use crate::config::RawQuantConfig;
use crate::error::FormatError;
use crate::exl2::{self, Exl2Config};
use crate::fp8::{self, Fp8Config};
use crate::gptq::{self, GptqConfig};
use crate::nf4::{self, Nf4Config};
use crate::repack::{Format, RepackPlan};
use crate::safetensors::{SafeTensors, StDtype};

/// Detect the quantization format from a config document and/or tensor names.
pub fn detect(st: &SafeTensors<'_>, config: Option<&[u8]>) -> Result<Format, FormatError> {
    let raw = match config {
        Some(bytes) => Some(RawQuantConfig::parse(bytes)?),
        None => None,
    };
    if let Some(method) = raw.as_ref().and_then(|raw| raw.quant_method.as_deref()) {
        return match method {
            "gptq" => Ok(Format::Gptq),
            "awq" => Ok(Format::Awq),
            "exl2" => Ok(Format::Exl2),
            "fp8" => Ok(Format::Fp8),
            "bitsandbytes" | "bnb" => {
                match raw.as_ref().and_then(|raw| raw.quant_type.as_deref()) {
                    None | Some("nf4") => Ok(Format::Nf4),
                    Some(other) => Err(FormatError::UnsupportedQuantType {
                        field: "quant_type",
                        value: other.to_owned(),
                    }),
                }
            }
            other => Err(FormatError::UnsupportedQuantType {
                field: "quant_method",
                value: other.to_owned(),
            }),
        };
    }

    match detect_from_signatures(st) {
        Err(FormatError::AmbiguousFormat { .. }) => {
            // AutoGPTQ and AutoAWQ both write `qweight`/`qzeros`/`scales`.
            // Their config documents differ: GPTQ writes `desc_act`/`sym`,
            // AWQ writes `zero_point`/`version`.
            if let Some(raw) = &raw {
                if raw.desc_act.is_some() || raw.sym.is_some() {
                    return Ok(Format::Gptq);
                }
                if raw.zero_point.is_some() || raw.version.is_some() {
                    return Ok(Format::Awq);
                }
            }
            Err(FormatError::AmbiguousFormat {
                candidates: &["gptq", "awq"],
            })
        }
        other => other,
    }
}

fn detect_from_signatures(st: &SafeTensors<'_>) -> Result<Format, FormatError> {
    let mut exl2 = false;
    let mut qweight = false;
    let mut qzeros = false;
    let mut group_index = false;
    let mut absmax = false;
    let mut u8_weight = false;
    let mut fp8 = false;
    for tensor in st.tensors() {
        let name = tensor.name();
        if name.ends_with(".q_weight") || name.ends_with(".q_invperm") {
            exl2 = true;
        }
        if name.ends_with(".qweight") {
            qweight = true;
        }
        if name.ends_with(".qzeros") {
            qzeros = true;
        }
        if name.ends_with(".g_idx") {
            group_index = true;
        }
        if name.ends_with(".absmax") {
            absmax = true;
        }
        if name.ends_with(".weight") && tensor.dtype() == StDtype::U8 {
            u8_weight = true;
        }
        if tensor.dtype().is_fp8() {
            fp8 = true;
        }
    }

    if exl2 && !qzeros {
        return Ok(Format::Exl2);
    }
    if absmax && u8_weight && !qzeros {
        return Ok(Format::Nf4);
    }
    if fp8 && !qzeros {
        return Ok(Format::Fp8);
    }
    if qweight || qzeros {
        if group_index {
            return Ok(Format::Gptq);
        }
        return Err(FormatError::AmbiguousFormat {
            candidates: &["gptq", "awq"],
        });
    }
    Err(FormatError::UnknownFormat)
}

/// Detect the format and build its repack plan in one step.
pub fn plan(st: &SafeTensors<'_>, config: Option<&[u8]>) -> Result<RepackPlan, FormatError> {
    let format = detect(st, config)?;
    let raw = match config {
        Some(bytes) => RawQuantConfig::parse(bytes)?,
        None => RawQuantConfig::default(),
    };
    match format {
        Format::Gptq => gptq::plan(st, &GptqConfig::from_raw(&raw)?),
        Format::Awq => awq::plan(st, &AwqConfig::from_raw(&raw)?),
        Format::Exl2 => exl2::plan(st, &Exl2Config::from_raw(&raw)?),
        Format::Fp8 => fp8::plan(st, &Fp8Config::from_raw(&raw)?),
        Format::Nf4 => nf4::plan(st, &Nf4Config::from_raw(&raw)?),
    }
}

/// Detect, plan, and key the cache with the checkpoint content digest.
pub fn plan_with_digest(
    st: &SafeTensors<'_>,
    config: Option<&[u8]>,
    digest: [u8; 32],
) -> Result<RepackPlan, FormatError> {
    plan(st, config)?.with_source_digest(digest)
}
