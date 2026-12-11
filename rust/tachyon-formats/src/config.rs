//! Quantization config extraction from `config.json` / `quantize_config.json`.
//!
//! Both layouts are accepted: a flat object (AutoGPTQ/AutoAWQ
//! `quantize_config.json`) or a `config.json` with a `quantization_config`
//! object. Field aliases (`bits`/`w_bit`, `group_size`/`q_group_size`,
//! `quant_type`/`bnb_4bit_quant_type`) cover the common writers.

use crate::error::FormatError;
use crate::json::{self, Json};

/// Fields read from a quantization config, before format-specific validation.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RawQuantConfig {
    pub quant_method: Option<String>,
    pub bits: Option<f64>,
    pub group_size: Option<u64>,
    pub desc_act: Option<bool>,
    pub sym: Option<bool>,
    pub quant_type: Option<String>,
    pub double_quant: Option<bool>,
    pub zero_point: Option<bool>,
    pub fmt: Option<String>,
    pub version: Option<String>,
    pub weight_block_size: Option<Vec<u64>>,
}

impl RawQuantConfig {
    /// Parse a config document. A config with no quantization section yields
    /// all-`None` fields rather than an error.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        let text = std::str::from_utf8(bytes).map_err(|e| FormatError::InvalidUtf8 {
            field: "quantization config",
            valid_up_to: e.valid_up_to(),
        })?;
        let document = json::parse(text).map_err(|e| FormatError::InvalidJson {
            at: e.at,
            what: e.what,
        })?;
        Self::from_json(&document)
    }

    fn from_json(document: &Json<'_>) -> Result<Self, FormatError> {
        let section = document.get("quantization_config").unwrap_or(document);
        let object = section.as_object().ok_or(FormatError::NotAnObject {
            field: "quantization_config",
        })?;

        Ok(Self {
            quant_method: string_field(object, &["quant_method"])?.map(|s| s.to_ascii_lowercase()),
            bits: float_field(object, &["bits", "w_bit"])?,
            group_size: integer_field(object, &["group_size", "q_group_size"])?,
            desc_act: bool_field(object, &["desc_act"])?,
            sym: bool_field(object, &["sym"])?,
            quant_type: string_field(object, &["quant_type", "bnb_4bit_quant_type"])?
                .map(|s| s.to_ascii_lowercase()),
            double_quant: bool_field(object, &["double_quant", "bnb_4bit_use_double_quant"])?,
            zero_point: bool_field(object, &["zero_point"])?,
            fmt: string_field(object, &["fmt"])?.map(|s| s.to_ascii_lowercase()),
            version: string_field(object, &["version"])?,
            weight_block_size: shape_field(object, &["weight_block_size"])?,
        })
    }

    /// The config's bits as a whole number, rejecting fractional values.
    pub(crate) fn integer_bits(&self, field: &'static str) -> Result<Option<u8>, FormatError> {
        let Some(bits) = self.bits else {
            return Ok(None);
        };
        if bits < 0.0 || bits.fract() != 0.0 || bits > 64.0 {
            return Err(FormatError::ConfigMismatch {
                field,
                expected: "whole-number bits".to_owned(),
                found: bits.to_string(),
            });
        }
        Ok(Some(bits as u8))
    }

    pub(crate) fn group_size_u32(&self) -> Result<Option<u32>, FormatError> {
        let Some(group) = self.group_size else {
            return Ok(None);
        };
        let group = u32::try_from(group)
            .map_err(|_| FormatError::UnsupportedGroupSize { group: u32::MAX })?;
        Ok(Some(group))
    }
}

type Object<'a> = [(std::borrow::Cow<'a, str>, Json<'a>)];

fn find<'s, 'j>(object: &'s Object<'j>, keys: &[&'static str]) -> Option<&'s Json<'j>> {
    keys.iter().find_map(|key| {
        object
            .iter()
            .find(|(name, _)| name.as_ref() == *key)
            .map(|(_, value)| value)
    })
}

fn string_field<'s, 'j>(
    object: &'s Object<'j>,
    keys: &[&'static str],
) -> Result<Option<String>, FormatError> {
    let Some(value) = find(object, keys) else {
        return Ok(None);
    };
    value
        .as_str()
        .map(|text| Some(text.to_owned()))
        .ok_or(FormatError::InvalidField {
            field: keys[0],
            what: "must be a string",
        })
}

fn bool_field<'s, 'j>(
    object: &'s Object<'j>,
    keys: &[&'static str],
) -> Result<Option<bool>, FormatError> {
    let Some(value) = find(object, keys) else {
        return Ok(None);
    };
    value.as_bool().map(Some).ok_or(FormatError::InvalidField {
        field: keys[0],
        what: "must be a boolean",
    })
}

fn integer_field<'s, 'j>(
    object: &'s Object<'j>,
    keys: &[&'static str],
) -> Result<Option<u64>, FormatError> {
    let Some(value) = find(object, keys) else {
        return Ok(None);
    };
    value.as_u64().map(Some).ok_or(FormatError::InvalidField {
        field: keys[0],
        what: "must be a non-negative integer",
    })
}

fn float_field<'s, 'j>(
    object: &'s Object<'j>,
    keys: &[&'static str],
) -> Result<Option<f64>, FormatError> {
    let Some(value) = find(object, keys) else {
        return Ok(None);
    };
    value.as_f64().map(Some).ok_or(FormatError::InvalidField {
        field: keys[0],
        what: "must be a finite number",
    })
}

fn shape_field<'s, 'j>(
    object: &'s Object<'j>,
    keys: &[&'static str],
) -> Result<Option<Vec<u64>>, FormatError> {
    let Some(value) = find(object, keys) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or(FormatError::InvalidField {
        field: keys[0],
        what: "must be an array of integers",
    })?;
    let mut shape = Vec::with_capacity(values.len());
    for value in values {
        shape.push(value.as_u64().ok_or(FormatError::InvalidField {
            field: keys[0],
            what: "must be an array of non-negative integers",
        })?);
    }
    Ok(Some(shape))
}
