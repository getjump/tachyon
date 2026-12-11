//! Shared helpers for the per-format planners.
//!
//! The planners group tensors by module prefix, check dtypes and shapes, and
//! read only the small index tensors (`g_idx`, `q_perm`, `q_invperm`,
//! `group_map`) that encode the quantization layout. Weight payloads are never
//! read.

use std::collections::BTreeMap;

use crate::error::FormatError;
use crate::repack::TargetDtype;
use crate::safetensors::{SafeTensors, StDtype, StTensor};

/// Largest accepted group size; real formats use 32, 64, 128 or 256.
pub(crate) const MAX_GROUP_SIZE: u32 = 4096;

/// Split `a.b.c` into (`a.b`, `c`).
pub(crate) fn split(name: &str) -> Option<(&str, &str)> {
    name.rsplit_once('.')
}

/// Tensor name for a suffix inside a module.
pub(crate) fn module_tensor(module: &str, suffix: &str) -> String {
    format!("{module}.{suffix}")
}

/// Group tensor names by module prefix, keeping only `suffixes`.
///
/// Modules without any listed suffix are skipped, so a checkpoint can mix
/// quantized linears with embeddings and norms.
pub(crate) fn group_by_suffix<'a>(
    st: &SafeTensors<'a>,
    suffixes: &[&str],
) -> BTreeMap<&'a str, BTreeMap<&'a str, &'a str>> {
    let mut modules: BTreeMap<&'a str, BTreeMap<&'a str, &'a str>> = BTreeMap::new();
    for tensor in st.tensors() {
        let name = tensor.name();
        let Some((module, suffix)) = split(name) else {
            continue;
        };
        if suffixes.contains(&suffix) {
            modules.entry(module).or_default().insert(suffix, name);
        }
    }
    modules
}

pub(crate) fn require<'s, 'a>(
    st: &'s SafeTensors<'a>,
    module: &str,
    role: &'static str,
    suffixes: &BTreeMap<&str, &str>,
) -> Result<&'s StTensor<'a>, FormatError> {
    let name = suffixes
        .get(role)
        .ok_or_else(|| FormatError::MissingTensor {
            module: module.to_owned(),
            role,
        })?;
    st.tensor(name).ok_or_else(|| FormatError::MissingTensor {
        module: module.to_owned(),
        role,
    })
}

pub(crate) fn expect_dtype(
    tensor: &StTensor<'_>,
    expected: &[StDtype],
    label: &'static str,
) -> Result<(), FormatError> {
    if expected.contains(&tensor.dtype()) {
        Ok(())
    } else {
        Err(FormatError::UnexpectedDtype {
            name: tensor.name().to_owned(),
            expected: label,
            found: tensor.dtype(),
        })
    }
}

pub(crate) fn expect_shape(tensor: &StTensor<'_>, expected: &[u64]) -> Result<(), FormatError> {
    if tensor.shape() == expected {
        Ok(())
    } else {
        Err(FormatError::ShapeMismatch {
            name: tensor.name().to_owned(),
            expected: expected.to_vec(),
            found: tensor.shape().to_vec(),
        })
    }
}

pub(crate) fn expect_rank(tensor: &StTensor<'_>, rank: usize) -> Result<(), FormatError> {
    if tensor.rank() == rank {
        Ok(())
    } else {
        Err(FormatError::UnexpectedRank {
            name: tensor.name().to_owned(),
            expected: rank,
            found: tensor.rank(),
        })
    }
}

/// Read an `I32` index tensor as little-endian values.
pub(crate) fn read_i32s<'a>(
    st: &SafeTensors<'a>,
    tensor: &StTensor<'a>,
) -> Result<Vec<i32>, FormatError> {
    if tensor.dtype() != StDtype::I32 {
        return Err(FormatError::UnexpectedDtype {
            name: tensor.name().to_owned(),
            expected: "I32",
            found: tensor.dtype(),
        });
    }
    let bytes = st.data_at(tensor).ok_or(FormatError::PlanInvalid {
        what: "index tensor payload missing after validation",
    })?;
    let expected = usize::try_from(tensor.n_bytes()).map_err(|_| FormatError::Overflow {
        what: "index tensor length",
    })?;
    if bytes.len() != expected || expected % 4 != 0 {
        return Err(FormatError::TensorSizeMismatch {
            name: tensor.name().to_owned(),
            declared: tensor.n_bytes(),
            computed: bytes.len() as u64,
        });
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

/// Preserve the source float width when carrying a scale, zero-point or bias
/// table into the target. Narrowing F32 to F16 here would make an otherwise
/// exact repack lossy.
pub(crate) fn float_target(dtype: StDtype) -> TargetDtype {
    match dtype {
        StDtype::F32 => TargetDtype::F32,
        StDtype::Bf16 => TargetDtype::Bf16,
        _ => TargetDtype::F16,
    }
}

/// Checked multiply for untrusted shape products.
pub(crate) fn mul(a: u64, b: u64, what: &'static str) -> Result<u64, FormatError> {
    a.checked_mul(b).ok_or(FormatError::Overflow { what })
}

/// Check that `bits` divides 32 and lies in `2..=8`.
pub(crate) fn check_bits(bits: u8) -> Result<(), FormatError> {
    if !(2..=8).contains(&bits) || 32 % bits != 0 {
        return Err(FormatError::UnsupportedBits { bits });
    }
    Ok(())
}

/// Check that `group` is usable as a block size.
pub(crate) fn check_group(group: u32) -> Result<(), FormatError> {
    if group == 0 || group > MAX_GROUP_SIZE {
        return Err(FormatError::UnsupportedGroupSize { group });
    }
    Ok(())
}

/// Validate that `in_features` is a whole number of `group` blocks.
pub(crate) fn check_group_divisible(
    module: &str,
    in_features: u64,
    group: u32,
) -> Result<(), FormatError> {
    if in_features == 0 || !in_features.is_multiple_of(u64::from(group)) {
        return Err(FormatError::GroupNotDivisible {
            module: module.to_owned(),
            in_features,
            group,
        });
    }
    Ok(())
}

/// Check `indices` is a bijection of `0..extent`.
pub(crate) fn check_permutation(
    name: &str,
    indices: &[i32],
    extent: u64,
) -> Result<(), FormatError> {
    if indices.len() as u64 != extent {
        return Err(FormatError::PermutationInvalid {
            name: name.to_owned(),
            at: indices.len(),
        });
    }
    let mut seen = vec![false; indices.len()];
    for (at, &index) in indices.iter().enumerate() {
        if index < 0 {
            return Err(FormatError::PermutationInvalid {
                name: name.to_owned(),
                at,
            });
        }
        let index = index as usize;
        if index >= seen.len() || seen[index] {
            return Err(FormatError::PermutationInvalid {
                name: name.to_owned(),
                at,
            });
        }
        seen[index] = true;
    }
    Ok(())
}

/// Convert a validated `i32` permutation to the `u32` plan representation.
pub(crate) fn gather_indices(indices: &[i32]) -> Vec<u32> {
    indices.iter().map(|&index| index as u32).collect()
}
