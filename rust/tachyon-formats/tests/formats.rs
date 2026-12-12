//! Hand-built GPTQ / AWQ / EXL2 / FP8 / NF4 fixtures, a malformed corpus, and
//! property tests for the repack-plan invariants.
//!
//! Fixtures are assembled byte by byte; the planners are the only code that
//! interprets them. Payloads are zero-filled except for the small index tensors
//! (`g_idx`, `q_perm`, `q_invperm`, `group_map`) that the planners validate.

#![forbid(unsafe_code)]

use tachyon_formats::{
    CacheKey, EntryRole, Format, FormatError, MAX_QUANT_STATE, ModulePlan, Permutation, PlanEntry,
    PlanMode, QuantTarget, RepackPlan, SafeTensors, StDtype, TargetDtype, TargetSpec, detect, plan,
    plan_with_digest,
};

// ---------------------------------------------------------------- encoders

struct T {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<u64>,
    data: Vec<u8>,
}

fn dtype_size(dtype: &str) -> usize {
    StDtype::from_name(dtype)
        .expect("fixture dtype")
        .byte_width() as usize
}

fn zeros(dtype: &str, shape: &[u64]) -> Vec<u8> {
    let elements: usize = shape.iter().product::<u64>() as usize;
    vec![0u8; elements * dtype_size(dtype)]
}

fn i32s(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn t(name: &'static str, dtype: &'static str, shape: &[u64], data: Vec<u8>) -> T {
    T {
        name,
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

fn build(tensors: &[T]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (index, tensor) in tensors.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        assert_eq!(
            tensor.data.len(),
            tensor.shape.iter().product::<u64>() as usize * dtype_size(tensor.dtype),
            "fixture {} payload",
            tensor.name
        );
        let dims: Vec<String> = tensor.shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            tensor.name,
            tensor.dtype,
            dims.join(","),
            offset,
            offset + tensor.data.len()
        ));
        offset += tensor.data.len();
    }
    header.push('}');

    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for tensor in tensors {
        out.extend_from_slice(&tensor.data);
    }
    out
}

fn parse(bytes: &[u8]) -> SafeTensors<'_> {
    SafeTensors::parse(bytes).expect("fixture must parse as safetensors")
}

fn expect_err(bytes: &[u8], config: Option<&[u8]>) -> FormatError {
    let file = parse(bytes);
    plan(&file, config).expect_err("plan must fail")
}

fn entry(plan: &RepackPlan, role: EntryRole) -> &PlanEntry {
    plan.modules()
        .iter()
        .flat_map(|module| module.entries.iter())
        .find(|entry| entry.role == role)
        .unwrap_or_else(|| panic!("missing entry role {role:?}"))
}

// ---------------------------------------------------------------- GPTQ

fn gptq_fixture(
    in_features: u64,
    out_features: u64,
    group: u32,
    bits: u8,
    g_idx: Option<&[i32]>,
) -> Vec<u8> {
    let pack = 32 / u64::from(bits);
    let groups = in_features / u64::from(group);
    let packed = out_features / pack;
    let mut tensors = vec![
        t(
            "m.qweight",
            "I32",
            &[in_features, packed],
            zeros("I32", &[in_features, packed]),
        ),
        t(
            "m.qzeros",
            "I32",
            &[groups, packed],
            zeros("I32", &[groups, packed]),
        ),
        t(
            "m.scales",
            "F16",
            &[groups, out_features],
            zeros("F16", &[groups, out_features]),
        ),
        t(
            "m.bias",
            "F16",
            &[out_features],
            zeros("F16", &[out_features]),
        ),
    ];
    if let Some(values) = g_idx {
        tensors.push(t("m.g_idx", "I32", &[in_features], i32s(values)));
    }
    build(&tensors)
}

fn gptq_config(group: u32, bits: u8, desc_act: bool) -> String {
    format!(
        "{{\"quantization_config\":{{\"quant_method\":\"gptq\",\"bits\":{bits},\
         \"group_size\":{group},\"desc_act\":{desc_act},\"sym\":false}}}}"
    )
}

fn sorted_g_idx(in_features: u64, group: u32) -> Vec<i32> {
    (0..in_features)
        .map(|index| (index / u64::from(group)) as i32)
        .collect()
}

#[test]
fn gptq_plan_is_transposed_and_exact() {
    let g_idx = sorted_g_idx(64, 32);
    let bytes = gptq_fixture(64, 32, 32, 4, Some(&g_idx));
    let file = parse(&bytes);
    let config = gptq_config(32, 4, true);
    assert_eq!(
        detect(&file, Some(config.as_bytes())).unwrap(),
        Format::Gptq
    );
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();

    assert_eq!(plan.format(), Format::Gptq);
    assert_eq!(plan.modules().len(), 1);
    let module = &plan.modules()[0];
    assert_eq!(module.name, "m");
    assert_eq!(module.in_features, 64);
    assert_eq!(module.out_features, 32);
    assert_eq!(module.group_size, 32);
    assert_eq!(module.bits, 4);
    assert!(module.mode.is_exact());

    let weight = entry(&plan, EntryRole::Weight);
    assert_eq!(weight.source, "m.qweight");
    assert_eq!(weight.target_name, "m.weight");
    assert_eq!(weight.source_dtype, StDtype::I32);
    assert_eq!(weight.source_shape, vec![64, 4]);
    assert_eq!(weight.source_bytes, 64 * 4 * 4);
    assert_eq!(weight.logical_elements, 64 * 32);
    assert_eq!(weight.target.dtype, TargetDtype::U32);
    assert_eq!(weight.target.shape, vec![32, 8]);
    assert_eq!(weight.permutation, Permutation::Transpose2d);

    let scales = entry(&plan, EntryRole::Scales);
    assert_eq!(scales.target.shape, vec![32, 2]);
    let zeros = entry(&plan, EntryRole::ZeroPoints);
    assert_eq!(zeros.target.shape, vec![32, 2]);
    assert_eq!(entry(&plan, EntryRole::GroupIndex).target.shape, vec![64]);
    assert_eq!(entry(&plan, EntryRole::Bias).target.shape, vec![32]);

    assert!(plan.total_source_bytes().unwrap() > 0);
    assert!(plan.total_target_bytes().unwrap() > 0);
    assert_eq!(plan.entry_count(), 5);
    assert_eq!(plan.cache_key().to_string().len(), 32);
}

#[test]
fn gptq_detection_requires_config_or_g_idx() {
    let without_g_idx = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&without_g_idx);
    assert!(matches!(
        detect(&file, None),
        Err(FormatError::AmbiguousFormat { candidates }) if candidates == ["gptq", "awq"]
    ));
    let with_g_idx = gptq_fixture(64, 32, 32, 4, Some(&sorted_g_idx(64, 32)));
    let file = parse(&with_g_idx);
    assert_eq!(detect(&file, None).unwrap(), Format::Gptq);
}

#[test]
fn gptq_rejects_malformed_checkpoints() {
    let config = gptq_config(32, 4, true);
    let without_g_idx = gptq_fixture(64, 32, 32, 4, None);
    assert!(matches!(
        expect_err(&without_g_idx, Some(config.as_bytes())),
        FormatError::ConfigMissing { field: "g_idx" }
    ));

    let mut shuffled = sorted_g_idx(64, 32);
    shuffled.swap(0, 40);
    let bytes = gptq_fixture(64, 32, 32, 4, Some(&shuffled));
    let file = parse(&bytes);
    let plan =
        plan(&file, Some(config.as_bytes())).expect("interleaved g_idx is a valid row permutation");
    plan.validate().unwrap();
    let weight = entry(&plan, EntryRole::Weight);
    match &weight.permutation {
        Permutation::TransposeGather { indices } => {
            assert_eq!(indices.len(), 64);
            assert!(weight.permutation.is_bijection());
        }
        other => panic!("expected transpose-gather, got {other:?}"),
    }

    let mut wrong_count = sorted_g_idx(64, 32);
    wrong_count[32] = 0;
    let bytes = gptq_fixture(64, 32, 32, 4, Some(&wrong_count));
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::GroupCountMismatch { .. }
    ));

    let missing_scales = build(&[
        t("m.qweight", "I32", &[64, 4], zeros("I32", &[64, 4])),
        t("m.qzeros", "I32", &[2, 4], zeros("I32", &[2, 4])),
    ]);
    assert!(matches!(
        expect_err(&missing_scales, Some(config.as_bytes())),
        FormatError::MissingTensor { role: "scales", .. }
    ));

    let bad_bits = gptq_config(32, 3, false);
    let bytes = gptq_fixture(64, 32, 32, 4, None);
    assert!(matches!(
        expect_err(&bytes, Some(bad_bits.as_bytes())),
        FormatError::UnsupportedBits { bits: 3 }
    ));

    let bad_group = gptq_config(48, 4, false);
    assert!(matches!(
        expect_err(&bytes, Some(bad_group.as_bytes())),
        FormatError::GroupNotDivisible { .. }
    ));

    let wrong_dtype = build(&[
        t("m.qweight", "F16", &[64, 4], zeros("F16", &[64, 4])),
        t("m.qzeros", "I32", &[2, 4], zeros("I32", &[2, 4])),
        t("m.scales", "F16", &[2, 32], zeros("F16", &[2, 32])),
    ]);
    assert!(matches!(
        expect_err(&wrong_dtype, Some(gptq_config(32, 4, false).as_bytes())),
        FormatError::UnexpectedDtype { .. }
    ));

    let wrong_zeros = build(&[
        t("m.qweight", "I32", &[64, 4], zeros("I32", &[64, 4])),
        t("m.qzeros", "I32", &[2, 3], zeros("I32", &[2, 3])),
        t("m.scales", "F16", &[2, 32], zeros("F16", &[2, 32])),
    ]);
    assert!(matches!(
        expect_err(&wrong_zeros, Some(gptq_config(32, 4, false).as_bytes())),
        FormatError::ShapeMismatch { .. }
    ));
}

// ---------------------------------------------------------------- AWQ

fn awq_config(group: u32, bits: u8) -> String {
    format!(
        "{{\"quantization_config\":{{\"quant_method\":\"awq\",\"bits\":{bits},\
         \"group_size\":{group},\"zero_point\":true}}}}"
    )
}

#[test]
fn awq_plan_matches_the_gptq_layout_without_g_idx() {
    let bytes = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&bytes);
    let config = awq_config(32, 4);
    assert_eq!(detect(&file, Some(config.as_bytes())).unwrap(), Format::Awq);
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();
    assert_eq!(plan.format(), Format::Awq);
    let module = &plan.modules()[0];
    assert!(module.mode.is_exact());
    assert_eq!(module.entries.len(), 4);
    assert_eq!(entry(&plan, EntryRole::Weight).target.shape, vec![32, 8]);
    assert_eq!(entry(&plan, EntryRole::Scales).target.shape, vec![32, 2]);
    assert_eq!(
        entry(&plan, EntryRole::ZeroPoints).target.shape,
        vec![32, 2]
    );
}

#[test]
fn awq_rejects_malformed_checkpoints() {
    let config = awq_config(32, 4);
    let without_zeros = build(&[
        t("m.qweight", "I32", &[64, 4], zeros("I32", &[64, 4])),
        t("m.scales", "F16", &[2, 32], zeros("F16", &[2, 32])),
    ]);
    assert!(matches!(
        expect_err(&without_zeros, Some(config.as_bytes())),
        FormatError::MissingTensor { role: "qzeros", .. }
    ));

    // AWQ shares GPTQ's signature, so no config is ambiguous.
    let bytes = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&bytes);
    assert!(matches!(
        detect(&file, None),
        Err(FormatError::AmbiguousFormat { .. })
    ));
}

// ---------------------------------------------------------------- EXL2

fn exl2_config(group: u32, bits: f64) -> String {
    format!(
        "{{\"quantization_config\":{{\"quant_method\":\"exl2\",\"bits\":{bits},\
         \"group_size\":{group}}}}}"
    )
}

fn rotation_perm(len: usize) -> (Vec<i32>, Vec<i32>) {
    let perm: Vec<i32> = (0..len).map(|i| ((i + 1) % len) as i32).collect();
    let inv: Vec<i32> = (0..len).map(|i| ((i + len - 1) % len) as i32).collect();
    (perm, inv)
}

fn exl2_fixture(
    in_features: u64,
    out_features: u64,
    bits: u64,
    group: u32,
    perm: &[i32],
    inv: &[i32],
    group_map: &[i32],
) -> Vec<u8> {
    let packed = in_features * bits / 16;
    let groups = in_features / u64::from(group);
    build(&[
        t(
            "m.q_weight",
            "I16",
            &[out_features, packed],
            zeros("I16", &[out_features, packed]),
        ),
        t(
            "m.q_scale",
            "F16",
            &[out_features, groups],
            zeros("F16", &[out_features, groups]),
        ),
        t("m.q_perm", "I32", &[in_features], i32s(perm)),
        t("m.q_invperm", "I32", &[in_features], i32s(inv)),
        t("m.group_map", "I32", &[groups], i32s(group_map)),
        t(
            "m.q_scale_max",
            "F16",
            &[out_features],
            zeros("F16", &[out_features]),
        ),
        t(
            "m.bias",
            "F16",
            &[out_features],
            zeros("F16", &[out_features]),
        ),
    ])
}

#[test]
fn exl2_plan_gathers_the_inverse_permutation() {
    let (perm, inv) = rotation_perm(64);
    let bytes = exl2_fixture(64, 32, 4, 32, &perm, &inv, &[0, 1]);
    let file = parse(&bytes);
    assert_eq!(detect(&file, None).unwrap(), Format::Exl2);
    let config = exl2_config(32, 4.0);
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();

    assert_eq!(plan.format(), Format::Exl2);
    let module = &plan.modules()[0];
    assert_eq!(module.bits, 4);
    assert_eq!(
        module.mode,
        PlanMode::Requantize(QuantTarget::Affine { group: 32, bits: 4 })
    );
    assert!(!module.mode.is_exact());

    let weight = entry(&plan, EntryRole::Weight);
    assert_eq!(weight.target.dtype, TargetDtype::U32);
    assert_eq!(weight.target.shape, vec![32, 8]);
    match &weight.permutation {
        Permutation::Gather { axis, indices } => {
            assert_eq!(*axis, 1);
            assert_eq!(indices.len(), 64);
            assert_eq!(indices, &inv.iter().map(|&i| i as u32).collect::<Vec<_>>());
            assert!(weight.permutation.is_bijection());
        }
        other => panic!("unexpected permutation {other:?}"),
    }
    assert_eq!(entry(&plan, EntryRole::Scales).target.shape, vec![32, 2]);
    assert_eq!(entry(&plan, EntryRole::Permutation).target.shape, vec![64]);
    assert_eq!(entry(&plan, EntryRole::GroupMap).target.shape, vec![2]);
    assert_eq!(entry(&plan, EntryRole::ScaleMax).target.shape, vec![32]);
}

#[test]
fn exl2_rejects_malformed_checkpoints() {
    let config = exl2_config(32, 4.0);
    let (perm, inv) = rotation_perm(64);

    let mut duplicate = perm.clone();
    duplicate[0] = 2;
    let bytes = exl2_fixture(64, 32, 4, 32, &duplicate, &inv, &[0, 1]);
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::PermutationInvalid { .. }
    ));

    let identity: Vec<i32> = (0..64).collect();
    let mut swapped = identity.clone();
    swapped.swap(0, 1);
    let bytes = exl2_fixture(64, 32, 4, 32, &identity, &swapped, &[0, 1]);
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::PermutationMismatch { .. }
    ));

    let bytes = exl2_fixture(64, 32, 4, 32, &perm, &inv, &[0, 5]);
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::GroupIndexInvalid { .. }
    ));

    // Rebuild with a 3-group scale table.
    let wrong_scale = build(&[
        t("m.q_weight", "I16", &[32, 16], zeros("I16", &[32, 16])),
        t("m.q_scale", "F16", &[32, 3], zeros("F16", &[32, 3])),
        t("m.q_perm", "I32", &[64], i32s(&perm)),
        t("m.q_invperm", "I32", &[64], i32s(&inv)),
        t("m.group_map", "I32", &[2], i32s(&[0, 1])),
    ]);
    assert!(matches!(
        expect_err(&wrong_scale, Some(config.as_bytes())),
        FormatError::ShapeMismatch { .. }
    ));

    // 15 packed int16 columns over 64 inputs is not a whole bit rate.
    let tensors = vec![
        t("m.q_weight", "I16", &[32, 15], zeros("I16", &[32, 15])),
        t("m.q_scale", "F16", &[32, 2], zeros("F16", &[32, 2])),
        t("m.q_perm", "I32", &[64], i32s(&perm)),
        t("m.q_invperm", "I32", &[64], i32s(&inv)),
        t("m.group_map", "I32", &[2], i32s(&[0, 1])),
    ];
    let bytes = build(&tensors);
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::BitsIncompatible { .. }
    ));

    let tensors = vec![
        t("m.q_weight", "I16", &[32, 16], zeros("I16", &[32, 16])),
        t("m.q_scale", "F16", &[32, 2], zeros("F16", &[32, 2])),
        t("m.q_invperm", "I32", &[64], i32s(&inv)),
        t("m.group_map", "I32", &[2], i32s(&[0, 1])),
    ];
    let bytes = build(&tensors);
    assert!(matches!(
        expect_err(&bytes, Some(config.as_bytes())),
        FormatError::MissingTensor { role: "q_perm", .. }
    ));
}

// ---------------------------------------------------------------- FP8

fn fp8_config(fmt: &str) -> String {
    format!("{{\"quantization_config\":{{\"quant_method\":\"fp8\",\"fmt\":\"{fmt}\"}}}}")
}

fn fp8_fixture(dtype: &'static str) -> Vec<u8> {
    build(&[
        t("m.weight", dtype, &[32, 64], zeros(dtype, &[32, 64])),
        t("m.weight_scale", "F32", &[1], zeros("F32", &[1])),
        t("m.bias", "F16", &[32], zeros("F16", &[32])),
    ])
}

#[test]
fn fp8_plan_dequantizes_exactly_to_f16() {
    let bytes = fp8_fixture("F8_E4M3");
    let file = parse(&bytes);
    assert_eq!(detect(&file, None).unwrap(), Format::Fp8);
    let config = fp8_config("e4m3");
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();

    assert_eq!(plan.format(), Format::Fp8);
    let module = &plan.modules()[0];
    assert_eq!(
        module.mode,
        PlanMode::Dequantize {
            to: TargetDtype::F16
        }
    );
    assert!(module.mode.is_exact());
    let weight = entry(&plan, EntryRole::Weight);
    assert_eq!(weight.target.dtype, TargetDtype::F16);
    assert_eq!(weight.target.shape, vec![32, 64]);
    assert_eq!(weight.permutation, Permutation::Identity);
    assert_eq!(
        entry(&plan, EntryRole::Scales).target.dtype,
        TargetDtype::F32
    );
    assert_eq!(entry(&plan, EntryRole::Bias).target.shape, vec![32]);
}

#[test]
fn fp8_rejects_malformed_checkpoints() {
    let config = fp8_config("e4m3");
    let both_scales = build(&[
        t(
            "m.weight",
            "F8_E4M3",
            &[32, 64],
            zeros("F8_E4M3", &[32, 64]),
        ),
        t("m.weight_scale", "F32", &[1], zeros("F32", &[1])),
        t("m.scale_weight", "F32", &[1], zeros("F32", &[1])),
    ]);
    assert!(matches!(
        expect_err(&both_scales, Some(config.as_bytes())),
        FormatError::UnexpectedTensor { .. }
    ));

    let missing_scale = build(&[t(
        "m.weight",
        "F8_E4M3",
        &[32, 64],
        zeros("F8_E4M3", &[32, 64]),
    )]);
    assert!(matches!(
        expect_err(&missing_scale, Some(config.as_bytes())),
        FormatError::MissingTensor {
            role: "weight_scale",
            ..
        }
    ));

    let bad_scale = build(&[
        t(
            "m.weight",
            "F8_E4M3",
            &[32, 64],
            zeros("F8_E4M3", &[32, 64]),
        ),
        t("m.weight_scale", "F32", &[2], zeros("F32", &[2])),
    ]);
    assert!(matches!(
        expect_err(&bad_scale, Some(config.as_bytes())),
        FormatError::ShapeMismatch { .. }
    ));

    let bytes = fp8_fixture("F8_E4M3");
    let mismatch = fp8_config("e5m2");
    assert!(matches!(
        expect_err(&bytes, Some(mismatch.as_bytes())),
        FormatError::ConfigMismatch { field: "fmt", .. }
    ));

    let not_fp8 = build(&[
        t("m.weight", "F16", &[32, 64], zeros("F16", &[32, 64])),
        t("m.weight_scale", "F32", &[1], zeros("F32", &[1])),
    ]);
    assert!(matches!(
        expect_err(&not_fp8, Some(config.as_bytes())),
        FormatError::UnknownFormat
    ));
}

// ---------------------------------------------------------------- NF4

fn nf4_config(double_quant: bool, quant_type: &str) -> String {
    format!(
        "{{\"quantization_config\":{{\"quant_method\":\"bitsandbytes\",\
         \"quant_type\":\"{quant_type}\",\"double_quant\":{double_quant}}}}}"
    )
}

fn nf4_fixture(out_features: u64, in_bytes: u64) -> Vec<u8> {
    let elements = out_features * in_bytes * 2;
    let blocks = elements / 64;
    build(&[
        t(
            "m.weight",
            "U8",
            &[out_features, in_bytes],
            zeros("U8", &[out_features, in_bytes]),
        ),
        t("m.weight.absmax", "F32", &[blocks], zeros("F32", &[blocks])),
        t("m.weight.quant_map", "F32", &[16], zeros("F32", &[16])),
        t(
            "m.bias",
            "F16",
            &[out_features],
            zeros("F16", &[out_features]),
        ),
    ])
}

#[test]
fn nf4_plan_requantizes_at_the_native_block() {
    let bytes = nf4_fixture(32, 32);
    let file = parse(&bytes);
    assert_eq!(detect(&file, None).unwrap(), Format::Nf4);
    let config = nf4_config(false, "nf4");
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();

    assert_eq!(plan.format(), Format::Nf4);
    let module = &plan.modules()[0];
    assert_eq!(module.in_features, 64);
    assert_eq!(module.out_features, 32);
    assert_eq!(module.group_size, 64);
    assert_eq!(
        module.mode,
        PlanMode::Requantize(QuantTarget::Affine { group: 64, bits: 4 })
    );
    assert!(!module.mode.is_exact());

    let weight = entry(&plan, EntryRole::Weight);
    assert_eq!(weight.target.dtype, TargetDtype::U32);
    assert_eq!(weight.target.shape, vec![32, 8]);
    assert_eq!(entry(&plan, EntryRole::AbsMax).target.shape, vec![32]);
    assert_eq!(entry(&plan, EntryRole::QuantMap).target.shape, vec![16]);
    assert_eq!(entry(&plan, EntryRole::Bias).target.shape, vec![32]);
}

#[test]
fn nf4_rejects_malformed_checkpoints() {
    let config = nf4_config(false, "nf4");

    let bad_absmax = build(&[
        t("m.weight", "U8", &[32, 32], zeros("U8", &[32, 32])),
        t("m.weight.absmax", "F32", &[31], zeros("F32", &[31])),
    ]);
    assert!(matches!(
        expect_err(&bad_absmax, Some(config.as_bytes())),
        FormatError::ShapeMismatch { .. }
    ));

    let unaligned = build(&[
        t("m.weight", "U8", &[1, 1], zeros("U8", &[1, 1])),
        t("m.weight.absmax", "F32", &[0], zeros("F32", &[0])),
    ]);
    assert!(matches!(
        expect_err(&unaligned, Some(config.as_bytes())),
        FormatError::PlanInvalid { .. }
    ));

    let double = nf4_config(true, "nf4");
    let bytes = nf4_fixture(32, 32);
    assert!(matches!(
        expect_err(&bytes, Some(double.as_bytes())),
        FormatError::ConfigMissing {
            field: "quant_state.bitsandbytes__nf4"
        }
    ));

    let fp4 = nf4_config(false, "fp4");
    let file = parse(&bytes);
    assert!(matches!(
        detect(&file, Some(fp4.as_bytes())),
        Err(FormatError::UnsupportedQuantType {
            field: "quant_type",
            ..
        })
    ));

    let huge = build(&[
        t("m.weight", "U8", &[32, 32], zeros("U8", &[32, 32])),
        t("m.weight.absmax", "F32", &[32], zeros("F32", &[32])),
        t(
            "m.weight.quant_state.bitsandbytes__nf4",
            "U8",
            &[MAX_QUANT_STATE + 1],
            vec![0u8; (MAX_QUANT_STATE + 1) as usize],
        ),
    ]);
    assert!(matches!(
        expect_err(&huge, Some(config.as_bytes())),
        FormatError::QuantStateTooLarge { .. }
    ));

    let missing_absmax = build(&[t("m.weight", "U8", &[32, 32], zeros("U8", &[32, 32]))]);
    assert!(matches!(
        expect_err(&missing_absmax, Some(config.as_bytes())),
        FormatError::UnknownFormat
    ));
}

// ---------------------------------------------------------------- detection

#[test]
fn fp8_block_scales_use_the_declared_block_shape() {
    let block = build(&[
        t(
            "m.weight",
            "F8_E4M3",
            &[32, 64],
            zeros("F8_E4M3", &[32, 64]),
        ),
        t("m.weight_scale", "F32", &[2, 2], zeros("F32", &[2, 2])),
    ]);
    let file = parse(&block);
    let config = "{\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\",\
                  \"weight_block_size\":[16,32]}}";
    let plan = plan(&file, Some(config.as_bytes())).unwrap();
    plan.validate().unwrap();
    assert_eq!(entry(&plan, EntryRole::Scales).target.shape, vec![2, 2]);

    // A scalar scale does not satisfy a block declaration.
    let scalar = fp8_fixture("F8_E4M3");
    assert!(matches!(
        expect_err(&scalar, Some(config.as_bytes())),
        FormatError::ShapeMismatch { .. }
    ));
}

#[test]
fn detection_rejects_unknown_and_unsupported_configs() {
    let empty = build(&[]);
    let file = parse(&empty);
    assert!(matches!(
        detect(&file, None),
        Err(FormatError::UnknownFormat)
    ));

    let bytes = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&bytes);
    assert!(matches!(
        detect(
            &file,
            Some(b"{\"quantization_config\":{\"quant_method\":\"marlin\"}}")
        ),
        Err(FormatError::UnsupportedQuantType {
            field: "quant_method",
            ..
        })
    ));
    // A config document that is not JSON is rejected, not ignored.
    assert!(matches!(
        detect(&file, Some(b"not json")),
        Err(FormatError::InvalidJson { .. })
    ));
}

#[test]
fn config_without_quant_method_uses_field_hints() {
    let bytes = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&bytes);
    let gptq = "{\"bits\":4,\"group_size\":32,\"desc_act\":false,\"sym\":true}";
    assert_eq!(detect(&file, Some(gptq.as_bytes())).unwrap(), Format::Gptq);
    let plan = plan(&file, Some(gptq.as_bytes())).unwrap();
    plan.validate().unwrap();

    let awq = "{\"w_bit\":4,\"q_group_size\":32,\"zero_point\":true,\"version\":\"GEMM\"}";
    assert_eq!(detect(&file, Some(awq.as_bytes())).unwrap(), Format::Awq);

    // Without a method or a distinguishing field the answer stays ambiguous.
    assert!(matches!(
        detect(&file, Some(b"{\"bits\":4}")),
        Err(FormatError::AmbiguousFormat { .. })
    ));
}

#[test]
fn cache_key_is_deterministic_and_digest_sensitive() {
    let bytes = gptq_fixture(64, 32, 32, 4, None);
    let file = parse(&bytes);
    let config = gptq_config(32, 4, false);
    let first = plan(&file, Some(config.as_bytes())).unwrap();
    let second = plan(&file, Some(config.as_bytes())).unwrap();
    assert_eq!(first.cache_key(), second.cache_key());

    let digest = plan_with_digest(&file, Some(config.as_bytes()), [7u8; 32]).unwrap();
    assert_ne!(first.cache_key(), digest.cache_key());
    assert_eq!(digest.source_digest(), Some([7u8; 32]));

    let other = gptq_fixture(64, 32, 16, 4, None);
    let other_file = parse(&other);
    let other_plan = plan(&other_file, Some(gptq_config(16, 4, false).as_bytes())).unwrap();
    assert_ne!(first.cache_key(), other_plan.cache_key());
}

// ---------------------------------------------------------------- property

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[test]
fn gptq_plan_invariants_hold_for_random_shapes() {
    let inputs = [32u64, 64, 128];
    let outputs = [16u64, 32, 64];
    let groups = [16u32, 32, 64];
    let bitses = [2u8, 4, 8];
    let mut rng = Rng::new(0x1234_5678_9abc_def0);

    for _ in 0..80 {
        let in_features = inputs[rng.below(3) as usize];
        let out_features = outputs[rng.below(3) as usize];
        let bits = bitses[rng.below(3) as usize];
        let candidates: Vec<u32> = groups
            .iter()
            .copied()
            .filter(|group| in_features.is_multiple_of(u64::from(*group)))
            .collect();
        let group = candidates[rng.below(candidates.len() as u64) as usize];
        let with_g_idx = rng.below(2) == 0;
        let g_idx = with_g_idx.then(|| sorted_g_idx(in_features, group));
        let bytes = gptq_fixture(in_features, out_features, group, bits, g_idx.as_deref());
        let file = parse(&bytes);
        let config = gptq_config(group, bits, with_g_idx);
        let built = plan(&file, Some(config.as_bytes())).unwrap();
        built.validate().unwrap();
        assert_eq!(built.format(), Format::Gptq);
        assert_eq!(built.modules().len(), 1);
        let module = &built.modules()[0];
        assert_eq!(module.in_features, in_features);
        assert_eq!(module.out_features, out_features);
        assert_eq!(module.group_size, group);
        assert_eq!(module.bits, bits);

        for entry in &module.entries {
            let source_elements: u64 = entry.source_shape.iter().product();
            let source_bytes = source_elements * u64::from(entry.source_dtype.byte_width());
            assert_eq!(source_bytes, entry.source_bytes);
            let logical: u64 = entry.logical_shape.iter().product();
            assert_eq!(logical, entry.logical_elements);
            let target_bits =
                entry.target.n_elements().unwrap() * u64::from(entry.target.dtype.bit_width());
            let logical_bits = entry.logical_elements * u64::from(entry.target.bits_per_element);
            assert_eq!(target_bits, logical_bits);
            match &entry.permutation {
                Permutation::Gather { axis, indices } => {
                    assert_eq!(indices.len() as u64, entry.logical_shape[*axis as usize]);
                    let mut seen = vec![false; indices.len()];
                    for &index in indices {
                        assert!(!seen[index as usize]);
                        seen[index as usize] = true;
                    }
                }
                Permutation::TransposeGather { indices } => {
                    assert_eq!(indices.len() as u64, entry.logical_shape[0]);
                    let mut seen = vec![false; indices.len()];
                    for &index in indices {
                        assert!(!seen[index as usize]);
                        seen[index as usize] = true;
                    }
                }
                Permutation::Transpose2d => assert_eq!(entry.logical_shape.len(), 2),
                Permutation::Identity => {}
            }
        }

        let again = plan(&file, Some(config.as_bytes())).unwrap();
        assert_eq!(built.cache_key(), again.cache_key());
        assert_eq!(built.entry_count(), module.entries.len());
    }
}

fn synthetic_entry(source: &str, target: &str) -> PlanEntry {
    PlanEntry {
        source: source.to_owned(),
        role: EntryRole::Weight,
        source_dtype: StDtype::I32,
        source_shape: vec![8, 2],
        source_bytes: 64,
        logical_shape: vec![8, 8],
        logical_elements: 64,
        target_name: target.to_owned(),
        target: TargetSpec {
            dtype: TargetDtype::U32,
            shape: vec![8, 1],
            bits_per_element: 4,
        },
        permutation: Permutation::Identity,
    }
}

fn synthetic_module(entries: Vec<PlanEntry>) -> ModulePlan {
    ModulePlan {
        name: "m".to_owned(),
        in_features: 8,
        out_features: 8,
        group_size: 8,
        bits: 4,
        mode: PlanMode::ExactRepack(QuantTarget::Affine { group: 8, bits: 4 }),
        entries,
    }
}

fn synthetic_plan(entries: Vec<PlanEntry>) -> Result<RepackPlan, FormatError> {
    RepackPlan::new(Format::Gptq, vec![synthetic_module(entries)], None)
}

#[test]
fn plan_validator_rejects_broken_invariants() {
    let valid = synthetic_entry("m.qweight", "m.weight");
    synthetic_plan(vec![valid.clone()]).expect("baseline plan is valid");

    let mut wrong_bits = valid.clone();
    wrong_bits.target.bits_per_element = 8;
    assert!(matches!(
        synthetic_plan(vec![wrong_bits]),
        Err(FormatError::PlanInvalid { .. })
    ));

    let mut wrong_bytes = valid.clone();
    wrong_bytes.source_bytes = 63;
    assert!(matches!(
        synthetic_plan(vec![wrong_bytes]),
        Err(FormatError::PlanInvalid { .. })
    ));

    let mut bad_gather = valid.clone();
    bad_gather.permutation = Permutation::Gather {
        axis: 0,
        indices: vec![0; 8],
    };
    assert!(matches!(
        synthetic_plan(vec![bad_gather]),
        Err(FormatError::PermutationInvalid { .. })
    ));

    let mut short_gather = valid.clone();
    short_gather.permutation = Permutation::Gather {
        axis: 0,
        indices: vec![0, 1, 2],
    };
    assert!(matches!(
        synthetic_plan(vec![short_gather]),
        Err(FormatError::PlanInvalid { .. })
    ));

    let mut bad_transpose = valid.clone();
    bad_transpose.logical_shape = vec![2, 2, 16];
    bad_transpose.logical_elements = 64;
    bad_transpose.permutation = Permutation::Transpose2d;
    assert!(matches!(
        synthetic_plan(vec![bad_transpose]),
        Err(FormatError::PlanInvalid { .. })
    ));

    let duplicate_source = vec![
        synthetic_entry("m.qweight", "m.weight"),
        synthetic_entry("m.qweight", "m.other"),
    ];
    assert!(matches!(
        synthetic_plan(duplicate_source),
        Err(FormatError::PlanInvalid { .. })
    ));

    let duplicate_target = vec![
        synthetic_entry("m.a", "m.weight"),
        synthetic_entry("m.b", "m.weight"),
    ];
    assert!(matches!(
        synthetic_plan(duplicate_target),
        Err(FormatError::PlanInvalid { .. })
    ));

    assert!(matches!(
        RepackPlan::new(Format::Gptq, Vec::new(), None),
        Err(FormatError::PlanInvalid { .. })
    ));

    let mut zero_group = synthetic_module(vec![valid.clone()]);
    zero_group.group_size = 0;
    assert!(matches!(
        RepackPlan::new(Format::Gptq, vec![zero_group], None),
        Err(FormatError::PlanInvalid { .. })
    ));
}

#[test]
fn random_plans_never_panic_and_keep_keys_stable() {
    let mut rng = Rng::new(0x0dd0_5ea1);
    for _ in 0..200 {
        let source = format!("t{}", rng.below(1000));
        let target = format!("u{}", rng.below(1000));
        let mut entry = synthetic_entry(&source, &target);
        entry.target.shape = vec![8, 1 + rng.below(4)];
        let _ = synthetic_plan(vec![entry]);
    }
    // Deterministic keys for equal content.
    let first = synthetic_plan(vec![synthetic_entry("a", "b")]).unwrap();
    let second = synthetic_plan(vec![synthetic_entry("a", "b")]).unwrap();
    assert_eq!(first.cache_key(), second.cache_key());
    let third = synthetic_plan(vec![synthetic_entry("a", "c")]).unwrap();
    assert_ne!(first.cache_key(), third.cache_key());
    assert_eq!(CacheKey::from_parts(1, 2).as_bytes().len(), 16);
}
