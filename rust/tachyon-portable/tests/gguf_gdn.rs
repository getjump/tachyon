//! Run alone with TACHYON_RUN_QWEN4=1 and TACHYON_QWEN4_DIR pointing to
//! the Qwen4-35B-A3B UD-IQ4_XS shards.
use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

#[test]
fn gguf_greedy_prefixes() {
    if std::env::var("TACHYON_RUN_QWEN4").as_deref() != Ok("1") {
        return;
    }
    let mut staged = None;
    for backend in tachyon_portable::available() {
        let logits = check_backend(backend);
        match backend {
            "vulkan" => staged = Some(logits),
            "vulkan-resident" => {
                let baseline = staged.as_ref().expect("staged Vulkan runs first");
                assert_eq!(baseline.len(), logits.len());
                for (step, (a, b)) in baseline.iter().zip(&logits).enumerate() {
                    assert_eq!(a.len(), b.len());
                    if std::env::var("TACHYON_VULKAN_FUSED").as_deref() == Ok("1") {
                        for (&x, &y) in a.iter().zip(b) {
                            assert!((x - y).abs() <= 1e-4, "fused step {step}: {x} vs {y}");
                        }
                    } else {
                        assert!(a == b, "resident Vulkan changed logits at step {step}");
                    }
                }
            }
            _ => {}
        }
    }
}

fn check_backend(backend: &str) -> Vec<Vec<f32>> {
    let mut scores = Vec::new();
    let dir = tachyon_model::default_checkpoint_dir();
    let mut graph = PortableGraph::load(&dir, backend).unwrap();
    assert_eq!(graph.shape().family, "qwen4");
    let prompt = [
        248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198, 248068,
    ];
    // Unsloth b13146 with GGML_VK_DISABLE_MMVQ=1, temperature zero and
    // raw prompt IDs. Its default quantized matvec picks 6673 at index 6.
    let full = [
        760, 1156, 369, 9859, 264, 4145, 33633, 3296, 25, 328, 3710, 369, 220, 17, 10, 17, 7285,
        561, 4087, 369, 220, 19, 13, 353, 1220, 1066, 4087, 5774, 321, 3413, 284, 943, 13,
    ];
    // CPU llama.cpp b13146 reference covers seven single-prompt tokens
    // and the initial six tokens of the longer prompt.
    let long = if backend.starts_with("vulkan") {
        &full[..]
    } else {
        &full[..6]
    };
    for (ids, expected) in [
        (
            &prompt[..1],
            &[25, 271, 550, 226836, 271, 247458, 15303][..],
        ),
        (&prompt[..], long),
    ] {
        graph.reset();
        for (i, &token) in expected.iter().enumerate() {
            let logits = if i == 0 {
                graph.prefill(ids).unwrap()
            } else {
                graph.decode(expected[i - 1]).unwrap()
            };
            let (best, _) = logits
                .iter()
                .enumerate()
                .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
                .unwrap();
            assert_eq!(best as u32, token, "{backend} at index {i}");
            scores.push(logits);
        }
    }
    scores
}
