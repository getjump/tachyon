use std::path::PathBuf;

use tachyon_core::Error;
use tachyon_formats::dequantize_q4_k;

use super::config::GlimmerConfig;
use super::fixture::{Rng, random_q4_k, tiny_builder, tiny_config, tiny_gguf};
use super::weights::{GlimmerFile, Q4Affine};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("glimmer-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open_err(bytes: &[u8], tag: &str) -> Error {
    let dir = TempDir::new(tag);
    let path = dir.write("m.gguf", bytes);
    match GlimmerFile::open(&path) {
        Ok(_) => panic!("{tag}: open succeeded"),
        Err(e) => e,
    }
}

fn same_values(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x == y, "value {i}: {x} != {y}");
    }
}

#[test]
fn q4_k_conversion_matches_the_reference_dequantizer() {
    let mut rng = Rng::new(7);
    for (rows, cols) in [(1, 256), (3, 512), (5, 1024), (2, 256 * 7)] {
        let bytes = random_q4_k(&mut rng, rows * cols / 256);
        let affine = Q4Affine::from_q4_k_threads(&bytes, rows, cols, 1).unwrap();
        same_values(&affine.dequantize(), &dequantize_q4_k(&bytes).unwrap());
    }
}

#[test]
fn q4_k_conversion_matches_for_all_scale_and_nibble_patterns() {
    let mut block = vec![0u8; 144];
    block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    for pattern in 0..=255u8 {
        for (i, b) in block[4..16].iter_mut().enumerate() {
            *b = pattern.wrapping_mul(i as u8 + 3) ^ (pattern >> 1);
        }
        for (i, b) in block[16..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(pattern | 1);
        }
        let affine = Q4Affine::from_q4_k_threads(&block, 1, 256, 1).unwrap();
        same_values(&affine.dequantize(), &dequantize_q4_k(&block).unwrap());
    }
}

#[test]
fn q4_k_codes_follow_the_column_order() {
    let mut block = vec![0u8; 144];
    block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for g in 0..4 {
        for l in 0..32 {
            let lo = ((g * 3 + l) % 16) as u8;
            let hi = ((g * 5 + l * 7 + 1) % 16) as u8;
            block[16 + 32 * g + l] = lo | (hi << 4);
        }
    }
    let a = Q4Affine::from_q4_k_threads(&block, 1, 256, 1).unwrap();
    let code = |col: usize| (a.codes[col / 8] >> (4 * (col % 8))) & 0xf;
    for g in 0..4 {
        for l in 0..32 {
            assert_eq!(code(64 * g + l), ((g * 3 + l) % 16) as u32);
            assert_eq!(code(64 * g + 32 + l), ((g * 5 + l * 7 + 1) % 16) as u32);
        }
    }
}

#[test]
fn threads_do_not_change_the_result() {
    let mut rng = Rng::new(11);
    let (rows, cols) = (37, 512);
    let bytes = random_q4_k(&mut rng, rows * cols / 256);
    let one = Q4Affine::from_q4_k_threads(&bytes, rows, cols, 1).unwrap();
    for threads in [2, 3, 8, 64] {
        assert_eq!(
            one,
            Q4Affine::from_q4_k_threads(&bytes, rows, cols, threads).unwrap()
        );
    }
}

#[test]
fn q4_k_conversion_rejects_bad_shapes() {
    let bytes = vec![0u8; 144];
    assert!(Q4Affine::from_q4_k(&bytes, 1, 255).is_err());
    assert!(Q4Affine::from_q4_k(&bytes, 2, 256).is_err());
    assert!(Q4Affine::from_q4_k(&bytes[..143], 1, 256).is_err());
    assert!(Q4Affine::from_q4_k(&bytes, 1, 0).is_err());
}

#[test]
fn opens_the_tiny_checkpoint() {
    let dir = TempDir::new("tiny");
    let path = dir.write("m.gguf", &tiny_gguf(1));
    let file = GlimmerFile::open(&path).unwrap();
    assert_eq!(file.config(), &tiny_config());
    assert_eq!(file.shape("blk.2.ffn_down.weight"), Some(&[256, 512][..]));
    let w = file.matrix("blk.0.attn_q.weight").unwrap();
    assert_eq!((w.rows, w.cols), (256, 256));
    assert_eq!(file.vector("blk.0.attn_q_norm.weight").unwrap().len(), 128);
    assert_eq!(file.vector("output_norm.weight").unwrap().len(), 256);
}

#[test]
fn tensor_conversion_matches_the_reference_on_a_file() {
    let bytes = tiny_gguf(5);
    let dir = TempDir::new("conv");
    let path = dir.write("m.gguf", &bytes);
    let file = GlimmerFile::open(&path).unwrap();
    let gguf = tachyon_formats::GgufFile::parse(&bytes).unwrap();
    let raw = gguf.tensor_data("blk.1.ffn_gate.weight").unwrap();
    same_values(
        &file.matrix("blk.1.ffn_gate.weight").unwrap().dequantize(),
        &dequantize_q4_k(raw).unwrap(),
    );
}

#[test]
fn a_directory_picks_the_one_model_file() {
    let dir = TempDir::new("dir");
    let bytes = tiny_gguf(2);
    dir.write("model.gguf", &bytes);
    dir.write("mmproj-vision.gguf", b"not a model");
    dir.write("dflash-drafter.gguf", b"not a model");
    dir.write("config.json", b"{}");
    let file = GlimmerFile::open(&dir.0).unwrap();
    assert_eq!(file.config().layers, 4);

    dir.write("second.gguf", &bytes);
    assert!(matches!(GlimmerFile::open(&dir.0), Err(Error::Io(m)) if m.contains("2 model")));

    let empty = TempDir::new("empty");
    empty.write("mmproj-x.gguf", b"x");
    assert!(matches!(GlimmerFile::open(&empty.0), Err(Error::Io(m)) if m.contains("no model")));
}

#[test]
fn truncated_files_fail_to_open() {
    let bytes = tiny_gguf(3);
    for cut in [0, 3, 12, 200, bytes.len() / 2, bytes.len() - 1] {
        let e = open_err(&bytes[..cut], "trunc");
        assert!(matches!(e, Error::Io(_)), "cut {cut}: {e}");
    }
}

#[test]
fn a_missing_tensor_is_named() {
    for name in [
        "blk.2.attn_gate.weight",
        "output.weight",
        "blk.3.post_ffw_norm.weight",
    ] {
        let mut b = tiny_builder(4);
        b.remove_tensor(name);
        let e = open_err(&b.build(), "missing");
        assert!(
            matches!(&e, Error::InvalidConfig(m) if m.contains(name)),
            "{e}"
        );
    }
}

#[test]
fn a_wrongly_typed_tensor_is_rejected() {
    let mut b = tiny_builder(4);
    b.tensor(
        "blk.1.attn_q.weight",
        &[256, 256],
        0,
        vec![0; 256 * 256 * 4],
    );
    let e = open_err(&b.build(), "type1");
    assert!(
        matches!(&e, Error::InvalidQuant(m) if m.contains("blk.1.attn_q.weight")),
        "{e}"
    );

    let mut b = tiny_builder(4);
    b.tensor("blk.1.attn_norm.weight", &[256], 12, vec![0; 144]);
    let e = open_err(&b.build(), "type2");
    assert!(
        matches!(&e, Error::InvalidQuant(m) if m.contains("blk.1.attn_norm.weight")),
        "{e}"
    );
}

#[test]
fn a_wrongly_shaped_tensor_is_rejected() {
    let mut b = tiny_builder(4);
    let mut rng = Rng::new(9);
    b.tensor(
        "blk.0.ffn_up.weight",
        &[256, 256],
        12,
        random_q4_k(&mut rng, 256),
    );
    let e = open_err(&b.build(), "shape");
    assert!(
        matches!(&e, Error::InvalidQuant(m) if m.contains("blk.0.ffn_up.weight")),
        "{e}"
    );
}

#[test]
fn accessors_reject_the_wrong_kind() {
    let dir = TempDir::new("kind");
    let path = dir.write("m.gguf", &tiny_gguf(6));
    let file = GlimmerFile::open(&path).unwrap();
    assert!(matches!(
        file.matrix("output_norm.weight"),
        Err(Error::InvalidQuant(_))
    ));
    assert!(matches!(
        file.vector("output.weight"),
        Err(Error::InvalidQuant(_))
    ));
    assert!(matches!(file.matrix("nope"), Err(Error::InvalidConfig(_))));
    assert!(matches!(file.vector("nope"), Err(Error::InvalidConfig(_))));
}

#[test]
fn missing_or_wrong_metadata_is_rejected() {
    for key in [
        "muse-glimmer.block_count",
        "muse-glimmer.attention.sliding_window_pattern",
        "tokenizer.ggml.bos_token_id",
        "muse-glimmer.logit_scale",
    ] {
        let mut b = tiny_builder(4);
        b.remove_key(key);
        let e = open_err(&b.build(), "meta");
        assert!(
            matches!(&e, Error::InvalidConfig(m) if m.contains(key.rsplit('.').next().unwrap())),
            "{key}: {e}"
        );
    }
    let mut b = tiny_builder(4);
    b.string("general.architecture", "llama");
    assert!(matches!(
        open_err(&b.build(), "arch"),
        Error::InvalidConfig(_)
    ));

    let mut b = tiny_builder(4);
    b.bools(
        "muse-glimmer.attention.sliding_window_pattern",
        &[true, false],
    );
    assert!(matches!(
        open_err(&b.build(), "pattern"),
        Error::InvalidConfig(_)
    ));

    let mut b = tiny_builder(4);
    b.string("muse-glimmer.block_count", "4");
    assert!(matches!(
        open_err(&b.build(), "type"),
        Error::InvalidConfig(_)
    ));
}

#[test]
fn json_config_rejects_other_architectures() {
    assert!(GlimmerConfig::from_json_str("{}").is_err());
    assert!(GlimmerConfig::from_json_str("not json").is_err());
}

/// `TACHYON_RUN_GLIMMER=1 TACHYON_GLIMMER_DIR=<dir or .gguf> cargo test -p
/// tachyon-model --no-default-features --release --lib real_checkpoint --
/// --ignored --nocapture`
#[test]
#[ignore]
fn real_checkpoint_opens_and_converts_exactly() {
    if std::env::var_os("TACHYON_RUN_GLIMMER").is_none() {
        eprintln!("skipped: TACHYON_RUN_GLIMMER is not set");
        return;
    }
    let path = std::env::var_os("TACHYON_GLIMMER_DIR").expect("TACHYON_GLIMMER_DIR");
    let file = GlimmerFile::open(std::path::Path::new(&path)).unwrap();
    let c = file.config().clone();
    eprintln!("{c:?}");
    assert_eq!((c.layers, c.hidden, c.vocab), (52, 6656, 202048));
    assert_eq!(c.eos, vec![200001, 200008]);

    let resolved = if std::path::Path::new(&path).is_dir() {
        std::fs::read_dir(&path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "gguf"))
            .unwrap()
    } else {
        PathBuf::from(&path)
    };
    let raw_file = std::fs::File::open(resolved).unwrap();
    let map = unsafe { memmap2::Mmap::map(&raw_file) }.unwrap();
    let gguf = tachyon_formats::GgufFile::parse(&map).unwrap();
    for name in ["blk.0.attn_k.weight", "blk.51.ffn_down.weight"] {
        let raw = gguf.tensor_data(name).unwrap();
        same_values(
            &file.matrix(name).unwrap().dequantize(),
            &dequantize_q4_k(raw).unwrap(),
        );
    }
    let start = std::time::Instant::now();
    let mut matrices = 0;
    let mut weights = 0usize;
    let names: Vec<String> = (0..c.layers)
        .flat_map(|l| {
            [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_gate",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ]
            .map(|s| format!("blk.{l}.{s}.weight"))
        })
        .chain(["token_embd.weight".to_owned(), "output.weight".to_owned()])
        .collect();
    for name in &names {
        let m = file.matrix(name).unwrap();
        weights += m.rows * m.cols;
        matrices += 1;
    }
    eprintln!(
        "converted {matrices} matrices, {weights} weights in {:.2}s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(matrices, 418);
    let norm = file.vector("blk.0.attn_q_norm.weight").unwrap();
    assert_eq!(norm.len(), 128);
}
