//! Steering / ablation vectors for the `add_intervention` control op.
//!
//! Inline arrays are the normal form. The `path` form reads `.npy` or `.json`
//! files only from the directory named by `TACHYON_MCP_DATA_DIR`; without it
//! the form is refused. Paths are canonicalized and must stay inside that
//! directory (no `..`, absolute paths or symlinks leading out). Refusals and
//! read failures return one generic message; details go to the server log.

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::engine::f16_to_f32;

pub const DATA_DIR_ENV: &str = "TACHYON_MCP_DATA_DIR";
pub const MAX_VECTOR: usize = 1 << 20;
/// Largest vector file: `MAX_VECTOR` f32 values plus a generous header.
pub const MAX_VECTOR_FILE: u64 = (MAX_VECTOR as u64) * 4 + 4096;

const REFUSED: &str = "vector file refused: pass a .npy or .json file name inside the server's \
     vector directory (TACHYON_MCP_DATA_DIR), or pass 'vector' inline";

fn data_dir() -> Option<PathBuf> {
    std::env::var_os(DATA_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn numbers(values: &[Value], key: &str) -> Result<Vec<f32>, String> {
    if values.len() > MAX_VECTOR {
        return Err(format!("{key} has more than {MAX_VECTOR} values"));
    }
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|f| f as f32)
                .ok_or(format!("{key} must be numbers"))
        })
        .collect()
}

/// Inline `key` array, or `path` relative to the configured data directory.
pub(crate) fn load_vector(args: &Value, key: &str) -> Result<Vec<f32>, String> {
    if let Some(values) = args.get(key).and_then(Value::as_array) {
        return numbers(values, key);
    }
    let Some(path) = args.get("path").and_then(Value::as_str) else {
        return Err(format!("pass '{key}' as an array of numbers"));
    };
    let Some(dir) = data_dir() else {
        return Err(format!(
            "the 'path' form is disabled: pass '{key}' inline, or start the server with \
             {DATA_DIR_ENV} set to a vector directory"
        ));
    };
    read_vector_file(&dir, path)
}

/// Read `name` from inside `dir`. Every failure maps to [`REFUSED`] for the
/// caller; the reason is logged server-side only.
pub(crate) fn read_vector_file(dir: &Path, name: &str) -> Result<Vec<f32>, String> {
    let refuse = |reason: &str| {
        eprintln!("tachyon: vector file {name:?} refused: {reason}");
        REFUSED.to_string()
    };
    let wanted = |p: &Path| {
        p.extension()
            .and_then(|e| e.to_str())
            .filter(|e| matches!(*e, "npy" | "json"))
            .map(str::to_string)
    };
    if wanted(Path::new(name)).is_none() {
        return Err(refuse("extension is not .npy or .json"));
    }
    let root = dir
        .canonicalize()
        .map_err(|e| refuse(&format!("data dir {}: {e}", dir.display())))?;
    let resolved = root
        .join(name)
        .canonicalize()
        .map_err(|e| refuse(&e.to_string()))?;
    if !resolved.starts_with(&root) {
        return Err(refuse(&format!(
            "resolves outside the data dir to {}",
            resolved.display()
        )));
    }
    // A symlink inside the directory may point at another inside file; the
    // target must still be a vector file.
    let Some(ext) = wanted(&resolved) else {
        return Err(refuse("target extension is not .npy or .json"));
    };
    let file = std::fs::File::open(&resolved).map_err(|e| refuse(&e.to_string()))?;
    let meta = file.metadata().map_err(|e| refuse(&e.to_string()))?;
    if !meta.is_file() {
        return Err(refuse("not a regular file"));
    }
    if meta.len() > MAX_VECTOR_FILE {
        return Err(refuse(&format!(
            "{} bytes exceeds {MAX_VECTOR_FILE}",
            meta.len()
        )));
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_VECTOR_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| refuse(&e.to_string()))?;
    if bytes.len() as u64 > MAX_VECTOR_FILE {
        return Err(refuse("file grew past the size limit while reading"));
    }
    let parsed = if ext == "json" {
        serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.as_array().map(|a| numbers(a, "vector")))
            .unwrap_or(Err("not a JSON array of numbers".to_string()))
    } else {
        parse_npy(&bytes)
    };
    parsed.map_err(|e| {
        eprintln!("tachyon: vector file {name:?} unreadable: {e}");
        "vector file is not a 1-D float32/float16 .npy or a JSON array of numbers".to_string()
    })
}

/// A 1-D little-endian `<f4` or `<f2` `.npy`. Errors never quote the header.
pub(crate) fn parse_npy(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an .npy file".into());
    }
    let (header_len, start): (usize, usize) = match bytes[6] {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        _ => return Err("unsupported or truncated .npy version".into()),
    };
    let end = start
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or("truncated .npy header")?;
    let header = std::str::from_utf8(&bytes[start..end]).map_err(|_| "header is not UTF-8")?;
    if header.contains("'fortran_order': True") {
        return Err("fortran-ordered arrays are not supported".into());
    }
    let data = &bytes[end..];
    let values: Vec<f32> = if header.contains("'<f4'") {
        if !data.len().is_multiple_of(4) {
            return Err("data length is not a multiple of 4".into());
        }
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else if header.contains("'<f2'") {
        if !data.len().is_multiple_of(2) {
            return Err("data length is not a multiple of 2".into());
        }
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    } else {
        return Err("dtype must be <f4 or <f2".into());
    };
    if values.len() > MAX_VECTOR {
        return Err(format!("more than {MAX_VECTOR} values"));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn npy(values: &[f32]) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        let mut header = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
            values.len()
        );
        while (10 + header.len() + 1) % 16 != 0 {
            header.push(' ');
        }
        header.push('\n');
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// `<tmp>/<case>/vectors` (the data dir) next to `<tmp>/<case>/secret.npy`.
    fn layout(case: &str) -> (PathBuf, PathBuf) {
        let base =
            std::env::temp_dir().join(format!("tachyon-vectors-{}-{case}", std::process::id()));
        let dir = base.join("vectors");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(base.join("secret.npy"), npy(&[42.0])).unwrap();
        std::fs::write(dir.join("ok.npy"), npy(&[1.5, -2.0])).unwrap();
        std::fs::write(dir.join("ok.json"), "[0.25, 4]").unwrap();
        (base, dir)
    }

    #[test]
    fn inline_vectors_load_and_path_form_needs_a_data_dir() {
        assert_eq!(
            load_vector(&json!({"vector": [1, 2.5]}), "vector").unwrap(),
            vec![1.0, 2.5]
        );
        assert!(load_vector(&json!({"vector": ["x"]}), "vector").is_err());
        if data_dir().is_none() {
            let err = load_vector(&json!({"path": "/etc/hosts"}), "vector").unwrap_err();
            assert!(err.contains("disabled"), "{err}");
            assert!(!err.contains("/etc"), "{err}");
        }
    }

    #[test]
    fn files_inside_the_data_dir_load() {
        let (_, dir) = layout("ok");
        assert_eq!(read_vector_file(&dir, "ok.npy").unwrap(), vec![1.5, -2.0]);
        assert_eq!(read_vector_file(&dir, "ok.json").unwrap(), vec![0.25, 4.0]);
    }

    #[test]
    fn traversal_and_absolute_paths_are_refused() {
        let (base, dir) = layout("traversal");
        for name in [
            "../secret.npy".to_string(),
            "./../secret.npy".to_string(),
            base.join("secret.npy").display().to_string(),
            "/etc/../etc/hosts.json".to_string(),
        ] {
            let err = read_vector_file(&dir, &name).unwrap_err();
            assert_eq!(err, REFUSED, "{name}");
            assert!(!err.contains("secret") && !err.contains("42"), "{err}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_cannot_escape_the_data_dir() {
        let (base, dir) = layout("symlink");
        let link = dir.join("escape.npy");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(base.join("secret.npy"), &link).unwrap();
        assert_eq!(read_vector_file(&dir, "escape.npy").unwrap_err(), REFUSED);

        let inner = dir.join("alias.npy");
        let _ = std::fs::remove_file(&inner);
        std::os::unix::fs::symlink(dir.join("ok.npy"), &inner).unwrap();
        assert_eq!(
            read_vector_file(&dir, "alias.npy").unwrap(),
            vec![1.5, -2.0]
        );

        let disguised = dir.join("hosts.npy");
        let _ = std::fs::remove_file(&disguised);
        std::fs::write(dir.join("notes.txt"), "1 2 3").unwrap();
        std::os::unix::fs::symlink(dir.join("notes.txt"), &disguised).unwrap();
        assert_eq!(read_vector_file(&dir, "hosts.npy").unwrap_err(), REFUSED);
    }

    #[test]
    fn other_extensions_are_refused() {
        let (_, dir) = layout("extension");
        std::fs::write(dir.join("raw.bin"), 1.0f32.to_le_bytes()).unwrap();
        for name in ["raw.bin", "ok", "ok.npy.txt", "ok.NPY"] {
            assert_eq!(read_vector_file(&dir, name).unwrap_err(), REFUSED, "{name}");
        }
    }

    #[test]
    fn truncated_or_malformed_npy_is_an_error_not_a_panic() {
        let good = npy(&[1.0, 2.0]);
        assert_eq!(parse_npy(&good).unwrap(), vec![1.0, 2.0]);

        let mut huge_header = good.clone();
        huge_header[8..10].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(parse_npy(&huge_header).unwrap_err().contains("truncated"));

        let mut v2 = b"\x93NUMPY\x02\x00".to_vec();
        v2.extend_from_slice(&[0xff, 0xff]);
        assert!(parse_npy(&v2).is_err());
        let mut v2_long = b"\x93NUMPY\x02\x00".to_vec();
        v2_long.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_npy(&v2_long).unwrap_err().contains("truncated"));

        assert!(parse_npy(&good[..good.len() - 1]).is_err());
        assert!(parse_npy(b"\x93NUMPY").is_err());
        assert!(parse_npy(b"not numpy at all").is_err());

        let (_, dir) = layout("truncated");
        std::fs::write(dir.join("cut.npy"), &huge_header).unwrap();
        let err = read_vector_file(&dir, "cut.npy").unwrap_err();
        assert!(!err.contains("descr"), "{err}");
    }
}
