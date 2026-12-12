//! `knobs.json` against the tree: the registry holds exactly the `TACHYON_*`
//! names the product sources mention, every stable knob is documented, and
//! the docs name no variable the registry lacks.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use tachyon_core::knobs::{MOVED, Stability, all};

const SOURCE_EXTS: &[&str] = &["rs", "cc", "h", "mm", "c", "cpp", "metal", "swift"];
const SKIP_DIRS: &[&str] = &["target", "tachyon-bench", "fuzz", "node_modules", ".git"];
const REGISTRY: &str = "tachyon-core/src/knobs.rs";
const DOCS: &[&str] = &[
    "README.md",
    "CONTRIBUTING.md",
    "docs/ABLATION.md",
    "docs/API.md",
    "docs/ARCHITECTURE.md",
    "docs/BACKENDS.md",
    "docs/CONFIG.md",
    "docs/MCP.md",
    "docs/MESH.md",
    "docs/NICE.md",
    "docs/RUN.md",
    "docs/ZAYA.md",
];

fn rust_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn names_in(text: &str, out: &mut BTreeSet<String>) {
    let bytes = text.as_bytes();
    let word = |b: u8| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_';
    let mut i = 0;
    while let Some(at) = text[i..].find("TACHYON_") {
        let start = i + at;
        let mut end = start + "TACHYON_".len();
        while end < bytes.len() && word(bytes[end]) {
            end += 1;
        }
        let name = &text[start..end];
        let before =
            start == 0 || !(word(bytes[start - 1]) || bytes[start - 1].is_ascii_lowercase());
        let after = end == bytes.len() || !bytes[end].is_ascii_lowercase();
        if before && after && !name.ends_with('_') {
            out.insert(name.to_string());
        }
        i = end;
    }
}

fn walk(dir: &Path, out: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if path.is_dir() {
            if !SKIP_DIRS.contains(&name.as_str()) {
                walk(&path, out);
            }
        } else if !path.ends_with(REGISTRY)
            && path
                .extension()
                .is_some_and(|e| SOURCE_EXTS.contains(&e.to_string_lossy().as_ref()))
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            names_in(&text, out);
        }
    }
}

fn registered() -> BTreeSet<String> {
    all().iter().map(|k| k.name.clone()).collect()
}

#[test]
fn registry_matches_the_sources() {
    let mut read = BTreeSet::new();
    walk(&rust_dir(), &mut read);
    let known = registered();
    let missing: Vec<_> = read.difference(&known).collect();
    let stale: Vec<_> = known.difference(&read).collect();
    assert!(
        missing.is_empty(),
        "read by the sources but not in tachyon-core/src/knobs.json: {missing:?}"
    );
    assert!(
        stale.is_empty(),
        "in knobs.json but read nowhere: {stale:?}"
    );
    for (old, _) in MOVED {
        assert!(!read.contains(*old), "{old} moved but still in the sources");
    }
}

#[test]
fn stable_knobs_are_documented_and_docs_name_only_knobs() {
    let root = rust_dir().join("..");
    let mut documented = BTreeSet::new();
    for doc in DOCS {
        let path = root.join(doc);
        if let Ok(text) = std::fs::read_to_string(&path) {
            names_in(&text, &mut documented);
        }
    }
    let known = registered();
    let unknown: Vec<_> = documented.difference(&known).collect();
    assert!(
        unknown.is_empty(),
        "documented but not in knobs.json: {unknown:?}"
    );
    let undocumented: Vec<_> = all()
        .iter()
        .filter(|k| k.stability == Stability::Stable && !documented.contains(&k.name))
        .map(|k| k.name.as_str())
        .collect();
    assert!(
        undocumented.is_empty(),
        "stable but in none of {DOCS:?}: {undocumented:?}"
    );
}
