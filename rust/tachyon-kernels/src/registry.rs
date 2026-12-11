//! Measurement cache keyed by `(device, OS, MLX, kernel, shape)`.
//!
//! A kernel's verdict is machine-specific: the same MSL can be +10% on one chip
//! and negative on another, and an MLX upgrade can move the baseline underneath
//! it. The registry keeps every interleaved A/B measurement under the full key,
//! so [`Registry::best`] never compares across machines, OS versions, MLX
//! versions, kernels, or problem shapes.
//!
//! Device and MLX version are read from `TACHYON_DEVICE` / `TACHYON_MLX_VERSION`
//! when the caller has them (the engine's probe fills these); otherwise the
//! key records `unknown-*` rather than guessing.

use std::collections::BTreeMap;

use crate::gate;

/// Problem shape. Unused axes are zero, which keeps one comparable key type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct ShapeKey {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl ShapeKey {
    /// Matmul-shaped kernel: `m x n x k`.
    pub fn matmul(m: u32, n: u32, k: u32) -> Self {
        Self { m, n, k }
    }

    /// Elementwise/vector kernel over a 2-D tensor: `rows x dim`.
    pub fn vector(rows: u32, dim: u32) -> Self {
        Self {
            m: rows,
            n: dim,
            k: 0,
        }
    }

    /// Canonical text form, for logs and cache files.
    pub fn tag(self) -> String {
        format!("{}x{}x{}", self.m, self.n, self.k)
    }
}

/// The machine a measurement belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Environment {
    pub device: String,
    pub os: String,
    pub mlx: String,
}

impl Environment {
    /// Reads the host's tags; the engine overrides `device`/`mlx` from its probe.
    pub fn host() -> Self {
        Self {
            device: std::env::var("TACHYON_DEVICE")
                .unwrap_or_else(|_| "unknown-device".to_string()),
            os: os_tag(),
            mlx: std::env::var("TACHYON_MLX_VERSION").unwrap_or_else(|_| "unknown-mlx".to_string()),
        }
    }
}

fn os_tag() -> String {
    let release = std::process::Command::new("uname")
        .arg("-r")
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_default();
    let base = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    if release.is_empty() {
        base
    } else {
        format!("{base}-{release}")
    }
}

/// One cache entry: environment + kernel + shape.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KernelKey {
    pub device: String,
    pub os: String,
    pub mlx: String,
    pub kernel: &'static str,
    pub shape: ShapeKey,
}

impl KernelKey {
    pub fn new(env: &Environment, kernel: &'static str, shape: ShapeKey) -> Self {
        Self {
            device: env.device.clone(),
            os: env.os.clone(),
            mlx: env.mlx.clone(),
            kernel,
            shape,
        }
    }
}

/// A measured variant of one kernel at one shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    /// Human-readable variant, e.g. `"tile_m16+tgmem"`.
    pub variant: &'static str,
    /// End-to-end milliseconds per decode step, or the gated metric.
    pub ms: f64,
    /// Interleaved A/B reps behind `ms`.
    pub reps: u32,
    /// `None` means the kernel cleared [`gate::decide`].
    pub rejected: Option<gate::Reject>,
}

impl Measurement {
    pub fn new(variant: &'static str, ms: f64, reps: u32, delta_pct: f64, parity_ok: bool) -> Self {
        Self {
            variant,
            ms,
            reps,
            rejected: gate::decide(delta_pct, reps, parity_ok).err(),
        }
    }

    pub fn kept(&self) -> bool {
        self.rejected.is_none()
    }
}

/// Measurements grouped by full key.
#[derive(Default, Debug)]
pub struct Registry {
    entries: BTreeMap<KernelKey, Vec<Measurement>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, key: KernelKey, measurement: Measurement) {
        self.entries.entry(key).or_default().push(measurement);
    }

    pub fn measurements(&self, key: &KernelKey) -> &[Measurement] {
        self.entries.get(key).map_or(&[], Vec::as_slice)
    }

    /// Fastest kept variant for the key; rejected variants never win.
    pub fn best(&self, key: &KernelKey) -> Option<&Measurement> {
        self.entries
            .get(key)?
            .iter()
            .filter(|measurement| measurement.kept())
            .min_by(|a, b| a.ms.total_cmp(&b.ms))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> Environment {
        Environment {
            device: "applegpu_g16s".to_string(),
            os: "macos-25.6".to_string(),
            mlx: "0.32.4".to_string(),
        }
    }

    #[test]
    fn keys_are_disjoint_across_environment_kernel_and_shape() {
        let e = env();
        let a = KernelKey::new(
            &e,
            crate::dispatch::TILE_M8,
            ShapeKey::matmul(8, 4096, 4096),
        );
        let b = KernelKey::new(
            &env(),
            crate::dispatch::TILE_M16,
            ShapeKey::matmul(8, 4096, 4096),
        );
        let c = KernelKey::new(
            &env(),
            crate::dispatch::TILE_M8,
            ShapeKey::matmul(16, 4096, 4096),
        );
        let mut other = env();
        other.mlx = "0.32.5".to_string();
        let d = KernelKey::new(
            &other,
            crate::dispatch::TILE_M8,
            ShapeKey::matmul(8, 4096, 4096),
        );

        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_eq!(a.shape.tag(), "8x4096x4096");
        assert_eq!(ShapeKey::vector(8, 64).tag(), "8x64x0");
    }

    #[test]
    fn best_skips_rejected_variants() {
        let e = env();
        let key = KernelKey::new(
            &e,
            crate::dispatch::TILE_M16,
            ShapeKey::matmul(16, 4096, 4096),
        );
        let mut registry = Registry::new();
        registry.record(
            key.clone(),
            Measurement::new("baseline", 10.0, 5, 0.0, true),
        );
        registry.record(key.clone(), Measurement::new("tile_m16", 9.5, 5, 7.0, true));
        registry.record(
            key.clone(),
            Measurement::new("tile_m16_fast", 8.0, 5, 2.0, true),
        );

        let best = registry.best(&key).expect("a kept variant");
        assert_eq!(best.variant, "tile_m16");
        assert_eq!(registry.measurements(&key).len(), 3);
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn best_is_per_key_not_global() {
        let e = env();
        let small = KernelKey::new(
            &e,
            crate::dispatch::TILE_M8,
            ShapeKey::matmul(8, 4096, 4096),
        );
        let large = KernelKey::new(
            &e,
            crate::dispatch::TILE_M16,
            ShapeKey::matmul(16, 4096, 4096),
        );
        let mut registry = Registry::new();
        registry.record(small.clone(), Measurement::new("a", 1.0, 5, 6.0, true));
        registry.record(large.clone(), Measurement::new("b", 2.0, 5, 6.0, true));
        assert_eq!(registry.best(&small).unwrap().ms, 1.0);
        assert_eq!(registry.best(&large).unwrap().ms, 2.0);
    }

    #[test]
    fn host_environment_is_tagged() {
        let env = Environment::host();
        assert!(!env.os.is_empty());
        assert!(!env.device.is_empty());
        assert!(!env.mlx.is_empty());
    }
}
