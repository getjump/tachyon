//! Source-based dispatch through `tachyon_mlx::metal_kernel`.
//!
//! `tachyon.metallib` is a build artifact; MLX's `fast::metal_kernel` instead
//! JIT-compiles an MSL *body* and generates the function signature from the
//! input names, output names and dtypes at launch. This module keeps the same
//! bodies the metallib is built from (`src/kernels/*_body.inc`) and adds the
//! dispatch registry:
//!
//! | [`KernelKind`] | MLX name | inputs | output | template |
//! |---|---|---|---|---|
//! | `Swiglu` | `swiglu_gate_up` | `gate_up`, `rows`, `hidden` | `out` | — |
//! | `TileM8` | `qmm_tile_m8` | `x`, `w`, `rows`, `cols`, `kdim` | `y` | `TM = 8` |
//! | `TileM16` | `qmm_tile_m16` | same | `y` | `TM = 16` |
//! | `KvDequant` | `kv_dequant_8bit` | `packed`, `scales`, `biases`, `rows`, `dim`, `group_size` | `out` | — |
//!
//! Shape scalars travel as one-element `u32` arrays because MLX passes any
//! input with fewer than eight elements in the `constant` address space and
//! types it from the array; the shared body reads `rows[0]`. The tile's `TM` is
//! a real integer template argument, so both M variants share one body and one
//! source hash but compile to distinct kernels.
//!
//! # Grid contract
//!
//! [`tachyon_mlx::MetalKernel::apply`] dispatches *threads*
//! (`dispatchThreads`), while the metallib shim dispatches *threadgroups*.
//! [`KernelDispatch`] converts the plans in [`crate::dispatch`] accordingly: a
//! tile's grid is `threadgroups * threads_per_threadgroup`, an elementwise
//! kernel's grid is its element count.
//!
//! # Gate
//!
//! Source dispatch does not change the end-to-end decision: every spec carries
//! [`Gate::Reject`] ([`crate::gate::SOURCE_GATE`]) until a +3% interleaved A/B
//! measurement exists, so the engine must not wire these kernels into the graph.

use tachyon_core::{DType, Error};
use tachyon_mlx::{
    MetalKernel, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg, metal_available,
    metal_kernel,
};

use crate::dispatch::{self, KvPlan, TileKernel, TilePlan};
use crate::gate::Gate;

/// Shared SwiGLU body; the metallib wrapper `#include`s the same file.
pub const SWIGLU_BODY: &str = include_str!("kernels/swiglu_body.inc");
/// Shared small-M tile body; the metallib wrapper `#include`s the same file.
pub const QMM_TILE_BODY: &str = include_str!("kernels/qmm_tile_body.inc");
/// Shared KV dequant body; the metallib wrapper `#include`s the same file.
pub const KV_DEQUANT_BODY: &str = include_str!("kernels/kv_dequant_body.inc");

/// Threads per threadgroup for the one-thread-per-element kernels.
pub const WIDE_THREADS: u32 = crate::dispatch::WIDE_THREADS;

/// One kernel in the source dispatch registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    /// MLX kernel name; identical to the metallib symbol.
    pub name: &'static str,
    /// Input names, in the order [`KernelDispatch`] binds them.
    pub input_names: &'static [&'static str],
    /// Output names.
    pub output_names: &'static [&'static str],
    /// MSL body compiled by `metal_kernel` (no signature, no includes).
    pub body: &'static str,
    /// `TM` template value for the tile kernels.
    pub tile_m: Option<u32>,
    /// End-to-end verdict for this dispatch.
    pub gate: Gate,
}

impl KernelSpec {
    /// Template arguments passed to [`tachyon_mlx::MetalKernel::apply`].
    pub fn template_args(self) -> Vec<(&'static str, TemplateArg)> {
        match self.tile_m {
            Some(m) => vec![("TM", TemplateArg::Int(m as i32))],
            None => Vec::new(),
        }
    }
}

/// The four kernels the registry can dispatch from source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KernelKind {
    Swiglu,
    TileM8,
    TileM16,
    KvDequant,
}

impl KernelKind {
    /// Every dispatchable kernel, in registry order.
    pub const REGISTRY: [KernelKind; 4] = [
        KernelKind::Swiglu,
        KernelKind::TileM8,
        KernelKind::TileM16,
        KernelKind::KvDequant,
    ];

    /// Registry entry for this kernel.
    pub fn spec(self) -> KernelSpec {
        match self {
            KernelKind::Swiglu => KernelSpec {
                name: dispatch::SWIGLU,
                input_names: &["gate_up", "rows", "hidden"],
                output_names: &["out"],
                body: SWIGLU_BODY,
                tile_m: None,
                gate: crate::gate::SOURCE_GATE,
            },
            KernelKind::TileM8 => KernelSpec {
                name: dispatch::TILE_M8,
                input_names: &["x", "w", "rows", "cols", "kdim"],
                output_names: &["y"],
                body: QMM_TILE_BODY,
                tile_m: Some(8),
                gate: crate::gate::SOURCE_GATE,
            },
            KernelKind::TileM16 => KernelSpec {
                name: dispatch::TILE_M16,
                input_names: &["x", "w", "rows", "cols", "kdim"],
                output_names: &["y"],
                body: QMM_TILE_BODY,
                tile_m: Some(16),
                gate: crate::gate::SOURCE_GATE,
            },
            KernelKind::KvDequant => KernelSpec {
                name: dispatch::KV_DEQUANT,
                input_names: &["packed", "scales", "biases", "rows", "dim", "group_size"],
                output_names: &["out"],
                body: KV_DEQUANT_BODY,
                tile_m: None,
                gate: crate::gate::SOURCE_GATE,
            },
        }
    }

    /// The metallib symbol this kernel dispatches.
    pub fn symbol(self) -> &'static str {
        self.spec().name
    }

    /// Registry lookup by symbol.
    pub fn from_symbol(symbol: &str) -> Option<Self> {
        Self::REGISTRY
            .into_iter()
            .find(|kind| kind.symbol() == symbol)
    }

    /// The tile kernel this kind selects, if it is a tile kernel.
    pub fn tile_kernel(self) -> Option<TileKernel> {
        match self {
            KernelKind::TileM8 => Some(TileKernel::M8),
            KernelKind::TileM16 => Some(TileKernel::M16),
            _ => None,
        }
    }

    /// Registry kind for a tile plan.
    pub fn from_tile_kernel(kernel: TileKernel) -> Self {
        match kernel {
            TileKernel::M8 => KernelKind::TileM8,
            TileKernel::M16 => KernelKind::TileM16,
        }
    }
}

/// Whether a Metal device exists for the source path.
pub fn device_ready() -> bool {
    metal_available()
}

/// A compiled source kernel, ready to launch.
///
/// `metal_kernel` builds the MSL library lazily on first launch and caches it by
/// source hash, so compiling once per worker and reusing the handle is the
/// intended use. `MetalKernel` is `!Send`/`!Sync`, so the handle stays on the
/// inference thread.
pub struct KernelDispatch {
    kind: KernelKind,
    kernel: MetalKernel,
}

impl KernelDispatch {
    /// Compile the registry body for `kind` on the current GPU.
    pub fn compile(kind: KernelKind) -> Result<Self, Error> {
        if !metal_available() {
            return Err(Error::Mlx(
                "source kernel dispatch needs a Metal device".into(),
            ));
        }
        let spec = kind.spec();
        let kernel = metal_kernel(
            spec.name,
            spec.input_names,
            spec.output_names,
            spec.body,
            &MetalKernelOptions::default(),
        )?;
        Ok(Self { kind, kernel })
    }

    /// Which registry entry this handle runs.
    pub fn kind(&self) -> KernelKind {
        self.kind
    }

    /// End-to-end verdict for this kernel ([`Gate::Reject`] until measured).
    pub fn gate(&self) -> Gate {
        self.kind.spec().gate
    }

    /// `out[rows, hidden] = silu(gate_up[:, :hidden]) * gate_up[:, hidden:]`.
    ///
    /// `gate_up` is `[rows, 2 * hidden]` f32; the output is `[rows, hidden]`.
    pub fn swiglu(&self, gate_up: &MlxArray, rows: u32, hidden: u32) -> Result<MlxArray, Error> {
        self.expect(KernelKind::Swiglu)?;
        let plan = dispatch::swiglu_plan(rows, hidden)
            .ok_or_else(|| Error::InvalidConfig(format!("swiglu shape {rows}x{hidden}")))?;
        let threads = Threads::elementwise(rows, hidden)?;
        let rows_arg = scalar_u32(rows)?;
        let hidden_arg = scalar_u32(hidden)?;
        self.apply(
            &[gate_up, &rows_arg, &hidden_arg],
            vec![rows as usize, hidden as usize],
            threads,
            plan.1,
            &[],
        )
    }

    /// `y[rows, cols] = x[rows, k] @ w[cols, k]^T` through the tile plan.
    pub fn tile(&self, x: &MlxArray, w: &MlxArray, plan: TilePlan) -> Result<MlxArray, Error> {
        let kind = KernelKind::from_tile_kernel(plan.kernel);
        self.expect(kind)?;
        let rows_arg = scalar_u32(plan.rows)?;
        let cols_arg = scalar_u32(plan.cols)?;
        let kdim_arg = scalar_u32(plan.k)?;
        let template = self.kind.spec().template_args();
        // Threadgroups -> threads: MLX launches threads, not threadgroups.
        let threads = Threads {
            x: i32::try_from(plan.grid.0 * plan.threadgroup.0)
                .map_err(|_| Error::ShapeOverflow(vec![plan.cols as usize]))?,
            y: i32::try_from(plan.grid.1 * plan.kernel.m_tile())
                .map_err(|_| Error::ShapeOverflow(vec![plan.rows as usize]))?,
            z: 1,
        };
        self.apply(
            &[x, w, &rows_arg, &cols_arg, &kdim_arg],
            vec![plan.rows as usize, plan.cols as usize],
            threads,
            plan.threadgroup,
            &template,
        )
    }

    /// `out[rows, dim] = code * scale + bias` for MLX affine 8-bit words.
    pub fn kv_dequant(
        &self,
        packed: &MlxArray,
        scales: &MlxArray,
        biases: &MlxArray,
        plan: KvPlan,
    ) -> Result<MlxArray, Error> {
        self.expect(KernelKind::KvDequant)?;
        let threads = Threads::elementwise(plan.rows, plan.dim)?;
        let rows_arg = scalar_u32(plan.rows)?;
        let dim_arg = scalar_u32(plan.dim)?;
        let group_arg = scalar_u32(plan.group)?;
        self.apply(
            &[packed, scales, biases, &rows_arg, &dim_arg, &group_arg],
            vec![plan.rows as usize, plan.dim as usize],
            threads,
            plan.threadgroup,
            &[],
        )
    }

    fn expect(&self, kind: KernelKind) -> Result<(), Error> {
        if self.kind == kind {
            Ok(())
        } else {
            Err(Error::InvalidConfig(format!(
                "kernel {} cannot run the {} path",
                self.kind.symbol(),
                kind.symbol()
            )))
        }
    }

    fn apply(
        &self,
        inputs: &[&MlxArray],
        out_shape: Vec<usize>,
        threads: Threads,
        threadgroup: (u32, u32, u32),
        template_args: &[(&'static str, TemplateArg)],
    ) -> Result<MlxArray, Error> {
        let outputs = self.kernel.apply(
            inputs,
            &[MetalOutput {
                shape: out_shape,
                dtype: DType::F32,
            }],
            [threads.x, threads.y, threads.z],
            [
                threadgroup.0 as i32,
                threadgroup.1 as i32,
                threadgroup.2 as i32,
            ],
            template_args,
            None,
            false,
        )?;
        single_output(outputs)
    }
}

/// A `dispatchThreads` grid, in threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Threads {
    x: i32,
    y: i32,
    z: i32,
}

impl Threads {
    fn elementwise(rows: u32, cols: u32) -> Result<Self, Error> {
        let elements = u64::from(rows) * u64::from(cols);
        let x = i32::try_from(elements)
            .map_err(|_| Error::ShapeOverflow(vec![rows as usize, cols as usize]))?;
        Ok(Self { x, y: 1, z: 1 })
    }
}

/// A one-element `u32` array, read as `rows[0]` by the shared bodies.
fn scalar_u32(value: u32) -> Result<MlxArray, Error> {
    MlxArray::from_bytes(&[1], DType::U32, &value.to_le_bytes())
}

fn single_output(mut outputs: Vec<MlxArray>) -> Result<MlxArray, Error> {
    match outputs.len() {
        1 => Ok(outputs.remove(0)),
        n => Err(Error::Mlx(format!("expected one kernel output, got {n}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_names_match_metallib_symbols() {
        assert_eq!(KernelKind::REGISTRY.len(), 4);
        for kind in KernelKind::REGISTRY {
            let spec = kind.spec();
            assert_eq!(spec.name, kind.symbol());
            assert_eq!(KernelKind::from_symbol(spec.name), Some(kind));
            assert_eq!(spec.output_names.len(), 1);
            assert!(spec.input_names.len() >= 3);
        }
        assert_eq!(KernelKind::Swiglu.symbol(), dispatch::SWIGLU);
        assert_eq!(KernelKind::TileM8.symbol(), dispatch::TILE_M8);
        assert_eq!(KernelKind::TileM16.symbol(), dispatch::TILE_M16);
        assert_eq!(KernelKind::KvDequant.symbol(), dispatch::KV_DEQUANT);
        assert_eq!(KernelKind::from_symbol("nope"), None);
    }

    #[test]
    fn bodies_are_signature_free() {
        // MLX prepends the includes and generates the signature, so a body that
        // carries its own entry point or buffer bindings would not compile.
        for kind in KernelKind::REGISTRY {
            let body = kind.spec().body;
            assert!(
                !body.contains("#include"),
                "{}: include in body",
                kind.symbol()
            );
            assert!(
                !body.contains("[[buffer("),
                "{}: buffer binding",
                kind.symbol()
            );
            assert!(
                !body.contains("kernel void"),
                "{}: entry point",
                kind.symbol()
            );
            assert!(!body.trim().is_empty());
        }
    }

    #[test]
    fn bodies_use_the_injected_attribute_names() {
        // MLX names the builtins after their attributes; the metallib wrappers
        // use the same names, so one body compiles in both signatures.
        assert!(SWIGLU_BODY.contains("thread_position_in_grid"));
        assert!(QMM_TILE_BODY.contains("thread_position_in_threadgroup"));
        assert!(QMM_TILE_BODY.contains("threadgroup_position_in_grid"));
        assert!(QMM_TILE_BODY.contains("TM"));
        assert!(KV_DEQUANT_BODY.contains("thread_position_in_grid"));
    }

    #[test]
    fn tile_template_args_select_the_m_variant() {
        for (kind, m) in [(KernelKind::TileM8, 8), (KernelKind::TileM16, 16)] {
            let args = kind.spec().template_args();
            assert_eq!(args.len(), 1);
            assert_eq!(args[0].0, "TM");
            match args[0].1 {
                TemplateArg::Int(value) => assert_eq!(value, m),
                other => panic!("TM must be an int template arg, got {other:?}"),
            }
        }
        assert!(KernelKind::Swiglu.spec().template_args().is_empty());

        let plan = dispatch::tile_plan(16, 64, 32).unwrap();
        assert_eq!(
            KernelKind::from_tile_kernel(plan.kernel),
            KernelKind::TileM16
        );
        assert_eq!(KernelKind::TileM16.tile_kernel(), Some(TileKernel::M16));
        assert_eq!(KernelKind::Swiglu.tile_kernel(), None);
    }

    #[test]
    fn every_spec_is_rejected_until_measured() {
        for kind in KernelKind::REGISTRY {
            assert_eq!(kind.spec().gate, Gate::Reject);
        }
    }

    #[test]
    fn elementwise_grid_is_the_element_count() {
        let threads = Threads::elementwise(4, 37).expect("grid");
        assert_eq!((threads.x, threads.y, threads.z), (148, 1, 1));
        assert!(Threads::elementwise(u32::MAX, u32::MAX).is_err());
    }
}
