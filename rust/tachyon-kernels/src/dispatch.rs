//! Kernel symbols, tile layout, and dispatch metadata.
//!
//! Every kernel here has a shape contract that the engine must honour, and a
//! plan function that turns a problem size into grid and threadgroup sizes.
//! Sizes outside a contract return `None` rather than silently running a
//! slow-but-correct path; [`unsupported_paths`] is the human-readable list.

/// Fused gate/up + SwiGLU symbol in `tachyon.metallib`.
pub const SWIGLU: &str = "swiglu_gate_up";
/// Small-M tile matmul symbol for M = 8.
pub const TILE_M8: &str = "qmm_tile_m8";
/// Small-M tile matmul symbol for M = 16.
pub const TILE_M16: &str = "qmm_tile_m16";
/// MLX affine 8-bit KV dequant symbol.
pub const KV_DEQUANT: &str = "kv_dequant_8bit";

/// Output columns per tile threadgroup.
pub const TILE_N: u32 = 32;
/// K elements staged per tile iteration.
pub const TILE_K: u32 = 16;
/// Threads per wide (one-thread-per-element) threadgroup.
pub const WIDE_THREADS: u32 = 256;
/// KV group sizes MLX accepts for affine quantization.
pub const KV_GROUP_SIZES: [u32; 3] = [32, 64, 128];

/// Which tile kernel an M value selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKernel {
    M8,
    M16,
}

impl TileKernel {
    pub fn symbol(self) -> &'static str {
        match self {
            TileKernel::M8 => TILE_M8,
            TileKernel::M16 => TILE_M16,
        }
    }

    pub fn m_tile(self) -> u32 {
        match self {
            TileKernel::M8 => 8,
            TileKernel::M16 => 16,
        }
    }
}

/// A resolved dispatch for the small-M tile matmul.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePlan {
    pub kernel: TileKernel,
    pub rows: u32,
    pub cols: u32,
    pub k: u32,
    pub grid: (u32, u32, u32),
    pub threadgroup: (u32, u32, u32),
}

impl TilePlan {
    /// Threadgroups launched, for occupancy checks.
    pub fn threadgroups(self) -> u64 {
        u64::from(self.grid.0) * u64::from(self.grid.1) * u64::from(self.grid.2)
    }
}

/// Plans `y[rows, cols] = x[rows, k] @ w[cols, k]^T`.
///
/// Rows 1..=8 use the M=8 tile (rows are padded inside the kernel, which
/// bounds-checks every row), 9..=16 use the M=16 tile, and larger M is
/// unsupported: that is the dense matmul's job, not a small-M tile. The
/// admission scheduler is expected to hand this kernel only bucket sizes
/// (see [`admission_bucket`]), so 9..=12 should not occur in practice.
pub fn tile_plan(rows: u32, cols: u32, k: u32) -> Option<TilePlan> {
    if rows == 0 || cols == 0 || k == 0 {
        return None;
    }
    let kernel = match rows {
        1..=8 => TileKernel::M8,
        9..=16 => TileKernel::M16,
        _ => return None,
    };
    Some(TilePlan {
        kernel,
        rows,
        cols,
        k,
        grid: (cols.div_ceil(TILE_N), rows.div_ceil(kernel.m_tile()), 1),
        threadgroup: (TILE_N, 1, 1),
    })
}

/// A resolved dispatch for the KV dequant kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub rows: u32,
    pub dim: u32,
    pub group: u32,
    /// `dim / 4`: packed words per row.
    pub words_per_row: u32,
    /// `dim / group`: scale/bias pairs per row.
    pub groups_per_row: u32,
    pub grid: (u32, u32, u32),
    pub threadgroup: (u32, u32, u32),
}

/// Plans `out[rows, dim]` from packed `u32` words plus per-group scale/bias.
///
/// Requires `dim % 4 == 0` (whole words), `dim % group == 0` (whole groups) and
/// a group size MLX supports. The grid is one-dimensional: the kernel reads
/// `thread_position_in_grid.x` and bounds-checks the element count.
pub fn kv_plan(rows: u32, dim: u32, group: u32) -> Option<KvPlan> {
    if rows == 0 || dim == 0 || dim % 4 != 0 || dim % group != 0 {
        return None;
    }
    if !KV_GROUP_SIZES.contains(&group) {
        return None;
    }
    let elements = u64::from(rows) * u64::from(dim);
    Some(KvPlan {
        rows,
        dim,
        group,
        words_per_row: dim / 4,
        groups_per_row: dim / group,
        grid: (elements.div_ceil(u64::from(WIDE_THREADS)) as u32, 1, 1),
        threadgroup: (WIDE_THREADS, 1, 1),
    })
}

/// One-dimensional grid for the fused SwiGLU kernel over `rows * hidden`
/// outputs.
pub fn swiglu_plan(rows: u32, hidden: u32) -> Option<((u32, u32, u32), (u32, u32, u32))> {
    if rows == 0 || hidden == 0 {
        return None;
    }
    let elements = u64::from(rows) * u64::from(hidden);
    let grid = (elements.div_ceil(u64::from(WIDE_THREADS)) as u32, 1, 1);
    Some((grid, (WIDE_THREADS, 1, 1)))
}

/// Admission buckets from the scheduler: `{1..8, 14..16, 32, 64}`.
///
/// The gap 9..=13 is deliberate — M=13 is 22% slower than M=12 on this GPU
/// family, so the batch is padded into an adjacent bucket
/// instead of dispatching the cliff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bucket {
    OneToEight,
    FourteenToSixteen,
    ThirtyTwo,
    SixtyFour,
}

pub fn admission_bucket(rows: u32) -> Option<Bucket> {
    match rows {
        1..=8 => Some(Bucket::OneToEight),
        14..=16 => Some(Bucket::FourteenToSixteen),
        32 => Some(Bucket::ThirtyTwo),
        64 => Some(Bucket::SixtyFour),
        _ => None,
    }
}

/// Paths a kernel does not handle today, and must not be dispatched with.
///
/// Kept as data so the parity test and any report agree on one list.
pub const UNSUPPORTED: &[&str] = &[
    "qmm_tile_*: packed 4-bit weight decode (scaffold multiplies fp32 weights)",
    "qmm_tile_*: rows > 16",
    "qmm_tile_*: cols == 0 or k == 0",
    "kv_dequant_8bit: bf16 scales/biases (MLX KV stores bf16; scaffold takes fp32)",
    "kv_dequant_8bit: dim not a multiple of 4, or group not in {32, 64, 128}",
    "swiglu_gate_up: fp16/bf16 activations (scaffold takes fp32)",
    "all kernels: end-to-end gate unmeasured (source dispatch stays Gate::Reject)",
];

pub fn unsupported_paths() -> &'static [&'static str] {
    UNSUPPORTED
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_plan_selects_m8_and_m16() {
        let m8 = tile_plan(8, 64, 32).unwrap();
        assert_eq!(m8.kernel, TileKernel::M8);
        assert_eq!(m8.grid, (2, 1, 1));
        assert_eq!(m8.threadgroup, (32, 1, 1));

        let m16 = tile_plan(16, 33, 32).unwrap();
        assert_eq!(m16.kernel, TileKernel::M16);
        assert_eq!(m16.grid, (2, 1, 1));
        assert_eq!(m16.threadgroups(), 2);

        assert_eq!(tile_plan(1, 1, 1).unwrap().kernel, TileKernel::M8);
        assert_eq!(tile_plan(9, 1, 1).unwrap().kernel, TileKernel::M16);
        assert!(tile_plan(17, 64, 32).is_none());
        assert!(tile_plan(0, 64, 32).is_none());
        assert!(tile_plan(8, 0, 32).is_none());
        assert!(tile_plan(8, 64, 0).is_none());
    }

    #[test]
    fn kv_plan_checks_word_and_group_alignment() {
        let plan = kv_plan(3, 128, 64).unwrap();
        assert_eq!(plan.words_per_row, 32);
        assert_eq!(plan.groups_per_row, 2);
        assert_eq!(plan.threadgroup, (256, 1, 1));
        assert_eq!(plan.grid, (2, 1, 1));

        assert!(kv_plan(1, 96, 64).is_none());
        assert!(kv_plan(1, 100, 64).is_none());
        assert!(kv_plan(1, 128, 48).is_none());
        assert!(kv_plan(0, 128, 64).is_none());
    }

    #[test]
    fn admission_buckets_exclude_the_cliff() {
        assert_eq!(admission_bucket(1), Some(Bucket::OneToEight));
        assert_eq!(admission_bucket(8), Some(Bucket::OneToEight));
        assert_eq!(admission_bucket(9), None);
        assert_eq!(admission_bucket(12), None);
        assert_eq!(admission_bucket(13), None);
        assert_eq!(admission_bucket(14), Some(Bucket::FourteenToSixteen));
        assert_eq!(admission_bucket(32), Some(Bucket::ThirtyTwo));
        assert_eq!(admission_bucket(64), Some(Bucket::SixtyFour));
        assert_eq!(admission_bucket(128), None);
    }

    #[test]
    fn swiglu_plan_bounds_wide_grid() {
        let (grid, tg) = swiglu_plan(8, 64).unwrap();
        assert_eq!(grid, (2, 1, 1));
        assert_eq!(tg, (WIDE_THREADS, 1, 1));
        assert!(swiglu_plan(0, 64).is_none());
    }

    #[test]
    fn unsupported_list_names_every_gap() {
        assert!(unsupported_paths().iter().any(|p| p.contains("4-bit")));
        assert!(
            unsupported_paths()
                .iter()
                .any(|p| p.contains("bf16 scales"))
        );
        assert!(
            unsupported_paths()
                .iter()
                .any(|p| p.contains("Gate::Reject"))
        );
    }
}
