//! Safe Rust surface over MLX C++.
//!
//! The bridge owns one rule: no C++ exception crosses into Rust. Every MLX call
//! returns a `Status` that becomes [`tachyon_core::Error`] here.
//!
//! [`MlxArray`] is deliberately `!Send + !Sync`. An MLX array is bound to the
//! stream of the thread that created it, so handles stay on the inference
//! worker thread; only control messages cross threads.

// The bridge mirrors the C++ signatures, which take more than seven arguments.
#![allow(clippy::too_many_arguments)]

use std::marker::PhantomData;

use tachyon_core::{DType, Error};

/// `Result` with the shared engine error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cxx::bridge(namespace = "tachyon")]
mod ffi {
    struct DeviceInfo {
        name: String,
        arch: String,
    }

    /// MLX allocator counters in bytes: live arrays, freed buffers kept for
    /// reuse, and the high-water mark of live arrays.
    struct MemoryStats {
        active: usize,
        cache: usize,
        peak: usize,
    }

    /// Error envelope: `code` is 0 on success, `message` is empty on success.
    struct Status {
        code: i32,
        message: String,
    }

    /// One output of a custom kernel: its shape and dtype name.
    struct MetalOutputSpec {
        shape: Vec<usize>,
        dtype: String,
    }

    /// One template argument: `kind` is 0 = bool, 1 = int, 2 = dtype.
    struct MetalTemplateArg {
        name: String,
        kind: i32,
        int_value: i32,
        bool_value: bool,
        dtype: String,
    }

    extern "Rust" {
        /// Trace callback of [`Compiled`]: runs the function registered under
        /// `key` on `inputs` and appends its results to `outputs`; returns an
        /// error message, empty on success.
        fn tachyon_compiled_trace(
            key: u64,
            inputs: &MlxArrayList,
            outputs: Pin<&mut MlxArrayList>,
        ) -> String;
    }

    unsafe extern "C++" {
        include!("bridge.h");

        fn mlx_version() -> String;
        fn device_info() -> DeviceInfo;
        fn memory_stats() -> MemoryStats;
        fn memory_set_cache_limit(bytes: usize) -> usize;
        fn recommended_working_set() -> usize;
        fn memory_set_wired_limit(bytes: usize) -> usize;
        fn memory_locked_bytes() -> usize;
        fn memory_clear_cache();
        fn memory_reset_peak();
        fn probe_qmm(m: u32) -> f64;
        fn probe_replay(n: u32) -> Vec<f64>;
        fn gpu_queue_priority(prio: i64) -> i64;
        fn gpu_probe_ms() -> f64;

        /// Opaque `std::shared_ptr<mlx::core::Array>`.
        type MlxArray;

        fn array_ones(shape: &[usize], dtype: &str, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_from_f32(shape: &[usize], values: &[f32], out: &mut UniquePtr<MlxArray>)
        -> Status;
        fn array_from_mapped_file(
            path: &str,
            offset: u64,
            shape: &[usize],
            dtype: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn mapped_weight_bytes() -> u64;

        /// Opaque shared handle on a read-only snapshot file mapping.
        type SnapshotMap;

        fn snapshot_map_fd(fd: i32, out: &mut UniquePtr<SnapshotMap>) -> Status;
        fn snapshot_map_bytes(m: &SnapshotMap) -> &[u8];
        fn array_from_snapshot_map(
            m: &SnapshotMap,
            offset: u64,
            shape: &[usize],
            dtype: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn snapshot_maps_live() -> u64;

        fn array_from_bool(
            shape: &[usize],
            values: &[bool],
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_from_bytes(
            shape: &[usize],
            dtype: &str,
            bytes: &[u8],
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        unsafe fn array_dequantize(
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_astype(a: &MlxArray, dtype: &str, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_clone(a: &MlxArray, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_shape(a: &MlxArray) -> Vec<usize>;
        fn array_dtype(a: &MlxArray) -> String;
        fn array_to_vec_f32(a: &MlxArray, out: &mut Vec<f32>) -> Status;
        fn array_nbytes(a: &MlxArray) -> usize;
        fn array_copy_bytes(a: &MlxArray, dst: &mut [u8]) -> Status;
        fn array_to_vec_i32(a: &MlxArray, out: &mut Vec<i32>) -> Status;
        fn array_item_i32(a: &MlxArray, out: &mut i32) -> Status;
        fn array_read_i32(a: &MlxArray, out: &mut Vec<i32>) -> Status;
        fn array_argmax(a: &MlxArray, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_argmax_axis(a: &MlxArray, axis: i32, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_argsort(a: &MlxArray, axis: i32, out: &mut UniquePtr<MlxArray>) -> Status;
        fn compile_test() -> Status;
        fn compiled_apply(a: &MlxArray, out: &mut UniquePtr<MlxArray>) -> Status;
        fn compile_test_inputs() -> Status;
        fn compiled_apply3(
            x: &MlxArray,
            scale: &MlxArray,
            bias: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_slice_update(
            src: &MlxArray,
            update: &MlxArray,
            axis: i32,
            start: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_slice_update_region(
            src: &MlxArray,
            update: &MlxArray,
            starts: &[i32],
            stops: &[i32],
            strides: &[i32],
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_buffer_id(a: &MlxArray, out: &mut u64) -> Status;

        type AneEvent;
        fn ane_event_new(out: &mut UniquePtr<AneEvent>) -> Status;
        unsafe fn ane_event_signal_node(
            e: &AneEvent,
            inputs: &[*const MlxArray],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        unsafe fn ane_event_wait_node(
            e: &AneEvent,
            inputs: &[*const MlxArray],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn ane_event_wait_host(e: &AneEvent) -> Status;
        fn ane_event_signal_host(e: &AneEvent) -> Status;
        fn array_is_donatable(a: &MlxArray, out: &mut bool) -> Status;

        unsafe fn eval_arrays(arrays: &[*const MlxArray]) -> Status;
        unsafe fn async_eval_arrays(arrays: &[*const MlxArray]) -> Status;
        unsafe fn graph_primitives(arrays: &[*const MlxArray], out: &mut String) -> Status;

        fn quantize(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
            wq: &mut UniquePtr<MlxArray>,
            scales: &mut UniquePtr<MlxArray>,
            biases: &mut UniquePtr<MlxArray>,
        ) -> Status;

        unsafe fn qmm(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        unsafe fn gather_qmm(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            rhs_indices: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
            sorted_indices: bool,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        unsafe fn gather_mm(
            a: &MlxArray,
            b: &MlxArray,
            lhs_indices: *const MlxArray,
            rhs_indices: *const MlxArray,
            sorted_indices: bool,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        type MlxArrayList;
        type CompiledFn;

        fn list_push(list: Pin<&mut MlxArrayList>, a: &MlxArray);
        fn compiled_new(key: u64, shapeless: bool, out: &mut UniquePtr<CompiledFn>) -> Status;
        unsafe fn compiled_call(
            f: &CompiledFn,
            inputs: &[*const MlxArray],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn compile_set_enabled(enabled: bool);

        fn array_zeros(shape: &[usize], dtype: &str, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_zeros_bool(shape: &[usize], out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_full_bool(shape: &[usize], value: bool, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_full(
            shape: &[usize],
            value: f32,
            dtype: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_arange(
            start: f64,
            stop: f64,
            step: f64,
            dtype: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        fn array_binary(
            a: &MlxArray,
            b: &MlxArray,
            name: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_binary_scalar(
            a: &MlxArray,
            name: &str,
            value: f32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_unary(a: &MlxArray, name: &str, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_softmax(a: &MlxArray, axis: i32, out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_reduce(
            a: &MlxArray,
            name: &str,
            axes: &[i32],
            keepdims: bool,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_where(
            condition: &MlxArray,
            x: &MlxArray,
            y: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_where_scalar(
            condition: &MlxArray,
            x: &MlxArray,
            value: f32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        fn array_reshape(a: &MlxArray, shape: &[i64], out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_transpose(a: &MlxArray, axes: &[i32], out: &mut UniquePtr<MlxArray>) -> Status;
        fn array_slice(
            a: &MlxArray,
            start: &[i32],
            stop: &[i32],
            strides: &[i32],
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_contiguous(a: &MlxArray, out: &mut UniquePtr<MlxArray>) -> Status;
        unsafe fn array_concatenate(
            arrays: &[*const MlxArray],
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_split(
            a: &MlxArray,
            num_splits: i32,
            axis: i32,
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn array_split_at(
            a: &MlxArray,
            indices: &[usize],
            axis: i32,
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn list_size(list: &MlxArrayList) -> usize;
        fn list_at(list: &MlxArrayList, index: usize, out: &mut UniquePtr<MlxArray>) -> Status;

        fn array_take(
            a: &MlxArray,
            indices: &MlxArray,
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_take_flat(
            a: &MlxArray,
            indices: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_take_along_axis(
            a: &MlxArray,
            indices: &MlxArray,
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_argpartition(
            a: &MlxArray,
            kth: i32,
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_put_along_axis(
            a: &MlxArray,
            indices: &MlxArray,
            values: &MlxArray,
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_as_strided(
            a: &MlxArray,
            shape: &[usize],
            strides: &[i64],
            offset: usize,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_repeat(
            a: &MlxArray,
            repeats: i32,
            axis: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_broadcast_to(
            a: &MlxArray,
            shape: &[usize],
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        unsafe fn graph_census(outputs: &[*const MlxArray]) -> String;
        unsafe fn array_depends(
            inputs: &[*const MlxArray],
            dependencies: &[*const MlxArray],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn array_matmul(a: &MlxArray, b: &MlxArray, out: &mut UniquePtr<MlxArray>) -> Status;
        fn random_key(seed: u64, out: &mut UniquePtr<MlxArray>) -> Status;
        fn random_split(key: &MlxArray, out: &mut UniquePtr<MlxArrayList>) -> Status;
        fn random_categorical(
            logits: &MlxArray,
            axis: i32,
            key: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_cumsum(
            a: &MlxArray,
            axis: i32,
            reverse: bool,
            inclusive: bool,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        fn array_conv1d(
            x: &MlxArray,
            w: &MlxArray,
            stride: i32,
            padding: i32,
            dilation: i32,
            groups: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        unsafe fn array_rms_norm(
            x: &MlxArray,
            weight: *const MlxArray,
            eps: f32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_rope(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            base: f32,
            has_base: bool,
            scale: f32,
            offset: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        fn array_rope_offset(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            base: f32,
            has_base: bool,
            scale: f32,
            offset: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;
        unsafe fn array_sdpa(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            mask: *const MlxArray,
            mask_mode: &str,
            out: &mut UniquePtr<MlxArray>,
        ) -> Status;

        fn metal_available() -> bool;

        fn compute_backend() -> String;

        /// Opaque `mx::fast::metal_kernel` handle.
        type MetalKernel;

        fn metal_kernel(
            name: &str,
            input_names: &[String],
            output_names: &[String],
            source: &str,
            header: &str,
            ensure_row_contiguous: bool,
            atomic_outputs: bool,
            math_mode: i32,
            out: &mut UniquePtr<MetalKernel>,
        ) -> Status;

        fn cuda_kernel(
            name: &str,
            input_names: &[String],
            output_names: &[String],
            source: &str,
            header: &str,
            ensure_row_contiguous: bool,
            shared_memory: i32,
            out: &mut UniquePtr<MetalKernel>,
        ) -> Status;

        fn array_gated_delta_update(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;

        /// Opaque handle to one compiled fused kernel.
        type FusedKernel;

        fn fused_kernel(
            library: &str,
            source: &str,
            function: &str,
            math_mode: i32,
            out: &mut UniquePtr<FusedKernel>,
        ) -> Status;

        unsafe fn fused_kernel_launch(
            kernel: &FusedKernel,
            inputs: &[*const MlxArray],
            outputs: &[MetalOutputSpec],
            params: &[u8],
            grid: &[u32],
            threadgroup: &[u32],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;

        unsafe fn metal_kernel_apply(
            kernel: &MetalKernel,
            inputs: &[*const MlxArray],
            outputs: &[MetalOutputSpec],
            grid: &[i32],
            threadgroup: &[i32],
            template_args: &[MetalTemplateArg],
            init_value: f32,
            has_init_value: bool,
            verbose: bool,
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;

        /// Opaque row table over read-only file mappings.
        type HostRows;

        fn host_rows_new(
            paths: &[String],
            part_rows: &[u64],
            files: &[u32],
            offsets: &[u64],
            row_bytes: &[u64],
            dtypes: &[String],
            out: &mut UniquePtr<HostRows>,
        ) -> Status;
        fn host_rows_gather(
            table: &HostRows,
            idx: &MlxArray,
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn host_rows_gather_host(
            table: &HostRows,
            rows: &[i32],
            shape: &[usize],
            out: &mut UniquePtr<MlxArrayList>,
        ) -> Status;
        fn host_rows_stats(table: &HostRows, out: &mut [u64]) -> Status;
        fn host_rows_prefetch(table: &HostRows, rows: &[i32]) -> Status;
    }
}

/// One tensor of a [`HostRows`] table: where each part starts and the dtype
/// and byte length of one row.
#[derive(Clone, Debug)]
pub struct HostColumn {
    /// Per part: index into the table's file list and absolute byte offset.
    pub parts: Vec<(u32, u64)>,
    pub row_bytes: u64,
    pub dtype: DType,
}

/// Counters of a [`HostRows`] table (all zero on the mmap path except `cached`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostRowsStats {
    /// True when the bounded row cache is active (`TACHYON_PLE_CACHE_MB` > 0).
    pub cached: bool,
    /// Row-cache budget in bytes of row data (all columns).
    pub budget_bytes: u64,
    /// In-range row lookups made by gathers (duplicates and hits included).
    pub lookups: u64,
    /// Unique rows read from the files (a duplicate in one batch reads once).
    pub misses: u64,
    pub bytes_read: u64,
    /// Wall time of the read phases, summed over gathers.
    pub read_ns: u64,
    pub gathers: u64,
    pub readers: u64,
}

impl HostRowsStats {
    /// Fraction of lookups served without a file read; `None` before any.
    pub fn hit_rate(&self) -> Option<f64> {
        (self.lookups > 0).then(|| 1.0 - (self.misses as f64 / self.lookups as f64).min(1.0))
    }
}

/// Rows of checkpoint tensors, read on the host.
///
/// Default: a bounded row cache (`TACHYON_PLE_CACHE_MB`, 256) filled by
/// `pread` on `F_NOCACHE` descriptors from `TACHYON_PLE_READERS` (16) threads;
/// the table never occupies the page cache. `TACHYON_PLE_CACHE_MB=0` selects
/// the legacy path: read-only file mappings whose bytes stay in the OS page
/// cache (clean, evictable), warmed once by a background thread of large
/// `pread`s (`madvise(WILLNEED)` does not prefetch on macOS).
/// [`HostRows::gather`] copies the rows a step needs on the CPU stream.
pub struct HostRows {
    inner: cxx::UniquePtr<ffi::HostRows>,
}

// SAFETY: the C++ table is immutable after construction except for its row
// cache and counters, which are lock-striped / atomic; gathers may run on any
// thread (the CPU-stream node already does).
unsafe impl Send for HostRows {}
unsafe impl Sync for HostRows {}

impl HostRows {
    /// `part_rows[p]` rows per part; every column shares that partition.
    pub fn new(
        paths: &[std::path::PathBuf],
        part_rows: &[u64],
        columns: &[HostColumn],
    ) -> Result<Self> {
        let names: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
        let mut files = Vec::new();
        let mut offsets = Vec::new();
        for column in columns {
            if column.parts.len() != part_rows.len() {
                return Err(Error::Mlx(format!(
                    "host rows: column has {} parts, the table {}",
                    column.parts.len(),
                    part_rows.len()
                )));
            }
            for &(file, offset) in &column.parts {
                files.push(file);
                offsets.push(offset);
            }
        }
        let row_bytes: Vec<u64> = columns.iter().map(|c| c.row_bytes).collect();
        let dtypes: Vec<String> = columns
            .iter()
            .map(|c| dtype_name(c.dtype).to_string())
            .collect();
        let mut out = cxx::UniquePtr::null();
        check(ffi::host_rows_new(
            &names, part_rows, &files, &offsets, &row_bytes, &dtypes, &mut out,
        ))?;
        if out.is_null() {
            return Err(Error::Mlx("host_rows_new returned no table".into()));
        }
        Ok(Self { inner: out })
    }

    /// The rows `idx` (merged row numbers, any integer dtype, may be lazy on
    /// the GPU) of every column, shaped `idx.shape + [row items]`.
    pub fn gather(&self, idx: &MlxArray) -> Result<Vec<MlxArray>> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::host_rows_gather(&self.inner, &idx.inner, &mut out))?;
        take_list(out)
    }

    /// [`Self::gather`] for host indices `rows` (shape `shape`), copied on
    /// this thread into ready arrays. Use it whenever the indices are on the
    /// host: GPU kernels reading a [`Self::gather`] result spin in a fence
    /// until the CPU stream has copied, and page faults on the mapping under
    /// memory pressure stretch that past the GPU watchdog.
    pub fn gather_host(&self, rows: &[i32], shape: &[usize]) -> Result<Vec<MlxArray>> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::host_rows_gather_host(
            &self.inner,
            rows,
            shape,
            &mut out,
        ))?;
        take_list(out)
    }

    /// Reads `rows` into the cache on a background thread so a later gather
    /// of them hits. No-op on the mmap path; never changes gathered bytes.
    pub fn prefetch(&self, rows: &[i32]) -> Result<()> {
        check(ffi::host_rows_prefetch(&self.inner, rows))
    }

    /// Cache counters.
    pub fn stats(&self) -> Result<HostRowsStats> {
        let mut v = [0u64; 8];
        check(ffi::host_rows_stats(&self.inner, &mut v))?;
        Ok(HostRowsStats {
            cached: v[0] != 0,
            budget_bytes: v[1],
            lookups: v[2],
            misses: v[3],
            bytes_read: v[4],
            read_ns: v[5],
            gathers: v[6],
            readers: v[7],
        })
    }
}

/// MLX allocator counters in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Memory {
    /// Bytes held by live arrays.
    pub active: usize,
    /// Freed buffers MLX keeps for reuse; counted in the process footprint.
    pub cache: usize,
    /// High-water mark of `active` since start or the last [`memory_reset_peak`].
    pub peak: usize,
}

pub fn memory() -> Memory {
    let m = ffi::memory_stats();
    Memory {
        active: m.active,
        cache: m.cache,
        peak: m.peak,
    }
}

/// Caps the reuse cache; returns the previous limit.
/// Bytes of weights served from file mappings ([`MlxArray::from_mapped_file`]).
/// They are clean page-cache pages, so they are in neither
/// [`Memory::active`] nor the anonymous footprint.
pub fn mapped_weight_bytes() -> u64 {
    ffi::mapped_weight_bytes()
}

/// A read-only mapping of a whole file whose arrays alias it without a copy
/// (prefix snapshots). Nothing global holds it: the handle and every array
/// from [`MappedFile::array`] share it, and the file is unmapped when the
/// last of them is dropped, so an evicted snapshot gives back its address
/// space and, once unlinked, its disk space.
///
/// The bytes are `MAP_SHARED` file pages: truncating the file while it is
/// mapped makes a later access fault (SIGBUS). Write such files to a new
/// name and rename them into place, never in place.
pub struct MappedFile {
    inner: cxx::UniquePtr<ffi::SnapshotMap>,
}

impl MappedFile {
    /// Map all of `path` read-only; an empty file is an error.
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_file(&file)
    }

    /// Map all of the open `file` read-only (the same inode the caller has
    /// read, whatever happens to its name); the mapping outlives `file`.
    #[cfg(unix)]
    pub fn from_file(file: &std::fs::File) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        let mut inner = cxx::UniquePtr::null();
        check(ffi::snapshot_map_fd(file.as_raw_fd(), &mut inner))?;
        if inner.is_null() {
            return Err(Error::Mlx("snapshot_map_fd returned no mapping".into()));
        }
        Ok(Self { inner })
    }

    /// The file's bytes (read-only pages, faulted in on first touch).
    pub fn bytes(&self) -> &[u8] {
        ffi::snapshot_map_bytes(&self.inner)
    }

    /// A `dtype` array over `offset..` of the file, aliasing its pages (a
    /// Metal no-copy buffer); it keeps the mapping alive. `offset` must be a
    /// multiple of the item size and the tensor non-empty. An allocator that
    /// would copy is an error, never a silent copy.
    pub fn array(&self, offset: u64, shape: &[usize], dtype: DType) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_from_snapshot_map(
            &self.inner,
            offset,
            shape,
            dtype_name(dtype),
            &mut out,
        ))?;
        take(out)
    }
}

/// [`MappedFile`] mappings still in place (a handle or an array holds each).
pub fn snapshot_maps_live() -> u64 {
    ffi::snapshot_maps_live()
}

pub fn memory_set_cache_limit(bytes: usize) -> usize {
    ffi::memory_set_cache_limit(bytes)
}

/// Metal's `recommendedMaxWorkingSetSize`: how much memory the GPU can use
/// without affecting its performance. `None` without a Metal device.
pub fn recommended_working_set() -> Option<usize> {
    Some(ffi::recommended_working_set()).filter(|&b| b > 0)
}

/// Keeps up to `bytes` of MLX buffers resident (macOS 15+); `usize::MAX`
/// means the device's recommended working set. Returns the previous limit.
pub fn memory_set_wired_limit(bytes: usize) -> usize {
    ffi::memory_set_wired_limit(bytes)
}

/// `TACHYON_WIRED_MB`: a size in MB, or `max` for the recommended working
/// set; unset or `0` leaves the MLX default (nothing wired).
pub fn wired_limit_from_env() -> Option<usize> {
    let v = std::env::var("TACHYON_WIRED_MB").ok()?;
    let bytes = if v == "max" {
        usize::MAX
    } else {
        v.parse::<usize>().ok().filter(|&mb| mb > 0)? << 20
    };
    Some(memory_set_wired_limit(bytes))
}

/// Weight bytes locked in RAM by `TACHYON_MLOCK_WEIGHTS=1` (see `maybe_lock`
/// in bridge.cc): [`MlxArray::from_bytes`] buffers of at least 1 MiB.
pub fn memory_locked_bytes() -> usize {
    ffi::memory_locked_bytes()
}

pub fn memory_clear_cache() {
    ffi::memory_clear_cache();
}

pub fn memory_reset_peak() {
    ffi::memory_reset_peak();
}

/// Build environment probe, printed by `tachyon-cli probe`.
#[derive(Clone, Debug)]
pub struct Probe {
    pub version: String,
    pub backend: String,
    pub device: String,
    pub arch: String,
    pub qmm_ms: f64,
}

/// The linked MLX release, e.g. `0.32.5`.
pub fn mlx_version() -> String {
    ffi::mlx_version().to_string()
}

/// `mx.device_info(mx.gpu)["architecture"]`, e.g. `applegpu_g16s`; empty
/// without a Metal GPU.
pub fn gpu_architecture() -> String {
    if !ffi::metal_available() {
        return String::new();
    }
    ffi::device_info().arch.to_string()
}

pub fn probe() -> Probe {
    let info = ffi::device_info();
    Probe {
        version: ffi::mlx_version().to_string(),
        backend: ffi::compute_backend(),
        device: info.name.to_string(),
        arch: info.arch.to_string(),
        qmm_ms: ffi::probe_qmm(1),
    }
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F32 => "float32",
        DType::I8 => "int8",
        DType::I32 => "int32",
        DType::U32 => "uint32",
    }
}

fn check(status: ffi::Status) -> Result<()> {
    if status.code == 0 {
        Ok(())
    } else {
        let message = status.message.to_string();
        Err(if tachyon_core::command_buffer_timeout_message(&message) {
            Error::CommandBufferTimeout(message)
        } else {
            Error::Mlx(message)
        })
    }
}

fn take(inner: cxx::UniquePtr<ffi::MlxArray>) -> Result<MlxArray> {
    if inner.is_null() {
        return Err(Error::Mlx("bridge produced a null array".into()));
    }
    Ok(MlxArray {
        inner,
        _thread_bound: PhantomData,
    })
}

fn binary(a: &MlxArray, b: &MlxArray, op: &str) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_binary(&a.inner, &b.inner, op, &mut out))?;
    take(out)
}

fn binary_scalar(a: &MlxArray, value: f32, op: &str) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_binary_scalar(&a.inner, op, value, &mut out))?;
    take(out)
}

fn unary(a: &MlxArray, op: &str) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_unary(&a.inner, op, &mut out))?;
    take(out)
}

fn reduce(a: &MlxArray, op: &str, axes: &[i32], keepdims: bool) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_reduce(&a.inner, op, axes, keepdims, &mut out))?;
    take(out)
}

fn list_arrays(list: &ffi::MlxArrayList) -> Result<Vec<MlxArray>> {
    let mut parts = Vec::with_capacity(ffi::list_size(list));
    for index in 0..ffi::list_size(list) {
        let mut out = cxx::UniquePtr::null();
        check(ffi::list_at(list, index, &mut out))?;
        parts.push(take(out)?);
    }
    Ok(parts)
}

// ---------------------------------------------------------------------------
// Compiled functions
// ---------------------------------------------------------------------------

type TraceFn = dyn Fn(&[MlxArray]) -> Result<Vec<MlxArray>>;

thread_local! {
    /// Rust functions behind live [`Compiled`] handles, by key. MLX's compile
    /// cache is per thread too, and so are the handles.
    static TRACES: std::cell::RefCell<std::collections::HashMap<u64, std::rc::Rc<TraceFn>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

static NEXT_COMPILED_KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn tachyon_compiled_trace(
    key: u64,
    inputs: &ffi::MlxArrayList,
    mut outputs: std::pin::Pin<&mut ffi::MlxArrayList>,
) -> String {
    let Some(f) = TRACES.with(|t| t.borrow().get(&key).cloned()) else {
        return format!("compiled function {key} is not registered on this thread");
    };
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ins = list_arrays(inputs)?;
        f(&ins)
    }));
    match run {
        Ok(Ok(outs)) => {
            for o in &outs {
                ffi::list_push(outputs.as_mut(), &o.inner);
            }
            String::new()
        }
        Ok(Err(e)) => format!("compiled function {key}: {e}"),
        Err(_) => format!("compiled function {key} panicked while tracing"),
    }
}

/// A Rust graph function compiled by MLX (`mx::compile`): the first call
/// for a shape signature traces `f` (MLX fuses elementwise chains into one
/// kernel each); later calls replay the tape without running `f`.
///
/// `f` must be a pure graph builder: no eval, no host reads, the same graph
/// for the same input shapes. Arrays it does not receive as inputs are baked
/// into the tape as constants, so pass anything that changes (weights of
/// different layers included) as an input.
pub struct Compiled {
    inner: cxx::UniquePtr<ffi::CompiledFn>,
    key: u64,
    _thread_bound: PhantomData<*mut ()>,
}

impl Compiled {
    /// `shapeless`: one trace for every input shape (only for graphs whose
    /// ops all accept that; see MLX's `compile`).
    pub fn new(
        shapeless: bool,
        f: impl Fn(&[MlxArray]) -> Result<Vec<MlxArray>> + 'static,
    ) -> Result<Self> {
        let key = NEXT_COMPILED_KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        TRACES.with(|t| t.borrow_mut().insert(key, std::rc::Rc::new(f)));
        let mut out = cxx::UniquePtr::null();
        if let Err(e) = check(ffi::compiled_new(key, shapeless, &mut out)) {
            TRACES.with(|t| t.borrow_mut().remove(&key));
            return Err(e);
        }
        if out.is_null() {
            TRACES.with(|t| t.borrow_mut().remove(&key));
            return Err(Error::Mlx("compiled_new returned no function".into()));
        }
        Ok(Self {
            inner: out,
            key,
            _thread_bound: PhantomData,
        })
    }

    pub fn call(&self, inputs: &[&MlxArray]) -> Result<Vec<MlxArray>> {
        let pointers: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
        let mut out = cxx::UniquePtr::null();
        // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
        check(unsafe { ffi::compiled_call(&self.inner, &pointers, &mut out) })?;
        take_list(out)
    }
}

impl Drop for Compiled {
    fn drop(&mut self) {
        let key = self.key;
        // The thread may be tearing down its locals; nothing to do then.
        let _ = TRACES.try_with(|t| t.borrow_mut().remove(&key));
    }
}

/// Turn MLX compilation on or off for this process (off: [`Compiled`] runs
/// its function eagerly on every call; for A/B and parity checks).
pub fn set_compile_enabled(enabled: bool) {
    ffi::compile_set_enabled(enabled);
}

fn take_list(list: cxx::UniquePtr<ffi::MlxArrayList>) -> Result<Vec<MlxArray>> {
    let list = list
        .as_ref()
        .ok_or_else(|| Error::Mlx("bridge produced a null split list".into()))?;
    let mut parts = Vec::with_capacity(ffi::list_size(list));
    for index in 0..ffi::list_size(list) {
        let mut out = cxx::UniquePtr::null();
        check(ffi::list_at(list, index, &mut out))?;
        parts.push(take(out)?);
    }
    Ok(parts)
}

/// Handle to one MLX array.
///
/// `!Send + !Sync`: the handle belongs to the thread (and therefore the MLX
/// stream) that created it.
///
/// ```compile_fail
/// fn needs_send<T: Send>(_: T) {}
/// let a = tachyon_mlx::MlxArray::ones(&[4], tachyon_core::DType::F32).unwrap();
/// needs_send(a);
/// ```
///
/// ```compile_fail
/// fn needs_sync<T: Sync>(_: T) {}
/// let a = tachyon_mlx::MlxArray::ones(&[4], tachyon_core::DType::F32).unwrap();
/// needs_sync(a);
/// ```
pub struct MlxArray {
    inner: cxx::UniquePtr<ffi::MlxArray>,
    _thread_bound: PhantomData<*mut ()>,
}

impl MlxArray {
    /// `mx::ones(shape, dtype)`.
    pub fn ones(shape: &[usize], dtype: DType) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_ones(shape, dtype_name(dtype), &mut out))?;
        take(out)
    }

    /// An f32 array filled from Rust-owned values (row-major).
    pub fn from_f32(shape: &[usize], values: &[f32]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_from_f32(shape, values, &mut out))?;
        take(out)
    }

    /// Reinterpret little-endian bytes as `dtype`; no numeric conversion.
    ///
    /// `bytes.len()` must be `numel * itemsize` of `dtype`. Use this for
    /// checkpoint tensors (`u32` packed weights, `bf16` scales).
    pub fn from_bytes(shape: &[usize], dtype: DType, bytes: &[u8]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_from_bytes(
            shape,
            dtype_name(dtype),
            bytes,
            &mut out,
        ))?;
        take(out)
    }

    /// A `dtype` array over `offset..` of the file at `path`, mapped read-only
    /// and handed to MLX without a copy (macOS Metal: a no-copy buffer over
    /// the page cache). `offset` is absolute and a multiple of the item size.
    /// Errors, e.g. when the allocator would copy, leave nothing behind.
    pub fn from_mapped_file(
        path: &std::path::Path,
        offset: u64,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Self> {
        let path = path
            .to_str()
            .ok_or_else(|| Error::Io(format!("non-utf8 path {}", path.display())))?;
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_from_mapped_file(
            path,
            offset,
            shape,
            dtype_name(dtype),
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::dequantize(w, scales, biases, group_size, bits, mode)`.
    pub fn dequantize(
        &self,
        scales: &Self,
        biases: Option<&Self>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        let biases = biases.map_or(std::ptr::null(), |b| b.inner.as_ptr());
        // SAFETY: null or a pointer to a live array held by the caller.
        check(unsafe {
            ffi::array_dequantize(
                &self.inner,
                &scales.inner,
                biases,
                group_size,
                bits,
                mode,
                &mut out,
            )
        })?;
        take(out)
    }

    /// A bool array filled from Rust-owned values (row-major).
    pub fn from_bool(shape: &[usize], values: &[bool]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_from_bool(shape, values, &mut out))?;
        take(out)
    }

    /// Elementwise dtype conversion, materialised on the compute device.
    pub fn astype(&self, dtype: DType) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_astype(&self.inner, dtype_name(dtype), &mut out))?;
        take(out)
    }

    /// Refcounted copy: the new handle shares the buffers of `self`.
    pub fn try_clone(&self) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_clone(&self.inner, &mut out))?;
        take(out)
    }

    pub fn shape(&self) -> Vec<usize> {
        ffi::array_shape(&self.inner)
    }

    pub fn dtype(&self) -> String {
        ffi::array_dtype(&self.inner).to_string()
    }

    /// Materialise as contiguous f32 and copy out. Test and inspection only.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        check(ffi::array_to_vec_f32(&self.inner, &mut out))?;
        Ok(out)
    }

    /// `mx::argmax` over the flattened array, as an int32 scalar.
    pub fn argmax(&self) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_argmax(&self.inner, &mut out))?;
        take(out)
    }

    /// `mx::argmax` along `axis`, as int32.
    pub fn argmax_axis(&self, axis: i32) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_argmax_axis(&self.inner, axis, &mut out))?;
        take(out)
    }

    /// Compile the fixed `x * 2 + 1` probe tape once.
    pub fn compile_test() -> Result<()> {
        check(ffi::compile_test())
    }

    /// Apply the tape compiled by [`MlxArray::compile_test`].
    pub fn compiled_apply(&self) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::compiled_apply(&self.inner, &mut out))?;
        take(out)
    }

    /// Compile `x * scale + bias` with scale/bias as inputs.
    pub fn compile_test_inputs() -> Result<()> {
        check(ffi::compile_test_inputs())
    }

    /// Apply the input-scalar tape.
    pub fn compiled_apply3(&self, scale: &Self, bias: &Self) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::compiled_apply3(
            &self.inner,
            &scale.inner,
            &bias.inner,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::slice_update(src, update, start, stop, strides)` along one axis.
    /// MLX returns a full `src`-shaped output, not an in-place write.
    pub fn slice_update(&self, update: &Self, axis: i32, start: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_slice_update(
            &self.inner,
            &update.inner,
            axis,
            start,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::slice_update(src, update, starts, stops, strides)` over every
    /// axis. MLX returns a full `src`-shaped output, donated in place when
    /// the source has no other handle.
    pub fn slice_update_region(
        &self,
        update: &Self,
        starts: &[i32],
        stops: &[i32],
        strides: &[i32],
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_slice_update_region(
            &self.inner,
            &update.inner,
            starts,
            stops,
            strides,
            &mut out,
        ))?;
        take(out)
    }

    /// Address of the underlying MLX buffer; a copy changes it.
    pub fn buffer_id(&self) -> Result<u64> {
        let mut out = 0u64;
        check(ffi::array_buffer_id(&self.inner, &mut out))?;
        Ok(out)
    }

    /// `array::is_donatable()`: one owner and no graph-held views.
    pub fn is_donatable(&self) -> Result<bool> {
        let mut out = false;
        check(ffi::array_is_donatable(&self.inner, &mut out))?;
        Ok(out)
    }

    /// `mx::argsort` along `axis`.
    pub fn argsort(&self, axis: i32) -> Result<MlxArray> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_argsort(&self.inner, axis, &mut out))?;
        take(out)
    }

    /// Evaluate and copy the raw row-major bytes out (the inverse of
    /// [`Self::from_bytes`] for the same dtype and shape).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; ffi::array_nbytes(&self.inner)];
        check(ffi::array_copy_bytes(&self.inner, &mut out))?;
        Ok(out)
    }

    /// `astype(int32)`, eval, and copy into a Rust vector.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        check(ffi::array_to_vec_i32(&self.inner, &mut out))?;
        Ok(out)
    }

    /// The value of a one-element array. A scheduled array waits on its own
    /// event only, so work submitted after it does not delay the read.
    pub fn item_i32(&self) -> Result<i32> {
        let mut out = 0i32;
        check(ffi::array_item_i32(&self.inner, &mut out))?;
        Ok(out)
    }

    /// The values of a 32-bit integer array as `i32`. Unlike
    /// [`Self::to_vec_i32`] it queues no new GPU work when the array is
    /// row-contiguous `int32`/`uint32`: a scheduled array (`async_eval`) waits
    /// on its own event only, so work submitted after it keeps running.
    pub fn read_i32(&self) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        check(ffi::array_read_i32(&self.inner, &mut out))?;
        Ok(out)
    }

    /// One `mx::eval` over just this array.
    pub fn eval(&self) -> Result<()> {
        eval(std::slice::from_ref(self))
    }

    /// `mx::zeros(shape, dtype)`.
    pub fn zeros(shape: &[usize], dtype: DType) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_zeros(shape, dtype_name(dtype), &mut out))?;
        take(out)
    }

    /// `mx::zeros(shape, bool)`.
    pub fn zeros_bool(shape: &[usize]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_zeros_bool(shape, &mut out))?;
        take(out)
    }

    /// `mx::full(shape, value, bool)`.
    pub fn full_bool(shape: &[usize], value: bool) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_full_bool(shape, value, &mut out))?;
        take(out)
    }

    /// `mx::full(shape, value, dtype)`.
    pub fn full(shape: &[usize], value: f32, dtype: DType) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_full(shape, value, dtype_name(dtype), &mut out))?;
        take(out)
    }

    /// `mx::arange(start, stop, step, dtype)`.
    pub fn arange(start: f64, stop: f64, step: f64, dtype: DType) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_arange(
            start,
            stop,
            step,
            dtype_name(dtype),
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::reshape`; one dimension may be `-1`.
    pub fn reshape(&self, shape: &[i64]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_reshape(&self.inner, shape, &mut out))?;
        take(out)
    }

    /// `mx::transpose(a, axes)`.
    pub fn transpose(&self, axes: &[i32]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_transpose(&self.inner, axes, &mut out))?;
        take(out)
    }

    /// `mx::slice` with one start/stop/stride per axis.
    pub fn slice(&self, start: &[i32], stop: &[i32], strides: &[i32]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_slice(
            &self.inner,
            start,
            stop,
            strides,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::contiguous`: a row-contiguous copy, so a slice stops pinning its base.
    pub fn contiguous(&self) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_contiguous(&self.inner, &mut out))?;
        take(out)
    }

    /// `mx::exp`.
    pub fn exp(&self) -> Result<Self> {
        unary(self, "exp")
    }

    /// `mx::log`.
    pub fn log(&self) -> Result<Self> {
        unary(self, "log")
    }

    /// `mx::sigmoid`.
    pub fn sigmoid(&self) -> Result<Self> {
        unary(self, "sigmoid")
    }

    /// `nn.silu`: `x * sigmoid(x)`.
    pub fn silu(&self) -> Result<Self> {
        unary(self, "silu")
    }

    /// `mx::sqrt`.
    pub fn sqrt(&self) -> Result<Self> {
        unary(self, "sqrt")
    }

    /// `mx::abs`.
    pub fn abs(&self) -> Result<Self> {
        unary(self, "abs")
    }

    /// `mx::round`.
    pub fn round(&self) -> Result<Self> {
        unary(self, "round")
    }

    /// `mx::sign`.
    pub fn sign(&self) -> Result<Self> {
        unary(self, "sign")
    }

    /// `mx::softmax(a, axis)`.
    pub fn softmax(&self, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_softmax(&self.inner, axis, &mut out))?;
        take(out)
    }

    /// `mx::sum(a, axes, keepdims)`; an empty `axes` reduces every axis.
    pub fn sum(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        reduce(self, "sum", axes, keepdims)
    }

    /// `mx::max(a, axes, keepdims)`; an empty `axes` reduces every axis.
    pub fn max(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        reduce(self, "max", axes, keepdims)
    }

    /// `mx::mean(a, axes, keepdims)`; an empty `axes` reduces every axis.
    pub fn mean(&self, axes: &[i32], keepdims: bool) -> Result<Self> {
        reduce(self, "mean", axes, keepdims)
    }

    /// `mx::matmul(a, b)`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_matmul(&self.inner, &rhs.inner, &mut out))?;
        take(out)
    }

    /// `mx::take(a, indices, axis)`.
    pub fn take(&self, indices: &Self, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_take(&self.inner, &indices.inner, axis, &mut out))?;
        take(out)
    }

    /// `mx::take` over the flattened array.
    pub fn take_flat(&self, indices: &Self) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_take_flat(&self.inner, &indices.inner, &mut out))?;
        take(out)
    }

    /// `mx::take_along_axis(a, indices, axis)`.
    pub fn take_along_axis(&self, indices: &Self, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_take_along_axis(
            &self.inner,
            &indices.inner,
            axis,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::argpartition(a, kth, axis)`.
    pub fn argpartition(&self, kth: i32, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_argpartition(&self.inner, kth, axis, &mut out))?;
        take(out)
    }

    /// `mx::put_along_axis(a, indices, values, axis)`.
    pub fn put_along_axis(&self, indices: &Self, values: &Self, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_put_along_axis(
            &self.inner,
            &indices.inner,
            &values.inner,
            axis,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::as_strided(a, shape, strides, offset)`: a view of the flattened
    /// (made contiguous) array with element strides.
    pub fn as_strided(&self, shape: &[usize], strides: &[i64], offset: usize) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_as_strided(
            &self.inner,
            shape,
            strides,
            offset,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::repeat(a, repeats, axis)`.
    pub fn repeat(&self, repeats: i32, axis: i32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_repeat(&self.inner, repeats, axis, &mut out))?;
        take(out)
    }

    /// `mx::broadcast_to(a, shape)`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_broadcast_to(&self.inner, shape, &mut out))?;
        take(out)
    }

    /// `mx::negative`.
    /// `mx::erf(x)`.
    pub fn erf(&self) -> Result<Self> {
        unary(self, "erf")
    }

    /// `mx::rsqrt(x)`.
    pub fn rsqrt(&self) -> Result<Self> {
        unary(self, "rsqrt")
    }

    /// `mx::square(x)`.
    pub fn square(&self) -> Result<Self> {
        unary(self, "square")
    }

    pub fn negative(&self) -> Result<Self> {
        unary(self, "negative")
    }

    /// `mx::cumsum(a, axis, reverse, inclusive)`.
    pub fn cumsum(&self, axis: i32, reverse: bool, inclusive: bool) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_cumsum(
            &self.inner,
            axis,
            reverse,
            inclusive,
            &mut out,
        ))?;
        take(out)
    }

    /// Table lookup: `mx::take(weight, ids, axis=0)`.
    pub fn embedding(&self, ids: &Self) -> Result<Self> {
        self.take(ids, 0)
    }

    /// `mx::split` into `num_splits` equal parts along `axis`.
    pub fn split(&self, num_splits: i32, axis: i32) -> Result<Vec<Self>> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_split(&self.inner, num_splits, axis, &mut out))?;
        take_list(out)
    }

    /// `mx::split` at `indices`: `[..i0], [i0..i1], …`, like Python.
    pub fn split_at(&self, indices: &[usize], axis: i32) -> Result<Vec<Self>> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_split_at(&self.inner, indices, axis, &mut out))?;
        take_list(out)
    }

    /// `mx::conv1d(x, w, stride, padding, dilation, groups)`; x is `[N, L, C]`.
    pub fn conv1d(
        &self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_conv1d(
            &self.inner,
            &weight.inner,
            stride,
            padding,
            dilation,
            groups,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::fast::rms_norm(x, weight, eps)`.
    pub fn rms_norm(&self, weight: Option<&Self>, eps: f32) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        let weight = weight.map_or(std::ptr::null(), |w| w.inner.as_ptr());
        // SAFETY: null or a pointer to a live array held by the caller.
        check(unsafe { ffi::array_rms_norm(&self.inner, weight, eps, &mut out) })?;
        take(out)
    }

    /// `mx::fast::rope(x, dims, traditional, base, scale, offset)`.
    pub fn rope(
        &self,
        dims: i32,
        traditional: bool,
        base: Option<f32>,
        scale: f32,
        offset: i32,
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_rope(
            &self.inner,
            dims,
            traditional,
            base.unwrap_or(0.0),
            base.is_some(),
            scale,
            offset,
            &mut out,
        ))?;
        take(out)
    }

    /// The same with a per-row `offset` array.
    pub fn rope_offset(
        &self,
        dims: i32,
        traditional: bool,
        base: Option<f32>,
        scale: f32,
        offset: &Self,
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::array_rope_offset(
            &self.inner,
            dims,
            traditional,
            base.unwrap_or(0.0),
            base.is_some(),
            scale,
            &offset.inner,
            &mut out,
        ))?;
        take(out)
    }

    /// `mx::fast::scaled_dot_product_attention(q, k, v, scale, mask)`.
    ///
    /// `mask` is a bool or additive array; `mask_mode` is `""` for an explicit
    /// mask or `"causal"` for a built-in causal mask.
    pub fn scaled_dot_product_attention(
        &self,
        keys: &Self,
        values: &Self,
        scale: f32,
        mask: Option<&Self>,
        mask_mode: &str,
    ) -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        let mask = mask.map_or(std::ptr::null(), |m| m.inner.as_ptr());
        // SAFETY: null or a pointer to a live array held by the caller.
        check(unsafe {
            ffi::array_sdpa(
                &self.inner,
                &keys.inner,
                &values.inner,
                scale,
                mask,
                mask_mode,
                &mut out,
            )
        })?;
        take(out)
    }
}

impl Clone for MlxArray {
    /// Refcount bump. Panics only if the bridge itself fails (OOM).
    fn clone(&self) -> Self {
        self.try_clone()
            .unwrap_or_else(|err| panic!("MlxArray::clone failed: {err}"))
    }
}

impl std::fmt::Debug for MlxArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxArray")
            .field("dtype", &self.dtype())
            .field("shape", &self.shape())
            .finish()
    }
}

/// Evaluate the whole set in one graph pass (the graph boundary).
pub fn eval(arrays: &[MlxArray]) -> Result<()> {
    let pointers: Vec<*const ffi::MlxArray> = arrays.iter().map(|a| a.inner.as_ptr()).collect();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    check(unsafe { ffi::eval_arrays(&pointers) })
}

/// Per-op host cost probe; see `direct.cc`.
pub fn probe_replay(n: u32) -> Vec<f64> {
    ffi::probe_replay(n)
}

pub fn gpu_queue_priority(prio: i64) -> i64 {
    ffi::gpu_queue_priority(prio)
}

pub fn gpu_probe_ms() -> Option<f64> {
    let ms = ffi::gpu_probe_ms();
    (ms >= 0.0).then_some(ms)
}

/// Debug: names of the unevaluated primitives behind `arrays`, inputs
/// first, one per node (views included; most others are one kernel each).
pub fn graph_primitives(arrays: &[&MlxArray]) -> Result<Vec<String>> {
    let pointers: Vec<*const ffi::MlxArray> = arrays.iter().map(|a| a.inner.as_ptr()).collect();
    let mut out = String::new();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    check(unsafe { ffi::graph_primitives(&pointers, &mut out) })?;
    Ok(out.lines().map(str::to_string).collect())
}

/// Schedule the graph on the device and return without waiting for it.
pub fn async_eval(arrays: &[&MlxArray]) -> Result<()> {
    let pointers: Vec<*const ffi::MlxArray> = arrays.iter().map(|a| a.inner.as_ptr()).collect();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    check(unsafe { ffi::async_eval_arrays(&pointers) })
}

/// `mx::quantize`. Affine yields `(wq, scales, Some(biases))`; modes without
/// biases (mxfp4, nvfp4) yield `None`.
pub fn quantize(
    w: &MlxArray,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<(MlxArray, MlxArray, Option<MlxArray>)> {
    let mut wq = cxx::UniquePtr::null();
    let mut scales = cxx::UniquePtr::null();
    let mut biases = cxx::UniquePtr::null();
    check(ffi::quantize(
        &w.inner,
        group_size,
        bits,
        mode,
        &mut wq,
        &mut scales,
        &mut biases,
    ))?;
    let biases = if biases.is_null() {
        None
    } else {
        Some(take(biases)?)
    };
    Ok((take(wq)?, take(scales)?, biases))
}

/// Quantized matmul: `x @ dequant(w).T` when `transpose`.
pub fn qmm(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    transpose: bool,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    let biases = biases.map_or(std::ptr::null(), |b| b.inner.as_ptr());
    // SAFETY: null or a pointer to a live array held by the caller.
    check(unsafe {
        ffi::qmm(
            &x.inner,
            &w.inner,
            &scales.inner,
            biases,
            transpose,
            group_size,
            bits,
            mode,
            &mut out,
        )
    })?;
    take(out)
}

/// Quantized matmul with a per-token expert gather.
///
/// `indices` are flat indices along the batch dimensions of `w`, matching the
/// mlx-lm MoE shape: 4-D `x` `[B, T, 1, D]`, indices `[B, T, topk]`.
pub fn gather_qmm(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: Option<&MlxArray>,
    indices: Option<&MlxArray>,
    transpose: bool,
    group_size: i32,
    bits: i32,
    mode: &str,
    sorted_indices: bool,
) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    let biases = biases.map_or(std::ptr::null(), |b| b.inner.as_ptr());
    let indices = indices.map_or(std::ptr::null(), |i| i.inner.as_ptr());
    // SAFETY: null or a pointer to a live array held by the caller.
    check(unsafe {
        ffi::gather_qmm(
            &x.inner,
            &w.inner,
            &scales.inner,
            biases,
            indices,
            transpose,
            group_size,
            bits,
            mode,
            sorted_indices,
            &mut out,
        )
    })?;
    take(out)
}

/// Matmul with a per-row gather of the batch dimensions of `b` (and of
/// `a`): `mx::gather_mm`. `b` is used as stored, `[..., K, N]`; pass a
/// transposed view for `x @ w.T`. The MoE shape is 4-D `a` `[B, T, 1, K]`
/// with `rhs_indices` `[B, T, topk]`.
pub fn gather_mm(
    a: &MlxArray,
    b: &MlxArray,
    lhs_indices: Option<&MlxArray>,
    rhs_indices: Option<&MlxArray>,
    sorted_indices: bool,
) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    let lhs = lhs_indices.map_or(std::ptr::null(), |i| i.inner.as_ptr());
    let rhs = rhs_indices.map_or(std::ptr::null(), |i| i.inner.as_ptr());
    // SAFETY: null or a pointer to a live array held by the caller.
    check(unsafe { ffi::gather_mm(&a.inner, &b.inner, lhs, rhs, sorted_indices, &mut out) })?;
    take(out)
}

/// `mx::concatenate(arrays, axis)`.
pub fn concatenate(arrays: &[&MlxArray], axis: i32) -> Result<MlxArray> {
    let pointers: Vec<*const ffi::MlxArray> = arrays.iter().map(|a| a.inner.as_ptr()).collect();
    let mut out = cxx::UniquePtr::null();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    check(unsafe { ffi::array_concatenate(&pointers, axis, &mut out) })?;
    take(out)
}

/// The unevaluated nodes behind `outputs` by primitive name, once per
/// primitive: `total=N Name=n ...`. A diagnostic for counting the kernels an
/// eval would encode; it evaluates nothing.
pub fn graph_census(outputs: &[&MlxArray]) -> String {
    let pointers: Vec<*const ffi::MlxArray> = outputs.iter().map(|a| a.inner.as_ptr()).collect();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    unsafe { ffi::graph_census(&pointers) }
}

/// `mx::depends(inputs, dependencies)`: the inputs unchanged, evaluated only
/// after the dependencies.
pub fn depends(inputs: &[&MlxArray], dependencies: &[&MlxArray]) -> Result<Vec<MlxArray>> {
    let inputs: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
    let deps: Vec<*const ffi::MlxArray> = dependencies.iter().map(|a| a.inner.as_ptr()).collect();
    let mut out = cxx::UniquePtr::null();
    // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
    check(unsafe { ffi::array_depends(&inputs, &deps, &mut out) })?;
    take_list(out)
}

/// `mx::random::key(seed)`: a PRNG key, a `uint32[2]` array.
pub fn random_key(seed: u64) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::random_key(seed, &mut out))?;
    take(out)
}

/// `mx::random::split(key)`: `(next key, subkey)`, lazily.
pub fn random_split(key: &MlxArray) -> Result<(MlxArray, MlxArray)> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::random_split(&key.inner, &mut out))?;
    let mut parts = take_list(out)?;
    if parts.len() != 2 {
        return Err(Error::Mlx("random split did not return two keys".into()));
    }
    let sub = parts.pop().unwrap();
    let next = parts.pop().unwrap();
    Ok((next, sub))
}

/// `mx::random::categorical(logits, axis, key)`: a draw from
/// `softmax(logits)` along `axis` (Gumbel-max), as an integer array. `-inf`
/// logits are never drawn.
pub fn random_categorical(logits: &MlxArray, axis: i32, key: &MlxArray) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::random_categorical(
        &logits.inner,
        axis,
        &key.inner,
        &mut out,
    ))?;
    take(out)
}

/// `mx::where(condition, x, y)`.
pub fn where_select(condition: &MlxArray, x: &MlxArray, y: &MlxArray) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_where(
        &condition.inner,
        &x.inner,
        &y.inner,
        &mut out,
    ))?;
    take(out)
}

/// `mx::where(condition, x, scalar)`; the scalar takes `x`'s dtype.
pub fn where_scalar(condition: &MlxArray, x: &MlxArray, value: f32) -> Result<MlxArray> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_where_scalar(
        &condition.inner,
        &x.inner,
        value,
        &mut out,
    ))?;
    take(out)
}

macro_rules! binary_ops {
    ($($name:ident, $scalar:ident, $op:literal;)*) => {
        impl MlxArray {
            $(
                #[doc = concat!("`mx::", $op, "(a, b)`.")]
                pub fn $name(&self, rhs: &Self) -> Result<Self> {
                    binary(self, rhs, $op)
                }

                #[doc = concat!(
                    "`mx::", $op, "(a, scalar)`; the scalar takes `self`'s dtype."
                )]
                pub fn $scalar(&self, value: f32) -> Result<Self> {
                    binary_scalar(self, value, $op)
                }
            )*
        }
    };
}

binary_ops! {
    add, add_scalar, "add";
    subtract, subtract_scalar, "subtract";
    multiply, multiply_scalar, "multiply";
    divide, divide_scalar, "divide";
    maximum, maximum_scalar, "maximum";
    minimum, minimum_scalar, "minimum";
    equal, equal_scalar, "equal";
    not_equal, not_equal_scalar, "not_equal";
    less, less_scalar, "less";
    less_equal, less_equal_scalar, "less_equal";
    greater, greater_scalar, "greater";
    greater_equal, greater_equal_scalar, "greater_equal";
    logaddexp, logaddexp_scalar, "logaddexp";
    floor_divide, floor_divide_scalar, "floor_divide";
    logical_and, logical_and_scalar, "logical_and";
}

// ---------------------------------------------------------------------------
// Custom Metal kernels
// ---------------------------------------------------------------------------

/// Metal math mode used to compile a custom kernel.
///
/// `Safe` keeps IEEE behavior for special values (`exp(-inf) == 0`), which
/// masked softmax kernels rely on; `Relaxed` and `Fast` trade that away.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MathMode {
    #[default]
    Safe,
    Relaxed,
    Fast,
}

impl MathMode {
    fn code(self) -> i32 {
        match self {
            MathMode::Safe => 0,
            MathMode::Relaxed => 1,
            MathMode::Fast => 2,
        }
    }
}

/// Creation options for [`metal_kernel`], matching `mx::fast::CompileOptions`.
#[derive(Clone, Debug)]
pub struct MetalKernelOptions {
    /// MSL inserted before the generated function; it must end with a newline.
    pub header: String,
    /// Copy inputs to row-contiguous layout before launch (MLX default: true).
    pub ensure_row_contiguous: bool,
    /// Declare outputs as `device atomic<T>`.
    pub atomic_outputs: bool,
    pub math_mode: MathMode,
}

impl Default for MetalKernelOptions {
    fn default() -> Self {
        Self {
            header: String::new(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
            math_mode: MathMode::Safe,
        }
    }
}

/// One output of a custom kernel.
#[derive(Clone, Debug)]
pub struct MetalOutput {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Template argument for a custom kernel: `["T", mx.float32]` in Python.
#[derive(Clone, Copy, Debug)]
pub enum TemplateArg {
    Bool(bool),
    Int(i32),
    DType(DType),
}

/// A single-use `mx::Event` on the creating thread's compute stream: the non-draining handoff between the GPU stream and a
/// host thread (the ANE worker). Create it on the model thread; the other thread only calls [`Event::wait_host`] and
/// [`Event::signal_host`].
pub struct Event {
    inner: cxx::UniquePtr<ffi::AneEvent>,
}

// The C++ event is an `mx::Event` (a shared Metal event); its host-side calls are thread safe.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new() -> Result<Self> {
        let mut out = cxx::UniquePtr::null();
        check(ffi::ane_event_new(&mut out))?;
        if out.is_null() {
            return Err(Error::Mlx("ane_event_new returned no event".into()));
        }
        Ok(Self { inner: out })
    }

    /// Graph node over `inputs` (outputs alias them): once they are computed the compute stream signals the event. Evaluate
    /// the outputs (`async_eval`) for the signal to be submitted.
    pub fn signal_after(&self, inputs: &[&MlxArray]) -> Result<Vec<MlxArray>> {
        let pointers: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
        let mut out = cxx::UniquePtr::null();
        // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
        check(unsafe { ffi::ane_event_signal_node(&self.inner, &pointers, &mut out) })?;
        take_list(out)
    }

    /// Graph node over `inputs` (outputs alias them): the compute stream waits for the event before anything reading the
    /// outputs runs. Returns at once.
    pub fn wait_before(&self, inputs: &[&MlxArray]) -> Result<Vec<MlxArray>> {
        let pointers: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
        let mut out = cxx::UniquePtr::null();
        // SAFETY: as above.
        check(unsafe { ffi::ane_event_wait_node(&self.inner, &pointers, &mut out) })?;
        take_list(out)
    }

    /// Block the calling (non-model) thread until the event is signaled.
    pub fn wait_host(&self) -> Result<()> {
        check(ffi::ane_event_wait_host(&self.inner))
    }

    pub fn signal_host(&self) -> Result<()> {
        check(ffi::ane_event_signal_host(&self.inner))
    }
}

/// Handle to a JIT-compiled kernel from `mx::fast::metal_kernel`.
///
/// `!Send + !Sync`, like [`MlxArray`]: compiling and launching on the owning
/// thread keeps the MLX stream association intact.
pub struct MetalKernel {
    inner: cxx::UniquePtr<ffi::MetalKernel>,
    _thread_bound: PhantomData<*mut ()>,
}

/// True when the compute device is a Metal GPU: the Metal-only kernels
/// (`metal_kernel`, `fused_kernel`) can run.
pub fn metal_available() -> bool {
    ffi::metal_available()
}

/// The backend the compute device runs on: `"metal"`, `"cuda"` or `"cpu"`.
/// `TACHYON_DEVICE=cpu` selects the CPU even when a GPU is present.
pub fn compute_backend() -> String {
    ffi::compute_backend()
}

/// True when the compute device is a CUDA GPU.
pub fn cuda_available() -> bool {
    compute_backend() == "cuda"
}

/// Compile a custom CUDA kernel (`mx::fast::cuda_kernel`).
///
/// `source` is the kernel body; MLX generates the `__global__` signature from
/// the names and the dtypes at launch, and template args become `constexpr`
/// lines. Launch it with [`MetalKernel::apply`]: grid is in threads.
pub fn cuda_kernel(
    name: &str,
    input_names: &[&str],
    output_names: &[&str],
    source: &str,
    header: &str,
    ensure_row_contiguous: bool,
    shared_memory: i32,
) -> Result<MetalKernel> {
    let inputs: Vec<String> = input_names.iter().map(|n| (*n).to_owned()).collect();
    let outputs: Vec<String> = output_names.iter().map(|n| (*n).to_owned()).collect();
    let mut out = cxx::UniquePtr::null();
    check(ffi::cuda_kernel(
        name,
        &inputs,
        &outputs,
        source,
        header,
        ensure_row_contiguous,
        shared_memory,
        &mut out,
    ))?;
    if out.is_null() {
        return Err(Error::Mlx("cuda_kernel returned null".into()));
    }
    Ok(MetalKernel {
        inner: out,
        _thread_bound: PhantomData,
    })
}

/// `mx::fast::gated_delta_update`: `q/k [B,T,Hk,Dk]`, `v [B,T,Hv,Dv]`,
/// `g/beta [B,T,Hv]`, `state [B,Hv,Dv,Dk]` -> `(y [B,T,Hv,Dv], state)`.
pub fn gated_delta_update(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
) -> Result<(MlxArray, MlxArray)> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::array_gated_delta_update(
        &q.inner,
        &k.inner,
        &v.inner,
        &g.inner,
        &beta.inner,
        &state.inner,
        &mut out,
    ))?;
    let mut list = take_list(out)?;
    if list.len() != 2 {
        return Err(Error::Mlx(format!(
            "gated_delta_update returned {} arrays",
            list.len()
        )));
    }
    let state = list.pop().unwrap();
    let y = list.pop().unwrap();
    Ok((y, state))
}

/// Compile a custom kernel from MSL.
///
/// `source` is the kernel *body* only; MLX generates the signature from
/// `input_names`, `output_names` and the dtypes passed to
/// [`MetalKernel::apply`]. Launch it with the same input order as
/// `input_names`.
pub fn metal_kernel(
    name: &str,
    input_names: &[&str],
    output_names: &[&str],
    source: &str,
    options: &MetalKernelOptions,
) -> Result<MetalKernel> {
    let inputs: Vec<String> = input_names.iter().map(|n| (*n).to_owned()).collect();
    let outputs: Vec<String> = output_names.iter().map(|n| (*n).to_owned()).collect();
    let mut out = cxx::UniquePtr::null();
    check(ffi::metal_kernel(
        name,
        &inputs,
        &outputs,
        source,
        &options.header,
        options.ensure_row_contiguous,
        options.atomic_outputs,
        options.math_mode.code(),
        &mut out,
    ))?;
    if out.is_null() {
        return Err(Error::Mlx("bridge produced a null kernel".into()));
    }
    Ok(MetalKernel {
        inner: out,
        _thread_bound: PhantomData,
    })
}

impl MetalKernel {
    /// Launch the kernel and return one array per output name.
    ///
    /// `grid` and `threadgroup` are the 3-D `dispatchThreads` arguments.
    /// `init_value` pre-fills every output before the launch (`None` leaves
    /// outputs uninitialized, like MLX); `verbose` prints the generated MSL.
    pub fn apply(
        &self,
        inputs: &[&MlxArray],
        outputs: &[MetalOutput],
        grid: [i32; 3],
        threadgroup: [i32; 3],
        template_args: &[(&str, TemplateArg)],
        init_value: Option<f32>,
        verbose: bool,
    ) -> Result<Vec<MlxArray>> {
        let pointers: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
        let mut specs = Vec::with_capacity(outputs.len());
        for output in outputs {
            specs.push(ffi::MetalOutputSpec {
                shape: output.shape.clone(),
                dtype: dtype_name(output.dtype).to_owned(),
            });
        }
        let mut templ = Vec::with_capacity(template_args.len());
        for (name, arg) in template_args {
            let (kind, int_value, bool_value, dtype) = match arg {
                TemplateArg::Bool(value) => (0, 0, *value, String::new()),
                TemplateArg::Int(value) => (1, *value, false, String::new()),
                TemplateArg::DType(dtype) => (2, 0, false, dtype_name(*dtype).to_owned()),
            };
            templ.push(ffi::MetalTemplateArg {
                name: (*name).to_owned(),
                kind,
                int_value,
                bool_value,
                dtype,
            });
        }
        let mut out = cxx::UniquePtr::null();
        // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
        check(unsafe {
            ffi::metal_kernel_apply(
                &self.inner,
                &pointers,
                &specs,
                &grid,
                &threadgroup,
                &templ,
                init_value.unwrap_or(0.0),
                init_value.is_some(),
                verbose,
                &mut out,
            )
        })?;
        take_list(out)
    }
}

impl std::fmt::Debug for MetalKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalKernel").finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Fused kernels
// ---------------------------------------------------------------------------

/// MLX's Metal preamble (bf16, math helpers, unary and binary op functors),
/// flattened from the headers of the linked MLX at build time.
pub const METAL_PREAMBLE: &str = include_str!(concat!(env!("OUT_DIR"), "/mlx_preamble.metal"));

/// MLX's quantized matrix-vector helpers (`load_vector`, `qdot`, `qmv_*_impl`).
pub const METAL_QUANTIZED: &str = include_str!(concat!(env!("OUT_DIR"), "/mlx_quantized.metal"));

/// MLX's whole quantized-matmul header with the steel GEMM headers it needs
/// (`qmm_t_impl`, `BlockMMA`, the block loaders), for kernels that tile a
/// quantized matmul differently but must round exactly as MLX's own does.
pub const METAL_QMM: &str = include_str!(concat!(env!("OUT_DIR"), "/mlx_qmm.metal"));

/// One compiled kernel function. Unlike [`MetalKernel`] the caller writes the
/// whole MSL function, and a launch costs one cheap graph node.
pub struct FusedKernel {
    inner: cxx::UniquePtr<ffi::FusedKernel>,
    _thread_bound: PhantomData<*mut ()>,
}

/// Compile `function` from the complete MSL `source`. `library` keys MLX's
/// library cache: the same name never compiles twice.
pub fn fused_kernel(
    library: &str,
    source: &str,
    function: &str,
    math_mode: MathMode,
) -> Result<FusedKernel> {
    let mut out = cxx::UniquePtr::null();
    check(ffi::fused_kernel(
        library,
        source,
        function,
        math_mode.code(),
        &mut out,
    ))?;
    if out.is_null() {
        return Err(Error::Mlx("bridge produced a null kernel".into()));
    }
    Ok(FusedKernel {
        inner: out,
        _thread_bound: PhantomData,
    })
}

impl FusedKernel {
    /// Buffers bind in order: `inputs`, then `outputs`, then `params` (one
    /// constant struct, skipped when empty). Inputs must be row contiguous.
    pub fn launch(
        &self,
        inputs: &[&MlxArray],
        outputs: &[MetalOutput],
        params: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
    ) -> Result<Vec<MlxArray>> {
        let pointers: Vec<*const ffi::MlxArray> = inputs.iter().map(|a| a.inner.as_ptr()).collect();
        let mut specs = Vec::with_capacity(outputs.len());
        for output in outputs {
            specs.push(ffi::MetalOutputSpec {
                shape: output.shape.clone(),
                dtype: dtype_name(output.dtype).to_owned(),
            });
        }
        let mut out = cxx::UniquePtr::null();
        // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
        check(unsafe {
            ffi::fused_kernel_launch(
                &self.inner,
                &pointers,
                &specs,
                params,
                &grid,
                &threadgroup,
                &mut out,
            )
        })?;
        take_list(out)
    }

    /// Same as [`FusedKernel::launch`] but with fixed-size stack arrays:
    /// no `Vec<*const>` / `Vec<MetalOutputSpec>` / per-output `String` heap
    /// allocation. The launch itself is unchanged.
    pub fn launch_stack<const N_IN: usize, const N_OUT: usize>(
        &self,
        inputs: [&MlxArray; N_IN],
        outputs: [MetalOutput; N_OUT],
        params: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
    ) -> Result<Vec<MlxArray>> {
        let pointers: [*const ffi::MlxArray; N_IN] =
            std::array::from_fn(|i| inputs[i].inner.as_ptr());
        let specs: [ffi::MetalOutputSpec; N_OUT] = std::array::from_fn(|i| ffi::MetalOutputSpec {
            shape: outputs[i].shape.clone(),
            dtype: dtype_name(outputs[i].dtype).to_owned(),
        });
        let mut out = cxx::UniquePtr::null();
        // SAFETY: every pointer comes from a live `MlxArray` held by the caller.
        check(unsafe {
            ffi::fused_kernel_launch(
                &self.inner,
                &pointers,
                &specs,
                params,
                &grid,
                &threadgroup,
                &mut out,
            )
        })?;
        take_list(out)
    }
}

impl std::fmt::Debug for FusedKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedKernel").finish_non_exhaustive()
    }
}
