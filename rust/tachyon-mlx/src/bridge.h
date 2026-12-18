#pragma once

#include "rust/cxx.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlx::core {
class array;
}

namespace tachyon {

struct DeviceInfo;
struct MemoryStats;
struct Status;
struct MetalOutputSpec;
struct MetalTemplateArg;

/// Opaque handle to a refcounted MLX array.
///
/// Every operation catches its exceptions; nothing thrown in C++ may cross the
/// bridge, so the Rust side sees either a zero `Status` or an error message.
class MlxArray {
 public:
  explicit MlxArray(std::shared_ptr<mlx::core::array> array);

  const std::shared_ptr<mlx::core::array>& array() const;

 private:
  std::shared_ptr<mlx::core::array> array_;
};

/// Result of a split: `size()` arrays, fetched with `list_at`.
class MlxArrayList {
 public:
  explicit MlxArrayList(std::vector<std::shared_ptr<mlx::core::array>> arrays);

  std::size_t size() const;

  const std::vector<std::shared_ptr<mlx::core::array>>& arrays() const;

  void push(std::shared_ptr<mlx::core::array> array);

 private:
  std::vector<std::shared_ptr<mlx::core::array>> arrays_;
};

/// A Metal shared event for the ANE handoff (tachyon-model qwen4/ane.rs): single use, value 1. The GPU side is a graph node
/// that signals / waits it in the compute stream; the host side is `wait_host` / `signal_host` on the Core ML worker thread.
class AneEvent {
 public:
  struct Impl;

  explicit AneEvent(std::shared_ptr<Impl> impl);

  const Impl& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

/// Opaque handle to a JIT-compiled custom kernel from `mx::fast::metal_kernel`.
///
/// The kernel is a `std::function` (an alias, so it cannot be named in this
/// header); the pimpl keeps the MLX dependency out of the bridge header.
class MetalKernel {
 public:
  struct Impl;

  explicit MetalKernel(std::shared_ptr<Impl> impl);

  const Impl& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

/// A function traced by `mx::compile`: the tape replays without calling
/// back into Rust once a shape signature has been traced.
class CompiledFn {
 public:
  struct Impl;

  explicit CompiledFn(std::shared_ptr<Impl> impl);

  const Impl& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

/// Opaque handle to one compiled fused kernel (a Metal pipeline state).
class FusedKernel {
 public:
  struct Impl;

  explicit FusedKernel(std::shared_ptr<Impl> impl);

  const Impl& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

rust::String mlx_version();
DeviceInfo device_info();
MemoryStats memory_stats();
size_t memory_set_cache_limit(size_t bytes);
size_t recommended_working_set();
size_t memory_set_wired_limit(size_t bytes);
size_t memory_locked_bytes();
void memory_clear_cache();
void memory_reset_peak();
double probe_qmm(uint32_t m);

/// Per-op host cost: lazy graph vs hand-called eval_gpu vs raw dispatch.
rust::Vec<double> probe_replay(uint32_t n);
int64_t gpu_queue_priority(int64_t prio);
double gpu_probe_ms();

/// True when the compute device is a Metal GPU.
bool metal_available();

/// "metal", "cuda" or "cpu": the backend the compute device runs on.
rust::String compute_backend();

/// `mx::ones(shape, dtype)`.
Status array_ones(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// Copy Rust-owned f32 values into a fresh f32 array.
Status array_from_f32(
    rust::Slice<const std::size_t> shape,
    rust::Slice<const float> values,
    std::unique_ptr<MlxArray>& out);

/// Reinterpret little-endian bytes as `dtype` (no numeric conversion).
Status array_from_bytes(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    rust::Slice<const uint8_t> bytes,
    std::unique_ptr<MlxArray>& out);

/// A `dtype` array over bytes of a read-only shard mapping, without a copy
/// (clean file-backed pages the kernel may drop). `offset` is absolute in
/// the file and a multiple of the item size.
Status array_from_mapped_file(
    rust::Str path,
    uint64_t offset,
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// Bytes of tensors handed out by [`array_from_mapped_file`] so far.
uint64_t mapped_weight_bytes();

/// A read-only whole-file mapping of a prefix snapshot. Unlike the weight
/// shards it is not registered anywhere: the handle and every array made over
/// it share ownership, and the file is unmapped when the last of them goes.
class SnapshotMap {
 public:
  struct Impl;

  explicit SnapshotMap(std::shared_ptr<Impl> impl);

  const std::shared_ptr<Impl>& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

/// Map the whole file open at `fd` read-only (`MAP_SHARED`); the caller
/// keeps (and closes) the descriptor, the mapping outlives it.
Status snapshot_map_fd(int32_t fd, std::unique_ptr<SnapshotMap>& out);

/// The mapped bytes, valid while `m` lives.
rust::Slice<const uint8_t> snapshot_map_bytes(const SnapshotMap& m);

/// A `dtype` array over `offset..` of the mapping without a copy (a Metal
/// no-copy buffer over the tensor's pages); it keeps the mapping alive.
/// `offset` must be a multiple of the item size; an allocator that would
/// copy is an error, never a silent copy.
Status array_from_snapshot_map(
    const SnapshotMap& m,
    uint64_t offset,
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// Snapshot mappings not yet unmapped (handles plus arrays keep one alive).
uint64_t snapshot_maps_live();

/// Copy Rust-owned bool values into a fresh bool array.
Status array_from_bool(
    rust::Slice<const std::size_t> shape,
    rust::Slice<const bool> values,
    std::unique_ptr<MlxArray>& out);

/// `mx::astype(a, dtype)`.
Status array_astype(
    const MlxArray& a,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// Refcount bump: the new handle shares the buffers of `a`.
Status array_clone(const MlxArray& a, std::unique_ptr<MlxArray>& out);

rust::Vec<std::size_t> array_shape(const MlxArray& a);
rust::String array_dtype(const MlxArray& a);

/// Materialise `a` as contiguous f32 and copy it into a Rust vector.
Status array_to_vec_f32(const MlxArray& a, rust::Vec<float>& out);

/// Bytes of `a` in row-major order (`size * itemsize`), no evaluation.
std::size_t array_nbytes(const MlxArray& a);

/// Evaluate `a`, make it row-contiguous and copy its raw bytes into `dst`
/// (`dst.size()` must equal `array_nbytes(a)`).
Status array_copy_bytes(const MlxArray& a, rust::Slice<uint8_t> dst);

/// `mx::astype(a, int32)` then `eval`, copied into a Rust vector.
Status array_to_vec_i32(const MlxArray& a, rust::Vec<int32_t>& out);
Status array_item_i32(const MlxArray& a, int32_t& out);
/// The values of an int32/uint32 array; waits on the array's own event and,
/// when it is row-contiguous, queues no GPU work.
Status array_read_i32(const MlxArray& a, rust::Vec<int32_t>& out);

/// One `mx::eval` over the whole set (graph boundary).
Status eval_arrays(rust::Slice<const MlxArray* const> arrays);

/// Debug: the unevaluated primitives behind `arrays`, one name per node (a
/// multi-output node once), inputs before users. Views count too.
Status graph_primitives(rust::Slice<const MlxArray* const> arrays, rust::String& out);

/// `mx::async_eval`: schedule the graph and return before the device is done.
Status async_eval_arrays(rust::Slice<const MlxArray* const> arrays);

/// `mx::quantize(w, group_size, bits, mode)`; affine yields wq/scales/biases.
Status quantize(
    const MlxArray& w,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& wq,
    std::unique_ptr<MlxArray>& scales,
    std::unique_ptr<MlxArray>& biases);

/// `mx::quantized_matmul(x, w, scales, biases, transpose, ...)`.
Status qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,
    bool transpose,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& out);

/// `mx::dequantize(w, scales, biases, group_size, bits, mode)`.
Status array_dequantize(
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& out);

/// `mx::gather_qmm(x, w, scales, biases, rhs_indices, transpose, ...)`.
Status gather_qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,
    const MlxArray* rhs_indices,
    bool transpose,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    bool sorted_indices,
    std::unique_ptr<MlxArray>& out);

/// `mx::gather_mm(a, b, lhs_indices, rhs_indices, sorted_indices)`: `b` is
/// used as stored (`[..., K, N]`), so a caller wanting `x @ w.T` passes a
/// transposed view.
Status gather_mm(
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray* lhs_indices,
    const MlxArray* rhs_indices,
    bool sorted_indices,
    std::unique_ptr<MlxArray>& out);

/// `mx::argmax(a)` over the flattened array.
Status array_argmax(const MlxArray& a, std::unique_ptr<MlxArray>& out);
Status array_argmax_axis(
    const MlxArray& a,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

/// Append `a` to `list` (for the Rust trace callback's outputs).
void list_push(MlxArrayList& list, const MlxArray& a);

/// `mx::detail::compile` of the Rust function registered under `key`
/// (`tachyon_compiled_trace`); `key` also names the tape in MLX's cache.
Status compiled_new(uint64_t key, bool shapeless, std::unique_ptr<CompiledFn>& out);

/// Run the compiled function: traces on a new shape signature, replays
/// otherwise.
Status compiled_call(
    const CompiledFn& fn,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out);

/// `mx::enable_compile()` / `mx::disable_compile()` (disabled: every call
/// runs the Rust function eagerly).
void compile_set_enabled(bool enabled);

/// Compile a fixed `x * 2 + 1` tape once; probe only.
Status compile_test();

/// Apply the tape from `compile_test()`.
Status compiled_apply(const MlxArray& a, std::unique_ptr<MlxArray>& out);

/// Compile `x * scale + bias` with scale/bias as inputs; probe only.
Status compile_test_inputs();

Status compiled_apply3(
    const MlxArray& x,
    const MlxArray& scale,
    const MlxArray& bias,
    std::unique_ptr<MlxArray>& out);

/// `mx::slice_update(src, update, start, stop, strides)` along one axis.
Status array_slice_update(
    const MlxArray& src,
    const MlxArray& update,
    int32_t axis,
    int32_t start,
    std::unique_ptr<MlxArray>& out);

/// `mx::slice_update(src, update, starts, stops, strides)` over every axis.
Status array_slice_update_region(
    const MlxArray& src,
    const MlxArray& update,
    rust::Slice<const int32_t> starts,
    rust::Slice<const int32_t> stops,
    rust::Slice<const int32_t> strides,
    std::unique_ptr<MlxArray>& out);

Status ane_event_new(std::unique_ptr<AneEvent>& out);
/// Graph node: outputs alias `inputs`; once they are computed the compute stream signals the event.
Status ane_event_signal_node(
    const AneEvent& e,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out);
/// Graph node: outputs alias `inputs`; the compute stream waits for the event before anything that reads the outputs.
Status ane_event_wait_node(
    const AneEvent& e,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out);
Status ane_event_wait_host(const AneEvent& e);
Status ane_event_signal_host(const AneEvent& e);

Status array_buffer_id(const MlxArray& a, uint64_t& out);
Status array_is_donatable(const MlxArray& a, bool& out);

/// `mx::argsort(a, axis)`.
Status array_argsort(const MlxArray& a, int32_t axis, std::unique_ptr<MlxArray>& out);

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

/// `mx::zeros(shape, dtype)`.
Status array_zeros(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// `mx::full(shape, value, dtype)`.
Status array_full(
    rust::Slice<const std::size_t> shape,
    float value,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

/// `mx::zeros(shape, bool)`.
Status array_zeros_bool(
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArray>& out);

/// `mx::full(shape, value, bool)`.
Status array_full_bool(
    rust::Slice<const std::size_t> shape,
    bool value,
    std::unique_ptr<MlxArray>& out);

/// `mx::arange(start, stop, step, dtype)`.
Status array_arange(
    double start,
    double stop,
    double step,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out);

// ---------------------------------------------------------------------------
// Elementwise: `name` is "add" | "subtract" | "multiply" | "divide" |
// "maximum" | "minimum" | "equal" | "not_equal" | "less" | "less_equal" |
// "greater" | "greater_equal". Scalars carry the array dtype, like a Python
// weak scalar.
// ---------------------------------------------------------------------------

Status array_binary(
    const MlxArray& a,
    const MlxArray& b,
    rust::Str name,
    std::unique_ptr<MlxArray>& out);

Status array_binary_scalar(
    const MlxArray& a,
    rust::Str name,
    float value,
    std::unique_ptr<MlxArray>& out);

/// `name` is "exp" | "log" | "sigmoid" | "silu" | "sqrt" | "abs" | "sign".
Status array_unary(
    const MlxArray& a,
    rust::Str name,
    std::unique_ptr<MlxArray>& out);

/// `mx::softmax(a, axis)`.
Status array_softmax(
    const MlxArray& a,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

/// `name` is "sum" | "mean"; empty `axes` reduces every axis.
Status array_reduce(
    const MlxArray& a,
    rust::Str name,
    rust::Slice<const int32_t> axes,
    bool keepdims,
    std::unique_ptr<MlxArray>& out);

/// `mx::where(condition, x, y)`.
Status array_where(
    const MlxArray& condition,
    const MlxArray& x,
    const MlxArray& y,
    std::unique_ptr<MlxArray>& out);

/// `mx::where(condition, x, scalar)`.
Status array_where_scalar(
    const MlxArray& condition,
    const MlxArray& x,
    float value,
    std::unique_ptr<MlxArray>& out);

// ---------------------------------------------------------------------------
// Shape and indexing
// ---------------------------------------------------------------------------

Status array_reshape(
    const MlxArray& a,
    rust::Slice<const int64_t> shape,
    std::unique_ptr<MlxArray>& out);

Status array_transpose(
    const MlxArray& a,
    rust::Slice<const int32_t> axes,
    std::unique_ptr<MlxArray>& out);

/// `mx::slice` with one start/stop/stride per axis.
Status array_slice(
    const MlxArray& a,
    rust::Slice<const int32_t> start,
    rust::Slice<const int32_t> stop,
    rust::Slice<const int32_t> strides,
    std::unique_ptr<MlxArray>& out);

/// `mx::contiguous`: a row-contiguous copy of `a`.
Status array_contiguous(const MlxArray& a, std::unique_ptr<MlxArray>& out);

Status array_concatenate(
    rust::Slice<const MlxArray* const> arrays,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status array_split(
    const MlxArray& a,
    int32_t num_splits,
    int32_t axis,
    std::unique_ptr<MlxArrayList>& out);

Status array_split_at(
    const MlxArray& a,
    rust::Slice<const std::size_t> indices,
    int32_t axis,
    std::unique_ptr<MlxArrayList>& out);

std::size_t list_size(const MlxArrayList& list);

Status list_at(
    const MlxArrayList& list,
    std::size_t index,
    std::unique_ptr<MlxArray>& out);

Status array_take(
    const MlxArray& a,
    const MlxArray& indices,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status array_take_flat(
    const MlxArray& a,
    const MlxArray& indices,
    std::unique_ptr<MlxArray>& out);

Status array_take_along_axis(
    const MlxArray& a,
    const MlxArray& indices,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status random_key(uint64_t seed, std::unique_ptr<MlxArray>& out);

Status random_split(const MlxArray& key, std::unique_ptr<MlxArrayList>& out);

Status random_categorical(
    const MlxArray& logits,
    int32_t axis,
    const MlxArray& key,
    std::unique_ptr<MlxArray>& out);

Status array_argpartition(
    const MlxArray& a,
    int32_t kth,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status array_put_along_axis(
    const MlxArray& a,
    const MlxArray& indices,
    const MlxArray& values,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status array_as_strided(
    const MlxArray& a,
    rust::Slice<const std::size_t> shape,
    rust::Slice<const int64_t> strides,
    std::size_t offset,
    std::unique_ptr<MlxArray>& out);

Status array_repeat(
    const MlxArray& a,
    int32_t repeats,
    int32_t axis,
    std::unique_ptr<MlxArray>& out);

Status array_broadcast_to(
    const MlxArray& a,
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArray>& out);

rust::String graph_census(rust::Slice<const MlxArray* const> outputs);
Status array_depends(
    rust::Slice<const MlxArray* const> inputs,
    rust::Slice<const MlxArray* const> dependencies,
    std::unique_ptr<MlxArrayList>& out);

Status array_matmul(
    const MlxArray& a,
    const MlxArray& b,
    std::unique_ptr<MlxArray>& out);

Status array_cumsum(
    const MlxArray& a,
    int32_t axis,
    bool reverse,
    bool inclusive,
    std::unique_ptr<MlxArray>& out);

// ---------------------------------------------------------------------------
// NN
// ---------------------------------------------------------------------------

/// `mx::conv1d(x, w, stride, padding, dilation, groups)`.
Status array_conv1d(
    const MlxArray& x,
    const MlxArray& w,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    int32_t groups,
    std::unique_ptr<MlxArray>& out);

/// `mx::fast::rms_norm(x, weight, eps)`; `weight` may be null.
Status array_rms_norm(
    const MlxArray& x,
    const MlxArray* weight,
    float eps,
    std::unique_ptr<MlxArray>& out);

/// `mx::fast::rope(x, dims, traditional, base, scale, offset)`.
Status array_rope(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    bool has_base,
    float scale,
    int32_t offset,
    std::unique_ptr<MlxArray>& out);

/// The same with a per-row offset array.
Status array_rope_offset(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    bool has_base,
    float scale,
    const MlxArray& offset,
    std::unique_ptr<MlxArray>& out);

/// `mx::fast::scaled_dot_product_attention(q, k, v, scale, mask, ...)`.
/// Pass a null `mask` and an empty `mask_mode` for dense attention.
Status array_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask,
    rust::Str mask_mode,
    std::unique_ptr<MlxArray>& out);

// ---------------------------------------------------------------------------
// Custom kernels
// ---------------------------------------------------------------------------

/// `mx::fast::metal_kernel(name, input_names, output_names, source, header, ...)`.
///
/// `source` is the kernel *body*; MLX generates the MSL signature from
/// `input_names`/`output_names` and the dtypes at launch. `math_mode` is
/// 0 = safe, 1 = relaxed, 2 = fast.
Status metal_kernel(
    rust::Str name,
    rust::Slice<const rust::String> input_names,
    rust::Slice<const rust::String> output_names,
    rust::Str source,
    rust::Str header,
    bool ensure_row_contiguous,
    bool atomic_outputs,
    int32_t math_mode,
    std::unique_ptr<MetalKernel>& out);

/// `mx::fast::cuda_kernel`: `source` is the kernel body, as for Metal; the
/// handle launches through `metal_kernel_apply`.
Status cuda_kernel(
    rust::Str name,
    rust::Slice<const rust::String> input_names,
    rust::Slice<const rust::String> output_names,
    rust::Str source,
    rust::Str header,
    bool ensure_row_contiguous,
    int32_t shared_memory,
    std::unique_ptr<MetalKernel>& out);

/// `mx::fast::gated_delta_update(q, k, v, g, beta, state)` -> `[y, state]`.
Status array_gated_delta_update(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& state,
    std::unique_ptr<MlxArrayList>& out);

/// Launch the kernel: one `MlxArrayList` with one array per output name.
///
/// `template_args` map to `mx::fast::TemplateArg`; empty is the common case.
Status metal_kernel_apply(
    const MetalKernel& kernel,
    rust::Slice<const MlxArray* const> inputs,
    rust::Slice<const MetalOutputSpec> outputs,
    rust::Slice<const int32_t> grid,
    rust::Slice<const int32_t> threadgroup,
    rust::Slice<const MetalTemplateArg> template_args,
    float init_value,
    bool has_init_value,
    bool verbose,
    std::unique_ptr<MlxArrayList>& out);

/// Compile `function` from a complete MSL `source`; `library` names the
/// compiled library in MLX's cache, so one source compiles once.
Status fused_kernel(
    rust::Str library,
    rust::Str source,
    rust::Str function,
    int32_t math_mode,
    std::unique_ptr<FusedKernel>& out);

/// One graph node that launches the kernel: inputs bind first, then outputs,
/// then `params` as one constant buffer when non-empty.
Status fused_kernel_launch(
    const FusedKernel& kernel,
    rust::Slice<const MlxArray* const> inputs,
    rust::Slice<const MetalOutputSpec> outputs,
    rust::Slice<const uint8_t> params,
    rust::Slice<const uint32_t> grid,
    rust::Slice<const uint32_t> threadgroup,
    std::unique_ptr<MlxArrayList>& out);

/// Row table over checkpoint byte ranges. Default: a bounded host row cache
/// (`TACHYON_PLE_CACHE_MB`, 256) filled by `pread` on `F_NOCACHE` descriptors
/// from a small reader pool, so the table never occupies the page cache.
/// `TACHYON_PLE_CACHE_MB=0`: read-only file mappings, rows stay in the page
/// cache (clean, evictable) and never enter the MLX heap.
class HostRows {
 public:
  struct Impl;

  explicit HostRows(std::shared_ptr<Impl> impl);

  const std::shared_ptr<Impl>& impl() const;

 private:
  std::shared_ptr<Impl> impl_;
};

/// `columns = row_bytes.len()` tensors share one row partition of
/// `part_rows.len()` parts; part `p` of column `c` starts at
/// `offsets[c * parts + p]` in file `files[c * parts + p]`.
Status host_rows_new(
    rust::Slice<const rust::String> paths,
    rust::Slice<const uint64_t> part_rows,
    rust::Slice<const uint32_t> files,
    rust::Slice<const uint64_t> offsets,
    rust::Slice<const uint64_t> row_bytes,
    rust::Slice<const rust::String> dtypes,
    std::unique_ptr<HostRows>& out);

/// One CPU-stream node per call: the rows `idx` of every column, shaped
/// `idx.shape + [row_bytes / itemsize]`. `idx` may still be on the GPU.
Status host_rows_gather(
    const HostRows& table,
    const MlxArray& idx,
    std::unique_ptr<MlxArrayList>& out);

/// The same rows for host indices, copied on the calling thread into ready
/// arrays shaped `shape + [row_bytes / itemsize]`: no CPU-stream node, so no
/// GPU kernel waits on the copy.
Status host_rows_gather_host(
    const HostRows& table,
    rust::Slice<const int32_t> rows,
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArrayList>& out);

/// Counters: [cached, budget_bytes, lookups, misses(unique rows read),
/// bytes_read, read_ns, gathers, readers]; fills up to `out.size()` entries.
Status host_rows_stats(const HostRows& table, rust::Slice<uint64_t> out);

/// Warms the cache with `rows` on a background thread (no-op on the mmap path).
Status host_rows_prefetch(const HostRows& table, rust::Slice<const int32_t> rows);

} // namespace tachyon
