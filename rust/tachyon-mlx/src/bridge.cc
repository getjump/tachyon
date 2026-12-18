#include "bridge.h"
#include "tachyon-mlx/src/lib.rs.h"

#include "mlx/mlx.h"
#include "mlx/compile.h"
#include "mlx/compile_impl.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

#include <fcntl.h>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <unordered_set>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <atomic>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <thread>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace tachyon {

namespace {

constexpr int32_t kOk = 0;
constexpr int32_t kInvalidArgument = 1;
constexpr int32_t kRuntimeError = 2;
constexpr int32_t kUnknown = 3;

Status ok_status() {
  return Status{kOk, rust::String("ok")};
}

Status error_status(int32_t code, const std::string& message) {
  return Status{code, rust::String(message)};
}

/// Single entry point for every MLX call: no C++ exception may escape.
template <typename Fn>
Status guarded(Fn&& fn) {
  try {
    fn();
    return ok_status();
  } catch (const std::invalid_argument& e) {
    return error_status(kInvalidArgument, e.what());
  } catch (const std::exception& e) {
    return error_status(kRuntimeError, e.what());
  } catch (...) {
    return error_status(kUnknown, "unknown C++ exception");
  }
}

/// The plain-return calls below have no `Status` to carry an error: a throw
/// that crossed the bridge would call `std::terminate` on the Rust side, so
/// catch it here, warn on stderr, and return a safe zero/empty value.
template <typename T, typename Fn>
T plain_guarded(const char* what, Fn&& fn) {
  try {
    return fn();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tachyon: %s failed: %s\n", what, e.what());
    return T();
  } catch (...) {
    std::fprintf(stderr, "tachyon: %s failed: unknown C++ exception\n", what);
    return T();
  }
}

template <typename Fn>
void plain_guarded_void(const char* what, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tachyon: %s failed: %s\n", what, e.what());
  } catch (...) {
    std::fprintf(stderr, "tachyon: %s failed: unknown C++ exception\n", what);
  }
}

bool mul_overflows(uint64_t a, uint64_t b) {
  return a != 0 && b > std::numeric_limits<uint64_t>::max() / a;
}

bool add_overflows(uint64_t a, uint64_t b) {
  return b > std::numeric_limits<uint64_t>::max() - a;
}

/// GPU when the backend is present, CPU otherwise.
/// `TACHYON_DEVICE=cpu` forces the CPU even when a GPU backend is present.
const mx::Device& compute_device() {
  static const mx::Device device = [] {
    const char* forced = std::getenv("TACHYON_DEVICE");
    if (forced != nullptr && std::string(forced) == "cpu") {
      return mx::Device(mx::Device::cpu);
    }
    mx::Device gpu(mx::Device::gpu);
    if (mx::is_available(gpu)) {
      return gpu;
    }
    return mx::Device(mx::Device::cpu);
  }();
  return device;
}

mx::Dtype parse_dtype(rust::Str dtype) {
  const std::string name(dtype);
  if (name == "float16" || name == "f16") return mx::float16;
  if (name == "bfloat16" || name == "bf16") return mx::bfloat16;
  if (name == "float32" || name == "f32") return mx::float32;
  if (name == "int8" || name == "i8") return mx::int8;
  if (name == "int32" || name == "i32") return mx::int32;
  if (name == "uint32" || name == "u32") return mx::uint32;
  throw std::invalid_argument("unsupported dtype: " + name);
}

std::string dtype_name(mx::Dtype dtype) {
  switch (dtype.val()) {
    case mx::Dtype::Val::bool_:
      return "bool";
    case mx::Dtype::Val::uint8:
      return "uint8";
    case mx::Dtype::Val::uint16:
      return "uint16";
    case mx::Dtype::Val::uint32:
      return "uint32";
    case mx::Dtype::Val::uint64:
      return "uint64";
    case mx::Dtype::Val::int8:
      return "int8";
    case mx::Dtype::Val::int16:
      return "int16";
    case mx::Dtype::Val::int32:
      return "int32";
    case mx::Dtype::Val::int64:
      return "int64";
    case mx::Dtype::Val::float16:
      return "float16";
    case mx::Dtype::Val::float32:
      return "float32";
    case mx::Dtype::Val::float64:
      return "float64";
    case mx::Dtype::Val::bfloat16:
      return "bfloat16";
    case mx::Dtype::Val::complex64:
      return "complex64";
  }
  return "unknown";
}

mx::Shape to_shape(rust::Slice<const std::size_t> shape) {
  mx::Shape out;
  out.reserve(shape.size());
  for (std::size_t dim : shape) {
    if (dim > static_cast<std::size_t>(std::numeric_limits<mx::ShapeElem>::max())) {
      throw std::invalid_argument("shape dimension does not fit int32");
    }
    out.push_back(static_cast<mx::ShapeElem>(dim));
  }
  return out;
}

mx::Shape to_shape(const rust::Vec<std::size_t>& shape) {
  mx::Shape out;
  out.reserve(shape.size());
  for (std::size_t dim : shape) {
    if (dim > static_cast<std::size_t>(std::numeric_limits<mx::ShapeElem>::max())) {
      throw std::invalid_argument("shape dimension does not fit int32");
    }
    out.push_back(static_cast<mx::ShapeElem>(dim));
  }
  return out;
}

std::size_t numel(const mx::Shape& shape) {
  std::size_t total = 1;
  for (mx::ShapeElem dim : shape) {
    if (dim < 0) {
      throw std::invalid_argument("shape has a negative dimension");
    }
    const auto d = static_cast<std::size_t>(dim);
    if (d != 0 && total > std::numeric_limits<std::size_t>::max() / d) {
      throw std::overflow_error("shape element count overflows size_t");
    }
    total *= d;
  }
  return total;
}

/// `numel(shape) * itemsize` with the product caught instead of wrapped.
uint64_t checked_nbytes(const mx::Shape& shape, uint64_t itemsize) {
  const uint64_t items = static_cast<uint64_t>(numel(shape));
  if (mul_overflows(items, itemsize)) {
    throw std::overflow_error("tensor byte size overflows uint64");
  }
  return items * itemsize;
}

const mx::array& get(const MlxArray& a) {
  return *a.array();
}

void set_array(std::unique_ptr<MlxArray>& out, mx::array value) {
  out = std::make_unique<MlxArray>(std::make_shared<mx::array>(std::move(value)));
}

} // namespace

MlxArray::MlxArray(std::shared_ptr<mx::array> array) : array_(std::move(array)) {}

const std::shared_ptr<mx::array>& MlxArray::array() const {
  return array_;
}

namespace {

std::string info_string(const char* key) try {
  const auto& info = mx::device_info();
  auto it = info.find(key);
  if (it == info.end()) return {};
  if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
  return {};
} catch (...) {
  return {};
}

} // namespace

rust::String mlx_version() {
  return rust::String(mx::version());
}

MemoryStats memory_stats() {
  return plain_guarded<MemoryStats>("memory_stats", [] {
    return MemoryStats{
        mx::get_active_memory(), mx::get_cache_memory(), mx::get_peak_memory()};
  });
}

size_t memory_set_cache_limit(size_t bytes) {
  return plain_guarded<size_t>("memory_set_cache_limit", [bytes] {
    return mx::set_cache_limit(bytes);
  });
}

size_t recommended_working_set() try {
  const auto& info = mx::device_info();
  auto it = info.find("max_recommended_working_set_size");
  if (it == info.end()) return 0;
  if (const auto* v = std::get_if<size_t>(&it->second)) return *v;
  return 0;
} catch (...) {
  return 0;
}

size_t memory_set_wired_limit(size_t bytes) {
  return plain_guarded<size_t>("memory_set_wired_limit", [bytes]() mutable {
    if (bytes == SIZE_MAX) {
      bytes = recommended_working_set();
    }
    return mx::set_wired_limit(bytes);
  });
}

// Weight bytes `array_from_bytes` locked with mlock (TACHYON_MLOCK_WEIGHTS=1).
static std::atomic<size_t> g_locked_bytes{0};

size_t memory_locked_bytes() {
  return g_locked_bytes.load();
}

// The wired limit's residency set is not enough under memory pressure: the
// IOGPU driver takes the residency away again (wired drops from ~24 GB to ~4 GB
// within a minute while compression grows), and the next command buffer waits
// on page-ins until kIOGPUCommandBufferCallbackErrorTimeout. mlock wires the
// same pages in the VM, which that driver cannot undo; the GPU reads them as
// before. Only buffers of at least 1 MiB: per-step index arrays stay pageable.
static void maybe_lock(void* ptr, size_t size) {
  static const bool enabled = [] {
    const char* v = std::getenv("TACHYON_MLOCK_WEIGHTS");
    return v != nullptr && std::string(v) != "0";
  }();
  if (!enabled || size < (size_t{1} << 20)) return;
  if (mlock(ptr, size) == 0) {
    g_locked_bytes += size;
    return;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true)) {
    const int e = errno;
    std::fprintf(stderr, "tachyon: mlock of a %zu-byte weight failed (%s); the rest stays pageable\n",
                 size, std::strerror(e));
  }
}

void memory_clear_cache() {
  plain_guarded_void("memory_clear_cache", [] { mx::clear_cache(); });
}

void memory_reset_peak() {
  plain_guarded_void("memory_reset_peak", [] { mx::reset_peak_memory(); });
}

DeviceInfo device_info() {
  return DeviceInfo{
      rust::String(info_string("device_name")),
      rust::String(info_string("architecture")),
  };
}

bool metal_available() {
  return plain_guarded<bool>("metal_available", [] {
#ifdef TACHYON_METAL
    return compute_device().type == mx::Device::gpu;
#else
    return false;
#endif
  });
}

rust::String compute_backend() {
  return plain_guarded<rust::String>("compute_backend", [] {
    if (compute_device().type != mx::Device::gpu) {
      return rust::String("cpu");
    }
#ifdef TACHYON_METAL
    return rust::String("metal");
#else
    return rust::String("cuda");
#endif
  });
}

/// Best ms per 4096x4096 4-bit qmm on the compute device; -1 when it throws.
double probe_qmm(uint32_t m) try {
  mx::set_default_device(compute_device());
  mx::set_default_stream(mx::new_stream(compute_device()));
  const mx::Shape wshape = {4096, 4096};
  const mx::Shape xshape = {static_cast<mx::ShapeElem>(m), 4096};
  auto w = mx::ones(wshape, mx::float16);
  auto parts = mx::quantize(w, 64, 4, "affine");
  auto& wq = parts[0];
  auto& scales = parts[1];
  auto& biases = parts[2];
  auto x = mx::ones(xshape, mx::float16);
  mx::eval(wq, scales, biases, x);

  auto run = [&] {
    auto y = mx::quantized_matmul(x, wq, scales, biases, true, 64, 4, "affine");
    mx::eval(y);
  };
  for (int i = 0; i < 20; ++i) run();
  constexpr int iters = 50;
  double best = 1e9;
  for (int trial = 0; trial < 3; ++trial) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run();
    auto dt = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    best = std::min(best, dt / iters);
  }
  return best;
} catch (...) {
  return -1.0;
}

Status array_ones(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::ones(to_shape(shape), parse_dtype(dtype), compute_device()));
  });
}

Status array_from_f32(
    rust::Slice<const std::size_t> shape,
    rust::Slice<const float> values,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Shape dims = to_shape(shape);
    if (numel(dims) != values.size()) {
      throw std::invalid_argument(
          "array_from_f32: shape and data length disagree");
    }
    set_array(out, mx::array(values.data(), std::move(dims), mx::float32));
  });
}

Status array_from_bytes(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    rust::Slice<const uint8_t> bytes,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Shape dims = to_shape(shape);
    const mx::Dtype dt = parse_dtype(dtype);
    const std::size_t expected = static_cast<std::size_t>(checked_nbytes(dims, mx::size_of(dt)));
    if (expected != bytes.size()) {
      throw std::invalid_argument(
          "array_from_bytes: got " + std::to_string(bytes.size()) +
          " bytes, expected " + std::to_string(expected));
    }
    // MLX's allocator memory (Metal buffers, counted by the wired limit's
    // residency set). A `malloc` buffer wrapped without a copy is ordinary
    // pageable memory: under pressure the OS compresses the weights and the
    // GPU waits on page-ins.
    if (!bytes.empty()) {
      auto data = mx::allocator::malloc(bytes.size());
      std::memcpy(data.buffer().raw_ptr(), bytes.data(), bytes.size());
      maybe_lock(data.buffer().raw_ptr(), bytes.size());
      set_array(out, mx::array(std::move(data), std::move(dims), dt));
      return;
    }
    // `malloc` gives max_align_t alignment; MLX takes ownership of the buffer.
    void* buffer = std::malloc(bytes.size() == 0 ? 1 : bytes.size());
    if (buffer == nullptr) {
      throw std::runtime_error("array_from_bytes: out of memory");
    }
    std::memcpy(buffer, bytes.data(), bytes.size());
    set_array(
        out,
        mx::array(buffer, std::move(dims), dt,
                  [](void* data) { std::free(data); }));
  });
}

namespace {

struct FileMapping {
  void* base = MAP_FAILED;
  std::size_t len = 0;
};

std::mutex& weight_map_mutex() {
  static auto* m = new std::mutex();
  return *m;
}

/// Whole-file read-only shard mappings, kept for the life of the process:
/// MLX buffers made over them have no other owner.
std::map<std::string, FileMapping>& weight_maps() {
  static auto* m = new std::map<std::string, FileMapping>();
  return *m;
}

/// One page-aligned uint8 base array per mapped tensor. Holding it keeps the
/// shared buffer's use count above one, so no view of it is ever donatable.
std::vector<mx::array>& weight_anchors() {
  static auto* v = new std::vector<mx::array>();
  return *v;
}

std::atomic<uint64_t>& weight_mapped_bytes() {
  static std::atomic<uint64_t> n{0};
  return n;
}

} // namespace

Status array_from_mapped_file(
    rust::Str path_str,
    uint64_t offset,
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Shape dims = to_shape(shape);
    const mx::Dtype dt = parse_dtype(dtype);
    const uint64_t itemsize = mx::size_of(dt);
    const uint64_t nbytes = checked_nbytes(dims, itemsize);
    if (nbytes == 0) {
      throw std::invalid_argument("array_from_mapped_file: empty tensor");
    }
    // MLX refuses to alias a wider dtype over an address that is not a
    // multiple of its size (it silently copies instead), so a misaligned
    // offset can never be served in place.
    if (offset % itemsize != 0) {
      throw std::invalid_argument("array_from_mapped_file: offset is not a multiple of the item size");
    }
    const uint64_t page = static_cast<uint64_t>(::getpagesize());
    if (add_overflows(offset, nbytes) || add_overflows(offset + nbytes, page - 1)) {
      throw std::invalid_argument("array_from_mapped_file: tensor extent overflows");
    }
    const uint64_t start = offset & ~(page - 1);
    const uint64_t stop = (offset + nbytes + page - 1) & ~(page - 1);
    if (stop - start > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("array_from_mapped_file: tensor above 2 GiB");
    }
    char* file_base = nullptr;
    {
      const std::string path(path_str);
      std::lock_guard<std::mutex> lock(weight_map_mutex());
      auto it = weight_maps().find(path);
      if (it == weight_maps().end()) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
          throw std::runtime_error("mapped weights: open " + path + ": " + std::strerror(errno));
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
          ::close(fd);
          throw std::runtime_error("mapped weights: stat " + path);
        }
        FileMapping fm;
        fm.len = static_cast<std::size_t>(st.st_size);
        fm.base = ::mmap(nullptr, fm.len, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (fm.base == MAP_FAILED) {
          throw std::runtime_error("mapped weights: mmap " + path + ": " + std::strerror(errno));
        }
        it = weight_maps().emplace(path, fm).first;
      }
      if (offset > it->second.len || nbytes > it->second.len - offset) {
        throw std::invalid_argument("array_from_mapped_file: tensor past end of file");
      }
      file_base = static_cast<char*>(it->second.base);
    }
    // Whole pages of the mapping, wrapped by the Metal allocator without a
    // copy. If MLX cannot do that it silently copies, so check the pointer.
    char* region = file_base + start;
    mx::array base(
        region,
        mx::Shape{static_cast<int32_t>(stop - start)},
        mx::uint8,
        [](void*) {});
    if (base.data<uint8_t>() != reinterpret_cast<uint8_t*>(region)) {
      throw std::runtime_error("array_from_mapped_file: allocator copied the region (no-copy refused)");
    }
    const int32_t rel = static_cast<int32_t>(offset - start);
    mx::array view = mx::slice(base, {rel}, {rel + static_cast<int32_t>(nbytes)});
    if (dt != mx::uint8) {
      view = mx::view(view, dt);
    }
    view = mx::reshape(view, std::move(dims));
    mx::eval(view);
    if (reinterpret_cast<char*>(view.data<uint8_t>()) != file_base + offset) {
      throw std::runtime_error("array_from_mapped_file: view is not in place");
    }
    weight_mapped_bytes() += nbytes;
    {
      std::lock_guard<std::mutex> lock(weight_map_mutex());
      weight_anchors().push_back(std::move(base));
    }
    set_array(out, std::move(view));
  });
}

uint64_t mapped_weight_bytes() {
  return weight_mapped_bytes().load();
}

namespace {

std::atomic<uint64_t>& snapshot_maps_count() {
  static std::atomic<uint64_t> n{0};
  return n;
}

} // namespace

struct SnapshotMap::Impl {
  char* base;
  std::size_t len;

  Impl(char* b, std::size_t l) : base(b), len(l) {
    ++snapshot_maps_count();
  }
  ~Impl() {
    ::munmap(base, len);
    --snapshot_maps_count();
  }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
};

SnapshotMap::SnapshotMap(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const std::shared_ptr<SnapshotMap::Impl>& SnapshotMap::impl() const {
  return impl_;
}

Status snapshot_map_fd(int32_t fd, std::unique_ptr<SnapshotMap>& out) {
  return guarded([&] {
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      throw std::runtime_error(std::string("snapshot map: stat: ") + std::strerror(errno));
    }
    if (st.st_size <= 0) {
      throw std::invalid_argument("snapshot map: empty file");
    }
    const auto len = static_cast<std::size_t>(st.st_size);
    void* base = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
      throw std::runtime_error(std::string("snapshot map: mmap: ") + std::strerror(errno));
    }
    out = std::make_unique<SnapshotMap>(
        std::make_shared<SnapshotMap::Impl>(static_cast<char*>(base), len));
  });
}

rust::Slice<const uint8_t> snapshot_map_bytes(const SnapshotMap& m) {
  const auto& impl = *m.impl();
  return rust::Slice<const uint8_t>(reinterpret_cast<const uint8_t*>(impl.base), impl.len);
}

Status array_from_snapshot_map(
    const SnapshotMap& m,
    uint64_t offset,
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Shape dims = to_shape(shape);
    const mx::Dtype dt = parse_dtype(dtype);
    const uint64_t itemsize = mx::size_of(dt);
    const uint64_t nbytes = checked_nbytes(dims, itemsize);
    const std::shared_ptr<SnapshotMap::Impl>& map = m.impl();
    if (nbytes == 0) {
      throw std::invalid_argument("array_from_snapshot_map: empty tensor");
    }
    // A wider dtype over an address that is not a multiple of its size is
    // copied by MLX, never aliased.
    if (offset % itemsize != 0) {
      throw std::invalid_argument("array_from_snapshot_map: offset is not a multiple of the item size");
    }
    if (offset > map->len || nbytes > map->len - offset) {
      throw std::invalid_argument("array_from_snapshot_map: tensor past the end of the file");
    }
    const uint64_t page = static_cast<uint64_t>(::getpagesize());
    if (add_overflows(offset + nbytes, page - 1)) {
      throw std::invalid_argument("array_from_snapshot_map: tensor extent overflows");
    }
    const uint64_t start = offset & ~(page - 1);
    const uint64_t stop = (offset + nbytes + page - 1) & ~(page - 1);
    if (stop - start > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("array_from_snapshot_map: tensor above 2 GiB");
    }
    // Whole pages, wrapped by the Metal allocator without a copy. The buffer's
    // deleter holds the mapping, so the last array over it (views share the
    // buffer) unmaps the file. A no-copy buffer is not owned by the allocator:
    // MLX never donates it to an op's output, so nothing writes the pages.
    char* region = map->base + start;
    std::shared_ptr<SnapshotMap::Impl> keep = map;
    mx::array whole(
        region,
        mx::Shape{static_cast<int32_t>(stop - start)},
        mx::uint8,
        [keep](void*) {});
    if (whole.data<uint8_t>() != reinterpret_cast<uint8_t*>(region)) {
      throw std::runtime_error("array_from_snapshot_map: allocator copied the region (no-copy refused)");
    }
    const int32_t rel = static_cast<int32_t>(offset - start);
    mx::array view = mx::slice(whole, {rel}, {rel + static_cast<int32_t>(nbytes)});
    if (dt != mx::uint8) {
      view = mx::view(view, dt);
    }
    view = mx::reshape(view, std::move(dims));
    mx::eval(view);
    if (reinterpret_cast<char*>(view.data<uint8_t>()) != map->base + offset) {
      throw std::runtime_error("array_from_snapshot_map: view is not in place");
    }
    set_array(out, std::move(view));
  });
}

uint64_t snapshot_maps_live() {
  return snapshot_maps_count().load();
}

Status array_from_bool(
    rust::Slice<const std::size_t> shape,
    rust::Slice<const bool> values,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Shape dims = to_shape(shape);
    if (numel(dims) != values.size()) {
      throw std::invalid_argument(
          "array_from_bool: shape and data length disagree");
    }
    set_array(out, mx::array(values.begin(), std::move(dims), mx::bool_));
  });
}

Status array_astype(
    const MlxArray& a,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::astype(get(a), parse_dtype(dtype), compute_device()));
  });
}

Status array_clone(const MlxArray& a, std::unique_ptr<MlxArray>& out) {
  return guarded([&] { out = std::make_unique<MlxArray>(a.array()); });
}

rust::Vec<std::size_t> array_shape(const MlxArray& a) {
  return plain_guarded<rust::Vec<std::size_t>>("array_shape", [&a] {
    rust::Vec<std::size_t> out;
    const mx::Shape& shape = get(a).shape();
    out.reserve(shape.size());
    for (mx::ShapeElem dim : shape) {
      out.push_back(static_cast<std::size_t>(dim));
    }
    return out;
  });
}

rust::String array_dtype(const MlxArray& a) {
  return plain_guarded<rust::String>("array_dtype", [&a] {
    return rust::String(dtype_name(get(a).dtype()));
  });
}

Status array_to_vec_f32(const MlxArray& a, rust::Vec<float>& out) {
  return guarded([&] {
    out.clear();
    // `data()` exposes the raw buffer, so the array must be row-contiguous:
    // `astype` on a transposed view is a no-op and `copy` may keep strides.
    mx::array f = mx::contiguous(
        mx::astype(get(a), mx::float32, compute_device()),
        false,
        compute_device());
    f.eval();
    const std::size_t size = f.size();
    if (size == 0) {
      return;
    }
    const float* data = f.data<float>();
    out.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
      out.push_back(data[i]);
    }
  });
}

std::size_t array_nbytes(const MlxArray& a) {
  return plain_guarded<std::size_t>("array_nbytes", [&a] {
    return get(a).nbytes();
  });
}

Status array_copy_bytes(const MlxArray& a, rust::Slice<uint8_t> dst) {
  return guarded([&] {
    mx::array c = mx::contiguous(get(a), false, compute_device());
    c.eval();
    if (c.nbytes() != dst.size()) {
      throw std::invalid_argument(
          "array_copy_bytes: destination has " + std::to_string(dst.size()) +
          " bytes, array has " + std::to_string(c.nbytes()));
    }
    if (dst.size() != 0) {
      std::memcpy(dst.data(), c.data<uint8_t>(), dst.size());
    }
  });
}

Status array_to_vec_i32(const MlxArray& a, rust::Vec<int32_t>& out) {
  return guarded([&] {
    out.clear();
    mx::array i = mx::contiguous(
        mx::astype(get(a), mx::int32, compute_device()),
        false,
        compute_device());
    i.eval();
    const std::size_t size = i.size();
    if (size == 0) {
      return;
    }
    const int32_t* data = i.data<int32_t>();
    out.reserve(size);
    for (std::size_t j = 0; j < size; ++j) {
      out.push_back(data[j]);
    }
  });
}

Status array_item_i32(const MlxArray& a, int32_t& out) {
  return guarded([&] {
    mx::array handle = get(a);
    out = handle.item<int32_t>();
  });
}

Status array_read_i32(const MlxArray& a, rust::Vec<int32_t>& out) {
  return guarded([&] {
    out.clear();
    mx::array handle = get(a);
    handle.eval();
    const bool word = handle.dtype() == mx::int32 || handle.dtype() == mx::uint32;
    if (!word || !handle.flags().row_contiguous) {
      mx::array i = mx::contiguous(
          mx::astype(handle, mx::int32, compute_device()), false, compute_device());
      i.eval();
      handle = i;
    }
    const std::size_t size = handle.size();
    if (size == 0) {
      return;
    }
    const int32_t* data = handle.data<int32_t>();
    out.reserve(size);
    for (std::size_t j = 0; j < size; ++j) {
      out.push_back(data[j]);
    }
  });
}

Status eval_arrays(rust::Slice<const MlxArray* const> arrays) {
  return guarded([&] {
    std::vector<mx::array> handles;
    handles.reserve(arrays.size());
    for (const MlxArray* array : arrays) {
      if (array == nullptr) {
        throw std::invalid_argument("eval_arrays: null array");
      }
      handles.push_back(*array->array());
    }
    mx::eval(std::move(handles));
  });
}

Status graph_primitives(rust::Slice<const MlxArray* const> arrays, rust::String& out) {
  return guarded([&] {
    std::unordered_set<std::uintptr_t> seen;
    std::string names;
    std::function<void(const mx::array&)> visit = [&](const mx::array& a) {
      if (!a.has_primitive() || a.is_available()) {
        return;
      }
      // By array, not primitive: mx::compile reuses one primitive for
      // every call of a traced function.
      if (!seen.insert(a.id()).second) {
        return;
      }
      for (const auto& s : a.siblings()) {
        seen.insert(s.id());
      }
      for (const auto& in : a.inputs()) {
        visit(in);
      }
      names += a.primitive().name();
      names += '\n';
    };
    for (const MlxArray* array : arrays) {
      if (array == nullptr) {
        throw std::invalid_argument("graph_primitives: null array");
      }
      visit(*array->array());
    }
    out = rust::String(names);
  });
}

Status async_eval_arrays(rust::Slice<const MlxArray* const> arrays) {
  return guarded([&] {
    std::vector<mx::array> handles;
    handles.reserve(arrays.size());
    for (const MlxArray* array : arrays) {
      if (array == nullptr) {
        throw std::invalid_argument("async_eval_arrays: null array");
      }
      handles.push_back(*array->array());
    }
    mx::async_eval(std::move(handles));
  });
}

Status quantize(
    const MlxArray& w,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& wq,
    std::unique_ptr<MlxArray>& scales,
    std::unique_ptr<MlxArray>& biases) {
  return guarded([&] {
    std::vector<mx::array> parts = mx::quantize(
        get(w), group_size, bits, std::string(mode), std::nullopt, compute_device());
    if (parts.size() < 2 || parts.size() > 3) {
      throw std::runtime_error(
          "quantize returned " + std::to_string(parts.size()) + " arrays");
    }
    set_array(wq, std::move(parts[0]));
    set_array(scales, std::move(parts[1]));
    if (parts.size() == 3) {
      set_array(biases, std::move(parts[2]));
    } else {
      biases.reset();
    }
  });
}

Status qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,
    bool transpose,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> bias;
    if (biases != nullptr) {
      bias = *biases->array();
    }
    set_array(
        out,
        mx::quantized_matmul(
            get(x),
            get(w),
            get(scales),
            bias,
            transpose,
            group_size,
            bits,
            std::string(mode),
            compute_device()));
  });
}

Status array_dequantize(
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> bias;
    if (biases != nullptr) {
      bias = *biases->array();
    }
    set_array(
        out,
        mx::dequantize(
            get(w),
            get(scales),
            bias,
            group_size,
            bits,
            std::string(mode),
            std::nullopt,
            std::nullopt,
            compute_device()));
  });
}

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
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> bias;
    if (biases != nullptr) {
      bias = *biases->array();
    }
    std::optional<mx::array> indices;
    if (rhs_indices != nullptr) {
      indices = *rhs_indices->array();
    }
    set_array(
        out,
        mx::gather_qmm(
            get(x),
            get(w),
            get(scales),
            bias,
            std::nullopt,
            indices,
            transpose,
            group_size,
            bits,
            std::string(mode),
            std::nullopt,
            sorted_indices,
            compute_device()));
  });
}

Status gather_mm(
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray* lhs_indices,
    const MlxArray* rhs_indices,
    bool sorted_indices,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> lhs;
    if (lhs_indices != nullptr) {
      lhs = *lhs_indices->array();
    }
    std::optional<mx::array> rhs;
    if (rhs_indices != nullptr) {
      rhs = *rhs_indices->array();
    }
    set_array(
        out,
        mx::gather_mm(
            get(a), get(b), lhs, rhs, sorted_indices, compute_device()));
  });
}

// ---------------------------------------------------------------------------
// Graph ops
// ---------------------------------------------------------------------------

Status array_argmax(const MlxArray& a, std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::argmax(get(a)));
  });
}

Status array_argmax_axis(
    const MlxArray& a,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::argmax(get(a), axis));
  });
}

void MlxArrayList::push(std::shared_ptr<mx::array> array) {
  arrays_.push_back(std::move(array));
}

void list_push(MlxArrayList& list, const MlxArray& a) {
  list.push(std::make_shared<mx::array>(get(a)));
}

struct CompiledFn::Impl {
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> fn;
};

CompiledFn::CompiledFn(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const CompiledFn::Impl& CompiledFn::impl() const {
  return *impl_;
}

Status compiled_new(uint64_t key, bool shapeless, std::unique_ptr<CompiledFn>& out) {
  return guarded([&] {
    auto trace = [key](const std::vector<mx::array>& in) {
      std::vector<std::shared_ptr<mx::array>> ptrs;
      ptrs.reserve(in.size());
      for (const auto& a : in) {
        ptrs.push_back(std::make_shared<mx::array>(a));
      }
      MlxArrayList inputs(std::move(ptrs));
      MlxArrayList outputs({});
      rust::String err = tachyon_compiled_trace(key, inputs, outputs);
      if (!err.empty()) {
        throw std::runtime_error(std::string(err));
      }
      std::vector<mx::array> result;
      result.reserve(outputs.size());
      for (const auto& p : outputs.arrays()) {
        result.push_back(*p);
      }
      return result;
    };
    // The high bit keeps Rust keys apart from the function addresses MLX
    // uses as ids for ordinary compiled functions.
    auto fun_id = static_cast<std::uintptr_t>(key | (uint64_t{1} << 63));
    auto impl = std::make_shared<CompiledFn::Impl>();
    impl->fn = mx::detail::compile(trace, fun_id, shapeless, {});
    out = std::make_unique<CompiledFn>(std::move(impl));
  });
}

Status compiled_call(
    const CompiledFn& fn,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    std::vector<mx::array> ins;
    ins.reserve(inputs.size());
    for (const MlxArray* in : inputs) {
      ins.push_back(get(*in));
    }
    auto result = fn.impl().fn(ins);
    std::vector<std::shared_ptr<mx::array>> ptrs;
    ptrs.reserve(result.size());
    for (auto& a : result) {
      ptrs.push_back(std::make_shared<mx::array>(std::move(a)));
    }
    out = std::make_unique<MlxArrayList>(std::move(ptrs));
  });
}

void compile_set_enabled(bool enabled) {
  plain_guarded_void("compile_set_enabled", [enabled] {
    if (enabled) {
      mx::enable_compile();
    } else {
      mx::disable_compile();
    }
  });
}

namespace {
std::function<std::vector<mx::array>(const std::vector<mx::array>&)> g_compiled;
std::function<std::vector<mx::array>(const std::vector<mx::array>&)> g_compiled3;
} // namespace

Status compile_test() {
  return guarded([&] {
    g_compiled = mx::compile([](const std::vector<mx::array>& in) {
      return std::vector<mx::array>{
          mx::add(mx::multiply(in.at(0), mx::array(2.0f)), mx::array(1.0f))};
    });
  });
}

Status compiled_apply(
    const MlxArray& a,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    if (!g_compiled) {
      throw std::runtime_error("compile_test() must run first");
    }
    auto result = g_compiled({get(a)});
    if (result.size() != 1) {
      throw std::runtime_error("compiled function returned != 1 array");
    }
    set_array(out, result[0]);
  });
}

Status compile_test_inputs() {
  return guarded([&] {
    g_compiled3 = mx::compile([](const std::vector<mx::array>& in) {
      return std::vector<mx::array>{
          mx::add(mx::multiply(in.at(0), in.at(1)), in.at(2))};
    });
  });
}

Status compiled_apply3(
    const MlxArray& x,
    const MlxArray& scale,
    const MlxArray& bias,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    if (!g_compiled3) {
      throw std::runtime_error("compile_test_inputs() must run first");
    }
    auto result = g_compiled3({get(x), get(scale), get(bias)});
    if (result.size() != 1) {
      throw std::runtime_error("compiled function returned != 1 array");
    }
    set_array(out, result[0]);
  });
}

Status array_slice_update(
    const MlxArray& src,
    const MlxArray& update,
    int32_t axis,
    int32_t start,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    auto s = get(src);
    auto u = get(update);
    int rank = s.ndim();
    int a = axis < 0 ? rank + axis : axis;
    mx::Shape starts(rank, 0);
    mx::Shape stops(s.shape().begin(), s.shape().end());
    mx::Shape strides(rank, 1);
    starts[a] = start;
    stops[a] = start + u.shape(a);
    set_array(out, mx::slice_update(s, u, starts, stops, strides));
  });
}

Status array_slice_update_region(
    const MlxArray& src,
    const MlxArray& update,
    rust::Slice<const int32_t> starts,
    rust::Slice<const int32_t> stops,
    rust::Slice<const int32_t> strides,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    auto s = get(src);
    auto u = get(update);
    auto to_shape = [](rust::Slice<const int32_t> values) {
      mx::Shape shape;
      shape.reserve(values.size());
      for (int32_t v : values) shape.push_back(v);
      return shape;
    };
    set_array(
        out,
        mx::slice_update(
            s, u, to_shape(starts), to_shape(stops), to_shape(strides)));
  });
}

Status array_buffer_id(const MlxArray& a, uint64_t& out) {
  return guarded([&] {
    out = reinterpret_cast<uint64_t>(a.array()->data<void*>());
  });
}

Status array_is_donatable(const MlxArray& a, bool& out) {
  return guarded([&] {
    out = a.array()->is_donatable();
  });
}

Status array_argsort(const MlxArray& a, int32_t axis, std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::argsort(get(a), axis));
  });
}



namespace {

/// A Python-weak-scalar equivalent: the scalar carries the array's dtype.
mx::array scalar_like(const mx::array& a, float value) {
  const mx::Dtype dtype = a.dtype();
  switch (dtype.val()) {
    case mx::Dtype::Val::int32:
      return mx::array(static_cast<int32_t>(value), mx::int32);
    case mx::Dtype::Val::uint32:
      return mx::array(static_cast<uint32_t>(value), mx::uint32);
    default:
      return mx::array(value, dtype);
  }
}

std::vector<int> to_axes(rust::Slice<const int32_t> axes) {
  std::vector<int> out;
  out.reserve(axes.size());
  for (int32_t axis : axes) {
    out.push_back(static_cast<int>(axis));
  }
  return out;
}

mx::Shape to_i32_shape(rust::Slice<const int32_t> values) {
  mx::Shape out;
  out.reserve(values.size());
  for (int32_t value : values) {
    out.push_back(static_cast<mx::ShapeElem>(value));
  }
  return out;
}

mx::Shape to_i64_shape(rust::Slice<const int64_t> values) {
  mx::Shape out;
  out.reserve(values.size());
  for (int64_t value : values) {
    if (value < -1 ||
        value > static_cast<int64_t>(std::numeric_limits<mx::ShapeElem>::max())) {
      throw std::invalid_argument("reshape dimension out of range");
    }
    out.push_back(static_cast<mx::ShapeElem>(value));
  }
  return out;
}

mx::array binary_op(
    const mx::array& a,
    const mx::array& b,
    const std::string& name,
    const mx::Device& device) {
  if (name == "add") return mx::add(a, b, device);
  if (name == "subtract") return mx::subtract(a, b, device);
  if (name == "multiply") return mx::multiply(a, b, device);
  if (name == "divide") return mx::divide(a, b, device);
  if (name == "maximum") return mx::maximum(a, b, device);
  if (name == "minimum") return mx::minimum(a, b, device);
  if (name == "equal") return mx::equal(a, b, device);
  if (name == "not_equal") return mx::not_equal(a, b, device);
  if (name == "less") return mx::less(a, b, device);
  if (name == "less_equal") return mx::less_equal(a, b, device);
  if (name == "greater") return mx::greater(a, b, device);
  if (name == "greater_equal") return mx::greater_equal(a, b, device);
  if (name == "logaddexp") return mx::logaddexp(a, b, device);
  if (name == "floor_divide") return mx::floor_divide(a, b, device);
  if (name == "logical_and") return mx::logical_and(a, b, device);
  throw std::invalid_argument("unknown binary op: " + name);
}

mx::array unary_op(
    const mx::array& a,
    const std::string& name,
    const mx::Device& device) {
  if (name == "exp") return mx::exp(a, device);
  if (name == "log") return mx::log(a, device);
  if (name == "sigmoid") return mx::sigmoid(a, device);
  if (name == "silu") {
    // `nn.silu(x) == x * sigmoid(x)` in MLX.
    return mx::multiply(a, mx::sigmoid(a, device), device);
  }
  if (name == "sqrt") return mx::sqrt(a, device);
  if (name == "abs") return mx::abs(a, device);
  if (name == "sign") return mx::sign(a, device);
  if (name == "negative") return mx::negative(a, device);
  if (name == "erf") return mx::erf(a, device);
  if (name == "rsqrt") return mx::rsqrt(a, device);
  if (name == "square") return mx::square(a, device);
  if (name == "round") return mx::round(a, 0, device);
  throw std::invalid_argument("unknown unary op: " + name);
}

} // namespace

MlxArrayList::MlxArrayList(std::vector<std::shared_ptr<mx::array>> arrays)
    : arrays_(std::move(arrays)) {}

std::size_t MlxArrayList::size() const {
  return arrays_.size();
}

const std::vector<std::shared_ptr<mx::array>>& MlxArrayList::arrays() const {
  return arrays_;
}

Status array_zeros(
    rust::Slice<const std::size_t> shape,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::zeros(to_shape(shape), parse_dtype(dtype), compute_device()));
  });
}

Status array_full(
    rust::Slice<const std::size_t> shape,
    float value,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::full(
            to_shape(shape),
            mx::array(value, parse_dtype(dtype)),
            parse_dtype(dtype),
            compute_device()));
  });
}

Status array_zeros_bool(
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::zeros(to_shape(shape), mx::bool_, compute_device()));
  });
}

Status array_full_bool(
    rust::Slice<const std::size_t> shape,
    bool value,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::full(to_shape(shape), mx::array(value, mx::bool_), mx::bool_,
                 compute_device()));
  });
}

Status array_arange(
    double start,
    double stop,
    double step,
    rust::Str dtype,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::arange(start, stop, step, parse_dtype(dtype), compute_device()));
  });
}

Status array_binary(
    const MlxArray& a,
    const MlxArray& b,
    rust::Str name,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        binary_op(get(a), get(b), std::string(name), compute_device()));
  });
}

Status array_binary_scalar(
    const MlxArray& a,
    rust::Str name,
    float value,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    const mx::array& lhs = get(a);
    set_array(
        out,
        binary_op(lhs, scalar_like(lhs, value), std::string(name),
                  compute_device()));
  });
}

Status array_unary(
    const MlxArray& a,
    rust::Str name,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, unary_op(get(a), std::string(name), compute_device()));
  });
}

Status array_softmax(
    const MlxArray& a,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::softmax(get(a), axis, false, compute_device()));
  });
}

Status array_reduce(
    const MlxArray& a,
    rust::Str name,
    rust::Slice<const int32_t> axes,
    bool keepdims,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    const std::string op(name);
    const std::vector<int> axis_list = to_axes(axes);
    mx::array result = [&] {
      if (op == "sum") {
        return axis_list.empty() ? mx::sum(get(a), keepdims, compute_device())
                                 : mx::sum(get(a), axis_list, keepdims,
                                           compute_device());
      }
      if (op == "mean") {
        return axis_list.empty()
                   ? mx::mean(get(a), keepdims, compute_device())
                   : mx::mean(get(a), axis_list, keepdims, compute_device());
      }
      if (op == "max") {
        return axis_list.empty()
                   ? mx::max(get(a), keepdims, compute_device())
                   : mx::max(get(a), axis_list, keepdims, compute_device());
      }
      throw std::invalid_argument("unknown reduce op: " + op);
    }();
    set_array(out, std::move(result));
  });
}

Status array_where(
    const MlxArray& condition,
    const MlxArray& x,
    const MlxArray& y,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::where(get(condition), get(x), get(y), compute_device()));
  });
}

Status array_where_scalar(
    const MlxArray& condition,
    const MlxArray& x,
    float value,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    const mx::array& xa = get(x);
    set_array(
        out,
        mx::where(get(condition), xa, scalar_like(xa, value),
                  compute_device()));
  });
}

Status array_reshape(
    const MlxArray& a,
    rust::Slice<const int64_t> shape,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::reshape(get(a), to_i64_shape(shape), compute_device()));
  });
}

Status array_transpose(
    const MlxArray& a,
    rust::Slice<const int32_t> axes,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::transpose(get(a), to_axes(axes), compute_device()));
  });
}

Status array_slice(
    const MlxArray& a,
    rust::Slice<const int32_t> start,
    rust::Slice<const int32_t> stop,
    rust::Slice<const int32_t> strides,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    const mx::array& array = get(a);
    const std::size_t rank = array.ndim();
    if (start.size() != rank || stop.size() != rank ||
        strides.size() != rank) {
      throw std::invalid_argument(
          "array_slice: start/stop/strides must have one entry per axis");
    }
    set_array(
        out,
        mx::slice(array, to_i32_shape(start), to_i32_shape(stop),
                  to_i32_shape(strides), compute_device()));
  });
}

Status array_contiguous(const MlxArray& a, std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::contiguous(get(a), false, compute_device()));
  });
}

Status array_concatenate(
    rust::Slice<const MlxArray* const> arrays,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::vector<mx::array> parts;
    parts.reserve(arrays.size());
    for (const MlxArray* array : arrays) {
      if (array == nullptr) {
        throw std::invalid_argument("array_concatenate: null array");
      }
      parts.push_back(*array->array());
    }
    set_array(out, mx::concatenate(std::move(parts), axis, compute_device()));
  });
}

namespace {

std::vector<std::shared_ptr<mx::array>> share(std::vector<mx::array> arrays) {
  std::vector<std::shared_ptr<mx::array>> out;
  out.reserve(arrays.size());
  for (mx::array& array : arrays) {
    out.push_back(std::make_shared<mx::array>(std::move(array)));
  }
  return out;
}

} // namespace

Status array_split(
    const MlxArray& a,
    int32_t num_splits,
    int32_t axis,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    out = std::make_unique<MlxArrayList>(
        share(mx::split(get(a), num_splits, axis, compute_device())));
  });
}

Status array_split_at(
    const MlxArray& a,
    rust::Slice<const std::size_t> indices,
    int32_t axis,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    mx::Shape cuts;
    cuts.reserve(indices.size());
    for (std::size_t index : indices) {
      if (index > static_cast<std::size_t>(
                      std::numeric_limits<mx::ShapeElem>::max())) {
        throw std::invalid_argument("array_split_at: index does not fit int32");
      }
      cuts.push_back(static_cast<mx::ShapeElem>(index));
    }
    out = std::make_unique<MlxArrayList>(
        share(mx::split(get(a), cuts, axis, compute_device())));
  });
}

std::size_t list_size(const MlxArrayList& list) {
  return list.size();
}

Status list_at(
    const MlxArrayList& list,
    std::size_t index,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    if (index >= list.arrays().size()) {
      throw std::invalid_argument("list_at: index out of range");
    }
    out = std::make_unique<MlxArray>(list.arrays()[index]);
  });
}

Status array_take(
    const MlxArray& a,
    const MlxArray& indices,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::take(get(a), get(indices), axis, compute_device()));
  });
}

Status array_take_flat(
    const MlxArray& a,
    const MlxArray& indices,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::take(get(a), get(indices), compute_device()));
  });
}

Status array_take_along_axis(
    const MlxArray& a,
    const MlxArray& indices,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::take_along_axis(get(a), get(indices), axis, compute_device()));
  });
}

Status random_key(uint64_t seed, std::unique_ptr<MlxArray>& out) {
  return guarded([&] { set_array(out, mx::random::key(seed)); });
}

Status random_split(const MlxArray& key, std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    auto pair = mx::random::split(get(key), compute_device());
    out = std::make_unique<MlxArrayList>(
        share(std::vector<mx::array>{pair.first, pair.second}));
  });
}

Status random_categorical(
    const MlxArray& logits,
    int32_t axis,
    const MlxArray& key,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::random::categorical(get(logits), axis, get(key),
                                           compute_device()));
  });
}

Status array_argpartition(
    const MlxArray& a,
    int32_t kth,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::argpartition(get(a), kth, axis, compute_device()));
  });
}

Status array_put_along_axis(
    const MlxArray& a,
    const MlxArray& indices,
    const MlxArray& values,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::put_along_axis(get(a), get(indices), get(values), axis,
                                      compute_device()));
  });
}

Status array_as_strided(
    const MlxArray& a,
    rust::Slice<const std::size_t> shape,
    rust::Slice<const int64_t> strides,
    std::size_t offset,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    mx::Strides st(strides.begin(), strides.end());
    set_array(out, mx::as_strided(get(a), to_shape(shape), std::move(st),
                                  offset, compute_device()));
  });
}

Status array_repeat(
    const MlxArray& a,
    int32_t repeats,
    int32_t axis,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::repeat(get(a), repeats, axis, compute_device()));
  });
}

Status array_broadcast_to(
    const MlxArray& a,
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::broadcast_to(get(a), to_shape(shape), compute_device()));
  });
}

rust::String graph_census(rust::Slice<const MlxArray* const> outputs) {
  return plain_guarded<rust::String>("graph_census", [outputs] {
    // Counts the unevaluated nodes the outputs depend on by primitive name,
    // once per primitive (siblings share one): roughly the kernels an eval of
    // the outputs encodes. A diagnostic; it does not evaluate anything.
    std::unordered_set<std::uintptr_t> seen;
    std::map<std::string, size_t> counts;
    std::vector<mx::array> stack;
    for (const MlxArray* array : outputs) {
      if (array != nullptr) {
        stack.push_back(*array->array());
      }
    }
    while (!stack.empty()) {
      mx::array a = stack.back();
      stack.pop_back();
      if (a.is_available() || !a.has_primitive()) {
        continue;
      }
      if (!seen.insert(a.primitive_id()).second) {
        continue;
      }
      counts[a.primitive().name()]++;
      for (const auto& input : a.inputs()) {
        stack.push_back(input);
      }
    }
    std::string text;
    size_t total = 0;
    for (const auto& [name, n] : counts) {
      total += n;
      text += name + "=" + std::to_string(n) + " ";
    }
    return rust::String("total=" + std::to_string(total) + " " + text);
  });
}

Status array_depends(
    rust::Slice<const MlxArray* const> inputs,
    rust::Slice<const MlxArray* const> dependencies,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    auto gather = [](rust::Slice<const MlxArray* const> list) {
      std::vector<mx::array> parts;
      parts.reserve(list.size());
      for (const MlxArray* array : list) {
        if (array == nullptr) {
          throw std::invalid_argument("array_depends: null array");
        }
        parts.push_back(*array->array());
      }
      return parts;
    };
    out = std::make_unique<MlxArrayList>(
        share(mx::depends(gather(inputs), gather(dependencies))));
  });
}

Status array_matmul(
    const MlxArray& a,
    const MlxArray& b,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(out, mx::matmul(get(a), get(b), compute_device()));
  });
}

Status array_cumsum(
    const MlxArray& a,
    int32_t axis,
    bool reverse,
    bool inclusive,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::cumsum(get(a), axis, reverse, inclusive, std::nullopt,
                   compute_device()));
  });
}

Status array_conv1d(
    const MlxArray& x,
    const MlxArray& w,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    int32_t groups,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    set_array(
        out,
        mx::conv1d(get(x), get(w), stride, padding, dilation, groups,
                   compute_device()));
  });
}

Status array_rms_norm(
    const MlxArray& x,
    const MlxArray* weight,
    float eps,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> w;
    if (weight != nullptr) {
      w = *weight->array();
    }
    set_array(
        out,
        mx::fast::rms_norm(get(x), w, eps, compute_device()));
  });
}

Status array_rope(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    bool has_base,
    float scale,
    int32_t offset,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<float> base_value;
    if (has_base) {
      base_value = base;
    }
    set_array(
        out,
        mx::fast::rope(
            get(x), dims, traditional, base_value, scale, offset,
            std::nullopt, compute_device()));
  });
}

Status array_rope_offset(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    bool has_base,
    float scale,
    const MlxArray& offset,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<float> base_value;
    if (has_base) {
      base_value = base;
    }
    set_array(
        out,
        mx::fast::rope(
            get(x), dims, traditional, base_value, scale, get(offset),
            std::nullopt, compute_device()));
  });
}

Status array_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask,
    rust::Str mask_mode,
    std::unique_ptr<MlxArray>& out) {
  return guarded([&] {
    std::optional<mx::array> mask_array;
    if (mask != nullptr) {
      mask_array = *mask->array();
    }
    set_array(
        out,
        mx::fast::scaled_dot_product_attention(
            get(q),
            get(k),
            get(v),
            scale,
            -1,
            std::string(mask_mode),
            std::move(mask_array),
            std::nullopt,
            false,
            compute_device()));
  });
}

// ---------------------------------------------------------------------------
// Custom kernels
// ---------------------------------------------------------------------------

struct MetalKernel::Impl {
  explicit Impl(mx::fast::CustomKernelFunction fn) : kernel(std::move(fn)) {}

  mx::fast::CustomKernelFunction kernel;
};

MetalKernel::MetalKernel(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const MetalKernel::Impl& MetalKernel::impl() const {
  return *impl_;
}

Status metal_kernel(
    rust::Str name,
    rust::Slice<const rust::String> input_names,
    rust::Slice<const rust::String> output_names,
    rust::Str source,
    rust::Str header,
    bool ensure_row_contiguous,
    bool atomic_outputs,
    int32_t math_mode,
    std::unique_ptr<MetalKernel>& out) {
  return guarded([&] {
    if (math_mode < 0 || math_mode > 2) {
      throw std::invalid_argument("math mode must be 0 (safe), 1 (relaxed) or 2 (fast)");
    }
    std::vector<std::string> inputs;
    inputs.reserve(input_names.size());
    for (const rust::String& input : input_names) {
      inputs.push_back(std::string(input));
    }
    std::vector<std::string> outputs;
    outputs.reserve(output_names.size());
    for (const rust::String& output : output_names) {
      outputs.push_back(std::string(output));
    }
    mx::fast::CompileOptions options;
    options.math_mode = static_cast<mx::fast::MathMode>(math_mode);
    auto kernel = mx::fast::metal_kernel(
        std::string(name),
        inputs,
        outputs,
        std::string(source),
        std::string(header),
        ensure_row_contiguous,
        atomic_outputs,
        options);
    out = std::make_unique<MetalKernel>(
        std::make_shared<MetalKernel::Impl>(std::move(kernel)));
  });
}

Status cuda_kernel(
    rust::Str name,
    rust::Slice<const rust::String> input_names,
    rust::Slice<const rust::String> output_names,
    rust::Str source,
    rust::Str header,
    bool ensure_row_contiguous,
    int32_t shared_memory,
    std::unique_ptr<MetalKernel>& out) {
  return guarded([&] {
    std::vector<std::string> inputs(input_names.begin(), input_names.end());
    std::vector<std::string> outputs(output_names.begin(), output_names.end());
    auto kernel = mx::fast::cuda_kernel(
        std::string(name),
        inputs,
        outputs,
        std::string(source),
        std::string(header),
        ensure_row_contiguous,
        shared_memory);
    out = std::make_unique<MetalKernel>(
        std::make_shared<MetalKernel::Impl>(std::move(kernel)));
  });
}

Status array_gated_delta_update(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& state,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    out = std::make_unique<MlxArrayList>(share(mx::fast::gated_delta_update(
        get(q), get(k), get(v), get(g), get(beta), get(state), std::nullopt,
        compute_device())));
  });
}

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
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    if (grid.size() != 3 || threadgroup.size() != 3) {
      throw std::invalid_argument("grid and threadgroup must have 3 elements");
    }
    std::vector<mx::array> input_arrays;
    input_arrays.reserve(inputs.size());
    for (const MlxArray* input : inputs) {
      if (input == nullptr) {
        throw std::invalid_argument("null kernel input");
      }
      input_arrays.push_back(get(*input));
    }
    std::vector<mx::Shape> output_shapes;
    std::vector<mx::Dtype> output_dtypes;
    output_shapes.reserve(outputs.size());
    output_dtypes.reserve(outputs.size());
    for (const MetalOutputSpec& output : outputs) {
      output_shapes.push_back(to_shape(output.shape));
      output_dtypes.push_back(parse_dtype(output.dtype));
    }
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> templ;
    templ.reserve(template_args.size());
    for (const MetalTemplateArg& arg : template_args) {
      mx::fast::TemplateArg value;
      switch (arg.kind) {
        case 0:
          value = static_cast<bool>(arg.bool_value);
          break;
        case 1:
          value = static_cast<int>(arg.int_value);
          break;
        case 2:
          value = parse_dtype(arg.dtype);
          break;
        default:
          throw std::invalid_argument("unknown template arg kind");
      }
      templ.emplace_back(std::string(arg.name), value);
    }
    std::optional<float> init;
    if (has_init_value) {
      init = init_value;
    }
    std::vector<mx::array> results = kernel.impl().kernel(
        input_arrays,
        output_shapes,
        output_dtypes,
        std::make_tuple(
            static_cast<int>(grid[0]),
            static_cast<int>(grid[1]),
            static_cast<int>(grid[2])),
        std::make_tuple(
            static_cast<int>(threadgroup[0]),
            static_cast<int>(threadgroup[1]),
            static_cast<int>(threadgroup[2])),
        std::move(templ),
        init,
        verbose,
        compute_device());
    std::vector<std::shared_ptr<mx::array>> arrays;
    arrays.reserve(results.size());
    for (mx::array& result : results) {
      arrays.push_back(std::make_shared<mx::array>(std::move(result)));
    }
    out = std::make_unique<MlxArrayList>(std::move(arrays));
  });
}

struct HostRows::Impl {
  struct Mapping {
    void* base = MAP_FAILED;
    std::size_t len = 0;

    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() {
      if (base != MAP_FAILED) {
        ::munmap(base, len);
      }
    }
  };

  struct Column {
    /// Legacy path: pointer to each part inside its file mapping.
    std::vector<const uint8_t*> parts;
    /// Cache path: file index and byte offset of each part.
    std::vector<uint32_t> files;
    std::vector<uint64_t> offsets;
    uint64_t row_bytes = 0;
    /// Byte offset of this column inside a cache slot.
    uint64_t slot_off = 0;
    mx::Dtype dtype = mx::uint8;
    int width = 0;
  };

  /// Bounded set-associative row cache. A slot holds one merged row of every
  /// column back to back. A row maps to one set of `kWays` slots (hash of the
  /// row number); a hit sets the slot's reference bit, a miss evicts a way
  /// with a clear bit (CLOCK within the set). No index structure: the only
  /// bookkeeping is 4 B of key and 1 B of reference bit per slot, and locks
  /// are striped over the sets.
  struct RowCache {
    static constexpr std::size_t kWays = 8;
    static constexpr std::size_t kLocks = 256;

    std::size_t slot_bytes = 0;
    std::size_t sets = 0;
    uint8_t* data = nullptr;
    std::size_t data_len = 0;
    std::vector<int32_t> keys;
    std::vector<uint8_t> ref;
    std::unique_ptr<std::mutex[]> locks{new std::mutex[kLocks]};

    RowCache(std::size_t budget_bytes, std::size_t slot) : slot_bytes(slot) {
      sets = slot == 0 ? 0 : budget_bytes / slot / kWays;
      if (sets == 0) {
        return;
      }
      const std::size_t slots = sets * kWays;
      data_len = slots * slot;
      // Anonymous mapping: pages are charged only once a slot is written.
      void* p = ::mmap(nullptr, data_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (p == MAP_FAILED) {
        sets = 0;
        data_len = 0;
        return;
      }
      data = static_cast<uint8_t*>(p);
      keys.assign(slots, -1);
      ref.assign(slots, 0);
    }
    RowCache(const RowCache&) = delete;
    RowCache& operator=(const RowCache&) = delete;
    ~RowCache() {
      if (data != nullptr) {
        ::munmap(data, data_len);
      }
    }

    static uint64_t mix(uint32_t row) {
      uint64_t x = row;
      x *= 0x9E3779B97F4A7C15ull;
      x ^= x >> 32;
      return x;
    }

    /// Copies the cached row to `out` (slot_bytes) if present.
    bool get(int32_t row, uint8_t* out) {
      if (sets == 0) {
        return false;
      }
      const uint64_t h = mix(static_cast<uint32_t>(row));
      const std::size_t set = static_cast<std::size_t>(h % sets);
      const std::size_t base = set * kWays;
      std::lock_guard<std::mutex> g(locks[set % kLocks]);
      for (std::size_t w = 0; w < kWays; ++w) {
        if (keys[base + w] == row) {
          ref[base + w] = 1;
          if (out != nullptr) {
            std::memcpy(out, data + (base + w) * slot_bytes, slot_bytes);
          }
          return true;
        }
      }
      return false;
    }

    void put(int32_t row, const uint8_t* in) {
      if (sets == 0) {
        return;
      }
      const uint64_t h = mix(static_cast<uint32_t>(row));
      const std::size_t set = static_cast<std::size_t>(h % sets);
      const std::size_t base = set * kWays;
      std::lock_guard<std::mutex> g(locks[set % kLocks]);
      std::size_t pick = kWays;
      const std::size_t start = static_cast<std::size_t>((h >> 40) % kWays);
      for (std::size_t w = 0; w < kWays; ++w) {
        if (keys[base + w] == row) {
          return;
        }
      }
      for (std::size_t i = 0; i < kWays && pick == kWays; ++i) {
        const std::size_t w = (start + i) % kWays;
        if (keys[base + w] < 0) {
          pick = w;
        }
      }
      for (std::size_t i = 0; i < kWays && pick == kWays; ++i) {
        const std::size_t w = (start + i) % kWays;
        if (ref[base + w] == 0) {
          pick = w;
        } else {
          ref[base + w] = 0;
        }
      }
      if (pick == kWays) {
        pick = start;
      }
      keys[base + pick] = row;
      ref[base + pick] = 0;
      std::memcpy(data + (base + pick) * slot_bytes, in, slot_bytes);
    }
  };

  std::vector<std::unique_ptr<Mapping>> maps;
  /// First merged row of each part, then the total.
  std::vector<uint64_t> starts;
  std::vector<Column> columns;

  // Cache path only (`cached`): no mappings, files read with F_NOCACHE.
  bool cached = false;
  std::vector<int> fds;
  std::size_t slot_bytes = 0;
  std::size_t budget_bytes = 0;
  std::unique_ptr<RowCache> cache;
  /// `TACHYON_PLE_READERS`: most concurrent preads of one batch (GCD workers).
  std::size_t readers = 0;
  std::atomic<uint64_t> lookups{0};
  std::atomic<uint64_t> misses{0};
  std::atomic<uint64_t> bytes_read{0};
  std::atomic<uint64_t> read_ns{0};
  std::atomic<uint64_t> gathers{0};

  ~Impl() {
    for (const int fd : fds) {
      ::close(fd);
    }
  }
};

HostRows::HostRows(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const std::shared_ptr<HostRows::Impl>& HostRows::impl() const {
  return impl_;
}

namespace {

/// Copies `n` merged rows of every column of `table` to `dsts[c]`; rows
/// outside the table read as zeros. Legacy path: reads the file mappings.
void copy_host_rows(
    const HostRows::Impl& table,
    const int32_t* rows,
    std::size_t n,
    const std::vector<uint8_t*>& dsts) {
  const auto& starts = table.starts;
  const uint64_t total = starts.back();
  for (std::size_t c = 0; c < table.columns.size(); ++c) {
    const auto& col = table.columns[c];
    uint8_t* dst = dsts[c];
    for (std::size_t r = 0; r < n; ++r) {
      uint8_t* to = dst + r * col.row_bytes;
      const int64_t row = rows[r];
      if (row < 0 || static_cast<uint64_t>(row) >= total) {
        std::memset(to, 0, col.row_bytes);
        continue;
      }
      const auto at = static_cast<uint64_t>(row);
      const auto it = std::upper_bound(starts.begin(), starts.end(), at);
      const auto part = static_cast<std::size_t>(it - starts.begin()) - 1;
      std::memcpy(to, col.parts[part] + (at - starts[part]) * col.row_bytes, col.row_bytes);
    }
  }
}

uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

/// `pread`s column `c` of merged row `row` into `to` (`row_bytes` of it).
void read_cell(const HostRows::Impl& t, uint64_t row, std::size_t c, uint8_t* to) {
  const auto& starts = t.starts;
  const auto it = std::upper_bound(starts.begin(), starts.end(), row);
  const auto part = static_cast<std::size_t>(it - starts.begin()) - 1;
  const auto& col = t.columns[c];
  const int fd = t.fds[col.files[part]];
  const off_t off = static_cast<off_t>(col.offsets[part] + (row - starts[part]) * col.row_bytes);
  for (uint64_t done = 0; done < col.row_bytes;) {
    const ssize_t got = ::pread(fd, to + done, col.row_bytes - done, off + static_cast<off_t>(done));
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got <= 0) {
      throw std::runtime_error(
          std::string("host rows: pread failed: ") + (got < 0 ? std::strerror(errno) : "eof"));
    }
    done += static_cast<uint64_t>(got);
  }
}

/// Shared state of one batch of misses. Workers run inside `dispatch_apply_f`,
/// which returns only after every iteration has run, so it outlives them; one
/// that starts late finds the counter exhausted and touches nothing else. A work unit is one (row, column) read.
struct ReadJob {
  const HostRows::Impl* table;
  std::vector<int32_t> rows;     // unique missed rows, ascending
  std::vector<uint8_t> staging;  // rows.size() * slot_bytes
  std::size_t units = 0;
  std::size_t chunk = 1;
  std::atomic<std::size_t> next{0};
  std::atomic<std::size_t> done{0};
  std::atomic<bool> failed{false};
  std::mutex mu;
  std::condition_variable cv;
  std::string error;

  void work() {
    const std::size_t ncols = table->columns.size();
    for (;;) {
      const std::size_t begin = next.fetch_add(chunk);
      if (begin >= units) {
        return;
      }
      const std::size_t end = std::min(units, begin + chunk);
      try {
        if (!failed.load(std::memory_order_relaxed)) {
          for (std::size_t u = begin; u < end; ++u) {
            const std::size_t i = u / ncols;
            const std::size_t c = u % ncols;
            read_cell(*table, static_cast<uint64_t>(rows[i]), c,
                      staging.data() + i * table->slot_bytes + table->columns[c].slot_off);
          }
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> g(mu);
        failed = true;
        error = e.what();
      }
      if (done.fetch_add(end - begin) + (end - begin) == units) {
        std::lock_guard<std::mutex> g(mu);
        cv.notify_all();
      }
    }
  }
};

/// Fetches `rows` (unique, ascending, in range) from the files into the
/// returned staging buffer, in parallel on GCD workers plus the calling thread.
std::shared_ptr<ReadJob> read_rows(HostRows::Impl& t, std::vector<int32_t> rows) {
  auto job = std::make_shared<ReadJob>();
  job->table = &t;
  job->rows = std::move(rows);
  const std::size_t m = job->rows.size();
  job->staging.resize(m * t.slot_bytes);
  const uint64_t t0 = now_ns();
  job->units = m * t.columns.size();
  const std::size_t workers = t.readers + 1;
  // Few units (decode): one per grab, spread over every reader. Many
  // (prefill): up to 16 reads per grab to keep the counter cold.
  job->chunk = std::clamp<std::size_t>(job->units / (workers * 4), 1, 16);
  const std::size_t chunks = (job->units + job->chunk - 1) / job->chunk;
  // `readers` GCD workers plus this thread drain the shared counter. Idle
  // pthread/condvar workers took ~1 ms to wake on a decode step; GCD's
  // workqueue threads wake much faster. dispatch_apply returns once every
  // iteration has run, and one that starts late exits at once, so a slow
  // worker never delays the batch. One row or none: read inline.
  const std::size_t iters = (t.readers == 0 || m <= 1) ? 1 : std::min(t.readers, chunks);
  if (iters <= 1) {
    job->work();
  } else {
    dispatch_apply_f(
        iters,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        job.get(),
        [](void* ctx, std::size_t) { static_cast<ReadJob*>(ctx)->work(); });
  }
  {
    std::unique_lock<std::mutex> g(job->mu);
    job->cv.wait(g, [&] { return job->done.load() >= job->units; });
  }
  t.read_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  if (job->failed) {
    throw std::runtime_error("host rows: " + job->error);
  }
  t.misses.fetch_add(m, std::memory_order_relaxed);
  t.bytes_read.fetch_add(m * t.slot_bytes, std::memory_order_relaxed);
  return job;
}

/// Cache path of the gather: hits copy from the cache, unique missed rows are
/// read once in parallel, then copied to every position that asked for them
/// and offered to the cache. `dsts == nullptr` only warms the cache.
void gather_cached(
    HostRows::Impl& t,
    const int32_t* rows,
    std::size_t n,
    const std::vector<uint8_t*>* dsts) {
  const uint64_t total = t.starts.back();
  const std::size_t slot = t.slot_bytes;
  std::vector<std::pair<int32_t, uint32_t>> missing;  // (row, position)
  std::vector<uint8_t> tmp(dsts == nullptr ? 0 : slot);
  uint64_t lookups = 0;
  for (std::size_t r = 0; r < n; ++r) {
    const int64_t row = rows[r];
    if (row < 0 || static_cast<uint64_t>(row) >= total) {
      if (dsts != nullptr) {
        for (std::size_t c = 0; c < t.columns.size(); ++c) {
          std::memset((*dsts)[c] + r * t.columns[c].row_bytes, 0, t.columns[c].row_bytes);
        }
      }
      continue;
    }
    ++lookups;
    bool hit;
    if (dsts != nullptr) {
      hit = t.cache->get(static_cast<int32_t>(row), tmp.data());
      if (hit) {
        for (std::size_t c = 0; c < t.columns.size(); ++c) {
          std::memcpy((*dsts)[c] + r * t.columns[c].row_bytes, tmp.data() + t.columns[c].slot_off,
                      t.columns[c].row_bytes);
        }
      }
    } else {
      hit = t.cache->get(static_cast<int32_t>(row), nullptr);
    }
    if (!hit) {
      missing.emplace_back(static_cast<int32_t>(row), static_cast<uint32_t>(r));
    }
  }
  if (dsts != nullptr) {
    t.lookups.fetch_add(lookups, std::memory_order_relaxed);
    t.gathers.fetch_add(1, std::memory_order_relaxed);
  }
  if (missing.empty()) {
    return;
  }
  std::sort(missing.begin(), missing.end());
  std::vector<int32_t> unique;
  unique.reserve(missing.size());
  for (const auto& m : missing) {
    if (unique.empty() || unique.back() != m.first) {
      unique.push_back(m.first);
    }
  }
  auto job = read_rows(t, unique);
  if (dsts != nullptr) {
    std::size_t u = 0;
    for (const auto& m : missing) {
      while (unique[u] != m.first) {
        ++u;
      }
      const uint8_t* src = job->staging.data() + u * slot;
      for (std::size_t c = 0; c < t.columns.size(); ++c) {
        std::memcpy((*dsts)[c] + static_cast<std::size_t>(m.second) * t.columns[c].row_bytes,
                    src + t.columns[c].slot_off, t.columns[c].row_bytes);
      }
    }
  }
  for (std::size_t u = 0; u < unique.size(); ++u) {
    t.cache->put(unique[u], job->staging.data() + u * slot);
  }
}

void gather_rows(
    HostRows::Impl& t,
    const int32_t* rows,
    std::size_t n,
    const std::vector<uint8_t*>& dsts) {
  if (t.cached) {
    gather_cached(t, rows, n, &dsts);
  } else {
    copy_host_rows(t, rows, n, dsts);
  }
}

/// Copies table rows on the CPU stream: input 0 is the int32 merged row
/// indices, one output per column. Rows outside the table read as zeros.
///
/// A GPU kernel that reads the outputs waits in MLX's `fence_wait` kernel,
/// spinning until this task has run. Page faults on the mapped table under
/// swap pressure stretch that wait past the GPU watchdog. Prefill and the
/// host-token decode path therefore copy on the calling thread
/// (`host_rows_gather_host`); this node remains for indices made on the GPU.
class HostGather : public mx::Primitive {
 public:
  HostGather(mx::Stream stream, std::shared_ptr<HostRows::Impl> table)
      : mx::Primitive(stream), table_(std::move(table)) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs)
      override {
    const auto& idx = inputs[0];
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(idx);
    // The task owns every buffer it touches and gets plain pointers resolved
    // here, while the arrays are certainly alive. It used to hold weak copies
    // and call `data()` inside the task, which messages the MTLBuffer. MLX
    // keeps a CPU task's inputs and sibling outputs alive, but the evaluated
    // output is held only by its GPU consumer, whose command buffer drops it
    // when it fails (a watchdog timeout in `fence_wait`). The task then ran
    // on a released buffer: SIGSEGV in objc_msgSend in a served backend.
    std::vector<std::shared_ptr<mx::array::Data>> keep;
    keep.reserve(outputs.size() + 1);
    keep.push_back(idx.data_shared_ptr());
    std::vector<uint8_t*> dsts;
    dsts.reserve(outputs.size());
    for (auto& o : outputs) {
      o.set_data(mx::allocator::malloc(o.nbytes()));
      encoder.set_output_array(o);
      keep.push_back(o.data_shared_ptr());
      dsts.push_back(o.data<uint8_t>());
    }
    if (dsts.size() != table_->columns.size()) {
      throw std::runtime_error("HostGather: output count differs from the table's columns");
    }
    encoder.dispatch([rows = idx.data<int32_t>(),
                      n = idx.size(),
                      dsts = std::move(dsts),
                      keep = std::move(keep),
                      table = table_]() {
      try {
        gather_rows(*table, rows, n, dsts);
      } catch (const std::exception& e) {
        // Throwing out of an encoder task would terminate anyway; zeros
        // would silently corrupt the embedding.
        std::fprintf(stderr, "HostGather: %s\n", e.what());
        std::abort();
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("HostGather runs on the CPU stream only");
  }

  const char* name() const override {
    return "HostGather";
  }

 private:
  std::shared_ptr<HostRows::Impl> table_;
};

} // namespace

namespace {

/// `TACHYON_PLE_CACHE_MB` (default 256; 0 = legacy mmap + warm thread) and
/// `TACHYON_PLE_READERS` (default 16) as non-negative integers.
long env_long(const char* name, long fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const long x = std::strtol(v, &end, 10);
  return (end == v || x < 0) ? fallback : x;
}

} // namespace

Status host_rows_new(
    rust::Slice<const rust::String> paths,
    rust::Slice<const uint64_t> part_rows,
    rust::Slice<const uint32_t> files,
    rust::Slice<const uint64_t> offsets,
    rust::Slice<const uint64_t> row_bytes,
    rust::Slice<const rust::String> dtypes,
    std::unique_ptr<HostRows>& out) {
  return guarded([&] {
    const std::size_t parts = part_rows.size();
    const std::size_t columns = row_bytes.size();
    if (parts == 0 || columns == 0 || files.size() != parts * columns ||
        offsets.size() != parts * columns || dtypes.size() != columns) {
      throw std::invalid_argument("host_rows_new: inconsistent layout");
    }
    const long cache_mb = env_long("TACHYON_PLE_CACHE_MB", 256);
    const long readers = env_long("TACHYON_PLE_READERS", 16);
    auto impl = std::make_shared<HostRows::Impl>();
    impl->cached = cache_mb > 0;
    std::vector<uint64_t> file_len;
    for (const auto& p : paths) {
      const std::string path(p);
      const int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) {
        throw std::runtime_error("host_rows_new: open " + path + ": " + std::strerror(errno));
      }
      struct stat st {};
      if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("host_rows_new: stat " + path);
      }
      if (impl->cached) {
        // Reads bypass the page cache: the host row cache is the only copy.
        ::fcntl(fd, F_NOCACHE, 1);
        ::fcntl(fd, F_RDAHEAD, 0);
        file_len.push_back(static_cast<uint64_t>(st.st_size));
        impl->fds.push_back(fd);
        continue;
      }
      auto map = std::make_unique<HostRows::Impl::Mapping>();
      map->len = static_cast<std::size_t>(st.st_size);
      map->base = ::mmap(nullptr, map->len, PROT_READ, MAP_SHARED, fd, 0);
      ::close(fd);
      if (map->base == MAP_FAILED) {
        throw std::runtime_error("host_rows_new: mmap " + path + ": " + std::strerror(errno));
      }
      ::madvise(map->base, map->len, MADV_RANDOM);
      impl->maps.push_back(std::move(map));
    }
    struct Range {
      std::string path;
      uint64_t offset;
      uint64_t len;
    };
    std::vector<Range> warm;
    impl->starts.push_back(0);
    for (std::size_t p = 0; p < parts; ++p) {
      impl->starts.push_back(impl->starts.back() + part_rows[p]);
    }
    uint64_t slot_off = 0;
    for (std::size_t c = 0; c < columns; ++c) {
      HostRows::Impl::Column col;
      col.row_bytes = row_bytes[c];
      col.dtype = parse_dtype(rust::Str(dtypes[c]));
      const uint64_t item = mx::size_of(col.dtype);
      if (col.row_bytes == 0 || col.row_bytes % item != 0) {
        throw std::invalid_argument("host_rows_new: row bytes not a whole number of items");
      }
      col.width = static_cast<int>(col.row_bytes / item);
      col.slot_off = slot_off;
      slot_off += col.row_bytes;
      for (std::size_t p = 0; p < parts; ++p) {
        const std::size_t k = c * parts + p;
        const std::size_t nfiles = impl->cached ? impl->fds.size() : impl->maps.size();
        if (files[k] >= nfiles) {
          throw std::invalid_argument("host_rows_new: part names a missing file");
        }
        const uint64_t len = impl->cached ? file_len[files[k]] : impl->maps[files[k]]->len;
        const bool part_overflow = mul_overflows(part_rows[p], col.row_bytes);
        const uint64_t part_bytes = part_overflow ? 0 : part_rows[p] * col.row_bytes;
        if (part_overflow ||
            add_overflows(offsets[k], part_bytes) ||
            offsets[k] > len || part_bytes > len - offsets[k]) {
          throw std::invalid_argument("host_rows_new: part runs past the end of its file");
        }
        col.files.push_back(files[k]);
        col.offsets.push_back(offsets[k]);
        if (!impl->cached) {
          col.parts.push_back(static_cast<const uint8_t*>(impl->maps[files[k]]->base) + offsets[k]);
          warm.push_back({std::string(paths[files[k]]), offsets[k], part_bytes});
        }
      }
      impl->columns.push_back(std::move(col));
    }
    impl->slot_bytes = static_cast<std::size_t>(slot_off);
    if (impl->cached) {
      impl->budget_bytes = static_cast<std::size_t>(cache_mb) << 20;
      impl->cache = std::make_unique<HostRows::Impl::RowCache>(impl->budget_bytes, impl->slot_bytes);
      impl->readers = static_cast<std::size_t>(std::min<long>(readers, 256));
      std::fprintf(
          stderr,
          "ple-table: host row cache %ld MB (%zu slots of %zu B), %ld F_NOCACHE readers; "
          "no mmap, no page-cache warm-up (TACHYON_PLE_CACHE_MB=0 selects the mmap path)\n",
          cache_mb,
          impl->cache->sets * HostRows::Impl::RowCache::kWays,
          impl->slot_bytes,
          readers);
    } else {
      std::fprintf(
          stderr,
          "ple-table: mmap path (TACHYON_PLE_CACHE_MB=0), MADV_RANDOM + whole-file warm thread\n");
      std::thread([warm = std::move(warm)] {
        std::vector<uint8_t> buf(8 << 20);
        for (const auto& r : warm) {
          const int fd = ::open(r.path.c_str(), O_RDONLY);
          if (fd < 0) {
            continue;
          }
          for (uint64_t done = 0; done < r.len;) {
            const auto want = static_cast<std::size_t>(std::min<uint64_t>(buf.size(), r.len - done));
            const ssize_t got = ::pread(fd, buf.data(), want, static_cast<off_t>(r.offset + done));
            if (got <= 0) {
              break;
            }
            done += static_cast<uint64_t>(got);
          }
          ::close(fd);
        }
      }).detach();
    }
    out = std::make_unique<HostRows>(std::move(impl));
  });
}

Status host_rows_stats(const HostRows& table, rust::Slice<uint64_t> out) {
  return guarded([&] {
    const auto& t = *table.impl();
    const uint64_t v[8] = {
        t.cached ? 1u : 0u,
        t.budget_bytes,
        t.lookups.load(),
        t.misses.load(),
        t.bytes_read.load(),
        t.read_ns.load(),
        t.gathers.load(),
        static_cast<uint64_t>(t.readers)};
    for (std::size_t i = 0; i < out.size() && i < 8; ++i) {
      out[i] = v[i];
    }
  });
}

Status host_rows_prefetch(const HostRows& table, rust::Slice<const int32_t> rows) {
  return guarded([&] {
    const auto& impl = table.impl();
    if (!impl->cached) {
      return;
    }
    // A short-lived thread owns a table reference; the batch itself runs
    // synchronously inside it, so no GCD worker ever drops the last one.
    std::thread([impl, rows = std::vector<int32_t>(rows.begin(), rows.end())] {
      try {
        gather_cached(*impl, rows.data(), rows.size(), nullptr);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "ple-table: prefetch failed: %s\n", e.what());
      }
    }).detach();
  });
}

Status host_rows_gather(
    const HostRows& table,
    const MlxArray& idx,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    const auto& impl = table.impl();
    auto rows = mx::contiguous(mx::astype(get(idx), mx::int32, compute_device()), false,
                               compute_device());
    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> types;
    for (const auto& col : impl->columns) {
      auto shape = rows.shape();
      shape.push_back(col.width);
      shapes.push_back(std::move(shape));
      types.push_back(col.dtype);
    }
    auto cpu = mx::default_stream(mx::Device(mx::Device::cpu));
    auto results = mx::array::make_arrays(
        std::move(shapes), types, std::make_shared<HostGather>(cpu, impl), {rows});
    std::vector<std::shared_ptr<mx::array>> arrays;
    for (mx::array& result : results) {
      arrays.push_back(std::make_shared<mx::array>(std::move(result)));
    }
    out = std::make_unique<MlxArrayList>(std::move(arrays));
  });
}

Status host_rows_gather_host(
    const HostRows& table,
    rust::Slice<const int32_t> rows,
    rust::Slice<const std::size_t> shape,
    std::unique_ptr<MlxArrayList>& out) {
  return guarded([&] {
    const auto& impl = table.impl();
    mx::Shape dims = to_shape(shape);
    if (numel(dims) != rows.size()) {
      throw std::invalid_argument("host_rows_gather_host: shape and row count disagree");
    }
    const std::size_t n = rows.size();
    // Copied here, before any GPU work reads them: a page fault on the mapped
    // table stalls this thread, never a GPU kernel waiting on a fence.
    std::vector<mx::allocator::Data> datas;
    std::vector<uint8_t*> dsts;
    datas.reserve(impl->columns.size());
    for (const auto& col : impl->columns) {
      datas.push_back(mx::allocator::malloc(std::max<std::size_t>(n * col.row_bytes, 1)));
      dsts.push_back(static_cast<uint8_t*>(datas.back().buffer().raw_ptr()));
    }
    gather_rows(*impl, rows.data(), n, dsts);
    std::vector<std::shared_ptr<mx::array>> arrays;
    for (std::size_t c = 0; c < impl->columns.size(); ++c) {
      const auto& col = impl->columns[c];
      auto col_shape = dims;
      col_shape.push_back(col.width);
      arrays.push_back(std::make_shared<mx::array>(
          mx::array(std::move(datas[c]), std::move(col_shape), col.dtype)));
    }
    out = std::make_unique<MlxArrayList>(std::move(arrays));
  });
}

} // namespace tachyon
