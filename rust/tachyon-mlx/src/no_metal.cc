// Metal-only bridge entry points on builds without Metal (Linux: CUDA or CPU).
//
// Every call reports itself unavailable; callers gate on `metal_available()`.

#include "bridge.h"
#include "tachyon-mlx/src/lib.rs.h"

#include <string>

namespace tachyon {

struct FusedKernel::Impl {
  std::string name;
};

FusedKernel::FusedKernel(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const FusedKernel::Impl& FusedKernel::impl() const {
  return *impl_;
}

namespace {

Status no_metal(const char* what) {
  return Status{2, rust::String(std::string(what) + ": needs the Metal backend")};
}

} // namespace

struct AneEvent::Impl {};

AneEvent::AneEvent(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const AneEvent::Impl& AneEvent::impl() const {
  return *impl_;
}

Status ane_event_new(std::unique_ptr<AneEvent>&) {
  return no_metal("ane_event_new");
}

Status ane_event_signal_node(const AneEvent&, rust::Slice<const MlxArray* const>, std::unique_ptr<MlxArrayList>&) {
  return no_metal("ane_event_signal_node");
}

Status ane_event_wait_node(const AneEvent&, rust::Slice<const MlxArray* const>, std::unique_ptr<MlxArrayList>&) {
  return no_metal("ane_event_wait_node");
}

Status ane_event_wait_host(const AneEvent&) {
  return no_metal("ane_event_wait_host");
}

Status ane_event_signal_host(const AneEvent&) {
  return no_metal("ane_event_signal_host");
}

rust::Vec<double> probe_replay(uint32_t) {
  return rust::Vec<double>();
}

int64_t gpu_queue_priority(int64_t) {
  return -1;
}

double gpu_probe_ms() {
  return -1.0;
}

Status fused_kernel(
    rust::Str,
    rust::Str,
    rust::Str,
    int32_t,
    std::unique_ptr<FusedKernel>&) {
  return no_metal("fused_kernel");
}

Status fused_kernel_launch(
    const FusedKernel&,
    rust::Slice<const MlxArray* const>,
    rust::Slice<const MetalOutputSpec>,
    rust::Slice<const uint8_t>,
    rust::Slice<const uint32_t>,
    rust::Slice<const uint32_t>,
    std::unique_ptr<MlxArrayList>&) {
  return no_metal("fused_kernel_launch");
}

} // namespace tachyon
