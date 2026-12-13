// Fused Metal kernels launched as one MLX graph node each.
//
// A decode step is thousands of tiny MLX nodes, and every Metal dispatch has a
// fixed cost on the device. A fused kernel replaces a chain of them with one
// dispatch; this file is the primitive that launches it.

#include <Metal/Metal.hpp>

#include "bridge.h"
#include "tachyon-mlx/src/lib.rs.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/fast.h"
#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace tachyon {

struct FusedKernel::Impl {
  MTL::ComputePipelineState* pipeline;
  std::string name;
};

FusedKernel::FusedKernel(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const FusedKernel::Impl& FusedKernel::impl() const {
  return *impl_;
}

namespace {

mx::Dtype fused_dtype(const std::string& name) {
  if (name == "float16") return mx::float16;
  if (name == "bfloat16") return mx::bfloat16;
  if (name == "float32") return mx::float32;
  if (name == "int32") return mx::int32;
  if (name == "uint32") return mx::uint32;
  throw std::invalid_argument("unsupported dtype: " + name);
}

template <typename Fn>
Status fused_guarded(Fn&& fn) {
  try {
    fn();
    return Status{0, rust::String()};
  } catch (const std::invalid_argument& e) {
    return Status{1, rust::String(e.what())};
  } catch (const std::exception& e) {
    return Status{2, rust::String(e.what())};
  } catch (...) {
    return Status{3, rust::String("unknown C++ exception")};
  }
}

class FusedLaunch : public mx::Primitive {
 public:
  FusedLaunch(
      mx::Stream stream,
      MTL::ComputePipelineState* pipeline,
      MTL::Size grid,
      MTL::Size group,
      std::vector<uint8_t> params)
      : mx::Primitive(stream),
        pipeline_(pipeline),
        grid_(grid),
        group_(group),
        params_(std::move(params)) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("fused kernels run on the GPU only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(pipeline_);
    int index = 0;
    for (const auto& in : inputs) {
      encoder.set_input_array(in, index++);
    }
    for (auto& out : outputs) {
      encoder.set_output_array(out, index++);
    }
    if (!params_.empty()) {
      encoder.set_bytes(params_.data(), static_cast<int>(params_.size()), index);
    }
    encoder.dispatch_threads(grid_, group_);
  }

  const char* name() const override {
    return "FusedLaunch";
  }

 private:
  MTL::ComputePipelineState* pipeline_;
  MTL::Size grid_;
  MTL::Size group_;
  std::vector<uint8_t> params_;
};

/// Outputs alias the inputs; in the compute stream, after everything before it, the event is signaled (`signal`) or the stream
/// is made to wait for it (`!signal`). The event is encoded on the command buffer between two compute encoders.
class AneSync : public mx::Primitive {
 public:
  AneSync(mx::Stream stream, MTL::SharedEvent* event, bool signal)
      : mx::Primitive(stream), event_(event), signal_(signal) {
    if (event_ == nullptr) {
      throw std::runtime_error("AneSync: null shared event");
    }
    event_->retain();
  }
  ~AneSync() override {
    if (event_ != nullptr) {
      event_->release();
    }
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("AneSync runs on the GPU only");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    for (size_t i = 0; i < outputs.size(); ++i) {
      outputs[i].copy_shared_buffer(inputs[i]);
    }
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.end_encoding();
    auto* cb = encoder.get_command_buffer();
    if (signal_) {
      cb->encodeSignalEvent(event_, 1);
    } else {
      cb->encodeWait(event_, 1);
    }
  }

  const char* name() const override {
    return signal_ ? "AneSignal" : "AneWait";
  }

 private:
  MTL::SharedEvent* event_;
  bool signal_;
};

} // namespace

struct AneEvent::Impl {
  MTL::SharedEvent* event = nullptr;
  Impl() {
    mx::Device gpu(mx::Device::gpu);
    auto* mtl = mx::metal::device(gpu).mtl_device();
    if (mtl == nullptr) {
      throw std::runtime_error("ANE event: Metal device is null");
    }
    event = mtl->newSharedEvent();
    if (event == nullptr) {
      throw std::runtime_error("ANE event: newSharedEvent returned null");
    }
  }
  ~Impl() {
    if (event != nullptr) {
      event->release();
    }
  }
};

AneEvent::AneEvent(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

const AneEvent::Impl& AneEvent::impl() const {
  return *impl_;
}

static Status ane_sync_node(
    const AneEvent& e,
    rust::Slice<const MlxArray* const> inputs,
    bool signal,
    std::unique_ptr<MlxArrayList>& out) {
  return fused_guarded([&] {
    std::vector<mx::array> ins;
    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> dtypes;
    for (const MlxArray* in : inputs) {
      const mx::array& a = *in->array();
      ins.push_back(a);
      shapes.push_back(a.shape());
      dtypes.push_back(a.dtype());
    }
    mx::Device gpu(mx::Device::gpu);
    auto primitive = std::make_shared<AneSync>(
        mx::default_stream(gpu), e.impl().event, signal);
    auto arrays = mx::array::make_arrays(
        std::move(shapes), dtypes, std::move(primitive), ins);
    std::vector<std::shared_ptr<mx::array>> list;
    for (auto& a : arrays) {
      list.push_back(std::make_shared<mx::array>(std::move(a)));
    }
    out = std::make_unique<MlxArrayList>(std::move(list));
  });
}

Status ane_event_new(std::unique_ptr<AneEvent>& out) {
  return fused_guarded([&] {
    out = std::make_unique<AneEvent>(std::make_shared<AneEvent::Impl>());
  });
}

Status ane_event_signal_node(
    const AneEvent& e,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out) {
  return ane_sync_node(e, inputs, true, out);
}

Status ane_event_wait_node(
    const AneEvent& e,
    rust::Slice<const MlxArray* const> inputs,
    std::unique_ptr<MlxArrayList>& out) {
  return ane_sync_node(e, inputs, false, out);
}

/// Blocks the calling thread until the GPU signaled (value 1); 60 s upper bound.
Status ane_event_wait_host(const AneEvent& e) {
  return fused_guarded([&] {
    if (!e.impl().event->waitUntilSignaledValue(1, 60000)) {
      throw std::runtime_error("ANE handoff: GPU signal not seen within 60 s");
    }
  });
}

Status ane_event_signal_host(const AneEvent& e) {
  return fused_guarded([&] { e.impl().event->setSignaledValue(1); });
}

Status fused_kernel(
    rust::Str library,
    rust::Str source,
    rust::Str function,
    int32_t math_mode,
    std::unique_ptr<FusedKernel>& out) {
  return fused_guarded([&] {
    mx::Device gpu(mx::Device::gpu);
    auto& device = mx::metal::device(gpu);
    mx::fast::CompileOptions options;
    options.math_mode = static_cast<mx::fast::MathMode>(math_mode);
    const std::string text(source);
    auto lib = device.get_library(
        std::string(library), options, [&text] { return text; });
    const std::string name(function);
    auto pipeline = device.get_kernel(name, lib);
    auto impl = std::make_shared<FusedKernel::Impl>();
    impl->pipeline = pipeline;
    impl->name = name;
    out = std::make_unique<FusedKernel>(std::move(impl));
  });
}

Status fused_kernel_launch(
    const FusedKernel& kernel,
    rust::Slice<const MlxArray* const> inputs,
    rust::Slice<const MetalOutputSpec> outputs,
    rust::Slice<const uint8_t> params,
    rust::Slice<const uint32_t> grid,
    rust::Slice<const uint32_t> threadgroup,
    std::unique_ptr<MlxArrayList>& out) {
  return fused_guarded([&] {
    if (grid.size() != 3 || threadgroup.size() != 3) {
      throw std::invalid_argument("grid and threadgroup need three dims");
    }
    std::vector<mx::array> ins;
    ins.reserve(inputs.size());
    for (const MlxArray* in : inputs) {
      const mx::array& a = *in->array();
      if (!a.flags().row_contiguous) {
        throw std::invalid_argument(
            kernel.impl().name + ": input is not row contiguous");
      }
      ins.push_back(a);
    }
    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> dtypes;
    shapes.reserve(outputs.size());
    dtypes.reserve(outputs.size());
    for (const auto& spec : outputs) {
      mx::Shape shape;
      shape.reserve(spec.shape.size());
      for (std::size_t dim : spec.shape) {
        shape.push_back(static_cast<mx::ShapeElem>(dim));
      }
      shapes.push_back(std::move(shape));
      dtypes.push_back(fused_dtype(std::string(spec.dtype)));
    }
    mx::Device gpu(mx::Device::gpu);
    auto primitive = std::make_shared<FusedLaunch>(
        mx::default_stream(gpu),
        kernel.impl().pipeline,
        MTL::Size(grid[0], grid[1], grid[2]),
        MTL::Size(threadgroup[0], threadgroup[1], threadgroup[2]),
        std::vector<uint8_t>(params.begin(), params.end()));
    auto arrays = mx::array::make_arrays(
        std::move(shapes), dtypes, std::move(primitive), ins);
    std::vector<std::shared_ptr<mx::array>> list;
    list.reserve(arrays.size());
    for (auto& a : arrays) {
      list.push_back(std::make_shared<mx::array>(std::move(a)));
    }
    out = std::make_unique<MlxArrayList>(std::move(list));
  });
}

} // namespace tachyon
