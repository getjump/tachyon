// Direct Metal encoding through MLX's command encoder.
//
// The lazy graph pays a fixed host cost per node. This file talks to MLX's
// Metal backend directly: same device, same command stream, same kernels.

#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

#include "bridge.h"
#include "tachyon-mlx/src/lib.rs.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace tachyon {

namespace {

double ms_since(std::chrono::steady_clock::time_point a) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - a)
      .count();
}

const char* kProbeSource = R"(
#include <metal_stdlib>
using namespace metal;
[[kernel]] void tachyon_probe_add(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* o [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  o[gid] = a[gid] + b[gid];
}
)";

} // namespace

rust::Vec<double> probe_replay(uint32_t n) {
  rust::Vec<double> result;
  mx::Device dev(mx::Device::gpu);
  mx::Stream s = mx::default_stream(dev);
  const mx::Shape shape{1, 1, 2048};
  mx::array x = mx::astype(mx::random::normal(shape), mx::bfloat16);
  mx::array w = mx::astype(
      mx::add(mx::array(1.0f), mx::multiply(mx::array(1e-3f), mx::random::normal(shape))),
      mx::bfloat16);
  mx::array xf = mx::random::normal(shape);
  mx::array wf = mx::multiply(mx::array(1e-3f), mx::random::normal(shape));
  mx::eval({x, w, xf, wf});

  for (int round = 0; round < 3; ++round) {
    result.clear();
    // A: lazy graph.
    auto t0 = std::chrono::steady_clock::now();
    mx::array cur = x;
    for (uint32_t i = 0; i < n; ++i) {
      cur = (i & 1) ? mx::add(cur, w) : mx::multiply(cur, w);
    }
    result.push_back(ms_since(t0));
    t0 = std::chrono::steady_clock::now();
    mx::async_eval({cur});
    result.push_back(ms_since(t0));
    t0 = std::chrono::steady_clock::now();
    mx::eval({cur});
    result.push_back(ms_since(t0));
    mx::array ref = cur;

    // B: the same primitives, eval_gpu called by hand.
    mx::array m_lazy = mx::multiply(x, w);
    mx::array a_lazy = mx::add(x, w);
    auto mul = m_lazy.primitive_ptr();
    auto add = a_lazy.primitive_ptr();
    auto& enc = mx::metal::get_command_encoder(s);
    t0 = std::chrono::steady_clock::now();
    cur = x;
    for (uint32_t i = 0; i < n; ++i) {
      auto& prim = (i & 1) ? add : mul;
      std::vector<mx::array> ins{cur, w};
      auto outs = mx::array::make_arrays({shape}, {mx::bfloat16}, prim, ins);
      prim->eval_gpu(ins, outs);
      enc.add_temporary(outs[0]);
      outs[0].set_status(mx::array::Status::evaluated);
      outs[0].detach();
      cur = outs[0];
    }
    result.push_back(ms_since(t0));
    t0 = std::chrono::steady_clock::now();
    mx::array fin = mx::contiguous(mx::astype(cur, mx::float32));
    mx::eval({fin});
    result.push_back(ms_since(t0));
    bool same = mx::array_equal(mx::astype(ref, mx::float32), fin, true).item<bool>();
    result.push_back(same ? 1.0 : 0.0);

    // C: raw dispatch, pipeline resolved once, fresh output per op.
    auto& d = mx::metal::device(dev);
    auto lib = d.get_library("tachyon_probe", [] { return std::string(kProbeSource); });
    auto kernel = d.get_kernel("tachyon_probe_add", lib);
    t0 = std::chrono::steady_clock::now();
    cur = xf;
    for (uint32_t i = 0; i < n; ++i) {
      mx::array o(shape, mx::float32, nullptr, {});
      o.set_data(mx::allocator::malloc(o.nbytes()));
      o.set_status(mx::array::Status::evaluated);
      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(cur, 0);
      enc.set_input_array(wf, 1);
      enc.set_output_array(o, 2);
      enc.dispatch_threads(MTL::Size(2048, 1, 1), MTL::Size(256, 1, 1));
      enc.add_temporary(o);
      cur = o;
    }
    result.push_back(ms_since(t0));
    t0 = std::chrono::steady_clock::now();
    fin = mx::contiguous(cur);
    mx::eval({fin});
    result.push_back(ms_since(t0));

    // D: raw dispatch, two reused buffers.
    mx::array p0(shape, mx::float32, nullptr, {});
    p0.set_data(mx::allocator::malloc(p0.nbytes()));
    p0.set_status(mx::array::Status::evaluated);
    mx::array p1(shape, mx::float32, nullptr, {});
    p1.set_data(mx::allocator::malloc(p1.nbytes()));
    p1.set_status(mx::array::Status::evaluated);
    t0 = std::chrono::steady_clock::now();
    const mx::array* in = &xf;
    for (uint32_t i = 0; i < n; ++i) {
      mx::array& o = (i & 1) ? p1 : p0;
      enc.set_compute_pipeline_state(kernel);
      enc.set_input_array(*in, 0);
      enc.set_input_array(wf, 1);
      enc.set_output_array(o, 2);
      enc.dispatch_threads(MTL::Size(2048, 1, 1), MTL::Size(256, 1, 1));
      in = &o;
    }
    result.push_back(ms_since(t0));
    t0 = std::chrono::steady_clock::now();
    fin = mx::contiguous(*in);
    mx::eval({fin});
    result.push_back(ms_since(t0));
  }
  return result;
}

} // namespace tachyon
