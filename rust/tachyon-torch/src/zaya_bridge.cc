// ZAYA (Zyphra `ZayaForCausalLM`) on libtorch / ATen.
//
// The forward pass follows transformers' `modeling_zaya.py` op for op, in the
// same dtypes (bf16 activations, an f32 residual stream), so on CPU it
// reproduces the reference; on a GPU only the reduction orders of the
// matmuls and of the attention kernel differ. The per-layer state is the KV
// cache plus the CCA conv state (the last two pre-conv q/k rows) and the
// delayed value row.
//
// Decode (one row) has two paths: eager, which reads the router's choice back
// to the host, and, with `TACHYON_TORCH_GRAPH=1` on a CUDA or ROCm device, one
// captured graph per KV capacity whose experts are gathered on the device.

#include "zaya_bridge.h"
#include "tachyon-torch/src/ffi.rs.h"

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/version.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

#if defined(TACHYON_TORCH_CUDA_GRAPH)
#if defined(TACHYON_TORCH_HIP)
#include <ATen/hip/HIPGraph.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPFunctions.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#else
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tachyon_torch {

using at::Tensor;

namespace {

constexpr int32_t kOk = 0;
constexpr int32_t kInvalid = 1;
constexpr int32_t kRuntime = 2;
constexpr int32_t kUnknown = 3;

Status make_status(int32_t code, const std::string& message) {
  return Status{code, rust::String::lossy(message)};
}

template <typename Fn>
Status guarded(Fn&& fn) {
  try {
    c10::InferenceMode guard;
    fn();
    return make_status(kOk, "ok");
  } catch (const std::invalid_argument& e) {
    return make_status(kInvalid, e.what());
  } catch (const c10::Error& e) {
    return make_status(kRuntime, e.what_without_backtrace());
  } catch (const std::exception& e) {
    return make_status(kRuntime, e.what());
  } catch (...) {
    return make_status(kUnknown, "unknown C++ exception");
  }
}

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument(message);
}

// The entry points that cannot report a Status (accessors) say why they fell
// back instead of letting the exception cross cxx.
void warn(const std::string& message) {
  std::fprintf(stderr, "tachyon-torch: %s\n", message.c_str());
}

template <typename Fn>
uint64_t guarded_count(const char* what, Fn&& fn) {
  try {
    return fn();
  } catch (const std::exception& e) {
    warn(std::string(what) + ": " + e.what());
  } catch (...) {
    warn(std::string(what) + ": unknown C++ exception");
  }
  return 0;
}

template <typename Fn>
rust::String guarded_string(const char* what, Fn&& fn) {
  try {
    return fn();
  } catch (const std::exception& e) {
    warn(std::string(what) + ": " + e.what());
  } catch (...) {
    warn(std::string(what) + ": unknown C++ exception");
  }
  return rust::String();
}

// libtorch_cuda (libtorch_hip on ROCm) registers the GPU kernels when it
// loads; a link with --as-needed drops it, so load it here.
#ifndef TACHYON_TORCH_GPU_LIB
#define TACHYON_TORCH_GPU_LIB "libtorch_cuda.so"
#endif
void try_load_cuda() {
#if defined(__linux__) && defined(TACHYON_TORCH_LIB_DIR)
  if (!at::hasCUDA()) {
    dlopen(TACHYON_TORCH_LIB_DIR "/" TACHYON_TORCH_GPU_LIB, RTLD_NOW | RTLD_GLOBAL);
  }
#endif
}

c10::Device parse_device(const std::string& name) {
  if (name.rfind("cuda", 0) == 0) {
    try_load_cuda();
    if (!at::hasCUDA()) {
      fail("device " + name + ": this libtorch has no usable CUDA (CPU-only build, "
           "no driver, or no GPU)");
    }
  }
  if (name == "mps" && !at::hasMPS()) {
    fail("device mps: MPS is not available");
  }
  return c10::Device(name);
}

at::ScalarType parse_dtype(const std::string& d) {
  if (d == "BF16") return at::kBFloat16;
  if (d == "F16") return at::kHalf;
  if (d == "F32") return at::kFloat;
  fail("unsupported checkpoint dtype " + d);
}

struct ResScale {
  Tensor hb, hs, rb, rs;
};

struct ZLayer {
  Tensor in_norm, post_norm;
  Tensor wqkv;  // [q | k | v_current | v_delayed] x hidden, one matrix
  Tensor wo;
  // CCA convs: depthwise taps and bias (f32 [C]); grouped weight as
  // [groups, 2 * per, per] (tap-major rows) and bias [groups, 1, per] (f32).
  Tensor dw0, dw1, dwb;
  Tensor grw, grb;
  // qk_norm.temp as [heads + kv_heads, 1]: ones for the query heads.
  Tensor temp;
  ResScale attn_rs, mlp_rs;
  // Router.
  Tensor r_down_w, r_down_b, r_scale, r_norm, r_fc1_w, r_fc1_b, r_fc2_w, r_fc2_b, r_out_w, r_bal;
  Tensor gate_up, down;  // [E, 2I, d], [E, d, I]
};

}  // namespace

struct ZayaModel::Impl {
  c10::Device device{c10::kCPU};
  int64_t d = 0, n_layers = 0, H = 0, KV = 0, D = 0, vocab = 0, rd = 0, E = 0, I = 0, RH = 0;
  int64_t max_pos = 0;
  double eps = 1e-5;
  double theta = 5e6;
  Tensor embed, in_bias, in_scale, final_norm;
  Tensor cos_tab, sin_tab;  // [max_pos, rd] bf16
  std::vector<ZLayer> layers;
  std::unordered_map<std::string, Tensor> raw;
  bool finalized = false;
  bool want_graph = false;
  bool graph_ok = false;
  bool graph_body_only = false;
  bool fused_norm = false;
  uint64_t device_bytes = 0;

  int64_t conv_channels() const { return (H + KV) * D; }
  int64_t v_half() const { return KV * D / 2; }

  Tensor take(const std::string& name) {
    auto it = raw.find(name);
    if (it == raw.end()) {
      fail("checkpoint is missing " + name);
    }
    Tensor t = it->second;
    raw.erase(it);
    return t;
  }

  Tensor put(const Tensor& t) {
    auto out = t.to(device);
    if (device.is_cpu()) {
      // Own the memory: the checkpoint mapping need not outlive the model.
      out = out.clone();
    }
    device_bytes += static_cast<uint64_t>(out.numel()) * out.element_size();
    return out;
  }

  Tensor get(const std::string& name) { return put(take(name)); }

  ResScale scales(const std::string& p) {
    return ResScale{
        get(p + ".hidden_states_bias"),
        get(p + ".hidden_states_scale"),
        get(p + ".residual_bias"),
        get(p + ".residual_scale")};
  }

  void build() {
    auto bf = at::TensorOptions().dtype(at::kBFloat16);
    embed = get("model.embed_tokens.weight");
    in_bias = get("model.input_hidden_states_bias");
    in_scale = get("model.input_hidden_states_scale");
    final_norm = get("model.norm.weight");
    if (embed.size(0) != vocab || embed.size(1) != d) {
      fail("embed_tokens is " + std::to_string(embed.size(0)) + "x" + std::to_string(embed.size(1)) +
           ", config says " + std::to_string(vocab) + "x" + std::to_string(d));
    }

    // RoPE tables as the reference builds them: f32 on the host, then bf16.
    {
      auto inv = at::reciprocal(
          at::pow(theta, at::arange(0, rd, 2, at::TensorOptions().dtype(at::kFloat)) / static_cast<double>(rd)));
      auto pos = at::arange(max_pos, at::TensorOptions().dtype(at::kFloat)).unsqueeze(1);
      auto freqs = pos * inv.unsqueeze(0);
      auto emb = at::cat({freqs, freqs}, -1);
      cos_tab = put(emb.cos().to(at::kBFloat16));
      sin_tab = put(emb.sin().to(at::kBFloat16));
    }

    const int64_t C = conv_channels();
    const int64_t NG = H + KV;
    const int64_t G = H / KV;
    (void)G;
    layers.resize(n_layers);
    for (int64_t l = 0; l < n_layers; ++l) {
      ZLayer& L = layers[l];
      const std::string p = "model.layers." + std::to_string(l) + ".";
      const std::string a = p + "self_attn.";
      L.in_norm = get(p + "input_layernorm.weight");
      L.post_norm = get(p + "post_attention_layernorm.weight");
      L.wqkv = put(at::cat(
          {take(a + "qkv_proj.q_proj.weight"),
           take(a + "qkv_proj.k_proj.weight"),
           take(a + "qkv_proj.v_proj_current.weight"),
           take(a + "qkv_proj.v_proj_delayed.weight")},
          0));
      L.wo = get(a + "o_proj.weight");
      // torch Conv1d weight [out, in / groups, tap]: out[t] = sum_tap w[tap] * x[t + tap].
      auto dww = take(a + "qkv_proj.conv_qk_depthwise.weight").to(at::kFloat).reshape({C, 2});
      L.dw0 = put(dww.select(1, 0).contiguous());
      L.dw1 = put(dww.select(1, 1).contiguous());
      L.dwb = put(take(a + "qkv_proj.conv_qk_depthwise.bias").to(at::kFloat));
      auto grw = take(a + "qkv_proj.conv_qk_grouped.weight").to(at::kFloat).reshape({NG, D, D, 2});
      L.grw = put(grw.permute({0, 3, 2, 1}).reshape({NG, 2 * D, D}).contiguous());
      L.grb = put(take(a + "qkv_proj.conv_qk_grouped.bias").to(at::kFloat).reshape({NG, 1, D}));
      auto temp = take(a + "qk_norm.temp");
      L.temp = put(at::cat({at::ones({H}, bf), temp.to(at::kBFloat16)}, 0).view({NG, 1}));
      L.attn_rs = scales(p + "post_attention_residual_scale");
      L.mlp_rs = scales(p + "post_mlp_residual_scale");
      const std::string g = p + "mlp.gate.";
      L.r_down_w = get(g + "down_proj.weight");
      L.r_down_b = get(g + "down_proj.bias");
      if (l > 0) {
        L.r_scale = get(g + "router_states_scale");
      }
      L.r_norm = get(g + "router_mlp.norm.weight");
      L.r_fc1_w = get(g + "router_mlp.fc1.weight");
      L.r_fc1_b = get(g + "router_mlp.fc1.bias");
      L.r_fc2_w = get(g + "router_mlp.fc2.weight");
      L.r_fc2_b = get(g + "router_mlp.fc2.bias");
      L.r_out_w = get(g + "router_mlp.out_proj.weight");
      L.r_bal = put(take(g + "balancing_biases").to(at::kFloat));
      if (L.r_out_w.dim() != 2 || L.r_out_w.size(0) != E + 1 || L.r_bal.numel() != E + 1 ||
          L.r_down_w.dim() != 2 || L.r_down_w.size(1) != d) {
        fail("layer " + std::to_string(l) + ": the router tensors do not match the config (" +
             std::to_string(E) + " experts plus the skip class)");
      }
      L.gate_up = get(p + "mlp.experts.gate_up_proj");
      L.down = get(p + "mlp.experts.down_proj");
      if (L.gate_up.size(0) != E || L.gate_up.size(1) != 2 * I || L.down.size(2) != I) {
        fail("layer " + std::to_string(l) + ": expert stacks do not match the config");
      }
    }
    raw.clear();
  }
};

namespace {

struct ZLayerState {
  Tensor k, v;  // [kv_heads, cap, head_dim]
  int64_t cap = 0;
  Tensor conv;  // [2, C] bf16: the last two pre-conv q/k rows
  Tensor vdel;  // [1, v_half] bf16: the last delayed value row
};

/// One captured single-token decode step: every tensor it touches outside the
/// model has a fixed address, so a replay is the same step with the new token
/// and position copied into `ctl`.
struct ZGraph {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
  std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
  bool warmed = false;
  bool captured = false;
  bool fused = false;  // the norm kernel the capture was made with
  int64_t cap = 0;
  std::vector<const void*> kv_ptrs;
  Tensor ctl;     // [2] long: token, position
  Tensor logits;  // [vocab] f32
  Tensor argmax;  // 0-dim long
};

}  // namespace

struct ZayaState::Impl {
  const ZayaModel::Impl* model = nullptr;
  std::vector<ZLayerState> layers;
  std::unique_ptr<ZGraph> graph;
  int64_t len = 0;
  bool poisoned = false;
  bool trace_on = false;
  bool use_graph = false;  // single rows run through the captured graph
  std::vector<int32_t> trace;  // [layers][rows] of the last traced forward

  void reset(const ZayaModel::Impl& m) {
    model = &m;
    graph.reset();
    layers.assign(m.n_layers, ZLayerState{});
#if defined(TACHYON_TORCH_CUDA_GRAPH)
    if (m.device.is_cuda()) {
      // The private pools of the dropped graphs go back to the driver here.
      c10::cuda::CUDACachingAllocator::emptyCache();
    }
#endif
    len = 0;
    // `poisoned` belongs to the caller: a reset can throw halfway, so it is
    // cleared only after a completed rebuild (see zaya_state_reset).
    trace.clear();
    auto bf = at::TensorOptions().dtype(at::kBFloat16).device(m.device);
    for (auto& s : layers) {
      s.conv = at::zeros({2, m.conv_channels()}, bf);
      s.vdel = at::zeros({1, m.v_half()}, bf);
    }
  }
};

ZayaModel::ZayaModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ZayaModel::~ZayaModel() = default;
ZayaModel::Impl& ZayaModel::impl() {
  return *impl_;
}
const ZayaModel::Impl& ZayaModel::impl() const {
  return *impl_;
}

ZayaState::ZayaState(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ZayaState::~ZayaState() = default;
ZayaState::Impl& ZayaState::impl() {
  return *impl_;
}
const ZayaState::Impl& ZayaState::impl() const {
  return *impl_;
}

namespace {

using MI = ZayaModel::Impl;

/// What a layer needs to know about the rows it runs.
struct Ctx {
  bool graph = false;
  int64_t S = 0;
  int64_t offset = 0;  // eager: tokens already cached
  Tensor cos, sin;     // [S, 1, rd] bf16
  Tensor pos;          // graph: [1] long, the position of the row
  Tensor bias;         // graph: [1, 1, cap] f32, 0 or -inf
  int64_t cap = 0;
  std::vector<int32_t>* trace = nullptr;
};

// `ZayaRMSNorm`: f32 statistics, the f32 product rounded to bf16, then the
// bf16 weight. With TACHYON_TORCH_FUSED_NORM=1 one fused op normalizes and
// rounds, and the weight follows it, as in the reference: given the weight,
// the fused op multiplies before rounding and moves a quarter of the values
// by a bf16 step.
Tensor rms(const MI& m, const Tensor& x, const Tensor& w) {
  if (m.fused_norm) {
    return w * at::rms_norm(x, {x.size(-1)}, std::nullopt, m.eps);
  }
  auto xf = x.to(at::kFloat);
  auto var = xf.pow(2).mean(-1, true);
  xf = xf * at::rsqrt(var + m.eps);
  return w * xf.to(x.scalar_type());
}

// `ZayaResidualScaling`: (h + hb) * hs in bf16, (r + rb) * rs in f32.
Tensor rscale(const Tensor& hidden, const Tensor& residual, const ResScale& s) {
  auto h = (hidden + s.hb) * s.hs;
  auto r = (residual + s.rb) * s.rs;
  return h + r;
}

void kv_reserve(const MI& m, ZLayerState& st, int64_t len, int64_t S) {
  const int64_t need = len + S;
  if (need > st.cap) {
    int64_t cap = std::max<int64_t>(need, st.cap * 2);
    cap = (std::max<int64_t>(cap, 256) + 255) / 256 * 256;
    // Zeroed: the graph decode attends over the whole cache under a mask, and
    // masked-out rows must not be NaN garbage.
    auto opts = at::TensorOptions().dtype(at::kBFloat16).device(m.device);
    auto nk = at::zeros({m.KV, cap, m.D}, opts);
    auto nv = at::zeros({m.KV, cap, m.D}, opts);
    if (len > 0) {
      nk.narrow(1, 0, len).copy_(st.k.narrow(1, 0, len));
      nv.narrow(1, 0, len).copy_(st.v.narrow(1, 0, len));
    }
    st.k = nk;
    st.v = nv;
    st.cap = cap;
  }
}

// The CCA attention block on `x [S, d]` (bf16): `o_proj` output `[S, d]`.
Tensor cca(const MI& m, const ZLayer& L, ZLayerState& ls, const Tensor& x, const Ctx& c) {
  const int64_t S = x.size(0), H = m.H, KV = m.KV, D = m.D, G = H / KV;
  const int64_t NG = H + KV, C = NG * D, half = m.v_half();
  const int64_t rd = m.rd;

  auto qkv = at::linear(x, L.wqkv);  // [S, C + 2 * half]
  auto qk = qkv.narrow(1, 0, C);

  // Residual paths: q_res = (q + repeat(k)) / 2, k_res = the mean over each
  // kv head's query heads.
  auto q_part = qkv.narrow(1, 0, H * D).view({S, KV, G, D});
  auto k_part = qkv.narrow(1, H * D, KV * D).view({S, KV, 1, D});
  auto qres = (q_part + k_part) * 0.5;  // [S, KV, G, D]
  auto kres = qres.mean(at::IntArrayRef{2});  // [S, KV, D]

  // The two causal convs over [state rows, this chunk].
  auto xs = at::cat({ls.conv, qk}, 0);  // [S + 2, C]
  ls.conv.copy_(xs.narrow(0, S, 2));
  auto xf = xs.to(at::kFloat);
  auto dw = (xf.narrow(0, 0, S + 1) * L.dw0 + xf.narrow(0, 1, S + 1) * L.dw1 + L.dwb)
                .to(at::kBFloat16);  // [S + 1, C]
  auto dwg = dw.view({S + 1, NG, D});
  auto pairs = at::cat({dwg.narrow(0, 0, S), dwg.narrow(0, 1, S)}, 2)  // [S, NG, 2D]
                   .permute({1, 0, 2})
                   .to(at::kFloat);
  auto gr = at::baddbmm(L.grb, pairs, L.grw);  // [NG, S, D] f32
  auto conv_out = gr.permute({1, 0, 2}).reshape({S, C}).to(at::kBFloat16);
  auto query = conv_out.narrow(1, 0, H * D).view({S, H, D}) + qres.view({S, H, D});
  auto key = conv_out.narrow(1, H * D, KV * D).view({S, KV, D}) + kres;

  // Values: the current half of this token, the delayed half of the previous.
  auto vcur = qkv.narrow(1, C, half);
  auto vdel = qkv.narrow(1, C + half, half);
  auto shifted = at::cat({ls.vdel, vdel.narrow(0, 0, S - 1)}, 0);
  ls.vdel.copy_(vdel.narrow(0, S - 1, 1));
  auto value = at::cat({vcur, shifted}, 1).view({S, KV, D});

  // QK norm: L2 to sqrt(D) in bf16 (`x * (sqrt(D) / clamp(|x|))`), then the
  // key's temperature. Queries and keys share the ops: the temperature of the
  // query heads is 1.
  auto qkn = at::cat({query, key}, 1);  // [S, NG, D]
  auto nrm = at::linalg_vector_norm(qkn, 2, at::IntArrayRef{-1}, true).clamp_min(0.0078125);
  qkn = qkn * (nrm.reciprocal() * std::sqrt(static_cast<double>(D)));
  qkn = qkn * L.temp;

  // Partial RoPE over the first `rd` dims.
  auto rot = qkn.narrow(2, 0, rd);
  auto pass = qkn.narrow(2, rd, D - rd);
  auto rotated = at::cat({-rot.narrow(2, rd / 2, rd / 2), rot.narrow(2, 0, rd / 2)}, 2);
  qkn = at::cat({rot * c.cos + rotated * c.sin, pass}, 2);
  auto q = qkn.narrow(1, 0, H);  // [S, H, D]
  auto k = qkn.narrow(1, H, KV);  // [S, KV, D]

  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  Tensor out;
  if (c.graph) {
    ls.k.index_copy_(1, c.pos, k.transpose(0, 1).contiguous());
    ls.v.index_copy_(1, c.pos, value.transpose(0, 1).contiguous());
    auto qh = q.reshape({KV, G, D});
    auto scores = at::bmm(qh, ls.k.narrow(1, 0, c.cap).transpose(1, 2)).to(at::kFloat) * scale + c.bias;
    auto probs = at::softmax(scores, -1).to(at::kBFloat16);
    out = at::bmm(probs, ls.v.narrow(1, 0, c.cap)).reshape({1, H * D});
  } else {
    ls.k.narrow(1, c.offset, S).copy_(k.transpose(0, 1));
    ls.v.narrow(1, c.offset, S).copy_(value.transpose(0, 1));
    const int64_t T = c.offset + S;
    auto Q = q.permute({1, 0, 2}).unsqueeze(0);  // [1, H, S, D]
    auto K = ls.k.narrow(1, 0, T).unsqueeze(0);
    auto V = ls.v.narrow(1, 0, T).unsqueeze(0);
    std::optional<Tensor> mask;
    bool causal = false;
    if (S > 1) {
      if (c.offset == 0) {
        causal = true;
      } else {
        auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
        auto qi = at::arange(S, lopts).unsqueeze(1) + c.offset;
        auto kj = at::arange(T, lopts).unsqueeze(0);
        mask = kj <= qi;
      }
    }
    Tensor o;
    if (m.device.is_mps()) {
      o = at::scaled_dot_product_attention(
          Q, K.repeat_interleave(G, 1), V.repeat_interleave(G, 1), mask, 0.0, causal, scale, false);
    } else {
      o = at::scaled_dot_product_attention(Q, K, V, mask, 0.0, causal, scale, KV != H);
    }
    out = o.squeeze(0).transpose(0, 1).reshape({S, H * D});
  }
  return at::linear(out, L.wo);
}

struct Route {
  Tensor idx;     // [S] long; the skip class is expert 0 with weight 0
  Tensor skip;    // [S] bool
  Tensor weight;  // [S, 1] bf16
  Tensor state;   // [S, router_hidden] bf16, handed to the next layer
};

Route route(const MI& m, const ZLayer& L, int64_t layer, const Tensor& x, const Tensor* prev) {
  auto rh = at::linear(x, L.r_down_w, L.r_down_b);
  if (layer > 0 && prev != nullptr) {
    rh = rh + (*prev) * L.r_scale;
  }
  auto h = rms(m, rh, L.r_norm);
  h = at::gelu(at::linear(h, L.r_fc1_w, L.r_fc1_b));
  h = at::gelu(at::linear(h, L.r_fc2_w, L.r_fc2_b));
  auto logits = at::linear(h, L.r_out_w);  // [S, E + 1] bf16
  auto probs = at::softmax(logits, -1);
  auto biased = probs.to(at::kFloat) + L.r_bal;
  auto idx = biased.argmax(-1);
  auto picked = probs.gather(1, idx.unsqueeze(1));
  auto skip = idx == m.E;
  auto weight = picked.masked_fill(skip.unsqueeze(1), 0);
  idx = idx.masked_fill(skip, 0);
  return Route{idx, skip, weight, rh};
}

Tensor swiglu_down(const MI& m, const Tensor& x, const Tensor& wgu, const Tensor& wd) {
  auto gu = at::linear(x, wgu);
  auto act = at::silu(gu.narrow(1, 0, m.I)) * gu.narrow(1, m.I, m.I);
  return at::linear(act, wd);
}

// The routed experts of `x [S, d]`: top-1, each row through its expert and
// scaled by the router probability.
Tensor experts(const MI& m, const ZLayer& L, const Tensor& x, const Route& r, const Ctx& c) {
  const int64_t S = x.size(0);
  if (c.graph) {
    // One row, no host readback: the chosen expert's weights are gathered on
    // the device and a skipped row's weight is 0. (Tracing reads the choice
    // back: only without a capture.)
    if (c.trace != nullptr) {
      c.trace->push_back(static_cast<int32_t>(r.idx.to(at::kCPU).item<int64_t>()));
    }
    auto wgu = L.gate_up.index_select(0, r.idx).squeeze(0);
    auto wd = L.down.index_select(0, r.idx).squeeze(0);
    return swiglu_down(m, x, wgu, wd) * r.weight;
  }
  auto idx = r.idx.to(at::kCPU).contiguous();
  auto skip = r.skip.to(at::kCPU).contiguous();
  const int64_t* ip = idx.data_ptr<int64_t>();
  const bool* sp = skip.data_ptr<bool>();
  for (int64_t i = 0; i < S; ++i) {
    if (ip[i] < 0 || ip[i] >= m.E) {
      fail("the router picked expert " + std::to_string(ip[i]) + " of " + std::to_string(m.E));
    }
  }
  if (c.trace != nullptr) {
    for (int64_t i = 0; i < S; ++i) {
      c.trace->push_back(static_cast<int32_t>(ip[i]));
    }
  }
  if (S == 1) {
    if (sp[0]) {
      return at::zeros({1, m.d}, x.options());
    }
    return swiglu_down(m, x, L.gate_up.select(0, ip[0]), L.down.select(0, ip[0])) * r.weight;
  }
  std::vector<std::vector<int64_t>> rows(m.E);
  for (int64_t i = 0; i < S; ++i) {
    if (!sp[i]) {
      rows[ip[i]].push_back(i);
    }
  }
  auto out = at::zeros({S, m.d}, x.options());
  auto lopts = at::TensorOptions().dtype(at::kLong);
  for (int64_t e = 0; e < m.E; ++e) {
    if (rows[e].empty()) {
      continue;
    }
    auto rt = at::tensor(rows[e], lopts).to(m.device);
    auto cur = swiglu_down(m, x.index_select(0, rt), L.gate_up.select(0, e), L.down.select(0, e));
    out.index_copy_(0, rt, cur * r.weight.index_select(0, rt));
  }
  return out;
}

// The whole stack on `h [S, d]` (f32 residual stream); returns the final
// hidden rows.
Tensor stack(const MI& m, ZayaState::Impl& st, Tensor h, const Ctx& c) {
  Tensor prev;
  bool has_prev = false;
  for (int64_t l = 0; l < m.n_layers; ++l) {
    const ZLayer& L = m.layers[l];
    auto x = rms(m, h.to(at::kBFloat16), L.in_norm);
    auto a = cca(m, L, st.layers[l], x, c);
    auto r = rscale(a, h, L.attn_rs);
    auto y = rms(m, r.to(at::kBFloat16), L.post_norm);
    auto rt = route(m, L, l, y, has_prev ? &prev : nullptr);
    prev = rt.state;
    has_prev = true;
    auto e = experts(m, L, y, rt, c);
    h = rscale(e, r, L.mlp_rs);
  }
  return h;
}

Tensor embed_rows(const MI& m, const Tensor& ids) {
  auto e = m.embed.index_select(0, ids);
  return ((e + m.in_bias) * m.in_scale).to(at::kFloat);
}

// The last `rows` rows of `h` through the final norm and the tied head.
Tensor head(const MI& m, const Tensor& h, int64_t rows) {
  auto tail = h.narrow(0, h.size(0) - rows, rows);
  auto x = rms(m, tail.to(at::kBFloat16), m.final_norm);
  return at::linear(x, m.embed).to(at::kFloat);
}

void copy_logits(const Tensor& lg, rust::Vec<float>& logits) {
  auto cpu = lg.to(at::kCPU).contiguous();
  const float* p = cpu.data_ptr<float>();
  logits.clear();
  logits.reserve(cpu.numel());
  for (int64_t i = 0; i < cpu.numel(); ++i) {
    logits.push_back(p[i]);
  }
}

void forward_eager(
    const MI& m,
    ZayaState::Impl& st,
    const std::vector<int64_t>& ids,
    int64_t tail,
    rust::Vec<float>& logits,
    uint32_t& argmax) {
  const int64_t S = static_cast<int64_t>(ids.size());
  const int64_t offset = st.len;
  if (offset + S > m.max_pos) {
    fail("sequence of " + std::to_string(offset + S) + " tokens is past max_position_embeddings " +
         std::to_string(m.max_pos));
  }
  for (auto& ls : st.layers) {
    kv_reserve(m, ls, offset, S);
  }
  Ctx c;
  c.S = S;
  c.offset = offset;
  c.cos = m.cos_tab.narrow(0, offset, S).unsqueeze(1);
  c.sin = m.sin_tab.narrow(0, offset, S).unsqueeze(1);
  if (st.trace_on) {
    st.trace.clear();
    c.trace = &st.trace;
  }
  auto ids_t = at::tensor(ids, at::TensorOptions().dtype(at::kLong)).to(m.device);
  auto h = stack(m, st, embed_rows(m, ids_t), c);
  st.len += S;
  const int64_t rows = std::max<int64_t>(tail, 1);
  auto lg = head(m, h, std::min(rows, S));
  argmax = static_cast<uint32_t>(lg.select(0, lg.size(0) - 1).argmax().item<int64_t>());
  if (tail > 0) {
    copy_logits(lg, logits);
  }
}

void graph_body(const MI& m, ZayaState::Impl& st, ZGraph& g) {
  auto tok = g.ctl.narrow(0, 0, 1);
  auto pos = g.ctl.narrow(0, 1, 1);
  Ctx c;
  c.graph = true;
  c.S = 1;
  c.cap = g.cap;
  c.pos = pos;
  if (st.trace_on && m.graph_body_only) {
    c.trace = &st.trace;
  }
  c.cos = m.cos_tab.index_select(0, pos).unsqueeze(1);
  c.sin = m.sin_tab.index_select(0, pos).unsqueeze(1);
  c.bias = at::zeros({g.cap}, at::TensorOptions().dtype(at::kFloat).device(m.device))
               .masked_fill_(at::arange(g.cap, pos.options()) > pos, -INFINITY)
               .view({1, 1, g.cap});
  auto h = stack(m, st, embed_rows(m, tok), c);
  auto lg = head(m, h, 1).reshape({-1});
  g.logits.copy_(lg);
  g.argmax.copy_(lg.argmax());
}

void forward_graph(
    const MI& m,
    ZayaState::Impl& st,
    uint32_t token,
    int64_t tail,
    rust::Vec<float>& logits,
    uint32_t& argmax) {
  if (!st.graph) {
    auto g = std::make_unique<ZGraph>();
    auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
    g->ctl = at::zeros({2}, lopts);
    g->logits = at::zeros({m.vocab}, at::TensorOptions().dtype(at::kFloat).device(m.device));
    g->argmax = at::zeros({}, lopts);
    st.graph = std::move(g);
  }
  ZGraph& g = *st.graph;
  const int64_t offset = st.len;
  if (offset + 1 > m.max_pos) {
    fail("sequence of " + std::to_string(offset + 1) + " tokens is past max_position_embeddings " +
         std::to_string(m.max_pos));
  }
  int64_t cap = 0;
  std::vector<const void*> ptrs;
  for (auto& ls : st.layers) {
    kv_reserve(m, ls, offset, 1);
    cap = ls.cap;
    ptrs.push_back(ls.k.data_ptr());
    ptrs.push_back(ls.v.data_ptr());
  }
  g.ctl.copy_(at::tensor(std::vector<int64_t>{static_cast<int64_t>(token), offset}, at::kLong));
  if (st.trace_on) {
    st.trace.clear();
  }
  if (!g.warmed || m.graph_body_only) {
    // The first step runs the same ops eagerly: it initialises the libraries
    // (cuBLAS handles, workspaces) outside a capture. With
    // TACHYON_TORCH_GRAPH_BODY=1 every step does, on any device: the
    // device-side expert gather and the masked attention without a capture.
    g.cap = cap;
    graph_body(m, st, g);
    g.warmed = true;
  } else {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
    if (!g.captured || g.cap != cap || g.kv_ptrs != ptrs || g.fused != m.fused_norm) {
      c10::cuda::device_synchronize();
      g.graph = std::make_unique<at::cuda::CUDAGraph>();
      g.cap = cap;
      g.kv_ptrs = ptrs;
      g.fused = m.fused_norm;
      auto side = c10::cuda::getStreamFromPool();
      {
        c10::cuda::CUDAStreamGuard guard(side);
        g.graph->capture_begin();
        graph_body(m, st, g);
        g.graph->capture_end();
      }
      g.captured = true;
    }
    g.graph->replay();
#else
    fail("this build has no CUDA graph support");
#endif
  }
  st.len += 1;
  argmax = static_cast<uint32_t>(g.argmax.item<int64_t>());
  if (tail > 0) {
    copy_logits(g.logits, logits);
  }
}

}  // namespace

Status zaya_model_new(const ZayaDims& dims, rust::Str device, std::unique_ptr<ZayaModel>& out) {
  return guarded([&] {
    auto impl = std::make_unique<ZayaModel::Impl>();
    impl->device = parse_device(std::string(device));
    impl->d = dims.hidden;
    impl->n_layers = dims.n_layers;
    impl->H = dims.n_heads;
    impl->KV = dims.n_kv_heads;
    impl->D = dims.head_dim;
    impl->vocab = dims.vocab;
    impl->eps = dims.eps;
    impl->theta = dims.rope_theta;
    impl->rd = dims.rope_dim;
    impl->E = dims.n_experts;
    impl->I = dims.moe_inter;
    impl->RH = dims.router_hidden;
    impl->max_pos = dims.max_position;
    if (impl->KV == 0 || impl->H % impl->KV != 0 || impl->rd % 2 != 0 || impl->rd > impl->D ||
        impl->v_half() * 2 != impl->KV * impl->D) {
      fail("inconsistent ZAYA head geometry");
    }
    impl->fused_norm = dims.fused_norm;
    impl->want_graph = dims.graph;
    impl->graph_body_only = dims.graph_body;
    out = std::make_unique<ZayaModel>(std::move(impl));
  });
}

Status zaya_add_tensor(
    ZayaModel& model,
    rust::Str name,
    rust::Str dtype,
    rust::Slice<const int64_t> shape,
    rust::Slice<const uint8_t> data) {
  return guarded([&] {
    auto& m = model.impl();
    if (m.finalized) {
      fail("model already finalized");
    }
    const auto type = parse_dtype(std::string(dtype));
    std::vector<int64_t> dims(shape.begin(), shape.end());
    int64_t numel = 1;
    for (int64_t d : dims) {
      if (d < 0 || __builtin_mul_overflow(numel, d, &numel)) {
        fail(std::string(name) + ": the shape is negative or too large");
      }
    }
    size_t expect = 0;
    if (__builtin_mul_overflow(static_cast<size_t>(numel), static_cast<size_t>(c10::elementSize(type)), &expect)) {
      fail(std::string(name) + ": the shape is too large");
    }
    if (expect != data.size()) {
      fail(std::string(name) + ": " + std::to_string(data.size()) + " bytes for " +
           std::to_string(expect) + " expected");
    }
    m.raw[std::string(name)] =
        at::from_blob(const_cast<uint8_t*>(data.data()), dims, at::TensorOptions().dtype(type).device(at::kCPU));
  });
}

Status zaya_finalize(ZayaModel& model) {
  return guarded([&] {
    auto& m = model.impl();
    if (m.finalized) {
      fail("model already finalized");
    }
    m.build();
#if defined(TACHYON_TORCH_CUDA_GRAPH)
    m.graph_ok = m.device.is_cuda();
#endif
    if (m.want_graph && !m.graph_ok) {
      if (!m.device.is_cuda()) {
        fail("TACHYON_TORCH_GRAPH=1 needs a CUDA or ROCm device, not " + m.device.str());
      }
      fail("TACHYON_TORCH_GRAPH=1: this build has no CUDA graph support (point CUDA_HOME at "
           "the CUDA toolkit, or build with TACHYON_TORCH_HIP_GRAPH=1 on ROCm, and rebuild)");
    }
    m.finalized = true;
  });
}

rust::String zaya_device(const ZayaModel& model) {
  return guarded_string("zaya_device", [&] {
    return rust::String(model.impl().device.str());
  });
}

uint64_t zaya_device_bytes(const ZayaModel& model) {
  return guarded_count("zaya_device_bytes", [&] {
    return model.impl().device_bytes;
  });
}

rust::String zaya_summary(const ZayaModel& model) {
  const auto& m = model.impl();
  std::ostringstream s;
  s << "device=" << m.device.str() << " torch=" << TORCH_VERSION << " layers=" << m.n_layers
    << " experts=" << m.E << " device_mb=" << (m.device_bytes >> 20) << " graph=" << (m.want_graph ? 1 : 0) << " graph_capable=" << (m.graph_ok ? 1 : 0) << " graph_body=" << (m.graph_body_only ? 1 : 0)
    << " fused_norm=" << (m.fused_norm ? 1 : 0);
  return rust::String(s.str());
}

Status zaya_state_new(const ZayaModel& model, std::unique_ptr<ZayaState>& out) {
  return guarded([&] {
    const auto& m = model.impl();
    if (!m.finalized) {
      fail("model not finalized");
    }
    auto impl = std::make_unique<ZayaState::Impl>();
    impl->reset(m);
    impl->use_graph = m.want_graph;
    out = std::make_unique<ZayaState>(std::move(impl));
  });
}

Status zaya_state_reset(ZayaState& state) {
  return guarded([&] {
    auto& s = state.impl();
    // A throw halfway through leaves the caches inconsistent.
    s.poisoned = true;
    s.reset(*s.model);
    s.poisoned = false;
  });
}

uint64_t zaya_state_len(const ZayaState& state) {
  return guarded_count("zaya_state_len", [&] {
    return static_cast<uint64_t>(state.impl().len);
  });
}

Status zaya_state_set_graph(ZayaState& state, bool on) {
  return guarded([&] {
    auto& s = state.impl();
    if (on && !s.model->graph_ok) {
      fail("this device or build cannot capture a graph (CUDA or ROCm with graph support)");
    }
    s.use_graph = on;
    s.graph.reset();  // eager steps replace the conv rows a capture points at
  });
}

void zaya_set_fused_norm(ZayaModel& model, bool on) {
  model.impl().fused_norm = on;
}

void zaya_set_trace(ZayaState& state, bool on) {
  state.impl().trace_on = on;
}

rust::Vec<int32_t> zaya_trace(const ZayaState& state) {
  rust::Vec<int32_t> out;
  for (int32_t v : state.impl().trace) {
    out.push_back(v);
  }
  return out;
}

Status zaya_forward(
    const ZayaModel& model,
    ZayaState& state,
    rust::Slice<const uint32_t> tokens,
    uint32_t tail_rows,
    rust::Vec<float>& logits,
    uint32_t& argmax) {
  return guarded([&] {
    const auto& m = model.impl();
    auto& st = state.impl();
    if (tokens.empty()) {
      fail("forward needs at least one token");
    }
    if (st.poisoned) {
      fail("the state is inconsistent after an earlier error; reset it");
    }
    for (uint32_t t : tokens) {
      if (static_cast<int64_t>(t) >= m.vocab) {
        fail("token " + std::to_string(t) + " is outside the vocabulary of " + std::to_string(m.vocab));
      }
    }
    if (static_cast<int64_t>(tail_rows) > static_cast<int64_t>(tokens.size())) {
      fail("tail_rows " + std::to_string(tail_rows) + " exceeds the " + std::to_string(tokens.size()) +
           " rows run");
    }
    st.poisoned = true;
    if (tokens.size() == 1 && (m.graph_body_only || (st.use_graph && !st.trace_on))) {
      forward_graph(m, st, tokens[0], tail_rows, logits, argmax);
    } else {
      std::vector<int64_t> ids(tokens.begin(), tokens.end());
      forward_eager(m, st, ids, tail_rows, logits, argmax);
    }
    st.poisoned = false;
  });
}

}  // namespace tachyon_torch
