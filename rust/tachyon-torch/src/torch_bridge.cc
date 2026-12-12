// Qwen4 (qwen4_exp) text forward pass in ATen, over the MLX 4-bit checkpoint.
//
// Follows mlx_lm/models/qwen4_exp/{layers,model}.py op for op: activations in
// bf16, norms/rope/softplus/router/recurrence in f32 where the reference is.
// Single sequence (batch 1). QSA sparse attention is not ported: attention is
// dense at every length (the TACHYON_DENSE_LONG divergence past the budget).

#include "torch_bridge.h"
#include "tachyon-torch/src/ffi.rs.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Context.h>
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

#if defined(TACHYON_TORCH_TK)
#if !defined(TACHYON_TORCH_CUDA_GRAPH)
#error "the fused kernels need the graph build"
#endif
#include "tk.h"
#endif

#include <cmath>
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

// libtorch_cuda (libtorch_hip on ROCm) registers the GPU kernels when it
// loads. A link with --as-needed drops it (nothing references it directly), so
// load it here.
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
  if (d == "U32" || d == "I32") return at::kInt;  // bit pattern kept
  if (d == "I64" || d == "U64") return at::kLong;
  if (d == "U8") return at::kByte;
  if (d == "I8") return at::kChar;
  if (d == "BOOL") return at::kBool;
  fail("unsupported checkpoint dtype " + d);
}

// x * rsqrt(mean(x^2) + eps) in f32, rounded to the input dtype (mx.fast.rms_norm
// without a weight).
bool fused_norm_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("TACHYON_TORCH_FUSED_NORM");
    return v != nullptr && std::string(v) == "1";
  }();
  return on;
}

Tensor rms(const Tensor& x, double eps) {
  if (fused_norm_enabled()) {
    return at::rms_norm(x, {x.size(-1)}, std::nullopt, eps);
  }
  auto xf = x.to(at::kFloat);
  return (xf * at::rsqrt(xf.pow(2).mean(-1, true) + eps)).to(x.scalar_type());
}

// mx.fast.rms_norm(x, w): w * T(x * normalizer).
Tensor rms_w(const Tensor& x, const Tensor& w, double eps) {
  return rms(x, eps) * w;
}

// RMSNorm over `group`-wide slices, then the full-width weight.
Tensor rms_group(const Tensor& x, const Tensor& w, int64_t group, double eps) {
  auto shape = x.sizes().vec();
  auto g = x.reshape({-1, shape.back() / group, group});
  return rms(g, eps).reshape(shape) * w;
}

// MLX packs eight 4-bit values per uint32, value j at bits [4j, 4j+4).
Tensor unpack_nibbles(const Tensor& q) {
  std::vector<Tensor> parts;
  parts.reserve(8);
  for (int j = 0; j < 8; ++j) {
    parts.push_back(at::bitwise_and(at::bitwise_right_shift(q, 4 * j), 15));
  }
  return at::stack(parts, -1).reshape({q.size(0), q.size(1) * 8});
}

// Affine dequantize: q * scale + bias per group, in f32.
Tensor dequant(const Tensor& q, const Tensor& s, const Tensor& b, int64_t group) {
  const int64_t rows = q.size(0);
  const int64_t k = q.size(1) * 8;
  auto vals = unpack_nibbles(q).to(at::kFloat).view({rows, k / group, group});
  return (vals * s.to(at::kFloat).unsqueeze(-1) + b.to(at::kFloat).unsqueeze(-1))
      .view({rows, k});
}

uint64_t nbytes(const Tensor& t) {
  return t.defined() ? static_cast<uint64_t>(t.nbytes()) : 0;
}

/// A linear layer over an MLX 4-bit affine weight: torch's int4 pack where the
/// device and shape allow, else the dequantized bf16 matrix.
struct QLinear {
  int64_t n = 0;
  int64_t k = 0;
  int64_t npad = 0;
  int64_t group = 64;
  int mode = 0;  // 0 dense bf16 [n, k]; 1 int4 CPU pack; 2 int4 CUDA/MPS pack
  Tensor w;
  Tensor sz;

  bool defined() const {
    return w.defined();
  }

  uint64_t bytes() const {
    return nbytes(w) + nbytes(sz);
  }

  Tensor operator()(const Tensor& x) const {
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto x2 = x.reshape({-1, k}).contiguous();
    Tensor y;
    if (mode == 0) {
      y = at::matmul(x2, w.t());
    } else if (mode == 1) {
      y = at::_weight_int4pack_mm_for_cpu(x2, w, group, sz);
    } else {
      y = at::_weight_int4pack_mm(x2, w, group, sz);
    }
    if (npad != n) {
      y = y.narrow(1, 0, n);
    }
    return y.reshape(shape);
  }
};

/// Builds a QLinear from host tensors q [n, k/8] (int32 bits), scales and biases
/// [n, k/group] (bf16).
QLinear make_qlinear(
    const Tensor& q,
    const Tensor& s,
    const Tensor& b,
    int64_t group,
    const c10::Device& device,
    bool int4) {
  QLinear out;
  out.n = q.size(0);
  out.k = q.size(1) * 8;
  out.group = group;
  const bool packable = int4 && out.k % 128 == 0 &&
      (group == 32 || group == 64 || group == 128 || group == 256);
  if (!packable) {
    out.mode = 0;
    out.npad = out.n;
    out.w = dequant(q, s, b, group).to(at::kBFloat16).to(device);
    return out;
  }
  out.npad = (out.n + 15) / 16 * 16;
  Tensor qp = q.contiguous();
  Tensor sc = s.to(at::kFloat);
  // tinygemm dequantizes (q - 8) * scale + zero; MLX q * scale + bias.
  Tensor zero = b.to(at::kFloat) + 8.0 * sc;
  if (out.npad != out.n) {
    const int64_t extra = out.npad - out.n;
    qp = at::cat({qp, at::zeros({extra, qp.size(1)}, qp.options())}, 0);
    sc = at::cat({sc, at::zeros({extra, sc.size(1)}, sc.options())}, 0);
    zero = at::cat({zero, at::zeros({extra, zero.size(1)}, zero.options())}, 0);
  }
  out.sz = at::stack({sc.t(), zero.t()}, -1).to(at::kBFloat16).contiguous().to(device);
  if (device.is_cpu()) {
    out.mode = 1;
    out.w = at::_convert_weight_to_int4pack_for_cpu(unpack_nibbles(qp).contiguous(), 2);
  } else {
    out.mode = 2;
    // torch wants byte i = v[2i] << 4 | v[2i+1]; MLX's is v[2i] | v[2i+1] << 4.
    auto bytes = qp.view(at::kByte);
    auto swapped = at::bitwise_or(
        at::bitwise_left_shift(at::bitwise_and(bytes, 15), 4),
        at::bitwise_right_shift(bytes, 4));
    const int64_t tiles = device.is_cuda() ? 8 : 2;
    out.w = at::_convert_weight_to_int4pack(swapped.contiguous().to(device), tiles);
  }
  return out;
}

/// A 4-bit weight for the fused kernels (src/tk), in the checkpoint's MLX
/// layout: q [n, k/8] int32, sb [n, k/64] int32 with the bf16 scale in the
/// low half and the bf16 bias in the high half.
struct Q4 {
  Tensor q;
  Tensor sb;
};

struct GatedRes {
  Tensor norm;  // [hc * d] bf16
  QLinear down;
  QLinear up;
  bool combine = true;
  bool down_folded = false;  // `down` already carries the 1 / hc factor
  Q4 t_down;  // with the 1 / hc factor
  Q4 t_up;
};

struct HostTable {
  Tensor q;  // [rows, head_dim / 8] int32, borrowed from the checkpoint mapping
  Tensor s;
  Tensor b;
};

struct PleCfg {
  int64_t layer = 0;
  int64_t conv_kernel = 0;
  int64_t state_len = 0;
  int64_t ngram = 0;
  int64_t heads_per_ngram = 0;
  int64_t head_dim = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> mults;
  int64_t eos = 0;
};

struct PleW {
  PleCfg cfg;
  std::vector<HostTable> tables;
  QLinear key;
  QLinear value;
  Tensor norm_key;
  Tensor norm_query;
  Tensor norm_conv;
  Tensor conv;  // [C, K] f32
};

/// The routed experts of one projection stacked along dim 0 ([E, ...]): the
/// per-expert QLinear weights are views into it, and a decode step gathers
/// the chosen experts on the device instead of reading their ids back.
struct ExpertStack {
  Tensor w;
  Tensor sz;
};

struct Layer {
  bool full = false;
  // gated deltanet
  QLinear qkv, z, b, a, out;
  Tensor conv;  // [C, K] f32
  Tensor a_log;
  Tensor neg_a;  // -exp(A_log) as [1, n_v] f32
  Tensor dt_bias;
  Tensor gdn_norm;
  // attention
  QLinear q, k, v, o;
  Tensor q_norm;
  Tensor k_norm;
  // moe
  Tensor router;  // [E, d] f32
  std::vector<QLinear> gate, up, down;
  ExpertStack gate_st, up_st, down_st;
  QLinear sh_gate, sh_up, sh_down, sh_g;
  GatedRes attn_hc;
  GatedRes mlp_hc;
  std::optional<PleW> ple;
  // The fused kernels' weights (TACHYON_TORCH_TK=1). The routed experts live
  // only here then: gate/up/down and their stacks stay empty.
  Q4 t_in;   // deltanet qkv | z | b | a, or attention q | k | v
  Q4 t_out;  // deltanet out_proj or attention o_proj
  Tensor t_router;  // [E, d] bf16
  Q4 t_shg;  // shared expert gate, 1 row
  Q4 t_gate, t_up, t_down;  // routed experts stacked: [E * n, k / 8]
  Q4 t_sh_gate, t_sh_up, t_sh_down;
};

/// The multi-token-prediction head: one full decoder layer fed the main
/// model's streams of the previous position and the embedding of the token at
/// this one; its output goes through the main model's lm_head and drafts the
/// token after.
struct MtpHead {
  bool ok = false;
  Tensor norm_emb;  // [d]
  Tensor norm_hid;  // [hc * d]
  QLinear fc_emb;
  QLinear fc_hid;
  Layer layer;
  GatedRes mixer;
};

} // namespace

struct Model::Impl {
  // config
  int64_t d = 0, n_layers = 0, n_heads = 0, n_kv = 0, hd = 0, vocab = 0;
  int64_t n_experts = 0, top_k = 0, hc = 0, lowrank = 0;
  int64_t rope_dim = 0, n_k = 0, n_v = 0, dk = 0, dv = 0, conv_k = 0, group = 64;
  int64_t moe_ff = 0, shared_ff = 0;
  double eps = 1e-6, rope_theta = 1e7;
  bool gate_silu = false;
  bool int4 = true;
  int64_t gdn_chunk = 64;
  bool graph_ok = false;
  // The single-token decode runs the fused kernels (TACHYON_TORCH_TK=1).
  bool tk = false;
  std::vector<bool> full;
  std::vector<PleCfg> ple_cfg;
  c10::Device device{at::kCPU};

  std::unordered_map<std::string, Tensor> raw;
  bool finalized = false;

  Tensor embed_q, embed_s, embed_b;
  QLinear lm_head;
  Q4 t_lm_head;
  GatedRes mixer;
  std::vector<Layer> layers;
  MtpHead mtp;
  Tensor inv_freq;
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
  int64_t n_int4 = 0, n_dense = 0, unused = 0;

  const Tensor& take_raw(const std::string& name) {
    auto it = raw.find(name);
    if (it == raw.end()) {
      fail("checkpoint has no tensor " + name);
    }
    return it->second;
  }

  bool has(const std::string& name) const {
    return raw.count(name) != 0;
  }

  Tensor dev(const std::string& name, at::ScalarType dtype) {
    auto t = take_raw(name).to(dtype).to(device).contiguous();
    device_bytes += nbytes(t);
    return t;
  }

  QLinear linear(const std::string& prefix) {
    const auto& q = take_raw(prefix + ".weight");
    if (!has(prefix + ".scales")) {
      fail(prefix + ": expected a 4-bit quantized weight");
    }
    QLinear l = make_qlinear(
        q, take_raw(prefix + ".scales"), take_raw(prefix + ".biases"), group, device, int4);
    count(l);
    return l;
  }

  std::vector<QLinear> experts(const std::string& prefix, ExpertStack& stack) {
    const auto& q = take_raw(prefix + ".weight");
    const auto& s = take_raw(prefix + ".scales");
    const auto& b = take_raw(prefix + ".biases");
    std::vector<QLinear> out;
    out.reserve(q.size(0));
    for (int64_t e = 0; e < q.size(0); ++e) {
      out.push_back(make_qlinear(q.select(0, e), s.select(0, e), b.select(0, e), group, device, int4));
      count(out.back());
    }
    if (out.front().mode == 2) {
      std::vector<Tensor> ws, szs;
      for (const auto& l : out) {
        ws.push_back(l.w);
        szs.push_back(l.sz);
      }
      stack.w = at::stack(ws, 0);
      stack.sz = at::stack(szs, 0);
      ws.clear();
      szs.clear();
      for (size_t e = 0; e < out.size(); ++e) {
        out[e].w = stack.w.select(0, static_cast<int64_t>(e));
        out[e].sz = stack.sz.select(0, static_cast<int64_t>(e));
      }
    }
    return out;
  }

  void count(const QLinear& l) {
    device_bytes += l.bytes();
    (l.mode == 0 ? n_dense : n_int4) += 1;
  }

  /// The 4-bit weights `prefixes` stacked along the rows for the fused
  /// kernels (experts [E, n, k/8] become E * n rows), scales and biases times
  /// `fold` (a power of two, so exact).
  Q4 q4(const std::vector<std::string>& prefixes, float fold = 1.0f) {
    std::vector<Tensor> qs, sbs;
    int64_t k = -1;
    for (const auto& p : prefixes) {
      Tensor q = take_raw(p + ".weight");
      if (!has(p + ".scales")) {
        fail(p + ": expected a 4-bit quantized weight");
      }
      Tensor s = take_raw(p + ".scales");
      Tensor b = take_raw(p + ".biases");
      if (q.dim() == 3) {
        q = q.flatten(0, 1);
        s = s.flatten(0, 1);
        b = b.flatten(0, 1);
      }
      if (q.scalar_type() != at::kInt || s.scalar_type() != at::kBFloat16 ||
          b.scalar_type() != at::kBFloat16 || s.size(1) * 8 != q.size(1)) {
        fail(p + ": the fused kernels need int32 words and bf16 scales per 64 values");
      }
      if (k >= 0 && q.size(1) != k) {
        fail(p + ": rows of different widths stacked");
      }
      k = q.size(1);
      qs.push_back(q);
      sbs.push_back(pack_sb(s, b, fold));
    }
    Q4 out;
    out.q = (qs.size() == 1 ? qs[0] : at::cat(qs, 0)).contiguous().to(device);
    out.sb = (sbs.size() == 1 ? sbs[0] : at::cat(sbs, 0)).contiguous().to(device);
    device_bytes += nbytes(out.q) + nbytes(out.sb);
    return out;
  }

  /// scale | bias << 16 per group, both bf16 (times `fold`).
  static Tensor pack_sb(const Tensor& s, const Tensor& b, float fold) {
    auto sc = s.contiguous();
    auto bc = b.contiguous();
    auto out = at::empty(sc.sizes(), at::TensorOptions().dtype(at::kInt));
    const auto* ps = static_cast<const uint16_t*>(sc.data_ptr());
    const auto* pb = static_cast<const uint16_t*>(bc.data_ptr());
    auto* po = static_cast<uint32_t*>(out.data_ptr());
    auto scaled = [fold](uint16_t v) -> uint32_t {
      if (fold == 1.0f) {
        return v;
      }
      const c10::BFloat16 x(v, c10::BFloat16::from_bits());
      return c10::BFloat16(static_cast<float>(x) * fold).x;
    };
    const int64_t n = sc.numel();
    for (int64_t i = 0; i < n; ++i) {
      po[i] = scaled(ps[i]) | (scaled(pb[i]) << 16);
    }
    return out;
  }

  /// A dense checkpoint tensor as bf16 on the device; refuses values bf16
  /// cannot hold exactly.
  Tensor dev_bf16_exact(const std::string& name) {
    const auto& r = take_raw(name);
    auto b = r.to(at::kBFloat16);
    if (r.scalar_type() != at::kBFloat16 && !at::equal(b.to(r.scalar_type()), r)) {
      fail(name + ": the fused kernels need it exactly in bf16");
    }
    auto t = b.to(device).contiguous();
    device_bytes += nbytes(t);
    return t;
  }

  GatedRes gated(const std::string& prefix, bool combine) {
    GatedRes g;
    g.norm = dev(prefix + ".hc_norm.weight", at::kBFloat16);
    g.down = linear(prefix + ".input_mix_weight_down");
    g.up = linear(prefix + ".input_mix_weight_up");
    g.combine = combine;
    if (tk) {
      g.t_down = q4({prefix + ".input_mix_weight_down"}, 1.0f / static_cast<float>(hc));
      g.t_up = q4({prefix + ".input_mix_weight_up"});
    }
    if (hc > 0 && (hc & (hc - 1)) == 0) {
      const double f = 1.0 / static_cast<double>(hc);
      if (g.down.mode == 0) {
        g.down.w = g.down.w * f;
      } else {
        g.down.sz = g.down.sz * f;
      }
      g.down_folded = true;
    }
    const int64_t want = lowrank + (combine ? hc : 0);
    if (g.down.n != want) {
      fail(prefix + ".input_mix_weight_down has " + std::to_string(g.down.n) +
           " rows, expected " + std::to_string(want));
    }
    return g;
  }

  // conv1d weight [C, K, 1] (MLX layout) to [C, K] f32.
  Tensor conv_weight(const std::string& name) {
    auto w = take_raw(name);
    if (w.dim() != 3 || w.size(2) != 1) {
      fail(name + ": expected a depthwise [C, K, 1] weight");
    }
    auto t = w.select(2, 0).to(at::kFloat).to(device).contiguous();
    device_bytes += nbytes(t);
    return t;
  }

  void load_layer(Layer& L, const std::string& p, bool is_full) {
    L.full = is_full;
    if (L.full) {
      const std::string a = p + ".self_attn";
      L.q = linear(a + ".q_proj");
      L.k = linear(a + ".k_proj");
      L.v = linear(a + ".v_proj");
      L.o = linear(a + ".o_proj");
      L.q_norm = dev(a + ".q_norm.weight", at::kBFloat16);
      L.k_norm = dev(a + ".k_norm.weight", at::kBFloat16);
      if (tk) {
        L.t_in = q4({a + ".q_proj", a + ".k_proj", a + ".v_proj"});
        L.t_out = q4({a + ".o_proj"});
      }
    } else {
      const std::string a = p + ".linear_attn";
      L.qkv = linear(a + ".in_proj_qkv");
      L.z = linear(a + ".in_proj_z");
      L.b = linear(a + ".in_proj_b");
      L.a = linear(a + ".in_proj_a");
      L.out = linear(a + ".out_proj");
      L.conv = conv_weight(a + ".conv1d.weight");
      L.a_log = dev(a + ".A_log", at::kFloat);
      L.neg_a = -at::exp(L.a_log).unsqueeze(0);
      L.dt_bias = dev(a + ".dt_bias", at::kBFloat16);
      L.gdn_norm = dev(a + ".norm.weight", at::kBFloat16);
      if (tk) {
        L.t_in = q4({a + ".in_proj_qkv", a + ".in_proj_z", a + ".in_proj_b", a + ".in_proj_a"});
        L.t_out = q4({a + ".out_proj"});
      }
    }
    const std::string m = p + ".mlp";
    if (tk) {
      L.t_router = dev_bf16_exact(m + ".gate.weight");
      L.t_gate = q4({m + ".switch_mlp.gate_proj"});
      L.t_up = q4({m + ".switch_mlp.up_proj"});
      L.t_down = q4({m + ".switch_mlp.down_proj"});
      L.t_shg = q4({m + ".shared_expert_gate"});
      L.t_sh_gate = q4({m + ".shared_expert.gate_proj"});
      L.t_sh_up = q4({m + ".shared_expert.up_proj"});
      L.t_sh_down = q4({m + ".shared_expert.down_proj"});
    } else {
      L.router = dev(m + ".gate.weight", at::kFloat);
      L.gate = experts(m + ".switch_mlp.gate_proj", L.gate_st);
      L.up = experts(m + ".switch_mlp.up_proj", L.up_st);
      L.down = experts(m + ".switch_mlp.down_proj", L.down_st);
    }
    L.sh_gate = linear(m + ".shared_expert.gate_proj");
    L.sh_up = linear(m + ".shared_expert.up_proj");
    L.sh_down = linear(m + ".shared_expert.down_proj");
    L.sh_g = linear(m + ".shared_expert_gate");
    L.attn_hc = gated(p + ".attn_hyper_connection", true);
    L.mlp_hc = gated(p + ".mlp_hyper_connection", true);
  }

  void build() {
    if (n_heads % n_kv != 0 || n_v % n_k != 0) {
      fail("head counts do not divide");
    }
    embed_q = dev("model.embed_tokens.weight", at::kInt);
    embed_s = dev("model.embed_tokens.scales", at::kBFloat16);
    embed_b = dev("model.embed_tokens.biases", at::kBFloat16);
    lm_head = linear("lm_head");
    if (tk) {
      t_lm_head = q4({"lm_head"});
    }
    mixer = gated("model.hyper_connection_mixer", false);

    std::vector<double> freqs;
    const int64_t half = rope_dim / 2;
    for (int64_t i = 0; i < half; ++i) {
      freqs.push_back(std::pow(rope_theta, -2.0 * static_cast<double>(i) / rope_dim));
    }
    inv_freq = at::tensor(freqs, at::kDouble).to(at::kFloat).to(device);

    layers.resize(n_layers);
    for (int64_t i = 0; i < n_layers; ++i) {
      load_layer(layers[i], "model.layers." + std::to_string(i), full[i]);
    }

    for (const PleCfg& c : ple_cfg) {
      Layer& L = layers.at(c.layer);
      const std::string p = "model.layers." + std::to_string(c.layer) + ".ple";
      PleW w;
      w.cfg = c;
      const int64_t heads = (c.ngram - 1) * c.heads_per_ngram;
      for (int64_t h = 0; h < heads; ++h) {
        const std::string t = p + ".ple_embedding.ngram_embedding." + std::to_string(h);
        HostTable table{take_raw(t + ".weight"), take_raw(t + ".scales"), take_raw(t + ".biases")};
        if (table.q.size(0) != c.sizes.at(h)) {
          fail(t + ": " + std::to_string(table.q.size(0)) + " rows, the config gives " +
               std::to_string(c.sizes.at(h)));
        }
        host_bytes += nbytes(table.q) + nbytes(table.s) + nbytes(table.b);
        w.tables.push_back(table);
      }
      w.key = linear(p + ".key_proj");
      w.value = linear(p + ".value_proj");
      w.norm_key = dev(p + ".norm_key.weight", at::kBFloat16);
      w.norm_query = dev(p + ".norm_query.weight", at::kBFloat16);
      w.norm_conv = dev(p + ".norm_conv.weight", at::kBFloat16);
      w.conv = conv_weight(p + ".conv1d.weight");
      L.ple = std::move(w);
    }

    if (has("mtp.fc_embedding.weight")) {
      mtp.norm_emb = dev("mtp.pre_fc_norm_embedding.weight", at::kBFloat16);
      mtp.norm_hid = dev("mtp.pre_fc_norm_hidden.weight", at::kBFloat16);
      mtp.fc_emb = linear("mtp.fc_embedding");
      mtp.fc_hid = linear("mtp.fc_hidden");
      load_layer(mtp.layer, "mtp.layer", true);
      mtp.mixer = gated("mtp.hyper_connection_mixer", false);
      mtp.ok = true;
    }
  }
};

namespace {

struct LayerState {
  // attention
  Tensor k, v;  // [n_kv, cap, hd]
  int64_t cap = 0;
  // deltanet
  Tensor conv;  // [K - 1, C] bf16
  Tensor rec;   // [n_v, dv, dk] f32
  // ple
  Tensor ple_conv;  // [state_len, hc * d] bf16
  std::vector<int64_t> ple_prev;
};

/// One captured single-token decode step. Every tensor the step reads or
/// writes outside the model has a fixed address, so replaying the graph is
/// the same step with the new token and position copied into `ctl` (and the
/// PLE rows into `ple`).
struct GraphRun {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
  std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
  bool warmed = false;
  bool captured = false;
  int64_t cap = 0;
  std::vector<const void*> kv_ptrs;
  Tensor ctl;     // [2] long: token, position
  Tensor ple;     // flat bf16, one row per PLE site
  Tensor logits;  // [vocab] f32
  Tensor argmax;  // 0-dim long
};

/// One captured verify step over K consecutive tokens (speculative decoding):
/// the pending token plus K - 1 drafts go through the model in one pass, the
/// longest prefix of drafts the model agrees with is accepted, and the
/// recurrent state is rolled back to just after the last accepted token, all
/// on the device. The host reads `out` once.
struct SpecRun {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
  std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
  int64_t k = 0;
  bool warmed = false;
  bool captured = false;
  int64_t cap = 0;
  int64_t head_cap = 0;
  std::vector<const void*> kv_ptrs;
  Tensor toks;  // [K] long: the pending token, then the drafts
  Tensor pos;   // [1] long: the position of the pending token
  Tensor ple;   // flat bf16, K rows per PLE site
  Tensor out;   // [1 + K (+ K - 1)] long: accepted drafts, each row's greedy token, the next drafts
};

/// What a deltanet layer needs to rewind to the state after any of the K rows.
struct GdnTrace {
  Tensor rec;   // [K, n_v, dv, dk] f32: the recurrent state after each row
  Tensor conv;  // [conv_k - 1 + K, C] bf16: the conv input rows
};

} // namespace

struct State::Impl {
  // The model this state belongs to; it outlives the state (Rust keeps both).
  const Model::Impl* model = nullptr;
  std::vector<LayerState> layers;
  std::unique_ptr<GraphRun> graph;
  std::unordered_map<int64_t, std::unique_ptr<SpecRun>> spec;
  LayerState head;  // the MTP head layer's attention cache
  // Positions the head's cache is valid for (-1: not prepared by spec_prefill).
  int64_t head_len = -1;
  int64_t len = 0;
  // Set while a forward runs: an error mid-way leaves the caches inconsistent.
  bool poisoned = false;

  void reset(const Model::Impl& m) {
    model = &m;
    graph.reset();
    spec.clear();
    head = LayerState{};
    head_len = -1;
    layers.assign(m.n_layers, LayerState{});
#if defined(TACHYON_TORCH_CUDA_GRAPH)
    // The private pools of the graphs just dropped are only given back to the
    // driver here: without it every new sequence's captures pile up.
    if (m.device.is_cuda()) {
      c10::cuda::CUDACachingAllocator::emptyCache();
    }
#endif
    len = 0;
    poisoned = false;
    auto bf = at::TensorOptions().dtype(at::kBFloat16).device(m.device);
    auto f32 = at::TensorOptions().dtype(at::kFloat).device(m.device);
    for (int64_t i = 0; i < m.n_layers; ++i) {
      const Layer& L = m.layers[i];
      LayerState& s = layers[i];
      if (!L.full) {
        s.conv = at::zeros({m.conv_k - 1, L.conv.size(0)}, bf);
        s.rec = at::zeros({m.n_v, m.dv, m.dk}, f32);
      }
      if (L.ple) {
        const PleCfg& c = L.ple->cfg;
        s.ple_conv = at::zeros({c.state_len, m.hc * m.d}, bf);
        s.ple_prev.assign(c.ngram - 1, c.eos);
      }
    }
  }
};

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;
Model::Impl& Model::impl() {
  return *impl_;
}
const Model::Impl& Model::impl() const {
  return *impl_;
}

State::State(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
State::~State() = default;
State::Impl& State::impl() {
  return *impl_;
}
const State::Impl& State::impl() const {
  return *impl_;
}

namespace {

using MI = Model::Impl;

// Depthwise causal conv over [L, C] input with weight [C, K]: S rows of output,
// accumulated in f32.
Tensor depthwise(const Tensor& in, const Tensor& w, int64_t dilation, int64_t rows) {
  auto inf = in.to(at::kFloat);
  Tensor acc;
  for (int64_t j = 0; j < w.size(1); ++j) {
    auto term = inf.narrow(0, j * dilation, rows) * w.select(1, j);
    acc = j == 0 ? term : acc + term;
  }
  return acc;
}

std::pair<Tensor, Tensor> gated_residual(const MI& m, const GatedRes& g, const Tensor& hyper) {
  const int64_t S = hyper.size(0);
  auto normed = rms_group(hyper, g.norm, m.d, m.eps);
  auto down = g.down(normed);
  auto low = down.narrow(-1, 0, m.lowrank);
  if (!g.down_folded) {
    low = low / m.hc;
  }
  auto w = at::silu(low);
  w = at::sigmoid(g.up(w)).view({S, m.hc, m.d});
  auto mixed = (w * normed.view({S, m.hc, m.d})).mean(1);
  Tensor inject;
  if (g.combine) {
    auto comb = down.narrow(-1, m.lowrank, m.hc);
    if (!g.down_folded) {
      comb = comb / m.hc;
    }
    inject = 2 * at::sigmoid(comb);
  }
  return {mixed, inject};
}

Tensor inject_add(const MI& m, const Tensor& hyper, const Tensor& x, const Tensor& inject) {
  const int64_t S = hyper.size(0);
  return hyper + (x.unsqueeze(1) * inject.unsqueeze(2)).reshape({S, m.hc * m.d});
}

Tensor rope_apply(const MI& m, const Tensor& x, const Tensor& pos) {
  // x [H, S, hd], pos [S] f32; non-traditional RoPE on the first rope_dim lanes.
  const int64_t half = m.rope_dim / 2;
  auto ang = pos.unsqueeze(1) * m.inv_freq.unsqueeze(0);
  auto c = ang.cos();
  auto s = ang.sin();
  auto xr = x.narrow(-1, 0, m.rope_dim).to(at::kFloat);
  auto x1 = xr.narrow(-1, 0, half);
  auto x2 = xr.narrow(-1, half, half);
  auto o = at::cat({x1 * c - x2 * s, x1 * s + x2 * c}, -1).to(x.scalar_type());
  if (m.rope_dim == m.hd) {
    return o;
  }
  return at::cat({o, x.narrow(-1, m.rope_dim, m.hd - m.rope_dim)}, -1);
}

Tensor rope(const MI& m, const Tensor& x, int64_t offset) {
  const int64_t S = x.size(1);
  auto pos = at::arange(offset, offset + S, at::TensorOptions().dtype(at::kFloat).device(m.device));
  return rope_apply(m, x, pos);
}

void kv_reserve(
    const MI& m, LayerState& st, int64_t len, int64_t S, const c10::TensorOptions& opts) {
  const int64_t need = len + S;
  if (need > st.cap) {
    int64_t cap = std::max<int64_t>(need, st.cap * 2);
    cap = (std::max<int64_t>(cap, 256) + 255) / 256 * 256;
    // Zeroed: the graph decode attends over the whole cache under a mask, and
    // masked-out rows must not be NaN garbage.
    auto nk = at::zeros({m.n_kv, cap, m.hd}, opts);
    auto nv = at::zeros({m.n_kv, cap, m.hd}, opts);
    if (len > 0) {
      nk.narrow(1, 0, len).copy_(st.k.narrow(1, 0, len));
      nv.narrow(1, 0, len).copy_(st.v.narrow(1, 0, len));
    }
    st.k = nk;
    st.v = nv;
    st.cap = cap;
  }
}

void kv_append(const MI& m, LayerState& st, const Tensor& k, const Tensor& v, int64_t len) {
  const int64_t S = k.size(1);
  kv_reserve(m, st, len, S, k.options());
  st.k.narrow(1, len, S).copy_(k);
  st.v.narrow(1, len, S).copy_(v);
}

Tensor attention(const MI& m, const Layer& L, LayerState& st, const Tensor& x, int64_t offset) {
  const int64_t S = x.size(0);
  const int64_t H = m.n_heads;
  auto qg = L.q(x).view({S, H, 2 * m.hd});
  auto q = qg.narrow(-1, 0, m.hd);
  auto gate = qg.narrow(-1, m.hd, m.hd).reshape({S, H * m.hd});
  q = rms_w(q, L.q_norm, m.eps).transpose(0, 1);
  auto k = rms_w(L.k(x).view({S, m.n_kv, m.hd}), L.k_norm, m.eps).transpose(0, 1);
  auto v = L.v(x).view({S, m.n_kv, m.hd}).transpose(0, 1);
  q = rope(m, q, offset);
  k = rope(m, k, offset);
  kv_append(m, st, k, v, offset);

  const int64_t T = offset + S;
  auto Q = q.unsqueeze(0);
  auto K = st.k.narrow(1, 0, T).unsqueeze(0);
  auto V = st.v.narrow(1, 0, T).unsqueeze(0);
  std::optional<Tensor> mask;
  bool causal = false;
  if (S > 1) {
    if (offset == 0) {
      causal = true;
    } else {
      auto opts = at::TensorOptions().dtype(at::kLong).device(m.device);
      auto qi = at::arange(S, opts).unsqueeze(1) + offset;
      auto kj = at::arange(T, opts).unsqueeze(0);
      mask = kj <= qi;
    }
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(m.hd));
  const bool gqa = m.n_kv != H;
  Tensor out;
  if (gqa && m.device.is_mps()) {
    const int64_t g = H / m.n_kv;
    out = at::scaled_dot_product_attention(
        Q, K.repeat_interleave(g, 1), V.repeat_interleave(g, 1), mask, 0.0, causal, scale, false);
  } else {
    out = at::scaled_dot_product_attention(Q, K, V, mask, 0.0, causal, scale, gqa);
  }
  out = out.squeeze(0).transpose(0, 1).reshape({S, H * m.hd});
  return L.o(out * at::sigmoid(gate));
}

/// Extends shorter than this run the token-by-token recurrence.
constexpr int64_t kMinChunkedTokens = 8;

/// The gated delta rule over S tokens in chunks of C (the WY form of
/// fla's chunk_gated_delta_rule / transformers' torch_chunk_gated_delta_rule),
/// all in f32. Same recurrence as the loop in gdn(): per head, with the state
/// St = s^T [dk, dv], St <- g St (I - b k k^T) + b k v^T and y = St^T q.
/// Within a chunk the intra-chunk dependencies are one triangular solve;
/// across chunks the state is carried as in the recurrence, so the sequential
/// work is S / C steps instead of S.
///   s     [H, dv, dk]  recurrent state, updated in place
///   q, k  [S, H, dk];  v [S, H, dv];  beta, lg (log decay) [S, H]
/// Returns y [S, H, dv].
Tensor gdn_chunked(
    Tensor& s,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& beta,
    const Tensor& lg,
    int64_t C) {
  const int64_t S = q.size(0), H = q.size(1), dk = q.size(2), dv = v.size(2);
  const int64_t N = (S + C - 1) / C, pad = N * C - S;
  // [S, H, ...] -> [H, N, C, ...]; padded tokens have k = v = beta = 0 and
  // log decay 0, so they leave the state untouched.
  auto chunks = [&](const Tensor& t) {
    auto x = t.transpose(0, 1);
    if (pad > 0) {
      std::vector<int64_t> p(2 * (x.dim() - 1), 0);
      p.back() = pad;  // the last pair pads dim 1 at its end
      x = at::constant_pad_nd(x, p, 0);
    }
    std::vector<int64_t> shape{H, N, C};
    for (int64_t d = 2; d < x.dim(); ++d) {
      shape.push_back(x.size(d));
    }
    return x.contiguous().view(shape);
  };
  auto qc = chunks(q), kc = chunks(k), vc = chunks(v);
  auto bc = chunks(beta), gc = chunks(lg);
  auto G = gc.cumsum(-1);  // [H, N, C] cumulative log decay
  // decay[i, j] = exp(G_i - G_j) for j <= i, else 0 (tril before exp: no inf).
  auto decay = (G.unsqueeze(-1) - G.unsqueeze(-2)).tril().exp().tril();
  auto kb = kc * bc.unsqueeze(-1);
  auto vb = vc * bc.unsqueeze(-1);
  auto eye = at::eye(C, q.options());
  auto a = (at::matmul(kb, kc.transpose(-1, -2)) * decay).tril(-1);
  auto T = at::linalg_solve_triangular(eye + a, eye.expand_as(a), /*upper=*/false,
                                       /*left=*/true, /*unitriangular=*/true);
  auto u = at::matmul(T, vb);                                // [H, N, C, dv]
  auto w = at::matmul(T, kb * G.exp().unsqueeze(-1));        // [H, N, C, dk]
  auto qk = (at::matmul(qc, kc.transpose(-1, -2)) * decay);  // lower incl. diagonal
  auto qg = qc * G.exp().unsqueeze(-1);
  auto St = s.transpose(-1, -2).contiguous();  // [H, dk, dv]
  std::vector<Tensor> outs;
  outs.reserve(N);
  for (int64_t n = 0; n < N; ++n) {
    auto vnew = u.select(1, n) - at::matmul(w.select(1, n), St);  // [H, C, dv]
    outs.push_back(at::matmul(qg.select(1, n), St) + at::matmul(qk.select(1, n), vnew));
    auto Gn = G.select(1, n);          // [H, C]
    auto last = Gn.narrow(-1, C - 1, 1);  // [H, 1]
    auto kd = kc.select(1, n) * (last - Gn).exp().unsqueeze(-1);
    St = St * last.exp().unsqueeze(-1) + at::matmul(kd.transpose(-1, -2), vnew);
  }
  s.copy_(St.transpose(-1, -2));
  auto y = at::stack(outs, 1).view({H, N * C, dv}).narrow(1, 0, S);
  return y.transpose(0, 1).contiguous();  // [S, H, dv]
}

Tensor gdn(const MI& m, const Layer& L, LayerState& st, const Tensor& x, GdnTrace* tr = nullptr) {
  const int64_t S = x.size(0);
  const int64_t key_dim = m.n_k * m.dk;
  const int64_t value_dim = m.n_v * m.dv;
  auto mixed = L.qkv(x);
  auto z = L.z(x).view({S, m.n_v, m.dv});
  auto b = L.b(x);
  auto a = L.a(x);

  auto conv_in = at::cat({st.conv, mixed}, 0);
  if (tr != nullptr) {
    tr->conv = conv_in;
  }
  st.conv.copy_(conv_in.narrow(0, S, m.conv_k - 1));
  auto co = at::silu(depthwise(conv_in, L.conv, 1, S).to(at::kBFloat16));

  auto q = co.narrow(-1, 0, key_dim).reshape({S, m.n_k, m.dk});
  auto k = co.narrow(-1, key_dim, key_dim).reshape({S, m.n_k, m.dk});
  auto v = co.narrow(-1, 2 * key_dim, value_dim).reshape({S, m.n_v, m.dv});

  // normalize_qk: the reference l2norm eps folded into rms_norm's mean.
  const double inv = 1.0 / std::sqrt(static_cast<double>(m.dk));
  const double rms_eps = 1e-6 * inv * inv;
  q = rms(q, rms_eps) * (inv * inv);
  k = rms(k, rms_eps) * inv;

  auto beta = at::sigmoid(b).to(at::kFloat);
  // softplus in bf16 (MLX logaddexp on a bf16 array), then f32.
  auto sp = at::softplus((a + L.dt_bias).to(at::kFloat)).to(at::kBFloat16).to(at::kFloat);
  auto lg = L.neg_a * sp;  // log decay [S, n_v]
  auto g = at::exp(lg);

  const int64_t rep = m.n_v / m.n_k;
  auto qf = q.repeat_interleave(rep, 1).to(at::kFloat);
  auto kf = k.repeat_interleave(rep, 1).to(at::kFloat);
  auto vf = v.to(at::kFloat);

  Tensor& s = st.rec;
  Tensor y;
  if (tr != nullptr && m.gdn_chunk > 0 && S >= kMinChunkedTokens) {
    fail("a traced deltanet pass runs the token recurrence (fewer than 8 rows)");
  }
  if (tr != nullptr) {
    tr->rec = at::empty({S, m.n_v, m.dv, m.dk}, s.options());
  }
  if (m.gdn_chunk > 0 && S >= kMinChunkedTokens) {
    y = gdn_chunked(s, qf, kf, vf, beta, lg, m.gdn_chunk).to(at::kBFloat16);
  } else {
    std::vector<Tensor> ys;
    ys.reserve(S);
    for (int64_t t = 0; t < S; ++t) {
      s.mul_(g[t].view({m.n_v, 1, 1}));
      auto kt = kf[t];
      auto kv_mem = at::bmm(s, kt.unsqueeze(-1)).squeeze(-1);
      auto delta = (vf[t] - kv_mem) * beta[t].unsqueeze(-1);
      s.add_(delta.unsqueeze(-1) * kt.unsqueeze(1));
      if (tr != nullptr) {
        tr->rec.select(0, t).copy_(s);
      }
      ys.push_back(at::bmm(s, qf[t].unsqueeze(-1)).squeeze(-1));
    }
    y = at::stack(ys, 0).to(at::kBFloat16);  // [S, n_v, dv]
  }

  auto o = rms_w(y, L.gdn_norm, m.eps);
  auto act = m.gate_silu ? at::silu(z.to(at::kFloat)) : at::sigmoid(z.to(at::kFloat));
  o = (o.to(at::kFloat) * act).to(at::kBFloat16);
  return L.out(o.reshape({S, value_dim}));
}

// The chosen experts' projections as one linear over their concatenated rows:
// y = x @ [W_e0; W_e1; ...]^T, [rows(x), n_experts * n]. The int4 pack tiles
// eight output rows, so stacking experts along the pack's first dim stacks
// their outputs. Needs unpadded experts (n == npad).
Tensor gathered_linear(
    const ExpertStack& st, const QLinear& proto, const Tensor& id, const Tensor& x) {
  QLinear q;
  const int64_t e = id.size(0);
  q.n = proto.n * e;
  q.npad = proto.npad * e;
  q.k = proto.k;
  q.group = proto.group;
  q.mode = proto.mode;
  q.w = st.w.index_select(0, id).flatten(0, 1);
  auto z = st.sz.index_select(0, id);
  q.sz = z.permute({1, 0, 2, 3}).reshape({z.size(1), -1, 2});
  return q(x);
}

Tensor expert(const Layer& L, int64_t e, const Tensor& x) {
  return L.down[e](at::silu(L.gate[e](x)) * L.up[e](x));
}

/// `TACHYON_TORCH_MOE_GATHER=1` makes the eager decode pick the experts on the
/// device instead of reading their ids back to the host. The graph decode
/// always does.
bool moe_gather_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("TACHYON_TORCH_MOE_GATHER");
    return v != nullptr && std::string(v) == "1";
  }();
  return on;
}

Tensor moe_fused(const MI& m, const Layer& L, const Tensor& x);

Tensor moe(const MI& m, const Layer& L, const Tensor& x, bool force_gather = false) {
  if (m.tk) {
    return moe_fused(m, L, x);
  }
  const int64_t S = x.size(0);
  const int64_t k = m.top_k;
  auto logits = at::matmul(x.to(at::kFloat), L.router.t());
  auto top = logits.topk(k, -1);
  auto w = at::softmax(std::get<0>(top), -1);
  if (S == 1 && L.gate_st.w.defined() && (force_gather || moe_gather_enabled())) {
    auto id = std::get<1>(top).reshape({-1});
    const int64_t d_out = L.down.front().n;
    auto g = gathered_linear(L.gate_st, L.gate.front(), id, x);
    auto u = gathered_linear(L.up_st, L.up.front(), id, x);
    auto a = (at::silu(g.view({k, -1})) * u.view({k, -1}));
    auto all = gathered_linear(L.down_st, L.down.front(), id, a).view({k, k, d_out});
    auto mine = all.diagonal(0, 0, 1).transpose(0, 1);
    auto out = (mine.to(at::kFloat) * w.view({k, 1})).sum(0, true).to(at::kBFloat16);
    auto shared = L.sh_down(at::silu(L.sh_gate(x)) * L.sh_up(x));
    return out + at::sigmoid(L.sh_g(x)) * shared;
  }
  auto acc = at::zeros({S, m.d}, x.options().dtype(at::kFloat));
  if (S == 1) {
    auto idx = std::get<1>(top).to(at::kCPU).contiguous();
    const int64_t* ip = idx.data_ptr<int64_t>();
    for (int64_t j = 0; j < k; ++j) {
      acc.add_(expert(L, ip[j], x).to(at::kFloat) * w.narrow(1, j, 1));
    }
  } else {
    // Sort the (token, expert) pairs by expert on the device; only the
    // per-expert counts come back to the host (one sync per layer).
    auto flat_e = std::get<1>(top).reshape({-1});
    auto order = at::argsort(flat_e, true);
    auto counts = at::zeros({m.n_experts}, flat_e.options())
                      .scatter_add_(0, flat_e, at::ones_like(flat_e))
                      .to(at::kCPU)
                      .contiguous();
    const int64_t* cp = counts.data_ptr<int64_t>();
    auto xs = x.index_select(0, at::floor_divide(order, k));
    auto ws = w.reshape({-1}).index_select(0, order);
    std::vector<Tensor> ys;
    int64_t at_ = 0;
    for (int64_t e = 0; e < m.n_experts; ++e) {
      if (cp[e] == 0) {
        continue;
      }
      ys.push_back(expert(L, e, xs.narrow(0, at_, cp[e])));
      at_ += cp[e];
    }
    auto y = at::cat(ys, 0).to(at::kFloat) * ws.unsqueeze(1);
    // Back to (token, ascending expert) order and sum the k terms one after
    // the other: a fixed accumulation order, so the result is reproducible.
    auto pair = at::arange(S * k, flat_e.options());
    auto by_token = at::argsort(flat_e + at::floor_divide(pair, k) * m.n_experts);
    auto per_token = y.index_select(0, at::argsort(order).index_select(0, by_token)).view({S, k, -1});
    acc = per_token.select(1, 0).clone();
    for (int64_t j = 1; j < k; ++j) {
      acc.add_(per_token.select(1, j));
    }
  }
  auto out = acc.to(at::kBFloat16);
  auto shared = L.sh_down(at::silu(L.sh_gate(x)) * L.sh_up(x));
  return out + at::sigmoid(L.sh_g(x)) * shared;
}

int64_t ple_row_width(const PleW& p) {
  return (p.cfg.ngram - 1) * p.cfg.heads_per_ngram * p.cfg.head_dim;
}

// The host half of a PLE site: the n-gram table rows of the new tokens,
// dequantized, [S, ple_row_width] bf16 on the CPU. Advances the token history.
// One affine group value as ATen's dequant computes it: q * scale and + bias
// as separate f32 operations (no fused multiply-add), then bf16.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline c10::BFloat16 ple_value(uint32_t q, float scale, float bias) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float prod = static_cast<float>(q) * scale;
  return c10::BFloat16(prod + bias);
}

template <typename T>
bool ple_scalar(const Tensor& t, int64_t i, float& out) {
  if (t.scalar_type() != c10::CppTypeToScalarType<T>::value) {
    return false;
  }
  out = static_cast<float>(t.data_ptr<T>()[i]);
  return true;
}

// The rows of the host PLE tables (`rows[head][t]`) dequantized into
// [S, width] bf16 with plain loops: a decode token needs a few thousand values,
// and the ATen route spends about a millisecond in op dispatch on them.
// Undefined when a table is not the CPU layout these loops read.
Tensor ple_rows_direct(const PleW& p, const std::vector<std::vector<int64_t>>& rows, int64_t S, int64_t group) {
  int64_t width = 0;
  for (const HostTable& tab : p.tables) {
    const bool ok = tab.q.dim() == 2 && tab.s.dim() == 2 && tab.b.sizes() == tab.s.sizes() &&
                    tab.s.size(0) == tab.q.size(0) && tab.s.device().is_cpu() && tab.b.device().is_cpu() &&
                    tab.q.device().is_cpu() && tab.q.scalar_type() == at::kInt && tab.q.is_contiguous() &&
                    tab.s.is_contiguous() && tab.b.is_contiguous() && tab.s.scalar_type() == tab.b.scalar_type() &&
                    (tab.s.scalar_type() == at::kBFloat16 || tab.s.scalar_type() == at::kHalf ||
                     tab.s.scalar_type() == at::kFloat) &&
                    tab.s.size(1) * group == tab.q.size(1) * 8;
    if (!ok) {
      return Tensor();
    }
    width += tab.q.size(1) * 8;
  }
  for (size_t h = 0; h < p.tables.size(); ++h) {
    for (int64_t t = 0; t < S; ++t) {
      if (rows[h][t] < 0 || rows[h][t] >= p.tables[h].q.size(0)) {
        return Tensor();
      }
    }
  }
  auto out = at::empty({S, width}, at::TensorOptions().dtype(at::kBFloat16));
  auto* o = out.data_ptr<c10::BFloat16>();
  int64_t col = 0;
  for (size_t h = 0; h < p.tables.size(); ++h) {
    const HostTable& tab = p.tables[h];
    const int64_t words = tab.q.size(1);
    const int64_t groups = tab.s.size(1);
    const auto* q = tab.q.data_ptr<int32_t>();
    for (int64_t t = 0; t < S; ++t) {
      const int64_t r = rows[h][t];
      c10::BFloat16* dst = o + t * width + col;
      for (int64_t gi = 0; gi < groups; ++gi) {
        float sc = 0.0f, bi = 0.0f;
        const int64_t at_ = r * groups + gi;
        if (!(ple_scalar<c10::BFloat16>(tab.s, at_, sc) || ple_scalar<c10::Half>(tab.s, at_, sc) ||
              ple_scalar<float>(tab.s, at_, sc)) ||
            !(ple_scalar<c10::BFloat16>(tab.b, at_, bi) || ple_scalar<c10::Half>(tab.b, at_, bi) ||
              ple_scalar<float>(tab.b, at_, bi))) {
          return Tensor();
        }
        for (int64_t j = 0; j < group; ++j) {
          const int64_t e = gi * group + j;
          const auto w = static_cast<uint32_t>(q[r * words + e / 8]);
          dst[e] = ple_value((w >> (4 * (e % 8))) & 15u, sc, bi);
        }
      }
    }
    col += words * 8;
  }
  return out;
}

Tensor ple_host_rows(
    const MI& m,
    const PleW& p,
    LayerState& st,
    const std::vector<int64_t>& ids,
    bool commit = true) {
  const PleCfg& c = p.cfg;
  const int64_t n = c.ngram;
  const int64_t S = static_cast<int64_t>(ids.size());
  const int64_t heads = (n - 1) * c.heads_per_ngram;

  std::vector<int64_t> hist = st.ple_prev;
  hist.insert(hist.end(), ids.begin(), ids.end());
  // tokens[s][t]: x[t - s] for the new positions; older than an EOS reads EOS.
  std::vector<std::vector<int64_t>> toks(n, std::vector<int64_t>(S));
  for (int64_t t = 0; t < S; ++t) {
    toks[0][t] = hist[n - 1 + t];
    toks[1][t] = hist[n - 2 + t];
  }
  for (int64_t s = 2; s < n; ++s) {
    for (int64_t t = 0; t < S; ++t) {
      toks[s][t] = toks[s - 1][t] == c.eos ? c.eos : hist[n - 1 - s + t];
    }
  }
  std::vector<std::vector<int64_t>> rows(heads, std::vector<int64_t>(S));
  for (int64_t t = 0; t < S; ++t) {
    int64_t mixed = toks[0][t] * c.mults[0];
    for (int64_t s = 1; s < n; ++s) {
      mixed ^= toks[s][t] * c.mults[s];
      for (int64_t h = 0; h < c.heads_per_ngram; ++h) {
        const int64_t head = (s - 1) * c.heads_per_ngram + h;
        rows[head][t] = mixed % c.sizes[head];
      }
    }
  }
  if (auto fast = ple_rows_direct(p, rows, S, m.group); fast.defined()) {
    if (commit) {
      st.ple_prev.assign(hist.end() - (n - 1), hist.end());
    }
    return fast;
  }
  std::vector<Tensor> parts;
  parts.reserve(heads);
  for (int64_t h = 0; h < heads; ++h) {
    auto r = at::tensor(rows[h], at::kLong);
    const HostTable& tab = p.tables[h];
    parts.push_back(dequant(
                        tab.q.index_select(0, r),
                        tab.s.index_select(0, r),
                        tab.b.index_select(0, r),
                        m.group)
                        .to(at::kBFloat16));
  }
  auto emb = at::cat(parts, -1);
  if (commit) {
    st.ple_prev.assign(hist.end() - (n - 1), hist.end());
  }
  return emb;
}

// Moves a site's token history past `ids` (what ple_host_rows does with commit).
void ple_advance(const PleW& p, LayerState& st, const std::vector<int64_t>& ids) {
  const int64_t n = p.cfg.ngram;
  std::vector<int64_t> hist = st.ple_prev;
  hist.insert(hist.end(), ids.begin(), ids.end());
  st.ple_prev.assign(hist.end() - (n - 1), hist.end());
}

// The device half: `emb` [S, ple_row_width] on the device.
Tensor ple_device(
    const MI& m,
    const PleW& p,
    LayerState& st,
    const Tensor& hidden,
    const Tensor& emb,
    Tensor* full_out = nullptr) {
  const PleCfg& c = p.cfg;
  const int64_t n = c.ngram;
  const int64_t S = emb.size(0);

  auto key = rms_group(p.key(emb), p.norm_key, m.d, m.eps).view({S, m.hc, m.d});
  auto value = p.value(emb);
  auto query = rms_group(hidden, p.norm_query, m.d, m.eps).view({S, m.hc, m.d});
  auto gate = (key * query).sum(-1, true) / std::sqrt(static_cast<double>(m.d));
  gate = at::sqrt(at::clamp_min(gate.abs(), 1e-6)) * gate.sign();
  auto gated = (at::sigmoid(gate) * value.unsqueeze(1)).reshape({S, m.hc * m.d});

  auto full = at::cat({st.ple_conv, rms_group(gated, p.norm_conv, m.d, m.eps)}, 0);
  if (full_out != nullptr) {
    *full_out = full;
  }
  st.ple_conv.copy_(full.narrow(0, full.size(0) - c.state_len, c.state_len));
  auto conv = depthwise(full, p.conv, n, S).to(at::kBFloat16);
  return gated + at::silu(conv);
}

Tensor ple_forward(
    const MI& m,
    const PleW& p,
    LayerState& st,
    const Tensor& hidden,
    const std::vector<int64_t>& ids) {
  return ple_device(m, p, st, hidden, ple_host_rows(m, p, st, ids).to(m.device));
}

// Single-token attention with a position that lives on the device: the new
// K/V row is written at `pos` and the whole preallocated cache is attended
// with `bias` ([1, 1, cap] f32, 0 or -inf), so no shape depends on the
// position. The grouped heads share one K/V head through a batched matmul
// (no expanded copy), scores and softmax in f32.
Tensor attention_pos(
    const MI& m,
    const Layer& L,
    LayerState& st,
    const Tensor& x,
    const Tensor& pos,
    const Tensor& pos_f,
    const Tensor& bias) {
  const int64_t H = m.n_heads;
  auto qg = L.q(x).view({1, H, 2 * m.hd});
  auto q = qg.narrow(-1, 0, m.hd);
  auto gate = qg.narrow(-1, m.hd, m.hd).reshape({1, H * m.hd});
  q = rms_w(q, L.q_norm, m.eps).transpose(0, 1);
  auto k = rms_w(L.k(x).view({1, m.n_kv, m.hd}), L.k_norm, m.eps).transpose(0, 1);
  auto v = L.v(x).view({1, m.n_kv, m.hd}).transpose(0, 1);
  q = rope_apply(m, q, pos_f);
  k = rope_apply(m, k, pos_f);
  st.k.index_copy_(1, pos, k.contiguous());
  st.v.index_copy_(1, pos, v.contiguous());
  const double scale = 1.0 / std::sqrt(static_cast<double>(m.hd));
  auto qh = q.reshape({m.n_kv, H / m.n_kv, m.hd});
  auto scores = at::bmm(qh, st.k.transpose(1, 2)).to(at::kFloat) * scale + bias;
  auto probs = at::softmax(scores, -1).to(at::kBFloat16);
  auto out = at::bmm(probs, st.v).reshape({1, H * m.hd});
  return L.o(out * at::sigmoid(gate));
}

// The whole one-token forward as device ops only: token and position come
// from g.ctl, the PLE rows from g.ple; the result lands in g.logits/g.argmax.
void graph_body(const MI& m, State::Impl& st, GraphRun& g) {
  auto ids_t = g.ctl.narrow(0, 0, 1);
  auto pos = g.ctl.narrow(0, 1, 1);
  auto pos_f = pos.to(at::kFloat);
  auto bias = at::zeros({g.cap}, at::TensorOptions().dtype(at::kFloat).device(m.device))
                  .masked_fill_(at::arange(g.cap, pos.options()) > pos, -INFINITY)
                  .view({1, 1, g.cap});
  auto h = dequant(
               m.embed_q.index_select(0, ids_t),
               m.embed_s.index_select(0, ids_t),
               m.embed_b.index_select(0, ids_t),
               m.group)
               .to(at::kBFloat16)
               .repeat({1, m.hc});
  int64_t ple_at = 0;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    LayerState& ls = st.layers[i];
    if (L.ple) {
      const int64_t w = ple_row_width(*L.ple);
      h = h + ple_device(m, *L.ple, ls, h, g.ple.narrow(0, ple_at, w).view({1, w}));
      ple_at += w;
    }
    auto [x, inject] = gated_residual(m, L.attn_hc, h);
    x = L.full ? attention_pos(m, L, ls, x, pos, pos_f, bias) : gdn(m, L, ls, x);
    h = inject_add(m, h, x, inject);
    auto [y, inject2] = gated_residual(m, L.mlp_hc, h);
    h = inject_add(m, h, moe(m, L, y, true), inject2);
  }
  auto x = gated_residual(m, m.mixer, h).first;
  auto lg = m.lm_head(x).to(at::kFloat).reshape({-1});
  g.logits.copy_(lg);
  g.argmax.copy_(lg.argmax());
}


// ---------------------------------------------------------------------------
// The fused kernels (src/tk, TACHYON_TORCH_TK=1): the whole single-token decode
// step in about ten kernels per layer, and the MoE block of any row count.

#if defined(TACHYON_TORCH_TK)
template <typename T>
T* tk_ptr(const Tensor& t) {
  return static_cast<T*>(t.data_ptr());
}

tk::QW tk_qw(const Q4& w) {
  return tk::QW{tk_ptr<const uint32_t>(w.q), tk_ptr<const uint32_t>(w.sb)};
}

void tk_ok(const char* err, const char* what) {
  if (err != nullptr) {
    throw std::runtime_error(std::string("fused kernel ") + what + ": " + err);
  }
}

void* tk_stream() {
  return c10::cuda::getCurrentCUDAStream().stream();
}
#endif

/// The routed and shared experts of x [S, d] bf16: [S, d] bf16.
Tensor moe_fused(const MI& m, const Layer& L, const Tensor& x_in) {
#if defined(TACHYON_TORCH_TK)
  auto x = x_in.contiguous();
  const int64_t S = x.size(0);
  auto out = at::empty({S, m.d}, x.options());
  void* s = tk_stream();
  // The kernels take the row count from a grid dimension.
  constexpr int64_t kChunk = 4096;
  auto f32 = x.options().dtype(at::kFloat);
  for (int64_t r0 = 0; r0 < S; r0 += kChunk) {
    const int64_t R = std::min(kChunk, S - r0);
    const int rows = static_cast<int>(R);
    auto xr = x.narrow(0, r0, R);
    auto logits = at::empty({R, m.n_experts}, f32);
    auto shg = at::empty({R}, x.options());
    auto ids = at::empty({R, m.top_k}, x.options().dtype(at::kInt));
    auto probs = at::empty({R, m.top_k}, f32);
    auto act = at::empty({R, m.top_k + 1, m.moe_ff}, x.options());
    tk_ok(tk::moe_router(s, tk_ptr<uint16_t>(L.t_router), tk_qw(L.t_shg), tk_ptr<uint16_t>(xr), rows,
                         tk_ptr<float>(logits), tk_ptr<uint16_t>(shg)),
          "moe_router");
    tk_ok(tk::moe_gate_up(s, tk_qw(L.t_gate), tk_qw(L.t_up), tk_qw(L.t_sh_gate), tk_qw(L.t_sh_up),
                          tk_ptr<float>(logits), tk_ptr<uint16_t>(xr), rows, tk_ptr<int32_t>(ids),
                          tk_ptr<float>(probs), tk_ptr<uint16_t>(act)),
          "moe_gate_up");
    tk_ok(tk::moe_down(s, tk_qw(L.t_down), tk_qw(L.t_sh_down), tk_ptr<int32_t>(ids), tk_ptr<float>(probs),
                       tk_ptr<uint16_t>(shg), tk_ptr<uint16_t>(act), rows, nullptr, nullptr,
                       tk_ptr<uint16_t>(out.narrow(0, r0, R))),
          "moe_down");
  }
  return out;
#else
  (void)m;
  (void)L;
  (void)x_in;
  fail("this build has no fused kernels");
#endif
}

// graph_body through the fused kernels: the streams h stay one bf16 buffer
// that every block adds into in place.
void graph_body_fused(const MI& m, State::Impl& st, GraphRun& g) {
#if defined(TACHYON_TORCH_TK)
  void* s = tk_stream();
  auto bf = at::TensorOptions().dtype(at::kBFloat16).device(m.device);
  auto f32 = bf.dtype(at::kFloat);
  const float eps = static_cast<float>(m.eps);
  auto h = at::empty({1, m.hc * m.d}, bf);
  auto low = at::empty({m.lowrank}, bf);
  auto inj = at::empty({m.hc}, bf);
  auto rstd = at::empty({m.hc}, f32);
  auto mixed = at::empty({1, m.d}, bf);
  int64_t in_rows = 0;
  for (const Layer& L : m.layers) {
    in_rows = std::max(in_rows, L.t_in.q.size(0));
  }
  auto proj = at::empty({in_rows}, bf);
  auto att = at::empty({std::max(m.n_v * m.dv, m.n_heads * m.hd)}, bf);
  auto scratch = at::empty({static_cast<int64_t>(tk::attn_scratch_floats(static_cast<int>(g.cap)))}, f32);
  auto logits = at::empty({1, m.n_experts}, f32);
  auto shg = at::empty({1}, bf);
  auto ids = at::empty({1, m.top_k}, bf.dtype(at::kInt));
  auto probs = at::empty({1, m.top_k}, f32);
  auto act = at::empty({1, m.top_k + 1, m.moe_ff}, bf);
  auto amax = at::empty({1}, bf.dtype(at::kLong));
  const auto* ctl = tk_ptr<const int64_t>(g.ctl);
  auto* hp = tk_ptr<uint16_t>(h);

  tk_ok(tk::embed(s, tk_ptr<const uint32_t>(m.embed_q), tk_ptr<uint16_t>(m.embed_s),
                  tk_ptr<uint16_t>(m.embed_b), ctl, 1, hp, tk_ptr<unsigned long long>(amax)),
        "embed");
  auto mix = [&](const GatedRes& gr) {
    tk_ok(tk::hc_down(s, tk_qw(gr.t_down), static_cast<int>(gr.t_down.q.size(0)), hp,
                      tk_ptr<uint16_t>(gr.norm), eps, tk_ptr<uint16_t>(low),
                      gr.combine ? tk_ptr<uint16_t>(inj) : nullptr, tk_ptr<float>(rstd)),
          "hc_down");
    tk_ok(tk::hc_up_mix(s, tk_qw(gr.t_up), tk_ptr<uint16_t>(low), hp, tk_ptr<uint16_t>(gr.norm),
                        tk_ptr<float>(rstd), tk_ptr<uint16_t>(mixed)),
          "hc_up_mix");
  };
  int64_t ple_at = 0;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    LayerState& ls = st.layers[i];
    if (L.ple) {
      const int64_t w = ple_row_width(*L.ple);
      h.add_(ple_device(m, *L.ple, ls, h, g.ple.narrow(0, ple_at, w).view({1, w})));
      ple_at += w;
    }
    mix(L.attn_hc);
    if (L.full) {
      tk_ok(tk::qmv_2048(s, tk_qw(L.t_in), static_cast<int>(L.t_in.q.size(0)), tk_ptr<uint16_t>(mixed),
                         tk_ptr<uint16_t>(proj)),
            "qmv_2048");
      tk_ok(tk::attn_core(s, tk_ptr<uint16_t>(proj), tk_ptr<uint16_t>(L.q_norm), tk_ptr<uint16_t>(L.k_norm),
                          tk_ptr<uint16_t>(ls.k), tk_ptr<uint16_t>(ls.v), static_cast<int>(g.cap), ctl,
                          tk_ptr<float>(m.inv_freq), eps, tk_ptr<float>(scratch), tk_ptr<uint16_t>(att)),
            "attn_core");
    } else {
      tk_ok(tk::gdn_in(s, tk_qw(L.t_in), tk_ptr<uint16_t>(mixed), tk_ptr<uint16_t>(ls.conv),
                       tk_ptr<float>(L.conv), tk_ptr<uint16_t>(proj)),
            "gdn_in");
      tk_ok(tk::gdn_rec(s, tk_ptr<uint16_t>(proj), tk_ptr<float>(ls.rec), tk_ptr<float>(L.neg_a),
                        tk_ptr<uint16_t>(L.dt_bias), tk_ptr<uint16_t>(L.gdn_norm), eps, m.gate_silu ? 1 : 0,
                        tk_ptr<uint16_t>(att)),
            "gdn_rec");
    }
    tk_ok(tk::out_inject(s, tk_qw(L.t_out), tk_ptr<uint16_t>(att), tk_ptr<uint16_t>(inj), hp), "out_inject");
    mix(L.mlp_hc);
    tk_ok(tk::moe_router(s, tk_ptr<uint16_t>(L.t_router), tk_qw(L.t_shg), tk_ptr<uint16_t>(mixed), 1,
                         tk_ptr<float>(logits), tk_ptr<uint16_t>(shg)),
          "moe_router");
    tk_ok(tk::moe_gate_up(s, tk_qw(L.t_gate), tk_qw(L.t_up), tk_qw(L.t_sh_gate), tk_qw(L.t_sh_up),
                          tk_ptr<float>(logits), tk_ptr<uint16_t>(mixed), 1, tk_ptr<int32_t>(ids),
                          tk_ptr<float>(probs), tk_ptr<uint16_t>(act)),
          "moe_gate_up");
    tk_ok(tk::moe_down(s, tk_qw(L.t_down), tk_qw(L.t_sh_down), tk_ptr<int32_t>(ids), tk_ptr<float>(probs),
                       tk_ptr<uint16_t>(shg), tk_ptr<uint16_t>(act), 1, tk_ptr<uint16_t>(inj), hp, nullptr),
          "moe_down");
  }
  mix(m.mixer);
  tk_ok(tk::lm_head(s, tk_qw(m.t_lm_head), static_cast<int>(m.vocab), tk_ptr<uint16_t>(mixed),
                    tk_ptr<float>(g.logits), tk_ptr<unsigned long long>(amax)),
        "lm_head");
  tk_ok(tk::amax_index(s, tk_ptr<unsigned long long>(amax), tk_ptr<int64_t>(g.argmax)), "amax_index");
#else
  (void)m;
  (void)st;
  (void)g;
  fail("this build has no fused kernels");
#endif
}

void run_graph_body(const MI& m, State::Impl& st, GraphRun& g) {
  if (m.tk) {
    graph_body_fused(m, st, g);
  } else {
    graph_body(m, st, g);
  }
}

/// What the fused kernels are compiled for; refuses any other geometry.
void tk_check_geometry(const MI& m) {
  std::ostringstream bad;
  auto need = [&](const char* name, int64_t have, int64_t want) {
    if (have != want) {
      bad << " " << name << "=" << have << " (needs " << want << ")";
    }
  };
  need("hidden", m.d, 2048);
  need("hc", m.hc, 4);
  need("lowrank", m.lowrank, 256);
  need("lin_key_heads", m.n_k, 16);
  need("lin_value_heads", m.n_v, 32);
  need("lin_key_dim", m.dk, 128);
  need("lin_value_dim", m.dv, 128);
  need("lin_conv_kernel", m.conv_k, 4);
  need("n_heads", m.n_heads, 16);
  need("n_kv_heads", m.n_kv, 2);
  need("head_dim", m.hd, 256);
  need("rope_dim", m.rope_dim, 64);
  need("n_experts", m.n_experts, 256);
  need("top_k", m.top_k, 8);
  need("moe_hidden", m.moe_ff, 512);
  need("shared_hidden", m.shared_ff, 512);
  need("group_size", m.group, 64);
  if (!bad.str().empty()) {
    fail("TACHYON_TORCH_TK=1: the fused kernels are built for another geometry:" + bad.str());
  }
}

// K consecutive tokens at the device positions `posv` ([K] long): the K/V rows
// are written at those positions and each query row attends to the whole
// preallocated cache under its own causal bias ([K, cap] f32, 0 or -inf).
Tensor attention_rows(
    const MI& m,
    const Layer& L,
    LayerState& st,
    const Tensor& x,
    const Tensor& posv,
    const Tensor& pos_f,
    const Tensor& bias) {
  const int64_t K = x.size(0);
  const int64_t H = m.n_heads;
  const int64_t g = H / m.n_kv;
  const int64_t cap = bias.size(1);
  auto qg = L.q(x).view({K, H, 2 * m.hd});
  auto q = qg.narrow(-1, 0, m.hd);
  auto gate = qg.narrow(-1, m.hd, m.hd).reshape({K, H * m.hd});
  q = rms_w(q, L.q_norm, m.eps).transpose(0, 1);
  auto k = rms_w(L.k(x).view({K, m.n_kv, m.hd}), L.k_norm, m.eps).transpose(0, 1);
  auto v = L.v(x).view({K, m.n_kv, m.hd}).transpose(0, 1);
  q = rope_apply(m, q, pos_f);
  k = rope_apply(m, k, pos_f);
  st.k.index_copy_(1, posv, k.contiguous());
  st.v.index_copy_(1, posv, v.contiguous());
  const double scale = 1.0 / std::sqrt(static_cast<double>(m.hd));
  auto qh = q.reshape({m.n_kv, g * K, m.hd});
  auto scores = at::bmm(qh, st.k.narrow(1, 0, cap).transpose(1, 2)).to(at::kFloat) * scale;
  scores = scores.view({m.n_kv, g, K, cap}) + bias;
  auto probs = at::softmax(scores.view({m.n_kv, g * K, cap}), -1).to(at::kBFloat16);
  auto out = at::bmm(probs, st.v.narrow(1, 0, cap)).view({H, K, m.hd}).transpose(0, 1);
  return L.o(out.reshape({K, H * m.hd}) * at::sigmoid(gate));
}

// The routed experts of K rows with their chosen experts gathered on the
// device. One linear covers all K * top_k experts and each row keeps its own
// block of the output (the diagonal), so the weights are read once for the
// pass; without stacked experts each row runs on its own.
Tensor moe_rows(const MI& m, const Layer& L, const Tensor& x) {
  if (m.tk) {
    return moe_fused(m, L, x);
  }
  const int64_t K = x.size(0);
  if (!L.gate_st.w.defined() || !(m.graph_ok || moe_gather_enabled())) {
    std::vector<Tensor> rows;
    rows.reserve(K);
    for (int64_t r = 0; r < K; ++r) {
      rows.push_back(moe(m, L, x.narrow(0, r, 1)));
    }
    return at::cat(rows, 0);
  }
  const int64_t k = m.top_k;
  auto logits = at::matmul(x.to(at::kFloat), L.router.t());
  auto top = logits.topk(k, -1);
  auto w = at::softmax(std::get<0>(top), -1);
  auto id = std::get<1>(top).reshape({-1});
  const int64_t d_out = L.down.front().n;
  auto own = [&](const Tensor& all, int64_t per_row) {
    return all.view({K, K, per_row}).diagonal(0, 0, 1).transpose(0, 1).reshape({K * k, -1});
  };
  auto g = gathered_linear(L.gate_st, L.gate.front(), id, x);
  auto u = gathered_linear(L.up_st, L.up.front(), id, x);
  auto a = at::silu(own(g, g.size(1) / K)) * own(u, u.size(1) / K);
  auto all = gathered_linear(L.down_st, L.down.front(), id, a).view({K * k, K * k, d_out});
  auto mine = all.diagonal(0, 0, 1).transpose(0, 1).reshape({K, k, d_out});
  auto acc = (mine.to(at::kFloat) * w.view({K, k, 1})).sum(1);
  auto out = acc.to(at::kBFloat16);
  auto shared = L.sh_down(at::silu(L.sh_gate(x)) * L.sh_up(x));
  return out + at::sigmoid(L.sh_g(x)) * shared;
}

// The head's input mix: the streams of the previous positions and the tokens at
// these ones become the streams the head layer starts from.
Tensor mtp_inputs(const MI& m, const Tensor& hidden, const Tensor& ids) {
  const int64_t R = ids.size(0);
  const MtpHead& H = m.mtp;
  auto emb = dequant(
                 m.embed_q.index_select(0, ids),
                 m.embed_s.index_select(0, ids),
                 m.embed_b.index_select(0, ids),
                 m.group)
                 .to(at::kBFloat16);
  auto e = H.fc_emb(rms_w(emb, H.norm_emb, m.eps));
  auto hn = rms_group(hidden, H.norm_hid, m.d, m.eps);
  auto hh = H.fc_hid(hn.reshape({R * m.hc, m.d})).view({R, m.hc, m.d});
  return (hh + e.view({R, 1, m.d})).reshape({R, m.hc * m.d});
}

// The head layer over R rows at the device positions `posv`, attending to its
// own cache under `bias` ([R, cap]); returns the output streams [R, hc * d].
Tensor mtp_streams(
    const MI& m,
    LayerState& hs,
    const Tensor& hidden,
    const Tensor& ids,
    const Tensor& posv,
    const Tensor& pos_f,
    const Tensor& bias) {
  const Layer& L = m.mtp.layer;
  auto h = mtp_inputs(m, hidden, ids);
  auto [x, inject] = gated_residual(m, L.attn_hc, h);
  h = inject_add(m, h, attention_rows(m, L, hs, x, posv, pos_f, bias), inject);
  auto [y, inject2] = gated_residual(m, L.mlp_hc, h);
  return inject_add(m, h, moe_rows(m, L, y), inject2);
}

// Greedy draft from head streams: the main model's output head over the mixed
// streams' rows `rows` ([n] long).
Tensor mtp_draft(const MI& m, const Tensor& streams, const Tensor& rows) {
  auto mixed = gated_residual(m, m.mtp.mixer, streams.index_select(0, rows)).first;
  return m.lm_head(mixed).to(at::kFloat).argmax(-1);
}

// The causal bias of R query rows at positions `posv` over a cache of `cap`.
Tensor causal_bias(const MI& m, const Tensor& posv, int64_t cap) {
  auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
  return at::zeros({posv.size(0), cap}, at::TensorOptions().dtype(at::kFloat).device(m.device))
      .masked_fill_(at::arange(cap, lopts).unsqueeze(0) > posv.unsqueeze(1), -INFINITY);
}

// `gamma` chained drafts after head streams `stream` ([1, hc * d]) whose first
// draft is `draft` ([1] long); the head rows go to positions first_pos, +1, ...
// (device scalars, [1] long). Returns all gamma drafts, [gamma] long.
Tensor mtp_chain(
    const MI& m,
    LayerState& hs,
    Tensor stream,
    Tensor draft,
    const Tensor& first_pos,
    int64_t gamma,
    int64_t cap) {
  std::vector<Tensor> drafts{draft};
  for (int64_t j = 1; j < gamma; ++j) {
    auto posv = first_pos + (j - 1);
    auto streams = mtp_streams(
        m, hs, stream, draft, posv, posv.to(at::kFloat), causal_bias(m, posv, cap));
    draft = mtp_draft(m, streams, at::zeros({1}, posv.options()));
    stream = streams;
    drafts.push_back(draft);
  }
  return at::cat(drafts, 0);
}

// The verify pass as device ops only: K tokens from g.toks starting at g.pos,
// the PLE rows from g.ple; the accepted draft count and each row's greedy
// token land in g.out, and every recurrent state is left as it is after the
// last accepted row.
void verify_body(const MI& m, State::Impl& st, SpecRun& g) {
  const int64_t K = g.k;
  auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
  auto posv = g.pos + at::arange(K, lopts);
  auto pos_f = posv.to(at::kFloat);
  auto bias = causal_bias(m, posv, g.cap);
  auto h = dequant(
               m.embed_q.index_select(0, g.toks),
               m.embed_s.index_select(0, g.toks),
               m.embed_b.index_select(0, g.toks),
               m.group)
               .to(at::kBFloat16)
               .repeat({1, m.hc});
  std::vector<GdnTrace> gdn_trace(m.n_layers);
  std::vector<Tensor> ple_full(m.n_layers);
  int64_t ple_at = 0;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    LayerState& ls = st.layers[i];
    if (L.ple) {
      const int64_t w = ple_row_width(*L.ple);
      h = h + ple_device(m, *L.ple, ls, h, g.ple.narrow(0, ple_at, K * w).view({K, w}), &ple_full[i]);
      ple_at += K * w;
    }
    auto [x, inject] = gated_residual(m, L.attn_hc, h);
    x = L.full ? attention_rows(m, L, ls, x, posv, pos_f, bias) : gdn(m, L, ls, x, &gdn_trace[i]);
    h = inject_add(m, h, x, inject);
    auto [y, inject2] = gated_residual(m, L.mlp_hc, h);
    h = inject_add(m, h, moe_rows(m, L, y), inject2);
  }
  auto x = gated_residual(m, m.mixer, h).first;
  auto ys = m.lm_head(x).to(at::kFloat).argmax(-1);
  auto accepted = at::zeros({1}, lopts);
  if (K > 1) {
    accepted = (g.toks.narrow(0, 1, K - 1) == ys.narrow(0, 0, K - 1)).to(at::kLong).cumprod(0).sum().view({1});
  }
  // Rewind to the state after row `accepted`.
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    LayerState& ls = st.layers[i];
    if (!L.full) {
      ls.rec.copy_(gdn_trace[i].rec.index_select(0, accepted).select(0, 0));
      auto rows = accepted + 1 + at::arange(m.conv_k - 1, lopts);
      ls.conv.copy_(gdn_trace[i].conv.index_select(0, rows));
    }
    if (L.ple) {
      auto rows = accepted + 1 + at::arange(L.ple->cfg.state_len, lopts);
      ls.ple_conv.copy_(ple_full[i].index_select(0, rows));
    }
  }
  std::vector<Tensor> out{accepted, ys};
  if (m.mtp.ok) {
    // The head takes the K rows with the main model's own streams and tokens
    // (rows past the accepted one are scratch the next pass overwrites), then
    // drafts from the accepted row and chains on from its own streams.
    auto streams = mtp_streams(m, st.head, h, ys, posv, pos_f, causal_bias(m, posv, g.head_cap));
    auto draft = mtp_draft(m, streams, accepted);
    out.push_back(mtp_chain(
        m, st.head, streams.index_select(0, accepted), draft, g.pos + accepted + 1, K - 1,
        g.head_cap));
  }
  g.out.copy_(at::cat(out, 0));
}

Tensor layer_forward(
    const MI& m,
    const Layer& L,
    LayerState& st,
    Tensor h,
    const std::vector<int64_t>& ids,
    int64_t offset) {
  if (L.ple) {
    h = h + ple_forward(m, *L.ple, st, h, ids);
  }
  auto [x, inject] = gated_residual(m, L.attn_hc, h);
  x = L.full ? attention(m, L, st, x, offset) : gdn(m, L, st, x);
  h = inject_add(m, h, x, inject);
  auto [y, inject2] = gated_residual(m, L.mlp_hc, h);
  return inject_add(m, h, moe(m, L, y), inject2);
}

} // namespace

rust::String torch_version() {
  return rust::String(TORCH_VERSION);
}

bool cuda_available() {
  try {
    try_load_cuda();
    return at::hasCUDA();
  } catch (...) {
    return false;
  }
}

bool mps_available() {
  try {
    return at::hasMPS();
  } catch (...) {
    return false;
  }
}

Status model_new(const ModelConfig& cfg, rust::Str device, std::unique_ptr<Model>& out) {
  return guarded([&] {
    if (cfg.bits != 4) {
      fail("only 4-bit affine checkpoints are supported, got " + std::to_string(cfg.bits) + " bits");
    }
    auto impl = std::make_unique<Model::Impl>();
    impl->device = parse_device(std::string(device));
    impl->d = cfg.hidden;
    impl->n_layers = cfg.n_layers;
    impl->n_heads = cfg.n_heads;
    impl->n_kv = cfg.n_kv_heads;
    impl->hd = cfg.head_dim;
    impl->vocab = cfg.vocab;
    impl->eps = cfg.eps;
    impl->n_experts = cfg.n_experts;
    impl->top_k = cfg.top_k;
    impl->hc = cfg.hc;
    impl->lowrank = cfg.lowrank;
    impl->rope_theta = cfg.rope_theta;
    impl->rope_dim = cfg.rope_dim;
    impl->n_k = cfg.lin_key_heads;
    impl->n_v = cfg.lin_value_heads;
    impl->dk = cfg.lin_key_dim;
    impl->dv = cfg.lin_value_dim;
    impl->conv_k = cfg.lin_conv_kernel;
    impl->gate_silu = cfg.gate_silu;
    impl->group = cfg.group_size;
    impl->int4 = cfg.int4;
    impl->gdn_chunk = cfg.gdn_chunk;
    impl->moe_ff = cfg.moe_hidden;
    impl->shared_ff = cfg.shared_hidden;
    if (cfg.full_attention.size() != cfg.n_layers) {
      fail("full_attention has " + std::to_string(cfg.full_attention.size()) + " entries for " +
           std::to_string(cfg.n_layers) + " layers");
    }
    impl->full.assign(cfg.full_attention.begin(), cfg.full_attention.end());
    for (const PleSite& site : cfg.ple) {
      PleCfg c;
      c.layer = site.layer;
      c.conv_kernel = site.conv_kernel;
      c.state_len = site.state_len;
      c.ngram = site.ngram_size;
      c.heads_per_ngram = site.heads_per_ngram;
      c.head_dim = site.head_dim;
      c.sizes.assign(site.vocab_sizes.begin(), site.vocab_sizes.end());
      c.mults.assign(site.multipliers.begin(), site.multipliers.end());
      c.eos = site.eos;
      if (c.ngram < 2 || static_cast<int64_t>(c.mults.size()) != c.ngram ||
          static_cast<int64_t>(c.sizes.size()) != (c.ngram - 1) * c.heads_per_ngram) {
        fail("inconsistent n-gram config on layer " + std::to_string(c.layer));
      }
      impl->ple_cfg.push_back(std::move(c));
    }
    out = std::make_unique<Model>(std::move(impl));
  });
}

Status model_add_tensor(
    Model& model,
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
      numel *= d;
    }
    const auto expect = static_cast<size_t>(numel) * c10::elementSize(type);
    if (expect != data.size()) {
      fail(std::string(name) + ": " + std::to_string(data.size()) + " bytes for " +
           std::to_string(expect) + " expected");
    }
    auto t = at::from_blob(
        const_cast<uint8_t*>(data.data()), dims, at::TensorOptions().dtype(type).device(at::kCPU));
    m.raw[std::string(name)] = t;
  });
}

void model_set_gdn_chunk(Model& model, uint32_t chunk) {
  model.impl().gdn_chunk = chunk;
}

Status model_finalize(Model& model) {
  return guarded([&] {
    auto& m = model.impl();
    if (m.finalized) {
      fail("model already finalized");
    }
    const char* tk_env = std::getenv("TACHYON_TORCH_TK");
    m.tk = tk_env != nullptr && std::string(tk_env) == "1";
    if (m.tk) {
#if !defined(TACHYON_TORCH_TK)
      fail("TACHYON_TORCH_TK=1: this build has no fused kernels (it needs nvcc or hipcc next to "
           "the toolkit of the graph build; see docs/CONFIG.md)");
#endif
      if (!m.device.is_cuda()) {
        fail("TACHYON_TORCH_TK=1 runs on a CUDA or ROCm device, not " + m.device.str());
      }
      tk_check_geometry(m);
    }
    m.build();
    m.graph_ok = false;
    const char* graph_env = std::getenv("TACHYON_TORCH_GRAPH");
    const bool graph = m.tk || (graph_env != nullptr && std::string(graph_env) == "1");
    if (graph && m.device.is_cuda()) {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
      bool ok = true;
      std::vector<const Layer*> moe_layers;
      for (const Layer& L : m.layers) {
        moe_layers.push_back(&L);
      }
      if (m.mtp.ok) {
        moe_layers.push_back(&m.mtp.layer);
      }
      for (const Layer* L : moe_layers) {
        if (m.tk) {
          break;
        }
        ok = ok && L->gate_st.w.defined() && L->up_st.w.defined() && L->down_st.w.defined() &&
            L->gate.front().npad == L->gate.front().n && L->up.front().npad == L->up.front().n &&
            L->down.front().npad == L->down.front().n;
      }
      if (!ok) {
        fail("TACHYON_TORCH_GRAPH=1 needs int4 experts on the device (TACHYON_TORCH_INT4=1)");
      }
      m.graph_ok = true;
#else
      fail("TACHYON_TORCH_GRAPH=1: this build has no CUDA graph support (point CUDA_HOME at "
           "the CUDA toolkit and rebuild)");
#endif
    }
    // The PLE tables stay borrowed through HostTable; everything else was
    // copied to the device.
    m.unused = static_cast<int64_t>(m.raw.size());
    m.raw.clear();
    m.finalized = true;
  });
}

rust::String model_device(const Model& model) {
  return rust::String(model.impl().device.str());
}

uint64_t model_device_bytes(const Model& model) {
  return model.impl().device_bytes;
}

rust::String model_summary(const Model& model) {
  const auto& m = model.impl();
  std::ostringstream s;
  s << "device=" << m.device.str() << " torch=" << TORCH_VERSION << " layers=" << m.n_layers
    << " int4_linears=" << m.n_int4 << " dense_linears=" << m.n_dense
    << " device_mb=" << (m.device_bytes >> 20) << " host_ple_mb=" << (m.host_bytes >> 20)
    << " checkpoint_tensors=" << m.unused << " mtp=" << (m.mtp.ok ? 1 : 0)
    << " tk=" << (m.tk ? 1 : 0);
  return rust::String(s.str());
}

Status state_new(const Model& model, std::unique_ptr<State>& out) {
  return guarded([&] {
    const auto& m = model.impl();
    if (!m.finalized) {
      fail("model not finalized");
    }
    auto impl = std::make_unique<State::Impl>();
    impl->reset(m);
    out = std::make_unique<State>(std::move(impl));
  });
}

void state_reset(State& state) {
  auto& s = state.impl();
  c10::InferenceMode guard;
  s.reset(*s.model);
}

uint64_t state_len(const State& state) {
  return static_cast<uint64_t>(state.impl().len);
}

// One decode token through the captured graph: the first token of a state runs
// the same ops eagerly (which also initialises the libraries), later ones
// replay; a grown KV cache is captured again.
void forward_graph(const MI& m, State::Impl& st, uint32_t token, bool want_logits, rust::Vec<float>& logits, uint32_t& argmax) {
#if defined(TACHYON_TORCH_CUDA_GRAPH)
  if (!st.graph) {
    auto g = std::make_unique<GraphRun>();
    int64_t ple_total = 0;
    for (const Layer& L : m.layers) {
      if (L.ple) {
        ple_total += ple_row_width(*L.ple);
      }
    }
    g->ctl = at::zeros({2}, at::TensorOptions().dtype(at::kLong).device(m.device));
    g->ple = at::zeros({ple_total}, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
    g->logits = at::zeros({m.vocab}, at::TensorOptions().dtype(at::kFloat).device(m.device));
    g->argmax = at::zeros({}, at::TensorOptions().dtype(at::kLong).device(m.device));
    st.graph = std::move(g);
  }
  GraphRun& g = *st.graph;
  const int64_t offset = st.len;
  int64_t cap = 0;
  std::vector<const void*> ptrs;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    if (m.layers[i].full) {
      LayerState& ls = st.layers[i];
      kv_reserve(m, ls, offset, 1, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
      cap = ls.cap;
      ptrs.push_back(ls.k.data_ptr());
      ptrs.push_back(ls.v.data_ptr());
    }
  }

  std::vector<int64_t> ids{static_cast<int64_t>(token)};
  auto host = at::empty({g.ple.numel()}, at::TensorOptions().dtype(at::kBFloat16));
  int64_t at_ = 0;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    if (L.ple) {
      auto rows = ple_host_rows(m, *L.ple, st.layers[i], ids);
      const int64_t w = ple_row_width(*L.ple);
      host.narrow(0, at_, w).copy_(rows.reshape({-1}));
      at_ += w;
    }
  }
  g.ple.copy_(host);
  g.ctl.copy_(at::tensor(std::vector<int64_t>{static_cast<int64_t>(token), offset}, at::kLong));

  if (!g.warmed) {
    g.cap = cap;
    run_graph_body(m, st, g);
    g.warmed = true;
  } else {
    if (!g.captured || g.cap != cap || g.kv_ptrs != ptrs) {
      c10::cuda::device_synchronize();
      g.graph = std::make_unique<at::cuda::CUDAGraph>();
      g.cap = cap;
      g.kv_ptrs = ptrs;
      auto side = c10::cuda::getStreamFromPool();
      {
        c10::cuda::CUDAStreamGuard guard(side);
        g.graph->capture_begin();
        run_graph_body(m, st, g);
        g.graph->capture_end();
      }
      g.captured = true;
    }
    g.graph->replay();
  }
  argmax = static_cast<uint32_t>(g.argmax.item<int64_t>());
  if (want_logits) {
    auto cpu = g.logits.to(at::kCPU).contiguous();
    const float* p = cpu.data_ptr<float>();
    logits.clear();
    logits.reserve(cpu.numel());
    for (int64_t i = 0; i < cpu.numel(); ++i) {
      logits.push_back(p[i]);
    }
  }
#else
  (void)m;
  (void)st;
  (void)token;
  (void)want_logits;
  (void)logits;
  (void)argmax;
  fail("this build has no CUDA graph support");
#endif
}

// Runs the pending token `ids[0]` and the drafts `ids[1..]` through one verify
// pass and leaves the state after the last accepted token (see SpecRun).
// Captured and replayed as one CUDA graph per K where the device allows.
void verify_step(const MI& m, State::Impl& st, const std::vector<int64_t>& ids, SpecOut& out) {
  const int64_t K = static_cast<int64_t>(ids.size());
  auto& slot = st.spec[K];
  if (!slot) {
    auto g = std::make_unique<SpecRun>();
    int64_t ple_total = 0;
    for (const Layer& L : m.layers) {
      if (L.ple) {
        ple_total += K * ple_row_width(*L.ple);
      }
    }
    auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
    g->k = K;
    g->toks = at::zeros({K}, lopts);
    g->pos = at::zeros({1}, lopts);
    g->ple = at::zeros({ple_total}, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
    g->out = at::zeros({1 + K + (m.mtp.ok ? K - 1 : 0)}, lopts);
    slot = std::move(g);
  }
  SpecRun& g = *slot;
  const int64_t offset = st.len;
  int64_t cap = 0;
  std::vector<const void*> ptrs;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    if (m.layers[i].full) {
      LayerState& ls = st.layers[i];
      kv_reserve(m, ls, offset, K, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
      cap = ls.cap;
      ptrs.push_back(ls.k.data_ptr());
      ptrs.push_back(ls.v.data_ptr());
    }
  }
  if (m.mtp.ok) {
    // The head's valid rows are the positions before this pass; it writes up
    // to K rows of its own and K - 2 chained ones past them.
    kv_reserve(m, st.head, offset, 2 * K, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
    g.head_cap = st.head.cap;
    ptrs.push_back(st.head.k.data_ptr());
    ptrs.push_back(st.head.v.data_ptr());
  }
  auto host = at::empty({g.ple.numel()}, at::TensorOptions().dtype(at::kBFloat16));
  int64_t at_ = 0;
  for (int64_t i = 0; i < m.n_layers; ++i) {
    const Layer& L = m.layers[i];
    if (L.ple) {
      auto rows = ple_host_rows(m, *L.ple, st.layers[i], ids, false);
      const int64_t n = K * ple_row_width(*L.ple);
      host.narrow(0, at_, n).copy_(rows.reshape({-1}));
      at_ += n;
    }
  }
  g.ple.copy_(host);
  g.toks.copy_(at::tensor(ids, at::kLong));
  g.pos.copy_(at::tensor(std::vector<int64_t>{offset}, at::kLong));

  bool replay = false;
#if defined(TACHYON_TORCH_CUDA_GRAPH)
  replay = m.graph_ok && m.device.is_cuda();
  if (replay && g.warmed) {
    if (!g.captured || g.cap != cap || g.kv_ptrs != ptrs) {
      c10::cuda::device_synchronize();
      g.graph = std::make_unique<at::cuda::CUDAGraph>();
      g.cap = cap;
      g.kv_ptrs = ptrs;
      auto side = c10::cuda::getStreamFromPool();
      {
        c10::cuda::CUDAStreamGuard guard(side);
        g.graph->capture_begin();
        verify_body(m, st, g);
        g.graph->capture_end();
      }
      g.captured = true;
    }
    g.graph->replay();
  }
#endif
  if (!replay || !g.warmed) {
    g.cap = cap;
    verify_body(m, st, g);
    g.warmed = true;
  }

  auto host_out = g.out.to(at::kCPU).contiguous();
  const int64_t* o = host_out.data_ptr<int64_t>();
  const int64_t accepted = o[0];
  out.accepted = static_cast<uint32_t>(accepted);
  out.tokens.clear();
  for (int64_t j = 0; j <= accepted; ++j) {
    out.tokens.push_back(static_cast<uint32_t>(o[1 + j]));
  }
  out.drafts.clear();
  if (m.mtp.ok) {
    for (int64_t j = 0; j < K - 1; ++j) {
      out.drafts.push_back(static_cast<uint32_t>(o[1 + K + j]));
    }
  }
  st.len += accepted + 1;
  if (m.mtp.ok) {
    st.head_len = st.len;
  }
  const std::vector<int64_t> used(ids.begin(), ids.begin() + accepted + 1);
  for (int64_t i = 0; i < m.n_layers; ++i) {
    if (m.layers[i].ple) {
      ple_advance(*m.layers[i].ple, st.layers[i], used);
    }
  }
}

Status spec_verify(
    const Model& model,
    State& state,
    uint32_t cur,
    rust::Slice<const uint32_t> drafts,
    SpecOut& out) {
  return guarded([&] {
    const auto& m = model.impl();
    auto& st = state.impl();
    if (!m.finalized) {
      fail("model not finalized");
    }
    if (st.model != &m) {
      fail("state belongs to another model");
    }
    if (st.poisoned) {
      fail("state was left inconsistent by an earlier error; reset it");
    }
    if (st.len == 0) {
      fail("verify before prefill");
    }
    if (m.mtp.ok && st.head_len != st.len) {
      fail("the MTP head is not at this position: prefill with spec_prefill and keep to verify passes");
    }
    const int64_t K = 1 + static_cast<int64_t>(drafts.size());
    if (K < 2 || K >= kMinChunkedTokens) {
      fail("a verify pass takes 1 to " + std::to_string(kMinChunkedTokens - 2) + " drafts");
    }
    std::vector<int64_t> ids{static_cast<int64_t>(cur)};
    for (uint32_t d : drafts) {
      ids.push_back(static_cast<int64_t>(d));
    }
    for (int64_t t : ids) {
      if (t >= m.vocab) {
        fail("token " + std::to_string(t) + " is outside the vocabulary");
      }
    }
    st.poisoned = true;
    verify_step(m, st, ids, out);
    st.poisoned = false;
  });
}

// The final streams [S, hc * d] of `ids` run after `offset` tokens.
Tensor forward_streams(const MI& m, State::Impl& st, const std::vector<int64_t>& ids, int64_t offset) {
  auto ids_t = at::tensor(ids, at::kLong).to(m.device);
  auto h = dequant(
               m.embed_q.index_select(0, ids_t),
               m.embed_s.index_select(0, ids_t),
               m.embed_b.index_select(0, ids_t),
               m.group)
               .to(at::kBFloat16);
  h = h.repeat({1, m.hc});
  for (int64_t i = 0; i < m.n_layers; ++i) {
    h = layer_forward(m, m.layers[i], st.layers[i], h, ids, offset);
  }
  return h;
}

// Resets the state, runs the prompt and, with an MTP head, feeds the head
// every position and drafts `gamma` tokens after the first generated one.
Status spec_prefill(
    const Model& model,
    State& state,
    rust::Slice<const uint32_t> tokens,
    uint32_t gamma,
    SpecOut& out) {
  return guarded([&] {
    const auto& m = model.impl();
    auto& st = state.impl();
    if (!m.finalized) {
      fail("model not finalized");
    }
    if (st.model != &m) {
      fail("state belongs to another model");
    }
    if (tokens.empty()) {
      fail("prefill needs at least one token");
    }
    if (gamma < 1 || static_cast<int64_t>(gamma) >= kMinChunkedTokens - 1) {
      fail("a verify pass takes 1 to " + std::to_string(kMinChunkedTokens - 2) + " drafts");
    }
    std::vector<int64_t> ids;
    ids.reserve(tokens.size());
    for (uint32_t t : tokens) {
      if (static_cast<int64_t>(t) >= m.vocab) {
        fail("token " + std::to_string(t) + " is outside the vocabulary");
      }
      ids.push_back(t);
    }
    st.reset(m);
    st.poisoned = true;
    const int64_t S = static_cast<int64_t>(ids.size());
    auto h = forward_streams(m, st, ids, 0);
    auto x = gated_residual(m, m.mixer, h.narrow(0, S - 1, 1)).first;
    const int64_t first = m.lm_head(x).to(at::kFloat).reshape({-1}).argmax().item<int64_t>();
    st.len = S;
    st.head_len = m.mtp.ok ? S : -1;
    out.tokens.clear();
    out.tokens.push_back(static_cast<uint32_t>(first));
    out.accepted = 0;
    out.drafts.clear();
    if (m.mtp.ok) {
      // Row j of the head: the streams of position j and the token at j + 1.
      auto lopts = at::TensorOptions().dtype(at::kLong).device(m.device);
      std::vector<int64_t> next(ids.begin() + 1, ids.end());
      next.push_back(first);
      auto next_t = at::tensor(next, at::kLong).to(m.device);
      auto hs = layer_forward(
          m, m.mtp.layer, st.head, mtp_inputs(m, h, next_t), next, 0);
      kv_reserve(m, st.head, S, gamma + 1, at::TensorOptions().dtype(at::kBFloat16).device(m.device));
      auto draft = mtp_draft(m, hs, at::full({1}, S - 1, lopts));
      auto chained = mtp_chain(
          m, st.head, hs.narrow(0, S - 1, 1), draft, at::full({1}, S, lopts), gamma,
          st.head.cap);
      auto host = chained.to(at::kCPU).contiguous();
      for (int64_t j = 0; j < static_cast<int64_t>(gamma); ++j) {
        out.drafts.push_back(static_cast<uint32_t>(host.data_ptr<int64_t>()[j]));
      }
    }
    st.poisoned = false;
  });
}

Status forward(
    const Model& model,
    State& state,
    rust::Slice<const uint32_t> tokens,
    bool want_logits,
    rust::Vec<float>& logits,
    uint32_t& argmax) {
  return guarded([&] {
    const auto& m = model.impl();
    auto& st = state.impl();
    if (!m.finalized) {
      fail("model not finalized");
    }
    if (tokens.empty()) {
      fail("forward needs at least one token");
    }
    if (st.model != &m) {
      fail("state belongs to another model");
    }
    if (st.poisoned) {
      fail("state was left inconsistent by an earlier error; reset it");
    }
    const int64_t S = static_cast<int64_t>(tokens.size());
    std::vector<int64_t> ids;
    ids.reserve(S);
    for (uint32_t t : tokens) {
      if (static_cast<int64_t>(t) >= m.vocab) {
        fail("token " + std::to_string(t) + " is outside the vocabulary");
      }
      ids.push_back(t);
    }
    st.poisoned = true;
    if (S == 1 && m.graph_ok) {
      forward_graph(m, st, tokens[0], want_logits, logits, argmax);
      st.len += 1;
      st.poisoned = false;
      return;
    }
    const int64_t offset = st.len;
    auto h = forward_streams(m, st, ids, offset);
    auto x = gated_residual(m, m.mixer, h.narrow(0, S - 1, 1)).first;
    auto lg = m.lm_head(x).to(at::kFloat).reshape({-1});
    argmax = static_cast<uint32_t>(lg.argmax().item<int64_t>());
    if (want_logits) {
      auto host = lg.to(at::kCPU).contiguous();
      const float* p = host.data_ptr<float>();
      logits.clear();
      logits.reserve(host.numel());
      for (int64_t i = 0; i < host.numel(); ++i) {
        logits.push_back(p[i]);
      }
    }
    st.len = offset + S;
    st.poisoned = false;
  });
}

Status selftest_int4(rust::Str device) {
  std::string message;
  auto status = guarded([&] {
    const auto dev = parse_device(std::string(device));
    const int64_t n = 200, k = 512, group = 64;
    auto gen = at::make_generator<at::CPUGeneratorImpl>(1234);
    auto q = at::randint(
        std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), {n, k / 8}, gen, at::TensorOptions().dtype(at::kInt));
    auto s = (at::rand({n, k / group}, gen) * 0.02 + 0.001).to(at::kBFloat16);
    auto b = (at::randn({n, k / group}, gen) * 0.05).to(at::kBFloat16);
    auto x = at::randn({5, k}, gen).to(at::kBFloat16);
    auto packed = make_qlinear(q, s, b, group, dev, true);
    if (packed.mode == 0) {
      fail("int4 pack not used for an eligible shape");
    }
    auto dense = make_qlinear(q, s, b, group, dev, false);
    auto ref = at::matmul(x.to(at::kFloat), dequant(q, s, b, group).t());
    auto y4 = packed(x.to(dev)).to(at::kCPU).to(at::kFloat);
    auto yd = dense(x.to(dev)).to(at::kCPU).to(at::kFloat);
    const double scale = ref.abs().max().item<double>();
    const double e4 = (y4 - ref).abs().max().item<double>() / scale;
    const double ed = (yd - ref).abs().max().item<double>() / scale;
    std::ostringstream o;
    o << "int4_rel=" << e4 << " dense_rel=" << ed;
    message = o.str();
    if (!(e4 < 2e-2) || !(ed < 2e-2)) {
      throw std::runtime_error("int4 selftest out of tolerance: " + message);
    }
  });
  if (status.code == kOk) {
    status.message = rust::String(message);
  }
  return status;
}

Status selftest_tk(rust::Str device) {
  std::string message;
  auto status = guarded([&] {
#if defined(TACHYON_TORCH_TK)
    const auto dev = parse_device(std::string(device));
    if (!dev.is_cuda()) {
      fail("the fused kernels run on a CUDA or ROCm device, not " + dev.str());
    }
    auto gen = at::make_generator<at::CPUGeneratorImpl>(4321);
    auto bf = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    auto f32 = bf.dtype(at::kFloat);
    auto lng = bf.dtype(at::kLong);
    const double eps = 1e-6;
    const float epsf = static_cast<float>(eps);
    void* s = tk_stream();

    // A random 4-bit weight: the kernels' layout and the host words, scales
    // and biases (dense rows come from `dense`).
    struct W {
      Q4 t;
      Tensor q, sc, bi;
      float fold = 1.0f;
      // Rows r0.. r0 + n as f32 [n, k] on the device.
      Tensor dense(const c10::Device& d, int64_t r0 = 0, int64_t n = -1) const {
        if (n < 0) {
          n = q.size(0) - r0;
        }
        return (dequant(q.narrow(0, r0, n), sc.narrow(0, r0, n), bi.narrow(0, r0, n), 64) * fold).to(d);
      }
    };
    auto rand_w = [&](int64_t n, int64_t k, float fold = 1.0f) {
      W w;
      w.q = at::randint(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
                        {n, k / 8}, gen, at::TensorOptions().dtype(at::kInt));
      w.sc = (at::rand({n, k / 64}, gen) * 0.02 + 0.001).to(at::kBFloat16);
      w.bi = (at::randn({n, k / 64}, gen) * 0.05).to(at::kBFloat16);
      w.fold = fold;
      w.t.q = w.q.to(dev);
      w.t.sb = Model::Impl::pack_sb(w.sc, w.bi, fold).to(dev);
      return w;
    };
    auto rnd = [&](std::vector<int64_t> shape, double scale, double shift = 0.0) {
      return (at::randn(shape, gen) * scale + shift).to(at::kBFloat16).to(dev);
    };
    // y = x W^T in f32, rounded to bf16 (what a bf16 linear holds).
    auto lin = [](const Tensor& x, const Tensor& w) {
      return at::matmul(x.to(at::kFloat), w.t()).to(at::kBFloat16);
    };

    std::ostringstream o;
    std::string bad;
    auto check = [&](const char* name, const Tensor& got, const Tensor& want, double tol) {
      c10::cuda::device_synchronize();
      auto g = got.to(at::kFloat).cpu().reshape({-1});
      auto w = want.to(at::kFloat).cpu().reshape({-1});
      const double scale = std::max(w.abs().max().item<double>(), 1e-20);
      const double e = (g - w).abs().max().item<double>() / scale;
      o << name << "=" << e << " ";
      if (!(e < tol)) {
        bad += std::string(" ") + name;
      }
    };

    // embedding
    {
      auto w = rand_w(50, 2048);
      auto ids = at::tensor(std::vector<int64_t>{7, 31}, at::kLong).to(dev);
      auto h = at::empty({2, 8192}, bf);
      auto amax = at::full({2}, 5, lng);
      tk_ok(tk::embed(s, tk_ptr<uint32_t>(w.t.q), tk_ptr<uint16_t>(w.sc.to(dev)), tk_ptr<uint16_t>(w.bi.to(dev)),
                      tk_ptr<int64_t>(ids), 2, tk_ptr<uint16_t>(h), tk_ptr<unsigned long long>(amax)),
            "embed");
      auto e = w.dense(dev).index_select(0, ids).to(at::kBFloat16).repeat({1, 4});
      check("embed", h, e, 1e-6);
      check("embed_amax", amax.to(at::kFloat), at::zeros({2}, f32), 1e-6);
    }
    // a 2048-wide linear, and the output head with its argmax
    {
      auto w = rand_w(300, 2048);
      auto x = rnd({1, 2048}, 1.0);
      auto y = at::empty({300}, bf);
      tk_ok(tk::qmv_2048(s, tk_qw(w.t), 300, tk_ptr<uint16_t>(x), tk_ptr<uint16_t>(y)), "qmv_2048");
      check("qmv_2048", y, lin(x, w.dense(dev)), 1e-2);
      auto head = rand_w(1000, 2048);
      auto logits = at::empty({1000}, f32);
      auto amax = at::zeros({1}, lng);
      auto idx = at::zeros({}, lng);
      tk_ok(tk::lm_head(s, tk_qw(head.t), 1000, tk_ptr<uint16_t>(x), tk_ptr<float>(logits),
                        tk_ptr<unsigned long long>(amax)),
            "lm_head");
      tk_ok(tk::amax_index(s, tk_ptr<unsigned long long>(amax), tk_ptr<int64_t>(idx)), "amax_index");
      auto ref = lin(x, head.dense(dev)).to(at::kFloat).reshape({-1});
      check("lm_head", logits, ref, 1e-2);
      // The kernel's own argmax over its own logits.
      check("argmax", idx.to(at::kFloat), logits.argmax().to(at::kFloat), 1e-9);
    }
    // the hyper-connection mix (down with 1/4 folded in, then up)
    auto h = rnd({1, 8192}, 1.0);
    {
      auto norm = rnd({8192}, 0.1, 1.0);
      auto wd = rand_w(260, 8192, 0.25f);
      auto wu = rand_w(8192, 256);
      auto low = at::empty({256}, bf);
      auto inj = at::empty({4}, bf);
      auto rstd = at::empty({4}, f32);
      auto mixed = at::empty({1, 2048}, bf);
      tk_ok(tk::hc_down(s, tk_qw(wd.t), 260, tk_ptr<uint16_t>(h), tk_ptr<uint16_t>(norm), epsf,
                        tk_ptr<uint16_t>(low), tk_ptr<uint16_t>(inj), tk_ptr<float>(rstd)),
            "hc_down");
      tk_ok(tk::hc_up_mix(s, tk_qw(wu.t), tk_ptr<uint16_t>(low), tk_ptr<uint16_t>(h), tk_ptr<uint16_t>(norm),
                          tk_ptr<float>(rstd), tk_ptr<uint16_t>(mixed)),
            "hc_up_mix");
      auto normed = rms_group(h, norm, 2048, eps);
      auto down = lin(normed, wd.dense(dev));
      auto rlow = at::silu(down.narrow(-1, 0, 256));
      auto rinj = 2 * at::sigmoid(down.narrow(-1, 256, 4));
      auto wv = at::sigmoid(lin(rlow, wu.dense(dev))).view({1, 4, 2048});
      auto rmixed = (wv * normed.view({1, 4, 2048})).mean(1);
      check("hc_low", low, rlow, 1e-2);
      check("hc_inject", inj, rinj, 1e-2);
      check("hc_mixed", mixed, rmixed, 2e-2);
    }
    // the deltanet step
    {
      auto win = rand_w(12352, 2048);
      auto x = rnd({1, 2048}, 1.0);
      auto conv_state = rnd({3, 8192}, 1.0);
      auto conv_w = (at::randn({8192, 4}, gen) * 0.3).to(dev);
      auto rec = (at::randn({32, 128, 128}, gen) * 0.1).to(dev);
      auto neg_a = (-at::exp(at::randn({1, 32}, gen) * 0.5)).to(dev);
      auto dt_bias = rnd({32}, 0.5);
      auto norm_w = rnd({128}, 0.1, 1.0);
      auto cs_ref = conv_state.clone();
      auto rec_ref = rec.clone();
      auto gin = at::empty({12352}, bf);
      auto out = at::empty({4096}, bf);
      tk_ok(tk::gdn_in(s, tk_qw(win.t), tk_ptr<uint16_t>(x), tk_ptr<uint16_t>(conv_state), tk_ptr<float>(conv_w),
                       tk_ptr<uint16_t>(gin)),
            "gdn_in");
      tk_ok(tk::gdn_rec(s, tk_ptr<uint16_t>(gin), tk_ptr<float>(rec), tk_ptr<float>(neg_a),
                        tk_ptr<uint16_t>(dt_bias), tk_ptr<uint16_t>(norm_w), epsf, 0, tk_ptr<uint16_t>(out)),
            "gdn_rec");
      // gdn() for one row with dense weights
      auto dense = win.dense(dev);
      auto mixed = lin(x, dense.narrow(0, 0, 8192));
      auto z = lin(x, dense.narrow(0, 8192, 4096)).view({1, 32, 128});
      auto b = lin(x, dense.narrow(0, 12288, 32));
      auto a = lin(x, dense.narrow(0, 12320, 32));
      auto conv_in = at::cat({cs_ref, mixed}, 0);
      cs_ref.copy_(conv_in.narrow(0, 1, 3));
      auto co = at::silu(depthwise(conv_in, conv_w, 1, 1).to(at::kBFloat16));
      check("gdn_in_z", gin.narrow(0, 8192, 4096), z.reshape({-1}), 1e-2);
      check("gdn_in_conv", gin.narrow(0, 0, 8192), co.reshape({-1}), 2e-2);
      check("gdn_conv_state", conv_state, cs_ref, 1e-2);
      auto q = co.narrow(-1, 0, 2048).reshape({1, 16, 128});
      auto k = co.narrow(-1, 2048, 2048).reshape({1, 16, 128});
      auto v = co.narrow(-1, 4096, 4096).reshape({1, 32, 128});
      const double inv = 1.0 / std::sqrt(128.0);
      q = rms(q, 1e-6 * inv * inv) * (inv * inv);
      k = rms(k, 1e-6 * inv * inv) * inv;
      auto beta = at::sigmoid(b).to(at::kFloat);
      auto sp = at::softplus((a + dt_bias).to(at::kFloat)).to(at::kBFloat16).to(at::kFloat);
      auto g = at::exp(neg_a * sp);
      auto qf = q.repeat_interleave(2, 1).to(at::kFloat);
      auto kf = k.repeat_interleave(2, 1).to(at::kFloat);
      auto vf = v.to(at::kFloat);
      rec_ref.mul_(g[0].view({32, 1, 1}));
      auto kv_mem = at::bmm(rec_ref, kf[0].unsqueeze(-1)).squeeze(-1);
      auto delta = (vf[0] - kv_mem) * beta[0].unsqueeze(-1);
      rec_ref.add_(delta.unsqueeze(-1) * kf[0].unsqueeze(1));
      auto y = at::bmm(rec_ref, qf[0].unsqueeze(-1)).squeeze(-1).unsqueeze(0).to(at::kBFloat16);
      auto on = rms_w(y, norm_w, eps);
      auto ro = (on.to(at::kFloat) * at::sigmoid(z.to(at::kFloat))).to(at::kBFloat16);
      check("gdn_rec_state", rec, rec_ref, 1e-3);
      check("gdn_rec_out", out, ro.reshape({-1}), 2e-2);
    }
    // a 4096-wide projection added into the four streams
    {
      auto w = rand_w(2048, 4096);
      auto x = rnd({4096}, 1.0);
      auto inj = rnd({4}, 0.3, 1.0);
      auto h2 = h.clone();
      tk_ok(tk::out_inject(s, tk_qw(w.t), tk_ptr<uint16_t>(x), tk_ptr<uint16_t>(inj), tk_ptr<uint16_t>(h2)),
            "out_inject");
      auto y = lin(x.view({1, 4096}), w.dense(dev));
      check("out_inject", h2, h + (y.unsqueeze(1) * inj.view({1, 4, 1})).reshape({1, 8192}), 1e-2);
    }
    // single-token attention at position 37 of a 256-row cache and at
    // position 4100 of an 8192-row one
    struct AttnCase {
      int64_t cap, pos;
      const char* tag;
    };
    for (const AttnCase& ac : {AttnCase{256, 37, ""}, AttnCase{8192, 4100, "_long"}}) {
      const int64_t cap = ac.cap, pos = ac.pos;
      auto name = [&](const char* what) { return std::string(what) + ac.tag; };
      auto qkv = rnd({9216}, 1.0);
      auto qn = rnd({256}, 0.1, 1.0);
      auto kn = rnd({256}, 0.1, 1.0);
      auto kc = rnd({2, cap, 256}, 1.0);
      auto vc = rnd({2, cap, 256}, 1.0);
      auto kc_ref = kc.clone();
      auto vc_ref = vc.clone();
      auto ctl = at::tensor(std::vector<int64_t>{0, pos}, at::kLong).to(dev);
      std::vector<double> fr;
      for (int i = 0; i < 32; ++i) {
        fr.push_back(std::pow(1e7, -2.0 * i / 64));
      }
      auto inv_freq = at::tensor(fr, at::kDouble).to(at::kFloat).to(dev);
      auto scratch = at::empty({static_cast<int64_t>(tk::attn_scratch_floats(static_cast<int>(cap)))}, f32);
      auto out = at::empty({4096}, bf);
      tk_ok(tk::attn_core(s, tk_ptr<uint16_t>(qkv), tk_ptr<uint16_t>(qn), tk_ptr<uint16_t>(kn),
                          tk_ptr<uint16_t>(kc), tk_ptr<uint16_t>(vc), static_cast<int>(cap), tk_ptr<int64_t>(ctl),
                          tk_ptr<float>(inv_freq), epsf, tk_ptr<float>(scratch), tk_ptr<uint16_t>(out)),
            "attn_core");
      auto rope1 = [&](const Tensor& t) {  // [H, 1, 256] at `pos`
        auto ang = at::full({1, 1}, static_cast<double>(pos), f32) * inv_freq.unsqueeze(0);
        auto c = ang.cos();
        auto sn = ang.sin();
        auto xr = t.narrow(-1, 0, 64).to(at::kFloat);
        auto x1 = xr.narrow(-1, 0, 32);
        auto x2 = xr.narrow(-1, 32, 32);
        auto r = at::cat({x1 * c - x2 * sn, x1 * sn + x2 * c}, -1).to(at::kBFloat16);
        return at::cat({r, t.narrow(-1, 64, 192)}, -1);
      };
      auto qg = qkv.narrow(0, 0, 8192).view({1, 16, 512});
      auto q = rope1(rms_w(qg.narrow(-1, 0, 256), qn, eps).transpose(0, 1));
      auto gate = qg.narrow(-1, 256, 256).reshape({1, 4096});
      auto k = rope1(rms_w(qkv.narrow(0, 8192, 512).view({1, 2, 256}), kn, eps).transpose(0, 1));
      auto v = qkv.narrow(0, 8704, 512).view({1, 2, 256}).transpose(0, 1);
      kc_ref.narrow(1, pos, 1).copy_(k);
      vc_ref.narrow(1, pos, 1).copy_(v);
      auto K = kc_ref.narrow(1, 0, pos + 1);
      auto V = vc_ref.narrow(1, 0, pos + 1);
      auto scores = at::bmm(q.reshape({2, 8, 256}), K.transpose(1, 2)).to(at::kFloat) * (1.0 / 16.0);
      auto probs = at::softmax(scores, -1).to(at::kBFloat16);
      auto att = at::bmm(probs, V).reshape({1, 4096});
      check(name("attn_k_cache").c_str(), kc, kc_ref, 1e-2);
      check(name("attn_v_cache").c_str(), vc, vc_ref, 1e-6);
      check(name("attn_out").c_str(), out, (att * at::sigmoid(gate)).reshape({-1}), 2e-2);
    }
    // the MoE block over three rows, then one row added into the streams
    {
      const int64_t R = 3;
      auto router = rnd({256, 2048}, 0.05);
      auto shg_w = rand_w(1, 2048);
      auto wg = rand_w(256 * 512, 2048);
      auto wu = rand_w(256 * 512, 2048);
      auto wdn = rand_w(256 * 2048, 512);
      auto sg = rand_w(512, 2048);
      auto su = rand_w(512, 2048);
      auto sd = rand_w(2048, 512);
      auto x = rnd({R, 2048}, 1.0);
      auto logits = at::empty({R, 256}, f32);
      auto shg = at::empty({R}, bf);
      auto ids = at::empty({R, 8}, bf.dtype(at::kInt));
      auto probs = at::empty({R, 8}, f32);
      auto act = at::empty({R, 9, 512}, bf);
      auto out = at::empty({R, 2048}, bf);
      auto run = [&](int64_t rows, const Tensor& xr, uint16_t* inject, uint16_t* hp, uint16_t* op) {
        tk_ok(tk::moe_router(s, tk_ptr<uint16_t>(router), tk_qw(shg_w.t), tk_ptr<uint16_t>(xr),
                             static_cast<int>(rows), tk_ptr<float>(logits), tk_ptr<uint16_t>(shg)),
              "moe_router");
        tk_ok(tk::moe_gate_up(s, tk_qw(wg.t), tk_qw(wu.t), tk_qw(sg.t), tk_qw(su.t), tk_ptr<float>(logits),
                              tk_ptr<uint16_t>(xr), static_cast<int>(rows), tk_ptr<int32_t>(ids),
                              tk_ptr<float>(probs), tk_ptr<uint16_t>(act)),
              "moe_gate_up");
        tk_ok(tk::moe_down(s, tk_qw(wdn.t), tk_qw(sd.t), tk_ptr<int32_t>(ids), tk_ptr<float>(probs),
                           tk_ptr<uint16_t>(shg), tk_ptr<uint16_t>(act), static_cast<int>(rows), inject, hp, op),
              "moe_down");
      };
      run(R, x, nullptr, nullptr, tk_ptr<uint16_t>(out));
      auto rl = at::matmul(x.to(at::kFloat), router.to(at::kFloat).t());
      auto top = rl.topk(8, -1);
      auto rw = at::softmax(std::get<0>(top), -1);
      auto rid = std::get<1>(top).cpu();
      check("moe_router", logits, rl, 1e-4);
      check("moe_ids", ids.to(at::kFloat), rid.to(at::kFloat), 1e-9);
      check("moe_probs", probs, rw, 1e-4);
      auto shared_of = [&](const Tensor& xr) {
        auto a = at::silu(lin(xr, sg.dense(dev))) * lin(xr, su.dense(dev));
        return at::sigmoid(lin(xr, shg_w.dense(dev))) * lin(a, sd.dense(dev));
      };
      std::vector<Tensor> rows;
      for (int64_t r = 0; r < R; ++r) {
        auto xr = x.narrow(0, r, 1);
        auto acc = at::zeros({1, 2048}, f32);
        for (int64_t j = 0; j < 8; ++j) {
          const int64_t e = rid[r][j].item<int64_t>();
          auto a = at::silu(lin(xr, wg.dense(dev, e * 512, 512))) * lin(xr, wu.dense(dev, e * 512, 512));
          acc += lin(a, wdn.dense(dev, e * 2048, 2048)).to(at::kFloat) * rw[r][j];
        }
        rows.push_back(acc.to(at::kBFloat16) + shared_of(xr));
      }
      auto ref = at::cat(rows, 0);
      check("moe_out", out, ref, 2e-2);
      auto inj = rnd({4}, 0.3, 1.0);
      auto h2 = h.clone();
      run(1, x.narrow(0, 0, 1), tk_ptr<uint16_t>(inj), tk_ptr<uint16_t>(h2), nullptr);
      check("moe_inject", h2, h + (ref.narrow(0, 0, 1).unsqueeze(1) * inj.view({1, 4, 1})).reshape({1, 8192}),
            2e-2);
    }
    message = o.str();
    if (!bad.empty()) {
      throw std::runtime_error("fused kernels out of tolerance:" + bad + " (" + message + ")");
    }
#else
    (void)device;
    fail("this build has no fused kernels");
#endif
  });
  if (status.code == kOk) {
    status.message = rust::String(message);
  }
  return status;
}

} // namespace tachyon_torch
