#pragma once

#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace tachyon_torch {

struct Status;
struct ModelConfig;
struct PleSite;
struct SpecOut;
struct DflashCfg;

/// Device weights and config of one loaded checkpoint (pimpl: no ATen in this
/// header, so the cxx-generated code compiles without libtorch's headers).
class Model {
 public:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  ~Model();
  Impl& impl();
  const Impl& impl() const;

 private:
  std::unique_ptr<Impl> impl_;
};

/// Caches of one sequence: KV for full attention, conv + recurrent state for
/// the deltanet, conv state + n-gram history for the PLE site.
class State {
 public:
  struct Impl;
  explicit State(std::unique_ptr<Impl> impl);
  ~State();
  Impl& impl();
  const Impl& impl() const;

 private:
  std::unique_ptr<Impl> impl_;
};

rust::String torch_version();
bool cuda_available();
bool mps_available();

Status model_new(const ModelConfig& cfg, rust::Str device, std::unique_ptr<Model>& out);
Status model_add_tensor(
    Model& model,
    rust::Str name,
    rust::Str dtype,
    rust::Slice<const int64_t> shape,
    rust::Slice<const uint8_t> data);
Status model_set_dflash(Model& model, const DflashCfg& cfg);
Status model_finalize(Model& model);
rust::String model_device(const Model& model);
uint64_t model_device_bytes(const Model& model);
rust::String model_summary(const Model& model);
Status model_set_gdn_chunk(Model& model, uint32_t chunk);

Status state_new(const Model& model, std::unique_ptr<State>& out);
Status state_reset(State& state);
uint64_t state_len(const State& state);

Status forward(
    const Model& model,
    State& state,
    rust::Slice<const uint32_t> tokens,
    bool want_logits,
    rust::Vec<float>& logits,
    uint32_t& argmax);

Status spec_prefill(
    const Model& model,
    State& state,
    rust::Slice<const uint32_t> tokens,
    uint32_t gamma,
    SpecOut& out);

Status spec_verify(
    const Model& model,
    State& state,
    uint32_t cur,
    rust::Slice<const uint32_t> drafts,
    SpecOut& out);

Status draft_probe(
    const Model& model,
    State& state,
    rust::Slice<const float> aux,
    uint32_t rows,
    uint32_t anchor,
    SpecOut& out);

Status selftest_int4(rust::Str device);
Status selftest_tk(rust::Str device);

} // namespace tachyon_torch
