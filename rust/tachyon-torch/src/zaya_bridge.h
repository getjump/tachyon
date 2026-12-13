#pragma once

#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace tachyon_torch {

struct Status;
struct ZayaDims;

/// Device weights of one ZAYA checkpoint (pimpl: no ATen in this header).
class ZayaModel {
 public:
  struct Impl;
  explicit ZayaModel(std::unique_ptr<Impl> impl);
  ~ZayaModel();
  Impl& impl();
  const Impl& impl() const;

 private:
  std::unique_ptr<Impl> impl_;
};

/// Caches of one sequence: per layer the KV rows, the two pre-conv q/k rows
/// and the delayed value row of the CCA attention.
class ZayaState {
 public:
  struct Impl;
  explicit ZayaState(std::unique_ptr<Impl> impl);
  ~ZayaState();
  Impl& impl();
  const Impl& impl() const;

 private:
  std::unique_ptr<Impl> impl_;
};

Status zaya_model_new(const ZayaDims& dims, rust::Str device, std::unique_ptr<ZayaModel>& out);
Status zaya_add_tensor(
    ZayaModel& model,
    rust::Str name,
    rust::Str dtype,
    rust::Slice<const int64_t> shape,
    rust::Slice<const uint8_t> data);
Status zaya_finalize(ZayaModel& model);
rust::String zaya_device(const ZayaModel& model);
uint64_t zaya_device_bytes(const ZayaModel& model);
rust::String zaya_summary(const ZayaModel& model);

Status zaya_state_new(const ZayaModel& model, std::unique_ptr<ZayaState>& out);
Status zaya_state_reset(ZayaState& state);
uint64_t zaya_state_len(const ZayaState& state);
Status zaya_state_set_graph(ZayaState& state, bool on);
void zaya_set_fused_norm(ZayaModel& model, bool on);
void zaya_set_trace(ZayaState& state, bool on);
rust::Vec<int32_t> zaya_trace(const ZayaState& state);

Status zaya_forward(
    const ZayaModel& model,
    ZayaState& state,
    rust::Slice<const uint32_t> tokens,
    uint32_t tail_rows,
    rust::Vec<float>& logits,
    uint32_t& argmax);

} // namespace tachyon_torch
