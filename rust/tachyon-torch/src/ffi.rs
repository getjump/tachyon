//! The cxx bridge to the ATen forward pass in `torch_bridge.cc`.
//!
//! Entry points do not let exceptions cross cxx: fallible ones report a
//! [`Status`], the accessors that cannot return one warn and return zero or
//! empty, and the plain setters only assign a field.

#[cxx::bridge(namespace = "tachyon_torch")]
pub(crate) mod bridge {
    /// `code` 0 is success; the message carries the C++ error otherwise.
    struct Status {
        code: i32,
        message: String,
    }

    /// One n-gram PLE site, as `tachyon_model::qwen4::config::PleConfig`.
    struct PleSite {
        layer: usize,
        conv_kernel: usize,
        state_len: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        head_dim: usize,
        vocab_sizes: Vec<u64>,
        multipliers: Vec<i64>,
        eos: u32,
    }

    /// The result of one verify pass: how many drafts the model agreed with,
    /// and the tokens it committed (the accepted drafts, then its own next one).
    struct SpecOut {
        accepted: u32,
        tokens: Vec<u32>,
        /// The head's drafts for the next pass; empty without an MTP head.
        drafts: Vec<u32>,
        /// With a DFlash draft: its top-k candidate ids per proposal slot
        /// (`slots * top_k`) and the transition scores `[slots][top_k][top_k]`
        /// of the next block; empty otherwise.
        cands: Vec<u32>,
        scores: Vec<f32>,
    }

    /// A DFlash 2 block draft's shape (`tachyon_model::qwen4::dflash_plan`).
    struct DflashCfg {
        layers: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        eps: f32,
        rope_theta: f32,
        /// Rows a block drafts, the anchor included.
        block: usize,
        /// Sliding window of the draft's attention.
        window: usize,
        causal: bool,
        conv_taps: usize,
        conv_group: usize,
        selector_rank: usize,
        top_k: usize,
        mask_token: u32,
        /// Target layers whose mixer input the draft's context reads.
        capture: Vec<usize>,
    }

    /// The ZAYA text config the forward pass needs, flattened.
    struct ZayaDims {
        hidden: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        vocab: usize,
        eps: f32,
        rope_theta: f32,
        rope_dim: usize,
        n_experts: usize,
        moe_inter: usize,
        router_hidden: usize,
        max_position: usize,
        /// Capture the one-row decode step as a CUDA/HIP graph.
        graph: bool,
        /// Run the graph's step eagerly, on any device (tests).
        graph_body: bool,
        /// One fused RMSNorm op: weight applied before the bf16 rounding.
        fused_norm: bool,
    }

    /// The text config the forward pass needs, flattened.
    struct ModelConfig {
        hidden: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        vocab: usize,
        eps: f32,
        n_experts: usize,
        top_k: usize,
        moe_hidden: usize,
        shared_hidden: usize,
        hc: usize,
        lowrank: usize,
        ple_dim: usize,
        /// Per layer: true for full attention, false for the gated deltanet.
        full_attention: Vec<bool>,
        rope_theta: f32,
        rope_dim: usize,
        lin_key_heads: usize,
        lin_value_heads: usize,
        lin_key_dim: usize,
        lin_value_dim: usize,
        lin_conv_kernel: usize,
        gate_silu: bool,
        group_size: usize,
        bits: usize,
        ple: Vec<PleSite>,
        /// Int4 packed matmuls where the device has them (false: dense bf16).
        int4: bool,
        /// Chunk length of the chunked GatedDeltaNet prefill; 0 = recurrent.
        gdn_chunk: u32,
    }

    unsafe extern "C++" {
        include!("torch_bridge.h");

        type Model;
        type State;

        fn torch_version() -> String;
        fn cuda_available() -> bool;
        fn mps_available() -> bool;

        fn model_new(cfg: &ModelConfig, device: &str, out: &mut UniquePtr<Model>) -> Status;

        /// Registers a checkpoint tensor without copying it.
        ///
        /// # Safety
        /// `data` must stay valid until the model is dropped: the PLE n-gram
        /// tables are read from it at every step, the rest until
        /// [`model_finalize`] returns.
        unsafe fn model_add_tensor(
            model: Pin<&mut Model>,
            name: &str,
            dtype: &str,
            shape: &[i64],
            data: &[u8],
        ) -> Status;

        /// Declares the DFlash draft whose tensors (`dflash.*`) were registered;
        /// call before [`model_finalize`].
        fn model_set_dflash(model: Pin<&mut Model>, cfg: &DflashCfg) -> Status;

        /// Builds the device weights from the registered tensors.
        fn model_finalize(model: Pin<&mut Model>) -> Status;
        fn model_device(model: &Model) -> String;
        /// Bytes of device-resident weights (int4 packs, scales, dense rest).
        fn model_device_bytes(model: &Model) -> u64;
        fn model_summary(model: &Model) -> String;
        fn model_set_gdn_chunk(model: Pin<&mut Model>, chunk: u32) -> Status;

        fn state_new(model: &Model, out: &mut UniquePtr<State>) -> Status;
        /// Rebuilds the caches; a non-zero status leaves the state poisoned
        /// (the next forward or verify reports it until a reset succeeds).
        fn state_reset(state: Pin<&mut State>) -> Status;
        fn state_len(state: &State) -> u64;

        /// Runs `tokens` after the state's tokens. With `want_logits`, fills
        /// `logits` with the last position's f32 logits; always sets `argmax`.
        fn forward(
            model: &Model,
            state: Pin<&mut State>,
            tokens: &[u32],
            want_logits: bool,
            logits: &mut Vec<f32>,
            argmax: &mut u32,
        ) -> Status;

        /// Resets the state and runs `tokens`; `out.tokens[0]` is the first
        /// greedy token and, with an MTP head, `out.drafts` holds `gamma`
        /// drafts after it.
        fn spec_prefill(
            model: &Model,
            state: Pin<&mut State>,
            tokens: &[u32],
            gamma: u32,
            out: &mut SpecOut,
        ) -> Status;

        /// Runs the pending token `cur` and `drafts` through one pass, accepts
        /// the longest prefix of drafts the model agrees with and leaves the
        /// state after it; `out.tokens` has `out.accepted + 1` entries.
        fn spec_verify(
            model: &Model,
            state: Pin<&mut State>,
            cur: u32,
            drafts: &[u32],
            out: &mut SpecOut,
        ) -> Status;

        /// Test hook: the draft's block for `anchor` over the given context rows
        /// (`rows` x taps x hidden, f32 values of bf16) as positions 0 ..
        /// `rows`; fills `out.cands` and `out.scores`. Resets the state.
        fn draft_probe(
            model: &Model,
            state: Pin<&mut State>,
            aux: &[f32],
            rows: u32,
            anchor: u32,
            out: &mut SpecOut,
        ) -> Status;

        /// Int4 pack vs explicit dequantize on `device`; the message holds the
        /// max relative error.
        fn selftest_int4(device: &str) -> Status;

        /// Each fused kernel against the ATen ops it replaces, on random
        /// weights of the supported geometry; the message holds the errors.
        fn selftest_tk(device: &str) -> Status;
    }

    unsafe extern "C++" {
        include!("zaya_bridge.h");

        type ZayaModel;
        type ZayaState;

        fn zaya_model_new(dims: &ZayaDims, device: &str, out: &mut UniquePtr<ZayaModel>) -> Status;

        /// Registers a checkpoint tensor without copying it.
        ///
        /// # Safety
        /// `data` must stay valid until [`zaya_finalize`] returns.
        unsafe fn zaya_add_tensor(
            model: Pin<&mut ZayaModel>,
            name: &str,
            dtype: &str,
            shape: &[i64],
            data: &[u8],
        ) -> Status;

        /// Builds the device weights from the registered tensors.
        fn zaya_finalize(model: Pin<&mut ZayaModel>) -> Status;
        fn zaya_device(model: &ZayaModel) -> String;
        fn zaya_device_bytes(model: &ZayaModel) -> u64;
        fn zaya_summary(model: &ZayaModel) -> String;

        fn zaya_state_new(model: &ZayaModel, out: &mut UniquePtr<ZayaState>) -> Status;
        /// Rebuilds the caches; a non-zero status leaves the state poisoned.
        fn zaya_state_reset(state: Pin<&mut ZayaState>) -> Status;
        fn zaya_state_len(state: &ZayaState) -> u64;
        /// Records the expert each layer picked for every row of the next
        /// forwards (see [`zaya_trace`]).
        fn zaya_state_set_graph(state: Pin<&mut ZayaState>, on: bool) -> Status;
        fn zaya_set_fused_norm(model: Pin<&mut ZayaModel>, on: bool);
        fn zaya_set_trace(state: Pin<&mut ZayaState>, on: bool);
        /// The experts of the last traced forward, layer-major `[layers][rows]`.
        fn zaya_trace(state: &ZayaState) -> Vec<i32>;

        /// Runs `tokens` after the state's tokens. Fills `logits` with the f32
        /// logits of the last `tail_rows` rows (row-major); always sets `argmax`
        /// to the greedy token after the last row.
        fn zaya_forward(
            model: &ZayaModel,
            state: Pin<&mut ZayaState>,
            tokens: &[u32],
            tail_rows: u32,
            logits: &mut Vec<f32>,
            argmax: &mut u32,
        ) -> Status;
    }
}
