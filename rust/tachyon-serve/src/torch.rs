//! [`Introspect`] for the torch backend: runtime state. Probes, steering,
//! ablation and the prefix cache stay with `mlx`: every prefill starts the
//! sequence over.

use serde_json::{Value, json};
use tachyon_torch::TorchGraph;

use crate::introspect::Introspect;

impl Introspect for TorchGraph {
    fn backend_name(&self) -> &'static str {
        "torch"
    }

    fn runtime(&self) -> Value {
        let model = self.model();
        let c = model.config();
        json!({
            "backend": "torch",
            "torch_version": tachyon_torch::torch_version(),
            "device": model.device_name(),
            "summary": model.summary(),
            "device_bytes": model.device_bytes(),
            "model": {
                "layers": c.n_layers,
                "hidden": c.hidden,
                "experts": c.n_experts,
                "top_k": c.top_k,
                "vocab": c.vocab,
            },
            "sequence": { "tokens": self.len() },
        })
    }
}
