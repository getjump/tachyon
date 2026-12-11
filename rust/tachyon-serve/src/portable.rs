//! [`Introspect`] for the portable backend: runtime state and a reset of its
//! sequence cache. Probes, steering and ablation stay MLX-only.

use serde_json::{Value, json};
use tachyon_portable::PortableGraph;

use crate::introspect::Introspect;

impl Introspect for PortableGraph {
    fn backend_name(&self) -> &'static str {
        "portable"
    }

    fn runtime(&self) -> Value {
        let c = self.config();
        json!({
            "backend": "portable",
            "kernels": self.kernels().name(),
            "device": self.kernels().device(),
            "kernel_sets": tachyon_portable::available(),
            "model": {
                "layers": c.n_layers,
                "hidden": c.hidden,
                "experts": c.n_experts,
                "top_k": c.top_k,
                "vocab": c.vocab,
            },
            "sequence": {
                "tokens": PortableGraph::cached_tokens(self),
                "state_bytes": self.state_bytes(),
            },
        })
    }

    fn cached_tokens(&self) -> u32 {
        self.reused_tokens() as u32
    }

    fn clear_prefix_cache(&mut self) -> Result<Value, String> {
        let tokens = PortableGraph::cached_tokens(self);
        self.reset();
        Ok(json!({ "cleared_tokens": tokens }))
    }
}
