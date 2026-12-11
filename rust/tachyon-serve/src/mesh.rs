//! [`Introspect`] for the mesh head: the plan, per-stage timing and link
//! bytes, and a reset of the sequence in every stage.

use serde_json::{Value, json};
use tachyon_mesh::PipelineGraph;

use crate::introspect::Introspect;

impl Introspect for PipelineGraph {
    fn backend_name(&self) -> &'static str {
        "mesh"
    }

    fn runtime(&self) -> Value {
        json!({
            "backend": "mesh",
            "mesh": self.stats_json(),
        })
    }

    fn cached_tokens(&self) -> u32 {
        PipelineGraph::cached_tokens(self) as u32
    }

    fn clear_prefix_cache(&mut self) -> Result<Value, String> {
        let tokens = PipelineGraph::cached_tokens(self);
        self.reset().map_err(|e| e.to_string())?;
        Ok(json!({ "cleared_tokens": tokens }))
    }
}
