//! Architecture names declared by checkpoint configs and the models each loader implements.

use serde_json::Value;

/// A family a checkpoint can identify. The facts about each family live in
/// [`SPECS`]; adding a family is one variant here and one entry there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Qwen4,
    Zaya,
    /// Qwen3.5 dense text models (the vision tower is not read).
    Qwen35,
    /// Muse Glimmer dense text models, served from a `Q4_K` GGUF (the vision
    /// tower is not read).
    MuseGlimmer,
}

/// A way this build can serve a checkpoint. The CLI, the mesh and the
/// desktop each pick the [`serving`] set of their backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Mlx,
    Torch,
    Portable,
    Mesh,
}

/// Everything the crates that cannot depend on the model crate need to know
/// about a family: the names its checkpoints declare, where it is served and
/// how the desktop recognizes a usable cached checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub architecture: Architecture,
    /// Stable identifier for logs, registry keys and model ids.
    #[allow(dead_code)] // the desktop compiles this file and never reads it
    pub id: &'static str,
    /// `config.json` `architectures` entries that name this family.
    pub names: &'static [&'static str],
    /// The backends that have a loader for it. Each backend's loader in
    /// `tachyon-cli` matches on [`Architecture`] exhaustively.
    pub backends: &'static [Backend],
    /// The quantization bits of a cached checkpoint the engine loads as is
    /// (`None`: an unquantized checkpoint the engine quantizes on load).
    pub cache_bits: Option<u8>,
    /// Whether the memory planner and the speed table describe this family.
    pub memory_plan: bool,
}

/// The one table of families. Every other list, name and rule in the
/// workspace derives from it.
pub const SPECS: &[Spec] = &[
    Spec {
        architecture: Architecture::Qwen4,
        id: "qwen4",
        names: &["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"],
        backends: &[
            Backend::Mlx,
            Backend::Torch,
            Backend::Portable,
            Backend::Mesh,
        ],
        cache_bits: Some(4),
        memory_plan: true,
    },
    Spec {
        architecture: Architecture::Zaya,
        id: "zaya",
        names: &["ZayaForCausalLM"],
        backends: &[Backend::Mlx, Backend::Torch],
        cache_bits: None,
        memory_plan: false,
    },
    Spec {
        architecture: Architecture::Qwen35,
        id: "qwen35",
        names: &["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"],
        backends: &[Backend::Portable],
        cache_bits: Some(4),
        memory_plan: false,
    },
    Spec {
        architecture: Architecture::MuseGlimmer,
        id: "glimmer",
        names: &["MuseGlimmerForConditionalGeneration"],
        backends: &[Backend::Mlx, Backend::Portable],
        cache_bits: None,
        memory_plan: false,
    },
];

impl Architecture {
    /// Every family a checkpoint can identify.
    pub fn all() -> impl Iterator<Item = Architecture> {
        SPECS.iter().map(|spec| spec.architecture)
    }

    /// This family's entry in [`SPECS`].
    pub fn spec(self) -> &'static Spec {
        SPECS
            .iter()
            .find(|spec| spec.architecture == self)
            .expect("every Architecture variant has a SPECS entry")
    }

    /// The `architectures` names of this family's checkpoints.
    pub fn names(self) -> &'static [&'static str] {
        self.spec().names
    }

    /// Stable identifier for logs, registry keys and model ids.
    #[allow(dead_code)] // unused in the desktop, which compiles this file
    pub fn id(self) -> &'static str {
        self.spec().id
    }

    /// The family whose [`id`](Self::id) is `id`.
    #[allow(dead_code)] // unused in the desktop, which compiles this file
    pub fn from_id(id: &str) -> Option<Self> {
        Self::all().find(|family| family.id() == id)
    }

    /// Whether `backend` can serve this family.
    pub fn served_on(self, backend: Backend) -> bool {
        self.spec().backends.contains(&backend)
    }

    /// Whether the memory planner and the speed table describe this family.
    pub fn memory_plan(self) -> bool {
        self.spec().memory_plan
    }
}

/// The families `backend` can serve, in [`SPECS`] order.
pub fn serving(backend: Backend) -> Vec<Architecture> {
    Architecture::all()
        .filter(|family| family.served_on(backend))
        .collect()
}

pub fn identify<'a>(
    names: impl Iterator<Item = &'a str>,
    supported: &[Architecture],
) -> Option<Architecture> {
    let mut known =
        names.filter_map(|name| Architecture::all().find(|a| a.names().contains(&name)));
    let family = known.next()?;
    // Aliases can describe one model, but two different families cannot.
    (supported.contains(&family) && known.all(|a| a == family)).then_some(family)
}

pub fn require(config: &Value, supported: &[Architecture]) -> Result<Architecture, String> {
    identify(names(config), supported).ok_or_else(|| {
        let choices: Vec<_> = supported
            .iter()
            .flat_map(|a| a.names().iter().copied())
            .collect();
        format!(
            "unsupported checkpoint architecture: config.json architectures = {}; supported: {}",
            config["architectures"],
            if choices.is_empty() {
                "none".into()
            } else {
                choices.join(", ")
            }
        )
    })
}

pub fn names(config: &Value) -> impl Iterator<Item = &str> {
    config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen3_5_is_portable_only() {
        let cfg = json!({"architectures": ["Qwen3_5ForConditionalGeneration"]});
        assert_eq!(
            require(&cfg, &serving(Backend::Portable)).unwrap(),
            Architecture::Qwen35
        );
        for other in [Backend::Mlx, Backend::Torch, Backend::Mesh] {
            assert!(require(&cfg, &serving(other)).is_err());
        }
        let mixed = json!({"architectures": ["Qwen3_5ForCausalLM", "Qwen4MoeForCausalLM"]});
        assert!(require(&mixed, &serving(Backend::Portable)).is_err());
    }

    #[test]
    fn muse_glimmer_runs_on_mlx_and_the_portable_backend() {
        let cfg = json!({"architectures": ["MuseGlimmerForConditionalGeneration"]});
        for backend in [Backend::Mlx, Backend::Portable] {
            assert_eq!(
                require(&cfg, &serving(backend)).unwrap(),
                Architecture::MuseGlimmer
            );
        }
        for other in [Backend::Torch, Backend::Mesh] {
            assert!(require(&cfg, &serving(other)).is_err());
        }
    }

    #[test]
    fn recognized_classes_are_backend_specific() {
        for class in ["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"] {
            let cfg = json!({"architectures": [class]});
            let qwen4 = [Architecture::Qwen4];
            assert_eq!(require(&cfg, &qwen4).unwrap(), Architecture::Qwen4);
            assert_eq!(
                require(&cfg, &serving(Backend::Mlx)).unwrap(),
                Architecture::Qwen4
            );
        }
        let cfg = json!({"architectures": ["ZayaForCausalLM"]});
        assert_eq!(
            require(&cfg, &serving(Backend::Mlx)).unwrap(),
            Architecture::Zaya
        );
        assert_eq!(
            require(&cfg, &serving(Backend::Torch)).unwrap(),
            Architecture::Zaya
        );
        assert_eq!(
            serving(Backend::Portable),
            [
                Architecture::Qwen4,
                Architecture::Qwen35,
                Architecture::MuseGlimmer
            ]
        );
        assert_eq!(serving(Backend::Mesh), [Architecture::Qwen4]);
        let error = require(&cfg, &serving(Backend::Portable)).unwrap_err();
        let (_, choices) = error.split_once("supported: ").unwrap();
        assert!(choices.contains("Qwen4MoeForConditionalGeneration"));
        assert!(!choices.contains("ZayaForCausalLM"));
    }

    /// Fails to compile when a variant is added without being listed here;
    /// the next test then requires its `SPECS` entry.
    fn variants() -> [Architecture; 4] {
        fn listed(a: Architecture) {
            match a {
                Architecture::Qwen4
                | Architecture::Zaya
                | Architecture::Qwen35
                | Architecture::MuseGlimmer => {}
            }
        }
        let all = [
            Architecture::Qwen4,
            Architecture::Zaya,
            Architecture::Qwen35,
            Architecture::MuseGlimmer,
        ];
        all.into_iter().for_each(listed);
        all
    }

    #[test]
    fn every_architecture_has_one_spec_and_stable_id() {
        assert_eq!(SPECS.len(), variants().len());
        for family in variants() {
            let entries = SPECS.iter().filter(|s| s.architecture == family).count();
            assert_eq!(entries, 1, "{family:?} has {entries} SPECS entries");
            assert!(Architecture::all().any(|a| a == family));
        }
        let ids: std::collections::BTreeSet<_> = SPECS.iter().map(|s| s.id).collect();
        assert_eq!(ids.len(), SPECS.len(), "duplicate ids");
        for family in Architecture::all() {
            assert_eq!(Architecture::from_id(family.id()), Some(family));
            assert!(!family.names().is_empty());
            assert!(
                !family.spec().backends.is_empty(),
                "{family:?} is served nowhere"
            );
        }
        assert_eq!(Architecture::from_id("qwen2"), None);
    }

    #[test]
    fn no_name_belongs_to_two_families() {
        let mut seen = std::collections::BTreeSet::new();
        for spec in SPECS {
            for name in spec.names {
                assert!(seen.insert(*name), "{name} declared twice");
            }
        }
    }

    #[test]
    fn model_type_is_not_a_fallback_for_missing_or_unknown_architectures() {
        for cfg in [
            json!({"model_type": "zaya"}),
            json!({"architectures": []}),
            json!({"architectures": ["Qwen4MoeForSequenceClassification"]}),
            json!({"architectures": ["Qwen4MoeForCausalLM", "ZayaForCausalLM"]}),
        ] {
            assert!(require(&cfg, &serving(Backend::Mlx)).is_err());
        }
    }
}
