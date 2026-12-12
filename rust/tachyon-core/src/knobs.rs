//! The registry of every `TACHYON_*` environment variable the product reads
//! ([`all`], from `knobs.json`): its kind, default, role, whether it is
//! stable and whether it changes the output bits. `tachyon-cli knobs` prints
//! it; `tests/knobs_sync.rs` keeps it equal to the names the sources read and
//! the docs mention.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Version of the JSON that [`report`] produces.
pub const SCHEMA: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Bool,
    Int,
    Float,
    Enum,
    Text,
    Path,
    Json,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Speed or memory only; the best value depends on the machine or load.
    Tune,
    /// Turns a capability on or off, or picks one.
    Feature,
    Path,
    /// Never printed: [`report`] shows only whether it is set.
    Secret,
    Debug,
    Test,
    /// Read when the crates are built, not at run time.
    Build,
    Internal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stability {
    /// Documented and kept across releases.
    Stable,
    /// May change or go away; measure before relying on it.
    Experimental,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Numerics {
    /// Output bits stay the same at every value.
    Exact,
    /// Some values change the output bits.
    Changes,
    /// Does not touch the computation.
    None,
}

/// When the value is read, so when a change takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Read {
    Build,
    Startup,
    Load,
    Request,
    Call,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Knob {
    pub name: String,
    pub kind: Kind,
    /// `[min, max]` of an `int` or `float`; `None` leaves that side open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[Option<f64>; 2]>,
    /// The accepted words of an `enum`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<String>>,
    /// The value, or the behaviour, when unset; `None`: off or absent.
    pub default: Option<String>,
    pub role: Role,
    pub stability: Stability,
    pub numerics: Numerics,
    pub read: Read,
    /// `mlx`, `portable`, `torch`, `mesh`, `desktop` or `any`.
    pub backends: Vec<String>,
    /// The MCP `toggle` that changes it in a running server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live: Option<String>,
    pub summary: String,
}

/// Variables that are no longer read, with the one that took over.
pub const MOVED: &[(&str, &str)] = &[
    ("TACHYON_ANE_LIB", "TACHYON_ANE_DIR"),
    ("TACHYON_MOE_CACHE", "TACHYON_MEM_BUDGET"),
    ("TACHYON_MOE_CACHE_GB", "TACHYON_MEM_BUDGET"),
    ("TACHYON_MOE_FUSED", "TACHYON_FUSED"),
    ("TACHYON_MOE_READ_THREADS", "TACHYON_IO_THREADS"),
    ("TACHYON_ZAYA_COMPILE", "TACHYON_FUSED"),
    ("TACHYON_ZAYA_FUSED", "TACHYON_FUSED"),
    ("TACHYON_ZAYA_GATHER", "TACHYON_FUSED"),
];

const SOURCE: &str = include_str!("knobs.json");

/// Every registered variable, sorted by name.
pub fn all() -> &'static [Knob] {
    static ALL: OnceLock<Vec<Knob>> = OnceLock::new();
    ALL.get_or_init(|| parse(SOURCE).expect("knobs.json"))
}

/// The registry in `text` (the format of `knobs.json`).
pub fn parse(text: &str) -> Result<Vec<Knob>, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}

pub fn find(name: &str) -> Option<&'static Knob> {
    all()
        .binary_search_by(|k| k.name.as_str().cmp(name))
        .ok()
        .map(|i| &all()[i])
}

impl Knob {
    /// Whether `value` has this knob's kind (and range or words). Bools take
    /// `0`, `1`, `true`, `false`, `on`, `off`, `yes` and `no`.
    pub fn check(&self, value: &str) -> Result<(), String> {
        let v = value.trim();
        let in_range = |x: f64| match self.range {
            Some([lo, hi]) => lo.is_none_or(|lo| x >= lo) && hi.is_none_or(|hi| x <= hi),
            None => true,
        };
        let ok = match self.kind {
            Kind::Bool => matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "1" | "true" | "false" | "on" | "off" | "yes" | "no"
            ),
            Kind::Int => v.parse::<i64>().is_ok_and(|x| in_range(x as f64)),
            Kind::Float => v.parse::<f64>().is_ok_and(|x| x.is_finite() && in_range(x)),
            Kind::Enum => self
                .values
                .as_ref()
                .is_some_and(|words| words.iter().any(|w| w.eq_ignore_ascii_case(v))),
            Kind::Json => serde_json::from_str::<Value>(v).is_ok(),
            Kind::Text | Kind::Path => true,
        };
        if ok {
            Ok(())
        } else {
            Err(format!(
                "{}={value:?} is not {}",
                self.name,
                self.expected()
            ))
        }
    }

    fn expected(&self) -> String {
        let range = match self.range {
            Some([lo, hi]) => format!(
                " in {}..{}",
                lo.map_or(String::new(), |x| x.to_string()),
                hi.map_or(String::new(), |x| x.to_string())
            ),
            None => String::new(),
        };
        match self.kind {
            Kind::Bool => "a bool (0 or 1)".into(),
            Kind::Int => format!("an integer{range}"),
            Kind::Float => format!("a number{range}"),
            Kind::Enum => format!(
                "one of {}",
                self.values.as_deref().unwrap_or(&[]).join(", ")
            ),
            Kind::Json => "JSON".into(),
            Kind::Text | Kind::Path => "text".into(),
        }
    }
}

/// Problems with the `TACHYON_*` variables among `vars`: names the registry
/// does not know (with the variable that took over, if one did) and values
/// [`Knob::check`] refuses. Empty values count as unset.
pub fn problems(vars: impl IntoIterator<Item = (String, String)>) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in vars {
        if !name.starts_with("TACHYON_") || value.trim().is_empty() {
            continue;
        }
        match find(&name) {
            Some(knob) => {
                if let Err(why) = knob.check(&value) {
                    out.push(why);
                }
            }
            None => match MOVED.iter().find(|(old, _)| *old == name) {
                Some((_, new)) => out.push(format!("{name} is no longer read; see {new}")),
                None => out.push(format!("{name} is not a tachyon variable")),
            },
        }
    }
    out.sort();
    out
}

/// The registry as JSON, each knob with its `value` in `vars` when set
/// (`"set"` for a secret).
pub fn report(vars: impl IntoIterator<Item = (String, String)>) -> Value {
    let set: std::collections::HashMap<String, String> = vars.into_iter().collect();
    let knobs: Vec<Value> = all()
        .iter()
        .map(|k| {
            let mut v = serde_json::to_value(k).expect("knob serializes");
            if let Some(value) = set.get(&k.name).filter(|v| !v.is_empty()) {
                v["value"] = if k.role == Role::Secret {
                    json!("set")
                } else {
                    json!(value)
                };
            }
            v
        })
        .collect();
    json!({ "schema": SCHEMA, "knobs": knobs })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knob(name: &str) -> &'static Knob {
        find(name).unwrap_or_else(|| panic!("{name} registered"))
    }

    #[test]
    fn registry_parses_sorted_and_unique() {
        let names: Vec<&str> = all().iter().map(|k| k.name.as_str()).collect();
        assert!(
            names.windows(2).all(|w| w[0] < w[1]),
            "sorted, no duplicates"
        );
        for k in all() {
            assert!(k.name.starts_with("TACHYON_"), "{}", k.name);
            assert_eq!(
                k.kind == Kind::Enum,
                k.values.is_some(),
                "{}: values only for enums",
                k.name
            );
            assert!(
                k.range.is_none() || matches!(k.kind, Kind::Int | Kind::Float),
                "{}: range only for numbers",
                k.name
            );
            assert!(!k.summary.is_empty(), "{}", k.name);
        }
        for (old, new) in MOVED {
            assert!(find(old).is_none(), "{old} moved but registered");
            assert!(find(new).is_some(), "{new} not registered");
        }
    }

    #[test]
    fn values_are_checked_by_kind() {
        assert!(knob("TACHYON_FUSED").check("0").is_ok());
        assert!(knob("TACHYON_FUSED").check("maybe").is_err());
        assert!(knob("TACHYON_IO_THREADS").check("16").is_ok());
        assert!(knob("TACHYON_IO_THREADS").check("0").is_err());
        assert!(knob("TACHYON_IO_THREADS").check("many").is_err());
        assert!(knob("TACHYON_MEM_BUDGET").check("12.5").is_ok());
        assert!(knob("TACHYON_MEM_BUDGET").check("-1").is_err());
        assert!(knob("TACHYON_MOE_POLICY").check("LFU").is_ok());
        assert!(knob("TACHYON_MOE_POLICY").check("fifo").is_err());
    }

    #[test]
    fn problems_name_unknown_moved_and_bad_values() {
        let vars = [
            ("TACHYON_MOE_CACHE", "1"),
            ("TACHYON_NOT_A_KNOB", "1"),
            ("TACHYON_IO_THREADS", "many"),
            ("TACHYON_FUSED", "0"),
            ("TACHYON_QSA", ""),
            ("HOME", "/"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()));
        let found = problems(vars);
        assert_eq!(found.len(), 3, "{found:?}");
        assert!(found.iter().any(|p| p.contains("TACHYON_MEM_BUDGET")));
        assert!(
            found
                .iter()
                .any(|p| p.contains("TACHYON_NOT_A_KNOB is not"))
        );
        assert!(found.iter().any(|p| p.starts_with("TACHYON_IO_THREADS=")));
    }

    #[test]
    fn report_hides_secrets() {
        let vars = [("TACHYON_MCP_TOKEN", "s3cret"), ("TACHYON_FUSED", "0")]
            .map(|(k, v)| (k.to_string(), v.to_string()));
        let r = report(vars);
        assert_eq!(r["schema"], SCHEMA);
        let by_name = |n: &str| {
            r["knobs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|k| k["name"] == n)
                .cloned()
                .unwrap()
        };
        assert_eq!(by_name("TACHYON_MCP_TOKEN")["value"], "set");
        assert_eq!(by_name("TACHYON_FUSED")["value"], "0");
        assert!(by_name("TACHYON_QSA").get("value").is_none());
        assert!(!r.to_string().contains("s3cret"));
    }
}
