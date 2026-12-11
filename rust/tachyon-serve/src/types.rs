//! Wire-level shared pieces: content parts, roles, stop sequences.

use serde::Deserialize;

use crate::backend::{ReasoningEffort, Role, Thinking};
use crate::error::ApiError;

/// Parse an OpenAI/Responses `reasoning_effort` spelling into the canonical
/// enum, with a protocol-shaped error on unknown values.
pub fn reasoning_effort(value: &str, param: &str) -> Result<ReasoningEffort, ApiError> {
    ReasoningEffort::parse(value).ok_or_else(|| {
        ApiError::invalid_request(
            format!(
                "'{value}' is not a valid reasoning effort (none, minimal, low, medium, high, xhigh, max)"
            ),
            param,
        )
        .with_code("invalid_reasoning_effort")
    })
}

/// Effort-based thinking control for OpenAI Chat and Responses.
pub fn thinking_from_effort(value: &str, param: &str) -> Result<Thinking, ApiError> {
    Ok(Thinking::with_effort(reasoning_effort(value, param)?))
}

/// Message content as either a plain string or an array of typed parts.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ContentIn {
    Text(String),
    Parts(Vec<PartIn>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct PartIn {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl ContentIn {
    /// Flatten to text. Non-text parts are rejected instead of silently dropped.
    pub fn into_text(self, param: &str) -> Result<String, ApiError> {
        match self {
            ContentIn::Text(text) => Ok(text),
            ContentIn::Parts(parts) => {
                let mut out = String::new();
                for (i, part) in parts.into_iter().enumerate() {
                    if !matches!(part.kind.as_str(), "text" | "input_text" | "output_text") {
                        return Err(ApiError::unsupported_content(
                            &part.kind,
                            &format!("{param}[{i}].type"),
                        ));
                    }
                    let text = part.text.ok_or_else(|| {
                        ApiError::invalid_request(
                            "text content part is missing a 'text' field",
                            format!("{param}[{i}].text"),
                        )
                    })?;
                    out.push_str(&text);
                }
                Ok(out)
            }
        }
    }
}

/// Roles accepted on the wire.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoleIn {
    System,
    Developer,
    User,
    Assistant,
    Tool,
    Function,
}

impl RoleIn {
    pub fn name(self) -> &'static str {
        match self {
            RoleIn::System => "system",
            RoleIn::Developer => "developer",
            RoleIn::User => "user",
            RoleIn::Assistant => "assistant",
            RoleIn::Tool => "tool",
            RoleIn::Function => "function",
        }
    }

    /// Tool results are text; the engine renders them as a tool turn.
    pub fn to_role(self, _param: &str) -> Result<Role, ApiError> {
        match self {
            RoleIn::System => Ok(Role::System),
            RoleIn::Developer => Ok(Role::Developer),
            RoleIn::User => Ok(Role::User),
            RoleIn::Assistant => Ok(Role::Assistant),
            RoleIn::Tool | RoleIn::Function => Ok(Role::Tool),
        }
    }
}

/// `stop` as either a single string or a list.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    One(String),
    Many(Vec<String>),
}

pub fn stop_sequences(
    stop: Option<StopSpec>,
    stop_sequences: Option<Vec<String>>,
    param: &str,
) -> Result<Vec<String>, ApiError> {
    let list = match (stop, stop_sequences) {
        (Some(StopSpec::One(s)), _) => vec![s],
        (Some(StopSpec::Many(v)), _) => v,
        (None, Some(v)) => v,
        (None, None) => Vec::new(),
    };
    if list.len() > 4 {
        return Err(
            ApiError::invalid_request("at most 4 stop sequences are supported", param)
                .with_code("invalid_stop"),
        );
    }
    if list.iter().any(|s| s.is_empty()) {
        return Err(
            ApiError::invalid_request("stop sequences must not be empty", param)
                .with_code("invalid_stop"),
        );
    }
    Ok(list)
}
