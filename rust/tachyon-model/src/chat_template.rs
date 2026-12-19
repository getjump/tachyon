//! Sandboxed chat-template renderer.
//!
//! Qwen ships its prompt shape as a Jinja template (`chat_template.jinja`) that
//! HF evaluates as Python. Attacker-controlled `tokenizer_config.json` can put
//! `__import__` in that template and run code (SSTI, CVSS 9.8). This module
//! renders the same *text* chat shape with a fixed Rust interpreter over typed
//! data:
//!
//! - no template string is ever evaluated: no Jinja, no Python, no globals,
//!   no attribute access, no callables, no filters;
//! - the constructs are the ones listed here ([`Role`], [`Content`],
//!   [`Message`], [`ToolSpec`], [`ToolCall`], [`ReasoningEffort`]). Anything
//!   else — an unknown role, content part, effort or tool shape — returns a
//!   typed [`TemplateError`], never a guess;
//! - every data field is escaped, so message text cannot introduce a
//!   `<|im_start|>`/`<|im_end|>` control token (see [`escape_data`]);
//! - rendered output is capped at [`MAX_RENDER_BYTES`].
//!
//! Divergence from the Jinja template is deliberate and fail-closed: a content
//! mapping (non-text, non-list) is an error here instead of `| tojson`; media
//! parts render fixed tokens; tool-result reordering by `tool_call_id` is not
//! implemented, so tool messages render in input order. Tool calls and
//! reasoning are data: they are copied into the prompt, never executed.
//!
//! The supported subset is byte-identical to the Jinja template for text-only
//! single-turn prompts (see the `unit_chat_template` testkit suite).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

/// Maximum rendered prompt size, in bytes.
pub const MAX_RENDER_BYTES: usize = 8 << 20;

/// A typed, fail-closed template error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateError {
    /// The message is not an object or has no `role`.
    MessageShape(String),
    /// The role is not one of system, developer, user, assistant, tool.
    UnknownRole(String),
    /// A content part has an unsupported type.
    UnknownContentPart(String),
    /// The reasoning effort is not one of xhigh, high, low, off.
    UnknownEffort(String),
    /// A tool spec, tool call or argument list has an unsupported shape.
    UnsupportedTool(String),
    /// `enable_thinking` and `reasoning_effort` disagree.
    ConflictingThinking {
        enable_thinking: bool,
        reasoning_effort: ReasoningEffort,
    },
    /// Rendered output would exceed [`MAX_RENDER_BYTES`].
    TooLarge { limit: usize },
}

impl TemplateError {
    /// Stable machine code for an API layer mapping this error to HTTP 400.
    pub fn code(&self) -> &'static str {
        match self {
            TemplateError::MessageShape(_) => "message_shape",
            TemplateError::UnknownRole(_) => "unknown_role",
            TemplateError::UnknownContentPart(_) => "unknown_content_part",
            TemplateError::UnknownEffort(_) => "unknown_effort",
            TemplateError::UnsupportedTool(_) => "unsupported_tool",
            TemplateError::ConflictingThinking { .. } => "conflicting_thinking",
            TemplateError::TooLarge { .. } => "too_large",
        }
    }
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TemplateError::MessageShape(s) => write!(f, "invalid message: {s}"),
            TemplateError::UnknownRole(s) => write!(
                f,
                "unexpected message role {s:?}; supported roles are system, developer, user, assistant and tool"
            ),
            TemplateError::UnknownContentPart(s) => write!(
                f,
                "unexpected content part type {s:?}; supported types are text, image, image_url, video, video_url, audio and audio_url"
            ),
            TemplateError::UnknownEffort(s) => write!(
                f,
                "unexpected reasoning effort {s:?}; supported efforts are xhigh, high, low and off"
            ),
            TemplateError::UnsupportedTool(s) => write!(f, "unsupported tool: {s}"),
            TemplateError::ConflictingThinking {
                enable_thinking,
                reasoning_effort,
            } => write!(
                f,
                "conflicting thinking settings: enable_thinking={enable_thinking} with reasoning_effort={}",
                reasoning_effort.as_str()
            ),
            TemplateError::TooLarge { limit } => {
                write!(f, "rendered prompt exceeds {limit} bytes")
            }
        }
    }
}

impl std::error::Error for TemplateError {}

/// A message role. `developer` renders as `system`, as in the Qwen template.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    #[default]
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    /// Every supported role.
    pub const ALL: [Role; 5] = [
        Role::System,
        Role::Developer,
        Role::User,
        Role::Assistant,
        Role::Tool,
    ];

    /// Parse a role string from a chat request.
    pub fn parse(s: &str) -> Result<Self, TemplateError> {
        match s {
            "system" => Ok(Role::System),
            "developer" => Ok(Role::Developer),
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            "tool" => Ok(Role::Tool),
            other => Err(TemplateError::UnknownRole(other.to_string())),
        }
    }

    /// The role name this role emits into the prompt.
    pub const fn rendered(self) -> &'static str {
        match self {
            Role::System | Role::Developer => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Reasoning effort, the only knob the system line exposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReasoningEffort {
    XHigh,
    High,
    /// A step only Muse Glimmer's template has; the other families round it
    /// up to `High`.
    Medium,
    Low,
    Off,
}

impl ReasoningEffort {
    /// Every effort the Qwen-shape families support, in template order.
    pub const ALL: [ReasoningEffort; 4] = [
        ReasoningEffort::XHigh,
        ReasoningEffort::High,
        ReasoningEffort::Low,
        ReasoningEffort::Off,
    ];

    /// Parse an effort string from a request.
    pub fn parse(s: &str) -> Result<Self, TemplateError> {
        match s {
            "xhigh" => Ok(ReasoningEffort::XHigh),
            "high" => Ok(ReasoningEffort::High),
            "medium" => Ok(ReasoningEffort::Medium),
            "low" => Ok(ReasoningEffort::Low),
            "off" => Ok(ReasoningEffort::Off),
            other => Err(TemplateError::UnknownEffort(other.to_string())),
        }
    }

    /// The effort name this effort emits into the prompt.
    pub const fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }
}

/// One content part of a multimodal message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Image,
    Video,
    Audio,
}

impl ContentPart {
    /// Parse one OpenAI content part. Unknown types fail closed.
    pub fn from_json(value: &Value) -> Result<Self, TemplateError> {
        match value {
            Value::String(s) => Ok(ContentPart::Text(s.clone())),
            Value::Object(map) => {
                let kind = map.get("type").and_then(Value::as_str);
                match kind {
                    Some("text") => Ok(ContentPart::Text(
                        map.get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    )),
                    Some("image") | Some("image_url") => Ok(ContentPart::Image),
                    Some("video") | Some("video_url") => Ok(ContentPart::Video),
                    Some("audio") | Some("audio_url") => Ok(ContentPart::Audio),
                    Some(other) => Err(TemplateError::UnknownContentPart(other.to_string())),
                    None => Err(TemplateError::UnknownContentPart(
                        "part without a type".into(),
                    )),
                }
            }
            other => Err(TemplateError::UnknownContentPart(json_kind(other).into())),
        }
    }
}

/// Message content: absent, plain text, or text/media parts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Content {
    #[default]
    Empty,
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Content {
    /// Text content.
    pub fn text(s: impl Into<String>) -> Self {
        Content::Text(s.into())
    }

    /// Parse OpenAI `content`: null, string, or an array of parts.
    ///
    /// A mapping (the Jinja `| tojson` case) is rejected: this renderer is
    /// text-only and fails closed.
    pub fn from_json(value: &Value) -> Result<Self, TemplateError> {
        match value {
            Value::Null => Ok(Content::Empty),
            Value::String(s) => Ok(Content::Text(s.clone())),
            Value::Array(items) => {
                let parts = items
                    .iter()
                    .map(ContentPart::from_json)
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Content::Parts(parts))
            }
            other => Err(TemplateError::UnknownContentPart(json_kind(other).into())),
        }
    }
}

/// One tool call attached to an assistant message. Arguments are data.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// Sorted by key, so rendering is deterministic regardless of input order.
    pub arguments: BTreeMap<String, Value>,
}

impl ToolCall {
    /// Parse an OpenAI tool call: `{"name":…,"arguments":{…}}` or
    /// `{"id":…,"function":{"name":…,"arguments":{…}}}`.
    ///
    /// Arguments must be an object or null, matching the Jinja template.
    pub fn from_json(value: &Value) -> Result<Self, TemplateError> {
        let map = value.as_object().ok_or_else(|| {
            TemplateError::UnsupportedTool(format!("tool call {}", json_kind(value)))
        })?;
        let function = match map.get("function") {
            Some(Value::Object(f)) => f,
            Some(other) => {
                return Err(TemplateError::UnsupportedTool(format!(
                    "tool call function {}",
                    json_kind(other)
                )));
            }
            None => map,
        };
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| TemplateError::UnsupportedTool("tool call without a name".into()))?;
        let mut arguments = BTreeMap::new();
        match function.get("arguments") {
            None | Some(Value::Null) => {}
            Some(Value::Object(args)) => {
                for (key, value) in args {
                    arguments.insert(key.clone(), value.clone());
                }
            }
            Some(other) => {
                return Err(TemplateError::UnsupportedTool(format!(
                    "tool arguments must be an object, got {}",
                    json_kind(other)
                )));
            }
        }
        Ok(Self {
            name: name.to_string(),
            arguments,
        })
    }
}

/// One function schema offered to the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolSpec {
    /// Parse an OpenAI tool schema: `{"type":"function","function":{…}}` or a
    /// bare function object.
    pub fn from_json(value: &Value) -> Result<Self, TemplateError> {
        let map = value.as_object().ok_or_else(|| {
            TemplateError::UnsupportedTool(format!("tool spec {}", json_kind(value)))
        })?;
        match map.get("type") {
            Some(Value::String(t)) if t == "function" => {}
            Some(other) => {
                return Err(TemplateError::UnsupportedTool(format!(
                    "tool type {}",
                    json_kind(other)
                )));
            }
            None => {}
        }
        let function = match map.get("function") {
            Some(Value::Object(f)) => f,
            Some(other) => {
                return Err(TemplateError::UnsupportedTool(format!(
                    "tool function {}",
                    json_kind(other)
                )));
            }
            None => map,
        };
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| TemplateError::UnsupportedTool("tool without a name".into()))?;
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let parameters = function
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        Ok(Self {
            name: name.to_string(),
            description: description.to_string(),
            parameters,
        })
    }
}

/// One chat message.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Content,
    /// Reasoning text, as data; rendered inside the `thinking` tags.
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// For a `tool` message: the name of the function whose result it is.
    /// Only the Muse Glimmer template prints it.
    pub name: Option<String>,
}

impl Message {
    /// A text message for `role`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Content::text(content),
            ..Self::default()
        }
    }

    /// A user text message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Parse an OpenAI message. Missing `content` is empty; unknown fields are
    /// ignored, as the Jinja template ignores them.
    pub fn from_json(value: &Value) -> Result<Self, TemplateError> {
        let map = value
            .as_object()
            .ok_or_else(|| TemplateError::MessageShape(json_kind(value).into()))?;
        let role = map
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| TemplateError::MessageShape("message without a role".into()))?;
        let role = Role::parse(role)?;
        let content = match map.get("content") {
            Some(value) => Content::from_json(value)?,
            None => Content::Empty,
        };
        let reasoning = map
            .get("reasoning_content")
            .or_else(|| map.get("reasoning"))
            .and_then(|v| match v {
                Value::String(s) => Some(s.clone()),
                Value::Null => None,
                other => Some(other.to_string()),
            });
        let tool_calls = match map.get("tool_calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items
                .iter()
                .map(ToolCall::from_json)
                .collect::<Result<Vec<_>, _>>()?,
            Some(other) => {
                return Err(TemplateError::UnsupportedTool(format!(
                    "tool_calls {}",
                    json_kind(other)
                )));
            }
        };
        let name = map.get("name").and_then(Value::as_str).map(str::to_string);
        Ok(Self {
            role,
            content,
            reasoning,
            tool_calls,
            name,
        })
    }
}

/// Which model family's chat shape [`ChatTemplate::render`] produces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TemplateFamily {
    #[default]
    Qwen,
    /// ZAYA1 / ZAYA1.5 (`crate::zaya::template`).
    Zaya,
    /// Qwen3.5 text chats (`crate::qwen3_5::template`).
    Qwen35,
    /// Muse Glimmer 1.5 (`crate::muse_glimmer::template`).
    Glimmer,
}

impl TemplateFamily {
    /// Whether the generation prompt opens the reasoning block when the
    /// request does not say (Qwen3.5 closes it unless `enable_thinking`).
    pub const fn thinks_by_default(self) -> bool {
        !matches!(self, Self::Qwen35)
    }

    /// Whether reasoning is a `think` block in the text. Muse Glimmer's is a
    /// message to the recipient `self`, which its output parser reads.
    pub const fn uses_think_tags(self) -> bool {
        !matches!(self, Self::Glimmer)
    }
}

/// The engine-authored Qwen template with its options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatTemplate {
    /// The chat shape; [`TemplateFamily::Qwen`] by default.
    pub family: TemplateFamily,
    /// `enable_thinking`; `None` means "not specified".
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort`; `None` means "not specified".
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `preserve_thinking`; `None` means the template default (`true`).
    pub preserve_thinking: Option<bool>,
    /// Append the assistant generation prefix.
    pub add_generation_prompt: bool,
    /// `current_date` as `YYYY-MM-DD`; `None` means today (UTC). Only the
    /// Muse Glimmer template prints a date.
    pub current_date: Option<String>,
}

impl ChatTemplate {
    /// The Qwen defaults: thinking unspecified, effort `high`, generation
    /// prompt appended.
    pub fn qwen() -> Self {
        Self {
            add_generation_prompt: true,
            ..Self::default()
        }
    }

    /// Resolve `enable_thinking` and `reasoning_effort` to one effort.
    pub fn effort(&self) -> Result<ReasoningEffort, TemplateError> {
        let effort = self.resolve_effort()?;
        if effort == ReasoningEffort::Medium && self.family != TemplateFamily::Glimmer {
            return Ok(ReasoningEffort::High);
        }
        Ok(effort)
    }

    fn resolve_effort(&self) -> Result<ReasoningEffort, TemplateError> {
        match self.enable_thinking {
            None => Ok(self.reasoning_effort.unwrap_or(ReasoningEffort::High)),
            Some(true) => {
                if self.reasoning_effort == Some(ReasoningEffort::Off) {
                    Err(TemplateError::ConflictingThinking {
                        enable_thinking: true,
                        reasoning_effort: ReasoningEffort::Off,
                    })
                } else {
                    Ok(self.reasoning_effort.unwrap_or(ReasoningEffort::High))
                }
            }
            Some(false) => match self.reasoning_effort {
                Some(effort) if effort != ReasoningEffort::Off => {
                    Err(TemplateError::ConflictingThinking {
                        enable_thinking: false,
                        reasoning_effort: effort,
                    })
                }
                _ => Ok(ReasoningEffort::Off),
            },
        }
    }

    /// Render the prompt for `messages` and `tools`.
    ///
    /// Pure: same input, same bytes. Tool calls and reasoning are copied as
    /// data; nothing is evaluated.
    pub fn render(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
    ) -> Result<String, TemplateError> {
        if self.family == TemplateFamily::Zaya {
            return crate::zaya::template::render(self, messages, tools);
        }
        if self.family == TemplateFamily::Qwen35 {
            return crate::qwen3_5::template::render(self, messages, tools);
        }
        if self.family == TemplateFamily::Glimmer {
            return crate::muse_glimmer::template::render(self, messages, tools);
        }
        let effort = self.effort()?;
        let preserve_thinking = self.preserve_thinking.unwrap_or(true);
        let last_user = if preserve_thinking {
            None
        } else {
            messages.iter().rposition(|m| m.role == Role::User)
        };

        let mut out = String::new();
        out.push_str("<|im_start|>system\nReasoning effort is set to ");
        out.push_str(effort.as_str());
        out.push('.');
        if !tools.is_empty() {
            out.push_str("\n\n");
            render_tools(&mut out, tools)?;
        }
        out.push_str("<|im_end|>\n");

        for (index, message) in messages.iter().enumerate() {
            match message.role.rendered() {
                "system" | "user" => {
                    out.push_str("<|im_start|>");
                    out.push_str(message.role.rendered());
                    out.push('\n');
                    push_content(&mut out, &message.content)?;
                    out.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    out.push_str("<|im_start|>assistant\n\x3cthink\x3e");
                    let reasoning = if last_user.is_some_and(|last| index < last) {
                        ""
                    } else {
                        message.reasoning.as_deref().unwrap_or("").trim()
                    };
                    check_field_len(reasoning)?;
                    if effort == ReasoningEffort::Off && reasoning.is_empty() {
                        out.push_str("</think>");
                    } else {
                        push_escaped(&mut out, reasoning);
                        out.push_str("</think>");
                    }
                    push_content_trimmed(&mut out, &message.content)?;
                    for call in &message.tool_calls {
                        push_tool_call(&mut out, call)?;
                    }
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    out.push_str("<|im_start|>tool\n");
                    push_content(&mut out, &message.content)?;
                    out.push_str("\n<|im_end|>\n");
                }
                _ => unreachable!("Role::rendered is a closed set"),
            }
            if out.len() > MAX_RENDER_BYTES {
                return Err(TemplateError::TooLarge {
                    limit: MAX_RENDER_BYTES,
                });
            }
        }

        if self.add_generation_prompt {
            out.push_str("<|im_start|>assistant\n\x3cthink\x3e");
            if effort == ReasoningEffort::Off {
                out.push_str("</think>");
            }
        }
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
        Ok(out)
    }
}

/// Escape a data string so it cannot introduce a control token.
///
/// Inserts a backslash before every `<|` marker: `<|im_end|>` becomes
/// `<\|im_end|>`. Ordinary text is borrowed unchanged, so the common case does
/// not allocate.
pub fn escape_data(s: &str) -> Cow<'_, str> {
    if !s.contains("<|") {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 4);
    let mut rest = s;
    while let Some(at) = rest.find("<|") {
        out.push_str(&rest[..at]);
        out.push_str("<\\|");
        rest = &rest[at + 2..];
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn push_escaped(out: &mut String, s: &str) {
    out.push_str(&escape_data(s));
}

fn check_field_len(s: &str) -> Result<(), TemplateError> {
    if s.len() > MAX_RENDER_BYTES {
        Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        })
    } else {
        Ok(())
    }
}

fn push_content(out: &mut String, content: &Content) -> Result<(), TemplateError> {
    match content {
        Content::Empty => Ok(()),
        Content::Text(s) => {
            check_field_len(s)?;
            push_escaped(out, s);
            Ok(())
        }
        Content::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => {
                        check_field_len(s)?;
                        push_escaped(out, s);
                    }
                    ContentPart::Image => {
                        out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                    }
                    ContentPart::Video => {
                        out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                    }
                    ContentPart::Audio => {
                        out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                    }
                }
            }
            Ok(())
        }
    }
}

fn push_content_trimmed(out: &mut String, content: &Content) -> Result<(), TemplateError> {
    // The Jinja template trims the whole rendered content, not each part.
    let start = out.len();
    push_content(out, content)?;
    let appended = &out[start..];
    let trimmed_start = appended.len() - appended.trim_start().len();
    let trimmed_end = appended.trim_end().len();
    if trimmed_start > 0 {
        out.replace_range(start..start + trimmed_start, "");
    }
    out.truncate(start + trimmed_end.saturating_sub(trimmed_start));
    Ok(())
}

fn render_tools(out: &mut String, tools: &[ToolSpec]) -> Result<(), TemplateError> {
    out.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        check_field_len(&tool.name)?;
        check_field_len(&tool.description)?;
        let schema = serde_json::json!({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
        });
        // serde_json sorts object keys (no `preserve_order`), so the schema is
        // deterministic. Neutralise control-token markers inside JSON strings
        // with a valid `\u003c` escape: the rendered text is still JSON and the
        // tokenizer never sees `<|`.
        let text = schema.to_string();
        out.push_str(&escape_json_control_markers(&text));
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    Ok(())
}

/// Replace `<|` inside serialized JSON with `\u003c|`, a valid JSON escape.
fn escape_json_control_markers(text: &str) -> Cow<'_, str> {
    if !text.contains("<|") {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    let mut rest = text;
    while let Some(at) = rest.find("<|") {
        out.push_str(&rest[..at]);
        out.push_str("\\u003c|");
        rest = &rest[at + 2..];
    }
    out.push_str(rest);
    Cow::Owned(out)
}

fn push_tool_call(out: &mut String, call: &ToolCall) -> Result<(), TemplateError> {
    check_field_len(&call.name)?;
    out.push_str("<tool_call>\n<function=");
    push_escaped(out, &call.name);
    out.push_str(">\n");
    for (key, value) in &call.arguments {
        check_field_len(key)?;
        out.push_str("<parameter=");
        push_escaped(out, key);
        out.push_str(">\n");
        match value {
            Value::String(s) => {
                check_field_len(s)?;
                push_escaped(out, s);
            }
            other => {
                let text = other.to_string();
                out.push_str(&escape_json_control_markers(&text));
            }
        }
        out.push_str("\n</parameter>\n");
    }
    out.push_str("</function>\n</tool_call>");
    Ok(())
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
