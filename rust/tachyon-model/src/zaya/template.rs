//! The ZAYA chat shape (`chat_template.jinja` of ZAYA1.5-8B-Diffusion),
//! rendered by a fixed Rust interpreter like [`crate::chat_template`]: no
//! template string is evaluated, every data field is escaped.
//!
//! The shape is ChatML with `<bos>`, an always-present system turn, a
//! `<think>` block in assistant turns, tools listed as XML and called as
//! `<zyphra_tool_call>`, and tool results inside a user turn.
//!
//! Known, deliberate divergences from the Jinja template:
//! - JSON object keys are sorted (`serde_json` without `preserve_order`), so
//!   tool schemas list properties alphabetically instead of in request order;
//! - a tool `description` of `""` is treated as absent;
//! - data strings are escaped like the Qwen renderer (`<|` -> `<\|`).

use serde_json::Value;

use crate::chat_template::{
    ChatTemplate, Content, ContentPart, MAX_RENDER_BYTES, Message, Role, TemplateError, ToolCall,
    ToolSpec, escape_data,
};

/// The thinking switch of the generation prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    /// The template default: open `<think>` and let the model decide.
    Hybrid,
    On,
    Off,
}

impl Thinking {
    pub fn of(t: &ChatTemplate) -> Result<Self, TemplateError> {
        use crate::chat_template::ReasoningEffort as E;
        Ok(match (t.enable_thinking, t.reasoning_effort) {
            (Some(false), Some(e)) if e != E::Off => {
                return Err(TemplateError::ConflictingThinking {
                    enable_thinking: false,
                    reasoning_effort: e,
                });
            }
            (Some(false), _) | (None, Some(E::Off)) => Thinking::Off,
            (Some(true), Some(E::Off)) => {
                return Err(TemplateError::ConflictingThinking {
                    enable_thinking: true,
                    reasoning_effort: E::Off,
                });
            }
            (Some(true), _) | (None, Some(_)) => Thinking::On,
            (None, None) => Thinking::Hybrid,
        })
    }
}

const TOOLS_HEADER: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_FOOTER: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<zyphra_tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</zyphra_tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <zyphra_tool_call></zyphra_tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

pub const TOOL_OPEN: &str = "<zyphra_tool_call>";
pub const TOOL_CLOSE: &str = "</zyphra_tool_call>";

fn check_len(s: &str) -> Result<(), TemplateError> {
    if s.len() > MAX_RENDER_BYTES {
        Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        })
    } else {
        Ok(())
    }
}

/// The text of a message's content (media parts are not supported by the
/// text-only checkpoint and render nothing).
fn content_text(content: &Content) -> Result<String, TemplateError> {
    let mut out = String::new();
    match content {
        Content::Empty => {}
        Content::Text(s) => {
            check_len(s)?;
            out.push_str(&escape_data(s));
        }
        Content::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => {
                        check_len(s)?;
                        out.push_str(&escape_data(s));
                    }
                    other => {
                        return Err(TemplateError::UnknownContentPart(format!(
                            "{other:?} (ZAYA is text-only)"
                        )));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Python `json.dumps(v, ensure_ascii=False)`: `", "` and `": "` separators.
fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                py_json(item, out);
            }
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Jinja `| string` of a Python value: `str(v)`.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

fn data_json(v: &Value) -> String {
    let mut s = String::new();
    py_json(v, &mut s);
    s.replace("<|", "\\u003c|")
}

fn extra_keys(out: &mut String, dict: &Value, handled: &[&str]) {
    let Some(map) = dict.as_object() else {
        return;
    };
    for (key, value) in map {
        if handled.contains(&key.as_str()) {
            continue;
        }
        let key = escape_data(key);
        out.push_str("\n<");
        out.push_str(&key);
        out.push('>');
        if value.is_object() || value.is_array() {
            out.push_str(&data_json(value));
        } else {
            out.push_str(&escape_data(&py_str(value)));
        }
        out.push_str("</");
        out.push_str(&key);
        out.push('>');
    }
}

fn render_tools(out: &mut String, tools: &[ToolSpec]) -> Result<(), TemplateError> {
    out.push_str(TOOLS_HEADER);
    for tool in tools {
        check_len(&tool.name)?;
        check_len(&tool.description)?;
        out.push_str("\n<function>\n<name>");
        out.push_str(&escape_data(&tool.name));
        out.push_str("</name>");
        if !tool.description.is_empty() {
            out.push_str("\n<description>");
            out.push_str(&escape_data(tool.description.trim()));
            out.push_str("</description>");
        }
        out.push_str("\n<parameters>");
        let params = &tool.parameters;
        if let Some(props) = params.get("properties").and_then(Value::as_object) {
            for (name, fields) in props {
                out.push_str("\n<parameter>\n<name>");
                out.push_str(&escape_data(name));
                out.push_str("</name>");
                if let Some(t) = fields.get("type") {
                    out.push_str("\n<type>");
                    out.push_str(&escape_data(&py_str(t)));
                    out.push_str("</type>");
                }
                if let Some(d) = fields.get("description") {
                    out.push_str("\n<description>");
                    out.push_str(&escape_data(py_str(d).trim()));
                    out.push_str("</description>");
                }
                if let Some(e) = fields.get("enum") {
                    out.push_str("\n<enum>");
                    out.push_str(&data_json(e));
                    out.push_str("</enum>");
                }
                extra_keys(out, fields, &["name", "type", "description", "enum"]);
                out.push_str("\n</parameter>");
            }
        }
        extra_keys(out, params, &["type", "properties", "required"]);
        if let Some(r) = params.get("required") {
            out.push_str("\n<required>");
            out.push_str(&data_json(r));
            out.push_str("</required>");
        }
        out.push_str("\n</parameters>");
        out.push_str("\n</function>");
    }
    out.push_str(TOOLS_FOOTER);
    Ok(())
}

fn push_call(out: &mut String, call: &ToolCall) -> Result<(), TemplateError> {
    check_len(&call.name)?;
    out.push_str("<zyphra_tool_call>\n<function=");
    out.push_str(&escape_data(&call.name));
    out.push_str(">\n");
    for (key, value) in &call.arguments {
        check_len(key)?;
        out.push_str("<parameter=");
        out.push_str(&escape_data(key));
        out.push_str(">\n");
        match value {
            Value::String(s) => {
                check_len(s)?;
                out.push_str(&escape_data(s));
            }
            Value::Number(n) => out.push_str(&n.to_string()),
            other => out.push_str(&data_json(other)),
        }
        out.push_str("\n</parameter>\n");
    }
    out.push_str("</function>\n</zyphra_tool_call>\n");
    Ok(())
}

/// The assistant content with its reasoning folded in, as the template's
/// first step does.
fn assistant_content(m: &Message) -> Result<String, TemplateError> {
    let answer = content_text(&m.content)?;
    let reasoning = m.reasoning.as_deref().unwrap_or("");
    check_len(reasoning)?;
    if !reasoning.trim().is_empty() {
        let mut r = escape_data(reasoning).into_owned();
        if r.starts_with('\n') {
            r.remove(0);
        }
        if r.ends_with('\n') {
            r.pop();
        }
        let answer = answer.strip_prefix("\n\n").unwrap_or(&answer);
        return Ok(format!("<think>\n{r}\n</think>\n\n{answer}"));
    }
    if !answer.contains("<think>") && !answer.contains("</think>") {
        let answer = answer.strip_prefix("\n\n").unwrap_or(&answer);
        return Ok(format!("<think></think>\n\n{answer}"));
    }
    Ok(answer)
}

pub fn render(
    t: &ChatTemplate,
    messages: &[Message],
    tools: &[ToolSpec],
) -> Result<String, TemplateError> {
    let thinking = Thinking::of(t)?;
    let preserve = t.preserve_thinking.unwrap_or(true);
    let mut out = String::from("<bos>");

    let (system, rest) = match messages.first() {
        Some(first) if first.role == Role::System => {
            (content_text(&first.content)?, &messages[1..])
        }
        _ => (String::new(), messages),
    };
    let last_user = rest.iter().rposition(|m| m.role == Role::User);

    out.push_str("<|im_start|>system\n");
    out.push_str(&system);
    if !tools.is_empty() {
        if !system.is_empty() {
            out.push_str("\n\n");
        }
        render_tools(&mut out, tools)?;
    }
    out.push_str("<|im_end|>\n");

    for (i, m) in rest.iter().enumerate() {
        let include = preserve || last_user.is_none_or(|last| i >= last);
        match m.role.rendered() {
            "assistant" => {
                let content = assistant_content(m)?;
                if !m.tool_calls.is_empty() {
                    out.push_str("<|im_start|>assistant\n");
                    if !content.trim().is_empty() {
                        if include {
                            out.push_str(content.trim());
                            out.push_str("\n\n");
                        } else {
                            let c = if let Some(after) = content
                                .rsplit("</think>")
                                .next()
                                .filter(|_| content.contains("</think>"))
                            {
                                after.to_string()
                            } else if content.contains("<think>") {
                                content.split("<think>").next().unwrap_or("").to_string()
                            } else {
                                content.clone()
                            };
                            out.push_str("<think></think>\n\n");
                            out.push_str(c.trim());
                            out.push('\n');
                        }
                    } else {
                        out.push_str("<think></think>\n\n");
                    }
                    for call in &m.tool_calls {
                        push_call(&mut out, call)?;
                    }
                    out.push_str("<|im_end|>\n");
                } else if include {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(content.trim());
                    out.push_str("<|im_end|>\n");
                } else {
                    let mut c = content.clone();
                    if c.contains("<think>") && c.contains("</think>") {
                        let after = c.rsplit("</think>").next().unwrap_or("").trim().to_string();
                        c = format!("<think></think>\n\n{after}");
                    }
                    let c = c.trim();
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(c);
                    out.push_str("<|im_end|>\n");
                }
            }
            "tool" => {
                if i > 0 && rest[i - 1].role != Role::Tool {
                    out.push_str("<|im_start|>user\n");
                }
                out.push_str("<zyphra_tool_response>\n");
                out.push_str(&content_text(&m.content)?);
                out.push_str("\n</zyphra_tool_response>\n");
                let last = i + 1 == rest.len();
                if last || rest[i + 1].role != Role::Tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            role => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&content_text(&m.content)?);
                out.push_str("<|im_end|>\n");
            }
        }
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
    }

    if t.add_generation_prompt {
        out.push_str(match thinking {
            Thinking::Hybrid => "<|im_start|>assistant\n<think>",
            Thinking::On => "<|im_start|>assistant\n<think>\n",
            Thinking::Off => "<|im_start|>assistant\n<think></think>\n\n",
        });
    }
    Ok(out)
}
