//! Muse Glimmer's chat template (the checkpoint's `chat_template.jinja`) for
//! text chats with function tools.
//!
//! A turn is a run of messages `<|start|>assistant to=RECIPIENT<|message|>
//! BODY` closed by `<|eom|>` (more follows) or `<|eot|>` (the turn ends).
//! Reasoning is a message to `self`, a tool call a message to the tool, the
//! answer a message to `user`. The generation prompt ends at
//! `<|start|>assistant`; the model writes the recipient itself.
//!
//! Differences from the Jinja template, all fail-closed or documented:
//! - image and video parts, namespace and deferred tools, `response_format`
//!   and message timestamps are not rendered;
//! - a tool message needs its function name in [`Message::name`] (the Jinja
//!   template also finds it through `tool_call_id`);
//! - tool schemas and call arguments are re-serialized from [`ToolSpec`] and
//!   [`ToolCall`] with sorted keys, so the cases compared with the Jinja
//!   output use sorted keys too;
//! - "off" (`enable_thinking: false`) has no counterpart in the Jinja
//!   template, which rejects it. It renders effort `low` and opens the
//!   answer message in the generation prompt, so the model skips reasoning.

use serde_json::Value;

use crate::chat_template::{
    ChatTemplate, Content, ContentPart, MAX_RENDER_BYTES, Message, ReasoningEffort, Role,
    TemplateError, ToolCall, ToolSpec,
};
use crate::qwen3_5::template::py_json;

const IDENTITY: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";
const KNOWLEDGE_CUTOFF: &str = "2026-02-28";

const TOOLS_HEAD: &str = concat!(
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
    "Here are the functions available in JSONSchema format:\n",
);

const TOOLS_TAIL: &str = concat!(
    "\n\n",
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
    "to=example_tool_name_1.example_function_name_1\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "to=example_tool_name_2.example_function_name_2\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "Tool Use Constraints:\n",
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
);

pub fn render(
    t: &ChatTemplate,
    messages: &[Message],
    tools: &[ToolSpec],
) -> Result<String, TemplateError> {
    let date = t.current_date.clone().unwrap_or_else(today_utc);
    let effort = effort(t)?;
    let mut out = String::from("<|begin_of_text|>");

    let (instructions, rest) = match messages.first() {
        Some(m) if matches!(m.role, Role::System | Role::Developer) => {
            let text = render_content(&m.content)?
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (text, &messages[1..])
        }
        _ => (String::new(), messages),
    };

    let mut parts = vec![
        IDENTITY.to_string(),
        format!("Knowledge cutoff: {KNOWLEDGE_CUTOFF}."),
        format!("Current date: {date}."),
    ];
    if !instructions.is_empty() {
        parts.push(instructions.clone());
    }
    if !tools.is_empty() {
        parts.push(tool_defs(tools)?.trim().to_string());
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", strength(effort)));
    }
    parts.push(valid_recipients(tools).trim().to_string());
    out.push_str("<|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (i, m) in rest.iter().enumerate() {
        match m.role {
            Role::System | Role::Developer => {
                out.push_str("<|start|>");
                out.push_str(if m.role == Role::System {
                    "system"
                } else {
                    "developer"
                });
                out.push_str("<|message|>");
                out.push_str(&render_content(&m.content)?);
                out.push_str("<|eot|>");
            }
            Role::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&render_content(&m.content)?);
                out.push_str("<|eot|>");
            }
            Role::Tool => {
                let name = m.name.as_deref().filter(|n| !n.is_empty()).ok_or_else(|| {
                    TemplateError::MessageShape(
                        "tool message has no function name (set `name`)".into(),
                    )
                })?;
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(name));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(name));
                out.push_str("\">\n");
                out.push_str(&render_content(&m.content)?);
                out.push_str("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                let end = match rest.get(i + 1) {
                    Some(next) if next.role == m.role => "<|eom|>",
                    _ => "<|eot|>",
                };
                assistant(&mut out, m, end)?;
            }
        }
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
    }
    if t.add_generation_prompt {
        out.push_str("<|start|>assistant");
        if effort == ReasoningEffort::Off {
            out.push_str(" to=user<|message|>");
        }
    }
    if out.len() > MAX_RENDER_BYTES {
        return Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        });
    }
    Ok(out)
}

fn assistant(out: &mut String, m: &Message, end: &str) -> Result<(), TemplateError> {
    let reasoning = m.reasoning.as_deref().filter(|r| !r.is_empty());
    if let Some(reasoning) = reasoning {
        out.push_str("<|start|>assistant to=self<|message|>");
        out.push_str(&esc(reasoning));
        out.push_str("<|eom|>");
    }
    let body = render_content(&m.content)?;
    if !m.tool_calls.is_empty() {
        if !body.is_empty() {
            out.push_str("<|start|>assistant to=commentary<|message|>");
            out.push_str(&body);
            out.push_str("<|eom|>");
        }
        for (n, call) in m.tool_calls.iter().enumerate() {
            out.push_str("<|start|>assistant to=");
            out.push_str(&esc_header(&call.name));
            out.push_str("<|message|>");
            atem(out, call);
            out.push_str(if n + 1 == m.tool_calls.len() {
                end
            } else {
                "<|eom|>"
            });
        }
    } else if !body.is_empty() || reasoning.is_none() {
        out.push_str("<|start|>assistant to=user<|message|>");
        out.push_str(&body);
        out.push_str("<|eot|>");
    }
    Ok(())
}

fn atem(out: &mut String, call: &ToolCall) {
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&call.name));
    out.push_str("\">\n");
    for (key, value) in &call.arguments {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(key));
        out.push_str("\">");
        match value {
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Null => out.push_str("null"),
            Value::String(s) => out.push_str(&esc(s)),
            Value::Number(n) => out.push_str(&n.to_string()),
            container => {
                let mut text = String::new();
                py_json(&mut text, container);
                out.push_str(&esc(&text));
            }
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
}

fn tool_defs(tools: &[ToolSpec]) -> Result<String, TemplateError> {
    let mut out = String::from(TOOLS_HEAD);
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for tool in tools {
        let mut name = String::new();
        py_json(&mut name, &Value::String(tool.name.clone()));
        let mut desc = String::new();
        py_json(&mut desc, &Value::String(tool.description.clone()));
        let params = match &tool.parameters {
            Value::Object(map) if map.is_empty() => {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                    .to_string()
            }
            other => {
                let mut text = String::new();
                py_json(&mut text, other);
                match other {
                    Value::Object(map) if !map.contains_key("additionalProperties") => {
                        text.pop();
                        text.push_str(", \"additionalProperties\": false}");
                        text
                    }
                    _ => text,
                }
            }
        };
        out.push_str("\n{\"name\": ");
        out.push_str(&esc(&name));
        out.push_str(", \"description\": ");
        out.push_str(&esc(&desc));
        out.push_str(", \"parameters\": ");
        out.push_str(&esc(&params));
        out.push('}');
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
    }
    out.push_str(TOOLS_TAIL);
    Ok(out)
}

fn valid_recipients(tools: &[ToolSpec]) -> String {
    let mut out = String::from("Use the appropriate recipient for each message:\n\n");
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(first) = tools.first() {
        recipients.push(format!(
            "\"{}\"",
            esc_header(&format!("[func_name] (e.g., {})", first.name))
        ));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn effort(t: &ChatTemplate) -> Result<ReasoningEffort, TemplateError> {
    use ReasoningEffort::Off;
    match (t.enable_thinking, t.reasoning_effort) {
        (Some(false), None | Some(Off)) => Ok(Off),
        (Some(false), Some(effort)) => Err(TemplateError::ConflictingThinking {
            enable_thinking: false,
            reasoning_effort: effort,
        }),
        (Some(true), Some(Off)) => Err(TemplateError::ConflictingThinking {
            enable_thinking: true,
            reasoning_effort: Off,
        }),
        (_, Some(effort)) => Ok(effort),
        (_, None) => Ok(ReasoningEffort::XHigh),
    }
}

fn strength(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::XHigh => 512,
        ReasoningEffort::High => 256,
        ReasoningEffort::Medium => 32,
        ReasoningEffort::Low | ReasoningEffort::Off => 8,
    }
}

fn render_content(content: &Content) -> Result<String, TemplateError> {
    match content {
        Content::Empty => Ok(String::new()),
        Content::Text(s) => check(esc(s)),
        Content::Parts(parts) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    ContentPart::Text(s) => out.push_str(&esc(s)),
                    other => {
                        return Err(TemplateError::UnknownContentPart(format!(
                            "{other:?} (Muse Glimmer chats here are text-only)"
                        )));
                    }
                }
            }
            check(out)
        }
    }
}

fn check(s: String) -> Result<String, TemplateError> {
    if s.len() > MAX_RENDER_BYTES {
        return Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        });
    }
    Ok(s)
}

/// The template's `esc`: no caller text can open a control token or a media
/// placeholder.
fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn today_utc() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    civil_date((secs / 86_400) as i64)
}

/// `YYYY-MM-DD` of the day `days` after 1970-01-01 (proleptic Gregorian).
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(11_016), "2000-02-29");
        assert_eq!(civil_date(20_806), "2026-12-19");
    }
}
