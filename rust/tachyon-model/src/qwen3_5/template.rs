//! Qwen3.5's chat template (the checkpoints' `chat_template.jinja`) for text
//! chats: ChatML without a reasoning-effort line, thinking only with
//! `enable_thinking` (the template ignores an effort), earlier answers
//! without their reasoning, and the `<function=...>` tool format.
//!
//! Images and the developer role fail closed: the Jinja template itself
//! refuses a developer message ("Unexpected message role.").
//!
//! Known gaps against the Jinja template, none of which changes the shape of
//! the prompt: a tool schema is re-serialized from [`ToolSpec`] (name,
//! description, parameters; other function fields such as `strict` are
//! dropped, and nested keys follow `serde_json`'s order), and a call's
//! arguments are rendered in key order, not in the order the client sent.

use serde_json::Value;

use crate::chat_template::{
    ChatTemplate, Content, ContentPart, MAX_RENDER_BYTES, Message, Role, TemplateError, ToolSpec,
    escape_data,
};

pub fn render(
    t: &ChatTemplate,
    messages: &[Message],
    tools: &[ToolSpec],
) -> Result<String, TemplateError> {
    // The template reads `enable_thinking` alone; an effort changes nothing.
    let thinking = t.enable_thinking == Some(true);
    // The template's last query: the last user message that is not a
    // wrapped tool response.
    let mut last_query = None;
    for (i, m) in messages.iter().enumerate() {
        if m.role == Role::User {
            let text = text(&m.content)?;
            let text = text.trim();
            if !(text.starts_with("<tool_response>") && text.ends_with("</tool_response>")) {
                last_query = Some(i);
            }
        }
    }
    let Some(last_query) = last_query else {
        return Err(TemplateError::MessageShape("no user query".into()));
    };

    let mut out = String::new();
    if !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(TOOLS_HEAD);
        for tool in tools {
            out.push('\n');
            tool_json(&mut out, tool)?;
        }
        out.push_str("\n</tools>");
        out.push_str(TOOLS_TAIL);
        if let Some(first) = messages.first().filter(|m| m.role == Role::System) {
            let system = text(&first.content)?;
            let system = system.trim();
            if !system.is_empty() {
                out.push_str("\n\n");
                out.push_str(system);
            }
        }
        out.push_str("<|im_end|>\n");
    }
    for (i, m) in messages.iter().enumerate() {
        let content = text(&m.content)?;
        let content = content.trim();
        match m.role {
            Role::System if i == 0 => {
                // With tools the system text is already inside the tools block.
                if tools.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
            }
            Role::System => {
                return Err(TemplateError::MessageShape(
                    "a system message must be the first".into(),
                ));
            }
            Role::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                let (reasoning, answer) = match &m.reasoning {
                    Some(r) => (escape_data(r).into_owned(), content),
                    None => split_thinking(content),
                };
                out.push_str("<|im_start|>assistant\n");
                if i > last_query {
                    out.push_str("<think>\n");
                    out.push_str(reasoning.trim());
                    out.push_str("\n</think>\n\n");
                }
                out.push_str(answer);
                for (n, call) in m.tool_calls.iter().enumerate() {
                    out.push_str(match (n, answer.trim().is_empty()) {
                        (0, false) => "\n\n<tool_call>\n<function=",
                        (0, true) => "<tool_call>\n<function=",
                        _ => "\n<tool_call>\n<function=",
                    });
                    out.push_str(&escape_data(&call.name));
                    out.push_str(">\n");
                    for (key, value) in &call.arguments {
                        out.push_str("<parameter=");
                        out.push_str(&escape_data(key));
                        out.push_str(">\n");
                        argument(&mut out, value);
                        out.push_str("\n</parameter>\n");
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Developer => {
                return Err(TemplateError::UnknownRole(
                    "developer (Qwen3.5 has no developer role)".into(),
                ));
            }
            Role::Tool => {
                // Consecutive results share one user turn.
                if i > 0 && messages[i - 1].role != Role::Tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if messages.get(i + 1).is_none_or(|n| n.role != Role::Tool) {
                    out.push_str("<|im_end|>\n");
                }
            }
        }
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
    }
    if t.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        out.push_str(if thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        });
    }
    Ok(out)
}

/// The tools block up to the first schema (`chat_template.jinja`).
const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

/// The format reminder after the schemas (the template's literal).
const TOOLS_TAIL: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// `tool | tojson` as Hugging Face's Jinja environment prints it: Python's
/// `json.dumps` defaults (`", "` and `": "`, non-ASCII kept), with `<|`
/// neutralized by a valid `\u003c` escape so the tokenizer never sees a
/// control marker inside a schema.
fn tool_json(out: &mut String, tool: &ToolSpec) -> Result<(), TemplateError> {
    let mut text = String::from("{\"type\": \"function\", \"function\": {\"name\": ");
    py_json(&mut text, &Value::String(tool.name.clone()));
    text.push_str(", \"description\": ");
    py_json(&mut text, &Value::String(tool.description.clone()));
    text.push_str(", \"parameters\": ");
    py_json(&mut text, &tool.parameters);
    text.push_str("}}");
    if text.len() > MAX_RENDER_BYTES {
        return Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        });
    }
    out.push_str(&text.replace("<|", "\\u003c|"));
    Ok(())
}

pub(crate) fn py_json(out: &mut String, value: &Value) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (n, item) in items.iter().enumerate() {
                if n > 0 {
                    out.push_str(", ");
                }
                py_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (n, (key, item)) in map.iter().enumerate() {
                if n > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
                py_json(out, item);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// A call argument as the template prints it: containers as JSON, strings
/// as they are, everything else through Python's `str` (`True`, `None`).
fn argument(out: &mut String, value: &Value) {
    match value {
        Value::String(s) => out.push_str(&escape_data(s)),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Null => out.push_str("None"),
        Value::Number(n) => out.push_str(&n.to_string()),
        container => {
            let mut text = String::new();
            py_json(&mut text, container);
            out.push_str(&text.replace("<|", "\\u003c|"));
        }
    }
}

/// Reasoning written into the answer's text, as the template splits it: what
/// comes before the first `</think>` (after its last `<think>`), and the
/// answer after the last `</think>`.
fn split_thinking(content: &str) -> (String, &str) {
    let Some((before, _)) = content.split_once("</think>") else {
        return (String::new(), content);
    };
    let before = before.trim_end_matches('\n');
    let reasoning = before.rsplit_once("<think>").map_or(before, |(_, r)| r);
    let answer = content
        .rsplit_once("</think>")
        .map_or(content, |(_, a)| a)
        .trim_start_matches('\n');
    (reasoning.trim_start_matches('\n').to_string(), answer)
}

fn text(content: &Content) -> Result<String, TemplateError> {
    let mut out = String::new();
    match content {
        Content::Empty => {}
        Content::Text(s) => out.push_str(&escape_data(s)),
        Content::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => out.push_str(&escape_data(s)),
                    other => {
                        return Err(TemplateError::UnknownContentPart(format!(
                            "{other:?} (Qwen3.5 chats here are text-only)"
                        )));
                    }
                }
            }
        }
    }
    if out.len() > MAX_RENDER_BYTES {
        return Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::TemplateFamily;

    fn template() -> ChatTemplate {
        ChatTemplate {
            family: TemplateFamily::Qwen35,
            add_generation_prompt: true,
            ..ChatTemplate::default()
        }
    }

    #[test]
    fn what_the_template_refuses_fails_closed() {
        let user = Message::new(Role::User, "Hi");
        let dev = Message::new(Role::Developer, "Be exact.");
        assert!(matches!(
            render(&template(), &[dev, user.clone()], &[]),
            Err(TemplateError::UnknownRole(_))
        ));
        let late_system = Message::new(Role::System, "Late.");
        assert!(render(&template(), &[user.clone(), late_system], &[]).is_err());
        assert!(matches!(
            render(&template(), &[Message::new(Role::Assistant, "B")], &[]),
            Err(TemplateError::MessageShape(_))
        ));
        // A tool result before any user query leaves no query to answer.
        let tool = Message::new(Role::Tool, "42");
        assert!(matches!(
            render(&template(), &[tool], &[]),
            Err(TemplateError::MessageShape(_))
        ));
    }

    fn weather() -> ToolSpec {
        ToolSpec {
            name: "get_weather".into(),
            description: "Weather for a city.".into(),
            parameters: serde_json::json!({
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
                "type": "object",
            }),
        }
    }

    fn call(name: &str, args: serde_json::Value) -> crate::chat_template::ToolCall {
        crate::chat_template::ToolCall::from_json(&serde_json::json!({
            "name": name, "arguments": args
        }))
        .unwrap()
    }

    #[test]
    fn tool_turns_follow_the_template() {
        let mut assistant = Message::new(Role::Assistant, "Checking.");
        assistant.tool_calls = vec![
            call(
                "get_weather",
                serde_json::json!({"city": "Oslo", "days": 3}),
            ),
            call("get_weather", serde_json::json!({"city": "Rome"})),
        ];
        let messages = [
            Message::new(Role::System, "Be brief."),
            Message::new(Role::User, "Weather?"),
            assistant,
            Message::new(Role::Tool, "-3C"),
            Message::new(Role::Tool, "20C"),
        ];
        let mut t = template();
        t.enable_thinking = Some(true);
        let got = render(&t, &messages, &[weather()]).unwrap();
        assert!(got.starts_with(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n\
             {\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \
             \"Weather for a city.\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}, \
             \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"], \"type\": \"object\"}}}\n</tools>"
        ));
        assert!(got.contains(
            "</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n"
        ));
        assert!(got.ends_with(
            "<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n\n\
             <tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n\
             <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n\
             <tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n\
             </function>\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\n-3C\n</tool_response>\n\
             <tool_response>\n20C\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        ));
    }

    #[test]
    fn arguments_print_as_python_strings_and_json_containers() {
        let mut assistant = Message::new(Role::Assistant, "");
        assistant.tool_calls = vec![call(
            "f",
            serde_json::json!({"a": true, "b": null, "c": 1.5, "d": [1, "x"], "e": {"k": "v"}}),
        )];
        let got = render(
            &template(),
            &[Message::new(Role::User, "Q"), assistant],
            &[],
        )
        .unwrap();
        assert!(got.contains(
            "<tool_call>\n<function=f>\n<parameter=a>\nTrue\n</parameter>\n\
             <parameter=b>\nNone\n</parameter>\n<parameter=c>\n1.5\n</parameter>\n\
             <parameter=d>\n[1, \"x\"]\n</parameter>\n<parameter=e>\n{\"k\": \"v\"}\n</parameter>\n"
        ));
    }

    #[test]
    fn only_enable_thinking_opens_the_reasoning() {
        let user = [Message::new(Role::User, "Hi")];
        let mut t = template();
        let off = "<think>\n\n</think>\n\n";
        assert!(render(&t, &user, &[]).unwrap().ends_with(off));
        t.reasoning_effort = Some(crate::chat_template::ReasoningEffort::High);
        assert!(render(&t, &user, &[]).unwrap().ends_with(off));
        t.enable_thinking = Some(true);
        assert!(
            render(&t, &user, &[])
                .unwrap()
                .ends_with("assistant\n<think>\n")
        );
    }

    #[test]
    fn reasoning_written_into_the_answer_is_split_as_the_template_does() {
        let (r, a) = split_thinking("<think>\nfirst\n</think>\n\nanswer");
        assert_eq!((r.as_str(), a), ("first", "answer"));
        let (r, a) = split_thinking("plain");
        assert_eq!((r.as_str(), a), ("", "plain"));
    }
}
