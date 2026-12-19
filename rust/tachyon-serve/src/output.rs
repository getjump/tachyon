//! Streaming parser for model output: the reasoning block and Qwen
//! XML-style tool calls, turned into protocol-neutral events.
//!
//! Output that opens with the think tag is reasoning until the closing tag.
//! With tools enabled, `<tool_call>` blocks in the answer become calls:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Arguments stream as JSON text, one fragment per completed parameter, typed
//! by the tool's JSON Schema (`string` stays a string, other types parse as
//! JSON when they can).
//!
//! Muse Glimmer writes messages instead: `to=RECIPIENT<|message|>BODY` closed
//! by `<|eom|>` or `<|eot|>`, each after `<|start|>assistant`. A message to
//! `self` is reasoning, to `user` or `commentary` the answer, and to any
//! other recipient a call written as
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="NAME">
//! <atem:parameter name="KEY">VALUE</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! The parser switches to that grammar when the output opens with `to=` or
//! `<|start|>`; every other output keeps the grammar above.

use serde_json::Value;

use crate::backend::ToolSpec;

pub const THINK_OPEN: &str = "\x3cthink\x3e";
pub const THINK_CLOSE: &str = "\x3c/think\x3e";
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";
/// ZAYA's call tags around the same `<function=...>` body.
pub const ZAYA_TOOL_OPEN: &str = "<zyphra_tool_call>";
pub const ZAYA_TOOL_CLOSE: &str = "</zyphra_tool_call>";
/// Every recognised `(open, close)` call tag pair.
const TOOL_TAGS: [(&str, &str); 2] = [(TOOL_OPEN, TOOL_CLOSE), (ZAYA_TOOL_OPEN, ZAYA_TOOL_CLOSE)];
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";
const MSG_START: &str = "<|start|>";
const MSG_BODY: &str = "<|message|>";
const MSG_EOM: &str = "<|eom|>";
const MSG_EOT: &str = "<|eot|>";
const MSG_ENDS: [&str; 3] = [MSG_EOM, MSG_EOT, MSG_START];
const ATEM_INVOKE: &str = "<atem:invoke name=\"";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM: &str = "<atem:parameter name=\"";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";
/// A header that has not reached `<|message|>` after this many bytes is text.
const MAX_HEADER: usize = 512;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutEvent {
    ReasoningStart,
    Reasoning(String),
    ReasoningEnd,
    Content(String),
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgs {
        index: usize,
        delta: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Start,
    Reasoning,
    Content,
    Call(CallSt),
    Msg(MsgSt),
}

/// Where the Muse Glimmer grammar is inside a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MsgSt {
    /// Before `<|message|>`: `<|start|>assistant to=RECIPIENT`.
    Header,
    Reasoning,
    Content,
    Call,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallSt {
    /// After `<tool_call>`, before `<function=`.
    Open,
    /// Inside `<function=`, reading the name up to `>`.
    Name,
    /// Between parameters.
    Body,
    /// Inside `<parameter=`, reading the key up to `>`.
    Key,
    /// Reading a parameter value up to `</parameter>`.
    Value,
    /// After `</function>`, waiting for `</tool_call>`.
    Close,
}

/// Incremental output parser for one choice.
pub struct OutputParser {
    tools: Vec<ToolSpec>,
    parse_tools: bool,
    mode: Mode,
    buf: String,
    calls: usize,
    name: String,
    key: String,
    value: String,
    params: usize,
    id_seed: u64,
    /// The tag pair of the call being parsed (the first seen opener).
    tags: (&'static str, &'static str),
    /// `finish` closed a call that had not seen its closing tag: the call is
    /// cut (max_tokens), and its arguments are incomplete.
    truncated_call: bool,
    /// Muse Glimmer: a reasoning block is open (consecutive messages to
    /// `self` form one block).
    msg_reasoning: bool,
    /// Muse Glimmer: an answer message was already emitted.
    msg_content: bool,
    /// Muse Glimmer: the call message's `<atem:invoke>` was read.
    call_started: bool,
    /// Muse Glimmer: the call's arguments are closed.
    call_closed: bool,
    /// Whether a parameter value loses one newline at each end (the Qwen
    /// format prints them on their own lines; Muse Glimmer's values are exact).
    strip_value: bool,
}

impl OutputParser {
    /// `tools` empty disables tool-call parsing; reasoning is always split.
    pub fn new(tools: Vec<ToolSpec>, id_seed: u64) -> Self {
        Self {
            parse_tools: !tools.is_empty(),
            tools,
            mode: Mode::Start,
            buf: String::new(),
            calls: 0,
            name: String::new(),
            key: String::new(),
            value: String::new(),
            params: 0,
            id_seed,
            tags: TOOL_TAGS[0],
            truncated_call: false,
            msg_reasoning: false,
            msg_content: false,
            call_started: false,
            call_closed: false,
            strip_value: true,
        }
    }

    /// Number of tool calls started so far.
    pub fn tool_calls(&self) -> usize {
        self.calls
    }

    /// Whether [`Self::finish`] closed a call that never reached its closing
    /// tag (the stream ended inside the call's arguments).
    pub fn call_truncated(&self) -> bool {
        self.truncated_call
    }

    pub fn push(&mut self, text: &str) -> Vec<OutEvent> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.drain(&mut out, false);
        out
    }

    /// End of stream: flush held text and close an open call.
    pub fn finish(&mut self) -> Vec<OutEvent> {
        let mut out = Vec::new();
        self.drain(&mut out, true);
        match self.mode {
            Mode::Reasoning => {
                if !self.buf.is_empty() {
                    out.push(OutEvent::Reasoning(std::mem::take(&mut self.buf)));
                }
                out.push(OutEvent::ReasoningEnd);
            }
            Mode::Start | Mode::Content => {
                if !self.buf.is_empty() {
                    out.push(OutEvent::Content(std::mem::take(&mut self.buf)));
                }
            }
            Mode::Msg(st) => self.finish_msg(st, &mut out),
            Mode::Call(st) => {
                // Body/Key/Value mean the closing tag never arrived: the call
                // was cut by max_tokens (Open/Name were not a call yet; Close
                // saw `</function>`).
                self.truncated_call = matches!(st, CallSt::Body | CallSt::Key | CallSt::Value);
                let rest = std::mem::take(&mut self.buf);
                match st {
                    CallSt::Open | CallSt::Name => {
                        // Never became a call: keep it as text.
                        let mut text = String::from(self.tags.0);
                        if st == CallSt::Name {
                            text.push_str(FUNCTION_OPEN);
                        }
                        text.push_str(&rest);
                        out.push(OutEvent::Content(text));
                    }
                    CallSt::Value => {
                        self.value.push_str(&rest);
                        self.emit_param(&mut out);
                        self.close_args(&mut out);
                    }
                    CallSt::Body | CallSt::Key => self.close_args(&mut out),
                    CallSt::Close => {}
                }
                self.mode = Mode::Content;
            }
        }
        out
    }

    fn drain(&mut self, out: &mut Vec<OutEvent>, eof: bool) {
        loop {
            let progressed = match self.mode {
                Mode::Start => self.step_start(out, eof),
                Mode::Reasoning => self.step_reasoning(out),
                Mode::Content => self.step_content(out),
                Mode::Call(st) => self.step_call(st, out),
                Mode::Msg(st) => self.step_msg(st, out),
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_start(&mut self, out: &mut Vec<OutEvent>, eof: bool) -> bool {
        let trimmed = self.buf.trim_start();
        if trimmed.starts_with(THINK_OPEN) {
            let skip = self.buf.len() - trimmed.len() + THINK_OPEN.len();
            self.buf.drain(..skip);
            self.mode = Mode::Reasoning;
            out.push(OutEvent::ReasoningStart);
            return true;
        }
        if trimmed.starts_with("to=") || trimmed.starts_with(MSG_START) {
            self.strip_value = false;
            self.mode = Mode::Msg(MsgSt::Header);
            return true;
        }
        if !eof
            && (THINK_OPEN.starts_with(trimmed)
                || "to=".starts_with(trimmed)
                || MSG_START.starts_with(trimmed))
        {
            return false;
        }
        self.mode = Mode::Content;
        true
    }

    fn step_msg(&mut self, st: MsgSt, out: &mut Vec<OutEvent>) -> bool {
        match st {
            MsgSt::Header => {
                let Some(at) = self.buf.find(MSG_BODY) else {
                    if self.buf.len() > MAX_HEADER {
                        self.mode = Mode::Content;
                        return true;
                    }
                    return false;
                };
                let header: String = self.buf.drain(..at).collect();
                self.buf.drain(..MSG_BODY.len());
                let header = header.trim();
                let header = header
                    .strip_prefix(MSG_START)
                    .unwrap_or(header)
                    .trim_start();
                let header = header.strip_prefix("assistant").unwrap_or(header).trim();
                let recipient = header.strip_prefix("to=").map_or("user", str::trim);
                match recipient {
                    "self" => {
                        if !self.msg_reasoning {
                            self.msg_reasoning = true;
                            out.push(OutEvent::ReasoningStart);
                        }
                        self.mode = Mode::Msg(MsgSt::Reasoning);
                    }
                    "user" | "commentary" => {
                        self.close_reasoning(out);
                        if self.msg_content {
                            out.push(OutEvent::Content("\n\n".into()));
                        }
                        self.mode = Mode::Msg(MsgSt::Content);
                    }
                    other if !self.parse_tools => {
                        let _ = other;
                        self.close_reasoning(out);
                        self.mode = Mode::Msg(MsgSt::Content);
                    }
                    other => {
                        self.close_reasoning(out);
                        self.name = other.to_string();
                        self.call_started = false;
                        self.call_closed = false;
                        self.mode = Mode::Msg(MsgSt::Call);
                    }
                }
                true
            }
            MsgSt::Reasoning | MsgSt::Content => {
                let end = msg_end(&self.buf);
                let limit = match end {
                    Some((at, _)) => at,
                    None => self.buf.len() - partial_suffix(&self.buf, &MSG_ENDS),
                };
                if limit > 0 {
                    let text: String = self.buf.drain(..limit).collect();
                    if st == MsgSt::Reasoning {
                        out.push(OutEvent::Reasoning(text));
                    } else {
                        self.msg_content |= !text.trim().is_empty();
                        out.push(OutEvent::Content(text));
                    }
                }
                self.end_msg(end.map(|(_, tag)| tag))
            }
            MsgSt::Call => {
                self.step_atem(out);
                let Some((at, tag)) = msg_end(&self.buf) else {
                    return false;
                };
                let rest: String = self.buf.drain(..at).collect();
                self.end_call(rest, out);
                self.end_msg(Some(tag))
            }
        }
    }

    /// Leave the message whose end marker `tag` starts `buf`.
    fn end_msg(&mut self, tag: Option<&'static str>) -> bool {
        let Some(tag) = tag else {
            return false;
        };
        if tag != MSG_START {
            self.buf.drain(..tag.len());
        }
        self.mode = Mode::Msg(MsgSt::Header);
        true
    }

    fn close_reasoning(&mut self, out: &mut Vec<OutEvent>) {
        if self.msg_reasoning {
            self.msg_reasoning = false;
            out.push(OutEvent::ReasoningEnd);
        }
    }

    /// Parse the call message in `buf` up to its end marker. Complete tags are consumed,
    /// incomplete ones wait.
    fn step_atem(&mut self, out: &mut Vec<OutEvent>) {
        loop {
            let limit = match msg_end(&self.buf) {
                Some((at, _)) => at,
                None => self.buf.len() - partial_suffix(&self.buf, &MSG_ENDS),
            };
            let region = &self.buf[..limit];
            if !self.call_started {
                let Some(at) = region.find(ATEM_INVOKE) else {
                    return;
                };
                let after = at + ATEM_INVOKE.len();
                let Some(close) = region[after..].find("\">") else {
                    return;
                };
                let name = unescape_attr(&region[after..after + close]);
                self.buf.drain(..after + close + 2);
                let name = if name.is_empty() {
                    self.name.clone()
                } else {
                    name
                };
                self.start_call(name, out);
                continue;
            }
            if self.call_closed {
                self.buf.drain(..limit);
                return;
            }
            let param = region.find(ATEM_PARAM);
            let close = region.find(ATEM_INVOKE_CLOSE);
            match (param, close) {
                (Some(p), c) if c.is_none_or(|c| p < c) => {
                    let after = p + ATEM_PARAM.len();
                    let Some(quote) = region[after..].find("\">") else {
                        return;
                    };
                    let value_at = after + quote + 2;
                    let Some(end) = region[value_at..].find(ATEM_PARAM_CLOSE) else {
                        return;
                    };
                    self.key = unescape_attr(&region[after..after + quote]);
                    self.value = region[value_at..value_at + end].to_string();
                    self.buf.drain(..value_at + end + ATEM_PARAM_CLOSE.len());
                    self.emit_param(out);
                }
                (_, Some(c)) => {
                    self.buf.drain(..c + ATEM_INVOKE_CLOSE.len());
                    self.finish_call(out);
                }
                _ => return,
            }
        }
    }

    fn start_call(&mut self, name: String, out: &mut Vec<OutEvent>) {
        self.name = name.clone();
        let index = self.calls;
        self.calls += 1;
        self.params = 0;
        self.call_started = true;
        self.truncated_call = false;
        out.push(OutEvent::ToolStart {
            index,
            id: call_id(self.id_seed, index),
            name,
        });
    }

    fn finish_call(&mut self, out: &mut Vec<OutEvent>) {
        if !self.call_closed {
            self.call_closed = true;
            self.close_args(out);
        }
    }

    /// A call message ended with `rest` unparsed. Without an invoke tag it
    /// never was a call and stays text; an invoke that was not closed is
    /// reported as cut.
    fn end_call(&mut self, rest: String, out: &mut Vec<OutEvent>) {
        if !self.call_started {
            if !rest.trim().is_empty() {
                self.msg_content = true;
                out.push(OutEvent::Content(rest));
            }
        } else if !self.call_closed {
            self.truncated_call = true;
            self.finish_call(out);
        }
    }

    fn finish_msg(&mut self, st: MsgSt, out: &mut Vec<OutEvent>) {
        let rest = std::mem::take(&mut self.buf);
        match st {
            MsgSt::Header => {
                if !rest.trim().is_empty() {
                    out.push(OutEvent::Content(rest));
                }
            }
            MsgSt::Reasoning => {
                if !rest.is_empty() {
                    out.push(OutEvent::Reasoning(rest));
                }
            }
            MsgSt::Content => {
                if !rest.is_empty() {
                    out.push(OutEvent::Content(rest));
                }
            }
            MsgSt::Call => {
                self.end_call(rest, out);
            }
        }
        self.close_reasoning(out);
        self.mode = Mode::Content;
    }

    fn step_reasoning(&mut self, out: &mut Vec<OutEvent>) -> bool {
        if let Some(at) = self.buf.find(THINK_CLOSE) {
            let text: String = self.buf.drain(..at).collect();
            self.buf.drain(..THINK_CLOSE.len());
            if !text.is_empty() {
                out.push(OutEvent::Reasoning(text));
            }
            out.push(OutEvent::ReasoningEnd);
            self.mode = Mode::Content;
            return true;
        }
        let keep = partial_suffix(&self.buf, &[THINK_CLOSE]);
        let cut = self.buf.len() - keep;
        if cut > 0 {
            let text: String = self.buf.drain(..cut).collect();
            out.push(OutEvent::Reasoning(text));
        }
        false
    }

    fn step_content(&mut self, out: &mut Vec<OutEvent>) -> bool {
        if !self.parse_tools {
            if !self.buf.is_empty() {
                out.push(OutEvent::Content(std::mem::take(&mut self.buf)));
            }
            return false;
        }
        let found = TOOL_TAGS
            .iter()
            .filter_map(|&tags| self.buf.find(tags.0).map(|at| (at, tags)))
            .min_by_key(|&(at, _)| at);
        if let Some((at, tags)) = found {
            self.tags = tags;
            let text: String = self.buf.drain(..at).collect();
            self.buf.drain(..tags.0.len());
            if !text.trim().is_empty() {
                out.push(OutEvent::Content(text));
            }
            self.mode = Mode::Call(CallSt::Open);
            return true;
        }
        let keep = partial_suffix(&self.buf, &[TOOL_OPEN, ZAYA_TOOL_OPEN]);
        let cut = self.buf.len() - keep;
        if cut > 0 {
            let text: String = self.buf.drain(..cut).collect();
            if self.calls == 0 || !text.trim().is_empty() {
                out.push(OutEvent::Content(text));
            }
        }
        false
    }

    fn step_call(&mut self, st: CallSt, out: &mut Vec<OutEvent>) -> bool {
        match st {
            CallSt::Open => {
                let trimmed = self.buf.trim_start();
                if trimmed.starts_with(FUNCTION_OPEN) {
                    let skip = self.buf.len() - trimmed.len() + FUNCTION_OPEN.len();
                    self.buf.drain(..skip);
                    self.mode = Mode::Call(CallSt::Name);
                    return true;
                }
                if FUNCTION_OPEN.starts_with(trimmed) {
                    return false;
                }
                // Not our format: surface it as text.
                let rest = std::mem::take(&mut self.buf);
                out.push(OutEvent::Content(format!("{}{rest}", self.tags.0)));
                self.mode = Mode::Content;
                true
            }
            CallSt::Name => {
                let Some(at) = self.buf.find('>') else {
                    return false;
                };
                let name: String = self.buf.drain(..at).collect();
                self.buf.drain(..1);
                self.name = name.trim().to_string();
                let index = self.calls;
                self.calls += 1;
                self.params = 0;
                out.push(OutEvent::ToolStart {
                    index,
                    id: call_id(self.id_seed, index),
                    name: self.name.clone(),
                });
                self.mode = Mode::Call(CallSt::Body);
                true
            }
            CallSt::Body => {
                let trimmed = self.buf.trim_start();
                if trimmed.starts_with(PARAM_OPEN) {
                    let skip = self.buf.len() - trimmed.len() + PARAM_OPEN.len();
                    self.buf.drain(..skip);
                    self.mode = Mode::Call(CallSt::Key);
                    return true;
                }
                if trimmed.starts_with(FUNCTION_CLOSE) {
                    let skip = self.buf.len() - trimmed.len() + FUNCTION_CLOSE.len();
                    self.buf.drain(..skip);
                    self.close_args(out);
                    self.mode = Mode::Call(CallSt::Close);
                    return true;
                }
                if trimmed.starts_with(self.tags.1) {
                    let skip = self.buf.len() - trimmed.len() + self.tags.1.len();
                    self.buf.drain(..skip);
                    self.close_args(out);
                    self.mode = Mode::Content;
                    return true;
                }
                if trimmed.is_empty()
                    || PARAM_OPEN.starts_with(trimmed)
                    || FUNCTION_CLOSE.starts_with(trimmed)
                    || self.tags.1.starts_with(trimmed)
                {
                    return false;
                }
                // Stray text inside a call: drop it up to the next tag.
                match trimmed.find('<') {
                    Some(at) => {
                        let skip = self.buf.len() - trimmed.len() + at;
                        self.buf.drain(..skip);
                        true
                    }
                    None => {
                        self.buf.clear();
                        false
                    }
                }
            }
            CallSt::Key => {
                let Some(at) = self.buf.find('>') else {
                    return false;
                };
                let key: String = self.buf.drain(..at).collect();
                self.buf.drain(..1);
                self.key = key.trim().to_string();
                self.value.clear();
                self.mode = Mode::Call(CallSt::Value);
                true
            }
            CallSt::Value => {
                if let Some(at) = self.buf.find(PARAM_CLOSE) {
                    let value: String = self.buf.drain(..at).collect();
                    self.buf.drain(..PARAM_CLOSE.len());
                    self.value.push_str(&value);
                    self.emit_param(out);
                    self.mode = Mode::Call(CallSt::Body);
                    return true;
                }
                let keep = partial_suffix(&self.buf, &[PARAM_CLOSE]);
                let cut = self.buf.len() - keep;
                let text: String = self.buf.drain(..cut).collect();
                self.value.push_str(&text);
                false
            }
            CallSt::Close => {
                let trimmed = self.buf.trim_start();
                if trimmed.starts_with(self.tags.1) {
                    let skip = self.buf.len() - trimmed.len() + self.tags.1.len();
                    self.buf.drain(..skip);
                    self.mode = Mode::Content;
                    return true;
                }
                if trimmed.is_empty() || self.tags.1.starts_with(trimmed) {
                    return false;
                }
                self.mode = Mode::Content;
                true
            }
        }
    }

    fn emit_param(&mut self, out: &mut Vec<OutEvent>) {
        let raw = if self.strip_value {
            let raw = self.value.strip_prefix('\n').unwrap_or(&self.value);
            raw.strip_suffix('\n').unwrap_or(raw)
        } else {
            &self.value
        };
        let value = typed_value(&self.tools, &self.name, &self.key, raw);
        let key = serde_json::to_string(&self.key).unwrap();
        let value = serde_json::to_string(&value).unwrap();
        let delta = if self.params == 0 {
            format!("{{{key}: {value}")
        } else {
            format!(", {key}: {value}")
        };
        self.params += 1;
        self.value.clear();
        out.push(OutEvent::ToolArgs {
            index: self.calls - 1,
            delta,
        });
    }

    fn close_args(&mut self, out: &mut Vec<OutEvent>) {
        if self.calls == 0 {
            return;
        }
        let delta = if self.params == 0 { "{}" } else { "}" };
        out.push(OutEvent::ToolArgs {
            index: self.calls - 1,
            delta: delta.to_string(),
        });
        self.params = usize::MAX / 2;
    }
}

/// The first message end marker in `buf`, with its position.
fn msg_end(buf: &str) -> Option<(usize, &'static str)> {
    MSG_ENDS
        .iter()
        .filter_map(|&tag| buf.find(tag).map(|at| (at, tag)))
        .min_by_key(|&(at, _)| at)
}

/// Undo the template's attribute escaping (`esc_attr`).
fn unescape_attr(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// Length of the longest suffix of `buf` that is a proper prefix of a tag.
fn partial_suffix(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for tag in tags {
        let max = tag.len().saturating_sub(1).min(buf.len());
        for len in (1..=max).rev() {
            if !buf.is_char_boundary(buf.len() - len) {
                continue;
            }
            if tag.starts_with(&buf[buf.len() - len..]) {
                best = best.max(len);
                break;
            }
        }
    }
    best
}

fn call_id(seed: u64, index: usize) -> String {
    let mut x = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("call_{:016x}", x ^ (x >> 31))
}

fn typed_value(tools: &[ToolSpec], name: &str, key: &str, raw: &str) -> Value {
    let kind = tools
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.parameters.get("properties"))
        .and_then(|p| p.get(key))
        .and_then(|s| s.get("type"));
    let wants_string = match kind {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(ts)) => ts.iter().all(|t| t == "string" || t == "null"),
        _ => true,
    };
    if wants_string {
        if kind.is_none()
            && let Ok(v @ (Value::Object(_) | Value::Array(_))) = serde_json::from_str(raw.trim())
        {
            return v;
        }
        return Value::String(raw.to_string());
    }
    // Qwen3.5's template prints non-string scalars through Python's `str`,
    // so its calls can carry `True`, `False` and `None`.
    let json = match raw.trim() {
        "True" => "true",
        "False" => "false",
        "None" => "null",
        other => other,
    };
    serde_json::from_str(json).unwrap_or_else(|_| Value::String(raw.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather() -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: "get_weather".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}
            }}),
            strict: false,
        }]
    }

    fn run(tools: Vec<ToolSpec>, chunks: &[&str]) -> Vec<OutEvent> {
        let mut p = OutputParser::new(tools, 1);
        let mut out = Vec::new();
        for c in chunks {
            out.extend(p.push(c));
        }
        out.extend(p.finish());
        out
    }

    fn merge(events: &[OutEvent]) -> (String, String, Vec<(String, String)>) {
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for e in events {
            match e {
                OutEvent::Reasoning(t) => reasoning.push_str(t),
                OutEvent::Content(t) => content.push_str(t),
                OutEvent::ToolStart { name, .. } => calls.push((name.clone(), String::new())),
                OutEvent::ToolArgs { index, delta } => calls[*index].1.push_str(delta),
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    fn chunked(tools: Vec<ToolSpec>, text: &str, step: usize) -> Vec<OutEvent> {
        let mut chars = text.chars().peekable();
        let mut chunks = Vec::new();
        while chars.peek().is_some() {
            chunks.push(chars.by_ref().take(step).collect::<String>());
        }
        let refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
        run(tools, &refs)
    }

    const GLIMMER_CALL: &str = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris & Rome</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    #[test]
    fn glimmer_reasoning_and_answer() {
        let text = " to=self<|message|>plan it<|eom|><|start|>assistant to=user<|message|>Paris.";
        for step in [1usize, 2, 5, text.len()] {
            let events = chunked(Vec::new(), text, step);
            let (r, c, calls) = merge(&events);
            assert_eq!(
                (r.as_str(), c.as_str()),
                ("plan it", "Paris."),
                "step {step}"
            );
            assert!(calls.is_empty());
            assert_eq!(events.first(), Some(&OutEvent::ReasoningStart));
            assert_eq!(
                events
                    .iter()
                    .filter(|e| **e == OutEvent::ReasoningEnd)
                    .count(),
                1
            );
        }
    }

    #[test]
    fn glimmer_messages_to_self_form_one_block_and_answers_are_separated() {
        let text = " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|><|start|>assistant to=commentary<|message|>One.<|eom|><|start|>assistant to=user<|message|>Two.<|eot|>";
        let events = chunked(Vec::new(), text, 3);
        let (r, c, _) = merge(&events);
        assert_eq!((r.as_str(), c.as_str()), ("ab", "One.\n\nTwo."));
        let starts = events
            .iter()
            .filter(|e| **e == OutEvent::ReasoningStart)
            .count();
        assert_eq!(starts, 1);
    }

    #[test]
    fn glimmer_tool_call_streams_typed_arguments() {
        let text = format!(
            " to=self<|message|>look<|eom|><|start|>assistant{GLIMMER_CALL}<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        for step in [1usize, 4, 9, text.len()] {
            let ev = chunked(weather(), &text, step);
            let (r, c, calls) = merge(&ev);
            assert_eq!(r, "look");
            assert_eq!(c, "", "step {step}");
            assert_eq!(calls.len(), 2, "step {step}");
            let args: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(args, json!({"city": "Paris & Rome", "days": 3}));
            assert_eq!(calls[1].1, "{}");
        }
    }

    #[test]
    fn glimmer_call_keeps_values_exact_and_survives_a_cut() {
        let text = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">\n Oslo\n</atem:parameter>\n<atem:parameter name=\"days\">4";
        let mut p = OutputParser::new(weather(), 1);
        let mut events = p.push(text);
        events.extend(p.finish());
        assert!(p.call_truncated());
        let (_, _, calls) = merge(&events);
        assert_eq!(calls[0].1, "{\"city\": \"\\n Oslo\\n\"}");
    }

    #[test]
    fn glimmer_malformed_call_messages_are_not_complete_calls() {
        for step in [1usize, 5, 200] {
            let text = " to=get_weather<|message|>city Oslo<|eot|>";
            let (_, c, calls) = merge(&chunked(weather(), text, step));
            assert!(calls.is_empty(), "step {step}");
            assert_eq!(c, "city Oslo", "step {step}");
        }
        let open = " to=get_weather<|message|><atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Os<|eot|>";
        let mut p = OutputParser::new(weather(), 1);
        p.push(open);
        assert!(p.call_truncated());
        p.finish();
        assert!(p.call_truncated());

        let mut p = OutputParser::new(weather(), 1);
        p.push(&format!("{GLIMMER_CALL}<|eot|>"));
        p.finish();
        assert!(!p.call_truncated());
    }

    #[test]
    fn glimmer_call_text_is_content_without_tools() {
        let (_, c, calls) = merge(&chunked(Vec::new(), GLIMMER_CALL, 7));
        assert!(calls.is_empty());
        assert!(c.contains("<atem:function_calls>"));
    }

    #[test]
    fn glimmer_plain_answer_and_other_openings_are_unchanged() {
        let (r, c, _) = merge(&chunked(Vec::new(), "Paris, of course.", 2));
        assert_eq!((r.as_str(), c.as_str()), ("", "Paris, of course."));
        let (_, c, _) = merge(&chunked(Vec::new(), "to be or not to be", 2));
        assert_eq!(c, "to be or not to be");
    }

    #[test]
    fn reasoning_splits_across_chunks() {
        let text = format!("{THINK_OPEN}plan it{THINK_CLOSE}\n\nanswer");
        let chunks: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let events = run(Vec::new(), &refs);
        assert_eq!(events.first(), Some(&OutEvent::ReasoningStart));
        let (r, c, calls) = merge(&events);
        assert_eq!(r, "plan it");
        assert_eq!(c, "\n\nanswer");
        assert!(calls.is_empty());
    }

    #[test]
    fn tool_calls_stream_typed_arguments() {
        let text = "Let me check.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>";
        for step in [1usize, 3, 7, text.len()] {
            let chunks: Vec<&str> = text
                .as_bytes()
                .chunks(step)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            let (_, content, calls) = merge(&run(weather(), &chunks));
            assert_eq!(content, "Let me check.");
            assert_eq!(calls.len(), 2);
            let args: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(args, json!({"city": "Paris", "days": 3}));
            assert_eq!(calls[1].1, "{}");
        }
    }

    #[test]
    fn zaya_tool_tags_parse_like_qwen_ones() {
        let text = "Checking.<zyphra_tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</zyphra_tool_call>\n";
        for step in [1usize, 5, text.len()] {
            let chunks: Vec<&str> = text
                .as_bytes()
                .chunks(step)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            let (_, content, calls) = merge(&run(weather(), &chunks));
            assert_eq!(content, "Checking.");
            assert_eq!(calls.len(), 1);
            let args: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(args, json!({"city": "Paris", "days": 3}));
        }
    }

    #[test]
    fn without_tools_markup_is_text_and_truncated_calls_close() {
        let text = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
        let (_, content, calls) = merge(&run(Vec::new(), &[text]));
        assert_eq!(content, text);
        assert!(calls.is_empty());

        let (_, _, calls) = merge(&run(
            weather(),
            &["<tool_call>\n<function=get_weather>\n<parameter=city>\nRo"],
        ));
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args, json!({"city": "Ro"}));
    }

    /// Qwen3.5's own rendering of a call reads back as the same call.
    #[test]
    fn qwen35_rendered_calls_round_trip() {
        use tachyon_model::chat_template::{ChatTemplate, Message, Role, TemplateFamily, ToolCall};
        let tools = vec![ToolSpec {
            name: "book".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {
                "city": {"type": "string"}, "nights": {"type": "integer"},
                "pets": {"type": "boolean"}, "tags": {"type": "array"},
                "note": {"type": "string"}, "extra": {"type": "object"},
            }}),
            strict: false,
        }];
        let args = json!({
            "city": "Oslo", "nights": 3, "pets": true, "tags": ["a", "b"],
            "note": "line 1\nline 2", "extra": {"k": null},
        });
        let mut assistant = Message::new(Role::Assistant, "Booking.");
        assistant.tool_calls =
            vec![ToolCall::from_json(&json!({"name": "book", "arguments": args})).unwrap()];
        let template = ChatTemplate {
            family: TemplateFamily::Qwen35,
            ..ChatTemplate::default()
        };
        let prompt = template
            .render(&[Message::new(Role::User, "Go."), assistant], &[])
            .unwrap();
        let rendered = prompt
            .rsplit_once("<think>\n\n</think>\n\n")
            .map(|(_, tail)| tail)
            .unwrap()
            .strip_suffix("<|im_end|>\n")
            .unwrap();
        for step in [1usize, 4, rendered.len()] {
            let chunks: Vec<&str> = rendered
                .as_bytes()
                .chunks(step)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            let (_, content, calls) = merge(&run(tools.clone(), &chunks));
            assert_eq!(content.trim(), "Booking.");
            assert_eq!(calls.len(), 1);
            let back: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(back, args);
        }
    }

    #[test]
    fn python_scalars_type_by_schema() {
        let tools = vec![ToolSpec {
            name: "f".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {
                "a": {"type": "boolean"}, "b": {"type": ["integer", "null"]},
                "c": {"type": "string"},
            }}),
            strict: false,
        }];
        let text = "<tool_call>\n<function=f>\n<parameter=a>\nFalse\n</parameter>\n<parameter=b>\nNone\n</parameter>\n<parameter=c>\nNone\n</parameter>\n</function>\n</tool_call>";
        let (_, _, calls) = merge(&run(tools, &[text]));
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args, json!({"a": false, "b": null, "c": "None"}));
    }

    #[test]
    fn prefill_forced_call_parses() {
        let mut p = OutputParser::new(weather(), 9);
        let mut events = p.push("<tool_call>\n<function=");
        events.extend(p.push("get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>"));
        events.extend(p.finish());
        let (_, content, calls) = merge(&events);
        assert!(content.is_empty());
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, "{\"city\": \"Oslo\"}");
    }
}
