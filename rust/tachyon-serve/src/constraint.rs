//! Structured output: `response_format` parsing and a byte-level JSON
//! automaton guided by a JSON Schema subset.
//!
//! The automaton answers one question for the sampler: does appending these
//! bytes keep the output a viable prefix of a conforming document? It is
//! backend-neutral (bytes in, bool out), so any engine that can map token ids
//! to bytes masks logits with it.
//!
//! Supported schema keywords: `type` (string or list), `properties`,
//! `required`, `additionalProperties` (bool or schema), `items`, `minItems`,
//! `maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `allOf` with one member,
//! `nullable`, `$ref` into `#/$defs` / `#/definitions` / `#`. String formats,
//! `pattern`, numeric bounds and string lengths are not enforced.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

/// Parsed `response_format` / `text.format`.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
}

impl ResponseFormat {
    /// Accepts the Chat shape (`{"type":"json_schema","json_schema":{...}}`)
    /// and the Responses shape (fields inline).
    pub fn from_wire(value: &Value) -> Result<Self, String> {
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or("response_format.type is required")?;
        match kind {
            "text" => Ok(Self::Text),
            "json_object" => Ok(Self::JsonObject),
            "json_schema" => {
                let body = value.get("json_schema").unwrap_or(value);
                let name = body
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("response")
                    .to_string();
                let schema = body
                    .get("schema")
                    .cloned()
                    .ok_or("response_format.json_schema.schema is required")?;
                if !schema.is_object() && !schema.is_boolean() {
                    return Err("response_format.json_schema.schema must be an object".into());
                }
                let strict = body.get("strict").and_then(Value::as_bool).unwrap_or(false);
                Compiled::new(&schema, strict)?;
                Ok(Self::JsonSchema {
                    name,
                    schema,
                    strict,
                })
            }
            other => Err(format!("unsupported response_format type '{other}'")),
        }
    }

    /// The automaton for this format, `None` for plain text.
    /// Parse and compile a wire value without keeping the result: what an
    /// adapter runs before queueing, so a bad schema is a `400`, not an
    /// engine error.
    pub fn check_wire(value: &Value) -> Result<(), String> {
        Self::from_wire(value)?.constraint().map(|_| ())
    }

    pub fn constraint(&self) -> Result<Option<JsonConstraint>, String> {
        match self {
            Self::Text => Ok(None),
            Self::JsonObject => Ok(Some(JsonConstraint::new(Arc::new(Compiled::object())))),
            Self::JsonSchema { schema, strict, .. } => Ok(Some(JsonConstraint::new(Arc::new(
                Compiled::new(schema, *strict)?,
            )))),
        }
    }
}

const T_OBJECT: u8 = 1;
const T_ARRAY: u8 = 2;
const T_STRING: u8 = 4;
const T_NUMBER: u8 = 8;
const T_INTEGER: u8 = 16;
const T_BOOLEAN: u8 = 32;
const T_NULL: u8 = 64;
const T_ALL: u8 = 127;

const MAX_WS_RUN: u8 = 24;
const MAX_STRING: usize = 16 * 1024;
const MAX_NUMBER: usize = 40;
const MAX_ALTS: usize = 16;
const MAX_DEPTH: usize = 64;

type NodeId = usize;

#[derive(Debug)]
enum Node {
    /// Placeholder while a `$ref` target compiles.
    Pending,
    Types {
        types: u8,
        object: Obj,
        array: Arr,
    },
    Enum(Vec<Vec<u8>>),
    AnyOf(Vec<NodeId>),
    Alias(NodeId),
}

#[derive(Debug, Default)]
struct Obj {
    props: Vec<(Vec<u8>, NodeId)>,
    required: Vec<usize>,
    /// Schema for keys outside `props`; `None` forbids them.
    additional: Option<NodeId>,
}

#[derive(Debug, Default)]
struct Arr {
    items: NodeId,
    min: usize,
    max: Option<usize>,
}

/// A compiled schema: an arena of nodes, root at 0.
#[derive(Debug)]
pub struct Compiled {
    nodes: Vec<Node>,
    root: NodeId,
}

const ANY: NodeId = 0;

impl Compiled {
    fn base() -> Self {
        let nodes = vec![Node::Types {
            types: T_ALL,
            object: Obj {
                props: Vec::new(),
                required: Vec::new(),
                additional: Some(ANY),
            },
            array: Arr {
                items: ANY,
                min: 0,
                max: None,
            },
        }];
        Self { nodes, root: ANY }
    }

    /// Any JSON object (`json_object` mode).
    pub fn object() -> Self {
        let mut c = Self::base();
        c.nodes.push(Node::Types {
            types: T_OBJECT,
            object: Obj {
                props: Vec::new(),
                required: Vec::new(),
                additional: Some(ANY),
            },
            array: Arr::default(),
        });
        c.root = 1;
        c
    }

    pub fn new(schema: &Value, strict: bool) -> Result<Self, String> {
        let mut c = Self::base();
        let mut refs = HashMap::new();
        let root = c.compile(schema, schema, strict, &mut refs, 0)?;
        c.root = root;
        Ok(c)
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn compile(
        &mut self,
        root: &Value,
        schema: &Value,
        strict: bool,
        refs: &mut HashMap<String, NodeId>,
        depth: usize,
    ) -> Result<NodeId, String> {
        if depth > MAX_DEPTH {
            return Err("schema is nested too deeply".into());
        }
        let map = match schema {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => {
                return Ok(self.push(Node::Types {
                    types: 0,
                    object: Obj::default(),
                    array: Arr::default(),
                }));
            }
            Value::Object(map) => map,
            _ => return Err("schema must be an object or boolean".into()),
        };
        if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
            if let Some(&id) = refs.get(reference) {
                return Ok(id);
            }
            let target = resolve_ref(root, reference)
                .ok_or_else(|| format!("unresolved $ref '{reference}'"))?;
            let id = self.push(Node::Pending);
            refs.insert(reference.to_string(), id);
            let inner = self.compile(root, target, strict, refs, depth + 1)?;
            self.nodes[id] = Node::Alias(inner);
            return Ok(id);
        }
        if let Some(value) = map.get("const") {
            return Ok(self.push(Node::Enum(vec![serde_json::to_vec(value).unwrap()])));
        }
        if let Some(values) = map.get("enum") {
            let values = values.as_array().ok_or("enum must be an array")?;
            if values.is_empty() {
                return Err("enum must not be empty".into());
            }
            let texts = values
                .iter()
                .map(|v| serde_json::to_vec(v).unwrap())
                .collect();
            return Ok(self.push(Node::Enum(texts)));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(alts) = map.get(key) {
                let alts = alts
                    .as_array()
                    .ok_or_else(|| format!("{key} must be an array"))?;
                if alts.is_empty() {
                    return Err(format!("{key} must not be empty"));
                }
                let mut ids = Vec::with_capacity(alts.len());
                for alt in alts {
                    ids.push(self.compile(root, alt, strict, refs, depth + 1)?);
                }
                return Ok(self.push(Node::AnyOf(ids)));
            }
        }
        if let Some(all) = map.get("allOf").and_then(Value::as_array) {
            if all.len() == 1 {
                return self.compile(root, &all[0], strict, refs, depth + 1);
            }
            return Err("allOf with more than one schema is not supported".into());
        }

        let mut types = match map.get("type") {
            Some(Value::String(t)) => type_bit(t)?,
            Some(Value::Array(ts)) => {
                let mut bits = 0;
                for t in ts {
                    bits |= type_bit(t.as_str().ok_or("type entries must be strings")?)?;
                }
                bits
            }
            Some(_) => return Err("type must be a string or an array".into()),
            None if map.contains_key("properties") => T_OBJECT,
            None if map.contains_key("items") => T_ARRAY,
            None => T_ALL,
        };
        if map.get("nullable").and_then(Value::as_bool) == Some(true) {
            types |= T_NULL;
        }

        let mut object = Obj {
            props: Vec::new(),
            required: Vec::new(),
            additional: Some(ANY),
        };
        if types & T_OBJECT != 0 {
            if let Some(props) = map.get("properties") {
                let props = props.as_object().ok_or("properties must be an object")?;
                for (name, sub) in props {
                    let id = self.compile(root, sub, strict, refs, depth + 1)?;
                    object.props.push((
                        serde_json::to_vec(&Value::String(name.clone())).unwrap(),
                        id,
                    ));
                }
            }
            if let Some(required) = map.get("required") {
                let required = required.as_array().ok_or("required must be an array")?;
                for name in required {
                    let name = name.as_str().ok_or("required entries must be strings")?;
                    let quoted = serde_json::to_vec(&Value::String(name.to_string())).unwrap();
                    match object.props.iter().position(|(k, _)| *k == quoted) {
                        Some(i) => object.required.push(i),
                        None => {
                            let id = ANY;
                            object.props.push((quoted, id));
                            object.required.push(object.props.len() - 1);
                        }
                    }
                }
            }
            object.additional = match map.get("additionalProperties") {
                Some(Value::Bool(false)) => None,
                Some(Value::Bool(true)) => Some(ANY),
                Some(sub @ Value::Object(_)) => {
                    Some(self.compile(root, sub, strict, refs, depth + 1)?)
                }
                Some(_) => return Err("additionalProperties must be a boolean or schema".into()),
                None if strict => None,
                None => Some(ANY),
            };
        }
        let mut array = Arr {
            items: ANY,
            min: 0,
            max: None,
        };
        if types & T_ARRAY != 0 {
            if let Some(items) = map.get("items") {
                array.items = self.compile(root, items, strict, refs, depth + 1)?;
            }
            array.min = map.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
            array.max = map
                .get("maxItems")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
        }
        Ok(self.push(Node::Types {
            types,
            object,
            array,
        }))
    }

    fn resolve(&self, mut id: NodeId) -> NodeId {
        while let Node::Alias(next) = self.nodes[id] {
            id = next;
        }
        id
    }
}

fn type_bit(name: &str) -> Result<u8, String> {
    Ok(match name {
        "object" => T_OBJECT,
        "array" => T_ARRAY,
        "string" => T_STRING,
        "number" => T_NUMBER | T_INTEGER,
        "integer" => T_INTEGER,
        "boolean" => T_BOOLEAN,
        "null" => T_NULL,
        other => return Err(format!("unknown schema type '{other}'")),
    })
}

fn resolve_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let path = reference.strip_prefix('#')?;
    if path.is_empty() {
        return Some(root);
    }
    root.pointer(path)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjSt {
    Open,
    Key,
    Colon,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrSt {
    Open,
    Item,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumSt {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpInt,
}

impl NumSt {
    fn complete(self) -> bool {
        matches!(self, NumSt::Zero | NumSt::Int | NumSt::Frac | NumSt::ExpInt)
    }
}

#[derive(Clone, Debug)]
enum Frame {
    Value(NodeId),
    Obj {
        node: NodeId,
        st: ObjSt,
        seen: Vec<Vec<u8>>,
        key: Vec<u8>,
    },
    Arr {
        node: NodeId,
        st: ArrSt,
        count: usize,
    },
    Str {
        /// `Some(buf)` for an object key (kept for matching), `None` for a value.
        key: Option<Vec<u8>>,
        len: usize,
        /// 0 none, 1 after a backslash, 2..=5 hex digits still due.
        esc: u8,
    },
    Num {
        st: NumSt,
        integer: bool,
        len: usize,
    },
    Lit {
        text: &'static [u8],
        pos: usize,
    },
    Enum {
        node: NodeId,
        buf: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
struct Stack {
    frames: Vec<Frame>,
    ws: u8,
}

/// Incremental JSON automaton for one generation.
#[derive(Clone, Debug)]
pub struct JsonConstraint {
    schema: Arc<Compiled>,
    alts: Vec<Stack>,
}

impl JsonConstraint {
    fn new(schema: Arc<Compiled>) -> Self {
        let root = schema.root;
        Self {
            schema,
            alts: vec![Stack {
                frames: vec![Frame::Value(root)],
                ws: 0,
            }],
        }
    }

    /// Whether `bytes` can follow the text accepted so far.
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        let mut probe = self.clone();
        probe.advance(bytes)
    }

    /// Consume `bytes`; returns `false` (and leaves the automaton dead) when
    /// they cannot follow.
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            let mut next = Vec::with_capacity(self.alts.len());
            for stack in self.alts.drain(..) {
                feed(&self.schema, stack, b, &mut next);
                if next.len() > MAX_ALTS {
                    next.truncate(MAX_ALTS);
                }
            }
            self.alts = next;
            if self.alts.is_empty() {
                return false;
            }
        }
        true
    }

    /// A complete document has been produced (generation may stop here).
    pub fn is_complete(&self) -> bool {
        self.alts.iter().any(|s| match s.frames.as_slice() {
            [] => true,
            [Frame::Num { st, .. }] => st.complete(),
            _ => false,
        })
    }

    /// The document is complete and nothing but whitespace can follow.
    pub fn is_closed(&self) -> bool {
        self.alts.iter().all(|s| s.frames.is_empty())
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

fn feed(schema: &Compiled, mut stack: Stack, b: u8, out: &mut Vec<Stack>) {
    let Some(top) = stack.frames.pop() else {
        if is_ws(b) && stack.ws < MAX_WS_RUN {
            stack.ws += 1;
            out.push(stack);
        }
        return;
    };
    match top {
        Frame::Value(node) => {
            if is_ws(b) {
                if stack.ws < MAX_WS_RUN {
                    stack.ws += 1;
                    stack.frames.push(Frame::Value(node));
                    out.push(stack);
                }
                return;
            }
            let node = schema.resolve(node);
            match &schema.nodes[node] {
                Node::Pending | Node::Alias(_) => {}
                Node::AnyOf(alts) => {
                    for &alt in alts {
                        let mut fork = stack.clone();
                        fork.frames.push(Frame::Value(alt));
                        feed(schema, fork, b, out);
                    }
                }
                Node::Enum(_) => {
                    stack.frames.push(Frame::Enum {
                        node,
                        buf: Vec::new(),
                    });
                    feed(schema, stack, b, out);
                }
                Node::Types { types, .. } => {
                    let types = *types;
                    stack.ws = 0;
                    let frame = match b {
                        b'{' if types & T_OBJECT != 0 => Frame::Obj {
                            node,
                            st: ObjSt::Open,
                            seen: Vec::new(),
                            key: Vec::new(),
                        },
                        b'[' if types & T_ARRAY != 0 => Frame::Arr {
                            node,
                            st: ArrSt::Open,
                            count: 0,
                        },
                        b'"' if types & T_STRING != 0 => Frame::Str {
                            key: None,
                            len: 0,
                            esc: 0,
                        },
                        b'-' if types & T_INTEGER != 0 => Frame::Num {
                            st: NumSt::Sign,
                            integer: types & T_NUMBER == 0,
                            len: 1,
                        },
                        b'0' if types & T_INTEGER != 0 => Frame::Num {
                            st: NumSt::Zero,
                            integer: types & T_NUMBER == 0,
                            len: 1,
                        },
                        b'1'..=b'9' if types & T_INTEGER != 0 => Frame::Num {
                            st: NumSt::Int,
                            integer: types & T_NUMBER == 0,
                            len: 1,
                        },
                        b't' if types & T_BOOLEAN != 0 => Frame::Lit {
                            text: b"true",
                            pos: 1,
                        },
                        b'f' if types & T_BOOLEAN != 0 => Frame::Lit {
                            text: b"false",
                            pos: 1,
                        },
                        b'n' if types & T_NULL != 0 => Frame::Lit {
                            text: b"null",
                            pos: 1,
                        },
                        _ => return,
                    };
                    stack.frames.push(frame);
                    out.push(stack);
                }
            }
        }
        Frame::Enum { node, mut buf } => {
            let Node::Enum(texts) = &schema.nodes[node] else {
                return;
            };
            buf.push(b);
            if texts.iter().any(|t| t.starts_with(&buf)) {
                let exact = texts.contains(&buf);
                let longer = texts
                    .iter()
                    .any(|t| t.len() > buf.len() && t.starts_with(&buf));
                if !(exact && !longer) {
                    stack.frames.push(Frame::Enum { node, buf });
                }
                stack.ws = 0;
                out.push(stack);
                return;
            }
            buf.pop();
            if texts.contains(&buf) {
                feed(schema, stack, b, out);
            }
        }
        Frame::Lit { text, pos } => {
            if text[pos] == b {
                if pos + 1 < text.len() {
                    stack.frames.push(Frame::Lit { text, pos: pos + 1 });
                }
                out.push(stack);
            }
        }
        Frame::Num { st, integer, len } => {
            let next = match (st, b) {
                (NumSt::Sign, b'0') => Some(NumSt::Zero),
                (NumSt::Sign, b'1'..=b'9') => Some(NumSt::Int),
                (NumSt::Int, b'0'..=b'9') => Some(NumSt::Int),
                (NumSt::Zero | NumSt::Int, b'.') if !integer => Some(NumSt::Dot),
                (NumSt::Dot | NumSt::Frac, b'0'..=b'9') => Some(NumSt::Frac),
                (NumSt::Zero | NumSt::Int | NumSt::Frac, b'e' | b'E') if !integer => {
                    Some(NumSt::Exp)
                }
                (NumSt::Exp, b'+' | b'-') => Some(NumSt::ExpSign),
                (NumSt::Exp | NumSt::ExpSign | NumSt::ExpInt, b'0'..=b'9') => Some(NumSt::ExpInt),
                _ => None,
            };
            match next {
                Some(st) if len < MAX_NUMBER => {
                    stack.frames.push(Frame::Num {
                        st,
                        integer,
                        len: len + 1,
                    });
                    out.push(stack);
                }
                Some(_) => {}
                None if st.complete() => feed(schema, stack, b, out),
                None => {}
            }
        }
        Frame::Str { key, len, esc } => {
            let mut key = key;
            let esc = match esc {
                0 => match b {
                    b'"' => {
                        close_string(schema, stack, key, out);
                        return;
                    }
                    b'\\' => 1,
                    0..=0x1f => return,
                    _ => 0,
                },
                1 => match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                    b'u' => 5,
                    _ => return,
                },
                n => {
                    if !b.is_ascii_hexdigit() {
                        return;
                    }
                    if n == 2 { 0 } else { n - 1 }
                }
            };
            if len >= MAX_STRING {
                return;
            }
            if let Some(buf) = key.as_mut() {
                buf.push(b);
                if !key_viable(schema, &stack, buf) {
                    return;
                }
            }
            stack.frames.push(Frame::Str {
                key,
                len: len + 1,
                esc,
            });
            out.push(stack);
        }
        Frame::Obj {
            node,
            st,
            seen,
            key,
        } => {
            if is_ws(b) {
                if stack.ws < MAX_WS_RUN {
                    stack.ws += 1;
                    stack.frames.push(Frame::Obj {
                        node,
                        st,
                        seen,
                        key,
                    });
                    out.push(stack);
                }
                return;
            }
            stack.ws = 0;
            let Node::Types { object, .. } = &schema.nodes[node] else {
                return;
            };
            match (st, b) {
                (ObjSt::Open | ObjSt::Key, b'"') => {
                    if !more_keys(object, &seen) {
                        return;
                    }
                    stack.frames.push(Frame::Obj {
                        node,
                        st: ObjSt::Key,
                        seen,
                        key,
                    });
                    stack.frames.push(Frame::Str {
                        key: Some(vec![b'"']),
                        len: 0,
                        esc: 0,
                    });
                    out.push(stack);
                }
                (ObjSt::Open | ObjSt::Value, b'}') => {
                    let done = object
                        .required
                        .iter()
                        .all(|&i| seen.contains(&object.props[i].0));
                    if done {
                        out.push(stack);
                    }
                }
                (ObjSt::Value, b',') => {
                    if more_keys(object, &seen) {
                        stack.frames.push(Frame::Obj {
                            node,
                            st: ObjSt::Key,
                            seen,
                            key,
                        });
                        out.push(stack);
                    }
                }
                (ObjSt::Colon, b':') => {
                    let value = object
                        .props
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map(|(_, id)| *id)
                        .or(object.additional);
                    let Some(value) = value else {
                        return;
                    };
                    let mut seen = seen;
                    seen.push(key);
                    stack.frames.push(Frame::Obj {
                        node,
                        st: ObjSt::Value,
                        seen,
                        key: Vec::new(),
                    });
                    if stack.frames.len() > MAX_DEPTH * 2 {
                        return;
                    }
                    stack.frames.push(Frame::Value(value));
                    out.push(stack);
                }
                _ => {}
            }
        }
        Frame::Arr { node, st, count } => {
            if is_ws(b) {
                if stack.ws < MAX_WS_RUN {
                    stack.ws += 1;
                    stack.frames.push(Frame::Arr { node, st, count });
                    out.push(stack);
                }
                return;
            }
            let Node::Types { array, .. } = &schema.nodes[node] else {
                return;
            };
            match (st, b) {
                (ArrSt::Open | ArrSt::Value, b']') => {
                    if count >= array.min {
                        stack.ws = 0;
                        out.push(stack);
                    }
                }
                (ArrSt::Value, b',') => {
                    if array.max.is_none_or(|max| count < max) {
                        stack.ws = 0;
                        stack.frames.push(Frame::Arr {
                            node,
                            st: ArrSt::Item,
                            count,
                        });
                        out.push(stack);
                    }
                }
                (ArrSt::Open | ArrSt::Item, _) => {
                    if array.max.is_some_and(|max| count >= max)
                        || stack.frames.len() > MAX_DEPTH * 2
                    {
                        return;
                    }
                    stack.frames.push(Frame::Arr {
                        node,
                        st: ArrSt::Value,
                        count: count + 1,
                    });
                    stack.frames.push(Frame::Value(array.items));
                    feed(schema, stack, b, out);
                }
                _ => {}
            }
        }
    }
}

/// Another key may still be added to this object.
fn more_keys(object: &Obj, seen: &[Vec<u8>]) -> bool {
    object.additional.is_some() || object.props.iter().any(|(k, _)| !seen.contains(k))
}

/// The key prefix `buf` (with its opening quote) can still become a key the
/// enclosing object allows.
fn key_viable(schema: &Compiled, stack: &Stack, buf: &[u8]) -> bool {
    let Some(Frame::Obj { node, seen, .. }) = stack.frames.last() else {
        return false;
    };
    let Node::Types { object, .. } = &schema.nodes[*node] else {
        return false;
    };
    if object.additional.is_some() {
        return true;
    }
    object
        .props
        .iter()
        .any(|(k, _)| !seen.contains(k) && k.starts_with(buf))
}

fn close_string(schema: &Compiled, mut stack: Stack, key: Option<Vec<u8>>, out: &mut Vec<Stack>) {
    let Some(mut buf) = key else {
        stack.ws = 0;
        out.push(stack);
        return;
    };
    buf.push(b'"');
    let Some(Frame::Obj {
        node, seen, key, ..
    }) = stack.frames.last_mut()
    else {
        return;
    };
    let Node::Types { object, .. } = &schema.nodes[*node] else {
        return;
    };
    if seen.contains(&buf) {
        return;
    }
    let known = object.props.iter().any(|(k, _)| *k == buf);
    if !known && object.additional.is_none() {
        return;
    }
    *key = buf;
    if let Some(Frame::Obj { st, .. }) = stack.frames.last_mut() {
        *st = ObjSt::Colon;
    }
    stack.ws = 0;
    out.push(stack);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema(v: Value) -> JsonConstraint {
        ResponseFormat::JsonSchema {
            name: "t".into(),
            schema: v,
            strict: true,
        }
        .constraint()
        .unwrap()
        .unwrap()
    }

    fn run(c: &mut JsonConstraint, text: &str) -> bool {
        c.advance(text.as_bytes())
    }

    #[test]
    fn json_object_accepts_objects_only() {
        let mut c = ResponseFormat::JsonObject.constraint().unwrap().unwrap();
        assert!(!c.accepts(b"[1]"));
        assert!(!c.accepts(b"\"x\""));
        assert!(run(
            &mut c,
            "{\"a\": [1, 2.5e3, true, null, {\"b\": \"c\\u00e9\"}]}"
        ));
        assert!(c.is_complete());
        assert!(c.is_closed());
        assert!(c.accepts(b"\n"));
        assert!(!c.accepts(b"x"));
    }

    #[test]
    fn schema_enforces_keys_types_and_required() {
        let c = schema(json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["a", "bb"]}, "maxItems": 2}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        }));
        assert!(c.accepts(b"{\"na"));
        assert!(!c.accepts(b"{\"x"));
        assert!(!c.accepts(b"{\"name\": 1"));
        assert!(c.accepts(b"{\"name\": \"bob\", \"age\": 4"));
        assert!(!c.accepts(b"{\"name\": \"bob\", \"age\": 4.5"));
        assert!(!c.accepts(b"{\"name\": \"bob\"}"));
        assert!(!c.accepts(b"{\"name\": \"bob\", \"name\""));
        assert!(c.accepts(b"{\"name\": \"bob\", \"age\": 4, \"tags\": [\"bb\", \"a\"]}"));
        assert!(!c.accepts(b"{\"name\": \"bob\", \"age\": 4, \"tags\": [\"c"));
        assert!(!c.accepts(b"{\"name\": \"bob\", \"age\": 4, \"tags\": [\"a\", \"a\", "));
        let mut done = c.clone();
        assert!(run(&mut done, "{\"age\": 4, \"name\": \"x\"}"));
        assert!(done.is_complete());
        let mut partial = c.clone();
        assert!(run(&mut partial, "{\"age\": 4"));
        assert!(!partial.is_complete());
        assert!(!partial.accepts(b"}"));
    }

    #[test]
    fn anyof_refs_and_nullable() {
        let c = schema(json!({
            "$defs": {"leaf": {"type": "object", "properties": {"v": {"type": ["number", "null"]}}, "required": ["v"]}},
            "type": "object",
            "properties": {"x": {"anyOf": [{"$ref": "#/$defs/leaf"}, {"type": "string"}]}},
            "required": ["x"]
        }));
        assert!(c.accepts(b"{\"x\": {\"v\": null}}"));
        assert!(c.accepts(b"{\"x\": {\"v\": -0.5}}"));
        assert!(c.accepts(b"{\"x\": \"s\"}"));
        assert!(!c.accepts(b"{\"x\": 1"));
        assert!(!c.accepts(b"{\"x\": {\"v\": 01"));
    }

    #[test]
    fn whitespace_runs_are_bounded() {
        let c = ResponseFormat::JsonObject.constraint().unwrap().unwrap();
        assert!(c.accepts(&[b' '; 24]));
        assert!(!c.accepts(&[b' '; 25]));
    }

    #[test]
    fn recursive_refs_compile() {
        let c = schema(json!({
            "type": "object",
            "properties": {"kids": {"type": "array", "items": {"$ref": "#"}}},
            "required": ["kids"]
        }));
        assert!(c.accepts(b"{\"kids\": [{\"kids\": []}]}"));
    }

    #[test]
    fn wire_shapes_parse() {
        let chat = json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}, "strict": true}});
        let flat = json!({"type": "json_schema", "name": "n", "schema": {"type": "object"}});
        assert!(matches!(
            ResponseFormat::from_wire(&chat),
            Ok(ResponseFormat::JsonSchema { strict: true, .. })
        ));
        assert!(matches!(
            ResponseFormat::from_wire(&flat),
            Ok(ResponseFormat::JsonSchema { strict: false, .. })
        ));
        assert!(ResponseFormat::from_wire(&json!({"type": "xml"})).is_err());
        assert!(
            ResponseFormat::from_wire(
                &json!({"type": "json_schema", "json_schema": {"schema": {"$ref": "#/nope"}}})
            )
            .is_err()
        );
    }
}
