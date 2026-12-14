//! The rest of SGLang's tool-call markups: the XML `invoke` formats, the
//! key/value tag formats, the JSON payload formats and a few one-offs.
//!
//! Most of them are instances of two generic shapes, [`Invoke`] (a call is
//! `<invoke name="f">` with `<parameter name="k">v</parameter>` children) and
//! [`KeyValue`] (a call is `NAME<key>k</key><value>v</value>...` inside a
//! block), which differ per model only in their tags and in how argument
//! text becomes JSON.

use serde_json::{Number, Value};

use crate::formats::{
    args_from_pairs, blocks, json_args_snap, object_run, object_run_keys, object_snap_keys, tool,
    Qwen3Coder,
};
use crate::json::{scan_value, skip_ws, Keys, Scan, CALL_KEYS};
use crate::pythonic::{python_literal, Pythonic};
use crate::{find_markers, Format, Snap, Start, Tool};

// ---------------------------------------------------------------------------
// Argument values

/// The declared type of one argument, with Python-style aliases (`int`,
/// `float`, `dict`, ...) folded into the JSON Schema names.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Ty {
    pub kind: Option<&'static str>,
    pub nullable: bool,
}

fn norm(t: &str) -> &'static str {
    match t.to_ascii_lowercase().as_str() {
        "string" | "str" | "text" | "enum" => "string",
        "integer" | "int" | "long" | "uint" | "int32" | "int64" => "integer",
        "number" | "float" | "double" | "num" | "decimal" => "number",
        "boolean" | "bool" => "boolean",
        "array" | "list" | "tuple" => "array",
        "null" | "none" => "null",
        "any" => "any",
        _ => "object",
    }
}

fn schema_ty(s: &Value) -> Ty {
    let mut ty = Ty::default();
    match s.get("type") {
        Some(Value::String(t)) => ty.kind = Some(norm(t)),
        Some(Value::Array(ts)) => {
            ty.nullable = ts.iter().any(|t| t == "null");
            ty.kind = ts
                .iter()
                .filter_map(Value::as_str)
                .map(norm)
                .find(|t| *t != "null");
        }
        _ => {
            if let Some(e) = s.get("enum").and_then(Value::as_array) {
                if e.iter().all(Value::is_string) {
                    ty.kind = Some("string");
                }
            } else if let Some(alts) = s
                .get("anyOf")
                .or_else(|| s.get("oneOf"))
                .and_then(Value::as_array)
            {
                for a in alts {
                    match schema_ty(a).kind {
                        Some("null") => ty.nullable = true,
                        Some(k) if ty.kind.is_none() => ty.kind = Some(k),
                        _ => {}
                    }
                }
            }
        }
    }
    ty
}

/// The declared type of argument `key` of `tool`.
pub(crate) fn arg_type(tool: Option<&Tool>, key: &str) -> Ty {
    tool.and_then(|t| t.param_schema(key))
        .map(schema_ty)
        .unwrap_or_default()
}

/// How a format reads an argument whose type the tool does not declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Untyped {
    /// The text as a string.
    Raw,
    /// JSON (or a Python literal), else the text.
    Json,
    /// Only `true`, `false` and `null` are read; anything else is text.
    Literals,
}

fn integer(t: &str) -> Option<Value> {
    if let Ok(n) = t.parse::<i64>() {
        return Some(n.into());
    }
    let f = t.parse::<f64>().ok()?;
    (f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15).then(|| (f as i64).into())
}

fn number(t: &str) -> Option<Value> {
    if let Ok(n) = t.parse::<i64>() {
        return Some(n.into());
    }
    let f = t.parse::<f64>().ok()?;
    if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 {
        return Some((f as i64).into());
    }
    Number::from_f64(f).map(Value::Number)
}

fn structured(t: &str) -> Option<Value> {
    serde_json::from_str(t).ok().or_else(|| python_literal(t))
}

/// Argument text converted by its declared type, the way SGLang's XML
/// detectors do: strings stay as written, `null` is null, numbers and
/// booleans are read leniently (`yes`/`on` count as true), and objects and
/// arrays are JSON or Python literals. Text that does not read as its type
/// stays a string.
pub(crate) fn typed_value(raw: &str, ty: &Ty, untyped: Untyped) -> Value {
    let t = raw.trim();
    let is_null = t.eq_ignore_ascii_case("null") || t == "None";
    let text = || Value::String(raw.to_string());
    match ty.kind {
        Some("string") | Some("any") if !(ty.nullable && is_null) => return text(),
        _ if is_null => return Value::Null,
        _ => {}
    }
    match ty.kind {
        Some("integer") => integer(t).unwrap_or_else(text),
        Some("number") => number(t).unwrap_or_else(text),
        Some("boolean") => match t.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Value::Bool(true),
            "false" | "0" | "no" | "off" => Value::Bool(false),
            _ => text(),
        },
        Some(_) => structured(t).unwrap_or_else(text),
        None => match untyped {
            Untyped::Raw => text(),
            Untyped::Json => structured(t).unwrap_or_else(text),
            Untyped::Literals => match t {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => text(),
            },
        },
    }
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// The value of attribute `key` in a tag head such as ` name="f" x='y'`
/// (quoted with either quote, or bare up to whitespace).
fn attr(head: &str, key: &str) -> Option<String> {
    let mut from = 0;
    while let Some(p) = head[from..].find(key) {
        let at = from + p;
        from = at + key.len();
        if at > 0 && !head[..at].ends_with(char::is_whitespace) {
            continue;
        }
        let Some(r) = head[from..].trim_start().strip_prefix('=') else {
            continue;
        };
        let r = r.trim_start();
        return match r.chars().next() {
            Some(q @ ('"' | '\'')) => {
                let body = &r[1..];
                Some(body[..body.find(q)?].to_string())
            }
            _ => r
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        };
    }
    None
}

/// The first `prefix` that is a whole tag name (followed by whitespace,
/// `>` or `/`). A prefix the text ends right after is not yet a match.
fn find_tag(s: &str, prefix: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(p) = s[from..].find(prefix) {
        let at = from + p;
        match s[at + prefix.len()..].chars().next() {
            Some(c) if c.is_whitespace() || c == '>' || c == '/' => return Some(at),
            None => return None,
            _ => from = at + prefix.len(),
        }
    }
    None
}

/// `pat` in `s`, skipping `<![CDATA[...]]>` sections when `cdata` is set.
fn find_outside(s: &str, pat: &str, cdata: bool) -> Option<usize> {
    if !cdata {
        return s.find(pat);
    }
    let mut from = 0;
    loop {
        let p = from + s[from..].find(pat)?;
        match s[from..].find("<![CDATA[").map(|c| from + c) {
            Some(c) if c < p => from = c + s[c..].find("]]>")? + 3,
            _ => return Some(p),
        }
    }
}

/// Arguments as compact JSON (`{"k":v}`), which Spark 2.5's parser sends.
fn args_compact(pairs: &[(String, Value)], done: bool) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&serde_json::to_string(k).unwrap_or_default());
        s.push(':');
        s.push_str(&serde_json::to_string(v).unwrap_or_default());
    }
    if done {
        s.push('}');
    }
    s
}

// ---------------------------------------------------------------------------
// `<invoke name="f"><parameter name="k">v</parameter></invoke>`

/// How an [`Invoke`] format reads a parameter's text.
#[derive(Debug, Clone, Copy)]
enum InvokeValue {
    /// DSML and GCML: `string="true"` keeps the text, anything else is JSON
    /// (else the trimmed text).
    StringAttr,
    /// Typed, after trimming newlines at both ends (MiniMax M2, ERNIE 5.5).
    Newlines(Untyped),
    /// Typed, after trimming whitespace.
    Trimmed(Untyped),
    /// MiniCPM 5: trimmed, `<![CDATA[...]]>` kept literally, XML entities
    /// decoded otherwise.
    Cdata,
}

/// Formats whose calls are `<invoke name="f">` elements holding
/// `<parameter name="k">v</parameter>` children.
pub struct Invoke {
    starts: &'static [&'static str],
    invoke: &'static str,
    invoke_end: &'static str,
    param: &'static str,
    param_end: &'static str,
    value: InvokeValue,
    /// A body that starts with `{` is the arguments object (DSML).
    json_body: bool,
}

impl Invoke {
    fn params(&self, body: &str, t: Option<&Tool>) -> Vec<(String, Value)> {
        let cdata = matches!(self.value, InvokeValue::Cdata);
        let mut pairs = Vec::new();
        let mut rest = body;
        while let Some(p) = find_tag(rest, self.param) {
            let after = &rest[p + self.param.len()..];
            let Some(he) = after.find('>') else { break };
            let head = &after[..he];
            let Some(key) = attr(head, "name") else { break };
            let val = &after[he + 1..];
            let Some(ve) = find_outside(val, self.param_end, cdata) else {
                break;
            };
            let v = self.value(&val[..ve], head, t, &key);
            pairs.push((key, v));
            rest = &val[ve + self.param_end.len()..];
        }
        pairs
    }

    fn value(&self, raw: &str, head: &str, t: Option<&Tool>, key: &str) -> Value {
        let ty = arg_type(t, key);
        match self.value {
            InvokeValue::StringAttr => {
                if attr(head, "string").as_deref() == Some("true") {
                    Value::String(raw.to_string())
                } else {
                    serde_json::from_str(raw.trim())
                        .unwrap_or_else(|_| Value::String(raw.trim().to_string()))
                }
            }
            InvokeValue::Newlines(u) => typed_value(raw.trim_matches('\n'), &ty, u),
            InvokeValue::Trimmed(u) => typed_value(raw.trim(), &ty, u),
            InvokeValue::Cdata => {
                let t = raw.trim();
                let text = match t
                    .strip_prefix("<![CDATA[")
                    .and_then(|x| x.strip_suffix("]]>"))
                {
                    Some(x) => x.to_string(),
                    None => xml_unescape(t),
                };
                typed_value(&text, &ty, Untyped::Raw)
            }
        }
    }
}

impl Format for Invoke {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, self.starts)
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        let cdata = matches!(self.value, InvokeValue::Cdata);
        let mut out = Vec::new();
        let mut rest = section;
        while let Some(p) = find_tag(rest, self.invoke) {
            let after = &rest[p + self.invoke.len()..];
            let Some(he) = after.find('>') else { break };
            let head = &after[..he];
            let Some(name) = attr(head, "name") else {
                rest = &after[he..];
                continue;
            };
            let all = &after[he + 1..];
            if head.trim_end().ends_with('/') {
                // `<invoke name="f"/>`: no arguments.
                out.push(Snap {
                    name: Some(name),
                    args: "{}".into(),
                    complete: true,
                });
                rest = all;
                continue;
            }
            let (body, done) = match find_outside(all, self.invoke_end, cdata) {
                Some(e) => (&all[..e], true),
                None => (all, false),
            };
            let t = tool(tools, &name);
            let lead = body.trim_start();
            if self.json_body && lead.starts_with('{') {
                out.push(json_args_snap(name, lead, done));
            } else {
                let pairs = self.params(body, t);
                out.push(Snap {
                    name: Some(name),
                    args: args_from_pairs(&pairs, done),
                    complete: done,
                });
            }
            if !done {
                break;
            }
            rest = &all[body.len() + self.invoke_end.len()..];
        }
        out
    }
}

const DSML_V32: Invoke = Invoke {
    starts: &["<｜DSML｜function_calls>", "<｜DSML｜invoke"],
    invoke: "<｜DSML｜invoke",
    invoke_end: "</｜DSML｜invoke>",
    param: "<｜DSML｜parameter",
    param_end: "</｜DSML｜parameter>",
    value: InvokeValue::StringAttr,
    json_body: true,
};

const DSML_V4: Invoke = Invoke {
    starts: &["<｜DSML｜tool_calls>", "<｜DSML｜invoke"],
    ..DSML_V32
};

const DSML_V41: Invoke = Invoke {
    starts: &["<｜DSML｜ calls>", "<｜DSML｜ invoke"],
    invoke: "<｜DSML｜ invoke",
    invoke_end: "</｜DSML｜ invoke>",
    param: "<｜DSML｜ parameter",
    param_end: "</｜DSML｜ parameter>",
    ..DSML_V32
};

const GCML: Invoke = Invoke {
    starts: &["<｜GCML｜tool_calls>"],
    invoke: "<｜GCML｜invoke",
    invoke_end: "</｜GCML｜invoke>",
    param: "<｜GCML｜parameter",
    param_end: "</｜GCML｜parameter>",
    value: InvokeValue::StringAttr,
    json_body: false,
};

const MINIMAX_M2: Invoke = Invoke {
    starts: &["<minimax:tool_call>"],
    invoke: "<invoke",
    invoke_end: "</invoke>",
    param: "<parameter",
    param_end: "</parameter>",
    value: InvokeValue::Newlines(Untyped::Json),
    json_body: false,
};

const ERNIE55: Invoke = Invoke {
    starts: &["<ernie:tool_call>"],
    ..MINIMAX_M2
};

const DOTS: Invoke = Invoke {
    starts: &["<dots_function_call>"],
    value: InvokeValue::Trimmed(Untyped::Raw),
    ..MINIMAX_M2
};

const STEP3: Invoke = Invoke {
    starts: &["<｜tool_calls_begin｜>"],
    invoke: "<steptml:invoke",
    invoke_end: "</steptml:invoke>",
    param: "<steptml:parameter",
    param_end: "</steptml:parameter>",
    value: InvokeValue::Trimmed(Untyped::Json),
    json_body: false,
};

const MINICPM5: Invoke = Invoke {
    starts: &["<function "],
    invoke: "<function",
    invoke_end: "</function>",
    param: "<param",
    param_end: "</param>",
    value: InvokeValue::Cdata,
    json_body: false,
};

// ---------------------------------------------------------------------------
// `<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`

/// Formats whose calls are blocks holding the function name followed by
/// key and value tag pairs.
pub struct KeyValue {
    starts: &'static [&'static str],
    open: &'static str,
    close: &'static str,
    key: [&'static str; 2],
    val: [&'static str; 2],
    /// An optional type tag between a key and its value (K2 Horizon).
    type_tag: Option<[&'static str; 2]>,
    /// A separator after the name (Hunyuan's `<tool_sep>`).
    sep: Option<&'static str>,
    /// A block may hold a `{"name", "arguments"}` object instead.
    json_object: bool,
    /// The name may be followed directly by a JSON arguments object.
    json_after_name: bool,
    conv: fn(&str, &Ty) -> Value,
    compact: bool,
}

fn conv_glm47(raw: &str, ty: &Ty) -> Value {
    let t = raw.trim();
    let parsed = structured(t);
    match ty.kind {
        Some("string") => match parsed {
            Some(Value::String(s)) => Value::String(s),
            _ => Value::String(raw.to_string()),
        },
        Some("integer") | Some("number") => match parsed {
            Some(v @ Value::Number(_)) => v,
            _ => typed_value(raw, ty, Untyped::Raw),
        },
        _ => parsed.unwrap_or_else(|| Value::String(raw.to_string())),
    }
}

fn conv_iquest(raw: &str, ty: &Ty) -> Value {
    match ty.kind {
        Some("string") => Value::String(raw.to_string()),
        _ => conv_glm47(raw, ty),
    }
}

fn conv_poolside(raw: &str, ty: &Ty) -> Value {
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    let v = v.strip_suffix('\n').unwrap_or(v);
    typed_value(v, ty, Untyped::Json)
}

fn conv_spark(raw: &str, ty: &Ty) -> Value {
    if raw.trim().eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    typed_value(raw, ty, Untyped::Json)
}

fn conv_json(raw: &str, ty: &Ty) -> Value {
    typed_value(raw, ty, Untyped::Json)
}

fn conv_trimmed_json(raw: &str, ty: &Ty) -> Value {
    typed_value(raw.trim(), ty, Untyped::Json)
}

impl Format for KeyValue {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, self.starts)
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, self.open, self.close) {
            let lead = body.trim_start();
            if self.json_object && lead.starts_with('{') {
                let (snap, _) = object_snap_keys(lead, &CALL_KEYS);
                out.push(snap);
                if !done {
                    break;
                }
                continue;
            }
            let mut ends = vec![lead.find(self.key[0]), lead.find('\n')];
            if let Some(s) = self.sep {
                ends.push(lead.find(s));
            }
            if self.json_after_name {
                ends.push(lead.find('{'));
            }
            let name_end = match ends.into_iter().flatten().min() {
                Some(e) => e,
                None if done => lead.len(),
                None => break,
            };
            let name = lead[..name_end].trim().to_string();
            if name.is_empty() {
                if done {
                    continue;
                }
                break;
            }
            let rest = &lead[name_end..];
            if self.json_after_name && rest.starts_with('{') {
                out.push(json_args_snap(name, rest, done));
                if !done {
                    break;
                }
                continue;
            }
            let t = tool(tools, &name);
            let pairs = self.pairs(rest, t);
            out.push(Snap {
                name: Some(name),
                args: if self.compact {
                    args_compact(&pairs, done)
                } else {
                    args_from_pairs(&pairs, done)
                },
                complete: done,
            });
            if !done {
                break;
            }
        }
        out
    }
}

impl KeyValue {
    fn pairs(&self, mut rest: &str, t: Option<&Tool>) -> Vec<(String, Value)> {
        let [ko, kc] = self.key;
        let [vo, vc] = self.val;
        let mut pairs = Vec::new();
        while let Some(k) = rest.find(ko) {
            let after = &rest[k + ko.len()..];
            let Some(ke) = after.find(kc) else { break };
            let key = after[..ke].trim().to_string();
            let mut after = &after[ke + kc.len()..];
            let mut inline = None;
            if let Some([to, tc]) = self.type_tag {
                if let Some(x) = after.trim_start().strip_prefix(to) {
                    let Some(te) = x.find(tc) else { break };
                    inline = Some(x[..te].trim());
                    after = &x[te + tc.len()..];
                }
            }
            let Some(v) = after.find(vo) else { break };
            let val = &after[v + vo.len()..];
            let Some(ve) = val.find(vc) else { break };
            let mut ty = arg_type(t, &key);
            if ty.kind.is_none() {
                ty.kind = inline.map(norm);
            }
            pairs.push((key, (self.conv)(&val[..ve], &ty)));
            rest = &val[ve + vc.len()..];
        }
        pairs
    }
}

const GLM47: KeyValue = KeyValue {
    starts: &["<tool_call>"],
    open: "<tool_call>",
    close: "</tool_call>",
    key: ["<arg_key>", "</arg_key>"],
    val: ["<arg_value>", "</arg_value>"],
    type_tag: None,
    sep: None,
    json_object: false,
    json_after_name: false,
    conv: conv_glm47,
    compact: false,
};

const IQUEST_Q1: KeyValue = KeyValue {
    starts: &["<iquest_tool_call>"],
    open: "<iquest_tool_call>",
    close: "</iquest_tool_call>",
    conv: conv_iquest,
    ..GLM47
};

const POOLSIDE_V1: KeyValue = KeyValue {
    conv: conv_poolside,
    ..GLM47
};

const SPARK25: KeyValue = KeyValue {
    conv: conv_spark,
    compact: true,
    ..GLM47
};

const HUNYUAN: KeyValue = KeyValue {
    starts: &["<tool_calls>"],
    sep: Some("<tool_sep>"),
    conv: conv_json,
    ..GLM47
};

const K2_HORIZON: KeyValue = KeyValue {
    starts: &["<ifm|tool_calls>", "<ifm|tool_call>"],
    open: "<ifm|tool_call>",
    close: "</ifm|tool_call>",
    key: ["<ifm|arg_key>", "</ifm|arg_key>"],
    val: ["<ifm|arg_value>", "</ifm|arg_value>"],
    type_tag: Some(["<ifm|arg_type>", "</ifm|arg_type>"]),
    sep: None,
    json_object: true,
    json_after_name: false,
    conv: conv_json,
    compact: false,
};

const XING4_0: KeyValue = KeyValue {
    key: ["<param_key>", "</param_key>"],
    val: ["<param_value>", "</param_value>"],
    json_object: true,
    json_after_name: true,
    conv: conv_trimmed_json,
    ..GLM47
};

// ---------------------------------------------------------------------------
// JSON payloads

/// Formats whose calls are JSON objects, each after one of `opens`.
pub struct TaggedJson {
    starts: &'static [&'static str],
    opens: &'static [&'static str],
    keys: Keys,
}

impl Format for TaggedJson {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, self.starts)
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        let mut rest = section;
        while let Some((p, len)) = self
            .opens
            .iter()
            .filter_map(|o| rest.find(o).map(|p| (p, o.len())))
            .min()
        {
            let body = &rest[p + len..];
            let (snap, end) = object_snap_keys(body, &self.keys);
            let lead = body.trim_start();
            let invalid =
                snap.name.is_none() && !snap.complete && !lead.is_empty() && !lead.starts_with('{');
            if !invalid {
                out.push(snap);
            }
            match end {
                Some(e) => rest = &body[e..],
                None if invalid => rest = body,
                None => break,
            }
        }
        out
    }
}

const INTERNS1: TaggedJson = TaggedJson {
    starts: &["<|action_start|> <|plugin|>", "<|action_start|><|plugin|>"],
    opens: &["<|action_start|> <|plugin|>", "<|action_start|><|plugin|>"],
    keys: CALL_KEYS,
};

const GIGACHAT3: TaggedJson = TaggedJson {
    // The separator before the trigger is not content.
    starts: &[
        "<|message_sep|>function call<|role_sep|>",
        "function call<|role_sep|>",
        "<|function_call|>",
    ],
    opens: &["function call<|role_sep|>", "<|function_call|>"],
    keys: CALL_KEYS,
};

/// Command A (Cohere 4): `<|START_ACTION|>[{"tool_call_id": "0",
/// "tool_name": ..., "parameters": {...}}, ...]<|END_ACTION|>`.
pub struct CohereCommand4;

const COHERE_KEYS: Keys = Keys {
    name: &["tool_name"],
    args: &["parameters"],
};

impl Format for CohereCommand4 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<|START_ACTION|>"])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let body = section.strip_prefix("<|START_ACTION|>").unwrap_or(section);
        let i = skip_ws(body, 0);
        match body.as_bytes().get(i) {
            Some(b'[') => object_run_keys(&body[i + 1..], b',', Some(b']'), &COHERE_KEYS),
            Some(b'{') => {
                let mut v = object_run_keys(&body[i..], b',', None, &COHERE_KEYS);
                v.truncate(1);
                v
            }
            _ => Vec::new(),
        }
    }
}

/// Apertus: `<|tools_prefix|>[{"NAME": {args}}, ...]<|tools_suffix|>`.
pub struct Apertus;

impl Format for Apertus {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<|tools_prefix|>"])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, "<|tools_prefix|>", "<|tools_suffix|>") {
            let b = body.as_bytes();
            let mut i = skip_ws(body, 0);
            if b.get(i) != Some(&b'[') {
                if done {
                    continue;
                }
                break;
            }
            i += 1;
            loop {
                i = skip_ws(body, i);
                while b.get(i) == Some(&b',') {
                    i = skip_ws(body, i + 1);
                }
                match b.get(i) {
                    Some(b'{') => {}
                    _ => break,
                }
                i = skip_ws(body, i + 1);
                let Scan::Complete { start, end } = scan_value(&body[i..]) else {
                    return out;
                };
                let Ok(name) = serde_json::from_str::<String>(&body[i + start..i + end]) else {
                    return out;
                };
                i = skip_ws(body, i + end);
                if b.get(i) != Some(&b':') {
                    return out;
                }
                i += 1;
                match scan_value(&body[i..]) {
                    Scan::Complete { start, end } => {
                        out.push(Snap {
                            name: Some(name),
                            args: body[i + start..i + end].to_string(),
                            complete: true,
                        });
                        i = skip_ws(body, i + end);
                        if b.get(i) == Some(&b'}') {
                            i += 1;
                        }
                    }
                    Scan::Partial { start } => {
                        out.push(Snap {
                            name: Some(name),
                            args: body[i + start..].to_string(),
                            complete: false,
                        });
                        return out;
                    }
                    _ => {
                        out.push(Snap {
                            name: Some(name),
                            ..Snap::default()
                        });
                        return out;
                    }
                }
            }
            if !done {
                break;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// One-offs

/// LFM2: `<|tool_call_start|>[f(a=1), g(b="x")]<|tool_call_end|>`, Pythonic
/// calls (or a JSON list of call objects) between two tokens.
pub struct Lfm2;

impl Format for Lfm2 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<|tool_call_start|>"])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, "<|tool_call_start|>", "<|tool_call_end|>") {
            let b = body.trim_start();
            let snaps = if let Some(r) = b.strip_prefix('[') {
                if r.trim_start().starts_with('{') {
                    object_run(r, b',', Some(b']'))
                } else {
                    Pythonic.parse(b, tools)
                }
            } else if b.starts_with('{') {
                object_run(b, b',', None)
            } else {
                Vec::new()
            };
            out.extend(snaps);
            if !done {
                break;
            }
        }
        out
    }
}

/// Gemma 4: `<|tool_call>call:NAME{key:value,...}<tool_call|>`, where
/// strings are quoted with `<|"|>` and keys are bare.
pub struct Gemma4;

const G_OPEN: &str = "<|tool_call>";
const G_CLOSE: &str = "<tool_call|>";
const G_STR: &str = "<|\"|>";

struct G<'a> {
    s: &'a str,
    i: usize,
}

impl G<'_> {
    fn rest(&self) -> &str {
        &self.s[self.i..]
    }
    fn ws(&mut self) {
        let r = self.rest();
        self.i += r.len() - r.trim_start().len();
    }
    fn eat(&mut self, p: &str) -> bool {
        if self.rest().starts_with(p) {
            self.i += p.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Option<Value> {
        self.ws();
        if self.eat(G_STR) {
            let e = self.rest().find(G_STR)?;
            let v = self.rest()[..e].to_string();
            self.i += e + G_STR.len();
            return Some(Value::String(v));
        }
        if self.eat("{") {
            return Some(Value::Object(self.object()?.into_iter().collect()));
        }
        if self.eat("[") {
            let mut a = Vec::new();
            loop {
                self.ws();
                if self.eat("]") {
                    return Some(Value::Array(a));
                }
                if self.eat(",") {
                    continue;
                }
                a.push(self.value()?);
            }
        }
        let r = self.rest();
        let end = r.find([',', '}', ']']).unwrap_or(r.len());
        if end == 0 {
            return None;
        }
        let w = r[..end].trim().to_string();
        self.i += end;
        Some(match w.as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" => Value::Null,
            _ if w.contains(['.', 'e', 'E']) => w
                .parse::<f64>()
                .ok()
                .and_then(Number::from_f64)
                .map_or(Value::String(w), Value::Number),
            _ => w.parse::<i64>().map_or(Value::String(w), Value::from),
        })
    }
    /// The pairs of an object whose `{` is already read, in order.
    fn object(&mut self) -> Option<Vec<(String, Value)>> {
        let mut m = Vec::new();
        loop {
            self.ws();
            if self.eat("}") {
                return Some(m);
            }
            if self.eat(",") {
                continue;
            }
            let r = self.rest();
            let colon = r.find(':')?;
            let key = r[..colon].trim();
            let key = key
                .strip_prefix(G_STR)
                .and_then(|k| k.strip_suffix(G_STR))
                .unwrap_or(key)
                .to_string();
            self.i += colon + 1;
            let v = self.value()?;
            m.push((key, v));
        }
    }
}

impl Format for Gemma4 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &[G_OPEN])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, G_OPEN, G_CLOSE) {
            let b = body.trim_start_matches([' ', '\n', '\t']);
            let Some(rest) = b.strip_prefix("call:") else {
                if done {
                    continue;
                }
                break;
            };
            let Some(br) = rest.find('{') else {
                if done {
                    out.push(Snap {
                        name: Some(rest.trim().to_string()),
                        args: "{}".into(),
                        complete: true,
                    });
                    continue;
                }
                break;
            };
            let name = rest[..br].trim().to_string();
            if !done {
                // Arguments are sent once the block is whole.
                out.push(Snap {
                    name: Some(name),
                    ..Snap::default()
                });
                break;
            }
            let mut g = G {
                s: &rest[br + 1..],
                i: 0,
            };
            if let Some(pairs) = g.object() {
                out.push(Snap {
                    name: Some(name),
                    args: args_from_pairs(&pairs, true),
                    complete: true,
                });
            }
        }
        out
    }
}

/// Kimi K3: `<|open|>tools<|sep|><|open|>call tool="f" index="1"<|sep|>`
/// `<|open|>argument key="k" type="string"<|sep|>v<|close|>argument<|sep|>`
/// `<|close|>call<|sep|><|close|>tools<|sep|>`.
pub struct KimiK3;

const K3_SEP: &str = "<|sep|>";
const K3_CALL: &str = "<|open|>call ";
const K3_CALL_END: &str = "<|close|>call<|sep|>";
const K3_ARG: &str = "<|open|>argument ";
const K3_ARG_END: &str = "<|close|>argument<|sep|>";

fn k3_unescape(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&amp;", "&")
}

impl Format for KimiK3 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<|open|>tools<|sep|>"])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        let mut rest = section;
        while let Some(p) = rest.find(K3_CALL) {
            let after = &rest[p + K3_CALL.len()..];
            let Some(he) = after.find(K3_SEP) else { break };
            let Some(name) = attr(&after[..he], "tool").map(|n| k3_unescape(&n)) else {
                break;
            };
            let all = &after[he + K3_SEP.len()..];
            let (body, done) = match all.find(K3_CALL_END) {
                Some(e) => (&all[..e], true),
                None => (all, false),
            };
            let mut pairs = Vec::new();
            let mut b = body;
            while let Some(a) = b.find(K3_ARG) {
                let after = &b[a + K3_ARG.len()..];
                let Some(he) = after.find(K3_SEP) else { break };
                let head = &after[..he];
                let Some(key) = attr(head, "key").map(|k| k3_unescape(&k)) else {
                    break;
                };
                let ty = attr(head, "type").unwrap_or_else(|| "string".into());
                let val = &after[he + K3_SEP.len()..];
                let Some(ve) = val.find(K3_ARG_END) else {
                    break;
                };
                let raw = &val[..ve];
                let v = if ty == "string" {
                    Value::String(raw.to_string())
                } else {
                    serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.into()))
                };
                pairs.push((key, v));
                b = &val[ve + K3_ARG_END.len()..];
            }
            out.push(Snap {
                name: Some(name),
                args: args_from_pairs(&pairs, done),
                complete: done,
            });
            if !done {
                break;
            }
            rest = &all[body.len() + K3_CALL_END.len()..];
        }
        out
    }
}

/// MiniMax M3: tags behind the namespace token `]<]minimax[>[`, with each
/// argument an element named by its key (`]<]minimax[>[<city>Paris
/// ]<]minimax[>[</city>`); objects nest and arrays repeat `<item>`.
pub struct MiniMaxM3;

const M3_NS: &str = "]<]minimax[>[";

/// The text with whitespace between the namespace token and its tag removed.
fn m3_normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find(M3_NS) {
        out.push_str(&rest[..p + M3_NS.len()]);
        let after = &rest[p + M3_NS.len()..];
        let t = after.trim_start();
        rest = if t.starts_with('<') { t } else { after };
    }
    out.push_str(rest);
    out
}

enum Node {
    Text(String),
    Elems(Vec<(String, Node)>),
}

/// An element being read: its name, children and text.
type Open = (String, Vec<(String, Node)>, String);

/// The elements of an invoke body, as a tree.
fn m3_tree(body: &str) -> Vec<(String, Node)> {
    let mut stack: Vec<Open> = vec![(String::new(), Vec::new(), String::new())];
    for chunk in body.split(M3_NS).skip(1) {
        if chunk.starts_with("</") {
            if stack.len() < 2 {
                continue;
            }
            let (name, children, text) = stack.pop().unwrap();
            let node = if children.is_empty() {
                Node::Text(text.trim().to_string())
            } else {
                Node::Elems(children)
            };
            stack.last_mut().unwrap().1.push((name, node));
        } else if let Some(c) = chunk.strip_prefix('<') {
            let Some(e) = c.find('>') else { continue };
            stack.push((
                c[..e].trim().to_string(),
                Vec::new(),
                c[e + 1..].to_string(),
            ));
        }
    }
    stack.into_iter().next().map(|r| r.1).unwrap_or_default()
}

fn m3_leaf(text: &str, schema: Option<&Value>) -> Value {
    let ty = schema.map(schema_ty).unwrap_or_default();
    if ty.nullable && (text.is_empty() || text.eq_ignore_ascii_case("null")) {
        return Value::Null;
    }
    if ty.kind.is_none() && text == "null" {
        return Value::Null;
    }
    typed_value(text, &ty, Untyped::Literals)
}

fn m3_value(node: &Node, schema: Option<&Value>) -> Value {
    match node {
        Node::Text(t) => m3_leaf(t, schema),
        Node::Elems(children) => {
            let ty = schema.map(schema_ty).unwrap_or_default();
            let is_array = ty.kind == Some("array")
                || (ty.kind.is_none() && children.iter().all(|(k, _)| k == "item"));
            if is_array {
                let items = schema.and_then(|s| s.get("items"));
                Value::Array(children.iter().map(|(_, n)| m3_value(n, items)).collect())
            } else {
                let props = schema.and_then(|s| s.get("properties"));
                let pairs = m3_group(children, |k| props.and_then(|p| p.get(k)));
                Value::Object(pairs.into_iter().collect())
            }
        }
    }
}

/// Children grouped by key, with a repeated key becoming a list.
fn m3_group<'a>(
    children: &[(String, Node)],
    schema: impl Fn(&str) -> Option<&'a Value>,
) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    for (k, n) in children {
        let s = schema(k);
        let v = m3_value(n, s);
        match out.iter_mut().find(|(ok, _)| ok == k) {
            Some((_, Value::Array(a)))
                if s.map(schema_ty).and_then(|t| t.kind) != Some("array") =>
            {
                a.push(v)
            }
            Some((_, old)) => *old = Value::Array(vec![old.take(), v]),
            None => {
                let is_list = s.map(schema_ty).and_then(|t| t.kind) == Some("array");
                match (is_list, n) {
                    // A list argument given as repeated leaves.
                    (true, Node::Text(_)) if !matches!(v, Value::Array(_)) => {
                        out.push((k.clone(), Value::Array(vec![v])))
                    }
                    _ => out.push((k.clone(), v)),
                }
            }
        }
    }
    out
}

impl Format for MiniMaxM3 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["]<]minimax[>[<tool_call>"])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        let s = m3_normalize(section);
        let open = format!("{M3_NS}<invoke");
        let close = format!("{M3_NS}</invoke>");
        let mut out = Vec::new();
        let mut rest = s.as_str();
        while let Some(p) = rest.find(&open) {
            let after = &rest[p + open.len()..];
            let Some(he) = after.find('>') else { break };
            let Some(name) = attr(&after[..he], "name") else {
                break;
            };
            let all = &after[he + 1..];
            let Some(e) = all.find(&close) else {
                out.push(Snap {
                    name: Some(name),
                    ..Snap::default()
                });
                break;
            };
            let t = tool(tools, &name);
            let pairs = m3_group(&m3_tree(&all[..e]), |k| t.and_then(|t| t.param_schema(k)));
            out.push(Snap {
                name: Some(name),
                args: args_from_pairs(&pairs, true),
                complete: true,
            });
            rest = &all[e + close.len()..];
        }
        out
    }
}

/// Zyphra: Qwen3-Coder's `<function=...>` calls inside
/// `<zyphra_tool_call>` blocks.
pub struct Zyphra;

impl Format for Zyphra {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<zyphra_tool_call>"])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        Qwen3Coder.parse(section, tools)
    }
}

/// The formats of this module by `--tool-call-parser` name.
pub(crate) fn extra_format(name: &str) -> Option<Box<dyn Format>> {
    Some(match name {
        "deepseekv32" => Box::new(DSML_V32),
        "deepseekv4" => Box::new(DSML_V4),
        "deepseekv41" => Box::new(DSML_V41),
        "gigachat35" | "gigachat4" => Box::new(GCML),
        "gigachat3" => Box::new(GIGACHAT3),
        "minimax-m2" => Box::new(MINIMAX_M2),
        "minimax-m3" => Box::new(MiniMaxM3),
        "ernie55" => Box::new(ERNIE55),
        "dots" => Box::new(DOTS),
        "step3" => Box::new(STEP3),
        "minicpm5" => Box::new(MINICPM5),
        "glm47" | "flint" => Box::new(GLM47),
        "iquest_q1" => Box::new(IQUEST_Q1),
        "poolside_v1" => Box::new(POOLSIDE_V1),
        "spark25" => Box::new(SPARK25),
        "hunyuan" => Box::new(HUNYUAN),
        "k2_horizon" => Box::new(K2_HORIZON),
        "xing4_0" => Box::new(XING4_0),
        "interns1" => Box::new(INTERNS1),
        "cohere_command4" => Box::new(CohereCommand4),
        "apertus2509" => Box::new(Apertus),
        "lfm2" => Box::new(Lfm2),
        "gemma4" => Box::new(Gemma4),
        "kimi_k3" => Box::new(KimiK3),
        "zyphra_xml" => Box::new(Zyphra),
        _ => return None,
    })
}
