//! JSON schema to regex, ported from outlines' `build_regex_from_schema`
//! (which SGLang's outlines backend calls in `dispatch_json`).
//!
//! Supported: `type` (string, integer, number, boolean, null, array,
//! object, and lists of types), `enum`, `const`, `properties` with
//! `required` (properties keep schema order, optional ones may be left out),
//! `additionalProperties` for objects without `properties`, `items`,
//! `prefixItems`, `minItems`/`maxItems`, `minLength`/`maxLength`,
//! `pattern`, the `date-time`/`date`/`time`/`uuid`/`email`/`uri` formats,
//! `anyOf`/`oneOf`/`allOf`, and `$ref` to `#`, `#/$defs/...` or
//! `#/definitions/...`. Recursive references are expanded
//! [`MAX_REF_DEPTH`] levels deep; past that the branch can't be taken, so a
//! recursive list ends up empty there.

use regex_syntax::escape;
use serde_json::{Map, Value};

use crate::GrammarError;

pub const WHITESPACE: &str = r"[ ]?";
pub const STRING_INNER: &str = r#"([^"\\\x00-\x1F\x7F-\x9F]|\\["\\])"#;
pub const INTEGER: &str = r"(-)?(0|[1-9][0-9]*)";
pub const NUMBER: &str = r"((-)?(0|[1-9][0-9]*))(\.[0-9]+)?([eE][+-][0-9]+)?";
pub const BOOLEAN: &str = r"(true|false)";
pub const NULL: &str = r"null";
/// A pattern that matches nothing (used where recursion is cut off).
pub const NEVER: &str = r"[a&&b]";
pub const MAX_REF_DEPTH: usize = 3;
/// How deep untyped JSON values nest (`{"type": "object"}`, `json_object`).
pub const MAX_ANY_DEPTH: usize = 3;

pub fn string() -> String {
    format!("\"{STRING_INNER}*\"")
}

fn format_regex(format: &str) -> Option<&'static str> {
    Some(match format {
        "date-time" => {
            r#""(-?(?:[1-9][0-9]*)?[0-9]{4})-(1[0-2]|0[1-9])-(3[01]|0[1-9]|[12][0-9])T(2[0-3]|[01][0-9]):([0-5][0-9]):([0-5][0-9])(\.[0-9]{3})?(Z)?""#
        }
        "date" => r#""(?:\d{4})-(?:0[1-9]|1[0-2])-(?:0[1-9]|[1-2][0-9]|3[0-1])""#,
        "time" => r#""(2[0-3]|[01][0-9]):([0-5][0-9]):([0-5][0-9])(\.[0-9]+)?(Z)?""#,
        "uuid" => {
            r#""[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}""#
        }
        "email" => r#""[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}""#,
        "uri" => r#""[a-zA-Z][a-zA-Z0-9+.-]*:[^"\\\x00-\x1F\x7F-\x9F\s]+""#,
        _ => return None,
    })
}

/// The regex for any JSON value nested at most `depth` levels.
pub fn any_value(ws: &str, depth: usize) -> String {
    let scalars = format!("{}|{NUMBER}|{BOOLEAN}|{NULL}", string());
    if depth == 0 {
        return format!("({scalars})");
    }
    let inner = any_value(ws, depth - 1);
    let array = format!(r"\[{ws}({inner}({ws},{ws}{inner})*)?{ws}\]");
    let member = format!("{}{ws}:{ws}{inner}", string());
    let object = format!(r"\{{{ws}({member}({ws},{ws}{member})*)?{ws}\}}");
    format!("({scalars}|{array}|{object})")
}

/// The regex for `response_format: {"type": "json_object"}`.
pub fn json_object_regex(whitespace: Option<&str>) -> String {
    let ws = whitespace.unwrap_or(WHITESPACE);
    let inner = any_value(ws, MAX_ANY_DEPTH - 1);
    let member = format!("{}{ws}:{ws}{inner}", string());
    format!(r"\{{{ws}({member}({ws},{ws}{member})*)?{ws}\}}")
}

/// Builds the regex that matches exactly the JSON documents (in outlines'
/// whitespace style) valid under `schema`.
pub fn build_regex_from_schema(
    schema: &Value,
    whitespace: Option<&str>,
) -> Result<String, GrammarError> {
    let b = Builder {
        root: schema,
        ws: whitespace.unwrap_or(WHITESPACE).to_string(),
    };
    b.to_regex(schema, 0)
}

struct Builder<'a> {
    root: &'a Value,
    ws: String,
}

fn invalid(msg: impl Into<String>) -> GrammarError {
    GrammarError::Invalid(format!("JSON schema: {}", msg.into()))
}

fn literal(v: &Value) -> String {
    escape(&serde_json::to_string(v).expect("serializable"))
}

impl Builder<'_> {
    fn resolve(&self, reference: &str) -> Result<&Value, GrammarError> {
        let path = reference
            .strip_prefix('#')
            .ok_or_else(|| invalid(format!("only local $ref is supported: {reference}")))?;
        if path.is_empty() {
            return Ok(self.root);
        }
        self.root
            .pointer(path)
            .ok_or_else(|| invalid(format!("unresolved $ref {reference}")))
    }

    fn to_regex(&self, schema: &Value, depth: usize) -> Result<String, GrammarError> {
        let ws = self.ws.as_str();
        let obj = match schema {
            Value::Bool(true) => return Ok(any_value(ws, MAX_ANY_DEPTH)),
            Value::Bool(false) => return Ok(NEVER.into()),
            Value::Object(o) => o,
            _ => return Err(invalid("a schema must be an object or a boolean")),
        };
        if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
            if depth >= MAX_REF_DEPTH {
                return Ok(NEVER.into());
            }
            return self.to_regex(self.resolve(r)?, depth + 1);
        }
        if let Some(c) = obj.get("const") {
            return Ok(literal(c));
        }
        if let Some(e) = obj.get("enum") {
            let e = e
                .as_array()
                .ok_or_else(|| invalid("enum must be an array"))?;
            let alts: Vec<String> = e.iter().map(literal).collect();
            return Ok(format!("({})", alts.join("|")));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(list) = obj.get(key) {
                let list = list
                    .as_array()
                    .ok_or_else(|| invalid(format!("{key} must be an array")))?;
                let alts = list
                    .iter()
                    .map(|s| self.to_regex(s, depth))
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(format!("({})", alts.join("|")));
            }
        }
        if let Some(list) = obj.get("allOf") {
            let list = list
                .as_array()
                .ok_or_else(|| invalid("allOf must be an array"))?;
            let mut merged = obj.clone();
            merged.remove("allOf");
            for s in list {
                let s = match s.get("$ref").and_then(Value::as_str) {
                    Some(r) => self.resolve(r)?,
                    None => s,
                };
                merge_schema(&mut merged, s);
            }
            return self.to_regex(&Value::Object(merged), depth);
        }
        let ty = match obj.get("type") {
            Some(t) => t.clone(),
            None if obj.contains_key("properties") => Value::String("object".into()),
            None if obj.contains_key("items") || obj.contains_key("prefixItems") => {
                Value::String("array".into())
            }
            None => return Ok(any_value(ws, MAX_ANY_DEPTH)),
        };
        match ty {
            Value::Array(types) => {
                let alts = types
                    .iter()
                    .map(|t| {
                        let mut o = obj.clone();
                        o.insert("type".into(), t.clone());
                        self.to_regex(&Value::Object(o), depth)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(format!("({})", alts.join("|")))
            }
            Value::String(t) => self.typed(&t, obj, depth),
            _ => Err(invalid("type must be a string or a list")),
        }
    }

    fn typed(
        &self,
        ty: &str,
        obj: &Map<String, Value>,
        depth: usize,
    ) -> Result<String, GrammarError> {
        let uint = |k: &str| obj.get(k).and_then(Value::as_u64);
        match ty {
            "string" => {
                if let Some(p) = obj.get("pattern").and_then(Value::as_str) {
                    let p = p.strip_prefix('^').unwrap_or(p);
                    let p = p.strip_suffix('$').unwrap_or(p);
                    return Ok(format!("\"({p})\""));
                }
                if let Some(f) = obj.get("format").and_then(Value::as_str) {
                    return format_regex(f)
                        .map(str::to_string)
                        .ok_or_else(|| invalid(format!("unsupported string format {f}")));
                }
                let (min, max) = (uint("minLength"), uint("maxLength"));
                Ok(match (min, max) {
                    (None, None) => string(),
                    (min, Some(max)) => {
                        format!("\"{STRING_INNER}{{{},{max}}}\"", min.unwrap_or(0))
                    }
                    (Some(min), None) => format!("\"{STRING_INNER}{{{min},}}\""),
                })
            }
            "integer" => Ok(INTEGER.into()),
            "number" => Ok(NUMBER.into()),
            "boolean" => Ok(BOOLEAN.into()),
            "null" => Ok(NULL.into()),
            "array" => self.array(obj, depth),
            "object" => self.object(obj, depth),
            other => Err(invalid(format!("unknown type {other}"))),
        }
    }

    fn array(&self, obj: &Map<String, Value>, depth: usize) -> Result<String, GrammarError> {
        let ws = self.ws.as_str();
        let sep = format!("{ws},{ws}");
        if let Some(prefix) = obj.get("prefixItems").and_then(Value::as_array) {
            let items = prefix
                .iter()
                .map(|s| self.to_regex(s, depth))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(format!(r"\[{ws}{}{ws}\]", items.join(&sep)));
        }
        let item = match obj.get("items") {
            Some(s) => self.to_regex(s, depth)?,
            None => any_value(ws, MAX_ANY_DEPTH - 1),
        };
        let min = obj.get("minItems").and_then(Value::as_u64).unwrap_or(0);
        let max = obj.get("maxItems").and_then(Value::as_u64);
        if max == Some(0) {
            return Ok(format!(r"\[{ws}\]"));
        }
        let rest = match max {
            Some(max) => format!("{{{},{}}}", min.saturating_sub(1), max - 1),
            None => format!("{{{},}}", min.saturating_sub(1)),
        };
        let body = format!("({item})({sep}({item})){rest}");
        if min == 0 {
            Ok(format!(r"\[{ws}({body})?{ws}\]"))
        } else {
            Ok(format!(r"\[{ws}{body}{ws}\]"))
        }
    }

    fn object(&self, obj: &Map<String, Value>, depth: usize) -> Result<String, GrammarError> {
        let ws = self.ws.as_str();
        let sep = format!("{ws},{ws}");
        let props = obj.get("properties").and_then(Value::as_object);
        let Some(props) = props.filter(|p| !p.is_empty()) else {
            let value = match obj.get("additionalProperties") {
                None | Some(Value::Bool(true)) => any_value(ws, MAX_ANY_DEPTH - 1),
                Some(Value::Bool(false)) => return Ok(format!(r"\{{{ws}\}}")),
                Some(s) => self.to_regex(s, depth)?,
            };
            let member = format!("{}{ws}:{ws}({value})", string());
            return Ok(format!(r"\{{{ws}({member}({sep}{member})*)?{ws}\}}"));
        };
        let required: Vec<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut items = Vec::new();
        for (name, schema) in props {
            let value = self.to_regex(schema, depth)?;
            let key = literal(&Value::String(name.clone()));
            items.push((
                format!("{key}{ws}:{ws}({value})"),
                required.contains(&name.as_str()),
            ));
        }
        // Properties appear in schema order; optional ones may be skipped.
        // Choose which property comes first (any up to the first required
        // one), then each later one is `,prop` (required) or `(,prop)?`.
        let first_required = items.iter().position(|(_, r)| *r);
        let last_first = first_required.unwrap_or(items.len() - 1);
        let mut alts = Vec::new();
        for (k, (first, _)) in items.iter().enumerate().take(last_first + 1) {
            let mut alt = format!("({first})");
            for (p, req) in &items[k + 1..] {
                if *req {
                    alt.push_str(&format!("{sep}({p})"));
                } else {
                    alt.push_str(&format!("({sep}({p}))?"));
                }
            }
            alts.push(alt);
        }
        let body = format!("({})", alts.join("|"));
        if first_required.is_none() {
            Ok(format!(r"\{{{ws}{body}?{ws}\}}"))
        } else {
            Ok(format!(r"\{{{ws}{body}{ws}\}}"))
        }
    }
}

/// `allOf` support: later schemas add properties, required names and
/// other keywords to the merged object schema.
fn merge_schema(into: &mut Map<String, Value>, from: &Value) {
    let Some(from) = from.as_object() else { return };
    for (k, v) in from {
        match (k.as_str(), into.get_mut(k)) {
            ("properties", Some(Value::Object(p))) => {
                if let Some(v) = v.as_object() {
                    for (pk, pv) in v {
                        p.insert(pk.clone(), pv.clone());
                    }
                }
            }
            ("required", Some(Value::Array(r))) => {
                if let Some(v) = v.as_array() {
                    for x in v {
                        if !r.contains(x) {
                            r.push(x.clone());
                        }
                    }
                }
            }
            _ => {
                into.insert(k.clone(), v.clone());
            }
        }
    }
}
