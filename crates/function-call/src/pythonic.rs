//! Llama 4's Pythonic calls: `[get_weather(city="Paris"), f(x=1)]`, with
//! arguments as Python literals.

use serde_json::{Map, Number, Value};

use crate::{find_leading, Format, Snap, Start, Tool};

pub struct Pythonic;

const PREFIXES: &[&str] = &["<|python_start|>"];

impl Format for Pythonic {
    fn find_start(&self, text: &str) -> Start {
        find_leading(text, PREFIXES, '[')
    }

    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut text = section.trim_start();
        for p in PREFIXES {
            text = text.strip_prefix(p).unwrap_or(text).trim_start();
        }
        let mut p = P {
            s: text.as_bytes(),
            src: text,
            i: 0,
        };
        let mut out = Vec::new();
        if !p.eat(b'[') {
            return out;
        }
        loop {
            p.ws();
            if p.eat(b']') || p.done() {
                return out;
            }
            if p.eat(b',') {
                continue;
            }
            let Some(name) = p.ident() else { return out };
            p.ws();
            if p.done() {
                return out;
            }
            if !p.eat(b'(') {
                return out;
            }
            out.push(Snap {
                name: Some(name),
                ..Snap::default()
            });
            match p.kwargs() {
                Ok(args) => {
                    let last = out.last_mut().unwrap();
                    last.args = to_python_json(&Value::Object(args));
                    last.complete = true;
                }
                Err(()) => return out,
            }
        }
    }
}

/// JSON in Python's `json.dumps` spacing (`{"a": 1, "b": [1, 2]}`), which
/// SGLang sends for these arguments.
pub(crate) fn to_python_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(to_python_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), to_python_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// A small parser for the Python literals in a call. Every method fails
/// (`Err(())` or `None`) both on bad input and when the text ends early,
/// which for a stream only means "not yet".
struct P<'a> {
    s: &'a [u8],
    src: &'a str,
    i: usize,
}

impl P<'_> {
    fn done(&self) -> bool {
        self.i >= self.s.len()
    }
    fn ws(&mut self) {
        while !self.done() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> bool {
        if !self.done() && self.s[self.i] == c {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn ident(&mut self) -> Option<String> {
        let start = self.i;
        while !self.done()
            && (self.s[self.i].is_ascii_alphanumeric()
                || self.s[self.i] == b'_'
                || self.s[self.i] == b'.')
        {
            self.i += 1;
        }
        // An identifier the text ends inside may still grow.
        if self.i == start || self.done() {
            return None;
        }
        Some(self.src[start..self.i].to_string())
    }
    fn kwargs(&mut self) -> Result<Map<String, Value>, ()> {
        let mut m = Map::new();
        loop {
            self.ws();
            if self.eat(b')') {
                return Ok(m);
            }
            if self.eat(b',') {
                continue;
            }
            let key = self.ident().ok_or(())?;
            self.ws();
            if !self.eat(b'=') {
                return Err(());
            }
            let v = self.value()?;
            m.insert(key, v);
        }
    }
    fn seq(&mut self, close: u8) -> Result<Vec<Value>, ()> {
        let mut v = Vec::new();
        loop {
            self.ws();
            if self.eat(close) {
                return Ok(v);
            }
            if self.eat(b',') {
                continue;
            }
            v.push(self.value()?);
        }
    }
    fn value(&mut self) -> Result<Value, ()> {
        self.ws();
        if self.done() {
            return Err(());
        }
        match self.s[self.i] {
            b'"' | b'\'' => self.string().map(Value::String),
            b'[' => {
                self.i += 1;
                self.seq(b']').map(Value::Array)
            }
            b'(' => {
                self.i += 1;
                self.seq(b')').map(Value::Array)
            }
            b'{' => {
                self.i += 1;
                let mut m = Map::new();
                loop {
                    self.ws();
                    if self.eat(b'}') {
                        return Ok(Value::Object(m));
                    }
                    if self.eat(b',') {
                        continue;
                    }
                    let k = match self.value()? {
                        Value::String(s) => s,
                        other => other.to_string(),
                    };
                    self.ws();
                    if !self.eat(b':') {
                        return Err(());
                    }
                    let v = self.value()?;
                    m.insert(k, v);
                }
            }
            _ => {
                let start = self.i;
                while !self.done()
                    && (self.s[self.i].is_ascii_alphanumeric() || b"+-._".contains(&self.s[self.i]))
                {
                    self.i += 1;
                }
                if self.done() {
                    return Err(());
                }
                let w = &self.src[start..self.i];
                match w {
                    "True" | "true" => Ok(Value::Bool(true)),
                    "False" | "false" => Ok(Value::Bool(false)),
                    "None" | "null" => Ok(Value::Null),
                    _ => {
                        let w = w.replace('_', "");
                        if let Ok(n) = w.parse::<i64>() {
                            Ok(Value::Number(n.into()))
                        } else {
                            w.parse::<f64>()
                                .ok()
                                .and_then(Number::from_f64)
                                .map(Value::Number)
                                .ok_or(())
                        }
                    }
                }
            }
        }
    }
    fn string(&mut self) -> Result<String, ()> {
        let q = self.s[self.i];
        self.i += 1;
        let mut out = String::new();
        let mut chars = self.src[self.i..].char_indices();
        while let Some((k, c)) = chars.next() {
            match c {
                '\\' => {
                    let (_, e) = chars.next().ok_or(())?;
                    out.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '0' => '\0',
                        other => other,
                    });
                }
                c if c as u32 == q as u32 => {
                    self.i += k + 1;
                    return Ok(out);
                }
                c => out.push(c),
            }
        }
        Err(())
    }
}

/// A whole Python literal (`True`, `[1, 'a']`, `{'k': None}`), as SGLang's
/// `ast.literal_eval` fallbacks read it.
pub(crate) fn python_literal(s: &str) -> Option<Value> {
    // The trailing space lets a bare word at the end finish.
    let text = format!("{} ", s.trim());
    let mut p = P {
        s: text.as_bytes(),
        src: &text,
        i: 0,
    };
    let v = p.value().ok()?;
    p.ws();
    p.done().then_some(v)
}
