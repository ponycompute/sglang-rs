//! A tolerant scanner for JSON that may still be arriving.
//!
//! The formats wrap each call in a JSON object such as
//! `{"name": "f", "arguments": {...}}`. While streaming, the object is cut
//! off at an arbitrary byte, so this scanner finds where values start and
//! end without parsing them; the argument text is then sent raw, which is
//! always a prefix of the final text.

/// Where one JSON value at the start of a slice lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scan {
    /// The value is whole and spans `start..end`.
    Complete { start: usize, end: usize },
    /// The value starts at `start` and the slice ends inside it.
    Partial { start: usize },
    /// Only whitespace.
    Empty,
    /// Not the start of a JSON value.
    Invalid,
}

pub fn skip_ws(s: &str, mut i: usize) -> usize {
    let b = s.as_bytes();
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Scans the string literal that starts at `i` (which must be `"`): the
/// index just past the closing quote, or `None` if `s` ends first.
fn scan_string(b: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// Scans one JSON value after optional whitespace.
pub fn scan_value(s: &str) -> Scan {
    let b = s.as_bytes();
    let start = skip_ws(s, 0);
    if start == b.len() {
        return Scan::Empty;
    }
    match b[start] {
        b'"' => match scan_string(b, start) {
            Some(end) => Scan::Complete { start, end },
            None => Scan::Partial { start },
        },
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = start;
            while i < b.len() {
                match b[i] {
                    b'"' => match scan_string(b, i) {
                        Some(e) => {
                            i = e;
                            continue;
                        }
                        None => return Scan::Partial { start },
                    },
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Scan::Complete { start, end: i + 1 };
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            Scan::Partial { start }
        }
        c if c == b'-' || c.is_ascii_digit() || c == b't' || c == b'f' || c == b'n' => {
            let mut i = start;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b"+-.".contains(&b[i])) {
                i += 1;
            }
            if i == b.len() {
                Scan::Partial { start }
            } else {
                Scan::Complete { start, end: i }
            }
        }
        _ => Scan::Invalid,
    }
}

/// What is known so far about one `{"name": ..., "arguments": ...}` object.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct CallObject {
    /// The decoded name, once its string is whole.
    pub name: Option<String>,
    /// The raw text of `arguments` (or `parameters`) seen so far.
    pub args: Option<String>,
    /// Whether the arguments value is whole.
    pub args_complete: bool,
    /// The index just past the closing `}`, once the object is whole.
    pub end: Option<usize>,
    /// The slice is not a call object.
    pub invalid: bool,
}

/// Reads a call object at the start of `s` (after whitespace) as far as it
/// goes. Arguments given as a JSON string (some models quote the object)
/// are decoded once the string is whole.
pub fn scan_call_object(s: &str) -> CallObject {
    scan_call_object_keys(s, &CALL_KEYS)
}

/// The keys that hold a call object's name and its arguments.
#[derive(Debug, Clone, Copy)]
pub struct Keys {
    pub name: &'static [&'static str],
    pub args: &'static [&'static str],
}

/// `{"name": ..., "arguments" | "parameters": ...}`.
pub const CALL_KEYS: Keys = Keys {
    name: &["name"],
    args: &["arguments", "parameters"],
};

/// [`scan_call_object`] with other key names.
pub fn scan_call_object_keys(s: &str, keys: &Keys) -> CallObject {
    let b = s.as_bytes();
    let mut out = CallObject::default();
    let mut i = skip_ws(s, 0);
    if i == b.len() {
        return out;
    }
    if b[i] != b'{' {
        out.invalid = true;
        return out;
    }
    i += 1;
    loop {
        i = skip_ws(s, i);
        if i == b.len() {
            return out;
        }
        match b[i] {
            b'}' => {
                out.end = Some(i + 1);
                return out;
            }
            b',' => {
                i += 1;
                continue;
            }
            b'"' => {}
            _ => {
                out.invalid = true;
                return out;
            }
        }
        let Some(key_end) = scan_string(b, i) else {
            return out;
        };
        let key: String = serde_json::from_str(&s[i..key_end]).unwrap_or_default();
        i = skip_ws(s, key_end);
        if i == b.len() {
            return out;
        }
        if b[i] != b':' {
            out.invalid = true;
            return out;
        }
        i += 1;
        let is_args = keys.args.contains(&key.as_str());
        match scan_value(&s[i..]) {
            Scan::Empty => return out,
            Scan::Invalid => {
                out.invalid = true;
                return out;
            }
            Scan::Partial { start } => {
                let raw = &s[i + start..];
                if is_args && !raw.starts_with('"') {
                    out.args = Some(raw.to_string());
                }
                return out;
            }
            Scan::Complete { start, end } => {
                let raw = &s[i + start..i + end];
                if keys.name.contains(&key.as_str()) {
                    out.name = serde_json::from_str::<String>(raw).ok();
                } else if is_args {
                    out.args = Some(if raw.starts_with('"') {
                        serde_json::from_str::<String>(raw).unwrap_or_default()
                    } else {
                        raw.to_string()
                    });
                    out.args_complete = true;
                }
                i += end;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_values_and_partial_objects() {
        assert_eq!(
            scan_value("  {\"a\": \"}\"} x"),
            Scan::Complete { start: 2, end: 12 }
        );
        assert_eq!(scan_value("[1, [2"), Scan::Partial { start: 0 });
        assert_eq!(scan_value("12,"), Scan::Complete { start: 0, end: 2 });
        assert_eq!(scan_value("12"), Scan::Partial { start: 0 });
        assert_eq!(scan_value("<x"), Scan::Invalid);

        let full = r#"{"name": "get_weather", "arguments": {"city": "Paris", "n": [1, 2]}}"#;
        let o = scan_call_object(full);
        assert_eq!(o.name.as_deref(), Some("get_weather"));
        assert_eq!(o.args.as_deref(), Some(r#"{"city": "Paris", "n": [1, 2]}"#));
        assert!(o.args_complete);
        assert_eq!(o.end, Some(full.len()));
        // Every cut gives arguments that are a prefix of the final ones.
        for cut in 0..full.len() {
            let o = scan_call_object(&full[..cut]);
            assert!(!o.invalid, "{cut}");
            if let Some(a) = &o.args {
                assert!(r#"{"city": "Paris", "n": [1, 2]}"#.starts_with(a.as_str()));
            }
        }
        let o = scan_call_object(r#"{"parameters": "{\"a\": 1}", "name": "f"}"#);
        assert_eq!(o.args.as_deref(), Some(r#"{"a": 1}"#));
        assert_eq!(o.name.as_deref(), Some("f"));
        assert!(scan_call_object("[1]").invalid);
    }
}
