use serde_json::Value;
use sglang_tokenizer::testing::{test_tokenizer, EOS};
use sglang_tokenizer::Tokenizer;

use crate::json_schema::build_regex_from_schema;
use crate::*;

fn outlines() -> (Tokenizer, GrammarBackend) {
    let tok = test_tokenizer();
    let be = GrammarBackend::new(
        &tok,
        GrammarConfig {
            backend: Backend::Outlines,
            ..Default::default()
        },
    )
    .unwrap();
    (tok, be)
}

fn eos(tok: &Tokenizer) -> TokenId {
    tok.token_to_id(EOS).unwrap()
}

fn ids(tok: &Tokenizer, s: &str) -> Vec<TokenId> {
    tok.encode(s, false).unwrap()
}

/// Does `regex` fully match `text`? (Built on the same DFA the backend uses.)
fn full_match(regex: &str, text: &str) -> bool {
    let (tok, be) = outlines();
    let mut g = be.compile(&GrammarSpec::Regex(regex.into())).unwrap();
    // Feed byte tokens (ids 0..256 are the single bytes).
    for &b in text.as_bytes() {
        if g.accept_token(b as TokenId).is_err() {
            return false;
        }
    }
    g.accept_token(eos(&tok)).is_ok()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Samples from the grammar's mask with a random policy that leans toward
/// closing strings and containers, and returns the text.
fn sample(tok: &Tokenizer, g: &mut dyn Grammar, seed: u64, max_steps: usize) -> Option<String> {
    let mut rng = Lcg(seed);
    let mut mask = TokenBitmask::new(tok.vocab_size());
    let eos = eos(tok);
    let preferred: Vec<TokenId> = "\"}]0123456789truefalsn:,{[ "
        .bytes()
        .map(|b| b as TokenId)
        .collect();
    let mut out = Vec::new();
    for _ in 0..max_steps {
        g.fill_vocab_mask(&mut mask);
        let allowed: Vec<TokenId> = mask.allowed().collect();
        assert!(!allowed.is_empty(), "grammar left no allowed token");
        let t = if mask.is_allowed(eos) && rng.next() % 4 != 0 {
            eos
        } else {
            let pref: Vec<TokenId> = preferred
                .iter()
                .copied()
                .filter(|t| mask.is_allowed(*t))
                .collect();
            let pool = if !pref.is_empty() && rng.next() % 3 != 0 {
                &pref
            } else {
                &allowed
            };
            pool[(rng.next() as usize) % pool.len()]
        };
        g.accept_token(t).expect("a masked-in token is accepted");
        if t == eos {
            assert!(g.is_terminated());
            return Some(tok.decode(&out, false).unwrap());
        }
        out.push(t);
    }
    None
}

#[test]
fn bitmask_basics() {
    let mut m = TokenBitmask::new(70);
    assert_eq!(m.count_allowed(), 70);
    m.clear();
    m.allow(3);
    m.allow(69);
    m.allow(70); // out of range, ignored
    assert_eq!(m.allowed().collect::<Vec<_>>(), vec![3, 69]);
    let mut logits = vec![1.0f32; 72];
    m.apply(&mut logits);
    assert_eq!(logits[3], 1.0);
    assert_eq!(logits[69], 1.0);
    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert_eq!(logits[71], f32::NEG_INFINITY);
}

#[test]
fn regex_mask_uses_multibyte_tokens() {
    let (tok, be) = outlines();
    let mut g = be
        .get(&GrammarSpec::Regex("hello( world)?".into()))
        .unwrap();
    let mut mask = TokenBitmask::new(tok.vocab_size());
    g.fill_vocab_mask(&mut mask);
    let hello = tok.token_to_id("hello").unwrap();
    let he = tok.token_to_id("he").unwrap();
    assert!(mask.is_allowed(hello));
    assert!(mask.is_allowed(he));
    assert!(mask.is_allowed(b'h' as TokenId));
    assert!(!mask.is_allowed(b'w' as TokenId));
    assert!(!mask.is_allowed(eos(&tok)));

    g.accept_token(hello).unwrap();
    g.fill_vocab_mask(&mut mask);
    // "hello" is a full match: EOS or " world" may follow.
    assert!(mask.is_allowed(eos(&tok)));
    assert!(mask.is_allowed(tok.token_to_id("Ġworld").unwrap()));
    assert!(!mask.is_allowed(tok.token_to_id("Ġthe").unwrap()));
    assert_eq!(
        g.accept_token(b'x' as TokenId),
        Err(GrammarError::TokenRejected(b'x' as u32))
    );

    g.accept_token(tok.token_to_id("Ġworld").unwrap()).unwrap();
    g.fill_vocab_mask(&mut mask);
    assert_eq!(mask.allowed().collect::<Vec<_>>(), vec![eos(&tok)]);
    g.accept_token(eos(&tok)).unwrap();
    assert!(g.is_terminated());
}

#[test]
fn eos_only_at_full_match_and_rollback() {
    let (tok, be) = outlines();
    let mut g = be.get(&GrammarSpec::Regex("[0-9]{3}".into())).unwrap();
    for b in b"12" {
        g.accept_token(*b as TokenId).unwrap();
    }
    assert!(g.accept_token(eos(&tok)).is_err());
    g.accept_token(b'3' as TokenId).unwrap();
    g.accept_token(eos(&tok)).unwrap();
    assert!(g.is_terminated());
    // Undo EOS and "3": two digits in, a third is needed again.
    g.rollback(2);
    assert!(!g.is_terminated());
    assert!(g.accept_token(eos(&tok)).is_err());
    g.accept_token(b'9' as TokenId).unwrap();
    g.accept_token(eos(&tok)).unwrap();
}

#[test]
fn try_accept_tokens_is_all_or_nothing() {
    let (tok, be) = outlines();
    let mut g = be.get(&GrammarSpec::Regex("abc".into())).unwrap();
    assert!(!g.try_accept_tokens(&[b'a' as u32, b'b' as u32, b'x' as u32]));
    assert!(g.try_accept_tokens(&[b'a' as u32, b'b' as u32]));
    assert!(g.try_accept_tokens(&[b'c' as u32, eos(&tok)]));
    assert!(g.is_terminated());
}

#[test]
fn copy_is_independent_and_cache_reuses_index() {
    let (tok, be) = outlines();
    let spec = GrammarSpec::Choice(vec!["yes".into(), "no".into()]);
    let mut a = be.get(&spec).unwrap();
    a.accept_token(b'y' as TokenId).unwrap();
    let mut b = a.copy();
    b.accept_token(b'e' as TokenId).unwrap();
    // `a` is still after "y".
    assert!(a.accept_token(b's' as TokenId).is_err());
    a.accept_token(b'e' as TokenId).unwrap();
    // A second request from the cache starts fresh.
    let mut c = be.get(&spec).unwrap();
    assert!(c.try_accept_tokens(&ids(&tok, "no")));
    assert!(c.accept_token(eos(&tok)).is_ok());
}

#[test]
fn jump_forward_and_retokenize() {
    let (tok, be) = outlines();
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#;
    let mut g = be.get(&GrammarSpec::JsonSchema(schema.into())).unwrap();
    // Outlines whitespace allows an optional space after `{`, so nothing
    // is forced at the start; after `{` the key is forced.
    assert_eq!(g.jump_forward(), Some("{".into()));
    let out = ids(&tok, "{");
    g.try_accept_tokens(&out);
    assert_eq!(g.jump_forward(), None);
    let out2 = ids(&tok, "{\"");
    g.jump_and_retokenize(&out, &out2);
    assert_eq!(g.jump_forward(), Some("name\"".into()));
    let mut text = "{\"name\"".to_string();
    let new = ids(&tok, &text);
    assert!(g.jump_and_retokenize(&out2, &new));
    text.push_str(":\"bob\"}");
    let newer = ids(&tok, &text);
    assert!(g.jump_and_retokenize(&new, &newer));
    assert!(g.accept_token(eos(&tok)).is_ok());
}

#[test]
fn json_schema_regex_accepts_and_rejects() {
    let schema: Value = serde_json::from_str(
        r#"{
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 5},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2},
                "ok": {"type": ["boolean", "null"]}
            },
            "required": ["name", "age"]
        }"#,
    )
    .unwrap();
    let rx = build_regex_from_schema(&schema, None).unwrap();
    for good in [
        r#"{"name":"bob","age":3}"#,
        r#"{ "name": "bob", "age": -12, "tags": ["a", "b"] }"#,
        r#"{"name":"","age":0,"ok":null}"#,
        r#"{"name":"x","age":1,"tags":[],"ok":true}"#,
    ] {
        assert!(full_match(&rx, good), "should match: {good}");
    }
    for bad in [
        r#"{"age":3,"name":"bob"}"#,     // schema order
        r#"{"name":"bob"}"#,             // missing required
        r#"{"name":"toolong","age":1}"#, // maxLength
        r#"{"name":"x","age":01}"#,      // leading zero
        r#"{"name":"x","age":1,"tags":["c"]}"#,
        r#"{"name":"x","age":1,"tags":["a","b","a"]}"#,
        r#"{"name":"x","age":1,}"#,
    ] {
        assert!(!full_match(&rx, bad), "should not match: {bad}");
    }
}

#[test]
fn json_schema_optional_properties_any_subset() {
    let schema: Value = serde_json::from_str(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}}}"#,
    )
    .unwrap();
    let rx = build_regex_from_schema(&schema, None).unwrap();
    for good in [
        "{}",
        r#"{"b":1}"#,
        r#"{"a":1,"c":2}"#,
        r#"{"a":1,"b":2,"c":3}"#,
        r#"{"c":3}"#,
    ] {
        assert!(full_match(&rx, good), "should match: {good}");
    }
    assert!(!full_match(&rx, r#"{"c":1,"a":2}"#));
    assert!(!full_match(&rx, r#"{,"a":2}"#));
}

#[test]
fn json_schema_refs_formats_and_any_of() {
    let schema: Value = serde_json::from_str(
        r##"{
            "$defs": {"node": {"type": "object", "properties": {
                "v": {"type": "integer"},
                "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}
            }, "required": ["v", "kids"]}},
            "type": "object",
            "properties": {
                "root": {"$ref": "#/$defs/node"},
                "id": {"type": "string", "format": "uuid"},
                "x": {"anyOf": [{"type": "number"}, {"const": "none"}]}
            },
            "required": ["root", "id", "x"]
        }"##,
    )
    .unwrap();
    let rx = build_regex_from_schema(&schema, None).unwrap();
    let id = "123e4567-e89b-12d3-a456-426614174000";
    assert!(full_match(
        &rx,
        &format!(r#"{{"root":{{"v":1,"kids":[{{"v":2,"kids":[]}}]}},"id":"{id}","x":1.5e+3}}"#)
    ));
    assert!(full_match(
        &rx,
        &format!(r#"{{"root":{{"v":1,"kids":[]}},"id":"{id}","x":"none"}}"#)
    ));
    assert!(!full_match(
        &rx,
        r#"{"root":{"v":1,"kids":[]},"id":"nope","x":1}"#
    ));
}

#[test]
fn sampled_json_is_valid_for_schema() {
    let (tok, be) = outlines();
    let schema = r#"{"type":"object","properties":{
        "name":{"type":"string","maxLength":4},
        "n":{"type":"integer"},
        "flags":{"type":"array","items":{"type":"boolean"},"maxItems":3},
        "kind":{"enum":["cat","dog"]}
    },"required":["name","n","kind"]}"#;
    let mut done = 0;
    for seed in 0..30 {
        let mut g = be.get(&GrammarSpec::JsonSchema(schema.into())).unwrap();
        if let Some(text) = sample(&tok, g.as_mut(), seed, 300) {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert!(v["name"].as_str().unwrap().chars().count() <= 4);
            assert!(v["n"].is_number() && !text.contains('.'), "{text}");
            assert!(["cat", "dog"].contains(&v["kind"].as_str().unwrap()));
            done += 1;
        }
    }
    assert!(done >= 20, "only {done} samples finished");
}

#[test]
fn json_object_mode_samples_parse() {
    let (tok, be) = outlines();
    let mut done = 0;
    for seed in 0..20 {
        let mut g = be.get(&GrammarSpec::JsonObject).unwrap();
        if let Some(text) = sample(&tok, g.as_mut(), seed, 300) {
            // Random exponents can overflow f64; that is still valid JSON.
            let v: Value = match serde_json::from_str(&text) {
                Err(e) if e.to_string().contains("out of range") => continue,
                r => r.unwrap_or_else(|e| panic!("{text}: {e}")),
            };
            assert!(v.is_object());
            done += 1;
        }
    }
    assert!(done >= 10, "only {done} samples finished");
}

#[test]
fn invalid_specs_are_errors() {
    let (_tok, be) = outlines();
    assert!(matches!(
        be.get(&GrammarSpec::Regex("(".into())),
        Err(GrammarError::Invalid(_))
    ));
    assert!(matches!(
        be.get(&GrammarSpec::JsonSchema("{".into())),
        Err(GrammarError::Invalid(_))
    ));
    assert!(matches!(
        be.get(&GrammarSpec::Ebnf("root ::= \"a\"".into())),
        Err(GrammarError::Unsupported(_))
    ));
}

#[test]
fn padded_vocab_rows_are_never_allowed() {
    let tok = test_tokenizer();
    let be = GrammarBackend::new(
        &tok,
        GrammarConfig {
            backend: Backend::Outlines,
            vocab_size: Some(tok.vocab_size() + 40),
            ..Default::default()
        },
    )
    .unwrap();
    let mut g = be.get(&GrammarSpec::Regex("[a-z]+".into())).unwrap();
    let mut mask = TokenBitmask::new(be.vocab().vocab_size);
    g.fill_vocab_mask(&mut mask);
    assert!(mask.allowed().all(|t| (t as usize) < tok.vocab_size()));
}

#[cfg(feature = "llguidance")]
mod llg {
    use super::*;

    fn llg() -> (Tokenizer, GrammarBackend) {
        let tok = test_tokenizer();
        let be = GrammarBackend::new(
            &tok,
            GrammarConfig {
                backend: Backend::Llguidance,
                ..Default::default()
            },
        )
        .unwrap();
        (tok, be)
    }

    #[test]
    fn regex_and_rollback() {
        let (tok, be) = llg();
        let mut g = be.get(&GrammarSpec::Regex("[0-9]{3}".into())).unwrap();
        let mut mask = TokenBitmask::new(tok.vocab_size());
        g.fill_vocab_mask(&mut mask);
        assert!(mask.is_allowed(b'7' as TokenId));
        assert!(!mask.is_allowed(b'a' as TokenId));
        assert!(!mask.is_allowed(eos(&tok)));
        assert!(g.try_accept_tokens(&ids(&tok, "123")));
        assert!(!g.try_accept_tokens(&[b'4' as TokenId]));
        g.fill_vocab_mask(&mut mask);
        assert!(mask.is_allowed(eos(&tok)));
        g.accept_token(eos(&tok)).unwrap();
        assert!(g.is_terminated());
        g.rollback(2);
        assert!(!g.is_terminated());
        g.accept_token(b'9' as TokenId).unwrap();
        g.accept_token(eos(&tok)).unwrap();
    }

    #[test]
    fn json_schema_samples_parse() {
        let (tok, be) = llg();
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},"required":["a","b"],"additionalProperties":false}"#;
        let mut done = 0;
        for seed in 0..10 {
            let mut g = be.get(&GrammarSpec::JsonSchema(schema.into())).unwrap();
            if let Some(text) = sample(&tok, g.as_mut(), seed, 300) {
                let v: Value =
                    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
                assert!(v["a"].is_number() && v["b"].is_boolean(), "{text}");
                done += 1;
            }
        }
        assert!(done >= 5, "only {done} samples finished");
    }

    #[test]
    fn gbnf_grammar() {
        let (tok, be) = llg();
        let gbnf = r#"
            # a tiny arithmetic language
            root ::= expr
            expr ::= term ([+-] term)*
            term ::= [0-9]+ | "(" expr ")"
        "#;
        let mut g = be.get(&GrammarSpec::Ebnf(gbnf.into())).unwrap();
        assert!(g.try_accept_tokens(&ids(&tok, "(1+23)-4")));
        assert!(!g.try_accept_tokens(&ids(&tok, "*")));
        g.accept_token(eos(&tok)).unwrap();
        let mut g = be.get(&GrammarSpec::Ebnf(gbnf.into())).unwrap();
        assert!(g.try_accept_tokens(&ids(&tok, "(1")));
        assert!(g.accept_token(eos(&tok)).is_err());
    }

    #[test]
    fn structural_tag_constrains_only_tool_calls() {
        let (tok, be) = llg();
        let tag = r#"{
            "structures": [{
                "begin": "<function=get_weather>",
                "schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false},
                "end": "</function>"
            }],
            "triggers": ["<function="]
        }"#;
        let mut g = be.get(&GrammarSpec::StructuralTag(tag.into())).unwrap();
        assert!(g.try_accept_tokens(&ids(&tok, "Sure, let me check. ")));
        assert!(g.try_accept_tokens(&ids(&tok, "<function=get_weather>")));
        // Inside the tag only the schema is allowed.
        assert!(!g.try_accept_tokens(&ids(&tok, "hello")));
        assert!(g.try_accept_tokens(&ids(&tok, r#"{"city": "Seoul"}</function>"#)));
        assert!(g.try_accept_tokens(&ids(&tok, " done")));
        // A trigger must start a known tag.
        assert!(!g.try_accept_tokens(&ids(&tok, "<function=other>")));
        g.accept_token(eos(&tok)).unwrap();
    }

    #[test]
    fn jump_forward_with_llguidance() {
        let (tok, be) = llg();
        let mut g = be
            .get(&GrammarSpec::Choice(vec!["hello world".into()]))
            .unwrap();
        assert_eq!(g.jump_forward(), Some("hello world".into()));
        let new = ids(&tok, "hello world");
        assert!(g.jump_and_retokenize(&[], &new));
        g.accept_token(eos(&tok)).unwrap();
    }
}

/// Ergo's SentencePiece tokenizer on both backends: its byte pieces and
/// `▁` pieces spell text, its CONTROL pieces never match text.
#[test]
fn ergo_sentencepiece_vocabulary() {
    let path = format!(
        "{}/../tokenizer/tests/data/sentencepiece/ergo_bpe.model",
        env!("CARGO_MANIFEST_DIR")
    );
    let tok = Tokenizer::from_ergo(sglang_tokenizer::ErgoTokenizer::from_file(path, None).unwrap());
    let open = tok.token_to_id("<ctrl0>").unwrap();
    let mut backends = vec![Backend::Outlines];
    if cfg!(feature = "llguidance") {
        backends.push(Backend::Llguidance);
    }
    for backend in backends {
        let be = GrammarBackend::new(
            &tok,
            GrammarConfig {
                backend,
                eos_token_ids: Some(vec![2]),
                ..Default::default()
            },
        )
        .unwrap();
        let mut g = be
            .compile(&GrammarSpec::Regex("Hello [a-z]+".into()))
            .unwrap();
        for t in tok.encode("Hello world", false).unwrap() {
            g.accept_token(t).unwrap();
        }
        let mut mask = TokenBitmask::new(tok.vocab_size());
        g.fill_vocab_mask(&mut mask);
        assert!(!mask.is_allowed(open), "{backend:?}");
        assert!(mask.is_allowed(2), "{backend:?}");
        assert!(
            mask.is_allowed(tok.token_to_id("<0x61>").unwrap()),
            "{backend:?}"
        );
        g.accept_token(2).unwrap();
        assert!(g.is_terminated());
    }
}
