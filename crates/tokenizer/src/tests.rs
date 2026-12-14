use crate::testing::{test_tokenizer, EOS};
use crate::*;

#[test]
fn encode_decode_round_trip_with_merges() {
    let tok = test_tokenizer();
    let ids = tok.encode("hello world", false).unwrap();
    // "hello" and " world" are single merged tokens.
    assert_eq!(ids.len(), 2);
    assert_eq!(tok.decode(&ids, false).unwrap(), "hello world");
    let text = "안녕, 세계! café";
    assert_eq!(
        tok.decode(&tok.encode(text, false).unwrap(), false)
            .unwrap(),
        text
    );
    let eos = tok.token_to_id(EOS).unwrap();
    assert_eq!(tok.vocab_size() as u32, eos + 1);
}

/// Streams `text` one token at a time and returns the deltas.
fn stream(text: &str, prompt: &str) -> Vec<String> {
    let tok = test_tokenizer();
    let prompt_ids = tok.encode(prompt, false).unwrap();
    let ids = tok.encode(text, false).unwrap();
    let mut d = IncrementalDetokenizer::new(&prompt_ids, true);
    let mut out: Vec<String> = ids.iter().map(|&i| d.step(&tok, &[i]).unwrap()).collect();
    out.push(d.finish(&tok, &[], None, false).unwrap());
    out
}

#[test]
fn incremental_detokenizer_never_splits_characters() {
    let text = "hello 안녕하세요 world, 世界 café!";
    let deltas = stream(text, "the prompt");
    assert_eq!(deltas.concat(), text);
    for d in &deltas {
        assert!(!d.contains('\u{FFFD}'), "partial character in {d:?}");
    }
}

#[test]
fn incremental_detokenizer_holds_back_unfinished_words() {
    let tok = test_tokenizer();
    let mut d = IncrementalDetokenizer::new(&[], true);
    // Korean syllables are three bytes, so three byte tokens each.
    let ids = tok.encode("안", false).unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(d.step(&tok, &ids[..2]).unwrap(), "");
    assert_eq!(d.step(&tok, &ids[2..]).unwrap(), "안");
}

#[test]
fn finish_trims_stop_strings_and_tokens() {
    let tok = test_tokenizer();
    let eos = tok.token_to_id(EOS).unwrap();
    let ids = tok.encode("hello world", false).unwrap();

    let mut d = IncrementalDetokenizer::new(&[], false);
    let mut text = d.step(&tok, &ids).unwrap();
    text += &d
        .finish(&tok, &[eos], Some(&StopMatch::Token(eos)), false)
        .unwrap();
    assert_eq!(text, "hello world");

    let mut d = IncrementalDetokenizer::new(&[], true);
    let mut text = d.step(&tok, &ids[..1]).unwrap();
    let stop = StopMatch::Str(" wor".into());
    text += &d.finish(&tok, &ids[1..], Some(&stop), false).unwrap();
    assert_eq!(text, "hello");

    let mut d = IncrementalDetokenizer::new(&[], true);
    let text = d.finish(&tok, &ids, Some(&stop), true).unwrap();
    assert_eq!(text, "hello wor");
}

#[test]
fn printable_text_rules() {
    assert_eq!(find_printable_text("hello wor"), "hello ");
    assert_eq!(find_printable_text("line\n"), "line\n");
    assert_eq!(find_printable_text("世界"), "世界");
    assert_eq!(find_printable_text("世a"), "世");
    assert_eq!(find_printable_text("abc"), "");
}

#[test]
fn stop_strings_find_and_partial_suffix() {
    let stops = StopStrings::new(["</answer>", "STOP"]);
    assert_eq!(stops.max_len(), 9);
    assert_eq!(stops.find("abc</answer>def", 100), Some((3, "</answer>")));
    assert_eq!(stops.find("a STOP b </answer>", 100), Some((2, "STOP")));
    assert_eq!(stops.find("nothing here", 3), None);
    // Only the tail is searched when told how much text is new.
    assert_eq!(stops.find("STOP and then a long tail of text", 1), None);
    assert_eq!(stops.partial_suffix_len("text </ans"), 5);
    assert_eq!(stops.partial_suffix_len("text ST"), 2);
    assert_eq!(stops.partial_suffix_len("text"), 0);
    assert!(StopStrings::new([""]).is_empty());
}

const LLAMA3_LIKE: &str = "{{ bos_token }}{% for message in messages %}\
{% if message['role'] not in ['system', 'user', 'assistant'] %}\
{{ raise_exception('bad role ' + message['role']) }}{% endif %}\
<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>\
{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";

#[test]
fn chat_template_renders_messages() {
    let t = ChatTemplate::new(LLAMA3_LIKE, Some("<|begin_of_text|>".into()), None).unwrap();
    let out = t
        .render(
            &[
                ChatMessage::new("system", "Be brief."),
                ChatMessage::new("user", "  Hi!  "),
            ],
            true,
        )
        .unwrap();
    assert_eq!(
        out,
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>\
<|start_header_id|>user<|end_header_id|>\n\nHi!<|eot_id|>\
<|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    let err = t
        .render(&[ChatMessage::new("robot", "x")], false)
        .unwrap_err();
    assert!(err.0.contains("bad role robot"), "{err}");
}

#[test]
fn chat_template_from_tokenizer_config_with_python_methods() {
    let cfg = serde_json::json!({
        "bos_token": {"content": "<s>"},
        "eos_token": "</s>",
        "chat_template": [
            {"name": "tool_use", "template": "tools"},
            {"name": "default", "template":
                "{{ bos_token }}{% for m in messages %}{% if m.content.startswith('!') %}[cmd]{% endif %}{{ m.role.upper() }}: {{ m.content.strip() }}{{ eos_token }}{% endfor %}"}
        ]
    });
    let t = ChatTemplate::from_tokenizer_config(&cfg.to_string()).unwrap();
    let out = t
        .render(&[ChatMessage::new("user", " !ls ")], false)
        .unwrap();
    assert_eq!(out, "<s>USER: !ls</s>");
}

#[test]
fn token_bytes_map_byte_level_tokens_back() {
    let tok = test_tokenizer();
    let bytes = tok.token_bytes();
    assert_eq!(bytes.len(), tok.vocab_size());
    assert_eq!(bytes[b'a' as usize].as_deref(), Some(&b"a"[..]));
    assert_eq!(bytes[b' ' as usize].as_deref(), Some(&b" "[..]));
    assert_eq!(bytes[0xEC].as_deref(), Some(&[0xEC][..]));
    let world = tok.token_to_id("Ġworld").unwrap();
    assert_eq!(bytes[world as usize].as_deref(), Some(&b" world"[..]));
    let eos = tok.token_to_id(EOS).unwrap();
    assert_eq!(bytes[eos as usize], None);
    assert_eq!(tok.eos_token_ids(), vec![eos]);
}

#[test]
fn chat_template_kwargs_reach_the_template() {
    let src = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<think>{% if enable_thinking is defined and not enable_thinking %}</think>{% endif %}{% endif %}";
    let t = ChatTemplate::new(src, None, None).unwrap();
    let msgs = serde_json::json!([{"role": "user", "content": "hi"}]);
    assert_eq!(t.render_json(&msgs, true, None).unwrap(), "hi<think>");
    let off = serde_json::json!({"enable_thinking": false, "messages": "ignored"});
    assert_eq!(
        t.render_with_kwargs(&msgs, true, None, off.as_object())
            .unwrap(),
        "hi<think></think>"
    );
}
