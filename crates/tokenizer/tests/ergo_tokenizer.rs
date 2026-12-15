//! Compares the SentencePiece port and the Ergo tokenizer with Python's
//! `sentencepiece` 0.2.1 and SGLang's `ErgoTokenizer` on the models in
//! `tests/data/sentencepiece` and the cases recorded in
//! `parity/expected/ergo_tokenizer.json` (made by
//! `parity/ergo_tokenizer.py`). Everything must match exactly.

use serde_json::Value;
use sglang_tokenizer::ergo::ErgoTokenizer;
use sglang_tokenizer::sentencepiece::{ModelType, SentencePiece};
use sglang_tokenizer::Tokenizer;

fn data(file: &str) -> String {
    format!(
        "{}/tests/data/sentencepiece/{file}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn expected() -> Value {
    let path = format!(
        "{}/../../parity/expected/ergo_tokenizer.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn ergo_tokenizer_matches_sentencepiece_and_sglang() {
    let exp = expected();
    assert_eq!(exp["sentencepiece"], "0.2.1");
    let mut checked = 0;
    for m in exp["models"].as_array().unwrap() {
        let name = m["model"].as_str().unwrap();
        let sp = SentencePiece::from_file(data(name)).unwrap();
        assert_eq!(
            sp.vocab_size() as u64,
            m["vocab_size"].as_u64().unwrap(),
            "{name}"
        );
        let tok = match ErgoTokenizer::from_file(data(name), None) {
            Ok(t) => t,
            Err(e) => {
                let want = m["error"].as_str().unwrap_or_else(|| panic!("{name}: {e}"));
                assert_eq!(format!("ValueError: {e}"), want, "{name}");
                checked += 1;
                continue;
            }
        };
        assert!(m.get("error").is_none(), "{name} should fail");
        match (&m["control_protocol"], tok.control_protocol()) {
            (Value::Null, None) => {}
            (Value::Object(p), Some(c)) => {
                let got = [
                    c.open_id,
                    c.close_id,
                    c.reasoning_open_id,
                    c.reasoning_close_id,
                    c.function_open_id,
                    c.function_close_id,
                ];
                let names = [
                    "open_id",
                    "close_id",
                    "reasoning_open_id",
                    "reasoning_close_id",
                    "function_open_id",
                    "function_close_id",
                ];
                for (n, g) in names.iter().zip(got) {
                    assert_eq!(p[*n].as_u64().unwrap() as u32, g, "{name} {n}");
                }
            }
            (want, got) => panic!("{name}: protocol {want} vs {got:?}"),
        }
        assert_eq!(tok.bos_token_id() as u64, m["bos"].as_u64().unwrap());
        assert_eq!(tok.eos_token_id() as u64, m["eos"].as_u64().unwrap());
        assert_eq!(tok.pad_token_id() as u64, m["pad"].as_u64().unwrap());
        assert_eq!(tok.unk_token_id() as u64, m["unk"].as_u64().unwrap());
        assert_eq!(tok.control_token_ids(), ids(&m["control_token_ids"]));
        assert_eq!(tok.all_special_ids(), ids(&m["all_special_ids"]));
        assert_eq!(
            tok.additional_stop_token_ids(),
            ids(&m["additional_stop_token_ids"])
        );
        for case in m["encode"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            assert_eq!(sp.encode(text), ids(&case["ids"]), "{name} encode {text:?}");
            assert_eq!(
                tok.encode(text, true),
                ids(&case["with_bos"]),
                "{name} encode with BOS {text:?}"
            );
            checked += 1;
        }
        for case in m["decode"].as_array().unwrap() {
            let input = ids(&case["ids"]);
            assert_eq!(
                tok.decode(&input, false),
                case["text"].as_str().unwrap(),
                "{name} decode {input:?}"
            );
            assert_eq!(
                tok.decode(&input, true),
                case["skip_special"].as_str().unwrap(),
                "{name} decode skipping specials {input:?}"
            );
            checked += 1;
        }
    }
    assert!(checked > 1000, "only {checked} cases");
}

#[test]
fn model_types_and_ergo_directories() {
    assert_eq!(
        SentencePiece::from_file(data("ergo_bpe.model"))
            .unwrap()
            .model_type(),
        ModelType::Bpe
    );
    assert_eq!(
        SentencePiece::from_file(data("ergo_unigram.model"))
            .unwrap()
            .model_type(),
        ModelType::Unigram
    );
    // A directory whose tokenizer_config.json names ErgoTokenizer loads
    // tokenizer.model; config.json's vocab_size is the model's.
    let dir = std::env::temp_dir().join(format!("sglang-rs-ergo-tok-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(data("ergo_bpe.model"), dir.join("tokenizer.model")).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class": "ErgoTokenizer"}"#,
    )
    .unwrap();
    std::fs::write(dir.join("config.json"), r#"{"vocab_size": 1024}"#).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let ergo = tok.ergo().unwrap();
    assert_eq!(ergo.model_vocab_size(), Some(1024));
    assert_eq!(tok.vocab_size(), 900);
    assert_eq!(tok.additional_stop_token_ids(), vec![5]);
    assert!(tok.hf().is_none());
    // CONTROL pieces are special; their text encodes as plain text.
    let p = *ergo.control_protocol().unwrap();
    assert!(tok.is_special(p.open_id));
    assert!(!tok.encode("<ctrl0>", false).unwrap().contains(&p.open_id));
    assert_eq!(tok.token_to_id("<ctrl0>"), Some(p.open_id));
    assert_eq!(tok.token_to_id("<no such piece>"), None);
    let bytes = tok.token_bytes();
    assert_eq!(bytes[p.open_id as usize], None);
    assert_eq!(
        bytes[tok.token_to_id("<0x41>").unwrap() as usize],
        Some(b"A".to_vec())
    );
}
