//! Cohere-style `POST /v2/embed` (SGLang's `entrypoints/cohere`, vLLM
//! v0.32.0's wire format): `texts` or text `inputs`, `float` / `binary` /
//! `ubinary` / `base64` embeddings, `output_dimension`, and request-scoped
//! truncation (`truncate` END / START / NONE with `max_tokens`).

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

use crate::compat::{hex_id, AnyJson};
use crate::{adapter_from_model, base64_f32, embed, encode, ServerState};

fn error(status: StatusCode, message: impl Into<String>, param: Option<&str>) -> Response {
    let (message, kind) = match status.as_u16() {
        500.. => ("Internal server error".to_string(), "InternalServerError"),
        404 => (message.into(), "NotFoundError"),
        _ => (message.into(), "BadRequestError"),
    };
    (
        status,
        Json(json!({"error": {"message": message, "type": kind, "param": param, "code": status.as_u16()}})),
    )
        .into_response()
}

fn bad(message: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, message, None)
}

/// Packs the signs of each row into bytes, most significant bit first;
/// zero (and -0.0) counts as positive.
fn pack_bits(rows: &[Vec<f32>]) -> Vec<Vec<u8>> {
    rows.iter()
        .map(|r| {
            r.chunks(8)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u8, |b, (i, &x)| b | (u8::from(x >= 0.0) << (7 - i)))
                })
                .collect()
        })
        .collect()
}

/// The embeddings object for `types`.
fn typed(rows: &[Vec<f32>], types: &[String]) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    let mut packed: Option<Vec<Vec<u8>>> = None;
    for t in types {
        match t.as_str() {
            "float" => {
                if rows.iter().flatten().any(|x| !x.is_finite()) {
                    return Err("Embedding contains non-finite values".into());
                }
                out.insert("float".into(), json!(rows));
            }
            "base64" => {
                out.insert(
                    "base64".into(),
                    json!(rows.iter().map(|r| base64_f32(r)).collect::<Vec<_>>()),
                );
            }
            "binary" | "ubinary" => {
                if rows.is_empty() {
                    out.insert(t.clone(), json!([]));
                    continue;
                }
                if packed.is_none() {
                    let d = rows[0].len();
                    if d % 8 != 0 {
                        return Err(format!(
                            "Embedding dimension must be a multiple of 8 for binary embedding types, but got {d}"
                        ));
                    }
                    packed = Some(pack_bits(rows));
                }
                let p = packed.as_ref().unwrap();
                let v: Value = if t == "binary" {
                    json!(p
                        .iter()
                        .map(|r| r.iter().map(|&b| b as i16 - 128).collect::<Vec<_>>())
                        .collect::<Vec<_>>())
                } else {
                    json!(p)
                };
                out.insert(t.clone(), v);
            }
            other => return Err(format!("Unsupported embedding type: {other}")),
        }
    }
    Ok(out)
}

/// SGLang's `truncate_embedding_input` for a text prompt. `specials` is the
/// count of leading and trailing tokens the tokenizer added, which stay.
fn truncate(
    ids: Vec<u32>,
    specials: (usize, usize),
    mode: &str,
    max_tokens: Option<i64>,
    budget: usize,
) -> Result<Vec<u32>, String> {
    if let Some(m) = max_tokens {
        if mode != "NONE" && m > budget as i64 {
            return Err(format!(
                "max_tokens={m} exceeds the server's embedding input budget of {budget} tokens."
            ));
        }
    }
    let limit = match max_tokens {
        None => budget,
        Some(-1) if mode != "NONE" => budget,
        Some(m) => (m.max(0) as usize).min(budget),
    };
    let n = ids.len();
    if n <= limit {
        return Ok(ids);
    }
    if mode == "NONE" {
        return Err(format!(
            "Input of {n} tokens exceeds the embedding input budget of {limit} tokens with truncate=NONE."
        ));
    }
    let (head, tail) = specials;
    let content = n - head - tail;
    let Some(keep) = limit.checked_sub(head + tail) else {
        return Err(format!(
            "Embedding input budget of {limit} tokens cannot fit the tokenizer's required special tokens."
        ));
    };
    let start = if mode == "END" { 0 } else { content - keep };
    let mut out = ids[..head].to_vec();
    out.extend_from_slice(&ids[head + start..head + start + keep]);
    out.extend_from_slice(&ids[n - tail..]);
    Ok(out)
}

/// Leading and trailing tokens `with` (special tokens on) adds around
/// `without`.
fn special_counts(with: &[u32], without: &[u32]) -> (usize, usize) {
    if without.is_empty() {
        return (with.len(), 0);
    }
    (0..=with.len().saturating_sub(without.len()))
        .find(|&p| with[p..p + without.len()] == *without)
        .map(|p| (p, with.len() - p - without.len()))
        .unwrap_or((0, 0))
}

/// `POST /v2/embed`.
pub(crate) async fn embed_v2(State(s): State<Arc<ServerState>>, AnyJson(req): AnyJson) -> Response {
    let texts = req["texts"].as_array();
    let inputs = req["inputs"].as_array();
    let provided: Vec<&Vec<Value>> = [texts, req["images"].as_array(), inputs]
        .into_iter()
        .flatten()
        .collect();
    if provided.len() != 1 || provided[0].is_empty() {
        return bad(
            "Exactly one of texts, images, or inputs must be provided, and it must be non-empty",
        );
    }
    let has_images = !req["images"].is_null()
        || inputs.into_iter().flatten().any(|i| {
            i["content"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|p| p["type"] == "image_url")
        });
    if has_images {
        return bad("This model does not support image inputs");
    }
    let types: Vec<String> = match &req["embedding_types"] {
        Value::Null => vec!["float".into()],
        Value::Array(a) => {
            let mut v = Vec::new();
            for t in a {
                match t.as_str() {
                    Some(t @ ("float" | "binary" | "ubinary" | "base64")) => v.push(t.to_string()),
                    _ => return bad(format!("embedding_types: unsupported value {t}")),
                }
            }
            v
        }
        _ => return bad("embedding_types: must be a list"),
    };
    let dim = match &req["output_dimension"] {
        Value::Null => None,
        v => match v.as_u64().filter(|&d| d > 0) {
            Some(d) => Some(d as usize),
            None => return bad("output_dimension: Input should be greater than 0"),
        },
    };
    if dim.is_some_and(|d| d % 8 != 0) && types.iter().any(|t| t == "binary" || t == "ubinary") {
        return bad("output_dimension must be a multiple of 8 for binary embedding types");
    }
    let mode = req["truncate"].as_str().unwrap_or("END");
    if !matches!(mode, "END" | "START" | "NONE") {
        return bad("truncate: Input should be 'END', 'START' or 'NONE'");
    }
    let max_tokens = match &req["max_tokens"] {
        Value::Null => None,
        v => match v.as_i64().filter(|&m| m >= -1) {
            Some(m) => Some(m),
            None => return bad("max_tokens: Input should be greater than or equal to -1"),
        },
    };
    let model = req["model"].as_str().unwrap_or(&s.model_name).to_string();
    let base = model.split_once(':').map(|(b, _)| b).unwrap_or(&model);
    if base != s.model_name && model != s.model_path {
        return error(
            StatusCode::NOT_FOUND,
            format!("The model '{model}' does not exist"),
            None,
        );
    }
    if let Some(t) = req["input_type"].as_str() {
        // No task instructions are read from the model's config here.
        return bad(format!(
            "Unsupported input_type '{t}'; supported input types: none"
        ));
    }
    let budget = s.context_length.saturating_sub(1).max(1);
    let mut prompts = Vec::new();
    if let Some(texts) = texts {
        for t in texts {
            let Some(t) = t.as_str() else {
                return bad("texts: Input should be a valid string");
            };
            let ids = match encode(&s, t, true) {
                Ok(i) => i,
                Err(e) => return bad(e.1),
            };
            let bare = encode(&s, t, false).unwrap_or_default();
            let specials = special_counts(&ids, &bare);
            prompts.push((ids, specials));
        }
    } else {
        let Some(template) = &s.chat_template else {
            return bad("images and inputs require an embedding-compatible chat template");
        };
        for item in inputs.into_iter().flatten() {
            let parts = item["content"].as_array().filter(|p| !p.is_empty());
            let Some(parts) = parts else {
                return bad("inputs.content: List should have at least 1 item");
            };
            let mut text = String::new();
            for p in parts {
                match p["text"].as_str() {
                    Some(t) if p["type"] == "text" => text.push_str(t),
                    _ => return bad("Text content requires a text field"),
                }
            }
            let msgs = json!([{"role": "user", "content": text}]);
            let prompt = match template.render_json(&msgs, false, None) {
                Ok(p) => p,
                Err(e) => return bad(format!("Failed to render embedding chat template: {e}")),
            };
            match encode(&s, &prompt, false) {
                Ok(ids) => prompts.push((ids, (0, 0))),
                Err(e) => return bad(e.1),
            }
        }
    }
    let mut ids = Vec::new();
    for (p, specials) in prompts {
        match truncate(p, specials, mode, max_tokens, budget) {
            Ok(t) if t.is_empty() => return bad("The input has no tokens left after truncation."),
            Ok(t) => ids.push(t),
            Err(e) => return bad(e),
        }
    }
    let n = ids.len();
    let lora = adapter_from_model(&s.model_name, Some(&model));
    let out = match embed(&s, ids, dim, vec![lora; n]).await {
        Ok(o) => o,
        Err(e) => return error(e.0, e.1, None),
    };
    let tokens: usize = out.iter().map(|o| o.1).sum();
    let rows: Vec<Vec<f32>> = out.into_iter().map(|o| o.0).collect();
    let embeddings = match typed(&rows, &types) {
        Ok(e) => e,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e, None),
    };
    let mut body = json!({
        "id": format!("embd-{}", hex_id()),
        "embeddings": embeddings,
        "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": tokens, "image_tokens": 0}},
        "response_type": "embeddings_by_type",
    });
    if let Some(t) = texts {
        body["texts"] = json!(t);
    }
    Json(body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_packing_matches_numpy() {
        // np.packbits([1,0,1,1,0,0,0,1] >= 0 ...) on signs.
        let row = vec![
            1.0, -1.0, 0.0, -0.0, -2.0, -3.0, -4.0, 5.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            -1.0,
        ];
        let e = typed(&[row], &["ubinary".into(), "binary".into()]).unwrap();
        assert_eq!(e["ubinary"], json!([[0b1011_0001, 0b0100_0000]]));
        assert_eq!(e["binary"], json!([[0b1011_0001 - 128, 0b0100_0000 - 128]]));
        assert!(typed(&[vec![1.0; 6]], &["binary".into()]).is_err());
    }

    #[test]
    fn truncation_keeps_specials() {
        let ids = vec![100, 1, 2, 3, 4, 5, 200];
        assert_eq!(
            truncate(ids.clone(), (1, 1), "END", Some(4), 50).unwrap(),
            vec![100, 1, 2, 200]
        );
        assert_eq!(
            truncate(ids.clone(), (1, 1), "START", Some(4), 50).unwrap(),
            vec![100, 4, 5, 200]
        );
        assert!(truncate(ids.clone(), (1, 1), "NONE", Some(4), 50)
            .unwrap_err()
            .contains("truncate=NONE"));
        assert!(truncate(ids.clone(), (1, 1), "END", Some(1), 50)
            .unwrap_err()
            .contains("special tokens"));
        assert!(truncate(ids.clone(), (1, 1), "END", Some(99), 50)
            .unwrap_err()
            .contains("budget of 50"));
        assert_eq!(
            truncate(ids.clone(), (0, 0), "END", Some(-1), 3).unwrap(),
            vec![100, 1, 2]
        );
        assert_eq!(special_counts(&[9, 1, 2, 8], &[1, 2]), (1, 1));
    }
}
