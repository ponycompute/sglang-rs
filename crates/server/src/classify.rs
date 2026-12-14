//! `/v1/classify` (SGLang's `serving_classify.py`): runs a sequence
//! classification model and returns, per input, the winning label, the
//! class probabilities (softmax, or sigmoid for multi-label models) and the
//! number of classes.

use std::sync::Arc;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{embed, encode, now, AppError, Result, ServerState};

/// A classification model's labels, from its `config.json`.
#[derive(Debug, Clone)]
pub struct Classifier {
    /// `id2label`, or `LABEL_i`.
    pub labels: Vec<String>,
    /// `problem_type == "multi_label_classification"`: sigmoid per class.
    pub multi_label: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ClassifyRequest {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[allow(dead_code)]
    #[serde(default)]
    user: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    rid: Option<Value>,
    #[allow(dead_code)]
    #[serde(default)]
    priority: Option<i64>,
}

/// SGLang's `_validate_request`, with its messages.
fn validate(input: &Value) -> std::result::Result<(), String> {
    let empty = match input {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    };
    if empty {
        return Err("Input cannot be empty".into());
    }
    match input {
        Value::String(s) if s.trim().is_empty() => {
            Err("Input cannot be empty or whitespace only".into())
        }
        Value::Array(items) => {
            if items[0].is_string() {
                for (i, item) in items.iter().enumerate() {
                    let Some(s) = item.as_str() else {
                        return Err("All items in input list must be strings".into());
                    };
                    if s.trim().is_empty() {
                        return Err(format!(
                            "Input at index {i} cannot be empty or whitespace only"
                        ));
                    }
                }
            } else if items[0].is_i64() || items[0].is_u64() {
                for (i, item) in items.iter().enumerate() {
                    match item.as_i64() {
                        None if !item.is_u64() => {
                            return Err("All items in input list must be integers".into())
                        }
                        Some(t) if t < 0 => {
                            return Err(format!("Token ID at index {i} must be non-negative"))
                        }
                        _ => {}
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Softmax (or sigmoid for multi-label) probabilities and the argmax.
pub(crate) fn probabilities(scores: &[f32], multi_label: bool) -> (Vec<f32>, usize) {
    let arg = scores
        .iter()
        .enumerate()
        .fold(0, |b, (i, v)| if *v > scores[b] { i } else { b });
    let probs = if multi_label {
        scores.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
    } else {
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = scores.iter().map(|x| (x - m).exp()).collect();
        let z: f32 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect()
    };
    (probs, arg)
}

pub(crate) async fn classify(
    State(s): State<Arc<ServerState>>,
    Json(req): Json<ClassifyRequest>,
) -> Result<Response> {
    let Some(cls) = s.classifier.clone() else {
        return Err(AppError::bad(
            "This model does not support classification (no sequence-classification head)",
        ));
    };
    validate(&req.input).map_err(AppError::bad)?;
    let inputs: Vec<Vec<u32>> = match &req.input {
        Value::String(t) => vec![encode(&s, t, true)?],
        Value::Array(items) if items[0].is_string() => items
            .iter()
            .map(|t| encode(&s, t.as_str().unwrap_or_default(), true))
            .collect::<Result<_>>()?,
        Value::Array(items) => vec![items
            .iter()
            .map(|t| t.as_u64().unwrap_or_default() as u32)
            .collect()],
        _ => {
            return Err(AppError::bad(
                "input must be a string, strings or token ids",
            ))
        }
    };
    let n = inputs.len();
    let out = embed(&s, inputs, None, vec![None; n]).await?;
    let mut prompt_tokens = 0;
    let data: Vec<Value> = out
        .into_iter()
        .enumerate()
        .map(|(i, (scores, p, _))| {
            prompt_tokens += p;
            let (probs, arg) = probabilities(&scores, cls.multi_label);
            let label = cls.labels.get(arg).cloned().ok_or_else(|| {
                AppError(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    format!(
                        "Predicted class {arg} of the classification scores has no id2label entry"
                    ),
                )
            })?;
            Ok(json!({
                "index": i,
                "label": label,
                "probs": probs,
                "num_classes": scores.len(),
            }))
        })
        .collect::<Result<_>>()?;
    Ok(Json(json!({
        "id": format!("classify-{}", crate::sessions::new_session_id()),
        "object": "list",
        "created": now(),
        "model": req.model.unwrap_or_else(|| s.model_name.clone()),
        "data": data,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
            "completion_tokens": 0,
            "prompt_tokens_details": null,
        },
    }))
    .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_messages_match_sglang() {
        let v = |j: Value| validate(&j).err();
        assert_eq!(v(json!("")).as_deref(), Some("Input cannot be empty"));
        assert_eq!(v(json!([])).as_deref(), Some("Input cannot be empty"));
        assert_eq!(
            v(json!("  ")).as_deref(),
            Some("Input cannot be empty or whitespace only")
        );
        assert_eq!(
            v(json!(["a", " "])).as_deref(),
            Some("Input at index 1 cannot be empty or whitespace only")
        );
        assert_eq!(
            v(json!(["a", 1])).as_deref(),
            Some("All items in input list must be strings")
        );
        assert_eq!(
            v(json!([1, -2])).as_deref(),
            Some("Token ID at index 1 must be non-negative")
        );
        assert_eq!(
            v(json!([1, "a"])).as_deref(),
            Some("All items in input list must be integers")
        );
        assert_eq!(v(json!(["ok"])), None);
    }

    #[test]
    fn softmax_and_sigmoid() {
        let (p, a) = probabilities(&[1.0, 3.0, 2.0], false);
        assert_eq!(a, 1);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let (p, _) = probabilities(&[0.0, 2.0], true);
        assert!((p[0] - 0.5).abs() < 1e-6 && (p[1] - 0.880797).abs() < 1e-5);
    }
}
