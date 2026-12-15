//! Qwen2-VL against `transformers` on PyTorch
//! (`tools/reference/qwen2_vl_forward.py`): the vision tower's image
//! embeddings, M-RoPE positions, prompt logits and a greedy continuation
//! for a seeded random model and two images from the image-processor
//! fixtures. Regenerate with
//! `SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_reference_qwen2_vl -- --ignored`
//! and `python tools/reference/qwen2_vl_forward.py /tmp/ref/qwen2_vl crates/model/tests/data/torch/qwen2_vl.json`.

use std::collections::HashMap;
use std::ops::Range;

use candle_nn::VarBuilder;

use super::*;
use serde_json::{json, Value};
use sglang_multimodal::{expand_image_tokens, load_image, mrope_positions, Qwen2VlImageProcessor};

const SEED: u64 = 21;
const START: u32 = 60;
const END: u32 = 61;
const IMAGE: u32 = 62;
/// Text, an image, text, another image, text (one placeholder per image).
const TOKENS: [u32; 13] = [
    3, 17, START, IMAGE, END, 42, 9, START, IMAGE, END, 33, 5, 21,
];
const IMAGES: [&str; 2] = ["rgb_45x31.png", "rgba_60x50.png"];

fn config() -> Value {
    json!({
        "architectures": ["Qwen2VLForConditionalGeneration"], "vocab_size": 64,
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "max_position_embeddings": 128, "tie_word_embeddings": false,
        "use_sliding_window": false, "sliding_window": 32768, "max_window_layers": 2,
        "vision_start_token_id": START, "vision_end_token_id": END,
        "image_token_id": IMAGE, "video_token_id": 63,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "vision_config": {"depth": 2, "embed_dim": 32, "hidden_size": 64, "mlp_ratio": 2,
            "num_heads": 2, "in_chans": 3, "patch_size": 14, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "hidden_act": "quick_gelu"}
    })
}

fn image_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../multimodal/tests/data")
        .join(name)
}

fn model() -> Llama {
    let cfg = ModelConfig::from_json(config()).unwrap();
    Llama::random(&cfg, SEED, &crate::test_device()).unwrap()
}

/// The prompt's images through the image processor: pixel values and grid.
fn images() -> Vec<(Vec<f32>, [usize; 3])> {
    let p = Qwen2VlImageProcessor::default();
    IMAGES
        .iter()
        .map(|f| {
            let img = load_image(image_path(f).to_str().unwrap()).unwrap();
            let out = p.preprocess(&img).unwrap();
            (out.pixel_values, out.grid_thw)
        })
        .collect()
}

#[test]
#[ignore]
fn dump_reference_qwen2_vl() {
    let dir =
        std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap()).join("qwen2_vl");
    let cfg = ModelConfig::from_json(config()).unwrap();
    let w = Llama::random_weights(&cfg, SEED, &crate::test_device()).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config().to_string()).unwrap();
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let paths: Vec<String> = IMAGES
        .iter()
        .map(|f| image_path(f).canonicalize().unwrap().display().to_string())
        .collect();
    std::fs::write(
        dir.join("request.json"),
        json!({"tokens": TOKENS, "images": paths, "processor": {}}).to_string(),
    )
    .unwrap();
}

fn fixture() -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/torch/qwen2_vl.json");
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

fn rows_of(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The embedding runs of the prompt positions `s..e` (row offsets).
fn runs<'a>(
    spans: &[Range<usize>],
    embeds: &'a [Vec<f32>],
    s: usize,
    e: usize,
    hidden: usize,
) -> Vec<(usize, &'a [f32])> {
    spans
        .iter()
        .zip(embeds)
        .filter_map(|(r, emb)| {
            let (a, b) = (r.start.max(s), r.end.min(e));
            (a < b).then(|| (a - s, &emb[(a - r.start) * hidden..(b - r.start) * hidden]))
        })
        .collect()
}

#[test]
fn qwen2_vl_matches_transformers_on_pytorch() {
    let fx = fixture();
    let m = model();
    let hidden = m.config().hidden_size;
    let vocab = m.config().vocab_size;
    let imgs = images();
    let grids: Vec<[usize; 3]> = imgs.iter().map(|(_, g)| *g).collect();
    let want_grid: Vec<[usize; 3]> = serde_json::from_value(fx["image_grid_thw"].clone()).unwrap();
    assert_eq!(grids, want_grid);

    // Placeholder expansion and M-RoPE positions.
    let counts: Vec<usize> = grids
        .iter()
        .map(|g| g.iter().product::<usize>() / 4)
        .collect();
    let (ids, spans) = expand_image_tokens(&TOKENS, IMAGE, &counts).unwrap();
    let want_ids: Vec<u32> = serde_json::from_value(fx["input_ids"].clone()).unwrap();
    assert_eq!(ids, want_ids);
    let (pos, delta) = mrope_positions(&ids, IMAGE, START, &grids, 2).unwrap();
    let want_pos: Vec<Vec<u32>> = serde_json::from_value(fx["positions"].clone()).unwrap();
    for (i, p) in pos.iter().enumerate() {
        assert_eq!(
            p.to_vec(),
            vec![want_pos[0][i], want_pos[1][i], want_pos[2][i]],
            "position {i}"
        );
    }
    assert_eq!(delta, fx["rope_delta"].as_i64().unwrap());

    // The vision tower and merger.
    let embeds: Vec<Vec<f32>> = imgs
        .iter()
        .map(|(px, g)| m.encode_image(px, *g).unwrap())
        .collect();
    for (i, e) in embeds.iter().enumerate() {
        let d = max_diff(e, &rows_of(&fx["image_embeds"][i]));
        assert!(d < 1e-4, "image {i} embeddings differ by {d}");
    }

    // Prompt logits, whole and in chunks that cut through the images.
    let n = ids.len();
    let want = rows_of(&fx["logits"]);
    let greedy: Vec<u32> = serde_json::from_value(fx["greedy"].clone()).unwrap();
    let want_lp: Vec<f64> = serde_json::from_value(fx["greedy_logprobs"].clone()).unwrap();
    let slots: Vec<usize> = (5..5 + n + greedy.len()).collect();
    let run = |kv: &mut KvPool, s: usize, e: usize, toks: &[u32]| {
        let p: Vec<[u32; 3]> = (s..e)
            .map(|i| match pos.get(i) {
                Some(p) => *p,
                None => [(i as i64 + delta) as u32; 3],
            })
            .collect();
        m.forward_mm(
            &[RowInput {
                tokens: toks,
                start: s,
                kv_indices: &slots[..e],
                logits: Logits::All,
            }],
            &[],
            &[RowMm {
                positions: Some(&p),
                embeds: runs(&spans, &embeds, s, e, hidden),
            }],
            kv,
        )
        .unwrap()
        .remove(0)
    };
    let mut kv = m.new_kv_pool(64);
    let logits = run(&mut kv, 0, n, &ids);
    let d = max_diff(&logits, &want);
    assert!(d < 1e-4, "prompt logits differ by {d}");
    let mut kv2 = m.new_kv_pool(64);
    let mut chunked = Vec::new();
    for (s, e) in [(0, 4), (4, 9), (9, 15), (15, n)] {
        chunked.extend(run(&mut kv2, s, e, &ids[s..e]));
    }
    let d = max_diff(&chunked, &want);
    assert!(d < 1e-4, "chunked prompt logits differ by {d}");

    // Greedy decoding: later tokens sit at `index + delta` on every axis.
    let mut last = logits[logits.len() - vocab..].to_vec();
    let mut seq = ids.clone();
    for (step, (&want_tok, &want_lp)) in greedy.iter().zip(&want_lp).enumerate() {
        let tok = (0..vocab)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]).then(b.cmp(&a)))
            .unwrap() as u32;
        assert_eq!(tok, want_tok, "greedy token {step}");
        let max = last.iter().map(|&x| x as f64).fold(f64::MIN, f64::max);
        let lse = max
            + last
                .iter()
                .map(|&x| (x as f64 - max).exp())
                .sum::<f64>()
                .ln();
        let lp = last[tok as usize] as f64 - lse;
        assert!(
            (lp - want_lp).abs() < 1e-4,
            "step {step} logprob {lp} vs {want_lp}"
        );
        seq.push(tok);
        let k = seq.len();
        last = run(&mut kv, k - 1, k, &seq[k - 1..]);
    }
}

/// `transformers` 4.52+ names the decoder `model.language_model.*` and the
/// tower `model.visual.*`; both layouts load to the same model.
#[test]
fn qwen2_vl_loads_either_weight_layout() {
    let cfg = ModelConfig::from_json(config()).unwrap();
    let dev = crate::test_device();
    let w = Llama::random_weights(&cfg, SEED, &dev).unwrap();
    let renamed: HashMap<String, Tensor> = w
        .iter()
        .map(|(k, v)| {
            let k = if let Some(r) = k.strip_prefix("visual.") {
                format!("model.visual.{r}")
            } else if let Some(r) = k.strip_prefix("model.") {
                format!("model.language_model.{r}")
            } else {
                k.clone()
            };
            (k, v.clone())
        })
        .collect();
    let a = Llama::load(VarBuilder::from_tensors(w, DType::F32, &dev), &cfg).unwrap();
    let b = Llama::load(VarBuilder::from_tensors(renamed, DType::F32, &dev), &cfg).unwrap();
    let (px, g) = images().remove(1);
    assert_eq!(
        a.encode_image(&px, g).unwrap(),
        b.encode_image(&px, g).unwrap()
    );
    let row = |m: &Llama| {
        let slots: Vec<usize> = (0..TOKENS.len()).collect();
        let mut kv = m.new_kv_pool(16);
        m.forward(
            &[RowInput {
                tokens: &TOKENS,
                start: 0,
                kv_indices: &slots,
                logits: Logits::All,
            }],
            &mut kv,
        )
        .unwrap()
    };
    assert_eq!(row(&a), row(&b));
}

/// A text row of an M-RoPE model has the same position on every axis,
/// which is the plain rotary embedding: rows without positions match rows
/// that spell them out, and nested `text_config` keys are read.
#[test]
fn mrope_text_rows_are_plain_rope() {
    let mut v = config();
    let text = json!({"num_hidden_layers": 2, "rms_norm_eps": 1e-6});
    v.as_object_mut().unwrap().remove("num_hidden_layers");
    v["text_config"] = text;
    let cfg = ModelConfig::from_json(v).unwrap();
    assert_eq!(cfg.num_hidden_layers, 2);
    assert_eq!(cfg.mrope_section(), Some([2, 3, 3]));
    assert_eq!(cfg.layer_window(1), None);
    let m = Llama::random(&cfg, SEED, &crate::test_device()).unwrap();
    let toks = [5u32, 9, 13, 2, 7];
    let slots: Vec<usize> = (0..5).collect();
    let row = RowInput {
        tokens: &toks[2..],
        start: 2,
        kv_indices: &slots,
        logits: Logits::All,
    };
    let first = RowInput {
        tokens: &toks[..2],
        start: 0,
        kv_indices: &slots[..2],
        logits: Logits::None,
    };
    let mut kv = m.new_kv_pool(8);
    m.forward(&[first.clone()], &mut kv).unwrap();
    let plain = m.forward(&[row.clone()], &mut kv).unwrap();
    let p = [[2; 3], [3; 3], [4; 3]];
    let mut kv = m.new_kv_pool(8);
    m.forward(&[first], &mut kv).unwrap();
    let spelled = m
        .forward_mm(
            &[row],
            &[],
            &[RowMm {
                positions: Some(&p),
                embeds: Vec::new(),
            }],
            &mut kv,
        )
        .unwrap();
    assert!(max_diff(&plain[0], &spelled[0]) < 1e-6);
}
