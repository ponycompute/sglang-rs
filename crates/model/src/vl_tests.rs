//! Qwen2-VL and Qwen2.5-VL against `transformers` on PyTorch
//! (`tools/reference/qwen2_vl_forward.py`): the vision tower's image and
//! video embeddings, M-RoPE positions, prompt logits and a greedy
//! continuation for seeded random models, with two images, or an image and
//! a five-frame video, from the processor fixtures. Regenerate with
//! `SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_vl_reference -- --ignored`
//! and, for each case NAME,
//! `python tools/reference/qwen2_vl_forward.py /tmp/ref/NAME crates/model/tests/data/torch/NAME.json`.

use std::collections::HashMap;
use std::ops::Range;

use candle_nn::VarBuilder;

use super::*;
use serde_json::{json, Value};
use sglang_multimodal::{
    expand_media_tokens, load_image, mrope_positions_media, Modality, MropeItem, MropeSpec,
    Qwen2VlImageProcessor, Qwen2VlVideoProcessor,
};

const SEED: u64 = 21;
const START: u32 = 60;
const END: u32 = 61;
const IMAGE: u32 = 62;
const VIDEO: u32 = 63;
/// Text, an image, text, another image, text (one placeholder per image).
const TOKENS: [u32; 13] = [
    3, 17, START, IMAGE, END, 42, 9, START, IMAGE, END, 33, 5, 21,
];
/// Text, an image, text, a video, text.
const VIDEO_TOKENS: [u32; 12] = [3, 17, START, IMAGE, END, 42, START, VIDEO, END, 9, 33, 5];
/// The video's frames (odd: the last is repeated into the third temporal
/// patch) and its processor settings, a released checkpoint's
/// `preprocessor_config.json` bounds.
const FRAMES: [&str; 5] = [
    "video_50x38_0.png",
    "video_50x38_1.png",
    "video_50x38_2.png",
    "video_50x38_3.png",
    "video_50x38_4.png",
];
fn video_processor_config() -> Value {
    json!({"min_pixels": 3136, "max_pixels": 12845056})
}
/// (fixture name, config, images) for each vision-language family.
fn cases() -> Vec<(&'static str, Value, [&'static str; 2])> {
    // Qwen2.5-VL: windows of 2x2 merge units (56 pixels), full attention in
    // block 1; the 2x3 and 2x4 merged grids span two windows each.
    let mut v25 = config();
    v25["architectures"] = json!(["Qwen2_5_VLForConditionalGeneration"]);
    v25["vision_config"] = json!({"depth": 3, "hidden_size": 32, "out_hidden_size": 64,
        "intermediate_size": 48, "num_heads": 2, "in_chans": 3, "patch_size": 14,
        "spatial_merge_size": 2, "temporal_patch_size": 2, "hidden_act": "silu",
        "window_size": 56, "fullatt_block_indexes": [1], "tokens_per_second": 2});
    vec![
        ("qwen2_vl", config(), ["rgb_45x31.png", "rgba_60x50.png"]),
        ("qwen2_5_vl", v25, ["rgb_45x31.png", "gray_100x64.png"]),
    ]
}

/// (fixture name, config) of the video cases: the image `rgb_45x31.png`
/// and the [`FRAMES`] video. Qwen2.5-VL's 2 tokens per second at the
/// processor's 1 second per temporal patch put the patches 2 apart.
fn video_cases() -> Vec<(&'static str, Value)> {
    cases()
        .into_iter()
        .map(|(name, cfg, _)| match name {
            "qwen2_vl" => ("qwen2_vl_video", cfg),
            _ => ("qwen2_5_vl_video", cfg),
        })
        .collect()
}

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

/// The video's frames through the video processor: pixel values and grid.
fn video(frames: &[&str]) -> (Vec<f32>, [usize; 3]) {
    let p = Qwen2VlVideoProcessor::from_config(&video_processor_config());
    let frames: Vec<_> = frames
        .iter()
        .map(|f| load_image(image_path(f).to_str().unwrap()).unwrap())
        .collect();
    let out = p.preprocess(&frames).unwrap();
    (out.pixel_values, out.grid_thw)
}

/// The prompt's images through the image processor: pixel values and grid.
fn images(files: &[&str]) -> Vec<(Vec<f32>, [usize; 3])> {
    let p = Qwen2VlImageProcessor::default();
    files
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
fn dump_vl_reference() {
    let path = |f: &&str| image_path(f).canonicalize().unwrap().display().to_string();
    let mut all: Vec<(&str, Value, Value)> = cases()
        .into_iter()
        .map(|(name, cfg, files)| {
            let paths: Vec<String> = files.iter().map(path).collect();
            (
                name,
                cfg,
                json!({"tokens": TOKENS, "images": paths, "processor": {}}),
            )
        })
        .collect();
    for (name, cfg) in video_cases() {
        let frames: Vec<String> = FRAMES.iter().map(path).collect();
        let req = json!({"tokens": VIDEO_TOKENS, "images": [path(&"rgb_45x31.png")],
            "processor": {}, "videos": [frames], "video_processor": video_processor_config()});
        all.push((name, cfg, req));
    }
    for (name, cfg_json, req) in all {
        let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap()).join(name);
        let cfg = ModelConfig::from_value(cfg_json.clone()).unwrap();
        let w = Llama::random_weights(&cfg, SEED, &crate::test_device()).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
        candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
        std::fs::write(dir.join("request.json"), req.to_string()).unwrap();
    }
}

fn fixture(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/data/torch/{name}.json"));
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
fn vision_language_models_match_transformers_on_pytorch() {
    for (name, cfg, files) in cases() {
        let cfg = ModelConfig::from_value(cfg).unwrap();
        let m = Llama::random(&cfg, SEED, &crate::test_device()).unwrap();
        check_against_fixture(name, &m, &TOKENS, &images(&files), &[]);
    }
}

/// An image and a video in one prompt: the video processor's output
/// through the tower (frames attend within themselves; Qwen2.5-VL's
/// windows per frame), `<|video_pad|>` expansion, video M-RoPE positions
/// (Qwen2.5-VL's time steps) and the logits.
#[test]
fn video_prompts_match_transformers_on_pytorch() {
    for (name, cfg) in video_cases() {
        let cfg = ModelConfig::from_value(cfg).unwrap();
        let m = Llama::random(&cfg, SEED, &crate::test_device()).unwrap();
        let (px, grid) = video(&FRAMES);
        let fx = fixture(name);
        let want: Vec<[usize; 3]> = serde_json::from_value(fx["video_grid_thw"].clone()).unwrap();
        assert_eq!(vec![grid], want, "{name}");
        check_against_fixture(
            name,
            &m,
            &VIDEO_TOKENS,
            &images(&["rgb_45x31.png"]),
            &[(px, grid)],
        );
    }
}

fn check_against_fixture(
    name: &str,
    m: &Llama,
    tokens: &[u32],
    imgs: &[(Vec<f32>, [usize; 3])],
    videos: &[(Vec<f32>, [usize; 3])],
) {
    let fx = fixture(name);
    let hidden = m.config().hidden_size;
    let vocab = m.config().vocab_size;
    let grids: Vec<[usize; 3]> = imgs.iter().map(|(_, g)| *g).collect();
    let want_grid: Vec<[usize; 3]> = serde_json::from_value(fx["image_grid_thw"].clone()).unwrap();
    assert_eq!(grids, want_grid, "{name}");

    // Placeholder expansion and M-RoPE positions.
    let count = |g: &[usize; 3]| g.iter().product::<usize>() / 4;
    let counts: Vec<usize> = grids.iter().map(count).collect();
    let vcounts: Vec<usize> = videos.iter().map(|(_, g)| count(g)).collect();
    let (ids, placeholders) =
        expand_media_tokens(tokens, IMAGE, &counts, Some(VIDEO), &vcounts).unwrap();
    let want_ids: Vec<u32> = serde_json::from_value(fx["input_ids"].clone()).unwrap();
    assert_eq!(ids, want_ids, "{name}");
    // Qwen2.5-VL's processor: `temporal_patch_size / fps` at 2 fps.
    let v25 = m.config().is_qwen2_5_vl();
    let items: Vec<MropeItem> = placeholders
        .iter()
        .map(|r| match r.modality {
            Modality::Image => MropeItem {
                modality: Modality::Image,
                grid_thw: imgs[r.index].1,
                second_per_grid_t: 0.0,
            },
            Modality::Video => MropeItem {
                modality: Modality::Video,
                grid_thw: videos[r.index].1,
                second_per_grid_t: 1.0,
            },
        })
        .collect();
    if let Some(spg) = fx.get("second_per_grid_ts") {
        assert_eq!(spg, &json!([1.0]), "{name}");
    }
    let spec = MropeSpec {
        image_token_id: IMAGE,
        video_token_id: Some(VIDEO),
        vision_start_token_id: START,
        merge_size: 2,
        tokens_per_second: v25.then(|| {
            m.config()
                .vision_config
                .as_ref()
                .and_then(|v| v.tokens_per_second)
                .unwrap() as f32
        }),
    };
    let (pos, delta) = mrope_positions_media(&ids, &items, &spec).unwrap();
    let want_pos: Vec<Vec<u32>> = serde_json::from_value(fx["positions"].clone()).unwrap();
    for (i, p) in pos.iter().enumerate() {
        assert_eq!(
            p.to_vec(),
            vec![want_pos[0][i], want_pos[1][i], want_pos[2][i]],
            "{name}: position {i}"
        );
    }
    assert_eq!(delta, fx["rope_delta"].as_i64().unwrap(), "{name}");

    // The vision tower and merger, items in prompt order.
    let mut embeds: Vec<Vec<f32>> = Vec::new();
    let mut spans = Vec::new();
    for r in &placeholders {
        let ((px, g), key) = match r.modality {
            Modality::Image => (&imgs[r.index], "image_embeds"),
            Modality::Video => (&videos[r.index], "video_embeds"),
        };
        let e = m.encode_media(px, *g).unwrap();
        let d = max_diff(&e, &rows_of(&fx[key][r.index]));
        assert!(d < 1e-4, "{name}: {key} {} differ by {d}", r.index);
        embeds.push(e);
        spans.push(r.span.clone());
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
                tree: None,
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
    assert!(d < 1e-4, "{name}: prompt logits differ by {d}");
    let mut kv2 = m.new_kv_pool(64);
    let mut chunked = Vec::new();
    let mut cuts: Vec<usize> = [0, 4, 9, 15, 22].into_iter().filter(|&c| c < n).collect();
    cuts.push(n);
    for w in cuts.windows(2) {
        let (s, e) = (w[0], w[1]);
        chunked.extend(run(&mut kv2, s, e, &ids[s..e]));
    }
    let d = max_diff(&chunked, &want);
    assert!(d < 1e-4, "{name}: chunked prompt logits differ by {d}");

    // Greedy decoding: later tokens sit at `index + delta` on every axis.
    let mut last = logits[logits.len() - vocab..].to_vec();
    let mut seq = ids.clone();
    for (step, (&want_tok, &want_lp)) in greedy.iter().zip(&want_lp).enumerate() {
        let tok = (0..vocab)
            .max_by(|&a, &b| last[a].total_cmp(&last[b]).then(b.cmp(&a)))
            .unwrap() as u32;
        assert_eq!(tok, want_tok, "{name}: greedy token {step}");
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
            "{name}: step {step} logprob {lp} vs {want_lp}"
        );
        seq.push(tok);
        let k = seq.len();
        last = run(&mut kv, k - 1, k, &seq[k - 1..]);
    }
}

/// `transformers` 4.52+ names the decoder `model.language_model.*` and the
/// tower `model.visual.*`; both layouts load to the same model, as does a
/// checkpoint directory.
#[test]
fn vision_language_models_load_either_weight_layout() {
    for (name, cfg_json, files) in cases() {
        let cfg = ModelConfig::from_value(cfg_json.clone()).unwrap();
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
        let dir = std::env::temp_dir().join(format!("sglang-rs-vl-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
        candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
        let a = Llama::load(VarBuilder::from_tensors(w, DType::F32, &dev), &cfg).unwrap();
        let b = Llama::load(VarBuilder::from_tensors(renamed, DType::F32, &dev), &cfg).unwrap();
        let c = Llama::from_dir(&dir, &dev).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let (px, g) = images(&files).remove(1);
        let e = a.encode_media(&px, g).unwrap();
        assert_eq!(e, b.encode_media(&px, g).unwrap(), "{name}");
        assert_eq!(e, c.encode_media(&px, g).unwrap(), "{name}");
        let row = |m: &Llama| {
            let slots: Vec<usize> = (0..TOKENS.len()).collect();
            let mut kv = m.new_kv_pool(16);
            m.forward(
                &[RowInput {
                    tokens: &TOKENS,
                    start: 0,
                    kv_indices: &slots,
                    logits: Logits::All,
                    tree: None,
                }],
                &mut kv,
            )
            .unwrap()
        };
        assert_eq!(row(&a), row(&b), "{name}");
    }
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
    let cfg = ModelConfig::from_value(v).unwrap();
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
        tree: None,
    };
    let first = RowInput {
        tokens: &toks[..2],
        start: 0,
        kv_indices: &slots[..2],
        logits: Logits::None,
        tree: None,
    };
    let mut kv = m.new_kv_pool(8);
    m.forward(std::slice::from_ref(&first), &mut kv).unwrap();
    let plain = m.forward(std::slice::from_ref(&row), &mut kv).unwrap();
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
