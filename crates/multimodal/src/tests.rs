use super::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn data_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(data_dir().join("qwen2_vl_processor.json")).unwrap())
        .unwrap()
}

fn sha_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Every fixture image through the processor, against `transformers`'
/// `Qwen2VLImageProcessor` (`tools/reference/qwen2_vl_processor.py`): the
/// same resized pixels and bit-identical `pixel_values`. JPEG decoders
/// differ, so the JPEG case is checked from Pillow's decoded pixels, and
/// this crate's own decode is held to a few levels of them.
#[test]
fn processor_matches_transformers() {
    let fx = fixture();
    for case in fx["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let file = data_dir().join(case["file"].as_str().unwrap());
        let proc = Qwen2VlImageProcessor::from_config(&case["kwargs"]);
        let mut img = load_image(file.to_str().unwrap()).unwrap();
        if let Some(b64) = case["decoded_rgb_base64"].as_str() {
            let pil = base64_decode(b64).unwrap();
            assert_eq!(pil.len(), img.data.len(), "{name}: decoded size");
            let diff = pil
                .iter()
                .zip(&img.data)
                .map(|(a, b)| (*a as i32 - *b as i32).abs())
                .max()
                .unwrap();
            assert!(
                diff <= 3,
                "{name}: JPEG decode differs from Pillow's by {diff}"
            );
            img = RgbImage::new(img.width, img.height, pil);
        }
        let out = proc.preprocess(&img).unwrap();
        let grid: Vec<usize> = serde_json::from_value(case["grid_thw"].clone()).unwrap();
        assert_eq!(out.grid_thw.to_vec(), grid, "{name}: grid");
        let hw: Vec<usize> = serde_json::from_value(case["resized_hw"].clone()).unwrap();
        assert_eq!(
            vec![out.resized.height, out.resized.width],
            hw,
            "{name}: size"
        );
        assert_eq!(
            sha_hex(&out.resized.data),
            case["resized_rgb_sha256"].as_str().unwrap(),
            "{name}: resized pixels"
        );
        let shape: Vec<usize> = serde_json::from_value(case["pixel_values_shape"].clone()).unwrap();
        assert_eq!(
            vec![out.pixel_values.len() / proc.patch_dim(), proc.patch_dim()],
            shape,
            "{name}: shape"
        );
        let head: Vec<f32> = serde_json::from_value(case["pixel_values_head"].clone()).unwrap();
        assert_eq!(&out.pixel_values[..8], &head[..], "{name}: first values");
        assert_eq!(
            sha_hex(&f32_bytes(&out.pixel_values)),
            case["pixel_values_sha256"].as_str().unwrap(),
            "{name}: pixel_values"
        );
    }
}

#[test]
fn smart_resize_matches_transformers() {
    for t in fixture()["smart_resize"].as_array().unwrap() {
        let n = |k: &str| t[k].as_u64().unwrap() as usize;
        let got = smart_resize(
            n("height"),
            n("width"),
            28,
            n("min_pixels"),
            n("max_pixels"),
        );
        match &t["out"] {
            Value::String(e) => assert_eq!(got.unwrap_err(), *e),
            out => {
                let want: (usize, usize) = serde_json::from_value(out.clone()).unwrap();
                assert_eq!(got.unwrap(), want, "{t}");
            }
        }
    }
}

#[test]
fn reads_preprocessor_config() {
    let p = Qwen2VlImageProcessor::from_config(&json!({
        "min_pixels": 3136, "max_pixels": 12845056, "patch_size": 14,
        "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.25, 0.25, 0.25],
        "image_processor_type": "Qwen2VLImageProcessor"
    }));
    assert_eq!(p.max_pixels, 12845056);
    assert_eq!(p.image_mean, [0.5; 3]);
    let p = Qwen2VlImageProcessor::from_config(
        &json!({"size": {"shortest_edge": 100, "longest_edge": 200}}),
    );
    assert_eq!((p.min_pixels, p.max_pixels), (100, 200));
    assert_eq!(p.num_tokens([1, 4, 6]), 6);
}

#[test]
fn image_sources() {
    let file = data_dir().join("rgb_45x31.png");
    let bytes = std::fs::read(&file).unwrap();
    let b64: String = {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in bytes.chunks(3) {
            let n = c.iter().fold(0u32, |a, &b| (a << 8) | b as u32) << (8 * (3 - c.len()));
            for i in 0..=c.len() {
                s.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            }
            for _ in c.len()..3 {
                s.push('=');
            }
        }
        s
    };
    let from_file = load_image(file.to_str().unwrap()).unwrap();
    assert_eq!((from_file.width, from_file.height), (45, 31));
    let url = format!("data:image/png;base64,{b64}");
    assert_eq!(load_image(&url).unwrap(), from_file);
    assert_eq!(load_image(&b64).unwrap(), from_file);
    let uri = format!("file://{}", file.display());
    assert_eq!(load_image(&uri).unwrap(), from_file);
    assert!(load_image("https://example.com/a.png")
        .unwrap_err()
        .contains("http"));
    assert!(load_image("data:image/png;base64,AAAA").is_err());
    assert!(load_image("not an image").is_err());
    assert_eq!(base64_decode("aGk=").unwrap(), b"hi");
    assert_eq!(base64_decode("aGk").unwrap(), b"hi");
    assert!(base64_decode("a").is_err());
}

#[test]
fn sixteen_bit_images_read_as_pillow_does() {
    // 16-bit colour keeps the high byte (Pillow's `RGB;16B`).
    let img = image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(
        2,
        1,
        vec![0x1234, 0xff00, 7, 0x80ff, 1, 0xffff],
    )
    .unwrap();
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb16(img)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    assert_eq!(
        decode_image(&png).unwrap().data,
        vec![0x12, 0xff, 0, 0x80, 0, 0xff]
    );
}

#[test]
fn expands_placeholders_and_pads_by_image() {
    let (pad, start) = (7u32, 8u32);
    let a = ImageItem::new(vec![0.5; 8], [1, 2, 4]);
    let b = ImageItem::new(vec![0.25; 4], [1, 2, 2]);
    let ids = [1, start, pad, 2, 3, start, pad, pad, 2, 4];
    let (ids, spans) = expand_image_tokens(&ids, pad, &[2, 1]).unwrap();
    assert_eq!(ids, vec![1, start, pad, pad, 2, 3, start, pad, 2, 4]);
    assert_eq!(spans, vec![2..4, 7..8]);
    assert!(expand_image_tokens(&ids, pad, &[2]).is_err());
    assert!(expand_image_tokens(&ids, pad, &[2, 1, 1]).is_err());

    let mm = MultimodalInputs {
        images: vec![a.clone(), b.clone()],
        offsets: spans,
    };
    let padded = mm.pad_input_ids(&ids);
    let (pa, pb) = (a.pad_values(), b.pad_values());
    assert_eq!(&padded[2..4], &pa[..2]);
    assert_eq!(padded[7], pb[0]);
    assert_eq!(padded[..2], ids[..2]);
    assert!(pa
        .iter()
        .chain(&pb)
        .all(|&p| p >= MM_PAD_SHIFT_VALUE && p != u32::MAX));
    assert_ne!(pa, pb);
    // Equal pixels give equal pads; another grid is another image.
    assert_eq!(ImageItem::new(vec![0.5; 8], [1, 2, 4]).pad_values(), pa);
    assert_ne!(ImageItem::new(vec![0.5; 8], [1, 4, 2]).pad_values(), pa);
    // Both spans are shorter than the pad cycle, so both images name the
    // cache namespace.
    assert_eq!(
        mm.cache_namespace(),
        Some(format!("mm:{},{}", a.identity_hex(), b.identity_hex()))
    );
    // A trailing image with a whole cycle is told apart by its tokens.
    let long = MultimodalInputs {
        images: vec![a.clone(), b.clone()],
        offsets: vec![2..4, 7..11],
    };
    assert_eq!(
        long.cache_namespace(),
        Some(format!("mm:{}", a.identity_hex()))
    );
    let all_long = MultimodalInputs {
        images: vec![a, b],
        offsets: vec![2..6, 7..11],
    };
    assert_eq!(all_long.cache_namespace(), None);
}

#[test]
fn mrope_positions_follow_get_rope_index() {
    // text(2) [start, 6 image tokens of a 4x6 grid -> 2x3 merged], end, text(2)
    let (s, e, p) = (50u32, 51u32, 52u32);
    let mut ids = vec![1, s];
    ids.extend([p; 6]);
    ids.extend([e, 3, 4]);
    let (pos, delta) = mrope_positions(&ids, p, s, &[[1, 4, 6]], 2).unwrap();
    let want: Vec<[u32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 2, 4],
        [2, 3, 2],
        [2, 3, 3],
        [2, 3, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
    ];
    assert_eq!(pos, want);
    assert_eq!(delta, 8 - 11);
    // Text only: plain positions.
    let (pos, delta) = mrope_positions(&[1, 2, 3], p, s, &[], 2).unwrap();
    assert_eq!(pos, vec![[0; 3], [1; 3], [2; 3]]);
    assert_eq!(delta, 0);
    assert!(mrope_positions(&ids, p, s, &[], 2).is_err());
}
