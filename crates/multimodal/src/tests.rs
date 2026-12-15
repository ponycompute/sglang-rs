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
    let a = MediaItem::new(vec![0.5; 8], [1, 2, 4]);
    let b = MediaItem::new(vec![0.25; 4], [1, 2, 2]);
    let ids = [1, start, pad, 2, 3, start, pad, pad, 2, 4];
    let (ids, spans) = expand_image_tokens(&ids, pad, &[2, 1]).unwrap();
    assert_eq!(ids, vec![1, start, pad, pad, 2, 3, start, pad, 2, 4]);
    assert_eq!(spans, vec![2..4, 7..8]);
    assert!(expand_image_tokens(&ids, pad, &[2]).is_err());
    assert!(expand_image_tokens(&ids, pad, &[2, 1, 1]).is_err());

    let mm = MultimodalInputs {
        items: vec![a.clone(), b.clone()],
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
    assert_eq!(MediaItem::new(vec![0.5; 8], [1, 2, 4]).pad_values(), pa);
    assert_ne!(MediaItem::new(vec![0.5; 8], [1, 4, 2]).pad_values(), pa);
    // Both spans are shorter than the pad cycle, so both images name the
    // cache namespace.
    assert_eq!(
        mm.cache_namespace(),
        Some(format!("mm:{},{}", a.identity_hex(), b.identity_hex()))
    );
    // A trailing image with a whole cycle is told apart by its tokens.
    let long = MultimodalInputs {
        items: vec![a.clone(), b.clone()],
        offsets: vec![2..4, 7..11],
    };
    assert_eq!(
        long.cache_namespace(),
        Some(format!("mm:{}", a.identity_hex()))
    );
    let all_long = MultimodalInputs {
        items: vec![a, b],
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

fn video_fixture() -> Value {
    serde_json::from_slice(
        &std::fs::read(data_dir().join("qwen2_vl_video_processor.json")).unwrap(),
    )
    .unwrap()
}

/// Every fixture video through the video processor, against `transformers`'
/// `Qwen2VLVideoProcessor` (`tools/reference/qwen2_vl_video_processor.py`):
/// the same decoded frames (PNG frames, RGBA dropped to RGB, and an
/// animated GIF against Pillow's frames), the same resized frames
/// (torchvision's uint8 bicubic) and bit-identical `pixel_values_videos`.
#[test]
fn video_processor_matches_transformers() {
    let fx = video_fixture();
    for case in fx["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let path = |f: &Value| data_dir().join(f.as_str().unwrap()).display().to_string();
        let src = match &case["frames"] {
            Value::Array(fs) => VideoSource::Frames(fs.iter().map(path).collect()),
            f => VideoSource::File(path(f)),
        };
        let frames = load_video_frames(&src, &MediaPolicy::default()).unwrap();
        assert_eq!(
            frames.len() as u64,
            case["num_frames"].as_u64().unwrap(),
            "{name}"
        );
        let decoded: Vec<u8> = frames.iter().flat_map(|f| f.data.iter().copied()).collect();
        assert_eq!(
            sha_hex(&decoded),
            case["decoded_sha256"].as_str().unwrap(),
            "{name}: decoded frames"
        );
        let proc = Qwen2VlVideoProcessor::from_config(&case["kwargs"]);
        let out = proc.preprocess(&frames).unwrap();
        let grid: Vec<usize> = serde_json::from_value(case["grid_thw"].clone()).unwrap();
        assert_eq!(out.grid_thw.to_vec(), grid, "{name}: grid");
        let hw: Vec<usize> = serde_json::from_value(case["resized_hw"].clone()).unwrap();
        let r0 = &out.resized[0];
        assert_eq!(vec![r0.height, r0.width], hw, "{name}: size");
        // [T, C, H, W], as torchvision holds the frames.
        let mut tchw = Vec::new();
        for f in &out.resized {
            for c in 0..3 {
                tchw.extend(f.data.iter().skip(c).step_by(3));
            }
        }
        assert_eq!(
            sha_hex(&tchw),
            case["resized_sha256"].as_str().unwrap(),
            "{name}: resized frames"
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
            "{name}: pixel_values_videos"
        );
        assert_eq!(
            proc.num_tokens(out.grid_thw),
            grid.iter().product::<usize>() / 4
        );
    }
    // Frames of different sizes, an empty video and a still image as a
    // video file are refused.
    let p = Qwen2VlVideoProcessor::default();
    let a = RgbImage::new(4, 4, vec![0; 48]);
    let b = RgbImage::new(4, 5, vec![0; 60]);
    assert!(p.preprocess(&[a, b]).unwrap_err().contains("one size"));
    assert!(p.preprocess(&[]).is_err());
    let png = data_dir().join("rgb_45x31.png").display().to_string();
    assert!(
        load_video_frames(&VideoSource::File(png), &MediaPolicy::default())
            .unwrap_err()
            .contains("GIF")
    );
    assert!(load_video_frames(&VideoSource::Frames(Vec::new()), &MediaPolicy::default()).is_err());
}

/// PyTorch's uint8 bicubic differs from Pillow's only in rounding: both
/// keep a flat image flat and agree within a level elsewhere.
#[test]
fn torch_and_pillow_bicubic_agree_closely() {
    let img = load_image(data_dir().join("grad_150x100.png").to_str().unwrap()).unwrap();
    for (w, h) in [(56, 28), (300, 196), (150, 56)] {
        let a = resize_bicubic(&img, w, h);
        let b = resize_bicubic_torch(&img, w, h);
        let d = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| (*x as i32 - *y as i32).abs())
            .max()
            .unwrap();
        assert!(d <= 1, "{w}x{h}: {d}");
    }
    let flat = RgbImage::new(9, 7, vec![77; 9 * 7 * 3]);
    assert!(resize_bicubic_torch(&flat, 4, 3)
        .data
        .iter()
        .all(|&v| v == 77));
}

#[test]
fn reads_video_preprocessor_config() {
    let p = Qwen2VlVideoProcessor::default();
    assert_eq!((p.min_pixels, p.max_pixels), (128 * 28 * 28, 768 * 28 * 28));
    // A released checkpoint's preprocessor_config.json.
    let p = Qwen2VlVideoProcessor::from_config(&json!({
        "min_pixels": 3136, "max_pixels": 12845056, "patch_size": 14,
        "temporal_patch_size": 2, "merge_size": 2, "rescale_factor": 0.00392156862745098,
        "image_processor_type": "Qwen2VLImageProcessor"
    }));
    assert_eq!((p.min_pixels, p.max_pixels), (3136, 12845056));
    let p = Qwen2VlVideoProcessor::from_config(
        &json!({"size": {"shortest_edge": 100, "longest_edge": 200}}),
    );
    assert_eq!((p.min_pixels, p.max_pixels), (100, 200));
}

#[test]
fn expands_image_and_video_placeholders_in_prompt_order() {
    let (img, vid) = (7u32, 9u32);
    let ids = [1, vid, 2, img, img, 3, vid, 4, img];
    let (out, runs) = expand_media_tokens(&ids, img, &[2, 1], Some(vid), &[3, 1]).unwrap();
    assert_eq!(out, vec![1, vid, vid, vid, 2, img, img, 3, vid, 4, img]);
    let got: Vec<(Modality, usize, std::ops::Range<usize>)> = runs
        .into_iter()
        .map(|r| (r.modality, r.index, r.span))
        .collect();
    assert_eq!(
        got,
        vec![
            (Modality::Video, 0, 1..4),
            (Modality::Image, 0, 5..7),
            (Modality::Video, 1, 8..9),
            (Modality::Image, 1, 10..11),
        ]
    );
    assert!(expand_media_tokens(&ids, img, &[2, 1], Some(vid), &[3])
        .unwrap_err()
        .contains("video"));
    assert!(expand_media_tokens(&ids, img, &[2, 1], None, &[3, 1]).is_err());
    // A video and an image with the same pixels are different items.
    let a = MediaItem::new(vec![0.5; 8], [1, 2, 4]);
    let v = MediaItem::video(vec![0.5; 8], [1, 2, 4], 1.0);
    assert_ne!(a.pad_values(), v.pad_values());
    assert_eq!(v.num_tokens(2), 2);
}

/// Video positions: Qwen2-VL's temporal axis counts temporal patches;
/// Qwen2.5-VL's steps `second_per_grid_t * tokens_per_second` per patch
/// (`get_rope_index`), and its images keep temporal position 0.
#[test]
fn mrope_positions_of_videos() {
    let (s, img, vid) = (50u32, 52u32, 53u32);
    // text, video (2 temporal patches of 2x2 merged -> 8 tokens), image
    // (1x2 merged -> 2 tokens), text
    let mut ids = vec![1, s];
    ids.extend([vid; 8]);
    ids.extend([51, s, img, img, 51, 4]);
    let items = [
        MropeItem {
            modality: Modality::Video,
            grid_thw: [2, 4, 4],
            second_per_grid_t: 1.0,
        },
        MropeItem {
            modality: Modality::Image,
            grid_thw: [1, 2, 4],
            second_per_grid_t: 0.0,
        },
    ];
    let v2 = MropeSpec {
        image_token_id: img,
        video_token_id: Some(vid),
        vision_start_token_id: s,
        merge_size: 2,
        tokens_per_second: None,
    };
    let v25 = MropeSpec {
        tokens_per_second: Some(3.0),
        ..v2
    };
    let (pos, delta) = mrope_positions_media(&ids, &items, &v2).unwrap();
    let base = 2;
    let video: Vec<[u32; 3]> = (0..2)
        .flat_map(|t| (0..2).flat_map(move |h| (0..2).map(move |w| [base + t, base + h, base + w])))
        .collect();
    assert_eq!(&pos[2..10], &video[..]);
    // After the video: one past its largest position (base + 1).
    assert_eq!(pos[10], [4; 3]);
    assert_eq!(&pos[12..14], &[[6, 6, 6], [6, 6, 7]]);
    assert_eq!(pos[15], [9; 3]);
    assert_eq!(delta, 10 - ids.len() as i64);
    // Qwen2.5-VL with 3 tokens per second: the second patch sits at t = 3.
    let (pos, _) = mrope_positions_media(&ids, &items, &v25).unwrap();
    assert_eq!(pos[2], [2, 2, 2]);
    assert_eq!(pos[6], [5, 2, 2]);
    assert_eq!(pos[10], [6; 3]);
    assert_eq!(pos[12], [8, 8, 8]);
    // Half a second per patch truncates: 1 * 0.5 * 3 = 1.5 -> 1.
    let half = [
        MropeItem {
            second_per_grid_t: 0.5,
            ..items[0]
        },
        items[1],
    ];
    let (pos, _) = mrope_positions_media(&ids, &half, &v25).unwrap();
    assert_eq!(pos[6], [3, 2, 2]);
    // The item list must match the prompt.
    assert!(mrope_positions_media(&ids, &items[..1], &v2).is_err());
    assert!(mrope_positions_media(
        &ids,
        &items,
        &MropeSpec {
            video_token_id: None,
            ..v2
        }
    )
    .is_err());
}

#[test]
fn media_hosts_follow_sglang_address_policy() {
    let public = |s: &str| ip_is_public(s.parse().unwrap());
    for ip in [
        "8.8.8.8",
        "1.1.1.1",
        "192.0.0.9",
        "2606:4700::1111",
        "2001:4:112::1",
    ] {
        assert!(public(ip), "{ip}");
    }
    for ip in [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "2001:db8::1",
        "::ffff:127.0.0.1",
    ] {
        assert!(!public(ip), "{ip}");
    }
    let p = MediaPolicy::default()
        .with_allowed_domains(&["Example.COM.".into(), "[::1]".into(), "10.0.0.1".into()])
        .unwrap();
    assert_eq!(p.allowed_domains, vec!["10.0.0.1", "::1", "example.com"]);
    for bad in ["http://x.com", "x.com:80", "a/b", ""] {
        assert!(
            MediaPolicy::default()
                .with_allowed_domains(&[bad.into()])
                .is_err(),
            "{bad}"
        );
    }
}

/// http(s) media through a server on 127.0.0.1 (never the internet):
/// SGLang's guards on hosts, redirects, status, size and time.
#[test]
fn http_media_follows_sglang_guards() {
    use crate::testing::{serve, Reply};
    use std::time::Duration;
    let png = std::fs::read(data_dir().join("rgb_45x31.png")).unwrap();
    let addr = serve(vec![
        ("/img.png".into(), Reply::Body("image/png", png.clone())),
        ("/dir/r1".into(), Reply::Redirect("../img.png".into())),
        ("/r2".into(), Reply::Redirect("/dir/r1".into())),
        ("/loop".into(), Reply::Redirect("/loop".into())),
        ("/text".into(), Reply::Body("text/plain", b"hello".to_vec())),
        ("/unsized".into(), Reply::Unsized(png.clone())),
        ("/error".into(), Reply::Status(500)),
        (
            "/slow".into(),
            Reply::Slow(
                Duration::from_secs(3),
                Box::new(Reply::Body("image/png", png.clone())),
            ),
        ),
    ]);
    let url = |p: &str| format!("http://{addr}{p}");
    let open = MediaPolicy {
        allow_private_hosts: true,
        ..Default::default()
    };
    let want = load_image(data_dir().join("rgb_45x31.png").to_str().unwrap()).unwrap();
    assert_eq!(load_image_with(&url("/img.png"), &open).unwrap(), want);
    // Relative and absolute redirects are followed; a loop gives up.
    assert_eq!(load_image_with(&url("/r2"), &open).unwrap(), want);
    assert!(load_image_with(&url("/loop"), &open)
        .unwrap_err()
        .contains("redirects"));
    // Status errors, a body that is not an image.
    assert!(load_image_with(&url("/missing"), &open)
        .unwrap_err()
        .contains("404"));
    assert!(load_image_with(&url("/error"), &open)
        .unwrap_err()
        .contains("500"));
    assert!(load_image_with(&url("/text"), &open).is_err());
    // The size cap, declared or streamed.
    let small = MediaPolicy {
        max_file_size: 1000,
        ..open.clone()
    };
    for p in ["/img.png", "/unsized"] {
        assert!(media_bytes(&url(p), &small, MediaKind::Image)
            .unwrap_err()
            .contains("limit"));
    }
    assert_eq!(
        media_bytes(&url("/unsized"), &open, MediaKind::Image).unwrap(),
        png
    );
    // The deadline.
    let quick = MediaPolicy {
        timeout: Some(Duration::from_millis(300)),
        ..open.clone()
    };
    let t = std::time::Instant::now();
    assert!(load_image_with(&url("/slow"), &quick)
        .unwrap_err()
        .contains("Timed out"));
    assert!(t.elapsed() < Duration::from_secs(2));
    // By default private hosts are refused: as an address, and as a name
    // that resolves to one (checked where the connection is made).
    let strict = MediaPolicy::default();
    assert!(load_image_with(&url("/img.png"), &strict)
        .unwrap_err()
        .contains("non-public"));
    let by_name = format!("http://localhost:{}/img.png", addr.port());
    assert!(load_image_with(&by_name, &strict)
        .unwrap_err()
        .contains("non-public"));
    // An allowlisted host may be private; others are refused, and so are
    // local files.
    let listed = MediaPolicy::default()
        .with_allowed_domains(&["localhost".into()])
        .unwrap();
    assert_eq!(load_image_with(&by_name, &listed).unwrap(), want);
    assert!(load_image_with(&url("/img.png"), &listed)
        .unwrap_err()
        .contains("not allowed"));
    let file = data_dir().join("rgb_45x31.png").display().to_string();
    assert!(load_image_with(&file, &listed).is_err());
    assert!(load_image_with(&format!("file://{file}"), &listed)
        .unwrap_err()
        .contains("not allowed"));
    let no_files = MediaPolicy {
        allow_local_files: false,
        ..Default::default()
    };
    assert!(load_image_with(&file, &no_files).is_err());
    assert!(load_image_with("ftp://x/y.png", &open).is_err());
    // A video's frames over http, and a GIF as a video file.
    let gif = std::fs::read(data_dir().join("anim_40x30.gif")).unwrap();
    let addr2 = serve(vec![("/a.gif".into(), Reply::Body("image/gif", gif))]);
    let frames =
        load_video_frames(&VideoSource::File(format!("http://{addr2}/a.gif")), &open).unwrap();
    assert_eq!(frames.len(), 3);
    let frames = load_video_frames(
        &VideoSource::Frames(vec![url("/img.png"), url("/r2")]),
        &open,
    )
    .unwrap();
    assert_eq!(frames, vec![want.clone(), want]);
}
