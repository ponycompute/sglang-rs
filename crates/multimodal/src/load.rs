//! Image sources as SGLang's `load_image` takes them (`srt/utils`): a
//! `data:` URL, a local file path, or bare base64. HTTP(S) URLs are refused:
//! there is no HTTP client here.

use std::io::Cursor;

use crate::pil::{to_rgb, RgbImage};

/// The bytes an image reference points to.
pub fn image_bytes(src: &str) -> Result<Vec<u8>, String> {
    let s = src.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let (_, data) = rest
            .split_once(',')
            .ok_or_else(|| "a data: URL needs a comma before its data".to_string())?;
        return base64_decode(data);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(
            "http(s) image URLs are not supported; send a data: URL, a local path or base64".into(),
        );
    }
    let path = s.strip_prefix("file://").unwrap_or(s);
    let p = std::path::Path::new(path);
    if p.is_file() {
        return std::fs::read(p).map_err(|e| format!("reading image {path}: {e}"));
    }
    base64_decode(s).map_err(|_| {
        format!(
            "image {:?} is not a data: URL, an existing file or base64",
            s.chars().take(64).collect::<String>()
        )
    })
}

/// Decodes PNG or JPEG bytes and converts them to RGB as Pillow does.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    let img = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("reading image: {e}"))?
        .decode()
        .map_err(|e| format!("decoding image: {e}"))?;
    to_rgb(&img)
}

/// [`image_bytes`] then [`decode_image`].
pub fn load_image(src: &str) -> Result<RgbImage, String> {
    decode_image(&image_bytes(src)?)
}

/// Standard base64 (padding optional, ASCII whitespace ignored).
pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits, mut pad) = (0u32, 0u32, 0usize);
    for &c in s.as_bytes() {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            pad += 1;
            continue;
        }
        if pad > 0 {
            return Err("base64: data after padding".into());
        }
        let v = val(c).ok_or_else(|| format!("base64: invalid character {:?}", c as char))?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if bits >= 6 || pad > 2 {
        return Err("base64: truncated data".into());
    }
    Ok(out)
}
