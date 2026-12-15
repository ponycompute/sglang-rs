//! Media sources as SGLang's `get_image_bytes` and `load_video`
//! (`srt/multimodal/media_io.py`) take them: a `data:` URL, an http(s) URL,
//! a local file (a path or `file://`), or bare base64.
//!
//! http(s) downloads follow SGLang's `open_remote_media` guards, set by
//! [`MediaPolicy`] (its `--media-url-*` and `--allow*-media-*` flags): one
//! deadline for the whole download, redirects included (3 s for an image,
//! 10 s for a video, unless `--media-url-timeout` or `REQUEST_TIMEOUT` say
//! otherwise); at most five redirects, each target checked again; a size
//! cap (64 MiB) on the declared and the received length; `Accept-Encoding:
//! identity`; 4xx and 5xx answers are errors. Hosts that resolve to a
//! private, loopback, link-local or reserved address are refused unless
//! private hosts are allowed or the host is on the domain allowlist, and the
//! check runs on the addresses the connection then uses (SGLang pins its
//! connections the same way), so a name cannot resolve to a public address
//! for the check and a private one for the fetch.

use std::io::Cursor;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::pil::{to_rgb, RgbImage};

/// The client-supplied media rules (SGLang's `configure_media_url_security`).
#[derive(Debug, Clone, PartialEq)]
pub struct MediaPolicy {
    /// `--allowed-media-domains`: when not empty, http(s) media only from
    /// these hosts (redirect targets too), which may then resolve to
    /// private addresses; local files are refused.
    pub allowed_domains: Vec<String>,
    /// `--allow-private-media-hosts`.
    pub allow_private_hosts: bool,
    /// `--media-url-max-file-size-mb`, in bytes; 0 for no cap. Applies to
    /// local files too.
    pub max_file_size: u64,
    /// `--media-url-timeout`: the whole download's budget. `None` reads
    /// `REQUEST_TIMEOUT` (seconds), else each kind's default.
    pub timeout: Option<Duration>,
    /// `--allow-local-media-files` (on by default).
    pub allow_local_files: bool,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        MediaPolicy {
            allowed_domains: Vec::new(),
            allow_private_hosts: false,
            max_file_size: 64 * 1024 * 1024,
            timeout: None,
            allow_local_files: true,
        }
    }
}

/// What a source is loaded as: it sets the default download budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// `get_image_bytes`: `media_url_timeout(3)`.
    Image,
    /// `load_video`: `media_url_timeout(10)`.
    Video,
}

impl MediaPolicy {
    /// Checks and normalizes `--allowed-media-domains` entries (SGLang's
    /// `_normalize_media_domain`: a bare hostname or IP address, no port,
    /// lowercased; non-ASCII names are refused rather than IDNA-encoded).
    pub fn with_allowed_domains(mut self, domains: &[String]) -> Result<Self, String> {
        let mut out = domains
            .iter()
            .map(|d| normalize_domain(d))
            .collect::<Result<Vec<_>, _>>()?;
        out.sort();
        out.dedup();
        self.allowed_domains = out;
        Ok(self)
    }

    /// `media_url_timeout(default)`.
    fn timeout_for(&self, kind: MediaKind) -> Duration {
        if let Some(t) = self.timeout {
            return t;
        }
        if let Some(t) = std::env::var("REQUEST_TIMEOUT")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|t| t.is_finite() && *t > 0.0)
        {
            return Duration::from_secs_f64(t);
        }
        Duration::from_secs(match kind {
            MediaKind::Image => 3,
            MediaKind::Video => 10,
        })
    }

    fn allowlisted(&self, host: &str) -> bool {
        self.allowed_domains.iter().any(|d| d == host)
    }
}

/// `_normalize_media_domain`.
fn normalize_domain(domain: &str) -> Result<String, String> {
    let d = domain.trim().trim_end_matches('.');
    if d.is_empty() {
        return Err("allowed media domains cannot be empty".into());
    }
    if d.contains("://") || d.chars().any(|c| "/?#@".contains(c)) {
        return Err(format!(
            "Invalid allowed media domain {domain:?}: provide a hostname only"
        ));
    }
    let bare = d
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(d);
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(ip.to_string());
    }
    if bare.contains(':') {
        return Err(format!(
            "Invalid allowed media domain {domain:?}: ports are not supported"
        ));
    }
    if !bare.is_ascii() {
        return Err(format!("Invalid allowed media domain {domain:?}"));
    }
    Ok(bare.to_ascii_lowercase())
}

/// SGLang's `media_networks.json` policy (`_ip_is_public`): an address is
/// public when it is global unicast and outside the special-purpose blocks,
/// or one of the few special addresses that are globally reachable. An
/// IPv4-mapped IPv6 address follows the IPv4 rules.
pub fn ip_is_public(ip: IpAddr) -> bool {
    fn v4_in(ip: u32, net: [u8; 4], len: u32) -> bool {
        let n = u32::from_be_bytes(net);
        len == 0 || (ip >> (32 - len)) == (n >> (32 - len))
    }
    fn v6_in(ip: u128, net: [u16; 8], len: u32) -> bool {
        let n = net.iter().fold(0u128, |a, &s| (a << 16) | s as u128);
        len == 0 || (ip >> (128 - len)) == (n >> (128 - len))
    }
    let ip = match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        v4 => v4,
    };
    match ip {
        IpAddr::V4(v4) => {
            let x = u32::from(v4);
            const EXCEPTIONS: [([u8; 4], u32); 2] = [([192, 0, 0, 9], 32), ([192, 0, 0, 10], 32)];
            const EXCLUDED: [([u8; 4], u32); 15] = [
                ([0, 0, 0, 0], 8),
                ([10, 0, 0, 0], 8),
                ([100, 64, 0, 0], 10),
                ([127, 0, 0, 0], 8),
                ([169, 254, 0, 0], 16),
                ([172, 16, 0, 0], 12),
                ([192, 0, 0, 0], 24),
                ([192, 0, 2, 0], 24),
                ([192, 88, 99, 0], 24),
                ([192, 168, 0, 0], 16),
                ([198, 18, 0, 0], 15),
                ([198, 51, 100, 0], 24),
                ([203, 0, 113, 0], 24),
                ([224, 0, 0, 0], 4),
                ([240, 0, 0, 0], 4),
            ];
            EXCEPTIONS.iter().any(|&(n, l)| v4_in(x, n, l))
                || !EXCLUDED.iter().any(|&(n, l)| v4_in(x, n, l))
        }
        IpAddr::V6(v6) => {
            let x = u128::from(v6);
            const EXCEPTIONS: [([u16; 8], u32); 6] = [
                ([0x2001, 1, 0, 0, 0, 0, 0, 1], 128),
                ([0x2001, 1, 0, 0, 0, 0, 0, 2], 128),
                ([0x2001, 3, 0, 0, 0, 0, 0, 0], 32),
                ([0x2001, 4, 0x112, 0, 0, 0, 0, 0], 48),
                ([0x2001, 0x20, 0, 0, 0, 0, 0, 0], 28),
                ([0x2001, 0x30, 0, 0, 0, 0, 0, 0], 28),
            ];
            const EXCLUDED: [([u16; 8], u32); 4] = [
                ([0x2001, 0, 0, 0, 0, 0, 0, 0], 23),
                ([0x2001, 0xdb8, 0, 0, 0, 0, 0, 0], 32),
                ([0x2002, 0, 0, 0, 0, 0, 0, 0], 16),
                ([0x3fff, 0, 0, 0, 0, 0, 0, 0], 20),
            ];
            EXCEPTIONS.iter().any(|&(n, l)| v6_in(x, n, l))
                || (v6_in(x, [0x2000, 0, 0, 0, 0, 0, 0, 0], 3)
                    && !EXCLUDED.iter().any(|&(n, l)| v6_in(x, n, l)))
        }
    }
}

/// `check_remote_media_url`, without DNS: an http(s) URL whose host is
/// allowed, and not a non-public IP literal unless private hosts are
/// allowed. Returns the URL and its normalized host.
fn check_remote_url(url: &str, policy: &MediaPolicy) -> Result<(ureq::http::Uri, String), String> {
    let short = shorten(url);
    let uri: ureq::http::Uri = url
        .parse()
        .map_err(|_| format!("Invalid media URL: {short:?}"))?;
    match uri.scheme_str() {
        Some("http") | Some("https") => {}
        _ => return Err("Expected an HTTP(S) media URL".into()),
    }
    let host = uri
        .host()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| format!("Invalid media URL: {short:?}"))?;
    let host = normalize_domain(host).map_err(|_| format!("Invalid media URL: {short:?}"))?;
    if !policy.allowed_domains.is_empty() && !policy.allowlisted(&host) {
        return Err(format!("Media URL domain is not allowed: {host}"));
    }
    if !(policy.allow_private_hosts || policy.allowlisted(&host)) {
        if let Ok(ip) = host.parse::<IpAddr>() {
            if !ip_is_public(ip) {
                return Err("Media URL host resolves to a non-public IP address".into());
            }
        }
    }
    Ok((uri, host))
}

/// Resolves a media host and refuses it when any of its addresses is not
/// public (SGLang's `approved_media_addresses`, run when a connection is
/// made). ureq connects to the addresses returned here.
#[derive(Debug)]
struct PolicyResolver {
    allowed_domains: Vec<String>,
    allow_private_hosts: bool,
}

impl ureq::unversioned::resolver::Resolver for PolicyResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: ureq::unversioned::transport::NextTimeout,
    ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let addrs = ureq::unversioned::resolver::DefaultResolver::default()
            .resolve(uri, config, timeout)?;
        let host = uri.host().map(normalize_domain).transpose();
        let trusted = self.allow_private_hosts
            || matches!(&host, Ok(Some(h)) if self.allowed_domains.contains(h));
        if !trusted && addrs.iter().any(|a| !ip_is_public(a.ip())) {
            return Err(ureq::Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "Media URL host resolves to a non-public IP address",
            )));
        }
        Ok(addrs)
    }
}

const MAX_REDIRECTS: usize = 5;

/// `download_remote_media`.
fn download(url: &str, policy: &MediaPolicy, kind: MediaKind) -> Result<Vec<u8>, String> {
    let budget = policy.timeout_for(kind);
    let deadline = Instant::now() + budget;
    // ring (rustls deprecates it for its lack of post-quantum key
    // exchange) keeps aws-lc's C build out of the tree.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let tls = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(Arc::new(provider))
        .build();
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .proxy(None)
        .tls_config(tls)
        .build();
    let agent = ureq::Agent::with_parts(
        config,
        ureq::unversioned::transport::DefaultConnector::new(),
        PolicyResolver {
            allowed_domains: policy.allowed_domains.clone(),
            allow_private_hosts: policy.allow_private_hosts,
        },
    );
    let short = shorten(url);
    let timed_out = || format!("Timed out while downloading media URL: {short}");
    let mut current = url.to_string();
    for hop in 0..=MAX_REDIRECTS {
        let (uri, _) = check_remote_url(&current, policy)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timed_out());
        }
        let err = |e: ureq::Error| match e {
            ureq::Error::Timeout(_) => timed_out(),
            ureq::Error::Io(e) if e.kind() == std::io::ErrorKind::PermissionDenied => e.to_string(),
            e => format!("Could not download media URL {short}: {e}"),
        };
        let mut resp = agent
            .get(&uri)
            .header("Accept-Encoding", "identity")
            .config()
            .timeout_global(Some(remaining))
            .build()
            .call()
            .map_err(err)?;
        let status = resp.status().as_u16();
        let location = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        if let (301 | 302 | 303 | 307 | 308, Some(loc)) = (status, location) {
            if hop == MAX_REDIRECTS {
                return Err(format!(
                    "Media URL exceeded {MAX_REDIRECTS} redirects: {short}"
                ));
            }
            current = join_url(&current, &loc);
            continue;
        }
        if status >= 400 {
            let reason = resp.status().canonical_reason().unwrap_or("");
            return Err(format!("{status} {reason} for media URL {short}",));
        }
        let cap = policy.max_file_size;
        let too_big = || format!("Remote media exceeds the {cap} byte download limit");
        if cap > 0 && resp.body().content_length().is_some_and(|n| n > cap) {
            return Err(too_big());
        }
        return resp
            .body_mut()
            .with_config()
            .limit(if cap > 0 { cap } else { u64::MAX })
            .read_to_vec()
            .map_err(|e| match e {
                ureq::Error::BodyExceedsLimit(_) => too_big(),
                e => err(e),
            });
    }
    unreachable!("the loop returns on its last hop")
}

/// `urljoin(response.url, location)` for the forms servers send: an
/// absolute URL, a scheme-relative `//host/...`, an absolute path, or a
/// path relative to the current one, with `.` and `..` segments resolved.
fn join_url(base: &str, loc: &str) -> String {
    if loc.contains("://") {
        return loc.to_string();
    }
    let (scheme, rest) = base.split_once("://").unwrap_or(("http", base));
    if let Some(r) = loc.strip_prefix("//") {
        return format!("{scheme}://{r}");
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let (loc_path, query) = match loc.find(['?', '#']) {
        Some(i) => loc.split_at(i),
        None => (loc, ""),
    };
    let path = if loc_path.starts_with('/') {
        loc_path.to_string()
    } else {
        let base_path = rest[authority.len()..]
            .split(['?', '#'])
            .next()
            .unwrap_or("");
        let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
        let dir = if dir.is_empty() { "/" } else { dir };
        format!("{dir}{loc_path}")
    };
    // RFC 3986 `remove_dot_segments`.
    let mut out: Vec<&str> = Vec::new();
    let segs: Vec<&str> = path.split('/').skip(1).collect();
    for (i, seg) in segs.iter().enumerate() {
        let last = i + 1 == segs.len();
        match *seg {
            "." => {
                if last {
                    out.push("");
                }
            }
            ".." => {
                out.pop();
                if last {
                    out.push("");
                }
            }
            s => out.push(s),
        }
    }
    format!("{scheme}://{authority}/{}{query}", out.join("/"))
}

/// `shorten_media_source`.
fn shorten(s: &str) -> String {
    if s.chars().count() <= 100 {
        s.to_string()
    } else {
        format!("{}...", s.chars().take(100).collect::<String>())
    }
}

/// `read_local_media_file`: a regular file within the size cap, when
/// local files are allowed.
fn read_local(path: &str, policy: &MediaPolicy) -> Result<Vec<u8>, String> {
    let short = shorten(path);
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Could not read media from path {short}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("Media path is not a regular file: {short}"));
    }
    let cap = policy.max_file_size;
    if cap > 0 && meta.len() > cap {
        return Err(format!("Media file exceeds the {cap} byte limit: {short}"));
    }
    std::fs::read(path).map_err(|e| format!("Could not read media from path {short}: {e}"))
}

/// The bytes a media reference points to (`get_image_bytes`; for a video,
/// `_normalize_video_input` with `read_local_bytes`).
pub fn media_bytes(src: &str, policy: &MediaPolicy, kind: MediaKind) -> Result<Vec<u8>, String> {
    let s = src.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let (_, data) = rest
            .split_once(',')
            .ok_or_else(|| "a data: URL needs a comma before its data".to_string())?;
        return base64_decode(data);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return download(s, policy, kind);
    }
    // Local files are refused when they are turned off or a domain
    // allowlist is set (SGLang's `_open_local_media_file`).
    let local = policy.allow_local_files && policy.allowed_domains.is_empty();
    if let Some(path) = s.strip_prefix("file://") {
        if !local {
            return Err("Local media files are not allowed".into());
        }
        return read_local(path, policy);
    }
    if local && std::path::Path::new(s).is_file() {
        return read_local(s, policy);
    }
    base64_decode(s).map_err(|_| {
        format!(
            "media {:?} is not a data: URL, an http(s) URL, {}or base64",
            s.chars().take(64).collect::<String>(),
            if local { "an existing file " } else { "" }
        )
    })
}

/// The bytes an image reference points to, under the default policy.
pub fn image_bytes(src: &str) -> Result<Vec<u8>, String> {
    media_bytes(src, &MediaPolicy::default(), MediaKind::Image)
}

/// Decodes PNG, JPEG or GIF (its first frame) bytes and converts them to
/// RGB as Pillow does.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    let img = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("reading image: {e}"))?
        .decode()
        .map_err(|e| format!("decoding image: {e}"))?;
    to_rgb(&img)
}

/// [`media_bytes`] then [`decode_image`].
pub fn load_image_with(src: &str, policy: &MediaPolicy) -> Result<RgbImage, String> {
    decode_image(&media_bytes(src, policy, MediaKind::Image)?)
}

/// [`load_image_with`] under the default policy.
pub fn load_image(src: &str) -> Result<RgbImage, String> {
    load_image_with(src, &MediaPolicy::default())
}

/// A video as a request gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoSource {
    /// One source: an animated GIF (every frame is used).
    File(String),
    /// Its frames, each an image source.
    Frames(Vec<String>),
}

/// Every frame of an animated GIF, composited as the GIF's disposal
/// methods say, converted to RGB (alpha dropped, as Pillow's
/// `convert("RGB")` does).
pub fn decode_gif_frames(bytes: &[u8]) -> Result<Vec<RgbImage>, String> {
    use image::AnimationDecoder;
    let dec = image::codecs::gif::GifDecoder::new(Cursor::new(bytes))
        .map_err(|e| format!("decoding GIF: {e}"))?;
    let frames = dec
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("decoding GIF: {e}"))?;
    if frames.is_empty() {
        return Err("the GIF has no frames".into());
    }
    frames
        .into_iter()
        .map(|f| to_rgb(&image::DynamicImage::ImageRgba8(f.into_buffer())))
        .collect()
}

/// A video's frames: each frame source loaded as an image, or the frames of
/// an animated GIF. Other video files (MP4, WebM, ...) need a video decoder
/// and are refused.
pub fn load_video_frames(src: &VideoSource, policy: &MediaPolicy) -> Result<Vec<RgbImage>, String> {
    match src {
        VideoSource::Frames(frames) => {
            if frames.is_empty() {
                return Err("a video needs at least one frame".into());
            }
            frames.iter().map(|f| load_image_with(f, policy)).collect()
        }
        VideoSource::File(s) => {
            let bytes = media_bytes(s, policy, MediaKind::Video)?;
            if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
                decode_gif_frames(&bytes)
            } else {
                Err("only animated GIFs are decoded as videos here; send other videos as a list of frames".into())
            }
        }
    }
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
