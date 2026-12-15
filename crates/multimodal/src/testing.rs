//! A small HTTP/1.1 server on 127.0.0.1, for tests here and in other
//! crates that fetch media URLs (tests never reach the internet).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

/// What the server answers for a path.
#[derive(Debug, Clone)]
pub enum Reply {
    /// 200 with this content type and body (and its `Content-Length`).
    Body(&'static str, Vec<u8>),
    /// 200 with this body and no `Content-Length` (it ends when the
    /// connection closes).
    Unsized(Vec<u8>),
    /// An empty answer with this status.
    Status(u16),
    /// 302 to this location.
    Redirect(String),
    /// This reply after a pause.
    Slow(Duration, Box<Reply>),
}

/// Serves `routes` (path, reply) from a background thread; other paths get
/// 404. Returns the address to connect to.
pub fn serve(routes: Vec<(String, Reply)>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("binding a test port");
    let addr = listener.local_addr().expect("a local address");
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let routes = routes.clone();
            std::thread::spawn(move || answer(stream, &routes));
        }
    });
    addr
}

fn answer(mut s: TcpStream, routes: &[(String, Reply)]) {
    let mut req = Vec::new();
    let mut buf = [0u8; 1024];
    while !req.windows(4).any(|w| w == b"\r\n\r\n") && req.len() < 16 * 1024 {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => req.extend_from_slice(&buf[..n]),
        }
    }
    let head = String::from_utf8_lossy(&req);
    let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
    let reply = routes
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, r)| r.clone())
        .unwrap_or(Reply::Status(404));
    write_reply(&mut s, reply);
}

fn write_reply(s: &mut TcpStream, reply: Reply) {
    let out = match reply {
        Reply::Slow(d, r) => {
            std::thread::sleep(d);
            return write_reply(s, *r);
        }
        Reply::Body(ct, body) => {
            let mut h = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            h.extend(body);
            h
        }
        Reply::Unsized(body) => {
            let mut h = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
            h.extend(body);
            h
        }
        Reply::Status(code) => {
            format!("HTTP/1.1 {code} Status\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .into_bytes()
        }
        Reply::Redirect(to) => format!(
            "HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .into_bytes(),
    };
    let _ = s.write_all(&out);
    let _ = s.flush();
}
