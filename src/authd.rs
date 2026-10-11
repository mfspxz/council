//! Credential surrogate fetch from the local authd unix socket.
//!
//! Same protocol as the workspace's `dynamic_credentials.py` helper:
//! `POST /v1/credentials/surrogate` with `{"name": "<cred>"}` over
//! `$JARVIS_AUTHD_SOCK` (default `/run/hatch/auth/authd.sock`).
//!
//! Returns only `hsurr:*` surrogate values. The surrogate is never printed
//! or persisted — it travels straight into the provider request's
//! Authorization header, where Sentinel/authd swaps it for the real key
//! on the approved outbound host.

use crate::json;
use std::env;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;

/// Fetch the surrogate bearer value for `cred_name` / `entry_name`.
pub fn surrogate(cred_name: &str, entry_name: &str) -> Result<String, String> {
    let sock_path =
        env::var("JARVIS_AUTHD_SOCK").unwrap_or_else(|_| "/run/hatch/auth/authd.sock".to_string());
    surrogate_via(cred_name, entry_name, &sock_path)
}

/// Same as [`surrogate`] but with an explicit socket path (testable without
/// touching process env, which is `unsafe` in edition 2024).
pub fn surrogate_via(cred_name: &str, entry_name: &str, sock_path: &str) -> Result<String, String> {
    let body = format!("{{\"name\":\"{}\"}}", escape_json_str(cred_name));
    let req = format!(
        "POST /v1/credentials/surrogate HTTP/1.1\r\n\
         Host: authd.local\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut stream = UnixStream::connect(&sock_path)
        .map_err(|e| format!("authd socket connect failed ({}): {}", sock_path, e))?;
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .ok();
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("authd request write failed: {}", e))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("authd response read failed: {}", e))?;
    let text = String::from_utf8_lossy(&raw);
    parse_surrogate(&text, entry_name)
        .map_err(|e| format!("authd surrogate parse failed: {}", e))
}

/// Parse a raw HTTP response from authd and extract the surrogate.
/// Kept pure (no socket) so it is unit-testable.
pub fn parse_surrogate(http_response: &str, entry_name: &str) -> Result<String, String> {
    let (headers, body) = http_response
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (no header/body split)".to_string())?;
    let status_line = headers
        .lines()
        .next()
        .ok_or_else(|| "empty HTTP response".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad status line: {}", status_line))?;
    if status != 200 {
        return Err(format!("authd HTTP {}: {}", status, body.trim()));
    }
    let j = json::parse(body.trim()).map_err(|e| format!("authd body not JSON: {}", e))?;
    let creds = j
        .get("credentials")
        .ok_or_else(|| "authd body missing 'credentials'".to_string())?;
    let items = match creds {
        crate::json::Json::Arr(items) => items,
        _ => return Err("authd 'credentials' is not an array".to_string()),
    };
    for entry in items {
        if entry.get("name").and_then(|v| v.as_str()) == Some(entry_name) {
            let surr = entry
                .get("surrogate")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("authd entry '{}' has no surrogate", entry_name))?;
            if !surr.starts_with("hsurr:") {
                return Err(format!(
                    "authd returned a non-surrogate value for entry '{}'",
                    entry_name
                ));
            }
            return Ok(surr.to_string());
        }
    }
    Err(format!("authd missing entry '{}'", entry_name))
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::new();
    crate::json::escape_into(&mut out, s);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canned(entry: &str, surrogate: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n\
             {{\"credentials\":[{{\"name\":\"{}\",\"surrogate\":\"{}\"}}]}}",
            entry, surrogate
        )
    }

    #[test]
    fn parse_surrogate_happy_path() {
        let r = canned("access_token", "hsurr:abc123");
        assert_eq!(parse_surrogate(&r, "access_token").unwrap(), "hsurr:abc123");
    }

    #[test]
    fn parse_surrogate_rejects_non_surrogate() {
        let r = canned("access_token", "sk-live-RAWKEY");
        let err = parse_surrogate(&r, "access_token").unwrap_err();
        assert!(err.contains("non-surrogate"), "got: {}", err);
    }

    #[test]
    fn parse_surrogate_missing_entry() {
        let r = canned("other", "hsurr:abc123");
        let err = parse_surrogate(&r, "access_token").unwrap_err();
        assert!(err.contains("missing entry"), "got: {}", err);
    }

    #[test]
    fn parse_surrogate_http_error() {
        let r = "HTTP/1.1 403 Forbidden\r\nContent-Length: 4\r\n\r\ndeny";
        let err = parse_surrogate(&r, "access_token").unwrap_err();
        assert!(err.contains("403"), "got: {}", err);
    }

    #[test]
    fn parse_surrogate_malformed() {
        assert!(parse_surrogate("not http at all", "x").is_err());
        let r = "HTTP/1.1 200 OK\r\n\r\nnot-json";
        assert!(parse_surrogate(r, "x").is_err());
    }

    #[test]
    fn socket_missing_gives_clear_error() {
        let err = surrogate_via("custom.groq", "access_token", "/nonexistent/authd.sock").unwrap_err();
        assert!(err.contains("connect failed"), "got: {}", err);
    }

    #[test]
    fn surrogate_via_live_socket_smoke() {
        // Only exercises the socket when it exists; skipped otherwise.
        let sock = std::env::var("JARVIS_AUTHD_SOCK")
            .unwrap_or_else(|_| "/run/hatch/auth/authd.sock".to_string());
        if !std::path::Path::new(&sock).exists() {
            return;
        }
        let r = surrogate_via("custom.groq", "access_token", &sock);
        // Either a surrogate (socket works) or a clear authd-level error —
        // never a panic, never a raw key.
        match r {
            Ok(s) => assert!(s.starts_with("hsurr:")),
            Err(e) => assert!(!e.contains("sk-") && !e.is_empty()),
        }
    }
}
