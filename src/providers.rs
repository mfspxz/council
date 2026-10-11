//! Provider definitions for the council.
//!
//! All three are OpenAI-compatible `POST <base>/chat/completions`.
//! Credentials are credential *surrogates* only (see authd.rs) — never raw
//! keys. The ai-router honors the skill's sanctioned key-lookup order:
//! `~/workspace/keys/ROUTER_KEY` first, authd surrogate as fallback.

use crate::json::{self, Json};

/// How this provider authenticates.
#[derive(Debug, Clone)]
pub enum CredSource {
    /// Read a bearer token from a local file (never logged, never stored elsewhere).
    KeyFile(&'static str),
    /// Fetch an `hsurr:*` surrogate from authd for this credential name.
    Surrogate(&'static str),
}

#[derive(Debug, Clone)]
pub struct ProviderSpec {
    pub id: String,
    pub url: &'static str,
    pub model: String,
    pub cred: CredSource,
    /// Groq's API sits behind Cloudflare bot protection: a browser-like
    /// User-Agent is required or Cloudflare returns 1010 (measured 2026-10-10).
    pub browser_ua: bool,
}

pub const BROWSER_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36";

/// Resolve a provider id to its spec. Model overrides are allowed per run.
pub fn spec(id: &str, model_override: Option<&str>) -> Result<ProviderSpec, String> {
    let (url, default_model, cred, browser_ua) = match id {
        "groq" => (
            "https://api.groq.com/openai/v1/chat/completions",
            "qwen/qwen3.8-27b",
            CredSource::Surrogate("custom.groq"),
            true,
        ),
        "deepseek" => (
            "https://api.deepseek.com/v1/chat/completions",
            "deepseek-flash",
            CredSource::Surrogate("custom.deepseek"),
            false,
        ),
        "ai-router" => (
            "https://ai-router.cutecity.workers.dev/v1/chat/completions",
            "openrouter/free",
            CredSource::KeyFile("~/workspace/keys/ROUTER_KEY"),
            true,
        ),
        other => return Err(format!("unknown provider '{}' (groq|deepseek|ai-router)", other)),
    };
    Ok(ProviderSpec {
        id: id.to_string(),
        url,
        model: model_override.unwrap_or(default_model).to_string(),
        cred,
        browser_ua,
    })
}

/// Build the OpenAI-compatible chat completion request body.
pub fn request_body(
    spec: &ProviderSpec,
    system: Option<&str>,
    prompt: &str,
    max_tokens: u32,
    temperature: f64,
) -> String {
    let mut messages: Vec<Json> = Vec::new();
    if let Some(sys) = system {
        messages.push(json::obj(vec![
            ("role", json::strj("system")),
            ("content", json::strj(sys)),
        ]));
    }
    messages.push(json::obj(vec![
        ("role", json::strj("user")),
        ("content", json::strj(prompt)),
    ]));
    json::obj(vec![
        ("model", json::strj(&spec.model)),
        ("messages", json::arr(messages)),
        ("max_tokens", Json::Num(max_tokens as f64)),
        ("temperature", Json::Num(temperature)),
        ("stream", Json::Bool(false)),
    ])
    .render()
}

/// Resolve the bearer value for a provider: local key file first (ai-router
/// sanctioned lookup order), else an authd surrogate. The value is NEVER
/// printed, logged, or persisted.
pub fn resolve_bearer(spec: &ProviderSpec) -> Result<String, String> {
    match &spec.cred {
        CredSource::KeyFile(path) => {
            let expanded = shellexpand(path);
            match std::fs::read_to_string(&expanded) {
                Ok(k) => {
                    let k = k.trim().to_string();
                    if !k.is_empty() {
                        return Ok(k);
                    }
                }
                Err(_) => {}
            }
            // Fallback: authd surrogate for the matching credential name.
            crate::authd::surrogate("custom.ai-router", "access_token")
        }
        CredSource::Surrogate(name) => crate::authd::surrogate(name, "access_token"),
    }
}

fn shellexpand(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{}/{}", home.trim_end_matches('/'), rest);
        }
    }
    path.to_string()
}

/// Execute one chat completion via `curl` (curl honors the egress proxy;
/// libcurl/GnuTLS direct TLS is unreliable on this VM). Returns
/// (http_status, response_body). The bearer travels as a direct argv value —
/// never through a shell, never logged.
pub fn call(spec: &ProviderSpec, bearer: &str, body: &str, timeout_secs: u64) -> Result<(u16, String), String> {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let in_path = dir.join(format!("council-{}-{}-in.json", pid, nanos));
    let out_path = dir.join(format!("council-{}-{}-out.json", pid, nanos));
    std::fs::write(&in_path, body).map_err(|e| format!("temp write failed: {}", e))?;

    let mut cmd = std::process::Command::new("curl");
    cmd.arg("-sS")
        .arg("--max-time")
        .arg(timeout_secs.to_string())
        .arg("-X")
        .arg("POST")
        .arg(spec.url)
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("-H")
        .arg(format!("Authorization: Bearer {}", bearer))
        .arg("--data-binary")
        .arg(format!("@{}", in_path.display()))
        .arg("-o")
        .arg(&out_path)
        .arg("-w")
        .arg("%{http_code}");
    if spec.browser_ua {
        cmd.arg("-H").arg(format!("User-Agent: {}", BROWSER_UA));
    }
    let t0 = std::time::Instant::now();
    let out = cmd.output().map_err(|e| format!("curl spawn failed: {}", e))?;
    let elapsed = t0.elapsed();

    let _ = std::fs::remove_file(&in_path);
    let code_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let body_out = std::fs::read_to_string(&out_path).unwrap_or_default();
    let _ = std::fs::remove_file(&out_path);

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "curl failed after {}ms: {}",
            elapsed.as_millis(),
            stderr.trim()
        ));
    }
    let code: u16 = code_str
        .parse()
        .map_err(|_| format!("bad http code from curl: '{}'", code_str))?;
    Ok((code, body_out))
}

/// Extracted answer from one provider call.
#[derive(Debug, Clone)]
pub struct Answer {
    pub ok: bool,
    pub text: Option<String>,
    /// Which message field the text came from ("content" or a fallback).
    pub content_source: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub served_model: Option<String>,
    pub error: Option<String>,
}

/// Parse an OpenAI-style chat completion response into an Answer.
///
/// `fallback_fields` lists extra message fields to try when `content` is
/// empty — e.g. DeepSeek's `reasoning_content` (the skill's own CLI falls
/// back to it; the model is known to return reasoning-only empties).
/// The field actually used is recorded in `content_source` so receipts stay
/// honest. If nothing yields text, this is a fail-closed error.
pub fn parse_answer(http_code: u16, body: &str, fallback_fields: &[&str]) -> Answer {
    let blank = || Answer {
        ok: false,
        text: None,
        content_source: None,
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        served_model: None,
        error: None, // filled by caller below
    };
    if http_code != 200 {
        let mut a = blank();
        a.error = Some(format!(
            "HTTP {}: {}",
            http_code,
            body.chars().take(200).collect::<String>()
        ));
        return a;
    }
    let j = match json::parse(body) {
        Ok(j) => j,
        Err(e) => {
            let mut a = blank();
            a.error = Some(format!("unparseable completion body: {}", e));
            return a;
        }
    };
    let message = j
        .get("choices")
        .and_then(|c| c.at(0))
        .and_then(|c| c.get("message"));
    let mut text: Option<(String, String)> = None; // (source_field, text)
    if let Some(m) = message {
        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
        if !content.trim().is_empty() {
            text = Some(("content".to_string(), content.to_string()));
        } else {
            for f in fallback_fields {
                let v = m.get(f).and_then(|c| c.as_str()).unwrap_or("");
                if !v.trim().is_empty() {
                    text = Some((f.to_string(), v.to_string()));
                    break;
                }
            }
        }
    }
    let usage = j.get("usage");
    let served_model = j.get("model").and_then(|m| m.as_str()).map(|s| s.to_string());
    match text {
        Some((source, t)) => Answer {
            ok: true,
            text: Some(t),
            content_source: Some(source),
            prompt_tokens: usage.and_then(|u| u.get("prompt_tokens")).and_then(|v| v.as_u64()),
            completion_tokens: usage.and_then(|u| u.get("completion_tokens")).and_then(|v| v.as_u64()),
            total_tokens: usage.and_then(|u| u.get("total_tokens")).and_then(|v| v.as_u64()),
            served_model,
            error: None,
        },
        None => {
            let mut a = blank();
            a.prompt_tokens = usage.and_then(|u| u.get("prompt_tokens")).and_then(|v| v.as_u64());
            a.served_model = served_model;
            a.error = Some("empty completion content (fail-closed)".to_string());
            a
        }
    }
}

/// Content fallback fields per provider id.
pub fn fallback_fields(provider_id: &str) -> &'static [&'static str] {
    match provider_id {
        "deepseek" => &["reasoning_content"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_known_providers() {
        let g = spec("groq", None).unwrap();
        assert_eq!(g.url, "https://api.groq.com/openai/v1/chat/completions");
        assert_eq!(g.model, "qwen/qwen3.8-27b");
        assert!(g.browser_ua);
        let d = spec("deepseek", Some("deepseek-v4-pro")).unwrap();
        assert_eq!(d.model, "deepseek-v4-pro");
        assert!(!d.browser_ua);
        let r = spec("ai-router", None).unwrap();
        assert_eq!(r.model, "openrouter/free");
        assert!(spec("nope", None).is_err());
    }

    #[test]
    fn request_body_shape() {
        let s = spec("groq", None).unwrap();
        let b = request_body(&s, Some("sys"), "hello \"world\"\nline2", 400, 0.2);
        let j = json::parse(&b).unwrap();
        assert_eq!(j.get("model").and_then(|v| v.as_str()), Some("qwen/qwen3.8-27b"));
        assert_eq!(j.get("stream"), Some(&Json::Bool(false)));
        assert_eq!(j.get("max_tokens").and_then(|v| v.as_u64()), Some(400));
        let msgs = j.get("messages").unwrap();
        assert_eq!(msgs.at(0).and_then(|m| m.get("role")).and_then(|v| v.as_str()), Some("system"));
        assert_eq!(msgs.at(1).and_then(|m| m.get("content")).and_then(|v| v.as_str()), Some("hello \"world\"\nline2"));
        // no system variant
        let b2 = request_body(&s, None, "p", 10, 0.0);
        let j2 = json::parse(&b2).unwrap();
        assert_eq!(j2.get("messages").and_then(|m| m.at(0)).and_then(|m| m.get("role")).and_then(|v| v.as_str()), Some("user"));
    }

    #[test]
    fn parse_answer_happy_path() {
        let body = r#"{"id":"x","model":"qwen/qwen3.8-27b","choices":[{"message":{"role":"assistant","content":"VERDICT: yes"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#;
        let a = parse_answer(200, body, &[]);
        assert!(a.ok);
        assert_eq!(a.text.as_deref(), Some("VERDICT: yes"));
        assert_eq!(a.content_source.as_deref(), Some("content"));
        assert_eq!(a.completion_tokens, Some(5));
        assert_eq!(a.served_model.as_deref(), Some("qwen/qwen3.8-27b"));
    }

    #[test]
    fn parse_answer_http_error() {
        let a = parse_answer(429, "rate limited", &[]);
        assert!(!a.ok);
        assert!(a.error.as_deref().unwrap().contains("429"));
    }

    #[test]
    fn parse_answer_empty_fail_closed() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"   "}}],"usage":{}}"#;
        let a = parse_answer(200, body, &[]);
        assert!(!a.ok, "empty content must fail closed");
        assert!(a.error.as_deref().unwrap().contains("empty"));
    }

    #[test]
    fn parse_answer_missing_choices() {
        let a = parse_answer(200, r#"{"nope":1}"#, &[]);
        assert!(!a.ok);
    }

    #[test]
    fn parse_answer_deepseek_reasoning_fallback() {
        // DeepSeek's known reasoning-only empty: content blank, reasoning_content set.
        let body = r#"{"model":"deepseek-flash","choices":[{"message":{"role":"assistant","content":"","reasoning_content":"VERDICT: hold the price"}}],"usage":{}}"#;
        let a = parse_answer(200, body, fallback_fields("deepseek"));
        assert!(a.ok, "fallback should recover the reasoning text");
        assert_eq!(a.text.as_deref(), Some("VERDICT: hold the price"));
        assert_eq!(a.content_source.as_deref(), Some("reasoning_content"));
        // No fallback configured -> still fail-closed.
        let b = parse_answer(200, body, &[]);
        assert!(!b.ok);
    }

    #[test]
    fn fallback_fields_per_provider() {
        assert_eq!(fallback_fields("deepseek"), &["reasoning_content"]);
        assert!(fallback_fields("groq").is_empty());
        assert!(fallback_fields("ai-router").is_empty());
    }

    #[test]
    fn shellexpand_absolute_passthrough() {
        // ~/ expansion depends on the live HOME env; absolute paths pass through.
        assert_eq!(shellexpand("/abs/path"), "/abs/path");
        assert_eq!(shellexpand("relative"), "relative");
    }
}
