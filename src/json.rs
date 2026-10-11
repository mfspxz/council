//! Minimal JSON parser + writer, std-only.
//!
//! Sufficient for OpenAI-style chat-completion payloads and council
//! receipts. No float-formatting surprises: numbers render via shortest
//! round-trip representation.

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(pairs) = self {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    pub fn at(&self, idx: usize) -> Option<&Json> {
        if let Json::Arr(items) = self {
            items.get(idx)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let Json::Num(n) = self {
            if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 {
                return Some(*n as u64);
            }
        }
        None
    }

    /// Render compactly (no whitespace).
    pub fn render(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out);
        out
    }

    fn write_into(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.is_finite() && n.abs() < 1e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{}", n));
                }
            }
            Json::Str(s) => {
                out.push('"');
                escape_into(out, s);
                out.push('"');
            }
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    v.write_into(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    out.push('"');
                    escape_into(out, k);
                    out.push_str("\":");
                    v.write_into(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn escape_into(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            _ => out.push(c),
        }
    }
}

pub fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

pub fn arr(items: Vec<Json>) -> Json {
    Json::Arr(items)
}

pub fn strj(s: &str) -> Json {
    Json::Str(s.to_string())
}

pub fn parse(s: &str) -> Result<Json, String> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing bytes at offset {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at offset {}", c as char, self.i))
        }
    }
    fn lit(&mut self, s: &str) -> Result<(), String> {
        if self.b.len() >= self.i + s.len() && &self.b[self.i..self.i + s.len()] == s.as_bytes() {
            self.i += s.len();
            Ok(())
        } else {
            Err(format!("bad literal at offset {}", self.i))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => { self.lit("true")?; Ok(Json::Bool(true)) }
            Some(b'f') => { self.lit("false")?; Ok(Json::Bool(false)) }
            Some(b'n') => { self.lit("null")?; Ok(Json::Null) }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("unexpected char at offset {}", self.i)),
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut v = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(v));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            self.expect(b':')?;
            let val = self.value()?;
            v.push((k, val));
            self.ws();
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b'}') => { self.i += 1; break; }
                _ => return Err(format!("bad object at offset {}", self.i)),
            }
        }
        Ok(Json::Obj(v))
    }

    fn array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut v = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(v));
        }
        loop {
            let val = self.value()?;
            v.push(val);
            self.ws();
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b']') => { self.i += 1; break; }
                _ => return Err(format!("bad array at offset {}", self.i)),
            }
        }
        Ok(Json::Arr(v))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".to_string());
        }
        let mut cp: u32 = 0;
        for j in 0..4 {
            let d = self.b[self.i + j];
            let v = match d {
                b'0'..=b'9' => (d - b'0') as u32,
                b'a'..=b'f' => (d - b'a' + 10) as u32,
                b'A'..=b'F' => (d - b'A' + 10) as u32,
                _ => return Err(format!("bad hex digit at offset {}", self.i + j)),
            };
            cp = cp * 16 + v;
        }
        self.i += 4;
        Ok(cp)
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = self.peek().ok_or_else(|| "unterminated string".to_string())?;
            match c {
                b'"' => {
                    self.i += 1;
                    break;
                }
                b'\\' => {
                    self.i += 1;
                    let e = self.peek().ok_or_else(|| "bad escape".to_string())?;
                    match e {
                        b'"' => { out.push('"'); self.i += 1; }
                        b'\\' => { out.push('\\'); self.i += 1; }
                        b'/' => { out.push('/'); self.i += 1; }
                        b'b' => { out.push('\x08'); self.i += 1; }
                        b'f' => { out.push('\x0c'); self.i += 1; }
                        b'n' => { out.push('\n'); self.i += 1; }
                        b'r' => { out.push('\r'); self.i += 1; }
                        b't' => { out.push('\t'); self.i += 1; }
                        b'u' => {
                            self.i += 1;
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) {
                                // surrogate pair: expect \uXXXX immediately
                                if self.peek() == Some(b'\\') {
                                    self.i += 1;
                                    if self.peek() == Some(b'u') {
                                        self.i += 1;
                                        let lo = self.hex4()?;
                                        if !(0xDC00..0xE000).contains(&lo) {
                                            return Err("bad low surrogate".to_string());
                                        }
                                        let full = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                        out.push(char::from_u32(full).ok_or_else(|| "bad surrogate pair".to_string())?);
                                    } else {
                                        return Err("lone high surrogate".to_string());
                                    }
                                } else {
                                    return Err("lone high surrogate".to_string());
                                }
                            } else {
                                out.push(char::from_u32(hi).ok_or_else(|| "bad unicode escape".to_string())?);
                            }
                        }
                        _ => return Err(format!("bad escape \\{} at offset {}", e as char, self.i)),
                    }
                }
                _ => {
                    let rest = &self.b[self.i..];
                    let s = std::str::from_utf8(rest).map_err(|_| "bad utf8".to_string())?;
                    let ch = s.chars().next().ok_or_else(|| "unterminated string".to_string())?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
        Ok(out)
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let tok = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number".to_string())?;
        tok.parse::<f64>()
            .map(Json::Num)
            .map_err(|_| format!("bad number '{}'", tok))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_object_and_accessors() {
        let j = parse(r#"{"a":1,"b":"x","c":null,"d":[true,false]}"#).unwrap();
        assert_eq!(j.get("a").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(j.get("b").and_then(|v| v.as_str()), Some("x"));
        assert_eq!(j.get("c"), Some(&Json::Null));
        assert_eq!(j.get("d").and_then(|v| v.at(0)), Some(&Json::Bool(true)));
        assert_eq!(j.get("missing"), None);
    }

    #[test]
    fn parse_escapes_and_unicode() {
        let j = parse(r#"{"s":"a\nb\t\"q\"\\/\u00e9\ud83d\ude00"}"#).unwrap();
        assert_eq!(j.get("s").and_then(|v| v.as_str()), Some("a\nb\t\"q\"\\/é😀"));
    }

    #[test]
    fn parse_nested_and_numbers() {
        let j = parse(r#"[{"x":-1.5e3},{"y":0.25}]"#).unwrap();
        assert_eq!(j.at(0).and_then(|v| v.get("x")), Some(&Json::Num(-1500.0)));
        assert_eq!(j.at(1).and_then(|v| v.get("y")), Some(&Json::Num(0.25)));
    }

    #[test]
    fn parse_empty_containers() {
        assert_eq!(parse("{}").unwrap(), Json::Obj(vec![]));
        assert_eq!(parse("[]").unwrap(), Json::Arr(vec![]));
        assert_eq!(parse("  [ ] ").unwrap(), Json::Arr(vec![]));
    }

    #[test]
    fn parse_rejects_trailing_and_bad() {
        assert!(parse("{} x").is_err());
        assert!(parse("{bad}").is_err());
        assert!(parse("{\"a\":}").is_err());
        assert!(parse("\"unterminated").is_err());
        assert!(parse("\"\\q\"").is_err());
    }

    #[test]
    fn render_roundtrip() {
        let s = r#"{"a":1,"b":"x\ny","c":[1,2.5,true,null],"d":{}}"#;
        let j = parse(s).unwrap();
        let r = j.render();
        assert_eq!(parse(&r).unwrap(), j);
    }

    #[test]
    fn render_controls_escaped() {
        let j = Json::Str("a\x01b".to_string());
        assert_eq!(j.render(), "\"a\\u0001b\"");
    }
}
