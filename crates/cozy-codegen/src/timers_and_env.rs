//! `xs-254` static CI guard: every production Rust env access and bounded timer/deadline
//! must be registered in `env.txt` or `timers.txt` at the repository root with a category
//! and justification, and `std::env::set_var` is forbidden outside tests.
//!
//! Design: `tracker/design/liveness.md` §8, `tracker/design/env-and-config.md`, `xs-254`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

const ENV_FUNCTIONS: &[&str] = &["var", "var_os", "vars", "vars_os", "set_var", "remove_var"];
const FORBIDDEN_ENV_FUNCTIONS: &[&str] = &["set_var"];
const ENV_CATEGORIES_SORTED: &[&str] = &["build", "config", "handoff", "secret", "standard"];

const TOKIO_TIME_FUNCTIONS: &[&str] = &["timeout", "timeout_at", "sleep_until"];
const TIMEOUT_METHODS: &[&str] = &[
    "recv_timeout",
    "wait_timeout",
    "wait_timeout_while",
    "wait_timeout_ms",
    "try_wait_timeout",
    "read_timeout",
    "write_timeout",
    "connect_timeout",
    "set_read_timeout",
    "set_write_timeout",
    "busy_timeout",
    "http2_keep_alive_timeout",
    "timeout",
];
const TIMER_BASE_CATEGORIES: &[&str] = &["a", "b", "c", "d", "e", "n"];
const TODO_PREFIXES: &[&str] = &["cl", "xs", "cr", "se", "tfs", "th", "var", "h3a"];

const SKIP_DIRS: &[&str] = &["tests", "benches", "examples", "target", "vendor", ".git"];
const MULTI_PUNCT: &[&str] = &[
    "::", "->", "=>", "<=", ">=", "==", "!=", "..=", "..", "&&", "||",
];
const CMP_OPS: &[&str] = &["<", "<=", ">", ">="];
const QUICK_TRIGGERS: &[&str] = &[
    "env",
    "timeout",
    "sleep_until",
    "elapsed",
    "Instant",
    "SystemTime",
];

const NUM_TYPE_SUFFIXES: &[&str] = &[
    "u128", "u64", "u32", "u16", "u8", "usize", "i128", "i64", "i32", "i16", "i8", "isize", "f64",
    "f32",
];

const ENV_HEADER: &[&str] = &[
    "# xs-254 environment access allowlist (tracker/design/liveness.md §8, tracker/design/env-and-config.md).",
    "# Checked by cargo run -p cozy-codegen --bin check-timers-and-env -- --check in .github/workflows/ci.yaml.",
    "# Categories: secret | config | standard | handoff | build. `std::env::set_var` is forbidden outside tests.",
    "# Format: file | item | what | value | category | reason",
];

const TIMERS_HEADER: &[&str] = &[
    "# xs-254 bounded wait / timeout / deadline allowlist (tracker/design/liveness.md §4 & §8).",
    "# Checked by cargo run -p cozy-codegen --bin check-timers-and-env -- --check in .github/workflows/ci.yaml.",
    "# Categories: a (single-call silence) | b (caller/user lifetime) | c (heartbeat lease) | d (owner ruling) | e (after evidence) | n (non-ending) | todo <issue>.",
    "# Format: file | item | what | value | category | reason",
];

/// Lexical category of a Rust source token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Ident,
    Str,
    Char,
    Num,
    Punct,
}

/// One token emitted by [`tokenize_rust`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub line: usize,
}

/// Classification of a detected production site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SiteKind {
    Env,
    Timer,
}

impl SiteKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Timer => "timer",
        }
    }
}

/// A detected production Rust environment access or bounded timer/deadline site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    pub kind: SiteKind,
    pub file: String,
    pub item: String,
    pub what: String,
    pub value: String,
    pub line: usize,
    pub forbidden: bool,
}

impl Site {
    /// Stable allowlist identity `(file, item, what)` (independent of line numbers).
    pub fn key(&self) -> (String, String, String) {
        (self.file.clone(), self.item.clone(), self.what.clone())
    }
}

/// One parsed entry from `env.txt` or `timers.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllowEntry {
    pub file: String,
    pub item: String,
    pub what: String,
    pub value: String,
    pub category: String,
    pub reason: String,
}

impl AllowEntry {
    /// Stable allowlist identity `(file, item, what)`.
    pub fn key(&self) -> (String, String, String) {
        (self.file.clone(), self.item.clone(), self.what.clone())
    }

    /// Format this entry in canonical 6-column `|`-delimited form.
    pub fn format_line(&self) -> String {
        format!(
            "{} | {} | {} | {} | {} | {}",
            self.file, self.item, self.what, self.value, self.category, self.reason
        )
    }
}

/// Result of running [`check_repo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckReport {
    pub errors: Vec<String>,
    pub env_count: usize,
    pub timer_count: usize,
}

/// Parsed CLI options for `check-timers-and-env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliArgs {
    pub write: bool,
    pub help: bool,
    pub root: PathBuf,
}

fn duration_constructor_unit(name: &str) -> Option<&'static str> {
    match name {
        "from_secs" | "from_secs_f32" | "from_secs_f64" => Some("s"),
        "from_millis" => Some("ms"),
        "from_micros" => Some("us"),
        "from_nanos" => Some("ns"),
        _ => None,
    }
}

fn is_valid_todo_category(category: &str) -> bool {
    let Some(after_todo) = category.strip_prefix("todo") else {
        return false;
    };
    let trimmed = after_todo.trim_start();
    // Require at least one whitespace character between `todo` and the issue ID.
    if trimmed.len() == after_todo.len() {
        return false;
    }
    let Some((prefix, suffix)) = trimmed.split_once('-') else {
        return false;
    };
    if !TODO_PREFIXES.contains(&prefix) || suffix.is_empty() {
        return false;
    }
    let bytes = suffix.as_bytes();
    let digits = if bytes[bytes.len() - 1].is_ascii_lowercase() {
        &bytes[..bytes.len() - 1]
    } else {
        bytes
    };
    !digits.is_empty() && digits.iter().all(u8::is_ascii_digit)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn match_raw_str(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    let n = bytes.len();
    let r_pos = if bytes[pos] == b'r' {
        pos
    } else if (bytes[pos] == b'b' || bytes[pos] == b'c') && pos + 1 < n && bytes[pos + 1] == b'r' {
        pos + 1
    } else {
        return None;
    };
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < n && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < n && bytes[j] == b'"' {
        Some((hashes, j + 1))
    } else {
        None
    }
}

fn match_normal_str(source: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    let open_q = if bytes[pos] == b'"' {
        pos
    } else if (bytes[pos] == b'b' || bytes[pos] == b'c') && pos + 1 < n && bytes[pos + 1] == b'"' {
        pos + 1
    } else {
        return None;
    };
    let mut j = open_q + 1;
    while j < n {
        if bytes[j] == b'\\' {
            j += 1;
            let ch = source[j..].chars().next()?;
            j += ch.len_utf8();
        } else if bytes[j] == b'"' {
            return Some(j + 1);
        } else {
            j += 1;
        }
    }
    None
}

fn match_char_lit(source: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    let open_q = if bytes[pos] == b'\'' {
        pos
    } else if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'\'' {
        pos + 1
    } else {
        return None;
    };
    let j = open_q + 1;
    if j >= n {
        return None;
    }
    let close_q = if bytes[j] == b'\\' {
        if j + 2 < n && bytes[j + 1] == b'u' && bytes[j + 2] == b'{' {
            let mut k = j + 3;
            let start_k = k;
            while k < n && (bytes[k].is_ascii_hexdigit() || bytes[k] == b'_') {
                k += 1;
            }
            if k > start_k && k < n && bytes[k] == b'}' {
                k + 1
            } else {
                return None;
            }
        } else if j + 3 < n
            && bytes[j + 1] == b'x'
            && bytes[j + 2].is_ascii_hexdigit()
            && bytes[j + 3].is_ascii_hexdigit()
        {
            j + 4
        } else {
            let ch = source[j + 1..].chars().next()?;
            if ch == '\n' {
                return None;
            }
            j + 1 + ch.len_utf8()
        }
    } else {
        let ch = source[j..].chars().next()?;
        if ch == '\'' || ch == '\\' || ch == '\n' {
            return None;
        }
        j + ch.len_utf8()
    };
    if close_q < n && bytes[close_q] == b'\'' {
        Some(close_q + 1)
    } else {
        None
    }
}

/// Lex Rust source into tokens, discarding comments and whitespace.
pub fn tokenize_rust(source: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    let mut line = 1usize;

    while pos < n {
        let b = bytes[pos];

        // 1. Whitespace: `[ \t\r\n]+`
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            while pos < n && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
                if bytes[pos] == b'\n' {
                    line += 1;
                }
                pos += 1;
            }
            continue;
        }

        // 2. Line comment: `//[^\n]*`
        if b == b'/' && pos + 1 < n && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < n && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        // 3. Nested block comment: `/* ... */`
        if b == b'/' && pos + 1 < n && bytes[pos + 1] == b'*' {
            let mut depth = 1usize;
            let mut j = pos + 2;
            while j < n && depth > 0 {
                if bytes[j] == b'\n' {
                    line += 1;
                    j += 1;
                } else if bytes[j] == b'/' && j + 1 < n && bytes[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                } else if bytes[j] == b'*' && j + 1 < n && bytes[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            pos = j;
            continue;
        }

        // 4. Raw string literal: `(?:b|c)?r(#*)"..."\1`
        if let Some((hashes, open_end)) = match_raw_str(bytes, pos) {
            let start_line = line;
            let mut closing = String::with_capacity(1 + hashes);
            closing.push('"');
            for _ in 0..hashes {
                closing.push('#');
            }
            let (raw_text, end_pos) = match source[open_end..].find(&closing) {
                Some(rel_idx) => {
                    let end = open_end + rel_idx + closing.len();
                    (&source[pos..end], end)
                }
                None => (&source[pos..], n),
            };
            line += raw_text.bytes().filter(|&ch| ch == b'\n').count();
            tokens.push(Token {
                kind: TokenKind::Str,
                text: raw_text.to_owned(),
                line: start_line,
            });
            pos = end_pos;
            continue;
        }

        // 5. Normal / byte / C string literal: `(?:b|c)?"(?:\\[\s\S]|[^"\\])*"`
        if let Some(end_pos) = match_normal_str(source, bytes, pos) {
            let text = &source[pos..end_pos];
            tokens.push(Token {
                kind: TokenKind::Str,
                text: text.to_owned(),
                line,
            });
            line += text.bytes().filter(|&ch| ch == b'\n').count();
            pos = end_pos;
            continue;
        }

        // 6. Char / byte-char literal: `b?'(?:\\u\{[0-9a-fA-F_]+\}|\\x[0-9a-fA-F]{2}|\\.|[^'\\\n])'`
        if let Some(end_pos) = match_char_lit(source, bytes, pos) {
            tokens.push(Token {
                kind: TokenKind::Char,
                text: source[pos..end_pos].to_owned(),
                line,
            });
            pos = end_pos;
            continue;
        }

        // 7. Identifier: `r#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*`
        if b == b'r' && pos + 2 < n && bytes[pos + 1] == b'#' && is_ident_start(bytes[pos + 2]) {
            let mut j = pos + 3;
            while j < n && is_ident_continue(bytes[j]) {
                j += 1;
            }
            tokens.push(Token {
                kind: TokenKind::Ident,
                text: source[pos..j].to_owned(),
                line,
            });
            pos = j;
            continue;
        }
        if is_ident_start(b) {
            let mut j = pos + 1;
            while j < n && is_ident_continue(bytes[j]) {
                j += 1;
            }
            tokens.push(Token {
                kind: TokenKind::Ident,
                text: source[pos..j].to_owned(),
                line,
            });
            pos = j;
            continue;
        }

        // 8. Numeric literal: `[0-9][0-9_A-Za-z]*(?:\.[0-9][0-9_A-Za-z]*)?`
        if b.is_ascii_digit() {
            let mut j = pos + 1;
            while j < n && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j + 1 < n && bytes[j] == b'.' && bytes[j + 1].is_ascii_digit() {
                j += 2;
                while j < n && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
            }
            tokens.push(Token {
                kind: TokenKind::Num,
                text: source[pos..j].to_owned(),
                line,
            });
            pos = j;
            continue;
        }

        // 9. Punctuation: multi-char operators or single char.
        let rest = &source[pos..];
        if let Some(&mp) = MULTI_PUNCT.iter().find(|&&mp| rest.starts_with(mp)) {
            tokens.push(Token {
                kind: TokenKind::Punct,
                text: mp.to_owned(),
                line,
            });
            pos += mp.len();
            continue;
        }
        if let Some(ch) = rest.chars().next() {
            tokens.push(Token {
                kind: TokenKind::Punct,
                text: ch.to_string(),
                line,
            });
            pos += ch.len_utf8();
        } else {
            break;
        }
    }

    tokens
}

fn find_matching(tokens: &[Token], open_idx: usize, open_ch: &str, close_ch: &str) -> usize {
    let mut depth: isize = 0;
    for (idx, t) in tokens.iter().enumerate().skip(open_idx) {
        if t.kind == TokenKind::Punct {
            if t.text == open_ch {
                depth += 1;
            } else if t.text == close_ch {
                depth -= 1;
                if depth == 0 {
                    return idx;
                }
            }
        }
    }
    tokens.len().saturating_sub(1)
}

fn is_cfg_test_attr(attr_tokens: &[Token]) -> bool {
    if attr_tokens.len() < 4 {
        return false;
    }
    if attr_tokens[0].kind != TokenKind::Ident || attr_tokens[0].text != "cfg" {
        return false;
    }
    if attr_tokens[1].kind != TokenKind::Punct || attr_tokens[1].text != "(" {
        return false;
    }
    let inner = &attr_tokens[2..attr_tokens.len() - 1];
    if inner.len() == 1 && inner[0].kind == TokenKind::Ident && inner[0].text == "test" {
        return true;
    }
    if inner.len() >= 4
        && inner[0].kind == TokenKind::Ident
        && inner[0].text == "all"
        && inner[1].kind == TokenKind::Punct
        && inner[1].text == "("
    {
        let mut depth: isize = 0;
        for tok in &inner[2..inner.len() - 1] {
            if tok.kind == TokenKind::Punct && tok.text == "(" {
                depth += 1;
            } else if tok.kind == TokenKind::Punct && tok.text == ")" {
                depth -= 1;
            } else if depth == 0 && tok.kind == TokenKind::Ident && tok.text == "test" {
                return true;
            }
        }
    }
    false
}

/// Remove any item or block gated by `#[cfg(test)]` (or `#![cfg(test)]` for the whole file).
pub fn strip_cfg_test(tokens: &[Token]) -> Vec<Token> {
    let n = tokens.len();

    // Check file-level inner `#![cfg(test)]`.
    let mut i = 0usize;
    while i + 3 < n && tokens[i].text == "#" && tokens[i + 1].text == "!" && tokens[i + 2].text == "["
    {
        let close = find_matching(tokens, i + 2, "[", "]");
        if is_cfg_test_attr(tokens.get(i + 3..close).unwrap_or(&[])) {
            return Vec::new();
        }
        i = close + 1;
    }

    let mut out = Vec::with_capacity(n);
    i = 0;
    while i < n {
        if tokens[i].kind == TokenKind::Punct
            && tokens[i].text == "#"
            && i + 1 < n
            && tokens[i + 1].text == "["
        {
            let close = find_matching(tokens, i + 1, "[", "]");
            if is_cfg_test_attr(tokens.get(i + 2..close).unwrap_or(&[])) {
                // Skip any stacked outer attributes attached to the same item.
                let mut j = close + 1;
                while j + 1 < n && tokens[j].text == "#" && tokens[j + 1].text == "[" {
                    j = find_matching(tokens, j + 1, "[", "]") + 1;
                }
                i = skip_rust_item(tokens, j);
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

fn skip_rust_item(tokens: &[Token], start: usize) -> usize {
    let n = tokens.len();
    if start >= n {
        return n;
    }

    // Detect whether this item terminates strictly at `;` (e.g. `const`, `static`, `let`, `use`, `type`).
    let mut stmt_until_semi = false;
    let mut probe = start;
    while probe < n
        && tokens[probe].kind == TokenKind::Ident
        && matches!(
            tokens[probe].text.as_str(),
            "pub" | "unsafe" | "async" | "default"
        )
    {
        probe += 1;
        if probe < n && tokens[probe].text == "(" {
            probe = find_matching(tokens, probe, "(", ")") + 1;
        }
    }
    if probe < n
        && tokens[probe].kind == TokenKind::Ident
        && matches!(
            tokens[probe].text.as_str(),
            "const" | "static" | "let" | "use" | "type"
        )
    {
        // Note `const fn` has a `{ ... }` body, not a trailing `;`.
        if !(tokens[probe].text == "const" && probe + 1 < n && tokens[probe + 1].text == "fn") {
            stmt_until_semi = true;
        }
    }

    // A field, parameter, variant or match arm ends at its comma. Whatever it is, it ends before the bracket that closes what it's in.
    let until_comma = !stmt_until_semi
        && probe + 1 < n
        && tokens[probe].kind == TokenKind::Ident
        && matches!(tokens[probe + 1].text.as_str(), ":" | "," | "::" | "(" | "{" | "|" | "=>");

    let mut i = start;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    while i < n {
        let tok = &tokens[i];
        if tok.kind == TokenKind::Punct {
            match tok.text.as_str() {
                "," if until_comma && paren_depth == 0 && bracket_depth == 0 => return i + 1,
                ")" | "]" | "}" if paren_depth == 0 && bracket_depth == 0 => return i,
                "(" => paren_depth += 1,
                ")" => paren_depth = paren_depth.saturating_sub(1),
                "[" => bracket_depth += 1,
                "]" => bracket_depth = bracket_depth.saturating_sub(1),
                "{" if paren_depth == 0 && bracket_depth == 0 => {
                    let end_brace = find_matching(tokens, i, "{", "}");
                    let goes_on = tokens.get(end_brace + 1).is_some_and(|t| matches!(t.text.as_str(), "," | "=>"));
                    if stmt_until_semi || goes_on {
                        i = end_brace + 1;
                        continue;
                    }
                    return end_brace + 1;
                }
                ";" if paren_depth == 0 && bracket_depth == 0 => {
                    return i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    n
}

fn parse_imports(tokens: &[Token]) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let mut env_aliases = BTreeMap::new();
    let mut time_aliases = BTreeMap::new();
    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        if tokens[i].kind == TokenKind::Ident && tokens[i].text == "use" {
            let mut semi = i + 1;
            while semi < n && !(tokens[semi].kind == TokenKind::Punct && tokens[semi].text == ";") {
                semi += 1;
            }
            let stmt = tokens.get(i + 1..semi).unwrap_or(&[]);
            extract_use_tree(stmt, &[], &mut env_aliases, &mut time_aliases);
            i = semi + 1;
            continue;
        }
        i += 1;
    }
    (env_aliases, time_aliases)
}

fn extract_use_tree(
    tokens: &[Token],
    prefix: &[String],
    env_aliases: &mut BTreeMap<String, String>,
    time_aliases: &mut BTreeMap<String, String>,
) {
    if tokens.is_empty() {
        return;
    }
    // Split on top-level commas first.
    let mut parts: Vec<&[Token]> = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind == TokenKind::Punct && tok.text == "{" {
            depth += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == "}" {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && tok.kind == TokenKind::Punct && tok.text == "," {
            if idx > start {
                parts.push(&tokens[start..idx]);
            }
            start = idx + 1;
        }
    }
    if start < tokens.len() {
        parts.push(&tokens[start..]);
    }
    if parts.len() > 1 {
        for part in parts {
            extract_use_tree(part, prefix, env_aliases, time_aliases);
        }
        return;
    }

    let mut path: Vec<String> = prefix.to_vec();
    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let tok = &tokens[i];
        if tok.kind == TokenKind::Punct && tok.text == "::" {
            i += 1;
            continue;
        }
        if tok.kind == TokenKind::Punct && tok.text == "{" {
            let close = find_matching(tokens, i, "{", "}");
            let inner = tokens.get(i + 1..close).unwrap_or(&[]);
            extract_use_tree(inner, &path, env_aliases, time_aliases);
            return;
        }
        if tok.kind == TokenKind::Ident
            && tok.text == "as"
            && i + 1 < n
            && tokens[i + 1].kind == TokenKind::Ident
        {
            record_import(&path, &tokens[i + 1].text, env_aliases, time_aliases);
            return;
        }
        if tok.kind == TokenKind::Ident {
            path.push(tok.text.clone());
        } else if tok.kind == TokenKind::Punct && tok.text == "*" {
            path.push("*".to_owned());
        }
        i += 1;
    }
    if let Some(last) = path.last() {
        record_import(&path, last, env_aliases, time_aliases);
    }
}

fn record_import(
    path: &[String],
    alias: &str,
    env_aliases: &mut BTreeMap<String, String>,
    time_aliases: &mut BTreeMap<String, String>,
) {
    if path.is_empty() || alias == "_" || alias == "*" {
        return;
    }
    let last = path[path.len() - 1].as_str();
    if last == "self" {
        return;
    }
    // Normalize `std::env::<fn>` or `env::<fn>`
    if path.len() >= 2 && path[path.len() - 2] == "env" && ENV_FUNCTIONS.contains(&last) {
        env_aliases.insert(alias.to_owned(), last.to_owned());
    }
    // Normalize `tokio::time::<fn>`
    if path.len() >= 3
        && path[path.len() - 3] == "tokio"
        && path[path.len() - 2] == "time"
        && TOKIO_TIME_FUNCTIONS.contains(&last)
    {
        time_aliases.insert(alias.to_owned(), last.to_owned());
    }
}

fn unquote_rust_str(mut text: &str) -> String {
    if text.starts_with("b\"") || text.starts_with("c\"") {
        text = &text[1..];
    }
    if text.starts_with("br") || text.starts_with("cr") {
        text = &text[1..];
    }
    if text.starts_with('r')
        && let (Some(first_q), Some(last_q)) = (text.find('"'), text.rfind('"'))
        && last_q > first_q
    {
        return text[first_q + 1..last_q].to_owned();
    }
    if text.len() >= 2 && text.starts_with('"') && text.ends_with('"') {
        return text[1..text.len() - 1].to_owned();
    }
    text.to_owned()
}

fn split_top_level_args(tokens: &[Token]) -> Vec<&[Token]> {
    let mut args = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind == TokenKind::Punct {
            match tok.text.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                "," if depth == 0 => {
                    args.push(&tokens[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    if start < tokens.len() {
        args.push(&tokens[start..]);
    }
    args
}

fn eval_simple_num(tokens: &[Token]) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    if tokens.len() == 1 && tokens[0].kind == TokenKind::Num {
        let mut s = tokens[0].text.as_str();
        for suffix in NUM_TYPE_SUFFIXES {
            if let Some(stripped) = s.strip_suffix(suffix) {
                s = stripped;
                break;
            }
        }
        return Some(s.replace('_', ""));
    }
    if tokens.len() == 3
        && tokens[0].kind == TokenKind::Num
        && tokens[1].kind == TokenKind::Punct
        && tokens[1].text == "*"
        && tokens[2].kind == TokenKind::Num
    {
        let a = eval_simple_num(&tokens[0..1])?;
        let b = eval_simple_num(&tokens[2..3])?;
        if !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|ch| ch.is_ascii_digit())
            && b.bytes().all(|ch| ch.is_ascii_digit())
        {
            let av: u128 = a.parse().ok()?;
            let bv: u128 = b.parse().ok()?;
            return av.checked_mul(bv).map(|prod| prod.to_string());
        }
    }
    None
}

fn format_duration_expr(mut expr: &[Token]) -> String {
    if expr.is_empty() {
        return "dyn".to_owned();
    }
    // Unwrap `Some(...)`
    if expr.len() >= 4
        && expr[0].kind == TokenKind::Ident
        && expr[0].text == "Some"
        && expr[1].text == "("
        && expr[expr.len() - 1].text == ")"
    {
        expr = &expr[2..expr.len() - 1];
    }
    if expr.is_empty() {
        return "dyn".to_owned();
    }
    // Single identifier (usually a constant like `STALL` or `PROBE_TIMEOUT`)
    if expr.len() == 1 && expr[0].kind == TokenKind::Ident {
        return expr[0].text.clone();
    }
    // Path to a constant like `platform::contain::STALL`
    if expr.iter().enumerate().all(|(idx, tok)| {
        (idx % 2 == 0 && tok.kind == TokenKind::Ident) || (idx % 2 == 1 && tok.text == "::")
    }) {
        return expr[expr.len() - 1].text.clone();
    }
    // `Duration::from_secs(N)` / `std::time::Duration::from_millis(N)`
    for idx in 0..expr.len().saturating_sub(3) {
        if expr[idx].kind == TokenKind::Ident
            && expr[idx].text == "Duration"
            && expr[idx + 1].text == "::"
            && expr[idx + 2].kind == TokenKind::Ident
            && expr[idx + 3].text == "("
            && let Some(unit) = duration_constructor_unit(&expr[idx + 2].text)
        {
            let close = find_matching(expr, idx + 3, "(", ")");
            let inner = expr.get(idx + 4..close).unwrap_or(&[]);
            if let Some(val) = eval_simple_num(inner) {
                return format!("{val}{unit}");
            }
            if inner.len() == 1 && inner[0].kind == TokenKind::Ident {
                return inner[0].text.clone();
            }
        }
    }
    // Single numeric literal (e.g. `wait_timeout_ms(500)`)
    if let Some(val) = eval_simple_num(expr) {
        return val;
    }
    "dyn".to_owned()
}

fn extract_impl_target(header: &[Token]) -> String {
    // Drop `where ...` clause at top-level.
    let mut trimmed: Vec<&Token> = Vec::with_capacity(header.len());
    let mut angle = 0usize;
    let mut paren = 0usize;
    for tok in header {
        if tok.kind == TokenKind::Punct && tok.text == "<" {
            angle += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ">" {
            angle = angle.saturating_sub(1);
        } else if tok.kind == TokenKind::Punct && tok.text == "(" {
            paren += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ")" {
            paren = paren.saturating_sub(1);
        } else if angle == 0 && paren == 0 && tok.kind == TokenKind::Ident && tok.text == "where" {
            break;
        }
        trimmed.push(tok);
    }

    // If `impl ... for Type`, keep only what comes after top-level `for`.
    angle = 0;
    paren = 0;
    let mut for_idx: Option<usize> = None;
    for (idx, tok) in trimmed.iter().enumerate() {
        if tok.kind == TokenKind::Punct && tok.text == "<" {
            angle += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ">" {
            angle = angle.saturating_sub(1);
        } else if tok.kind == TokenKind::Punct && tok.text == "(" {
            paren += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ")" {
            paren = paren.saturating_sub(1);
        } else if angle == 0 && paren == 0 && tok.kind == TokenKind::Ident && tok.text == "for" {
            for_idx = Some(idx);
        }
    }
    let slice = match for_idx {
        Some(idx) => &trimmed[idx + 1..],
        None => &trimmed[..],
    };

    // Pick the last top-level identifier (outside `<...>`).
    angle = 0;
    paren = 0;
    let mut last_ident = String::new();
    for tok in slice {
        if tok.kind == TokenKind::Punct && tok.text == "<" {
            angle += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ">" {
            angle = angle.saturating_sub(1);
        } else if tok.kind == TokenKind::Punct && tok.text == "(" {
            paren += 1;
        } else if tok.kind == TokenKind::Punct && tok.text == ")" {
            paren = paren.saturating_sub(1);
        } else if angle == 0
            && paren == 0
            && tok.kind == TokenKind::Ident
            && !matches!(
                tok.text.as_str(),
                "impl" | "unsafe" | "const" | "dyn" | "mut"
            )
        {
            last_ident.clone_from(&tok.text);
        }
    }
    last_ident
}

fn format_current_item(scope_stack: &[String], active_const: &str) -> String {
    let mut parts: Vec<&str> = scope_stack
        .iter()
        .filter_map(|name| (!name.is_empty()).then_some(name.as_str()))
        .collect();
    if !active_const.is_empty() {
        parts.push(active_const);
    }
    if parts.is_empty() {
        "<module>".to_owned()
    } else {
        parts.join("::")
    }
}

/// Scan a single non-test Rust source file and return all env and timer sites.
pub fn scan_rust_file(rel_path: &str, source: &str) -> Vec<Site> {
    if !QUICK_TRIGGERS.iter().any(|trigger| source.contains(trigger)) {
        return Vec::new();
    }
    let raw_tokens = tokenize_rust(source);
    let tokens = strip_cfg_test(&raw_tokens);
    if tokens.is_empty() {
        return Vec::new();
    }

    let (env_aliases, time_aliases) = parse_imports(&tokens);
    let mut sites = Vec::new();

    // Brace scope stack: each `{` pushes the enclosing item name (or empty string for plain blocks).
    let mut scope_stack: Vec<String> = Vec::new();
    // Pending scope label waiting for its `{` at paren/bracket depth == 0.
    let mut pending_scope: Option<String> = None;
    // Statement-level const/static binding active until `;` at `const_depth`.
    let mut active_const = String::new();
    let mut const_depth: Option<usize> = None;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;

    let n = tokens.len();
    let mut i = 0usize;
    while i < n {
        let tok = &tokens[i];

        // Track parentheses/brackets so `;` inside `[u8; 32]` does not clear pending `fn`/`const` headers.
        if tok.kind == TokenKind::Punct {
            match tok.text.as_str() {
                "(" => paren_depth += 1,
                ")" => paren_depth = paren_depth.saturating_sub(1),
                "[" => bracket_depth += 1,
                "]" => bracket_depth = bracket_depth.saturating_sub(1),
                _ => {}
            }
        }

        // Track enclosing items for brace-delimited scopes.
        if paren_depth == 0 && bracket_depth == 0 && tok.kind == TokenKind::Ident {
            match tok.text.as_str() {
                "fn" | "mod" | "trait" if i + 1 < n && tokens[i + 1].kind == TokenKind::Ident => {
                    pending_scope = Some(tokens[i + 1].text.clone());
                }
                "impl" => {
                    // Only treat as an `impl` block header, not `impl Trait` in fn arg/return types.
                    let prev_text = if i > 0 {
                        tokens[i - 1].text.as_str()
                    } else {
                        ";"
                    };
                    if matches!(prev_text, ";" | "}" | "{" | "]" | "unsafe") {
                        let mut j = i + 1;
                        while j < n && !matches!(tokens[j].text.as_str(), "{" | ";") {
                            j += 1;
                        }
                        if j < n && tokens[j].text == "{" {
                            pending_scope =
                                Some(extract_impl_target(tokens.get(i + 1..j).unwrap_or(&[])));
                        }
                    }
                }
                "const" | "static" => {
                    let mut j = i + 1;
                    if tok.text == "static" && j < n && tokens[j].text == "mut" {
                        j += 1;
                    }
                    if j + 1 < n
                        && tokens[j].kind == TokenKind::Ident
                        && tokens[j].text != "fn"
                        && tokens[j + 1].text == ":"
                    {
                        active_const.clone_from(&tokens[j].text);
                        const_depth = Some(scope_stack.len());
                    }
                }
                _ => {}
            }
        }

        // Brace push/pop and statement reset.
        if tok.kind == TokenKind::Punct && tok.text == "{" {
            if paren_depth == 0 && bracket_depth == 0 {
                scope_stack.push(pending_scope.take().unwrap_or_default());
            } else {
                scope_stack.push(String::new());
            }
            i += 1;
            continue;
        }
        if tok.kind == TokenKind::Punct && tok.text == "}" {
            scope_stack.pop();
            if !active_const.is_empty()
                && const_depth.is_some_and(|depth| scope_stack.len() < depth)
            {
                active_const.clear();
                const_depth = None;
            }
            i += 1;
            continue;
        }
        if tok.kind == TokenKind::Punct && tok.text == ";" && paren_depth == 0 && bracket_depth == 0
        {
            pending_scope = None;
            if !active_const.is_empty()
                && const_depth.is_some_and(|depth| scope_stack.len() <= depth)
            {
                active_const.clear();
                const_depth = None;
            }
            i += 1;
            continue;
        }

        // Skip `use ...;` statements completely so imports are never flagged as calls.
        if tok.kind == TokenKind::Ident && tok.text == "use" {
            let prev_text = if i > 0 {
                tokens[i - 1].text.as_str()
            } else {
                ";"
            };
            if matches!(prev_text, ";" | "}" | "{" | "]" | "pub" | ")") {
                while i < n && tokens[i].text != ";" {
                    i += 1;
                }
                i += 1;
                continue;
            }
        }

        // ------------------------------------------------------------------
        // 1. `option_env!(...)` macro
        // ------------------------------------------------------------------
        if tok.kind == TokenKind::Ident
            && tok.text == "option_env"
            && i + 2 < n
            && tokens[i + 1].text == "!"
            && tokens[i + 2].text == "("
        {
            let close = find_matching(&tokens, i + 2, "(", ")");
            let args = split_top_level_args(tokens.get(i + 3..close).unwrap_or(&[]));
            let val = match args.first() {
                Some([t]) if t.kind == TokenKind::Str => unquote_rust_str(&t.text),
                _ => "dyn".to_owned(),
            };
            sites.push(Site {
                kind: SiteKind::Env,
                file: rel_path.to_owned(),
                item: format_current_item(&scope_stack, &active_const),
                what: "option_env!".to_owned(),
                value: val,
                line: tok.line,
                forbidden: false,
            });
            i += 1;
            continue;
        }

        // ------------------------------------------------------------------
        // 2. `std::env::*`, `env::*`, or imported bare/aliased env function
        // ------------------------------------------------------------------
        let mut env_fn: Option<&str> = None;
        let mut env_open_paren = 0usize;
        if tok.kind == TokenKind::Ident
            && tok.text == "env"
            && i + 3 < n
            && tokens[i + 1].text == "::"
            && tokens[i + 2].kind == TokenKind::Ident
            && ENV_FUNCTIONS.contains(&tokens[i + 2].text.as_str())
            && tokens[i + 3].text == "("
        {
            let is_std_or_bare = if i >= 2 && tokens[i - 1].text == "::" {
                tokens[i - 2].kind == TokenKind::Ident && tokens[i - 2].text == "std"
            } else {
                !(i >= 1 && tokens[i - 1].text == ".")
            };
            if is_std_or_bare {
                env_fn = Some(tokens[i + 2].text.as_str());
                env_open_paren = i + 3;
            }
        } else if tok.kind == TokenKind::Ident
            && i + 1 < n
            && tokens[i + 1].text == "("
            && (i == 0 || !matches!(tokens[i - 1].text.as_str(), "." | "::" | "fn"))
            && let Some(target) = env_aliases.get(tok.text.as_str())
        {
            env_fn = Some(target.as_str());
            env_open_paren = i + 1;
        }

        if let Some(fn_name) = env_fn {
            let close = find_matching(&tokens, env_open_paren, "(", ")");
            let args = split_top_level_args(tokens.get(env_open_paren + 1..close).unwrap_or(&[]));
            let val = if matches!(fn_name, "vars" | "vars_os") {
                "-".to_owned()
            } else {
                match args.first() {
                    Some([t]) if t.kind == TokenKind::Str => unquote_rust_str(&t.text),
                    _ => "dyn".to_owned(),
                }
            };
            sites.push(Site {
                kind: SiteKind::Env,
                file: rel_path.to_owned(),
                item: format_current_item(&scope_stack, &active_const),
                what: format!("env::{fn_name}"),
                value: val,
                line: tok.line,
                forbidden: FORBIDDEN_ENV_FUNCTIONS.contains(&fn_name),
            });
            i = env_open_paren + 1;
            continue;
        }

        // ------------------------------------------------------------------
        // 3. `tokio::time::{timeout, timeout_at, sleep_until}` calls
        // ------------------------------------------------------------------
        let mut tt_fn: Option<&str> = None;
        let mut tt_open_paren = 0usize;
        if tok.kind == TokenKind::Ident
            && tok.text == "time"
            && i + 3 < n
            && tokens[i + 1].text == "::"
            && tokens[i + 2].kind == TokenKind::Ident
            && TOKIO_TIME_FUNCTIONS.contains(&tokens[i + 2].text.as_str())
            && tokens[i + 3].text == "("
        {
            tt_fn = Some(tokens[i + 2].text.as_str());
            tt_open_paren = i + 3;
        } else if tok.kind == TokenKind::Ident
            && i + 1 < n
            && tokens[i + 1].text == "("
            && (i == 0 || !matches!(tokens[i - 1].text.as_str(), "." | "::" | "fn"))
            && let Some(target) = time_aliases.get(tok.text.as_str())
        {
            tt_fn = Some(target.as_str());
            tt_open_paren = i + 1;
        }

        if let Some(fn_name) = tt_fn {
            let close = find_matching(&tokens, tt_open_paren, "(", ")");
            let args = split_top_level_args(tokens.get(tt_open_paren + 1..close).unwrap_or(&[]));
            let val = match args.first() {
                Some(first) => format_duration_expr(first),
                None => "dyn".to_owned(),
            };
            sites.push(Site {
                kind: SiteKind::Timer,
                file: rel_path.to_owned(),
                item: format_current_item(&scope_stack, &active_const),
                what: format!("tokio::{fn_name}"),
                value: val,
                line: tok.line,
                forbidden: false,
            });
            i = tt_open_paren + 1;
            continue;
        }

        // ------------------------------------------------------------------
        // 4. Method bounded waits & I/O timeouts (`.recv_timeout(`, `.read_timeout(`, etc.)
        // ------------------------------------------------------------------
        if tok.kind == TokenKind::Punct
            && tok.text == "."
            && i + 2 < n
            && tokens[i + 1].kind == TokenKind::Ident
            && TIMEOUT_METHODS.contains(&tokens[i + 1].text.as_str())
            && tokens[i + 2].text == "("
        {
            let method = tokens[i + 1].text.as_str();
            let close = find_matching(&tokens, i + 2, "(", ")");
            let args = split_top_level_args(tokens.get(i + 3..close).unwrap_or(&[]));
            // For `wait_timeout(guard, dur)` / `wait_timeout_while(guard, dur, pred)`, duration is arg 1.
            let val = if matches!(method, "wait_timeout" | "wait_timeout_while") && args.len() >= 2 {
                format_duration_expr(args[1])
            } else if let Some(first) = args.first() {
                format_duration_expr(first)
            } else {
                "dyn".to_owned()
            };
            sites.push(Site {
                kind: SiteKind::Timer,
                file: rel_path.to_owned(),
                item: format_current_item(&scope_stack, &active_const),
                what: method.to_owned(),
                value: val,
                line: tokens[i + 1].line,
                forbidden: false,
            });
            i += 3;
            continue;
        }

        // ------------------------------------------------------------------
        // 5. Hand-made deadlines: `.elapsed() >= / > / <= / < <expr>`
        // ------------------------------------------------------------------
        if tok.kind == TokenKind::Punct
            && tok.text == "."
            && i + 4 < n
            && tokens[i + 1].kind == TokenKind::Ident
            && tokens[i + 1].text == "elapsed"
            && tokens[i + 2].text == "("
            && tokens[i + 3].text == ")"
            && tokens[i + 4].kind == TokenKind::Punct
            && CMP_OPS.contains(&tokens[i + 4].text.as_str())
        {
            let rhs_start = i + 5;
            let mut rhs_end = rhs_start;
            let mut depth = 0usize;
            while rhs_end < n {
                let t = &tokens[rhs_end];
                if t.kind == TokenKind::Punct {
                    match t.text.as_str() {
                        "(" | "[" | "{" => depth += 1,
                        ")" | "]" | "}" => {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                        }
                        ";" | "," | "&&" | "||" | "?" if depth == 0 => break,
                        _ => {}
                    }
                }
                rhs_end += 1;
            }
            let val = format_duration_expr(tokens.get(rhs_start..rhs_end).unwrap_or(&[]));
            sites.push(Site {
                kind: SiteKind::Timer,
                file: rel_path.to_owned(),
                item: format_current_item(&scope_stack, &active_const),
                what: "elapsed_cmp".to_owned(),
                value: val,
                line: tokens[i + 1].line,
                forbidden: false,
            });
            i += 5;
            continue;
        }

        // ------------------------------------------------------------------
        // 6. Hand-made deadlines: `Instant::now() + ...` / `checked_add(...)`
        //    and `SystemTime::now() + ...` / `checked_add(...)`
        // ------------------------------------------------------------------
        if tok.kind == TokenKind::Ident
            && matches!(tok.text.as_str(), "Instant" | "SystemTime")
            && i + 5 < n
            && tokens[i + 1].text == "::"
            && tokens[i + 2].kind == TokenKind::Ident
            && tokens[i + 2].text == "now"
            && tokens[i + 3].text == "("
            && tokens[i + 4].text == ")"
        {
            let what = if tok.text == "Instant" {
                "instant_deadline"
            } else {
                "systemtime_deadline"
            };
            if tokens[i + 5].kind == TokenKind::Punct && tokens[i + 5].text == "+" {
                let rhs_start = i + 6;
                let mut rhs_end = rhs_start;
                let mut depth = 0usize;
                while rhs_end < n {
                    let t = &tokens[rhs_end];
                    if t.kind == TokenKind::Punct {
                        match t.text.as_str() {
                            "(" | "[" | "{" => depth += 1,
                            ")" | "]" | "}" => {
                                if depth == 0 {
                                    break;
                                }
                                depth -= 1;
                            }
                            ";" | "," | "&&" | "||" if depth == 0 => break,
                            _ => {}
                        }
                    }
                    rhs_end += 1;
                }
                let val = format_duration_expr(tokens.get(rhs_start..rhs_end).unwrap_or(&[]));
                sites.push(Site {
                    kind: SiteKind::Timer,
                    file: rel_path.to_owned(),
                    item: format_current_item(&scope_stack, &active_const),
                    what: what.to_owned(),
                    value: val,
                    line: tok.line,
                    forbidden: false,
                });
                i += 6;
                continue;
            }
            if i + 7 < n
                && tokens[i + 5].text == "."
                && tokens[i + 6].kind == TokenKind::Ident
                && tokens[i + 6].text == "checked_add"
                && tokens[i + 7].text == "("
            {
                let close = find_matching(&tokens, i + 7, "(", ")");
                let args = split_top_level_args(tokens.get(i + 8..close).unwrap_or(&[]));
                let val = match args.first() {
                    Some(first) => format_duration_expr(first),
                    None => "dyn".to_owned(),
                };
                sites.push(Site {
                    kind: SiteKind::Timer,
                    file: rel_path.to_owned(),
                    item: format_current_item(&scope_stack, &active_const),
                    what: what.to_owned(),
                    value: val,
                    line: tok.line,
                    forbidden: false,
                });
                i += 8;
                continue;
            }
        }

        i += 1;
    }

    disambiguate_sites(sites)
}

/// Append `#2`, `#3`, ... to `item` when the same `(kind, file, item, what)` occurs multiple times.
pub fn disambiguate_sites(sites: Vec<Site>) -> Vec<Site> {
    let mut counts: BTreeMap<(SiteKind, String, String, String), usize> = BTreeMap::new();
    let mut out = Vec::with_capacity(sites.len());
    for mut s in sites {
        let base_key = (s.kind, s.file.clone(), s.item.clone(), s.what.clone());
        let entry = counts.entry(base_key).or_insert(0);
        *entry += 1;
        let count = *entry;
        if count > 1 {
            s.item = format!("{}#{count}", s.item);
        }
        out.push(s);
    }
    out
}

/// Return `true` for test, benchmark, or example Rust files excluded from production scanning.
pub fn is_test_rs_file(rel: &Path) -> bool {
    for comp in rel.components() {
        if let Component::Normal(part) = comp
            && let Some(part_str) = part.to_str()
            && SKIP_DIRS.contains(&part_str)
        {
            return true;
        }
    }
    if let Some(name) = rel.file_name().and_then(|s| s.to_str())
        && (name == "tests.rs"
            || name.ends_with("_tests.rs")
            || name.ends_with("_test.rs")
            || name.starts_with("test_"))
    {
        return true;
    }
    false
}

fn path_to_posix(rel: &Path) -> String {
    rel.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("failed to read directory entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
        if file_type.is_dir() {
            let file_name = entry.file_name();
            if let Some(name) = file_name.to_str()
                && SKIP_DIRS.contains(&name)
            {
                continue;
            }
            collect_rs_files(&path, out)?;
        } else if file_type.is_file() && path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Scan `crates/**/*.rs` under `repo_root` and return `(env_sites, timer_sites)`.
pub fn scan_repo(repo_root: &Path) -> Result<(Vec<Site>, Vec<Site>), String> {
    let crates_dir = repo_root.join("crates");
    let mut env_sites = Vec::new();
    let mut timer_sites = Vec::new();
    if !crates_dir.is_dir() {
        return Ok((env_sites, timer_sites));
    }

    let mut files = Vec::new();
    collect_rs_files(&crates_dir, &mut files)?;

    let mut rel_files: Vec<(String, PathBuf)> = files
        .into_iter()
        .filter_map(|path| {
            let rel = path.strip_prefix(repo_root).ok()?;
            if is_test_rs_file(rel) {
                return None;
            }
            Some((path_to_posix(rel), path))
        })
        .collect();
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));

    for (rel_posix, path) in rel_files {
        let bytes =
            fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let source = String::from_utf8_lossy(&bytes);
        for site in scan_rust_file(&rel_posix, &source) {
            match site.kind {
                SiteKind::Env => env_sites.push(site),
                SiteKind::Timer => timer_sites.push(site),
            }
        }
    }
    Ok((env_sites, timer_sites))
}

/// Parse `env.txt` or `timers.txt` into entries plus any format/category validation errors.
pub fn parse_allowlist(path: &Path, kind: SiteKind) -> (Vec<AllowEntry>, Vec<String>) {
    let mut entries = Vec::new();
    let mut errors = Vec::new();
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());

    if !path.is_file() {
        errors.push(format!("{file_name}: missing allowlist file"));
        return (entries, errors);
    }

    let content = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            errors.push(format!("{file_name}: failed to read allowlist file: {e}"));
            return (entries, errors);
        }
    };

    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
    for (idx, raw) in content.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
        if parts.len() != 6 {
            errors.push(format!(
                "{file_name}:{lineno}: expected 6 `|`-separated fields, got {}: {line}",
                parts.len()
            ));
            continue;
        }
        let file_p = parts[0];
        let item = parts[1];
        let what = parts[2];
        let value = parts[3];
        let category = parts[4];
        let reason = parts[5];
        if file_p.is_empty()
            || item.is_empty()
            || what.is_empty()
            || value.is_empty()
            || category.is_empty()
            || reason.is_empty()
        {
            errors.push(format!(
                "{file_name}:{lineno}: empty field in allowlist entry: {line}"
            ));
            continue;
        }
        if reason == "NEEDS_REVIEW" {
            errors.push(format!(
                "{file_name}:{lineno}: placeholder reason `NEEDS_REVIEW` must be replaced with a real justification: {line}"
            ));
            continue;
        }
        match kind {
            SiteKind::Env => {
                if !ENV_CATEGORIES_SORTED.contains(&category) {
                    errors.push(format!(
                        "{file_name}:{lineno}: invalid env category {category:?} (expected one of {ENV_CATEGORIES_SORTED:?}): {line}"
                    ));
                }
                if what == "env::set_var" {
                    errors.push(format!(
                        "{file_name}:{lineno}: `env::set_var` is forbidden outside tests and cannot be allowlisted"
                    ));
                }
            }
            SiteKind::Timer => {
                if !TIMER_BASE_CATEGORIES.contains(&category) && !is_valid_todo_category(category) {
                    errors.push(format!(
                        "{file_name}:{lineno}: invalid timer category {category:?} (expected a..e, n, or `todo <issue>`): {line}"
                    ));
                }
            }
        }
        let key = (file_p.to_owned(), item.to_owned(), what.to_owned());
        if !seen.insert(key.clone()) {
            errors.push(format!(
                "{file_name}:{lineno}: duplicate allowlist key {key:?}"
            ));
            continue;
        }
        entries.push(AllowEntry {
            file: file_p.to_owned(),
            item: item.to_owned(),
            what: what.to_owned(),
            value: value.to_owned(),
            category: category.to_owned(),
            reason: reason.to_owned(),
        });
    }

    (entries, errors)
}

fn check_kind(allow_path: &Path, kind: SiteKind, sites: &[Site]) -> Vec<String> {
    let (entries, mut errors) = parse_allowlist(allow_path, kind);
    let allow_name = allow_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| allow_path.display().to_string());

    let allowed_by_key: BTreeMap<(String, String, String), &AllowEntry> =
        entries.iter().map(|e| (e.key(), e)).collect();
    let found_by_key: BTreeMap<(String, String, String), &Site> =
        sites.iter().map(|s| (s.key(), s)).collect();

    for (key, site) in &found_by_key {
        if !allowed_by_key.contains_key(key) {
            errors.push(format!(
                "{allow_name}: UNLISTED {} site at {}:{} -> {} | {} | {} | {} | <category> | <reason>",
                kind.as_str(),
                site.file,
                site.line,
                site.file,
                site.item,
                site.what,
                site.value
            ));
        }
    }

    for (key, entry) in &allowed_by_key {
        if !found_by_key.contains_key(key) {
            errors.push(format!(
                "{allow_name}: STALE entry (no longer present in code) -> {}",
                entry.format_line()
            ));
        }
    }

    errors
}

/// Run the full `xs-254` guard against `repo_root`.
pub fn check_repo(repo_root: &Path) -> Result<CheckReport, String> {
    let (env_sites, timer_sites) = scan_repo(repo_root)?;
    let mut errors = Vec::new();

    // 1. Hard fail on forbidden `std::env::set_var` anywhere outside tests.
    for s in &env_sites {
        if s.forbidden {
            errors.push(format!(
                "FORBIDDEN {}({}) outside tests at {}:{} (in {}): mutating process environment outside tests is forbidden (xs-254 / cl-1380)",
                s.what, s.value, s.file, s.line, s.item
            ));
        }
    }

    // 2. Check both allowlists bidirectionally (unlisted site = error; stale entry = error).
    let non_forbidden_env: Vec<Site> = env_sites
        .iter()
        .filter(|s| !s.forbidden)
        .cloned()
        .collect();
    errors.extend(check_kind(
        &repo_root.join("env.txt"),
        SiteKind::Env,
        &non_forbidden_env,
    ));
    errors.extend(check_kind(
        &repo_root.join("timers.txt"),
        SiteKind::Timer,
        &timer_sites,
    ));

    Ok(CheckReport {
        errors,
        env_count: env_sites.len(),
        timer_count: timer_sites.len(),
    })
}

fn write_one(
    path: &Path,
    kind: SiteKind,
    sites: &[Site],
    header: &[&str],
) -> Result<(), String> {
    let existing = if path.is_file() {
        parse_allowlist(path, kind).0
    } else {
        Vec::new()
    };

    let by_key: BTreeMap<(String, String, String), &AllowEntry> =
        existing.iter().map(|e| (e.key(), e)).collect();

    // Carry reason across file moves when `(item, what, value)` matches uniquely.
    let mut move_counts: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    for e in &existing {
        *move_counts
            .entry((e.item.clone(), e.what.clone(), e.value.clone()))
            .or_insert(0) += 1;
    }
    let mut by_move: BTreeMap<(String, String, String), &AllowEntry> = BTreeMap::new();
    for e in &existing {
        let mk = (e.item.clone(), e.what.clone(), e.value.clone());
        if move_counts.get(&mk).copied() == Some(1) {
            by_move.insert(mk, e);
        }
    }

    let mut sorted_sites: Vec<&Site> = sites.iter().collect();
    sorted_sites.sort_by(|a, b| (&a.file, &a.item, &a.what).cmp(&(&b.file, &b.item, &b.what)));

    let mut lines: Vec<String> = header.iter().map(|&h| h.to_owned()).collect();
    for site in sorted_sites {
        let move_key = (site.item.clone(), site.what.clone(), site.value.clone());
        let prev = by_key
            .get(&site.key())
            .copied()
            .or_else(|| by_move.get(&move_key).copied());
        let entry = match prev {
            Some(prev) => AllowEntry {
                file: site.file.clone(),
                item: site.item.clone(),
                what: site.what.clone(),
                value: site.value.clone(),
                category: prev.category.clone(),
                reason: prev.reason.clone(),
            },
            None => {
                let default_cat = match kind {
                    SiteKind::Env => "standard",
                    SiteKind::Timer => "todo xs-254",
                };
                AllowEntry {
                    file: site.file.clone(),
                    item: site.item.clone(),
                    what: site.what.clone(),
                    value: site.value.clone(),
                    category: default_cat.to_owned(),
                    reason: "NEEDS_REVIEW".to_owned(),
                }
            }
        };
        lines.push(entry.format_line());
    }

    let mut content = lines.join("\n");
    content.push('\n');
    fs::write(path, content.as_bytes())
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

/// Regenerate `env.txt` and `timers.txt`, preserving existing categories and reasons.
///
/// Refuses to write if any forbidden `std::env::set_var` call exists outside tests.
pub fn write_allowlists(repo_root: &Path) -> Result<(usize, usize), Vec<String>> {
    let (env_sites, timer_sites) = scan_repo(repo_root).map_err(|e| vec![e])?;
    let forbidden: Vec<String> = env_sites
        .iter()
        .filter(|s| s.forbidden)
        .map(|s| {
            format!(
                "error: forbidden {} at {}:{} (in {})",
                s.what, s.file, s.line, s.item
            )
        })
        .collect();
    if !forbidden.is_empty() {
        return Err(forbidden);
    }

    write_one(&repo_root.join("env.txt"), SiteKind::Env, &env_sites, ENV_HEADER)
        .map_err(|e| vec![e])?;
    write_one(
        &repo_root.join("timers.txt"),
        SiteKind::Timer,
        &timer_sites,
        TIMERS_HEADER,
    )
    .map_err(|e| vec![e])?;
    Ok((env_sites.len(), timer_sites.len()))
}

/// Resolve the default repository root from `CARGO_MANIFEST_DIR` (falling back to CWD).
pub fn default_repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
        return root.to_path_buf();
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// CLI usage help text.
pub fn usage() -> &'static str {
    "Usage: check-timers-and-env [--check | --write] [--root <dir>]"
}

/// Parse CLI arguments (excluding `argv[0]`).
pub fn parse_cli_args<I, S>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut write = false;
    let mut help = false;
    let mut root: Option<PathBuf> = None;
    let mut iter = args.into_iter();

    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        match s {
            "--check" => {}
            "--write" => {
                write = true;
            }
            "--root" => {
                let value = iter
                    .next()
                    .ok_or_else(|| format!("--root requires a path argument\n{}", usage()))?;
                root = Some(PathBuf::from(value.as_ref()));
            }
            "-h" | "--help" => {
                help = true;
            }
            other => {
                if let Some(value) = other.strip_prefix("--root=") {
                    if value.is_empty() {
                        return Err(format!("--root requires a path argument\n{}", usage()));
                    }
                    root = Some(PathBuf::from(value));
                } else {
                    return Err(format!("unknown argument `{other}`\n{}", usage()));
                }
            }
        }
    }

    Ok(CliArgs {
        write,
        help,
        root: root.unwrap_or_else(default_repo_root),
    })
}

/// Execute the `check-timers-and-env` CLI entrypoint.
pub fn run_cli<I, S>(args: I) -> ExitCode
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let parsed = match parse_cli_args(args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    if parsed.help {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }

    let repo_root = fs::canonicalize(&parsed.root).unwrap_or(parsed.root);

    if parsed.write {
        match write_allowlists(&repo_root) {
            Ok((env_count, timer_count)) => {
                println!(
                    "check-timers-and-env: wrote env.txt ({env_count} sites) and timers.txt ({timer_count} sites)"
                );
                return ExitCode::SUCCESS;
            }
            Err(errs) => {
                for err in errs {
                    eprintln!("{err}");
                }
                return ExitCode::FAILURE;
            }
        }
    }

    match check_repo(&repo_root) {
        Ok(report) => {
            if !report.errors.is_empty() {
                eprintln!(
                    "::error::xs-254 timer/env guard failed (register legitimate sites in env.txt / timers.txt with category & reason):"
                );
                for err in &report.errors {
                    eprintln!("  {err}");
                }
                return ExitCode::FAILURE;
            }
            println!(
                "check-timers-and-env: OK ({} env sites in env.txt, {} timer/deadline sites in timers.txt, 0 set_var outside tests)",
                report.env_count, report.timer_count
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("check-timers-and-env: error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir()
                .join(format!("cozy-timers-env-test-{label}-{pid}-{nanos}-{seq}"));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_repo(root: &Path, files: &[(&str, &str)], env_txt: &str, timers_txt: &str) {
        for (rel, content) in files {
            let path = root.join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("mkdir parent");
            }
            fs::write(&path, content).expect("write source file");
        }
        fs::write(root.join("env.txt"), env_txt).expect("write env.txt");
        fs::write(root.join("timers.txt"), timers_txt).expect("write timers.txt");
    }

    #[test]
    fn test_unregistered_env_var_fails_closed_then_passes_when_listed() {
        let tmp = TempDir::new("unreg-env");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                "pub fn read_cfg() -> Option<String> {\n    std::env::var(\"FOO\").ok()\n}\n",
            )],
            "# empty\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("UNLISTED env site") && e.contains("FOO")),
            "{:?}",
            report.errors
        );

        fs::write(
            root.join("env.txt"),
            "crates/demo/src/lib.rs | read_cfg | env::var | FOO | config | demo config var\n",
        )
        .expect("write env.txt");

        let report_after = check_repo(root).expect("check_repo after");
        assert_eq!(report_after.errors, Vec::<String>::new());
        assert_eq!(report_after.env_count, 1);
        assert_eq!(report_after.timer_count, 0);
    }

    #[test]
    fn test_aliased_use_env_var_and_option_env_are_caught() {
        let tmp = TempDir::new("alias-env");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                concat!(
                    "use std::env::var as sneak_var;\n",
                    "pub fn probe() -> Option<String> {\n",
                    "    let _ = option_env!(\"BUILD_FLAG\");\n",
                    "    sneak_var(\"SNEAKY\").ok()\n",
                    "}\n",
                ),
            )],
            "# empty\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("option_env!") && e.contains("BUILD_FLAG")),
            "{:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("env::var") && e.contains("SNEAKY")),
            "{:?}",
            report.errors
        );
    }

    #[test]
    fn test_set_var_outside_tests_is_always_forbidden() {
        let tmp = TempDir::new("set-var");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                concat!(
                    "pub fn mutate() {\n",
                    "    un",
                    "safe { std::env::set_var(\"FOO\", \"1\"); }\n",
                    "}\n",
                ),
            )],
            "crates/demo/src/lib.rs | mutate | env::set_var | FOO | config | illegal\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("FORBIDDEN env::set_var")),
            "{:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("cannot be allowlisted")),
            "{:?}",
            report.errors
        );
    }

    #[test]
    fn test_unregistered_timers_and_deadlines_fail_closed() {
        let tmp = TempDir::new("timers");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                concat!(
                    "use std::time::{Duration, Instant};\n",
                    "pub async fn fetch(rx: std::sync::mpsc::Receiver<()>) {\n",
                    "    let _ = tokio::time::timeout(Duration::from_secs(30), async {}).await;\n",
                    "    let _ = rx.recv_timeout(Duration::from_millis(250));\n",
                    "    let start = Instant::now();\n",
                    "    if start.elapsed() >= Duration::from_secs(5) {}\n",
                    "    let _deadline = Instant::now() + Duration::from_secs(10);\n",
                    "}\n",
                ),
            )],
            "# empty\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert_eq!(report.errors.len(), 4, "{:?}", report.errors);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("tokio::timeout | 30s")),
            "{:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("recv_timeout | 250ms")),
            "{:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("elapsed_cmp | 5s")),
            "{:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("instant_deadline | 10s")),
            "{:?}",
            report.errors
        );

        fs::write(
            root.join("timers.txt"),
            [
                "crates/demo/src/lib.rs | fetch | tokio::timeout | 30s | a | single-call silence",
                "crates/demo/src/lib.rs | fetch | recv_timeout | 250ms | n | poll cadence slice",
                "crates/demo/src/lib.rs | fetch | elapsed_cmp | 5s | e | post-evidence grace",
                "crates/demo/src/lib.rs | fetch | instant_deadline | 10s | b | caller timeout",
            ]
            .join("\n")
                + "\n",
        )
        .expect("write timers.txt");

        let report_after = check_repo(root).expect("check_repo after");
        assert_eq!(report_after.errors, Vec::<String>::new());
        assert_eq!(report_after.timer_count, 4);
    }

    #[test]
    fn test_cfg_test_blocks_test_files_comments_and_strings_are_ignored() {
        let tmp = TempDir::new("ignored");
        let root = tmp.path();
        write_repo(
            root,
            &[
                (
                    "crates/demo/src/lib.rs",
                    concat!(
                        "// std::env::var(\"COMMENTED\") and tokio::time::timeout(Duration::from_secs(1), f)\n",
                        "/* nested /* std::env::set_var(\"NESTED\", \"1\") */ std::env::var(\"BLOCK\") */\n",
                        "pub const DOC: &str = \"std::env::var(\\\"STR\\\") tokio::time::timeout(...)\";\n",
                        "pub const RAW: &str = r#\"std::env::set_var(\"RAW\", \"1\")\"#;\n",
                        "#[cfg(test)]\n",
                        "mod tests {\n",
                        "    #[test]\n",
                        "    fn t() {\n",
                        "        un",
                        "safe { std::env::set_var(\"TEST_VAR\", \"1\"); }\n",
                        "        let _ = std::env::var(\"TEST_VAR\");\n",
                        "        let _ = tokio::time::timeout(std::time::Duration::from_secs(1), async {});\n",
                        "    }\n",
                        "}\n",
                    ),
                ),
                (
                    "crates/demo/tests/integration.rs",
                    "fn t() { let _ = std::env::var(\"ITEST\"); }\n",
                ),
                (
                    "crates/demo/src/foo_tests.rs",
                    "fn t() { let _ = std::env::var(\"MODTEST\"); }\n",
                ),
            ],
            "# empty\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert_eq!(report.errors, Vec::<String>::new());
        assert_eq!(report.env_count, 0);
        assert_eq!(report.timer_count, 0);
    }

    #[test]
    fn test_moving_lines_within_file_causes_zero_churn_and_stale_entries_fail() {
        let tmp = TempDir::new("stale");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                concat!(
                    "\n\n\n// moved far down in file\n",
                    "pub fn helper(_buf: [u8; 32]) -> Option<String> {\n",
                    "    std::env::var(\"PATH\").ok()\n",
                    "}\n",
                ),
            )],
            concat!(
                "crates/demo/src/lib.rs | helper | env::var | PATH | standard | OS PATH lookup\n",
                "crates/demo/src/lib.rs | deleted_fn | env::var | OLD | config | removed\n",
            ),
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(report.errors[0].contains("STALE entry"), "{:?}", report.errors);
        assert!(report.errors[0].contains("deleted_fn"), "{:?}", report.errors);
    }

    #[test]
    fn test_needs_review_placeholder_fails_closed() {
        let tmp = TempDir::new("needs-review");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                "pub fn f() -> Option<String> {\n    std::env::var(\"PATH\").ok()\n}\n",
            )],
            "crates/demo/src/lib.rs | f | env::var | PATH | standard | NEEDS_REVIEW\n",
            "# empty\n",
        );

        let report = check_repo(root).expect("check_repo");
        assert!(
            report.errors.iter().any(|e| e.contains("NEEDS_REVIEW")),
            "{:?}",
            report.errors
        );
    }

    #[test]
    fn test_write_preserves_reasons_across_file_moves() {
        let tmp = TempDir::new("move-preserve");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/moved.rs",
                "pub fn unique_reader() -> Option<String> {\n    std::env::var(\"PATH\").ok()\n}\n",
            )],
            "crates/demo/src/old.rs | unique_reader | env::var | PATH | standard | preserved across move\n",
            "# empty\n",
        );

        let (env_count, timer_count) = write_allowlists(root).expect("write_allowlists");
        assert_eq!(env_count, 1);
        assert_eq!(timer_count, 0);

        let content = fs::read_to_string(root.join("env.txt")).expect("read env.txt");
        assert!(
            content.contains(
                "crates/demo/src/moved.rs | unique_reader | env::var | PATH | standard | preserved across move"
            ),
            "{content}"
        );
        let report = check_repo(root).expect("check_repo");
        assert_eq!(report.errors, Vec::<String>::new());
    }

    #[test]
    fn test_lexer_handles_raw_strings_chars_lifetimes_comments_and_durations() {
        let src = concat!(
            "pub fn f<'a>(s: &'a str) {\n",
            "    let _ = (r#\"std::env::var(\"A\")\"#, br\"env::var\", cr##\"tokio::time::timeout\"##);\n",
            "    let _ = (b'\\x1b', '\\u{1F600}', 'x', r#match, 0..=10);\n",
            "    /* outer /* inner */ still comment */\n",
            "    let _ = tokio::time::timeout(Some(Duration::from_secs(5 * 60)), async {});\n",
            "    let _ = std::env::var(\"REAL_KEY\");\n",
            "}\n",
        );
        let sites = scan_rust_file("crates/demo/src/lib.rs", src);
        assert_eq!(sites.len(), 2, "{sites:?}");
        assert_eq!(sites[0].kind, SiteKind::Timer);
        assert_eq!(sites[0].what, "tokio::timeout");
        assert_eq!(sites[0].value, "300s");
        assert_eq!(sites[0].line, 5);
        assert_eq!(sites[1].kind, SiteKind::Env);
        assert_eq!(sites[1].what, "env::var");
        assert_eq!(sites[1].value, "REAL_KEY");
        assert_eq!(sites[1].line, 6);
    }

    #[test]
    fn test_cfg_all_test_inner_cfg_test_and_stacked_attrs_are_stripped() {
        let whole_test_file = concat!(
            "#![allow(dead_code)]\n",
            "#![cfg(test)]\n",
            "fn f() { let _ = std::env::var(\"IGNORED\"); }\n",
        );
        assert!(scan_rust_file("crates/demo/src/t.rs", whole_test_file).is_empty());

        let stacked = concat!(
            "#[cfg(all(unix, test))]\n",
            "#[allow(dead_code)]\n",
            "const IGNORED_C: usize = { let _ = std::env::var(\"C\"); 1 };\n",
            "#[cfg(test)]\n",
            "pub const fn ignored_fn() { let _ = std::env::var(\"CFN\"); }\n",
            "pub fn live() { let _ = std::env::var(\"LIVE\"); }\n",
        );
        let sites = scan_rust_file("crates/demo/src/lib.rs", stacked);
        assert_eq!(sites.len(), 1, "{sites:?}");
        assert_eq!(sites[0].item, "live");
        assert_eq!(sites[0].value, "LIVE");
    }

    #[test]
    fn test_what_only_tests_have_hides_nothing_after_it() {
        let own = "std::env::var(\"OWN\")";
        for (place, source) in [
            ("field", "struct S { #[cfg(test)] hook: Option<fn()>, name: String }\nimpl S { fn live() { VAR } }"),
            ("last field", "struct S { name: String, #[cfg(test)] hook: Map<u8, fn()> }\nimpl S { fn live() { VAR } }"),
            ("value", "impl S { fn new() -> S { S { #[cfg(test)] hook: None } }\nfn live() { VAR } }"),
            ("value by its name", "impl S { fn new(hook: H) -> S { S { #[cfg(test)] hook, } }\nfn live() { VAR } }"),
            ("last value by its name", "impl S { fn new(hook: H) -> S { S { #[cfg(test)] hook } }\nfn live() { VAR } }"),
            ("closure", "impl S { fn new() -> S { S { #[cfg(test)] hook: Some(Box::new(|| { OWN; })) } }\nfn live() { VAR } }"),
            ("value in braces", "impl S { fn new() -> S { S { #[cfg(test)] hook: H { a: 1 }, b: 2 } }\nfn live() { VAR } }"),
            ("parameter", "impl S { fn live(&self, #[cfg(test)] hook: H) { VAR } }"),
            ("variant", "enum E { #[cfg(test)] Hook(H), Last { a: u8 } }\nimpl S { fn live() { VAR } }"),
            ("last variant", "enum E { #[cfg(test)] Hook { a: u8 } }\nimpl S { fn live() { VAR } }"),
            ("arm", "impl S { fn live(e: E) { match e { #[cfg(test)] E::Hook(h) => OWN, E::Last { a } => { VAR } } } }"),
            ("arm in braces", "impl S { fn live(e: E) { match e { #[cfg(test)] E::Hook { h } => { OWN } E::Last => { VAR } } } }"),
            ("last expression", "impl S { fn new() { #[cfg(test)] OWN }\nfn live() { VAR } }"),
        ] {
            let source = source.replace("OWN", own).replace("VAR", "let _ = std::env::var(\"LIVE\");");
            let found: Vec<_> = scan_rust_file("crates/demo/src/lib.rs", &source).into_iter().map(|s| (s.item, s.value)).collect();
            assert_eq!(found, [("S::live".into(), "LIVE".into())], "{place}");
        }
    }

    #[test]
    fn test_impl_scoping_disambiguation_aliases_and_checked_add() {
        let src = concat!(
            "use std::env::{self, var_os as vo};\n",
            "use tokio::time::timeout as t_out;\n",
            "impl<T> Trait for MyType<T> where T: Clone {\n",
            "    fn run(&self, cv: &Condvar, g: MutexGuard<'_, ()>) {\n",
            "        let _ = crate::env::var(\"NOT_STD\");\n",
            "        let _ = vo(\"FIRST\");\n",
            "        let _ = env::var_os(\"SECOND\");\n",
            "        let _ = env::vars();\n",
            "        let _ = t_out(Duration::from_millis(25), async {});\n",
            "        let _ = cv.wait_timeout(g, Duration::from_secs(2));\n",
            "        let _ = Instant::now().checked_add(Duration::from_secs(7));\n",
            "        let _ = SystemTime::now() + GRACE;\n",
            "    }\n",
            "}\n",
        );
        let sites = scan_rust_file("crates/demo/src/lib.rs", src);
        let summary: Vec<(&str, &str, &str)> = sites
            .iter()
            .map(|s| (s.item.as_str(), s.what.as_str(), s.value.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("MyType::run", "env::var_os", "FIRST"),
                ("MyType::run#2", "env::var_os", "SECOND"),
                ("MyType::run", "env::vars", "-"),
                ("MyType::run", "tokio::timeout", "25ms"),
                ("MyType::run", "wait_timeout", "2s"),
                ("MyType::run", "instant_deadline", "7s"),
                ("MyType::run", "systemtime_deadline", "GRACE"),
            ]
        );
    }

    #[test]
    fn test_allowlist_validation_errors_and_todo_categories() {
        assert!(is_valid_todo_category("todo xs-254"));
        assert!(is_valid_todo_category("todo cr-426a"));
        assert!(is_valid_todo_category("todo\th3a-1b"));
        assert!(!is_valid_todo_category("todoxs-254"));
        assert!(!is_valid_todo_category("todo foo-1"));
        assert!(!is_valid_todo_category("todo xs-a"));
        assert!(!is_valid_todo_category("todo xs-1ab"));

        let tmp = TempDir::new("allow-errors");
        let root = tmp.path();
        write_repo(
            root,
            &[],
            concat!(
                "bad line without pipes\n",
                "a | b | c | d | | reason\n",
                "crates/a.rs | f | env::var | K | bogus | bad cat\n",
                "crates/a.rs | f | env::var | K | config | dup key\n",
            ),
            concat!(
                "crates/a.rs | f | tokio::timeout | 1s | todo xs-254 | valid todo\n",
                "crates/a.rs | g | tokio::timeout | 1s | todo bad-1 | invalid todo\n",
            ),
        );

        let (_, env_errs) = parse_allowlist(&root.join("env.txt"), SiteKind::Env);
        assert!(env_errs.iter().any(|e| e.contains("expected 6 `|`-separated fields")), "{env_errs:?}");
        assert!(env_errs.iter().any(|e| e.contains("empty field")), "{env_errs:?}");
        assert!(env_errs.iter().any(|e| e.contains("invalid env category")), "{env_errs:?}");
        assert!(env_errs.iter().any(|e| e.contains("duplicate allowlist key")), "{env_errs:?}");

        let (timer_entries, timer_errs) = parse_allowlist(&root.join("timers.txt"), SiteKind::Timer);
        assert_eq!(timer_entries.len(), 2);
        assert_eq!(timer_errs.len(), 1, "{timer_errs:?}");
        assert!(timer_errs[0].contains("invalid timer category"), "{timer_errs:?}");
    }

    #[test]
    fn test_cli_parse_args_and_write_refuses_set_var() {
        let def = parse_cli_args(std::iter::empty::<&str>()).expect("default check");
        assert!(!def.write);
        assert!(!def.help);

        let a = parse_cli_args(["--check"]).expect("--check");
        assert!(!a.write);
        assert!(!a.help);

        let b = parse_cli_args(["--write", "--root", "/tmp/demo"]).expect("--write --root");
        assert!(b.write);
        assert_eq!(b.root, PathBuf::from("/tmp/demo"));

        let c = parse_cli_args(["--root=/tmp/eq"]).expect("--root=");
        assert!(!c.write);
        assert_eq!(c.root, PathBuf::from("/tmp/eq"));

        assert!(parse_cli_args(["--bogus"]).is_err());
        assert!(parse_cli_args(["--root"]).is_err());

        let tmp = TempDir::new("write-refuses-set-var");
        let root = tmp.path();
        write_repo(
            root,
            &[(
                "crates/demo/src/lib.rs",
                concat!(
                    "pub fn mutate() {\n",
                    "    un",
                    "safe { std::env::set_var(\"FOO\", \"1\"); }\n",
                    "}\n",
                ),
            )],
            "# empty\n",
            "# empty\n",
        );
        let errs = write_allowlists(root).expect_err("write_allowlists must refuse set_var");
        assert!(errs.iter().any(|e| e.contains("forbidden env::set_var")), "{errs:?}");
    }
}
