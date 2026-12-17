//! A small, pure-safe recursive-descent CEL parser and evaluator for package `needs` and `estimate`
//! expressions. No regex, time, protobuf, or third-party parser runtime: every expression reads its
//! bound context (`request`, plus `size`, `machine`, and estimate helpers) and nothing else.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

/// Maximum AST / evaluation nesting depth so adversarial input can never overflow the stack.
const MAX_DEPTH: usize = 64;
/// Maximum evaluation steps per CEL expression evaluation (cl-1364).
pub const MAX_STEPS: usize = 10_000;
/// Maximum bytes allocated for newly constructed strings, bytes, lists, and maps per evaluation (cl-1364).
pub const MAX_ALLOC_BYTES: usize = 1024 * 1024;
/// Error message returned when an evaluation exceeds its step or allocation budget.
pub(crate) const BUDGET_EXCEEDED: &str = "it took more than its evaluation budget";

/// Per-evaluation CPU step and memory allocation budget (cl-1364).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    pub(crate) steps: usize,
    pub(crate) max_steps: usize,
    pub(crate) alloc_bytes: usize,
    pub(crate) max_alloc_bytes: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            steps: 0,
            max_steps: MAX_STEPS,
            alloc_bytes: 0,
            max_alloc_bytes: MAX_ALLOC_BYTES,
        }
    }
}

impl Budget {
    pub(crate) fn step(&mut self, n: usize) -> Result<(), String> {
        self.steps = self.steps.saturating_add(n);
        if self.steps > self.max_steps {
            return Err(BUDGET_EXCEEDED.to_owned());
        }
        Ok(())
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> Result<(), String> {
        self.alloc_bytes = self.alloc_bytes.saturating_add(bytes);
        if self.alloc_bytes > self.max_alloc_bytes {
            return Err(BUDGET_EXCEEDED.to_owned());
        }
        Ok(())
    }

    pub(crate) fn exhausted(&self) -> bool {
        self.steps > self.max_steps || self.alloc_bytes > self.max_alloc_bytes
    }
}

/// A compiled CEL expression.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Program {
    root: Expr,
}

impl Program {
    /// Parses `source` as a CEL expression.
    pub(crate) fn parse(source: &str) -> Result<Self, String> {
        let tokens = lex(source)?;
        let mut parser = Parser { tokens: &tokens, pos: 0, depth: 0 };
        let root = parser.parse_expr()?;
        if !parser.at_eof() {
            return Err(format!("unexpected token `{}`", parser.peek_display()));
        }
        Ok(Self { root })
    }

    pub(crate) fn expr(&self) -> &Expr {
        &self.root
    }

    /// Evaluates this expression against `ctx` under the default evaluation budget.
    pub(crate) fn eval(&self, ctx: &Context) -> Result<Value, String> {
        let mut budget = Budget::default();
        self.eval_budgeted(ctx, &mut budget)
    }

    /// Evaluates this expression against `ctx`, charging `budget`.
    pub(crate) fn eval_budgeted(&self, ctx: &Context, budget: &mut Budget) -> Result<Value, String> {
        let mut locals = Vec::new();
        eval_expr(&self.root, ctx, &mut locals, 0, budget)
    }
}

type HostFn = Box<dyn Fn(&[Value], &mut Budget) -> Result<Value, String>>;

/// Evaluation environment: bound top-level variables and custom functions.
#[derive(Default)]
pub(crate) struct Context {
    vars: HashMap<String, Value>,
    funcs: HashMap<String, HostFn>,
}

impl Context {
    pub(crate) fn add_var(&mut self, name: impl Into<String>, value: Value) {
        self.vars.insert(name.into(), value);
    }

    pub(crate) fn add_fn(
        &mut self,
        name: impl Into<String>,
        func: impl Fn(&[Value], &mut Budget) -> Result<Value, String> + 'static,
    ) {
        self.funcs.insert(name.into(), Box::new(func));
    }
}

/// A map key in CEL (`string`, `int`, `uint`, or `bool`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MapKey {
    Bool(bool),
    Int(i64),
    UInt(u64),
    String(Arc<str>),
}

impl MapKey {
    fn from_value(value: &Value) -> Result<Self, String> {
        match value {
            Value::Bool(b) => Ok(Self::Bool(*b)),
            Value::Int(i) => Ok(Self::Int(*i)),
            Value::UInt(u) => Ok(Self::UInt(*u)),
            Value::String(s) => Ok(Self::String(Arc::clone(s))),
            other => Err(format!("unsupported map key type: {}", other.kind_name())),
        }
    }

    fn to_value(&self) -> Value {
        match self {
            Self::Bool(b) => Value::Bool(*b),
            Self::Int(i) => Value::Int(*i),
            Self::UInt(u) => Value::UInt(*u),
            Self::String(s) => Value::String(Arc::clone(s)),
        }
    }
}

/// Runtime value of a CEL expression (reference-counted containers/strings so name reads are O(1)).
#[derive(Clone, Debug)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(Arc<str>),
    Bytes(Arc<[u8]>),
    List(Arc<Vec<Value>>),
    Map(Arc<BTreeMap<MapKey, Value>>),
}

impl Value {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::UInt(_) => "uint",
            Self::Float(_) => "double",
            Self::String(_) => "string",
            Self::Bytes(_) => "bytes",
            Self::List(_) => "list",
            Self::Map(_) => "map",
        }
    }
}

/// Literal AST node.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Literal {
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Not,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MacroKind {
    All,
    Exists,
    ExistsOne,
    Filter,
    Map,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Expr {
    Literal(Literal),
    Ident(String),
    Select {
        operand: Box<Expr>,
        field: String,
        test: bool,
    },
    Index {
        operand: Box<Expr>,
        index: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Conditional {
        cond: Box<Expr>,
        then_branch: Box<Expr>,
        else_branch: Box<Expr>,
    },
    Call {
        target: Option<Box<Expr>>,
        name: String,
        args: Vec<Expr>,
    },
    Comprehension {
        range: Box<Expr>,
        kind: MacroKind,
        iter_var: String,
        iter_var2: Option<String>,
        filter: Option<Box<Expr>>,
        body: Box<Expr>,
    },
    List(Vec<Expr>),
    Map(Vec<(Expr, Expr)>),
    /// A protobuf message literal (`Type{field: value}`), rejected by the checker.
    Struct,
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Ident(String),
    /// Unsigned integer literal (`42u`).
    UInt(u64),
    /// Raw unsigned magnitude of an unsuffixed integer literal (`42`, `0x10`, or `9223372036854775808`
    /// so unary `-9223372036854775808` parses to `i64::MIN`).
    IntMag(u64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    True,
    False,
    Null,
    In,
    AndAnd,
    OrOr,
    EqEq,
    BangEq,
    LtEq,
    GtEq,
    Bang,
    Lt,
    Gt,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Question,
    Colon,
    Dot,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
}

impl Token {
    fn display(&self) -> String {
        match self {
            Self::Ident(s) => s.clone(),
            Self::UInt(u) => format!("{u}u"),
            Self::IntMag(n) => n.to_string(),
            Self::Float(f) => f.to_string(),
            Self::String(s) => format!("{s:?}"),
            Self::Bytes(_) => "bytes".into(),
            Self::True => "true".into(),
            Self::False => "false".into(),
            Self::Null => "null".into(),
            Self::In => "in".into(),
            Self::AndAnd => "&&".into(),
            Self::OrOr => "||".into(),
            Self::EqEq => "==".into(),
            Self::BangEq => "!=".into(),
            Self::LtEq => "<=".into(),
            Self::GtEq => ">=".into(),
            Self::Bang => "!".into(),
            Self::Lt => "<".into(),
            Self::Gt => ">".into(),
            Self::Plus => "+".into(),
            Self::Minus => "-".into(),
            Self::Star => "*".into(),
            Self::Slash => "/".into(),
            Self::Percent => "%".into(),
            Self::Question => "?".into(),
            Self::Colon => ":".into(),
            Self::Dot => ".".into(),
            Self::Comma => ",".into(),
            Self::LParen => "(".into(),
            Self::RParen => ")".into(),
            Self::LBracket => "[".into(),
            Self::RBracket => "]".into(),
            Self::LBrace => "{".into(),
            Self::RBrace => "}".into(),
        }
    }
}

fn lex(source: &str) -> Result<Vec<Token>, String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        // Whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `// ...`
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Two-character operators
        if let Some(next) = bytes.get(i + 1).copied() {
            let two = match (b, next) {
                (b'&', b'&') => Some(Token::AndAnd),
                (b'|', b'|') => Some(Token::OrOr),
                (b'=', b'=') => Some(Token::EqEq),
                (b'!', b'=') => Some(Token::BangEq),
                (b'<', b'=') => Some(Token::LtEq),
                (b'>', b'=') => Some(Token::GtEq),
                _ => None,
            };
            if let Some(tok) = two {
                tokens.push(tok);
                i += 2;
                continue;
            }
        }
        // Leading-dot float literal (`.5`, `.25e2`)
        if b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
            let (tok, next) = lex_number(source, i)?;
            tokens.push(tok);
            i = next;
            continue;
        }
        // Single-character operators and delimiters
        let one = match b {
            b'!' => Some(Token::Bang),
            b'<' => Some(Token::Lt),
            b'>' => Some(Token::Gt),
            b'+' => Some(Token::Plus),
            b'-' => Some(Token::Minus),
            b'*' => Some(Token::Star),
            b'/' => Some(Token::Slash),
            b'%' => Some(Token::Percent),
            b'?' => Some(Token::Question),
            b':' => Some(Token::Colon),
            b'.' => Some(Token::Dot),
            b',' => Some(Token::Comma),
            b'(' => Some(Token::LParen),
            b')' => Some(Token::RParen),
            b'[' => Some(Token::LBracket),
            b']' => Some(Token::RBracket),
            b'{' => Some(Token::LBrace),
            b'}' => Some(Token::RBrace),
            _ => None,
        };
        if let Some(tok) = one {
            tokens.push(tok);
            i += 1;
            continue;
        }
        // String or bytes literal (plain or prefixed with r/R/b/B/rb/br)
        if b == b'"' || b == b'\'' {
            let (tok, next) = lex_string(source, i, false, false)?;
            tokens.push(tok);
            i = next;
            continue;
        }
        if let Some((raw, is_bytes, quote_pos)) = string_prefix(bytes, i) {
            let (tok, next) = lex_string(source, quote_pos, raw, is_bytes)?;
            tokens.push(tok);
            i = next;
            continue;
        }
        // Numbers
        if b.is_ascii_digit() {
            let (tok, next) = lex_number(source, i)?;
            tokens.push(tok);
            i = next;
            continue;
        }
        // Identifiers and keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &source[start..i];
            let tok = match word {
                "true" => Token::True,
                "false" => Token::False,
                "null" => Token::Null,
                "in" => Token::In,
                _ => Token::Ident(word.to_owned()),
            };
            tokens.push(tok);
            continue;
        }
        let ch = source[i..].chars().next().unwrap_or('?');
        return Err(format!("unexpected character `{ch}`"));
    }

    Ok(tokens)
}

/// Recognizes CEL string/bytes literal prefixes (`r`, `R`, `b`, `B`, `rb`, `br`, etc.) only when
/// immediately followed by `'` or `"`.
fn string_prefix(bytes: &[u8], i: usize) -> Option<(bool, bool, usize)> {
    let b0 = *bytes.get(i)?;
    let b1 = bytes.get(i + 1).copied();
    let b2 = bytes.get(i + 2).copied();
    let is_quote = |b: Option<u8>| matches!(b, Some(b'"' | b'\''));
    match (b0.to_ascii_lowercase(), b1.map(|c| c.to_ascii_lowercase())) {
        (b'r', _) if is_quote(b1) => Some((true, false, i + 1)),
        (b'b', _) if is_quote(b1) => Some((false, true, i + 1)),
        (b'r', Some(b'b')) | (b'b', Some(b'r')) if is_quote(b2) => Some((true, true, i + 2)),
        _ => None,
    }
}

fn lex_number(source: &str, start: usize) -> Result<(Token, usize), String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = start;

    // Hex integer: 0x... / 0X...
    if bytes[i] == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X')) {
        i += 2;
        let hex_start = i;
        while i < len && bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        if i == hex_start {
            return Err("invalid hex literal".into());
        }
        let hex = &source[hex_start..i];
        let unsigned = matches!(bytes.get(i), Some(b'u' | b'U'));
        if unsigned {
            i += 1;
        }
        if bytes.get(i).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_') {
            return Err("invalid numeric literal suffix".into());
        }
        let val = u64::from_str_radix(hex, 16).map_err(|_| "integer literal out of range".to_owned())?;
        return Ok((if unsigned { Token::UInt(val) } else { Token::IntMag(val) }, i));
    }

    let mut is_float = false;
    while i < len && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if bytes.get(i) == Some(&b'.') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
        is_float = true;
        i += 1;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        is_float = true;
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_start = i;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return Err("invalid float exponent".into());
        }
    }

    if is_float {
        if bytes.get(i).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_') {
            return Err("invalid float literal suffix".into());
        }
        let f: f64 = source[start..i].parse().map_err(|_| "invalid float literal".to_owned())?;
        if !f.is_finite() {
            return Err("float literal out of range".into());
        }
        return Ok((Token::Float(f), i));
    }

    let digits = &source[start..i];
    let unsigned = matches!(bytes.get(i), Some(b'u' | b'U'));
    if unsigned {
        i += 1;
    }
    if bytes.get(i).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_') {
        return Err("invalid numeric literal suffix".into());
    }
    let val: u64 = digits.parse().map_err(|_| "integer literal out of range".to_owned())?;
    Ok((if unsigned { Token::UInt(val) } else { Token::IntMag(val) }, i))
}

fn lex_string(source: &str, quote_pos: usize, raw: bool, is_bytes: bool) -> Result<(Token, usize), String> {
    let bytes = source.as_bytes();
    let quote = bytes[quote_pos];
    let triple = bytes.get(quote_pos + 1) == Some(&quote) && bytes.get(quote_pos + 2) == Some(&quote);
    let mut i = quote_pos + if triple { 3 } else { 1 };
    let len = bytes.len();
    let mut out_bytes = Vec::new();
    let mut out_str = String::new();

    while i < len {
        if triple {
            if bytes[i] == quote && bytes.get(i + 1) == Some(&quote) && bytes.get(i + 2) == Some(&quote) {
                let tok = if is_bytes { Token::Bytes(out_bytes) } else { Token::String(out_str) };
                return Ok((tok, i + 3));
            }
        } else {
            if bytes[i] == quote {
                let tok = if is_bytes { Token::Bytes(out_bytes) } else { Token::String(out_str) };
                return Ok((tok, i + 1));
            }
            if bytes[i] == b'\n' || bytes[i] == b'\r' {
                return Err("unterminated string literal".into());
            }
        }

        if !raw && bytes[i] == b'\\' {
            i += 1;
            if i >= len {
                return Err("unterminated escape sequence".into());
            }
            let esc = bytes[i];
            i += 1;
            match esc {
                b'\\' | b'"' | b'\'' | b'`' | b'?' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, esc),
                b'a' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, 0x07),
                b'b' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, 0x08),
                b'f' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, 0x0C),
                b'n' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, b'\n'),
                b'r' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, b'\r'),
                b't' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, b'\t'),
                b'v' => push_byte_or_char(is_bytes, &mut out_bytes, &mut out_str, 0x0B),
                b'x' | b'X' => {
                    let hex = source
                        .get(i..i + 2)
                        .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                        .ok_or_else(|| "invalid \\x escape".to_owned())?;
                    let val = u8::from_str_radix(hex, 16).map_err(|_| "invalid \\x escape".to_owned())?;
                    i += 2;
                    if is_bytes {
                        out_bytes.push(val);
                    } else {
                        out_str.push(char::from(val));
                    }
                }
                b'u' => {
                    if is_bytes {
                        return Err("\\u escape is not valid in bytes literal".into());
                    }
                    let hex = source
                        .get(i..i + 4)
                        .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                        .ok_or_else(|| "invalid \\u escape".to_owned())?;
                    let code = u32::from_str_radix(hex, 16).map_err(|_| "invalid \\u escape".to_owned())?;
                    let ch = char::from_u32(code).ok_or_else(|| "invalid Unicode scalar value".to_owned())?;
                    i += 4;
                    out_str.push(ch);
                }
                b'U' => {
                    if is_bytes {
                        return Err("\\U escape is not valid in bytes literal".into());
                    }
                    let hex = source
                        .get(i..i + 8)
                        .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                        .ok_or_else(|| "invalid \\U escape".to_owned())?;
                    let code = u32::from_str_radix(hex, 16).map_err(|_| "invalid \\U escape".to_owned())?;
                    let ch = char::from_u32(code).ok_or_else(|| "invalid Unicode scalar value".to_owned())?;
                    i += 8;
                    out_str.push(ch);
                }
                b'0'..=b'3' => {
                    let oct = source
                        .get(i - 1..i + 2)
                        .filter(|s| s.bytes().all(|b| matches!(b, b'0'..=b'7')))
                        .ok_or_else(|| "invalid octal escape".to_owned())?;
                    let val = u8::from_str_radix(oct, 8).map_err(|_| "invalid octal escape".to_owned())?;
                    i += 2;
                    if is_bytes {
                        out_bytes.push(val);
                    } else {
                        out_str.push(char::from(val));
                    }
                }
                _ => return Err(format!("unknown escape sequence `\\{}`", char::from(esc))),
            }
            continue;
        }

        let ch = source[i..].chars().next().ok_or_else(|| "unterminated string literal".to_owned())?;
        if is_bytes {
            let mut buf = [0u8; 4];
            out_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        } else {
            out_str.push(ch);
        }
        i += ch.len_utf8();
    }

    Err("unterminated string literal".into())
}

fn push_byte_or_char(is_bytes: bool, out_bytes: &mut Vec<u8>, out_str: &mut String, byte: u8) {
    if is_bytes {
        out_bytes.push(byte);
    } else {
        out_str.push(char::from(byte));
    }
}

// ---------------------------------------------------------------------------
// Recursive-descent parser (exact CEL operator precedence)
// ---------------------------------------------------------------------------

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_display(&self) -> String {
        self.peek().map_or_else(|| "end of input".into(), Token::display)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn eat(&mut self, expected: &Token) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Token) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!("expected `{}`, found `{}`", expected.display(), self.peek_display()))
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            Err("expression is nested too deeply".into())
        } else {
            Ok(())
        }
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// `Expr ::= ConditionalOr ('?' ConditionalOr ':' Expr)?`
    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let cond = self.parse_or()?;
        let res = if self.eat(&Token::Question) {
            let then_branch = self.parse_expr()?;
            self.expect(&Token::Colon)?;
            let else_branch = self.parse_expr()?;
            Ok(Expr::Conditional {
                cond: Box::new(cond),
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            })
        } else {
            Ok(cond)
        };
        self.leave();
        res
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat(&Token::OrOr) {
            let right = self.parse_and()?;
            left = Expr::Binary { op: BinaryOp::Or, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_relation()?;
        while self.eat(&Token::AndAnd) {
            let right = self.parse_relation()?;
            left = Expr::Binary { op: BinaryOp::And, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_relation(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_addition()?;
        loop {
            let op = match self.peek() {
                Some(Token::EqEq) => BinaryOp::Eq,
                Some(Token::BangEq) => BinaryOp::Ne,
                Some(Token::Lt) => BinaryOp::Lt,
                Some(Token::LtEq) => BinaryOp::Le,
                Some(Token::Gt) => BinaryOp::Gt,
                Some(Token::GtEq) => BinaryOp::Ge,
                Some(Token::In) => BinaryOp::In,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_addition()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_addition(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_multiplication()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_multiplication()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_multiplication(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinaryOp::Mul,
                Some(Token::Slash) => BinaryOp::Div,
                Some(Token::Percent) => BinaryOp::Mod,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_unary()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = match self.peek() {
            Some(Token::Bang) => {
                self.pos += 1;
                let operand = self.parse_unary()?;
                Ok(Expr::Unary { op: UnaryOp::Not, operand: Box::new(operand) })
            }
            Some(Token::Minus) => {
                self.pos += 1;
                // Fold `-9223372036854775808` directly into `i64::MIN` without overflow.
                if let Some(&Token::IntMag(mag)) = self.peek()
                    && mag == (i64::MAX as u64) + 1
                    && !matches!(self.tokens.get(self.pos + 1), Some(Token::Dot | Token::LBracket))
                {
                    self.pos += 1;
                    Ok(Expr::Literal(Literal::Int(i64::MIN)))
                } else {
                    let operand = self.parse_unary()?;
                    Ok(Expr::Unary { op: UnaryOp::Neg, operand: Box::new(operand) })
                }
            }
            _ => self.parse_member(),
        };
        self.leave();
        res
    }

    fn parse_member(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Token::Dot) => {
                    self.pos += 1;
                    let field = match self.next() {
                        Some(Token::Ident(name)) => name.clone(),
                        other => {
                            return Err(format!(
                                "expected field name after `.`, found `{}`",
                                other.map_or_else(|| "end of input".into(), Token::display)
                            ));
                        }
                    };
                    if self.eat(&Token::LParen) {
                        let args = self.parse_arg_list()?;
                        expr = build_method_or_macro(expr, field, args)?;
                    } else {
                        expr = Expr::Select { operand: Box::new(expr), field, test: false };
                    }
                }
                Some(Token::LBracket) => {
                    self.pos += 1;
                    let index = self.parse_expr()?;
                    self.expect(&Token::RBracket)?;
                    expr = Expr::Index { operand: Box::new(expr), index: Box::new(index) };
                }
                Some(Token::LBrace) if is_type_path(&expr) => {
                    // Protobuf message literal `Type{field: value}`: consume and mark as `Expr::Struct`.
                    self.pos += 1;
                    self.skip_struct_fields()?;
                    expr = Expr::Struct;
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let Some(tok) = self.next() else {
            return Err("unexpected end of expression".into());
        };
        match tok {
            Token::True => Ok(Expr::Literal(Literal::Bool(true))),
            Token::False => Ok(Expr::Literal(Literal::Bool(false))),
            Token::Null => Ok(Expr::Literal(Literal::Null)),
            Token::IntMag(n) => i64::try_from(*n)
                .map(|i| Expr::Literal(Literal::Int(i)))
                .map_err(|_| "integer literal out of range".to_owned()),
            Token::UInt(u) => Ok(Expr::Literal(Literal::UInt(*u))),
            Token::Float(f) => Ok(Expr::Literal(Literal::Float(*f))),
            Token::String(s) => Ok(Expr::Literal(Literal::String(s.clone()))),
            Token::Bytes(b) => Ok(Expr::Literal(Literal::Bytes(b.clone()))),
            Token::Ident(name) => {
                let name = name.clone();
                if self.eat(&Token::LParen) {
                    let args = self.parse_arg_list()?;
                    build_call_or_macro(name, args)
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            Token::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(inner)
            }
            Token::LBracket => {
                let mut items = Vec::new();
                if !self.eat(&Token::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if !self.eat(&Token::Comma) {
                            break;
                        }
                        if self.peek() == Some(&Token::RBracket) {
                            break;
                        }
                    }
                    self.expect(&Token::RBracket)?;
                }
                Ok(Expr::List(items))
            }
            Token::LBrace => {
                let mut entries = Vec::new();
                if !self.eat(&Token::RBrace) {
                    loop {
                        let key = self.parse_expr()?;
                        self.expect(&Token::Colon)?;
                        let value = self.parse_expr()?;
                        entries.push((key, value));
                        if !self.eat(&Token::Comma) {
                            break;
                        }
                        if self.peek() == Some(&Token::RBrace) {
                            break;
                        }
                    }
                    self.expect(&Token::RBrace)?;
                }
                Ok(Expr::Map(entries))
            }
            other => Err(format!("unexpected token `{}`", other.display())),
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        if !self.eat(&Token::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if !self.eat(&Token::Comma) {
                    break;
                }
                if self.peek() == Some(&Token::RParen) {
                    break;
                }
            }
            self.expect(&Token::RParen)?;
        }
        Ok(args)
    }

    fn skip_struct_fields(&mut self) -> Result<(), String> {
        if self.eat(&Token::RBrace) {
            return Ok(());
        }
        loop {
            match self.next() {
                Some(Token::Ident(_)) => {}
                other => {
                    return Err(format!(
                        "expected field name in message literal, found `{}`",
                        other.map_or_else(|| "end of input".into(), Token::display)
                    ));
                }
            }
            self.expect(&Token::Colon)?;
            let _ = self.parse_expr()?;
            if !self.eat(&Token::Comma) {
                break;
            }
            if self.peek() == Some(&Token::RBrace) {
                break;
            }
        }
        self.expect(&Token::RBrace)
    }
}

fn is_type_path(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Select { operand, test: false, .. } => is_type_path(operand),
        _ => false,
    }
}

fn build_call_or_macro(name: String, mut args: Vec<Expr>) -> Result<Expr, String> {
    if name == "has" {
        if args.len() != 1 {
            return Err("`has()` takes one field selection".into());
        }
        return match args.pop().unwrap() {
            Expr::Select { operand, field, test: false } => Ok(Expr::Select { operand, field, test: true }),
            _ => Err("`has()` requires a field selection like `has(request.field)`".into()),
        };
    }
    Ok(Expr::Call { target: None, name, args })
}

fn build_method_or_macro(target: Expr, name: String, mut args: Vec<Expr>) -> Result<Expr, String> {
    let kind = match name.as_str() {
        "all" => Some(MacroKind::All),
        "exists" => Some(MacroKind::Exists),
        "exists_one" | "existsOne" => Some(MacroKind::ExistsOne),
        "filter" => Some(MacroKind::Filter),
        "map" => Some(MacroKind::Map),
        _ => None,
    };
    let Some(kind) = kind else {
        return Ok(Expr::Call { target: Some(Box::new(target)), name, args });
    };
    let ident = |expr: Expr| -> Result<String, String> {
        match expr {
            Expr::Ident(v) => Ok(v),
            _ => Err(format!("`{name}()` requires a variable name")),
        }
    };
    match (kind, args.len()) {
        (MacroKind::All | MacroKind::Exists | MacroKind::ExistsOne | MacroKind::Filter | MacroKind::Map, 2) => {
            let body = args.pop().unwrap();
            let iter_var = ident(args.pop().unwrap())?;
            Ok(Expr::Comprehension {
                range: Box::new(target),
                kind,
                iter_var,
                iter_var2: None,
                filter: None,
                body: Box::new(body),
            })
        }
        (MacroKind::Map, 3) => {
            let body = args.pop().unwrap();
            let filter = args.pop().unwrap();
            let iter_var = ident(args.pop().unwrap())?;
            Ok(Expr::Comprehension {
                range: Box::new(target),
                kind,
                iter_var,
                iter_var2: None,
                filter: Some(Box::new(filter)),
                body: Box::new(body),
            })
        }
        (MacroKind::All | MacroKind::Exists | MacroKind::ExistsOne, 3) => {
            let body = args.pop().unwrap();
            let iter_var2 = ident(args.pop().unwrap())?;
            let iter_var = ident(args.pop().unwrap())?;
            Ok(Expr::Comprehension {
                range: Box::new(target),
                kind,
                iter_var,
                iter_var2: Some(iter_var2),
                filter: None,
                body: Box::new(body),
            })
        }
        _ => Err(format!("`{name}()` called with wrong number of arguments")),
    }
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

fn eval_expr<'a>(
    expr: &'a Expr,
    ctx: &Context,
    locals: &mut Vec<(&'a str, Value)>,
    depth: usize,
    budget: &mut Budget,
) -> Result<Value, String> {
    if depth > MAX_DEPTH {
        return Err("expression is nested too deeply".into());
    }
    budget.step(1)?;
    match expr {
        Expr::Literal(lit) => Ok(match lit {
            Literal::Bool(b) => Value::Bool(*b),
            Literal::Int(i) => Value::Int(*i),
            Literal::UInt(u) => Value::UInt(*u),
            Literal::Float(f) => Value::Float(*f),
            Literal::String(s) => {
                budget.alloc(s.len())?;
                Value::String(Arc::from(s.as_str()))
            }
            Literal::Bytes(b) => {
                budget.alloc(b.len())?;
                Value::Bytes(Arc::from(b.as_slice()))
            }
            Literal::Null => Value::Null,
        }),
        Expr::Ident(name) => {
            if let Some((_, val)) = locals.iter().rev().find(|(bound, _)| *bound == name.as_str()) {
                return Ok(val.clone());
            }
            ctx.vars.get(name).cloned().ok_or_else(|| format!("undeclared reference to `{name}`"))
        }
        Expr::Select { operand, field, test } => {
            let base = eval_expr(operand, ctx, locals, depth + 1, budget)?;
            let Value::Map(map) = base else {
                return Err(format!("cannot select field `{field}` on {}", base.kind_name()));
            };
            let key = MapKey::String(Arc::from(field.as_str()));
            if *test {
                Ok(Value::Bool(map.contains_key(&key)))
            } else {
                map.get(&key).cloned().ok_or_else(|| format!("no such key: {field}"))
            }
        }
        Expr::Index { operand, index } => {
            let base = eval_expr(operand, ctx, locals, depth + 1, budget)?;
            let idx = eval_expr(index, ctx, locals, depth + 1, budget)?;
            eval_index(&base, &idx)
        }
        Expr::Unary { op, operand } => {
            let val = eval_expr(operand, ctx, locals, depth + 1, budget)?;
            match (op, val) {
                (UnaryOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
                (UnaryOp::Not, other) => Err(format!("`!` cannot be applied to {}", other.kind_name())),
                (UnaryOp::Neg, Value::Int(i)) => {
                    i.checked_neg().map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
                }
                (UnaryOp::Neg, Value::Float(f)) => Ok(Value::Float(-f)),
                (UnaryOp::Neg, other) => Err(format!("`-` cannot be applied to {}", other.kind_name())),
            }
        }
        Expr::Binary { op: BinaryOp::And, left, right } => {
            match eval_expr(left, ctx, locals, depth + 1, budget) {
                Ok(Value::Bool(false)) => Ok(Value::Bool(false)),
                Ok(Value::Bool(true)) => match eval_expr(right, ctx, locals, depth + 1, budget)? {
                    Value::Bool(b) => Ok(Value::Bool(b)),
                    other => Err(format!("`&&` requires bool, got {}", other.kind_name())),
                },
                Ok(other) => Err(format!("`&&` requires bool, got {}", other.kind_name())),
                Err(err) => {
                    if budget.exhausted() {
                        return Err(err);
                    }
                    match eval_expr(right, ctx, locals, depth + 1, budget) {
                        Ok(Value::Bool(false)) => Ok(Value::Bool(false)),
                        Err(rhs_err) if budget.exhausted() => Err(rhs_err),
                        _ => Err(err),
                    }
                }
            }
        }
        Expr::Binary { op: BinaryOp::Or, left, right } => {
            match eval_expr(left, ctx, locals, depth + 1, budget) {
                Ok(Value::Bool(true)) => Ok(Value::Bool(true)),
                Ok(Value::Bool(false)) => match eval_expr(right, ctx, locals, depth + 1, budget)? {
                    Value::Bool(b) => Ok(Value::Bool(b)),
                    other => Err(format!("`||` requires bool, got {}", other.kind_name())),
                },
                Ok(other) => Err(format!("`||` requires bool, got {}", other.kind_name())),
                Err(err) => {
                    if budget.exhausted() {
                        return Err(err);
                    }
                    match eval_expr(right, ctx, locals, depth + 1, budget) {
                        Ok(Value::Bool(true)) => Ok(Value::Bool(true)),
                        Err(rhs_err) if budget.exhausted() => Err(rhs_err),
                        _ => Err(err),
                    }
                }
            }
        }
        Expr::Binary { op, left, right } => {
            let lhs = eval_expr(left, ctx, locals, depth + 1, budget)?;
            let rhs = eval_expr(right, ctx, locals, depth + 1, budget)?;
            eval_binary(*op, &lhs, &rhs, budget)
        }
        Expr::Conditional { cond, then_branch, else_branch } => {
            match eval_expr(cond, ctx, locals, depth + 1, budget)? {
                Value::Bool(true) => eval_expr(then_branch, ctx, locals, depth + 1, budget),
                Value::Bool(false) => eval_expr(else_branch, ctx, locals, depth + 1, budget),
                other => Err(format!("`? :` condition requires bool, got {}", other.kind_name())),
            }
        }
        Expr::Call { target, name, args } => {
            let target_val = match target {
                Some(t) => Some(eval_expr(t, ctx, locals, depth + 1, budget)?),
                None => None,
            };
            let mut arg_vals = Vec::with_capacity(args.len());
            for arg in args {
                arg_vals.push(eval_expr(arg, ctx, locals, depth + 1, budget)?);
            }
            eval_call(target_val.as_ref(), name, &arg_vals, ctx, budget)
        }
        Expr::Comprehension { range, kind, iter_var, iter_var2, filter, body } => {
            let container = eval_expr(range, ctx, locals, depth + 1, budget)?;
            eval_comprehension(
                container,
                *kind,
                iter_var.as_str(),
                iter_var2.as_deref(),
                filter.as_deref(),
                body,
                ctx,
                locals,
                depth + 1,
                budget,
            )
        }
        Expr::List(items) => {
            budget.alloc(items.len().saturating_mul(std::mem::size_of::<Value>()))?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_expr(item, ctx, locals, depth + 1, budget)?);
            }
            Ok(Value::List(Arc::new(out)))
        }
        Expr::Map(entries) => {
            budget.alloc(entries.len().saturating_mul(std::mem::size_of::<(MapKey, Value)>()))?;
            let mut map = BTreeMap::new();
            for (k_expr, v_expr) in entries {
                let k = eval_expr(k_expr, ctx, locals, depth + 1, budget)?;
                let v = eval_expr(v_expr, ctx, locals, depth + 1, budget)?;
                if map_get(&map, &k).is_some() {
                    return Err("duplicate map key".into());
                }
                let key = MapKey::from_value(&k)?;
                map.insert(key, v);
            }
            Ok(Value::Map(Arc::new(map)))
        }
        Expr::Struct => Err("message literals are not supported".into()),
    }
}

fn eval_index(base: &Value, index: &Value) -> Result<Value, String> {
    match base {
        Value::List(items) => {
            let idx = match index {
                Value::Int(i) => usize::try_from(*i).ok(),
                Value::UInt(u) => usize::try_from(*u).ok(),
                other => return Err(format!("list index must be an integer, got {}", other.kind_name())),
            };
            idx.and_then(|i| items.get(i).cloned())
                .ok_or_else(|| "list index out of bounds".to_owned())
        }
        Value::Map(map) => map_get(map, index).cloned().ok_or_else(|| "no such key".to_owned()),
        other => Err(format!("cannot index {}", other.kind_name())),
    }
}

fn map_get<'a>(map: &'a BTreeMap<MapKey, Value>, key: &Value) -> Option<&'a Value> {
    match key {
        Value::String(s) => map.get(&MapKey::String(Arc::clone(s))),
        Value::Bool(b) => map.get(&MapKey::Bool(*b)),
        Value::Int(i) => map
            .get(&MapKey::Int(*i))
            .or_else(|| u64::try_from(*i).ok().and_then(|u| map.get(&MapKey::UInt(u)))),
        Value::UInt(u) => map
            .get(&MapKey::UInt(*u))
            .or_else(|| i64::try_from(*u).ok().and_then(|i| map.get(&MapKey::Int(i)))),
        _ => None,
    }
}

fn eval_binary(op: BinaryOp, lhs: &Value, rhs: &Value, budget: &mut Budget) -> Result<Value, String> {
    match op {
        BinaryOp::Eq => Ok(Value::Bool(values_equal(lhs, rhs, budget)?)),
        BinaryOp::Ne => Ok(Value::Bool(!values_equal(lhs, rhs, budget)?)),
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            let ord = compare_values(lhs, rhs)?;
            let holds = match (op, ord) {
                (_, None) => false, // NaN ordering is always false
                (BinaryOp::Lt, Some(Ordering::Less)) => true,
                (BinaryOp::Le, Some(Ordering::Less | Ordering::Equal)) => true,
                (BinaryOp::Gt, Some(Ordering::Greater)) => true,
                (BinaryOp::Ge, Some(Ordering::Greater | Ordering::Equal)) => true,
                _ => false,
            };
            Ok(Value::Bool(holds))
        }
        BinaryOp::In => match rhs {
            Value::List(items) => {
                for item in items.iter() {
                    budget.step(1)?;
                    if values_equal(lhs, item, budget)? {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            Value::Map(map) => Ok(Value::Bool(map_get(map, lhs).is_some())),
            Value::String(haystack) => match lhs {
                Value::String(needle) => {
                    budget.step(1 + haystack.len() / 64)?;
                    Ok(Value::Bool(haystack.contains(needle.as_ref())))
                }
                other => Err(format!("cannot check {} in string", other.kind_name())),
            },
            other => Err(format!("`in` requires list or map, got {}", other.kind_name())),
        },
        BinaryOp::Add => match (lhs, rhs) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_add(*b).map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
            }
            (Value::UInt(a), Value::UInt(b)) => {
                a.checked_add(*b).map(Value::UInt).ok_or_else(|| "unsigned integer overflow".to_owned())
            }
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::String(a), Value::String(b)) => {
                let total = a.len().saturating_add(b.len());
                budget.alloc(total)?;
                budget.step(1 + total / 64)?;
                let mut out = String::with_capacity(total);
                out.push_str(a);
                out.push_str(b);
                Ok(Value::String(Arc::from(out)))
            }
            (Value::Bytes(a), Value::Bytes(b)) => {
                let total = a.len().saturating_add(b.len());
                budget.alloc(total)?;
                budget.step(1 + total / 64)?;
                let mut out = Vec::with_capacity(total);
                out.extend_from_slice(a);
                out.extend_from_slice(b);
                Ok(Value::Bytes(Arc::from(out)))
            }
            (Value::List(a), Value::List(b)) => {
                let total = a.len().saturating_add(b.len());
                budget.step(total)?;
                budget.alloc(total.saturating_mul(std::mem::size_of::<Value>()))?;
                let mut out = Vec::with_capacity(total);
                out.extend(a.iter().cloned());
                out.extend(b.iter().cloned());
                Ok(Value::List(Arc::new(out)))
            }
            _ => Err(format!("cannot add {} and {}", lhs.kind_name(), rhs.kind_name())),
        },
        BinaryOp::Sub => match (lhs, rhs) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_sub(*b).map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
            }
            (Value::UInt(a), Value::UInt(b)) => {
                a.checked_sub(*b).map(Value::UInt).ok_or_else(|| "unsigned integer overflow".to_owned())
            }
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a - b)),
            _ => Err(format!("cannot subtract {} and {}", lhs.kind_name(), rhs.kind_name())),
        },
        BinaryOp::Mul => match (lhs, rhs) {
            (Value::Int(a), Value::Int(b)) => {
                a.checked_mul(*b).map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
            }
            (Value::UInt(a), Value::UInt(b)) => {
                a.checked_mul(*b).map(Value::UInt).ok_or_else(|| "unsigned integer overflow".to_owned())
            }
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a * b)),
            _ => Err(format!("cannot multiply {} and {}", lhs.kind_name(), rhs.kind_name())),
        },
        BinaryOp::Div => match (lhs, rhs) {
            (Value::Int(_), Value::Int(0)) | (Value::UInt(_), Value::UInt(0)) => {
                Err("division by zero".into())
            }
            (Value::Int(a), Value::Int(b)) => {
                a.checked_div(*b).map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
            }
            (Value::UInt(a), Value::UInt(b)) => Ok(Value::UInt(a / b)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a / b)),
            _ => Err(format!("cannot divide {} by {}", lhs.kind_name(), rhs.kind_name())),
        },
        BinaryOp::Mod => match (lhs, rhs) {
            (Value::Int(_), Value::Int(0)) | (Value::UInt(_), Value::UInt(0)) => {
                Err("modulo by zero".into())
            }
            (Value::Int(a), Value::Int(b)) => {
                a.checked_rem(*b).map(Value::Int).ok_or_else(|| "integer overflow".to_owned())
            }
            (Value::UInt(a), Value::UInt(b)) => Ok(Value::UInt(a % b)),
            _ => Err(format!("cannot compute {} % {}", lhs.kind_name(), rhs.kind_name())),
        },
        BinaryOp::And | BinaryOp::Or => unreachable!("handled with short-circuiting"),
    }
}

fn eval_call(target: Option<&Value>, name: &str, args: &[Value], ctx: &Context, budget: &mut Budget) -> Result<Value, String> {
    // Custom functions registered on `Context` (estimate helpers).
    if target.is_none()
        && let Some(func) = ctx.funcs.get(name)
    {
        return func(args, budget);
    }

    match (target, name) {
        (Some(receiver), "size") if args.is_empty() => eval_size(receiver, budget),
        (None, "size") if args.len() == 1 => eval_size(&args[0], budget),
        (Some(Value::String(s)), "contains") if args.len() == 1 => match &args[0] {
            Value::String(sub) => {
                budget.step(1 + s.len() / 64)?;
                Ok(Value::Bool(s.contains(sub.as_ref())))
            }
            other => Err(format!("contains() expects string, got {}", other.kind_name())),
        },
        (Some(Value::String(s)), "startsWith") if args.len() == 1 => match &args[0] {
            Value::String(pre) => {
                budget.step(1 + pre.len() / 64)?;
                Ok(Value::Bool(s.starts_with(pre.as_ref())))
            }
            other => Err(format!("startsWith() expects string, got {}", other.kind_name())),
        },
        (Some(Value::String(s)), "endsWith") if args.len() == 1 => match &args[0] {
            Value::String(suf) => {
                budget.step(1 + suf.len() / 64)?;
                Ok(Value::Bool(s.ends_with(suf.as_ref())))
            }
            other => Err(format!("endsWith() expects string, got {}", other.kind_name())),
        },
        (None, "int") if args.len() == 1 => eval_int(&args[0]),
        (None, "uint") if args.len() == 1 => eval_uint(&args[0]),
        (None, "double") if args.len() == 1 => eval_double(&args[0]),
        (None, "string") if args.len() == 1 => eval_string(&args[0], budget),
        (None, "bool") if args.len() == 1 => eval_bool(&args[0]),
        (None, "min") => eval_minmax(args, Ordering::Less, budget),
        (None, "max") => eval_minmax(args, Ordering::Greater, budget),
        _ => Err(format!("unknown function `{name}`")),
    }
}

fn eval_size(val: &Value, budget: &mut Budget) -> Result<Value, String> {
    match val {
        Value::String(s) => {
            budget.step(1 + s.len() / 64)?;
            Ok(Value::Int(s.chars().count() as i64))
        }
        Value::Bytes(b) => Ok(Value::Int(b.len() as i64)),
        Value::List(items) => Ok(Value::Int(items.len() as i64)),
        Value::Map(map) => Ok(Value::Int(map.len() as i64)),
        other => Err(format!("size() cannot be called on {}", other.kind_name())),
    }
}

fn eval_int(val: &Value) -> Result<Value, String> {
    match val {
        Value::Int(i) => Ok(Value::Int(*i)),
        Value::UInt(u) => i64::try_from(*u)
            .map(Value::Int)
            .map_err(|_| "uint out of int range".to_owned()),
        Value::Float(f) => {
            if !f.is_finite() || *f < -9_223_372_036_854_775_808.0 || *f >= 9_223_372_036_854_775_808.0 {
                return Err("double out of int range".into());
            }
            Ok(Value::Int(f.trunc() as i64))
        }
        Value::String(s) => s
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| format!("cannot parse `{s}` as int")),
        other => Err(format!("cannot convert {} to int", other.kind_name())),
    }
}

fn eval_uint(val: &Value) -> Result<Value, String> {
    match val {
        Value::UInt(u) => Ok(Value::UInt(*u)),
        Value::Int(i) => u64::try_from(*i)
            .map(Value::UInt)
            .map_err(|_| "int out of uint range".to_owned()),
        Value::Float(f) => {
            if !f.is_finite() || *f < 0.0 || *f >= 18_446_744_073_709_551_616.0 {
                return Err("double out of uint range".into());
            }
            Ok(Value::UInt(f.trunc() as u64))
        }
        Value::String(s) => s
            .parse::<u64>()
            .map(Value::UInt)
            .map_err(|_| format!("cannot parse `{s}` as uint")),
        other => Err(format!("cannot convert {} to uint", other.kind_name())),
    }
}

fn eval_double(val: &Value) -> Result<Value, String> {
    match val {
        Value::Float(f) => Ok(Value::Float(*f)),
        Value::Int(i) => Ok(Value::Float(*i as f64)),
        Value::UInt(u) => Ok(Value::Float(*u as f64)),
        Value::String(s) => s
            .parse::<f64>()
            .map(Value::Float)
            .map_err(|_| format!("cannot parse `{s}` as double")),
        other => Err(format!("cannot convert {} to double", other.kind_name())),
    }
}

fn eval_string(val: &Value, budget: &mut Budget) -> Result<Value, String> {
    match val {
        Value::String(s) => Ok(Value::String(Arc::clone(s))),
        Value::Int(i) => {
            let s = i.to_string();
            budget.alloc(s.len())?;
            Ok(Value::String(Arc::from(s)))
        }
        Value::UInt(u) => {
            let s = u.to_string();
            budget.alloc(s.len())?;
            Ok(Value::String(Arc::from(s)))
        }
        Value::Float(f) => {
            let s = f.to_string();
            budget.alloc(s.len())?;
            Ok(Value::String(Arc::from(s)))
        }
        Value::Bool(b) => {
            let s = b.to_string();
            budget.alloc(s.len())?;
            Ok(Value::String(Arc::from(s)))
        }
        Value::Bytes(b) => {
            budget.alloc(b.len())?;
            std::str::from_utf8(b)
                .map(|s| Value::String(Arc::from(s)))
                .map_err(|_| "bytes are not valid UTF-8".to_owned())
        }
        other => Err(format!("cannot convert {} to string", other.kind_name())),
    }
}

fn eval_bool(val: &Value) -> Result<Value, String> {
    match val {
        Value::Bool(b) => Ok(Value::Bool(*b)),
        Value::String(s) => match s.as_ref() {
            "1" | "t" | "T" | "TRUE" | "true" | "True" => Ok(Value::Bool(true)),
            "0" | "f" | "F" | "FALSE" | "false" | "False" => Ok(Value::Bool(false)),
            _ => Err(format!("cannot parse `{s}` as bool")),
        },
        other => Err(format!("cannot convert {} to bool", other.kind_name())),
    }
}

fn eval_minmax(args: &[Value], want: Ordering, budget: &mut Budget) -> Result<Value, String> {
    let items: &[Value] = match args {
        [Value::List(list)] => list.as_slice(),
        _ => args,
    };
    let Some((first, rest)) = items.split_first() else {
        return Err("min/max requires at least one argument".into());
    };
    let mut best = first;
    for item in rest {
        budget.step(1)?;
        if compare_values(item, best)? == Some(want) {
            best = item;
        }
    }
    Ok(best.clone())
}

#[allow(clippy::too_many_arguments)]
fn eval_comprehension<'a>(
    container: Value,
    kind: MacroKind,
    iter_var: &'a str,
    iter_var2: Option<&'a str>,
    filter: Option<&'a Expr>,
    body: &'a Expr,
    ctx: &Context,
    locals: &mut Vec<(&'a str, Value)>,
    depth: usize,
    budget: &mut Budget,
) -> Result<Value, String> {
    enum Entries<'c> {
        List { items: &'c [Value], idx: usize, two_var: bool },
        Map { iter: std::collections::btree_map::Iter<'c, MapKey, Value>, two_var: bool },
    }

    impl Iterator for Entries<'_> {
        type Item = (Value, Option<Value>);

        fn next(&mut self) -> Option<Self::Item> {
            match self {
                Entries::List { items, idx, two_var } => {
                    let item = items.get(*idx)?;
                    let cur = *idx;
                    *idx += 1;
                    if *two_var {
                        Some((Value::Int(cur as i64), Some(item.clone())))
                    } else {
                        Some((item.clone(), None))
                    }
                }
                Entries::Map { iter, two_var } => {
                    let (k, v) = iter.next()?;
                    if *two_var {
                        Some((k.to_value(), Some(v.clone())))
                    } else {
                        Some((k.to_value(), None))
                    }
                }
            }
        }
    }

    let two_var = iter_var2.is_some();
    let mut entries = match &container {
        Value::List(items) => Entries::List { items: items.as_slice(), idx: 0, two_var },
        Value::Map(map) => Entries::Map { iter: map.iter(), two_var },
        other => return Err(format!("comprehension requires list or map, got {}", other.kind_name())),
    };

    let push_pair = |locals: &mut Vec<(&'a str, Value)>, first: Value, second: Option<Value>| {
        locals.push((iter_var, first));
        if let (Some(v2), Some(val2)) = (iter_var2, second) {
            locals.push((v2, val2));
        }
    };
    let pop_pair = |locals: &mut Vec<(&'a str, Value)>| {
        if iter_var2.is_some() {
            locals.pop();
        }
        locals.pop();
    };

    match kind {
        MacroKind::All => {
            let mut first_err: Option<String> = None;
            for (first, second) in &mut entries {
                budget.step(1)?;
                push_pair(locals, first, second);
                let step = eval_expr(body, ctx, locals, depth + 1, budget);
                pop_pair(locals);
                match step {
                    Ok(Value::Bool(false)) => return Ok(Value::Bool(false)),
                    Ok(Value::Bool(true)) => {}
                    Ok(other) => {
                        first_err.get_or_insert_with(|| format!("`all()` predicate must return bool, got {}", other.kind_name()));
                    }
                    Err(e) => {
                        if budget.exhausted() {
                            return Err(e);
                        }
                        first_err.get_or_insert(e);
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(Value::Bool(true)),
            }
        }
        MacroKind::Exists => {
            let mut first_err: Option<String> = None;
            for (first, second) in &mut entries {
                budget.step(1)?;
                push_pair(locals, first, second);
                let step = eval_expr(body, ctx, locals, depth + 1, budget);
                pop_pair(locals);
                match step {
                    Ok(Value::Bool(true)) => return Ok(Value::Bool(true)),
                    Ok(Value::Bool(false)) => {}
                    Ok(other) => {
                        first_err.get_or_insert_with(|| format!("`exists()` predicate must return bool, got {}", other.kind_name()));
                    }
                    Err(e) => {
                        if budget.exhausted() {
                            return Err(e);
                        }
                        first_err.get_or_insert(e);
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(Value::Bool(false)),
            }
        }
        MacroKind::ExistsOne => {
            let mut count = 0usize;
            for (first, second) in &mut entries {
                budget.step(1)?;
                push_pair(locals, first, second);
                let step = eval_expr(body, ctx, locals, depth + 1, budget);
                pop_pair(locals);
                match step? {
                    Value::Bool(true) => count += 1,
                    Value::Bool(false) => {}
                    other => {
                        return Err(format!("`exists_one()` predicate must return bool, got {}", other.kind_name()));
                    }
                }
            }
            Ok(Value::Bool(count == 1))
        }
        MacroKind::Filter => {
            let mut out = Vec::new();
            for (first, second) in &mut entries {
                budget.step(1)?;
                let keep_val = first.clone();
                push_pair(locals, first, second);
                let step = eval_expr(body, ctx, locals, depth + 1, budget);
                pop_pair(locals);
                match step? {
                    Value::Bool(true) => {
                        budget.alloc(std::mem::size_of::<Value>())?;
                        out.push(keep_val);
                    }
                    Value::Bool(false) => {}
                    other => {
                        return Err(format!("`filter()` predicate must return bool, got {}", other.kind_name()));
                    }
                }
            }
            Ok(Value::List(Arc::new(out)))
        }
        MacroKind::Map => {
            let mut out = Vec::new();
            for (first, second) in &mut entries {
                budget.step(1)?;
                push_pair(locals, first, second);
                let include = match filter {
                    Some(pred) => match eval_expr(pred, ctx, locals, depth + 1, budget) {
                        Ok(Value::Bool(b)) => Ok(b),
                        Ok(other) => Err(format!("`map()` filter must return bool, got {}", other.kind_name())),
                        Err(e) => Err(e),
                    },
                    None => Ok(true),
                };
                let step = match include {
                    Ok(true) => eval_expr(body, ctx, locals, depth + 1, budget).map(Some),
                    Ok(false) => Ok(None),
                    Err(e) => Err(e),
                };
                pop_pair(locals);
                if let Some(mapped) = step? {
                    budget.alloc(std::mem::size_of::<Value>())?;
                    out.push(mapped);
                }
            }
            Ok(Value::List(Arc::new(out)))
        }
    }
}

// ---------------------------------------------------------------------------
// Exact CEL equality & ordering (including heterogeneous numeric comparisons)
// ---------------------------------------------------------------------------

fn values_equal(a: &Value, b: &Value, budget: &mut Budget) -> Result<bool, String> {
    budget.step(1)?;
    match (a, b) {
        (Value::Null, Value::Null) => Ok(true),
        (Value::Bool(x), Value::Bool(y)) => Ok(x == y),
        (Value::String(x), Value::String(y)) => Ok(x == y),
        (Value::Bytes(x), Value::Bytes(y)) => Ok(x == y),
        (Value::Int(x), Value::Int(y)) => Ok(x == y),
        (Value::UInt(x), Value::UInt(y)) => Ok(x == y),
        (Value::Float(x), Value::Float(y)) => Ok(x == y),
        (Value::Int(x), Value::UInt(y)) => Ok(u64::try_from(*x).is_ok_and(|x| x == *y)),
        (Value::UInt(x), Value::Int(y)) => Ok(u64::try_from(*y).is_ok_and(|y| *x == y)),
        (Value::Int(x), Value::Float(y)) => Ok(cmp_int_float(*x, *y) == Some(Ordering::Equal)),
        (Value::Float(x), Value::Int(y)) => Ok(cmp_int_float(*y, *x) == Some(Ordering::Equal)),
        (Value::UInt(x), Value::Float(y)) => Ok(cmp_uint_float(*x, *y) == Some(Ordering::Equal)),
        (Value::Float(x), Value::UInt(y)) => Ok(cmp_uint_float(*y, *x) == Some(Ordering::Equal)),
        (Value::List(x), Value::List(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (l, r) in x.iter().zip(y.iter()) {
                if !values_equal(l, r, budget)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::Map(x), Value::Map(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (k, v) in x.iter() {
                let Some(rv) = map_get(y, &k.to_value()) else {
                    return Ok(false);
                };
                if !values_equal(v, rv, budget)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn compare_values(a: &Value, b: &Value) -> Result<Option<Ordering>, String> {
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => Ok(Some(x.cmp(y))),
        (Value::String(x), Value::String(y)) => Ok(Some(x.cmp(y))),
        (Value::Bytes(x), Value::Bytes(y)) => Ok(Some(x.cmp(y))),
        (Value::Int(x), Value::Int(y)) => Ok(Some(x.cmp(y))),
        (Value::UInt(x), Value::UInt(y)) => Ok(Some(x.cmp(y))),
        (Value::Float(x), Value::Float(y)) => Ok(x.partial_cmp(y)),
        (Value::Int(x), Value::UInt(y)) => Ok(Some(match u64::try_from(*x) {
            Ok(xu) => xu.cmp(y),
            Err(_) => Ordering::Less,
        })),
        (Value::UInt(x), Value::Int(y)) => Ok(Some(match u64::try_from(*y) {
            Ok(yu) => x.cmp(&yu),
            Err(_) => Ordering::Greater,
        })),
        (Value::Int(x), Value::Float(y)) => Ok(cmp_int_float(*x, *y)),
        (Value::Float(x), Value::Int(y)) => Ok(cmp_int_float(*y, *x).map(Ordering::reverse)),
        (Value::UInt(x), Value::Float(y)) => Ok(cmp_uint_float(*x, *y)),
        (Value::Float(x), Value::UInt(y)) => Ok(cmp_uint_float(*y, *x).map(Ordering::reverse)),
        _ => Err(format!("cannot compare {} and {}", a.kind_name(), b.kind_name())),
    }
}

fn cmp_int_float(i: i64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f < -9_223_372_036_854_775_808.0 {
        return Some(Ordering::Greater);
    }
    if f >= 9_223_372_036_854_775_808.0 {
        return Some(Ordering::Less);
    }
    let trunc = f.trunc() as i64;
    match i.cmp(&trunc) {
        Ordering::Equal => 0.0_f64.partial_cmp(&f.fract()),
        ord => Some(ord),
    }
}

fn cmp_uint_float(u: u64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f < 0.0 {
        return Some(Ordering::Greater);
    }
    if f >= 18_446_744_073_709_551_616.0 {
        return Some(Ordering::Less);
    }
    let trunc = f.trunc() as u64;
    match u.cmp(&trunc) {
        Ordering::Equal => 0.0_f64.partial_cmp(&f.fract()),
        ord => Some(ord),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(src: &str) -> Result<Value, String> {
        Program::parse(src)?.eval(&Context::default())
    }

    fn eval_bool(src: &str) -> bool {
        match eval(src).expect(src) {
            Value::Bool(b) => b,
            other => panic!("{src}: expected bool, got {other:?}"),
        }
    }

    fn eval_int(src: &str) -> i64 {
        match eval(src).expect(src) {
            Value::Int(i) => i,
            other => panic!("{src}: expected int, got {other:?}"),
        }
    }

    fn eval_f64(src: &str) -> f64 {
        match eval(src).expect(src) {
            Value::Float(f) => f,
            other => panic!("{src}: expected float, got {other:?}"),
        }
    }

    #[test]
    fn precedence_and_arithmetic() {
        assert_eq!(eval_int("1 + 2 * 3"), 7);
        assert_eq!(eval_int("(1 + 2) * 3"), 9);
        assert_eq!(eval_int("10 - 3 - 2"), 5);
        assert_eq!(eval_int("20 / 3"), 6);
        assert_eq!(eval_int("20 % 3"), 2);
        assert_eq!(eval_int("-5 + 3"), -2);
        assert_eq!(eval_int("--5"), 5);
        assert_eq!(eval_int("-9223372036854775808"), i64::MIN);
        assert_eq!(eval_int("0x10 + 4"), 20);
        assert!((eval_f64("1.5 + .5 * 2.0") - 2.5).abs() < 1e-12);
        assert!((eval_f64("1e6 / 2.0") - 500_000.0).abs() < 1e-12);
        assert!(eval_bool("true || false && false"));
        assert!(!eval_bool("(true || false) && false"));
        assert!(eval_bool("!false && true"));
        assert!(eval_bool("!!true"));
        assert_eq!(eval_int("false ? 1 : true ? 2 : 3"), 2);
        assert_eq!(eval_int("true ? (false ? 1 : 2) : 3"), 2);
        assert_eq!(eval_int("true ? false ? 1 : 2 : 3"), 2);
    }

    #[test]
    fn short_circuiting() {
        assert!(!eval_bool("false && (1 / 0 == 0)"));
        assert!(eval_bool("true || (1 / 0 == 0)"));
        assert!(!eval_bool("(1 / 0 == 0) && false"));
        assert!(eval_bool("(1 / 0 == 0) || true"));
        assert_eq!(eval_int("true ? 42 : (1 / 0)"), 42);
        assert_eq!(eval_int("false ? (1 / 0) : 42"), 42);
        assert!(eval("true && (1 / 0 == 0)").is_err());
        assert!(eval("false || (1 / 0 == 0)").is_err());
    }

    #[test]
    fn literals_strings_and_containers() {
        assert!(eval_bool(r#""hello\nworld" == 'hello\nworld'"#));
        assert!(eval_bool(r#"r"\n" == "\\n""#));
        assert!(eval_bool(r#""""line1
line2""" == "line1\nline2""#));
        assert!(eval_bool(r#""\x41\u00e9" == "Aé""#));
        assert!(eval_bool("null == null"));
        assert!(eval_bool("null != false"));
        assert!(eval_bool("null != 0"));
        assert!(eval_bool("[1, 2, 3,][1] == 2"));
        assert!(eval_bool(r#"{"a": 1, "b": 2,}["b"] == 2"#));
        assert!(eval_bool(r#"{"a": 1}.a == 1"#));
        assert!(eval_bool("2 in [1, 2, 3]"));
        assert!(!eval_bool("4 in [1, 2, 3]"));
        assert!(eval_bool(r#""a" in {"a": 1}"#));
        assert!(eval_bool("([1, 2] + [3, 4]) == [1, 2, 3, 4]"));
        assert!(eval_bool(r#""foo" + "bar" == "foobar""#));
    }

    #[test]
    fn heterogeneous_numeric_comparisons() {
        assert!(eval_bool("0.4 > 0"));
        assert!(eval_bool("0 < 0.4"));
        assert!(eval_bool("1 == 1.0"));
        assert!(eval_bool("1u == 1"));
        assert!(eval_bool("1u == 1.0"));
        assert!(eval_bool("-1 < 0u"));
        assert!(eval_bool("9007199254740993 != 9007199254740992.0"));
        assert!(eval_bool("9007199254740993 > 9007199254740992.0"));
        assert!(!eval_bool("9223372036854775807 == 9223372036854775808.0"));
        assert!(eval_bool("9223372036854775807 < 9223372036854775808.0"));
        // Arithmetic rejects mixed int/float per CEL spec.
        assert!(eval("1 + 1.0").is_err());
        assert!(eval("1.0 % 2.0").is_err());
        assert!(eval("1 / 0").is_err());
        assert!(eval("1 % 0").is_err());
    }

    #[test]
    fn builtins_and_macros() {
        // Unicode code point count for size()
        assert_eq!(eval_int(r#"size("héllo")"#), 5);
        assert_eq!(eval_int(r#""héllo".size()"#), 5);
        assert_eq!(eval_int("size([1, 2, 3])"), 3);
        assert_eq!(eval_int(r#"size({"a": 1, "b": 2})"#), 2);
        assert!(eval_bool(r#""hello world".contains("world")"#));
        assert!(eval_bool(r#""hello".startsWith("he")"#));
        assert!(eval_bool(r#""hello".endsWith("lo")"#));
        assert_eq!(eval_int("int(1.9)"), 1);
        assert_eq!(eval_int("int(-1.9)"), -1);
        assert_eq!(eval_int(r#"int("42")"#), 42);
        assert!((eval_f64(r#"double("1.7")"#) - 1.7).abs() < 1e-12);
        assert!((eval_f64("double(8)") - 8.0).abs() < 1e-12);
        assert!(eval_bool(r#"string(42) == "42""#));
        assert!(eval_bool(r#"bool("true") && !bool("false")"#));
        assert!(eval_bool(r#"has({"a": 1}.a) && !has({"a": 1}.b)"#));
        assert!(eval_bool("[1, 2, 3].all(x, x > 0)"));
        assert!(!eval_bool("[1, 0, 3].all(x, x > 0)"));
        assert!(eval_bool("[].all(x, x > 0)"));
        assert!(eval_bool("[1, 2, 3].exists(x, x == 2)"));
        assert!(!eval_bool("[].exists(x, x == 2)"));
        assert!(eval_bool("[1, 2, 3].exists_one(x, x == 2)"));
        assert!(!eval_bool("[1, 2, 2].exists_one(x, x == 2)"));
        assert!(eval_bool("[1, 2, 3, 4].filter(x, x % 2 == 0) == [2, 4]"));
        assert!(eval_bool("[1, 2, 3].map(x, x * 2) == [2, 4, 6]"));
        assert!(eval_bool("[1, 2, 3, 4].map(x, x > 2, x * 10) == [30, 40]"));
        // 2-variable comprehension
        assert!(eval_bool("[10, 20, 30].exists(i, v, i == 1 && v == 20)"));
    }

    #[test]
    fn errors_and_depth_limit() {
        assert!(Program::parse("").is_err());
        assert!(Program::parse("1 +").is_err());
        assert!(Program::parse("1 2").is_err());
        assert!(Program::parse(r#""unterminated"#).is_err());
        assert!(Program::parse("has(x)").is_err());
        // Hex / Unicode / octal escapes must reject signs and non-digits.
        assert!(Program::parse(r#""\x+1""#).is_err());
        assert!(Program::parse(r#""\u+041""#).is_err());
        assert!(Program::parse(r#""\U+0000041""#).is_err());
        assert!(Program::parse(r#""\0+1""#).is_err());
        // Duplicate and heterogeneous-equal map keys must be rejected.
        assert!(eval(r#"{1: "a", 1: "b"}"#).is_err());
        assert!(eval(r#"{1: "a", 1u: "a"}"#).is_err());
        assert!(eval(r#"{"k": 1, "k": 2}"#).is_err());
        // Deeply nested parentheses must fail cleanly without stack overflow.
        let deep = format!("{}{}{}", "(".repeat(100), "1", ")".repeat(100));
        assert!(Program::parse(&deep).is_err());
        // Type mismatches
        assert!(eval("1 && true").is_err());
        assert!(eval("1 ? true : false").is_err());
        assert!(eval("!1").is_err());
        assert!(eval("[1][5]").is_err());
        assert!(eval("1 < \"a\"").is_err());
    }
}
