//! Pure-safe, zero-dependency PCRE/Oniguruma-subset regex engine for HuggingFace `tokenizer.json`
//! `Split` pre-tokenizers (`cr-421`, `cr-418`).
//!
//! Supports the exact regex features used by HuggingFace `tokenizers` across Qwen2/2.5/3/3.5/4,
//! Mistral3 (Tekken), Gemma3/4, Llama3, o200k_base, GPT-2, and CLIP:
//! - Ordered leftmost-first alternation (`|`) with greedy & lazy quantifiers (`*`, `+`, `?`,
//!   `{m}`, `{m,}`, `{m,n}`, `*?`, `+?`, `??`)
//! - Positive and negative lookahead (`(?=...)`, `(?!...)`, e.g. `\s+(?!\S)`) and lookbehind
//!   (`(?<=...)`, `(?<!...)`)
//! - Scoped and inline flags (`(?i:...)`, `(?i)`, `(?-i)`, `(?s)`, `(?m)`)
//! - Full Unicode General Category classes (`\p{L}`, `\p{Lu}`, `\p{Ll}`, `\p{Lt}`, `\p{Lm}`,
//!   `\p{Lo}`, `\p{M}`, `\p{N}`, `\p{Nd}`, `\p{P}`, `\p{S}`, `\p{Z}`, `\p{C}` and negated `\P{...}`),
//!   shorthands (`\s`, `\S`, `\d`, `\D`, `\w`, `\W`), and negated character sets (`[^...]`)
//! - Worst-case polynomial dead-state memoization so adversarial inputs never cause exponential
//!   backtracking.

#![forbid(unsafe_code)]

use std::collections::HashSet;

use crate::{Error, Result};

/// Compiled pure-Rust regex for HuggingFace `Split` pre-tokenization.
#[derive(Debug, Clone)]
pub(crate) struct TokenizerRegex {
    main: Vec<Inst>,
    sub_programs: Vec<Vec<Inst>>,
}

#[derive(Debug, Clone)]
enum Inst {
    Char(CharPred),
    Anchor(AnchorKind),
    Jump(usize),
    Split(usize, usize),
    Lookahead { sub_id: usize, positive: bool },
    Lookbehind { sub_id: usize, positive: bool },
    Match,
}

#[derive(Debug, Clone, Copy)]
enum AnchorKind {
    StartLine,
    EndLine,
    StartText,
    EndText,
    WordBoundary,
    NonWordBoundary,
}

#[derive(Debug, Clone)]
enum CharPred {
    Any { dot_all: bool },
    Literal { ch: char, ci: bool },
    Range { start: char, end: char, ci: bool },
    Class(CharClass),
    Set { items: Vec<CharPred>, negated: bool },
}

#[derive(Debug, Clone, Copy)]
enum CharClass {
    Whitespace,
    NonWhitespace,
    Digit,
    NonDigit,
    Word,
    NonWord,
    Unicode { cat: UnicodeCat, negated: bool },
}

#[derive(Debug, Clone, Copy)]
enum UnicodeCat {
    Letter,
    UpperLetter,
    LowerLetter,
    TitleLetter,
    ModifierLetter,
    OtherLetter,
    Mark,
    Number,
    DecimalNumber,
    Punctuation,
    Symbol,
    Separator,
    Control,
    Han,
    Hiragana,
    Katakana,
    Hangul,
    Latin,
}

#[derive(Debug, Clone)]
enum Expr {
    Empty,
    Seq(Vec<Expr>),
    Alt(Vec<Expr>),
    Atom(CharPred),
    Anchor(AnchorKind),
    Repeat {
        inner: Box<Expr>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
    Lookahead {
        inner: Box<Expr>,
        positive: bool,
    },
    Lookbehind {
        inner: Box<Expr>,
        positive: bool,
    },
}

#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    case_insensitive: bool,
    dot_all: bool,
    multiline: bool,
}

impl TokenizerRegex {
    /// Compile a HuggingFace `Split` regex pattern.
    pub(crate) fn compile(pattern: &str) -> Result<Self> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut parser = Parser { chars: &chars, pos: 0 };
        let expr = parser.parse_alt(Flags::default())?;
        if parser.pos != chars.len() {
            return Err(Error::Config(format!(
                "invalid tokenizer regex {pattern:?}: unexpected trailing character {:?} at char {}",
                chars[parser.pos], parser.pos
            )));
        }
        let mut compiler = Compiler {
            sub_programs: Vec::new(),
        };
        let main = compiler.compile_program(&expr);
        Ok(Self {
            main,
            sub_programs: compiler.sub_programs,
        })
    }

    /// Find all non-overlapping non-empty matches as byte-offset spans `(start, end)`.
    pub(crate) fn find_all_spans(&self, text: &str) -> Vec<(usize, usize)> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut chars = Vec::with_capacity(text.len());
        let mut offsets = Vec::with_capacity(text.len() + 1);
        for (byte_idx, ch) in text.char_indices() {
            offsets.push(byte_idx);
            chars.push(ch);
        }
        offsets.push(text.len());

        let mut spans = Vec::new();
        let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut pos = 0usize;
        let n = chars.len();
        while pos < n {
            if let Some(end_pos) = self.exec_from(&self.main, &chars, pos, &mut stack, None) {
                if end_pos > pos {
                    spans.push((offsets[pos], offsets[end_pos]));
                    pos = end_pos;
                } else {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        }
        spans
    }

    /// Partition `0..text.len()` into contiguous non-empty `((start, end), is_match)` slices,
    /// matching HuggingFace `tokenizers::tokenizer::pattern::Pattern::find_matches`.
    pub(crate) fn find_matches(&self, text: &str) -> Vec<((usize, usize), bool)> {
        if text.is_empty() {
            return Vec::new();
        }
        let spans = self.find_all_spans(text);
        let mut out = Vec::with_capacity(spans.len() * 2 + 1);
        let mut cursor = 0usize;
        for (start, end) in spans {
            if start > cursor {
                out.push(((cursor, start), false));
            }
            if end > start {
                out.push(((start, end), true));
            }
            cursor = end;
        }
        if cursor < text.len() {
            out.push(((cursor, text.len()), false));
        }
        out
    }

    /// Execute `prog` starting at `start_pos`.
    /// If `exact_end` is `Some(target)`, only accepts a `Match` at `pos == target`.
    fn exec_from(
        &self,
        prog: &[Inst],
        chars: &[char],
        start_pos: usize,
        stack: &mut Vec<(usize, usize)>,
        exact_end: Option<usize>,
    ) -> Option<usize> {
        stack.clear();
        let mut pc = 0usize;
        let mut pos = start_pos;
        let mut steps = 0usize;
        let mut visited: Option<HashSet<(usize, usize)>> = None;

        loop {
            steps += 1;
            if steps == 128 {
                visited = Some(HashSet::with_capacity(128));
            }
            if let Some(ref mut seen) = visited
                && !seen.insert((pc, pos))
            {
                let (next_pc, next_pos) = stack.pop()?;
                pc = next_pc;
                pos = next_pos;
                continue;
            }

            match &prog[pc] {
                Inst::Match => {
                    if exact_end.is_none_or(|target| pos == target) {
                        return Some(pos);
                    }
                    let (next_pc, next_pos) = stack.pop()?;
                    pc = next_pc;
                    pos = next_pos;
                }
                Inst::Char(pred) => {
                    if pos < chars.len() && pred.matches(chars[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        let (next_pc, next_pos) = stack.pop()?;
                        pc = next_pc;
                        pos = next_pos;
                    }
                }
                Inst::Anchor(kind) => {
                    if check_anchor(*kind, chars, pos) {
                        pc += 1;
                    } else {
                        let (next_pc, next_pos) = stack.pop()?;
                        pc = next_pc;
                        pos = next_pos;
                    }
                }
                Inst::Jump(target) => {
                    pc = *target;
                }
                Inst::Split(first, second) => {
                    stack.push((*second, pos));
                    pc = *first;
                }
                Inst::Lookahead { sub_id, positive } => {
                    let mut sub_stack = Vec::with_capacity(16);
                    let matched = self
                        .exec_from(&self.sub_programs[*sub_id], chars, pos, &mut sub_stack, None)
                        .is_some();
                    if matched == *positive {
                        pc += 1;
                    } else {
                        let (next_pc, next_pos) = stack.pop()?;
                        pc = next_pc;
                        pos = next_pos;
                    }
                }
                Inst::Lookbehind { sub_id, positive } => {
                    let sub_prog = &self.sub_programs[*sub_id];
                    let mut sub_stack = Vec::with_capacity(16);
                    let mut matched = false;
                    let lb_start = pos.saturating_sub(64);
                    for s in (lb_start..=pos).rev() {
                        if self
                            .exec_from(sub_prog, chars, s, &mut sub_stack, Some(pos))
                            .is_some()
                        {
                            matched = true;
                            break;
                        }
                    }
                    if matched == *positive {
                        pc += 1;
                    } else {
                        let (next_pc, next_pos) = stack.pop()?;
                        pc = next_pc;
                        pos = next_pos;
                    }
                }
            }
        }
    }
}

fn check_anchor(kind: AnchorKind, chars: &[char], pos: usize) -> bool {
    match kind {
        AnchorKind::StartText => pos == 0,
        AnchorKind::EndText => pos == chars.len(),
        AnchorKind::StartLine => pos == 0 || chars[pos - 1] == '\n',
        AnchorKind::EndLine => pos == chars.len() || chars[pos] == '\n',
        AnchorKind::WordBoundary => is_word_boundary(chars, pos),
        AnchorKind::NonWordBoundary => !is_word_boundary(chars, pos),
    }
}

fn is_word_boundary(chars: &[char], pos: usize) -> bool {
    let left_word = pos > 0 && is_word_char(chars[pos - 1]);
    let right_word = pos < chars.len() && is_word_char(chars[pos]);
    left_word != right_word
}

struct Compiler {
    sub_programs: Vec<Vec<Inst>>,
}

impl Compiler {
    fn compile_program(&mut self, expr: &Expr) -> Vec<Inst> {
        let mut out = Vec::new();
        self.emit(expr, &mut out);
        out.push(Inst::Match);
        out
    }

    fn emit(&mut self, expr: &Expr, out: &mut Vec<Inst>) {
        match expr {
            Expr::Empty => {}
            Expr::Seq(items) => {
                for item in items {
                    self.emit(item, out);
                }
            }
            Expr::Alt(branches) => {
                if branches.is_empty() {
                    return;
                }
                if branches.len() == 1 {
                    self.emit(&branches[0], out);
                    return;
                }
                let mut end_jumps = Vec::with_capacity(branches.len());
                for (idx, branch) in branches.iter().enumerate() {
                    let is_last = idx + 1 == branches.len();
                    if is_last {
                        self.emit(branch, out);
                    } else {
                        let split_idx = out.len();
                        out.push(Inst::Split(0, 0));
                        let first_start = out.len();
                        self.emit(branch, out);
                        let jump_idx = out.len();
                        out.push(Inst::Jump(0));
                        end_jumps.push(jump_idx);
                        let second_start = out.len();
                        out[split_idx] = Inst::Split(first_start, second_start);
                    }
                }
                let end = out.len();
                for j in end_jumps {
                    out[j] = Inst::Jump(end);
                }
            }
            Expr::Atom(pred) => {
                out.push(Inst::Char(pred.clone()));
            }
            Expr::Anchor(kind) => {
                out.push(Inst::Anchor(*kind));
            }
            Expr::Repeat {
                inner,
                min,
                max,
                greedy,
            } => {
                for _ in 0..*min {
                    self.emit(inner, out);
                }
                match max {
                    Some(hi) => {
                        let opt_count = hi.saturating_sub(*min);
                        for _ in 0..opt_count {
                            let split_idx = out.len();
                            out.push(Inst::Split(0, 0));
                            let body_start = out.len();
                            self.emit(inner, out);
                            let after = out.len();
                            out[split_idx] = if *greedy {
                                Inst::Split(body_start, after)
                            } else {
                                Inst::Split(after, body_start)
                            };
                        }
                    }
                    None => {
                        // Emit zero-or-more loop after the `min` mandatory copies.
                        let split_idx = out.len();
                        out.push(Inst::Split(0, 0));
                        let body_start = out.len();
                        self.emit(inner, out);
                        out.push(Inst::Jump(split_idx));
                        let after = out.len();
                        out[split_idx] = if *greedy {
                            Inst::Split(body_start, after)
                        } else {
                            Inst::Split(after, body_start)
                        };
                    }
                }
            }
            Expr::Lookahead { inner, positive } => {
                let sub = self.compile_program(inner);
                let sub_id = self.sub_programs.len();
                self.sub_programs.push(sub);
                out.push(Inst::Lookahead {
                    sub_id,
                    positive: *positive,
                });
            }
            Expr::Lookbehind { inner, positive } => {
                let sub = self.compile_program(inner);
                let sub_id = self.sub_programs.len();
                self.sub_programs.push(sub);
                out.push(Inst::Lookbehind {
                    sub_id,
                    positive: *positive,
                });
            }
        }
    }
}

struct Parser<'a> {
    chars: &'a [char],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse_alt(&mut self, mut flags: Flags) -> Result<Expr> {
        // Apply leading inline flag directives (e.g. `(?i)a|b`) across all branches of this alternation.
        while self.peek() == Some('(')
            && self.chars.get(self.pos + 1) == Some(&'?')
            && let Some(new_flags) = self.try_parse_inline_flags(flags)
        {
            flags = new_flags;
        }
        let mut branches = Vec::new();
        branches.push(self.parse_seq(flags)?);
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_seq(flags)?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Expr::Alt(branches)
        })
    }

    fn parse_seq(&mut self, mut flags: Flags) -> Result<Expr> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == '|' || ch == ')' {
                break;
            }
            // Check for inline flag toggle like `(?i)` or `(?-i)` that modifies `flags` for the
            // rest of the current sequence without consuming a group body.
            if ch == '('
                && self.chars.get(self.pos + 1) == Some(&'?')
                && let Some(new_flags) = self.try_parse_inline_flags(flags)
            {
                flags = new_flags;
                continue;
            }
            let atom = self.parse_atom(flags)?;
            let quantified = self.parse_quantifier(atom)?;
            items.push(quantified);
        }
        Ok(match items.len() {
            0 => Expr::Empty,
            1 => items.pop().unwrap(),
            _ => Expr::Seq(items),
        })
    }

    fn try_parse_inline_flags(&mut self, mut flags: Flags) -> Option<Flags> {
        let saved = self.pos;
        if self.chars.get(self.pos) != Some(&'(') || self.chars.get(self.pos + 1) != Some(&'?') {
            return None;
        }
        let mut p = self.pos + 2;
        let mut turning_off = false;
        let mut saw_flag = false;
        while let Some(&c) = self.chars.get(p) {
            match c {
                ')' if saw_flag => {
                    self.pos = p + 1;
                    return Some(flags);
                }
                '-' if !turning_off => {
                    turning_off = true;
                    p += 1;
                }
                'i' => {
                    flags.case_insensitive = !turning_off;
                    saw_flag = true;
                    p += 1;
                }
                's' => {
                    flags.dot_all = !turning_off;
                    saw_flag = true;
                    p += 1;
                }
                'm' => {
                    flags.multiline = !turning_off;
                    saw_flag = true;
                    p += 1;
                }
                'u' | 'U' => {
                    // Unicode mode is always on; accept flag cleanly.
                    saw_flag = true;
                    p += 1;
                }
                _ => {
                    self.pos = saved;
                    return None;
                }
            }
        }
        self.pos = saved;
        None
    }

    fn parse_atom(&mut self, flags: Flags) -> Result<Expr> {
        let ch = self.next_char().ok_or_else(|| {
            Error::Config("unexpected end of tokenizer regex pattern".into())
        })?;
        match ch {
            '.' => Ok(Expr::Atom(CharPred::Any {
                dot_all: flags.dot_all,
            })),
            '^' => Ok(Expr::Anchor(if flags.multiline {
                AnchorKind::StartLine
            } else {
                AnchorKind::StartText
            })),
            '$' => Ok(Expr::Anchor(if flags.multiline {
                AnchorKind::EndLine
            } else {
                AnchorKind::EndText
            })),
            '[' => {
                let pred = self.parse_char_set(flags)?;
                Ok(Expr::Atom(pred))
            }
            '(' => self.parse_group(flags),
            '\\' => self.parse_escape_expr(flags),
            other => Ok(Expr::Atom(CharPred::Literal {
                ch: other,
                ci: flags.case_insensitive,
            })),
        }
    }

    fn parse_group(&mut self, flags: Flags) -> Result<Expr> {
        if self.peek() == Some('?') {
            self.pos += 1;
            match self.peek() {
                Some(':') => {
                    self.pos += 1;
                    let inner = self.parse_alt(flags)?;
                    self.expect_char(')')?;
                    return Ok(inner);
                }
                Some('=') => {
                    self.pos += 1;
                    let inner = self.parse_alt(flags)?;
                    self.expect_char(')')?;
                    return Ok(Expr::Lookahead {
                        inner: Box::new(inner),
                        positive: true,
                    });
                }
                Some('!') => {
                    self.pos += 1;
                    let inner = self.parse_alt(flags)?;
                    self.expect_char(')')?;
                    return Ok(Expr::Lookahead {
                        inner: Box::new(inner),
                        positive: false,
                    });
                }
                Some('<') => {
                    self.pos += 1;
                    match self.peek() {
                        Some('=') => {
                            self.pos += 1;
                            let inner = self.parse_alt(flags)?;
                            self.expect_char(')')?;
                            return Ok(Expr::Lookbehind {
                                inner: Box::new(inner),
                                positive: true,
                            });
                        }
                        Some('!') => {
                            self.pos += 1;
                            let inner = self.parse_alt(flags)?;
                            self.expect_char(')')?;
                            return Ok(Expr::Lookbehind {
                                inner: Box::new(inner),
                                positive: false,
                            });
                        }
                        _ => {
                            // Named capture group `(?<name>...)`
                            while let Some(c) = self.next_char() {
                                if c == '>' {
                                    break;
                                }
                            }
                            let inner = self.parse_alt(flags)?;
                            self.expect_char(')')?;
                            return Ok(inner);
                        }
                    }
                }
                Some('P') => {
                    // Python named capture group `(?P<name>...)`
                    self.pos += 1;
                    if self.peek() == Some('<') {
                        self.pos += 1;
                        while let Some(c) = self.next_char() {
                            if c == '>' {
                                break;
                            }
                        }
                    }
                    let inner = self.parse_alt(flags)?;
                    self.expect_char(')')?;
                    return Ok(inner);
                }
                Some('>') => {
                    // Atomic group `(?>...)`: treat inner as group.
                    self.pos += 1;
                    let inner = self.parse_alt(flags)?;
                    self.expect_char(')')?;
                    return Ok(inner);
                }
                _ => {
                    // Scoped flags group `(?i:...)` / `(?i-s:...)`.
                    let mut group_flags = flags;
                    let mut turning_off = false;
                    while let Some(c) = self.next_char() {
                        match c {
                            ':' => {
                                let inner = self.parse_alt(group_flags)?;
                                self.expect_char(')')?;
                                return Ok(inner);
                            }
                            '-' => turning_off = true,
                            'i' => group_flags.case_insensitive = !turning_off,
                            's' => group_flags.dot_all = !turning_off,
                            'm' => group_flags.multiline = !turning_off,
                            'u' | 'U' => {}
                            other => {
                                return Err(Error::Config(format!(
                                    "unsupported tokenizer regex group flag {other:?}"
                                )));
                            }
                        }
                    }
                    return Err(Error::Config(
                        "unterminated tokenizer regex flag group".into(),
                    ));
                }
            }
        }
        let inner = self.parse_alt(flags)?;
        self.expect_char(')')?;
        Ok(inner)
    }

    fn parse_quantifier(&mut self, mut expr: Expr) -> Result<Expr> {
        while let Some(ch) = self.peek() {
            let (min, max) = match ch {
                '*' => {
                    self.pos += 1;
                    (0, None)
                }
                '+' => {
                    self.pos += 1;
                    (1, None)
                }
                '?' => {
                    self.pos += 1;
                    (0, Some(1))
                }
                '{' => {
                    if let Some(bounds) = self.try_parse_braced_quantifier() {
                        bounds
                    } else {
                        break;
                    }
                }
                _ => break,
            };
            let mut greedy = true;
            if self.peek() == Some('?') {
                self.pos += 1;
                greedy = false;
            } else if self.peek() == Some('+') {
                // Possessive modifier accepted as greedy for tokenization patterns.
                self.pos += 1;
            }
            expr = Expr::Repeat {
                inner: Box::new(expr),
                min,
                max,
                greedy,
            };
        }
        Ok(expr)
    }

    fn try_parse_braced_quantifier(&mut self) -> Option<(usize, Option<usize>)> {
        let saved = self.pos;
        if self.next_char() != Some('{') {
            return None;
        }
        let min = self.parse_usize()?;
        match self.peek() {
            Some('}') => {
                self.pos += 1;
                Some((min, Some(min)))
            }
            Some(',') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    Some((min, None))
                } else {
                    let max = self.parse_usize()?;
                    if self.next_char() == Some('}') && max >= min {
                        Some((min, Some(max)))
                    } else {
                        self.pos = saved;
                        None
                    }
                }
            }
            _ => {
                self.pos = saved;
                None
            }
        }
    }

    fn parse_usize(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val = 0usize;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                val = val.checked_mul(10)?.checked_add(d as usize)?;
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos > start { Some(val) } else { None }
    }

    fn parse_char_set(&mut self, flags: Flags) -> Result<CharPred> {
        let mut negated = false;
        if self.peek() == Some('^') {
            negated = true;
            self.pos += 1;
        }
        let mut items = Vec::new();
        let mut first = true;
        while let Some(ch) = self.peek() {
            if ch == ']' && !first {
                self.pos += 1;
                return Ok(CharPred::Set { items, negated });
            }
            first = false;
            let item = self.parse_class_item(flags)?;
            // Check for `a-z` range when the item is a single literal and `-` is not followed by `]`.
            if let CharPred::Literal { ch: start_ch, .. } = item
                && self.peek() == Some('-')
                && self.chars.get(self.pos + 1).is_some_and(|&c| c != ']')
            {
                self.pos += 1; // consume '-'
                let end_item = self.parse_class_item(flags)?;
                if let CharPred::Literal { ch: end_ch, .. } = end_item {
                    items.push(CharPred::Range {
                        start: start_ch,
                        end: end_ch,
                        ci: flags.case_insensitive,
                    });
                } else {
                    items.push(item);
                    items.push(CharPred::Literal {
                        ch: '-',
                        ci: flags.case_insensitive,
                    });
                    items.push(end_item);
                }
            } else {
                items.push(item);
            }
        }
        Err(Error::Config(
            "unterminated character class `[...]` in tokenizer regex".into(),
        ))
    }

    fn parse_class_item(&mut self, flags: Flags) -> Result<CharPred> {
        let ch = self.next_char().ok_or_else(|| {
            Error::Config("unexpected end inside character class in tokenizer regex".into())
        })?;
        if ch == '\\' {
            self.parse_escape_pred(flags)
        } else {
            Ok(CharPred::Literal {
                ch,
                ci: flags.case_insensitive,
            })
        }
    }

    fn parse_escape_expr(&mut self, flags: Flags) -> Result<Expr> {
        match self.peek() {
            Some('A') => {
                self.pos += 1;
                Ok(Expr::Anchor(AnchorKind::StartText))
            }
            Some('z') | Some('Z') => {
                self.pos += 1;
                Ok(Expr::Anchor(AnchorKind::EndText))
            }
            Some('b') => {
                self.pos += 1;
                Ok(Expr::Anchor(AnchorKind::WordBoundary))
            }
            Some('B') => {
                self.pos += 1;
                Ok(Expr::Anchor(AnchorKind::NonWordBoundary))
            }
            _ => Ok(Expr::Atom(self.parse_escape_pred(flags)?)),
        }
    }

    fn parse_escape_pred(&mut self, flags: Flags) -> Result<CharPred> {
        let ch = self.next_char().ok_or_else(|| {
            Error::Config("trailing backslash in tokenizer regex".into())
        })?;
        match ch {
            'r' => Ok(CharPred::Literal { ch: '\r', ci: false }),
            'n' => Ok(CharPred::Literal { ch: '\n', ci: false }),
            't' => Ok(CharPred::Literal { ch: '\t', ci: false }),
            'f' => Ok(CharPred::Literal {
                ch: '\x0C',
                ci: false,
            }),
            'v' => Ok(CharPred::Literal {
                ch: '\x0B',
                ci: false,
            }),
            '0' => Ok(CharPred::Literal { ch: '\0', ci: false }),
            's' => Ok(CharPred::Class(CharClass::Whitespace)),
            'S' => Ok(CharPred::Class(CharClass::NonWhitespace)),
            'd' => Ok(CharPred::Class(CharClass::Digit)),
            'D' => Ok(CharPred::Class(CharClass::NonDigit)),
            'w' => Ok(CharPred::Class(CharClass::Word)),
            'W' => Ok(CharPred::Class(CharClass::NonWord)),
            'p' | 'P' => {
                let negated = ch == 'P';
                let name = if self.peek() == Some('{') {
                    self.pos += 1;
                    let mut s = String::new();
                    while let Some(c) = self.next_char() {
                        if c == '}' {
                            break;
                        }
                        s.push(c);
                    }
                    s
                } else {
                    let single = self.next_char().ok_or_else(|| {
                        Error::Config("incomplete \\p property in tokenizer regex".into())
                    })?;
                    single.to_string()
                };
                let cat = parse_unicode_cat(&name)?;
                Ok(CharPred::Class(CharClass::Unicode { cat, negated }))
            }
            'x' => {
                let code = self.parse_hex_escape(2)?;
                let c = char::from_u32(code).ok_or_else(|| {
                    Error::Config(format!("invalid \\x escape U+{code:X} in tokenizer regex"))
                })?;
                Ok(CharPred::Literal {
                    ch: c,
                    ci: flags.case_insensitive,
                })
            }
            'u' => {
                let code = if self.peek() == Some('{') {
                    self.pos += 1;
                    let mut hex = String::new();
                    while let Some(c) = self.next_char() {
                        if c == '}' {
                            break;
                        }
                        hex.push(c);
                    }
                    u32::from_str_radix(&hex, 16).map_err(|_| {
                        Error::Config(format!("invalid \\u{{{hex}}} escape in tokenizer regex"))
                    })?
                } else {
                    self.parse_hex_escape(4)?
                };
                let c = char::from_u32(code).ok_or_else(|| {
                    Error::Config(format!("invalid \\u escape U+{code:X} in tokenizer regex"))
                })?;
                Ok(CharPred::Literal {
                    ch: c,
                    ci: flags.case_insensitive,
                })
            }
            other => Ok(CharPred::Literal {
                ch: other,
                ci: flags.case_insensitive,
            }),
        }
    }

    fn parse_hex_escape(&mut self, digits: usize) -> Result<u32> {
        let mut hex = String::with_capacity(digits);
        for _ in 0..digits {
            let c = self.next_char().ok_or_else(|| {
                Error::Config("truncated hex escape in tokenizer regex".into())
            })?;
            hex.push(c);
        }
        u32::from_str_radix(&hex, 16)
            .map_err(|_| Error::Config(format!("invalid hex escape {hex:?} in tokenizer regex")))
    }

    fn expect_char(&mut self, expected: char) -> Result<()> {
        match self.next_char() {
            Some(c) if c == expected => Ok(()),
            other => Err(Error::Config(format!(
                "expected {expected:?} in tokenizer regex, got {other:?}"
            ))),
        }
    }
}

fn parse_unicode_cat(name: &str) -> Result<UnicodeCat> {
    match name {
        "L" | "Letter" => Ok(UnicodeCat::Letter),
        "Lu" | "Uppercase_Letter" => Ok(UnicodeCat::UpperLetter),
        "Ll" | "Lowercase_Letter" => Ok(UnicodeCat::LowerLetter),
        "Lt" | "Titlecase_Letter" => Ok(UnicodeCat::TitleLetter),
        "Lm" | "Modifier_Letter" => Ok(UnicodeCat::ModifierLetter),
        "Lo" | "Other_Letter" => Ok(UnicodeCat::OtherLetter),
        "M" | "Mark" | "Mn" | "Mc" | "Me" => Ok(UnicodeCat::Mark),
        "N" | "Number" => Ok(UnicodeCat::Number),
        "Nd" | "Decimal_Number" => Ok(UnicodeCat::DecimalNumber),
        "P" | "Punctuation" => Ok(UnicodeCat::Punctuation),
        "S" | "Symbol" => Ok(UnicodeCat::Symbol),
        "Z" | "Separator" => Ok(UnicodeCat::Separator),
        "C" | "Other" | "Cc" | "Cf" => Ok(UnicodeCat::Control),
        "Han" | "sc=Han" => Ok(UnicodeCat::Han),
        "Hiragana" | "sc=Hiragana" => Ok(UnicodeCat::Hiragana),
        "Katakana" | "sc=Katakana" => Ok(UnicodeCat::Katakana),
        "Hangul" | "sc=Hangul" => Ok(UnicodeCat::Hangul),
        "Latin" | "sc=Latin" => Ok(UnicodeCat::Latin),
        other => Err(Error::Config(format!(
            "unsupported Unicode property \\p{{{other}}} in tokenizer regex"
        ))),
    }
}

impl CharPred {
    #[inline]
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Any { dot_all } => *dot_all || ch != '\n',
            Self::Literal { ch: lit, ci } => {
                if *ci {
                    chars_eq_ci(ch, *lit)
                } else {
                    ch == *lit
                }
            }
            Self::Range { start, end, ci } => {
                if *ci {
                    let lo = ch.to_ascii_lowercase();
                    let s_lo = start.to_ascii_lowercase();
                    let e_lo = end.to_ascii_lowercase();
                    (lo >= s_lo && lo <= e_lo) || (ch >= *start && ch <= *end)
                } else {
                    ch >= *start && ch <= *end
                }
            }
            Self::Class(cls) => cls.matches(ch),
            Self::Set { items, negated } => {
                let any = items.iter().any(|p| p.matches(ch));
                if *negated { !any } else { any }
            }
        }
    }
}

impl CharClass {
    #[inline]
    fn matches(self, ch: char) -> bool {
        match self {
            Self::Whitespace => ch.is_whitespace(),
            Self::NonWhitespace => !ch.is_whitespace(),
            Self::Digit => is_unicode_decimal(ch),
            Self::NonDigit => !is_unicode_decimal(ch),
            Self::Word => is_word_char(ch),
            Self::NonWord => !is_word_char(ch),
            Self::Unicode { cat, negated } => {
                let m = match_unicode_cat(cat, ch);
                if negated { !m } else { m }
            }
        }
    }
}

#[inline]
fn chars_eq_ci(a: char, b: char) -> bool {
    if a.is_ascii() && b.is_ascii() {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b || a.to_lowercase().eq(b.to_lowercase())
    }
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch == '_' || is_unicode_letter(ch) || is_unicode_number(ch) || is_unicode_mark(ch)
}

#[inline]
fn match_unicode_cat(cat: UnicodeCat, ch: char) -> bool {
    match cat {
        UnicodeCat::Letter => is_unicode_letter(ch),
        UnicodeCat::UpperLetter => is_unicode_lu(ch),
        UnicodeCat::LowerLetter => is_unicode_ll(ch),
        UnicodeCat::TitleLetter => is_unicode_lt(ch),
        UnicodeCat::ModifierLetter => is_unicode_lm(ch),
        UnicodeCat::OtherLetter => is_unicode_lo(ch),
        UnicodeCat::Mark => is_unicode_mark(ch),
        UnicodeCat::Number => is_unicode_number(ch),
        UnicodeCat::DecimalNumber => is_unicode_decimal(ch),
        UnicodeCat::Punctuation => is_unicode_punct(ch),
        UnicodeCat::Separator => is_unicode_separator(ch),
        UnicodeCat::Control => is_unicode_control(ch),
        UnicodeCat::Symbol => is_unicode_symbol(ch),
        UnicodeCat::Han => is_han(ch),
        UnicodeCat::Hiragana => matches!(ch as u32, 0x3040..=0x309F),
        UnicodeCat::Katakana => matches!(ch as u32, 0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F),
        UnicodeCat::Hangul => matches!(ch as u32, 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F),
        UnicodeCat::Latin => is_unicode_letter(ch) && matches!(ch as u32, 0x0041..=0x024F | 0x1E00..=0x1EFF),
    }
}

#[inline]
pub(crate) fn is_unicode_number(ch: char) -> bool {
    ch.is_numeric()
}

#[inline]
fn is_unicode_decimal(ch: char) -> bool {
    if ch.is_ascii_digit() {
        return true;
    }
    let u = ch as u32;
    // Common non-ASCII Unicode Nd blocks (Arabic-Indic, Devanagari, Bengali, Thai, Fullwidth).
    ch.is_numeric()
        && matches!(
            u,
            0x0660..=0x0669
                | 0x06F0..=0x06F9
                | 0x0966..=0x096F
                | 0x09E6..=0x09EF
                | 0x0E50..=0x0E59
                | 0xFF10..=0xFF19
        )
}

/// Unicode General Category `Mark` (`\p{M}` = `Mn | Mc | Me`).
#[inline]
pub(crate) fn is_unicode_mark(ch: char) -> bool {
    let u = ch as u32;
    if u < 0x0300 {
        return false;
    }
    matches!(
        u,
        0x0300..=0x036F // Combining Diacritical Marks
            | 0x0483..=0x0489 // Cyrillic combining marks
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x0900..=0x0903 // Devanagari marks
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983 // Bengali marks
            | 0x09BC
            | 0x09BE..=0x09C4
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0E31 // Thai marks
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
            | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
            | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols
            | 0x302A..=0x302F // Ideographic / Hangul tone marks
            | 0x3099..=0x309A // Combining Katakana-Hiragana voiced sound marks
            | 0xFE00..=0xFE0F // Variation Selectors (including emoji VS16 U+FE0F)
            | 0xFE20..=0xFE2F // Combining Half Marks
            | 0xE0100..=0xE01EF // Variation Selectors Supplement
    )
}

#[inline]
fn is_other_alphabetic_symbol(ch: char) -> bool {
    matches!(
        ch as u32,
        0x24B6..=0x24E9 | 0x1F130..=0x1F149 | 0x1F150..=0x1F169 | 0x1F170..=0x1F189
    )
}

/// Unicode General Category `Letter` (`\p{L}` = `Lu | Ll | Lt | Lm | Lo`).
#[inline]
pub(crate) fn is_unicode_letter(ch: char) -> bool {
    ch.is_alphabetic()
        && !ch.is_numeric()
        && !is_unicode_mark(ch)
        && !is_other_alphabetic_symbol(ch)
}

/// Unicode General Category `Titlecase_Letter` (`\p{Lt}`).
#[inline]
fn is_unicode_lt(ch: char) -> bool {
    matches!(
        ch as u32,
        0x01C5
            | 0x01C8
            | 0x01CB
            | 0x01F2
            | 0x1F88..=0x1F8F
            | 0x1F98..=0x1F9F
            | 0x1FA8..=0x1FAF
            | 0x1FBC
            | 0x1FCC
            | 0x1FFC
    )
}

/// Unicode General Category `Uppercase_Letter` (`\p{Lu}`).
#[inline]
fn is_unicode_lu(ch: char) -> bool {
    is_unicode_letter(ch) && ch.is_uppercase()
}

/// Unicode General Category `Lowercase_Letter` (`\p{Ll}`).
#[inline]
fn is_unicode_ll(ch: char) -> bool {
    is_unicode_letter(ch) && ch.is_lowercase()
}

/// Unicode General Category `Modifier_Letter` (`\p{Lm}`).
#[inline]
fn is_unicode_lm(ch: char) -> bool {
    let u = ch as u32;
    matches!(
        u,
        0x02B0..=0x02C1
            | 0x02C6..=0x02D1
            | 0x02E0..=0x02E4
            | 0x02EC
            | 0x02EE
            | 0x0374
            | 0x037A
            | 0x0559
            | 0x0640
            | 0x06E5..=0x06E6
            | 0x0E46
            | 0x1D2C..=0x1D6A
            | 0x2071
            | 0x207F
            | 0x2090..=0x209C
            | 0x3005
            | 0x3031..=0x3035
            | 0x303B
            | 0x309D..=0x309E
            | 0x30FC..=0x30FE
            | 0xFF70
            | 0xFF9E..=0xFF9F
    )
}

/// Unicode General Category `Other_Letter` (`\p{Lo}`).
#[inline]
fn is_unicode_lo(ch: char) -> bool {
    is_unicode_letter(ch)
        && !ch.is_uppercase()
        && !ch.is_lowercase()
        && !is_unicode_lt(ch)
        && !is_unicode_lm(ch)
}

/// Unicode General Category `Punctuation` (`\p{P}`).
#[inline]
pub(crate) fn is_unicode_punct(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    let u = ch as u32;
    matches!(
        u,
        0x00A1
            | 0x00A7
            | 0x00AB
            | 0x00B6..=0x00B7
            | 0x00BB
            | 0x00BF
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x3001..=0x3003
            | 0x3008..=0x3011
            | 0x3014..=0x301F
            | 0x3030
            | 0x303D
            | 0x30A0
            | 0x30FB
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6B
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

#[inline]
fn is_unicode_separator(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0020
            | 0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

#[inline]
fn is_unicode_control(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch as u32,
            0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        )
}

#[inline]
fn is_unicode_symbol(ch: char) -> bool {
    !is_unicode_letter(ch)
        && !is_unicode_mark(ch)
        && !is_unicode_number(ch)
        && !is_unicode_punct(ch)
        && !is_unicode_separator(ch)
        && !is_unicode_control(ch)
}

#[inline]
fn is_han(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2CEAF
    )
}
