#!/usr/bin/env python3
"""xs-254 static CI guard: every production Rust env access and bounded timer/deadline
must be registered in `env.txt` or `timers.txt` at the repository root with a category
and justification, and `std::env::set_var` is forbidden outside tests.

Design: tracker/design/liveness.md §8, tracker/design/env-and-config.md, xs-254.

Usage:
    python3 scripts/ci/check-timers-and-env.py              # check (default, exits non-zero on drift)
    python3 scripts/ci/check-timers-and-env.py --check      # same as default
    python3 scripts/ci/check-timers-and-env.py --write      # regenerate env.txt and timers.txt preserving reasons
    python3 scripts/ci/check-timers-and-env.py --root DIR   # scan an alternate repository root (for tests)
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TokenKind = Literal["IDENT", "STR", "CHAR", "NUM", "PUNCT"]

ENV_FUNCTIONS = frozenset({"var", "var_os", "vars", "vars_os", "set_var", "remove_var"})
FORBIDDEN_ENV_FUNCTIONS = frozenset({"set_var"})
ENV_CATEGORIES = frozenset({"secret", "config", "standard", "handoff", "build"})

TOKIO_TIME_FUNCTIONS = frozenset({"timeout", "timeout_at", "sleep_until"})
TIMEOUT_METHODS = frozenset(
    {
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
    }
)
TIMER_BASE_CATEGORIES = frozenset({"a", "b", "c", "d", "e", "n"})
TODO_CATEGORY_RE = re.compile(r"^todo\s+(?:cl|xs|cr|se|tfs|th|var|h3a)-\d+[a-z]?$")

SKIP_DIRS = frozenset({"tests", "benches", "examples", "target", "vendor", ".git"})
DURATION_CONSTRUCTORS: dict[str, str] = {
    "from_secs": "s",
    "from_millis": "ms",
    "from_micros": "us",
    "from_nanos": "ns",
    "from_secs_f32": "s",
    "from_secs_f64": "s",
}
MULTI_PUNCT = ("::", "->", "=>", "<=", ">=", "==", "!=", "..=", "..", "&&", "||")
CMP_OPS = frozenset({"<", "<=", ">", ">="})
QUICK_TRIGGERS = ("env", "timeout", "sleep_until", "elapsed", "Instant", "SystemTime")

TOKEN_RE = re.compile(
    r"[ \t\r\n]+"
    r"|//[^\n]*"
    r"|(?P<BCOMMENT>/\*)"
    r'|(?P<RSTR>(?:b|c)?r(?P<RHASH>#*)")'
    r'|(?P<STR>(?:b|c)?"(?:\\[\s\S]|[^"\\])*")'
    r"|(?P<CHAR>b?'(?:\\u\{[0-9a-fA-F_]+\}|\\x[0-9a-fA-F]{2}|\\.|[^'\\\n])')"
    r"|(?P<IDENT>r#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<NUM>[0-9][0-9_A-Za-z]*(?:\.[0-9][0-9_A-Za-z]*)?)"
    r"|(?P<PUNCT>::|->|=>|<=|>=|==|!=|\.\.=|\.\.|&&|\|\||.)",
)


@dataclass(frozen=True, slots=True)
class Token:
    kind: TokenKind
    text: str
    line: int


@dataclass(frozen=True, slots=True)
class Site:
    kind: Literal["env", "timer"]
    file: str
    item: str
    what: str
    value: str
    line: int
    forbidden: bool = False

    def key(self) -> tuple[str, str, str]:
        return (self.file, self.item, self.what)


@dataclass(frozen=True, slots=True)
class AllowEntry:
    file: str
    item: str
    what: str
    value: str
    category: str
    reason: str

    def key(self) -> tuple[str, str, str]:
        return (self.file, self.item, self.what)

    def format_line(self) -> str:
        return f"{self.file} | {self.item} | {self.what} | {self.value} | {self.category} | {self.reason}"


def tokenize_rust(source: str) -> list[Token]:
    """Lex Rust source into tokens, discarding comments and whitespace."""
    tokens: list[Token] = []
    n = len(source)
    pos = 0
    line = 1

    while pos < n:
        restarted = False
        for m in TOKEN_RE.finditer(source, pos):
            kind = m.lastgroup
            if kind is None:
                # Whitespace or line comment.
                text = m.group()
                if "\n" in text:
                    line += text.count("\n")
                continue

            text = m.group()
            if kind == "IDENT":
                tokens.append(Token("IDENT", text, line))
                continue
            if kind == "PUNCT":
                tokens.append(Token("PUNCT", text, line))
                continue
            if kind == "NUM":
                tokens.append(Token("NUM", text, line))
                continue
            if kind == "STR":
                tokens.append(Token("STR", text, line))
                if "\n" in text:
                    line += text.count("\n")
                continue
            if kind == "CHAR":
                tokens.append(Token("CHAR", text, line))
                continue
            if kind == "BCOMMENT":
                depth = 1
                j = m.end()
                while j < n and depth > 0:
                    if source[j] == "\n":
                        line += 1
                        j += 1
                    elif source[j] == "/" and j + 1 < n and source[j + 1] == "*":
                        depth += 1
                        j += 2
                    elif source[j] == "*" and j + 1 < n and source[j + 1] == "/":
                        depth -= 1
                        j += 2
                    else:
                        j += 1
                pos = j
                restarted = True
                break
            if kind == "RSTR":
                start_line = line
                hashes = m.group("RHASH") or ""
                closing = '"' + hashes
                close_idx = source.find(closing, m.end())
                if close_idx == -1:
                    raw_text = source[m.start() :]
                    line += raw_text.count("\n")
                    tokens.append(Token("STR", raw_text, start_line))
                    pos = n
                else:
                    end_pos = close_idx + len(closing)
                    raw_text = source[m.start() : end_pos]
                    line += raw_text.count("\n")
                    tokens.append(Token("STR", raw_text, start_line))
                    pos = end_pos
                restarted = True
                break
        if not restarted:
            break

    return tokens


def _find_matching(tokens: list[Token], open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter for `tokens[open_idx]`, or `len(tokens) - 1`."""
    depth = 0
    for idx in range(open_idx, len(tokens)):
        t = tokens[idx]
        if t.kind == "PUNCT":
            if t.text == open_ch:
                depth += 1
            elif t.text == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
    return len(tokens) - 1


def _is_cfg_test_attr(attr_tokens: list[Token]) -> bool:
    """Return True if attribute interior tokens represent `cfg(test)` or `cfg(all(test, ...))`."""
    if len(attr_tokens) < 4:
        return False
    if attr_tokens[0].kind != "IDENT" or attr_tokens[0].text != "cfg":
        return False
    if attr_tokens[1].kind != "PUNCT" or attr_tokens[1].text != "(":
        return False
    inner = attr_tokens[2:-1]
    if len(inner) == 1 and inner[0].kind == "IDENT" and inner[0].text == "test":
        return True
    if (
        len(inner) >= 4
        and inner[0].kind == "IDENT"
        and inner[0].text == "all"
        and inner[1].kind == "PUNCT"
        and inner[1].text == "("
    ):
        # Look for top-level `test` argument inside `all(...)`.
        depth = 0
        for tok in inner[2:-1]:
            if tok.kind == "PUNCT" and tok.text == "(":
                depth += 1
            elif tok.kind == "PUNCT" and tok.text == ")":
                depth -= 1
            elif depth == 0 and tok.kind == "IDENT" and tok.text == "test":
                return True
    return False


def strip_cfg_test(tokens: list[Token]) -> list[Token]:
    """Remove any item or block gated by `#[cfg(test)]` (or `#![cfg(test)]` for the whole file)."""
    n = len(tokens)
    # Check file-level inner `#![cfg(test)]`.
    i = 0
    while i + 3 < n and tokens[i].text == "#" and tokens[i + 1].text == "!" and tokens[i + 2].text == "[":
        close = _find_matching(tokens, i + 2, "[", "]")
        if _is_cfg_test_attr(tokens[i + 3 : close]):
            return []
        i = close + 1

    out: list[Token] = []
    i = 0
    while i < n:
        if tokens[i].kind == "PUNCT" and tokens[i].text == "#" and i + 1 < n and tokens[i + 1].text == "[":
            close = _find_matching(tokens, i + 1, "[", "]")
            if _is_cfg_test_attr(tokens[i + 2 : close]):
                # Skip any stacked outer attributes attached to the same item.
                j = close + 1
                while j + 1 < n and tokens[j].text == "#" and tokens[j + 1].text == "[":
                    j = _find_matching(tokens, j + 1, "[", "]") + 1
                i = _skip_rust_item(tokens, j)
                continue
        out.append(tokens[i])
        i += 1
    return out


def _skip_rust_item(tokens: list[Token], start: int) -> int:
    """Skip a single Rust item or expression block starting at `start`."""
    n = len(tokens)
    if start >= n:
        return n

    # Detect whether this item terminates strictly at `;` (e.g. `const`, `static`, `let`, `use`, `type`).
    stmt_until_semi = False
    probe = start
    while probe < n and tokens[probe].kind == "IDENT" and tokens[probe].text in ("pub", "unsafe", "async", "default"):
        probe += 1
        if probe < n and tokens[probe].text == "(":
            probe = _find_matching(tokens, probe, "(", ")") + 1
    if probe < n and tokens[probe].kind == "IDENT" and tokens[probe].text in ("const", "static", "let", "use", "type"):
        # Note `const fn` has a `{ ... }` body, not a trailing `;`.
        if not (tokens[probe].text == "const" and probe + 1 < n and tokens[probe + 1].text == "fn"):
            stmt_until_semi = True

    i = start
    paren_depth = 0
    bracket_depth = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "PUNCT":
            if tok.text == "(":
                paren_depth += 1
            elif tok.text == ")":
                paren_depth = max(0, paren_depth - 1)
            elif tok.text == "[":
                bracket_depth += 1
            elif tok.text == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif paren_depth == 0 and bracket_depth == 0:
                if tok.text == "{":
                    end_brace = _find_matching(tokens, i, "{", "}")
                    if stmt_until_semi:
                        i = end_brace + 1
                        continue
                    return end_brace + 1
                if tok.text == ";":
                    return i + 1
        i += 1
    return n


def parse_imports(tokens: list[Token]) -> tuple[dict[str, str], dict[str, str]]:
    """Collect imported `std::env::*` and `tokio::time::*` function aliases in a file."""
    env_aliases: dict[str, str] = {}
    time_aliases: dict[str, str] = {}
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i].kind == "IDENT" and tokens[i].text == "use":
            semi = i + 1
            while semi < n and not (tokens[semi].kind == "PUNCT" and tokens[semi].text == ";"):
                semi += 1
            stmt = tokens[i + 1 : semi]
            _extract_use_tree(stmt, [], env_aliases, time_aliases)
            i = semi + 1
            continue
        i += 1
    return env_aliases, time_aliases


def _extract_use_tree(
    tokens: list[Token],
    prefix: list[str],
    env_aliases: dict[str, str],
    time_aliases: dict[str, str],
) -> None:
    """Recursively expand a Rust `use` tree into imported symbol -> canonical target mappings."""
    if not tokens:
        return
    # Split on top-level commas first.
    parts: list[list[Token]] = []
    cur: list[Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "PUNCT" and tok.text == "{":
            depth += 1
        elif tok.kind == "PUNCT" and tok.text == "}":
            depth = max(0, depth - 1)
        elif depth == 0 and tok.kind == "PUNCT" and tok.text == ",":
            if cur:
                parts.append(cur)
                cur = []
            continue
        cur.append(tok)
    if cur:
        parts.append(cur)
    if len(parts) > 1:
        for part in parts:
            _extract_use_tree(part, prefix, env_aliases, time_aliases)
        return

    path = list(prefix)
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind == "PUNCT" and tok.text == "::":
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.text == "{":
            close = _find_matching(tokens, i, "{", "}")
            _extract_use_tree(tokens[i + 1 : close], path, env_aliases, time_aliases)
            return
        if tok.kind == "IDENT" and tok.text == "as" and i + 1 < n and tokens[i + 1].kind == "IDENT":
            alias = tokens[i + 1].text
            _record_import(path, alias, env_aliases, time_aliases)
            return
        if tok.kind == "IDENT":
            path.append(tok.text)
        elif tok.kind == "PUNCT" and tok.text == "*":
            path.append("*")
        i += 1
    if path:
        _record_import(path, path[-1], env_aliases, time_aliases)


def _record_import(
    path: list[str],
    alias: str,
    env_aliases: dict[str, str],
    time_aliases: dict[str, str],
) -> None:
    if not path or alias == "_" or alias == "*":
        return
    if path[-1] == "self":
        return
    # Normalize `std::env::<fn>`
    if len(path) >= 3 and path[-3] == "std" and path[-2] == "env" and path[-1] in ENV_FUNCTIONS:
        env_aliases[alias] = path[-1]
    elif len(path) >= 2 and path[-2] == "env" and path[-1] in ENV_FUNCTIONS:
        env_aliases[alias] = path[-1]
    # Normalize `tokio::time::<fn>`
    if len(path) >= 3 and path[-3] == "tokio" and path[-2] == "time" and path[-1] in TOKIO_TIME_FUNCTIONS:
        time_aliases[alias] = path[-1]


def _unquote_rust_str(text: str) -> str:
    """Extract the inner value of a Rust string literal."""
    if text.startswith(('b"', 'c"')):
        text = text[1:]
    if text.startswith(('br', 'cr')):
        text = text[1:]
    if text.startswith("r"):
        first_q = text.find('"')
        last_q = text.rfind('"')
        if first_q != -1 and last_q > first_q:
            return text[first_q + 1 : last_q]
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        return text[1:-1]
    return text


def _split_top_level_args(tokens: list[Token]) -> list[list[Token]]:
    """Split tokens inside `(...)` on top-level commas."""
    args: list[list[Token]] = []
    cur: list[Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "PUNCT" and tok.text in ("(", "[", "{"):
            depth += 1
        elif tok.kind == "PUNCT" and tok.text in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif depth == 0 and tok.kind == "PUNCT" and tok.text == ",":
            args.append(cur)
            cur = []
            continue
        cur.append(tok)
    if cur:
        args.append(cur)
    return args


def _format_duration_expr(expr: list[Token]) -> str:
    """Format a timeout/duration argument cleanly (`30s`, `500ms`, `STALL`, or `dyn`)."""
    if not expr:
        return "dyn"
    # Unwrap `Some(...)`
    if (
        len(expr) >= 4
        and expr[0].kind == "IDENT"
        and expr[0].text == "Some"
        and expr[1].text == "("
        and expr[-1].text == ")"
    ):
        expr = expr[2:-1]
    if not expr:
        return "dyn"
    # Single identifier (usually a constant like `STALL` or `PROBE_TIMEOUT`)
    if len(expr) == 1 and expr[0].kind == "IDENT":
        return expr[0].text
    # Path to a constant like `platform::contain::STALL`
    if all(
        (idx % 2 == 0 and tok.kind == "IDENT") or (idx % 2 == 1 and tok.text == "::")
        for idx, tok in enumerate(expr)
    ):
        return expr[-1].text
    # `Duration::from_secs(N)` / `std::time::Duration::from_millis(N)`
    for idx in range(len(expr) - 3):
        if (
            expr[idx].kind == "IDENT"
            and expr[idx].text == "Duration"
            and expr[idx + 1].text == "::"
            and expr[idx + 2].kind == "IDENT"
            and expr[idx + 2].text in DURATION_CONSTRUCTORS
            and expr[idx + 3].text == "("
        ):
            unit = DURATION_CONSTRUCTORS[expr[idx + 2].text]
            close = _find_matching(expr, idx + 3, "(", ")")
            inner = expr[idx + 4 : close]
            val = _eval_simple_num(inner)
            if val is not None:
                return f"{val}{unit}"
            if len(inner) == 1 and inner[0].kind == "IDENT":
                return inner[0].text
    # Single numeric literal (e.g. `wait_timeout_ms(500)`)
    val = _eval_simple_num(expr)
    if val is not None:
        return val
    return "dyn"


def _eval_simple_num(tokens: list[Token]) -> str | None:
    """Evaluate a simple constant integer/float expression like `30`, `5 * 60`, `1_000`."""
    if not tokens:
        return None
    if len(tokens) == 1 and tokens[0].kind == "NUM":
        cleaned = re.sub(r"(?:u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize|f32|f64)$", "", tokens[0].text)
        return cleaned.replace("_", "")
    # Simple multiplication like `60 * 5` or `10 * 60`
    if (
        len(tokens) == 3
        and tokens[0].kind == "NUM"
        and tokens[1].kind == "PUNCT"
        and tokens[1].text == "*"
        and tokens[2].kind == "NUM"
    ):
        a = _eval_simple_num([tokens[0]])
        b = _eval_simple_num([tokens[2]])
        if a is not None and b is not None and a.isdigit() and b.isdigit():
            return str(int(a) * int(b))
    return None


def _extract_impl_target(header: list[Token]) -> str:
    """Extract the target type name from an `impl ... {` header."""
    # Drop `where ...` clause at top-level.
    trimmed: list[Token] = []
    angle = 0
    paren = 0
    for tok in header:
        if tok.kind == "PUNCT" and tok.text == "<":
            angle += 1
        elif tok.kind == "PUNCT" and tok.text == ">":
            angle = max(0, angle - 1)
        elif tok.kind == "PUNCT" and tok.text == "(":
            paren += 1
        elif tok.kind == "PUNCT" and tok.text == ")":
            paren = max(0, paren - 1)
        elif angle == 0 and paren == 0 and tok.kind == "IDENT" and tok.text == "where":
            break
        trimmed.append(tok)

    # If `impl ... for Type`, keep only what comes after top-level `for`.
    angle = 0
    paren = 0
    for_idx = -1
    for idx, tok in enumerate(trimmed):
        if tok.kind == "PUNCT" and tok.text == "<":
            angle += 1
        elif tok.kind == "PUNCT" and tok.text == ">":
            angle = max(0, angle - 1)
        elif tok.kind == "PUNCT" and tok.text == "(":
            paren += 1
        elif tok.kind == "PUNCT" and tok.text == ")":
            paren = max(0, paren - 1)
        elif angle == 0 and paren == 0 and tok.kind == "IDENT" and tok.text == "for":
            for_idx = idx
    if for_idx != -1:
        trimmed = trimmed[for_idx + 1 :]

    # Pick the last top-level identifier (outside `<...>`).
    angle = 0
    paren = 0
    last_ident = ""
    for tok in trimmed:
        if tok.kind == "PUNCT" and tok.text == "<":
            angle += 1
        elif tok.kind == "PUNCT" and tok.text == ">":
            angle = max(0, angle - 1)
        elif tok.kind == "PUNCT" and tok.text == "(":
            paren += 1
        elif tok.kind == "PUNCT" and tok.text == ")":
            paren = max(0, paren - 1)
        elif angle == 0 and paren == 0 and tok.kind == "IDENT" and tok.text not in ("impl", "unsafe", "const", "dyn", "mut"):
            last_ident = tok.text
    return last_ident


def scan_rust_file(rel_path: str, source: str) -> list[Site]:
    """Scan a single non-test Rust source file and return all env and timer sites."""
    if not any(trigger in source for trigger in QUICK_TRIGGERS):
        return []
    raw_tokens = tokenize_rust(source)
    tokens = strip_cfg_test(raw_tokens)
    if not tokens:
        return []

    env_aliases, time_aliases = parse_imports(tokens)
    sites: list[Site] = []

    # Brace scope stack: each `{` pushes `(kind, name)`.
    scope_stack: list[tuple[str, str]] = []
    # Pending scope label waiting for its `{` at the current paren/bracket depth == 0.
    pending_kind: str = ""
    pending_name: str = ""
    # Statement-level const/static binding active until `;` at `const_depth`.
    active_const: str = ""
    const_depth: int = -1
    paren_depth: int = 0
    bracket_depth: int = 0

    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]

        # Track parentheses/brackets so `;` inside `[u8; 32]` does not clear pending `fn`/`const` headers.
        if tok.kind == "PUNCT":
            if tok.text == "(":
                paren_depth += 1
            elif tok.text == ")":
                paren_depth = max(0, paren_depth - 1)
            elif tok.text == "[":
                bracket_depth += 1
            elif tok.text == "]":
                bracket_depth = max(0, bracket_depth - 1)

        # Track enclosing items for brace-delimited scopes.
        if paren_depth == 0 and bracket_depth == 0:
            if tok.kind == "IDENT" and tok.text == "fn" and i + 1 < n and tokens[i + 1].kind == "IDENT":
                pending_kind = "fn"
                pending_name = tokens[i + 1].text
            elif tok.kind == "IDENT" and tok.text == "mod" and i + 1 < n and tokens[i + 1].kind == "IDENT":
                pending_kind = "mod"
                pending_name = tokens[i + 1].text
            elif tok.kind == "IDENT" and tok.text == "trait" and i + 1 < n and tokens[i + 1].kind == "IDENT":
                pending_kind = "trait"
                pending_name = tokens[i + 1].text
            elif tok.kind == "IDENT" and tok.text == "impl":
                # Only treat as an `impl` block header, not `impl Trait` in fn arg/return types.
                prev_text = tokens[i - 1].text if i > 0 else ";"
                if prev_text in (";", "}", "{", "]", "unsafe"):
                    j = i + 1
                    while j < n and tokens[j].text not in ("{", ";"):
                        j += 1
                    if j < n and tokens[j].text == "{":
                        pending_kind = "impl"
                        pending_name = _extract_impl_target(tokens[i + 1 : j])
            elif tok.kind == "IDENT" and tok.text in ("const", "static"):
                j = i + 1
                if tok.text == "static" and j < n and tokens[j].text == "mut":
                    j += 1
                if j + 1 < n and tokens[j].kind == "IDENT" and tokens[j].text != "fn" and tokens[j + 1].text == ":":
                    active_const = tokens[j].text
                    const_depth = len(scope_stack)

        # Brace push/pop and statement reset.
        if tok.kind == "PUNCT" and tok.text == "{":
            if pending_kind and paren_depth == 0 and bracket_depth == 0:
                scope_stack.append((pending_kind, pending_name))
                pending_kind = ""
                pending_name = ""
            else:
                scope_stack.append(("block", ""))
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.text == "}":
            if scope_stack:
                scope_stack.pop()
            if active_const and len(scope_stack) < const_depth:
                active_const = ""
                const_depth = -1
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.text == ";" and paren_depth == 0 and bracket_depth == 0:
            pending_kind = ""
            pending_name = ""
            if active_const and len(scope_stack) <= const_depth:
                active_const = ""
                const_depth = -1
            i += 1
            continue

        def current_item() -> str:
            parts: list[str] = [name for _, name in scope_stack if name]
            if active_const:
                parts.append(active_const)
            return "::".join(parts) if parts else "<module>"

        # Skip `use ...;` statements completely so imports are never flagged as calls.
        if tok.kind == "IDENT" and tok.text == "use":
            prev_text = tokens[i - 1].text if i > 0 else ";"
            if prev_text in (";", "}", "{", "]", "pub", ")"):
                while i < n and tokens[i].text != ";":
                    i += 1
                i += 1
                continue

        # ------------------------------------------------------------------
        # 1. `option_env!(...)` macro
        # ------------------------------------------------------------------
        if (
            tok.kind == "IDENT"
            and tok.text == "option_env"
            and i + 2 < n
            and tokens[i + 1].text == "!"
            and tokens[i + 2].text == "("
        ):
            close = _find_matching(tokens, i + 2, "(", ")")
            args = _split_top_level_args(tokens[i + 3 : close])
            val = _unquote_rust_str(args[0][0].text) if args and len(args[0]) == 1 and args[0][0].kind == "STR" else "dyn"
            sites.append(Site("env", rel_path, current_item(), "option_env!", val, tok.line))
            i += 1
            continue

        # ------------------------------------------------------------------
        # 2. `std::env::*`, `env::*`, or imported bare/aliased env function
        # ------------------------------------------------------------------
        env_fn: str | None = None
        env_open_paren = -1
        if (
            tok.kind == "IDENT"
            and tok.text == "env"
            and i + 3 < n
            and tokens[i + 1].text == "::"
            and tokens[i + 2].kind == "IDENT"
            and tokens[i + 2].text in ENV_FUNCTIONS
            and tokens[i + 3].text == "("
        ):
            # Ignore `::env::...` only if preceded by something other than `std::`? Actually any `foo::env::var(`
            # outside `std::env::var(` could be a local module `crate::env::var`; only match `std::env::*` or bare `env::*`!
            is_std_or_bare = True
            if i >= 2 and tokens[i - 1].text == "::":
                is_std_or_bare = tokens[i - 2].kind == "IDENT" and tokens[i - 2].text == "std"
            elif i >= 1 and tokens[i - 1].text == ".":
                is_std_or_bare = False
            if is_std_or_bare:
                env_fn = tokens[i + 2].text
                env_open_paren = i + 3
        elif (
            tok.kind == "IDENT"
            and tok.text in env_aliases
            and i + 1 < n
            and tokens[i + 1].text == "("
            and (i == 0 or tokens[i - 1].text not in (".", "::", "fn"))
        ):
            env_fn = env_aliases[tok.text]
            env_open_paren = i + 1

        if env_fn is not None:
            close = _find_matching(tokens, env_open_paren, "(", ")")
            args = _split_top_level_args(tokens[env_open_paren + 1 : close])
            if env_fn in ("vars", "vars_os"):
                val = "-"
            elif args and len(args[0]) == 1 and args[0][0].kind == "STR":
                val = _unquote_rust_str(args[0][0].text)
            else:
                val = "dyn"
            sites.append(
                Site(
                    kind="env",
                    file=rel_path,
                    item=current_item(),
                    what=f"env::{env_fn}",
                    value=val,
                    line=tok.line,
                    forbidden=env_fn in FORBIDDEN_ENV_FUNCTIONS,
                )
            )
            i = env_open_paren + 1
            continue

        # ------------------------------------------------------------------
        # 3. `tokio::time::{timeout, timeout_at, sleep_until}` calls
        # ------------------------------------------------------------------
        tt_fn: str | None = None
        tt_open_paren = -1
        if (
            tok.kind == "IDENT"
            and tok.text == "time"
            and i + 3 < n
            and tokens[i + 1].text == "::"
            and tokens[i + 2].kind == "IDENT"
            and tokens[i + 2].text in TOKIO_TIME_FUNCTIONS
            and tokens[i + 3].text == "("
        ):
            tt_fn = tokens[i + 2].text
            tt_open_paren = i + 3
        elif (
            tok.kind == "IDENT"
            and tok.text in time_aliases
            and i + 1 < n
            and tokens[i + 1].text == "("
            and (i == 0 or tokens[i - 1].text not in (".", "::", "fn"))
        ):
            tt_fn = time_aliases[tok.text]
            tt_open_paren = i + 1

        if tt_fn is not None:
            close = _find_matching(tokens, tt_open_paren, "(", ")")
            args = _split_top_level_args(tokens[tt_open_paren + 1 : close])
            val = _format_duration_expr(args[0]) if args else "dyn"
            sites.append(Site("timer", rel_path, current_item(), f"tokio::{tt_fn}", val, tok.line))
            i = tt_open_paren + 1
            continue

        # ------------------------------------------------------------------
        # 4. Method bounded waits & I/O timeouts (`.recv_timeout(`, `.read_timeout(`, etc.)
        # ------------------------------------------------------------------
        if (
            tok.kind == "PUNCT"
            and tok.text == "."
            and i + 2 < n
            and tokens[i + 1].kind == "IDENT"
            and tokens[i + 1].text in TIMEOUT_METHODS
            and tokens[i + 2].text == "("
        ):
            method = tokens[i + 1].text
            close = _find_matching(tokens, i + 2, "(", ")")
            args = _split_top_level_args(tokens[i + 3 : close])
            # For `wait_timeout(guard, dur)` / `wait_timeout_while(guard, dur, pred)`, duration is arg 1.
            if method in ("wait_timeout", "wait_timeout_while") and len(args) >= 2:
                val = _format_duration_expr(args[1])
            elif args:
                val = _format_duration_expr(args[0])
            else:
                val = "dyn"
            sites.append(Site("timer", rel_path, current_item(), method, val, tokens[i + 1].line))
            i += 3
            continue

        # ------------------------------------------------------------------
        # 5. Hand-made deadlines: `.elapsed() >= / > / <= / < <expr>`
        # ------------------------------------------------------------------
        if (
            tok.kind == "PUNCT"
            and tok.text == "."
            and i + 4 < n
            and tokens[i + 1].kind == "IDENT"
            and tokens[i + 1].text == "elapsed"
            and tokens[i + 2].text == "("
            and tokens[i + 3].text == ")"
            and tokens[i + 4].kind == "PUNCT"
            and tokens[i + 4].text in CMP_OPS
        ):
            rhs_start = i + 5
            rhs_end = rhs_start
            depth = 0
            while rhs_end < n:
                t = tokens[rhs_end]
                if t.kind == "PUNCT" and t.text in ("(", "[", "{"):
                    depth += 1
                elif t.kind == "PUNCT" and t.text in (")", "]", "}"):
                    if depth == 0:
                        break
                    depth -= 1
                elif depth == 0 and t.kind == "PUNCT" and t.text in (";", ",", "&&", "||", "?"):
                    break
                rhs_end += 1
            val = _format_duration_expr(tokens[rhs_start:rhs_end])
            sites.append(Site("timer", rel_path, current_item(), "elapsed_cmp", val, tokens[i + 1].line))
            i += 5
            continue

        # ------------------------------------------------------------------
        # 6. Hand-made deadlines: `Instant::now() + ...` / `checked_add(...)`
        #    and `SystemTime::now() + ...` / `checked_add(...)`
        # ------------------------------------------------------------------
        if (
            tok.kind == "IDENT"
            and tok.text in ("Instant", "SystemTime")
            and i + 5 < n
            and tokens[i + 1].text == "::"
            and tokens[i + 2].kind == "IDENT"
            and tokens[i + 2].text == "now"
            and tokens[i + 3].text == "("
            and tokens[i + 4].text == ")"
        ):
            what = "instant_deadline" if tok.text == "Instant" else "systemtime_deadline"
            if tokens[i + 5].kind == "PUNCT" and tokens[i + 5].text == "+":
                rhs_start = i + 6
                rhs_end = rhs_start
                depth = 0
                while rhs_end < n:
                    t = tokens[rhs_end]
                    if t.kind == "PUNCT" and t.text in ("(", "[", "{"):
                        depth += 1
                    elif t.kind == "PUNCT" and t.text in (")", "]", "}"):
                        if depth == 0:
                            break
                        depth -= 1
                    elif depth == 0 and t.kind == "PUNCT" and t.text in (";", ",", "&&", "||"):
                        break
                    rhs_end += 1
                val = _format_duration_expr(tokens[rhs_start:rhs_end])
                sites.append(Site("timer", rel_path, current_item(), what, val, tok.line))
                i += 6
                continue
            if (
                i + 7 < n
                and tokens[i + 5].text == "."
                and tokens[i + 6].kind == "IDENT"
                and tokens[i + 6].text == "checked_add"
                and tokens[i + 7].text == "("
            ):
                close = _find_matching(tokens, i + 7, "(", ")")
                args = _split_top_level_args(tokens[i + 8 : close])
                val = _format_duration_expr(args[0]) if args else "dyn"
                sites.append(Site("timer", rel_path, current_item(), what, val, tok.line))
                i += 8
                continue

        i += 1

    return disambiguate_sites(sites)


def disambiguate_sites(sites: list[Site]) -> list[Site]:
    """Append `#2`, `#3`, ... to `item` when the same `(file, item, what)` occurs multiple times."""
    counts: Counter[tuple[str, str, str, str]] = Counter()
    out: list[Site] = []
    for s in sites:
        base_key = (s.kind, s.file, s.item, s.what)
        counts[base_key] += 1
        n = counts[base_key]
        item = s.item if n == 1 else f"{s.item}#{n}"
        out.append(Site(s.kind, s.file, item, s.what, s.value, s.line, s.forbidden))
    return out


def is_test_rs_file(rel: Path) -> bool:
    """Return True for test, benchmark, or example Rust files excluded from production scanning."""
    if any(part in SKIP_DIRS for part in rel.parts):
        return True
    name = rel.name
    if name == "tests.rs" or name.endswith("_tests.rs") or name.endswith("_test.rs") or name.startswith("test_"):
        return True
    return False


def scan_repo(repo_root: Path) -> tuple[list[Site], list[Site]]:
    """Scan `crates/**/*.rs` under `repo_root` and return `(env_sites, timer_sites)`."""
    crates_dir = repo_root / "crates"
    env_sites: list[Site] = []
    timer_sites: list[Site] = []
    if not crates_dir.is_dir():
        return env_sites, timer_sites

    for path in sorted(crates_dir.rglob("*.rs")):
        rel = path.relative_to(repo_root)
        if is_test_rs_file(rel):
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        for site in scan_rust_file(rel.as_posix(), source):
            if site.kind == "env":
                env_sites.append(site)
            else:
                timer_sites.append(site)
    return env_sites, timer_sites


def parse_allowlist(path: Path, kind: Literal["env", "timer"]) -> tuple[list[AllowEntry], list[str]]:
    """Parse `env.txt` or `timers.txt` into entries plus any format/category validation errors."""
    entries: list[AllowEntry] = []
    errors: list[str] = []
    if not path.is_file():
        errors.append(f"{path.name}: missing allowlist file")
        return entries, errors

    seen: set[tuple[str, str, str]] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 6:
            errors.append(f"{path.name}:{lineno}: expected 6 `|`-separated fields, got {len(parts)}: {line}")
            continue
        file_p, item, what, value, category, reason = parts
        if not file_p or not item or not what or not value or not category or not reason:
            errors.append(f"{path.name}:{lineno}: empty field in allowlist entry: {line}")
            continue
        if reason == "NEEDS_REVIEW":
            errors.append(f"{path.name}:{lineno}: placeholder reason `NEEDS_REVIEW` must be replaced with a real justification: {line}")
            continue
        if kind == "env":
            if category not in ENV_CATEGORIES:
                errors.append(
                    f"{path.name}:{lineno}: invalid env category {category!r} "
                    f"(expected one of {sorted(ENV_CATEGORIES)}): {line}"
                )
            if what == "env::set_var":
                errors.append(f"{path.name}:{lineno}: `env::set_var` is forbidden outside tests and cannot be allowlisted")
        else:
            if category not in TIMER_BASE_CATEGORIES and not TODO_CATEGORY_RE.match(category):
                errors.append(
                    f"{path.name}:{lineno}: invalid timer category {category!r} "
                    f"(expected a..e, n, or `todo <issue>`): {line}"
                )
        key = (file_p, item, what)
        if key in seen:
            errors.append(f"{path.name}:{lineno}: duplicate allowlist key {key}")
            continue
        seen.add(key)
        entries.append(AllowEntry(file_p, item, what, value, category, reason))
    return entries, errors


def check_repo(repo_root: Path) -> tuple[list[str], int, int]:
    """Run the full xs-254 guard against `repo_root` and return `(errors, env_count, timer_count)`."""
    env_sites, timer_sites = scan_repo(repo_root)
    errors: list[str] = []

    # 1. Hard fail on forbidden `std::env::set_var` anywhere outside tests.
    for s in env_sites:
        if s.forbidden:
            errors.append(
                f"FORBIDDEN {s.what}({s.value}) outside tests at {s.file}:{s.line} (in {s.item}): "
                "mutating process environment outside tests is forbidden (xs-254 / cl-1380)"
            )

    # 2. Check both allowlists bidirectionally (unlisted site = error; stale entry = error).
    errors.extend(_check_kind(repo_root / "env.txt", "env", [s for s in env_sites if not s.forbidden]))
    errors.extend(_check_kind(repo_root / "timers.txt", "timer", timer_sites))
    return errors, len(env_sites), len(timer_sites)


def _check_kind(allow_path: Path, kind: Literal["env", "timer"], sites: list[Site]) -> list[str]:
    entries, errors = parse_allowlist(allow_path, kind)
    allowed_by_key: dict[tuple[str, str, str], AllowEntry] = {e.key(): e for e in entries}
    found_by_key: dict[tuple[str, str, str], Site] = {s.key(): s for s in sites}

    for key, site in sorted(found_by_key.items()):
        if key not in allowed_by_key:
            errors.append(
                f"{allow_path.name}: UNLISTED {kind} site at {site.file}:{site.line} -> "
                f"{site.file} | {site.item} | {site.what} | {site.value} | <category> | <reason>"
            )

    for key, entry in sorted(allowed_by_key.items()):
        if key not in found_by_key:
            errors.append(
                f"{allow_path.name}: STALE entry (no longer present in code) -> {entry.format_line()}"
            )

    return errors


def write_allowlists(repo_root: Path) -> tuple[int, int]:
    """Regenerate `env.txt` and `timers.txt`, preserving existing categories and reasons."""
    env_sites, timer_sites = scan_repo(repo_root)
    forbidden = [s for s in env_sites if s.forbidden]
    if forbidden:
        for s in forbidden:
            print(f"error: forbidden {s.what} at {s.file}:{s.line} (in {s.item})", file=sys.stderr)
        sys.exit(1)

    _write_one(
        repo_root / "env.txt",
        "env",
        env_sites,
        header=[
            "# xs-254 environment access allowlist (tracker/design/liveness.md §8, tracker/design/env-and-config.md).",
            "# Checked by scripts/ci/check-timers-and-env.py in .github/workflows/build.yaml.",
            "# Categories: secret | config | standard | handoff | build. `std::env::set_var` is forbidden outside tests.",
            "# Format: file | item | what | value | category | reason",
        ],
    )
    _write_one(
        repo_root / "timers.txt",
        "timer",
        timer_sites,
        header=[
            "# xs-254 bounded wait / timeout / deadline allowlist (tracker/design/liveness.md §4 & §8).",
            "# Checked by scripts/ci/check-timers-and-env.py in .github/workflows/build.yaml.",
            "# Categories: a (single-call silence) | b (caller/user lifetime) | c (heartbeat lease) | d (owner ruling) | e (after evidence) | n (non-ending) | todo <issue>.",
            "# Format: file | item | what | value | category | reason",
        ],
    )
    return len(env_sites), len(timer_sites)


def _write_one(
    path: Path,
    kind: Literal["env", "timer"],
    sites: list[Site],
    header: list[str],
) -> None:
    existing: list[AllowEntry] = []
    if path.is_file():
        existing, _ = parse_allowlist(path, kind)
    by_key: dict[tuple[str, str, str], AllowEntry] = {e.key(): e for e in existing}
    # Carry reason across file moves when (item, what, value) matches uniquely.
    by_move: dict[tuple[str, str, str], AllowEntry] = {}
    move_counts: Counter[tuple[str, str, str]] = Counter((e.item, e.what, e.value) for e in existing)
    for e in existing:
        mk = (e.item, e.what, e.value)
        if move_counts[mk] == 1:
            by_move[mk] = e

    lines: list[str] = list(header)
    for site in sorted(sites, key=lambda s: (s.file, s.item, s.what)):
        prev = by_key.get(site.key()) or by_move.get((site.item, site.what, site.value))
        if prev is not None:
            entry = AllowEntry(site.file, site.item, site.what, site.value, prev.category, prev.reason)
        else:
            default_cat = "standard" if kind == "env" else "todo xs-254"
            entry = AllowEntry(site.file, site.item, site.what, site.value, default_cat, "NEEDS_REVIEW")
        lines.append(entry.format_line())

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="xs-254 CI guard for production Rust env reads and bounded timers.")
    parser.add_argument("--check", action="store_true", help="Verify allowlists match code (default).")
    parser.add_argument("--write", action="store_true", help="Regenerate env.txt and timers.txt preserving reasons.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root: Path = args.root.resolve()

    if args.write:
        env_count, timer_count = write_allowlists(repo_root)
        print(f"check-timers-and-env: wrote env.txt ({env_count} sites) and timers.txt ({timer_count} sites)")
        return 0

    errors, env_count, timer_count = check_repo(repo_root)
    if errors:
        print(
            "::error::xs-254 timer/env guard failed (register legitimate sites in env.txt / timers.txt with category & reason):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    print(
        f"check-timers-and-env: OK ({env_count} env sites in env.txt, "
        f"{timer_count} timer/deadline sites in timers.txt, 0 set_var outside tests)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
