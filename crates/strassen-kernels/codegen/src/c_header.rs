//! Zero-dependency C/C++20 ABI header parser for
//! `crates/strassen-kernels/csrc/include/strassen_kernels_abi.h` (`cr-440`).
//!
//! Uses `std` only so both Cargo `build.rs` and offline CUDA container CMake builds parse the
//! single-source-of-truth C header directly into [`KernelSpec`] with strict validation and zero
//! external crates.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    ArgSpec, BundleField, BundleSpec, KernelEntry, KernelSpec, StructConst, StructField,
    StructSpec, VALID_OSES, VALID_SM_ARCHES, validate_spec,
};

#[derive(Debug, Clone)]
enum AttrValue {
    Str(String),
    Int(i64),
    Bool(bool),
}

impl AttrValue {
    fn as_str(&self, key: &str, ctx: &str) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            other => Err(format!(
                "{ctx}: expected string for `{key}`, got {other:?}"
            )),
        }
    }

    fn as_bool(&self, key: &str, ctx: &str) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            other => Err(format!("{ctx}: expected bool for `{key}`, got {other:?}")),
        }
    }

    fn as_u32(&self, key: &str, ctx: &str) -> Result<u32, String> {
        match self {
            Self::Int(v) => u32::try_from(*v)
                .map_err(|_| format!("{ctx}: `{key}` out of u32 range: {v}")),
            other => Err(format!(
                "{ctx}: expected integer for `{key}`, got {other:?}"
            )),
        }
    }
}

struct AttrMap {
    entries: BTreeMap<String, AttrValue>,
}

impl AttrMap {
    fn reject_unknown(&self, ctx: &str, allowed: &[&str]) -> Result<(), String> {
        for key in self.entries.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!(
                    "unknown key `{key}` in {ctx} (allowed keys: {})",
                    allowed.join(", ")
                ));
            }
        }
        Ok(())
    }

    fn req_str(&self, key: &str, ctx: &str) -> Result<String, String> {
        self.entries
            .get(key)
            .ok_or_else(|| format!("{ctx}: missing required key `{key}`"))?
            .as_str(key, ctx)
            .map(ToString::to_string)
    }

    fn opt_str(&self, key: &str, ctx: &str) -> Result<Option<String>, String> {
        match self.entries.get(key) {
            Some(v) => Ok(Some(v.as_str(key, ctx)?.to_string())),
            None => Ok(None),
        }
    }

    fn opt_bool(&self, key: &str, ctx: &str) -> Result<Option<bool>, String> {
        match self.entries.get(key) {
            Some(v) => Ok(Some(v.as_bool(key, ctx)?)),
            None => Ok(None),
        }
    }

    fn opt_u32(&self, key: &str, ctx: &str) -> Result<Option<u32>, String> {
        match self.entries.get(key) {
            Some(v) => Ok(Some(v.as_u32(key, ctx)?)),
            None => Ok(None),
        }
    }
}

/// Strip C/C++ `//` line comments, `/* ... */` block comments, and `#...` preprocessor
/// directives while preserving exact line numbers and string literals.
fn strip_comments_and_preproc(src: &str) -> Result<String, String> {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    let mut line = 1usize;
    let mut at_line_start = true;

    while i < b.len() {
        if at_line_start {
            let mut j = i;
            while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                j += 1;
            }
            if j < b.len() && b[j] == b'#' {
                while j < b.len() {
                    if b[j] == b'\\' && j + 1 < b.len() && b[j + 1] == b'\n' {
                        out.push(b'\n');
                        line += 1;
                        j += 2;
                    } else if b[j] == b'\\'
                        && j + 2 < b.len()
                        && b[j + 1] == b'\r'
                        && b[j + 2] == b'\n'
                    {
                        out.push(b'\n');
                        line += 1;
                        j += 3;
                    } else if b[j] == b'\n' {
                        out.push(b'\n');
                        line += 1;
                        j += 1;
                        break;
                    } else {
                        j += 1;
                    }
                }
                i = j;
                at_line_start = true;
                continue;
            }
        }

        let c = b[i];
        let next = b.get(i + 1).copied();

        if c == b'/' && next == Some(b'/') {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && next == Some(b'*') {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i < b.len() {
                if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    i += 2;
                    closed = true;
                    break;
                }
                if b[i] == b'\n' {
                    out.push(b'\n');
                    line += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(format!("line {start_line}: unterminated block comment"));
            }
            out.push(b' ');
            continue;
        }
        if c == b'"' {
            let start_line = line;
            out.push(b'"');
            i += 1;
            let mut closed = false;
            while i < b.len() {
                let ch = b[i];
                if ch == b'\n' {
                    return Err(format!("line {start_line}: unterminated string literal"));
                }
                out.push(ch);
                if ch == b'\\' && i + 1 < b.len() {
                    i += 1;
                    out.push(b[i]);
                    i += 1;
                    continue;
                }
                i += 1;
                if ch == b'"' {
                    closed = true;
                    break;
                }
            }
            if !closed {
                return Err(format!("line {start_line}: unterminated string literal"));
            }
            at_line_start = false;
            continue;
        }

        out.push(c);
        if c == b'\n' {
            line += 1;
            at_line_start = true;
        } else if c != b' ' && c != b'\t' && c != b'\r' {
            at_line_start = false;
        }
        i += 1;
    }

    String::from_utf8(out).map_err(|e| format!("invalid UTF-8 in ABI header: {e}"))
}

/// Convert a C/C++ type spelling from `strassen_kernels_abi.h` to the canonical ABI type string
/// recognized by [`crate::map_abi_type`].
fn c_type_to_canonical(raw: &str, struct_names: &BTreeSet<String>) -> Result<String, String> {
    let mut tokens: Vec<&str> = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'*' {
            tokens.push("*");
            i += 1;
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'*' {
                i += 1;
            }
            tokens.push(&raw[start..i]);
        }
    }

    let simple = match tokens.as_slice() {
        ["CuResult"] => Some("CuResult"),
        ["int"] => Some("c_int"),
        ["int32_t"] => Some("i32"),
        ["uint32_t"] => Some("u32"),
        ["int64_t"] => Some("i64"),
        ["uint64_t"] => Some("u64"),
        ["size_t"] => Some("usize"),
        ["float"] => Some("f32"),
        ["bool"] => Some("bool"),
        ["cudaStream_t"] => Some("CuStream"),
        ["const", "void", "*"] => Some("*const c_void"),
        ["void", "*"] => Some("*mut c_void"),
        ["const", "void", "*", "const", "*"] => Some("*const *const c_void"),
        ["const", "int8_t", "*"] => Some("*const i8"),
        ["int8_t", "*"] => Some("*mut i8"),
        ["const", "uint8_t", "*"] => Some("*const u8"),
        ["uint8_t", "*"] => Some("*mut u8"),
        ["const", "int32_t", "*"] => Some("*const i32"),
        ["int32_t", "*"] => Some("*mut i32"),
        ["const", "int", "*"] => Some("*const c_int"),
        ["int", "*"] => Some("*mut c_int"),
        ["const", "int64_t", "*"] => Some("*const i64"),
        ["int64_t", "*"] => Some("*mut i64"),
        ["const", "float", "*"] => Some("*const f32"),
        ["float", "*"] => Some("*mut f32"),
        ["const", "size_t", "*"] => Some("*const usize"),
        ["size_t", "*"] => Some("*mut usize"),
        _ => None,
    };
    if let Some(canon) = simple {
        return Ok(canon.to_string());
    }

    // `const StructName*` or `const struct StructName*`
    if let ["const", name, "*"] | ["const", "struct", name, "*"] = tokens.as_slice()
        && struct_names.contains(*name)
    {
        return Ok(format!("*const {name}"));
    }
    // `StructName*` or `struct StructName*`
    if let [name, "*"] | ["struct", name, "*"] = tokens.as_slice()
        && struct_names.contains(*name)
    {
        return Ok(format!("*mut {name}"));
    }

    Err(format!("unsupported C ABI type `{}`", raw.trim()))
}

fn split_type_and_name<'a>(decl: &'a str, ctx: &str) -> Result<(&'a str, &'a str), String> {
    let trimmed = decl.trim();
    if trimmed.is_empty() {
        return Err(format!("{ctx}: empty declaration"));
    }
    let bytes = trimmed.as_bytes();
    let mut name_start = bytes.len();
    while name_start > 0
        && (bytes[name_start - 1].is_ascii_alphanumeric() || bytes[name_start - 1] == b'_')
    {
        name_start -= 1;
    }
    let name = &trimmed[name_start..];
    let ty = trimmed[..name_start].trim();
    if name.is_empty()
        || name.as_bytes()[0].is_ascii_digit()
        || ty.is_empty()
    {
        return Err(format!("{ctx}: invalid C declaration `{trimmed}`"));
    }
    Ok((ty, name))
}

struct Cursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Cursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn read_ident(&mut self) -> Option<&'a str> {
        self.skip_ws();
        let start = self.pos;
        if let Some(first) = self.peek()
            && (first.is_ascii_alphabetic() || first == b'_')
        {
            self.bump();
            while let Some(b) = self.peek() {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            return Some(&self.src[start..self.pos]);
        }
        None
    }

    fn read_balanced(&mut self, open: u8, close: u8) -> Result<&'a str, String> {
        self.skip_ws();
        let start_line = self.line;
        if self.bump() != Some(open) {
            return Err(format!(
                "line {start_line}: expected `{}`",
                open as char
            ));
        }
        let start = self.pos;
        let mut depth = 1usize;
        let mut in_str = false;
        while let Some(b) = self.bump() {
            if in_str {
                if b == b'\\' {
                    let _ = self.bump();
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    return Ok(&self.src[start..self.pos - 1]);
                }
            }
        }
        Err(format!(
            "line {start_line}: unterminated `{}`...`{}`",
            open as char, close as char
        ))
    }

    fn read_until_semicolon(&mut self) -> Result<&'a str, String> {
        let start_line = self.line;
        let start = self.pos;
        let mut in_str = false;
        while let Some(b) = self.bump() {
            if in_str {
                if b == b'\\' {
                    let _ = self.bump();
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == b';' {
                return Ok(&self.src[start..self.pos - 1]);
            }
        }
        Err(format!("line {start_line}: expected terminating `;`"))
    }

    fn skip_plain_c_decl(&mut self) -> Result<(), String> {
        let start_line = self.line;
        while let Some(b) = self.peek() {
            if b == b';' {
                self.bump();
                return Ok(());
            }
            if b == b'{' {
                let _ = self.read_balanced(b'{', b'}')?;
                continue;
            }
            self.bump();
        }
        Err(format!(
            "line {start_line}: unterminated C declaration (missing `;`)"
        ))
    }
}

fn parse_attr_map(raw: &str, ctx: &str) -> Result<AttrMap, String> {
    let mut entries = BTreeMap::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i == key_start {
            return Err(format!(
                "{ctx}: expected attribute key near `{}`",
                &raw[i..raw.len().min(i + 24)]
            ));
        }
        let key = raw[key_start..i].to_string();

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b'=') {
            return Err(format!("{ctx}: expected `=` after key `{key}`"));
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }

        let val = match bytes.get(i).copied() {
            Some(b'"') => {
                i += 1;
                let mut out = Vec::new();
                let mut closed = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    i += 1;
                    match b {
                        b'"' => {
                            closed = true;
                            break;
                        }
                        b'\\' => {
                            if i >= bytes.len() {
                                return Err(format!("{ctx}: unterminated escape in `{key}`"));
                            }
                            let esc = bytes[i];
                            i += 1;
                            match esc {
                                b'"' => out.push(b'"'),
                                b'\\' => out.push(b'\\'),
                                b'n' => out.push(b'\n'),
                                b'r' => out.push(b'\r'),
                                b't' => out.push(b'\t'),
                                other => {
                                    return Err(format!(
                                        "{ctx}: unsupported escape `\\{}` in `{key}`",
                                        other as char
                                    ));
                                }
                            }
                        }
                        _ => out.push(b),
                    }
                }
                if !closed {
                    return Err(format!("{ctx}: unterminated string value for `{key}`"));
                }
                let s = String::from_utf8(out)
                    .map_err(|e| format!("{ctx}: invalid UTF-8 in `{key}`: {e}"))?;
                AttrValue::Str(s)
            }
            Some(_) => {
                let val_start = i;
                while i < bytes.len() && bytes[i] != b',' {
                    i += 1;
                }
                let raw_val = raw[val_start..i].trim();
                if raw_val == "true" {
                    AttrValue::Bool(true)
                } else if raw_val == "false" {
                    AttrValue::Bool(false)
                } else {
                    let v = raw_val
                        .replace('_', "")
                        .parse::<i64>()
                        .map_err(|e| format!("{ctx}: invalid value `{raw_val}` for `{key}`: {e}"))?;
                    AttrValue::Int(v)
                }
            }
            None => return Err(format!("{ctx}: missing value for `{key}`")),
        };

        if entries.insert(key.clone(), val).is_some() {
            return Err(format!("{ctx}: duplicate key `{key}`"));
        }
    }

    Ok(AttrMap { entries })
}

fn parse_csv_strings(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn parse_struct_body(
    body: &str,
    struct_name: &str,
    struct_names: &BTreeSet<String>,
) -> Result<(Vec<StructField>, Vec<StructConst>), String> {
    let mut fields = Vec::new();
    let mut consts = Vec::new();
    let mut const_names = BTreeSet::new();
    let mut cur = Cursor::new(body);

    loop {
        cur.skip_ws();
        if cur.peek().is_none() {
            break;
        }
        if cur.peek() == Some(b';') {
            cur.bump();
            continue;
        }

        let rest = &cur.src[cur.pos..];
        if let Some(after) = rest.strip_prefix("STRASSEN_CONST")
            && after
                .as_bytes()
                .first()
                .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_')
        {
            for _ in 0.."STRASSEN_CONST".len() {
                cur.bump();
            }
            let args_raw = cur.read_balanced(b'(', b')')?;
            cur.skip_ws();
            if cur.peek() == Some(b';') {
                cur.bump();
            }
            let parts: Vec<&str> = args_raw.split(',').map(str::trim).collect();
            if parts.len() != 3 {
                return Err(format!(
                    "struct `{struct_name}`: STRASSEN_CONST expects 3 arguments (type, name, value), got `{args_raw}`"
                ));
            }
            let ty = c_type_to_canonical(parts[0], struct_names)
                .map_err(|e| format!("struct `{struct_name}` const `{}`: {e}", parts[1]))?;
            let cname = parts[1].to_string();
            let val = parts[2].replace('_', "").parse::<i64>().map_err(|e| {
                format!(
                    "struct `{struct_name}` const `{cname}` invalid integer `{}`: {e}",
                    parts[2]
                )
            })?;
            const_names.insert(cname.clone());
            consts.push(StructConst {
                name: cname,
                ty,
                value: val,
            });
            continue;
        }

        if rest.starts_with("STRASSEN_") {
            let bad = cur.read_ident().unwrap_or("STRASSEN_?");
            return Err(format!(
                "struct `{struct_name}`: unexpected macro `{bad}` inside struct body"
            ));
        }

        let stmt = cur.read_until_semicolon()?.trim();
        if stmt.is_empty() {
            continue;
        }

        let (decl_part, default_raw) = if let Some(def_idx) = stmt.find("STRASSEN_DEFAULT") {
            let after_kw = &stmt[def_idx + "STRASSEN_DEFAULT".len()..];
            let lp = after_kw
                .find('(')
                .ok_or_else(|| format!("struct `{struct_name}`: expected `(` after STRASSEN_DEFAULT"))?;
            let rp = after_kw
                .rfind(')')
                .ok_or_else(|| format!("struct `{struct_name}`: expected `)` for STRASSEN_DEFAULT"))?;
            if rp <= lp {
                return Err(format!(
                    "struct `{struct_name}`: malformed STRASSEN_DEFAULT in `{stmt}`"
                ));
            }
            let trailing = after_kw[rp + 1..].trim();
            if !trailing.is_empty() {
                return Err(format!(
                    "struct `{struct_name}`: unexpected tokens `{trailing}` after STRASSEN_DEFAULT"
                ));
            }
            (
                stmt[..def_idx].trim(),
                Some(after_kw[lp + 1..rp].trim()),
            )
        } else {
            (stmt, None)
        };

        let (raw_ty, fname) =
            split_type_and_name(decl_part, &format!("struct `{struct_name}` field"))?;
        let fty = c_type_to_canonical(raw_ty, struct_names)
            .map_err(|e| format!("struct `{struct_name}` field `{fname}`: {e}"))?;

        let default_expr = match default_raw {
            None => None,
            Some(expr) => {
                let converted = if expr == "nullptr" || expr == "NULL" {
                    if fty.starts_with("*mut ") {
                        "std::ptr::null_mut()".to_string()
                    } else if fty.starts_with("*const ") {
                        "std::ptr::null()".to_string()
                    } else {
                        return Err(format!(
                            "struct `{struct_name}` field `{fname}`: `nullptr` default on non-pointer type `{fty}`"
                        ));
                    }
                } else if const_names.contains(expr) {
                    format!("Self::{expr}")
                } else if fty == "f32" {
                    expr.strip_suffix('f')
                        .or_else(|| expr.strip_suffix('F'))
                        .unwrap_or(expr)
                        .to_string()
                } else {
                    expr.to_string()
                };
                Some(converted)
            }
        };

        fields.push(StructField {
            name: fname.to_string(),
            ty: fty,
            default_expr,
        });
    }

    Ok((fields, consts))
}

fn parse_kernel_prototype(
    proto_raw: &str,
    struct_names: &BTreeSet<String>,
    line: usize,
) -> Result<(String, String, Vec<ArgSpec>), String> {
    let mut proto = proto_raw.trim();
    if let Some(rest) = proto.strip_prefix("STRASSEN_EXPORT")
        && rest
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_')
    {
        proto = rest.trim();
    }

    let lp = proto
        .find('(')
        .ok_or_else(|| format!("line {line}: expected `(` in kernel prototype `{proto}`"))?;
    let rp = proto
        .rfind(')')
        .ok_or_else(|| format!("line {line}: expected `)` in kernel prototype `{proto}`"))?;
    if rp <= lp || !proto[rp + 1..].trim().is_empty() {
        return Err(format!("line {line}: malformed kernel prototype `{proto}`"));
    }

    let head = proto[..lp].trim();
    let params_raw = proto[lp + 1..rp].trim();
    let (ret_raw, fn_name) =
        split_type_and_name(head, &format!("line {line}: kernel prototype"))?;
    let ret = c_type_to_canonical(ret_raw, struct_names)
        .map_err(|e| format!("line {line}: kernel `{fn_name}` return type: {e}"))?;

    let mut args = Vec::new();
    if !params_raw.is_empty() && params_raw != "void" {
        for param in params_raw.split(',') {
            let p = param.trim();
            if p.is_empty() {
                return Err(format!(
                    "line {line}: empty parameter in kernel `{fn_name}` prototype"
                ));
            }
            let (pty_raw, pname) =
                split_type_and_name(p, &format!("line {line}: kernel `{fn_name}` parameter"))?;
            let pty = c_type_to_canonical(pty_raw, struct_names)
                .map_err(|e| format!("line {line}: kernel `{fn_name}` arg `{pname}`: {e}"))?;
            args.push(ArgSpec {
                name: pname.to_string(),
                ty: pty,
            });
        }
    }

    Ok((fn_name.to_string(), ret, args))
}

/// Parse a `strassen_kernels_abi.h` C/C++20 ABI specification header into a validated
/// [`KernelSpec`].
pub fn parse_c_header_spec(src: &str) -> Result<KernelSpec, String> {
    const STRUCT_KEYS: &[&str] = &["name", "c_name", "default"];
    const KERNEL_KEYS: &[&str] = &[
        "fn_type",
        "unit",
        "group",
        "precision",
        "sm",
        "os",
        "domain",
        "head_dims",
        "max_spill_bytes",
        "optional",
        "guard",
        "required_symbol",
        "table_slot",
    ];
    const BUNDLE_KEYS: &[&str] = &["name", "all_optional"];

    let clean = strip_comments_and_preproc(src)?;
    let mut cur = Cursor::new(&clean);

    let mut schema_version: Option<u32> = None;
    let mut abi_version: Option<u32> = None;
    let mut structs: Vec<StructSpec> = Vec::new();
    let mut struct_names: BTreeSet<String> = BTreeSet::new();
    let mut kernels: Vec<KernelEntry> = Vec::new();
    let mut bundles: Vec<BundleSpec> = Vec::new();

    loop {
        cur.skip_ws();
        let Some(b) = cur.peek() else {
            break;
        };
        if b == b'}' || b == b';' {
            cur.bump();
            continue;
        }

        let item_line = cur.line;
        let ident = cur.read_ident().ok_or_else(|| {
            format!(
                "line {item_line}: unexpected character `{}` in header",
                b as char
            )
        })?;

        match ident {
            "STRASSEN_SCHEMA_VERSION" => {
                let raw = cur.read_balanced(b'(', b')')?.trim();
                let v = raw.parse::<u32>().map_err(|e| {
                    format!("line {item_line}: invalid STRASSEN_SCHEMA_VERSION({raw}): {e}")
                })?;
                if schema_version.replace(v).is_some() {
                    return Err(format!("line {item_line}: duplicate STRASSEN_SCHEMA_VERSION"));
                }
            }
            "STRASSEN_ABI_VERSION" => {
                let raw = cur.read_balanced(b'(', b')')?.trim();
                let v = raw.parse::<u32>().map_err(|e| {
                    format!("line {item_line}: invalid STRASSEN_ABI_VERSION({raw}): {e}")
                })?;
                if abi_version.replace(v).is_some() {
                    return Err(format!("line {item_line}: duplicate STRASSEN_ABI_VERSION"));
                }
            }
            "STRASSEN_NAMESPACE_BEGIN" | "STRASSEN_NAMESPACE_END" | "STRASSEN_TYPEDEF_NS" => {
                let _ = cur.read_balanced(b'(', b')')?;
            }
            "STRASSEN_STRUCT" => {
                let attr_raw = cur.read_balanced(b'(', b')')?;
                let attrs = parse_attr_map(attr_raw, &format!("line {item_line}: STRASSEN_STRUCT"))?;
                let mut kw = cur.read_ident().ok_or_else(|| {
                    format!("line {item_line}: expected `struct` or `typedef struct` after STRASSEN_STRUCT")
                })?;
                if kw == "typedef" {
                    kw = cur.read_ident().ok_or_else(|| {
                        format!("line {item_line}: expected `struct` after `typedef`")
                    })?;
                }
                if kw != "struct" {
                    return Err(format!(
                        "line {item_line}: expected `struct` after STRASSEN_STRUCT, got `{kw}`"
                    ));
                }
                let c_tag = cur.read_ident().ok_or_else(|| {
                    format!("line {item_line}: expected struct tag name after `struct`")
                })?;
                let ctx = format!("STRASSEN_STRUCT `{c_tag}`");
                attrs.reject_unknown(&ctx, STRUCT_KEYS)?;
                let name = attrs
                    .opt_str("name", &ctx)?
                    .unwrap_or_else(|| c_tag.to_string());
                let c_name = attrs
                    .opt_str("c_name", &ctx)?
                    .unwrap_or_else(|| name.clone());
                let derive_default = attrs.opt_bool("default", &ctx)?.unwrap_or(false);

                let body = cur.read_balanced(b'{', b'}')?;
                cur.skip_ws();
                if cur.peek() != Some(b';') {
                    let _alias = cur.read_ident().ok_or_else(|| {
                        format!("line {}: expected typedef alias or `;` after struct `{c_tag}`", cur.line)
                    })?;
                    cur.skip_ws();
                }
                if cur.bump() != Some(b';') {
                    return Err(format!(
                        "line {}: expected `;` after struct `{c_tag}`",
                        cur.line
                    ));
                }

                let (fields, consts) = parse_struct_body(body, &name, &struct_names)?;
                struct_names.insert(name.clone());
                structs.push(StructSpec {
                    name,
                    c_name,
                    derive_default,
                    fields,
                    consts,
                });
            }
            "STRASSEN_KERNEL" => {
                let attr_raw = cur.read_balanced(b'(', b')')?;
                let proto_line = cur.line;
                let proto_raw = cur.read_until_semicolon()?;
                let (name, ret, args) = parse_kernel_prototype(proto_raw, &struct_names, proto_line)?;

                let ctx = format!("STRASSEN_KERNEL `{name}`");
                let attrs = parse_attr_map(attr_raw, &ctx)?;
                attrs.reject_unknown(&ctx, KERNEL_KEYS)?;

                let table_slot = attrs.opt_bool("table_slot", &ctx)?.unwrap_or(true);
                let fn_type = if table_slot {
                    attrs.req_str("fn_type", &ctx)?
                } else {
                    attrs.opt_str("fn_type", &ctx)?.unwrap_or_default()
                };
                let unit = attrs.req_str("unit", &ctx)?;
                let group = attrs.req_str("group", &ctx)?;
                let precision = attrs.req_str("precision", &ctx)?;

                let sm = match attrs.opt_str("sm", &ctx)? {
                    None => VALID_SM_ARCHES.iter().map(|s| (*s).to_string()).collect(),
                    Some(raw) if raw.trim() == "all" => {
                        VALID_SM_ARCHES.iter().map(|s| (*s).to_string()).collect()
                    }
                    Some(raw) => parse_csv_strings(&raw),
                };
                let os = match attrs.opt_str("os", &ctx)? {
                    None => VALID_OSES.iter().map(|s| (*s).to_string()).collect(),
                    Some(raw) if raw.trim() == "all" => {
                        VALID_OSES.iter().map(|s| (*s).to_string()).collect()
                    }
                    Some(raw) => parse_csv_strings(&raw),
                };
                let domain = match attrs.opt_str("domain", &ctx)? {
                    Some(raw) => parse_csv_strings(&raw),
                    None => Vec::new(),
                };
                let head_dims = match attrs.opt_str("head_dims", &ctx)? {
                    Some(raw) => {
                        let mut dims = Vec::new();
                        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            let d = tok.parse::<i32>().map_err(|e| {
                                format!("{ctx}: invalid head_dim `{tok}`: {e}")
                            })?;
                            dims.push(d);
                        }
                        dims
                    }
                    None => Vec::new(),
                };
                let max_spill_bytes = attrs.opt_u32("max_spill_bytes", &ctx)?.unwrap_or(0);
                let optional = attrs.opt_bool("optional", &ctx)?.unwrap_or(false);
                let guard = attrs.opt_str("guard", &ctx)?;
                let required_symbol = attrs.opt_bool("required_symbol", &ctx)?.unwrap_or(false);

                kernels.push(KernelEntry {
                    name,
                    fn_type,
                    unit,
                    group,
                    precision,
                    sm,
                    os,
                    domain,
                    head_dims,
                    max_spill_bytes,
                    optional,
                    guard,
                    required_symbol,
                    table_slot,
                    ret,
                    args,
                });
            }
            "STRASSEN_BUNDLE" => {
                let attr_raw = cur.read_balanced(b'(', b')')?;
                let pre_ctx = format!("line {item_line}: STRASSEN_BUNDLE");
                let attrs = parse_attr_map(attr_raw, &pre_ctx)?;
                let name_hint = attrs
                    .opt_str("name", &pre_ctx)?
                    .unwrap_or_else(|| format!("line {item_line}"));
                let ctx = format!("STRASSEN_BUNDLE `{name_hint}`");
                attrs.reject_unknown(&ctx, BUNDLE_KEYS)?;
                let name = attrs.req_str("name", &ctx)?;
                let all_optional = attrs.opt_bool("all_optional", &ctx)?.unwrap_or(false);

                let mut fields = Vec::new();
                loop {
                    let field_line = cur.line;
                    let next = cur.read_ident().ok_or_else(|| {
                        format!(
                            "line {field_line}: unterminated STRASSEN_BUNDLE `{name}` (expected STRASSEN_BUNDLE_FIELD or STRASSEN_BUNDLE_END)"
                        )
                    })?;
                    match next {
                        "STRASSEN_BUNDLE_END" => {
                            let _ = cur.read_balanced(b'(', b')')?;
                            break;
                        }
                        "STRASSEN_BUNDLE_FIELD" => {
                            let raw = cur.read_balanced(b'(', b')')?;
                            let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
                            if parts.len() != 3 {
                                return Err(format!(
                                    "line {field_line}: STRASSEN_BUNDLE_FIELD in `{name}` expects 3 arguments (field_name, kernel_name, required), got `{raw}`"
                                ));
                            }
                            let field_name = parts[0].trim_matches('"').to_string();
                            let kernel_name = parts[1].trim_matches('"').to_string();
                            let required = match parts[2] {
                                "true" => true,
                                "false" => false,
                                other => {
                                    return Err(format!(
                                        "line {field_line}: STRASSEN_BUNDLE_FIELD `{field_name}` in `{name}` expected bool `true`/`false`, got `{other}`"
                                    ));
                                }
                            };
                            fields.push(BundleField {
                                field_name,
                                kernel_name,
                                required,
                            });
                        }
                        other => {
                            return Err(format!(
                                "line {field_line}: unexpected `{other}` inside STRASSEN_BUNDLE `{name}`"
                            ));
                        }
                    }
                }

                bundles.push(BundleSpec {
                    name,
                    all_optional,
                    fields,
                });
            }
            "extern" => {
                cur.skip_ws();
                if cur.peek() == Some(b'"') {
                    cur.bump();
                    while let Some(ch) = cur.bump() {
                        if ch == b'"' {
                            break;
                        }
                    }
                }
                cur.skip_ws();
                if cur.peek() == Some(b'{') {
                    cur.bump();
                } else {
                    cur.skip_plain_c_decl()?;
                }
            }
            "typedef" | "struct" | "STRASSEN_EXPORT" | "KERNEL_TABLE_EXPORT" => {
                cur.skip_plain_c_decl()?;
            }
            other if other.starts_with("STRASSEN_") => {
                return Err(format!(
                    "line {item_line}: unknown ABI macro `{other}` (allowed: STRASSEN_SCHEMA_VERSION, STRASSEN_ABI_VERSION, STRASSEN_STRUCT, STRASSEN_KERNEL, STRASSEN_BUNDLE)"
                ));
            }
            other => {
                return Err(format!(
                    "line {item_line}: unexpected top-level declaration `{other}` in ABI header"
                ));
            }
        }
    }

    let schema_version = schema_version
        .ok_or_else(|| "missing required `STRASSEN_SCHEMA_VERSION(...)`".to_string())?;
    if schema_version != 1 {
        return Err(format!(
            "unsupported schema_version={schema_version}, expected 1"
        ));
    }
    let abi_version =
        abi_version.ok_or_else(|| "missing required `STRASSEN_ABI_VERSION(...)`".to_string())?;
    if abi_version < 3 {
        return Err(format!("abi_version must be >= 3, got {abi_version}"));
    }

    let spec = KernelSpec {
        schema_version,
        abi_version,
        structs,
        kernels,
        bundles,
    };
    validate_spec(&spec)?;
    Ok(spec)
}
