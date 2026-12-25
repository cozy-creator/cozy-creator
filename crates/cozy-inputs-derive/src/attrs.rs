use proc_macro2::Span;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{Attribute, Expr, Ident, Lit, LitFloat, LitInt, LitStr, Token, parenthesized};

pub(crate) struct StructArgs {
    pub(crate) entrypoint: Option<(String, Span)>,
    pub(crate) summary: Option<String>,
    pub(crate) retired: Vec<(String, String, Span)>,
    pub(crate) canvas: Option<CanvasArgs>,
    pub(crate) crate_path: Option<syn::Path>,
}

#[derive(Clone, Copy)]
pub(crate) struct CanvasArgs {
    pub(crate) grid: u32,
    pub(crate) min_side: u32,
    pub(crate) max_side: u32,
    pub(crate) max_mp: f64,
    pub(crate) default_mp: f64,
}

#[derive(Clone)]
pub(crate) enum DefaultSpec {
    Implicit,
    Expr(Expr),
}

#[derive(Clone, Copy)]
pub(crate) enum NumLit {
    Int(i64),
    Float(f64),
}

impl NumLit {
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Int(v) => v as f64,
            Self::Float(v) => v,
        }
    }

    pub(crate) fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(v),
            Self::Float(_) => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RangeSpec {
    pub(crate) min: NumLit,
    pub(crate) max: NumLit,
    pub(crate) span: Span,
}

#[derive(Clone)]
pub(crate) enum ChoicesSpec {
    Str(Vec<String>, Span),
    Int(Vec<i64>, Span),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaKindArg {
    Image,
    Video,
    Audio,
}

pub(crate) struct FieldArgs {
    pub(crate) doc: Option<String>,
    pub(crate) aliases: Vec<(String, Span)>,
    pub(crate) default: Option<(DefaultSpec, Span)>,
    pub(crate) range: Option<RangeSpec>,
    pub(crate) gt: Option<(NumLit, Span)>,
    pub(crate) ge: Option<(NumLit, Span)>,
    pub(crate) le: Option<(NumLit, Span)>,
    pub(crate) min_length: Option<(usize, Span)>,
    pub(crate) max_length: Option<(usize, Span)>,
    pub(crate) choices: Option<ChoicesSpec>,
    pub(crate) choice: Option<Span>,
    pub(crate) staged_media: Option<(Vec<MediaKindArg>, Span)>,
    pub(crate) max_items: Option<(usize, Span)>,
    pub(crate) flatten: Option<Span>,
    pub(crate) omissible: bool,
    pub(crate) advanced: bool,
    pub(crate) prose: bool,
    pub(crate) hidden: bool,
    pub(crate) inferable: bool,
    pub(crate) type_json: Option<Expr>,
    pub(crate) extra_json: Option<Expr>,
}

pub(crate) fn extract_doc_comment(attrs: &[Attribute]) -> String {
    let mut lines = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        if let syn::Meta::NameValue(nv) = &attr.meta
            && let Expr::Lit(expr_lit) = &nv.value
            && let Lit::Str(lit) = &expr_lit.lit
        {
            lines.push(lit.value().trim().to_owned());
        }
    }
    lines.join(" ").trim().to_owned()
}

pub(crate) fn parse_struct_args(attrs: &[Attribute]) -> syn::Result<StructArgs> {
    let mut out = StructArgs {
        entrypoint: None,
        summary: None,
        retired: Vec::new(),
        canvas: None,
        crate_path: None,
    };

    for attr in attrs {
        if !attr.path().is_ident("cozy") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "entrypoint" => {
                        if out.entrypoint.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `entrypoint` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        let value = lit.value();
                        if !is_valid_ident(&value) {
                            return Err(syn::Error::new(
                                lit.span(),
                                format!(
                                    "invalid entrypoint name {value:?}; must match ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$"
                                ),
                            ));
                        }
                        out.entrypoint = Some((value, lit.span()));
                    }
                    "summary" => {
                        if out.summary.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `summary` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        out.summary = Some(lit.value());
                    }
                    "crate" => {
                        if out.crate_path.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `crate` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        let path: syn::Path = lit.parse()?;
                        out.crate_path = Some(path);
                    }
                    "retired" => {
                        let content;
                        parenthesized!(content in input);
                        if content.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`retired(...)` must declare at least one `\"key\" => \"reason\"` pair",
                            ));
                        }
                        while !content.is_empty() {
                            let name_lit: LitStr = content.parse()?;
                            content.parse::<Token![=>]>()?;
                            let reason_lit: LitStr = content.parse()?;
                            let name = name_lit.value();
                            let reason = reason_lit.value();
                            if name.trim().is_empty() {
                                return Err(syn::Error::new(
                                    name_lit.span(),
                                    "retired field name must not be empty",
                                ));
                            }
                            if reason.trim().is_empty() {
                                return Err(syn::Error::new(
                                    reason_lit.span(),
                                    "retired field refusal reason must not be empty",
                                ));
                            }
                            if out.retired.iter().any(|(k, _, _)| k == &name) {
                                return Err(syn::Error::new(
                                    name_lit.span(),
                                    format!("duplicate retired field {name:?}"),
                                ));
                            }
                            out.retired.push((name, reason, name_lit.span()));
                            if content.peek(Token![,]) {
                                content.parse::<Token![,]>()?;
                            } else {
                                break;
                            }
                        }
                        if !content.is_empty() {
                            return Err(content.error("expected `,` between retired field entries"));
                        }
                    }
                    "canvas" => {
                        if out.canvas.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `canvas(...)` in #[cozy(...)]",
                            ));
                        }
                        let content;
                        parenthesized!(content in input);
                        out.canvas = Some(parse_canvas_args(&content, key.span())?);
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("unknown #[cozy(...)] struct attribute `{other}`"),
                        ));
                    }
                }
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                } else {
                    break;
                }
            }
            if !input.is_empty() {
                return Err(input.error("expected `,` between #[cozy(...)] arguments"));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

fn parse_canvas_args(input: ParseStream<'_>, attr_span: Span) -> syn::Result<CanvasArgs> {
    let mut grid: Option<u32> = None;
    let mut min_side: Option<u32> = None;
    let mut max_side: Option<u32> = None;
    let mut max_mp: Option<f64> = None;
    let mut default_mp: Option<f64> = None;

    while !input.is_empty() {
        let key: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        match key.to_string().as_str() {
            "grid" => {
                let lit: LitInt = input.parse()?;
                grid = Some(lit.base10_parse::<u32>()?);
            }
            "min_side" => {
                let lit: LitInt = input.parse()?;
                min_side = Some(lit.base10_parse::<u32>()?);
            }
            "max_side" => {
                let lit: LitInt = input.parse()?;
                max_side = Some(lit.base10_parse::<u32>()?);
            }
            "max_mp" => {
                max_mp = Some(parse_num_lit(input)?.as_f64());
            }
            "default_mp" => {
                default_mp = Some(parse_num_lit(input)?.as_f64());
            }
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("unknown canvas attribute `{other}`"),
                ));
            }
        }
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        } else {
            break;
        }
    }
    if !input.is_empty() {
        return Err(input.error("expected `,` in canvas(...)"));
    }

    let grid = grid.ok_or_else(|| syn::Error::new(attr_span, "canvas(...) requires `grid`"))?;
    let min_side =
        min_side.ok_or_else(|| syn::Error::new(attr_span, "canvas(...) requires `min_side`"))?;
    let max_side =
        max_side.ok_or_else(|| syn::Error::new(attr_span, "canvas(...) requires `max_side`"))?;
    let max_mp =
        max_mp.ok_or_else(|| syn::Error::new(attr_span, "canvas(...) requires `max_mp`"))?;
    let default_mp = default_mp
        .ok_or_else(|| syn::Error::new(attr_span, "canvas(...) requires `default_mp`"))?;

    if grid == 0 {
        return Err(syn::Error::new(attr_span, "canvas `grid` must be > 0"));
    }
    if min_side == 0 {
        return Err(syn::Error::new(attr_span, "canvas `min_side` must be > 0"));
    }
    if max_side < min_side {
        return Err(syn::Error::new(
            attr_span,
            "canvas `max_side` must be >= `min_side`",
        ));
    }
    if !max_mp.is_finite() || max_mp <= 0.0 {
        return Err(syn::Error::new(
            attr_span,
            "canvas `max_mp` must be finite and > 0",
        ));
    }
    if !default_mp.is_finite() || default_mp <= 0.0 || default_mp > max_mp {
        return Err(syn::Error::new(
            attr_span,
            "canvas `default_mp` must be finite, > 0, and <= `max_mp`",
        ));
    }

    Ok(CanvasArgs {
        grid,
        min_side,
        max_side,
        max_mp,
        default_mp,
    })
}

pub(crate) fn parse_field_args(attrs: &[Attribute]) -> syn::Result<FieldArgs> {
    let mut out = FieldArgs {
        doc: None,
        aliases: Vec::new(),
        default: None,
        range: None,
        gt: None,
        ge: None,
        le: None,
        min_length: None,
        max_length: None,
        choices: None,
        choice: None,
        staged_media: None,
        max_items: None,
        flatten: None,
        omissible: false,
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
    };

    for attr in attrs {
        if !attr.path().is_ident("cozy") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "doc" => {
                        if out.doc.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `doc` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        out.doc = Some(lit.value());
                    }
                    "alias" => {
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        let value = lit.value();
                        if value.trim().is_empty() {
                            return Err(syn::Error::new(
                                lit.span(),
                                "field `alias` must not be empty",
                            ));
                        }
                        out.aliases.push((value, lit.span()));
                    }
                    "default" => {
                        if out.default.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `default` in #[cozy(...)]",
                            ));
                        }
                        if input.peek(Token![=]) {
                            input.parse::<Token![=]>()?;
                            let expr: Expr = input.parse()?;
                            out.default = Some((DefaultSpec::Expr(expr), key.span()));
                        } else {
                            out.default = Some((DefaultSpec::Implicit, key.span()));
                        }
                    }
                    "range" => {
                        if out.range.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `range(...)` in #[cozy(...)]",
                            ));
                        }
                        let content;
                        parenthesized!(content in input);
                        let min = parse_num_lit(&content)?;
                        content.parse::<Token![..=]>()?;
                        let max = parse_num_lit(&content)?;
                        if !content.is_empty() {
                            return Err(content.error("unexpected tokens after range upper bound"));
                        }
                        if !min.as_f64().is_finite() || !max.as_f64().is_finite() {
                            return Err(syn::Error::new(
                                key.span(),
                                "range bounds must be finite numbers",
                            ));
                        }
                        if min.as_f64() > max.as_f64() {
                            return Err(syn::Error::new(
                                key.span(),
                                "range lower bound must be <= upper bound",
                            ));
                        }
                        out.range = Some(RangeSpec {
                            min,
                            max,
                            span: key.span(),
                        });
                    }
                    "choices" => {
                        if out.choices.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `choices(...)` in #[cozy(...)]",
                            ));
                        }
                        let content;
                        parenthesized!(content in input);
                        out.choices = Some(parse_choices(&content, key.span())?);
                    }
                    "choice" => {
                        if out.choice.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `choice` in #[cozy(...)]",
                            ));
                        }
                        out.choice = Some(key.span());
                    }
                    "staged_media" => {
                        if out.staged_media.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `staged_media(...)` in #[cozy(...)]",
                            ));
                        }
                        let content;
                        parenthesized!(content in input);
                        let idents: Punctuated<Ident, Token![,]> =
                            Punctuated::parse_terminated(&content)?;
                        if idents.is_empty() {
                            return Err(syn::Error::new(
                                key.span(),
                                "`staged_media(...)` requires at least one of `image`, `video`, `audio`",
                            ));
                        }
                        let mut kinds = Vec::with_capacity(idents.len());
                        for ident in idents {
                            let kind = match ident.to_string().as_str() {
                                "image" => MediaKindArg::Image,
                                "video" => MediaKindArg::Video,
                                "audio" => MediaKindArg::Audio,
                                other => {
                                    return Err(syn::Error::new(
                                        ident.span(),
                                        format!(
                                            "unknown staged_media kind `{other}`; expected `image`, `video`, or `audio`"
                                        ),
                                    ));
                                }
                            };
                            if !kinds.contains(&kind) {
                                kinds.push(kind);
                            }
                        }
                        out.staged_media = Some((kinds, key.span()));
                    }
                    "max_items" => {
                        if out.max_items.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `max_items` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitInt = input.parse()?;
                        let n = lit.base10_parse::<usize>()?;
                        out.max_items = Some((n, lit.span()));
                    }
                    "flatten" => {
                        if out.flatten.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `flatten` in #[cozy(...)]",
                            ));
                        }
                        out.flatten = Some(key.span());
                    }
                    "omissible" => {
                        out.omissible = true;
                    }
                    "prose" => {
                        out.prose = true;
                    }
                    "advanced" => {
                        out.advanced = true;
                    }
                    "hidden" => {
                        out.hidden = true;
                    }
                    "inferable" => {
                        if out.inferable {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `inferable` in #[cozy(...)]",
                            ));
                        }
                        if input.peek(Token![=]) {
                            return Err(syn::Error::new(
                                key.span(),
                                "`inferable` is a boolean flag (`#[cozy(inferable)]`); document model-specific parameter guidance in PROMPT_GUIDE.md",
                            ));
                        }
                        out.inferable = true;
                    }
                    "gt" => {
                        input.parse::<Token![=]>()?;
                        let lit = parse_num_lit(input)?;
                        out.gt = Some((lit, key.span()));
                    }
                    "ge" => {
                        input.parse::<Token![=]>()?;
                        let lit = parse_num_lit(input)?;
                        out.ge = Some((lit, key.span()));
                    }
                    "le" => {
                        input.parse::<Token![=]>()?;
                        let lit = parse_num_lit(input)?;
                        out.le = Some((lit, key.span()));
                    }
                    "min_length" => {
                        input.parse::<Token![=]>()?;
                        let lit: LitInt = input.parse()?;
                        let n = lit.base10_parse::<usize>()?;
                        out.min_length = Some((n, lit.span()));
                    }
                    "max_length" => {
                        input.parse::<Token![=]>()?;
                        let lit: LitInt = input.parse()?;
                        let n = lit.base10_parse::<usize>()?;
                        out.max_length = Some((n, lit.span()));
                    }
                    "type_json" => {
                        input.parse::<Token![=]>()?;
                        let expr: Expr = input.parse()?;
                        out.type_json = Some(expr);
                    }
                    "extra_json" => {
                        input.parse::<Token![=]>()?;
                        let expr: Expr = input.parse()?;
                        out.extra_json = Some(expr);
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("unknown #[cozy(...)] field attribute `{other}`"),
                        ));
                    }
                }

                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                } else {
                    break;
                }
            }
            if !input.is_empty() {
                return Err(input.error("expected `,` between #[cozy(...)] field arguments"));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

fn parse_num_lit(input: ParseStream<'_>) -> syn::Result<NumLit> {
    let neg = if input.peek(Token![-]) {
        input.parse::<Token![-]>()?;
        true
    } else {
        false
    };
    if input.peek(LitFloat) {
        let lit: LitFloat = input.parse()?;
        let val: f64 = lit.base10_parse()?;
        Ok(NumLit::Float(if neg { -val } else { val }))
    } else if input.peek(LitInt) {
        let lit: LitInt = input.parse()?;
        let val: i64 = if neg {
            let s = format!("-{}", lit.base10_digits());
            s.parse::<i64>()
                .map_err(|e| syn::Error::new(lit.span(), e))?
        } else {
            lit.base10_parse::<i64>()?
        };
        Ok(NumLit::Int(val))
    } else {
        Err(input.error("expected integer or floating-point literal"))
    }
}

enum ChoiceItem {
    Str(String, Span),
    Int(i64, Span),
}

impl Parse for ChoiceItem {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(LitStr) {
            let lit: LitStr = input.parse()?;
            Ok(Self::Str(lit.value(), lit.span()))
        } else {
            let span = input.span();
            let num = parse_num_lit(input)?;
            match num.as_i64() {
                Some(v) => Ok(Self::Int(v, span)),
                None => Err(syn::Error::new(
                    span,
                    "`choices(...)` supports string or integer literals only",
                )),
            }
        }
    }
}

fn parse_choices(input: ParseStream<'_>, attr_span: Span) -> syn::Result<ChoicesSpec> {
    let items: Punctuated<ChoiceItem, Token![,]> = Punctuated::parse_terminated(input)?;
    if items.is_empty() {
        return Err(syn::Error::new(
            attr_span,
            "`choices(...)` must list at least one value",
        ));
    }
    let first_is_str = matches!(items.first(), Some(ChoiceItem::Str(_, _)));
    if first_is_str {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                ChoiceItem::Str(s, _) => out.push(s),
                ChoiceItem::Int(_, span) => {
                    return Err(syn::Error::new(
                        span,
                        "cannot mix string and integer literals in `choices(...)`",
                    ));
                }
            }
        }
        Ok(ChoicesSpec::Str(out, attr_span))
    } else {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                ChoiceItem::Int(i, _) => out.push(i),
                ChoiceItem::Str(_, span) => {
                    return Err(syn::Error::new(
                        span,
                        "cannot mix integer and string literals in `choices(...)`",
                    ));
                }
            }
        }
        Ok(ChoicesSpec::Int(out, attr_span))
    }
}

pub(crate) fn is_valid_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

pub(crate) fn to_snake_case(ident: &str) -> String {
    let mut out = String::with_capacity(ident.len() + 4);
    let chars: Vec<char> = ident.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                let prev = chars[i - 1];
                let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
                if prev.is_ascii_lowercase()
                    || prev.is_ascii_digit()
                    || (prev.is_ascii_uppercase() && next_lower)
                {
                    out.push('_');
                }
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn attr_span(expr: &Expr) -> Span {
    expr.span()
}
