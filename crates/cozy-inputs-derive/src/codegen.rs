use std::collections::HashSet;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Expr, Fields, Lit, Type, UnOp};

use crate::attrs::{
    CanvasArgs, ChoicesSpec, DefaultSpec, FieldArgs, MediaKindArg, RangeSpec, attr_span,
    extract_doc_comment, parse_field_args, parse_struct_args, to_snake_case,
};
use crate::types::{ClassifiedType, LeafType, classify_type, extract_leaf_type};

struct ParsedField {
    ident: syn::Ident,
    name: String,
    ty: Type,
    leaf_ty: Type,
    classified: ClassifiedType,
    doc: String,
    args: FieldArgs,
}

pub(crate) fn expand_model_inputs(
    input: DeriveInput,
    default_via_strassen: bool,
) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new(
            input.generics.span(),
            "#[derive(ModelInputs)] does not support generic parameters",
        ));
    }

    let struct_args = parse_struct_args(&input.attrs)?;
    let struct_doc = extract_doc_comment(&input.attrs);

    let Data::Struct(data_struct) = &input.data else {
        return Err(syn::Error::new(
            input.ident.span(),
            "#[derive(ModelInputs)] can only be derived on structs with named fields",
        ));
    };
    let Fields::Named(named_fields) = &data_struct.fields else {
        return Err(syn::Error::new(
            input.ident.span(),
            "#[derive(ModelInputs)] requires a struct with named fields",
        ));
    };

    let mut fields = Vec::with_capacity(named_fields.named.len());
    for field in &named_fields.named {
        let ident = field
            .ident
            .clone()
            .expect("named field must have an identifier");
        let name = ident.to_string();
        let name = name.strip_prefix("r#").unwrap_or(&name).to_owned();
        let args = parse_field_args(&field.attrs)?;
        let doc = args
            .doc
            .clone()
            .unwrap_or_else(|| extract_doc_comment(&field.attrs));
        let classified = classify_type(&field.ty);
        let leaf_ty = extract_leaf_type(&field.ty).clone();
        fields.push(ParsedField {
            ident,
            name,
            ty: field.ty.clone(),
            leaf_ty,
            classified,
            doc,
            args,
        });
    }

    validate_schema(&fields, &struct_args.retired)?;

    let crate_path = struct_args
        .crate_path
        .map(|p| quote! { #p })
        .unwrap_or_else(|| {
            if default_via_strassen {
                quote! { ::strassen::__private::cozy_plugin_spec }
            } else {
                quote! { ::cozy_plugin_spec }
            }
        });

    let ident = &input.ident;
    let vis = &input.vis;
    let fields_struct_ident = format_ident!("{ident}Fields");

    let entrypoint = struct_args
        .entrypoint
        .map(|(s, _)| s)
        .unwrap_or_else(|| to_snake_case(&ident.to_string()));
    let summary = struct_args.summary.unwrap_or(struct_doc);

    let canvas_tokens = match struct_args.canvas {
        Some(CanvasArgs {
            grid,
            min_side,
            max_side,
            max_mp,
            default_mp,
        }) => quote! {
            ::core::option::Option::Some(#crate_path::CanvasPolicy {
                grid: #grid,
                min_side: #min_side,
                max_side: #max_side,
                max_mp: #max_mp,
                default_mp: #default_mp,
            })
        },
        None => quote! { ::core::option::Option::None },
    };

    // Build `<Name>Fields` struct + `into_fields` body.
    let consumed_field_defs: Vec<TokenStream> = fields
        .iter()
        .map(|f| {
            let f_ident = &f.ident;
            let f_ty = &f.ty;
            quote! { #vis #f_ident: #f_ty }
        })
        .collect();

    let into_fields_inits: Vec<TokenStream> = fields
        .iter()
        .map(|f| {
            let f_ident = &f.ident;
            quote! { #f_ident: self.#f_ident }
        })
        .collect();

    // Direct vs flattened fields.
    let direct_fields: Vec<&ParsedField> =
        fields.iter().filter(|f| f.args.flatten.is_none()).collect();
    let flattened_fields: Vec<&ParsedField> =
        fields.iter().filter(|f| f.args.flatten.is_some()).collect();

    // Const `FIELDS` (supports const concatenation with flattened sub-structs).
    let direct_field_specs: Vec<TokenStream> = direct_fields
        .iter()
        .map(|f| emit_field_spec(f, &crate_path))
        .collect();

    let fields_const_def = if flattened_fields.is_empty() {
        quote! {
            &[ #( #direct_field_specs ),* ]
        }
    } else {
        let direct_len = direct_field_specs.len();
        let flat_tys: Vec<&Type> = flattened_fields.iter().map(|f| &f.ty).collect();
        quote! {
            {
                const __COZY_DIRECT: &[#crate_path::InputFieldSpec] = &[
                    #( #direct_field_specs ),*
                ];
                const __COZY_TOTAL: usize = #direct_len
                    #( + <#flat_tys as #crate_path::FlattenInputs>::FLATTENED_FIELDS.len() )*;
                const __COZY_ALL: [#crate_path::InputFieldSpec; __COZY_TOTAL] = {
                    let mut out = [#crate_path::InputFieldSpec::__PLACEHOLDER; __COZY_TOTAL];
                    let mut idx = 0usize;
                    let mut i = 0usize;
                    while i < __COZY_DIRECT.len() {
                        out[idx] = __COZY_DIRECT[i];
                        idx += 1;
                        i += 1;
                    }
                    #(
                        {
                            let sub = <#flat_tys as #crate_path::FlattenInputs>::FLATTENED_FIELDS;
                            let mut j = 0usize;
                            while j < sub.len() {
                                out[idx] = sub[j];
                                idx += 1;
                                j += 1;
                            }
                        }
                    )*
                    out
                };
                &__COZY_ALL
            }
        }
    };

    // Const `RETIRED_FIELDS` (concatenates direct + flattened retired fields).
    let direct_retired_specs: Vec<TokenStream> = struct_args
        .retired
        .iter()
        .map(|(name, reason, _)| {
            quote! {
                #crate_path::RetiredFieldSpec {
                    name: #name,
                    reason: #reason,
                }
            }
        })
        .collect();

    let retired_const_def = if flattened_fields.is_empty() {
        quote! {
            &[ #( #direct_retired_specs ),* ]
        }
    } else {
        let direct_len = direct_retired_specs.len();
        let flat_tys: Vec<&Type> = flattened_fields.iter().map(|f| &f.ty).collect();
        quote! {
            {
                const __COZY_DIRECT_RET: &[#crate_path::RetiredFieldSpec] = &[
                    #( #direct_retired_specs ),*
                ];
                const __COZY_RET_TOTAL: usize = #direct_len
                    #( + <#flat_tys as #crate_path::FlattenInputs>::FLATTENED_RETIRED.len() )*;
                const __COZY_RET_ALL: [#crate_path::RetiredFieldSpec; __COZY_RET_TOTAL] = {
                    let mut out = [#crate_path::RetiredFieldSpec::__PLACEHOLDER; __COZY_RET_TOTAL];
                    let mut idx = 0usize;
                    let mut i = 0usize;
                    while i < __COZY_DIRECT_RET.len() {
                        out[idx] = __COZY_DIRECT_RET[i];
                        idx += 1;
                        i += 1;
                    }
                    #(
                        {
                            let sub = <#flat_tys as #crate_path::FlattenInputs>::FLATTENED_RETIRED;
                            let mut j = 0usize;
                            while j < sub.len() {
                                out[idx] = sub[j];
                                idx += 1;
                                j += 1;
                            }
                        }
                    )*
                    out
                };
                &__COZY_RET_ALL
            }
        }
    };

    // Wire extraction body for `FlattenInputs::take_from_wire_map`.
    let extract_stmts: Vec<TokenStream> = fields
        .iter()
        .map(|f| emit_extract_field(f, &crate_path))
        .collect();

    // Wire encoding body for `FlattenInputs::write_to_wire_map`.
    let write_stmts: Vec<TokenStream> = fields
        .iter()
        .map(|f| emit_write_field(f, &crate_path))
        .collect();

    let construct_fields: Vec<&syn::Ident> = fields.iter().map(|f| &f.ident).collect();

    // Validation body.
    let validate_stmts: Vec<TokenStream> = fields
        .iter()
        .map(|f| emit_validate_field(f, &crate_path))
        .collect();

    // Resolve staged media body.
    let resolve_stmts: Vec<TokenStream> = fields
        .iter()
        .map(|f| emit_resolve_staged_field(f, &crate_path))
        .collect();

    // Trait-based runtime field schemas (`API-REVISION.md` A8).
    let runtime_field_stmts: Vec<TokenStream> = fields
        .iter()
        .map(|f| emit_runtime_field_spec(f, &crate_path))
        .collect();

    // Compile-time validation of `#[cozy(choice)]` defaults (string literal membership and
    // bare `#[cozy(choice, default)]` requiring `ModelChoice::DEFAULT_WIRE.is_some()`).
    let mut choice_default_asserts = Vec::new();
    for f in &direct_fields {
        if f.args.choice.is_some() && !f.classified.is_option && !f.classified.is_vec {
            let leaf_ty = &f.leaf_ty;
            match &f.args.default {
                Some((DefaultSpec::Implicit, _)) => {
                    let err_msg = format!(
                        "#[cozy(choice, default)] on field `{}` requires a `#[default]` variant on the ModelChoice enum (DEFAULT_WIRE must be Some)",
                        f.name
                    );
                    choice_default_asserts.push(quote! {
                        ::core::assert!(
                            <#leaf_ty as #crate_path::ModelChoice>::DEFAULT_WIRE.is_some(),
                            #err_msg,
                        );
                    });
                }
                Some((DefaultSpec::Expr(expr), _)) => {
                    if let Some(lit) = extract_str_lit_expr(expr) {
                        let lit_val = lit.value();
                        let err_msg = format!(
                            "default value {lit_val:?} on #[cozy(choice)] field `{}` is not a valid ModelChoice variant",
                            f.name
                        );
                        choice_default_asserts.push(quote! {
                            ::core::assert!(
                                #crate_path::__private::const_choices_contain(
                                    <#leaf_ty as #crate_path::ModelChoice>::CHOICES,
                                    #lit_val,
                                ),
                                #err_msg,
                            );
                        });
                    }
                }
                None => {}
            }
        }
    }
    let choice_assert_block = if choice_default_asserts.is_empty() {
        quote! {}
    } else {
        quote! {
            const _: () = {
                #( #choice_default_asserts )*
            };
        }
    };

    Ok(quote! {
        #choice_assert_block

        #[must_use = "every declared model input field must be consumed"]
        #[derive(Debug)]
        #vis struct #fields_struct_ident {
            #( #consumed_field_defs, )*
        }

        impl #crate_path::FlattenInputs for #ident {
            const FLATTENED_FIELDS: &'static [#crate_path::InputFieldSpec] =
                <Self as #crate_path::ModelInputs>::FIELDS;
            const FLATTENED_RETIRED: &'static [#crate_path::RetiredFieldSpec] =
                <Self as #crate_path::ModelInputs>::RETIRED_FIELDS;

            fn take_from_wire_map(
                entrypoint: &'static str,
                map: &mut #crate_path::__private::serde_json::Map<
                    ::std::string::String,
                    #crate_path::__private::serde_json::Value,
                >,
            ) -> ::core::result::Result<Self, #crate_path::SchemaError> {
                let _ = (entrypoint, &map);
                #( #extract_stmts )*
                ::core::result::Result::Ok(Self {
                    #( #construct_fields, )*
                })
            }

            fn write_to_wire_map(
                &self,
                map: &mut #crate_path::__private::serde_json::Map<
                    ::std::string::String,
                    #crate_path::__private::serde_json::Value,
                >,
            ) -> ::core::result::Result<(), #crate_path::SchemaError> {
                let _ = map;
                #( #write_stmts )*
                ::core::result::Result::Ok(())
            }

            fn validate_flattened(&self) -> ::core::result::Result<(), #crate_path::SchemaError> {
                <Self as #crate_path::ModelInputs>::validate(self)
            }

            fn resolve_staged_flattened(
                &mut self,
                staged: &#crate_path::StagedInputs,
            ) -> ::core::result::Result<(), #crate_path::SchemaError> {
                <Self as #crate_path::ModelInputs>::resolve_staged(self, staged)
            }

            fn flattened_runtime_fields() -> ::std::vec::Vec<#crate_path::RuntimeFieldSpec> {
                <Self as #crate_path::ModelInputs>::runtime_fields()
            }
        }

        impl #crate_path::ModelInputs for #ident {
            const ENTRYPOINT: &'static str = #entrypoint;
            const SUMMARY: &'static str = #summary;
            const FIELDS: &'static [#crate_path::InputFieldSpec] = #fields_const_def;
            const RETIRED_FIELDS: &'static [#crate_path::RetiredFieldSpec] = #retired_const_def;
            const CANVAS: ::core::option::Option<#crate_path::CanvasPolicy> = #canvas_tokens;

            type Consumed = #fields_struct_ident;

            fn from_wire_value(
                value: #crate_path::__private::serde_json::Value,
            ) -> ::core::result::Result<Self, #crate_path::SchemaError> {
                let mut map = match value {
                    #crate_path::__private::serde_json::Value::Object(map) => map,
                    _ => {
                        return ::core::result::Result::Err(
                            #crate_path::SchemaError::ExpectedObject {
                                entrypoint: Self::ENTRYPOINT,
                            },
                        );
                    }
                };

                for retired in Self::RETIRED_FIELDS {
                    if map.contains_key(retired.name) {
                        return ::core::result::Result::Err(
                            #crate_path::SchemaError::RetiredField {
                                entrypoint: Self::ENTRYPOINT,
                                field: ::std::string::String::from(retired.name),
                                reason: ::std::string::String::from(retired.reason),
                            },
                        );
                    }
                }

                let parsed = <Self as #crate_path::FlattenInputs>::take_from_wire_map(
                    Self::ENTRYPOINT,
                    &mut map,
                )?;

                if let ::core::option::Option::Some((unknown, _)) = map.into_iter().next() {
                    return ::core::result::Result::Err(
                        #crate_path::SchemaError::UnknownField {
                            entrypoint: Self::ENTRYPOINT,
                            field: unknown,
                        },
                    );
                }

                parsed.validate()?;
                ::core::result::Result::Ok(parsed)
            }

            fn to_wire_value(
                &self,
            ) -> ::core::result::Result<
                #crate_path::__private::serde_json::Value,
                #crate_path::SchemaError,
            > {
                let mut map = #crate_path::__private::serde_json::Map::new();
                <Self as #crate_path::FlattenInputs>::write_to_wire_map(self, &mut map)?;
                ::core::result::Result::Ok(#crate_path::__private::serde_json::Value::Object(map))
            }

            fn validate(&self) -> ::core::result::Result<(), #crate_path::SchemaError> {
                #( #validate_stmts )*
                ::core::result::Result::Ok(())
            }

            fn resolve_staged(
                &mut self,
                staged: &#crate_path::StagedInputs,
            ) -> ::core::result::Result<(), #crate_path::SchemaError> {
                let _ = staged;
                #( #resolve_stmts )*
                ::core::result::Result::Ok(())
            }

            fn into_fields(self) -> Self::Consumed {
                #fields_struct_ident {
                    #( #into_fields_inits, )*
                }
            }

            fn runtime_fields() -> ::std::vec::Vec<#crate_path::RuntimeFieldSpec> {
                let mut __fields = ::std::vec::Vec::new();
                #( #runtime_field_stmts )*
                __fields
            }
        }
    })
}

fn validate_schema(
    fields: &[ParsedField],
    retired: &[(String, String, proc_macro2::Span)],
) -> syn::Result<()> {
    let mut declared_wire_keys = HashSet::new();

    for f in fields {
        if let Some(flat_span) = f.args.flatten {
            if !f.args.aliases.is_empty()
                || f.args.default.is_some()
                || f.args.range.is_some()
                || f.args.choices.is_some()
                || f.args.choice.is_some()
                || f.args.staged_media.is_some()
                || f.args.max_items.is_some()
                || f.args.inferable
            {
                return Err(syn::Error::new(
                    flat_span,
                    "`flatten` cannot be combined with `alias`, `default`, `range`, `choices`, `choice`, `staged_media`, `max_items`, or `inferable`",
                ));
            }
            continue;
        }

        declared_wire_keys.insert(f.name.clone());

        for (alias, span) in &f.args.aliases {
            if alias == &f.name {
                return Err(syn::Error::new(
                    *span,
                    format!("alias {alias:?} duplicates field name"),
                ));
            }
            if !declared_wire_keys.insert(alias.clone()) {
                return Err(syn::Error::new(
                    *span,
                    format!("alias {alias:?} collides with another field or alias"),
                ));
            }
        }

        // Validate staged_media usage.
        if f.classified.is_staged_media() {
            match &f.args.staged_media {
                Some((kinds, span)) => {
                    if kinds.len() != 1 {
                        return Err(syn::Error::new(
                            *span,
                            "StagedMedia field must declare exactly one kind in `staged_media(image|video|audio)`",
                        ));
                    }
                }
                None => {
                    return Err(syn::Error::new(
                        f.ident.span(),
                        "StagedMedia field requires #[cozy(staged_media(image|video|audio))]",
                    ));
                }
            }
        } else if let Some((_, span)) = &f.args.staged_media
            && !f.classified.is_prompt()
            && f.classified.leaf != LeafType::Other
        {
            return Err(syn::Error::new(
                *span,
                "`staged_media(...)` is only valid on `StagedMedia`, `Option<StagedMedia>`, `Vec<StagedMedia>`, `PromptInput`, or `InputFieldSchema` prompt/media fields",
            ));
        }

        // Validate range usage.
        if let Some(range) = &f.args.range {
            if f.classified.is_numeric_int() {
                if range.min.as_i64().is_none() || range.max.as_i64().is_none() {
                    return Err(syn::Error::new(
                        range.span,
                        "integer field `range(...)` bounds must be integer literals",
                    ));
                }
            } else if !f.classified.is_float() && f.classified.leaf != LeafType::Other {
                return Err(syn::Error::new(
                    range.span,
                    "`range(...)` is only valid on numeric fields",
                ));
            }
        }

        // Validate choices usage.
        if let Some(choices) = &f.args.choices {
            match choices {
                ChoicesSpec::Str(_, span) => {
                    if !f.classified.is_string() {
                        return Err(syn::Error::new(
                            *span,
                            "string `choices(...)` is only valid on `String` (or Option/Vec of `String`) fields",
                        ));
                    }
                }
                ChoicesSpec::Int(_, span) => {
                    if !f.classified.is_numeric_int() {
                        return Err(syn::Error::new(
                            *span,
                            "integer `choices(...)` is only valid on integer (or Option/Vec of integer) fields",
                        ));
                    }
                }
            }
        }

        // Validate typed `#[cozy(choice)]` enum usage.
        if let Some(choice_span) = f.args.choice {
            if f.args.choices.is_some() {
                return Err(syn::Error::new(
                    choice_span,
                    "`choice` cannot be combined with `choices(...)`; allowed choices come from `ModelChoice::CHOICES`",
                ));
            }
            if f.classified.leaf != LeafType::Other {
                return Err(syn::Error::new(
                    choice_span,
                    "`choice` is only valid on a `#[derive(ModelChoice)]` enum (or `Option<T>` / `Vec<T>` / `Option<Vec<T>>` thereof)",
                ));
            }
            if f.args.range.is_some()
                || f.args.gt.is_some()
                || f.args.ge.is_some()
                || f.args.le.is_some()
                || f.args.staged_media.is_some()
            {
                return Err(syn::Error::new(
                    choice_span,
                    "`choice` cannot be combined with numeric bounds or `staged_media(...)`",
                ));
            }
            if !f.classified.is_vec
                && (f.args.max_items.is_some()
                    || f.args.min_length.is_some()
                    || f.args.max_length.is_some())
            {
                return Err(syn::Error::new(
                    choice_span,
                    "`max_items`/`min_length`/`max_length` on a `choice` field require `Vec<T>` or `Option<Vec<T>>`",
                ));
            }
            if f.classified.is_option
                && let Some((DefaultSpec::Expr(expr), default_span)) = &f.args.default
                && !is_none_expr(expr)
            {
                return Err(syn::Error::new(
                    *default_span,
                    "`Option<...>` `choice` fields default to `None` automatically; use a non-`Option` field for a non-null default choice",
                ));
            }
        }

        // Validate max_items usage.
        if let Some((_, span)) = &f.args.max_items
            && !f.classified.is_vec
            && !f.classified.is_prompt()
            && f.classified.leaf != LeafType::Other
        {
            return Err(syn::Error::new(
                *span,
                "`max_items` is only valid on `Vec<T>`, `Option<Vec<T>>`, `PromptInput`, or `InputFieldSchema` collection/prompt fields",
            ));
        }
    }

    // Also ensure direct field names never collide with earlier aliases.
    for f in fields {
        if f.args.flatten.is_some() {
            continue;
        }
        for other in fields {
            if other.ident == f.ident {
                continue;
            }
            for (alias, span) in &other.args.aliases {
                if alias == &f.name {
                    return Err(syn::Error::new(
                        *span,
                        format!("alias {alias:?} collides with field `{}`", f.name),
                    ));
                }
            }
        }
    }

    // Retired keys must never overlap declared field names or aliases.
    for (ret_key, _, span) in retired {
        if declared_wire_keys.contains(ret_key) {
            return Err(syn::Error::new(
                *span,
                format!("retired field {ret_key:?} overlaps a declared field or alias"),
            ));
        }
    }

    Ok(())
}

fn emit_media_kind(kind: MediaKindArg, crate_path: &TokenStream) -> TokenStream {
    match kind {
        MediaKindArg::Image => quote! { #crate_path::MediaKind::Image },
        MediaKindArg::Video => quote! { #crate_path::MediaKind::Video },
        MediaKindArg::Audio => quote! { #crate_path::MediaKind::Audio },
    }
}

fn emit_field_spec(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let name = &f.name;
    let doc = &f.doc;
    let aliases: Vec<&str> = f.args.aliases.iter().map(|(a, _)| a.as_str()).collect();
    let required = !f.classified.is_option && f.args.default.is_none() && !f.args.omissible;
    let wire_tok = if f.args.omissible {
        quote! { #crate_path::FieldWire::Omissible }
    } else if required {
        quote! { #crate_path::FieldWire::Required }
    } else {
        quote! { #crate_path::FieldWire::Optional }
    };

    let field_ty = emit_field_type(f, crate_path);
    let default_val = if f.args.omissible {
        quote! { ::core::option::Option::None }
    } else {
        emit_default_value(f, crate_path)
    };

    let mut constraints = Vec::new();
    if let Some(RangeSpec { min, max, .. }) = f.args.range {
        if f.classified.is_float() {
            let min_f = min.as_f64();
            let max_f = max.as_f64();
            constraints.push(quote! {
                #crate_path::FieldConstraint::RangeF64 { min: #min_f, max: #max_f }
            });
        } else if let (Some(min_i), Some(max_i)) = (min.as_i64(), max.as_i64()) {
            constraints.push(quote! {
                #crate_path::FieldConstraint::RangeI64 { min: #min_i, max: #max_i }
            });
        } else {
            let min_f = min.as_f64();
            let max_f = max.as_f64();
            constraints.push(quote! {
                #crate_path::FieldConstraint::RangeF64 { min: #min_f, max: #max_f }
            });
        }
    }
    if let Some((bound, _)) = f.args.gt {
        let v = bound.as_f64();
        constraints.push(quote! { #crate_path::FieldConstraint::GtF64(#v) });
    }
    if let Some((bound, _)) = f.args.ge {
        if f.classified.is_float() {
            let v = bound.as_f64();
            constraints.push(quote! { #crate_path::FieldConstraint::GeF64(#v) });
        } else if let Some(v) = bound.as_i64() {
            constraints.push(quote! { #crate_path::FieldConstraint::GeI64(#v) });
        } else {
            let v = bound.as_f64();
            constraints.push(quote! { #crate_path::FieldConstraint::GeF64(#v) });
        }
    }
    if let Some((bound, _)) = f.args.le {
        if f.classified.is_float() {
            let v = bound.as_f64();
            constraints.push(quote! { #crate_path::FieldConstraint::LeF64(#v) });
        } else if let Some(v) = bound.as_i64() {
            constraints.push(quote! { #crate_path::FieldConstraint::LeI64(#v) });
        } else {
            let v = bound.as_f64();
            constraints.push(quote! { #crate_path::FieldConstraint::LeF64(#v) });
        }
    }
    if let Some((n, _)) = f.args.min_length {
        constraints.push(quote! { #crate_path::FieldConstraint::MinLength(#n) });
    }
    if let Some((n, _)) = f.args.max_length {
        constraints.push(quote! { #crate_path::FieldConstraint::MaxItems(#n) });
    }
    if let Some(choices) = &f.args.choices {
        match choices {
            ChoicesSpec::Str(items, _) => {
                constraints.push(quote! {
                    #crate_path::FieldConstraint::ChoicesStr(&[ #( #items ),* ])
                });
            }
            ChoicesSpec::Int(items, _) => {
                constraints.push(quote! {
                    #crate_path::FieldConstraint::ChoicesI64(&[ #( #items ),* ])
                });
            }
        }
    }
    if f.args.choice.is_some() {
        let leaf_ty = &f.leaf_ty;
        constraints.push(quote! {
            #crate_path::FieldConstraint::ChoicesStr(
                <#leaf_ty as #crate_path::ModelChoice>::CHOICES
            )
        });
    }
    if let Some((kinds, _)) = &f.args.staged_media {
        let max_items = match f.args.max_items {
            Some((n, _)) => quote! { ::core::option::Option::Some(#n) },
            None => quote! { ::core::option::Option::None },
        };
        for &kind in kinds {
            let kind_tok = emit_media_kind(kind, crate_path);
            constraints.push(quote! {
                #crate_path::FieldConstraint::StagedMedia {
                    kind: #kind_tok,
                    max_items: #max_items,
                }
            });
        }
    } else if let Some((n, _)) = f.args.max_items {
        constraints.push(quote! {
            #crate_path::FieldConstraint::MaxItems(#n)
        });
    }

    let advanced = f.args.advanced;
    let prose = f.args.prose;
    let hidden = f.args.hidden;
    let inferable = f.args.inferable;
    let type_json = match &f.args.type_json {
        Some(s) => quote! { ::core::option::Option::Some(#s) },
        None => quote! { ::core::option::Option::None },
    };
    let extra_json = match &f.args.extra_json {
        Some(s) => quote! { ::core::option::Option::Some(#s) },
        None => quote! { ::core::option::Option::None },
    };
    let choice_options = if f.args.choice.is_some() {
        let leaf_ty = &f.leaf_ty;
        quote! { <#leaf_ty as #crate_path::ModelChoice>::OPTION_META }
    } else {
        quote! { &[] }
    };

    quote! {
        #crate_path::InputFieldSpec {
            name: #name,
            aliases: &[ #( #aliases ),* ],
            doc: #doc,
            ty: #field_ty,
            required: #required,
            wire: #wire_tok,
            default: #default_val,
            constraints: &[ #( #constraints ),* ],
            advanced: #advanced,
            prose: #prose,
            hidden: #hidden,
            inferable: #inferable,
            type_json: #type_json,
            extra_json: #extra_json,
            choice_options: #choice_options,
        }
    }
}

fn emit_field_type(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let leaf = if f.args.choice.is_some() {
        quote! { #crate_path::FieldType::String }
    } else {
        match f.classified.leaf {
            LeafType::String => quote! { #crate_path::FieldType::String },
            LeafType::Bool => quote! { #crate_path::FieldType::Bool },
            LeafType::SignedInt => quote! { #crate_path::FieldType::I64 },
            LeafType::UnsignedInt => quote! { #crate_path::FieldType::U64 },
            LeafType::Float => quote! { #crate_path::FieldType::F64 },
            LeafType::Prompt => quote! { #crate_path::FieldType::Prompt },
            LeafType::AspectRatio => quote! { #crate_path::FieldType::AspectRatio },
            LeafType::ImageFormat => quote! { #crate_path::FieldType::ImageFormat },
            LeafType::StagedMedia => {
                let kind = f
                    .args
                    .staged_media
                    .as_ref()
                    .and_then(|(k, _)| k.first().copied())
                    .unwrap_or(MediaKindArg::Image);
                let kind_tok = emit_media_kind(kind, crate_path);
                quote! { #crate_path::FieldType::StagedMedia(#kind_tok) }
            }
            LeafType::MapStringToF64List => quote! { #crate_path::FieldType::MapStringToF64List },
            LeafType::Other => quote! { #crate_path::FieldType::Json },
        }
    };

    if f.classified.is_vec {
        quote! { #crate_path::FieldType::List(&#leaf) }
    } else {
        leaf
    }
}

fn emit_default_value(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    if f.args.choice.is_some() {
        let leaf_ty = &f.leaf_ty;
        if f.classified.is_option {
            return quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Null) };
        }
        return match &f.args.default {
            None => quote! { ::core::option::Option::None },
            Some((DefaultSpec::Implicit, _)) => {
                if f.classified.is_vec {
                    quote! { ::core::option::Option::Some(#crate_path::DefaultValue::EmptyList) }
                } else {
                    quote! {
                        match <#leaf_ty as #crate_path::ModelChoice>::DEFAULT_WIRE {
                            ::core::option::Option::Some(__s) => {
                                ::core::option::Option::Some(#crate_path::DefaultValue::Str(__s))
                            }
                            ::core::option::Option::None => ::core::option::Option::None,
                        }
                    }
                }
            }
            Some((DefaultSpec::Expr(expr), _)) => {
                if !f.classified.is_vec {
                    if let Some(lit) = extract_str_lit_expr(expr) {
                        let v = lit.value();
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Str(#v)) }
                    } else {
                        quote! {
                            {
                                let __v: #leaf_ty = #expr;
                                ::core::option::Option::Some(
                                    #crate_path::DefaultValue::Str(__v.as_wire_str()),
                                )
                            }
                        }
                    }
                } else if let Some(dv) = expr_to_default_value(expr, crate_path) {
                    quote! { ::core::option::Option::Some(#dv) }
                } else {
                    quote! { ::core::option::Option::None }
                }
            }
        };
    }

    match &f.args.default {
        None => {
            if f.classified.is_option {
                quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Null) }
            } else {
                quote! { ::core::option::Option::None }
            }
        }
        Some((DefaultSpec::Implicit, _)) => {
            if f.classified.is_option {
                quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Null) }
            } else if f.classified.is_vec {
                quote! { ::core::option::Option::Some(#crate_path::DefaultValue::EmptyList) }
            } else {
                match f.classified.leaf {
                    LeafType::Bool => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Bool(false)) }
                    }
                    LeafType::String => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Str("")) }
                    }
                    LeafType::SignedInt => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::I64(0)) }
                    }
                    LeafType::UnsignedInt => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::U64(0)) }
                    }
                    LeafType::Float => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::F64(0.0)) }
                    }
                    LeafType::Prompt => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::EmptyPrompt) }
                    }
                    LeafType::ImageFormat => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::Str("png")) }
                    }
                    LeafType::MapStringToF64List => {
                        quote! { ::core::option::Option::Some(#crate_path::DefaultValue::EmptyObject) }
                    }
                    _ => quote! { ::core::option::Option::None },
                }
            }
        }
        Some((DefaultSpec::Expr(expr), _)) => {
            if let Some(dv) = expr_to_default_value(expr, crate_path) {
                quote! { ::core::option::Option::Some(#dv) }
            } else {
                quote! { ::core::option::Option::None }
            }
        }
    }
}

fn expr_to_default_value(expr: &Expr, crate_path: &TokenStream) -> Option<TokenStream> {
    match expr {
        Expr::Lit(el) => match &el.lit {
            Lit::Bool(b) => {
                let v = b.value;
                Some(quote! { #crate_path::DefaultValue::Bool(#v) })
            }
            Lit::Str(s) => {
                let v = s.value();
                Some(quote! { #crate_path::DefaultValue::Str(#v) })
            }
            Lit::Int(i) => {
                if let Ok(v) = i.base10_parse::<i64>() {
                    Some(quote! { #crate_path::DefaultValue::I64(#v) })
                } else if let Ok(v) = i.base10_parse::<u64>() {
                    Some(quote! { #crate_path::DefaultValue::U64(#v) })
                } else {
                    None
                }
            }
            Lit::Float(fl) => {
                let v = fl.base10_parse::<f64>().ok()?;
                Some(quote! { #crate_path::DefaultValue::F64(#v) })
            }
            _ => None,
        },
        Expr::Unary(u) if matches!(u.op, UnOp::Neg(_)) => {
            if let Expr::Lit(el) = u.expr.as_ref() {
                match &el.lit {
                    Lit::Int(i) => {
                        let s = format!("-{}", i.base10_digits());
                        let v = s.parse::<i64>().ok()?;
                        Some(quote! { #crate_path::DefaultValue::I64(#v) })
                    }
                    Lit::Float(fl) => {
                        let v = -fl.base10_parse::<f64>().ok()?;
                        Some(quote! { #crate_path::DefaultValue::F64(#v) })
                    }
                    _ => None,
                }
            } else {
                None
            }
        }
        Expr::Path(p) => {
            let last = p.path.segments.last()?.ident.to_string();
            if last == "None" {
                Some(quote! { #crate_path::DefaultValue::Null })
            } else if p.path.segments.len() >= 2 {
                let prev = p.path.segments[p.path.segments.len() - 2].ident.to_string();
                if prev == "ImageFormat" {
                    let s = match last.as_str() {
                        "Png" => "png",
                        "Webp" => "webp",
                        "Jpeg" => "jpeg",
                        _ => return None,
                    };
                    Some(quote! { #crate_path::DefaultValue::Str(#s) })
                } else {
                    None
                }
            } else {
                None
            }
        }
        Expr::Call(call) => {
            if let Expr::Path(p) = call.func.as_ref()
                && p.path.segments.last().is_some_and(|s| s.ident == "Some")
                && call.args.len() == 1
            {
                return expr_to_default_value(&call.args[0], crate_path);
            }
            None
        }
        _ => None,
    }
}

fn unwrap_expr_group(mut expr: &Expr) -> &Expr {
    while let Expr::Group(g) = expr {
        expr = &g.expr;
    }
    expr
}

fn extract_str_lit_expr(expr: &Expr) -> Option<&syn::LitStr> {
    match unwrap_expr_group(expr) {
        Expr::Lit(el) => match &el.lit {
            Lit::Str(s) => Some(s),
            _ => None,
        },
        _ => None,
    }
}

fn is_none_expr(expr: &Expr) -> bool {
    let Expr::Path(p) = unwrap_expr_group(expr) else {
        return false;
    };
    p.qself.is_none()
        && p.path.segments.last().is_some_and(|s| s.ident == "None")
        && (p.path.segments.len() == 1
            || p.path
                .segments
                .get(p.path.segments.len() - 2)
                .is_some_and(|s| s.ident == "Option"))
}

fn emit_write_field(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let ident = &f.ident;
    let ty = &f.ty;
    if f.args.flatten.is_some() {
        return quote! {
            <#ty as #crate_path::FlattenInputs>::write_to_wire_map(&self.#ident, map)?;
        };
    }
    let name = &f.name;
    if f.args.choice.is_some() {
        return match (f.classified.is_option, f.classified.is_vec) {
            (false, false) => quote! {
                map.insert(
                    ::std::string::String::from(#name),
                    #crate_path::__private::encode_model_choice(self.#ident),
                );
            },
            (true, false) => quote! {
                if let ::core::option::Option::Some(__val) = self.#ident {
                    map.insert(
                        ::std::string::String::from(#name),
                        #crate_path::__private::encode_model_choice(__val),
                    );
                }
            },
            (false, true) => quote! {
                map.insert(
                    ::std::string::String::from(#name),
                    #crate_path::__private::encode_vec_model_choice(&self.#ident),
                );
            },
            (true, true) => quote! {
                if let ::core::option::Option::Some(ref __val) = self.#ident {
                    map.insert(
                        ::std::string::String::from(#name),
                        #crate_path::__private::encode_vec_model_choice(__val),
                    );
                }
            },
        };
    }
    if f.classified.is_option {
        quote! {
            if let ::core::option::Option::Some(ref __val) = self.#ident {
                map.insert(
                    ::std::string::String::from(#name),
                    #crate_path::__private::encode_wire_field(#name, __val)?,
                );
            }
        }
    } else {
        quote! {
            map.insert(
                ::std::string::String::from(#name),
                #crate_path::__private::encode_wire_field(#name, &self.#ident)?,
            );
        }
    }
}

fn emit_extract_field(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let ident = &f.ident;
    let ty = &f.ty;

    if f.args.flatten.is_some() {
        return quote! {
            let #ident: #ty = <#ty as #crate_path::FlattenInputs>::take_from_wire_map(
                entrypoint,
                map,
            )?;
        };
    }

    let name = &f.name;
    let aliases: Vec<&str> = f.args.aliases.iter().map(|(a, _)| a.as_str()).collect();

    let parse_expr = emit_parse_wire_value(f, crate_path);
    let missing_expr = emit_missing_value(f, crate_path);

    quote! {
        let #ident: #ty = match #crate_path::__private::take_field_or_alias(
            entrypoint,
            map,
            #name,
            &[ #( #aliases ),* ],
        )? {
            ::core::option::Option::Some(__cozy_raw) => #parse_expr,
            ::core::option::Option::None => #missing_expr,
        };
    }
}

fn emit_parse_wire_value(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let name = &f.name;
    let ty = &f.ty;
    if f.args.choice.is_some() {
        let leaf_ty = &f.leaf_ty;
        return match (f.classified.is_option, f.classified.is_vec) {
            (false, false) => quote! {
                #crate_path::__private::parse_model_choice::<#leaf_ty>(#name, __cozy_raw)?
            },
            (true, false) => quote! {
                #crate_path::__private::parse_opt_model_choice::<#leaf_ty>(#name, __cozy_raw)?
            },
            (false, true) => quote! {
                #crate_path::__private::parse_vec_model_choice::<#leaf_ty>(#name, __cozy_raw)?
            },
            (true, true) => quote! {
                #crate_path::__private::parse_opt_vec_model_choice::<#leaf_ty>(#name, __cozy_raw)?
            },
        };
    }
    match (
        f.classified.is_option,
        f.classified.is_vec,
        f.classified.leaf,
    ) {
        (false, false, LeafType::StagedMedia) => quote! {
            #crate_path::__private::parse_staged_media(#name, __cozy_raw)?
        },
        (true, false, LeafType::StagedMedia) => quote! {
            #crate_path::__private::parse_opt_staged_media(#name, __cozy_raw)?
        },
        (false, true, LeafType::StagedMedia) => quote! {
            #crate_path::__private::parse_vec_staged_media(#name, __cozy_raw)?
        },
        (true, true, LeafType::StagedMedia) => quote! {
            #crate_path::__private::parse_opt_vec_staged_media(#name, __cozy_raw)?
        },
        (false, false, LeafType::Prompt) => quote! {
            #crate_path::__private::parse_prompt_input(#name, __cozy_raw)?
        },
        (true, false, LeafType::Prompt) => quote! {
            #crate_path::__private::parse_opt_prompt_input(#name, __cozy_raw)?
        },
        (false, false, LeafType::AspectRatio) => quote! {
            #crate_path::__private::parse_aspect_ratio(#name, __cozy_raw)?
        },
        (true, false, LeafType::AspectRatio) => quote! {
            #crate_path::__private::parse_opt_aspect_ratio(#name, __cozy_raw)?
        },
        _ => quote! {
            {
                #[allow(unused_imports)]
                use #crate_path::__private::{
                    FallbackFieldSchema as _,
                    SpecializedFieldSchema as _,
                };
                let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                    ::core::marker::PhantomData,
                );
                (&&__probe).parse_wire(#name, __cozy_raw)?
            }
        },
    }
}

fn emit_runtime_field_spec(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let ty = &f.ty;
    if f.args.flatten.is_some() {
        return quote! {
            __fields.extend(<#ty as #crate_path::FlattenInputs>::flattened_runtime_fields());
        };
    }
    let name = &f.name;
    let doc = &f.doc;
    let aliases: Vec<&str> = f.args.aliases.iter().map(|(a, _)| a.as_str()).collect();
    let required = !f.classified.is_option && f.args.default.is_none() && !f.args.omissible;
    let default_val = if f.args.omissible {
        quote! { ::core::option::Option::None }
    } else {
        emit_default_value(f, crate_path)
    };
    let advanced = f.args.advanced;
    let prose = f.args.prose;
    let hidden = f.args.hidden;
    let type_json_override = match &f.args.type_json {
        Some(raw) => quote! {
            #crate_path::__private::serde_json::from_str::<#crate_path::__private::serde_json::Value>(#raw)
                .ok()
        },
        None => quote! { ::core::option::Option::None },
    };
    let explicit_media = match f
        .args
        .staged_media
        .as_ref()
        .and_then(|(kinds, _)| kinds.first().copied())
    {
        Some(kind) => {
            let kt = emit_media_kind(kind, crate_path);
            quote! { ::core::option::Option::Some(#kt) }
        }
        None => quote! { ::core::option::Option::None },
    };

    if f.args.choice.is_some() {
        let leaf_ty = &f.leaf_ty;
        let is_list = f.classified.is_vec;
        let choice_type_json = match (f.classified.is_option, f.classified.is_vec) {
            (false, false) => quote! {
                #crate_path::__private::serde_json::json!({
                    "literal": <#leaf_ty as #crate_path::ModelChoice>::CHOICES,
                })
            },
            (true, false) => quote! {
                #crate_path::__private::serde_json::json!({
                    "union": [
                        "null",
                        { "literal": <#leaf_ty as #crate_path::ModelChoice>::CHOICES },
                    ],
                })
            },
            (false, true) => quote! {
                #crate_path::__private::serde_json::json!({
                    "list": { "literal": <#leaf_ty as #crate_path::ModelChoice>::CHOICES },
                })
            },
            (true, true) => quote! {
                #crate_path::__private::serde_json::json!({
                    "union": [
                        "null",
                        { "list": { "literal": <#leaf_ty as #crate_path::ModelChoice>::CHOICES } },
                    ],
                })
            },
        };
        return quote! {
            {
                let __default_opt: ::core::option::Option<#crate_path::DefaultValue> = #default_val;
                __fields.push(#crate_path::RuntimeFieldSpec {
                    name: #name,
                    aliases: &[ #( #aliases ),* ],
                    doc: #doc,
                    type_json: #type_json_override.unwrap_or_else(|| #choice_type_json),
                    required: #required,
                    default: __default_opt.map(|d| d.to_json()),
                    media_kind: ::core::option::Option::None,
                    is_prompt: false,
                    is_list: #is_list,
                    advanced: #advanced,
                    prose: #prose,
                    hidden: #hidden,
                });
            }
        };
    }

    quote! {
        {
            #[allow(unused_imports)]
            use #crate_path::__private::{
                FallbackFieldSchema as _,
                SpecializedFieldSchema as _,
            };
            let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                ::core::marker::PhantomData,
            );
            let __default_opt: ::core::option::Option<#crate_path::DefaultValue> = #default_val;
            __fields.push(#crate_path::RuntimeFieldSpec {
                name: #name,
                aliases: &[ #( #aliases ),* ],
                doc: #doc,
                type_json: #type_json_override.unwrap_or_else(|| (&&__probe).field_type_json()),
                required: #required,
                default: __default_opt.map(|d| d.to_json()),
                media_kind: #explicit_media.or_else(|| (&&__probe).media_kind()),
                is_prompt: (&&__probe).is_prompt(),
                is_list: (&&__probe).is_list(),
                advanced: #advanced,
                prose: #prose,
                hidden: #hidden,
            });
        }
    }
}

fn emit_missing_value(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let name = &f.name;
    match &f.args.default {
        None => {
            if f.classified.is_option {
                quote! { ::core::option::Option::None }
            } else {
                quote! {
                    return ::core::result::Result::Err(#crate_path::SchemaError::MissingField {
                        entrypoint,
                        field: #name,
                    })
                }
            }
        }
        Some((DefaultSpec::Implicit, _)) => quote! { ::core::default::Default::default() },
        Some((DefaultSpec::Expr(expr), _)) => {
            if f.args.choice.is_some() {
                if !f.classified.is_option
                    && !f.classified.is_vec
                    && let Some(lit) = extract_str_lit_expr(expr)
                {
                    let leaf_ty = &f.leaf_ty;
                    let s = lit.value();
                    return quote! {
                        <#leaf_ty as #crate_path::ModelChoice>::from_wire_str(#name, #s)?
                    };
                }
                return quote! { #expr };
            }
            let is_str_lit = matches!(expr, Expr::Lit(el) if matches!(el.lit, Lit::Str(_)));
            let is_int_lit = matches!(expr, Expr::Lit(el) if matches!(el.lit, Lit::Int(_)))
                || matches!(
                    expr,
                    Expr::Unary(u) if matches!(u.op, UnOp::Neg(_))
                        && matches!(u.expr.as_ref(), Expr::Lit(el) if matches!(el.lit, Lit::Int(_)))
                );
            let is_num_or_bool_lit = matches!(
                expr,
                Expr::Lit(el) if matches!(el.lit, Lit::Bool(_) | Lit::Int(_) | Lit::Float(_))
            ) || matches!(
                expr,
                Expr::Unary(u) if matches!(u.op, UnOp::Neg(_))
                    && matches!(u.expr.as_ref(), Expr::Lit(_))
            );
            let _ = attr_span(expr);
            if f.classified.is_option {
                if is_str_lit && f.classified.leaf == LeafType::String {
                    quote! { ::core::option::Option::Some(::std::string::String::from(#expr)) }
                } else if is_str_lit && f.classified.leaf == LeafType::Prompt {
                    quote! { ::core::option::Option::Some(#crate_path::PromptInput::from_text(#expr)) }
                } else if is_int_lit && f.classified.leaf == LeafType::Float {
                    quote! { ::core::option::Option::Some((#expr) as _) }
                } else if is_num_or_bool_lit {
                    quote! { ::core::option::Option::Some(#expr) }
                } else {
                    quote! { #expr }
                }
            } else if is_str_lit && f.classified.leaf == LeafType::String {
                quote! { ::std::string::String::from(#expr) }
            } else if is_str_lit && f.classified.leaf == LeafType::Prompt {
                quote! { #crate_path::PromptInput::from_text(#expr) }
            } else if is_int_lit && f.classified.leaf == LeafType::Float {
                quote! { (#expr) as _ }
            } else {
                quote! { #expr }
            }
        }
    }
}

fn emit_validate_field(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let ident = &f.ident;
    let name = &f.name;

    if f.args.flatten.is_some() {
        return quote! {
            #crate_path::FlattenInputs::validate_flattened(&self.#ident)?;
        };
    }

    let mut stmts = Vec::new();

    // 1. max_items check.
    if let Some((max_items, _)) = f.args.max_items {
        if f.classified.is_prompt() {
            if f.classified.is_option {
                stmts.push(quote! {
                    if let ::core::option::Option::Some(ref __p) = self.#ident {
                        #crate_path::__private::check_max_items(#name, __p.references.len(), #max_items)?;
                    }
                });
            } else {
                stmts.push(quote! {
                    #crate_path::__private::check_max_items(#name, self.#ident.references.len(), #max_items)?;
                });
            }
        } else if f.classified.is_vec {
            if f.classified.is_option {
                stmts.push(quote! {
                    if let ::core::option::Option::Some(ref __v) = self.#ident {
                        #crate_path::__private::check_max_items(#name, __v.len(), #max_items)?;
                    }
                });
            } else {
                stmts.push(quote! {
                    #crate_path::__private::check_max_items(#name, self.#ident.len(), #max_items)?;
                });
            }
        }
    }

    // 2. Float finiteness + optional range/gt/ge/le check.
    if f.classified.is_float() {
        let range_check = if let Some(RangeSpec { min, max, .. }) = f.args.range {
            let min_f = min.as_f64();
            let max_f = max.as_f64();
            quote! {
                #crate_path::__private::check_range_f64(#name, __val as f64, #min_f, #max_f)?;
            }
        } else {
            quote! {
                #crate_path::__private::check_finite_f64(#name, __val as f64)?;
            }
        };
        stmts.push(wrap_element_check(f, range_check));
        if let Some((bound, _)) = f.args.gt {
            let b = bound.as_f64();
            stmts.push(wrap_element_check(
                f,
                quote! { #crate_path::__private::check_gt_f64(#name, __val as f64, #b)?; },
            ));
        }
        if let Some((bound, _)) = f.args.ge {
            let b = bound.as_f64();
            stmts.push(wrap_element_check(
                f,
                quote! { #crate_path::__private::check_ge_f64(#name, __val as f64, #b)?; },
            ));
        }
        if let Some((bound, _)) = f.args.le {
            let b = bound.as_f64();
            stmts.push(wrap_element_check(
                f,
                quote! { #crate_path::__private::check_le_f64(#name, __val as f64, #b)?; },
            ));
        }
    }

    // 3. Integer range/ge/le check.
    if f.classified.is_numeric_int() {
        if let Some(RangeSpec { min, max, .. }) = f.args.range {
            let min_i = min.as_i64().expect("validated int min");
            let max_i = max.as_i64().expect("validated int max");
            let range_check = quote! {
                #crate_path::__private::check_range_i128(#name, __val as i128, #min_i, #max_i)?;
            };
            stmts.push(wrap_element_check(f, range_check));
        }
        if let Some((bound, _)) = f.args.ge
            && let Some(b) = bound.as_i64()
        {
            stmts.push(wrap_element_check(
                f,
                quote! { #crate_path::__private::check_ge_i128(#name, __val as i128, #b)?; },
            ));
        }
        if let Some((bound, _)) = f.args.le
            && let Some(b) = bound.as_i64()
        {
            stmts.push(wrap_element_check(
                f,
                quote! { #crate_path::__private::check_le_i128(#name, __val as i128, #b)?; },
            ));
        }
    }

    // 3b. String / Vec min_length & max_length checks.
    if let Some((min_len, _)) = f.args.min_length {
        if f.classified.is_vec || f.classified.is_string() {
            if f.classified.is_option {
                stmts.push(quote! {
                    if let ::core::option::Option::Some(ref __v) = self.#ident {
                        #crate_path::__private::check_min_length(#name, __v.len(), #min_len)?;
                    }
                });
            } else {
                stmts.push(quote! {
                    #crate_path::__private::check_min_length(#name, self.#ident.len(), #min_len)?;
                });
            }
        }
    }
    if let Some((max_len, _)) = f.args.max_length {
        if f.classified.is_vec || f.classified.is_string() {
            if f.classified.is_option {
                stmts.push(quote! {
                    if let ::core::option::Option::Some(ref __v) = self.#ident {
                        #crate_path::__private::check_max_items(#name, __v.len(), #max_len)?;
                    }
                });
            } else {
                stmts.push(quote! {
                    #crate_path::__private::check_max_items(#name, self.#ident.len(), #max_len)?;
                });
            }
        }
    }

    // 4. Choices check.
    if let Some(choices) = &f.args.choices {
        match choices {
            ChoicesSpec::Str(items, _) => {
                let check = quote! {
                    #crate_path::__private::check_choices_str(#name, __val.as_str(), &[ #( #items ),* ])?;
                };
                stmts.push(wrap_ref_element_check(f, check));
            }
            ChoicesSpec::Int(items, _) => {
                let check = quote! {
                    #crate_path::__private::check_choices_i128(#name, __val as i128, &[ #( #items ),* ])?;
                };
                stmts.push(wrap_element_check(f, check));
            }
        }
    }

    // 5. StagedMedia / PromptInput ref validation (defends against direct Rust construction too)
    //    plus trait-based `InputFieldSchema::validate_field` for facade / custom types.
    if f.classified.is_staged_media() {
        let check = quote! {
            __val.validate_ref(#name)?;
        };
        stmts.push(wrap_ref_element_check(f, check));
    } else if f.classified.is_prompt() {
        if f.classified.is_option {
            stmts.push(quote! {
                if let ::core::option::Option::Some(ref __p) = self.#ident {
                    __p.validate_refs(#name)?;
                }
            });
        } else {
            stmts.push(quote! {
                self.#ident.validate_refs(#name)?;
            });
        }
    } else if f.classified.leaf == LeafType::Other && f.args.choice.is_none() {
        let ty = &f.ty;
        let leaf_ty = &f.leaf_ty;
        stmts.push(quote! {
            {
                #[allow(unused_imports)]
                use #crate_path::__private::{
                    AllowNonModelChoice as _,
                    RejectUnannotatedModelChoice as _,
                };
                let __choice_guard = #crate_path::__private::NotModelChoiceProbe::<#leaf_ty>(
                    ::core::marker::PhantomData,
                );
                #crate_path::__private::require_not_unannotated_model_choice(
                    (&&__choice_guard).check_not_model_choice(),
                );
            }
        });
        stmts.push(quote! {
            {
                #[allow(unused_imports)]
                use #crate_path::__private::{
                    FallbackFieldSchema as _,
                    SpecializedFieldSchema as _,
                };
                let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                    ::core::marker::PhantomData,
                );
                (&&__probe).validate_wire(#name, &self.#ident)?;
            }
        });
        if let Some(RangeSpec { min, max, .. }) = f.args.range {
            if let (Some(min_i), Some(max_i)) = (min.as_i64(), max.as_i64()) {
                stmts.push(quote! {
                    {
                        #[allow(unused_imports)]
                        use #crate_path::__private::{
                            FallbackFieldSchema as _,
                            SpecializedFieldSchema as _,
                        };
                        let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                            ::core::marker::PhantomData,
                        );
                        (&&__probe).check_range_i64_wire(#name, &self.#ident, #min_i, #max_i)?;
                    }
                });
            } else {
                let min_f = min.as_f64();
                let max_f = max.as_f64();
                stmts.push(quote! {
                    {
                        #[allow(unused_imports)]
                        use #crate_path::__private::{
                            FallbackFieldSchema as _,
                            SpecializedFieldSchema as _,
                        };
                        let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                            ::core::marker::PhantomData,
                        );
                        (&&__probe).check_range_f64_wire(#name, &self.#ident, #min_f, #max_f)?;
                    }
                });
            }
        }
        if let Some((max_items, _)) = f.args.max_items {
            stmts.push(quote! {
                {
                    #[allow(unused_imports)]
                    use #crate_path::__private::{
                        FallbackFieldSchema as _,
                        SpecializedFieldSchema as _,
                    };
                    let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                        ::core::marker::PhantomData,
                    );
                    (&&__probe).check_max_items_wire(#name, &self.#ident, #max_items)?;
                }
            });
        }
    }

    quote! { #( #stmts )* }
}

fn wrap_element_check(f: &ParsedField, inner: TokenStream) -> TokenStream {
    let ident = &f.ident;
    match (f.classified.is_option, f.classified.is_vec) {
        (false, false) => quote! {
            {
                let __val = self.#ident;
                #inner
            }
        },
        (true, false) => quote! {
            if let ::core::option::Option::Some(__val) = self.#ident {
                #inner
            }
        },
        (false, true) => quote! {
            for &__val in &self.#ident {
                #inner
            }
        },
        (true, true) => quote! {
            if let ::core::option::Option::Some(ref __vec) = self.#ident {
                for &__val in __vec {
                    #inner
                }
            }
        },
    }
}

fn wrap_ref_element_check(f: &ParsedField, inner: TokenStream) -> TokenStream {
    let ident = &f.ident;
    match (f.classified.is_option, f.classified.is_vec) {
        (false, false) => quote! {
            {
                let __val = &self.#ident;
                #inner
            }
        },
        (true, false) => quote! {
            if let ::core::option::Option::Some(ref __val) = self.#ident {
                #inner
            }
        },
        (false, true) => quote! {
            for __val in &self.#ident {
                #inner
            }
        },
        (true, true) => quote! {
            if let ::core::option::Option::Some(ref __vec) = self.#ident {
                for __val in __vec {
                    #inner
                }
            }
        },
    }
}

fn emit_resolve_staged_field(f: &ParsedField, crate_path: &TokenStream) -> TokenStream {
    let ident = &f.ident;
    let name = &f.name;

    if f.args.flatten.is_some() {
        return quote! {
            #crate_path::FlattenInputs::resolve_staged_flattened(&mut self.#ident, staged)?;
        };
    }

    if f.args.choice.is_some() {
        return quote! {};
    }

    if f.classified.is_staged_media() {
        let kind = f
            .args
            .staged_media
            .as_ref()
            .and_then(|(k, _)| k.first().copied())
            .expect("validated staged_media kind");
        let kind_tok = emit_media_kind(kind, crate_path);
        return match (f.classified.is_option, f.classified.is_vec) {
            (false, false) => quote! {
                self.#ident.resolve(#name, #kind_tok, staged)?;
            },
            (true, false) => quote! {
                if let ::core::option::Option::Some(ref mut __m) = self.#ident {
                    __m.resolve(#name, #kind_tok, staged)?;
                }
            },
            (false, true) => quote! {
                for __m in &mut self.#ident {
                    __m.resolve(#name, #kind_tok, staged)?;
                }
            },
            (true, true) => quote! {
                if let ::core::option::Option::Some(ref mut __vec) = self.#ident {
                    for __m in __vec {
                        __m.resolve(#name, #kind_tok, staged)?;
                    }
                }
            },
        };
    }

    if f.classified.is_prompt() {
        let kinds_tokens: Vec<TokenStream> = match &f.args.staged_media {
            Some((kinds, _)) => kinds
                .iter()
                .map(|&k| emit_media_kind(k, crate_path))
                .collect(),
            None => vec![
                quote! { #crate_path::MediaKind::Image },
                quote! { #crate_path::MediaKind::Video },
                quote! { #crate_path::MediaKind::Audio },
            ],
        };
        return if f.classified.is_option {
            quote! {
                if let ::core::option::Option::Some(ref mut __p) = self.#ident {
                    __p.resolve_staged(#name, &[ #( #kinds_tokens ),* ], staged)?;
                }
            }
        } else {
            quote! {
                self.#ident.resolve_staged(#name, &[ #( #kinds_tokens ),* ], staged)?;
            }
        };
    }

    if f.classified.leaf == LeafType::Other {
        let ty = &f.ty;
        let kinds_tokens: Vec<TokenStream> = match &f.args.staged_media {
            Some((kinds, _)) => kinds
                .iter()
                .map(|&k| emit_media_kind(k, crate_path))
                .collect(),
            None => vec![
                quote! { #crate_path::MediaKind::Image },
                quote! { #crate_path::MediaKind::Video },
                quote! { #crate_path::MediaKind::Audio },
            ],
        };
        return quote! {
            {
                #[allow(unused_imports)]
                use #crate_path::__private::{
                    FallbackFieldSchema as _,
                    SpecializedFieldSchema as _,
                };
                let __probe = #crate_path::__private::SchemaProbe::<#ty>(
                    ::core::marker::PhantomData,
                );
                (&&__probe).resolve_staged_wire(
                    #name,
                    &mut self.#ident,
                    &[ #( #kinds_tokens ),* ],
                    staged,
                )?;
            }
        };
    }

    quote! {}
}
