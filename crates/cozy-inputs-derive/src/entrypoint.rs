//! `#[entrypoint]` attribute macro generating typed `Operation<I, O>`, real schema-derived
//! `OperationDescriptor`, and host-sealed `OperationRegistration` without emitting any public
//! `<name>_invoke` bypass (`cr-434` §1 & §3, `cr-444` Spec #1, `API-REVISION.md` A8/A14/A18).
//!
//! `#[entrypoint(enhance = ...)]` is purely optional, descriptive metadata advertised in
//! `OperationDescriptor::enhance` (never triggers implicit call-service enhancement per `5187cc69d`).

use std::collections::BTreeSet;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::Parse;
use syn::spanned::Spanned;
use syn::{
    FnArg, GenericArgument, ItemFn, LitInt, LitStr, Path, PathArguments, ReturnType, Token, Type,
    Visibility, bracketed,
};

pub(crate) struct EntrypointArgs {
    pub name: Option<(String, proc_macro2::Span)>,
    pub package: Option<(String, proc_macro2::Span)>,
    pub needs: Option<Path>,
    pub enhance: Option<Path>,
    pub ranks: Vec<usize>,
    pub crate_path: Option<Path>,
}

impl EntrypointArgs {
    pub(crate) fn parse(attr: proc_macro::TokenStream) -> syn::Result<Self> {
        let mut args = Self {
            name: None,
            package: None,
            needs: None,
            enhance: None,
            ranks: Vec::new(),
            crate_path: None,
        };
        if attr.is_empty() {
            return Ok(args);
        }
        let parser = syn::meta::parser(|meta| {
            if meta.path.is_ident("name") {
                let lit: LitStr = meta.value()?.parse()?;
                let val = lit.value();
                validate_entrypoint_ident(&val, lit.span())?;
                args.name = Some((val, lit.span()));
                Ok(())
            } else if meta.path.is_ident("package") {
                let lit: LitStr = meta.value()?.parse()?;
                let val = lit.value();
                if val.trim().is_empty() {
                    return Err(syn::Error::new(
                        lit.span(),
                        "#[entrypoint(package = \"...\")] must be non-empty",
                    ));
                }
                args.package = Some((val, lit.span()));
                Ok(())
            } else if meta.path.is_ident("needs") {
                args.needs = Some(meta.value()?.parse::<Path>()?);
                Ok(())
            } else if meta.path.is_ident("enhance") {
                args.enhance = Some(meta.value()?.parse::<Path>()?);
                Ok(())
            } else if meta.path.is_ident("ranks") {
                let value_stream = meta.value()?;
                let content;
                let bracket = bracketed!(content in value_stream);
                let items = content.parse_terminated(LitInt::parse, Token![,])?;
                if items.is_empty() {
                    return Err(syn::Error::new(
                        bracket.span.join(),
                        "#[entrypoint(ranks = [...])] must list at least one rank >= 1",
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut parsed = Vec::with_capacity(items.len());
                for lit in items {
                    let r: usize = lit.base10_parse()?;
                    if r == 0 {
                        return Err(syn::Error::new(
                            lit.span(),
                            "#[entrypoint(ranks = [...])] rank values must be >= 1",
                        ));
                    }
                    if !seen.insert(r) {
                        return Err(syn::Error::new(
                            lit.span(),
                            format!("duplicate rank `{r}` in #[entrypoint(ranks = [...])]"),
                        ));
                    }
                    parsed.push(r);
                }
                args.ranks = parsed;
                Ok(())
            } else if meta.path.is_ident("crate") {
                args.crate_path = Some(meta.value()?.parse::<Path>()?);
                Ok(())
            } else {
                Err(meta.error(
                    "unsupported #[entrypoint] option; expected `name`, `package`, `needs`, `enhance`, `ranks`, or `crate`",
                ))
            }
        });
        syn::parse::Parser::parse(parser, attr)?;
        Ok(args)
    }
}

fn validate_entrypoint_ident(name: &str, span: proc_macro2::Span) -> syn::Result<()> {
    if name.is_empty() {
        return Err(syn::Error::new(
            span,
            "#[entrypoint(name = \"...\")] must be a non-empty valid Rust identifier",
        ));
    }
    let bytes = name.as_bytes();
    let first_ok = bytes[0].is_ascii_alphabetic() || bytes[0] == b'_';
    let rest_ok = bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
    if !first_ok || !rest_ok {
        return Err(syn::Error::new(
            span,
            format!(
                "#[entrypoint(name = {name:?})] must be a valid ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`)"
            ),
        ));
    }
    if syn::parse_str::<syn::Ident>(name).is_err() {
        return Err(syn::Error::new(
            span,
            format!("#[entrypoint(name = {name:?})] cannot be a Rust keyword"),
        ));
    }
    Ok(())
}

pub(crate) fn expand_entrypoint(args: EntrypointArgs, func: ItemFn) -> syn::Result<TokenStream> {
    if !matches!(func.vis, Visibility::Inherited) {
        return Err(syn::Error::new(
            func.vis.span(),
            "#[entrypoint] functions must be private so callers dispatch through the generated Operation constant (cr-434 §3)",
        ));
    }
    if func.sig.generics.type_params().next().is_some()
        || func.sig.generics.const_params().next().is_some()
    {
        return Err(syn::Error::new(
            func.sig.generics.span(),
            "#[entrypoint] does not support type or const generic parameters",
        ));
    }

    let typed_args: Vec<&syn::PatType> = func
        .sig
        .inputs
        .iter()
        .map(|arg| match arg {
            FnArg::Typed(pt) => Ok(pt),
            FnArg::Receiver(r) => Err(syn::Error::new(
                r.span(),
                "#[entrypoint] must be a free function without `self`",
            )),
        })
        .collect::<syn::Result<_>>()?;

    if typed_args.is_empty() || typed_args.len() > 2 {
        return Err(syn::Error::new(
            func.sig.inputs.span(),
            "#[entrypoint] expects `(req: &mut Request<'_>, input: I)` or `(req: &mut Request<'_>)`",
        ));
    }

    let (has_input_arg, input_ty): (bool, Type) = if typed_args.len() == 2 {
        (true, (*typed_args[1].ty).clone())
    } else {
        (false, syn::parse_quote!(()))
    };

    let output_ty = extract_result_ok_type(&func.sig.output)?;
    let fn_ident = &func.sig.ident;
    let fn_name = fn_ident.to_string();
    let (op_name, op_span) = match args.name {
        Some((name, span)) => (name, span),
        None => (fn_name.clone(), fn_ident.span()),
    };
    validate_entrypoint_ident(&op_name, op_span)?;

    let upper_name = op_name.to_ascii_uppercase();
    let const_ident = format_ident!("{}", upper_name, span = op_span);
    let reg_ident = format_ident!("{}_REGISTRATION", upper_name, span = op_span);
    let desc_ident = format_ident!("{fn_ident}_descriptor");

    let strassen_path = args
        .crate_path
        .map(|p| quote! { #p })
        .unwrap_or_else(|| quote! { ::strassen });
    let pkg_expr = match args.package {
        Some((pkg, _)) => quote! { #pkg },
        None => quote! {
            match ::core::option_env!("CARGO_PKG_NAME") {
                ::core::option::Option::Some(p) => p,
                ::core::option::Option::None => ::core::module_path!(),
            }
        },
    };

    let ranks = &args.ranks;
    let ranks_slice = quote! { &[ #( #ranks ),* ] };
    let has_needs = args.needs.is_some();

    let hash_fn_ident = format_ident!("__cozy_schema_hash_{fn_ident}");
    let encode_fn_ident = format_ident!("__cozy_encode_input_{fn_ident}");
    let output_sel_fn_ident = format_ident!("__cozy_output_selector_{fn_ident}");

    let enhance_expr = match &args.enhance {
        Some(op_path) => quote! { ::core::option::Option::Some(#op_path.id()) },
        None => quote! { ::core::option::Option::None },
    };

    let call_expr = match (func.sig.asyncness.is_some(), has_input_arg) {
        (true, true) => quote! { #fn_ident(req, input).await? },
        (true, false) => quote! { let _ = input; #fn_ident(req).await? },
        (false, true) => quote! { #fn_ident(req, input)? },
        (false, false) => quote! { let _ = input; #fn_ident(req)? },
    };

    let needs_field_expr = match &args.needs {
        Some(needs_path) => quote! {
            ::core::option::Option::Some({
                fn __cozy_needs(
                    payload: #strassen_path::__private::serde_json::Value,
                ) -> #strassen_path::prelude::Result<#strassen_path::prelude::Needs> {
                    let input: #input_ty = {
                        #[allow(unused_imports)]
                        use #strassen_path::__private::{
                            FallbackInputDecode as _,
                            ModelInputsInputDecode as _,
                            UnitInputDecode as _,
                        };
                        let __probe = #strassen_path::__private::InputDecodeProbe::<#input_ty>(
                            ::core::marker::PhantomData,
                        );
                        (&&&__probe).decode_input(#op_name, payload)?
                    };
                    #needs_path(&input)
                }
                __cozy_needs
            })
        },
        None => quote! { ::core::option::Option::None },
    };

    Ok(quote! {
        #[allow(dead_code)]
        #func

        /// Wire-schema compatibility hash derived from the single generated descriptor
        /// (`#desc_ident().schema_hash`), guaranteeing `Operation`, `OperationRegistration`,
        /// and `OperationDescriptor` can never diverge (`Codex #5423` items 1 & 2).
        #[doc(hidden)]
        #[allow(dead_code, non_snake_case)]
        fn #hash_fn_ident() -> u64 {
            #desc_ident().schema_hash
        }

        /// Wire input encoder supporting `ModelInputs::to_wire_value` (zero caller `serde` dep)
        /// alongside `()` and plain `serde::Serialize` inputs.
        #[doc(hidden)]
        #[allow(dead_code, non_snake_case)]
        fn #encode_fn_ident(
            input: &#input_ty,
        ) -> ::core::result::Result<::std::string::String, ::std::string::String> {
            #[allow(unused_imports)]
            use #strassen_path::__private::{
                FallbackInputEncode as _,
                ModelInputsInputEncode as _,
                UnitInputEncode as _,
            };
            let __probe = #strassen_path::__private::InputEncodeProbe::<#input_ty>(
                ::core::marker::PhantomData,
            );
            (&&&__probe).encode_input(input)
        }

        /// Wire output selector for Engine result documents (`"image"`, `"images"`, `"video"`, etc.).
        #[doc(hidden)]
        #[allow(dead_code, non_snake_case)]
        fn #output_sel_fn_ident() -> ::core::option::Option<&'static str> {
            #[allow(unused_imports)]
            use #strassen_path::__private::{
                ModelInputsOutputSchema as _,
                WireSchemaOutputProbe as _,
            };
            let __out_probe = #strassen_path::__private::OutputSchemaProbe::<#output_ty>(
                ::core::marker::PhantomData,
            );
            (&&__out_probe).output_selector()
        }

        /// Typed operation handle generated by `#[entrypoint]` (`cr-434`, `cr-444`).
        #[allow(dead_code, unreachable_pub)]
        pub const #const_ident: #strassen_path::prelude::Operation<#input_ty, #output_ty> =
            #strassen_path::prelude::Operation::__from_macro(
                #pkg_expr,
                #op_name,
                #hash_fn_ident,
                #encode_fn_ident,
                #output_sel_fn_ident,
            );

        /// Real schema-derived operation descriptor emitted by `#[entrypoint]` (`cr-444` Spec #1).
        ///
        /// Both `#input_ty` and `#output_ty` MUST provide an exact representable wire schema
        /// (`ModelInputs` or `WireSchema`); unrepresentable fallback structs fail at compile time.
        #[allow(dead_code, unreachable_pub)]
        pub fn #desc_ident() -> #strassen_path::prelude::OperationDescriptor {
            #[allow(unused_imports)]
            use #strassen_path::__private::{
                ModelInputsOutputSchema as _,
                ModelInputsPayloadSchema as _,
                WireSchemaOutputProbe as _,
                WireSchemaPayloadProbe as _,
            };
            let __in_probe = #strassen_path::__private::PayloadSchemaProbe::<#input_ty>(
                ::core::marker::PhantomData,
            );
            let __out_probe = #strassen_path::__private::OutputSchemaProbe::<#output_ty>(
                ::core::marker::PhantomData,
            );
            let __input_schema = (&&__in_probe).input_schema();
            let __output_kind = (&&__out_probe).output_kind();
            let __output_schema = (&&__out_probe).output_schema();
            let __output_selector = (&&__out_probe).output_selector();
            let __media_roles = (&&__in_probe).media_roles();
            let __defaults = (&&__in_probe).defaults();
            let __schema_hash = #strassen_path::__private::compute_wire_schema_hash(
                #pkg_expr,
                #op_name,
                &__input_schema,
                __output_kind,
                &__output_schema,
                __output_selector,
                &__media_roles,
                &__defaults,
                #ranks_slice,
            );
            #strassen_path::prelude::OperationDescriptor {
                package: #pkg_expr,
                name: #op_name,
                summary: (&&__in_probe).summary(),
                schema_hash: __schema_hash,
                input_schema: __input_schema,
                output_kind: __output_kind,
                output_schema: __output_schema,
                output_selector: __output_selector,
                media_roles: __media_roles,
                defaults: __defaults,
                ranks: #ranks_slice,
                enhance: #enhance_expr,
                has_needs: #has_needs,
            }
        }

        /// Host-only sealed operation registration emitted by `#[entrypoint]` (`cr-444` Spec #1).
        ///
        /// Invocation requires a crate-sealed [`DispatchToken`] held exclusively by the host
        /// [`OperationRegistry`]; ordinary crates cannot bypass Engine scheduling.
        #[doc(hidden)]
        #[allow(dead_code, unreachable_pub)]
        pub const #reg_ident: #strassen_path::__private::OperationRegistration =
            #strassen_path::__private::OperationRegistration {
                package: #pkg_expr,
                name: #op_name,
                schema_hash_fn: #hash_fn_ident,
                descriptor: #desc_ident,
                invoke: {
                    fn __cozy_invoke<'t, 'a, 'r>(
                        _token: &'t #strassen_path::__private::DispatchToken,
                        req: &'a mut #strassen_path::prelude::Request<'r>,
                        payload: #strassen_path::__private::serde_json::Value,
                    ) -> ::core::pin::Pin<
                        ::std::boxed::Box<
                            dyn ::core::future::Future<
                                Output = #strassen_path::prelude::Result<
                                    #strassen_path::__private::serde_json::Value,
                                >,
                            > + 'a,
                        >,
                    > {
                        let _ = _token;
                        ::std::boxed::Box::pin(async move {
                            let input: #input_ty = {
                                #[allow(unused_imports)]
                                use #strassen_path::__private::{
                                    FallbackInputDecode as _,
                                    ModelInputsInputDecode as _,
                                    UnitInputDecode as _,
                                };
                                let __probe = #strassen_path::__private::InputDecodeProbe::<#input_ty>(
                                    ::core::marker::PhantomData,
                                );
                                (&&&__probe).decode_input(#op_name, payload)?
                            };
                            let output: #output_ty = #call_expr;
                            #strassen_path::__private::serde_json::to_value(output).map_err(|e| {
                                #strassen_path::prelude::AuthorError::ChildSerialization(
                                    e.to_string(),
                                )
                            })
                        })
                    }
                    __cozy_invoke
                },
                decode_input: {
                    fn __cozy_decode_input(
                        payload: #strassen_path::__private::serde_json::Value,
                    ) -> ::core::result::Result<
                        ::std::boxed::Box<
                            dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync,
                        >,
                        #strassen_path::__private::cozy_plugin_spec::SchemaError,
                    > {
                        let input: #input_ty = {
                            #[allow(unused_imports)]
                            use #strassen_path::__private::{
                                FallbackInputDecodeSchema as _,
                                ModelInputsInputDecodeSchema as _,
                                UnitInputDecodeSchema as _,
                            };
                            let __probe =
                                #strassen_path::__private::InputDecodeSchemaProbe::<#input_ty>(
                                    ::core::marker::PhantomData,
                                );
                            (&&&__probe).decode_input_schema(#op_name, payload)?
                        };
                        ::core::result::Result::Ok(::std::boxed::Box::new(input))
                    }
                    __cozy_decode_input
                },
                resolve_staged: {
                    fn __cozy_resolve_staged(
                        input: &mut (dyn ::core::any::Any
                            + ::core::marker::Send
                            + ::core::marker::Sync),
                        staged: &#strassen_path::__private::cozy_plugin_spec::StagedInputs,
                    ) -> ::core::result::Result<
                        (),
                        #strassen_path::__private::cozy_plugin_spec::SchemaError,
                    > {
                        let typed = input.downcast_mut::<#input_ty>().ok_or_else(|| {
                            #strassen_path::__private::cozy_plugin_spec::SchemaError::InvalidType {
                                field: #op_name.into(),
                                message: "decoded input type mismatch during staged resolution"
                                    .into(),
                            }
                        })?;
                        #[allow(unused_imports)]
                        use #strassen_path::__private::{
                            FallbackResolveStaged as _,
                            ModelInputsResolveStaged as _,
                        };
                        let __probe =
                            #strassen_path::__private::InputResolveStagedProbe::<#input_ty>(
                                ::core::marker::PhantomData,
                            );
                        (&&__probe).resolve_staged_input(typed, staged)
                    }
                    __cozy_resolve_staged
                },
                invoke_typed: {
                    fn __cozy_invoke_typed<'t, 'a, 'r>(
                        _token: &'t #strassen_path::__private::DispatchToken,
                        req: &'a mut #strassen_path::prelude::Request<'r>,
                        boxed: ::std::boxed::Box<
                            dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync,
                        >,
                    ) -> ::core::pin::Pin<
                        ::std::boxed::Box<
                            dyn ::core::future::Future<
                                Output = #strassen_path::prelude::Result<
                                    #strassen_path::__private::serde_json::Value,
                                >,
                            > + 'a,
                        >,
                    > {
                        let _ = _token;
                        ::std::boxed::Box::pin(async move {
                            let input: #input_ty = *boxed.downcast::<#input_ty>().map_err(|_| {
                                #strassen_path::prelude::AuthorError::InvalidOp {
                                    op: #op_name.into(),
                                    detail: "decoded input type mismatch during typed dispatch"
                                        .into(),
                                }
                            })?;
                            let output: #output_ty = #call_expr;
                            #strassen_path::__private::serde_json::to_value(output).map_err(|e| {
                                #strassen_path::prelude::AuthorError::ChildSerialization(
                                    e.to_string(),
                                )
                            })
                        })
                    }
                    __cozy_invoke_typed
                },
                needs: #needs_field_expr,
                ranks: #ranks_slice,
                enhance: #enhance_expr,
            };
    })
}

fn extract_result_ok_type(ret: &ReturnType) -> syn::Result<Type> {
    let ReturnType::Type(_, ty) = ret else {
        return Err(syn::Error::new(
            ret.span(),
            "#[entrypoint] must return `Result<O>`",
        ));
    };
    if let Type::Path(tp) = ty.as_ref()
        && let Some(seg) = tp.path.segments.last()
        && let PathArguments::AngleBracketed(ab) = &seg.arguments
        && let Some(GenericArgument::Type(ok_ty)) = ab.args.first()
    {
        return Ok(ok_ty.clone());
    }
    Err(syn::Error::new(
        ty.span(),
        "#[entrypoint] return type must be `Result<O>` (e.g. `Result<Image>`)",
    ))
}
