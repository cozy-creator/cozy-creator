use std::collections::HashSet;

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::parse::ParseStream;
use syn::spanned::Spanned;
use syn::{Attribute, Data, DeriveInput, Fields, Ident, LitStr, Token};

use crate::attrs::to_snake_case;

struct EnumArgs {
    crate_path: Option<syn::Path>,
}

struct VariantArgs {
    rename: Option<(String, Span)>,
    label: Option<String>,
    description: Option<String>,
}

fn parse_enum_args(attrs: &[Attribute]) -> syn::Result<EnumArgs> {
    let mut out = EnumArgs { crate_path: None };

    for attr in attrs {
        if !attr.path().is_ident("cozy") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "crate" => {
                        if out.crate_path.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `crate` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        out.crate_path = Some(lit.parse()?);
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!("unknown #[cozy(...)] enum attribute `{other}`"),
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
                return Err(input.error("expected `,` between #[cozy(...)] enum arguments"));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

fn parse_variant_args(attrs: &[Attribute]) -> syn::Result<VariantArgs> {
    let mut out = VariantArgs {
        rename: None,
        label: None,
        description: None,
    };

    for attr in attrs {
        if !attr.path().is_ident("cozy") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "rename" => {
                        if out.rename.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `rename` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        let value = lit.value();
                        if value.trim().is_empty() {
                            return Err(syn::Error::new(
                                lit.span(),
                                "`rename` wire string must not be empty",
                            ));
                        }
                        out.rename = Some((value, lit.span()));
                    }
                    "label" => {
                        if out.label.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `label` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        out.label = Some(lit.value());
                    }
                    "description" => {
                        if out.description.is_some() {
                            return Err(syn::Error::new(
                                key.span(),
                                "duplicate `description` in #[cozy(...)]",
                            ));
                        }
                        input.parse::<Token![=]>()?;
                        let lit: LitStr = input.parse()?;
                        out.description = Some(lit.value());
                    }
                    other => {
                        return Err(syn::Error::new(
                            key.span(),
                            format!(
                                "unknown #[cozy(...)] variant attribute `{other}`; expected `rename`, `label`, or `description`"
                            ),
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
                return Err(input.error("expected `,` between #[cozy(...)] variant arguments"));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

pub(crate) fn expand_model_choice(
    input: DeriveInput,
    default_via_strassen: bool,
) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new(
            input.generics.span(),
            "#[derive(ModelChoice)] does not support generic parameters",
        ));
    }

    let enum_args = parse_enum_args(&input.attrs)?;

    let Data::Enum(data_enum) = &input.data else {
        return Err(syn::Error::new(
            input.ident.span(),
            "#[derive(ModelChoice)] can only be derived on unit enums",
        ));
    };
    if data_enum.variants.is_empty() {
        return Err(syn::Error::new(
            input.ident.span(),
            "#[derive(ModelChoice)] requires an enum with at least one variant",
        ));
    }

    let mut variant_idents = Vec::with_capacity(data_enum.variants.len());
    let mut wire_strs = Vec::with_capacity(data_enum.variants.len());
    let mut option_meta_entries = Vec::new();
    let mut default_wire: Option<String> = None;
    let mut seen_wires = HashSet::with_capacity(data_enum.variants.len());

    let custom_crate_path = enum_args.crate_path.is_some();
    let crate_path = enum_args
        .crate_path
        .map(|p| quote! { #p })
        .unwrap_or_else(|| {
            if default_via_strassen {
                quote! { ::strassen::__private::cozy_plugin_spec }
            } else {
                quote! { ::cozy_plugin_spec }
            }
        });

    for variant in &data_enum.variants {
        if !matches!(variant.fields, Fields::Unit) {
            return Err(syn::Error::new(
                variant.span(),
                "#[derive(ModelChoice)] only supports unit enum variants",
            ));
        }

        let v_args = parse_variant_args(&variant.attrs)?;
        let raw_ident = variant.ident.to_string();
        let stripped = raw_ident.strip_prefix("r#").unwrap_or(&raw_ident);
        let (wire, wire_span) = match v_args.rename {
            Some((renamed, span)) => (renamed, span),
            None => (to_snake_case(stripped), variant.ident.span()),
        };

        if !seen_wires.insert(wire.clone()) {
            return Err(syn::Error::new(
                wire_span,
                format!("duplicate ModelChoice wire value {wire:?}"),
            ));
        }

        for attr in &variant.attrs {
            if !attr.path().is_ident("default") {
                continue;
            }
            if !matches!(attr.meta, syn::Meta::Path(_)) {
                return Err(syn::Error::new(
                    attr.span(),
                    "`#[default]` in #[derive(ModelChoice)] takes no arguments",
                ));
            }
            if default_wire.is_some() {
                return Err(syn::Error::new(
                    attr.span(),
                    "duplicate `#[default]` attribute in #[derive(ModelChoice)]",
                ));
            }
            default_wire = Some(wire.clone());
        }

        if v_args.label.is_some() || v_args.description.is_some() {
            let label_tok = match &v_args.label {
                Some(l) => quote! { ::core::option::Option::Some(#l) },
                None => quote! { ::core::option::Option::None },
            };
            let desc_tok = match &v_args.description {
                Some(d) => quote! { ::core::option::Option::Some(#d) },
                None => quote! { ::core::option::Option::None },
            };
            option_meta_entries.push(quote! {
                #crate_path::ChoiceOptionSpec {
                    value: #wire,
                    label: #label_tok,
                    description: #desc_tok,
                }
            });
        }

        variant_idents.push(variant.ident.clone());
        wire_strs.push(wire);
    }

    let ident = &input.ident;
    let vis = &input.vis;
    let raw_enum_ident = ident.to_string();
    let enum_wire_label =
        to_snake_case(raw_enum_ident.strip_prefix("r#").unwrap_or(&raw_enum_ident));
    let default_wire_tok = match default_wire {
        Some(s) => quote! { ::core::option::Option::Some(#s) },
        None => quote! { ::core::option::Option::None },
    };

    let wire_schema_impl = if default_via_strassen && !custom_crate_path {
        quote! {
            impl ::strassen::author::registry::WireSchema for #ident {
                fn wire_schema_json() -> ::strassen::__private::serde_json::Value {
                    ::strassen::__private::serde_json::json!({
                        "literal": <Self as #crate_path::ModelChoice>::CHOICES,
                    })
                }

                fn wire_output_kind() -> ::strassen::author::registry::OperationOutputKind {
                    ::strassen::author::registry::OperationOutputKind::Json
                }
            }
        }
    } else {
        quote! {}
    };

    Ok(quote! {
        impl #ident {
            /// Canonical wire string representation of this choice variant.
            #[allow(dead_code)]
            #vis const fn as_wire_str(self) -> &'static str {
                match self {
                    #( Self::#variant_idents => #wire_strs, )*
                }
            }
        }

        impl #crate_path::ModelChoice for #ident {
            const CHOICES: &'static [&'static str] = &[ #( #wire_strs ),* ];
            const DEFAULT_WIRE: ::core::option::Option<&'static str> = #default_wire_tok;
            const OPTION_META: &'static [#crate_path::ChoiceOptionSpec] = &[
                #( #option_meta_entries ),*
            ];

            #[inline]
            fn as_wire_str(self) -> &'static str {
                Self::as_wire_str(self)
            }

            fn from_wire_str(
                field: &str,
                raw: &str,
            ) -> ::core::result::Result<Self, #crate_path::SchemaError> {
                match raw {
                    #( #wire_strs => ::core::result::Result::Ok(Self::#variant_idents), )*
                    _ => ::core::result::Result::Err(#crate_path::SchemaError::InvalidChoiceStr {
                        field: ::std::string::String::from(field),
                        value: ::std::string::String::from(raw),
                        choices: Self::CHOICES,
                    }),
                }
            }
        }

        impl #crate_path::InputFieldSchema for #ident {
            const IS_MODEL_CHOICE: bool = true;

            fn field_type_json() -> #crate_path::__private::serde_json::Value {
                #crate_path::__private::serde_json::json!({
                    "literal": <Self as #crate_path::ModelChoice>::CHOICES,
                })
            }

            fn parse_wire_field(
                field: &str,
                value: #crate_path::__private::serde_json::Value,
            ) -> ::core::result::Result<Self, #crate_path::SchemaError> {
                #crate_path::__private::parse_model_choice::<Self>(field, value)
            }
        }

        impl #crate_path::__private::serde::Serialize for #ident {
            fn serialize<__S>(
                &self,
                serializer: __S,
            ) -> ::core::result::Result<__S::Ok, __S::Error>
            where
                __S: #crate_path::__private::serde::Serializer,
            {
                serializer.serialize_str(Self::as_wire_str(*self))
            }
        }

        impl<'de> #crate_path::__private::serde::Deserialize<'de> for #ident {
            fn deserialize<__D>(deserializer: __D) -> ::core::result::Result<Self, __D::Error>
            where
                __D: #crate_path::__private::serde::Deserializer<'de>,
            {
                struct __ChoiceVisitor;

                impl<'__de> #crate_path::__private::serde::de::Visitor<'__de> for __ChoiceVisitor {
                    type Value = #ident;

                    fn expecting(
                        &self,
                        formatter: &mut ::core::fmt::Formatter<'_>,
                    ) -> ::core::fmt::Result {
                        ::core::fmt::Formatter::write_str(formatter, "a valid choice string")
                    }

                    fn visit_str<__E>(self, value: &str) -> ::core::result::Result<Self::Value, __E>
                    where
                        __E: #crate_path::__private::serde::de::Error,
                    {
                        <#ident as #crate_path::ModelChoice>::from_wire_str(#enum_wire_label, value)
                            .map_err(__E::custom)
                    }
                }

                deserializer.deserialize_str(__ChoiceVisitor)
            }
        }

        #wire_schema_impl
    })
}
