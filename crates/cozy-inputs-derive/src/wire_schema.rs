//! Proc-macro derive `#[derive(WireSchema)]` generating exact field-level wire schema JSON
//! without baking in the Rust struct name (`Codex #5423` item 1).
//!
//! Renaming a Rust struct while preserving its wire field names and types keeps the exact same
//! wire schema and `schema_hash`; adding, removing, or changing any field type or bound mutates
//! both the descriptor and `schema_hash`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::ext::IdentExt;
use syn::{Data, DeriveInput, Fields, LitStr, Path};

pub(crate) fn expand_wire_schema(input: DeriveInput) -> syn::Result<TokenStream> {
    let mut crate_path: Option<Path> = None;
    for attr in &input.attrs {
        if attr.path().is_ident("serde") {
            attr.parse_nested_meta(|meta| {
                // These options have no effect on JSON object keys.
                if meta.path.is_ident("crate") || meta.path.is_ident("rename") || meta.path.is_ident("bound") {
                    meta.value()?.parse::<LitStr>()?;
                    return Ok(());
                }
                Err(meta.error("WireSchema cannot represent this container option. Use explicit field names or implement WireSchema for this record."))
            })?;
        }
        if attr.path().is_ident("wire") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    let value = meta.value()?;
                    crate_path = Some(value.parse::<Path>()?);
                    Ok(())
                } else {
                    Err(meta.error("unsupported #[wire(...)] option; expected `crate = path`"))
                }
            })?;
        }
    }
    let strassen_path = crate_path
        .map(|p| quote! { #p })
        .unwrap_or_else(|| quote! { ::strassen });

    let ident = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(WireSchema)] only supports named-field structs",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "#[derive(WireSchema)] requires named struct fields",
        ));
    };

    let mut field_entries = Vec::new();
    let mut names = std::collections::BTreeSet::new();
    for field in &fields.named {
        let ident = field.ident.as_ref().expect("named field");
        let mut name = ident.unraw().to_string();
        for attr in &field.attrs {
            if attr.path().is_ident("serde") {
                attr.parse_nested_meta(|meta| {
                    if meta.path.is_ident("rename") && meta.input.peek(syn::Token![=]) {
                        name = meta.value()?.parse::<LitStr>()?.value();
                        return Ok(());
                    }
                    Err(meta.error("WireSchema supports only a single symmetric serde rename. Implement WireSchema for other field encodings."))
                })?;
            }
        }
        if !names.insert(name.clone()) {
            return Err(syn::Error::new_spanned(
                ident,
                format!("duplicate serialized field {name:?}"),
            ));
        }
        let ty = &field.ty;
        field_entries.push(quote! {
            #strassen_path::__private::serde_json::json!({
                "name": #name,
                "schema": <#ty as #strassen_path::author::registry::WireSchema>::wire_schema_json(),
            })
        });
    }

    Ok(quote! {
        impl #impl_generics #strassen_path::author::registry::WireSchema for #ident #ty_generics #where_clause {
            fn wire_schema_json() -> #strassen_path::__private::serde_json::Value {
                #strassen_path::__private::serde_json::json!({
                    "kind": "record",
                    "fields": [ #( #field_entries ),* ],
                })
            }
        }
    })
}
