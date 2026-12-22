//! Proc-macro derive `#[derive(WireSchema)]` generating exact field-level wire schema JSON
//! without baking in the Rust struct name (`Codex #5423` item 1).
//!
//! Renaming a Rust struct while preserving its wire field names and types keeps the exact same
//! wire schema and `schema_hash`; adding, removing, or changing any field type or bound mutates
//! both the descriptor and `schema_hash`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Fields, Path};

pub(crate) fn expand_wire_schema(input: DeriveInput) -> syn::Result<TokenStream> {
    let mut crate_path: Option<Path> = None;
    for attr in &input.attrs {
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

    let field_entries = fields.named.iter().map(|f| {
        let field_name = f
            .ident
            .as_ref()
            .expect("named field has ident")
            .to_string();
        let field_ty = &f.ty;
        quote! {
            #strassen_path::__private::serde_json::json!({
                "name": #field_name,
                "schema": <#field_ty as #strassen_path::author::registry::WireSchema>::wire_schema_json(),
            })
        }
    });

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
