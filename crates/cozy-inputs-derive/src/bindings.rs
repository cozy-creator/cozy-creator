//! `#[derive(Bindings)]` proc-macro generating sealed `Bindings<'r>` (and automatic
//! `StateBindings<'r>` via type-level `OwnershipKind`, plus `Conditioning<'r>`) and the companion
//! `<Name>Values<'g>` recording-local struct (`API-REVISION` A5 & A6).

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{
    Data, DeriveInput, Fields, GenericArgument, GenericParam, Index, Lifetime, Path, PathArguments,
    Type,
};

pub(crate) fn expand_bindings(input: DeriveInput) -> syn::Result<TokenStream> {
    let strassen_path = parse_crate_attr(&input)?
        .map(|p| quote! { #p })
        .unwrap_or_else(|| quote! { ::strassen });

    if input.generics.type_params().next().is_some()
        || input.generics.const_params().next().is_some()
    {
        return Err(syn::Error::new(
            input.generics.span(),
            "#[derive(Bindings)] does not support type or const generic parameters",
        ));
    }

    let Data::Struct(data_struct) = &input.data else {
        return Err(syn::Error::new(
            input.ident.span(),
            "#[derive(Bindings)] only supports structs",
        ));
    };

    let vis = &input.vis;
    let ident = &input.ident;
    let values_ident = format_ident!("{ident}Values");

    let struct_lifetimes: Vec<Lifetime> = input
        .generics
        .lifetimes()
        .map(|lp| lp.lifetime.clone())
        .collect();

    // Pick `'r` if present, otherwise the last declared lifetime, otherwise mint `'__strassen_r`.
    let (r_lt, extra_r_param) = if let Some(lt) = struct_lifetimes.iter().find(|l| l.ident == "r") {
        (lt.clone(), false)
    } else if let Some(lt) = struct_lifetimes.last() {
        (lt.clone(), false)
    } else {
        (Lifetime::new("'__strassen_r", Span::call_site()), true)
    };

    let mut impl_params: Vec<GenericParam> = input.generics.params.iter().cloned().collect();
    if extra_r_param {
        impl_params.insert(0, syn::parse_quote!(#r_lt));
    }
    let (sealed_impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let impl_generics_tokens = if impl_params.is_empty() {
        quote! {}
    } else {
        quote! { <#(#impl_params),*> }
    };

    let g_lt = Lifetime::new("'__strassen_g", Span::call_site());
    let lt_names: Vec<String> = struct_lifetimes
        .iter()
        .map(|l| l.ident.to_string())
        .collect();

    let mut field_tys: Vec<Type> = Vec::new();
    let mut g_field_tys: Vec<Type> = Vec::new();

    match &data_struct.fields {
        Fields::Named(named) => {
            if named.named.is_empty() {
                return Ok(quote! {
                    impl #sealed_impl_generics #strassen_path::__bindings_private::Sealed for #ident #ty_generics #where_clause {}

                    impl #impl_generics_tokens #strassen_path::author::facade::Bindings<#r_lt> for #ident #ty_generics #where_clause {
                        type Values<#g_lt> = ();
                        type Ownership = #strassen_path::__bindings_private::NotOwned;
                        type Conditioning = #strassen_path::__bindings_private::PlainKind;

                        fn is_owned_binding() -> bool {
                            false
                        }
                        fn binding_shape(&self) -> #strassen_path::__bindings_private::BindingShape {
                            #strassen_path::__bindings_private::BindingShape::Unit
                        }
                        fn values_shape<#g_lt>(_values: &()) -> #strassen_path::__bindings_private::BindingShape {
                            #strassen_path::__bindings_private::BindingShape::Unit
                        }
                        fn contains_guided(&self) -> bool {
                            false
                        }
                        fn collect_inputs(&self, _out: &mut ::std::vec::Vec<#strassen_path::__bindings_private::BoundInput<#r_lt>>) {}
                        fn bind_values<#g_lt>(&self, _ctx: &mut #strassen_path::__bindings_private::BindContext<#g_lt>) {}
                        fn collect_values<#g_lt>(_values: (), _out: &mut ::std::vec::Vec<#strassen_path::author::net::Value<#g_lt>>) {}
                        fn rebuild_from_tensors(
                            &self,
                            _tensors: &[#strassen_path::author::facade::Tensor<#r_lt>],
                            _cursor: &mut usize,
                        ) -> #strassen_path::author::net::AuthorResult<Self> {
                            ::core::result::Result::Ok(Self {})
                        }
                    }
                });
            }
            let mut field_idents = Vec::with_capacity(named.named.len());
            let mut field_vis = Vec::with_capacity(named.named.len());
            for f in &named.named {
                field_idents.push(f.ident.clone().expect("named field"));
                field_vis.push(f.vis.clone());
                field_tys.push(f.ty.clone());
                g_field_tys.push(replace_lifetimes(&f.ty, &lt_names, &g_lt));
            }
            let ownership_ty = fold_ownership_type(&strassen_path, &r_lt, &field_tys);
            let values_def = quote! {
                /// Recording-local view generated by `#[derive(Bindings)]`.
                #[allow(dead_code, unreachable_pub)]
                #vis struct #values_ident<#g_lt> {
                    #(
                        #field_vis #field_idents: <#g_field_tys as #strassen_path::author::facade::Bindings<#g_lt>>::Values<#g_lt>,
                    )*
                }
            };
            Ok(quote! {
                #values_def

                impl #sealed_impl_generics #strassen_path::__bindings_private::Sealed for #ident #ty_generics #where_clause {}

                impl #impl_generics_tokens #strassen_path::author::facade::Bindings<#r_lt> for #ident #ty_generics #where_clause {
                    type Values<#g_lt> = #values_ident<#g_lt>;
                    type Ownership = #ownership_ty;
                    type Conditioning = #strassen_path::__bindings_private::PlainKind;

                    fn is_owned_binding() -> bool {
                        true #(&& <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::is_owned_binding())*
                    }

                    fn binding_shape(&self) -> #strassen_path::__bindings_private::BindingShape {
                        #strassen_path::__bindings_private::BindingShape::Tuple(::std::vec![
                            #(
                                <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::binding_shape(&self.#field_idents),
                            )*
                        ])
                    }

                    fn values_shape<#g_lt>(
                        values: &Self::Values<#g_lt>,
                    ) -> #strassen_path::__bindings_private::BindingShape {
                        #strassen_path::__bindings_private::BindingShape::Tuple(::std::vec![
                            #(
                                <#g_field_tys as #strassen_path::author::facade::Bindings<#g_lt>>::values_shape(&values.#field_idents),
                            )*
                        ])
                    }

                    fn contains_guided(&self) -> bool {
                        false #(|| <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::contains_guided(&self.#field_idents))*
                    }

                    fn collect_inputs(&self, out: &mut ::std::vec::Vec<#strassen_path::__bindings_private::BoundInput<#r_lt>>) {
                        #(
                            <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::collect_inputs(&self.#field_idents, out);
                        )*
                    }

                    fn bind_values<#g_lt>(
                        &self,
                        ctx: &mut #strassen_path::__bindings_private::BindContext<#g_lt>,
                    ) -> Self::Values<#g_lt> {
                        #values_ident {
                            #(
                                #field_idents: <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::bind_values(&self.#field_idents, ctx),
                            )*
                        }
                    }

                    fn collect_values<#g_lt>(
                        values: Self::Values<#g_lt>,
                        out: &mut ::std::vec::Vec<#strassen_path::author::net::Value<#g_lt>>,
                    ) {
                        #(
                            <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::collect_values(values.#field_idents, out);
                        )*
                    }

                    fn rebuild_from_tensors(
                        &self,
                        tensors: &[#strassen_path::author::facade::Tensor<#r_lt>],
                        cursor: &mut usize,
                    ) -> #strassen_path::author::net::AuthorResult<Self> {
                        ::core::result::Result::Ok(Self {
                            #(
                                #field_idents: <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::rebuild_from_tensors(&self.#field_idents, tensors, cursor)?,
                            )*
                        })
                    }
                }
            })
        }
        Fields::Unnamed(unnamed) => {
            if unnamed.unnamed.is_empty() {
                return Ok(quote! {
                    impl #sealed_impl_generics #strassen_path::__bindings_private::Sealed for #ident #ty_generics #where_clause {}

                    impl #impl_generics_tokens #strassen_path::author::facade::Bindings<#r_lt> for #ident #ty_generics #where_clause {
                        type Values<#g_lt> = ();
                        type Ownership = #strassen_path::__bindings_private::NotOwned;
                        type Conditioning = #strassen_path::__bindings_private::PlainKind;

                        fn is_owned_binding() -> bool {
                            false
                        }
                        fn binding_shape(&self) -> #strassen_path::__bindings_private::BindingShape {
                            #strassen_path::__bindings_private::BindingShape::Unit
                        }
                        fn values_shape<#g_lt>(_values: &()) -> #strassen_path::__bindings_private::BindingShape {
                            #strassen_path::__bindings_private::BindingShape::Unit
                        }
                        fn contains_guided(&self) -> bool {
                            false
                        }
                        fn collect_inputs(&self, _out: &mut ::std::vec::Vec<#strassen_path::__bindings_private::BoundInput<#r_lt>>) {}
                        fn bind_values<#g_lt>(&self, _ctx: &mut #strassen_path::__bindings_private::BindContext<#g_lt>) {}
                        fn collect_values<#g_lt>(_values: (), _out: &mut ::std::vec::Vec<#strassen_path::author::net::Value<#g_lt>>) {}
                        fn rebuild_from_tensors(
                            &self,
                            _tensors: &[#strassen_path::author::facade::Tensor<#r_lt>],
                            _cursor: &mut usize,
                        ) -> #strassen_path::author::net::AuthorResult<Self> {
                            ::core::result::Result::Ok(Self())
                        }
                    }
                });
            }
            let mut field_indices = Vec::with_capacity(unnamed.unnamed.len());
            let mut field_vis = Vec::with_capacity(unnamed.unnamed.len());
            for (idx, f) in unnamed.unnamed.iter().enumerate() {
                field_indices.push(Index::from(idx));
                field_vis.push(f.vis.clone());
                field_tys.push(f.ty.clone());
                g_field_tys.push(replace_lifetimes(&f.ty, &lt_names, &g_lt));
            }
            let ownership_ty = fold_ownership_type(&strassen_path, &r_lt, &field_tys);
            let values_def = quote! {
                /// Recording-local view generated by `#[derive(Bindings)]`.
                #[allow(dead_code, unreachable_pub)]
                #vis struct #values_ident<#g_lt>(
                    #(
                        #field_vis <#g_field_tys as #strassen_path::author::facade::Bindings<#g_lt>>::Values<#g_lt>,
                    )*
                );
            };
            Ok(quote! {
                #values_def

                impl #sealed_impl_generics #strassen_path::__bindings_private::Sealed for #ident #ty_generics #where_clause {}

                impl #impl_generics_tokens #strassen_path::author::facade::Bindings<#r_lt> for #ident #ty_generics #where_clause {
                    type Values<#g_lt> = #values_ident<#g_lt>;
                    type Ownership = #ownership_ty;
                    type Conditioning = #strassen_path::__bindings_private::PlainKind;

                    fn is_owned_binding() -> bool {
                        true #(&& <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::is_owned_binding())*
                    }

                    fn binding_shape(&self) -> #strassen_path::__bindings_private::BindingShape {
                        #strassen_path::__bindings_private::BindingShape::Tuple(::std::vec![
                            #(
                                <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::binding_shape(&self.#field_indices),
                            )*
                        ])
                    }

                    fn values_shape<#g_lt>(
                        values: &Self::Values<#g_lt>,
                    ) -> #strassen_path::__bindings_private::BindingShape {
                        #strassen_path::__bindings_private::BindingShape::Tuple(::std::vec![
                            #(
                                <#g_field_tys as #strassen_path::author::facade::Bindings<#g_lt>>::values_shape(&values.#field_indices),
                            )*
                        ])
                    }

                    fn contains_guided(&self) -> bool {
                        false #(|| <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::contains_guided(&self.#field_indices))*
                    }

                    fn collect_inputs(&self, out: &mut ::std::vec::Vec<#strassen_path::__bindings_private::BoundInput<#r_lt>>) {
                        #(
                            <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::collect_inputs(&self.#field_indices, out);
                        )*
                    }

                    fn bind_values<#g_lt>(
                        &self,
                        ctx: &mut #strassen_path::__bindings_private::BindContext<#g_lt>,
                    ) -> Self::Values<#g_lt> {
                        #values_ident(
                            #(
                                <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::bind_values(&self.#field_indices, ctx),
                            )*
                        )
                    }

                    fn collect_values<#g_lt>(
                        values: Self::Values<#g_lt>,
                        out: &mut ::std::vec::Vec<#strassen_path::author::net::Value<#g_lt>>,
                    ) {
                        #(
                            <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::collect_values(values.#field_indices, out);
                        )*
                    }

                    fn rebuild_from_tensors(
                        &self,
                        tensors: &[#strassen_path::author::facade::Tensor<#r_lt>],
                        cursor: &mut usize,
                    ) -> #strassen_path::author::net::AuthorResult<Self> {
                        ::core::result::Result::Ok(Self(
                            #(
                                <#field_tys as #strassen_path::author::facade::Bindings<#r_lt>>::rebuild_from_tensors(&self.#field_indices, tensors, cursor)?,
                            )*
                        ))
                    }
                }
            })
        }
        Fields::Unit => Ok(quote! {
            impl #sealed_impl_generics #strassen_path::__bindings_private::Sealed for #ident #ty_generics #where_clause {}

            impl #impl_generics_tokens #strassen_path::author::facade::Bindings<#r_lt> for #ident #ty_generics #where_clause {
                type Values<#g_lt> = ();
                type Ownership = #strassen_path::__bindings_private::NotOwned;
                type Conditioning = #strassen_path::__bindings_private::PlainKind;

                fn is_owned_binding() -> bool {
                    false
                }
                fn collect_inputs(&self, _out: &mut ::std::vec::Vec<#strassen_path::__bindings_private::BoundInput<#r_lt>>) {}
                fn bind_values<#g_lt>(&self, _ctx: &mut #strassen_path::__bindings_private::BindContext<#g_lt>) {}
                fn collect_values<#g_lt>(_values: (), _out: &mut ::std::vec::Vec<#strassen_path::author::net::Value<#g_lt>>) {}
                fn rebuild_from_tensors(
                    &self,
                    _tensors: &[#strassen_path::author::facade::Tensor<#r_lt>],
                    _cursor: &mut usize,
                ) -> #strassen_path::author::net::AuthorResult<Self> {
                    ::core::result::Result::Ok(Self)
                }
            }
        }),
    }
}

fn fold_ownership_type(
    strassen_path: &TokenStream,
    r_lt: &Lifetime,
    field_tys: &[Type],
) -> TokenStream {
    if field_tys.is_empty() {
        return quote! { #strassen_path::__bindings_private::NotOwned };
    }
    let mut acc = quote! { #strassen_path::__bindings_private::Owned };
    for ty in field_tys {
        acc = quote! {
            <#acc as #strassen_path::__bindings_private::OwnershipKind>::And<
                <#ty as #strassen_path::author::facade::Bindings<#r_lt>>::Ownership
            >
        };
    }
    acc
}

fn parse_crate_attr(input: &DeriveInput) -> syn::Result<Option<Path>> {
    let mut path = None;
    for attr in &input.attrs {
        if !attr.path().is_ident("bindings") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("crate") {
                path = Some(meta.value()?.parse::<Path>()?);
                Ok(())
            } else {
                Err(meta.error("unsupported #[bindings(...)] option; expected `crate = ...`"))
            }
        })?;
    }
    Ok(path)
}

fn replace_lifetimes(ty: &Type, targets: &[String], replacement: &Lifetime) -> Type {
    let mut ty = ty.clone();
    rewrite_type(&mut ty, targets, replacement);
    ty
}

fn rewrite_type(ty: &mut Type, targets: &[String], replacement: &Lifetime) {
    match ty {
        Type::Reference(tr) => {
            if let Some(lt) = &mut tr.lifetime
                && targets.iter().any(|t| lt.ident == t)
            {
                *lt = replacement.clone();
            }
            rewrite_type(&mut tr.elem, targets, replacement);
        }
        Type::Path(tp) => {
            for seg in &mut tp.path.segments {
                if let PathArguments::AngleBracketed(ab) = &mut seg.arguments {
                    for arg in &mut ab.args {
                        match arg {
                            GenericArgument::Lifetime(lt) => {
                                if targets.iter().any(|t| lt.ident == t) {
                                    *lt = replacement.clone();
                                }
                            }
                            GenericArgument::Type(inner) => {
                                rewrite_type(inner, targets, replacement);
                            }
                            GenericArgument::AssocType(at) => {
                                rewrite_type(&mut at.ty, targets, replacement);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Type::Tuple(tt) => {
            for elem in &mut tt.elems {
                rewrite_type(elem, targets, replacement);
            }
        }
        Type::Slice(ts) => rewrite_type(&mut ts.elem, targets, replacement),
        Type::Array(ta) => rewrite_type(&mut ta.elem, targets, replacement),
        Type::Paren(tp) => rewrite_type(&mut tp.elem, targets, replacement),
        Type::Group(tg) => rewrite_type(&mut tg.elem, targets, replacement),
        _ => {}
    }
}
