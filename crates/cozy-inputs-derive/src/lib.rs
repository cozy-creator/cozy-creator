//! Proc-macro derive crate for `#[derive(ModelInputs)]` (`cr-402`).
//!
//! Generates strict wire deserialization (rejecting unknown fields and refusing retired fields
//! with explicit reasons), static `InputFieldSpec` metadata, range/choice/max-item validation,
//! staged media resolution, and an exhaustive `#[must_use]` `<Name>Fields` struct for
//! `into_fields()` so declared-but-unwired inputs fail to compile.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod attrs;
mod codegen;
mod entrypoint;
mod types;

use proc_macro::TokenStream;
use syn::{DeriveInput, ItemFn, parse_macro_input};

/// Derive `cozy_plugin_spec::ModelInputs` and `cozy_plugin_spec::FlattenInputs` for a model's
/// typed input struct, alongside a `#[must_use]` `<Name>Fields` struct for exhaustive consumption.
#[proc_macro_derive(ModelInputs, attributes(cozy))]
pub fn derive_model_inputs(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match codegen::expand_model_inputs(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Declare a typed Strassen package entrypoint (`cr-434` §1 & §3, `cr-444` Spec #1,
/// `API-REVISION.md` A8/A14/A18), generating `pub const <NAME>: Operation<I, O>`,
/// `<name>_descriptor()`, and the host-sealed `<NAME>_REGISTRATION` (with NO public direct invoke).
#[proc_macro_attribute]
pub fn entrypoint(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = match entrypoint::EntrypointArgs::parse(attr) {
        Ok(a) => a,
        Err(err) => return err.to_compile_error().into(),
    };
    let func = parse_macro_input!(item as ItemFn);
    match entrypoint::expand_entrypoint(args, func) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}
