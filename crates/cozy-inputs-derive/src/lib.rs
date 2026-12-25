//! Proc-macro derive crate for `#[derive(ModelInputs)]` (`cr-402`).
//!
//! Generates strict wire deserialization (rejecting unknown fields and refusing retired fields
//! with explicit reasons), static `InputFieldSpec` metadata, range/choice/max-item validation,
//! staged media resolution, and an exhaustive `#[must_use]` `<Name>Fields` struct for
//! `into_fields()` so declared-but-unwired inputs fail to compile.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod attrs;
mod bindings;
mod choice;
mod codegen;
mod entrypoint;
mod types;
mod wire_schema;

use proc_macro::TokenStream;
use syn::{DeriveInput, ItemFn, parse_macro_input};

/// Derive `cozy_plugin_spec::ModelInputs` and `cozy_plugin_spec::FlattenInputs` for a model's
/// typed input struct, alongside a `#[must_use]` `<Name>Fields` struct for exhaustive consumption.
#[proc_macro_derive(ModelInputs, attributes(cozy))]
pub fn derive_model_inputs(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match codegen::expand_model_inputs(input, false) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Facade alias of `#[derive(ModelInputs)]` re-exported from `strassen::prelude::ModelInputs`.
///
/// Defaults its runtime path to `::strassen::__private::cozy_plugin_spec` so external model/workflow
/// packages depending ONLY on `strassen` compile with zero extra `cozy_plugin_spec` or `serde` deps.
#[proc_macro_derive(StrassenModelInputs, attributes(cozy))]
pub fn derive_strassen_model_inputs(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match codegen::expand_model_inputs(input, true) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Derive `cozy_plugin_spec::ModelChoice`, `InputFieldSchema`, and canonical wire
/// `Serialize`/`Deserialize` for a unit Rust enum used on `#[cozy(choice)]` `ModelInputs` fields
/// (`xs-292`).
#[proc_macro_derive(ModelChoice, attributes(cozy))]
pub fn derive_model_choice(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match choice::expand_model_choice(input, false) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Facade alias of `#[derive(ModelChoice)]` re-exported from `strassen::prelude::ModelChoice`.
#[proc_macro_derive(StrassenModelChoice, attributes(cozy))]
pub fn derive_strassen_model_choice(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match choice::expand_model_choice(input, true) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Derive `strassen::prelude::Bindings` (and `StateBindings` when all fields are owned) for a
/// named or tuple record (`API-REVISION` A5 & A6).
#[proc_macro_derive(Bindings, attributes(bindings))]
pub fn derive_bindings(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match bindings::expand_bindings(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Derive exact field-level [`strassen::author::registry::WireSchema`] for structured record
/// inputs/outputs used in `#[entrypoint]` signatures (invariant under Rust struct renames).
/// A field may use a symmetric serde rename. For asymmetric keys, flattening,
/// omission, or other custom serialization, describe the wire format explicitly.
#[proc_macro_derive(WireSchema, attributes(wire))]
pub fn derive_wire_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match wire_schema::expand_wire_schema(input) {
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
