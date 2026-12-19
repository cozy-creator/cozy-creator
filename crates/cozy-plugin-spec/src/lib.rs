//! GPU-free model plugin specification, typed input/output contracts, and canonical
//! `cozy.package/1` manifest emitter for Cozy Strassen (`cr-402`).
//!
//! Every model crate declares its input schema once with `#[derive(ModelInputs)]`, its
//! output via [`ModelOutput`], and its static metadata via [`ModelSpec`]. Downstream crates
//! (`api`, `cli`, `calcifer`, `engine`, and codegen) depend only on this lightweight metadata
//! layer without pulling in any GPU, runtime, or networking crates.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod error;
mod output;
mod spec;
mod traits;
mod types;

#[cfg(test)]
extern crate self as cozy_plugin_spec;

pub use cozy_inputs_derive::ModelInputs;

pub use crate::error::SchemaError;
pub use crate::output::{
    AudioArtifact, ImageArtifact, ModelOutput, OutputArtifact, OutputKind, TextArtifact,
    VideoArtifact,
};
pub use crate::spec::{
    CanvasPolicy, DEFAULT_COZY_REQ, DefaultValue, EntrypointSpec, FieldConstraint, FieldType,
    InputFieldSpec, ModelSpec, NativeRewriterSpec, PACKAGE_FORMAT, PromptingSpec, RetiredFieldSpec,
    RuntimeKind, SlotKind, SlotSpec, entrypoint_spec,
};
pub use crate::traits::{__private, FlattenInputs, ModelInputs};
pub use crate::types::{
    AspectRatio, CanvasInput, ImageFormat, MediaKind, PromptInput, PromptReference,
    ResolvedStagedMedia, StagedInputs, StagedMedia,
};
