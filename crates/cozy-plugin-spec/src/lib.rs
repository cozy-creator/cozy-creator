//! GPU-free model plugin specification, typed input/output contracts, and canonical
//! `cozy.package/1` manifest emitter for Cozy Strassen (`cr-402`).
//!
//! Every model crate declares its input schema once with `#[derive(ModelInputs)]`, its
//! output via [`ModelOutput`], and its static metadata via [`ModelSpec`]. Downstream crates
//! (`api`, `cli`, `calcifer`, `engine`, and codegen) depend only on this lightweight metadata
//! layer without pulling in any GPU, runtime, or networking crates.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod assets;
mod error;
pub mod h3_sections;
mod output;
pub mod ph3_upsampler;
mod prompt_form;
mod spec;
mod traits;
mod types;

#[cfg(test)]
extern crate self as cozy_plugin_spec;

pub use cozy_inputs_derive::{ModelChoice, ModelInputs};

pub use crate::assets::{
    AssetEntry, AssetError, MEDIA_TYPE_JSON, MEDIA_TYPE_TEXT, PackageAssetBundle, json_asset,
    text_asset,
};
pub use crate::error::{LlmUnavailable, SchemaError};
pub use crate::output::{
    AudioArtifact, ImageArtifact, ModelOutput, OutputArtifact, OutputKind, TextArtifact,
    VideoArtifact,
};
pub use crate::prompt_form::{PromptBody, PromptForm, PromptFormKind};
pub use crate::spec::{
    AcceleratorBackend, BACKENDS_ALL, BACKENDS_CPU, BACKENDS_CUDA, BACKENDS_CUDA_CPU,
    BACKENDS_CUDA_METAL, BACKENDS_METAL, BACKENDS_METAL_CPU, BACKENDS_NONE, CallSpec, CanvasPolicy,
    ChoiceOptionSpec, ConcurrencyMode, DEFAULT_COZY_REQ, DefaultValue, EntrypointCapabilities,
    EntrypointCapabilityOverrides, EntrypointSpec, EstimateSpec, FieldConstraint, FieldType,
    FieldWire, GoesOnSpec, InputFieldSpec, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec,
    NativeSystemPrompt, NativeUserFormat, PACKAGE_FORMAT, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind,
    SlotSpec, ToolDeclSpec, ToolRole, WeightsOutputSpec, entrypoint_spec,
};
pub use crate::traits::{
    __private, FlattenInputs, InputFieldSchema, ModelChoice, ModelInputs, RuntimeFieldSpec,
};
pub use crate::types::{
    AspectRatio, CanvasInput, CharacterSheet, EditFrame, ImageFormat, MediaKind, PromptInput, PromptReference,
    ResolvedStagedMedia, StagedInputs, StagedMedia, with_deferred_unstageable_media,
};
