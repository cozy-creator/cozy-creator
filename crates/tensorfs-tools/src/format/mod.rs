//! The `cozytensors` format and its CPU reference decoder, re-exported, with the quantizers' encoders (`encode`) and
//! the planner of a file's layout (`layout`).

pub mod encode;
mod hf_json;
pub mod layout;

pub use cozytensors::format::{
    check, check_file, check_format, decode, invalid, is_digest, is_gguf_record, is_header,
    is_valid_arch, json, label, model_name, newest_by, newest_first, segment, tables,
    tensor_key_matches_pattern, Body, ClassRef, Component, ComponentV2, Config, ConfigValue, Dtype,
    Encoding, Error, GgufWords, GlobalScale, GroupDescriptor, GroupKind, GroupMeta, Header, HeaderVersion,
    Location, Metadata, Model, NibbleOrder, ObjectRef, Part, PartBytes, Pipeline, Provenance,
    Release, ReleaseVisibility, Result, ScaleLayout, Span, TableEntry, TableIndex, Tensor, Tree,
    Value, ALIGN, CHUNKS_DIR, CONFIG_FILE, GGUF_VALUES, GROUP_ADAPTER_STAGE_BASE,
    GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE,
    HEADER_FORMAT, HEADER_FORMAT_V2, HEADER_PATH, LEGACY_MODEL_FORMAT, MODEL_FORMAT, ROOT_ORG,
    SCHEMES, SLAB_ALIGN, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH, TREE_FORMAT,
};
pub use hf_json::config_json;

/// Refuses a checkpoint nothing new can be made from.
pub(crate) fn current(header: &Header) -> Result<()> {
    match header.is_v2() {
        true => Ok(()),
        false => invalid("it is in the old format, cozytensors/1, and nothing new can be made from it: `tfs migrate-v2` converts it"),
    }
}

/// `header`'s components, each with its architecture and groups.
pub(crate) fn components(header: &Header) -> Result<Vec<ComponentV2>> {
    current(header)?;
    (header.components().iter())
        .map(|c| header.component_v2(&c.name).ok_or_else(|| Error::Invalid(format!("component {:?}: no groups", c.name))))
        .collect()
}
