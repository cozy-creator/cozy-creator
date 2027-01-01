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
    Value, ALIGN, CHUNKS_DIR, CONFIG_FILE, COZY_ARCH_AUTOENCODER_KL, COZY_ARCH_BIREFNET,
    COZY_ARCH_FLUX3_KLEIN_DIT, COZY_ARCH_GEMMA4_LM, COZY_ARCH_IDEOGRAM_4_6_DIT, COZY_ARCH_LORA, COZY_ARCH_LTX_2_5_DIT, COZY_ARCH_MAGI_2_DIT, COZY_ARCH_MAGI_2_PREVIEW_DIT, COZY_ARCH_METADATA, COZY_ARCH_MINIMAX_H3_AUDIO_VAE,
    COZY_ARCH_MINIMAX_H3_DIT, COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER,
    COZY_ARCH_MINIMAX_H3_VAE_ENCODER, COZY_ARCH_MINIMAX_H3_VIDEO_VAE, COZY_ARCH_PROCESSOR,
    COZY_ARCH_P_H3_IMAGE_DIT, COZY_ARCH_P_H3_TEXT_CONNECTOR, COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_5_MOE_LM,
    COZY_ARCH_QWEN3_LM, COZY_ARCH_QWEN3_VL_LM, COZY_ARCH_QWEN3_VL_VISION, COZY_ARCH_QWEN4_LM,
    COZY_ARCH_QWEN_IMAGE_2_DIT, COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN,
    COZY_ARCH_SAM3, COZY_ARCH_SAM3_TRACKER, COZY_ARCH_SCHEDULER, COZY_ARCH_SEEDVR2_CONDITIONING, COZY_ARCH_SEEDVR2_DIT,
    COZY_ARCH_SEEDVR2_VAE, COZY_ARCH_TOKENIZER, GGUF_VALUES, GROUP_ADAPTER_STAGE_BASE,
    GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE, HEADER_FORMAT, HEADER_FORMAT_V2, HEADER_PATH,
    LEGACY_MODEL_FORMAT, MODEL_FORMAT, ROOT_ORG, SCHEMES, SLAB_ALIGN, TABLE_INDEX_FORMAT,
    TABLE_INDEX_PATH, TREE_FORMAT, V2_REQUIRED_ERROR,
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
