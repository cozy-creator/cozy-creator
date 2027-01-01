//! `cozytensors/1` and TensorFS documents: types, strict reads, and deterministic serialization.
//!
//! Pure zero-network, zero-async, zero-quantizer runtime format layer.

mod cbor;
pub mod decode;
mod doc;
mod dtype;
pub mod json;
mod model;
mod role;
pub mod tables;
mod value;

pub use decode::{check, decode, PartBytes, SCHEMES};
pub use doc::{
    is_digest, is_gguf_record, is_valid_arch, segment, Body, ClassRef, Component, ComponentV2, Encoding,
    GgufWords, GlobalScale, GroupDescriptor, GroupKind, GroupMeta, Header, HeaderVersion, Location, Metadata,
    NibbleOrder, ObjectRef, Part, Pipeline, Provenance, ScaleLayout, Span, Tensor, CONFIG_FILE, GGUF_VALUES,
};
pub use dtype::Dtype;
pub use model::{
    check_file, label, model_name, newest_by, newest_first, Model, Release, ReleaseVisibility,
    Tree, CHUNKS_DIR, ROOT_ORG,
};
pub use tables::{
    tensor_key_matches_pattern, TableEntry, TableIndex, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
pub use value::{config_value, deserialize_config, Config, ConfigValue, Value};

/// Every packed part starts at a multiple of 4 KiB (`cozytensors/1` spec), and every group/chunk
/// boundary in `cozytensors/2` starts at a multiple of 4 KiB.
pub const ALIGN: u64 = 4096;

/// Intra-slab part alignment inside a contiguous `cozytensors/2` group slab (256 bytes, matching
/// CUDA TMA / vectorized load alignment and `varena` pack alignment).
pub const SLAB_ALIGN: u64 = 256;

/// Canonical `group_id` for always-resident pinned shared weights (`GroupKind::PinnedShared`).
pub const GROUP_PINNED_SHARED: u32 = 0;

/// Starting `group_id` namespace for stage-only / transient groups (`GroupKind::StageOnly`).
pub const GROUP_STAGE_ONLY_BASE: u32 = 0x8000_0000;

/// Starting `group_id` namespace reserved for runtime-grafted adapter overlay `StageOnly`
/// groups inside composed adapter views (`model_adapters.json`), strictly above base static
/// `StageOnly` slots (`0x8000_0000..=0x8000_0FFF`).
pub const GROUP_ADAPTER_STAGE_BASE: u32 = GROUP_STAGE_ONLY_BASE + 0x1000;

pub const HEADER_FORMAT: &str = "cozytensors/1";
pub const HEADER_FORMAT_V2: &str = "cozytensors/2";
pub const MODEL_FORMAT: &str = "cozytensors.model/1";
pub const LEGACY_MODEL_FORMAT: &str = "cozytensors.repo/1";
/// The path a writer gives a commit's header.
pub const HEADER_PATH: &str = "model.cozytensors";
/// A commit: `{format, lane, files: {path: object}}`.
pub const TREE_FORMAT: &str = "cozytensors.tree/1";

/// Loud refusal returned by runtime and model loaders when given an unmigrated `cozytensors/1`
/// checkpoint (`tfs-324` Phase 3).
pub const V2_REQUIRED_ERROR: &str = "checkpoint requires cozytensors/2 (run tfs migrate-v2)";

/// Built-in Cozy `cozytensors/2` architecture tags (`cozy.*` namespace; `cozytensors/2` remains
/// open to any valid third-party `<namespace>/<major>` tag such as `"alice/my_dit/1"`).
pub const COZY_ARCH_FLUX3_KLEIN_DIT: &str = "cozy.flux_3_klein.dit/1";
pub const COZY_ARCH_IDEOGRAM_4_6_DIT: &str = "cozy.ideogram_4_6.dit/1";
pub const COZY_ARCH_LTX_2_5_DIT: &str = "cozy.ltx_2_5.dit/1";
pub const COZY_ARCH_MAGI_2_DIT: &str = "cozy.magi_2.dit/1";
pub const COZY_ARCH_MAGI_2_PREVIEW_DIT: &str = "cozy.magi_2_preview.dit/1";
pub const COZY_ARCH_QWEN_IMAGE_2_DIT: &str = "cozy.qwen_image_2.dit/1";
pub const COZY_ARCH_MINIMAX_H3_DIT: &str = "cozy.minimax_h3.dit/1";
pub const COZY_ARCH_MINIMAX_H3_IMAGE_DIT: &str = "cozy.minimax_h3_image.dit/1";
pub const COZY_ARCH_P_H3_IMAGE_DIT: &str = "cozy.p_h3_image.dit/1";
pub const COZY_ARCH_P_H3_TEXT_CONNECTOR: &str = "cozy.p_h3_image.text_connector/1";
pub const COZY_ARCH_MINIMAX_H3_VIDEO_VAE: &str = "cozy.minimax_h3.video_vae/1";
pub const COZY_ARCH_MINIMAX_H3_VAE_ENCODER: &str = "cozy.minimax_h3.vae_encoder/1";
pub const COZY_ARCH_MINIMAX_H3_AUDIO_VAE: &str = "cozy.minimax_h3.audio_vae/1";
pub const COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER: &str = "cozy.minimax_h3.latent_upscaler/1";
pub const COZY_ARCH_AUTOENCODER_KL: &str = "cozy.autoencoder_kl.vae/1";
pub const COZY_ARCH_BIREFNET: &str = "cozy.birefnet/1";
pub const COZY_ARCH_RELAYVSR_WAN: &str = "cozy.relayvsr.wan/1";
pub const COZY_ARCH_RELAYVSR_FLASH: &str = "cozy.relayvsr.flash/1";
pub const COZY_ARCH_SAM3: &str = "cozy.sam3/1";
/// Its part that follows things from frame to frame.
pub const COZY_ARCH_SAM3_TRACKER: &str = "cozy.sam3.tracker/1";
pub const COZY_ARCH_SEEDVR2_DIT: &str = "cozy.seedvr2.dit/1";
pub const COZY_ARCH_SEEDVR2_VAE: &str = "cozy.seedvr2.vae/1";
pub const COZY_ARCH_SEEDVR2_CONDITIONING: &str = "cozy.seedvr2.conditioning/1";
pub const COZY_ARCH_QWEN3_LM: &str = "cozy.qwen3.lm/1";
pub const COZY_ARCH_QWEN3_VL_LM: &str = "cozy.qwen3_vl.lm/1";
pub const COZY_ARCH_QWEN3_VL_VISION: &str = "cozy.qwen3_vl.vision/1";
pub const COZY_ARCH_QWEN3_5_LM: &str = "cozy.qwen3_5.lm/1";
/// Qwen3.5 and 3.6 with a mixture of experts in every layer.
pub const COZY_ARCH_QWEN3_5_MOE_LM: &str = "cozy.qwen3_5_moe.lm/1";
pub const COZY_ARCH_QWEN4_LM: &str = "cozy.qwen4.lm/1";
pub const COZY_ARCH_GEMMA4_LM: &str = "cozy.gemma4.lm/1";
pub const COZY_ARCH_LORA: &str = "cozy.lora/1";
pub const COZY_ARCH_TOKENIZER: &str = "cozy.tokenizer/1";
pub const COZY_ARCH_SCHEDULER: &str = "cozy.scheduler/1";
pub const COZY_ARCH_PROCESSOR: &str = "cozy.processor/1";
pub const COZY_ARCH_METADATA: &str = "cozy.metadata/1";

/// Whether a tree's file at `path` is a header (spec §3): a `.cozytensors` file, at any depth.
pub fn is_header(path: &str) -> bool {
    path.rsplit('/')
        .next()
        .is_some_and(|name| name.ends_with(".cozytensors"))
}

/// Why a document or tensor cannot be read, decoded or encoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The bytes are not a valid document of the expected kind.
    #[error("invalid document: {0}")]
    Invalid(String),
    /// The `format` tag names another document kind or major version.
    #[error("format {found:?} is not {expected} (any minor): another kind of document, or a newer TensorFS wrote it (on a cozy machine, `cozy machine update <machine>`)")]
    Format {
        found: String,
        expected: &'static str,
    },
    /// The tensor reads, but this reader has no decoder for its scheme.
    #[error("unknown scheme {0:?}: its parts read raw, decode is refused: a newer TensorFS may decode it (on a cozy machine, `cozy machine update <machine>`)")]
    UnknownScheme(String),
    /// A known scheme whose params, parts or logical dtype break its definition.
    #[error("cannot decode: {0}")]
    Decode(String),
    /// Values or arrays a scheme's encoder cannot write.
    #[error("cannot encode: {0}")]
    Encode(String),
}

/// A result that fails with a format `Error`.
pub type Result<T> = std::result::Result<T, Error>;

/// Returns `Err(Error::Invalid)` with this detail.
pub fn invalid<T>(detail: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(detail.into()))
}

/// `<name>/<major>` or `<name>/<major>.<minor>`: a reader takes any minor of its major.
pub fn check_format(found: &str, expected: &'static str) -> Result<()> {
    let ok = found.strip_prefix(expected).is_some_and(|rest| {
        rest.is_empty()
            || rest
                .strip_prefix('.')
                .is_some_and(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit()))
    });
    if ok {
        Ok(())
    } else {
        Err(Error::Format {
            found: found.into(),
            expected,
        })
    }
}
