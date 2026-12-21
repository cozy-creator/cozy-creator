//! Automatic zero-Python TensorFS → cached `mmproj` GGUF v3 synthesizer (`libmtmd`).
//!
//! Synthesizes a `llama.cpp` `b13235` `libmtmd`-compatible `mmproj` GGUF v3 file directly from a
//! TensorFS `cozytensors/1` checkpoint containing a supported multimodal vision encoder, caching
//! the output atomically under `<root>/mmproj-cache/<header_sha256_hex>_<component>.gguf`.
//!
//! Supported vision encoders:
//! - **Gemma 4 vision** (gemma4v) with RGB patch projection and clipped linears.
//! - **Qwen3-VL / Qwen3.5 (`qwen3vl_merger`)**: `Qwen3VLForConditionalGeneration`,
//!   `Qwen3VLMoeForConditionalGeneration`, `Qwen3_5ForConditionalGeneration`,
//!   `Qwen3_5MoeForConditionalGeneration`, and `OpenJevModel` (including 5D temporal-patch
//!   splitting of `patch_embed.proj.weight` and DeepStack merger index remapping).
//! - **Pixtral / Mistral3 (`pixtral`)**: `Mistral3ForConditionalGeneration` and
//!   `LlavaForConditionalGeneration` with `vision_config.model_type == "pixtral"` (including
//!   Q/K rotary row permutation and single-row `[IMG_BREAK]` embedding extraction).
//!
//! Memory & security invariants:
//! - 100% safe Rust (`#![forbid(unsafe_code)]`).
//! - Streams one source tensor at a time to a temp file (bounded RAM; never buffers the full
//!   `mmproj` GGUF in memory).
//! - Refuses symlink targets (`O_NOFOLLOW` + `symlink_metadata`), writes atomically via temp file
//!   and rename with automatic temp-file cleanup on error, and validates every returned path
//!   through [`MtmdVisionContext::validate_mmproj_path`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use serde_json::Value as Json;
use tensorfs_tools::format::decode::elem;
use tensorfs::format::{Body, Component, Dtype, Location, Tensor};
use tensorfs::store::Checkpoint;

use crate::disk_cache::{
    self, DiskCacheConfig, DiskCachePruneResult, cleanup_stale_temp_files_at,
    default_free_space_bytes,
};
use crate::engine::{bf16_to_f32, f16_to_f32};
use crate::ffi::{GGML_TYPE_F16, GGML_TYPE_F32};
use crate::loader::{
    permute_qk_rows, write_gguf_string, GgufScalarType, GgufValue, GGUF_DEFAULT_ALIGNMENT,
};
use crate::vision::{MtmdVisionContext, VisionError};

/// Subdirectory under the trusted executor `root` holding synthesized `mmproj` GGUF files.
pub const MMPROJ_CACHE_DIR: &str = "mmproj-cache";

/// Default minimum free disk headroom preserved by `<root>/mmproj-cache/` (8 GiB, matching
/// [`crate::gguf_cache::DEFAULT_MIN_FREE_HEADROOM_BYTES`]).
///
/// By default (`max_cache_bytes: None`), `<root>/mmproj-cache/` has no arbitrary fixed GiB ceiling
/// and is governed dynamically by real free disk headroom (`platform::durable::space`): older
/// cached `mmproj` files are LRU-evicted only when needed to preserve this free disk headroom (or
/// when an operator explicitly sets `COZY_LLM_MMPROJ_CACHE_MAX_BYTES` /
/// `COZY_LLM_MMPROJ_CACHE_MAX_GIB`).
pub const DEFAULT_MIN_MMPROJ_FREE_HEADROOM_BYTES: u64 =
    disk_cache::DEFAULT_MIN_FREE_HEADROOM_BYTES;

/// Environment variable configuring an optional explicit byte cap of `<root>/mmproj-cache/`.
pub const ENV_MMPROJ_CACHE_MAX_BYTES: &str = "COZY_LLM_MMPROJ_CACHE_MAX_BYTES";

/// Orphaned `.tmp-mmproj-*` files older than this age (15 minutes) are removed during pruning.
const STALE_MMPROJ_TMP_AGE: Duration = disk_cache::STALE_TMP_AGE;

/// Configuration governing `<root>/mmproj-cache/` disk headroom guards and optional byte ceiling.
///
/// By default (`max_cache_bytes: None`), there is no arbitrary hardcoded GiB cap:
/// `<root>/mmproj-cache/` grows freely while preserving at least `min_free_headroom_bytes` of free
/// filesystem space and LRU-evicts oldest entries only when free disk headroom requires it.
/// Operators may optionally set `COZY_LLM_MMPROJ_CACHE_MAX_BYTES` /
/// `COZY_LLM_MMPROJ_CACHE_MAX_GIB` (`Some(bytes)`) to enforce an explicit byte cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmprojCacheConfig {
    pub max_cache_bytes: Option<u64>,
    pub min_free_headroom_bytes: u64,
}

impl Default for MmprojCacheConfig {
    fn default() -> Self {
        Self {
            max_cache_bytes: None,
            min_free_headroom_bytes: DEFAULT_MIN_MMPROJ_FREE_HEADROOM_BYTES,
        }
    }
}

impl MmprojCacheConfig {
    fn disk_config(&self) -> DiskCacheConfig {
        DiskCacheConfig {
            max_cache_bytes: self.max_cache_bytes,
            min_free_headroom_bytes: self.min_free_headroom_bytes,
        }
    }
}

/// Summary returned by [`prune_mmproj_cache`].
pub type MmprojCachePruneResult = DiskCachePruneResult;

/// Inspect a cached `mmproj` GGUF header (streaming only the small KV table, never loading weights)
/// and return the `libmtmd` `image_max_tokens` override needed for Qwen-VL projectors (`cr-399`).
///
/// Upstream `libmtmd` (`tools/mtmd/mtmd-model.cpp:693-701`) clamps Qwen3-VL / Qwen2.5-VL / Qwen2-VL
/// pictures to `46×46 = 2,116` merged tokens (~2.17 MP) via `set_default_max_tokens(46*46)` unless
/// `mtmd_context_params.image_max_tokens > 0`, silently overriding `clip.vision.image_max_pixels`.
/// Returning the projector's own `image_max_pixels / (patch_size * spatial_merge_size)^2` cap
/// (clamped to `4096..=16384`, covering 4 MP `2048×2048` up to 16 MP `4096×4096`) keeps Qwen3-VL
/// visual tokens aligned 1:4 with `QwenImage21Vae` latents on `qwen-image-2/upscale`, while leaving
/// non-Qwen-VL projectors on `libmtmd`'s default (`None`).
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) fn read_mmproj_qwen_vl_image_max_tokens(mmproj_path: &Path) -> Option<i32> {
    use crate::ffi::gguf_type;

    const MAX_GGUF_STR_BYTES: u64 = 16 * 1024 * 1024;
    const MAX_GGUF_ARRAY_ELEMS: u64 = 1_000_000;

    fn read_u32_le<R: Read>(r: &mut R) -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn read_u64_le<R: Read>(r: &mut R) -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn skip_bytes<R: Read>(r: &mut R, mut n: u64) -> Option<()> {
        let mut sink = [0u8; 1024];
        while n > 0 {
            let chunk = (n as usize).min(sink.len());
            r.read_exact(&mut sink[..chunk]).ok()?;
            n -= chunk as u64;
        }
        Some(())
    }

    fn read_gguf_string<R: Read>(r: &mut R) -> Option<String> {
        let len = read_u64_le(r)?;
        if len > MAX_GGUF_STR_BYTES {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        r.read_exact(&mut buf).ok()?;
        String::from_utf8(buf).ok()
    }

    fn read_gguf_u64_scalar<R: Read>(r: &mut R, tag: u32) -> Option<u64> {
        match tag {
            gguf_type::UINT32 => Some(u64::from(read_u32_le(r)?)),
            gguf_type::INT32 => u64::try_from(read_u32_le(r)? as i32).ok(),
            gguf_type::UINT64 => read_u64_le(r),
            gguf_type::INT64 => u64::try_from(read_u64_le(r)? as i64).ok(),
            _ => None,
        }
    }

    fn skip_gguf_value<R: Read>(r: &mut R, tag: u32, depth: u8) -> Option<()> {
        if depth > 4 {
            return None;
        }
        match tag {
            gguf_type::UINT8 | gguf_type::INT8 | gguf_type::BOOL => skip_bytes(r, 1),
            gguf_type::UINT16 | gguf_type::INT16 => skip_bytes(r, 2),
            gguf_type::UINT32 | gguf_type::INT32 | gguf_type::FLOAT32 => skip_bytes(r, 4),
            gguf_type::UINT64 | gguf_type::INT64 | gguf_type::FLOAT64 => skip_bytes(r, 8),
            gguf_type::STRING => {
                let len = read_u64_le(r)?;
                if len > MAX_GGUF_STR_BYTES {
                    return None;
                }
                skip_bytes(r, len)
            }
            gguf_type::ARRAY => {
                let elem_tag = read_u32_le(r)?;
                let count = read_u64_le(r)?;
                if count > MAX_GGUF_ARRAY_ELEMS {
                    return None;
                }
                let fixed_elem_bytes: Option<u64> = match elem_tag {
                    gguf_type::UINT8 | gguf_type::INT8 | gguf_type::BOOL => Some(1),
                    gguf_type::UINT16 | gguf_type::INT16 => Some(2),
                    gguf_type::UINT32 | gguf_type::INT32 | gguf_type::FLOAT32 => Some(4),
                    gguf_type::UINT64 | gguf_type::INT64 | gguf_type::FLOAT64 => Some(8),
                    _ => None,
                };
                if let Some(elem_bytes) = fixed_elem_bytes {
                    skip_bytes(r, count.checked_mul(elem_bytes)?)
                } else {
                    for _ in 0..count {
                        skip_gguf_value(r, elem_tag, depth + 1)?;
                    }
                    Some(())
                }
            }
            _ => None,
        }
    }

    let file = File::open(mmproj_path).ok()?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if magic != *b"GGUF" {
        return None;
    }
    let version = read_u32_le(&mut reader)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _n_tensors = read_u64_le(&mut reader)?;
    let n_kv = read_u64_le(&mut reader)?;
    if n_kv > 65_536 {
        return None;
    }

    let mut projector_type: Option<String> = None;
    let mut patch_size: Option<u64> = None;
    let mut spatial_merge_size: Option<u64> = None;
    let mut image_max_pixels: Option<u64> = None;

    for _ in 0..n_kv {
        let key = read_gguf_string(&mut reader)?;
        let tag = read_u32_le(&mut reader)?;
        match key.as_str() {
            "clip.projector_type" if tag == gguf_type::STRING => {
                projector_type = Some(read_gguf_string(&mut reader)?);
            }
            "clip.vision.patch_size"
                if matches!(
                    tag,
                    gguf_type::UINT32 | gguf_type::INT32 | gguf_type::UINT64 | gguf_type::INT64
                ) =>
            {
                patch_size = read_gguf_u64_scalar(&mut reader, tag);
            }
            "clip.vision.spatial_merge_size"
                if matches!(
                    tag,
                    gguf_type::UINT32 | gguf_type::INT32 | gguf_type::UINT64 | gguf_type::INT64
                ) =>
            {
                spatial_merge_size = read_gguf_u64_scalar(&mut reader, tag);
            }
            "clip.vision.image_max_pixels"
                if matches!(
                    tag,
                    gguf_type::UINT32 | gguf_type::INT32 | gguf_type::UINT64 | gguf_type::INT64
                ) =>
            {
                image_max_pixels = read_gguf_u64_scalar(&mut reader, tag);
            }
            _ => skip_gguf_value(&mut reader, tag, 0)?,
        }
    }

    match projector_type.as_deref() {
        Some("qwen3vl_merger" | "qwen2.5vl_merger" | "qwen2vl_merger") => {
            let ps = patch_size.unwrap_or(16).max(1);
            let merge = spatial_merge_size.unwrap_or(2).max(1);
            let patch_area = ps
                .saturating_mul(ps)
                .saturating_mul(merge)
                .saturating_mul(merge)
                .max(1);
            let tokens = image_max_pixels
                .filter(|&px| px > 0)
                .map_or(4096, |px| (px / patch_area).clamp(4096, 16_384));
            Some(tokens as i32)
        }
        _ => None,
    }
}

/// GGUF binary version emitted by the synthesizer.
const GGUF_VERSION: u32 = 3;

/// `LLAMA_FTYPE_MOSTLY_F16` (`general.file_type = 1`).
const LLAMA_FTYPE_MOSTLY_F16: u32 = 1;

/// Qwen3-VL / Qwen3.5 CLIP image normalization mean (`preprocessor_config.json`).
const QWEN3VL_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];

/// Qwen3-VL / Qwen3.5 CLIP image normalization std (`preprocessor_config.json`).
const QWEN3VL_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Pixtral / Mistral3 CLIP image normalization mean.
const PIXTRAL_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];

/// Pixtral / Mistral3 CLIP image normalization std.
const PIXTRAL_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Errors raised while inspecting, planning, or synthesizing a cached `mmproj` GGUF v3 file.
#[derive(Debug, thiserror::Error)]
pub enum MmprojError {
    #[error("tensorfs error: {0}")]
    TensorFs(#[from] tensorfs::store::Error),
    #[error("{0}")]
    MissingObject(String),
    #[error("vision validation error: {0}")]
    Vision(#[from] VisionError),
    #[error("invalid vision metadata: {0}")]
    Metadata(String),
    #[error("unsupported vision encoder: {0}")]
    Unsupported(String),
    #[error("mmproj I/O error: {0}")]
    Io(String),
}

pub type Result<T> = std::result::Result<T, MmprojError>;

/// Vision projector families supported by the zero-Python TensorFS → `mmproj` synthesizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionProjectorKind {
    /// Qwen3-VL / Qwen3-VL-MoE / Qwen3.5 / Qwen3.5-MoE (`clip.projector_type = "qwen3vl_merger"`).
    Qwen3VlMerger,
    /// Mistral3 / Pixtral (`clip.projector_type = "pixtral"`).
    Pixtral,
    /// Gemma 4 vision tower (separate from its audio encoder).
    Gemma4V,
}

impl VisionProjectorKind {
    pub const fn gguf_projector_type(self) -> &'static str {
        match self {
            Self::Qwen3VlMerger => "qwen3vl_merger",
            Self::Pixtral => "pixtral",
            Self::Gemma4V => "gemma4v",
        }
    }
}

/// Target GGML element dtype emitted for an `mmproj` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmprojTargetDtype {
    F32,
    F16,
}

impl MmprojTargetDtype {
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => GGML_TYPE_F32,
            Self::F16 => GGML_TYPE_F16,
        }
    }

    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// How an output `mmproj` tensor is produced from a source TensorFS tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorTransform {
    /// Copy/convert all elements directly.
    Direct,
    /// Gemma4V patch projection from flattened HWC rows to OIHW convolution weights.
    PatchRgbToPlanar,
    /// Slice temporal index `t` (`0` or `1`) along axis 2 of a 5D `[out, in, 2, kh, kw]`
    /// `patch_embed.proj.weight` tensor into 4D `[out, in, kh, kw]`.
    TemporalSplit { temporal_index: usize },
    /// Apply llama.cpp's interleaved rotary Q/K row permutation (`permute_qk_rows`).
    PermuteQk { heads: u64 },
    /// Slice a single vocabulary row from `embed_tokens.weight` (Pixtral `[IMG_BREAK]`).
    EmbeddingRow { row_index: u64 },
}

/// One output tensor descriptor in an [`MmprojPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmprojTensorSpec {
    /// Output GGUF tensor name (e.g. `v.patch_embd.weight`, `v.deepstack.8.fc1.weight`).
    pub gguf_name: String,
    /// Source TensorFS tensor key inside the component.
    pub source_key: String,
    /// Optional separate scale tensor key for plain un-encoded FP8/INT8 weights.
    pub scale_key: Option<String>,
    /// Column-major ggml dimensions `ne[0..n_dims]`.
    pub ne: Vec<u64>,
    /// Output GGML dtype (`F32` for norms/biases/pos_embd, `F16` for 2D/4D weights).
    pub target_dtype: MmprojTargetDtype,
    /// Exact output byte length (`product(ne) * target_dtype.elem_bytes()`).
    pub nbytes: u64,
    /// Relative byte offset inside the GGUF tensor data section (32-byte aligned).
    pub data_offset: u64,
    /// Transformation applied while streaming from TensorFS to GGUF.
    pub transform: TensorTransform,
}

/// Complete deterministic GGUF v3 synthesis plan for a TensorFS vision encoder component.
#[derive(Clone, Debug)]
pub struct MmprojPlan {
    pub component_name: String,
    pub projector_kind: VisionProjectorKind,
    pub kv: Vec<(String, GgufValue)>,
    pub tensors: Vec<MmprojTensorSpec>,
    pub total_data_bytes: u64,
}

/// Result returned by [`ensure_cached_mmproj`] and [`synthesize_mmproj_file`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmprojSynthesisResult {
    /// Canonical validated path to the cached `mmproj` GGUF v3 file.
    pub path: PathBuf,
    /// `true` when an existing valid cached file was reused without rewriting.
    pub cache_hit: bool,
    pub projector_kind: VisionProjectorKind,
    pub kv_count: usize,
    pub tensor_count: usize,
    pub bytes_on_disk: u64,
}

// --------------------------------------------------------------------------- Detection

/// Detect whether `component` carries a supported multimodal vision encoder whose `mmproj` GGUF
/// can be synthesized directly from TensorFS.
pub fn detect_vision_projector(component: &Component) -> Option<VisionProjectorKind> {
    let vision_cfg = component
        .config
        .get("vision_config")
        .or_else(|| component.config.get("vision_encoder"))
        .and_then(Json::as_object)?;

    let arch_hint = architecture_hint(component, vision_cfg);

    if matches!(
        arch_hint.as_deref(),
        Some("Gemma4ForConditionalGeneration" | "gemma4" | "gemma4_vision")
    ) && has_any_tensor(component, &[
        "model.vision_tower.patch_embedder.input_proj.weight",
        "vision_tower.patch_embedder.input_proj.weight",
    ]) && has_any_tensor(component, &[
        "model.embed_vision.embedding_projection.weight",
        "embed_vision.embedding_projection.weight",
    ]) {
        return Some(VisionProjectorKind::Gemma4V);
    }

    let has_qwen_patch = has_any_tensor(
        component,
        &[
            "model.visual.patch_embed.proj.weight",
            "visual.patch_embed.proj.weight",
            "v.patch_embd.weight",
        ],
    );
    let has_qwen_merger = has_any_tensor(
        component,
        &[
            "model.visual.merger.linear_fc1.weight",
            "visual.merger.linear_fc1.weight",
            "mm.0.weight",
        ],
    );

    if matches!(
        arch_hint.as_deref(),
        Some(
            "Qwen3VLForConditionalGeneration"
                | "Qwen3VLMoeForConditionalGeneration"
                | "Qwen3_5ForConditionalGeneration"
                | "Qwen3_5MoeForConditionalGeneration"
                | "Qwen4ExpForConditionalGeneration"
                | "Qwen4MoeForConditionalGeneration"
                | "Qwen4ForConditionalGeneration"
                | "OpenJevModel"
                | "qwen3_vl"
                | "qwen3_vl_moe"
                | "qwen3_5"
                | "qwen3_5_moe"
                | "qwen3vl"
                | "qwen3vlmoe"
                | "qwen35"
                | "qwen35moe"
                | "qwen4exp"
                | "qwen4_moe"
                | "qwen4moe"
                | "qwen4"
        )
    ) && has_qwen_patch
    {
        return Some(VisionProjectorKind::Qwen3VlMerger);
    }

    let has_pixtral_patch = has_any_tensor(
        component,
        &["vision_tower.patch_conv.weight", "v.patch_embd.weight"],
    );
    let has_pixtral_proj = has_any_tensor(
        component,
        &["multi_modal_projector.linear_1.weight", "mm.1.weight"],
    );
    let is_pixtral_hint = matches!(
        arch_hint.as_deref(),
        Some("Mistral3ForConditionalGeneration" | "LlavaForConditionalGeneration" | "mistral3" | "pixtral")
    ) || vision_cfg.get("model_type").and_then(Json::as_str) == Some("pixtral");

    if is_pixtral_hint && has_pixtral_patch && has_pixtral_proj && can_resolve_pixtral_img_break(component) {
        return Some(VisionProjectorKind::Pixtral);
    }

    // Fallback when `architectures` was omitted in a minimal TensorFS config but Qwen3-VL vision
    // config + tensors are unmistakably present.
    if has_qwen_patch && has_qwen_merger && vision_cfg.contains_key("patch_size") {
        return Some(VisionProjectorKind::Qwen3VlMerger);
    }

    None
}

/// Returns `true` when `component` carries a supported multimodal vision encoder.
pub fn has_vision_encoder(component: &Component) -> bool {
    detect_vision_projector(component).is_some()
}

/// Returns `true` when the selected component in `ck` carries a supported vision encoder.
pub fn checkpoint_has_vision_encoder(ck: &Checkpoint, component_name: Option<&str>) -> bool {
    let comp = match component_name {
        Some(name) => ck.component(name).ok(),
        None => ck.components().first(),
    };
    comp.is_some_and(has_vision_encoder)
}

/// Maximum GGUF alignment accepted when materializing an imported `mmproj` GGUF component.
const MAX_BUNDLED_GGUF_ALIGNMENT: u64 = 64 * 1024;

/// Chunk size used when streaming raw bundled `mmproj*.gguf` assets to disk (`4 MiB`).
const BUNDLED_ASSET_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Minimum valid GGUF header byte length (`magic[4] + version[4] + n_tensors[8] + n_kv[8]`).
const MIN_GGUF_HEADER_BYTES: u64 = 24;

/// Result returned by [`ensure_cached_bundled_mmproj`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundledMmprojResult {
    /// Canonical validated path to the materialized `mmproj` GGUF file.
    pub path: PathBuf,
    /// `true` when an existing valid cached file was reused without rewriting.
    pub cache_hit: bool,
    /// Human-readable origin inside the checkpoint (e.g. `model/mmproj-BF16.gguf` or component `mmproj`).
    pub source_label: String,
    pub bytes_on_disk: u64,
}

#[derive(Clone, Debug)]
enum BundledMmprojSource<'a> {
    /// Raw `mmproj*.gguf` file stored verbatim as a TensorFS component asset.
    RawAsset {
        component: &'a str,
        asset_name: &'a str,
        sha256: &'a str,
        length: u64,
    },
    /// TensorFS-imported `mmproj` GGUF component (`<file>.gguf.json` + tensor chunks).
    ImportedComponent { component: &'a str },
}

/// Returns `true` when `asset_name` safely names a bundled raw `mmproj*.gguf` file
/// (ASCII case-insensitive basename containing `mmproj`, ending with `.gguf`, no `..` traversal).
pub fn is_bundled_mmproj_asset_name(asset_name: &str) -> bool {
    if asset_name.is_empty() || asset_name.contains('\0') {
        return false;
    }
    if asset_name.starts_with('/') || asset_name.starts_with('\\') {
        return false;
    }
    if asset_name
        .split(['/', '\\'])
        .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return false;
    }
    let basename = asset_name.rsplit(['/', '\\']).next().unwrap_or("");
    let lower = basename.to_ascii_lowercase();
    lower.ends_with(".gguf") && !lower.ends_with(".gguf.json") && lower.contains("mmproj")
}

fn is_gguf_packaged_component(component: &Component) -> bool {
    component
        .assets
        .keys()
        .any(|name| name.to_ascii_lowercase().ends_with(".gguf.json"))
        || component.config.get("gguf").and_then(Json::as_object).is_some()
        || component.tensors.iter().any(|t| {
            matches!(
                &t.body,
                Body::Encoded { encoding, .. } if encoding.scheme.starts_with("ggml.")
            )
        })
}

fn is_imported_mmproj_component(ck: &Checkpoint, comp: &Component) -> bool {
    let gguf_meta_name = comp
        .assets
        .keys()
        .find(|name| name.to_ascii_lowercase().ends_with(".gguf.json"));
    let Some(meta_name) = gguf_meta_name else {
        return false;
    };
    let comp_lower = comp.name.to_ascii_lowercase();
    let meta_lower = meta_name.to_ascii_lowercase();
    if comp_lower.contains("mmproj") || meta_lower.contains("mmproj") {
        return true;
    }
    if let Ok(raw) = ck.asset(&comp.name, meta_name)
        && let Ok(val) = serde_json::from_slice::<Json>(&raw)
        && let Some(kv) = val.get("kv").and_then(Json::as_array)
    {
        return kv.iter().any(|entry| {
            let Some(arr) = entry.as_array() else {
                return false;
            };
            let key = arr.first().and_then(Json::as_str);
            let value = arr.get(2).and_then(Json::as_str);
            matches!(
                (key, value),
                (Some("general.type"), Some("mmproj"))
                    | (Some("general.architecture"), Some("clip"))
            )
        });
    }
    false
}

fn find_bundled_mmproj<'a>(
    ck: &'a Checkpoint,
    component_name: Option<&str>,
) -> Option<BundledMmprojSource<'a>> {
    let primary = match component_name {
        Some(name) => ck.component(name).ok(),
        None => ck.components().first(),
    };
    let primary_name = primary.map(|c| c.name.as_str());

    // Build deterministic search order: primary component first, then any component whose name
    // contains `mmproj`, then all remaining components.
    let mut ordered: Vec<&'a Component> = Vec::with_capacity(ck.components().len());
    if let Some(p) = primary {
        ordered.push(p);
    }
    for comp in ck.components() {
        if Some(comp.name.as_str()) != primary_name
            && comp.name.to_ascii_lowercase().contains("mmproj")
        {
            ordered.push(comp);
        }
    }
    for comp in ck.components() {
        if !ordered.iter().any(|c| c.name == comp.name) {
            ordered.push(comp);
        }
    }

    // 1. Prefer an explicit raw `mmproj*.gguf` asset on the primary component or any sibling
    //    component (available for GGUF-packaged checkpoints or checkpoints with an explicit `mmproj`
    //    component).
    let primary_is_gguf = primary.is_some_and(is_gguf_packaged_component);
    for comp in &ordered {
        let comp_is_mmproj = comp.name.to_ascii_lowercase().contains("mmproj");
        if !primary_is_gguf && !comp_is_mmproj && !is_gguf_packaged_component(comp) {
            continue;
        }
        if let Some((asset_name, obj_ref)) = comp
            .assets
            .iter()
            .find(|(name, _)| is_bundled_mmproj_asset_name(name))
        {
            return Some(BundledMmprojSource::RawAsset {
                component: comp.name.as_str(),
                asset_name: asset_name.as_str(),
                sha256: obj_ref.sha256.as_str(),
                length: obj_ref.length,
            });
        }
    }

    // 2. Otherwise check sibling components for a TensorFS-imported `mmproj` GGUF component
    //    (`*.gguf.json` + tensors, e.g. from `tfs import` of a directory containing model + mmproj).
    for comp in &ordered {
        if Some(comp.name.as_str()) == primary_name {
            continue;
        }
        if is_imported_mmproj_component(ck, comp) {
            return Some(BundledMmprojSource::ImportedComponent {
                component: comp.name.as_str(),
            });
        }
    }

    None
}

/// Returns `true` when `ck` bundles a raw `mmproj*.gguf` asset or TensorFS-imported `mmproj` GGUF
/// component for a GGUF-packaged checkpoint.
pub fn checkpoint_has_bundled_mmproj(ck: &Checkpoint, component_name: Option<&str>) -> bool {
    find_bundled_mmproj(ck, component_name).is_some()
}

/// Stable content identity for a bundled `mmproj` inside `ck` (used to distinguish resident GPU
/// slots when two checkpoints share identical text-model weights but pair different `mmproj` files).
pub fn bundled_mmproj_identity(ck: &Checkpoint, component_name: Option<&str>) -> Option<String> {
    match find_bundled_mmproj(ck, component_name)? {
        BundledMmprojSource::RawAsset {
            sha256, length, ..
        } => Some(format!("raw:{sha256}:{length}")),
        BundledMmprojSource::ImportedComponent { component } => {
            if let Ok(fp) = tensorfs::store::component_weights_fingerprint(ck, component) {
                Some(format!("comp:{component}:{fp}"))
            } else {
                Some(format!("comp:{component}:{}", ck.id().sha256))
            }
        }
    }
}

fn strip_gguf_suffix_ascii_case_insensitive(name: &str) -> &str {
    let bytes = name.as_bytes();
    if bytes.len() >= 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        &name[..bytes.len() - 5]
    } else {
        name
    }
}

fn write_zero_padding(writer: &mut BufWriter<File>, mut count: u64) -> Result<()> {
    const ZERO_CHUNK: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let take = count.min(ZERO_CHUNK.len() as u64) as usize;
        writer
            .write_all(&ZERO_CHUNK[..take])
            .map_err(|e| MmprojError::Io(format!("write bundled mmproj padding: {e}")))?;
        count -= take as u64;
    }
    Ok(())
}

/// Validate a GGUF header prefix (`b"GGUF"` magic and version 2 or 3).
fn validate_gguf_magic_header(prefix: &[u8]) -> Result<()> {
    if prefix.len() < MIN_GGUF_HEADER_BYTES as usize {
        return Err(MmprojError::Metadata(format!(
            "bundled mmproj GGUF is truncated ({} bytes < {MIN_GGUF_HEADER_BYTES})",
            prefix.len()
        )));
    }
    if &prefix[0..4] != b"GGUF" {
        return Err(MmprojError::Metadata(
            "bundled mmproj asset does not start with valid `GGUF` magic".into(),
        ));
    }
    let version = u32::from_le_bytes(prefix[4..8].try_into().expect("4-byte version slice"));
    if version != 2 && version != 3 {
        return Err(MmprojError::Metadata(format!(
            "bundled mmproj GGUF has unsupported version {version} (expected 2 or 3)"
        )));
    }
    Ok(())
}

fn validate_cache_root_and_digest<'a>(root: &Path, ck: &'a Checkpoint) -> Result<&'a str> {
    if root.as_os_str().is_empty() {
        return Err(MmprojError::Io("executor root path must not be empty".into()));
    }
    if root
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(MmprojError::Io(format!(
            "executor root must not contain `..` components: {}",
            root.display()
        )));
    }
    let digest = ck.id().sha256.as_str();
    if digest.is_empty() || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(MmprojError::Metadata(format!(
            "checkpoint id sha256 `{digest}` is not valid hexadecimal"
        )));
    }
    Ok(digest)
}

/// Disk-cache key of a synthesized projector: the transcoder's version, the checkpoint, the
/// component, any baked LoRA and the whole encoded header.
fn mmproj_cache_key(
    digest: &str,
    component: &str,
    lora_fingerprint: Option<&str>,
    header_bytes: &[u8],
) -> String {
    let mut hasher = tensorfs::sha256::Sha256::new();
    for part in [
        b"cozy-llm-mmproj-cache".as_slice(),
        crate::gguf_cache::TRANSCODER_VERSION.as_bytes(),
        digest.as_bytes(),
        component.as_bytes(),
        lora_fingerprint.unwrap_or("").as_bytes(),
        header_bytes,
    ] {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    tensorfs::sha256::hex(&hasher.finish())
}

/// Whether the file at `canonical` starts with exactly `header`.
fn cached_header_matches(canonical: &Path, header: &[u8]) -> bool {
    let Ok(mut f) = File::open(canonical) else { return false };
    let mut on_disk = vec![0u8; header.len()];
    f.read_exact(&mut on_disk).is_ok() && on_disk == header
}

fn try_validate_cached_bundled_file(
    dest: &Path,
    expected_len: u64,
    expected_header: Option<&[u8]>,
    source_label: &str,
) -> Option<BundledMmprojResult> {
    let canonical = MtmdVisionContext::validate_mmproj_path(dest).ok()?;
    let meta = fs::metadata(&canonical).ok()?;
    if meta.len() != expected_len || meta.len() < MIN_GGUF_HEADER_BYTES {
        return None;
    }
    let mut f = File::open(&canonical).ok()?;
    let mut prefix = [0u8; 24];
    f.read_exact(&mut prefix).ok()?;
    validate_gguf_magic_header(&prefix).ok()?;
    if let Some(header) = expected_header
        && !cached_header_matches(&canonical, header)
    {
        return None;
    }
    touch_mmproj_lru_mtime(&canonical);
    Some(BundledMmprojResult {
        path: canonical,
        cache_hit: true,
        source_label: source_label.to_owned(),
        bytes_on_disk: meta.len(),
    })
}

/// Minimum age before a cache hit refreshes a file's `mtime` via `set_times` (avoids redundant
/// metadata writes on rapid back-to-back hits while keeping 1-second LRU ordering accuracy).
const LRU_MTIME_TOUCH_MIN_AGE: Duration = Duration::from_secs(1);

fn touch_mmproj_lru_mtime(path: &Path) {
    let now = SystemTime::now();
    if let Ok(meta) = fs::metadata(path)
        && let Ok(mtime) = meta.modified()
        && now.duration_since(mtime).unwrap_or_default() < LRU_MTIME_TOUCH_MIN_AGE
    {
        return;
    }
    let times = fs::FileTimes::new().set_modified(now);
    let _ = platform::durable::set_times(path, times);
}

/// Enforce `config.max_cache_bytes` (when set) and `config.min_free_headroom_bytes` over
/// `<root>/mmproj-cache/` via LRU eviction (oldest `mtime` first), removing orphaned stale
/// `.tmp-mmproj-*` files while NEVER evicting `protect` (the currently requested or newly written
/// `mmproj` file).
pub fn prune_mmproj_cache(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &MmprojCacheConfig,
) -> MmprojCachePruneResult {
    disk_cache::prune_disk_cache(cache_dir, protect, &config.disk_config(), "mmproj")
}

fn prune_mmproj_cache_with_free_at(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &MmprojCacheConfig,
    now: SystemTime,
    stale_tmp_age: Duration,
    free_bytes_fn: impl FnOnce(&Path) -> Option<u64>,
) -> MmprojCachePruneResult {
    disk_cache::prune_disk_cache_with_free_at(
        cache_dir,
        protect,
        &config.disk_config(),
        now,
        stale_tmp_age,
        "mmproj",
        free_bytes_fn,
    )
}

/// Ensure sufficient free disk space before materializing an `mmproj` file of `needed_bytes`,
/// LRU-evicting older unprotected entries when needed to preserve `config.min_free_headroom_bytes`,
/// and failing cleanly before writing if available space cannot fit `needed_bytes`.
fn ensure_mmproj_disk_space_with_free(
    cache_dir: &Path,
    protect: Option<&Path>,
    needed_bytes: u64,
    config: &MmprojCacheConfig,
    free_bytes_fn: impl FnOnce(&Path) -> Option<u64>,
) -> Result<()> {
    let Some(initial_free) = free_bytes_fn(cache_dir) else {
        return Ok(());
    };
    let target_free = needed_bytes.saturating_add(config.min_free_headroom_bytes);
    if initial_free >= target_free {
        return Ok(());
    }
    let pre_prune_cfg = MmprojCacheConfig {
        max_cache_bytes: config.max_cache_bytes,
        min_free_headroom_bytes: target_free,
    };
    let pruned = prune_mmproj_cache_with_free_at(
        cache_dir,
        protect,
        &pre_prune_cfg,
        SystemTime::now(),
        STALE_MMPROJ_TMP_AGE,
        |_| Some(initial_free),
    );
    let effective_free = initial_free.saturating_add(pruned.evicted_bytes);
    if effective_free < needed_bytes {
        return Err(MmprojError::Io(format!(
            "insufficient free disk space for mmproj ({needed_bytes} bytes needed, {effective_free} bytes free after LRU eviction)"
        )));
    }
    if effective_free < target_free {
        tracing::warn!(
            needed_mib = needed_bytes / (1024 * 1024),
            free_mib = effective_free / (1024 * 1024),
            headroom_mib = config.min_free_headroom_bytes / (1024 * 1024),
            "materializing mmproj below configured free-disk headroom after evicting older cache entries"
        );
    }
    Ok(())
}

/// Materialize and cache a bundled raw `mmproj*.gguf` asset or TensorFS-imported `mmproj` GGUF
/// component from `ck` under `<root>/mmproj-cache/` with safe path, symlink, size, and GGUF magic
/// validation.
pub fn ensure_cached_bundled_mmproj(
    ck: &Checkpoint,
    component_name: Option<&str>,
    root: &Path,
) -> Result<BundledMmprojResult> {
    let digest = validate_cache_root_and_digest(root, ck)?;
    let source = find_bundled_mmproj(ck, component_name).ok_or_else(|| {
        MmprojError::Unsupported("checkpoint does not contain a bundled mmproj GGUF".into())
    })?;

    match source {
        BundledMmprojSource::RawAsset {
            component,
            asset_name,
            sha256,
            length,
        } => {
            if length < MIN_GGUF_HEADER_BYTES {
                return Err(MmprojError::Metadata(format!(
                    "bundled mmproj asset `{component}/{asset_name}` is too small ({length} bytes)"
                )));
            }
            if sha256.is_empty() || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(MmprojError::Metadata(format!(
                    "bundled mmproj asset `{component}/{asset_name}` has invalid sha256 `{sha256}`"
                )));
            }
            let safe_asset =
                sanitize_component_name(strip_gguf_suffix_ascii_case_insensitive(asset_name));
            let short_sha = &sha256[..sha256.len().min(16)];
            let cache_dir = root.join(MMPROJ_CACHE_DIR);
            let dest = cache_dir.join(format!("{digest}_bundled_{short_sha}_{safe_asset}.gguf"));
            let source_label = format!("{component}/{asset_name}");
            let cache_cfg = MmprojCacheConfig::default();

            if let Some(hit) = try_validate_cached_bundled_file(&dest, length, None, &source_label) {
                let _ = prune_mmproj_cache(&cache_dir, Some(&hit.path), &cache_cfg);
                return Ok(hit);
            }

            let _ = cleanup_stale_temp_files_at(&cache_dir, SystemTime::now(), STALE_MMPROJ_TMP_AGE);
            ensure_mmproj_disk_space_with_free(
                &cache_dir,
                Some(&dest),
                length,
                &cache_cfg,
                default_free_space_bytes,
            )?;

            // Stream asset in bounded 4 MiB chunks with a hard `length + 1` cap so a multi-GiB
            // bundled mmproj never buffers fully in RAM, validating the 24-byte GGUF magic header
            // before writing any bytes to the temp file.
            let mut reader = ck
                .asset_reader(component, asset_name)
                .map_err(|err| wrap_mmproj_store_err(ck, component, asset_name, err))?
                .take(length.saturating_add(1));

            let mut header_prefix = [0u8; MIN_GGUF_HEADER_BYTES as usize];
            reader.read_exact(&mut header_prefix).map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    MmprojError::Metadata(format!(
                        "bundled mmproj asset `{source_label}` is truncated (< {MIN_GGUF_HEADER_BYTES} bytes)"
                    ))
                } else {
                    MmprojError::Io(format!("read bundled mmproj `{source_label}` header: {e}"))
                }
            })?;
            validate_gguf_magic_header(&header_prefix)?;

            let res = write_bundled_bytes_atomic(&dest, length, &source_label, |writer| {
                writer.write_all(&header_prefix).map_err(|e| {
                    MmprojError::Io(format!("write bundled mmproj `{source_label}`: {e}"))
                })?;
                let mut total_written = header_prefix.len() as u64;
                let mut buf = vec![0u8; BUNDLED_ASSET_STREAM_CHUNK_BYTES];
                loop {
                    let n = reader.read(&mut buf).map_err(|e| {
                        MmprojError::Io(format!("read bundled mmproj `{source_label}`: {e}"))
                    })?;
                    if n == 0 {
                        break;
                    }
                    total_written = total_written.saturating_add(n as u64);
                    if total_written > length {
                        return Err(MmprojError::Metadata(format!(
                            "bundled mmproj asset `{source_label}` exceeded declared byte length {length}"
                        )));
                    }
                    writer.write_all(&buf[..n]).map_err(|e| {
                        MmprojError::Io(format!("write bundled mmproj `{source_label}`: {e}"))
                    })?;
                }
                if total_written != length {
                    return Err(MmprojError::Metadata(format!(
                        "bundled mmproj asset `{source_label}` byte length mismatch: expected {length}, got {total_written}"
                    )));
                }
                Ok(())
            })?;
            touch_mmproj_lru_mtime(&res.path);
            let _ = prune_mmproj_cache(&cache_dir, Some(&res.path), &cache_cfg);
            Ok(res)
        }
        BundledMmprojSource::ImportedComponent { component } => {
            let plan = crate::loader::GgufMetadataPlan::from_checkpoint(ck, Some(component))
                .map_err(|e| {
                    MmprojError::Metadata(format!(
                        "failed to plan bundled mmproj component `{component}`: {e}"
                    ))
                })?;
            let layout = plan.encode_gguf_header_and_layout().map_err(|e| {
                MmprojError::Metadata(format!(
                    "failed to encode GGUF header for bundled mmproj component `{component}`: {e}"
                ))
            })?;
            if layout.expected_total_len < MIN_GGUF_HEADER_BYTES {
                return Err(MmprojError::Metadata(format!(
                    "bundled mmproj component `{component}` size {} bytes is smaller than minimum GGUF header ({MIN_GGUF_HEADER_BYTES} bytes)",
                    layout.expected_total_len
                )));
            }
            let align = layout.alignment;
            if align == 0 || !align.is_power_of_two() || align > MAX_BUNDLED_GGUF_ALIGNMENT {
                return Err(MmprojError::Metadata(format!(
                    "bundled mmproj component `{component}` has invalid alignment {align} (expected power-of-two in 1..={MAX_BUNDLED_GGUF_ALIGNMENT})"
                )));
            }
            validate_gguf_magic_header(&layout.header_bytes)?;

            let safe_comp = sanitize_component_name(component);
            let cache_dir = root.join(MMPROJ_CACHE_DIR);
            let key = mmproj_cache_key(digest, component, None, &layout.header_bytes);
            let dest = cache_dir.join(format!("{key}_bundled_comp_{safe_comp}.gguf"));
            let source_label = format!("component:{component}");
            let cache_cfg = MmprojCacheConfig::default();

            if let Some(hit) = try_validate_cached_bundled_file(
                &dest,
                layout.expected_total_len,
                Some(&layout.header_bytes),
                &source_label,
            ) {
                let _ = prune_mmproj_cache(&cache_dir, Some(&hit.path), &cache_cfg);
                return Ok(hit);
            }

            let _ = cleanup_stale_temp_files_at(&cache_dir, SystemTime::now(), STALE_MMPROJ_TMP_AGE);
            ensure_mmproj_disk_space_with_free(
                &cache_dir,
                Some(&dest),
                layout.expected_total_len,
                &cache_cfg,
                default_free_space_bytes,
            )?;

            let res = write_bundled_bytes_atomic(
                &dest,
                layout.expected_total_len,
                &source_label,
                |writer| {
                writer
                    .write_all(&layout.header_bytes)
                    .map_err(|e| MmprojError::Io(format!("write bundled mmproj header: {e}")))?;
                let mut written_data = 0u64;
                let mut staging = Vec::new();
                for (tensor, &expected_offset) in
                    plan.tensors.iter().zip(layout.tensor_offsets.iter())
                {
                    if written_data != expected_offset {
                        return Err(MmprojError::Io(format!(
                            "bundled mmproj alignment drift before `{}`: wrote {written_data}, expected {expected_offset}",
                            tensor.llama_name
                        )));
                    }
                    let nbytes = usize::try_from(tensor.nbytes).map_err(|_| {
                        MmprojError::Metadata(format!(
                            "bundled mmproj tensor `{}` size {} overflows usize",
                            tensor.llama_name, tensor.nbytes
                        ))
                    })?;
                    staging.resize(nbytes, 0);
                    let mut targets: Vec<(&Location, &mut [u8])> =
                        Vec::with_capacity(tensor.sources.len());
                    let mut rest = staging.as_mut_slice();
                    let mut filled = 0usize;
                    for loc in &tensor.sources {
                        let len = usize::try_from(loc.length).map_err(|_| {
                            MmprojError::Metadata(format!(
                                "bundled mmproj tensor `{}` chunk overflows usize",
                                tensor.llama_name
                            ))
                        })?;
                        if len > rest.len() {
                            return Err(MmprojError::Metadata(format!(
                                "bundled mmproj tensor `{}` chunk exceeds expected byte length",
                                tensor.llama_name
                            )));
                        }
                        let (slot, tail) = rest.split_at_mut(len);
                        targets.push((loc, slot));
                        rest = tail;
                        filled += len;
                    }
                    if filled != nbytes {
                        return Err(MmprojError::Metadata(format!(
                            "bundled mmproj tensor `{}` byte length mismatch: expected {nbytes}, got {filled}",
                            tensor.llama_name
                        )));
                    }
                    ck.read_targets_host(&mut targets).map_err(|e| {
                        wrap_mmproj_store_err(ck, component, &tensor.llama_name, e)
                    })?;
                    if let Some(heads) = tensor.permute_heads {
                        staging = permute_qk_rows(
                            &staging,
                            tensor.ne.get(1).copied().unwrap_or(tensor.ne[0]),
                            heads,
                        )
                        .map_err(|e| {
                            MmprojError::Metadata(format!(
                                "permute Q/K rows for bundled mmproj tensor `{}`: {e}",
                                tensor.llama_name
                            ))
                        })?;
                    }
                    writer.write_all(&staging).map_err(|e| {
                        MmprojError::Io(format!(
                            "write bundled mmproj tensor `{}`: {e}",
                            tensor.llama_name
                        ))
                    })?;
                    written_data = written_data
                        .checked_add(tensor.nbytes)
                        .ok_or_else(|| MmprojError::Io("written byte counter overflow".into()))?;
                    let aligned_end = written_data.next_multiple_of(align);
                    let pad_len = aligned_end - written_data;
                    if pad_len > 0 {
                        write_zero_padding(writer, pad_len)?;
                        written_data = aligned_end;
                    }
                }
                Ok(())
            })?;
            touch_mmproj_lru_mtime(&res.path);
            let _ = prune_mmproj_cache(&cache_dir, Some(&res.path), &cache_cfg);
            Ok(res)
        }
    }
}

fn write_bundled_bytes_atomic<F>(
    dest: &Path,
    expected_total_len: u64,
    source_label: &str,
    write_body: F,
) -> Result<BundledMmprojResult>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    let parent = dest.parent().ok_or_else(|| {
        MmprojError::Io(format!(
            "bundled mmproj destination has no parent dir: {}",
            dest.display()
        ))
    })?;
    fs::create_dir_all(parent).map_err(|e| {
        MmprojError::Io(format!("create mmproj cache dir `{}`: {e}", parent.display()))
    })?;
    if let Ok(meta) = fs::symlink_metadata(parent)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing symlinked mmproj cache directory `{}`",
            parent.display()
        )));
    }
    if let Ok(meta) = fs::symlink_metadata(dest)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing to overwrite symlinked mmproj file `{}`",
            dest.display()
        )));
    }

    let (tmp_path, file) = create_unique_temp_file_no_symlink(parent)?;
    let mut guard = TempFileGuard::new(tmp_path.clone());
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    write_body(&mut writer)?;
    writer
        .flush()
        .map_err(|e| MmprojError::Io(format!("flush bundled mmproj temp file: {e}")))?;
    let file = writer
        .into_inner()
        .map_err(|e| MmprojError::Io(format!("finish bundled mmproj writer: {}", e.error())))?;
    // Regenerable cache file backed by TensorFS: flush + atomic rename without blocking on
    // multi-GB `fdatasync` disk writeback stalls.
    drop(file);

    if let Ok(meta) = fs::symlink_metadata(dest)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing to rename bundled mmproj over symlink `{}`",
            dest.display()
        )));
    }

    fs::rename(&tmp_path, dest).map_err(|e| {
        MmprojError::Io(format!(
            "atomically rename `{}` -> `{}`: {e}",
            tmp_path.display(),
            dest.display()
        ))
    })?;
    guard.disarm();

    let canonical = MtmdVisionContext::validate_mmproj_path(dest)?;
    let bytes_on_disk = fs::metadata(&canonical)
        .map_err(|e| MmprojError::Io(format!("stat cached mmproj `{}`: {e}", canonical.display())))?
        .len();
    if bytes_on_disk != expected_total_len {
        return Err(MmprojError::Io(format!(
            "bundled mmproj `{source_label}` size mismatch: expected {expected_total_len}, got {bytes_on_disk}"
        )));
    }

    Ok(BundledMmprojResult {
        path: canonical,
        cache_hit: false,
        source_label: source_label.to_owned(),
        bytes_on_disk,
    })
}

fn has_any_tensor(component: &Component, candidates: &[&str]) -> bool {
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
    component.tensors.iter().any(|t| {
        if candidates.contains(&t.key.as_str()) {
            return true;
        }
        has_composed_adapters
            && crate::lora::strip_base_layer_alias_key(&t.key)
                .as_deref()
                .is_some_and(|logical| candidates.contains(&logical))
    })
}

fn architecture_hint(
    component: &Component,
    vision_cfg: &serde_json::Map<String, Json>,
) -> Option<String> {
    if let Some(arches) = component.config.get("architectures").and_then(Json::as_array) {
        for a in arches {
            if let Some(s) = a.as_str() {
                return Some(s.to_owned());
            }
        }
    }
    if let Some(mt) = component.config.get("model_type").and_then(Json::as_str) {
        return Some(mt.to_owned());
    }
    if let Some(mt) = vision_cfg.get("model_type").and_then(Json::as_str) {
        return Some(mt.to_owned());
    }
    if let Some(gguf_arch) = component
        .config
        .get("gguf")
        .and_then(|g| g.get("general.architecture"))
        .and_then(|e| e.get("value"))
        .and_then(Json::as_str)
    {
        return Some(gguf_arch.to_owned());
    }
    None
}

fn can_resolve_pixtral_img_break(component: &Component) -> bool {
    if component
        .tensors
        .iter()
        .any(|t| t.key == "v.token_embd.img_break")
    {
        return true;
    }
    resolve_pixtral_img_break_token_id(component).is_some()
        && find_embed_tokens_tensor(component).is_some()
}

fn find_embed_tokens_tensor(component: &Component) -> Option<&Tensor> {
    const CANDIDATES: &[&str] = &[
        "language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "token_embd.weight",
    ];
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
    component.tensors.iter().find(|t| {
        if CANDIDATES.contains(&t.key.as_str()) {
            return true;
        }
        has_composed_adapters
            && crate::lora::strip_base_layer_alias_key(&t.key)
                .as_deref()
                .is_some_and(|logical| CANDIDATES.contains(&logical))
    })
}

fn resolve_pixtral_img_break_token_id(component: &Component) -> Option<u64> {
    if let Some(id) = component
        .config
        .get("image_break_token_id")
        .and_then(Json::as_u64)
    {
        return Some(id);
    }
    if let Some(id) = component
        .config
        .get("vision_config")
        .or_else(|| component.config.get("vision_encoder"))
        .and_then(|v| v.get("image_break_token_id"))
        .and_then(Json::as_u64)
    {
        return Some(id);
    }
    // Check GGUF tokenizer token list if present in config["gguf"].
    if let Some(tokens) = component
        .config
        .get("gguf")
        .and_then(|g| g.get("tokenizer.ggml.tokens"))
        .and_then(|e| e.get("value"))
        .and_then(Json::as_array)
    {
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.as_str() == Some("[IMG_BREAK]") {
                return Some(idx as u64);
            }
        }
    }
    None
}

// --------------------------------------------------------------------------- Cache path hygiene

/// Sanitize a TensorFS component name into a safe single filename component (`[a-zA-Z0-9_-]`).
pub fn sanitize_component_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len().min(64));
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "default".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Cache path `<root>/mmproj-cache/<key>_<component>.gguf` for `ck`'s projector, keyed by
/// [`mmproj_cache_key`].
pub fn mmproj_cache_path(root: &Path, ck: &Checkpoint, component_name: &str) -> Result<PathBuf> {
    let plan = build_mmproj_plan(ck, Some(component_name))?;
    let header_bytes = encode_mmproj_header(&plan)?;
    mmproj_cache_path_with_lora(root, ck, &plan.component_name, None, &header_bytes)
}

/// Cache path under `<root>/mmproj-cache/` for a projector with `header_bytes`, keyed by
/// [`mmproj_cache_key`] (an optional baked vision-tower LoRA included).
pub fn mmproj_cache_path_with_lora(
    root: &Path,
    ck: &Checkpoint,
    component_name: &str,
    lora_fingerprint: Option<&str>,
    header_bytes: &[u8],
) -> Result<PathBuf> {
    if root.as_os_str().is_empty() {
        return Err(MmprojError::Io("executor root path must not be empty".into()));
    }
    if root
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(MmprojError::Io(format!(
            "executor root must not contain `..` components: {}",
            root.display()
        )));
    }
    let digest = ck.id().sha256.as_str();
    if digest.is_empty() || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(MmprojError::Metadata(format!(
            "checkpoint id sha256 `{digest}` is not valid hexadecimal"
        )));
    }
    if let Some(fp) = lora_fingerprint
        && (fp.is_empty() || !fp.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(MmprojError::Metadata(format!(
            "LoRA fingerprint `{fp}` is not valid hexadecimal"
        )));
    }
    let key = mmproj_cache_key(digest, component_name, lora_fingerprint, header_bytes);
    let safe_comp = sanitize_component_name(component_name);
    Ok(root.join(MMPROJ_CACHE_DIR).join(format!("{key}_{safe_comp}.gguf")))
}

// --------------------------------------------------------------------------- Planning

/// Build a deterministic [`MmprojPlan`] (GGUF v3 KV metadata + aligned tensor table) from a
/// TensorFS [`Checkpoint`] without performing any disk I/O.
pub fn build_mmproj_plan(ck: &Checkpoint, component_name: Option<&str>) -> Result<MmprojPlan> {
    let component = resolve_component(ck, component_name)?;
    let projector_kind = detect_vision_projector(component).ok_or_else(|| {
        MmprojError::Unsupported(format!(
            "component `{}` does not contain a supported vision encoder",
            component.name
        ))
    })?;

    let preproc = load_preprocessor_config(ck, component);
    match projector_kind {
        VisionProjectorKind::Qwen3VlMerger => build_qwen3vl_plan(component, preproc.as_ref()),
        VisionProjectorKind::Pixtral => build_pixtral_plan(component, preproc.as_ref()),
        VisionProjectorKind::Gemma4V => build_gemma4v_plan(component, preproc.as_ref()),
    }
}

fn resolve_component<'a>(ck: &'a Checkpoint, component_name: Option<&str>) -> Result<&'a Component> {
    match component_name {
        Some(name) => Ok(ck.component(name)?),
        None => ck
            .components()
            .first()
            .ok_or_else(|| MmprojError::Metadata("checkpoint contains no components".into())),
    }
}

fn wrap_mmproj_store_err(
    ck: &Checkpoint,
    component: &str,
    tensor_key: &str,
    err: tensorfs::store::Error,
) -> MmprojError {
    let ck_id = &ck.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => MmprojError::MissingObject(format!(
            "missing vision projector weight chunk for component {component:?}, tensor {tensor_key:?} in checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this multimodal vision model component was fetched)"
        )),
        other => MmprojError::Metadata(format!(
            "failed to read vision projector tensor {tensor_key:?} from component {component:?} in checkpoint {ck_short}: {other}"
        )),
    }
}

fn load_preprocessor_config(ck: &Checkpoint, component: &Component) -> Option<serde_json::Map<String, Json>> {
    if let Some(obj) = component
        .config
        .get("preprocessor_config")
        .and_then(Json::as_object)
    {
        return Some(obj.clone());
    }
    let suffix_matches = |key: &str, filename: &str| {
        key == filename
            || key
                .strip_suffix(filename)
                .is_some_and(|prefix| prefix.ends_with('/'))
    };
    let try_read = |comp_name: &str, candidate: &str| -> Option<serde_json::Map<String, Json>> {
        match ck.asset(comp_name, candidate) {
            Ok(bytes) => {
                if let Ok(Json::Object(mut map)) = serde_json::from_slice::<Json>(&bytes) {
                    if let Some(Json::Object(nested)) = map.remove("image_processor") {
                        for (k, v) in nested {
                            map.entry(k).or_insert(v);
                        }
                    }
                    if let Some(Json::Object(nested)) = map.remove("media_proc_cfg") {
                        for (k, v) in nested {
                            map.entry(k).or_insert(v);
                        }
                    }
                    return Some(map);
                }
            }
            Err(tensorfs::store::Error::Absent(sha)) => {
                let ck_id = &ck.id().sha256;
                let ck_short = &ck_id[..ck_id.len().min(12)];
                tracing::warn!(
                    component = %comp_name,
                    asset = candidate,
                    checkpoint = ck_short,
                    object_sha = %sha,
                    "optional vision preprocessor asset is not downloaded locally; falling back to defaults"
                );
            }
            Err(err) => {
                tracing::warn!(
                    component = %comp_name,
                    asset = candidate,
                    error = %err,
                    "failed to read optional vision preprocessor asset; falling back to defaults"
                );
            }
        }
        None
    };

    let search_component = |comp: &Component| -> Option<serde_json::Map<String, Json>> {
        for filename in ["preprocessor_config.json", "processor_config.json"] {
            if comp.assets.contains_key(filename)
                && let Some(map) = try_read(&comp.name, filename)
            {
                return Some(map);
            }
            for key in comp.assets.keys() {
                if key != filename
                    && suffix_matches(key.as_str(), filename)
                    && let Some(map) = try_read(&comp.name, key.as_str())
                {
                    return Some(map);
                }
            }
        }
        None
    };

    // 1. Check BOTH preprocessor/processor config filenames on the target component first.
    if let Some(map) = search_component(component) {
        return Some(map);
    }
    // 2. Fallback to sibling components, prioritizing `<component>_processor` then `"processor"`.
    let scoped_processor = format!("{}_processor", component.name);
    for sibling in ck
        .header()
        .components()
        .iter()
        .filter(|c| c.name != component.name && c.name == scoped_processor)
        .chain(
            ck.header()
                .components()
                .iter()
                .filter(|c| c.name != component.name && c.name == "processor"),
        )
        .chain(ck.header().components().iter().filter(|c| {
            c.name != component.name && c.name != scoped_processor && c.name != "processor"
        }))
    {
        if let Some(map) = search_component(sibling) {
            return Some(map);
        }
    }
    None
}

fn build_qwen3vl_plan(
    component: &Component,
    preproc: Option<&serde_json::Map<String, Json>>,
) -> Result<MmprojPlan> {
    let vision_cfg = component
        .config
        .get("vision_config")
        .and_then(Json::as_object)
        .ok_or_else(|| MmprojError::Metadata("missing `vision_config` object".into()))?;

    let hidden_size = req_u32(vision_cfg, &["hidden_size", "width"])?;
    let intermediate_size = req_u32(vision_cfg, &["intermediate_size"])?;
    let block_count = req_u32(vision_cfg, &["depth", "num_hidden_layers", "n_layers"])?;
    let head_count = req_u32(vision_cfg, &["num_heads", "num_attention_heads"])?;
    let patch_size = req_u32(vision_cfg, &["patch_size"])?;
    let spatial_merge_size = opt_u32(vision_cfg, &["spatial_merge_size"]).unwrap_or(2);
    if spatial_merge_size != 2 {
        return Err(MmprojError::Metadata(format!(
            "qwen3vl_merger requires spatial_merge_size == 2, got {spatial_merge_size}"
        )));
    }

    let projection_dim = opt_u32(vision_cfg, &["out_hidden_size"])
        .or_else(|| {
            component
                .config
                .get("text_config")
                .and_then(Json::as_object)
                .and_then(|tc| opt_u32(tc, &["hidden_size", "n_embd"]))
        })
        .or_else(|| {
            component
                .config
                .get("hidden_size")
                .and_then(Json::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        })
        .or_else(|| infer_text_hidden_from_gguf_kv(component))
        .ok_or_else(|| {
            MmprojError::Metadata(
                "missing projection_dim (`vision_config.out_hidden_size` or `text_config.hidden_size`)"
                    .into(),
            )
        })?;

    let image_size = opt_u32(vision_cfg, &["image_size"]).unwrap_or_else(|| {
        let num_pos = opt_u32(vision_cfg, &["num_position_embeddings"]).unwrap_or(2304);
        let grid_side = (num_pos as f64).sqrt().round() as u32;
        if grid_side > 0 && grid_side * grid_side == num_pos {
            grid_side.saturating_mul(patch_size)
        } else {
            768
        }
    });

    let eps = opt_f32(vision_cfg, &["layer_norm_eps", "rms_norm_eps"])
        .or_else(|| {
            component
                .config
                .get("text_config")
                .and_then(Json::as_object)
                .and_then(|tc| opt_f32(tc, &["rms_norm_eps", "layer_norm_eps"]))
        })
        .unwrap_or(1e-6_f32);

    let hidden_act = vision_cfg
        .get("hidden_act")
        .and_then(Json::as_str)
        .unwrap_or("gelu_pytorch_tanh");
    let (use_gelu, use_silu) = match hidden_act {
        "silu" | "swish" => (false, true),
        "quick_gelu" => (false, false),
        _ => (true, false),
    };

    let image_mean = extract_vec3_f32(preproc, "image_mean").unwrap_or(QWEN3VL_IMAGE_MEAN);
    let image_std = extract_vec3_f32(preproc, "image_std").unwrap_or(QWEN3VL_IMAGE_STD);

    let deepstack_indexes: Vec<u32> = vision_cfg
        .get("deepstack_visual_indexes")
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| {
                            MmprojError::Metadata(format!(
                                "invalid deepstack_visual_indexes entry: {v}"
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_default();

    for &idx in &deepstack_indexes {
        if idx >= block_count {
            return Err(MmprojError::Metadata(format!(
                "deepstack_visual_indexes entry {idx} exceeds block_count {block_count}"
            )));
        }
    }

    let mut is_deepstack = vec![false; block_count as usize];
    for &idx in &deepstack_indexes {
        is_deepstack[idx as usize] = true;
    }

    let model_name = resolve_model_name(component);

    let mut kv = vec![
        (
            "general.architecture".to_owned(),
            GgufValue::String("clip".to_owned()),
        ),
        (
            "general.type".to_owned(),
            GgufValue::String("mmproj".to_owned()),
        ),
        ("general.name".to_owned(), GgufValue::String(model_name)),
        (
            "general.file_type".to_owned(),
            GgufValue::Uint32(LLAMA_FTYPE_MOSTLY_F16),
        ),
        (
            "clip.has_vision_encoder".to_owned(),
            GgufValue::Bool(true),
        ),
        (
            "clip.projector_type".to_owned(),
            GgufValue::String(VisionProjectorKind::Qwen3VlMerger.gguf_projector_type().to_owned()),
        ),
    ];

    if use_gelu {
        kv.push(("clip.use_gelu".to_owned(), GgufValue::Bool(true)));
    }
    if use_silu {
        kv.push(("clip.use_silu".to_owned(), GgufValue::Bool(true)));
    }

    kv.extend([
        (
            "clip.vision.embedding_length".to_owned(),
            GgufValue::Uint32(hidden_size),
        ),
        (
            "clip.vision.feed_forward_length".to_owned(),
            GgufValue::Uint32(intermediate_size),
        ),
        (
            "clip.vision.block_count".to_owned(),
            GgufValue::Uint32(block_count),
        ),
        (
            "clip.vision.attention.head_count".to_owned(),
            GgufValue::Uint32(head_count),
        ),
        (
            "clip.vision.projection_dim".to_owned(),
            GgufValue::Uint32(projection_dim),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            GgufValue::Float32(eps),
        ),
        (
            "clip.vision.patch_size".to_owned(),
            GgufValue::Uint32(patch_size),
        ),
        (
            "clip.vision.image_size".to_owned(),
            GgufValue::Uint32(image_size),
        ),
        (
            "clip.vision.spatial_merge_size".to_owned(),
            GgufValue::Uint32(spatial_merge_size),
        ),
        (
            "clip.vision.image_mean".to_owned(),
            GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: image_mean.into_iter().map(GgufValue::Float32).collect(),
            },
        ),
        (
            "clip.vision.image_std".to_owned(),
            GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: image_std.into_iter().map(GgufValue::Float32).collect(),
            },
        ),
    ]);

    if !is_deepstack.is_empty() {
        kv.push((
            "clip.vision.is_deepstack_layers".to_owned(),
            GgufValue::Array {
                elem_type: GgufScalarType::Bool,
                values: is_deepstack.into_iter().map(GgufValue::Bool).collect(),
            },
        ));
    }

    if let Some(min_px) = extract_pixel_bound(preproc, "min_pixels", "shortest_edge") {
        kv.push((
            "clip.vision.image_min_pixels".to_owned(),
            GgufValue::Uint32(min_px),
        ));
    }
    if let Some(max_px) = extract_pixel_bound(preproc, "max_pixels", "longest_edge") {
        kv.push((
            "clip.vision.image_max_pixels".to_owned(),
            GgufValue::Uint32(max_px),
        ));
    }

    // Build tensor descriptors.
    let tensor_lookup: BTreeMap<&str, &Tensor> = component
        .tensors
        .iter()
        .map(|t| (t.key.as_str(), t))
        .collect();

    let mut specs: Vec<MmprojTensorSpec> = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut data_offset = 0u64;
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);

    for tensor in &component.tensors {
        if is_auxiliary_scale_key(&tensor.key) {
            continue;
        }
        if has_composed_adapters && crate::lora::is_composed_adapter_factor_key(&tensor.key) {
            continue;
        }
        let logical_owned = if has_composed_adapters {
            crate::lora::strip_base_layer_alias_key(&tensor.key)
        } else {
            None
        };
        let logical_key = logical_owned.as_deref().unwrap_or(tensor.key.as_str());
        let Some(mapped) = map_qwen3vl_tensor_key(logical_key, &deepstack_indexes)? else {
            continue;
        };

        let scale_key = find_companion_scale_key(tensor, &tensor_lookup);

        match mapped {
            Qwen3VlMapped::PatchEmbedWeight => {
                match tensor.shape.as_slice() {
                    [out_c, in_c, kt, kh, kw] => {
                        if *kt != 2 {
                            return Err(MmprojError::Metadata(format!(
                                "tensor `{}` has temporal_patch_size={kt}, expected 2",
                                tensor.key
                            )));
                        }
                        let ne = vec![*kw, *kh, *in_c, *out_c];
                        for (t_idx, gguf_name) in
                            [(0usize, "v.patch_embd.weight"), (1usize, "v.patch_embd.weight.1")]
                        {
                            push_tensor_spec(
                                &mut specs,
                                &mut seen_names,
                                &mut data_offset,
                                gguf_name.to_owned(),
                                tensor.key.clone(),
                                scale_key.clone(),
                                ne.clone(),
                                MmprojTargetDtype::F16,
                                TensorTransform::TemporalSplit {
                                    temporal_index: t_idx,
                                },
                            )?;
                        }
                    }
                    [out_c, in_c, kh, kw] => {
                        let ne = vec![*kw, *kh, *in_c, *out_c];
                        push_tensor_spec(
                            &mut specs,
                            &mut seen_names,
                            &mut data_offset,
                            "v.patch_embd.weight".to_owned(),
                            tensor.key.clone(),
                            scale_key,
                            ne,
                            MmprojTargetDtype::F16,
                            TensorTransform::Direct,
                        )?;
                    }
                    other => {
                        return Err(MmprojError::Metadata(format!(
                            "unexpected shape {other:?} for `{}` (expected 5D [out, in, 2, p, p] or 4D [out, in, p, p])",
                            tensor.key
                        )));
                    }
                }
            }
            Qwen3VlMapped::Single(gguf_name) => {
                if tensor.shape.is_empty() || tensor.shape.len() > 4 {
                    return Err(MmprojError::Metadata(format!(
                        "vision tensor `{}` -> `{gguf_name}` has unsupported rank {}",
                        tensor.key,
                        tensor.shape.len()
                    )));
                }
                let ne: Vec<u64> = tensor.shape.iter().rev().copied().collect();
                let target_dtype = target_dtype_for_mmproj_tensor(&gguf_name, ne.len());
                push_tensor_spec(
                    &mut specs,
                    &mut seen_names,
                    &mut data_offset,
                    gguf_name,
                    tensor.key.clone(),
                    scale_key,
                    ne,
                    target_dtype,
                    TensorTransform::Direct,
                )?;
            }
        }
    }

    // Verify required Qwen3-VL tensors are present.
    for required in [
        "v.patch_embd.weight",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "mm.0.weight",
        "mm.2.weight",
    ] {
        if !seen_names.contains(required) {
            return Err(MmprojError::Metadata(format!(
                "Qwen3-VL vision encoder in component `{}` is missing required tensor `{required}`",
                component.name
            )));
        }
    }

    Ok(MmprojPlan {
        component_name: component.name.clone(),
        projector_kind: VisionProjectorKind::Qwen3VlMerger,
        kv,
        tensors: specs,
        total_data_bytes: data_offset,
    })
}

/// Vision only, following llama.cpp b13235 conversion/gemma.py::Gemma4VisionAudioModel.
/// The E2B checkpoint also contains an independent audio tower. Do not advertise
/// audio to libmtmd or include those parameters in the image projector.
fn build_gemma4v_plan(
    component: &Component,
    preproc: Option<&serde_json::Map<String, Json>>,
) -> Result<MmprojPlan> {
    let vision = component.config.get("vision_config")
        .and_then(Json::as_object)
        .ok_or_else(|| MmprojError::Metadata("Gemma4V missing vision_config".into()))?;
    let hidden = req_u32(vision, &["hidden_size"])?;
    let ff = req_u32(vision, &["intermediate_size"])?;
    let blocks = req_u32(vision, &["num_hidden_layers"])?;
    let heads = req_u32(vision, &["num_attention_heads"])?;
    let patch = req_u32(vision, &["patch_size"])?;
    let positions = req_u32(vision, &["position_embedding_size"])?;
    let projected = component.config.get("text_config")
        .and_then(Json::as_object)
        .and_then(|cfg| opt_u32(cfg, &["hidden_size"]))
        .or_else(|| infer_text_hidden_from_gguf_kv(component))
        .ok_or_else(|| MmprojError::Metadata("Gemma4V missing text_config.hidden_size".into()))?;

    // b13235 mtmd-model.cpp fixes the vision encoder's rope theta, head
    // layout and activation. A unified Gemma4UV has a different patch layout.
    if !hidden.is_multiple_of(heads)
        || opt_u32(vision, &["head_dim"]).is_some_and(|d| d != hidden / heads)
        || opt_u32(vision, &["num_key_value_heads"]).is_some_and(|n| n != heads)
        || vision.get("hidden_activation").and_then(Json::as_str)
            .is_some_and(|s| s != "gelu_pytorch_tanh")
        || vision.get("rope_parameters").and_then(|r| r.get("rope_theta"))
            .and_then(Json::as_f64).is_some_and(|theta| theta != 100.0)
    {
        return Err(MmprojError::Unsupported("unsupported Gemma4V attention or activation".into()));
    }

    let projection = VisionProjectorKind::Gemma4V;
    let rgb = |key, fallback| GgufValue::Array {
        elem_type: GgufScalarType::Float32,
        values: extract_vec3_f32(preproc, key).unwrap_or(fallback)
            .into_iter().map(GgufValue::Float32).collect(),
    };
    let kv = vec![
        ("general.architecture".into(), GgufValue::String("clip".into())),
        ("general.type".into(), GgufValue::String("mmproj".into())),
        ("general.name".into(), GgufValue::String(resolve_model_name(component))),
        ("general.file_type".into(), GgufValue::Uint32(LLAMA_FTYPE_MOSTLY_F16)),
        ("clip.has_vision_encoder".into(), GgufValue::Bool(true)),
        ("clip.vision.projector_type".into(), GgufValue::String(projection.gguf_projector_type().into())),
        ("clip.use_gelu".into(), GgufValue::Bool(true)),
        ("clip.vision.embedding_length".into(), GgufValue::Uint32(hidden)),
        ("clip.vision.feed_forward_length".into(), GgufValue::Uint32(ff)),
        ("clip.vision.block_count".into(), GgufValue::Uint32(blocks)),
        ("clip.vision.attention.head_count".into(), GgufValue::Uint32(heads)),
        ("clip.vision.projection_dim".into(), GgufValue::Uint32(projected)),
        ("clip.vision.attention.layer_norm_epsilon".into(), GgufValue::Float32(
            opt_f32(vision, &["layer_norm_eps", "rms_norm_eps"]).unwrap_or(1e-6),
        )),
        ("clip.vision.projector.scale_factor".into(), GgufValue::Uint32(
            opt_u32(vision, &["pooling_kernel_size"]).unwrap_or(3),
        )),
        ("clip.vision.patch_size".into(), GgufValue::Uint32(patch)),
        // Required placeholder used by the reference converter for variable-resolution inputs.
        ("clip.vision.image_size".into(), GgufValue::Uint32(224)),
        // gemma4v.cpp applies 2*x - 1 after decoding an RGB image into [0,1].
        ("clip.vision.image_mean".into(), rgb("image_mean", [0.0; 3])),
        ("clip.vision.image_std".into(), rgb("image_std", [1.0; 3])),
    ];

    let lookup: BTreeMap<&str, &Tensor> =
        component.tensors.iter().map(|t| (t.key.as_str(), t)).collect();
    let composed = component.assets.contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);
    let mut source = BTreeMap::new();
    for t in &component.tensors {
        if is_auxiliary_scale_key(&t.key)
            || (composed && crate::lora::is_composed_adapter_factor_key(&t.key))
        {
            continue;
        }
        let alias = composed.then(|| crate::lora::strip_base_layer_alias_key(&t.key)).flatten();
        let name = alias.as_deref().unwrap_or(&t.key);
        let name = name.strip_prefix("model.").unwrap_or(name);
        if name.starts_with("vision_tower.") || name.starts_with("embed_vision.") {
            let name = name.replace(".linear.weight", ".weight");
            if source.insert(name.clone(), t).is_some() {
                return Err(MmprojError::Metadata(format!("duplicate Gemma4V tensor {name}")));
            }
        }
    }
    let clipped = vision.get("use_clipped_linears").and_then(Json::as_bool) == Some(true)
        || source.keys().any(|key| key.ends_with(".input_max"));
    let standardize = vision.get("standardize").and_then(Json::as_bool) == Some(true)
        || source.contains_key("vision_tower.std_scale") || source.contains_key("vision_tower.std_bias");
    let mut specs = Vec::new();
    let mut seen = HashSet::new();
    let mut offset = 0;
    let mut emit = |key: &str, name: &str, shape: &[u64], transform: TensorTransform| -> Result<()> {
        let tensor = source.remove(key)
            .ok_or_else(|| MmprojError::Metadata(format!("missing Gemma4V tensor {key}")))?;
        // HF clamp parameters are rank-zero. GGUF requires one-element vectors.
        if tensor.shape != shape && !(shape == [1] && tensor.shape.is_empty()) {
            return Err(MmprojError::Metadata(format!(
                "Gemma4V {key} has shape {:?}, expected {shape:?}", tensor.shape
            )));
        }
        let ne: Vec<u64> = match transform {
            TensorTransform::PatchRgbToPlanar => vec![patch.into(), patch.into(), 3, hidden.into()],
            _ => shape.iter().rev().copied().collect(),
        };
        let dtype = target_dtype_for_mmproj_tensor(name, ne.len());
        push_tensor_spec(
            &mut specs, &mut seen, &mut offset, name.into(), tensor.key.clone(),
            find_companion_scale_key(tensor, &lookup), ne, dtype, transform,
        )
    };
    let h = u64::from(hidden);
    let f = u64::from(ff);
    let d = u64::from(hidden / heads);
    let pixels = u64::from(patch).pow(2).checked_mul(3)
        .ok_or_else(|| MmprojError::Metadata("Gemma4V patch dimensions overflow".into()))?;
    use TensorTransform::Direct;
    emit("vision_tower.patch_embedder.input_proj.weight", "v.patch_embd.weight",
        &[h, pixels], TensorTransform::PatchRgbToPlanar)?;
    emit("vision_tower.patch_embedder.position_embedding_table", "v.position_embd.weight",
        &[2, positions.into(), h], Direct)?;
    emit("embed_vision.embedding_projection.weight", "mm.input_projection.weight",
        &[projected.into(), h], Direct)?;
    if standardize {
        emit("vision_tower.std_bias", "v.std_bias", &[h], Direct)?;
        emit("vision_tower.std_scale", "v.std_scale", &[h], Direct)?;
    }
    for layer in 0..blocks {
        let prefix = format!("vision_tower.encoder.layers.{layer}");
        let target = format!("v.blk.{layer}");
        for (hf, gguf, dim) in [
            ("input_layernorm", "ln1", h),
            ("pre_feedforward_layernorm", "ln2", h),
            ("post_attention_layernorm", "attn_post_norm", h),
            ("post_feedforward_layernorm", "ffn_post_norm", h),
            ("self_attn.q_norm", "attn_q_norm", d),
            ("self_attn.k_norm", "attn_k_norm", d),
        ] {
            emit(&format!("{prefix}.{hf}.weight"), &format!("{target}.{gguf}.weight"), &[dim], Direct)?;
        }
        // Gemma4 uses NEOX rotary order directly, with no Pixtral Q/K permutation.
        for (hf, gguf, shape) in [
            ("self_attn.q_proj", "attn_q", [h, h]),
            ("self_attn.k_proj", "attn_k", [h, h]),
            ("self_attn.v_proj", "attn_v", [h, h]),
            ("self_attn.o_proj", "attn_out", [h, h]),
            ("mlp.gate_proj", "ffn_gate", [f, h]),
            ("mlp.up_proj", "ffn_up", [f, h]),
            ("mlp.down_proj", "ffn_down", [h, f]),
        ] {
            emit(&format!("{prefix}.{hf}.weight"), &format!("{target}.{gguf}.weight"), &shape, Direct)?;
            if clipped {
                for bound in ["input_min", "input_max", "output_min", "output_max"] {
                    emit(&format!("{prefix}.{hf}.{bound}"), &format!("{target}.{gguf}.{bound}"), &[1], Direct)?;
                }
            }
        }
    }
    if let Some(key) = source.keys().next() {
        return Err(MmprojError::Unsupported(format!("unmapped Gemma4V tensor {key}")));
    }
    Ok(MmprojPlan {
        component_name: component.name.clone(),
        projector_kind: projection,
        kv,
        tensors: specs,
        total_data_bytes: offset,
    })
}

fn build_pixtral_plan(
    component: &Component,
    preproc: Option<&serde_json::Map<String, Json>>,
) -> Result<MmprojPlan> {
    let vision_cfg = component
        .config
        .get("vision_config")
        .or_else(|| component.config.get("vision_encoder"))
        .and_then(Json::as_object)
        .ok_or_else(|| MmprojError::Metadata("missing `vision_config` object".into()))?;

    let hidden_size = req_u32(vision_cfg, &["hidden_size", "width"])?;
    let intermediate_size = req_u32(vision_cfg, &["intermediate_size"])?;
    let block_count = req_u32(vision_cfg, &["num_hidden_layers", "n_layers", "depth"])?;
    let head_count = req_u32(vision_cfg, &["num_attention_heads", "num_heads"])?;
    let patch_size = req_u32(vision_cfg, &["patch_size"])?;
    let image_size = req_u32(vision_cfg, &["image_size"])?;
    let eps = opt_f32(vision_cfg, &["layer_norm_eps", "norm_eps"]).unwrap_or(1e-5_f32);
    let spatial_merge_size = component
        .config
        .get("spatial_merge_size")
        .and_then(Json::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .or_else(|| opt_u32(vision_cfg, &["spatial_merge_size"]));

    let projection_dim = component
        .config
        .get("text_config")
        .and_then(Json::as_object)
        .and_then(|tc| opt_u32(tc, &["hidden_size", "n_embd"]))
        .or_else(|| {
            component
                .config
                .get("hidden_size")
                .and_then(Json::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        })
        .or_else(|| infer_text_hidden_from_gguf_kv(component))
        .ok_or_else(|| {
            MmprojError::Metadata(
                "missing projection_dim (`text_config.hidden_size`) for Pixtral vision encoder"
                    .into(),
            )
        })?;

    let hidden_act = vision_cfg
        .get("hidden_act")
        .and_then(Json::as_str)
        .unwrap_or("silu");
    let (use_gelu, use_silu) = match hidden_act {
        "gelu" | "gelu_pytorch_tanh" => (true, false),
        _ => (false, true),
    };

    let image_mean = extract_vec3_f32(preproc, "image_mean").unwrap_or(PIXTRAL_IMAGE_MEAN);
    let image_std = extract_vec3_f32(preproc, "image_std").unwrap_or(PIXTRAL_IMAGE_STD);
    let model_name = resolve_model_name(component);

    let mut kv = vec![
        (
            "general.architecture".to_owned(),
            GgufValue::String("clip".to_owned()),
        ),
        (
            "general.type".to_owned(),
            GgufValue::String("mmproj".to_owned()),
        ),
        ("general.name".to_owned(), GgufValue::String(model_name)),
        (
            "general.file_type".to_owned(),
            GgufValue::Uint32(LLAMA_FTYPE_MOSTLY_F16),
        ),
        (
            "clip.has_vision_encoder".to_owned(),
            GgufValue::Bool(true),
        ),
        (
            "clip.projector_type".to_owned(),
            GgufValue::String(VisionProjectorKind::Pixtral.gguf_projector_type().to_owned()),
        ),
    ];
    if use_silu {
        kv.push(("clip.use_silu".to_owned(), GgufValue::Bool(true)));
    }
    if use_gelu {
        kv.push(("clip.use_gelu".to_owned(), GgufValue::Bool(true)));
    }
    kv.extend([
        (
            "clip.vision.embedding_length".to_owned(),
            GgufValue::Uint32(hidden_size),
        ),
        (
            "clip.vision.feed_forward_length".to_owned(),
            GgufValue::Uint32(intermediate_size),
        ),
        (
            "clip.vision.block_count".to_owned(),
            GgufValue::Uint32(block_count),
        ),
        (
            "clip.vision.attention.head_count".to_owned(),
            GgufValue::Uint32(head_count),
        ),
        (
            "clip.vision.projection_dim".to_owned(),
            GgufValue::Uint32(projection_dim),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            GgufValue::Float32(eps),
        ),
        (
            "clip.vision.patch_size".to_owned(),
            GgufValue::Uint32(patch_size),
        ),
        (
            "clip.vision.image_size".to_owned(),
            GgufValue::Uint32(image_size),
        ),
        (
            "clip.vision.image_mean".to_owned(),
            GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: image_mean.into_iter().map(GgufValue::Float32).collect(),
            },
        ),
        (
            "clip.vision.image_std".to_owned(),
            GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: image_std.into_iter().map(GgufValue::Float32).collect(),
            },
        ),
    ]);
    if let Some(merge_size) = spatial_merge_size {
        kv.push((
            "clip.vision.spatial_merge_size".to_owned(),
            GgufValue::Uint32(merge_size),
        ));
    }

    let tensor_lookup: BTreeMap<&str, &Tensor> = component
        .tensors
        .iter()
        .map(|t| (t.key.as_str(), t))
        .collect();

    let mut specs: Vec<MmprojTensorSpec> = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut data_offset = 0u64;
    let has_composed_adapters = component
        .assets
        .contains_key(crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET);

    for tensor in &component.tensors {
        if is_auxiliary_scale_key(&tensor.key) {
            continue;
        }
        if has_composed_adapters && crate::lora::is_composed_adapter_factor_key(&tensor.key) {
            continue;
        }
        let logical_owned = if has_composed_adapters {
            crate::lora::strip_base_layer_alias_key(&tensor.key)
        } else {
            None
        };
        let logical_key = logical_owned.as_deref().unwrap_or(tensor.key.as_str());
        let Some((gguf_name, needs_qk_permute)) = map_pixtral_tensor_key(logical_key) else {
            continue;
        };
        if tensor.shape.is_empty() || tensor.shape.len() > 4 {
            return Err(MmprojError::Metadata(format!(
                "Pixtral vision tensor `{}` -> `{gguf_name}` has unsupported rank {}",
                tensor.key,
                tensor.shape.len()
            )));
        }
        let ne: Vec<u64> = tensor.shape.iter().rev().copied().collect();
        let target_dtype = target_dtype_for_mmproj_tensor(&gguf_name, ne.len());
        let scale_key = find_companion_scale_key(tensor, &tensor_lookup);
        let transform = if needs_qk_permute {
            TensorTransform::PermuteQk {
                heads: u64::from(head_count),
            }
        } else {
            TensorTransform::Direct
        };
        push_tensor_spec(
            &mut specs,
            &mut seen_names,
            &mut data_offset,
            gguf_name,
            tensor.key.clone(),
            scale_key,
            ne,
            target_dtype,
            transform,
        )?;
    }

    // Pixtral requires `v.token_embd.img_break`; extract single row from `embed_tokens` if absent.
    if !seen_names.contains("v.token_embd.img_break") {
        let row_index = resolve_pixtral_img_break_token_id(component).ok_or_else(|| {
            MmprojError::Metadata(
                "Pixtral vision encoder requires `v.token_embd.img_break` or `image_break_token_id`"
                    .into(),
            )
        })?;
        let embed_tensor = find_embed_tokens_tensor(component).ok_or_else(|| {
            MmprojError::Metadata(
                "Pixtral vision encoder missing `embed_tokens.weight` for `[IMG_BREAK]` row extraction"
                    .into(),
            )
        })?;
        if embed_tensor.shape.len() != 2 {
            return Err(MmprojError::Metadata(format!(
                "Pixtral `{}` must be 2D [vocab, hidden], got {:?}",
                embed_tensor.key, embed_tensor.shape
            )));
        }
        let (vocab, hidden) = (embed_tensor.shape[0], embed_tensor.shape[1]);
        if row_index >= vocab {
            return Err(MmprojError::Metadata(format!(
                "Pixtral image_break_token_id {row_index} out of range for vocab {vocab}"
            )));
        }
        push_tensor_spec(
            &mut specs,
            &mut seen_names,
            &mut data_offset,
            "v.token_embd.img_break".to_owned(),
            embed_tensor.key.clone(),
            None,
            vec![hidden],
            MmprojTargetDtype::F32,
            TensorTransform::EmbeddingRow { row_index },
        )?;
    }

    for required in ["v.patch_embd.weight", "mm.1.weight", "mm.2.weight", "v.token_embd.img_break"] {
        if !seen_names.contains(required) {
            return Err(MmprojError::Metadata(format!(
                "Pixtral vision encoder in component `{}` is missing required tensor `{required}`",
                component.name
            )));
        }
    }

    Ok(MmprojPlan {
        component_name: component.name.clone(),
        projector_kind: VisionProjectorKind::Pixtral,
        kv,
        tensors: specs,
        total_data_bytes: data_offset,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_tensor_spec(
    specs: &mut Vec<MmprojTensorSpec>,
    seen_names: &mut HashSet<String>,
    data_offset: &mut u64,
    gguf_name: String,
    source_key: String,
    scale_key: Option<String>,
    ne: Vec<u64>,
    target_dtype: MmprojTargetDtype,
    transform: TensorTransform,
) -> Result<()> {
    if !seen_names.insert(gguf_name.clone()) {
        return Err(MmprojError::Metadata(format!(
            "duplicate mmproj GGUF tensor name `{gguf_name}` (from `{source_key}`)"
        )));
    }
    let numel = ne
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| MmprojError::Metadata(format!("shape overflow for `{gguf_name}`")))?;
    let nbytes = numel
        .checked_mul(target_dtype.elem_bytes())
        .ok_or_else(|| MmprojError::Metadata(format!("byte length overflow for `{gguf_name}`")))?;
    let offset = *data_offset;
    let end = offset
        .checked_add(nbytes)
        .ok_or_else(|| MmprojError::Metadata(format!("data offset overflow for `{gguf_name}`")))?;
    *data_offset = end.next_multiple_of(GGUF_DEFAULT_ALIGNMENT);

    specs.push(MmprojTensorSpec {
        gguf_name,
        source_key,
        scale_key,
        ne,
        target_dtype,
        nbytes,
        data_offset: offset,
        transform,
    });
    Ok(())
}

/// Match `llama.cpp` `conversion/base.py::_tensor_requires_f32`:
/// - All 1D tensors (`bias`, `ln1`, `ln2`, `post_ln`, `deepstack.*.norm`, `img_break`) -> `F32`
/// - `v.position_embd.weight` (`ggml_interpolate` + `ggml_add` require `F32`) -> `F32`
/// - All 2D/4D `.weight` tensors -> `F16`
fn target_dtype_for_mmproj_tensor(gguf_name: &str, rank: usize) -> MmprojTargetDtype {
    if rank <= 1 || gguf_name == "v.position_embd.weight" || !gguf_name.ends_with(".weight") {
        MmprojTargetDtype::F32
    } else {
        MmprojTargetDtype::F16
    }
}

enum Qwen3VlMapped {
    PatchEmbedWeight,
    Single(String),
}

fn map_qwen3vl_tensor_key(
    key: &str,
    deepstack_indexes: &[u32],
) -> Result<Option<Qwen3VlMapped>> {
    // Already-GGUF vision names (e.g., pre-mapped components).
    if key == "v.patch_embd.weight" {
        return Ok(Some(Qwen3VlMapped::PatchEmbedWeight));
    }
    if key == "v.patch_embd.weight.1"
        || key == "v.patch_embd.bias"
        || key == "v.position_embd.weight"
        || key.starts_with("v.blk.")
        || key.starts_with("v.post_ln.")
        || key.starts_with("v.deepstack.")
        || key.starts_with("mm.0.")
        || key.starts_with("mm.2.")
    {
        return Ok(Some(Qwen3VlMapped::Single(key.to_owned())));
    }

    let Some(rest) = key
        .strip_prefix("model.visual.")
        .or_else(|| key.strip_prefix("visual."))
    else {
        return Ok(None);
    };

    if rest == "patch_embed.proj.weight" {
        return Ok(Some(Qwen3VlMapped::PatchEmbedWeight));
    }
    if rest == "patch_embed.proj.bias" {
        return Ok(Some(Qwen3VlMapped::Single("v.patch_embd.bias".to_owned())));
    }
    if rest == "pos_embed.weight" {
        return Ok(Some(Qwen3VlMapped::Single(
            "v.position_embd.weight".to_owned(),
        )));
    }

    if let Some(after_blk) = rest.strip_prefix("blocks.") {
        let Some((bid_str, tail)) = after_blk.split_once('.') else {
            return Ok(None);
        };
        if bid_str.is_empty() || !bid_str.bytes().all(|b| b.is_ascii_digit()) {
            return Ok(None);
        }
        let mapped_tail = match tail {
            "norm1.weight" => "ln1.weight",
            "norm1.bias" => "ln1.bias",
            "norm2.weight" => "ln2.weight",
            "norm2.bias" => "ln2.bias",
            "attn.qkv.weight" => "attn_qkv.weight",
            "attn.qkv.bias" => "attn_qkv.bias",
            "attn.proj.weight" => "attn_out.weight",
            "attn.proj.bias" => "attn_out.bias",
            "mlp.linear_fc1.weight" => "ffn_up.weight",
            "mlp.linear_fc1.bias" => "ffn_up.bias",
            "mlp.linear_fc2.weight" => "ffn_down.weight",
            "mlp.linear_fc2.bias" => "ffn_down.bias",
            _ => return Ok(None),
        };
        return Ok(Some(Qwen3VlMapped::Single(format!(
            "v.blk.{bid_str}.{mapped_tail}"
        ))));
    }

    if let Some(after_merger) = rest.strip_prefix("merger.") {
        let mapped = match after_merger {
            "norm.weight" => "v.post_ln.weight",
            "norm.bias" => "v.post_ln.bias",
            "linear_fc1.weight" => "mm.0.weight",
            "linear_fc1.bias" => "mm.0.bias",
            "linear_fc2.weight" => "mm.2.weight",
            "linear_fc2.bias" => "mm.2.bias",
            _ => return Ok(None),
        };
        return Ok(Some(Qwen3VlMapped::Single(mapped.to_owned())));
    }

    if let Some(after_ds) = rest.strip_prefix("deepstack_merger_list.") {
        let Some((idx_str, tail)) = after_ds.split_once('.') else {
            return Ok(None);
        };
        let list_idx: usize = idx_str.parse().map_err(|_| {
            MmprojError::Metadata(format!("invalid deepstack list index in `{key}`"))
        })?;
        let abs_layer = *deepstack_indexes.get(list_idx).ok_or_else(|| {
            MmprojError::Metadata(format!(
                "tensor `{key}` references deepstack index {list_idx}, but vision_config.deepstack_visual_indexes has only {} entries",
                deepstack_indexes.len()
            ))
        })?;
        let mapped_tail = match tail {
            "norm.weight" => "norm.weight",
            "norm.bias" => "norm.bias",
            "linear_fc1.weight" => "fc1.weight",
            "linear_fc1.bias" => "fc1.bias",
            "linear_fc2.weight" => "fc2.weight",
            "linear_fc2.bias" => "fc2.bias",
            _ => return Ok(None),
        };
        return Ok(Some(Qwen3VlMapped::Single(format!(
            "v.deepstack.{abs_layer}.{mapped_tail}"
        ))));
    }

    Ok(None)
}

fn map_pixtral_tensor_key(key: &str) -> Option<(String, bool)> {
    // Already-GGUF names: preserve without double-permuting Q/K.
    if key == "v.patch_embd.weight"
        || key == "v.pre_ln.weight"
        || key == "v.token_embd.img_break"
        || key.starts_with("v.blk.")
        || key.starts_with("mm.1.")
        || key.starts_with("mm.2.")
        || key.starts_with("mm.input_norm.")
        || key.starts_with("mm.patch_merger.")
    {
        return Some((key.to_owned(), false));
    }

    match key {
        "vision_tower.patch_conv.weight" => return Some(("v.patch_embd.weight".to_owned(), false)),
        "vision_tower.ln_pre.weight" => return Some(("v.pre_ln.weight".to_owned(), false)),
        "multi_modal_projector.norm.weight" => {
            return Some(("mm.input_norm.weight".to_owned(), false));
        }
        "multi_modal_projector.patch_merger.merging_layer.weight" => {
            return Some(("mm.patch_merger.weight".to_owned(), false));
        }
        "multi_modal_projector.linear_1.weight" => return Some(("mm.1.weight".to_owned(), false)),
        "multi_modal_projector.linear_1.bias" => return Some(("mm.1.bias".to_owned(), false)),
        "multi_modal_projector.linear_2.weight" => return Some(("mm.2.weight".to_owned(), false)),
        "multi_modal_projector.linear_2.bias" => return Some(("mm.2.bias".to_owned(), false)),
        _ => {}
    }

    if let Some(after) = key.strip_prefix("vision_tower.transformer.layers.") {
        let (bid_str, tail) = after.split_once('.')?;
        if bid_str.is_empty() || !bid_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let (mapped_tail, permute) = match tail {
            "attention_norm.weight" => ("ln1.weight", false),
            "attention.q_proj.weight" => ("attn_q.weight", true),
            "attention.q_proj.bias" => ("attn_q.bias", true),
            "attention.k_proj.weight" => ("attn_k.weight", true),
            "attention.k_proj.bias" => ("attn_k.bias", true),
            "attention.v_proj.weight" => ("attn_v.weight", false),
            "attention.v_proj.bias" => ("attn_v.bias", false),
            "attention.o_proj.weight" => ("attn_out.weight", false),
            "attention.o_proj.bias" => ("attn_out.bias", false),
            "ffn_norm.weight" => ("ln2.weight", false),
            "feed_forward.gate_proj.weight" => ("ffn_gate.weight", false),
            "feed_forward.up_proj.weight" => ("ffn_up.weight", false),
            "feed_forward.down_proj.weight" => ("ffn_down.weight", false),
            _ => return None,
        };
        return Some((format!("v.blk.{bid_str}.{mapped_tail}"), permute));
    }

    None
}

fn is_auxiliary_scale_key(key: &str) -> bool {
    key.ends_with(".weight_scale")
        || key.ends_with(".weight_scale_inv")
        || key.ends_with(".scale_weight")
        || key.ends_with(".scale_input")
        || key.ends_with(".input_scale")
        || key.ends_with(".comfy_quant")
}

fn find_companion_scale_key(
    tensor: &Tensor,
    lookup: &BTreeMap<&str, &Tensor>,
) -> Option<String> {
    if !matches!(tensor.body, Body::Data(_)) {
        return None;
    }
    if !matches!(tensor.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2 | Dtype::I8) {
        return None;
    }
    let stem = tensor.key.strip_suffix(".weight")?;
    let logical_stem = stem.strip_suffix(".base_layer");
    for base in std::iter::once(stem).chain(logical_stem) {
        for suffix in [".weight_scale", ".weight_scale_inv", ".scale_weight"] {
            let cand = format!("{base}{suffix}");
            if lookup.contains_key(cand.as_str()) {
                return Some(cand);
            }
        }
    }
    None
}

// --------------------------------------------------------------------------- Streaming synthesis & cache

/// Ensure a valid, cached `mmproj` GGUF v3 file exists under `<root>/mmproj-cache/` for `ck`
/// and return its canonical validated path.
///
/// Reuses an existing cached file without rewriting when its path passes
/// [`MtmdVisionContext::validate_mmproj_path`] and its GGUF v3 header matches the plan's
/// tensor/KV counts and total file size.
pub fn ensure_cached_mmproj(
    ck: &Checkpoint,
    component_name: Option<&str>,
    root: &Path,
) -> Result<MmprojSynthesisResult> {
    ensure_cached_mmproj_with_lora(ck, component_name, None, root)
}

/// Ensure a valid, cached `mmproj` GGUF v3 file exists under `<root>/mmproj-cache/` for `ck`,
/// baking any matching vision-tower PEFT LoRA deltas from `lora` in FP32 and isolating the
/// cache filename by LoRA fingerprint when any vision tensor matches.
pub fn ensure_cached_mmproj_with_lora(
    ck: &Checkpoint,
    component_name: Option<&str>,
    lora: Option<&crate::lora::LoraOverlay>,
    root: &Path,
) -> Result<MmprojSynthesisResult> {
    let plan = build_mmproj_plan(ck, component_name)?;
    let active_lora = lora.filter(|overlay| {
        plan.tensors
            .iter()
            .any(|spec| overlay.matches_key(&spec.source_key))
    });
    let header_bytes = encode_mmproj_header(&plan)?;
    let dest = mmproj_cache_path_with_lora(
        root,
        ck,
        &plan.component_name,
        active_lora.map(crate::lora::LoraOverlay::weights_fingerprint),
        &header_bytes,
    )?;
    let expected_total_len = (header_bytes.len() as u64)
        .checked_add(plan.total_data_bytes)
        .ok_or_else(|| MmprojError::Metadata("mmproj total file length overflow".into()))?;

    let cache_dir = root.join(MMPROJ_CACHE_DIR);
    let cache_cfg = MmprojCacheConfig::default();

    if let Some(hit) = try_validate_cached_file(&dest, &plan, &header_bytes, expected_total_len) {
        let _ = prune_mmproj_cache(&cache_dir, Some(&hit.path), &cache_cfg);
        return Ok(hit);
    }

    let _ = cleanup_stale_temp_files_at(&cache_dir, SystemTime::now(), STALE_MMPROJ_TMP_AGE);
    ensure_mmproj_disk_space_with_free(
        &cache_dir,
        Some(&dest),
        expected_total_len,
        &cache_cfg,
        default_free_space_bytes,
    )?;

    let res = write_mmproj_atomic(
        ck,
        &plan,
        active_lora,
        &header_bytes,
        &dest,
        expected_total_len,
    )?;
    touch_mmproj_lru_mtime(&res.path);
    let _ = prune_mmproj_cache(&cache_dir, Some(&res.path), &cache_cfg);
    Ok(res)
}

/// Synthesize an `mmproj` GGUF v3 file atomically to `dest_path` (always writing fresh via temp
/// file + rename + `O_NOFOLLOW`, then validating with [`MtmdVisionContext::validate_mmproj_path`]).
pub fn synthesize_mmproj_file(
    ck: &Checkpoint,
    component_name: Option<&str>,
    dest_path: &Path,
) -> Result<MmprojSynthesisResult> {
    if dest_path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(MmprojError::Io(format!(
            "refusing mmproj destination containing `..`: {}",
            dest_path.display()
        )));
    }
    let plan = build_mmproj_plan(ck, component_name)?;
    let header_bytes = encode_mmproj_header(&plan)?;
    let expected_total_len = (header_bytes.len() as u64)
        .checked_add(plan.total_data_bytes)
        .ok_or_else(|| MmprojError::Metadata("mmproj total file length overflow".into()))?;
    write_mmproj_atomic(ck, &plan, None, &header_bytes, dest_path, expected_total_len)
}

fn try_validate_cached_file(
    dest: &Path,
    plan: &MmprojPlan,
    header_bytes: &[u8],
    expected_total_len: u64,
) -> Option<MmprojSynthesisResult> {
    let canonical = MtmdVisionContext::validate_mmproj_path(dest).ok()?;
    let meta = fs::metadata(&canonical).ok()?;
    if meta.len() != expected_total_len || !cached_header_matches(&canonical, header_bytes) {
        return None;
    }
    touch_mmproj_lru_mtime(&canonical);
    Some(MmprojSynthesisResult {
        path: canonical,
        cache_hit: true,
        projector_kind: plan.projector_kind,
        kv_count: plan.kv.len(),
        tensor_count: plan.tensors.len(),
        bytes_on_disk: meta.len(),
    })
}

/// Encode the complete 32-byte-aligned GGUF v3 header (magic, version, KV pairs, tensor info).
pub fn encode_mmproj_header(plan: &MmprojPlan) -> Result<Vec<u8>> {
    let align = GGUF_DEFAULT_ALIGNMENT;
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(plan.tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(plan.kv.len() as u64).to_le_bytes());

    for (key, val) in &plan.kv {
        write_gguf_string(key, &mut out);
        out.extend_from_slice(&val.wire_tag().to_le_bytes());
        val.write_gguf_payload(&mut out);
    }

    for spec in &plan.tensors {
        write_gguf_string(&spec.gguf_name, &mut out);
        out.extend_from_slice(&(spec.ne.len() as u32).to_le_bytes());
        for &d in &spec.ne {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&spec.target_dtype.ggml_type_id().to_le_bytes());
        out.extend_from_slice(&spec.data_offset.to_le_bytes());
    }

    let padded = (out.len() as u64).next_multiple_of(align) as usize;
    out.resize(padded, 0);
    Ok(out)
}

/// RAII guard that removes a temporary file unless explicitly disarmed after atomic rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Maximum number of vision tensors encoded in parallel per batch in [`write_mmproj_atomic`].
const MMPROJ_PARALLEL_BATCH_MAX_TENSORS: usize = 32;
/// Maximum combined encoded output byte budget per parallel batch (256 MiB) to bound peak RAM.
const MMPROJ_PARALLEL_BATCH_MAX_BYTES: u64 = 256 * 1024 * 1024;

fn write_encoded_mmproj_tensor(
    writer: &mut BufWriter<File>,
    spec: &MmprojTensorSpec,
    encoded_bytes: &[u8],
    pad_zeros: &[u8; GGUF_DEFAULT_ALIGNMENT as usize],
    written_data: &mut u64,
) -> Result<()> {
    if *written_data != spec.data_offset {
        return Err(MmprojError::Io(format!(
            "internal alignment drift before `{}`: wrote {}, expected {}",
            spec.gguf_name, *written_data, spec.data_offset
        )));
    }
    if encoded_bytes.len() as u64 != spec.nbytes {
        return Err(MmprojError::Metadata(format!(
            "encoded `{}` byte length {} does not match planned {}",
            spec.gguf_name,
            encoded_bytes.len(),
            spec.nbytes
        )));
    }

    writer
        .write_all(encoded_bytes)
        .map_err(|e| MmprojError::Io(format!("write tensor `{}`: {e}", spec.gguf_name)))?;
    *written_data = written_data
        .checked_add(spec.nbytes)
        .ok_or_else(|| MmprojError::Io("written byte counter overflow".into()))?;

    let aligned_end = written_data.next_multiple_of(GGUF_DEFAULT_ALIGNMENT);
    let pad_len = (aligned_end - *written_data) as usize;
    if pad_len > 0 {
        writer
            .write_all(&pad_zeros[..pad_len])
            .map_err(|e| MmprojError::Io(format!("write alignment padding: {e}")))?;
        *written_data = aligned_end;
    }
    Ok(())
}

fn write_mmproj_atomic(
    ck: &Checkpoint,
    plan: &MmprojPlan,
    lora: Option<&crate::lora::LoraOverlay>,
    header_bytes: &[u8],
    dest: &Path,
    expected_total_len: u64,
) -> Result<MmprojSynthesisResult> {
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    write_mmproj_atomic_with_threads(
        ck,
        plan,
        lora,
        header_bytes,
        dest,
        expected_total_len,
        max_threads,
    )
}

fn write_mmproj_atomic_with_threads(
    ck: &Checkpoint,
    plan: &MmprojPlan,
    lora: Option<&crate::lora::LoraOverlay>,
    header_bytes: &[u8],
    dest: &Path,
    expected_total_len: u64,
    max_threads: usize,
) -> Result<MmprojSynthesisResult> {
    let parent = dest.parent().ok_or_else(|| {
        MmprojError::Io(format!("mmproj destination has no parent dir: {}", dest.display()))
    })?;
    fs::create_dir_all(parent).map_err(|e| {
        MmprojError::Io(format!("create mmproj cache dir `{}`: {e}", parent.display()))
    })?;

    // Refuse symlinks on both the cache directory itself and any pre-existing destination path.
    if let Ok(meta) = fs::symlink_metadata(parent)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing symlinked mmproj cache directory `{}`",
            parent.display()
        )));
    }
    if let Ok(meta) = fs::symlink_metadata(dest)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing to overwrite symlinked mmproj file `{}`",
            dest.display()
        )));
    }

    let (tmp_path, file) = create_unique_temp_file_no_symlink(parent)?;
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    writer
        .write_all(header_bytes)
        .map_err(|e| MmprojError::Io(format!("write mmproj header: {e}")))?;

    let mut written_data = 0u64;
    let mut staging_bytes: Vec<u8> = Vec::new();
    let pad_zeros = [0u8; GGUF_DEFAULT_ALIGNMENT as usize];
    let mut cursor = 0usize;

    while cursor < plan.tensors.len() {
        let mut batch_end = cursor + 1;
        let mut batch_bytes = plan.tensors[cursor].nbytes;
        if max_threads > 1 {
            while batch_end < plan.tensors.len()
                && (batch_end - cursor) < MMPROJ_PARALLEL_BATCH_MAX_TENSORS
            {
                let next_bytes = plan.tensors[batch_end].nbytes;
                if batch_bytes.saturating_add(next_bytes) > MMPROJ_PARALLEL_BATCH_MAX_BYTES {
                    break;
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_end += 1;
            }
        }
        let batch = &plan.tensors[cursor..batch_end];
        cursor = batch_end;

        if batch.len() == 1 || max_threads <= 1 {
            for spec in batch {
                encode_tensor_into(
                    ck,
                    &plan.component_name,
                    spec,
                    lora,
                    max_threads > 1,
                    &mut staging_bytes,
                )?;
                write_encoded_mmproj_tensor(
                    &mut writer,
                    spec,
                    &staging_bytes,
                    &pad_zeros,
                    &mut written_data,
                )?;
            }
        } else {
            let workers = max_threads.min(batch.len());
            let next_idx = AtomicUsize::new(0);
            let component_name = plan.component_name.as_str();
            let mut per_worker: Vec<Vec<(usize, Result<Vec<u8>>)>> =
                (0..workers).map(|_| Vec::new()).collect();

            std::thread::scope(|scope| {
                for out_vec in &mut per_worker {
                    let next_ref = &next_idx;
                    scope.spawn(move || {
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= batch.len() {
                                break;
                            }
                            let spec = &batch[idx];
                            let cap = usize::try_from(spec.nbytes).unwrap_or(0);
                            let mut buf = Vec::with_capacity(cap);
                            let res = encode_tensor_into(
                                ck,
                                component_name,
                                spec,
                                lora,
                                false,
                                &mut buf,
                            )
                            .map(|()| buf);
                            out_vec.push((idx, res));
                        }
                    });
                }
            });

            let mut ordered: Vec<Option<Result<Vec<u8>>>> =
                (0..batch.len()).map(|_| None).collect();
            for worker_results in per_worker {
                for (idx, res) in worker_results {
                    ordered[idx] = Some(res);
                }
            }

            for (spec, slot) in batch.iter().zip(ordered.into_iter()) {
                let encoded = slot.ok_or_else(|| {
                    MmprojError::Io(format!(
                        "internal error: missing encoded batch result for `{}`",
                        spec.gguf_name
                    ))
                })??;
                write_encoded_mmproj_tensor(
                    &mut writer,
                    spec,
                    &encoded,
                    &pad_zeros,
                    &mut written_data,
                )?;
            }
        }
    }

    writer
        .flush()
        .map_err(|e| MmprojError::Io(format!("flush mmproj temp file: {e}")))?;
    let file = writer
        .into_inner()
        .map_err(|e| MmprojError::Io(format!("finish mmproj writer: {}", e.error())))?;
    // Regenerable cache file backed by TensorFS: verify exact written length in memory and
    // commit via atomic rename without blocking 1-4 s on `fdatasync`.
    drop(file);
    let total_written = (header_bytes.len() as u64).saturating_add(written_data);
    if total_written != expected_total_len {
        return Err(MmprojError::Io(format!(
            "synthesized mmproj written length mismatch: expected {expected_total_len}, wrote {total_written}"
        )));
    }

    // Double-check destination is not a symlink right before rename.
    if let Ok(meta) = fs::symlink_metadata(dest)
        && meta.file_type().is_symlink()
    {
        return Err(MmprojError::Io(format!(
            "refusing to rename mmproj over symlink `{}`",
            dest.display()
        )));
    }

    fs::rename(&tmp_path, dest).map_err(|e| {
        MmprojError::Io(format!(
            "atomically rename `{}` -> `{}`: {e}",
            tmp_path.display(),
            dest.display()
        ))
    })?;
    guard.disarm();

    let canonical = MtmdVisionContext::validate_mmproj_path(dest)?;
    let bytes_on_disk = fs::metadata(&canonical)
        .map_err(|e| MmprojError::Io(format!("stat cached mmproj `{}`: {e}", canonical.display())))?
        .len();
    if bytes_on_disk != expected_total_len {
        return Err(MmprojError::Io(format!(
            "synthesized mmproj size mismatch: expected {expected_total_len}, got {bytes_on_disk}"
        )));
    }

    Ok(MmprojSynthesisResult {
        path: canonical,
        cache_hit: false,
        projector_kind: plan.projector_kind,
        kv_count: plan.kv.len(),
        tensor_count: plan.tensors.len(),
        bytes_on_disk,
    })
}

fn create_unique_temp_file_no_symlink(dir: &Path) -> Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".tmp-mmproj-{pid}-{seq}.gguf"));

        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);

        match platform::durable::open_nofollow(&path, &opts).map_err(io::Error::from) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(MmprojError::Io(format!(
                    "create temp mmproj file `{}`: {e}",
                    path.display()
                )));
            }
        }
    }
    Err(MmprojError::Io(format!(
        "exhausted unique temp filenames in `{}`",
        dir.display()
    )))
}

// --------------------------------------------------------------------------- Tensor reading & conversion

fn encode_tensor_into(
    ck: &Checkpoint,
    component_name: &str,
    spec: &MmprojTensorSpec,
    lora: Option<&crate::lora::LoraOverlay>,
    allow_lora_parallel: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    let tensor = ck.tensor(component_name, &spec.source_key)?;

    match spec.transform {
        TensorTransform::EmbeddingRow { row_index } => {
            let row_f32 = read_embedding_row_f32(ck, component_name, tensor, row_index)?;
            write_f32_slice_as_target(&row_f32, spec.target_dtype, out);
            return Ok(());
        }
        TensorTransform::TemporalSplit { temporal_index } => {
            let raw = ck
        .read(component_name, &spec.source_key)
        .map_err(|e| wrap_mmproj_store_err(ck, component_name, &spec.source_key, e))?;
            let mut floats = decode_logical_bytes_to_f32(&tensor.dtype, &raw, &spec.source_key)?;
            apply_optional_scale(ck, component_name, spec, &tensor.shape, &mut floats)?;
            let [out_c, in_c, kt, kh, kw] = tensor.shape.as_slice() else {
                return Err(MmprojError::Metadata(format!(
                    "expected 5D shape for temporal split on `{}`, got {:?}",
                    spec.source_key, tensor.shape
                )));
            };
            if *kt != 2 || temporal_index >= 2 {
                return Err(MmprojError::Metadata(format!(
                    "invalid temporal split kt={kt}, index={temporal_index} for `{}`",
                    spec.source_key
                )));
            }
            let spatial = (*kh * *kw) as usize;
            let pairs = (*out_c * *in_c) as usize;
            let expected_elems = pairs * 2 * spatial;
            if floats.len() != expected_elems {
                return Err(MmprojError::Metadata(format!(
                    "tensor `{}` decoded {} elements, expected {expected_elems}",
                    spec.source_key,
                    floats.len()
                )));
            }
            out.clear();
            out.reserve(spec.nbytes as usize);
            for pair_idx in 0..pairs {
                let start = (pair_idx * 2 + temporal_index) * spatial;
                let slice = &floats[start..start + spatial];
                append_f32_slice_as_target(slice, spec.target_dtype, out);
            }
            return Ok(());
        }
        TensorTransform::Direct | TensorTransform::PermuteQk { .. } | TensorTransform::PatchRgbToPlanar => {}
    }

    // Fast path for direct F32/F16 plain tensors requiring no conversion, permutation, or LoRA baking.
    let has_lora_match = lora.is_some_and(|l| l.matches_key(&spec.source_key));
    if matches!(spec.transform, TensorTransform::Direct)
        && spec.scale_key.is_none()
        && !has_lora_match
        && matches!(tensor.body, Body::Data(_))
    {
        match (&tensor.dtype, spec.target_dtype) {
            (Dtype::F32, MmprojTargetDtype::F32) | (Dtype::F16, MmprojTargetDtype::F16) => {
                if let Body::Data(loc) = &tensor.body {
                    out.resize(loc.length as usize, 0);
                    ck.bytes_into(loc, out)
                        .map_err(|e| wrap_mmproj_store_err(ck, component_name, &spec.source_key, e))?;
                    return Ok(());
                }
            }
            _ => {}
        }
    }

    let raw = ck
        .read(component_name, &spec.source_key)
        .map_err(|e| wrap_mmproj_store_err(ck, component_name, &spec.source_key, e))?;
    let mut floats = decode_logical_bytes_to_f32(&tensor.dtype, &raw, &spec.source_key)?;
    apply_optional_scale(ck, component_name, spec, &tensor.shape, &mut floats)?;
    if let Some(overlay) = lora {
        overlay
            .apply_delta_f32_with_parallelism(
                &spec.source_key,
                &tensor.shape,
                &mut floats,
                allow_lora_parallel,
            )
            .map_err(|e| {
                MmprojError::Metadata(format!(
                    "bake vision LoRA `{}` -> `{}`: {e}",
                    spec.source_key, spec.gguf_name
                ))
            })?;
    }
    if matches!(spec.transform, TensorTransform::PatchRgbToPlanar) {
        // Apply the permutation after scaling and LoRA, which use the source row layout.
        let width = usize::try_from(tensor.shape[1])
            .map_err(|_| MmprojError::Metadata("Gemma4V patch row overflow".into()))?;
        if width == 0 || !width.is_multiple_of(3) || !floats.len().is_multiple_of(width) {
            return Err(MmprojError::Metadata("invalid Gemma4V patch rows".into()));
        }
        let mut row = vec![0.0; width];
        for patch in floats.chunks_exact_mut(width) {
            for (i, rgb) in patch.chunks_exact(3).enumerate() {
                for channel in 0..3 {
                    row[channel * (width / 3) + i] = rgb[channel];
                }
            }
            patch.copy_from_slice(&row);
        }
    }
    write_f32_slice_as_target(&floats, spec.target_dtype, out);

    if let TensorTransform::PermuteQk { heads } = spec.transform {
        let rows = spec.ne.get(1).copied().unwrap_or(spec.ne[0]);
        let permuted = permute_qk_rows(out, rows, heads).map_err(|e| {
            MmprojError::Metadata(format!("permute Q/K for `{}`: {e}", spec.gguf_name))
        })?;
        *out = permuted;
    }

    Ok(())
}

/// Extract a single row from a 2D `[vocab, hidden]` embedding matrix without loading the full
/// matrix into RAM when stored as plain `Body::Data`.
fn read_embedding_row_f32(
    ck: &Checkpoint,
    component_name: &str,
    tensor: &Tensor,
    row_index: u64,
) -> Result<Vec<f32>> {
    if tensor.shape.len() != 2 {
        return Err(MmprojError::Metadata(format!(
            "embedding tensor `{}` must be 2D, got {:?}",
            tensor.key, tensor.shape
        )));
    }
    let vocab = tensor.shape[0];
    let hidden = tensor.shape[1];
    if row_index >= vocab {
        return Err(MmprojError::Metadata(format!(
            "embedding row {row_index} out of bounds for `{}` (rows={vocab})",
            tensor.key
        )));
    }
    if let Body::Data(loc) = &tensor.body
        && let Some(elem_bytes) = plain_dtype_byte_width(&tensor.dtype)
    {
        let row_bytes = hidden
            .checked_mul(elem_bytes)
            .ok_or_else(|| MmprojError::Metadata("embedding row byte overflow".into()))?;
        let rel_start = row_index
            .checked_mul(row_bytes)
            .ok_or_else(|| MmprojError::Metadata("embedding offset overflow".into()))?;
        let rel_end = rel_start
            .checked_add(row_bytes)
            .ok_or_else(|| MmprojError::Metadata("embedding range overflow".into()))?;
        if rel_end > loc.length {
            return Err(MmprojError::Metadata(format!(
                "embedding row {row_index} byte range {rel_start}..{rel_end} exceeds tensor `{}` length {}",
                tensor.key, loc.length
            )));
        }
        let row_bytes_usize = usize::try_from(row_bytes)
            .map_err(|_| MmprojError::Metadata("embedding row byte length overflows usize".into()))?;
        let mut buf = vec![0u8; row_bytes_usize];
        if row_bytes > 0 {
            let mut sub_locs: Vec<Location> = Vec::new();
            let mut cursor = 0u64;
            for span in ck.header().spans(loc) {
                let span_end = cursor.saturating_add(span.length);
                if span_end <= rel_start {
                    cursor = span_end;
                    continue;
                }
                if cursor >= rel_end {
                    break;
                }
                let take_start = rel_start.max(cursor) - cursor;
                let take_end = rel_end.min(span_end) - cursor;
                let take_len = take_end - take_start;
                if take_len > 0 {
                    let span_chunk = u64::try_from(span.chunk).map_err(|_| {
                        MmprojError::Metadata("embedding chunk index overflow".into())
                    })?;
                    let sub_offset = span.start.checked_add(take_start).ok_or_else(|| {
                        MmprojError::Metadata("embedding chunk offset overflow".into())
                    })?;
                    sub_locs.push(Location {
                        chunk: span_chunk,
                        offset: sub_offset,
                        length: take_len,
                    });
                }
                cursor = span_end;
            }
            let mut rest = buf.as_mut_slice();
            let mut targets: Vec<(&Location, &mut [u8])> = Vec::with_capacity(sub_locs.len());
            for sub in &sub_locs {
                let len = sub.length as usize;
                if len > rest.len() {
                    return Err(MmprojError::Metadata(format!(
                        "embedding row {row_index} for `{}` span length overflow",
                        tensor.key
                    )));
                }
                let (head, tail) = rest.split_at_mut(len);
                targets.push((sub, head));
                rest = tail;
            }
            if !rest.is_empty() {
                return Err(MmprojError::Metadata(format!(
                    "embedding row {row_index} for `{}` truncated ({} bytes remaining)",
                    tensor.key,
                    rest.len()
                )));
            }
            ck.read_targets_host(&mut targets)
                .map_err(|e| wrap_mmproj_store_err(ck, component_name, &tensor.key, e))?;
        }
        return decode_logical_bytes_to_f32(&tensor.dtype, &buf, &tensor.key);
    }

    // Fallback for encoded embedding tables.
    let raw = ck
        .read(component_name, &tensor.key)
        .map_err(|e| wrap_mmproj_store_err(ck, component_name, &tensor.key, e))?;
    let all = decode_logical_bytes_to_f32(&tensor.dtype, &raw, &tensor.key)?;
    let start = (row_index as usize)
        .checked_mul(hidden as usize)
        .ok_or_else(|| MmprojError::Metadata("embedding row index overflow".into()))?;
    let end = start + (hidden as usize);
    if end > all.len() {
        return Err(MmprojError::Metadata(format!(
            "embedding row {row_index} out of bounds for `{}`",
            tensor.key
        )));
    }
    Ok(all[start..end].to_vec())
}

fn plain_dtype_byte_width(dtype: &Dtype) -> Option<u64> {
    match dtype {
        Dtype::F32 => Some(4),
        Dtype::F16 | Dtype::BF16 => Some(2),
        Dtype::F8_E4M3 | Dtype::F8_E5M2 | Dtype::I8 | Dtype::U8 => Some(1),
        _ => None,
    }
}

fn decode_logical_bytes_to_f32(dtype: &Dtype, raw: &[u8], key: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(MmprojError::Metadata(format!(
                    "F32 tensor `{key}` byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        Dtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MmprojError::Metadata(format!(
                    "BF16 tensor `{key}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect())
        }
        Dtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MmprojError::Metadata(format!(
                    "F16 tensor `{key}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect())
        }
        Dtype::F8_E4M3 => Ok(raw.iter().map(|&b| elem::e4m3(b)).collect()),
        Dtype::F8_E5M2 => Ok(raw.iter().map(|&b| elem::e5m2(b)).collect()),
        Dtype::I8 => Ok(raw.iter().map(|&b| (b as i8) as f32).collect()),
        other => Err(MmprojError::Unsupported(format!(
            "unsupported vision tensor dtype `{other}` for `{key}`"
        ))),
    }
}

fn apply_optional_scale(
    ck: &Checkpoint,
    component_name: &str,
    spec: &MmprojTensorSpec,
    weight_shape: &[u64],
    floats: &mut [f32],
) -> Result<()> {
    let Some(scale_key) = &spec.scale_key else {
        return Ok(());
    };
    let scale_tensor = ck.tensor(component_name, scale_key)?;
    let scale_raw = ck
        .read(component_name, scale_key)
        .map_err(|e| wrap_mmproj_store_err(ck, component_name, scale_key, e))?;
    let scales = decode_logical_bytes_to_f32(&scale_tensor.dtype, &scale_raw, scale_key)?;
    if scales.is_empty() {
        return Err(MmprojError::Metadata(format!(
            "empty scale tensor `{scale_key}` for `{}`",
            spec.source_key
        )));
    }
    if scales.len() == 1 {
        let s = scales[0];
        for v in floats.iter_mut() {
            *v *= s;
        }
        return Ok(());
    }
    if let Some(&rows) = weight_shape.first()
        && scales.len() as u64 == rows
        && floats.len().is_multiple_of(scales.len())
    {
        let cols = floats.len() / scales.len();
        for (row, &s) in floats.chunks_exact_mut(cols).zip(&scales) {
            for v in row {
                *v *= s;
            }
        }
        return Ok(());
    }
    Err(MmprojError::Metadata(format!(
        "scale tensor `{scale_key}` length {} does not match weight `{}` shape {weight_shape:?}",
        scales.len(),
        spec.source_key
    )))
}

fn write_f32_slice_as_target(values: &[f32], target: MmprojTargetDtype, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(values.len() * (target.elem_bytes() as usize));
    append_f32_slice_as_target(values, target, out);
}

fn append_f32_slice_as_target(values: &[f32], target: MmprojTargetDtype, out: &mut Vec<u8>) {
    match target {
        MmprojTargetDtype::F32 => {
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        MmprojTargetDtype::F16 => {
            for &v in values {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
    }
}

/// Convert `f32` to IEEE-754 binary16 (round-to-nearest-even, canonical quiet NaN).
pub fn f32_to_f16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let (exp, man) = (((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
    let e = exp - 112;
    let (r, rem, half) = if exp == 0xff || e >= 31 {
        return sign | 0x7c00;
    } else if e <= 0 {
        if e < -10 {
            return sign;
        }
        let shift = (14 - e) as u32;
        let m = man | 0x80_0000;
        (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1))
    } else {
        (((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
    };
    let inc = u32::from(rem > half || (rem == half && (r & 1) == 1));
    sign | (r + inc) as u16
}

// --------------------------------------------------------------------------- JSON config helpers

fn req_u32(obj: &serde_json::Map<String, Json>, keys: &[&str]) -> Result<u32> {
    opt_u32(obj, keys).ok_or_else(|| {
        MmprojError::Metadata(format!(
            "missing required positive integer field (tried {keys:?}) in vision_config"
        ))
    })
}

fn opt_u32(obj: &serde_json::Map<String, Json>, keys: &[&str]) -> Option<u32> {
    for key in keys {
        if let Some(n) = obj.get(*key).and_then(Json::as_u64)
            && let Ok(v) = u32::try_from(n)
            && v > 0
        {
            return Some(v);
        }
    }
    None
}

fn opt_f32(obj: &serde_json::Map<String, Json>, keys: &[&str]) -> Option<f32> {
    for key in keys {
        if let Some(f) = obj.get(*key).and_then(Json::as_f64)
            && f.is_finite()
        {
            return Some(f as f32);
        }
    }
    None
}

fn extract_vec3_f32(
    preproc: Option<&serde_json::Map<String, Json>>,
    key: &str,
) -> Option<[f32; 3]> {
    let arr = preproc?.get(key)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let a = arr[0].as_f64()? as f32;
    let b = arr[1].as_f64()? as f32;
    let c = arr[2].as_f64()? as f32;
    if a.is_finite() && b.is_finite() && c.is_finite() {
        Some([a, b, c])
    } else {
        None
    }
}

fn extract_pixel_bound(
    preproc: Option<&serde_json::Map<String, Json>>,
    direct_key: &str,
    size_key: &str,
) -> Option<u32> {
    let map = preproc?;
    if let Some(n) = map
        .get(direct_key)
        .and_then(Json::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        return Some(n);
    }
    map.get("size")
        .and_then(Json::as_object)
        .and_then(|s| s.get(size_key))
        .and_then(Json::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
}

fn resolve_model_name(component: &Component) -> String {
    if let Some(name) = component
        .config
        .get("gguf")
        .and_then(|g| g.get("general.name"))
        .and_then(|e| e.get("value"))
        .and_then(Json::as_str)
        && !name.is_empty()
    {
        return name.to_owned();
    }
    component.name.clone()
}

fn infer_text_hidden_from_gguf_kv(component: &Component) -> Option<u32> {
    let gguf = component.config.get("gguf")?.as_object()?;
    let arch = gguf
        .get("general.architecture")?
        .get("value")?
        .as_str()?;
    let key = format!("{arch}.embedding_length");
    gguf.get(&key)?
        .get("value")?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
}

// --------------------------------------------------------------------------- Unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::gguf_type;
    use tensorfs_tools::format::decode::bf16 as f32_to_bf16;
    use tensorfs::format::{ClassRef, Config, Encoding, Header, ObjectRef, Part};
    use tensorfs::store::Store;

    // ------------------------------------------------------------------- Minimal GGUF v3 reader

    #[derive(Debug)]
    struct ParsedGguf {
        version: u32,
        kv: BTreeMap<String, GgufValue>,
        tensors: BTreeMap<String, ParsedTensor>,
        data_section_offset: usize,
    }

    #[derive(Debug)]
    struct ParsedTensor {
        ne: Vec<u64>,
        ggml_type: u32,
        offset: u64,
        bytes: Vec<u8>,
    }

    fn read_u8(buf: &[u8], pos: &mut usize) -> u8 {
        let v = buf[*pos];
        *pos += 1;
        v
    }

    fn read_u32(buf: &[u8], pos: &mut usize) -> u32 {
        let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_u64(buf: &[u8], pos: &mut usize) -> u64 {
        let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    }

    fn read_f32(buf: &[u8], pos: &mut usize) -> f32 {
        let v = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_gguf_str(buf: &[u8], pos: &mut usize) -> String {
        let len = read_u64(buf, pos) as usize;
        let s = std::str::from_utf8(&buf[*pos..*pos + len])
            .expect("utf8 gguf string")
            .to_owned();
        *pos += len;
        s
    }

    fn read_gguf_val(buf: &[u8], pos: &mut usize, tag: u32) -> GgufValue {
        match tag {
            gguf_type::UINT8 => GgufValue::Uint8(read_u8(buf, pos)),
            gguf_type::UINT32 => GgufValue::Uint32(read_u32(buf, pos)),
            gguf_type::FLOAT32 => GgufValue::Float32(read_f32(buf, pos)),
            gguf_type::BOOL => GgufValue::Bool(read_u8(buf, pos) != 0),
            gguf_type::STRING => GgufValue::String(read_gguf_str(buf, pos)),
            gguf_type::UINT64 => GgufValue::Uint64(read_u64(buf, pos)),
            gguf_type::ARRAY => {
                let elem_tag = read_u32(buf, pos);
                let count = read_u64(buf, pos) as usize;
                let elem_type = match elem_tag {
                    gguf_type::FLOAT32 => GgufScalarType::Float32,
                    gguf_type::BOOL => GgufScalarType::Bool,
                    gguf_type::UINT32 => GgufScalarType::Uint32,
                    gguf_type::STRING => GgufScalarType::String,
                    other => panic!("unexpected array elem tag {other}"),
                };
                let mut values = Vec::with_capacity(count);
                for _ in 0..count {
                    values.push(read_gguf_val(buf, pos, elem_tag));
                }
                GgufValue::Array { elem_type, values }
            }
            other => panic!("unexpected gguf kv tag {other}"),
        }
    }

    fn parse_gguf_v3(bytes: &[u8]) -> ParsedGguf {
        assert_eq!(&bytes[0..4], b"GGUF", "magic must be GGUF");
        let mut pos = 4usize;
        let version = read_u32(bytes, &mut pos);
        let n_tensors = read_u64(bytes, &mut pos) as usize;
        let n_kv = read_u64(bytes, &mut pos) as usize;

        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let key = read_gguf_str(bytes, &mut pos);
            let tag = read_u32(bytes, &mut pos);
            let val = read_gguf_val(bytes, &mut pos, tag);
            kv.insert(key, val);
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_str(bytes, &mut pos);
            let n_dims = read_u32(bytes, &mut pos) as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ne.push(read_u64(bytes, &mut pos));
            }
            let ggml_type = read_u32(bytes, &mut pos);
            let offset = read_u64(bytes, &mut pos);
            raw_tensors.push((name, ne, ggml_type, offset));
        }

        let data_section_offset = (pos as u64).next_multiple_of(GGUF_DEFAULT_ALIGNMENT) as usize;
        assert_eq!(data_section_offset % (GGUF_DEFAULT_ALIGNMENT as usize), 0);

        let mut tensors = BTreeMap::new();
        for (name, ne, ggml_type, offset) in raw_tensors {
            assert_eq!(
                offset % GGUF_DEFAULT_ALIGNMENT,
                0,
                "tensor `{name}` offset {offset} is not 32-byte aligned"
            );
            let elem_bytes: u64 = match ggml_type {
                GGML_TYPE_F32 => 4,
                GGML_TYPE_F16 => 2,
                other => panic!("unexpected ggml_type {other} for `{name}`"),
            };
            let nbytes = ne.iter().product::<u64>() * elem_bytes;
            let start = data_section_offset + (offset as usize);
            let end = start + (nbytes as usize);
            assert!(
                end <= bytes.len(),
                "tensor `{name}` [{start}..{end}] exceeds file length {}",
                bytes.len()
            );
            tensors.insert(
                name,
                ParsedTensor {
                    ne,
                    ggml_type,
                    offset,
                    bytes: bytes[start..end].to_vec(),
                },
            );
        }

        ParsedGguf {
            version,
            kv,
            tensors,
            data_section_offset,
        }
    }

    // ------------------------------------------------------------------- Synthetic checkpoint builder

    struct ChunkBuilder {
        buf: Vec<u8>,
        tensors: Vec<Tensor>,
    }

    impl ChunkBuilder {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn push_bf16(&mut self, key: &str, shape: Vec<u64>, values: &[f32]) {
            let mut raw = Vec::with_capacity(values.len() * 2);
            for &v in values {
                raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            self.push_plain(key, Dtype::BF16, shape, &raw);
        }

        fn push_f32(&mut self, key: &str, shape: Vec<u64>, values: &[f32]) {
            let mut raw = Vec::with_capacity(values.len() * 4);
            for &v in values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            self.push_plain(key, Dtype::F32, shape, &raw);
        }

        fn push_plain(&mut self, key: &str, dtype: Dtype, shape: Vec<u64>, raw: &[u8]) {
            let aligned = self.buf.len().next_multiple_of(4096);
            self.buf.resize(aligned, 0);
            let offset = self.buf.len() as u64;
            self.buf.extend_from_slice(raw);
            self.tensors.push(Tensor {
                key: key.to_owned(),
                dtype,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: raw.len() as u64,
                }),
            });
        }

        fn push_fp8_tensorwise(&mut self, key: &str, shape: Vec<u64>, codes: &[u8], scale: f32) {
            let aligned_q = self.buf.len().next_multiple_of(4096);
            self.buf.resize(aligned_q, 0);
            let q_off = self.buf.len() as u64;
            self.buf.extend_from_slice(codes);

            let aligned_s = self.buf.len().next_multiple_of(4096);
            self.buf.resize(aligned_s, 0);
            let s_off = self.buf.len() as u64;
            self.buf.extend_from_slice(&scale.to_le_bytes());

            self.tensors.push(Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape: shape.clone(),
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "fp8.tensorwise".to_owned(),
                        params: BTreeMap::new(),
                    },
                    parts: vec![
                        Part {
                            role: "weight".to_owned(),
                            dtype: Dtype::F8_E4M3,
                            shape,
                            chunk: 0,
                            offset: q_off,
                            length: codes.len() as u64,
                        },
                        Part {
                            role: "scale".to_owned(),
                            dtype: Dtype::F32,
                            shape: vec![1],
                            chunk: 0,
                            offset: s_off,
                            length: 4,
                        },
                    ],
                },
            });
        }
    }

    fn make_qwen3vl_fixture(
        arch: &str,
        depth: u32,
        deepstack_indexes: &[u32],
        include_fp8_weight: bool,
    ) -> (tempfile::TempDir, Checkpoint) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut cb = ChunkBuilder::new();

        // 5D patch_embed.proj.weight: [out=4, in=3, t=2, kh=2, kw=2]
        // Distinguish t=0 vs t=1 cleanly: t=0 values are 1.0..=48.0, t=1 values are -1.0..=-48.0.
        let mut patch_vals = Vec::with_capacity(4 * 3 * 2 * 2 * 2);
        let mut counter_t0 = 1.0_f32;
        let mut counter_t1 = -1.0_f32;
        for _o in 0..4 {
            for _i in 0..3 {
                for _s in 0..4 {
                    patch_vals.push(counter_t0);
                    counter_t0 += 0.25;
                }
                for _s in 0..4 {
                    patch_vals.push(counter_t1);
                    counter_t1 -= 0.25;
                }
            }
        }
        cb.push_bf16(
            "model.visual.patch_embed.proj.weight",
            vec![4, 3, 2, 2, 2],
            &patch_vals,
        );
        cb.push_bf16("model.visual.patch_embed.proj.bias", vec![4], &[0.5, -0.5, 1.0, -1.0]);
        cb.push_bf16("model.visual.pos_embed.weight", vec![16, 4], &[0.125; 64]);

        for bid in 0..depth {
            cb.push_bf16(&format!("model.visual.blocks.{bid}.norm1.weight"), vec![4], &[1.0; 4]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.norm1.bias"), vec![4], &[0.0; 4]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.norm2.weight"), vec![4], &[1.0; 4]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.norm2.bias"), vec![4], &[0.0; 4]);
            if include_fp8_weight && bid == 0 {
                // FP8 E4M3 code 0x38 = 1.0; with scale 2.0 -> 2.0.
                cb.push_fp8_tensorwise(
                    &format!("model.visual.blocks.{bid}.attn.qkv.weight"),
                    vec![12, 4],
                    &[0x38u8; 48],
                    2.0,
                );
            } else {
                cb.push_bf16(
                    &format!("model.visual.blocks.{bid}.attn.qkv.weight"),
                    vec![12, 4],
                    &[0.25; 48],
                );
            }
            cb.push_bf16(&format!("model.visual.blocks.{bid}.attn.qkv.bias"), vec![12], &[0.0; 12]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.attn.proj.weight"), vec![4, 4], &[0.5; 16]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.attn.proj.bias"), vec![4], &[0.0; 4]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.mlp.linear_fc1.weight"), vec![8, 4], &[0.5; 32]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.mlp.linear_fc1.bias"), vec![8], &[0.0; 8]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.mlp.linear_fc2.weight"), vec![4, 8], &[0.5; 32]);
            cb.push_bf16(&format!("model.visual.blocks.{bid}.mlp.linear_fc2.bias"), vec![4], &[0.0; 4]);
        }

        // Merger (spatial_merge_size = 2 -> hidden*4 = 16 -> out_hidden_size = 6).
        cb.push_bf16("model.visual.merger.norm.weight", vec![4], &[1.0; 4]);
        cb.push_bf16("model.visual.merger.norm.bias", vec![4], &[0.0; 4]);
        cb.push_bf16("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.25; 256]);
        cb.push_bf16("model.visual.merger.linear_fc1.bias", vec![16], &[0.0; 16]);
        cb.push_bf16("model.visual.merger.linear_fc2.weight", vec![6, 16], &[0.25; 96]);
        cb.push_bf16("model.visual.merger.linear_fc2.bias", vec![6], &[0.0; 6]);

        // DeepStack mergers (distinct markers per index to verify remapping!).
        for (i, _) in deepstack_indexes.iter().enumerate() {
            let marker = (i + 1) as f32;
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.norm.weight"),
                vec![16],
                &[marker; 16],
            );
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.norm.bias"),
                vec![16],
                &[0.0; 16],
            );
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.linear_fc1.weight"),
                vec![16, 16],
                &[marker * 0.5; 256],
            );
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.linear_fc1.bias"),
                vec![16],
                &[0.0; 16],
            );
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.linear_fc2.weight"),
                vec![6, 16],
                &[marker * 0.25; 96],
            );
            cb.push_bf16(
                &format!("model.visual.deepstack_merger_list.{i}.linear_fc2.bias"),
                vec![6],
                &[0.0; 6],
            );
        }

        // Non-vision text tensor to verify it is excluded from mmproj GGUF.
        cb.push_f32("model.language_model.embed_tokens.weight", vec![8, 6], &[0.1; 48]);

        let chunk_ref = store.put_bytes(&cb.buf).expect("put chunk");

        let mut config = Config::new();
        config.insert("architectures".into(), serde_json::json!([arch]));
        config.insert(
            "text_config".into(),
            serde_json::json!({
                "hidden_size": 6,
                "rms_norm_eps": 1e-6
            }),
        );
        config.insert(
            "vision_config".into(),
            serde_json::json!({
                "depth": depth,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 6,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": deepstack_indexes,
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: cb.tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref: ObjectRef = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");
        (dir, ck)
    }

    #[test]
    fn synthesizes_qwen3vl_mmproj_with_temporal_split_deepstack_remap_and_fp8() {
        let (_store_dir, ck) = make_qwen3vl_fixture(
            "Qwen3VLForConditionalGeneration",
            27,
            &[8, 16, 24],
            true,
        );
        assert!(checkpoint_has_vision_encoder(&ck, Some("text_encoder")));

        let root = tempfile::tempdir().expect("root tempdir");
        let res = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path())
            .expect("synthesize qwen3vl mmproj");
        assert!(!res.cache_hit);
        assert_eq!(res.projector_kind, VisionProjectorKind::Qwen3VlMerger);
        assert!(res.path.starts_with(root.path().canonicalize().unwrap().join(MMPROJ_CACHE_DIR)));

        let raw = fs::read(&res.path).expect("read synthesized gguf");
        let gguf = parse_gguf_v3(&raw);

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.data_section_offset % (GGUF_DEFAULT_ALIGNMENT as usize), 0);
        for (name, tensor) in &gguf.tensors {
            assert_eq!(
                tensor.offset % GGUF_DEFAULT_ALIGNMENT,
                0,
                "tensor `{name}` offset not 32-byte aligned"
            );
        }
        assert_eq!(
            gguf.kv.get("general.architecture"),
            Some(&GgufValue::String("clip".into()))
        );
        assert_eq!(
            gguf.kv.get("clip.has_vision_encoder"),
            Some(&GgufValue::Bool(true))
        );
        assert_eq!(
            gguf.kv.get("clip.projector_type"),
            Some(&GgufValue::String("qwen3vl_merger".into()))
        );
        assert_eq!(gguf.kv.get("clip.use_gelu"), Some(&GgufValue::Bool(true)));
        assert_eq!(
            gguf.kv.get("clip.vision.embedding_length"),
            Some(&GgufValue::Uint32(4))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.feed_forward_length"),
            Some(&GgufValue::Uint32(8))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.block_count"),
            Some(&GgufValue::Uint32(27))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.attention.head_count"),
            Some(&GgufValue::Uint32(2))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.projection_dim"),
            Some(&GgufValue::Uint32(6))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.patch_size"),
            Some(&GgufValue::Uint32(2))
        );
        // sqrt(16) * 2 = 8
        assert_eq!(
            gguf.kv.get("clip.vision.image_size"),
            Some(&GgufValue::Uint32(8))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.spatial_merge_size"),
            Some(&GgufValue::Uint32(2))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.image_mean"),
            Some(&GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: vec![
                    GgufValue::Float32(0.5),
                    GgufValue::Float32(0.5),
                    GgufValue::Float32(0.5),
                ],
            })
        );
        assert_eq!(
            gguf.kv.get("clip.vision.image_std"),
            Some(&GgufValue::Array {
                elem_type: GgufScalarType::Float32,
                values: vec![
                    GgufValue::Float32(0.5),
                    GgufValue::Float32(0.5),
                    GgufValue::Float32(0.5),
                ],
            })
        );
        if let Some(GgufValue::Array {
            elem_type: GgufScalarType::Bool,
            values,
        }) = gguf.kv.get("clip.vision.is_deepstack_layers")
        {
            assert_eq!(values.len(), 27);
            for (i, v) in values.iter().enumerate() {
                let expected = matches!(i, 8 | 16 | 24);
                assert_eq!(*v, GgufValue::Bool(expected), "deepstack layer {i}");
            }
        } else {
            panic!("missing clip.vision.is_deepstack_layers bool array");
        }

        // Verify temporal split: [4, 3, 2, 2, 2] -> two 4D tensors ne = [2, 2, 3, 4], F16!
        let p0 = gguf.tensors.get("v.patch_embd.weight").expect("patch t=0");
        let p1 = gguf.tensors.get("v.patch_embd.weight.1").expect("patch t=1");
        assert_eq!(p0.ne, vec![2, 2, 3, 4]);
        assert_eq!(p1.ne, vec![2, 2, 3, 4]);
        assert_eq!(p0.ggml_type, GGML_TYPE_F16);
        assert_eq!(p1.ggml_type, GGML_TYPE_F16);

        let p0_vals: Vec<f32> = p0
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        let p1_vals: Vec<f32> = p1
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        assert_eq!(p0_vals.len(), 48);
        assert_eq!(p1_vals.len(), 48);
        assert_eq!(p0_vals[0], 1.0);
        assert_eq!(p0_vals[1], 1.25);
        assert_eq!(p0_vals[47], 1.0 + 47.0 * 0.25);
        assert_eq!(p1_vals[0], -1.0);
        assert_eq!(p1_vals[1], -1.25);
        assert_eq!(p1_vals[47], -1.0 - 47.0 * 0.25);

        // Verify F32 requirements (1D norms/biases + 2D v.position_embd.weight).
        assert_eq!(gguf.tensors["v.patch_embd.bias"].ggml_type, GGML_TYPE_F32);
        assert_eq!(gguf.tensors["v.position_embd.weight"].ggml_type, GGML_TYPE_F32);
        assert_eq!(gguf.tensors["v.position_embd.weight"].ne, vec![4, 16]);
        assert_eq!(gguf.tensors["v.blk.0.ln1.weight"].ggml_type, GGML_TYPE_F32);
        assert_eq!(gguf.tensors["v.post_ln.weight"].ggml_type, GGML_TYPE_F32);
        assert_eq!(gguf.tensors["mm.0.weight"].ggml_type, GGML_TYPE_F16);
        assert_eq!(gguf.tensors["mm.0.bias"].ggml_type, GGML_TYPE_F32);
        assert_eq!(gguf.tensors["mm.2.weight"].ggml_type, GGML_TYPE_F16);

        // Verify FP8 tensorwise dequantization -> F16 (1.0 * 2.0 == 2.0).
        let qkv0 = &gguf.tensors["v.blk.0.attn_qkv.weight"];
        assert_eq!(qkv0.ggml_type, GGML_TYPE_F16);
        assert_eq!(qkv0.ne, vec![4, 12]);
        let qkv0_first = f16_to_f32(u16::from_le_bytes([qkv0.bytes[0], qkv0.bytes[1]]));
        assert_eq!(qkv0_first, 2.0);

        // Verify DeepStack remapping: list[0] -> layer 8 (marker 1.0), list[1] -> 16 (2.0), list[2] -> 24 (3.0).
        for (expected_layer, marker) in [(8, 1.0_f32), (16, 2.0_f32), (24, 3.0_f32)] {
            let norm = gguf
                .tensors
                .get(&format!("v.deepstack.{expected_layer}.norm.weight"))
                .expect("remapped deepstack norm");
            assert_eq!(norm.ggml_type, GGML_TYPE_F32);
            let v = f32::from_le_bytes(norm.bytes[0..4].try_into().unwrap());
            assert_eq!(v, marker);

            let fc1 = gguf
                .tensors
                .get(&format!("v.deepstack.{expected_layer}.fc1.weight"))
                .expect("remapped deepstack fc1");
            assert_eq!(fc1.ggml_type, GGML_TYPE_F16);
            let v1 = f16_to_f32(u16::from_le_bytes([fc1.bytes[0], fc1.bytes[1]]));
            assert_eq!(v1, marker * 0.5);

            assert!(gguf
                .tensors
                .contains_key(&format!("v.deepstack.{expected_layer}.fc2.weight")));
        }
        assert!(!gguf.tensors.contains_key("v.deepstack.0.norm.weight"));
        assert!(!gguf.tensors.contains_key("token_embd.weight"));
    }

    #[test]
    fn synthesizes_qwen35_without_deepstack_and_reuses_cache_on_second_call() {
        let (_store_dir, ck) =
            make_qwen3vl_fixture("Qwen3_5ForConditionalGeneration", 2, &[], false);
        let root = tempfile::tempdir().expect("root");

        let first = ensure_cached_mmproj(&ck, None, root.path()).expect("first synth");
        assert!(!first.cache_hit);
        assert_eq!(first.projector_kind, VisionProjectorKind::Qwen3VlMerger);

        let mtime1 = fs::metadata(&first.path).unwrap().modified().unwrap();

        let second = ensure_cached_mmproj(&ck, None, root.path()).expect("second cache hit");
        assert!(second.cache_hit);
        assert_eq!(second.path, first.path);
        assert_eq!(second.bytes_on_disk, first.bytes_on_disk);
        let mtime2 = fs::metadata(&second.path).unwrap().modified().unwrap();
        assert_eq!(mtime1, mtime2, "cache hit must not rewrite cached mmproj");

        let raw = fs::read(&first.path).unwrap();
        let gguf = parse_gguf_v3(&raw);
        assert_eq!(
            gguf.kv.get("clip.projector_type"),
            Some(&GgufValue::String("qwen3vl_merger".into()))
        );
        assert_eq!(
            gguf.kv.get("clip.vision.is_deepstack_layers"),
            Some(&GgufValue::Array {
                elem_type: GgufScalarType::Bool,
                values: vec![GgufValue::Bool(false), GgufValue::Bool(false)],
            })
        );
    }

    // Same source names and tensor ranks as google/gemma-4-E2B-it, reduced to
    // one layer for a real TensorFS-to-GGUF round trip without a model download.
    fn gemma4v_fixture() -> (ChunkBuilder, Config) {
        let mut cb = ChunkBuilder::new();
        let mut config = Config::new();
        config.insert("architectures".into(), serde_json::json!(["Gemma4ForConditionalGeneration"]));
        config.insert("text_config".into(), serde_json::json!({ "hidden_size": 6 }));
        config.insert("vision_config".into(), serde_json::json!({
            "model_type": "gemma4_vision",
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "head_dim": 4,
            "patch_size": 2,
            "position_embedding_size": 8,
            "use_clipped_linears": true,
            "pooling_kernel_size": 3,
        }));
        let patch: Vec<f32> = (0..48).map(|n| n as f32).collect();
        cb.push_bf16("model.vision_tower.patch_embedder.input_proj.weight", vec![4, 12], &patch);
        cb.push_bf16("model.vision_tower.patch_embedder.position_embedding_table", vec![2, 8, 4], &[1.0; 64]);
        cb.push_bf16("model.embed_vision.embedding_projection.weight", vec![6, 4], &[2.0; 24]);
        cb.push_bf16("model.embed_audio.embedding_projection.weight", vec![6, 4], &[3.0; 24]);
        cb.push_bf16("model.audio_tower.audio_projection.weight", vec![4, 4], &[4.0; 16]);
        cb.push_bf16("model.language_model.embed_tokens.weight", vec![2, 6], &[5.0; 12]);
        let prefix = "model.vision_tower.encoder.layers.0";
        for name in [
            "input_layernorm", "pre_feedforward_layernorm", "post_attention_layernorm",
            "post_feedforward_layernorm", "self_attn.q_norm", "self_attn.k_norm",
        ] {
            cb.push_bf16(&format!("{prefix}.{name}.weight"), vec![4], &[1.0; 4]);
        }
        for name in [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
        ] {
            let shape = match name {
                "mlp.down_proj" => vec![4, 8],
                "mlp.up_proj" | "mlp.gate_proj" => vec![8, 4],
                _ => vec![4, 4],
            };
            let values: Vec<f32> = (0..shape[0] * shape[1]).map(|v| v as f32).collect();
            cb.push_bf16(&format!("{prefix}.{name}.linear.weight"), shape, &values);
            for (bound, val) in [
                ("input_min", -2.0), ("input_max", 3.0), ("output_min", -4.0), ("output_max", 5.0),
            ] {
                cb.push_bf16(&format!("{prefix}.{name}.{bound}"), vec![], &[val]);
            }
        }
        (cb, config)
    }

    #[test]
    fn gemma4v_synthesizes_planar_rgb_patches_position_tables_and_clamp_scalars() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let (cb, config) = gemma4v_fixture();
        let component = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "5", "Gemma4ForConditionalGeneration"),
            config,
            tensors: cb.tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(
            vec![store.put_bytes(&cb.buf).unwrap()], None, vec![component], BTreeMap::new(),
        ).unwrap();
        let key = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&key).unwrap();
        assert!(checkpoint_has_vision_encoder(&ck, Some("model")));
        let root = tempfile::tempdir().unwrap();
        let result = ensure_cached_mmproj(&ck, Some("model"), root.path()).unwrap();
        assert_eq!(result.projector_kind, VisionProjectorKind::Gemma4V);
        assert!(!result.cache_hit);
        let gguf = parse_gguf_v3(&fs::read(&result.path).unwrap());
        assert_eq!(gguf.kv["clip.vision.projector_type"], GgufValue::String("gemma4v".into()));
        assert_eq!(gguf.kv["clip.vision.projection_dim"], GgufValue::Uint32(6));
        assert_eq!(gguf.kv["clip.vision.image_size"], GgufValue::Uint32(224));
        assert_eq!(gguf.kv["clip.vision.projector.scale_factor"], GgufValue::Uint32(3));
        assert_eq!(gguf.kv["clip.vision.attention.layer_norm_epsilon"], GgufValue::Float32(1e-6));
        assert!(!gguf.kv.contains_key("clip.has_audio_encoder"));
        assert_eq!(gguf.tensors.len(), 44);
        assert_eq!(gguf.tensors["mm.input_projection.weight"].ne, [4, 6]);
        assert_eq!(gguf.tensors["v.blk.0.ffn_down.weight"].ne, [8, 4]);
        let pos = &gguf.tensors["v.position_embd.weight"];
        assert_eq!(pos.ne, [4, 8, 2]);
        assert_eq!(pos.ggml_type, GGML_TYPE_F32);
        let clamp = &gguf.tensors["v.blk.0.attn_out.output_min"];
        assert_eq!(clamp.ggml_type, GGML_TYPE_F32);
        assert_eq!(clamp.ne, [1]);
        assert_eq!(clamp.bytes, (-4.0_f32).to_le_bytes());
        let patch = &gguf.tensors["v.patch_embd.weight"];
        assert_eq!(patch.ne, [2, 2, 3, 4]);
        assert_eq!(patch.ggml_type, GGML_TYPE_F16);
        let unpack = |t: &ParsedTensor| t.bytes.as_chunks::<2>().0.iter()
            .map(|v| f16_to_f32(u16::from_le_bytes(*v))).collect::<Vec<_>>();
        let pixels = unpack(patch);
        for (index, row) in pixels.chunks_exact(12).enumerate() {
            let reference = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
                .map(|i| (12 * index + i) as f32);
            assert_eq!(row, reference);
        }
        let q = unpack(&gguf.tensors["v.blk.0.attn_q.weight"]);
        assert_eq!(q, (0..16).map(|i| i as f32).collect::<Vec<_>>());
        assert!(ensure_cached_mmproj(&ck, Some("model"), root.path()).unwrap().cache_hit);
    }

    #[test]
    fn gemma4v_rejects_incomplete_or_inconsistent_towers_and_excludes_unified() {
        let (cb, config) = gemma4v_fixture();
        let mut component = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "5", "Gemma4ForConditionalGeneration"),
            config,
            tensors: cb.tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(build_gemma4v_plan(&component, None).is_ok());
        component.tensors[0].shape = vec![4, 13];
        assert!(build_gemma4v_plan(&component, None).unwrap_err().to_string().contains("shape"));
        component.tensors[0].shape = vec![4, 12];
        component.tensors.retain(|t| !t.key.ends_with("q_proj.output_max"));
        assert!(build_gemma4v_plan(&component, None).unwrap_err().to_string().contains("q_proj.output_max"));
        component.config.insert("architectures".into(), serde_json::json!(["Gemma4UnifiedForConditionalGeneration"]));
        assert_eq!(detect_vision_projector(&component), None);
    }

    #[test]
    fn synthesizes_pixtral_mmproj_with_img_break_row_and_qk_permute() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut cb = ChunkBuilder::new();

        cb.push_bf16("vision_tower.patch_conv.weight", vec![4, 3, 2, 2], &[0.5; 48]);
        cb.push_bf16("vision_tower.ln_pre.weight", vec![4], &[1.0; 4]);
        cb.push_bf16("vision_tower.transformer.layers.0.attention_norm.weight", vec![4], &[1.0; 4]);
        // Q/K rows [0, 1, 2, 3] with 1 head (head_dim = 4) -> permuted order [0, 2, 1, 3]!
        let q_vals = vec![
            0.0, 0.0, 0.0, 0.0, // row 0
            1.0, 1.0, 1.0, 1.0, // row 1 -> goes to gguf row 2
            2.0, 2.0, 2.0, 2.0, // row 2 -> goes to gguf row 1
            3.0, 3.0, 3.0, 3.0, // row 3
        ];
        cb.push_f32("vision_tower.transformer.layers.0.attention.q_proj.weight", vec![4, 4], &q_vals);
        cb.push_f32("vision_tower.transformer.layers.0.attention.k_proj.weight", vec![4, 4], &q_vals);
        cb.push_f32("vision_tower.transformer.layers.0.attention.v_proj.weight", vec![4, 4], &[0.5; 16]);
        cb.push_f32("vision_tower.transformer.layers.0.attention.o_proj.weight", vec![4, 4], &[0.5; 16]);
        cb.push_bf16("vision_tower.transformer.layers.0.ffn_norm.weight", vec![4], &[1.0; 4]);
        cb.push_bf16("vision_tower.transformer.layers.0.feed_forward.gate_proj.weight", vec![8, 4], &[0.25; 32]);
        cb.push_bf16("vision_tower.transformer.layers.0.feed_forward.up_proj.weight", vec![8, 4], &[0.25; 32]);
        cb.push_bf16("vision_tower.transformer.layers.0.feed_forward.down_proj.weight", vec![4, 8], &[0.25; 32]);
        cb.push_bf16("multi_modal_projector.norm.weight", vec![4], &[1.0; 4]);
        cb.push_bf16("multi_modal_projector.linear_1.weight", vec![6, 4], &[0.5; 24]);
        cb.push_bf16("multi_modal_projector.linear_2.weight", vec![6, 6], &[0.5; 36]);

        // Embedding table [vocab=16, hidden=6] with unique sentinel on row 10 (`[IMG_BREAK]`).
        let mut embd = vec![0.0_f32; 16 * 6];
        for c in 0..6 {
            embd[10 * 6 + c] = 42.0 + (c as f32);
        }
        cb.push_f32("language_model.model.embed_tokens.weight", vec![16, 6], &embd);

        let chunk_ref = store.put_bytes(&cb.buf).expect("chunk");
        let mut config = Config::new();
        config.insert(
            "architectures".into(),
            serde_json::json!(["Mistral3ForConditionalGeneration"]),
        );
        config.insert("image_break_token_id".into(), serde_json::json!(10));
        config.insert("spatial_merge_size".into(), serde_json::json!(2));
        config.insert("text_config".into(), serde_json::json!({ "hidden_size": 6 }));
        config.insert(
            "vision_config".into(),
            serde_json::json!({
                "model_type": "pixtral",
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "patch_size": 2,
                "image_size": 16,
                "hidden_act": "silu",
            }),
        );

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: cb.tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let root = tempfile::tempdir().unwrap();
        let res = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path()).expect("pixtral");
        assert_eq!(res.projector_kind, VisionProjectorKind::Pixtral);

        let gguf = parse_gguf_v3(&fs::read(&res.path).unwrap());
        assert_eq!(
            gguf.kv.get("clip.projector_type"),
            Some(&GgufValue::String("pixtral".into()))
        );
        assert_eq!(gguf.kv.get("clip.use_silu"), Some(&GgufValue::Bool(true)));

        // Verify `[IMG_BREAK]` row 10 extracted accurately.
        let brk = &gguf.tensors["v.token_embd.img_break"];
        assert_eq!(brk.ggml_type, GGML_TYPE_F32);
        assert_eq!(brk.ne, vec![6]);
        let brk_vals: Vec<f32> = brk
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(brk_vals, vec![42.0, 43.0, 44.0, 45.0, 46.0, 47.0]);

        // Verify Q row permutation: upstream rows [0, 1, 2, 3] -> gguf rows [0, 2, 1, 3].
        let q = &gguf.tensors["v.blk.0.attn_q.weight"];
        let q_rows: Vec<f32> = q
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|row| f16_to_f32(u16::from_le_bytes([row[0], row[1]])))
            .collect();
        assert_eq!(q_rows, vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn cleans_up_temp_file_atomically_on_error_and_refuses_symlinks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");
        let mut cb = ChunkBuilder::new();

        // Valid header & plan metadata, EXCEPT the last tensor uses an unsupported vision dtype
        // (`F64`), so `write_mmproj_atomic` creates the temp file, writes the header + first 4
        // tensors, then fails mid-stream on the 5th tensor and MUST unlink its temp file cleanly!
        cb.push_bf16("model.visual.patch_embed.proj.weight", vec![4, 3, 2, 2, 2], &[1.0; 96]);
        cb.push_bf16("model.visual.patch_embed.proj.bias", vec![4], &[0.0; 4]);
        cb.push_bf16("model.visual.pos_embed.weight", vec![16, 4], &[0.0; 64]);
        cb.push_bf16("model.visual.merger.linear_fc1.weight", vec![16, 16], &[0.0; 256]);
        cb.push_plain(
            "model.visual.merger.linear_fc2.weight",
            Dtype::F64,
            vec![6, 16],
            &[0u8; 6 * 16 * 8],
        );

        let chunk_ref = store.put_bytes(&cb.buf).expect("chunk");
        let mut config = Config::new();
        config.insert(
            "architectures".into(),
            serde_json::json!(["Qwen3VLForConditionalGeneration"]),
        );
        config.insert(
            "vision_config".into(),
            serde_json::json!({
                "depth": 1,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_heads": 2,
                "out_hidden_size": 6,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 16,
            }),
        );
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: cb.tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let root = tempfile::tempdir().expect("root");
        let err = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path())
            .expect_err("unsupported vision dtype must fail synthesis mid-stream");
        assert!(
            err.to_string().contains("unsupported vision tensor dtype"),
            "unexpected: {err}"
        );

        // Cache directory must have ZERO leftover `.tmp-*` or final `.gguf` files!
        let cache_dir = root.path().join(MMPROJ_CACHE_DIR);
        let leftover: Vec<_> = fs::read_dir(&cache_dir)
            .expect("read cache dir")
            .collect::<std::result::Result<Vec<_>, _>>()
            .expect("entries");
        assert!(
            leftover.is_empty(),
            "expected zero leftover files on error, found: {leftover:?}"
        );

        // Symlink refusal check on Unix.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let (_sdir2, ck_ok) =
                make_qwen3vl_fixture("Qwen3VLForConditionalGeneration", 1, &[], false);
            let root2 = tempfile::tempdir().unwrap();
            let cache_target = mmproj_cache_path(root2.path(), &ck_ok, "text_encoder").unwrap();
            fs::create_dir_all(cache_target.parent().unwrap()).unwrap();
            let victim = root2.path().join("victim.txt");
            fs::write(&victim, b"untouched").unwrap();
            symlink(&victim, &cache_target).unwrap();

            let err = ensure_cached_mmproj(&ck_ok, Some("text_encoder"), root2.path())
                .expect_err("symlink cache target must be refused");
            assert!(err.to_string().contains("symlink"), "unexpected: {err}");
            assert_eq!(fs::read(&victim).unwrap(), b"untouched");
        }
    }

    #[test]
    fn non_vision_checkpoint_is_not_detected_as_vision_encoder() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let mut cb = ChunkBuilder::new();
        cb.push_f32("model.embed_tokens.weight", vec![8, 4], &[0.1; 32]);
        let chunk_ref = store.put_bytes(&cb.buf).unwrap();
        let mut config = Config::new();
        config.insert("architectures".into(), serde_json::json!(["Qwen3ForCausalLM"]));
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: cb.tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        assert!(!checkpoint_has_vision_encoder(&ck, None));
        assert!(build_mmproj_plan(&ck, None).is_err());
    }

    #[test]
    fn ensure_cached_mmproj_with_lora_bakes_vision_delta_into_distinct_cache_file() {
        let (_dir, ck) = make_qwen3vl_fixture("Qwen3VLForConditionalGeneration", 1, &[], false);
        let root = tempfile::tempdir().unwrap();

        // Build a matching LoRA checkpoint targeting `visual.blocks.0.attn.qkv` ([3*d, d] = [12, 4]).
        let lora_dir = tempfile::tempdir().unwrap();
        let lora_store = Store::shared(lora_dir.path()).unwrap();
        let mut lcb = ChunkBuilder::new();
        // r = 2, alpha = 0.5 -> scale = 0.25. A = ones([2, 4]), B = ones([12, 2]) => delta = 0.25 * 2 = +0.5 everywhere!
        lcb.push_f32(
            "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight",
            vec![2, 4],
            &[1.0; 8],
        );
        lcb.push_f32(
            "base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight",
            vec![12, 2],
            &[1.0; 24],
        );
        let lora_chunk = lora_store.put_bytes(&lcb.buf).unwrap();
        let mut lcfg = Config::new();
        lcfg.insert("peft_type".into(), serde_json::json!("LORA"));
        lcfg.insert("r".into(), serde_json::json!(2));
        lcfg.insert("lora_alpha".into(), serde_json::json!(0.5));
        let lora_header = Header::new(
            vec![lora_chunk],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config: lcfg,
                tensors: lcb.tensors,
                assets: BTreeMap::new(),
                config_file: Some("adapter_config.json".into()),
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let lora_ref = lora_store
            .put_bytes(&lora_header.to_cbor().unwrap())
            .unwrap();
        let lora_ck = lora_store.checkpoint(&lora_ref).unwrap();
        let overlay = crate::lora::LoraOverlay::from_checkpoints(vec![(lora_ck, None)]).unwrap();

        let base_res = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path()).unwrap();
        let lora_res =
            ensure_cached_mmproj_with_lora(&ck, Some("text_encoder"), Some(&overlay), root.path())
                .unwrap();

        assert_ne!(
            base_res.path, lora_res.path,
            "LoRA-baked mmproj must never alias base mmproj cache path"
        );
        assert!(!lora_res.cache_hit);

        // Second call with same LoRA hits disk cache.
        let lora_res2 =
            ensure_cached_mmproj_with_lora(&ck, Some("text_encoder"), Some(&overlay), root.path())
                .unwrap();
        assert_eq!(lora_res2.path, lora_res.path);
        assert!(lora_res2.cache_hit);

        // Compare `v.blk.0.attn_qkv.weight` in base vs LoRA mmproj: every element shifted by +0.5!
        let base_gguf = parse_gguf_v3(&fs::read(&base_res.path).unwrap());
        let lora_gguf = parse_gguf_v3(&fs::read(&lora_res.path).unwrap());
        let base_qkv = base_gguf.tensors.get("v.blk.0.attn_qkv.weight").unwrap();
        let lora_qkv = lora_gguf.tensors.get("v.blk.0.attn_qkv.weight").unwrap();
        assert_eq!(base_qkv.bytes.len(), lora_qkv.bytes.len());
        for (b_pair, l_pair) in base_qkv
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(lora_qkv.bytes.as_chunks::<2>().0.iter())
        {
            let bv = tensorfs_tools::format::decode::elem::f16(u16::from_le_bytes(*b_pair));
            let lv = tensorfs_tools::format::decode::elem::f16(u16::from_le_bytes(*l_pair));
            assert!(
                ((lv - bv) - 0.5).abs() < 1e-2,
                "expected +0.5 LoRA delta on vision qkv, got base={bv}, lora={lv}"
            );
        }
    }

    #[test]
    fn ensure_cached_mmproj_handles_composed_peft_view_with_base_layer_merger_and_lora() {
        // Reproduce Ideogram 4.6 Magic Prompt composed view (`engine::adapter::compose`):
        // base `model.visual.merger.linear_fc1.{weight,bias}` and `blocks.0.attn.qkv.{weight,bias}`
        // are renamed to `.base_layer.{weight,bias}`, LoRA factors are grafted as
        // `.lora_{A,B}.adapter_0.weight`, and `model_adapters.json` is attached to the component.
        let (_base_dir, base_ck) =
            make_qwen3vl_fixture("Qwen3VLForConditionalGeneration", 1, &[], false);
        let base_comp = base_ck.component("text_encoder").unwrap();

        let view_dir = tempfile::tempdir().unwrap();
        let view_store = Store::shared(view_dir.path()).unwrap();
        let mut cb = ChunkBuilder::new();

        for t in &base_comp.tensors {
            let raw = base_ck.read("text_encoder", &t.key).unwrap();
            let floats: Vec<f32> = match &t.dtype {
                Dtype::BF16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
                    .collect(),
                Dtype::F32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
                other => panic!("unexpected fixture dtype {other:?}"),
            };
            let new_key = match t.key.as_str() {
                "model.visual.merger.linear_fc1.weight" => {
                    "model.visual.merger.linear_fc1.base_layer.weight".to_owned()
                }
                "model.visual.merger.linear_fc1.bias" => {
                    "model.visual.merger.linear_fc1.base_layer.bias".to_owned()
                }
                "model.visual.merger.linear_fc2.weight" => {
                    "model.visual.merger.linear_fc2.base_layer.weight".to_owned()
                }
                "model.visual.merger.linear_fc2.bias" => {
                    "model.visual.merger.linear_fc2.base_layer.bias".to_owned()
                }
                "model.visual.blocks.0.attn.qkv.weight" => {
                    "model.visual.blocks.0.attn.qkv.base_layer.weight".to_owned()
                }
                "model.visual.blocks.0.attn.qkv.bias" => {
                    "model.visual.blocks.0.attn.qkv.base_layer.bias".to_owned()
                }
                other => other.to_owned(),
            };
            match t.dtype {
                Dtype::BF16 => cb.push_bf16(&new_key, t.shape.clone(), &floats),
                Dtype::F32 => cb.push_f32(&new_key, t.shape.clone(), &floats),
                _ => unreachable!(),
            }
        }

        // Graft LoRA factors on `model.visual.merger.linear_fc1` ([16, 16]) and
        // `model.visual.blocks.0.attn.qkv` ([12, 4]) with r=2, alpha=0.5, strength=1.0 -> +0.5.
        let fc1_shape = base_ck
            .tensor("text_encoder", "model.visual.merger.linear_fc1.weight")
            .unwrap()
            .shape
            .clone();
        let (fc1_out, fc1_in) = (fc1_shape[0] as usize, fc1_shape[1] as usize);
        cb.push_f32(
            "model.visual.merger.linear_fc1.lora_A.adapter_0.weight",
            vec![2, fc1_in as u64],
            &vec![1.0; 2 * fc1_in],
        );
        cb.push_f32(
            "model.visual.merger.linear_fc1.lora_B.adapter_0.weight",
            vec![fc1_out as u64, 2],
            &vec![1.0; fc1_out * 2],
        );
        cb.push_f32(
            "model.visual.blocks.0.attn.qkv.lora_A.adapter_0.weight",
            vec![2, 4],
            &[1.0; 8],
        );
        cb.push_f32(
            "model.visual.blocks.0.attn.qkv.lora_B.adapter_0.weight",
            vec![12, 2],
            &[1.0; 24],
        );

        let chunk_ref = view_store.put_bytes(&cb.buf).unwrap();
        let graph_bytes = serde_json::to_vec(&serde_json::json!({
            "format": "cozy.model.lora/1",
            "layers": [
                {
                    "component": "model",
                    "target": "model.visual.merger.linear_fc1",
                    "adapter": "adapter_0",
                    "rank": 2,
                    "alpha": 0.5,
                    "strength": 1.0,
                    "dtype": "F32"
                },
                {
                    "component": "model",
                    "target": "model.visual.blocks.0.attn.qkv",
                    "adapter": "adapter_0",
                    "rank": 2,
                    "alpha": 0.5,
                    "strength": 1.0,
                    "dtype": "F32"
                }
            ],
            "adapters": []
        }))
        .unwrap();
        let graph_ref = view_store.put_bytes(&graph_bytes).unwrap();
        let mut assets = BTreeMap::new();
        assets.insert(
            crate::lora::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            graph_ref,
        );

        let view_hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: base_comp.class.clone(),
                config: base_comp.config.clone(),
                config_file: base_comp.config_file.clone(),
                tensors: cb.tensors,
                assets,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let view_ref = view_store.put_bytes(&view_hdr.to_cbor().unwrap()).unwrap();
        let view_ck = view_store.checkpoint(&view_ref).unwrap();

        assert!(checkpoint_has_vision_encoder(&view_ck, Some("model")));
        let plan = build_mmproj_plan(&view_ck, Some("model"))
            .expect("composed view mmproj plan must resolve mm.0.weight via .base_layer.weight");
        let mm0 = plan
            .tensors
            .iter()
            .find(|t| t.gguf_name == "mm.0.weight")
            .expect("mm.0.weight present");
        assert_eq!(
            mm0.source_key,
            "model.visual.merger.linear_fc1.base_layer.weight"
        );
        assert!(
            !plan
                .tensors
                .iter()
                .any(|t| t.source_key.contains(".lora_A.") || t.source_key.contains(".lora_B.")),
            "grafted LoRA factor tensors must never be emitted into mmproj"
        );

        let overlay = crate::lora::LoraOverlay::from_composed_view(&view_ck, Some("model"))
            .unwrap()
            .expect("composed LoRA overlay");
        let root = tempfile::tempdir().unwrap();
        let base_res = ensure_cached_mmproj(&base_ck, Some("text_encoder"), root.path()).unwrap();
        let view_res = ensure_cached_mmproj_with_lora(
            &view_ck,
            Some("model"),
            Some(&overlay),
            root.path(),
        )
        .unwrap();

        let base_gguf = parse_gguf_v3(&fs::read(&base_res.path).unwrap());
        let view_gguf = parse_gguf_v3(&fs::read(&view_res.path).unwrap());
        let base_mm0 = base_gguf.tensors.get("mm.0.weight").unwrap();
        let view_mm0 = view_gguf.tensors.get("mm.0.weight").unwrap();
        assert_eq!(base_mm0.bytes.len(), view_mm0.bytes.len());
        for (b_pair, v_pair) in base_mm0
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(view_mm0.bytes.as_chunks::<2>().0.iter())
        {
            let bv = tensorfs_tools::format::decode::elem::f16(u16::from_le_bytes(*b_pair));
            let vv = tensorfs_tools::format::decode::elem::f16(u16::from_le_bytes(*v_pair));
            assert!(
                ((vv - bv) - 0.5).abs() < 1e-2,
                "expected +0.5 composed LoRA delta on mm.0.weight, got base={bv}, view={vv}"
            );
        }
    }

    #[test]
    fn bundled_raw_mmproj_asset_materializes_caches_and_rejects_bad_inputs() {
        assert!(is_bundled_mmproj_asset_name("mmproj-BF16.gguf"));
        assert!(is_bundled_mmproj_asset_name("vision/Qwen4-mmproj-F16.GGUF"));
        assert!(!is_bundled_mmproj_asset_name("mmproj-BF16.gguf.json"));
        assert!(!is_bundled_mmproj_asset_name("Qwen4-35B-A3B-Q4_K_M.gguf"));
        assert!(!is_bundled_mmproj_asset_name("../mmproj-BF16.gguf"));
        assert!(!is_bundled_mmproj_asset_name("/abs/mmproj-BF16.gguf"));

        // Minimal valid GGUF v3 payload (24-byte header + 8 bytes alignment padding = 32 bytes).
        let mut fake_mmproj = Vec::new();
        fake_mmproj.extend_from_slice(b"GGUF");
        fake_mmproj.extend_from_slice(&3u32.to_le_bytes());
        fake_mmproj.extend_from_slice(&0u64.to_le_bytes());
        fake_mmproj.extend_from_slice(&0u64.to_le_bytes());
        fake_mmproj.resize(32, 0);

        let store_dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(store_dir.path()).unwrap();
        let mmproj_ref = store.put_bytes(&fake_mmproj).unwrap();

        let mut assets = BTreeMap::new();
        assets.insert("mmproj-BF16.gguf".to_owned(), mmproj_ref);
        let mut config = serde_json::Map::new();
        config.insert(
            "gguf".to_owned(),
            serde_json::json!({
                "general.architecture": { "type": "string", "value": "qwen4exp" }
            }),
        );
        let header = Header::new(
            vec![],
            None,
            vec![Component {
                name: "model".to_owned(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![],
                assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        assert!(!checkpoint_has_vision_encoder(&ck, Some("model")));
        assert!(checkpoint_has_bundled_mmproj(&ck, Some("model")));

        let root = tempfile::tempdir().unwrap();
        let first = ensure_cached_bundled_mmproj(&ck, Some("model"), root.path()).unwrap();
        assert!(!first.cache_hit);
        assert_eq!(first.bytes_on_disk, 32);
        assert_eq!(first.source_label, "model/mmproj-BF16.gguf");
        assert_eq!(fs::read(&first.path).unwrap(), fake_mmproj);

        let second = ensure_cached_bundled_mmproj(&ck, Some("model"), root.path()).unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.path, first.path);

        // Reject corrupt non-GGUF bundled asset cleanly.
        let bad_ref = store.put_bytes(&vec![0xAAu8; 64]).unwrap();
        let mut bad_assets = BTreeMap::new();
        bad_assets.insert("mmproj-bad.gguf".to_owned(), bad_ref);
        let mut bad_cfg = serde_json::Map::new();
        bad_cfg.insert(
            "gguf".to_owned(),
            serde_json::json!({ "general.architecture": { "type": "string", "value": "qwen4exp" } }),
        );
        let bad_hdr = Header::new(
            vec![],
            None,
            vec![Component {
                name: "model".to_owned(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config: bad_cfg,
                tensors: vec![],
                assets: bad_assets,
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let bad_hdr_ref = store.put_bytes(&bad_hdr.to_cbor().unwrap()).unwrap();
        let bad_ck = store.checkpoint(&bad_hdr_ref).unwrap();
        let err = ensure_cached_bundled_mmproj(&bad_ck, Some("model"), root.path())
            .expect_err("corrupt non-GGUF mmproj must fail");
        assert!(err.to_string().contains("GGUF"), "unexpected err: {err}");

        // Uppercase `.GGUF` extension is stripped cleanly (no double `.GGUF.gguf`).
        assert_eq!(
            strip_gguf_suffix_ascii_case_insensitive("Qwen4-mmproj-BF16.GGUF"),
            "Qwen4-mmproj-BF16"
        );
    }

    #[test]
    fn bundled_imported_mmproj_component_applies_permute_qk_rows() {
        // 4 rows x 2 cols of F32 with 1 head -> row indices [0, 1, 2, 3] permute to [0, 2, 1, 3].
        let rows_in: [[f32; 2]; 4] = [
            [10.0, 11.0],
            [20.0, 21.0],
            [30.0, 31.0],
            [40.0, 41.0],
        ];
        let raw_bytes: Vec<u8> = rows_in
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let expected_permuted = permute_qk_rows(&raw_bytes, 4, 1).expect("expected permute");
        assert_ne!(expected_permuted, raw_bytes, "permutation must change row order");

        let store_dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(store_dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&raw_bytes).unwrap();

        let meta_json = serde_json::json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "clip"],
                ["general.type", "string", "mmproj"]
            ],
            "tensors": [
                {
                    "name": "v.blk.0.attn_q.weight",
                    "type": "f32",
                    "ne": [2, 4],
                    "from": [["mmproj", "v.blk.0.attn_q.weight", ""]],
                    "permute": 1
                }
            ]
        });
        let meta_ref = store
            .put_bytes(&serde_json::to_vec(&meta_json).unwrap())
            .unwrap();

        let mut model_cfg = serde_json::Map::new();
        model_cfg.insert(
            "gguf".to_owned(),
            serde_json::json!({ "general.architecture": { "type": "string", "value": "qwen4exp" } }),
        );
        let mut mmproj_assets = BTreeMap::new();
        mmproj_assets.insert("mmproj-BF16.gguf.json".to_owned(), meta_ref);

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![
                Component {
                    name: "model".to_owned(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config: model_cfg,
                    tensors: vec![],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "mmproj".to_owned(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config: serde_json::Map::new(),
                    tensors: vec![Tensor {
                        key: "v.blk.0.attn_q.weight".to_owned(),
                        dtype: Dtype::F32,
                        shape: vec![4, 2],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: raw_bytes.len() as u64,
                        }),
                    }],
                    assets: mmproj_assets,
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        assert!(checkpoint_has_bundled_mmproj(&ck, Some("model")));
        let root = tempfile::tempdir().unwrap();
        let res = ensure_cached_bundled_mmproj(&ck, Some("model"), root.path()).unwrap();
        assert!(!res.cache_hit);
        assert_eq!(res.source_label, "component:mmproj");

        let parsed = parse_gguf_v3(&fs::read(&res.path).unwrap());
        let written = parsed.tensors.get("v.blk.0.attn_q.weight").unwrap();
        assert_eq!(
            written.bytes, expected_permuted,
            "ImportedComponent must write the permuted Q/K rows returned by permute_qk_rows"
        );
    }

    #[test]
    fn bundled_imported_mmproj_component_resolves_composed_component_rename() {
        let raw_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let store_dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(store_dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&raw_bytes).unwrap();

        // Simulate `cozy model upload <mmproj.gguf> ... --base <ckpt>:mmproj`:
        // `.gguf.json` still records import-time component name `"model"` even though
        // the component was composed as `"mmproj"`.
        let meta_json = serde_json::json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "clip"],
                ["general.type", "string", "mmproj"]
            ],
            "tensors": [
                {
                    "name": "v.patch_embd.weight",
                    "type": "f32",
                    "ne": [4],
                    "from": [["model", "v.patch_embd.weight", ""]]
                }
            ]
        });
        let meta_ref = store
            .put_bytes(&serde_json::to_vec(&meta_json).unwrap())
            .unwrap();

        let mut model_cfg = serde_json::Map::new();
        model_cfg.insert(
            "gguf".to_owned(),
            serde_json::json!({ "general.architecture": { "type": "string", "value": "qwen4exp" } }),
        );
        let mut mmproj_assets = BTreeMap::new();
        mmproj_assets.insert("mmproj-Qwen4-BF16.gguf.json".to_owned(), meta_ref);

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![
                Component {
                    name: "model".to_owned(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config: model_cfg,
                    tensors: vec![],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "mmproj".to_owned(),
                    class: ClassRef::new("cozy", "0", "ggml"),
                    config: serde_json::Map::new(),
                    tensors: vec![Tensor {
                        key: "v.patch_embd.weight".to_owned(),
                        dtype: Dtype::F32,
                        shape: vec![4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: raw_bytes.len() as u64,
                        }),
                    }],
                    assets: mmproj_assets,
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        assert!(checkpoint_has_bundled_mmproj(&ck, Some("model")));
        let root = tempfile::tempdir().unwrap();
        let res = ensure_cached_bundled_mmproj(&ck, Some("model"), root.path()).unwrap();
        assert!(!res.cache_hit);
        assert_eq!(res.source_label, "component:mmproj");

        let parsed = parse_gguf_v3(&fs::read(&res.path).unwrap());
        let written = parsed.tensors.get("v.patch_embd.weight").unwrap();
        assert_eq!(
            written.bytes, raw_bytes,
            "composed mmproj component must resolve tensors under its renamed component"
        );
    }

    #[test]
    fn mmproj_cache_lru_pruning_protects_active_entry_touches_mtime_and_cleans_stale_tmps() {
        let default_cfg = MmprojCacheConfig::default();
        assert_eq!(
            default_cfg.max_cache_bytes, None,
            "default mmproj-cache must have no hardcoded GiB ceiling"
        );
        assert_eq!(
            default_cfg.min_free_headroom_bytes,
            DEFAULT_MIN_MMPROJ_FREE_HEADROOM_BYTES,
            "default mmproj-cache must preserve 8 GiB free disk headroom"
        );

        let (_store_dir, ck) =
            make_qwen3vl_fixture("Qwen3VLForConditionalGeneration", 2, &[], false);
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(MMPROJ_CACHE_DIR);

        // 1. Cold synthesize into `<root>/mmproj-cache/` and backdate its mtime to 600s ago.
        let first = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path())
            .expect("first synthesis");
        assert!(!first.cache_hit);
        let old_time = SystemTime::now() - Duration::from_secs(600);
        platform::durable::set_times(&first.path, fs::FileTimes::new().set_modified(old_time))
            .unwrap();

        // 2. Plant two newer sibling `.gguf` entries + one stale temp + one fresh temp.
        let make_file = |name: &str, size: u64, age_secs: u64| -> PathBuf {
            let p = cache_dir.join(name);
            let f = File::create(&p).unwrap();
            f.set_len(size).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(age_secs))
                .unwrap();
            p
        };
        let older_unused = make_file("1111_older.gguf", 4096, 300);
        let newer_unused = make_file("2222_newer.gguf", 4096, 200);
        let stale_tmp = make_file(".tmp-mmproj-99999-0.gguf", 1024, 2000);
        let fresh_tmp = make_file(".tmp-mmproj-99999-1.gguf", 1024, 5);

        // 3. Cache hit MUST refresh mtime of `first.path` (so `older_unused` becomes LRU!)
        //    and clean up the stale temp file while keeping the fresh temp file!
        let second = ensure_cached_mmproj(&ck, Some("text_encoder"), root.path())
            .expect("second cache hit");
        assert!(second.cache_hit);
        assert_eq!(second.path, first.path);
        let refreshed_mtime = fs::metadata(&second.path).unwrap().modified().unwrap();
        assert!(
            refreshed_mtime > old_time + Duration::from_secs(300),
            "cache hit must refresh mmproj mtime for true LRU ordering"
        );
        assert!(!stale_tmp.exists(), "stale .tmp-mmproj-* must be cleaned");
        assert!(fresh_tmp.exists(), "fresh in-flight .tmp-mmproj-* must be preserved");

        // Plant another stale tmp to verify `prune_mmproj_cache_with_free_at` counter directly too.
        let stale_tmp2 = make_file(".tmp-mmproj-88888-2.gguf", 512, 1500);

        // 4. Prune with explicit cap fitting `first` + `newer_unused` (evicting `older_unused` only).
        let cap_two = first.bytes_on_disk + 4096;
        let res = prune_mmproj_cache_with_free_at(
            &cache_dir,
            None,
            &MmprojCacheConfig {
                max_cache_bytes: Some(cap_two),
                min_free_headroom_bytes: 0,
            },
            SystemTime::now(),
            STALE_MMPROJ_TMP_AGE,
            |_| Some(64 * 1024 * 1024 * 1024),
        );
        assert_eq!(res.removed_stale_tmps, 1);
        assert!(!stale_tmp2.exists());
        assert!(fresh_tmp.exists());
        assert_eq!(res.evicted_files, 1);
        assert_eq!(res.evicted_bytes, 4096);
        assert!(!older_unused.exists(), "oldest unhit mmproj entry must be evicted first");
        assert!(newer_unused.exists(), "newer sibling must survive");
        assert!(
            first.path.exists(),
            "recently-hit mmproj entry must survive LRU eviction"
        );

        // 5. Free-disk headroom eviction (with `max_cache_bytes: None`) while protecting `first.path`
        //    MUST evict `newer_unused` and NEVER evict the protected active entry.
        let res_headroom = prune_mmproj_cache_with_free_at(
            &cache_dir,
            Some(&first.path),
            &MmprojCacheConfig {
                max_cache_bytes: None,
                min_free_headroom_bytes: 8192,
            },
            SystemTime::now(),
            STALE_MMPROJ_TMP_AGE,
            |_| Some(4096),
        );
        assert_eq!(res_headroom.evicted_files, 1);
        assert!(!newer_unused.exists(), "unprotected sibling must be evicted for disk headroom");
        assert!(
            first.path.exists(),
            "protected active/newly written mmproj entry must NEVER be evicted"
        );

        // 6. Pre-write disk space guard rejects an entry larger than free disk (no 4 GiB hard cap).
        let oos = ensure_mmproj_disk_space_with_free(
            &cache_dir,
            Some(&first.path),
            6 * 1024 * 1024 * 1024,
            &default_cfg,
            |_| Some(2 * 1024 * 1024 * 1024),
        );
        assert!(oos.is_err(), "must reject mmproj exceeding available disk space");
        assert!(
            ensure_mmproj_disk_space_with_free(
                &cache_dir,
                Some(&first.path),
                6 * 1024 * 1024 * 1024,
                &default_cfg,
                |_| Some(32 * 1024 * 1024 * 1024),
            )
            .is_ok(),
            "must allow > 4 GiB mmproj when disk headroom is sufficient"
        );
    }

    #[test]
    fn read_embedding_row_f32_reads_across_multiple_chunks_and_rejects_oob() {
        // 8 rows x 6 BF16 elements = 12 bytes/row, 96 bytes total.
        // Start at non-zero 4 KiB aligned offset 4096 in chunk 0 (length 4116 -> 20 bytes in chunk 0),
        // continue through chunk 1 (length 34), chunk 2 (length 26), chunk 3 (length 40 -> 16 bytes used).
        // Row boundaries cross chunk 0->1, chunk 1->2, and chunk 2->3!
        let vocab = 8usize;
        let hidden = 6usize;
        let mut all_vals = Vec::with_capacity(vocab * hidden);
        let mut payload = Vec::with_capacity(vocab * hidden * 2);
        for r in 0..vocab {
            for c in 0..hidden {
                let v = ((r * 10 + c + 1) as f32) * 0.25;
                let bf16_bits = (v.to_bits() >> 16) as u16;
                let exact = f32::from_bits((bf16_bits as u32) << 16);
                all_vals.push(exact);
                payload.extend_from_slice(&bf16_bits.to_le_bytes());
            }
        }
        assert_eq!(payload.len(), 96);

        let mut chunk0 = vec![0xAAu8; 4096];
        chunk0.extend_from_slice(&payload[0..20]); // 4116 bytes total
        let chunk1 = payload[20..54].to_vec(); // 34 bytes
        let chunk2 = payload[54..80].to_vec(); // 26 bytes
        let mut chunk3 = payload[80..96].to_vec();
        chunk3.extend_from_slice(&[0xBBu8; 24]); // 40 bytes total

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let c0 = store.put_bytes(&chunk0).unwrap();
        let c1 = store.put_bytes(&chunk1).unwrap();
        let c2 = store.put_bytes(&chunk2).unwrap();
        let c3 = store.put_bytes(&chunk3).unwrap();

        let tensor = Tensor {
            key: "model.language_model.embed_tokens.weight".to_owned(),
            dtype: Dtype::BF16,
            shape: vec![vocab as u64, hidden as u64],
            body: Body::Data(Location {
                chunk: 0,
                offset: 4096,
                length: payload.len() as u64,
            }),
        };
        let header = Header::new(
            vec![c0, c1, c2, c3],
            None,
            vec![Component {
                name: "model".to_owned(),
                class: ClassRef::new("transformers", "4", "Qwen3_5MoeForConditionalGeneration"),
                config: serde_json::Map::new(),
                tensors: vec![tensor],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();
        let stored = ck
            .tensor("model", "model.language_model.embed_tokens.weight")
            .unwrap();

        for r in 0..vocab {
            let got = read_embedding_row_f32(&ck, "model", stored, r as u64)
                .unwrap_or_else(|e| panic!("row {r} failed: {e}"));
            let expected = &all_vals[r * hidden..(r + 1) * hidden];
            assert_eq!(got, expected, "row {r} mismatch across multi-chunk spans");
        }

        let err = read_embedding_row_f32(&ck, "model", stored, vocab as u64)
            .expect_err("out-of-bounds row must be rejected");
        assert!(
            err.to_string().contains("out of bounds"),
            "unexpected oob error: {err}"
        );
    }

    #[test]
    fn parallel_mmproj_synthesis_with_lora_is_byte_identical_to_sequential() {
        // 4 vision blocks + 2 deepstack mergers => > 32 tensors (spans multiple parallel batches).
        let (_dir, ck) =
            make_qwen3vl_fixture("Qwen3VLForConditionalGeneration", 4, &[1, 3], false);
        let plan = build_mmproj_plan(&ck, Some("text_encoder")).expect("plan");
        assert!(
            plan.tensors.len() > MMPROJ_PARALLEL_BATCH_MAX_TENSORS,
            "fixture must exceed one parallel batch (got {} tensors)",
            plan.tensors.len()
        );

        let lora_dir = tempfile::tempdir().unwrap();
        let lora_store = Store::shared(lora_dir.path()).unwrap();
        let mut lcb = ChunkBuilder::new();
        for blk in 0..4 {
            let a_qkv: Vec<f32> = (0..(2 * 4)).map(|i| ((i + blk) as f32) * 0.125).collect();
            let b_qkv: Vec<f32> = (0..(12 * 2)).map(|i| ((i + blk * 3) as f32) * 0.0625).collect();
            lcb.push_f32(
                &format!("base_model.model.model.visual.blocks.{blk}.attn.qkv.lora_A.weight"),
                vec![2, 4],
                &a_qkv,
            );
            lcb.push_f32(
                &format!("base_model.model.model.visual.blocks.{blk}.attn.qkv.lora_B.weight"),
                vec![12, 2],
                &b_qkv,
            );
            let a_proj: Vec<f32> = (0..(2 * 4)).map(|i| -((i + blk) as f32) * 0.05).collect();
            let b_proj: Vec<f32> = (0..(4 * 2)).map(|i| ((i + blk) as f32) * 0.1).collect();
            lcb.push_f32(
                &format!("base_model.model.model.visual.blocks.{blk}.attn.proj.lora_A.weight"),
                vec![2, 4],
                &a_proj,
            );
            lcb.push_f32(
                &format!("base_model.model.model.visual.blocks.{blk}.attn.proj.lora_B.weight"),
                vec![4, 2],
                &b_proj,
            );
        }
        let lora_chunk = lora_store.put_bytes(&lcb.buf).unwrap();
        let mut lcfg = Config::new();
        lcfg.insert("peft_type".into(), serde_json::json!("LORA"));
        lcfg.insert("r".into(), serde_json::json!(2));
        lcfg.insert("lora_alpha".into(), serde_json::json!(1.0));
        let lora_header = Header::new(
            vec![lora_chunk],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config: lcfg,
                tensors: lcb.tensors,
                assets: BTreeMap::new(),
                config_file: Some("adapter_config.json".into()),
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let lora_ref = lora_store
            .put_bytes(&lora_header.to_cbor().unwrap())
            .unwrap();
        let lora_ck = lora_store.checkpoint(&lora_ref).unwrap();
        let overlay = crate::lora::LoraOverlay::from_checkpoints(vec![(lora_ck, None)]).unwrap();

        let header_bytes = encode_mmproj_header(&plan).expect("header");
        let expected_total_len = (header_bytes.len() as u64) + plan.total_data_bytes;

        let out_dir = tempfile::tempdir().unwrap();
        let seq_dest = out_dir.path().join("seq.gguf");
        let par_dest = out_dir.path().join("par.gguf");

        write_mmproj_atomic_with_threads(
            &ck,
            &plan,
            Some(&overlay),
            &header_bytes,
            &seq_dest,
            expected_total_len,
            1,
        )
        .expect("sequential write");
        write_mmproj_atomic_with_threads(
            &ck,
            &plan,
            Some(&overlay),
            &header_bytes,
            &par_dest,
            expected_total_len,
            8,
        )
        .expect("parallel write");

        let seq_bytes = fs::read(&seq_dest).unwrap();
        let par_bytes = fs::read(&par_dest).unwrap();
        assert_eq!(
            par_bytes, seq_bytes,
            "parallel batched mmproj synthesis must produce byte-for-byte identical .gguf output"
        );

        let cache_root = tempfile::tempdir().unwrap();
        let cached = ensure_cached_mmproj_with_lora(
            &ck,
            Some("text_encoder"),
            Some(&overlay),
            cache_root.path(),
        )
        .expect("cached synthesis");
        let cached_bytes = fs::read(&cached.path).unwrap();
        assert_eq!(
            cached_bytes, seq_bytes,
            "ensure_cached_mmproj_with_lora must match sequential synthesis byte-for-byte"
        );
    }

    #[test]
    fn load_preprocessor_config_matches_processor_subdirectory_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let preproc_json = serde_json::json!({
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5]
        });
        let preproc_ref = store
            .put_bytes(&serde_json::to_vec(&preproc_json).unwrap())
            .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert("processor/preprocessor_config.json".to_owned(), preproc_ref);
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("qwen3_vl", "1", "Qwen3VLForConditionalGeneration"),
            config: Config::new(),
            tensors: Vec::new(),
            assets,
            ..Default::default()
        };
        let hdr = Header::new(Vec::new(), None, vec![comp], BTreeMap::new()).unwrap();
        let ck_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&ck_ref).unwrap();
        let loaded = load_preprocessor_config(&ck, ck.component("text_encoder").unwrap())
            .expect("must load processor/preprocessor_config.json");
        assert_eq!(loaded.get("min_pixels").and_then(Json::as_u64), Some(65536));
        assert_eq!(
            loaded.get("max_pixels").and_then(Json::as_u64),
            Some(16777216)
        );

        // Target component's `processor_config.json` must take priority over a sibling component's
        // `preprocessor_config.json`.
        let target_ref = store
            .put_bytes(&serde_json::to_vec(&serde_json::json!({"min_pixels": 12345})).unwrap())
            .unwrap();
        let sibling_ref = store
            .put_bytes(&serde_json::to_vec(&serde_json::json!({"min_pixels": 99999})).unwrap())
            .unwrap();
        let mut target_assets = BTreeMap::new();
        target_assets.insert("processor_config.json".to_owned(), target_ref);
        let mut sibling_assets = BTreeMap::new();
        sibling_assets.insert("preprocessor_config.json".to_owned(), sibling_ref);
        let hdr2 = Header::new(
            Vec::new(),
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("qwen3_vl", "1", "Qwen3VLForConditionalGeneration"),
                    config: Config::new(),
                    tensors: Vec::new(),
                    assets: target_assets,
                    ..Default::default()
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("qwen3_vl", "1", "Qwen3VLProcessor"),
                    config: Config::new(),
                    tensors: Vec::new(),
                    assets: sibling_assets,
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let ck2_ref = store.put_bytes(&hdr2.to_cbor().unwrap()).unwrap();
        let ck2 = store.checkpoint(&ck2_ref).unwrap();
        let loaded2 = load_preprocessor_config(&ck2, ck2.component("text_encoder").unwrap())
            .expect("must prefer target component processor_config.json");
        assert_eq!(loaded2.get("min_pixels").and_then(Json::as_u64), Some(12345));
    }
}
