//! Qwen-family [`LlmArchSpec`] implementations (`qwen3`, `qwen3_vl`, `qwen3_5`, `qwen4`) and
//! Qwen-specific HF/GGUF (+ mmproj) configuration parsers (`cr-470`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw backend imports.

#![forbid(unsafe_code)]

use serde_json::Value as Json;
use strassen::author::{CheckpointWeightStore, GgufMetadata, GgufValue, WeightResolver};
use strassen::prelude::Lm;
use strassen::tokenizer::Tokenizer;
use strassen::{Error, Result};
use strassen_model::native_llm::{
    CozytensorsConfigCtx, GgufConfigCtx, LlmArchRegistry, LlmArchSpec, LlmSamplingDefaults,
    MountedArchFacts, ParsedLlmConfig, compact_arch_tag, count_retained_layers,
    extract_eos_token_ids, gguf_kv_json_to_common_hf_json, gguf_meta_to_common_hf_json,
    has_mtp_draft_weights, load_scoped_preprocessor_map, register_global_llm_archs,
};
use tensorfs::format::Component as CozyComponent;
use tensorfs::store::Checkpoint;

use crate::qwen3::{self, Qwen3Config};
use crate::qwen3_5::{self, Qwen35Config};
use crate::qwen3_vl::{
    self, DEFAULT_IMAGE_PAD_ID, DEFAULT_VIDEO_PAD_ID, DEFAULT_VIDEO_SAMPLE_FPS,
    DEFAULT_VISION_END_ID, DEFAULT_VISION_START_ID, Qwen3VlConfig, Qwen3VlVisionConfig,
};
use crate::qwen4::{self, Qwen4Config};

/// Canonical Qwen3 dense architecture specification (`"qwen3"`).
pub struct Qwen3ArchSpec;
/// Canonical Qwen3-VL multimodal architecture specification (`"qwen3_vl"`).
pub struct Qwen3VlArchSpec;
/// Canonical Qwen3.5 hybrid GDN + full-attention + MTP architecture specification (`"qwen3_5"`).
pub struct Qwen35ArchSpec;
/// Canonical Qwen4 MoE + Hyper-Connections + QSA + PLE architecture specification (`"qwen4"`).
pub struct Qwen4ArchSpec;

pub static QWEN3_ARCH: Qwen3ArchSpec = Qwen3ArchSpec;
pub static QWEN3_VL_ARCH: Qwen3VlArchSpec = Qwen3VlArchSpec;
pub static QWEN3_5_ARCH: Qwen35ArchSpec = Qwen35ArchSpec;
pub static QWEN4_ARCH: Qwen4ArchSpec = Qwen4ArchSpec;

/// All built-in Qwen [`LlmArchSpec`] descriptors.
pub const ARCHITECTURES: &[&'static dyn LlmArchSpec] =
    &[&QWEN3_ARCH, &QWEN3_VL_ARCH, &QWEN3_5_ARCH, &QWEN4_ARCH];

/// Return all Qwen [`LlmArchSpec`] descriptors.
#[inline]
pub fn architectures() -> &'static [&'static dyn LlmArchSpec] {
    ARCHITECTURES
}

/// Register all Qwen architectures into `registry` (idempotent).
pub fn register_architectures(registry: &mut LlmArchRegistry) {
    registry.register_all(ARCHITECTURES);
}

/// Register all Qwen architectures into the process-wide default [`LlmArchRegistry`] (idempotent).
pub fn register_global_architectures() {
    register_global_llm_archs(ARCHITECTURES);
}

// ============================================================================
// Shared Qwen Vision / Preprocessor / Qwen4Exp GGUF Helpers
// ============================================================================

fn apply_qwen3vl_preprocessor_overrides(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    vision: &mut Qwen3VlVisionConfig,
) {
    let Some(obj) = load_scoped_preprocessor_map(ckpt, comp) else {
        return;
    };
    let min_px = obj.get("min_pixels").and_then(Json::as_u64).or_else(|| {
        obj.get("size")
            .and_then(|s| s.get("shortest_edge"))
            .and_then(Json::as_u64)
    });
    let max_px = obj.get("max_pixels").and_then(Json::as_u64).or_else(|| {
        obj.get("size")
            .and_then(|s| s.get("longest_edge"))
            .and_then(Json::as_u64)
    });
    if let (Some(lo), Some(hi)) = (min_px, max_px)
        && lo > 0
        && hi >= lo
    {
        vision.min_pixels = lo;
        vision.max_pixels = hi;
    } else if let Some(lo) = min_px
        && lo > 0
        && lo <= vision.max_pixels
    {
        vision.min_pixels = lo;
    } else if let Some(hi) = max_px
        && hi >= vision.min_pixels
    {
        vision.max_pixels = hi;
    }
    if let Some(arr) = obj.get("image_mean").and_then(Json::as_array)
        && arr.len() == 3
        && let (Some(a), Some(b), Some(c)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
    {
        vision.image_mean = [a as f32, b as f32, c as f32];
    }
    if let Some(arr) = obj.get("image_std").and_then(Json::as_array)
        && arr.len() == 3
        && let (Some(a), Some(b), Some(c)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
    {
        vision.image_std = [a as f32, b as f32, c as f32];
    }
}

fn sync_vision_token_ids_from_tokenizer(vision: &mut Qwen3VlVisionConfig, tok: &Tokenizer) {
    if let Some(id) = tok.token_to_id("<|vision_start|>") {
        vision.vision_start_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|vision_end|>") {
        vision.vision_end_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|image_pad|>") {
        vision.image_pad_token_id = id;
    }
    if let Some(id) = tok.token_to_id("<|video_pad|>") {
        vision.video_pad_token_id = id;
    }
}

fn has_mounted_vision_weights(store: &CheckpointWeightStore, slot: &str) -> bool {
    store.contains(slot, "v.patch_embd.weight") || store.contains(slot, "v.patch_embd.0.weight")
}

fn build_qwen3vl_vision_config_from_mmproj_json(
    store: &CheckpointWeightStore,
    slot: &str,
    raw: &Json,
    text_hidden_size: usize,
) -> Option<Qwen3VlVisionConfig> {
    let obj = raw.as_object()?;
    let get_usize = |key: &str| -> Option<usize> {
        obj.get(key)
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
            })
            .and_then(|u| usize::try_from(u).ok())
    };
    let depth = get_usize("clip.vision.block_count")?;
    let hidden_size = get_usize("clip.vision.embedding_length")?;
    let out_hidden_size = get_usize("clip.vision.projection_dim").unwrap_or(text_hidden_size);
    let num_heads = get_usize("clip.vision.attention.head_count")?;
    let intermediate_size = get_usize("clip.vision.feed_forward_length")?;
    let patch_size = get_usize("clip.vision.patch_size").unwrap_or(16);
    let spatial_merge_size = get_usize("clip.vision.spatial_merge_size").unwrap_or(2);
    let layer_norm_eps = obj
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(Json::as_f64)
        .unwrap_or(1e-6) as f32;
    let num_position_embeddings = store
        .resolve(slot, "v.position_embd.weight")
        .ok()
        .and_then(|m| m.shape.as_deref().and_then(|s| s.first().copied()))
        .unwrap_or(2304);
    let mut deepstack_visual_indexes = Vec::new();
    for i in 0..depth {
        if store.contains(slot, &format!("v.deepstack.{i}.fc1.weight"))
            || store.contains(slot, &format!("v.deepstack.{i}.norm.weight"))
        {
            deepstack_visual_indexes.push(i);
        }
    }
    let parse_rgb3 = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
        obj.get(key)
            .and_then(Json::as_array)
            .filter(|a| a.len() == 3)
            .and_then(|a| {
                Some([
                    a[0].as_f64()? as f32,
                    a[1].as_f64()? as f32,
                    a[2].as_f64()? as f32,
                ])
            })
            .unwrap_or(fallback)
    };
    let min_pixels = obj
        .get("clip.vision.image_min_pixels")
        .and_then(Json::as_u64)
        .unwrap_or(65_536);
    let max_pixels = obj
        .get("clip.vision.image_max_pixels")
        .and_then(Json::as_u64)
        .unwrap_or(16_777_216)
        .max(min_pixels);
    let use_gelu_erf = obj
        .get("clip.use_gelu")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        hidden_size,
        out_hidden_size,
        depth,
        num_heads,
        intermediate_size,
        num_position_embeddings,
        layer_norm_eps,
        rope_theta: 10_000.0,
        rope_sections: None,
        deepstack_visual_indexes,
        min_pixels,
        max_pixels,
        image_mean: parse_rgb3("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        image_std: parse_rgb3("clip.vision.image_std", [0.5, 0.5, 0.5]),
        vision_start_token_id: DEFAULT_VISION_START_ID,
        vision_end_token_id: DEFAULT_VISION_END_ID,
        image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
        video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
        video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
        use_gelu_erf,
        has_pre_ln: store.contains(slot, "v.pre_ln.weight"),
        has_post_ln: store.contains(slot, "v.post_ln.weight"),
    };
    cfg.validate().ok()?;
    Some(cfg)
}

fn build_qwen3vl_vision_config_from_mmproj(
    store: &CheckpointWeightStore,
    slot: &str,
    mm_meta: &GgufMetadata,
    text_hidden_size: usize,
) -> Result<Qwen3VlVisionConfig> {
    let req_usize = |key: &str| -> Result<usize> {
        mm_meta
            .get(key)
            .and_then(GgufValue::as_usize)
            .ok_or_else(|| Error::Weights(format!("mmproj GGUF missing `{key}`")))
    };
    let depth = req_usize("clip.vision.block_count")?;
    let hidden_size = req_usize("clip.vision.embedding_length")?;
    let out_hidden_size = mm_meta
        .get("clip.vision.projection_dim")
        .and_then(GgufValue::as_usize)
        .unwrap_or(text_hidden_size);
    let num_heads = req_usize("clip.vision.attention.head_count")?;
    let intermediate_size = req_usize("clip.vision.feed_forward_length")?;
    let patch_size = mm_meta
        .get("clip.vision.patch_size")
        .and_then(GgufValue::as_usize)
        .unwrap_or(16);
    let spatial_merge_size = mm_meta
        .get("clip.vision.spatial_merge_size")
        .and_then(GgufValue::as_usize)
        .unwrap_or(2);
    let layer_norm_eps = mm_meta
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(GgufValue::as_f32)
        .unwrap_or(1e-6);

    let num_position_embeddings = store
        .resolve(slot, "v.position_embd.weight")
        .ok()
        .and_then(|m| m.shape.as_deref().and_then(|s| s.first().copied()))
        .unwrap_or(2304);

    let mut deepstack_visual_indexes: Vec<usize> = Vec::new();
    for i in 0..depth {
        if store.contains(slot, &format!("v.deepstack.{i}.fc1.weight"))
            || store.contains(slot, &format!("v.deepstack.{i}.norm.weight"))
        {
            deepstack_visual_indexes.push(i);
        }
    }

    let parse_rgb3 = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
        mm_meta
            .get(key)
            .and_then(GgufValue::as_f32_slice)
            .filter(|s| s.len() == 3)
            .map(|s| [s[0], s[1], s[2]])
            .unwrap_or(fallback)
    };
    let image_mean = parse_rgb3("clip.vision.image_mean", [0.5, 0.5, 0.5]);
    let image_std = parse_rgb3("clip.vision.image_std", [0.5, 0.5, 0.5]);
    let min_pixels = mm_meta
        .get("clip.vision.image_min_pixels")
        .and_then(GgufValue::as_u64)
        .unwrap_or(65_536);
    let max_pixels = mm_meta
        .get("clip.vision.image_max_pixels")
        .and_then(GgufValue::as_u64)
        .unwrap_or(16_777_216)
        .max(min_pixels);
    let use_gelu_erf = mm_meta
        .get("clip.use_gelu")
        .and_then(GgufValue::as_bool)
        .unwrap_or(false);

    let cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size,
        temporal_patch_size: 2,
        spatial_merge_size,
        hidden_size,
        out_hidden_size,
        depth,
        num_heads,
        intermediate_size,
        num_position_embeddings,
        layer_norm_eps,
        rope_theta: 10_000.0,
        rope_sections: None,
        deepstack_visual_indexes,
        min_pixels,
        max_pixels,
        image_mean,
        image_std,
        vision_start_token_id: DEFAULT_VISION_START_ID,
        vision_end_token_id: DEFAULT_VISION_END_ID,
        image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
        video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
        video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
        use_gelu_erf,
        has_pre_ln: store.contains(slot, "v.pre_ln.weight"),
        has_post_ln: store.contains(slot, "v.post_ln.weight"),
    };
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
    Ok(cfg)
}

/// Enrich a common GGUF-derived HF JSON object with Qwen4Exp-specific Hyper-Connections, QSA, and
/// PLE keys from a flat GGUF KV JSON document.
fn enrich_qwen4_hf_json_from_kv(raw: &Json, hf_val: &mut Json) {
    let (Some(obj), Some(out)) = (raw.as_object(), hf_val.as_object_mut()) else {
        return;
    };
    let arch = obj
        .get("general.architecture")
        .and_then(Json::as_str)
        .unwrap_or("");
    let get_u64 = |suffix: &str| -> Option<u64> {
        obj.get(&format!("{arch}.{suffix}")).and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
        })
    };
    if let Some(v) = get_u64("hyper_connection.count") {
        out.insert("hc_count".into(), Json::from(v));
    }
    if let Some(v) =
        get_u64("hyper_connection.low_rank").or_else(|| get_u64("hyper_connection.lowrank"))
    {
        out.insert("hc_lowrank".into(), Json::from(v));
    }
    let expected_layers = out
        .get("num_hidden_layers")
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let compress_kpool = obj
        .get(&format!("{arch}.attention.compress_ratios"))
        .and_then(Json::as_array)
        .and_then(|arr| {
            let mut kpool: Option<u64> = None;
            let mut rec = Vec::with_capacity(arr.len());
            for v in arr {
                let r = v.as_u64().unwrap_or(0);
                rec.push(Json::Bool(r == 0));
                if r > 0 && kpool.is_none() {
                    kpool = Some(r);
                }
            }
            if !rec.is_empty() && expected_layers.is_none_or(|n| rec.len() == n) {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
            kpool
        });
    if compress_kpool.is_some()
        || get_u64("attention.indexer.head_count").is_some()
        || get_u64("attention.indexer.top_k").is_some()
    {
        let mut qsa = serde_json::Map::new();
        if let Some(v) = get_u64("attention.indexer.head_count") {
            qsa.insert("indexer_heads".into(), Json::from(v));
        }
        if let Some(v) = get_u64("attention.indexer.key_length") {
            qsa.insert("indexer_dim".into(), Json::from(v));
        }
        if let Some(v) = compress_kpool.or_else(|| get_u64("qsa.pool_size")) {
            qsa.insert("kpool".into(), Json::from(v));
        }
        if let Some(v) = get_u64("attention.indexer.top_k") {
            qsa.insert("top_k_tokens".into(), Json::from(v));
        }
        if let Some(v) =
            get_u64("attention.indexer.rotary_dim").or_else(|| get_u64("rope.dimension_count"))
        {
            qsa.insert("rotary_dim".into(), Json::from(v));
        }
        out.insert("qsa".into(), Json::Object(qsa));
    }
    if obj.contains_key(&format!("{arch}.ple.layers"))
        || obj.contains_key(&format!("{arch}.ple.layer_multipliers"))
    {
        let mut ple = serde_json::Map::new();
        if let Some(v) = obj.get(&format!("{arch}.ple.layers")) {
            ple.insert("layers".into(), v.clone());
        }
        if let Some(v) = get_u64("ple.ngram_size") {
            ple.insert("ngram_size".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.heads_per_ngram") {
            ple.insert("heads_per_ngram".into(), Json::from(v));
        }
        if let Some(v) =
            get_u64("embedding_length_per_layer_input").or_else(|| get_u64("ple.embd_dim"))
        {
            ple.insert("embd_dim".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.conv_kernel") {
            ple.insert("conv_kernel".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.eos_token_id").or_else(|| {
            obj.get("tokenizer.ggml.eos_token_id")
                .and_then(Json::as_u64)
        }) {
            ple.insert("eos_token_id".into(), Json::from(v));
        }
        if let Some(v) = get_u64("ple.image_token_id") {
            ple.insert("image_token_id".into(), Json::from(v));
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.layer_multipliers")) {
            ple.insert("layer_multipliers".into(), v.clone());
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.head_offsets")) {
            ple.insert("head_offsets".into(), v.clone());
        }
        if let Some(v) = obj.get(&format!("{arch}.ple.head_vocab_sizes")) {
            ple.insert("head_vocab_sizes".into(), v.clone());
        }
        out.insert("ple".into(), Json::Object(ple));
    }
}

/// Enrich a common GGUF-derived HF JSON object with Qwen4Exp-specific Hyper-Connections, QSA, and
/// PLE keys from standalone [`GgufMetadata`].
fn enrich_qwen4_hf_json_from_meta(meta: &GgufMetadata, hf_val: &mut Json) {
    let Some(obj) = hf_val.as_object_mut() else {
        return;
    };
    if let Some(v) = meta
        .arch_get("hyper_connection.count")
        .and_then(GgufValue::as_u64)
    {
        obj.insert("hc_count".into(), Json::from(v));
    }
    if let Some(v) = meta
        .arch_get("hyper_connection.low_rank")
        .or_else(|| meta.arch_get("hyper_connection.lowrank"))
        .and_then(GgufValue::as_u64)
    {
        obj.insert("hc_lowrank".into(), Json::from(v));
    }
    let expected_layers = obj
        .get("num_hidden_layers")
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let compress_kpool = meta
        .arch_get("attention.compress_ratios")
        .and_then(|v| {
            v.as_i32_slice()
                .map(|s| s.iter().map(|&x| x.max(0) as u64).collect::<Vec<_>>())
                .or_else(|| v.as_u64_slice().map(<[u64]>::to_vec))
        })
        .and_then(|arr| {
            let rec: Vec<Json> = arr.iter().map(|&r| Json::Bool(r == 0)).collect();
            if !rec.is_empty() && expected_layers.is_none_or(|n| rec.len() == n) {
                obj.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
            arr.into_iter().find(|&r| r > 0)
        });
    if compress_kpool.is_some()
        || meta.arch_get("attention.indexer.head_count").is_some()
        || meta.arch_get("attention.indexer.top_k").is_some()
    {
        let mut qsa = serde_json::Map::new();
        if let Some(v) = meta
            .arch_get("attention.indexer.head_count")
            .and_then(GgufValue::as_u64)
        {
            qsa.insert("indexer_heads".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("attention.indexer.key_length")
            .and_then(GgufValue::as_u64)
        {
            qsa.insert("indexer_dim".into(), Json::from(v));
        }
        if let Some(v) =
            compress_kpool.or_else(|| meta.arch_get("qsa.pool_size").and_then(GgufValue::as_u64))
        {
            qsa.insert("kpool".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("attention.indexer.top_k")
            .and_then(GgufValue::as_u64)
        {
            qsa.insert("top_k_tokens".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("attention.indexer.rotary_dim")
            .or_else(|| meta.arch_get("rope.dimension_count"))
            .and_then(GgufValue::as_u64)
        {
            qsa.insert("rotary_dim".into(), Json::from(v));
        }
        obj.insert("qsa".into(), Json::Object(qsa));
    }
    if meta.arch_get("ple.layers").is_some() || meta.arch_get("ple.layer_multipliers").is_some() {
        let mut ple = serde_json::Map::new();
        let u64_arr_json = |val: &GgufValue| -> Option<Json> {
            val.as_u64_slice()
                .map(|s| Json::Array(s.iter().map(|&x| Json::from(x)).collect()))
                .or_else(|| {
                    val.as_i32_slice().map(|s| {
                        Json::Array(s.iter().map(|&x| Json::from(x.max(0) as u64)).collect())
                    })
                })
        };
        if let Some(v) = meta.arch_get("ple.layers").and_then(u64_arr_json) {
            ple.insert("layers".into(), v);
        }
        if let Some(v) = meta.arch_get("ple.ngram_size").and_then(GgufValue::as_u64) {
            ple.insert("ngram_size".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("ple.heads_per_ngram")
            .and_then(GgufValue::as_u64)
        {
            ple.insert("heads_per_ngram".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("embedding_length_per_layer_input")
            .or_else(|| meta.arch_get("ple.embd_dim"))
            .and_then(GgufValue::as_u64)
        {
            ple.insert("embd_dim".into(), Json::from(v));
        }
        if let Some(v) = meta.arch_get("ple.conv_kernel").and_then(GgufValue::as_u64) {
            ple.insert("conv_kernel".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("ple.eos_token_id")
            .or_else(|| meta.get("tokenizer.ggml.eos_token_id"))
            .and_then(GgufValue::as_u64)
        {
            ple.insert("eos_token_id".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("ple.image_token_id")
            .and_then(GgufValue::as_u64)
        {
            ple.insert("image_token_id".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("ple.layer_multipliers")
            .and_then(u64_arr_json)
        {
            ple.insert("layer_multipliers".into(), v);
        }
        if let Some(v) = meta.arch_get("ple.head_offsets").and_then(u64_arr_json) {
            ple.insert("head_offsets".into(), v);
        }
        if let Some(v) = meta.arch_get("ple.head_vocab_sizes").and_then(u64_arr_json) {
            ple.insert("head_vocab_sizes".into(), v);
        }
        obj.insert("ple".into(), Json::Object(ple));
    }
}

fn cozytensors_hf_cfg_bytes(raw_cfg: &Json, enrich_qwen4: bool) -> Result<Vec<u8>> {
    let mut hf_val = if raw_cfg.get("general.architecture").is_some() {
        gguf_kv_json_to_common_hf_json(raw_cfg)?
    } else {
        raw_cfg.clone()
    };
    if enrich_qwen4 && raw_cfg.get("general.architecture").is_some() {
        enrich_qwen4_hf_json_from_kv(raw_cfg, &mut hf_val);
    }
    serde_json::to_vec(&hf_val)
        .map_err(|e| Error::Config(format!("serialize LLM config json: {e}")))
}

fn gguf_hf_cfg_bytes(ctx: &GgufConfigCtx<'_>, enrich_qwen4: bool) -> Result<Vec<u8>> {
    if let Some(bytes) = ctx.sibling_config_json {
        return Ok(bytes.to_vec());
    }
    let mut val = gguf_meta_to_common_hf_json(ctx.meta)?;
    if enrich_qwen4 {
        enrich_qwen4_hf_json_from_meta(ctx.meta, &mut val);
    }
    serde_json::to_vec(&val).map_err(|e| Error::Config(format!("serialize GGUF config json: {e}")))
}

// ============================================================================
// LlmArchSpec Implementations (Qwen3, Qwen3-VL, Qwen3.5, Qwen4)
// ============================================================================

fn retained_depth(raw: &Json) -> Option<usize> {
    raw.pointer("/cozy_h3/retained_decoder_layers")?
        .as_u64()?
        .try_into()
        .ok()
}

impl LlmArchSpec for Qwen3ArchSpec {
    fn id(&self) -> &'static str {
        "qwen3"
    }

    fn matches_tag(&self, raw_tag: &str) -> bool {
        let c = compact_arch_tag(raw_tag);
        matches!(c.as_str(), "qwen3" | "qwen3model" | "qwen3forcausallm")
            || (c.starts_with("qwen3")
                && !c.contains("vl")
                && !c.contains("moe")
                && !c.starts_with("qwen35")
                && !c.starts_with("qwen36"))
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3::MODEL
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config, false)?;
        let mut cfg = Qwen3Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let mut retained = count_retained_layers(ctx.store, ctx.slot, declared);
        if let Some(hint) = retained_depth(ctx.raw_config) {
            retained = retained.min(hint.max(1));
        }
        cfg.layers = retained;
        if ctx.store.contains(ctx.slot, "blk.0.attn_qkv.weight")
            && !ctx.store.contains(ctx.slot, "blk.0.attn_q.weight")
        {
            cfg.fused_qkv = true;
        }
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision: false,
            video_sample_fps: None,
            eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
            has_mtp_draft: false,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen3Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn parse_gguf_config(&self, ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = gguf_hf_cfg_bytes(ctx, false)?;
        let mut cfg = Qwen3Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let retained = count_retained_layers(ctx.store, ctx.slot, declared);
        cfg.layers = retained;
        if ctx.store.contains(ctx.slot, "blk.0.attn_qkv.weight")
            && !ctx.store.contains(ctx.slot, "blk.0.attn_q.weight")
        {
            cfg.fused_qkv = true;
        }
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision: false,
            video_sample_fps: None,
            eos_token_ids: extract_eos_token_ids(&Json::Null, ctx.tokenizer),
            has_mtp_draft: false,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen3Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        let mut val = config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("layers".into(), Json::from(depth));
        }
        val
    }
}

impl LlmArchSpec for Qwen3VlArchSpec {
    fn id(&self) -> &'static str {
        "qwen3_vl"
    }

    fn matches_tag(&self, raw_tag: &str) -> bool {
        let c = compact_arch_tag(raw_tag);
        matches!(
            c.as_str(),
            "qwen3vl" | "qwen3vltext" | "qwen3vlmodel" | "qwen3vlforconditionalgeneration"
        ) || (c.contains("qwen3vl") && !c.contains("moe"))
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3_vl::MODEL
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config, false)?;
        let mut cfg = Qwen3VlConfig::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let mut retained = count_retained_layers(ctx.store, ctx.slot, declared);
        if let Some(hint) = retained_depth(ctx.raw_config) {
            retained = retained.min(hint.max(1));
        }
        cfg.layers = retained;
        if let Some(ref mut v) = cfg.vision {
            apply_qwen3vl_preprocessor_overrides(ctx.checkpoint, ctx.component, v);
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
            has_mtp_draft: false,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen3VlConfig: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn parse_gguf_config(&self, ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = gguf_hf_cfg_bytes(ctx, false)?;
        let mut cfg = Qwen3VlConfig::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let retained = count_retained_layers(ctx.store, ctx.slot, declared);
        cfg.layers = retained;
        if let Some(sections) = ctx.meta.rope_dimension_sections() {
            let mut arr = [0i32; 4];
            for (i, &s) in sections.iter().take(4).enumerate() {
                arr[i] = s;
            }
            cfg.mrope_sections = arr;
        }
        if cfg.vision.is_none()
            && let Some(mm) = ctx.mmproj_meta
        {
            let vcfg =
                build_qwen3vl_vision_config_from_mmproj(ctx.store, ctx.slot, mm, cfg.hidden_size)?;
            cfg.deepstack_layers = vcfg.deepstack_visual_indexes.len();
            cfg.vision = Some(vcfg);
        }
        if let Some(ref mut v) = cfg.vision {
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(&Json::Null, ctx.tokenizer),
            has_mtp_draft: false,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen3VlConfig: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        let mut val = config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("layers".into(), Json::from(depth));
        }
        val
    }
}

impl LlmArchSpec for Qwen35ArchSpec {
    fn id(&self) -> &'static str {
        "qwen3_5"
    }

    fn matches_tag(&self, raw_tag: &str) -> bool {
        let c = compact_arch_tag(raw_tag);
        matches!(
            c.as_str(),
            "qwen35"
                | "qwen36"
                | "qwen35text"
                | "qwen35model"
                | "qwen35forcausallm"
                | "qwen35forconditionalgeneration"
        ) || ((c.contains("qwen35") || c.contains("qwen36")) && !c.contains("moe"))
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3_5::MODEL
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    fn default_sampling(&self, thinking: bool, chat_template: Option<&str>) -> LlmSamplingDefaults {
        if !thinking {
            return LlmSamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 1.5,
            };
        }
        // Qwen3.6+ preserves prior thinking across turns and drops the presence penalty when thinking.
        let qwen36_up = chat_template.is_some_and(|t| t.contains("preserve_thinking"));
        LlmSamplingDefaults {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: if qwen36_up { 0.0 } else { 1.5 },
        }
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config, false)?;
        let mut cfg = Qwen35Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        if ctx.uses_gguf_keys {
            cfg.zero_centered_rmsnorm = false;
            cfg.gdn_repeat_interleave = false;
        }
        let declared = cfg.trunk_layers;
        let mut retained = count_retained_layers(ctx.store, ctx.slot, declared);
        if let Some(hint) = retained_depth(ctx.raw_config) {
            retained = retained.min(hint.max(1));
        }
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            cfg.has_mtp_draft && has_mtp_draft_weights(ctx.store, ctx.slot, retained);
        if let Some(ref mut v) = cfg.vision {
            apply_qwen3vl_preprocessor_overrides(ctx.checkpoint, ctx.component, v);
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
            has_mtp_draft: cfg.has_mtp_draft,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen35Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn parse_gguf_config(&self, ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = gguf_hf_cfg_bytes(ctx, false)?;
        let mut cfg = Qwen35Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        // GGUF Qwen3.5 RMSNorm weights fold `+1.0` and permute GDN V/Z/A/B/out_proj heads to `h % Hk`.
        cfg.zero_centered_rmsnorm = false;
        cfg.gdn_repeat_interleave = false;
        let declared = cfg.trunk_layers;
        let retained = count_retained_layers(ctx.store, ctx.slot, declared);
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            cfg.has_mtp_draft && has_mtp_draft_weights(ctx.store, ctx.slot, retained);
        if cfg.vision.is_none()
            && let Some(mm) = ctx.mmproj_meta
        {
            let vcfg =
                build_qwen3vl_vision_config_from_mmproj(ctx.store, ctx.slot, mm, cfg.hidden_size)?;
            cfg.vision = Some(vcfg);
        }
        if let Some(ref mut v) = cfg.vision {
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(&Json::Null, ctx.tokenizer),
            has_mtp_draft: cfg.has_mtp_draft,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen35Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        let mut val = config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("trunk_layers".into(), Json::from(depth));
            if let Some(arr) = obj
                .get_mut("layer_is_recurrent")
                .and_then(Json::as_array_mut)
                && arr.len() > depth
            {
                arr.truncate(depth);
            }
        }
        val
    }
}

impl LlmArchSpec for Qwen4ArchSpec {
    fn id(&self) -> &'static str {
        "qwen4"
    }

    fn matches_tag(&self, raw_tag: &str) -> bool {
        let c = compact_arch_tag(raw_tag);
        matches!(c.as_str(), "qwen4" | "qwen4exp") || c.contains("qwen4")
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen4::MODEL
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    fn default_sampling(
        &self,
        thinking: bool,
        _chat_template: Option<&str>,
    ) -> LlmSamplingDefaults {
        if !thinking {
            LlmSamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 1.5,
            }
        } else {
            LlmSamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
            }
        }
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config, true)?;
        let mut cfg = Qwen4Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        if ctx.uses_gguf_keys {
            cfg.zero_centered_rmsnorm = false;
            cfg.gdn_repeat_interleave = false;
        }
        let declared = cfg.trunk_layers;
        let mut retained = count_retained_layers(ctx.store, ctx.slot, declared);
        if let Some(hint) = retained_depth(ctx.raw_config) {
            retained = retained.min(hint.max(1));
        }
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            cfg.has_mtp_draft && has_mtp_draft_weights(ctx.store, ctx.slot, retained);
        if cfg.vision.is_none()
            && let Some(mm_json) = ctx.sibling_mmproj_json
        {
            cfg.vision = build_qwen3vl_vision_config_from_mmproj_json(
                ctx.store,
                ctx.slot,
                mm_json,
                cfg.hidden_size,
            );
        }
        if let Some(ref mut v) = cfg.vision {
            apply_qwen3vl_preprocessor_overrides(ctx.checkpoint, ctx.component, v);
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
            has_mtp_draft: cfg.has_mtp_draft,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen4Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn parse_gguf_config(&self, ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = gguf_hf_cfg_bytes(ctx, true)?;
        let mut cfg = Qwen4Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        cfg.zero_centered_rmsnorm = false;
        cfg.gdn_repeat_interleave = false;
        let declared = cfg.trunk_layers;
        let retained = count_retained_layers(ctx.store, ctx.slot, declared);
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            cfg.has_mtp_draft && has_mtp_draft_weights(ctx.store, ctx.slot, retained);
        if cfg.vision.is_none()
            && let Some(mm) = ctx.mmproj_meta
        {
            let vcfg =
                build_qwen3vl_vision_config_from_mmproj(ctx.store, ctx.slot, mm, cfg.hidden_size)?;
            cfg.vision = Some(vcfg);
        }
        if let Some(ref mut v) = cfg.vision {
            sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
        }
        let has_vision = cfg.vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
        let video_sample_fps = cfg
            .vision
            .as_ref()
            .and_then(|v| v.video_sample_fps)
            .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
        let facts = MountedArchFacts {
            declared_layers: declared,
            retained_layers: retained,
            hidden_size: cfg.hidden_size,
            kv_heads: cfg.kv_heads,
            vocab_size: cfg.vocab_size,
            has_vision,
            video_sample_fps,
            eos_token_ids: extract_eos_token_ids(&Json::Null, ctx.tokenizer),
            has_mtp_draft: cfg.has_mtp_draft,
        };
        let config_json = serde_json::to_value(&cfg)
            .map_err(|e| Error::Config(format!("serialize Qwen4Config: {e}")))?;
        Ok(ParsedLlmConfig { config_json, facts })
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        let mut val = config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("trunk_layers".into(), Json::from(depth));
            if let Some(arr) = obj
                .get_mut("layer_is_recurrent")
                .and_then(Json::as_array_mut)
                && arr.len() > depth
            {
                arr.truncate(depth);
            }
        }
        val
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use serde_json::json;
    use strassen::prelude::Reasoning;
    use strassen_model::native_llm::{
        MountedNativeLlm, mount_cozytensors_llm_into_store_with_registry, normalize_gguf_kv_json,
    };
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use super::*;

    fn put_wordlevel_tokenizer_json(
        store: &Store,
        marker_token: &str,
    ) -> tensorfs::format::ObjectRef {
        let bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, marker_token: 1 },
                "unk_token": "<unk>"
            }
        }))
        .unwrap();
        store.put_bytes(&bytes).unwrap()
    }

    fn make_dummy_tensor(key: &str, slot_idx: u64) -> Tensor {
        Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: slot_idx * tensorfs::format::ALIGN,
                length: 32,
            }),
        }
    }

    #[test]
    fn qwen_arch_tag_matching_is_exact_and_mutually_disjoint() {
        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);

        let conflicting = serde_json::json!({
            "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3"
        });
        assert!(reg.match_config_json(&conflicting).is_none());
        for (tag, expected) in [
            ("qwen3", Some("qwen3")),
            ("Qwen3Model", Some("qwen3")),
            ("Qwen3ForCausalLM", Some("qwen3")),
            ("qwen3_vl", Some("qwen3_vl")),
            ("Qwen3VLForConditionalGeneration", Some("qwen3_vl")),
            ("qwen3_5", Some("qwen3_5")),
            ("qwen3_6", Some("qwen3_5")),
            ("Qwen3_5ForConditionalGeneration", Some("qwen3_5")),
            ("qwen4", Some("qwen4")),
            ("qwen4exp", Some("qwen4")),
            ("Qwen4ExpForCausalLM", Some("qwen4")),
            ("qwen3_moe", None),
            ("qwen3_vl_moe", None),
            ("qwen3_5_moe", None),
            ("qwen2_5_vl", None),
            ("gemma4", None),
            ("mistral3", None),
        ] {
            let matches: Vec<&str> = ARCHITECTURES
                .iter()
                .filter(|a| a.matches_tag(tag))
                .map(|a| a.id())
                .collect();
            match expected {
                Some(id) => {
                    assert_eq!(matches, vec![id], "tag `{tag}` must match ONLY `{id}`");
                    assert_eq!(reg.match_tag(tag).map(LlmArchSpec::id), Some(id));
                }
                None => {
                    assert!(
                        matches.is_empty(),
                        "tag `{tag}` must not match any Qwen arch: {matches:?}"
                    );
                    assert!(reg.match_tag(tag).is_none());
                }
            }
        }
        assert_eq!(QWEN3_VL_ARCH.resolve_reasoning(false, None), Reasoning::Off);
        assert_eq!(QWEN3_5_ARCH.resolve_reasoning(false, None), Reasoning::Off);
        assert_eq!(QWEN4_ARCH.resolve_reasoning(true, None), Reasoning::On);

        // Verify Qwen model-card published sampling defaults (`#5495`).
        assert_eq!(
            QWEN3_ARCH.default_sampling(false, None),
            LlmSamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 0.0
            }
        );
        assert_eq!(
            QWEN3_ARCH.default_sampling(true, None),
            LlmSamplingDefaults {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0
            }
        );
        assert_eq!(
            QWEN3_5_ARCH.default_sampling(false, None),
            LlmSamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 1.5
            }
        );
        assert_eq!(
            QWEN3_5_ARCH.default_sampling(true, None),
            LlmSamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 1.5
            }
        );
        assert_eq!(
            QWEN3_5_ARCH.default_sampling(true, Some("{% if preserve_thinking %}")),
            LlmSamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0
            }
        );
        assert_eq!(
            QWEN4_ARCH.default_sampling(false, None),
            LlmSamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                presence_penalty: 1.5
            }
        );
        assert_eq!(
            QWEN4_ARCH.default_sampling(true, None),
            LlmSamplingDefaults {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0
            }
        );
    }

    #[test]
    fn qwen35_has_mtp_draft_requires_physical_mtp_weights() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (16 * tensorfs::format::ALIGN) as usize])
            .unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");
        let cfg: Config = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 1024,
                "hidden_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "intermediate_size": 1024,
                "full_attention_interval": 2,
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 128,
                "mtp_num_hidden_layers": 1
            }
        })
        .as_object()
        .unwrap()
        .clone();

        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);

        let mount_with_tensors = |keys: &[&str]| -> (CheckpointWeightStore, MountedNativeLlm) {
            let tensors: Vec<Tensor> = keys
                .iter()
                .enumerate()
                .map(|(idx, key)| make_dummy_tensor(key, idx as u64))
                .collect();
            let hdr = Header::new(
                vec![chunk_ref.clone()],
                None,
                vec![Component {
                    name: "prompt_upsampler".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                    config: cfg.clone(),
                    tensors,
                    assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                    config_file: None,
                }],
                Metadata::new(),
            )
            .unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let ck = Arc::new(store.checkpoint(&href).unwrap());
            let wstore = CheckpointWeightStore::new();
            let mounted = mount_cozytensors_llm_into_store_with_registry(
                &reg,
                &wstore,
                "model",
                &ck,
                Some("prompt_upsampler"),
                false,
            )
            .expect("mount Qwen3.5 checkpoint");
            (wstore, mounted)
        };

        let (ws_stripped, stripped) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
        ]);
        assert_eq!(stripped.retained_layers, 2);
        assert_eq!(
            stripped
                .config_json
                .get("has_mtp_draft")
                .and_then(Json::as_bool),
            Some(false)
        );
        assert!(!has_mtp_draft_weights(&ws_stripped, "model", 2));

        let (ws_partial, partial) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
            "mtp.pre_fc_norm_embedding.weight",
        ]);
        assert_eq!(
            partial
                .config_json
                .get("has_mtp_draft")
                .and_then(Json::as_bool),
            Some(false)
        );
        assert!(!has_mtp_draft_weights(&ws_partial, "model", 2));

        let (ws_hf_mtp, hf_mtp) = mount_with_tensors(&[
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "lm_head.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.fc.weight",
        ]);
        assert_eq!(
            hf_mtp
                .config_json
                .get("has_mtp_draft")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert!(has_mtp_draft_weights(&ws_hf_mtp, "model", 2));

        let (ws_gguf_mtp, gguf_mtp) = mount_with_tensors(&[
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.1.attn_norm.weight",
            "output.weight",
            "blk.2.nextn.enorm.weight",
            "blk.2.nextn.eh_proj.weight",
        ]);
        assert_eq!(gguf_mtp.retained_layers, 2);
        assert_eq!(
            gguf_mtp
                .config_json
                .get("has_mtp_draft")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert!(has_mtp_draft_weights(&ws_gguf_mtp, "model", 2));
        assert!(!has_mtp_draft_weights(&ws_gguf_mtp, "model", 3));
    }

    #[test]
    fn qwen4exp_gguf_kv_json_and_mmproj_parse_shipped_checkpoint_metadata() {
        let kv = json!({
            "general.architecture": "qwen4exp",
            "qwen4exp.vocab_size": 248320,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.block_count": 40,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.compress_ratios": [
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4,
                0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4
            ],
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.indexer.rotary_dim": 64,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.embedding_length_per_layer_input": 128,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.ple.layer_multipliers": [1, 2, 3],
            "qwen4exp.ple.head_offsets": [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
            "qwen4exp.ple.head_vocab_sizes": [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
            "tokenizer.ggml.eos_token_id": 248044,
            "qwen4exp.context_length": 262144
        });
        let hf_bytes = cozytensors_hf_cfg_bytes(&kv, true).expect("qwen4exp kv -> hf json");
        let hf_json: Json = serde_json::from_slice(&hf_bytes).unwrap();
        assert_eq!(hf_json["model_type"], json!("qwen4exp"));
        assert_eq!(
            {
                let mut registry = LlmArchRegistry::new();
                register_architectures(&mut registry);
                registry.match_config_json(&hf_json).map(LlmArchSpec::id)
            },
            Some("qwen4")
        );
        assert_eq!(QWEN4_ARCH.id(), "qwen4");

        let cfg = Qwen4Config::from_hf_config_json(&hf_bytes)
            .expect("Qwen4Config parses exact shipped qwen4exp GGUF metadata");
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.trunk_layers, 40);
        assert_eq!(cfg.heads, 16);
        assert_eq!(cfg.kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.partial_rotary_dim, 64);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert!(!cfg.zero_centered_rmsnorm);
        assert!(!cfg.gdn_repeat_interleave);
        let qsa = cfg.qsa.expect("QSA parsed");
        assert_eq!(
            (
                qsa.indexer_heads,
                qsa.indexer_dim,
                qsa.kpool,
                qsa.top_k_tokens,
                qsa.rotary_dim
            ),
            (4, 128, 4, 2048, 64)
        );
        assert_eq!(qsa.top_k_blocks(), 512);
        let ple = cfg.ple.expect("PLE parsed");
        assert_eq!(ple.layers, vec![1]);
        assert_eq!(
            (
                ple.ngram_size,
                ple.heads_per_ngram,
                ple.embd_dim,
                ple.conv_kernel
            ),
            (3, 8, 128, 4)
        );
        assert_eq!(ple.eos_token_id, 248_044);

        let v3_mmproj = json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "clip"],
                ["clip.projector_type", "string", "qwen3vl_merger"],
                ["clip.vision.block_count", "u32", 27],
                ["clip.vision.embedding_length", "u32", 1152],
                ["clip.vision.attention.head_count", "u32", 16],
                ["clip.vision.feed_forward_length", "u32", 4304],
                ["clip.vision.projection_dim", "u32", 2048],
                ["clip.vision.patch_size", "u32", 16],
                ["clip.vision.spatial_merge_size", "u32", 2],
                ["clip.vision.image_mean", "array", ["f32", [0.5, 0.5, 0.5]]],
                ["clip.vision.image_std", "array", ["f32", [0.5, 0.5, 0.5]]]
            ]
        });
        let flat_mm = normalize_gguf_kv_json(v3_mmproj);
        let store = CheckpointWeightStore::new();
        let vis = build_qwen3vl_vision_config_from_mmproj_json(&store, "model", &flat_mm, 2048)
            .expect("v3 mmproj GGUF KV parses into Qwen3VlVisionConfig");
        assert_eq!(vis.depth, 27);
        assert_eq!(vis.hidden_size, 1152);
        assert_eq!(vis.num_heads, 16);
        assert_eq!(vis.intermediate_size, 4304);
        assert_eq!(vis.out_hidden_size, 2048);
        assert_eq!(vis.patch_size, 16);
        assert_eq!(vis.spatial_merge_size, 2);
        assert!(vis.deepstack_visual_indexes.is_empty());
    }
}
