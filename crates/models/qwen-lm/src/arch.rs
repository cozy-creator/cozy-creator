//! Qwen-family [`LlmArchSpec`] implementations (`qwen3`, `qwen3_vl`, `qwen3_5`, `qwen4`) and
//! Qwen-specific `cozytensors/2` (+ sibling mmproj) configuration parsers (`cr-470`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw backend imports.

#![forbid(unsafe_code)]

use serde_json::Value as Json;
use strassen::author::{CheckpointWeightStore, WeightResolver};
use strassen::llm::prelude::Lm;
use strassen::tokenizer::Tokenizer;
use strassen::{Error, Result};
use strassen_model::native_llm::{
    CozytensorsConfigCtx, LlmArchRegistry, LlmArchSpec, LlmSamplingDefaults, MountedArchFacts,
    ParsedLlmConfig, count_retained_layers, extract_eos_token_ids, load_scoped_preprocessor_map,
    register_global_llm_archs, resolve_mtp_draft,
};
use tensorfs::format::{
    COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_LM, COZY_ARCH_QWEN3_VL_LM, COZY_ARCH_QWEN4_LM,
    Component as CozyComponent,
};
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
// Shared Qwen Vision / Preprocessor / Sibling-mmproj Config Helpers
// ============================================================================

struct JsonKv<'a> {
    obj: &'a serde_json::Map<String, Json>,
}

impl<'a> JsonKv<'a> {
    fn new(raw: &'a Json) -> Option<Self> {
        Some(Self { obj: raw.as_object()? })
    }

    fn get_u64(&self, key: &str) -> Option<u64> {
        let v = self.obj.get(key)?;
        v.as_u64()
            .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
    }

    fn get_usize(&self, key: &str) -> Option<usize> {
        self.get_u64(key).and_then(|u| usize::try_from(u).ok())
    }

    fn get_f32(&self, key: &str) -> Option<f32> {
        self.obj.get(key).and_then(Json::as_f64).map(|v| v as f32)
    }

    fn get_f32_3(&self, key: &str) -> Option<[f32; 3]> {
        let arr = self.obj.get(key).and_then(Json::as_array).filter(|a| a.len() == 3)?;
        Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32, arr[2].as_f64()? as f32])
    }
}

fn apply_qwen3vl_preprocessor_overrides(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    vision: &mut Qwen3VlVisionConfig,
) {
    let Some(obj) = load_scoped_preprocessor_map(ckpt, comp) else {
        return;
    };
    let get_px = |flat: &str, nested: &str| {
        obj.get(flat).and_then(Json::as_u64).or_else(|| {
            obj.get("size")
                .and_then(|s| s.get(nested))
                .and_then(Json::as_u64)
        })
    };
    match (
        get_px("min_pixels", "shortest_edge"),
        get_px("max_pixels", "longest_edge"),
    ) {
        (Some(lo), Some(hi)) if lo > 0 && hi >= lo => {
            vision.min_pixels = lo;
            vision.max_pixels = hi;
        }
        (Some(lo), _) if lo > 0 && lo <= vision.max_pixels => vision.min_pixels = lo,
        (_, Some(hi)) if hi >= vision.min_pixels => vision.max_pixels = hi,
        _ => {}
    }
    let parse_rgb3 = |key: &str| {
        let arr = obj.get(key).and_then(Json::as_array).filter(|a| a.len() == 3)?;
        Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32, arr[2].as_f64()? as f32])
    };
    if let Some(mean) = parse_rgb3("image_mean") {
        vision.image_mean = mean;
    }
    if let Some(std) = parse_rgb3("image_std") {
        vision.image_std = std;
    }
}

fn sync_vision_token_ids_from_tokenizer(vision: &mut Qwen3VlVisionConfig, tok: &Tokenizer) {
    for (tok_str, dst) in [
        ("<|vision_start|>", &mut vision.vision_start_token_id),
        ("<|vision_end|>", &mut vision.vision_end_token_id),
        ("<|image_pad|>", &mut vision.image_pad_token_id),
        ("<|video_pad|>", &mut vision.video_pad_token_id),
    ] {
        if let Some(id) = tok.token_to_id(tok_str) {
            *dst = id;
        }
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
    let kv = JsonKv::new(raw)?;
    let depth = kv.get_usize("clip.vision.block_count")?;
    let hidden_size = kv.get_usize("clip.vision.embedding_length")?;
    let out_hidden_size = kv
        .get_usize("clip.vision.projection_dim")
        .unwrap_or(text_hidden_size);
    let num_heads = kv.get_usize("clip.vision.attention.head_count")?;
    let intermediate_size = kv.get_usize("clip.vision.feed_forward_length")?;
    let num_position_embeddings = store
        .resolve(slot, "v.position_embd.weight")
        .ok()
        .and_then(|m| m.shape.as_deref().and_then(|s| s.first().copied()))
        .unwrap_or(2304);
    let deepstack_visual_indexes = (0..depth)
        .filter(|&i| {
            store.contains(slot, &format!("v.deepstack.{i}.fc1.weight"))
                || store.contains(slot, &format!("v.deepstack.{i}.norm.weight"))
        })
        .collect();
    let min_pixels = kv.get_u64("clip.vision.image_min_pixels").unwrap_or(65_536);
    let max_pixels = kv
        .get_u64("clip.vision.image_max_pixels")
        .unwrap_or(16_777_216)
        .max(min_pixels);
    let cfg = Qwen3VlVisionConfig {
        in_channels: 3,
        patch_size: kv.get_usize("clip.vision.patch_size").unwrap_or(16),
        temporal_patch_size: 2,
        spatial_merge_size: kv.get_usize("clip.vision.spatial_merge_size").unwrap_or(2),
        hidden_size,
        out_hidden_size,
        depth,
        num_heads,
        intermediate_size,
        num_position_embeddings,
        layer_norm_eps: kv
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6),
        rope_theta: 10_000.0,
        rope_sections: None,
        deepstack_visual_indexes,
        min_pixels,
        max_pixels,
        image_mean: kv.get_f32_3("clip.vision.image_mean").unwrap_or([0.5, 0.5, 0.5]),
        image_std: kv.get_f32_3("clip.vision.image_std").unwrap_or([0.5, 0.5, 0.5]),
        vision_start_token_id: DEFAULT_VISION_START_ID,
        vision_end_token_id: DEFAULT_VISION_END_ID,
        image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
        video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
        video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
        // In `llama.cpp` (`tools/mtmd/mtmd-model.cpp:251-258`, `mtmd-graph.cpp:467-473`),
        // `clip.use_gelu = true` selects tanh `FFN_GELU` (`gelu_pytorch_tanh`) vs QuickGELU,
        // NEVER `gelu_erf`. PatchMerger & DeepStack mergers separately use `gelu_erf`.
        use_gelu_erf: false,
        has_pre_ln: store.contains(slot, "v.pre_ln.weight"),
        has_post_ln: store.contains(slot, "v.post_ln.weight"),
    };
    cfg.validate().ok()?;
    Some(cfg)
}

fn cozytensors_hf_cfg_bytes(raw_cfg: &Json) -> Result<Vec<u8>> {
    serde_json::to_vec(raw_cfg)
        .map_err(|e| Error::Config(format!("serialize LLM config json: {e}")))
}

/// A LoRA's rows for the delta net follow Hugging Face's order of the value heads; a GGUF has another.
fn delta_net_refuses_lora(config: &Json, stem: &str) -> Option<&'static str> {
    // Not `v.blk.<n>.attn_qkv`, the vision tower's.
    let part = stem.strip_prefix("blk.")?.split_once('.')?.1;
    let by_value_head = matches!(part, "attn_qkv" | "attn_gate" | "attn_qkv_gate")
        || (part.starts_with("ssm_") && part != "ssm_norm");
    let reordered = config["gdn_repeat_interleave"] == false && config["delta_net_v_heads"] != config["delta_net_k_heads"];
    (by_value_head && reordered).then_some(
        "this model comes from a GGUF, which keeps the heads of that layer in another order than the LoRA was trained \
         on, so it would change the wrong ones. Use it with the model's original weights instead of the GGUF",
    )
}

// ============================================================================
// `cozytensors/2` Config Helpers & `LlmArchSpec` Implementations
// ============================================================================

/// Refuses a checkpoint whose norms aren't in the form it says: computed on, they give nonsense. In every Qwen3.5
/// to Qwen4 measured (cr-526) a trunk layer's Q norm averages 0.2 to 0.7 in Hugging Face's form, which is `w`, and
/// 1 more in llama.cpp's, `1 + w`.
fn check_norms(ctx: &CozytensorsConfigCtx<'_>, layers: usize, zero_centered: bool) -> Result<()> {
    let Some(key) = (0..layers)
        .map(|i| format!("blk.{i}.attn_q_norm.weight"))
        .find(|key| ctx.store.contains(ctx.slot, key))
    else {
        return Ok(());
    };
    let norm = ctx
        .store
        .read_f32(ctx.slot, &key)
        .map_err(|e| Error::Weights(format!("read {key}: {e}")))?;
    let mean = norm.iter().sum::<f32>() / norm.len().max(1) as f32;
    if (mean < 0.95) == zero_centered {
        return Ok(());
    }
    let (holds, says) = if zero_centered {
        ("1 + w, as llama.cpp's converter writes them", "nothing in the checkpoint says it came from a GGUF")
    } else {
        ("w, as Hugging Face stores them", "the checkpoint says its values are a GGUF's")
    };
    Err(Error::Weights(format!(
        "{key} averages {mean:.2}, so the norms are {holds}, but {says}. Its answers would be wrong: import the original file again"
    )))
}

fn retained_layers(ctx: &CozytensorsConfigCtx<'_>, declared: usize) -> usize {
    let mut retained = count_retained_layers(ctx.store, ctx.slot, declared);
    if let Some(hint) = ctx
        .raw_config
        .pointer("/cozy_h3/retained_decoder_layers")
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
    {
        retained = retained.min(hint.max(1));
    }
    retained
}

fn finalize_vision(
    ctx: &CozytensorsConfigCtx<'_>,
    vision: &mut Option<Qwen3VlVisionConfig>,
    hidden_size: usize,
) -> (bool, Option<f64>) {
    if vision.is_none()
        && let Some(mm_json) = ctx.sibling_mmproj_json
    {
        *vision = build_qwen3vl_vision_config_from_mmproj_json(
            ctx.store,
            ctx.slot,
            mm_json,
            hidden_size,
        );
    }
    if let Some(v) = vision.as_mut() {
        apply_qwen3vl_preprocessor_overrides(ctx.checkpoint, ctx.component, v);
        sync_vision_token_ids_from_tokenizer(v, ctx.tokenizer);
    }
    let has_vision = vision.is_some() && has_mounted_vision_weights(ctx.store, ctx.slot);
    let video_sample_fps = vision
        .as_ref()
        .and_then(|v| v.video_sample_fps)
        .or(Some(DEFAULT_VIDEO_SAMPLE_FPS));
    (has_vision, video_sample_fps)
}

#[allow(clippy::too_many_arguments)]
fn finish_parsed<T: serde::Serialize>(
    ctx: &CozytensorsConfigCtx<'_>,
    cfg: &T,
    label: &str,
    declared_layers: usize,
    retained_layers: usize,
    hidden_size: usize,
    kv_heads: usize,
    vocab_size: usize,
    has_vision: bool,
    video_sample_fps: Option<f64>,
    has_mtp_draft: bool,
) -> Result<ParsedLlmConfig> {
    let facts = MountedArchFacts {
        declared_layers,
        retained_layers,
        hidden_size,
        kv_heads,
        vocab_size,
        has_vision,
        video_sample_fps,
        eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
        has_mtp_draft,
    };
    let config_json = serde_json::to_value(cfg)
        .map_err(|e| Error::Config(format!("serialize {label}: {e}")))?;
    Ok(ParsedLlmConfig { config_json, facts })
}

fn clamp_depth_json(config_json: &Json, key: &str, depth: usize, truncate_recurrent: bool) -> Json {
    let mut val = config_json.clone();
    if let Some(obj) = val.as_object_mut() {
        obj.insert(key.into(), Json::from(depth));
        if truncate_recurrent
            && let Some(arr) = obj.get_mut("layer_is_recurrent").and_then(Json::as_array_mut)
            && arr.len() > depth
        {
            arr.truncate(depth);
        }
    }
    val
}

impl LlmArchSpec for Qwen3ArchSpec {
    fn id(&self) -> &'static str {
        "qwen3"
    }

    fn arch(&self) -> &'static str {
        COZY_ARCH_QWEN3_LM
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3::MODEL
    }

    fn supports_native_text_encoder(&self) -> bool {
        true
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config)?;
        let mut cfg = Qwen3Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let retained = retained_layers(ctx, declared);
        cfg.layers = retained;
        if ctx.store.contains(ctx.slot, "blk.0.attn_qkv.weight")
            && !ctx.store.contains(ctx.slot, "blk.0.attn_q.weight")
        {
            cfg.fused_qkv = true;
        }
        finish_parsed(
            ctx,
            &cfg,
            "Qwen3Config",
            declared,
            retained,
            cfg.hidden_size,
            cfg.kv_heads,
            cfg.vocab_size,
            false,
            None,
            false,
        )
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        clamp_depth_json(config_json, "layers", depth, false)
    }
}

impl LlmArchSpec for Qwen3VlArchSpec {
    fn id(&self) -> &'static str {
        "qwen3_vl"
    }

    fn arch(&self) -> &'static str {
        COZY_ARCH_QWEN3_VL_LM
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3_vl::MODEL
    }

    fn supports_native_text_encoder(&self) -> bool {
        true
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig> {
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config)?;
        let mut cfg = Qwen3VlConfig::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.layers;
        let retained = retained_layers(ctx, declared);
        cfg.layers = retained;
        let had_vision = cfg.vision.is_some();
        let (has_vision, video_sample_fps) =
            finalize_vision(ctx, &mut cfg.vision, cfg.hidden_size);
        if !had_vision && let Some(ref v) = cfg.vision {
            cfg.deepstack_layers = v.deepstack_visual_indexes.len();
        }
        finish_parsed(
            ctx,
            &cfg,
            "Qwen3VlConfig",
            declared,
            retained,
            cfg.hidden_size,
            cfg.kv_heads,
            cfg.vocab_size,
            has_vision,
            video_sample_fps,
            false,
        )
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        clamp_depth_json(config_json, "layers", depth, false)
    }
}

impl LlmArchSpec for Qwen35ArchSpec {
    fn id(&self) -> &'static str {
        "qwen3_5"
    }

    fn arch(&self) -> &'static str {
        COZY_ARCH_QWEN3_5_LM
    }

    fn refuses_lora(&self, config_json: &Json, stem: &str) -> Option<&'static str> {
        delta_net_refuses_lora(config_json, stem)
    }

    fn weight_key_map(&self) -> Option<strassen_model::LlmWeightKeyMap> {
        Some(crate::hf_llm_to_gguf_key)
    }

    fn model(&self) -> &'static Lm {
        &qwen3_5::MODEL
    }

    fn supports_native_text_encoder(&self) -> bool {
        true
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
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config)?;
        let mut cfg = Qwen35Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.trunk_layers;
        let retained = retained_layers(ctx, declared);
        check_norms(ctx, retained, cfg.zero_centered_rmsnorm)?;
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            resolve_mtp_draft(ctx.store, ctx.slot, cfg.has_mtp_draft, declared, retained)?;
        let (has_vision, video_sample_fps) =
            finalize_vision(ctx, &mut cfg.vision, cfg.hidden_size);
        finish_parsed(
            ctx,
            &cfg,
            "Qwen35Config",
            declared,
            retained,
            cfg.hidden_size,
            cfg.kv_heads,
            cfg.vocab_size,
            has_vision,
            video_sample_fps,
            cfg.has_mtp_draft,
        )
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        clamp_depth_json(config_json, "trunk_layers", depth, true)
    }
}

/// Refuse a Qwen4 checkpoint whose weights carry a per-layer embedding table/block or a QSA
/// sparse-attention indexer that its `Qwen4Config` does not declare (`tfs-328`).
fn check_qwen4_ple_and_indexer(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen4Config,
    retained: usize,
) -> Result<()> {
    let mut has_ple_table = false;
    let mut ple_weight_layers = std::collections::BTreeSet::new();
    let mut non_blk_ple_keys = Vec::new();
    let mut indexer_weight_layers = std::collections::BTreeSet::new();
    let mut non_blk_indexer_keys = Vec::new();

    for key in store.slot_keys(slot) {
        if key == "per_layer_token_embd"
            || key.starts_with("per_layer_token_embd.")
            || key == "embed_tokens_per_layer"
            || key.starts_with("embed_tokens_per_layer.")
            || key.contains(".embed_tokens_per_layer.")
            || key.ends_with(".embed_tokens_per_layer")
            || key == "engram_embd"
            || key.starts_with("engram_embd.")
            || key == "ple_embed"
            || key.starts_with("ple_embed.")
        {
            has_ple_table = true;
            continue;
        }
        if let Some(rest) = key.strip_prefix("blk.")
            && let Some((idx_s, sub)) = rest.split_once('.')
            && let Ok(idx) = idx_s.parse::<usize>()
        {
            if sub.starts_with("ple_key.")
                || sub.starts_with("ple_value.")
                || sub.starts_with("ple_norm_")
                || sub.starts_with("ple_conv1d.")
            {
                ple_weight_layers.insert(idx);
            }
            if sub.starts_with("indexer.") {
                indexer_weight_layers.insert(idx);
            }
            continue;
        }
        if key.contains(".ple_key.")
            || key.contains(".ple_value.")
            || key.contains(".ple_norm_")
            || key.contains(".ple_conv1d.")
            || key.contains(".ple.")
        {
            non_blk_ple_keys.push(key);
        } else if key.contains(".indexer.")
            || key.contains(".indexer_q_proj")
            || key.contains(".indexer_k_proj")
            || key.contains(".indexer_q_norm")
            || key.contains(".indexer_k_norm")
        {
            non_blk_indexer_keys.push(key);
        }
    }

    if has_ple_table || !ple_weight_layers.is_empty() || !non_blk_ple_keys.is_empty() {
        let Some(ref ple) = cfg.ple else {
            return Err(Error::Config(format!(
                "Qwen4 checkpoint has per-layer embedding weights (table={has_ple_table}, \
                 blocks={ple_weight_layers:?}, extra={non_blk_ple_keys:?}), \
                 but config does not declare `ple`"
            )));
        };
        if has_ple_table && ple.layers.is_empty() {
            return Err(Error::Config(
                "Qwen4 checkpoint has per-layer embedding table (per_layer_token_embd.*), \
                 but config `ple.layers` is empty"
                    .into(),
            ));
        }
        for i in ple_weight_layers {
            if !cfg.has_ple_at(i) {
                return Err(Error::Config(format!(
                    "Qwen4 checkpoint has per-layer embedding weights on blk.{i}, \
                     but config `ple.layers` ({:?}) does not declare layer {i}",
                    ple.layers
                )));
            }
        }
    }

    if !indexer_weight_layers.is_empty() || !non_blk_indexer_keys.is_empty() {
        if cfg.qsa.is_none() {
            return Err(Error::Config(format!(
                "Qwen4 checkpoint has QSA sparse-attention indexer weights \
                 (blocks={indexer_weight_layers:?}, extra={non_blk_indexer_keys:?}), \
                 but config does not declare `qsa`"
            )));
        }
        for i in indexer_weight_layers {
            if i < retained && cfg.is_recurrent(i) {
                return Err(Error::Config(format!(
                    "Qwen4 checkpoint has QSA indexer weights on blk.{i}, \
                     but config marks layer {i} as recurrent"
                )));
            }
        }
    }
    Ok(())
}

impl LlmArchSpec for Qwen4ArchSpec {
    fn id(&self) -> &'static str {
        "qwen4"
    }

    fn arch(&self) -> &'static str {
        COZY_ARCH_QWEN4_LM
    }

    fn refuses_lora(&self, config_json: &Json, stem: &str) -> Option<&'static str> {
        delta_net_refuses_lora(config_json, stem)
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
        let hf_bytes = cozytensors_hf_cfg_bytes(ctx.raw_config)?;
        let mut cfg = Qwen4Config::from_hf_config_json(&hf_bytes)
            .map_err(|e| Error::Config(e.to_string()))?;
        let declared = cfg.trunk_layers;
        let retained = retained_layers(ctx, declared);
        check_norms(ctx, retained, cfg.zero_centered_rmsnorm)?;
        cfg.trunk_layers = retained;
        if cfg.layer_is_recurrent.len() > retained {
            cfg.layer_is_recurrent.truncate(retained);
        }
        cfg.has_mtp_draft =
            resolve_mtp_draft(ctx.store, ctx.slot, cfg.has_mtp_draft, declared, retained)?;
        check_qwen4_ple_and_indexer(ctx.store, ctx.slot, &cfg, retained)?;
        let (has_vision, video_sample_fps) =
            finalize_vision(ctx, &mut cfg.vision, cfg.hidden_size);
        finish_parsed(
            ctx,
            &cfg,
            "Qwen4Config",
            declared,
            retained,
            cfg.hidden_size,
            cfg.kv_heads,
            cfg.vocab_size,
            has_vision,
            video_sample_fps,
            cfg.has_mtp_draft,
        )
    }

    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        clamp_depth_json(config_json, "trunk_layers", depth, true)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use serde_json::json;
    use strassen::llm::prelude::Reasoning;
    use strassen_model::native_llm::{
        MountedNativeLlm, has_mtp_draft_weights, mount_cozytensors_llm_into_store_with_registry,
    };
    use tensorfs::format::{
        Body, COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN4_LM, ClassRef, Component, ComponentV2, Config,
        Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use super::*;

    /// A run is refused before its download by what its package says it loads, and at the load by what there are loaders for.
    #[test]
    fn a_chat_says_it_loads_what_there_are_loaders_for() {
        let mut registry = LlmArchRegistry::new();
        register_architectures(&mut registry);
        let loaded: Vec<&str> = registry.iter().map(|spec| spec.arch()).collect();
        let chats: Vec<_> = cozy_model_catalog::llm_specs().collect();
        assert_eq!(chats.len(), 3);
        for spec in chats {
            let slots = spec.entrypoints.iter().filter_map(|entrypoint| entrypoint.slots).flatten().chain(spec.slots);
            for slot in slots.filter(|slot| !slot.weights) {
                let part = if slot.components.is_empty() { "*" } else { "model" };
                assert_eq!(slot.archs, [(part, &loaded[..])], "{} {}", spec.id, slot.name);
            }
        }
    }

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
    fn qwen_arch_registry_resolution_reasoning_and_sampling_defaults() {
        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);

        for (arch, expected) in [
            (COZY_ARCH_QWEN3_LM, Some("qwen3")),
            (COZY_ARCH_QWEN3_VL_LM, Some("qwen3_vl")),
            (COZY_ARCH_QWEN3_5_LM, Some("qwen3_5")),
            (COZY_ARCH_QWEN4_LM, Some("qwen4")),
            ("cozy.qwen3_moe.lm/1", None),
            ("cozy.qwen3_vl_moe.lm/1", None),
            ("cozy.qwen3_5_moe.lm/1", None),
            ("cozy.qwen2_5_vl.lm/1", None),
            ("cozy.gemma4.lm/1", None),
            ("cozy.mistral3.lm/1", None),
        ] {
            let matches: Vec<&str> = ARCHITECTURES
                .iter()
                .filter(|a| a.arch() == arch)
                .map(|a| a.id())
                .collect();
            match expected {
                Some(id) => {
                    assert_eq!(matches, vec![id], "arch `{arch}` must match ONLY `{id}`");
                    assert_eq!(reg.by_arch(arch).map(LlmArchSpec::id), Some(id));
                    assert_eq!(reg.by_id(id).map(LlmArchSpec::arch), Some(arch));
                }
                None => {
                    assert!(
                        matches.is_empty(),
                        "arch `{arch}` must not match any Qwen arch: {matches:?}"
                    );
                    assert!(reg.by_arch(arch).is_none());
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

        let mount = |cfg: &Config, keys: &[&str]| -> Result<(CheckpointWeightStore, MountedNativeLlm)> {
            let tensors: Vec<Tensor> = keys
                .iter()
                .enumerate()
                .map(|(idx, key)| make_dummy_tensor(key, idx as u64))
                .collect();
            let tensor_groups = vec![GROUP_PINNED_SHARED; tensors.len()];
            let groups = if tensors.is_empty() {
                BTreeMap::new()
            } else {
                BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: chunk_ref.length,
                    },
                )])
            };
            let hdr = Header::new_v2(
                vec![chunk_ref.clone()],
                None,
                vec![ComponentV2 {
                    component: Component {
                        name: "prompt_upsampler".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                        config: cfg.clone(),
                        tensors,
                        assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN3_5_LM.into(),
                    groups,
                    tensor_groups,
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
            )?;
            Ok((wstore, mounted))
        };
        let mount_with_tensors = |keys: &[&str]| mount(&cfg, keys).expect("mount Qwen3.5 checkpoint");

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

        // A header that counts the head's layer wrongly would lose the model's last layer, or run the head as one.
        let own_layers = ["token_embd.weight", "output.weight", "blk.0.attn_norm.weight", "blk.1.attn_norm.weight"];
        let one_more = [&own_layers[..], &["blk.2.attn_norm.weight"]].concat();
        let err = mount(&cfg, &one_more).err().expect("a third layer of the model").to_string();
        assert!(err.contains("it says that blk.2 is the MTP head"), "{err}");
        let head = ["blk.2.attn_norm.weight", "blk.2.nextn.enorm.weight", "blk.2.nextn.eh_proj.weight"];
        let mut head_counted_in = cfg.clone();
        head_counted_in["text_config"]["num_hidden_layers"] = json!(3);
        head_counted_in["text_config"]["mtp_num_hidden_layers"] = json!(0);
        let err = mount(&head_counted_in, &[&own_layers[..], &head].concat()).err().expect("a head as a layer").to_string();
        assert!(err.contains("it counts blk.2 as a layer"), "{err}");
    }

    #[test]
    fn qwen4exp_canonical_v2_json_and_mmproj_parse_shipped_checkpoint_metadata() {
        // Canonical `cozytensors/2` config produced by `tfs migrate-v2` (retiring legacy
        // runtime GGUF KV JSON synthesis per Owner decision 2026-12-24).
        let layer_is_recurrent: Vec<bool> = (0..40).map(|i| i % 4 != 3).collect();
        let qsa = json!({
            "indexer_heads": 4,
            "indexer_dim": 128,
            "kpool": 4,
            "top_k_tokens": 2048,
            "rotary_dim": 64
        });
        let ple = json!({
            "layers": [1],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "embd_dim": 128,
            "conv_kernel": 4,
            "eos_token_id": 248044,
            "layer_multipliers": [1, 2, 3],
            "head_offsets": [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500],
            "head_vocab_sizes": [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
        });
        let canonical = json!({
            "model_type": "qwen4exp",
            "cozy_gguf_canonical": true,
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_scaling": { "mrope_section": [11, 11, 10, 0] },
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "layer_is_recurrent": layer_is_recurrent,
            "qsa": qsa,
            "ple": ple,
            "eos_token_id": 248044,
            "max_position_embeddings": 262144
        });
        let hf_bytes = cozytensors_hf_cfg_bytes(&canonical).expect("serialize canonical qwen4 json");
        let hf_json: Json = serde_json::from_slice(&hf_bytes).unwrap();
        assert_eq!(hf_json["model_type"], json!("qwen4exp"));
        assert_eq!(
            {
                let mut registry = LlmArchRegistry::new();
                register_architectures(&mut registry);
                registry.by_arch(COZY_ARCH_QWEN4_LM).map(LlmArchSpec::id)
            },
            Some("qwen4")
        );
        assert_eq!(QWEN4_ARCH.id(), "qwen4");

        let cfg = Qwen4Config::from_hf_config_json(&hf_bytes)
            .expect("Qwen4Config parses canonical cozytensors/2 qwen4 metadata");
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

        // The same canonical config with an MTP head declared (`has_mtp_draft: true`).
        let mut headed = canonical.clone();
        headed["has_mtp_draft"] = json!(true);
        let headed = cozytensors_hf_cfg_bytes(&headed).unwrap();
        let headed = Qwen4Config::from_hf_config_json(&headed).unwrap();
        assert_eq!((headed.trunk_layers, headed.has_mtp_draft), (40, true));
        assert_eq!(headed.layer_is_recurrent, cfg.layer_is_recurrent);
        assert_eq!((cfg.layer_is_recurrent.len(), cfg.has_mtp_draft), (40, false));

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

        let flat_mm = json!({
            "general.architecture": "clip",
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.block_count": 27,
            "clip.vision.embedding_length": 1152,
            "clip.vision.attention.head_count": 16,
            "clip.vision.feed_forward_length": 4304,
            "clip.vision.projection_dim": 2048,
            "clip.vision.patch_size": 16,
            "clip.vision.spatial_merge_size": 2,
            "clip.vision.image_mean": [0.5, 0.5, 0.5],
            "clip.vision.image_std": [0.5, 0.5, 0.5]
        });
        let store = CheckpointWeightStore::new();
        let vis = build_qwen3vl_vision_config_from_mmproj_json(&store, "model", &flat_mm, 2048)
            .expect("flat mmproj config parses into Qwen3VlVisionConfig");
        assert_eq!(vis.depth, 27);
        assert_eq!(vis.hidden_size, 1152);
        assert_eq!(vis.num_heads, 16);
        assert_eq!(vis.intermediate_size, 4304);
        assert_eq!(vis.out_hidden_size, 2048);
        assert_eq!(vis.patch_size, 16);
        assert_eq!(vis.spatial_merge_size, 2);
        assert!(vis.deepstack_visual_indexes.is_empty());
    }

    #[test]
    fn qwen4_cozytensors_v2_roundtrip_loads_ple_qsa_and_mtp_without_gguf_kv() {
        use tensorfs::store::StoreWriter;
        use tensorfs_tools::migrate_v2::{MigrateOptions, migrate_checkpoint};

        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let mut src_hold = StoreWriter::open_exclusive(src_dir.path()).unwrap();
        src_hold
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let src_store = src_hold.store().clone();
        let mut dst_hold = StoreWriter::open_exclusive(dst_dir.path()).unwrap();
        dst_hold
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let dst_store = dst_hold.store().clone();

        let tok_ref = put_wordlevel_tokenizer_json(&src_store, "hello");
        let mult = [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071];
        let offsets = [0u64, 8, 16, 24];
        let vocabs = [8u64, 8, 8, 8];

        let make_v1_and_migrate = |cfg: Config,
                                   extra_assets: Vec<(&str, Vec<u8>)>,
                                   keys: &[(&str, Vec<u64>, f32)]| {
            let mut blob = Vec::new();
            let mut tensors = Vec::new();
            for (key, shape, val) in keys {
                let rem = blob.len() % (tensorfs::format::ALIGN as usize);
                if rem != 0 {
                    blob.resize(blob.len() + (tensorfs::format::ALIGN as usize - rem), 0);
                }
                let offset = blob.len() as u64;
                let n: usize = shape.iter().map(|&d| d as usize).product();
                let bytes: Vec<u8> = vec![*val; n]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let length = bytes.len() as u64;
                blob.extend_from_slice(&bytes);
                tensors.push(Tensor {
                    key: (*key).to_owned(),
                    dtype: Dtype::F32,
                    shape: shape.clone(),
                    body: Body::Data(Location {
                        chunk: 0,
                        offset,
                        length,
                    }),
                });
            }
            let chunk_ref = src_store.put_bytes(&blob).unwrap();
            let mut assets = BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]);
            for (name, bytes) in extra_assets {
                assets.insert(name.into(), src_store.put_bytes(&bytes).unwrap());
            }
            let hdr = Header::new(
                vec![chunk_ref],
                None,
                vec![Component {
                    name: "model".into(),
                    class: ClassRef::default(),
                    config: cfg,
                    tensors,
                    assets,
                    config_file: None,
                }],
                Metadata::new(),
            )
            .unwrap();
            let v1_ref = src_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let v1_ck = src_store.checkpoint(&v1_ref).unwrap();
            let report = migrate_checkpoint(
                &v1_ck,
                &dst_store,
                &MigrateOptions {
                    verify_parity: true,
                    ..Default::default()
                },
            )
            .unwrap();
            Arc::new(
                dst_store
                    .checkpoint(report.output_header.as_ref().unwrap())
                    .unwrap(),
            )
        };

        // 1. GGUF KV (`qwen4.gguf.json`) -> v2 -> mount via Qwen4ArchSpec without legacy GGUF KV keys.
        let gguf_kv_bytes = serde_json::to_vec(&json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "qwen4exp"],
                ["qwen4exp.vocab_size", "u32", 64],
                ["qwen4exp.embedding_length", "u32", 16],
                ["qwen4exp.block_count", "u32", 5],
                ["qwen4exp.nextn_predict_layers", "u32", 1],
                ["qwen4exp.full_attention_interval", "u32", 4],
                ["qwen4exp.attention.head_count", "u32", 2],
                ["qwen4exp.attention.head_count_kv", "u32", 1],
                ["qwen4exp.attention.key_length", "u32", 8],
                ["qwen4exp.rope.dimension_count", "u32", 4],
                ["qwen4exp.rope.dimension_sections", "array", ["i32", [1, 1, 0, 0]]],
                ["qwen4exp.rope.freq_base", "f32", 10000000.0],
                ["qwen4exp.attention.layer_norm_rms_epsilon", "f32", 1e-6],
                ["qwen4exp.ssm.conv_kernel", "u32", 4],
                ["qwen4exp.ssm.state_size", "u32", 8],
                ["qwen4exp.ssm.group_count", "u32", 2],
                ["qwen4exp.ssm.time_step_rank", "u32", 4],
                ["qwen4exp.hyper_connection.count", "u32", 4],
                ["qwen4exp.hyper_connection.low_rank", "u32", 16],
                ["qwen4exp.expert_count", "u32", 4],
                ["qwen4exp.expert_used_count", "u32", 2],
                ["qwen4exp.expert_feed_forward_length", "u32", 16],
                ["qwen4exp.expert_shared_feed_forward_length", "u32", 16],
                ["qwen4exp.attention.compress_ratios", "array", ["u32", [0, 0, 0, 4, 4]]],
                ["qwen4exp.attention.indexer.head_count", "u32", 2],
                ["qwen4exp.attention.indexer.key_length", "u32", 8],
                ["qwen4exp.attention.indexer.top_k", "u32", 512],
                ["qwen4exp.attention.indexer.rotary_dim", "u32", 4],
                ["qwen4exp.ple.layers", "array", ["u32", [1]]],
                ["qwen4exp.ple.ngram_size", "u32", 3],
                ["qwen4exp.ple.heads_per_ngram", "u32", 2],
                ["qwen4exp.embedding_length_per_layer_input", "u32", 8],
                ["qwen4exp.ple.conv_kernel", "u32", 4],
                ["qwen4exp.ple.layer_multipliers", "array", ["u64", mult]],
                ["qwen4exp.ple.head_offsets", "array", ["u64", offsets]],
                ["qwen4exp.ple.head_vocab_sizes", "array", ["u64", vocabs]],
                ["tokenizer.ggml.eos_token_id", "u32", 248044]
            ]
        }))
        .unwrap();
        let v2_gguf = make_v1_and_migrate(
            Config::new(),
            vec![("qwen4.gguf.json", gguf_kv_bytes)],
            &[
                ("token_embd.weight", vec![64, 16], 0.1),
                ("per_layer_token_embd.weight", vec![32, 8], 0.1),
                ("blk.0.hc_attn_norm.weight", vec![64], 1.2),
                ("blk.1.hc_attn_norm.weight", vec![64], 1.2),
                ("blk.1.ple_key.weight", vec![64, 32], 0.1),
                ("blk.2.hc_attn_norm.weight", vec![64], 1.2),
                ("blk.3.hc_attn_norm.weight", vec![64], 1.2),
                ("blk.3.attn_q_norm.weight", vec![8], 1.3),
                ("blk.3.indexer.q_proj.weight", vec![16, 16], 0.1),
                ("blk.3.indexer.k_proj.weight", vec![8, 16], 0.1),
                ("blk.4.nextn.enorm.weight", vec![16], 1.2),
                ("blk.4.nextn.eh_proj.weight", vec![16, 32], 0.1),
                ("blk.4.indexer.q_proj.weight", vec![16, 16], 0.1),
                ("output_hc_norm.weight", vec![64], 1.2),
                ("output.weight", vec![64, 16], 0.1),
            ],
        );
        assert!(v2_gguf.header().is_v2());
        assert!(
            !v2_gguf
                .component("model")
                .unwrap()
                .config
                .contains_key("general.architecture"),
            "cozytensors/2 canonical config must not rely on legacy GGUF KV keys"
        );

        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);
        let ws = CheckpointWeightStore::new();
        let mounted = mount_cozytensors_llm_into_store_with_registry(
            &reg,
            &ws,
            "model",
            &v2_gguf,
            Some("model"),
            false,
        )
        .expect("mount v2 GGUF-migrated Qwen4");
        assert_eq!(mounted.arch_id, "qwen4");
        assert!(mounted.facts.has_mtp_draft);
        let cfg: Qwen4Config = serde_json::from_value(mounted.config_json.clone()).unwrap();
        assert_eq!(cfg.trunk_layers, 4);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 16);
        assert_eq!(cfg.layer_is_recurrent, vec![true, true, true, false]);
        assert!(!cfg.zero_centered_rmsnorm);
        assert!(!cfg.gdn_repeat_interleave);
        assert!(cfg.has_mtp_draft);
        let qsa = cfg.qsa.expect("v2 Qwen4 preserves QSA");
        assert_eq!(
            (
                qsa.indexer_heads,
                qsa.indexer_dim,
                qsa.kpool,
                qsa.top_k_tokens,
                qsa.rotary_dim
            ),
            (2, 8, 4, 512, 4)
        );
        let ple = cfg.ple.expect("v2 Qwen4 preserves PLE");
        assert_eq!(ple.layers, vec![1]);
        assert_eq!(
            (
                ple.ngram_size,
                ple.heads_per_ngram,
                ple.embd_dim,
                ple.conv_kernel,
                ple.eos_token_id
            ),
            (3, 2, 8, 4, 248_044)
        );
        assert_eq!(ple.layer_multipliers, mult);
        assert_eq!(ple.head_offsets, offsets);
        assert_eq!(ple.head_vocab_sizes, vocabs);

        // 2. HF config (`ple_*`, `indexer_*`, `has_mtp_draft: true`) -> v2 -> mount via Qwen4ArchSpec.
        let hf_cfg: Config = json!({
            "architectures": ["Qwen4ExpForCausalLM"],
            "model_type": "qwen4exp",
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 16,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "partial_rotary_dim": 4,
                "mrope_sections": [1, 1, 0, 0],
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "hc_count": 4,
                "hc_lowrank": 16,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "ple_layer_ids": [1],
                "ple_ngram_size": 3,
                "ple_heads_per_ngram": 2,
                "ple_embd_dim": 8,
                "ple_conv_kernel": 4,
                "ple_layer_multipliers": mult,
                "ple_head_offsets": offsets,
                "ple_head_vocab_sizes": vocabs,
                "eos_token_id": 248044,
                "indexer_num_heads": 2,
                "indexer_head_dim": 8,
                "qsa_kpool": 4,
                "sparse_attention_top_k": 512,
                "indexer_rotary_dim": 4,
                "has_mtp_draft": true
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let v2_hf = make_v1_and_migrate(
            hf_cfg,
            vec![],
            &[
                ("model.language_model.embed_tokens.weight", vec![64, 16], 0.1),
                ("model.language_model.embed_tokens_per_layer.weight", vec![32, 8], 0.1),
                ("model.language_model.layers.0.hc_attn.norm.weight", vec![64], 0.3),
                ("model.language_model.layers.1.hc_attn.norm.weight", vec![64], 0.3),
                ("model.language_model.layers.1.ple.key.weight", vec![64, 32], 0.1),
                ("model.language_model.layers.2.hc_attn.norm.weight", vec![64], 0.3),
                ("model.language_model.layers.3.hc_attn.norm.weight", vec![64], 0.3),
                ("model.language_model.layers.3.self_attn.q_norm.weight", vec![8], 0.4),
                ("model.language_model.layers.3.self_attn.indexer.q_proj.weight", vec![16, 16], 0.1),
                ("model.language_model.layers.3.self_attn.indexer.k_proj.weight", vec![8, 16], 0.1),
                ("mtp.pre_fc_norm_embedding.weight", vec![16], 0.3),
                ("mtp.fc.weight", vec![16, 32], 0.1),
                ("output_hc.norm.weight", vec![64], 0.3),
                ("lm_head.weight", vec![64, 16], 0.1),
            ],
        );
        let ws_hf = CheckpointWeightStore::new();
        let mounted_hf = mount_cozytensors_llm_into_store_with_registry(
            &reg,
            &ws_hf,
            "model",
            &v2_hf,
            Some("model"),
            false,
        )
        .expect("mount v2 HF-migrated Qwen4");
        assert!(mounted_hf.facts.has_mtp_draft);
        let cfg_hf: Qwen4Config = serde_json::from_value(mounted_hf.config_json.clone()).unwrap();
        assert!(cfg_hf.zero_centered_rmsnorm);
        assert!(cfg_hf.gdn_repeat_interleave);
        assert!(cfg_hf.has_mtp_draft);
        assert_eq!(cfg_hf.ple.as_ref().unwrap().layer_multipliers, mult);
        assert_eq!(cfg_hf.qsa.as_ref().unwrap().top_k_tokens, 512);
    }

    #[test]
    fn qwen4_runtime_mount_refuses_undeclared_ple_and_indexer_weights() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (16 * tensorfs::format::ALIGN) as usize])
            .unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");

        let base_cfg: Config = json!({
            "model_type": "qwen4",
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "mrope_sections": [0, 0, 0, 0],
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16
        })
        .as_object()
        .unwrap()
        .clone();

        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);

        let mount = |cfg: &Config, keys: &[&str]| -> Result<MountedNativeLlm> {
            let tensors: Vec<Tensor> = keys
                .iter()
                .enumerate()
                .map(|(idx, key)| make_dummy_tensor(key, idx as u64))
                .collect();
            let tensor_groups = vec![GROUP_PINNED_SHARED; tensors.len()];
            let groups = if tensors.is_empty() {
                BTreeMap::new()
            } else {
                BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: chunk_ref.length,
                    },
                )])
            };
            let hdr = Header::new_v2(
                vec![chunk_ref.clone()],
                None,
                vec![ComponentV2 {
                    component: Component {
                        name: "model".into(),
                        class: ClassRef::default(),
                        config: cfg.clone(),
                        tensors,
                        assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN4_LM.into(),
                    groups,
                    tensor_groups,
                }],
                Metadata::new(),
            )
            .unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let ck = Arc::new(store.checkpoint(&href).unwrap());
            let ws = CheckpointWeightStore::new();
            mount_cozytensors_llm_into_store_with_registry(&reg, &ws, "model", &ck, Some("model"), false)
        };

        let trunk = [
            "token_embd.weight",
            "blk.0.hc_attn_norm.weight",
            "blk.1.hc_attn_norm.weight",
            "blk.2.hc_attn_norm.weight",
            "blk.3.hc_attn_norm.weight",
            "output_hc_norm.weight",
            "output.weight",
        ];

        // 1. PLE table present without `ple` in config -> refused loudly.
        let err = mount(
            &base_cfg,
            &[&trunk[..], &["per_layer_token_embd.weight"]].concat(),
        )
        .err()
        .expect("must refuse undeclared PLE table")
        .to_string();
        assert!(err.contains("per-layer embedding") && err.contains("ple"), "{err}");

        // 2. PLE block weight on blk.1 when config declares only `ple.layers = [2]` -> refused loudly.
        let mut wrong_ple = base_cfg.clone();
        wrong_ple.insert(
            "ple".into(),
            json!({
                "layers": [2],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "embd_dim": 8,
                "conv_kernel": 4,
                "layer_multipliers": [1, 2, 3],
                "head_offsets": [0, 8, 16, 24],
                "head_vocab_sizes": [8, 8, 8, 8]
            }),
        );
        let err = mount(
            &wrong_ple,
            &[&trunk[..], &["per_layer_token_embd.weight", "blk.1.ple_key.weight"]].concat(),
        )
        .err()
        .expect("must refuse PLE block missing from ple.layers")
        .to_string();
        assert!(err.contains("blk.1") && err.contains("ple.layers"), "{err}");

        // 3. Indexer weight present without `qsa` in config -> refused loudly.
        let err = mount(
            &base_cfg,
            &[&trunk[..], &["blk.3.indexer.q_proj.weight"]].concat(),
        )
        .err()
        .expect("must refuse undeclared QSA indexer")
        .to_string();
        assert!(err.contains("indexer") && err.contains("qsa"), "{err}");

        // 4. Indexer weight on recurrent layer 0 -> refused loudly.
        let mut recurrent_qsa = base_cfg.clone();
        recurrent_qsa.insert(
            "qsa".into(),
            json!({
                "indexer_heads": 2,
                "indexer_dim": 8,
                "kpool": 4,
                "top_k_tokens": 512,
                "rotary_dim": 4
            }),
        );
        recurrent_qsa.insert("layer_is_recurrent".into(), json!([true, true, true, false]));
        let err = mount(
            &recurrent_qsa,
            &[&trunk[..], &["blk.0.indexer.q_proj.weight"]].concat(),
        )
        .err()
        .expect("must refuse QSA indexer on recurrent layer")
        .to_string();
        assert!(err.contains("blk.0") && err.contains("recurrent"), "{err}");

        // 5. Out-of-range block indexer (`blk.99.indexer.q_proj.weight`) and non-`blk.*`
        //    MTP indexer (`mtp.layers.0.self_attn.indexer.q_proj.weight`) are caught too (P2-10).
        let err = mount(
            &base_cfg,
            &[&trunk[..], &["blk.99.indexer.q_proj.weight"]].concat(),
        )
        .err()
        .expect("must refuse out-of-range block QSA indexer")
        .to_string();
        assert!(err.contains("99") && err.contains("qsa"), "{err}");

        let err = mount(
            &base_cfg,
            &[&trunk[..], &["mtp.layers.0.self_attn.indexer.q_proj.weight"]].concat(),
        )
        .err()
        .expect("must refuse mtp.layers.*.indexer.* when qsa is undeclared")
        .to_string();
        assert!(err.contains("mtp.layers.0.self_attn.indexer.q_proj.weight") && err.contains("qsa"), "{err}");
    }

    #[test]
    fn qwen3vl_and_qwen35_mount_sibling_mmproj_vision_component_without_inline_vision_config() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_ref = store
            .put_bytes(&vec![0u8; (16 * tensorfs::format::ALIGN) as usize])
            .unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");

        let mut reg = LlmArchRegistry::new();
        register_architectures(&mut reg);

        let mmproj_cfg: Config = json!({
            "general.architecture": "clip",
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.block_count": 6,
            "clip.vision.embedding_length": 64,
            "clip.vision.attention.head_count": 4,
            "clip.vision.feed_forward_length": 128,
            "clip.vision.projection_dim": 32,
            "clip.vision.patch_size": 16,
            "clip.vision.spatial_merge_size": 2,
            "clip.vision.image_mean": [0.5, 0.5, 0.5],
            "clip.vision.image_std": [0.5, 0.5, 0.5]
        })
        .as_object()
        .unwrap()
        .clone();

        let make_mm_tensor = |key: &str, shape: Vec<u64>, slot_idx: u64| {
            let length = Dtype::BF16.byte_len(&shape).unwrap();
            Tensor {
                key: key.to_owned(),
                dtype: Dtype::BF16,
                shape,
                body: Body::Data(Location {
                    chunk: 1,
                    offset: slot_idx * tensorfs::format::ALIGN,
                    length,
                }),
            }
        };

        let make_group = |n: usize, aligned_bytes: u64| {
            (
                BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes,
                    },
                )]),
                vec![GROUP_PINNED_SHARED; n],
            )
        };

        let chunk_ref_mm = store
            .put_bytes(&vec![1u8; (8 * tensorfs::format::ALIGN) as usize])
            .unwrap();

        let mount_with_sibling = |arch: &str, model_cfg: Config, mm_tensors: Vec<Tensor>| {
            let model_tensors = vec![
                make_dummy_tensor("token_embd.weight", 0),
                make_dummy_tensor("blk.0.attn_norm.weight", 1),
                make_dummy_tensor("blk.1.attn_norm.weight", 2),
                make_dummy_tensor("output.weight", 3),
            ];
            let (m_groups, m_tgroups) = make_group(model_tensors.len(), chunk_ref.length);
            let (v_groups, v_tgroups) = make_group(mm_tensors.len(), chunk_ref_mm.length);
            let hdr = Header::new_v2(
                vec![chunk_ref.clone(), chunk_ref_mm.clone()],
                None,
                vec![
                    ComponentV2 {
                        component: Component {
                            name: "model".into(),
                            class: ClassRef::default(),
                            config: model_cfg,
                            tensors: model_tensors,
                            assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                            config_file: None,
                        },
                        arch: arch.into(),
                        groups: m_groups,
                        tensor_groups: m_tgroups,
                    },
                    ComponentV2 {
                        component: Component {
                            name: "mmproj".into(),
                            class: ClassRef::default(),
                            config: mmproj_cfg.clone(),
                            tensors: mm_tensors,
                            assets: BTreeMap::new(),
                            config_file: None,
                        },
                        arch: tensorfs::format::COZY_ARCH_QWEN3_VL_VISION.into(),
                        groups: v_groups,
                        tensor_groups: v_tgroups,
                    },
                ],
                Metadata::new(),
            )
            .unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let ck = Arc::new(store.checkpoint(&href).unwrap());
            let ws = CheckpointWeightStore::new();
            mount_cozytensors_llm_into_store_with_registry(&reg, &ws, "model", &ck, Some("model"), false)
                .unwrap()
        };

        let mm_tensors = || {
            vec![
                make_mm_tensor("v.patch_embd.weight", vec![4, 4], 0),
                make_mm_tensor("v.position_embd.weight", vec![256, 4], 1),
                make_mm_tensor("v.deepstack.1.fc1.weight", vec![4, 4], 2),
                make_mm_tensor("v.deepstack.4.norm.weight", vec![16], 3),
            ]
        };

        // 1. Qwen3-VL without inline `vision_config` adopts sibling `mmproj` and computes `deepstack_layers`.
        let q3vl_cfg: Config = json!({
            "model_type": "qwen3_vl",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 64,
            "rope_scaling": { "mrope_section": [4, 2, 2] }
        })
        .as_object()
        .unwrap()
        .clone();
        let mounted_q3vl = mount_with_sibling(COZY_ARCH_QWEN3_VL_LM, q3vl_cfg.clone(), mm_tensors());
        assert!(mounted_q3vl.has_vision);
        let parsed_q3vl: Qwen3VlConfig = serde_json::from_value(mounted_q3vl.config_json).unwrap();
        let vis_q3vl = parsed_q3vl.vision.expect("Qwen3-VL must build vision config from sibling mmproj");
        assert_eq!(vis_q3vl.depth, 6);
        assert_eq!(vis_q3vl.hidden_size, 64);
        assert_eq!(vis_q3vl.out_hidden_size, 32);
        assert_eq!(vis_q3vl.num_position_embeddings, 256);
        assert_eq!(vis_q3vl.deepstack_visual_indexes, vec![1, 4]);
        assert_eq!(parsed_q3vl.deepstack_layers, 2);

        // 2. Qwen3-VL with inline `vision_config` keeps inline config precedence over sibling `mmproj`.
        let mut q3vl_inline = q3vl_cfg;
        q3vl_inline.insert(
            "vision_config".into(),
            json!({
                "depth": 12,
                "hidden_size": 128,
                "out_hidden_size": 32,
                "num_heads": 8,
                "intermediate_size": 256,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "deepstack_visual_indexes": [2]
            }),
        );
        let mounted_inline = mount_with_sibling(COZY_ARCH_QWEN3_VL_LM, q3vl_inline, mm_tensors());
        let parsed_inline: Qwen3VlConfig = serde_json::from_value(mounted_inline.config_json).unwrap();
        let vis_inline = parsed_inline.vision.expect("inline vision_config preserved");
        assert_eq!(vis_inline.depth, 12);
        assert_eq!(vis_inline.hidden_size, 128);
        assert_eq!(parsed_inline.deepstack_layers, 1);

        // 3. Qwen3.5 without inline `vision_config` adopts sibling `mmproj`.
        let q35_cfg: Config = json!({
            "model_type": "qwen3_5",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "rope_scaling": { "mrope_section": [2, 1, 1, 0] },
            "intermediate_size": 64,
            "full_attention_interval": 2,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8
        })
        .as_object()
        .unwrap()
        .clone();
        let mounted_q35 = mount_with_sibling(COZY_ARCH_QWEN3_5_LM, q35_cfg, mm_tensors());
        assert!(mounted_q35.has_vision);
        let parsed_q35: Qwen35Config = serde_json::from_value(mounted_q35.config_json).unwrap();
        let vis_q35 = parsed_q35.vision.expect("Qwen3.5 must build vision config from sibling mmproj");
        assert_eq!(vis_q35.depth, 6);
        assert_eq!(vis_q35.hidden_size, 64);
        assert_eq!(vis_q35.out_hidden_size, 32);
        assert_eq!(vis_q35.deepstack_visual_indexes, vec![1, 4]);
    }

    #[test]
    fn mmproj_gguf_clip_use_gelu_true_sets_tanh_gelu_not_gelu_erf() {
        // cr-672 [P1-2]: GGUF `mmproj` sets `clip.use_gelu = true` for tanh `FFN_GELU`
        // (`gelu_pytorch_tanh`), NOT `gelu_erf`.
        let store = CheckpointWeightStore::new();
        store
            .insert_f32("model", "v.position_embd.weight", [16, 16], &vec![0.0; 256])
            .unwrap();
        let raw = json!({
            "clip.use_gelu": true,
            "clip.vision.block_count": 1,
            "clip.vision.embedding_length": 16,
            "clip.vision.projection_dim": 16,
            "clip.vision.attention.head_count": 2,
            "clip.vision.feed_forward_length": 32,
            "clip.vision.patch_size": 16,
            "clip.vision.spatial_merge_size": 2,
        });
        let vcfg = build_qwen3vl_vision_config_from_mmproj_json(&store, "model", &raw, 16)
            .expect("build mmproj vision config");
        assert!(
            !vcfg.use_gelu_erf,
            "clip.use_gelu=true must set use_gelu_erf=false (tanh GELU)"
        );
    }
}
