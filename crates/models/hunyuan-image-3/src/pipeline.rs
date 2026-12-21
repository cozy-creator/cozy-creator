//! End-to-end `Hunyuan-Image-3` 3-stage pipeline (`think` -> `pick_size` -> `paint` + optional
//! Pass-2 hires refinement) on `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`.
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - Single-source manifest derived directly from `Net::record*` forwards (`5,158` Distil / `5,150`
//!   Base keys, 7 pinned groups, 2,048 individual streamed expert groups).
//! - Backend-agnostic `HunyuanWeightSource` supporting live TensorFS checkpoints (refusing
//!   unsupported encoded weights loudly), deterministic synthetic weights, full LoRA + DoRA
//!   (`dora_magnitude`, `#5357`), and row-sliced `model.wte.weight` reads (never pinning 1.09 GiB).
//! - Single-expert MoE streaming: at most ONE 72 MiB expert enters VRAM at a time.
//! - Uses `FlowMatchDiscreteSampler` (with `FlowMatchDiscreteScheduler` compat alias).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use strassen::adapter::{LoraDelta, LoraSet};
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, WeightMeta, WeightResolver, compile_plan_for,
    decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, OpKind, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding,
};
use strassen::models::BlockGroupKind;
use strassen::noise::Noise;
use strassen::tensor::DimVec;
use strassen::tokenizer::Tokenizer;
use strassen::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use strassen::yield_gate::StepYieldGate;
use strassen::{DType, Error, QuantLane, Result};
use strassen_components::hires::{
    compute_tile_ranges, hiflow_anchor_weight, hiflow_guide_velocity_host_f32,
    inverse_rational_shift_schedule, raised_cosine_tile_weight_1d,
};
use strassen_media::{RoundingMode, resize_lanczos3_rgb8, rgb8_to_nchw_neg1_1};
use tensorfs::format::{Body, Dtype as CozyDtype, Location};
use tensorfs::store::Checkpoint;

use crate::config::{
    HUNYUAN_FLOW_SHIFT, HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE, HUNYUAN_THINK_TOP_K,
    HUNYUAN_THINK_TOP_P, HunyuanImage3Config, ResolutionGroup, UNUSED_VISION_HEAD_KEYS,
};
use crate::moe_transformer::{
    AttnSegment, HunyuanKvCache, MOE_TOKEN_CHUNK, RopeImageSlice, RopeTablesF32, RoutingStats,
    build_2d_rope_table_f32, build_2d_rope_table_scaled_f32, build_attn_segments,
    record_hunyuan_expert_graph, record_hunyuan_layer_dense_graph, record_hunyuan_lm_head_graph,
    route_moe_topk_f32,
};
use crate::siglip2::{
    Siglip2PreprocessedImage, preprocess_siglip2_image, record_siglip2_vision_graph,
    resize_chw_bilinear_antialias, resize_siglip2_pos_embed,
};
use crate::unet_proj::{
    TIMESTEP_FREQ_DIM, TIMESTEP_MAX_PERIOD, one_f32_bytes, record_final_layer_graph,
    record_image_heads_manifest_graph, record_patch_embed_graph, record_timestep_embedder_graph,
    sinusoidal_timestep_embedding, transpose_bchw_to_blc_bytes, transpose_blc_to_bchw_bytes,
};
use crate::vae::{
    HUNYUAN_VAE_TILE_LATENT, HUNYUAN_VAE_TILE_OVERLAP_LATENT, decode_vae_tiled_f32_with,
    encode_vae_tiled_f32_with, finalize_vae_encoder_posterior_f32,
    record_hunyuan_vae_decoder_post_graph, record_hunyuan_vae_decoder_pre_graph,
    record_hunyuan_vae_encoder_post_graph, record_hunyuan_vae_encoder_pre_graph,
    single_head_sdpa_bcs_bytes, unscale_vae_latents_f32,
};

/// Minimum supported output area in binary megapixels (`0.25 MP`).
pub const HUNYUAN_MIN_MEGAPIXELS: f64 = 0.25;

/// Maximum supported output area in binary megapixels (`16.0 MP`, via tiled MultiDiffusion Pass 2
/// and tiled 3D VAE encode/decode).
pub const HUNYUAN_MAX_MEGAPIXELS: f64 = 16.0;

/// Threshold above which 2-stage Pass-2 high-resolution refinement activates (`> 1.25 MP`).
pub const HUNYUAN_HIRES_THRESHOLD_MP: f64 = 1.25;

/// Threshold above which Pass-2 switches from Full-Frame anchored 2D NTK-by-parts RoPE (`<= 2.25 MP`)
/// to `2×2` Tiled MultiDiffusion with prefix KV-cache reuse (`> 2.25 MP`).
pub const HUNYUAN_TILED_THRESHOLD_MP: f64 = 2.25;

/// Latent tile side length for 4 MP Tiled MultiDiffusion (`72` latents -> `2×2` tiles on `128×128`).
pub const HUNYUAN_HIRES_TILE_LATENT: usize = 72;

/// Latent tile overlap for 4 MP Tiled MultiDiffusion (`16` latents = `256 px`).
pub const HUNYUAN_HIRES_TILE_OVERLAP_LATENT: usize = 16;

/// Default Pass-2 refinement steps for Distil (`use_meanflow = true`).
pub const HUNYUAN_HIRES_DISTIL_STEPS: usize = 4;

/// Default Pass-2 refinement steps for Base Instruct (`use_meanflow = false`).
pub const HUNYUAN_HIRES_INSTRUCT_STEPS: usize = 10;

/// Pass-2 starting noise level `t_start` for Distil (`use_meanflow = true`).
pub const HUNYUAN_HIRES_DISTIL_T_START: f64 = 0.45;

/// Pass-2 starting noise level `t_start` for Base Instruct (`use_meanflow = false`).
pub const HUNYUAN_HIRES_INSTRUCT_T_START: f64 = 0.40;

/// HiFlow-Lite initial low-frequency anchor weight for 2 MP Full-Frame Pass 2.
pub const HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0: f64 = 0.30;

/// HiFlow-Lite initial low-frequency anchor weight for 4 MP Tiled MultiDiffusion Pass 2.
pub const HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0: f64 = 0.40;

/// HiFlow-Lite cosine decay endpoint `t_end` where anchor weight reaches `0.0`.
pub const HUNYUAN_HIRES_HIFLOW_T_END: f64 = 0.12;

/// Deterministic seed mixing offset for Pass-2 re-noising (independent of Pass-1 Gaussian draw).
const PASS2_SEED_SALT: u64 = 0x517C_C1B7_2722_0A95;

/// Maximum cached compiled plans retained before clearing to bound host metadata memory.
const MAX_CACHED_PLANS: usize = 256;

// ============================================================================
// Single-Source Manifest Derivation from `strassen::author::Net` Recordings
// ============================================================================

struct ManifestProbeResolver;

impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }

    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

fn collect_graph_weight_shapes(
    graph: &OpGraph,
    keys: &mut Vec<String>,
    shapes: &mut BTreeMap<String, Vec<usize>>,
    seen: &mut BTreeSet<String>,
) {
    let mut record = |key: &str, shape: Vec<usize>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                record(&weight.key, vec![*out_features, *in_features]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features]);
                }
            }
            OpKind::RmsNorm { weight: Some(w), .. } => {
                if let Some(in_id) = node.inputs.first()
                    && let Some(desc) = graph.value_desc(*in_id)
                    && let Some(&dim) = desc.shape.last()
                {
                    record(&w.key, vec![dim]);
                }
            }
            OpKind::LayerNorm { weight, bias, .. } => {
                if let Some(in_id) = node.inputs.first()
                    && let Some(desc) = graph.value_desc(*in_id)
                    && let Some(&dim) = desc.shape.last()
                {
                    if let Some(w) = weight {
                        record(&w.key, vec![dim]);
                    }
                    if let Some(b) = bias {
                        record(&b.key, vec![dim]);
                    }
                }
            }
            OpKind::GroupNorm { weight, bias, .. } => {
                if let Some(in_id) = node.inputs.first()
                    && let Some(desc) = graph.value_desc(*in_id)
                    && desc.shape.len() >= 2
                {
                    let ch = desc.shape[1];
                    if let Some(w) = weight {
                        record(&w.key, vec![ch]);
                    }
                    if let Some(b) = bias {
                        record(&b.key, vec![ch]);
                    }
                }
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            } => {
                record(
                    &weight.key,
                    vec![*out_channels, in_channels / (*groups).max(1), kernel[0], kernel[1]],
                );
                if let Some(b) = bias {
                    record(&b.key, vec![*out_channels]);
                }
            }
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            } => {
                record(
                    &weight.key,
                    vec![
                        *out_channels,
                        in_channels / (*groups).max(1),
                        kernel[0],
                        kernel[1],
                        kernel[2],
                    ],
                );
                if let Some(b) = bias {
                    record(&b.key, vec![*out_channels]);
                }
            }
            _ => {}
        }
    }
}

fn is_quantizable_key(key: &str) -> bool {
    key.ends_with(".qkv_proj.weight")
        || key.ends_with(".o_proj.weight")
        || key.ends_with(".gate_and_up_proj.weight")
        || key.ends_with(".down_proj.weight")
        || key == "lm_head.weight"
}

fn lora_target_for_key(key: &str) -> Option<String> {
    if key.ends_with(".self_attn.qkv_proj.weight") || key.ends_with(".self_attn.o_proj.weight") {
        key.strip_suffix(".weight").map(str::to_owned)
    } else {
        None
    }
}

fn push_manifest_group(
    manifest: &mut WeightManifest,
    group_name: &str,
    kind: BlockGroupKind,
    stage_only: bool,
    keys: &[String],
    shapes: &BTreeMap<String, Vec<usize>>,
) {
    let mut group_bytes: u64 = 0;
    for key in keys {
        let shape_vec = &shapes[key];
        let numel: u64 = shape_vec.iter().fold(1u64, |a, &d| a.saturating_mul(d as u64));
        let logical_bytes = numel.saturating_mul(2);
        group_bytes = group_bytes.saturating_add(logical_bytes);
        manifest.weights.push(ExpectedWeight {
            key: key.clone(),
            shape: DimVec::from_slice(shape_vec).expect("valid Hunyuan tensor rank <= 6"),
            dtype: DType::Bf16,
            quantizable: is_quantizable_key(key),
            optional: false,
            group: group_name.to_owned(),
            sub_phase: None,
            logical_bytes,
            lora_target: lora_target_for_key(key),
            lane: QuantLane::Bf16,
        });
    }
    manifest.groups.push(BlockGroupManifest {
        name: group_name.to_owned(),
        kind,
        weights: keys.to_vec(),
        sub_phases: Vec::new(),
        logical_bytes: group_bytes,
        aligned_bytes: group_bytes,
        stage_only,
    });
}

/// Derive the complete single-source-of-truth [`WeightManifest`] directly from
/// `strassen::author::Net` recordings (`5,158` Distil / `5,150` Base active keys,
/// 7 `PinnedShared` groups + `32 × 64 = 2,048` individual `StreamedBlock` expert groups).
pub fn derive_manifest_from_author_forwards(cfg: &HunyuanImage3Config) -> WeightManifest {
    let mut manifest = WeightManifest::default();
    let probe = ManifestProbeResolver;

    // 1. `hunyuan_wte` (stage-scoped host-sliced embedding table).
    {
        let key = "model.wte.weight".to_owned();
        let mut shapes = BTreeMap::new();
        shapes.insert(key.clone(), vec![cfg.vocab_size, cfg.hidden_size]);
        push_manifest_group(
            &mut manifest,
            "hunyuan_wte",
            BlockGroupKind::PinnedShared,
            true,
            &[key],
            &shapes,
        );
    }

    // 2. `hunyuan_decoder_dense` (32 layers × 9 dense keys + `model.ln_f.weight` = 289 keys).
    {
        let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
        for l in 0..cfg.num_hidden_layers {
            let g = record_hunyuan_layer_dense_graph(l, 1, 1, 0, &[], cfg, DType::Bf16, &probe)
                .expect("record dense layer for manifest");
            collect_graph_weight_shapes(&g, &mut keys, &mut shapes, &mut seen);
        }
        let lm_g = record_hunyuan_lm_head_graph(1, cfg, DType::Bf16, &probe)
            .expect("record lm_head for manifest");
        let (mut lm_keys, mut lm_shapes, mut lm_seen) =
            (Vec::new(), BTreeMap::new(), BTreeSet::new());
        collect_graph_weight_shapes(&lm_g, &mut lm_keys, &mut lm_shapes, &mut lm_seen);
        if let Some(ln_f_shape) = lm_shapes.get("model.ln_f.weight") {
            let ln_f_key = "model.ln_f.weight".to_owned();
            if seen.insert(ln_f_key.clone()) {
                keys.push(ln_f_key.clone());
                shapes.insert(ln_f_key, ln_f_shape.clone());
            }
        }
        push_manifest_group(
            &mut manifest,
            "hunyuan_decoder_dense",
            BlockGroupKind::PinnedShared,
            false,
            &keys,
            &shapes,
        );

        // 3. `hunyuan_lm_head` (stage-scoped `lm_head.weight`).
        let head_key = "lm_head.weight".to_owned();
        if let Some(head_shape) = lm_shapes.get(&head_key) {
            let mut h_shapes = BTreeMap::new();
            h_shapes.insert(head_key.clone(), head_shape.clone());
            push_manifest_group(
                &mut manifest,
                "hunyuan_lm_head",
                BlockGroupKind::PinnedShared,
                true,
                &[head_key],
                &h_shapes,
            );
        }
    }

    // 4. `hunyuan_l{l}_e{e}` (`num_hidden_layers × num_experts` individual streamed expert groups).
    for l in 0..cfg.num_hidden_layers {
        for e in 0..cfg.num_experts {
            let g = record_hunyuan_expert_graph(l, e, 1, cfg, DType::Bf16, &probe)
                .expect("record expert for manifest");
            let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
            collect_graph_weight_shapes(&g, &mut keys, &mut shapes, &mut seen);
            push_manifest_group(
                &mut manifest,
                &format!("hunyuan_l{l}_e{e}"),
                BlockGroupKind::StreamedBlock,
                false,
                &keys,
                &shapes,
            );
        }
    }

    // 5. `hunyuan_image_heads` (50 Distil / 42 Base keys).
    {
        let g = record_image_heads_manifest_graph(cfg, DType::Bf16, &probe)
            .expect("record image heads for manifest");
        let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
        collect_graph_weight_shapes(&g, &mut keys, &mut shapes, &mut seen);
        push_manifest_group(
            &mut manifest,
            "hunyuan_image_heads",
            BlockGroupKind::PinnedShared,
            false,
            &keys,
            &shapes,
        );
    }

    // 6. `hunyuan_vision_tower` (SigLIP2 + LightProjector + explicit `position_embedding.weight` = 441 keys).
    {
        let g = record_siglip2_vision_graph(&cfg.vit, &cfg.vit_aligner, 1, 1, DType::Bf16, &probe)
            .expect("record siglip2 for manifest");
        let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
        collect_graph_weight_shapes(&g, &mut keys, &mut shapes, &mut seen);
        let pos_key = "vision_model.embeddings.position_embedding.weight".to_owned();
        if seen.insert(pos_key.clone()) {
            keys.push(pos_key.clone());
            shapes.insert(pos_key, vec![cfg.vit.num_patches, cfg.vit.hidden_size]);
        }
        push_manifest_group(
            &mut manifest,
            "hunyuan_vision_tower",
            BlockGroupKind::PinnedShared,
            true,
            &keys,
            &shapes,
        );
    }

    // 7. `hunyuan_vae_encoder` (120 keys).
    {
        let sp = cfg.vae.ffactor_spatial;
        let pre = record_hunyuan_vae_encoder_pre_graph(&cfg.vae, 1, sp, sp, DType::Bf16, &probe)
            .expect("record vae encoder pre for manifest");
        let post = record_hunyuan_vae_encoder_post_graph(&cfg.vae, 1, 1, 1, 1, DType::Bf16, &probe)
            .expect("record vae encoder post for manifest");
        let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
        collect_graph_weight_shapes(&pre, &mut keys, &mut shapes, &mut seen);
        collect_graph_weight_shapes(&post, &mut keys, &mut shapes, &mut seen);
        push_manifest_group(
            &mut manifest,
            "hunyuan_vae_encoder",
            BlockGroupKind::PinnedShared,
            true,
            &keys,
            &shapes,
        );
    }

    // 8. `hunyuan_vae_decoder` (160 keys).
    {
        let pre = record_hunyuan_vae_decoder_pre_graph(&cfg.vae, 1, 1, 1, DType::Bf16, &probe)
            .expect("record vae decoder pre for manifest");
        let post = record_hunyuan_vae_decoder_post_graph(&cfg.vae, 1, 1, 1, DType::Bf16, &probe)
            .expect("record vae decoder post for manifest");
        let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
        collect_graph_weight_shapes(&pre, &mut keys, &mut shapes, &mut seen);
        collect_graph_weight_shapes(&post, &mut keys, &mut shapes, &mut seen);
        push_manifest_group(
            &mut manifest,
            "hunyuan_vae_decoder",
            BlockGroupKind::PinnedShared,
            true,
            &keys,
            &shapes,
        );
    }

    manifest
}

// ============================================================================
// Backend-Agnostic `HunyuanWeightSource` (Checkpoint + Memory + Full LoRA/DoRA)
// ============================================================================

fn dtype_to_encoding(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::F32 => Ok(WeightEncoding::F32),
        other => Err(Error::Unsupported(format!(
            "Hunyuan-Image-3 strassen::author requires dense float activation dtype, got {other}"
        ))),
    }
}

fn convert_cozy_bytes(
    raw: &[u8],
    src: &CozyDtype,
    dst: DType,
    key: &str,
) -> std::result::Result<Vec<u8>, ExecError> {
    let src_dt = match src {
        CozyDtype::F32 => DType::F32,
        CozyDtype::F16 => DType::Fp16,
        CozyDtype::BF16 => DType::Bf16,
        other => {
            return Err(ExecError::Backend {
                context: key.to_owned(),
                detail: format!("unsupported checkpoint weight dtype {other:?}"),
            });
        }
    };
    if src_dt == dst {
        return Ok(raw.to_vec());
    }
    let vals = decode_f32_slice(raw, src_dt).map_err(|e| ExecError::Backend {
        context: format!("decode {key}"),
        detail: e.to_string(),
    })?;
    encode_f32_slice(&vals, dst).map_err(|e| ExecError::Backend {
        context: format!("encode {key}"),
        detail: e.to_string(),
    })
}

/// Apply standard LoRA and full DoRA (preserving `dora_magnitude` row magnitudes, `#5357`)
/// deltas in FP32 directly onto a dense `[out_features, in_features]` weight buffer.
pub(crate) fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "hunyuan lora decode".into(),
        detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("hunyuan lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            if mag.len() != out_f {
                return Err(ExecError::Backend {
                    context: format!("hunyuan dora({})", d.target_module),
                    detail: format!("dora_magnitude len {} != out_features {out_f}", mag.len()),
                });
            }
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 = (0..rank)
                        .map(|r| d.up[o * rank + r] * d.down[r * in_f + i])
                        .sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f {
                    w[row + i] += d.strength * (v_row[i] * inv - w[row + i]);
                }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 {
                        continue;
                    }
                    for i in 0..in_f {
                        w[row + i] += u * d.down[r * in_f + i];
                    }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "hunyuan lora encode".into(),
        detail: e.to_string(),
    })
}

enum HunyuanBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, CozyDtype, Location)>,
    },
    Memory(BTreeMap<String, Vec<u8>>),
}

/// Backend-agnostic weight source for `Hunyuan-Image-3` (`Checkpoint` or synthetic `Memory`),
/// supporting full LoRA/DoRA and zero-VRAM row-sliced `model.wte.weight` lookups.
pub struct HunyuanWeightSource {
    base: HunyuanBaseStore,
    target_dtype: DType,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl HunyuanWeightSource {
    /// Build a live checkpoint weight source + `MemoryWeightResolver`, refusing encoded
    /// quantized tensors loudly (`#5355`).
    pub fn from_checkpoint(
        checkpoint: Arc<Checkpoint>,
        component: &str,
        target_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Result<(HunyuanImage3Config, MemoryWeightResolver, Arc<Self>)> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| Error::Config(e.to_string()))?;
        let cfg = HunyuanImage3Config::from_component(comp)?;
        let encoding = dtype_to_encoding(target_dtype)?;
        let unused: BTreeSet<&str> = UNUSED_VISION_HEAD_KEYS.iter().copied().collect();

        let mut resolver = MemoryWeightResolver::new();
        let mut key_map = BTreeMap::new();
        for t in &comp.tensors {
            if unused.contains(t.key.as_str()) {
                continue;
            }
            let loc = match &t.body {
                Body::Data(loc) => loc.clone(),
                Body::Encoded { .. } => {
                    return Err(Error::Unsupported(format!(
                        "Hunyuan-Image-3 checkpoint tensor `{}` uses encoded quantized storage which is not supported by the dense strassen::author path",
                        t.key
                    )));
                }
            };
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            resolver
                .insert_shaped("model", t.key.clone(), shape, encoding)
                .map_err(|e| Error::Config(e.to_string()))?;
            key_map.insert(t.key.clone(), (t.key.clone(), t.dtype.clone(), loc));
        }
        let source = Arc::new(Self {
            base: HunyuanBaseStore::Checkpoint {
                checkpoint,
                component: component.to_owned(),
                key_map,
            },
            target_dtype,
            loras,
        });
        Ok((cfg, resolver, source))
    }

    /// Build a deterministic synthetic (plus optional host-bytes overrides) weight source.
    pub fn from_memory(
        map: BTreeMap<String, Vec<u8>>,
        target_dtype: DType,
        loras: Arc<RwLock<Arc<LoraSet>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            base: HunyuanBaseStore::Memory(map),
            target_dtype,
            loras,
        })
    }

    /// Read ONLY the requested rows of `model.wte.weight` (`[vocab_size, hidden_size]`) into
    /// dense `[ids.len(), hidden_size]` `target_dtype` bytes (never pins 1.09 GiB in VRAM!).
    pub fn read_embedding_rows(
        &self,
        ids: &[u32],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Vec<u8>> {
        let dst_elem = self.target_dtype.byte_size();
        let dst_row_bytes = hidden_size * dst_elem;
        let mut out = vec![0u8; ids.len() * dst_row_bytes];
        if ids.is_empty() {
            return Ok(out);
        }
        for &id in ids {
            if (id as usize) >= vocab_size {
                return Err(Error::Config(format!(
                    "embed_tokens id {id} out of range for vocab_size={vocab_size}"
                )));
            }
        }
        match &self.base {
            HunyuanBaseStore::Memory(map) => {
                let table = map.get("model.wte.weight").ok_or_else(|| {
                    Error::Config("missing model.wte.weight in memory weight store".into())
                })?;
                if table.len() < vocab_size * dst_row_bytes {
                    return Err(Error::Config(format!(
                        "model.wte.weight byte len {} < {} * {dst_row_bytes}",
                        table.len(),
                        vocab_size
                    )));
                }
                for (i, &id) in ids.iter().enumerate() {
                    let src_off = (id as usize) * dst_row_bytes;
                    let dst_off = i * dst_row_bytes;
                    out[dst_off..dst_off + dst_row_bytes]
                        .copy_from_slice(&table[src_off..src_off + dst_row_bytes]);
                }
                Ok(out)
            }
            HunyuanBaseStore::Checkpoint {
                checkpoint,
                key_map,
                ..
            } => {
                let (_, src_dt, loc) = key_map.get("model.wte.weight").ok_or_else(|| {
                    Error::Config("checkpoint missing model.wte.weight".into())
                })?;
                let src_elem = match src_dt {
                    CozyDtype::F32 => 4usize,
                    CozyDtype::F16 | CozyDtype::BF16 => 2usize,
                    other => {
                        return Err(Error::Unsupported(format!(
                            "unsupported model.wte.weight dtype {other:?}"
                        )));
                    }
                };
                let src_row_bytes = hidden_size * src_elem;
                // Deduplicate unique token IDs before positioned pread.
                let mut unique_ids: Vec<u32> = ids.to_vec();
                unique_ids.sort_unstable();
                unique_ids.dedup();
                let locs: Vec<Location> = unique_ids
                    .iter()
                    .map(|&id| Location {
                        chunk: loc.chunk,
                        offset: loc.offset + (id as u64) * (src_row_bytes as u64),
                        length: src_row_bytes as u64,
                    })
                    .collect();
                let mut raw_bufs: Vec<Vec<u8>> =
                    vec![vec![0u8; src_row_bytes]; unique_ids.len()];
                {
                    let mut targets: Vec<(&Location, &mut [u8])> = locs
                        .iter()
                        .zip(raw_bufs.iter_mut())
                        .map(|(l, b)| (l, b.as_mut_slice()))
                        .collect();
                    checkpoint
                        .read_targets_host(&mut targets)
                        .map_err(|e| Error::Config(format!("read wte rows: {e}")))?;
                }
                let mut converted: HashMap<u32, Vec<u8>> =
                    HashMap::with_capacity(unique_ids.len());
                for (id, raw) in unique_ids.into_iter().zip(raw_bufs) {
                    let row = convert_cozy_bytes(&raw, src_dt, self.target_dtype, "model.wte.weight")
                        .map_err(|e| Error::Config(e.to_string()))?;
                    converted.insert(id, row);
                }
                for (i, &id) in ids.iter().enumerate() {
                    let dst_off = i * dst_row_bytes;
                    out[dst_off..dst_off + dst_row_bytes].copy_from_slice(&converted[&id]);
                }
                Ok(out)
            }
        }
    }

    /// Read a small host-side weight tensor decoded as FP32 (e.g., SigLIP2 `position_embedding.weight`).
    pub fn read_weight_f32(&self, key: &str) -> Result<Vec<f32>> {
        let bytes = self
            .load_weight_bytes("model", key)
            .map_err(|e| Error::Config(e.to_string()))?;
        decode_f32_slice(&bytes, self.target_dtype).map_err(|e| Error::Config(e.to_string()))
    }
}

impl WeightByteSource for HunyuanWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            HunyuanBaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let (phys, src_dt, _) =
                    key_map.get(key).ok_or_else(|| ExecError::MissingWeight {
                        slot: slot.to_owned(),
                        key: key.to_owned(),
                    })?;
                let raw = checkpoint
                    .read(component, phys)
                    .map_err(|e| ExecError::Backend {
                        context: format!("checkpoint.read({component}/{phys})"),
                        detail: e.to_string(),
                    })?;
                convert_cozy_bytes(&raw, src_dt, self.target_dtype, phys)?
            }
            HunyuanBaseStore::Memory(map) => {
                map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?
            }
        };

        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(base_bytes);
        };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() {
            return Ok(base_bytes);
        }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() {
            return Ok(base_bytes);
        }
        apply_lora_deltas_bytes(&base_bytes, self.target_dtype, &deltas)
    }
}

/// Populate deterministic synthetic weights for every manifest entry of `cfg`, applying any
/// caller-provided raw byte `overrides` verbatim.
pub fn populate_synthetic_hunyuan_weights(
    cfg: &HunyuanImage3Config,
    dtype: DType,
    seed: u64,
    overrides: Option<&BTreeMap<String, Vec<u8>>>,
) -> Result<(MemoryWeightResolver, BTreeMap<String, Vec<u8>>)> {
    let manifest = derive_manifest_from_author_forwards(cfg);
    let encoding = dtype_to_encoding(dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    let mut map = BTreeMap::new();
    let mut rng = SeededRng::new(seed);

    for w in &manifest.weights {
        let shape: Vec<usize> = w.shape.as_ref().to_vec();
        resolver
            .insert_shaped("model", w.key.clone(), shape.clone(), encoding)
            .map_err(|e| Error::Config(e.to_string()))?;
        if let Some(ov) = overrides.and_then(|m| m.get(&w.key)) {
            map.insert(w.key.clone(), ov.clone());
            continue;
        }
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = if w.key.ends_with(".bias") {
            vec![0.0_f32; numel]
        } else if shape.len() == 1 {
            // 1D norm weights default to 1.0 so activations stay well-scaled.
            vec![1.0_f32; numel]
        } else {
            let scale = 0.04_f32;
            (0..numel)
                .map(|_| ((rng.next_f64() as f32) * 2.0 - 1.0) * scale)
                .collect()
        };
        let bytes = encode_f32_slice(&vals, dtype).map_err(|e| Error::Config(e.to_string()))?;
        map.insert(w.key.clone(), bytes);
    }
    Ok((resolver, map))
}

// ============================================================================
// Pure Canvas, Tile Blending, Prompt, Sampler & Token Sampling Utilities
// ============================================================================

/// Compute Pass-2 high-resolution `(width, height)` preserving Pass-1 `(base_w, base_h)` aspect
/// ratio at `target_mp * 1_048_576` binary megapixels (`0.25..=16.0`), aligned to `align` pixels
/// (16 px for HunyuanImage 3.0's 16× DCAE VAE).
pub fn compute_hires_canvas_size(
    base_w: usize,
    base_h: usize,
    target_mp: f64,
    align: usize,
) -> (usize, usize) {
    let mp = if target_mp.is_finite() {
        target_mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS)
    } else {
        1.0
    };
    let step = align.max(1);
    let area = mp * 1_048_576.0;
    let aspect = (base_w.max(1) as f64) / (base_h.max(1) as f64);
    let raw_h = (area / aspect).sqrt();
    let raw_w = raw_h * aspect;
    let snap = |v: f64| -> usize { ((v / (step as f64)).round().max(1.0) as usize) * step };
    (snap(raw_w), snap(raw_h))
}

/// Extract a `[channels, y1 - y0, x1 - x0]` CHW spatial tile from a `[channels, h, w]` host buffer.
#[allow(clippy::too_many_arguments)]
pub fn extract_chw_tile(
    src: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<f32> {
    let th = y1 - y0;
    let tw = x1 - x0;
    let mut out = vec![0.0_f32; channels * th * tw];
    for c in 0..channels {
        let src_plane = c * h;
        let dst_plane = c * th;
        for ty in 0..th {
            let src_row = (src_plane + (y0 + ty)) * w + x0;
            let dst_row = (dst_plane + ty) * tw;
            out[dst_row..dst_row + tw].copy_from_slice(&src[src_row..src_row + tw]);
        }
    }
    out
}

/// Accumulate a raised-cosine-weighted `[channels, th, tw]` tile velocity prediction into full
/// `[channels, h, w]` FP64 accumulator `v_acc` and `[h, w]` weight sum `w_acc`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_tiled_velocity_f64(
    v_acc: &mut [f64],
    w_acc: &mut [f64],
    v_tile: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    y0: usize,
    x0: usize,
    th: usize,
    tw: usize,
    wy: &[f32],
    wx: &[f32],
) {
    let hw = h * w;
    let thw = th * tw;
    for (ty, &wy_val) in wy.iter().enumerate().take(th) {
        let gy = y0 + ty;
        let wy_f = f64::from(wy_val);
        for (tx, &wx_val) in wx.iter().enumerate().take(tw) {
            let gx = x0 + tx;
            let wt = wy_f * f64::from(wx_val);
            let dst_p = gy * w + gx;
            let src_p = ty * tw + tx;
            w_acc[dst_p] += wt;
            for c in 0..channels {
                v_acc[c * hw + dst_p] += f64::from(v_tile[c * thw + src_p]) * wt;
            }
        }
    }
}

/// Convert decoded `[3, H, W]` FP32 tensor in `[-1, 1]` to packed RGB8 `[H, W, 3]`.
fn decoded_chw_to_rgb8(dec_f32: &[f32], width: usize, height: usize) -> Vec<u8> {
    let hw = height * width;
    let mut rgb = vec![0u8; hw * 3];
    for y in 0..height {
        for x in 0..width {
            let p = y * width + x;
            let dst = p * 3;
            for c in 0..3 {
                let v = (dec_f32[c * hw + p] * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[dst + c] = (v * 255.0).round() as u8;
            }
        }
    }
    rgb
}

/// Tencent's unified English system prompt (`system_prompt.py::unified_system_prompt_en`).
pub const UNIFIED_SYSTEM_PROMPT_EN: &str = "\
You are an advanced multimodal model whose core mission is to analyze user intent and generate high-quality text and images.

#### Four Core Capabilities
1.  **Text-to-Text (T2T):** Generate coherent text responses from text prompts.
2.  **Text-to-Image (T2I):** Generate high-quality images from text prompts.
3.  **Text & Image to Text (TI2T):** Generate accurate text responses based on a combination of images and text.
4.  **Text & Image to Image (TI2I):** Generate modified images based on a reference image and editing instructions.

---
### Image Generation Protocol (for T2I & TI2I)
You will operate in one of two modes, determined by the user's starting tag:
#### **<recaption> Mode (Prompt Rewriting)**:
*   **Trigger:** Input begins with `<recaption>`.
*   **Task:** Immediately rewrite the user's text into a structured, objective, and detail-rich professional-grade prompt.
*   **Output:** Output only the rewritten prompt within `<recaption>` tags: `<recaption>Rewritten professional-grade prompt</recaption>`

#### **<think> Mode (Think + Rewrite)**:
*   **Trigger:** Input begins with `<think>`.
*   **Task:** First, conduct a structured analysis of the request within `<think>` tags. Then, output the professional prompt, rewritten based on the analysis, within `<recaption>` tags.
*   **Output:** Strictly adhere to the format: `<think>Analysis process</think><recaption>Rewritten prompt</recaption>`

---
### Execution Standards and Guidelines
#### **`<think>` Phase: Analysis Guidelines**
**For T2I (New Image Generation):**
Deconstruct the user's request into the following core visual components:
*   **Subject:** Key features of the main character/object, including appearance, pose, expression, and emotion.
*   **Composition:** Camera angle, lens type, and layout.
*   **Environment/Background:** The setting, time of day, weather, and background elements.
*   **Lighting:** Technical details such as light source type, direction, and quality.
*   **Color Palette:** The dominant hues and overall color scheme.
*   **Style/Quality:** The artistic style, clarity, depth of field, and other technical details.
*   **Text:** Identify any text to be rendered in the image, including its content, style, and position.
*   **Details:** Small elements that add narrative depth and realism.

**For TI2I (Image Editing):**
Adopt a task-diagnostic approach:
1.  **Diagnose Task:** Identify the edit type and analyze key requirements.
2.  **Prioritize Analysis:**
    *   **Adding:** Analyze the new element's position and appearance, ensuring seamless integration with the original image's lighting, shadows, and style.
    *   **Removing:** Identify the target for removal and determine how to logically fill the resulting space using surrounding textures and lighting.
    *   **Modifying:** Analyze what to change and what it should become, while emphasizing which elements must remain unchanged.
    *   **Style Transfer:** Deconstruct the target style into specific features (e.g., brushstrokes, color palette) and apply them to the original image.
    *   **Text Editing:** Ensure correct content and format. Consider the text's visual style (e.g., font, color, material) and how it adapts to the surface's perspective, curvature, and lighting.
    *   **Reference Editing:** Extract specific visual elements (e.g., appearance, posture, composition, lines, depth) from the reference image to generate an image that aligns with the text description while also incorporating the referenced content.
    *   **Inferential Editing:** Identify vague requests (e.g., \"make it more professional\") and translate them into concrete visual descriptions.

#### `<recaption>` Phase: Professional-Grade Prompt Generation Rules
**General Rewriting Principles (for T2I & TI2I):**
1.  **Structure & Logic:** Start with a global description. Use positional words (e.g., \"foreground\", \"background\") to define the layout.
2.  **Absolute Objectivity:** Avoid subjective terms. Convey aesthetics through precise descriptions of color, light, shadow, and materials.
3.  **Physical & Logical Consistency:** Ensure all descriptions adhere to the laws of physics and common sense.
4.  **Fidelity to User Intent:** Preserve the user's core concepts, subjects, and attributes. Text to be rendered in the image **must be enclosed in double quotes (\"\")**.
5.  **Camera & Resolution:** Translate camera parameters into descriptions of visual effects. Convert resolution information into natural language.

**T2I-Specific Guidelines:**
*   **Style Adherence & Inference:** Strictly follow the specified style. If none is given, infer the most appropriate style and detail it using professional terminology.
*   **Style Detailing:**
    *   **Photography/Realism:** Use professional photography terms to describe lighting, lens effects, and material textures.
    *   **Painting/Illustration:** Specify the art movement or medium's characteristics.
    *   **UI/Design:** Objectively describe the final product. Define layout, elements, and typography. Text content must be specific and unambiguous.

**TI2I-Specific Guidelines:**
*   **Preserve Unchanged Elements:** Emphasize elements that **remain unchanged**. Unless explicitly instructed, never alter a character's identity/appearance, the core background, camera angle, or overall style.
*   **Clear Editing Instructions:**
    *   **Replacement:** Use the logic \"**replace B with A**,\" and provide a detailed description of A.
    *   **Addition:** Clearly state what to add, where, and what it looks like.
*   **Unambiguous Referencing:** Avoid vague references (e.g., \"that person\"). Use specific descriptions of appearance.";

/// Special token IDs resolved from a `Hunyuan-Image-3` HuggingFace `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct HunyuanSpecialTokens {
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub boi_id: u32,
    pub eoi_id: u32,
    pub img_id: u32,
    pub cfg_id: u32,
    pub timestep_id: u32,
    pub timestep_r_id: u32,
    pub guidance_id: u32,
    pub joint_img_sep_id: u32,
    pub answer_id: u32,
    pub end_of_answer_id: u32,
    pub think_id: u32,
    pub end_of_think_id: u32,
    pub recaption_id: u32,
    pub end_of_recaption_id: u32,
    pub base_size_id: u32,
    pub ratio_token_ids: Vec<u32>,
}

impl HunyuanSpecialTokens {
    /// Resolve all Hunyuan-Image-3 special token IDs from `tokenizer`.
    pub fn from_tokenizer(tokenizer: &Tokenizer, base_size: usize, num_ratios: usize) -> Result<Self> {
        let req = |tok: &str| -> Result<u32> {
            tokenizer.token_to_id(tok).ok_or_else(|| {
                Error::Config(format!("Hunyuan-Image-3 tokenizer missing special token {tok:?}"))
            })
        };
        let bos_id = tokenizer
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|startoftext|>"))
            .unwrap_or(1);
        let eos_id = tokenizer
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(127_957);
        let pad_id = tokenizer
            .special_tokens()
            .pad
            .as_ref()
            .map(|(_, id)| *id)
            .unwrap_or(0);

        let size_tok = format!("<img_size_{base_size}>");
        let base_size_id = tokenizer
            .token_to_id(&size_tok)
            .or_else(|| tokenizer.token_to_id("<img_size_1024>"))
            .ok_or_else(|| {
                Error::Config(format!(
                    "Hunyuan-Image-3 tokenizer missing size token {size_tok:?}"
                ))
            })?;

        let mut ratio_token_ids = Vec::with_capacity(num_ratios);
        for i in 0..num_ratios {
            ratio_token_ids.push(req(&format!("<img_ratio_{i}>"))?);
        }

        Ok(Self {
            bos_id,
            eos_id,
            pad_id,
            boi_id: req("<boi>")?,
            eoi_id: req("<eoi>")?,
            img_id: req("<img>")?,
            cfg_id: req("<cfg>")?,
            timestep_id: req("<timestep>")?,
            timestep_r_id: req("<timestep_r>")?,
            guidance_id: req("<guidance>")?,
            joint_img_sep_id: req("<joint_img_sep>")?,
            answer_id: req("<answer>")?,
            end_of_answer_id: req("</answer>")?,
            think_id: req("<think>")?,
            end_of_think_id: req("</think>")?,
            recaption_id: req("<recaption>")?,
            end_of_recaption_id: req("</recaption>")?,
            base_size_id,
            ratio_token_ids,
        })
    }

    /// Map a generated ratio token ID back to its `0..ratio_token_ids.len()` index in `ResolutionGroup`.
    pub fn ratio_index_of(&self, token_id: u32) -> Option<usize> {
        self.ratio_token_ids.iter().position(|&id| id == token_id)
    }
}

/// Extract the rewritten prompt inside `<recaption>...</recaption>` (or `<recaption>...$`),
/// falling back to `fallback_prompt` if absent.
pub fn extract_recaption(cot: Option<&str>, fallback_prompt: &str) -> String {
    let Some(text) = cot else {
        return fallback_prompt.to_owned();
    };
    if let Some((_, rest)) = text.split_once("<recaption>") {
        let inner = rest
            .split_once("</recaption>")
            .map_or(rest, |(body, _)| body);
        let trimmed = inner.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    fallback_prompt.to_owned()
}

/// Deterministic `FlowMatchDiscreteSampler` (`shift = 3.0`, `reverse = true`, Euler solver,
/// with MeanFlow `timestep_r(step) = sigmas[step + 1] * 1000.0`).
#[derive(Debug, Clone)]
pub struct FlowMatchDiscreteSampler {
    pub num_train_timesteps: f32,
    pub shift: f64,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub timesteps_full: Vec<f32>,
}

/// Backward-compatible alias for [`FlowMatchDiscreteSampler`].
pub type FlowMatchDiscreteScheduler = FlowMatchDiscreteSampler;

impl FlowMatchDiscreteSampler {
    pub fn new(steps: usize, shift: f64) -> Self {
        let steps = steps.max(1);
        let num_train = 1000.0f32;
        let sigmas: Vec<f32> = strassen::diffusion::FlowMatch {
            grid: strassen::diffusion::FlowMatchGrid::Inclusive,
            shift: strassen::diffusion::FlowMatchShiftKind::Rational(shift),
            terminal: None,
            append_zero: false,
            precision: strassen::diffusion::FlowMatchPrecision::F64,
        }
        .sigmas(steps, 0)
        .into_iter()
        .map(|s| s as f32)
        .collect();
        let timesteps_full: Vec<f32> = sigmas.iter().map(|&s| s * num_train).collect();
        let timesteps = timesteps_full[..steps].to_vec();
        Self {
            num_train_timesteps: num_train,
            shift,
            sigmas,
            timesteps,
            timesteps_full,
        }
    }

    /// Construct a sampler from an explicit decreasing FP64 sigma schedule (e.g.
    /// [`inverse_rational_shift_schedule`] for Pass-2 hires refinement).
    pub fn from_sigmas(sigmas_f64: &[f64], shift: f64) -> Self {
        let num_train = 1000.0f32;
        let sigmas: Vec<f32> = sigmas_f64.iter().map(|&s| s as f32).collect();
        let timesteps_full: Vec<f32> = sigmas.iter().map(|&s| s * num_train).collect();
        let steps = sigmas.len().saturating_sub(1);
        let timesteps = timesteps_full[..steps].to_vec();
        Self {
            num_train_timesteps: num_train,
            shift,
            sigmas,
            timesteps,
            timesteps_full,
        }
    }

    #[inline]
    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    #[inline]
    pub fn timestep(&self, step_idx: usize) -> f32 {
        self.timesteps[step_idx]
    }

    /// MeanFlow next-step target timestep `r = sigmas[step_idx + 1] * 1000.0`.
    #[inline]
    pub fn timestep_r(&self, step_idx: usize) -> f32 {
        self.timesteps_full[step_idx + 1]
    }

    /// Euler step delta `dt = sigmas[step_idx + 1] - sigmas[step_idx]` (negative).
    #[inline]
    pub fn dt(&self, step_idx: usize) -> f32 {
        self.sigmas[step_idx + 1] - self.sigmas[step_idx]
    }
}

/// Deterministic stage-transition logits processor (exact port of
/// `HunyuanImage3ForCausalMM._StageTransitionLogitsProcessor`).
#[derive(Debug, Clone)]
pub struct StageTransitionProcessor {
    transitions: HashMap<u32, Vec<u32>>,
    pending: VecDeque<u32>,
    completed: HashSet<u32>,
}

impl StageTransitionProcessor {
    pub fn new(stage_transitions: Vec<(u32, Vec<u32>)>) -> Self {
        let transitions = stage_transitions.into_iter().collect();
        Self {
            transitions,
            pending: VecDeque::new(),
            completed: HashSet::new(),
        }
    }

    /// Mutate FP32 `scores` in-place based on `last_token`.
    pub fn apply(&mut self, last_token: u32, scores: &mut [f32]) {
        if self.pending.front().copied() == Some(last_token) {
            self.pending.pop_front();
        }
        if let Some(&forced) = self.pending.front() {
            scores.fill(f32::NEG_INFINITY);
            if (forced as usize) < scores.len() {
                scores[forced as usize] = 0.0;
            }
            return;
        }
        if !self.completed.contains(&last_token)
            && let Some(next_tokens) = self.transitions.get(&last_token)
        {
            self.completed.insert(last_token);
            if !next_tokens.is_empty() {
                self.pending.extend(next_tokens.iter().copied());
                let forced = self.pending[0];
                scores.fill(f32::NEG_INFINITY);
                if (forced as usize) < scores.len() {
                    scores[forced as usize] = 0.0;
                }
            }
        }
    }
}

/// Conditional vocabulary slicer + optional greedy argmax (exact port of
/// `HunyuanImage3ForCausalMM._ConditionalSliceVocabLogitsProcessor`).
#[derive(Debug, Clone)]
pub struct ConditionalSliceVocabProcessor {
    pub trigger_tokens: HashSet<u32>,
    pub allowed_tokens: Vec<u32>,
    pub force_greedy: bool,
}

impl ConditionalSliceVocabProcessor {
    pub fn new(trigger_tokens: Vec<u32>, allowed_tokens: Vec<u32>, force_greedy: bool) -> Self {
        Self {
            trigger_tokens: trigger_tokens.into_iter().collect(),
            allowed_tokens,
            force_greedy,
        }
    }

    pub fn apply(&self, last_token: u32, scores: &mut [f32]) {
        if !self.trigger_tokens.contains(&last_token) {
            return;
        }
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(self.allowed_tokens.len());
        for &tok in &self.allowed_tokens {
            let idx = tok as usize;
            if idx < scores.len() {
                let v = scores[idx];
                kept.push((idx, v));
                if best_id.is_none() || v > best_val {
                    best_val = v;
                    best_id = Some(idx);
                }
            }
        }
        scores.fill(f32::NEG_INFINITY);
        if self.force_greedy {
            if let Some(id) = best_id {
                scores[id] = 0.0;
            }
        } else {
            for (idx, v) in kept {
                scores[idx] = v;
            }
        }
    }
}

/// Deterministic SplitMix64 PRNG for seeded multinomial token draws.
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }
}

/// Apply `Temperature(temp)` -> `TopK(top_k)` -> `TopP(top_p)` -> softmax -> seeded multinomial draw.
pub fn sample_next_token(
    scores: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SeededRng,
) -> u32 {
    let vocab = scores.len();
    if vocab == 0 {
        return 0;
    }

    if temperature > 0.0 && (temperature - 1.0).abs() > 1e-6 {
        let inv_t = 1.0 / temperature;
        for s in scores.iter_mut() {
            if s.is_finite() {
                *s *= inv_t;
            }
        }
    }

    let mut cands: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    if cands.is_empty() {
        return 0;
    }
    cands.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let k = top_k.max(1).min(cands.len());
    cands.truncate(k);

    let max_v = cands[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for &(idx, v) in &cands {
        let p = f64::from(v - max_v).exp();
        probs.push((idx, p));
        sum += p;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= f64::from(top_p) {
                keep = (i + 1).max(1);
                break;
            }
        }
        probs.truncate(keep);
    }

    let total: f64 = probs.iter().map(|&(_, p)| p).sum();
    let u = rng.next_f64() * total;
    let mut acc = 0.0f64;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= u {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(idx, _)| idx as u32)
}

/// Pre-encoded conditioning reference image (VAE latent + SigLIP2 projected embeddings, host bytes).
#[derive(Debug, Clone)]
pub struct EncodedReferenceImage {
    /// `[1, latent_channels, vae_token_h, vae_token_w]` dense bytes in pipeline dtype.
    pub vae_latent: Vec<u8>,
    pub vae_token_h: usize,
    pub vae_token_w: usize,
    pub vae_ratio_idx: usize,
    /// `[1, vit_max_patches, hidden_size]` dense bytes in pipeline dtype.
    pub vit_embeds: Vec<u8>,
    pub vit_token_h: usize,
    pub vit_token_w: usize,
    pub vit_max_patches: usize,
}

/// Assembled multimodal sequence metadata ready for embedding scatter, 2D RoPE, and hybrid attention.
#[derive(Debug, Clone)]
pub struct BuiltSequence {
    pub cond_tokens: Vec<u32>,
    pub uncond_tokens: Option<Vec<u32>>,
    pub cond_vae_slices: Vec<(Range<usize>, (usize, usize))>,
    pub cond_vit_slices: Vec<(Range<usize>, (usize, usize))>,
    pub cond_timestep_indices: Vec<usize>,
    pub gen_image_slice: Option<(Range<usize>, (usize, usize))>,
    pub gen_timestep_index: Option<usize>,
    pub guidance_index: Option<usize>,
    pub gen_timestep_r_index: Option<usize>,
    pub rope_slices: Vec<RopeImageSlice>,
    pub attn_segments: Vec<AttnSegment>,
}

/// Mode for [`build_multimodal_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceMode {
    Think,
    PickSize,
    Paint {
        gen_h: usize,
        gen_w: usize,
        ratio_idx: usize,
    },
}

/// Build the token sequence + slice indices matching `HunyuanImage3TokenizerFast.apply_chat_template`.
#[allow(clippy::too_many_arguments)]
pub fn build_multimodal_sequence(
    tokenizer: &Tokenizer,
    sp: &HunyuanSpecialTokens,
    cfg: &HunyuanImage3Config,
    system_prompt: Option<&str>,
    prompt: &str,
    refs: &[EncodedReferenceImage],
    cot_text: Option<&str>,
    mode: SequenceMode,
    include_uncond: bool,
) -> Result<BuiltSequence> {
    let mut cond = Vec::with_capacity(512);
    let mut uncond = Vec::with_capacity(512);
    let mut cond_vae_slices = Vec::new();
    let mut cond_vit_slices = Vec::new();
    let mut cond_timestep_indices = Vec::new();
    let mut gen_image_slice = None;
    let mut gen_timestep_index = None;
    let mut guidance_index = None;
    let mut gen_timestep_r_index = None;
    let mut rope_slices = Vec::new();
    let mut full_attn_slices = Vec::new();

    let push_fixed = |toks: &[u32], cond: &mut Vec<u32>, uncond: &mut Vec<u32>| {
        cond.extend_from_slice(toks);
        uncond.extend_from_slice(toks);
    };
    let push_text = |text: &str, droppable: bool, cond: &mut Vec<u32>, uncond: &mut Vec<u32>| {
        if text.is_empty() {
            return;
        }
        let ids = tokenizer.encode(text);
        cond.extend_from_slice(&ids);
        if droppable {
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        } else {
            uncond.extend_from_slice(&ids);
        }
    };

    push_fixed(&[sp.bos_id], &mut cond, &mut uncond);

    if let Some(sys) = system_prompt
        && !sys.is_empty()
    {
        push_text(sys, false, &mut cond, &mut uncond);
        push_text("\n\n", false, &mut cond, &mut uncond);
    }

    push_text("User: ", false, &mut cond, &mut uncond);
    for r in refs {
        let ratio_id = sp
            .ratio_token_ids
            .get(r.vae_ratio_idx)
            .copied()
            .unwrap_or(sp.ratio_token_ids[0]);
        push_fixed(&[sp.boi_id, sp.base_size_id, ratio_id], &mut cond, &mut uncond);
        let ts_idx = cond.len();
        cond_timestep_indices.push(ts_idx);
        push_fixed(&[sp.timestep_id], &mut cond, &mut uncond);

        let vae_len = r.vae_token_h * r.vae_token_w;
        let vae_start = cond.len();
        cond.resize(vae_start + vae_len, sp.img_id);
        uncond.resize(vae_start + vae_len, sp.img_id);
        let vae_range = vae_start..vae_start + vae_len;
        cond_vae_slices.push((vae_range.clone(), (r.vae_token_h, r.vae_token_w)));
        rope_slices.push(RopeImageSlice {
            range: vae_range.clone(),
            grid_hw: (r.vae_token_h, r.vae_token_w),
        });
        full_attn_slices.push(vae_range);

        push_fixed(&[sp.joint_img_sep_id], &mut cond, &mut uncond);

        let vit_len = r.vit_max_patches;
        let vit_start = cond.len();
        cond.resize(vit_start + vit_len, sp.img_id);
        uncond.resize(vit_start + vit_len, sp.img_id);
        let vit_range = vit_start..vit_start + vit_len;
        cond_vit_slices.push((vit_range.clone(), (r.vit_token_h, r.vit_token_w)));
        rope_slices.push(RopeImageSlice {
            range: vit_range.clone(),
            grid_hw: (r.vit_token_h, r.vit_token_w),
        });
        full_attn_slices.push(vit_range);

        push_fixed(&[sp.eoi_id], &mut cond, &mut uncond);
    }
    push_text(prompt, true, &mut cond, &mut uncond);
    push_text("\n\n", false, &mut cond, &mut uncond);

    match mode {
        SequenceMode::Think => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            push_fixed(&[sp.think_id], &mut cond, &mut uncond);
        }
        SequenceMode::PickSize => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            push_fixed(&[sp.answer_id, sp.boi_id, sp.base_size_id], &mut cond, &mut uncond);
        }
        SequenceMode::Paint {
            gen_h,
            gen_w,
            ratio_idx,
        } => {
            push_text("Assistant: ", false, &mut cond, &mut uncond);
            if let Some(cot) = cot_text
                && !cot.is_empty()
            {
                emit_cot_tokens(tokenizer, sp, cot, &mut cond, &mut uncond);
            }
            push_fixed(&[sp.answer_id, sp.boi_id, sp.base_size_id], &mut cond, &mut uncond);
            let ratio_id = sp
                .ratio_token_ids
                .get(ratio_idx)
                .copied()
                .unwrap_or(sp.ratio_token_ids[0]);
            push_fixed(&[ratio_id], &mut cond, &mut uncond);

            gen_timestep_index = Some(cond.len());
            push_fixed(&[sp.timestep_id], &mut cond, &mut uncond);

            if cfg.cfg_distilled {
                guidance_index = Some(cond.len());
                push_fixed(&[sp.guidance_id], &mut cond, &mut uncond);
            }
            if cfg.use_meanflow {
                gen_timestep_r_index = Some(cond.len());
                push_fixed(&[sp.timestep_r_id], &mut cond, &mut uncond);
            }

            let gen_len = gen_h * gen_w;
            let gen_start = cond.len();
            cond.resize(gen_start + gen_len, sp.img_id);
            uncond.resize(gen_start + gen_len, sp.img_id);
            let gen_range = gen_start..gen_start + gen_len;
            gen_image_slice = Some((gen_range.clone(), (gen_h, gen_w)));
            rope_slices.push(RopeImageSlice {
                range: gen_range.clone(),
                grid_hw: (gen_h, gen_w),
            });
            full_attn_slices.push(gen_range);

            push_fixed(&[sp.eoi_id, sp.end_of_answer_id], &mut cond, &mut uncond);
            push_text("\n\n", false, &mut cond, &mut uncond);
        }
    }

    let attn_segments = build_attn_segments(cond.len(), &full_attn_slices);
    Ok(BuiltSequence {
        cond_tokens: cond,
        uncond_tokens: include_uncond.then_some(uncond),
        cond_vae_slices,
        cond_vit_slices,
        cond_timestep_indices,
        gen_image_slice,
        gen_timestep_index,
        guidance_index,
        gen_timestep_r_index,
        rope_slices,
        attn_segments,
    })
}

fn emit_cot_tokens(
    tokenizer: &Tokenizer,
    sp: &HunyuanSpecialTokens,
    cot: &str,
    cond: &mut Vec<u32>,
    uncond: &mut Vec<u32>,
) {
    let mut rest = cot;
    if let Some((before, after_open)) = rest.split_once("<think>")
        && let Some((body, after_close)) = after_open.split_once("</think>")
    {
        if !before.is_empty() {
            let ids = tokenizer.encode(before);
            cond.extend_from_slice(&ids);
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        }
        cond.push(sp.think_id);
        uncond.push(sp.think_id);
        let body_ids = tokenizer.encode(body);
        cond.extend_from_slice(&body_ids);
        uncond.resize(uncond.len() + body_ids.len(), sp.cfg_id);
        cond.push(sp.end_of_think_id);
        uncond.push(sp.end_of_think_id);
        rest = after_close;
    }
    if let Some((before, after_open)) = rest.split_once("<recaption>")
        && let Some((body, after_close)) = after_open.split_once("</recaption>")
    {
        if !before.is_empty() {
            let ids = tokenizer.encode(before);
            cond.extend_from_slice(&ids);
            uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
        }
        cond.push(sp.recaption_id);
        uncond.push(sp.recaption_id);
        let body_ids = tokenizer.encode(body);
        cond.extend_from_slice(&body_ids);
        uncond.resize(uncond.len() + body_ids.len(), sp.cfg_id);
        cond.push(sp.end_of_recaption_id);
        uncond.push(sp.end_of_recaption_id);
        rest = after_close;
    }
    if !rest.is_empty() {
        let ids = tokenizer.encode(rest);
        cond.extend_from_slice(&ids);
        uncond.resize(uncond.len() + ids.len(), sp.cfg_id);
    }
}

/// High-level request options for [`HunyuanImage3Pipeline::generate_image`].
#[derive(Debug, Clone)]
pub struct HunyuanGenerateOptions {
    pub prompt: String,
    pub pictures: Vec<HunyuanPictureInput>,
    pub target_size: Option<(usize, usize)>,
    pub target_megapixels: Option<f64>,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub prompt_upsampling: bool,
    pub max_new_tokens: usize,
}

/// One raw RGB reference picture (`u8` HWC) with optional mention name (`<Name>` -> `图1..图3`).
#[derive(Debug, Clone)]
pub struct HunyuanPictureInput {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Output of [`HunyuanImage3Pipeline::generate_image`].
#[derive(Debug, Clone)]
pub struct HunyuanGenerateOutput {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub caption: String,
    pub cot: Option<String>,
    pub think_routing: RoutingStats,
    pub denoise_routing: RoutingStats,
}

/// Optional parity-oracle tap snapshots captured during [`HunyuanImage3Pipeline::paint_with_hires_taps`].
#[derive(Debug, Clone, Default)]
pub struct HunyuanParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

// ============================================================================
// Plan Cache Key & `OomStepDownRunner` Execution Helper
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HunyuanPlanKey {
    LayerDense {
        layer_idx: usize,
        batch: usize,
        s_q: usize,
        prefix_len: usize,
        segments: Vec<AttnSegment>,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    LmHead {
        batch: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    TimestepEmbed {
        name: String,
        batch: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    PatchEmbed {
        batch: usize,
        h: usize,
        w: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    FinalLayer {
        batch: usize,
        h: usize,
        w: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    Siglip2 {
        seq_len: usize,
        valid_len: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    VaeEncPre {
        batch: usize,
        h: usize,
        w: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    VaeEncPost {
        batch: usize,
        t_mid: usize,
        h_mid: usize,
        w_mid: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    VaeDecPre {
        batch: usize,
        h_lat: usize,
        w_lat: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
    VaeDecPost {
        batch: usize,
        h_lat: usize,
        w_lat: usize,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    },
}

fn map_author_err(e: AuthorError) -> Error {
    match e {
        AuthorError::Cancelled => Error::Cancelled,
        other => Error::Config(other.to_string()),
    }
}

fn map_plan_err(e: PlanError) -> Error {
    Error::Config(e.to_string())
}

fn map_exec_err(e: ExecError) -> Error {
    Error::Config(e.to_string())
}

pub(crate) fn execute_plan_with_stepdown(
    backend: &mut CudaExecBackend,
    graph: &OpGraph,
    ladder: &PlanLadder,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if backend.config().enable_cuda_graphs
        && backend.engine().is_cuda()
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) =
                    OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

fn default_hw_budget(engine: &Engine) -> HardwareBudget {
    let usable = engine
        .mem_info()
        .map(|(_, total)| total)
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget {
        usable_vram_bytes: usable,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

/// Scatter rows `src_rows` (`[indices.len(), d]` element bytes) into batch item `bi` of
/// `hidden` (`[B, S, D]` element bytes) at token positions `indices`.
fn scatter_rows_bytes(
    hidden: &mut [u8],
    batch_item: usize,
    seq_len: usize,
    d: usize,
    elem_bytes: usize,
    indices: &[usize],
    src_rows: &[u8],
) {
    let row_bytes = d * elem_bytes;
    let batch_off = batch_item * seq_len * row_bytes;
    for (i, &tok_idx) in indices.iter().enumerate() {
        let dst_off = batch_off + tok_idx * row_bytes;
        let src_off = i * row_bytes;
        hidden[dst_off..dst_off + row_bytes]
            .copy_from_slice(&src_rows[src_off..src_off + row_bytes]);
    }
}

// ============================================================================
// `HunyuanImage3Pipeline` on `strassen::author` + `CudaExecBackend`
// ============================================================================

/// Complete `Hunyuan-Image-3` pure-Rust Strassen pipeline powered by `strassen::author::Net`,
/// `CudaExecBackend`, and `OomStepDownRunner`.
///
/// Field declaration order is safety-critical: `backend` drops BEFORE `engine`.
pub struct HunyuanImage3Pipeline {
    backend: CudaExecBackend,
    plan_cache: HashMap<HunyuanPlanKey, (OpGraph, PlanLadder)>,
    pub config: HunyuanImage3Config,
    pub resolution_group: ResolutionGroup,
    resolver: MemoryWeightResolver,
    source: Arc<HunyuanWeightSource>,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    pub tokenizer: Option<Tokenizer>,
    pub special_tokens: Option<HunyuanSpecialTokens>,
    yield_gate: Option<Arc<StepYieldGate>>,
    cancel_token: Arc<AtomicBool>,
    dtype: DType,
    hw_budget: HardwareBudget,
    variant_name: String,
    expert_runs: u64,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    engine: Arc<Engine>,
}

impl HunyuanImage3Pipeline {
    /// Construct from an explicit weight resolver and [`HunyuanWeightSource`].
    pub fn from_source(
        engine: Arc<Engine>,
        cfg: HunyuanImage3Config,
        resolver: MemoryWeightResolver,
        source: Arc<HunyuanWeightSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        cfg.validate()?;
        let resolution_group = cfg.resolution_group();
        let variant_name = cfg.variant_name();
        let hw_budget = default_hw_budget(&engine);
        let weight_source: Arc<dyn WeightByteSource> = source.clone();
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs,
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(weight_source);
        Ok(Self {
            backend,
            plan_cache: HashMap::new(),
            config: cfg,
            resolution_group,
            resolver,
            source,
            loras,
            tokenizer: None,
            special_tokens: None,
            yield_gate: None,
            cancel_token: Arc::new(AtomicBool::new(false)),
            dtype,
            hw_budget,
            variant_name,
            expert_runs: 0,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        })
    }

    /// Construct directly from a live TensorFS `cozytensors/1` [`Checkpoint`].
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (cfg, resolver, source) =
            HunyuanWeightSource::from_checkpoint(checkpoint, component, dtype, Arc::clone(&loras))?;
        Self::from_source(engine, cfg, resolver, source, loras, dtype, use_graphs)
    }

    /// Construct with deterministic synthetic weights (fast CPU/GPU unit and E2E tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        cfg: HunyuanImage3Config,
        dtype: DType,
        seed: u64,
    ) -> Result<Self> {
        Self::from_host_bytes_map(engine, cfg, dtype, seed, None)
    }

    /// Construct with deterministic synthetic weights plus raw host-byte overrides.
    pub fn from_host_bytes_map(
        engine: Arc<Engine>,
        cfg: HunyuanImage3Config,
        dtype: DType,
        seed: u64,
        overrides: Option<&BTreeMap<String, Vec<u8>>>,
    ) -> Result<Self> {
        cfg.validate()?;
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (resolver, map) = populate_synthetic_hunyuan_weights(&cfg, dtype, seed, overrides)?;
        let source = HunyuanWeightSource::from_memory(map, dtype, Arc::clone(&loras));
        Self::from_source(engine, cfg, resolver, source, loras, dtype, false)
    }

    #[inline]
    pub fn variant(&self) -> &str {
        &self.variant_name
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn expert_runs(&self) -> u64 {
        self.expert_runs
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    /// Attach a pure-Rust [`Tokenizer`] (parsed from checkpoint `tokenizer.json`).
    pub fn with_tokenizer(mut self, tokenizer: Tokenizer) -> Result<Self> {
        let sp = HunyuanSpecialTokens::from_tokenizer(
            &tokenizer,
            self.config.image_base_size,
            self.resolution_group.len(),
        )?;
        self.special_tokens = Some(sp);
        self.tokenizer = Some(tokenizer);
        Ok(self)
    }

    /// Attach or replace the active runtime [`LoraSet`] (full LoRA + DoRA).
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        let next = loras.unwrap_or_else(LoraSet::empty_arc);
        if let Ok(mut guard) = self.loras.write() {
            *guard = next;
        }
        let weight_source: Arc<dyn WeightByteSource> = self.source.clone();
        self.backend.bind_weight_source(weight_source);
        self.backend.drain_and_release_ephemeral();
    }

    /// Borrow the active runtime [`LoraSet`], if non-empty.
    pub fn loras(&self) -> Option<Arc<LoraSet>> {
        let guard = self.loras.read().unwrap_or_else(|e| e.into_inner());
        (!guard.is_empty()).then(|| Arc::clone(&guard))
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`).
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`].
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    /// Set the cancellation flag consulted between layers, tiles, and steps.
    pub fn set_cancel_token(&mut self, cancel: Arc<AtomicBool>) {
        self.cancel_token = cancel;
    }

    /// Update the active [`HardwareBudget`] used for `compile_plan_for`.
    pub fn set_hardware_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    /// Drain all ephemeral arena/staging/pinned weight buffers owned by `CudaExecBackend`.
    pub fn release_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    #[inline]
    fn check_cancelled(&self) -> Result<()> {
        if self.cancel_token.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    #[inline]
    fn maybe_yield_at_step(&mut self, step_idx: usize) -> Result<()> {
        if let Some(gate) = self.yield_gate.clone() {
            let cancel = Arc::clone(&self.cancel_token);
            let backend = &mut self.backend;
            gate.maybe_yield_at_step_boundary(
                step_idx,
                Some(cancel.as_ref()),
                || {
                    backend.drain_and_release_ephemeral();
                    Ok(0u64)
                },
                || Ok(()),
            )?;
        }
        Ok(())
    }

    fn require_tokenizer(&self) -> Result<(&Tokenizer, &HunyuanSpecialTokens)> {
        match (&self.tokenizer, &self.special_tokens) {
            (Some(t), Some(sp)) => Ok((t, sp)),
            _ => Err(Error::Config(
                "HunyuanImage3Pipeline requires a loaded Tokenizer (`with_tokenizer`)".into(),
            )),
        }
    }

    fn run_cached_graph<F>(
        &mut self,
        key: HunyuanPlanKey,
        build_graph: F,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)>
    where
        F: FnOnce(&HunyuanImage3Config, DType, &MemoryWeightResolver) -> AuthorResult<OpGraph>,
    {
        if !self.plan_cache.contains_key(&key) {
            if self.plan_cache.len() >= MAX_CACHED_PLANS {
                self.plan_cache.clear();
            }
            let graph = build_graph(&self.config, self.dtype, &self.resolver).map_err(map_author_err)?;
            let ladder =
                compile_plan_for(&graph, &self.backend, &self.hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (out, receipt) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
            .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((out, output_ids))
    }

    fn run_uncached_graph(
        &mut self,
        graph: &OpGraph,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        let ladder =
            compile_plan_for(graph, &self.backend, &self.hw_budget).map_err(map_plan_err)?;
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (out, receipt) = execute_plan_with_stepdown(&mut self.backend, graph, &ladder, &input_map)
            .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((out, output_ids))
    }

    // ------------------------------------------------------------------------
    // Stage Helpers: Image Heads, SigLIP2, 3D VAE, Embeddings, Transformer, LM Head
    // ------------------------------------------------------------------------

    fn run_timestep_embedder(&mut self, name: &str, timesteps: &[f32]) -> Result<Vec<u8>> {
        let batch = timesteps.len();
        let freq = sinusoidal_timestep_embedding(timesteps, TIMESTEP_FREQ_DIM, TIMESTEP_MAX_PERIOD);
        let freq_bytes = encode_f32_slice(&freq, self.dtype).map_err(|e| Error::Config(e.to_string()))?;
        let key = HunyuanPlanKey::TimestepEmbed {
            name: name.to_owned(),
            batch,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let name_owned = name.to_owned();
        let (out, ids) = self.run_cached_graph(
            key,
            move |cfg, dt, r| record_timestep_embedder_graph(&name_owned, batch, cfg.hidden_size, dt, r),
            vec![freq_bytes],
        )?;
        Ok(out.outputs[&ids[0]].clone())
    }

    fn run_patch_embed(
        &mut self,
        latents_bytes: Vec<u8>,
        batch: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
    ) -> Result<Vec<u8>> {
        let freq = sinusoidal_timestep_embedding(timesteps, TIMESTEP_FREQ_DIM, TIMESTEP_MAX_PERIOD);
        let freq_bytes = encode_f32_slice(&freq, self.dtype).map_err(|e| Error::Config(e.to_string()))?;
        let key = HunyuanPlanKey::PatchEmbed {
            batch,
            h,
            w,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_cached_graph(
            key,
            move |cfg, dt, r| record_patch_embed_graph(batch, h, w, cfg, dt, r),
            vec![latents_bytes, freq_bytes, one_f32_bytes()],
        )?;
        let nchw_bytes = &out.outputs[&ids[0]];
        Ok(transpose_bchw_to_blc_bytes(
            nchw_bytes,
            batch,
            self.config.hidden_size,
            h,
            w,
            self.dtype.byte_size(),
        ))
    }

    fn run_final_layer(
        &mut self,
        img_blc_bytes: &[u8],
        batch: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
    ) -> Result<Vec<f32>> {
        let img_nchw = transpose_blc_to_bchw_bytes(
            img_blc_bytes,
            batch,
            h,
            w,
            self.config.hidden_size,
            self.dtype.byte_size(),
        );
        let freq = sinusoidal_timestep_embedding(timesteps, TIMESTEP_FREQ_DIM, TIMESTEP_MAX_PERIOD);
        let freq_bytes = encode_f32_slice(&freq, self.dtype).map_err(|e| Error::Config(e.to_string()))?;
        let key = HunyuanPlanKey::FinalLayer {
            batch,
            h,
            w,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_cached_graph(
            key,
            move |cfg, dt, r| record_final_layer_graph(batch, h, w, cfg, dt, r),
            vec![img_nchw, freq_bytes, one_f32_bytes()],
        )?;
        decode_f32_slice(&out.outputs[&ids[0]], self.dtype).map_err(|e| Error::Config(e.to_string()))
    }

    /// Encode raw RGB bytes `(width, height)` through `SigLIP2-SO400M-NaFlex` + `LightProjector`
    /// returning `(projected_bytes [1, max_num_patches, hidden_size], preprocessed)`.
    pub fn encode_siglip2_rgb(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Vec<u8>, Siglip2PreprocessedImage)> {
        let prep = preprocess_siglip2_image(rgb, width, height, &self.config.vit)?;
        let embeds = self.encode_siglip2_image(&prep)?;
        Ok((embeds, prep))
    }

    /// Encode one preprocessed SigLIP2 image into `[1, max_num_patches, hidden_size]` bytes.
    pub fn encode_siglip2_image(&mut self, img: &Siglip2PreprocessedImage) -> Result<Vec<u8>> {
        let seq_len = img.max_num_patches;
        let valid_len = img.valid_len().min(seq_len).max(1);
        let px_bytes =
            encode_f32_slice(&img.pixel_values, self.dtype).map_err(|e| Error::Config(e.to_string()))?;
        let pos_host = self
            .source
            .read_weight_f32("vision_model.embeddings.position_embedding.weight")?;
        let src_side = self.config.vit.pos_grid_side();
        let resized_pos = resize_siglip2_pos_embed(
            &pos_host,
            src_side,
            src_side,
            self.config.vit.hidden_size,
            img.token_height,
            img.token_width,
            seq_len,
        )?;
        let pos_bytes =
            encode_f32_slice(&resized_pos, self.dtype).map_err(|e| Error::Config(e.to_string()))?;

        let key = HunyuanPlanKey::Siglip2 {
            seq_len,
            valid_len,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_cached_graph(
            key,
            move |cfg, dt, r| {
                record_siglip2_vision_graph(&cfg.vit, &cfg.vit_aligner, seq_len, valid_len, dt, r)
            },
            vec![px_bytes, pos_bytes],
        )?;
        Ok(out.outputs[&ids[0]].clone())
    }

    /// Untiled 3D VAE encode `[B, 3, H, W]` FP32 in `[-1, 1]` -> `[B, latent_channels, H/16, W/16]` FP32.
    pub fn encode_vae_f32(
        &mut self,
        img_f32: &[f32],
        b: usize,
        h: usize,
        w: usize,
        sample_noise_f32: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let vae_cfg = self.config.vae.clone();
        let scale = vae_cfg.ffactor_spatial;
        let h_lat = h / scale;
        let w_lat = w / scale;
        let last_ch = *vae_cfg.block_out_channels.last().unwrap_or(&16);
        let img_bytes = encode_f32_slice(img_f32, self.dtype).map_err(|e| Error::Config(e.to_string()))?;

        let pre_key = HunyuanPlanKey::VaeEncPre {
            batch: b,
            h,
            w,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (pre_out, pre_ids) = self.run_cached_graph(
            pre_key,
            move |cfg, dt, r| record_hunyuan_vae_encoder_pre_graph(&cfg.vae, b, h, w, dt, r),
            vec![img_bytes],
        )?;
        let h_mid = pre_out.outputs[&pre_ids[0]].clone();
        let q = &pre_out.outputs[&pre_ids[1]];
        let k = &pre_out.outputs[&pre_ids[2]];
        let v = &pre_out.outputs[&pre_ids[3]];
        let t_mid = 1usize;
        let attn_bytes =
            single_head_sdpa_bcs_bytes(q, k, v, b, last_ch, t_mid * h_lat * w_lat, self.dtype)?;

        let post_key = HunyuanPlanKey::VaeEncPost {
            batch: b,
            t_mid,
            h_mid: h_lat,
            w_mid: w_lat,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (post_out, post_ids) = self.run_cached_graph(
            post_key,
            move |cfg, dt, r| {
                record_hunyuan_vae_encoder_post_graph(&cfg.vae, b, t_mid, h_lat, w_lat, dt, r)
            },
            vec![h_mid, attn_bytes],
        )?;
        finalize_vae_encoder_posterior_f32(
            &vae_cfg,
            &post_out.outputs[&post_ids[0]],
            b,
            h_lat,
            w_lat,
            self.dtype,
            sample_noise_f32,
        )
    }

    /// Tiled 3D VAE encode using default `HUNYUAN_VAE_TILE_LATENT` / `HUNYUAN_VAE_TILE_OVERLAP_LATENT`.
    pub fn encode_vae_tiled_f32(
        &mut self,
        img_f32: &[f32],
        b: usize,
        h: usize,
        w: usize,
        sample_noise_f32: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.encode_vae_tiled_f32_with(
            img_f32,
            b,
            h,
            w,
            sample_noise_f32,
            HUNYUAN_VAE_TILE_LATENT,
            HUNYUAN_VAE_TILE_OVERLAP_LATENT,
        )
    }

    /// Tiled 3D VAE encode with explicit latent tile size and overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_vae_tiled_f32_with(
        &mut self,
        img_f32: &[f32],
        b: usize,
        h: usize,
        w: usize,
        sample_noise_f32: Option<&[f32]>,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Vec<f32>> {
        let vae_cfg = self.config.vae.clone();
        let cancel = Arc::clone(&self.cancel_token);
        encode_vae_tiled_f32_with(
            &vae_cfg,
            img_f32,
            b,
            h,
            w,
            sample_noise_f32,
            tile_lat,
            overlap_lat,
            || {
                if cancel.load(Ordering::Acquire) {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            },
            |tile_img, tile_noise, th_px, tw_px| {
                self.encode_vae_f32(tile_img, b, th_px, tw_px, tile_noise)
            },
        )
    }

    /// Untiled 3D VAE decode `[B, latent_channels, h_lat, w_lat]` FP32 -> `[B, 3, H, W]` FP32.
    pub fn decode_vae_f32(
        &mut self,
        latents_f32: &[f32],
        b: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let vae_cfg = self.config.vae.clone();
        let first_ch = *vae_cfg.block_out_channels.last().unwrap_or(&16);
        let unscaled = unscale_vae_latents_f32(&vae_cfg, latents_f32);
        let lat_bytes = encode_f32_slice(&unscaled, self.dtype).map_err(|e| Error::Config(e.to_string()))?;

        let pre_key = HunyuanPlanKey::VaeDecPre {
            batch: b,
            h_lat,
            w_lat,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (pre_out, pre_ids) = self.run_cached_graph(
            pre_key,
            move |cfg, dt, r| record_hunyuan_vae_decoder_pre_graph(&cfg.vae, b, h_lat, w_lat, dt, r),
            vec![lat_bytes],
        )?;
        let h_mid = pre_out.outputs[&pre_ids[0]].clone();
        let q = &pre_out.outputs[&pre_ids[1]];
        let k = &pre_out.outputs[&pre_ids[2]];
        let v = &pre_out.outputs[&pre_ids[3]];
        let attn_bytes = single_head_sdpa_bcs_bytes(q, k, v, b, first_ch, h_lat * w_lat, self.dtype)?;

        let post_key = HunyuanPlanKey::VaeDecPost {
            batch: b,
            h_lat,
            w_lat,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (post_out, post_ids) = self.run_cached_graph(
            post_key,
            move |cfg, dt, r| {
                record_hunyuan_vae_decoder_post_graph(&cfg.vae, b, h_lat, w_lat, dt, r)
            },
            vec![h_mid, attn_bytes],
        )?;
        decode_f32_slice(&post_out.outputs[&post_ids[0]], self.dtype)
            .map_err(|e| Error::Config(e.to_string()))
    }

    /// Tiled 3D VAE decode using default `HUNYUAN_VAE_TILE_LATENT` / `HUNYUAN_VAE_TILE_OVERLAP_LATENT`.
    pub fn decode_vae_tiled_f32(
        &mut self,
        latents_f32: &[f32],
        b: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        self.decode_vae_tiled_f32_with(
            latents_f32,
            b,
            h_lat,
            w_lat,
            HUNYUAN_VAE_TILE_LATENT,
            HUNYUAN_VAE_TILE_OVERLAP_LATENT,
        )
    }

    /// Tiled 3D VAE decode with explicit latent tile size and overlap.
    pub fn decode_vae_tiled_f32_with(
        &mut self,
        latents_f32: &[f32],
        b: usize,
        h_lat: usize,
        w_lat: usize,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<Vec<f32>> {
        let vae_cfg = self.config.vae.clone();
        let cancel = Arc::clone(&self.cancel_token);
        decode_vae_tiled_f32_with(
            &vae_cfg,
            latents_f32,
            b,
            h_lat,
            w_lat,
            tile_lat,
            overlap_lat,
            || {
                if cancel.load(Ordering::Acquire) {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            },
            |tile_z, th, tw| self.decode_vae_f32(tile_z, b, th, tw),
        )
    }

    /// Look up batched token embeddings `[B, S, hidden_size]` directly from `model.wte.weight`
    /// without pinning the 1.09 GiB embedding table on GPU.
    pub fn embed_tokens(&self, batch_ids: &[&[u32]]) -> Result<Vec<u8>> {
        if batch_ids.is_empty() {
            return Err(Error::Config("embed_tokens requires batch_size >= 1".into()));
        }
        let seq_len = batch_ids[0].len();
        for (bi, row) in batch_ids.iter().enumerate() {
            if row.len() != seq_len {
                return Err(Error::Config(format!(
                    "embed_tokens batch[{bi}] len {} != {seq_len}",
                    row.len()
                )));
            }
        }
        let mut flat = Vec::with_capacity(batch_ids.len() * seq_len);
        for row in batch_ids {
            flat.extend_from_slice(row);
        }
        self.source
            .read_embedding_rows(&flat, self.config.vocab_size, self.config.hidden_size)
    }

    /// Forward all MoE decoder layers (WITHOUT `ln_f`, matching `HunyuanImage3Model.forward`).
    /// Each layer executes:
    /// 1. Per-layer dense + KV state + hybrid segment attention + `shared_mlp` + router logits
    /// 2. Exact FP32 sparse top-k routing (`route_moe_topk_f32`, chunked at `MOE_TOKEN_CHUNK`)
    /// 3. Single-expert streamed execution (`record_hunyuan_expert_graph` — at most ONE expert
    ///    resident in VRAM at a time, NEVER all 64 experts!) + exact FP32 weighted scatter-add.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden(
        &mut self,
        inputs_embeds_bytes: &[u8],
        batch: usize,
        s_q: usize,
        rope: &RopeTablesF32,
        mut kv_cache: Option<&mut HunyuanKvCache>,
        write_offset: usize,
        segments: &[AttnSegment],
        mut stats: Option<&mut RoutingStats>,
    ) -> Result<Vec<u8>> {
        let d = self.config.hidden_size;
        let elem_bytes = self.dtype.byte_size();
        let row_bytes = d * elem_bytes;
        let num_tokens = batch * s_q;
        let num_experts = self.config.num_experts;
        let top_k = self.config.moe_topk;
        let cos_bytes = rope.cos_bytes()?;
        let sin_bytes = rope.sin_bytes()?;

        let mut hidden = inputs_embeds_bytes.to_vec();
        let segs_vec = segments.to_vec();

        for layer_idx in 0..self.config.num_hidden_layers {
            self.check_cancelled()?;
            let prefix_len = if kv_cache.is_some() { write_offset } else { 0 };
            let mut dense_inputs = vec![hidden, cos_bytes.clone(), sin_bytes.clone()];
            if prefix_len > 0
                && let Some(cache) = kv_cache.as_deref()
            {
                let (k_prev, v_prev) = cache.read_prefix(layer_idx, prefix_len)?;
                dense_inputs.push(k_prev);
                dense_inputs.push(v_prev);
            }

            let key = HunyuanPlanKey::LayerDense {
                layer_idx,
                batch,
                s_q,
                prefix_len,
                segments: segs_vec.clone(),
                usable_vram_bytes: self.hw_budget.usable_vram_bytes,
                vram_cap_bytes: self.hw_budget.vram_cap_bytes,
            };
            let segs_for_build = segs_vec.clone();
            let (out, ids) = self.run_cached_graph(
                key,
                move |cfg, dt, r| {
                    record_hunyuan_layer_dense_graph(
                        layer_idx,
                        batch,
                        s_q,
                        prefix_len,
                        &segs_for_build,
                        cfg,
                        dt,
                        r,
                    )
                },
                dense_inputs,
            )?;

            let h_plus_shared_bytes = &out.outputs[&ids[0]];
            let xn2_bytes = &out.outputs[&ids[1]];
            let router_logits_bytes = &out.outputs[&ids[2]];
            let k_new_bytes = &out.outputs[&ids[3]];
            let v_new_bytes = &out.outputs[&ids[4]];

            if let Some(cache) = kv_cache.as_deref_mut() {
                cache.write_slice(layer_idx, write_offset, s_q, k_new_bytes, v_new_bytes)?;
            }

            if num_tokens == 0 {
                hidden = h_plus_shared_bytes.clone();
                continue;
            }

            let mut h_acc_f32 = decode_f32_slice(h_plus_shared_bytes, self.dtype)
                .map_err(|e| Error::Config(e.to_string()))?;
            let logits_f32 = decode_f32_slice(router_logits_bytes, DType::F32)
                .map_err(|e| Error::Config(e.to_string()))?;

            let mut seen_active = vec![false; num_experts];
            let mut tok_start = 0usize;
            while tok_start < num_tokens {
                self.check_cancelled()?;
                let chunk_len = (num_tokens - tok_start).min(MOE_TOKEN_CHUNK);
                let logits_chunk =
                    &logits_f32[tok_start * num_experts..(tok_start + chunk_len) * num_experts];
                let schedule = route_moe_topk_f32(logits_chunk, chunk_len, num_experts, top_k)?;

                for (expert_id, assignments) in schedule.active_experts {
                    seen_active[expert_id] = true;
                    let n_exp = assignments.len();
                    let mut x_exp_bytes = vec![0u8; n_exp * row_bytes];
                    for (dst_row, &(local_tok, _)) in assignments.iter().enumerate() {
                        let global_tok = tok_start + local_tok;
                        let s_off = global_tok * row_bytes;
                        let d_off = dst_row * row_bytes;
                        x_exp_bytes[d_off..d_off + row_bytes]
                            .copy_from_slice(&xn2_bytes[s_off..s_off + row_bytes]);
                    }
                    let exp_graph = record_hunyuan_expert_graph(
                        layer_idx,
                        expert_id,
                        n_exp,
                        &self.config,
                        self.dtype,
                        &self.resolver,
                    )
                    .map_err(map_author_err)?;
                    let (exp_out, exp_ids) =
                        self.run_uncached_graph(&exp_graph, vec![x_exp_bytes])?;
                    self.expert_runs = self.expert_runs.saturating_add(1);
                    let y_exp_f32 = decode_f32_slice(&exp_out.outputs[&exp_ids[0]], self.dtype)
                        .map_err(|e| Error::Config(e.to_string()))?;

                    for (src_row, &(local_tok, weight)) in assignments.iter().enumerate() {
                        let global_tok = tok_start + local_tok;
                        let dst = &mut h_acc_f32[global_tok * d..(global_tok + 1) * d];
                        let src = &y_exp_f32[src_row * d..(src_row + 1) * d];
                        for c in 0..d {
                            dst[c] += weight * src[c];
                        }
                    }
                }
                tok_start += chunk_len;
            }

            if let Some(st) = stats.as_deref_mut() {
                let active_count = seen_active.iter().filter(|&&b| b).count();
                st.record_layer(layer_idx, num_tokens * top_k, active_count);
            }
            hidden = encode_f32_slice(&h_acc_f32, self.dtype)
                .map_err(|e| Error::Config(e.to_string()))?;
        }

        if let Some(cache) = kv_cache {
            cache.seq_len = write_offset + s_q;
        }
        Ok(hidden)
    }

    /// Compute next-token FP32 logits `[B, vocab_size]` from the last hidden position
    /// (`model.ln_f(h[:, -1:]) -> lm_head`).
    pub fn project_last_logits(
        &mut self,
        hidden_bytes: &[u8],
        batch: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let row_bytes = d * self.dtype.byte_size();
        let mut last_bytes = vec![0u8; batch * row_bytes];
        for bi in 0..batch {
            let s_off = (bi * seq_len + (seq_len - 1)) * row_bytes;
            let d_off = bi * row_bytes;
            last_bytes[d_off..d_off + row_bytes]
                .copy_from_slice(&hidden_bytes[s_off..s_off + row_bytes]);
        }
        let key = HunyuanPlanKey::LmHead {
            batch,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_cached_graph(
            key,
            move |cfg, dt, r| record_hunyuan_lm_head_graph(batch, cfg, dt, r),
            vec![last_bytes],
        )?;
        decode_f32_slice(&out.outputs[&ids[0]], DType::F32).map_err(|e| Error::Config(e.to_string()))
    }

    // ------------------------------------------------------------------------
    // High-Level Multimodal Stages: encode_references, think, pick_size, paint
    // ------------------------------------------------------------------------

    /// Encode all reference pictures (`0..=3`) via 3D VAE encoder + `SigLIP2` vision tower.
    pub fn encode_references(
        &mut self,
        pictures: &[HunyuanPictureInput],
        seed: u64,
    ) -> Result<Vec<EncodedReferenceImage>> {
        if pictures.len() > HUNYUAN_MAX_PICTURES {
            return Err(Error::Config(format!(
                "Hunyuan-Image-3 supports at most {HUNYUAN_MAX_PICTURES} pictures (got {})",
                pictures.len()
            )));
        }
        if pictures.is_empty() {
            return Ok(Vec::new());
        }
        let mut noise = Noise::torch_cpu(seed);
        let mut encoded = Vec::with_capacity(pictures.len());
        let (down_h, down_w) = self.config.vae_downsample_factor;

        for pic in pictures {
            self.check_cancelled()?;
            let (target_w, target_h) = self
                .resolution_group
                .get_target_size(pic.width, pic.height);
            let (_, vae_ratio_idx) = self
                .resolution_group
                .get_base_size_and_ratio_index(target_w, target_h);

            let mut chw = vec![0.0f32; 3 * pic.height * pic.width];
            let hw = pic.height * pic.width;
            for y in 0..pic.height {
                for x in 0..pic.width {
                    let i = (y * pic.width + x) * 3;
                    let p = y * pic.width + x;
                    chw[p] = (f32::from(pic.rgb[i]) / 255.0 - 0.5) / 0.5;
                    chw[hw + p] = (f32::from(pic.rgb[i + 1]) / 255.0 - 0.5) / 0.5;
                    chw[2 * hw + p] = (f32::from(pic.rgb[i + 2]) / 255.0 - 0.5) / 0.5;
                }
            }
            let resized =
                resize_chw_bilinear_antialias(&chw, 3, pic.height, pic.width, target_h, target_w);
            let lat_h = target_h / down_h;
            let lat_w = target_w / down_w;
            let lat_noise_vals = noise.randn_f32(self.config.vae.latent_channels * lat_h * lat_w);
            let vae_lat_f32 =
                self.encode_vae_f32(&resized, 1, target_h, target_w, Some(&lat_noise_vals))?;
            let vae_latent = encode_f32_slice(&vae_lat_f32, self.dtype)
                .map_err(|e| Error::Config(e.to_string()))?;

            let (vit_embeds, prep) = self.encode_siglip2_rgb(&pic.rgb, pic.width, pic.height)?;
            encoded.push(EncodedReferenceImage {
                vae_latent,
                vae_token_h: lat_h / self.config.patch_size,
                vae_token_w: lat_w / self.config.patch_size,
                vae_ratio_idx,
                vit_embeds,
                vit_token_h: prep.token_height,
                vit_token_w: prep.token_width,
                vit_max_patches: prep.max_num_patches,
            });
        }
        Ok(encoded)
    }

    fn inject_reference_tokens(
        &mut self,
        hidden: &mut [u8],
        batch: usize,
        seq_len: usize,
        seq: &BuiltSequence,
        refs: &[EncodedReferenceImage],
    ) -> Result<()> {
        if refs.is_empty() {
            return Ok(());
        }
        let d = self.config.hidden_size;
        let elem_bytes = self.dtype.byte_size();
        let row_bytes = d * elem_bytes;
        let zero_ts = vec![0.0_f32; refs.len()];
        let cond_t_tok = self.run_timestep_embedder("timestep_emb", &zero_ts)?;

        let mut vae_seqs = Vec::with_capacity(refs.len());
        for r in refs {
            let v_seq = self.run_patch_embed(
                r.vae_latent.clone(),
                1,
                r.vae_token_h,
                r.vae_token_w,
                &[0.0_f32],
            )?;
            vae_seqs.push(v_seq);
        }

        for bi in 0..batch {
            for (idx, r) in refs.iter().enumerate() {
                let vae_indices: Vec<usize> = seq.cond_vae_slices[idx].0.clone().collect();
                scatter_rows_bytes(hidden, bi, seq_len, d, elem_bytes, &vae_indices, &vae_seqs[idx]);

                let vit_indices: Vec<usize> = seq.cond_vit_slices[idx].0.clone().collect();
                scatter_rows_bytes(hidden, bi, seq_len, d, elem_bytes, &vit_indices, &r.vit_embeds);

                let ts_pos = seq.cond_timestep_indices[idx];
                let ts_row = &cond_t_tok[idx * row_bytes..(idx + 1) * row_bytes];
                scatter_rows_bytes(hidden, bi, seq_len, d, elem_bytes, &[ts_pos], ts_row);
            }
        }
        Ok(())
    }

    /// Stage 1: Autoregressive think-then-recaption (`bot_task = "think_recaption"`), optionally
    /// predicting the output aspect-ratio index when `pick_size == true`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn think(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        seed: u64,
        pick_size: bool,
        max_new_tokens: usize,
        on_token: impl FnMut(usize),
    ) -> Result<(String, Option<(usize, usize)>, RoutingStats)> {
        self.think_with_sampling(
            prompt,
            refs,
            seed,
            pick_size,
            max_new_tokens,
            true,
            HUNYUAN_THINK_TEMPERATURE,
            HUNYUAN_THINK_TOP_K,
            HUNYUAN_THINK_TOP_P,
            on_token,
        )
    }

    /// Stage 1 with explicit `(thinking, temperature, top_k, top_p)` sampling parameters.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn think_with_sampling(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        seed: u64,
        pick_size: bool,
        max_new_tokens: usize,
        thinking: bool,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        mut on_token: impl FnMut(usize),
    ) -> Result<(String, Option<(usize, usize)>, RoutingStats)> {
        let (tokenizer_owned, sp) = {
            let (t, s) = self.require_tokenizer()?;
            (t.clone(), s.clone())
        };
        let mut seq = build_multimodal_sequence(
            &tokenizer_owned,
            &sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            None,
            SequenceMode::Think,
            false,
        )?;
        if !thinking
            && let Some(last) = seq.cond_tokens.last_mut()
            && *last == sp.think_id
        {
            *last = sp.recaption_id;
        }

        let prompt_len = seq.cond_tokens.len();
        let max_len = prompt_len + max_new_tokens + 8;
        let rope_full = build_2d_rope_table_f32(
            max_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;
        let mut kv_cache = HunyuanKvCache::allocate(
            self.config.num_hidden_layers,
            1,
            max_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            self.dtype,
        );

        let mut transitions = vec![(sp.end_of_think_id, vec![sp.recaption_id])];
        let mut stop_tokens: HashSet<u32> = HashSet::new();
        let ratio_slicer = if pick_size {
            transitions.push((
                sp.end_of_recaption_id,
                vec![sp.answer_id, sp.boi_id, sp.base_size_id],
            ));
            for &rid in &sp.ratio_token_ids {
                stop_tokens.insert(rid);
            }
            Some(ConditionalSliceVocabProcessor::new(
                vec![sp.base_size_id],
                sp.ratio_token_ids.clone(),
                true,
            ))
        } else {
            stop_tokens.insert(sp.end_of_recaption_id);
            None
        };
        let mut stage_proc = StageTransitionProcessor::new(transitions);
        let mut rng = SeededRng::new(seed);
        let mut stats = RoutingStats::default();

        let mut hidden = self.embed_tokens(&[&seq.cond_tokens])?;
        self.inject_reference_tokens(&mut hidden, 1, prompt_len, &seq, refs)?;
        let rope_prefill = rope_full.slice(0..prompt_len)?;
        let out_h = self.forward_hidden(
            &hidden,
            1,
            prompt_len,
            &rope_prefill,
            Some(&mut kv_cache),
            0,
            &seq.attn_segments,
            Some(&mut stats),
        )?;
        let mut scores = self.project_last_logits(&out_h, 1, prompt_len)?;

        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens.min(256));
        let mut last_token = *seq.cond_tokens.last().unwrap_or(&sp.think_id);
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());

        for step in 0..max_new_tokens {
            self.check_cancelled()?;
            if let Some(ref slicer) = ratio_slicer {
                slicer.apply(last_token, &mut scores);
            }
            stage_proc.apply(last_token, &mut scores);
            let next_tok = sample_next_token(&mut scores, temperature, top_k, top_p, &mut rng);
            generated.push(next_tok);
            last_token = next_tok;
            on_token(step);

            if stop_tokens.contains(&next_tok) || step + 1 >= max_new_tokens {
                break;
            }
            self.maybe_yield_at_step(step)?;

            let cur_pos = prompt_len + step;
            let tok_emb = self.embed_tokens(&[&[next_tok]])?;
            let rope_step = rope_full.slice(cur_pos..cur_pos + 1)?;
            let step_h = self.forward_hidden(
                &tok_emb,
                1,
                1,
                &rope_step,
                Some(&mut kv_cache),
                cur_pos,
                &[],
                Some(&mut stats),
            )?;
            scores = self.project_last_logits(&step_h, 1, 1)?;
        }
        drop(_yield_loop_guard);

        let cot_slice = if let Some(end_pos) = generated
            .iter()
            .position(|&id| id == sp.end_of_recaption_id)
        {
            &generated[..=end_pos]
        } else {
            &generated[..]
        };
        let cot_decoded = tokenizer_owned.decode(cot_slice, false);
        let cot = if thinking {
            format!("<think>{cot_decoded}")
        } else {
            format!("<recaption>{cot_decoded}")
        };
        let picked_size = if pick_size {
            generated
                .last()
                .and_then(|&id| sp.ratio_index_of(id))
                .and_then(|idx| self.resolution_group.get(idx))
                .map(|r| (r.width, r.height))
        } else {
            None
        };

        Ok((cot, picked_size, stats))
    }

    /// Stage 2 (fallback when `prompt_upsampling == false` or `think` hit max tokens without a
    /// ratio token): one greedy step over the 37 ratio tokens (`bot_task = "img_ratio"`).
    pub fn pick_size(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
    ) -> Result<(usize, usize)> {
        let (tokenizer_owned, sp) = {
            let (t, s) = self.require_tokenizer()?;
            (t.clone(), s.clone())
        };
        let seq = build_multimodal_sequence(
            &tokenizer_owned,
            &sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            None,
            SequenceMode::PickSize,
            false,
        )?;
        let prompt_len = seq.cond_tokens.len();
        let rope = build_2d_rope_table_f32(
            prompt_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;
        let mut hidden = self.embed_tokens(&[&seq.cond_tokens])?;
        self.inject_reference_tokens(&mut hidden, 1, prompt_len, &seq, refs)?;
        let out_h = self.forward_hidden(
            &hidden,
            1,
            prompt_len,
            &rope,
            None,
            0,
            &seq.attn_segments,
            None,
        )?;
        let scores = self.project_last_logits(&out_h, 1, prompt_len)?;

        let mut best_ratio_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &tok_id) in sp.ratio_token_ids.iter().enumerate() {
            if let Some(&v) = scores.get(tok_id as usize)
                && v > best_val
            {
                best_val = v;
                best_ratio_idx = idx;
            }
        }
        let res = self
            .resolution_group
            .get(best_ratio_idx)
            .unwrap_or(self.resolution_group.data[0]);
        Ok((res.width, res.height))
    }

    /// Stage 3: Flow-matching denoising (`Distil`: 8-step MeanFlow CFG-free `batch=1`; `Base`:
    /// 50-step CFG `batch=2`) + 3D VAE decode.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        steps: usize,
        guidance: f32,
        seed: u64,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        self.paint_with_hires(prompt, refs, cot, size, None, steps, guidance, seed, on_step)
    }

    /// Stage 3 (+ optional Stage 4 Pass-2 hires refinement when `target_megapixels > Some(1.25)`).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_with_hires(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        target_megapixels: Option<f64>,
        steps: usize,
        guidance: f32,
        seed: u64,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        self.paint_with_hires_taps(
            prompt,
            refs,
            cot,
            size,
            target_megapixels,
            steps,
            guidance,
            seed,
            None,
            on_step,
        )
    }

    /// Stage 3/4 paint entrypoint with optional [`HunyuanParityTaps`] recording (`cr-420`).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_with_hires_taps(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        size: (usize, usize),
        target_megapixels: Option<f64>,
        steps: usize,
        guidance: f32,
        seed: u64,
        mut parity_taps: Option<&mut HunyuanParityTaps>,
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize, RoutingStats)> {
        let (tokenizer_owned, sp) = {
            let (t, s) = self.require_tokenizer()?;
            (t.clone(), s.clone())
        };
        let clamped_mp = target_megapixels
            .filter(|mp| mp.is_finite())
            .map(|mp| mp.clamp(HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_MAX_MEGAPIXELS));
        let run_hires = clamped_mp.is_some_and(|mp| mp > HUNYUAN_HIRES_THRESHOLD_MP);
        let pass2_steps = if run_hires {
            if self.config.use_meanflow {
                HUNYUAN_HIRES_DISTIL_STEPS
            } else {
                HUNYUAN_HIRES_INSTRUCT_STEPS
            }
        } else {
            0
        };

        let (target_w, target_h) = self.resolution_group.get_target_size(size.0, size.1);
        let (_, ratio_idx) = self
            .resolution_group
            .get_base_size_and_ratio_index(target_w, target_h);
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let lat_h = target_h / down_h;
        let lat_w = target_w / down_w;
        let gen_h = lat_h / self.config.patch_size;
        let gen_w = lat_w / self.config.patch_size;
        let gen_len = gen_h * gen_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;
        let elem_bytes = self.dtype.byte_size();
        let row_bytes = d * elem_bytes;

        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let seq = build_multimodal_sequence(
            &tokenizer_owned,
            &sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h,
                gen_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;

        let full_len = seq.cond_tokens.len();
        let gen_ts_idx = seq.gen_timestep_index.expect("paint has gen_timestep_index");
        let gen_range = seq
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .clone();
        let num_special = gen_range.start - gen_ts_idx;
        let tail_len = num_special + gen_len;

        let rope_full = build_2d_rope_table_f32(
            full_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
        )?;
        let rope_tail = rope_full.slice(gen_ts_idx..gen_range.end)?;
        let tail_segments = vec![
            AttnSegment {
                start: 0,
                end: num_special,
                bidirectional: false,
            },
            AttnSegment {
                start: num_special,
                end: tail_len,
                bidirectional: true,
            },
        ];

        let mut kv_cache = HunyuanKvCache::allocate(
            self.config.num_hidden_layers,
            cfg_factor,
            full_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            self.dtype,
        );

        let mut latents_f32 = Noise::torch_cpu(seed).randn_f32(lat_c * lat_h * lat_w);
        let mut base_hidden = if cfg_factor == 1 {
            self.embed_tokens(&[&seq.cond_tokens])?
        } else {
            let uncond = seq.uncond_tokens.as_deref().unwrap();
            self.embed_tokens(&[&seq.cond_tokens, uncond])?
        };
        self.inject_reference_tokens(&mut base_hidden, cfg_factor, full_len, &seq, refs)?;

        let sampler = FlowMatchDiscreteSampler::new(steps, HUNYUAN_FLOW_SHIFT);
        let pass1_steps = sampler.steps();
        let total_steps = pass1_steps + pass2_steps;
        let mut stats = RoutingStats::default();
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());

        for step_idx in 0..pass1_steps {
            self.check_cancelled()?;
            let step_t0 = Instant::now();
            let t_val = sampler.timestep(step_idx);
            let ts_batch = vec![t_val; cfg_factor];
            let ts_r_batch = self
                .config
                .use_meanflow
                .then(|| vec![sampler.timestep_r(step_idx); cfg_factor]);
            let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);

            let lat_single = encode_f32_slice(&latents_f32, self.dtype)
                .map_err(|e| Error::Config(e.to_string()))?;
            let lat_in = if cfg_factor == 1 {
                lat_single
            } else {
                let mut doubled = Vec::with_capacity(lat_single.len() * 2);
                doubled.extend_from_slice(&lat_single);
                doubled.extend_from_slice(&lat_single);
                doubled
            };

            let img_seq = self.run_patch_embed(lat_in, cfg_factor, gen_h, gen_w, &ts_batch)?;
            let t_tok = self.run_timestep_embedder("timestep_emb", &ts_batch)?;
            let g_tok = match &guidance_batch {
                Some(gv) => Some(self.run_timestep_embedder("guidance_emb", gv)?),
                None => None,
            };
            let tr_tok = match &ts_r_batch {
                Some(trv) => Some(self.run_timestep_embedder("timestep_r_emb", trv)?),
                None => None,
            };

            let (hidden_out, out_seq_len, img_slice_start) = if step_idx == 0 {
                let mut h_step0 = base_hidden.clone();
                let gen_indices: Vec<usize> = gen_range.clone().collect();
                for bi in 0..cfg_factor {
                    let t_row = &t_tok[bi * row_bytes..(bi + 1) * row_bytes];
                    scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[gen_ts_idx], t_row);
                    if let (Some(gi), Some(gt)) = (seq.guidance_index, &g_tok) {
                        let g_row = &gt[bi * row_bytes..(bi + 1) * row_bytes];
                        scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[gi], g_row);
                    }
                    if let (Some(tri), Some(trt)) = (seq.gen_timestep_r_index, &tr_tok) {
                        let tr_row = &trt[bi * row_bytes..(bi + 1) * row_bytes];
                        scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[tri], tr_row);
                    }
                    let img_row = &img_seq[bi * gen_len * row_bytes..(bi + 1) * gen_len * row_bytes];
                    scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &gen_indices, img_row);
                }
                let out_h = self.forward_hidden(
                    &h_step0,
                    cfg_factor,
                    full_len,
                    &rope_full,
                    Some(&mut kv_cache),
                    0,
                    &seq.attn_segments,
                    Some(&mut stats),
                )?;
                (out_h, full_len, gen_range.start)
            } else {
                let mut tail_in = Vec::with_capacity(cfg_factor * tail_len * row_bytes);
                for bi in 0..cfg_factor {
                    tail_in.extend_from_slice(&t_tok[bi * row_bytes..(bi + 1) * row_bytes]);
                    if let Some(ref gt) = g_tok {
                        tail_in.extend_from_slice(&gt[bi * row_bytes..(bi + 1) * row_bytes]);
                    }
                    if let Some(ref trt) = tr_tok {
                        tail_in.extend_from_slice(&trt[bi * row_bytes..(bi + 1) * row_bytes]);
                    }
                    tail_in.extend_from_slice(
                        &img_seq[bi * gen_len * row_bytes..(bi + 1) * gen_len * row_bytes],
                    );
                }
                let out_h = self.forward_hidden(
                    &tail_in,
                    cfg_factor,
                    tail_len,
                    &rope_tail,
                    Some(&mut kv_cache),
                    gen_ts_idx,
                    &tail_segments,
                    Some(&mut stats),
                )?;
                (out_h, tail_len, num_special)
            };

            let mut img_hidden = vec![0u8; cfg_factor * gen_len * row_bytes];
            for bi in 0..cfg_factor {
                let s_off = (bi * out_seq_len + img_slice_start) * row_bytes;
                let d_off = bi * gen_len * row_bytes;
                img_hidden[d_off..d_off + gen_len * row_bytes]
                    .copy_from_slice(&hidden_out[s_off..s_off + gen_len * row_bytes]);
            }

            let pred_f32 = self.run_final_layer(&img_hidden, cfg_factor, gen_h, gen_w, &ts_batch)?;
            let v_pred = if cfg_distilled {
                pred_f32
            } else {
                let half = pred_f32.len() / 2;
                let mut blended = vec![0.0_f32; half];
                cfg_blend_slice_f32(
                    CfgArgs {
                        cond: &pred_f32[..half],
                        uncond: &pred_f32[half..],
                        scale: guidance,
                    },
                    &mut blended,
                )?;
                blended
            };
            if step_idx == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                taps.v_step0 = Some((vec![1, lat_c, lat_h, lat_w], v_pred.clone()));
            }

            let dt = sampler.dt(step_idx);
            for (z, &v) in latents_f32.iter_mut().zip(v_pred.iter()) {
                *z += dt * v;
            }

            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(step_idx, total_steps, step_ms);
            if step_idx + 1 < pass1_steps {
                self.maybe_yield_at_step(step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        drop(kv_cache);
        drop(base_hidden);
        drop(rope_full);
        drop(rope_tail);
        self.backend.drain_and_release_ephemeral();

        if let Some(taps) = parity_taps {
            taps.latent_final = Some((vec![1, lat_c, lat_h, lat_w], latents_f32.clone()));
        }
        let dec_f32 = self.decode_vae_f32(&latents_f32, 1, lat_h, lat_w)?;
        let base_rgb = decoded_chw_to_rgb8(&dec_f32, target_w, target_h);

        let Some(mp) = clamped_mp.filter(|&mp| mp > HUNYUAN_HIRES_THRESHOLD_MP) else {
            return Ok((base_rgb, target_w, target_h, stats));
        };

        let align = down_w.max(down_h);
        let (hi_w, hi_h) = compute_hires_canvas_size(target_w, target_h, mp, align);
        if hi_w == target_w && hi_h == target_h {
            return Ok((base_rgb, target_w, target_h, stats));
        }

        let hi_rgb = resize_lanczos3_rgb8(
            &base_rgb,
            target_w,
            target_h,
            hi_w,
            hi_h,
            RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(format!("Hunyuan hires Lanczos-3 upscale failed: {e}")))?;
        let hi_chw = rgb8_to_nchw_neg1_1(&hi_rgb, hi_w as u32, hi_h as u32)
            .map_err(|e| Error::Config(format!("Hunyuan hires RGB->NCHW failed: {e}")))?;

        let z0_up_host = self.encode_vae_tiled_f32(&hi_chw, 1, hi_h, hi_w, None)?;
        self.backend.drain_and_release_ephemeral();

        let (final_rgb, out_w, out_h) = if mp <= HUNYUAN_TILED_THRESHOLD_MP {
            self.refine_pass2_full_frame(
                prompt,
                refs,
                cot,
                ratio_idx,
                (gen_h, gen_w),
                hi_w,
                hi_h,
                &z0_up_host,
                guidance,
                seed,
                pass1_steps,
                total_steps,
                &mut stats,
                &mut on_step,
            )?
        } else {
            self.refine_pass2_tiled_multidiffusion(
                prompt,
                refs,
                cot,
                ratio_idx,
                hi_w,
                hi_h,
                &z0_up_host,
                guidance,
                seed,
                pass1_steps,
                total_steps,
                &mut stats,
                &mut on_step,
            )?
        };

        Ok((final_rgb, out_w, out_h, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_pass2_full_frame(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        ratio_idx: usize,
        base_gen_hw: (usize, usize),
        hi_w: usize,
        hi_h: usize,
        z0_up_host: &[f32],
        guidance: f32,
        seed: u64,
        pass1_steps: usize,
        total_steps: usize,
        stats: &mut RoutingStats,
        on_step: &mut impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize)> {
        let (tokenizer_owned, sp) = {
            let (t, s) = self.require_tokenizer()?;
            (t.clone(), s.clone())
        };
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let hi_lat_h = hi_h / down_h;
        let hi_lat_w = hi_w / down_w;
        let hi_gen_h = hi_lat_h / self.config.patch_size;
        let hi_gen_w = hi_lat_w / self.config.patch_size;
        let gen_len = hi_gen_h * hi_gen_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;
        let elem_bytes = self.dtype.byte_size();
        let row_bytes = d * elem_bytes;
        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let (t_start, refine_steps) = if self.config.use_meanflow {
            (HUNYUAN_HIRES_DISTIL_T_START, HUNYUAN_HIRES_DISTIL_STEPS)
        } else {
            (HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_INSTRUCT_STEPS)
        };
        let shift_hi = HUNYUAN_FLOW_SHIFT * ((gen_len as f64) / 4096.0).max(1.0).sqrt();
        let sigmas_hi = inverse_rational_shift_schedule(t_start, shift_hi, refine_steps);
        let sampler_hi = FlowMatchDiscreteSampler::from_sigmas(&sigmas_hi, shift_hi);

        let seq = build_multimodal_sequence(
            &tokenizer_owned,
            &sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h: hi_gen_h,
                gen_w: hi_gen_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;
        let full_len = seq.cond_tokens.len();
        let gen_ts_idx = seq.gen_timestep_index.expect("paint has gen_timestep_index");
        let gen_range = seq
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .clone();
        let num_special = gen_range.start - gen_ts_idx;
        let tail_len = num_special + gen_len;

        let rope_full = build_2d_rope_table_scaled_f32(
            full_len,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &seq.rope_slices,
            Some(base_gen_hw),
        )?;
        let rope_tail = rope_full.slice(gen_ts_idx..gen_range.end)?;
        let tail_segments = vec![
            AttnSegment {
                start: 0,
                end: num_special,
                bidirectional: false,
            },
            AttnSegment {
                start: num_special,
                end: tail_len,
                bidirectional: true,
            },
        ];

        let mut kv_cache = HunyuanKvCache::allocate(
            self.config.num_hidden_layers,
            cfg_factor,
            full_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            self.dtype,
        );

        let eps_hi = Noise::torch_cpu(seed.wrapping_add(PASS2_SEED_SALT))
            .randn_f32(lat_c * hi_lat_h * hi_lat_w);
        let t0 = sampler_hi.sigmas[0];
        let one_minus_t0 = 1.0 - t0;
        let mut latents_f32: Vec<f32> = z0_up_host
            .iter()
            .zip(eps_hi.iter())
            .map(|(&z0, &e)| one_minus_t0 * z0 + t0 * e)
            .collect();

        let mut base_hidden = if cfg_factor == 1 {
            self.embed_tokens(&[&seq.cond_tokens])?
        } else {
            let uncond = seq.uncond_tokens.as_deref().unwrap();
            self.embed_tokens(&[&seq.cond_tokens, uncond])?
        };
        self.inject_reference_tokens(&mut base_hidden, cfg_factor, full_len, &seq, refs)?;

        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());
        for step_idx in 0..sampler_hi.steps() {
            self.check_cancelled()?;
            let step_t0 = Instant::now();
            let t_val = sampler_hi.timestep(step_idx);
            let ts_batch = vec![t_val; cfg_factor];
            let ts_r_batch = self
                .config
                .use_meanflow
                .then(|| vec![sampler_hi.timestep_r(step_idx); cfg_factor]);
            let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);

            let lat_single = encode_f32_slice(&latents_f32, self.dtype)
                .map_err(|e| Error::Config(e.to_string()))?;
            let lat_in = if cfg_factor == 1 {
                lat_single
            } else {
                let mut doubled = Vec::with_capacity(lat_single.len() * 2);
                doubled.extend_from_slice(&lat_single);
                doubled.extend_from_slice(&lat_single);
                doubled
            };

            let img_seq = self.run_patch_embed(lat_in, cfg_factor, hi_gen_h, hi_gen_w, &ts_batch)?;
            let t_tok = self.run_timestep_embedder("timestep_emb", &ts_batch)?;
            let g_tok = match &guidance_batch {
                Some(gv) => Some(self.run_timestep_embedder("guidance_emb", gv)?),
                None => None,
            };
            let tr_tok = match &ts_r_batch {
                Some(trv) => Some(self.run_timestep_embedder("timestep_r_emb", trv)?),
                None => None,
            };

            let (hidden_out, out_seq_len, img_slice_start) = if step_idx == 0 {
                let mut h_step0 = base_hidden.clone();
                let gen_indices: Vec<usize> = gen_range.clone().collect();
                for bi in 0..cfg_factor {
                    let t_row = &t_tok[bi * row_bytes..(bi + 1) * row_bytes];
                    scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[gen_ts_idx], t_row);
                    if let (Some(gi), Some(gt)) = (seq.guidance_index, &g_tok) {
                        let g_row = &gt[bi * row_bytes..(bi + 1) * row_bytes];
                        scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[gi], g_row);
                    }
                    if let (Some(tri), Some(trt)) = (seq.gen_timestep_r_index, &tr_tok) {
                        let tr_row = &trt[bi * row_bytes..(bi + 1) * row_bytes];
                        scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &[tri], tr_row);
                    }
                    let img_row = &img_seq[bi * gen_len * row_bytes..(bi + 1) * gen_len * row_bytes];
                    scatter_rows_bytes(&mut h_step0, bi, full_len, d, elem_bytes, &gen_indices, img_row);
                }
                let out_h = self.forward_hidden(
                    &h_step0,
                    cfg_factor,
                    full_len,
                    &rope_full,
                    Some(&mut kv_cache),
                    0,
                    &seq.attn_segments,
                    Some(&mut *stats),
                )?;
                (out_h, full_len, gen_range.start)
            } else {
                let mut tail_in = Vec::with_capacity(cfg_factor * tail_len * row_bytes);
                for bi in 0..cfg_factor {
                    tail_in.extend_from_slice(&t_tok[bi * row_bytes..(bi + 1) * row_bytes]);
                    if let Some(ref gt) = g_tok {
                        tail_in.extend_from_slice(&gt[bi * row_bytes..(bi + 1) * row_bytes]);
                    }
                    if let Some(ref trt) = tr_tok {
                        tail_in.extend_from_slice(&trt[bi * row_bytes..(bi + 1) * row_bytes]);
                    }
                    tail_in.extend_from_slice(
                        &img_seq[bi * gen_len * row_bytes..(bi + 1) * gen_len * row_bytes],
                    );
                }
                let out_h = self.forward_hidden(
                    &tail_in,
                    cfg_factor,
                    tail_len,
                    &rope_tail,
                    Some(&mut kv_cache),
                    gen_ts_idx,
                    &tail_segments,
                    Some(&mut *stats),
                )?;
                (out_h, tail_len, num_special)
            };

            let mut img_hidden = vec![0u8; cfg_factor * gen_len * row_bytes];
            for bi in 0..cfg_factor {
                let s_off = (bi * out_seq_len + img_slice_start) * row_bytes;
                let d_off = bi * gen_len * row_bytes;
                img_hidden[d_off..d_off + gen_len * row_bytes]
                    .copy_from_slice(&hidden_out[s_off..s_off + gen_len * row_bytes]);
            }

            let pred_f32 =
                self.run_final_layer(&img_hidden, cfg_factor, hi_gen_h, hi_gen_w, &ts_batch)?;
            let mut v_pred = if cfg_distilled {
                pred_f32
            } else {
                let half = pred_f32.len() / 2;
                let mut blended = vec![0.0_f32; half];
                cfg_blend_slice_f32(
                    CfgArgs {
                        cond: &pred_f32[..half],
                        uncond: &pred_f32[half..],
                        scale: guidance,
                    },
                    &mut blended,
                )?;
                blended
            };

            let t_cur = f64::from(sampler_hi.sigmas[step_idx]);
            let lambda = hiflow_anchor_weight(
                t_cur,
                t_start,
                HUNYUAN_HIRES_HIFLOW_T_END,
                HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0,
            );
            if lambda > 0.0 {
                v_pred = hiflow_guide_velocity_host_f32(
                    &v_pred,
                    &latents_f32,
                    z0_up_host,
                    lat_c,
                    hi_lat_h,
                    hi_lat_w,
                    t_cur,
                    lambda,
                    0.0,
                );
            }

            let dt = sampler_hi.dt(step_idx);
            for (z, &v) in latents_f32.iter_mut().zip(v_pred.iter()) {
                *z += dt * v;
            }

            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(pass1_steps + step_idx, total_steps, step_ms);
            if step_idx + 1 < sampler_hi.steps() {
                self.maybe_yield_at_step(pass1_steps + step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        drop(kv_cache);
        drop(base_hidden);
        drop(rope_full);
        drop(rope_tail);
        self.backend.drain_and_release_ephemeral();

        let dec_f32 = self.decode_vae_tiled_f32(&latents_f32, 1, hi_lat_h, hi_lat_w)?;
        Ok((decoded_chw_to_rgb8(&dec_f32, hi_w, hi_h), hi_w, hi_h))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_pass2_tiled_multidiffusion(
        &mut self,
        prompt: &str,
        refs: &[EncodedReferenceImage],
        cot: Option<&str>,
        ratio_idx: usize,
        hi_w: usize,
        hi_h: usize,
        z0_up_host: &[f32],
        guidance: f32,
        seed: u64,
        pass1_steps: usize,
        total_steps: usize,
        stats: &mut RoutingStats,
        on_step: &mut impl FnMut(usize, usize, f64),
    ) -> Result<(Vec<u8>, usize, usize)> {
        let (tokenizer_owned, sp) = {
            let (t, s) = self.require_tokenizer()?;
            (t.clone(), s.clone())
        };
        let (down_h, down_w) = self.config.vae_downsample_factor;
        let hi_lat_h = hi_h / down_h;
        let hi_lat_w = hi_w / down_w;
        let lat_c = self.config.vae.latent_channels;
        let d = self.config.hidden_size;
        let row_bytes = d * self.dtype.byte_size();
        let cfg_distilled = self.config.cfg_distilled;
        let cfg_factor = if cfg_distilled { 1usize } else { 2usize };

        let (t_start, refine_steps) = if self.config.use_meanflow {
            (HUNYUAN_HIRES_DISTIL_T_START, HUNYUAN_HIRES_DISTIL_STEPS)
        } else {
            (HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_INSTRUCT_STEPS)
        };
        let sigmas_hi = inverse_rational_shift_schedule(t_start, HUNYUAN_FLOW_SHIFT, refine_steps);
        let sampler_hi = FlowMatchDiscreteSampler::from_sigmas(&sigmas_hi, HUNYUAN_FLOW_SHIFT);

        let y_ranges = compute_tile_ranges(
            hi_lat_h,
            HUNYUAN_HIRES_TILE_LATENT,
            HUNYUAN_HIRES_TILE_OVERLAP_LATENT,
        );
        let x_ranges = compute_tile_ranges(
            hi_lat_w,
            HUNYUAN_HIRES_TILE_LATENT,
            HUNYUAN_HIRES_TILE_OVERLAP_LATENT,
        );
        let max_tile_h = y_ranges.iter().map(|&(a, b)| b - a).max().unwrap_or(hi_lat_h);
        let max_tile_w = x_ranges.iter().map(|&(a, b)| b - a).max().unwrap_or(hi_lat_w);
        let max_tile_tokens = max_tile_h * max_tile_w;

        let seq_tpl = build_multimodal_sequence(
            &tokenizer_owned,
            &sp,
            &self.config,
            Some(UNIFIED_SYSTEM_PROMPT_EN.trim()),
            prompt,
            refs,
            cot,
            SequenceMode::Paint {
                gen_h: max_tile_h,
                gen_w: max_tile_w,
                ratio_idx,
            },
            !cfg_distilled,
        )?;
        let gen_ts_idx = seq_tpl
            .gen_timestep_index
            .expect("paint has gen_timestep_index");
        let gen_start = seq_tpl
            .gen_image_slice
            .as_ref()
            .expect("paint has gen_image_slice")
            .0
            .start;
        let num_special = gen_start - gen_ts_idx;

        let prefix_rope_slices: Vec<RopeImageSlice> = seq_tpl
            .rope_slices
            .iter()
            .filter(|sl| sl.range.end <= gen_ts_idx)
            .cloned()
            .collect();
        let prefix_full_attn: Vec<Range<usize>> =
            prefix_rope_slices.iter().map(|sl| sl.range.clone()).collect();
        let prefix_segments = build_attn_segments(gen_ts_idx, &prefix_full_attn);
        let rope_prefix = build_2d_rope_table_f32(
            gen_ts_idx,
            self.config.attention_head_dim,
            self.config.rope_theta,
            &prefix_rope_slices,
        )?;

        let mut tile_rope_tables = HashMap::new();
        for &(y0, y1) in &y_ranges {
            let th = y1 - y0;
            for &(x0, x1) in &x_ranges {
                let tw = x1 - x0;
                if tile_rope_tables.contains_key(&(th, tw)) {
                    continue;
                }
                let tile_tokens = th * tw;
                let tail_end = gen_ts_idx + num_special + tile_tokens;
                let mut tile_slices = prefix_rope_slices.clone();
                tile_slices.push(RopeImageSlice {
                    range: (gen_ts_idx + num_special)..tail_end,
                    grid_hw: (th, tw),
                });
                let rope_full_tile = build_2d_rope_table_f32(
                    tail_end,
                    self.config.attention_head_dim,
                    self.config.rope_theta,
                    &tile_slices,
                )?;
                tile_rope_tables.insert((th, tw), rope_full_tile.slice(gen_ts_idx..tail_end)?);
            }
        }

        let max_cache_len = gen_ts_idx + num_special + max_tile_tokens;
        let mut kv_cache = HunyuanKvCache::allocate(
            self.config.num_hidden_layers,
            cfg_factor,
            max_cache_len,
            self.config.num_key_value_heads,
            self.config.attention_head_dim,
            self.dtype,
        );
        {
            let mut prefix_hidden = if cfg_factor == 1 {
                self.embed_tokens(&[&seq_tpl.cond_tokens[..gen_ts_idx]])?
            } else {
                let uncond = seq_tpl.uncond_tokens.as_deref().unwrap();
                self.embed_tokens(&[&seq_tpl.cond_tokens[..gen_ts_idx], &uncond[..gen_ts_idx]])?
            };
            self.inject_reference_tokens(&mut prefix_hidden, cfg_factor, gen_ts_idx, &seq_tpl, refs)?;
            let _ = self.forward_hidden(
                &prefix_hidden,
                cfg_factor,
                gen_ts_idx,
                &rope_prefix,
                Some(&mut kv_cache),
                0,
                &prefix_segments,
                Some(&mut *stats),
            )?;
        }

        let eps_hi = Noise::torch_cpu(seed.wrapping_add(PASS2_SEED_SALT))
            .randn_f32(lat_c * hi_lat_h * hi_lat_w);
        let t0 = sampler_hi.sigmas[0];
        let one_minus_t0 = 1.0 - t0;
        let mut latents_host: Vec<f32> = z0_up_host
            .iter()
            .zip(eps_hi.iter())
            .map(|(&z0, &e)| one_minus_t0 * z0 + t0 * e)
            .collect();

        let hw = hi_lat_h * hi_lat_w;
        let _yield_loop_guard = self.yield_gate.as_ref().map(|g| g.enter_loop());
        for step_idx in 0..sampler_hi.steps() {
            self.check_cancelled()?;
            let step_t0 = Instant::now();
            let t_val = sampler_hi.timestep(step_idx);
            let ts_batch = vec![t_val; cfg_factor];
            let ts_r_batch = self
                .config
                .use_meanflow
                .then(|| vec![sampler_hi.timestep_r(step_idx); cfg_factor]);
            let guidance_batch = cfg_distilled.then(|| vec![1000.0 * guidance; cfg_factor]);
            let t_cur = f64::from(sampler_hi.sigmas[step_idx]);
            let lambda = hiflow_anchor_weight(
                t_cur,
                t_start,
                HUNYUAN_HIRES_HIFLOW_T_END,
                HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0,
            );

            let mut v_acc = vec![0.0_f64; lat_c * hw];
            let mut w_acc = vec![0.0_f64; hw];

            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let top_ov = if yi > 0 { y_ranges[yi - 1].1.saturating_sub(y0) } else { 0 };
                let bot_ov = if yi + 1 < y_ranges.len() { y1.saturating_sub(y_ranges[yi + 1].0) } else { 0 };
                let wy = raised_cosine_tile_weight_1d(th, top_ov, bot_ov);

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    self.check_cancelled()?;
                    let tw = x1 - x0;
                    let left_ov = if xi > 0 { x_ranges[xi - 1].1.saturating_sub(x0) } else { 0 };
                    let right_ov = if xi + 1 < x_ranges.len() { x1.saturating_sub(x_ranges[xi + 1].0) } else { 0 };
                    let wx = raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

                    let tile_tokens = th * tw;
                    let tail_len = num_special + tile_tokens;
                    let tail_segments = [
                        AttnSegment {
                            start: 0,
                            end: num_special,
                            bidirectional: false,
                        },
                        AttnSegment {
                            start: num_special,
                            end: tail_len,
                            bidirectional: true,
                        },
                    ];
                    let rope_tail = tile_rope_tables[&(th, tw)].clone();

                    let tile_zt =
                        extract_chw_tile(&latents_host, lat_c, hi_lat_h, hi_lat_w, y0, y1, x0, x1);
                    let lat_single = encode_f32_slice(&tile_zt, self.dtype)
                        .map_err(|e| Error::Config(e.to_string()))?;
                    let lat_in = if cfg_factor == 1 {
                        lat_single
                    } else {
                        let mut doubled = Vec::with_capacity(lat_single.len() * 2);
                        doubled.extend_from_slice(&lat_single);
                        doubled.extend_from_slice(&lat_single);
                        doubled
                    };

                    let img_seq = self.run_patch_embed(lat_in, cfg_factor, th, tw, &ts_batch)?;
                    let t_tok = self.run_timestep_embedder("timestep_emb", &ts_batch)?;
                    let g_tok = match &guidance_batch {
                        Some(gv) => Some(self.run_timestep_embedder("guidance_emb", gv)?),
                        None => None,
                    };
                    let tr_tok = match &ts_r_batch {
                        Some(trv) => Some(self.run_timestep_embedder("timestep_r_emb", trv)?),
                        None => None,
                    };

                    let mut tail_in = Vec::with_capacity(cfg_factor * tail_len * row_bytes);
                    for bi in 0..cfg_factor {
                        tail_in.extend_from_slice(&t_tok[bi * row_bytes..(bi + 1) * row_bytes]);
                        if let Some(ref gt) = g_tok {
                            tail_in.extend_from_slice(&gt[bi * row_bytes..(bi + 1) * row_bytes]);
                        }
                        if let Some(ref trt) = tr_tok {
                            tail_in.extend_from_slice(&trt[bi * row_bytes..(bi + 1) * row_bytes]);
                        }
                        tail_in.extend_from_slice(
                            &img_seq
                                [bi * tile_tokens * row_bytes..(bi + 1) * tile_tokens * row_bytes],
                        );
                    }

                    let hidden_out = self.forward_hidden(
                        &tail_in,
                        cfg_factor,
                        tail_len,
                        &rope_tail,
                        Some(&mut kv_cache),
                        gen_ts_idx,
                        &tail_segments,
                        Some(&mut *stats),
                    )?;

                    let mut img_hidden = vec![0u8; cfg_factor * tile_tokens * row_bytes];
                    for bi in 0..cfg_factor {
                        let s_off = (bi * tail_len + num_special) * row_bytes;
                        let d_off = bi * tile_tokens * row_bytes;
                        img_hidden[d_off..d_off + tile_tokens * row_bytes]
                            .copy_from_slice(&hidden_out[s_off..s_off + tile_tokens * row_bytes]);
                    }
                    let pred_f32 =
                        self.run_final_layer(&img_hidden, cfg_factor, th, tw, &ts_batch)?;
                    let mut v_tile = if cfg_distilled {
                        pred_f32
                    } else {
                        let half = pred_f32.len() / 2;
                        let mut blended = vec![0.0_f32; half];
                        cfg_blend_slice_f32(
                            CfgArgs {
                                cond: &pred_f32[..half],
                                uncond: &pred_f32[half..],
                                scale: guidance,
                            },
                            &mut blended,
                        )?;
                        blended
                    };

                    if lambda > 0.0 {
                        let tile_z0 =
                            extract_chw_tile(z0_up_host, lat_c, hi_lat_h, hi_lat_w, y0, y1, x0, x1);
                        v_tile = hiflow_guide_velocity_host_f32(
                            &v_tile, &tile_zt, &tile_z0, lat_c, th, tw, t_cur, lambda, 0.0,
                        );
                    }

                    accumulate_tiled_velocity_f64(
                        &mut v_acc, &mut w_acc, &v_tile, lat_c, hi_lat_h, hi_lat_w, y0, x0, th, tw,
                        &wy, &wx,
                    );
                }
            }

            let dt = sampler_hi.dt(step_idx);
            for c in 0..lat_c {
                let plane = c * hw;
                for p in 0..hw {
                    let v_blended = (v_acc[plane + p] / w_acc[p]) as f32;
                    latents_host[plane + p] += dt * v_blended;
                }
            }
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            on_step(pass1_steps + step_idx, total_steps, step_ms);
            if step_idx + 1 < sampler_hi.steps() {
                self.maybe_yield_at_step(pass1_steps + step_idx)?;
            }
        }
        drop(_yield_loop_guard);

        drop(kv_cache);
        drop(tile_rope_tables);
        drop(rope_prefix);
        self.backend.drain_and_release_ephemeral();

        let dec_f32 = self.decode_vae_tiled_f32(&latents_host, 1, hi_lat_h, hi_lat_w)?;
        Ok((decoded_chw_to_rgb8(&dec_f32, hi_w, hi_h), hi_w, hi_h))
    }

    /// Execute the full 3-stage `Hunyuan-Image-3` pipeline (`think` -> `pick_size` -> `paint`).
    pub fn generate_image(
        &mut self,
        opts: &HunyuanGenerateOptions,
        on_token: impl FnMut(usize),
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<HunyuanGenerateOutput> {
        self.generate_image_with_taps(opts, None, on_token, on_step)
    }

    /// Execute the full 3-stage pipeline with optional [`HunyuanParityTaps`] capture (`cr-420`).
    pub fn generate_image_with_taps(
        &mut self,
        opts: &HunyuanGenerateOptions,
        parity_taps: Option<&mut HunyuanParityTaps>,
        mut on_token: impl FnMut(usize),
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<HunyuanGenerateOutput> {
        let rendered_prompt = opts.prompt.clone();
        let refs = self.encode_references(&opts.pictures, opts.seed)?;

        let mut size = opts.target_size;
        let mut cot = None;
        let mut think_routing = RoutingStats::default();

        if opts.prompt_upsampling {
            let (cot_text, picked, t_stats) = self.think(
                &rendered_prompt,
                &refs,
                opts.seed,
                size.is_none(),
                opts.max_new_tokens,
                &mut on_token,
            )?;
            think_routing = t_stats;
            if size.is_none() {
                size = picked;
            }
            cot = Some(cot_text);
        }

        let final_size = match size {
            Some(sz) => sz,
            None => self.pick_size(&rendered_prompt, &refs)?,
        };

        let (rgb, width, height, denoise_routing) = self.paint_with_hires_taps(
            &rendered_prompt,
            &refs,
            cot.as_deref(),
            final_size,
            opts.target_megapixels,
            opts.steps,
            opts.guidance,
            opts.seed,
            parity_taps,
            &mut on_step,
        )?;
        let caption = extract_recaption(cot.as_deref(), &rendered_prompt);
        Ok(HunyuanGenerateOutput {
            rgb,
            width,
            height,
            seed: opts.seed,
            caption,
            cot,
            think_routing,
            denoise_routing,
        })
    }
}
