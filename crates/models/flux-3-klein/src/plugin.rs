//! Thin `ModelPlugin` and warm `ModelSession` adapter for FLUX.3 Image Klein (`_/flux.3-klein`),
//! delegating planning, residency, graph capture, and execution directly to `strassen::author` +
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::adapter::{LoraDelta, LoraSet, canonicalize_module_key};
use strassen::author::{
    AuthorError, MemoryWeightResolver, WeightResolver, checkpoint_weight_encoding, decode_f32_slice,
    encode_f32_slice, read_checkpoint_weight,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::{FlowMatchShift, TimestepSchedule, f32_to_bf16_bits, img2img_init};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OomStepDownRunner, OpGraph, PlanError, PlanLadder, ResidencyMode, StepDownAttempt,
    StepDownOutcome, StepDownReceipt, ValId, WeightByteSource, WeightEncoding,
};
use strassen::noise::Noise;
use strassen::{DType, DenoiseGeometry};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeTileConfig};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::media::probe_staged_image_dims;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance, take_wire_field};
use strassen_model::{
    BoundReferenceRecord, ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin,
    PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest,
    VRAM_BUDGET_BYTES_RESOURCE_KEY, VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots,
    decode_staged_image_rgb,
};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS,
    FLUX3_TEXT_MAX_LAYER, FLUX3_UPSCALE_DEFAULT_DENOISE, Flux3KleinConfig, default_guidance,
    default_steps, truncate_schedule_for_denoise,
};
use crate::layout::{
    Flux3Region, crop_rgba8, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgb, prepare_single_reference_rgb, reference_canvas,
    resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size,
};
use crate::model::{
    derive_manifest_from_author_forward, encode_rope_tables_f32, joint_position_ids,
    record_flux3_cached_step_graph, record_flux3_conditions_graph, record_flux3_klein_graph,
    synthetic_tensor_values, timestep_sinusoidal_bytes,
};

pub type Flux3GenerateInputs = GenerateInput;
pub type Flux3GenerateInputsFields = GenerateInputFields;

// ============================================================================
// Normalized Request & Canonical Qwen3-VL Text Encode Builder
// ============================================================================

#[derive(Debug, Clone)]
struct PreparedReference {
    key: String,
    media: StagedMedia,
    is_edit: bool,
    placement_box: Option<[f64; 4]>,
}

#[derive(Debug, Clone)]
struct NormalizedFlux3Request {
    entrypoint: String,
    prompt_text: String,
    negative_prompt: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    guidance_scale: f32,
    seed: u64,
    num_images: u32,
    turbo: bool,
    upscale: bool,
    denoise: f64,
    prompt_drafting: bool,
    has_edit_target: bool,
    references: Vec<PreparedReference>,
    init_image: Option<StagedMedia>,
    regions: Vec<Flux3Region>,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedFlux3Request {
    fn has_placed_references(&self) -> bool {
        self.references.iter().any(|r| r.placement_box.is_some())
    }

    fn effective_prompt(&self) -> String {
        let boxes: Vec<Option<[f64; 4]>> = self.references.iter().map(|r| r.placement_box).collect();
        resolve_flux3_effective_prompt(&self.prompt_text, &boxes, !self.references.is_empty(), &self.regions)
    }
}

/// Canonical Qwen3-VL-4B [`TextEncodeRequest`] for FLUX.3 Klein (layers `[4..=32]`,
/// `pad_multiple = 80`, `max_tokens = 4096`, `max_layer = 32`).
pub fn flux3_klein_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let mut req = TextEncodeRequest::new(formatted, FLUX3_MAX_TEXT_TOKENS)
        .with_layer_indices(FLUX3_TEXT_LAYERS.iter().map(|&l| l as i32).collect())
        .with_pad_multiple(FLUX3_PAD_MULTIPLE)
        .with_max_layer(FLUX3_TEXT_MAX_LAYER)
        .with_hf_hidden_state_index(true)
        .with_concat_layers(true)
        .with_chat_template_tokens(false, true);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

#[derive(Default)]
struct RenderOptions {
    init_image: Option<StagedMedia>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    turbo: bool,
    upscale: bool,
    denoise_opt: Option<f64>,
}

fn finalize_normalized_request(
    entrypoint: &str,
    fields: GenerateInputFields,
    options: RenderOptions,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let GenerateInputFields {
        mut prompt, aspect_ratio, megapixels, seed: seed_opt, steps: steps_opt,
        guidance: guidance_opt, boxes, regions: raw_regions, prompt_drafting, negative_prompt,
    } = fields;
    let RenderOptions { init_image, width_opt, height_opt, turbo, upscale, denoise_opt } = options;

    let has_edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let mut references: Vec<PreparedReference> = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(idx, r)| PreparedReference {
            key: r.name, media: r.media, placement_box: None, is_edit: idx == 0 && has_edit,
        })
        .collect();
    for (k, raw_coords) in boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}"))
            .map_err(ModelError::InvalidInput)?;
        let idx = references
            .iter()
            .position(|r| !r.key.is_empty() && r.key == k)
            .or_else(|| k.strip_prefix("ref_image_").and_then(|s| s.parse::<usize>().ok()).filter(|&i| i < references.len()))
            .or_else(|| k.strip_prefix("image_").and_then(|s| s.parse::<usize>().ok()).and_then(|n| n.checked_sub(1)).filter(|&i| i < references.len()))
            .ok_or_else(|| ModelError::InvalidInput(format!("FLUX.3 Klein `boxes` key {k:?} does not match any reference image")))?;
        references[idx].placement_box = Some(norm_box);
    }

    let regions = match raw_regions {
        Some(raw) => parse_flux3_regions(&raw).map_err(ModelError::InvalidInput)?,
        None => Vec::new(),
    };
    let denoise = denoise_strength(denoise_opt)?.unwrap_or(if upscale { FLUX3_UPSCALE_DEFAULT_DENOISE } else { 1.0 });
    let target_mp = megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS);
    let (rw, rh) = aspect_ratio.as_ref().map_or((1, 1), |ar: &AspectRatio| {
        ((ar.width_part() * 1000.0).round().max(1.0) as u32, (ar.height_part() * 1000.0).round().max(1.0) as u32)
    });
    let (ar_w, ar_h) = resolve_flux3_klein_size(rw, rh, target_mp).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let explicit_dimensions = width_opt.is_some() || height_opt.is_some() || aspect_ratio.is_some();
    let (width, height) = if width_opt.is_some() || height_opt.is_some() {
        let (req_w, req_h) = (u64::from(width_opt.unwrap_or(ar_w)), u64::from(height_opt.unwrap_or(ar_h)));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput("`width` and `height` must be positive integers".into()));
        }
        let (sw, sh, warning) = SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE).snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size", "kind": "adjusted", "requested": format!("{req_w}x{req_h}"),
                "applied": format!("{sw}x{sh}"), "reason": msg, "source": "handler",
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    Ok(NormalizedFlux3Request {
        entrypoint: entrypoint.to_owned(),
        prompt_text: prompt.text,
        negative_prompt: negative_prompt.unwrap_or_default(),
        width,
        height,
        aspect_ratio: aspect_ratio.map(|a| a.as_str().to_owned()),
        megapixels,
        explicit_dimensions,
        steps: bounded_steps(steps_opt, default_steps(&meta.variant_name, turbo), FLUX3_BASE_MAX_STEPS as i64)?,
        guidance_scale: image_guidance(guidance_opt, default_guidance(&meta.variant_name, turbo))?,
        seed: seed_opt.unwrap_or(42),
        num_images: 1,
        turbo,
        upscale,
        denoise,
        prompt_drafting,
        has_edit_target: !upscale && references.first().is_some_and(|r| r.is_edit),
        references,
        init_image,
        regions,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 { return 0; }
    u64::from(width.div_ceil(FLUX3_PATCH_PX))
        .saturating_mul(u64::from(height.div_ceil(FLUX3_PATCH_PX)))
        .saturating_mul(u64::from(ref_count))
        .min(u64::from(u32::MAX)) as u32
}

fn flux3_conditioning_ref_count(req: &NormalizedFlux3Request) -> u32 {
    (req.references.len() + usize::from(req.upscale && req.references.is_empty() && req.init_image.is_some())) as u32
}

fn build_prepared_invocation(req: NormalizedFlux3Request, meta: &PrepareMeta) -> PreparedInvocation {
    let mut features = BTreeMap::from([
        ("width".into(), Value::from(req.width)),
        ("height".into(), Value::from(req.height)),
        ("steps".into(), Value::from(req.steps)),
        ("guidance_scale".into(), Value::from(req.guidance_scale)),
        ("seed".into(), Value::from(req.seed)),
        ("num_images".into(), Value::from(req.num_images)),
        ("turbo".into(), Value::from(req.turbo)),
        ("block_count".into(), Value::from(meta.block_count)),
        ("prompt_drafting".into(), Value::from(req.prompt_drafting)),
        ("output_format".into(), Value::from(req.output_format.as_str())),
        ("reference_count".into(), Value::from(req.references.len())),
    ]);
    if let Some(ref ar) = req.aspect_ratio { features.insert("aspect_ratio".into(), Value::from(ar.as_str())); }
    if let Some(ref mode) = meta.residency_mode { features.insert("residency_mode".into(), mode.clone()); }
    if req.upscale {
        features.insert("upscale".into(), Value::from(true));
        features.insert("denoise".into(), Value::from(req.denoise));
    }
    if req.has_edit_target { features.insert("edit_preserve".into(), Value::from(true)); }

    let geometry = DenoiseGeometry::image(req.width, req.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(req.width, req.height, flux3_conditioning_ref_count(&req)));
    let text_pre_encode = Some(flux3_klein_text_encode_request(&req.effective_prompt(), None));
    let (entrypoint, adjustments, turbo) = (req.entrypoint.clone(), req.adjustments.clone(), req.turbo);
    PreparedInvocation {
        entrypoint, request: Box::new(req), features, geometry: Some(geometry), adjustments,
        text_pre_encode, turbo, variant_override: None, lora_activations: BTreeMap::new(),
        session_key_tags: BTreeMap::new(),
    }
}

// ============================================================================
// Unified Checkpoint / Memory WeightByteSource with Runtime LoRA Overlay
// ============================================================================

enum BaseWeightStore {
    Checkpoint { checkpoint: Arc<Checkpoint>, component: String, key_map: BTreeMap<String, String> },
    Memory(BTreeMap<String, Vec<u8>>),
}

struct KleinWeightSource {
    base: BaseWeightStore,
    encodings: BTreeMap<String, WeightEncoding>,
    loras: Arc<RwLock<Arc<LoraSet>>>,
}

impl WeightByteSource for KleinWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let base_bytes = match &self.base {
            BaseWeightStore::Checkpoint { checkpoint, component, key_map } => {
                let phys = key_map.get(key).map(String::as_str).unwrap_or(key);
                read_checkpoint_weight(checkpoint, component, phys)?
            }
            BaseWeightStore::Memory(map) => map.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(), key: key.to_owned(),
            })?,
        };
        let Some(module_key) = key.strip_suffix(".weight") else { return Ok(base_bytes); };
        let loras = self.loras.read().unwrap_or_else(|e| e.into_inner());
        if loras.is_empty() { return Ok(base_bytes); }
        let deltas = loras.deltas_for(module_key);
        if deltas.is_empty() { return Ok(base_bytes); }
        let dtype = match self.encodings.get(key).copied().unwrap_or(WeightEncoding::Bf16) {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::F16 => DType::Fp16,
            WeightEncoding::Bf16 => DType::Bf16,
            other => return Err(ExecError::Backend { context: key.to_owned(), detail: format!("unsupported LoRA encoding {other}") }),
        };
        apply_lora_deltas_bytes(&base_bytes, dtype, &deltas)
    }
}

fn apply_lora_deltas_bytes(
    base_bytes: &[u8],
    dtype: DType,
    deltas: &[LoraDelta<'_>],
) -> std::result::Result<Vec<u8>, ExecError> {
    let mut w = decode_f32_slice(base_bytes, dtype).map_err(|e| ExecError::Backend {
        context: "lora decode".into(), detail: e.to_string(),
    })?;
    for d in deltas {
        let (out_f, in_f, rank) = (d.out_features, d.in_features, d.rank);
        if w.len() != out_f.saturating_mul(in_f) {
            return Err(ExecError::Backend {
                context: format!("lora({})", d.target_module),
                detail: format!("weight len {} != [{out_f}, {in_f}]", w.len()),
            });
        }
        if let Some(mag) = d.dora_magnitude {
            for (o, &mag_o) in mag.iter().enumerate().take(out_f) {
                let row = o * in_f;
                let mut v_row = vec![0.0_f32; in_f];
                let mut sq = 0.0_f32;
                for i in 0..in_f {
                    let ba: f32 = (0..rank).map(|r| d.up[o * rank + r] * d.down[r * in_f + i]).sum();
                    v_row[i] = w[row + i] + d.lora_scale * ba;
                    sq += v_row[i] * v_row[i];
                }
                let inv = if sq > 0.0 { mag_o / sq.sqrt() } else { 0.0 };
                for i in 0..in_f { w[row + i] += d.strength * (v_row[i] * inv - w[row + i]); }
            }
        } else {
            for o in 0..out_f {
                let row = o * in_f;
                for r in 0..rank {
                    let u = d.up[o * rank + r] * d.effective_scale;
                    if u == 0.0 { continue; }
                    for i in 0..in_f { w[row + i] += u * d.down[r * in_f + i]; }
                }
            }
        }
    }
    encode_f32_slice(&w, dtype).map_err(|e| ExecError::Backend {
        context: "lora encode".into(), detail: e.to_string(),
    })
}

fn build_checkpoint_source(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    loras: Arc<RwLock<Arc<LoraSet>>>,
) -> Result<(Flux3KleinConfig, MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint.component(component).map_err(|e| ModelError::Weights(e.to_string()))?;
    let cfg = Flux3KleinConfig::from_component(comp)?;
    let (mut resolver, mut key_map, mut encodings) = (MemoryWeightResolver::new(), BTreeMap::new(), BTreeMap::new());
    for t in &comp.tensors {
        let Some(encoding) = checkpoint_weight_encoding(t).map_err(map_author_err)? else { continue };
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        resolver.insert_shaped("model", &t.key, shape.clone(), encoding).map_err(map_author_err)?;
        key_map.insert(t.key.clone(), t.key.clone());
        encodings.insert(t.key.clone(), encoding);
        if let Some(prefix) = t.key.strip_suffix(".base_layer.weight") {
            let canonical = format!("{prefix}.weight");
            if !resolver.contains("model", &canonical) {
                resolver.insert_shaped("model", &canonical, shape, encoding).map_err(map_author_err)?;
                key_map.insert(canonical.clone(), t.key.clone());
                encodings.insert(canonical, encoding);
            }
        }
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(KleinWeightSource {
        base: BaseWeightStore::Checkpoint { checkpoint, component: component.to_owned(), key_map },
        encodings,
        loras,
    });
    Ok((cfg, resolver, src))
}

// ============================================================================
// Warm ModelSession (Persists PlanLadders, CudaExecBackend & Base Conditions)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PlanKind { Full, Conditions, CachedStep }

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PlanCacheKey {
    kind: PlanKind,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConditionCacheKey {
    model_fingerprint: String,
    lora_epoch: u64,
    dtype: DType,
    pos_text_sha256: String,
    neg_text_sha256: Option<String>,
    ref_tokens_sha256: Option<String>,
    ref_grids: Vec<(u32, u32)>,
    img_rows: u32,
    img_cols: u32,
}

#[derive(Debug, Clone)]
struct CachedConditions {
    key: ConditionCacheKey,
    pos_txt_hidden: Vec<u8>,
    pos_single_mod_txt: Vec<u8>,
    neg_txt_hidden: Option<Vec<u8>>,
    neg_single_mod_txt: Option<Vec<u8>>,
    ref_hidden: Option<Vec<u8>>,
    single_mod_ref: Option<Vec<u8>>,
}

/// Resident warm session for FLUX.3 Klein backed by `strassen::author` + `CudaExecBackend`.
/// Field order ensures `backend` and `shared_vae` drop BEFORE `engine`.
pub struct Flux3KleinSession {
    pub config: Flux3KleinConfig,
    pub activation_dtype: DType,
    pub resolver: MemoryWeightResolver,
    pub backend: CudaExecBackend,
    pub shared_vae: Option<(Arc<Flux2Vae>, Option<Arc<Engine>>)>,
    pub loras: Arc<RwLock<Arc<LoraSet>>>,
    pub lora_epoch: u64,
    model_fingerprint: String,
    plan_cache: HashMap<PlanCacheKey, (OpGraph, PlanLadder)>,
    condition_cache: Option<CachedConditions>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    pub engine: Arc<Engine>,
}

impl Flux3KleinSession {
    #[allow(clippy::too_many_arguments)]
    pub fn from_source(
        engine: Arc<Engine>,
        config: Flux3KleinConfig,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        model_fingerprint: String,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Self {
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig { enable_cuda_graphs: use_graphs && engine.is_cuda(), oom_limit_bytes: None },
        );
        backend.bind_weight_source(source);
        Self {
            config, activation_dtype, resolver, backend, shared_vae: None, loras, lora_epoch: 0,
            model_fingerprint, plan_cache: HashMap::new(), condition_cache: None,
            last_residency_modes: Vec::new(), last_step_downs: 0, engine,
        }
    }

    /// Construct a deterministic synthetic session (for offline & parity tests).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Flux3KleinConfig,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let (tensors, _) = derive_manifest_from_author_forward(&config)?;
        let encoding = match activation_dtype {
            DType::F32 => WeightEncoding::F32,
            DType::Fp16 => WeightEncoding::F16,
            DType::Bf16 => WeightEncoding::Bf16,
            other => return Err(ModelError::Weights(format!("unsupported dtype {other}"))),
        };
        let (mut resolver, mut mem, mut encodings) = (MemoryWeightResolver::new(), BTreeMap::new(), BTreeMap::new());
        for (idx, exp) in tensors.iter().enumerate() {
            let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
            let vals = synthetic_tensor_values(&exp.key, idx, shape.iter().product(), seed);
            resolver.insert_shaped("model", &exp.key, shape, encoding).map_err(map_author_err)?;
            encodings.insert(exp.key.clone(), encoding);
            mem.insert(exp.key.clone(), encode_f32_slice(&vals, activation_dtype).map_err(map_author_err)?);
        }
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let source: Arc<dyn WeightByteSource> = Arc::new(KleinWeightSource {
            base: BaseWeightStore::Memory(mem), encodings, loras: Arc::clone(&loras),
        });
        Ok(Self::from_source(
            engine, config, resolver, source, loras, format!("synthetic:{seed}:{activation_dtype}"), activation_dtype, use_graphs,
        ))
    }

    pub fn with_vae(mut self, vae: Arc<Flux2Vae>, vae_engine: Option<Arc<Engine>>) -> Self {
        self.shared_vae = Some((vae, vae_engine));
        self
    }

    #[inline] pub fn cached_plan_count(&self) -> usize { self.plan_cache.len() }
    #[inline] pub fn backend(&self) -> &CudaExecBackend { &self.backend }
    #[inline] pub fn backend_mut(&mut self) -> &mut CudaExecBackend { &mut self.backend }
    #[inline] pub fn last_residency_modes(&self) -> &[ResidencyMode] { &self.last_residency_modes }
    #[inline] pub fn last_step_downs(&self) -> usize { self.last_step_downs }

    fn ensure_vae(&mut self, weights: &WeightSlots) -> Result<(Arc<Flux2Vae>, Option<Arc<Engine>>)> {
        if let Some(handle) = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY) {
            self.shared_vae = Some((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
            return Ok((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
        }
        if let Some((ref vae, ref eng)) = self.shared_vae {
            return Ok((Arc::clone(vae), eng.clone()));
        }
        let ckpt = weights
            .checkpoint("vae")
            .or_else(|| weights.checkpoint("transformer").filter(|ck| ck.header().component("vae").is_some()))
            .ok_or_else(|| ModelError::Weights("FLUX.3 Klein missing `vae` component and shared Flux2Vae".into()))?;
        let vae = Arc::new(Flux2Vae::from_checkpoint(Arc::clone(&self.engine), Arc::clone(ckpt))?);
        self.shared_vae = Some((Arc::clone(&vae), None));
        Ok((vae, None))
    }

    fn run_plan_inputs(
        &mut self,
        key: PlanCacheKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        if !self.plan_cache.contains_key(&key) {
            let graph = match key.kind {
                PlanKind::Full => record_flux3_klein_graph(&self.config, key.img_tokens, key.txt_tokens, key.ref_tokens, key.dtype, &self.resolver),
                PlanKind::Conditions => record_flux3_conditions_graph(&self.config, key.txt_tokens, key.ref_tokens, key.dtype, &self.resolver),
                PlanKind::CachedStep => record_flux3_cached_step_graph(&self.config, key.img_tokens, key.txt_tokens, key.ref_tokens, key.dtype, &self.resolver),
            }
            .map_err(map_author_err)?;
            let ladder = strassen::author::compile_plan_for(&graph, &self.backend, hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &input_map)
            .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_base_conditions(
        &mut self,
        cache_key: ConditionCacheKey,
        hw_budget: &HardwareBudget,
        pos_text: &[u8],
        pos_seq: usize,
        neg_text: Option<(usize, &[u8])>,
        ref_latents: Option<&[u8]>,
        ref_tokens: usize,
        cos_txt_pos: &[u8],
        sin_txt_pos: &[u8],
        cos_txt_neg: Option<&[u8]>,
        sin_txt_neg: Option<&[u8]>,
        cos_ref: Option<&[u8]>,
        sin_ref: Option<&[u8]>,
    ) -> Result<CachedConditions> {
        if let Some(ref cached) = self.condition_cache && cached.key == cache_key {
            return Ok(cached.clone());
        }
        let dtype = self.activation_dtype;
        let t_zero = timestep_sinusoidal_bytes(0.0, self.config.timestep_channels, dtype)?;

        let mut pos_in = vec![t_zero.clone(), pos_text.to_vec(), cos_txt_pos.to_vec(), sin_txt_pos.to_vec()];
        if let (Some(rb), Some(cr), Some(sr)) = (ref_latents, cos_ref, sin_ref) {
            pos_in.extend([rb.to_vec(), cr.to_vec(), sr.to_vec()]);
        }
        let key = |txt_tokens, rt| PlanCacheKey {
            kind: PlanKind::Conditions, img_tokens: 0, txt_tokens, ref_tokens: rt, dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes, vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (pos_out, pos_ids) = self.run_plan_inputs(key(pos_seq, ref_tokens), hw_budget, pos_in)?;
        let (ref_hidden, single_mod_ref) = if ref_tokens > 0 {
            (Some(pos_out.outputs[&pos_ids[2]].clone()), Some(pos_out.outputs[&pos_ids[3]].clone()))
        } else {
            (None, None)
        };
        let (neg_txt_hidden, neg_single_mod_txt) = if let (Some((n_seq, nb)), Some(cn), Some(sn)) = (neg_text, cos_txt_neg, sin_txt_neg) {
            let (neg_out, neg_ids) = self.run_plan_inputs(key(n_seq, 0), hw_budget, vec![t_zero, nb.to_vec(), cn.to_vec(), sn.to_vec()])?;
            (Some(neg_out.outputs[&neg_ids[0]].clone()), Some(neg_out.outputs[&neg_ids[1]].clone()))
        } else {
            (None, None)
        };
        let computed = CachedConditions {
            key: cache_key,
            pos_txt_hidden: pos_out.outputs[&pos_ids[0]].clone(),
            pos_single_mod_txt: pos_out.outputs[&pos_ids[1]].clone(),
            neg_txt_hidden,
            neg_single_mod_txt,
            ref_hidden,
            single_mod_ref,
        };
        self.condition_cache = Some(computed.clone());
        Ok(computed)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_step_pass(
        &mut self,
        hw_budget: &HardwareBudget,
        img_tokens: usize,
        txt_tokens: usize,
        ref_tokens: usize,
        latent_bytes: Vec<u8>,
        t_sin_bytes: Vec<u8>,
        txt_hidden: Vec<u8>,
        single_mod_txt: Vec<u8>,
        cos_joint: Vec<u8>,
        sin_joint: Vec<u8>,
        ref_pair: Option<(&[u8], &[u8])>,
    ) -> Result<Vec<f32>> {
        let dtype = self.activation_dtype;
        let mut ins = vec![latent_bytes, t_sin_bytes, txt_hidden, single_mod_txt, cos_joint, sin_joint];
        if let Some((rh, rm)) = ref_pair {
            ins.extend([rh.to_vec(), rm.to_vec()]);
        }
        let key = PlanCacheKey {
            kind: PlanKind::CachedStep, img_tokens, txt_tokens, ref_tokens, dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes, vram_cap_bytes: hw_budget.vram_cap_bytes,
        };
        let (out, ids) = self.run_plan_inputs(key, hw_budget, ins)?;
        decode_f32_slice(&out.outputs[&ids[0]], dtype).map_err(map_author_err)
    }
}

impl ModelSession for Flux3KleinSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(&self.engine)];
        if let Some((_, Some(ref vae_eng))) = self.shared_vae { out.push(Arc::clone(vae_eng)); }
        out
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        // LoRAs merge into the weight's values on the host; a quantized weight's bytes are not those.
        let quantized = |m: &String| {
            let w = self.resolver.resolve("model", &format!("{}.weight", canonicalize_module_key(m)));
            w.is_ok_and(|w| !w.encoding.is_dense())
        };
        if let Some(m) = loras.touched_modules().iter().find(|m| quantized(m)) {
            return Err(ModelError::Weights(format!(
                "a LoRA on quantized weight '{m}.weight' is not supported yet; use the bf16 lane"
            )));
        }
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.condition_cache = None;
        self.backend.drain_and_release_ephemeral();
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
        self.condition_cache = None;
        self.shared_vae = None;
    }

    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

fn execute_plan_with_stepdown(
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
                return Ok((out, StepDownReceipt {
                    winning_tier_index: 0,
                    winning_mode: primary.residency_mode,
                    step_downs: 0,
                    attempts: vec![StepDownAttempt {
                        tier_index: 0,
                        residency_mode: primary.residency_mode,
                        peak_total_vram_bytes: primary.peak_total_vram_bytes,
                        outcome: StepDownOutcome::Succeeded,
                    }],
                }));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) = OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

// ============================================================================
// Flux3KleinPlugin (`ModelPlugin` Thin Adapter)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Flux3KleinPlugin {
    alpha: f64,
    use_graphs: bool,
}

impl Default for Flux3KleinPlugin {
    fn default() -> Self { Self::new() }
}

impl Flux3KleinPlugin {
    pub fn new() -> Self { Self { alpha: FLUX3_ALPHA, use_graphs: true } }
    pub fn with_alpha(mut self, alpha: f64) -> Self { self.alpha = alpha; self }
    pub fn with_graphs(mut self, use_graphs: bool) -> Self { self.use_graphs = use_graphs; self }

    pub(crate) fn sample_initial_noise_f32(seed: u64, count: usize) -> Vec<f32> {
        Noise::torch_cpu(seed)
            .randn_f32(count)
            .into_iter()
            .map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
            .collect()
    }

    fn execute_normalized(&self, ctx: &mut RunCtx<'_>, req: NormalizedFlux3Request) -> Result<ModelOutput> {
        let ctx_loras = Arc::clone(ctx.loras());
        let (dit_cfg, act_dtype, vae, vae_engine, model_fp, lora_epoch) = {
            let weights = ctx.weights().clone();
            let sess = ctx.ensure_session::<Flux3KleinSession>(self)?;
            let needs_lora_sync = !ctx_loras.is_empty()
                && !Arc::ptr_eq(&*sess.loras.read().unwrap_or_else(|e| e.into_inner()), &ctx_loras);
            if needs_lora_sync {
                sess.set_loras(ctx_loras)?;
            }
            sess.last_residency_modes.clear();
            sess.last_step_downs = 0;
            let (vae, vae_engine) = sess.ensure_vae(&weights)?;
            (sess.config.clone(), sess.activation_dtype, vae, vae_engine, sess.model_fingerprint.clone(), sess.lora_epoch)
        };

        let (expected_dim, patch_px) = (dit_cfg.joint_attention_dim, vae.patch_px());
        let mut init_decoded = None;
        let mut first_media_dims = None;
        if let Some(ref init_media) = req.init_image {
            let (w, h, rgb, _) = decode_staged_image_rgb(init_media)?;
            first_media_dims = Some((w, h));
            init_decoded = Some((w, h, rgb));
        }
        let (mut decoded_refs, mut bound_refs) = (Vec::with_capacity(req.references.len()), Vec::with_capacity(req.references.len()));
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgb, digest) = decode_staged_image_rgb(&r.media)?;
            first_media_dims.get_or_insert((w, h));
            decoded_refs.push((w, h, rgb));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 { "edit".into() } else { "reference".into() },
            });
        }

        let (effective_w, effective_h) = resolve_flux3_klein_canvas_dimensions(
            req.width, req.height, req.explicit_dimensions, req.has_placed_references(),
            req.upscale || req.has_edit_target || req.init_image.is_some(), req.megapixels, first_media_dims,
        )
        .map_err(ModelError::InvalidInput)?;
        if effective_w == 0 || effective_h == 0 || !effective_w.is_multiple_of(patch_px) || !effective_h.is_multiple_of(patch_px) {
            return Err(ModelError::InvalidInput(format!("FLUX.3 Klein canvas {effective_w}x{effective_h} must be multiples of {patch_px}")));
        }

        let single_ref_crop_box = if req.references.len() == 1
            && req.init_image.is_none()
            && req.has_edit_target
            && !req.explicit_dimensions
            && !req.has_placed_references()
            && !req.upscale
            && req.megapixels.is_none()
            && let Some((rw, rh)) = first_media_dims
        {
            let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1))?;
            (effective_w == cw && effective_h == ch && (fw != cw || fh != ch))
                .then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
        } else {
            None
        };

        let effective_prompt = req.effective_prompt();
        if ctx.is_cancelled() { return Err(ModelError::Cancelled); }

        // Explicit cold-boot text-encoder stages before denoising.
        ctx.set_stage("loading text encoder");
        let pos_req = flux3_klein_text_encode_request(&effective_prompt, Some(expected_dim));
        let mut saw_encoding_stage = false;
        let (pos_out, _) = {
            let (te, sink) = ctx.text_encoder_and_sink_mut();
            te.encode_with_tags_and_stage(&pos_req, &mut |stage| {
                if stage == "encoding prompt" { saw_encoding_stage = true; }
                sink.on_stage(stage);
            })?
        };
        if !saw_encoding_stage { ctx.set_stage("encoding prompt"); }
        let (pos_seq, pos_dim) = validate_text_embed_shape(&pos_out.shape, expected_dim, "prompt")?;
        let pos_act_bytes = convert_bf16_bytes_to_dtype(&pos_out.to_bf16_bytes(), act_dtype)?;
        if ctx.tap_enabled() {
            ctx.tap_f32("text.hidden", None, vec![pos_seq, pos_dim], &pos_out.to_f32_vec());
        }

        let use_cfg = !dit_cfg.flow_map && req.guidance_scale > 1.0;
        let neg_pair = if use_cfg {
            let neg_req = flux3_klein_text_encode_request(&req.negative_prompt, Some(expected_dim));
            let (neg_seq, neg_bf16) = strassen_model::encode_text_bf16(ctx.text_encoder(), &neg_req, expected_dim, None)?;
            if neg_seq > FLUX3_MAX_TEXT_TOKENS {
                return Err(ModelError::TextEncoder(format!("negative prompt tokens {neg_seq} > {FLUX3_MAX_TEXT_TOKENS}")));
            }
            Some((neg_seq, convert_bf16_bytes_to_dtype(&neg_bf16, act_dtype)?))
        } else {
            None
        };

        // Encode references & optional start frame via shared `Flux2Vae`.
        let (rows, cols) = (effective_h / patch_px, effective_w / patch_px);
        let img_tokens = (rows as usize).checked_mul(cols as usize)
            .ok_or_else(|| ModelError::InvalidInput(format!("image token overflow for {rows}x{cols}")))?;
        let vae_ctx_owned = vae_engine.as_ref().map(|e| StepCtx::with_engine(Arc::clone(e), 64 * 1024 * 1024)).transpose()?;

        let upscale_canvas_rgb = if req.upscale && decoded_refs.is_empty() && let Some((sw, sh, ref rgb)) = init_decoded {
            Some(resize_to_canvas(rgb, sw, sh, effective_w, effective_h)?)
        } else {
            None
        };
        let (mut ref_tokens_bf16, mut ref_grids, mut total_ref_tokens) = (Vec::new(), Vec::new(), 0usize);
        {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
            vae_ctx.begin_step();
            let total_cond_refs = decoded_refs.len() + usize::from(upscale_canvas_rgb.is_some());
            for (w, h, rgb) in &decoded_refs {
                let (prep_rgb, pw, ph) = if patch_px == FLUX3_PATCH_PX {
                    if total_cond_refs <= 1 {
                        let p = prepare_single_reference_rgb(rgb, *w, *h)?;
                        (p.rgb8, p.width, p.height)
                    } else {
                        prepare_multi_reference_rgb(rgb, *w, *h)?
                    }
                } else {
                    (rgb.clone(), *w, *h)
                };
                let (toks, r, c) = vae.encode_rgb8_to_tokens(vae_ctx, &prep_rgb, pw, ph)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((r, c));
                total_ref_tokens = total_ref_tokens.checked_add((r as usize) * (c as usize))
                    .ok_or_else(|| ModelError::Execution("reference token overflow".into()))?;
            }
            if let Some(ref canvas_rgb) = upscale_canvas_rgb {
                let (toks, r, c) = vae.encode_rgb8_to_tokens(vae_ctx, canvas_rgb, effective_w, effective_h)?;
                ref_tokens_bf16.extend_from_slice(&toks);
                ref_grids.push((r, c));
                total_ref_tokens = total_ref_tokens.checked_add((r as usize) * (c as usize))
                    .ok_or_else(|| ModelError::Execution("reference token overflow".into()))?;
            }
        }
        let ref_act_bytes = (total_ref_tokens > 0)
            .then(|| convert_bf16_bytes_to_dtype(&ref_tokens_bf16, act_dtype))
            .transpose()?;

        let start_latent_f32 = if req.denoise < 1.0 && let Some((sw, sh, ref rgb)) = init_decoded {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
            vae_ctx.begin_step();
            let canvas = match upscale_canvas_rgb {
                Some(ref up) => up.clone(),
                None => resize_to_canvas(rgb, sw, sh, effective_w, effective_h)?,
            };
            let (start_bf16, _, _) = vae.encode_rgb8_to_tokens(vae_ctx, &canvas, effective_w, effective_h)?;
            Some(decode_f32_slice(&start_bf16, DType::Bf16).map_err(map_author_err)?)
        } else {
            None
        };

        let base_sched = FlowMatchShift::rational(self.alpha).schedule(req.steps.max(1));
        let schedule = if start_latent_f32.is_some() {
            TimestepSchedule::from_sigmas(truncate_schedule_for_denoise(base_sched.sigmas(), req.denoise)?)?
        } else {
            base_sched
        };
        let active_steps = schedule.steps();
        let hw_budget = build_hardware_budget(ctx, active_steps);
        let tile_config = VaeTileConfig::for_vram(hw_budget.effective_cap_bytes());

        let (cos_pos, sin_pos) = encode_rope_tables_f32(
            &joint_position_ids(rows, cols, pos_seq, &ref_grids), &dit_cfg.axes_dims_rope, dit_cfg.rope_theta,
        )?;
        let neg_rope = match neg_pair {
            Some((n_seq, _)) if n_seq != pos_seq => Some(encode_rope_tables_f32(
                &joint_position_ids(rows, cols, n_seq, &ref_grids), &dit_cfg.axes_dims_rope, dit_cfg.rope_theta,
            )?),
            Some(_) => Some((cos_pos.clone(), sin_pos.clone())),
            None => None,
        };

        // For Base (`flow_map = false`), precompute or reuse content-addressed conditions ONCE.
        let cached_base_cond = if !dit_cfg.flow_map {
            let half_b = (dit_cfg.head_dim / 2) * 4;
            let (t_lo, t_hi, r_hi) = (img_tokens * half_b, (img_tokens + pos_seq) * half_b, (img_tokens + pos_seq + total_ref_tokens) * half_b);
            let cond_key = ConditionCacheKey {
                model_fingerprint: model_fp, lora_epoch, dtype: act_dtype,
                pos_text_sha256: hex_digest(&pos_act_bytes),
                neg_text_sha256: neg_pair.as_ref().map(|(_, b)| hex_digest(b)),
                ref_tokens_sha256: ref_act_bytes.as_deref().map(hex_digest),
                ref_grids: ref_grids.clone(), img_rows: rows, img_cols: cols,
            };
            let (cn_txt, sn_txt) = match (&neg_pair, &neg_rope) {
                (Some((ns, _)), Some((cn, sn))) => (Some(&cn[t_lo..(img_tokens + *ns) * half_b]), Some(&sn[t_lo..(img_tokens + *ns) * half_b])),
                _ => (None, None),
            };
            let (cr, sr) = if total_ref_tokens > 0 { (Some(&cos_pos[t_hi..r_hi]), Some(&sin_pos[t_hi..r_hi])) } else { (None, None) };
            let sess = ctx.session_as_mut::<Flux3KleinSession>()?;
            Some(sess.ensure_base_conditions(
                cond_key, &hw_budget, &pos_act_bytes, pos_seq, neg_pair.as_ref().map(|(s, b)| (*s, b.as_slice())),
                ref_act_bytes.as_deref(), total_ref_tokens, &cos_pos[t_lo..t_hi], &sin_pos[t_lo..t_hi],
                cn_txt, sn_txt, cr, sr,
            )?)
        } else {
            None
        };
        let t_zero_bytes = timestep_sinusoidal_bytes(0.0, dit_cfg.timestep_channels, act_dtype)?;

        let num_images = req.num_images.max(1);
        let (mut artifacts, mut peak_vram_bytes, mut final_out_dims) = (Vec::with_capacity(num_images as usize), 0u64, (effective_w, effective_h));
        let (yield_gate, cancel) = (ctx.yield_gate().cloned(), Arc::clone(ctx.cancellation()));

        for img_idx in 0..num_images {
            if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
            let img_seed = req.seed.wrapping_add(u64::from(img_idx));
            let noise_f32 = Self::sample_initial_noise_f32(img_seed, img_tokens * dit_cfg.in_channels);
            let mut latent_f32 = match start_latent_f32 {
                Some(ref start) => {
                    let mut blended = vec![0.0_f32; noise_f32.len()];
                    img2img_init(start, &noise_f32, schedule.sigmas()[0], &mut blended)?;
                    blended
                }
                None => noise_f32,
            };

            ctx.set_stage("denoising");
            {
                let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
                for step_idx in 0..active_steps {
                    if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
                    let (sigma_now, sigma_next) = schedule.step_pair(step_idx)
                        .ok_or_else(|| ModelError::Execution(format!("schedule missing step {step_idx}")))?;
                    let latent_b = encode_f32_slice(&latent_f32, act_dtype).map_err(map_author_err)?;
                    let t_sin_b = timestep_sinusoidal_bytes(sigma_now as f32, dit_cfg.timestep_channels, act_dtype)?;

                    let vel_f32 = {
                        let sess = ctx.session_as_mut::<Flux3KleinSession>()?;
                        if let Some(ref cached) = cached_base_cond {
                            let ref_pair = cached.ref_hidden.as_deref().zip(cached.single_mod_ref.as_deref());
                            let cond_f32 = sess.run_cached_step_pass(
                                &hw_budget, img_tokens, pos_seq, total_ref_tokens,
                                latent_b.clone(), t_sin_b.clone(), cached.pos_txt_hidden.clone(),
                                cached.pos_single_mod_txt.clone(), cos_pos.clone(), sin_pos.clone(), ref_pair,
                            )?;
                            if use_cfg {
                                let (n_seq, _) = neg_pair.as_ref().expect("CFG neg_pair");
                                let (cn, sn) = neg_rope.as_ref().expect("CFG neg_rope");
                                let uncond_f32 = sess.run_cached_step_pass(
                                    &hw_budget, img_tokens, *n_seq, total_ref_tokens,
                                    latent_b, t_sin_b,
                                    cached.neg_txt_hidden.clone().expect("CFG neg_txt_hidden"),
                                    cached.neg_single_mod_txt.clone().expect("CFG neg_single_mod_txt"),
                                    cn.clone(), sn.clone(), ref_pair,
                                )?;
                                uncond_f32.iter().zip(cond_f32.iter()).map(|(&u, &c)| u + req.guidance_scale * (c - u)).collect()
                            } else {
                                cond_f32
                            }
                        } else {
                            let mut ins = vec![latent_b, pos_act_bytes.clone(), t_sin_b, t_zero_bytes.clone(), cos_pos.clone(), sin_pos.clone()];
                            if dit_cfg.flow_map {
                                ins.push(timestep_sinusoidal_bytes(sigma_next as f32, dit_cfg.timestep_channels, act_dtype)?);
                            }
                            if let Some(ref rb) = ref_act_bytes { ins.push(rb.clone()); }
                            let key = PlanCacheKey {
                                kind: PlanKind::Full, img_tokens, txt_tokens: pos_seq, ref_tokens: total_ref_tokens,
                                dtype: act_dtype, usable_vram_bytes: hw_budget.usable_vram_bytes, vram_cap_bytes: hw_budget.vram_cap_bytes,
                            };
                            let (out, ids) = sess.run_plan_inputs(key, &hw_budget, ins)?;
                            decode_f32_slice(&out.outputs[&ids[0]], act_dtype).map_err(map_author_err)?
                        }
                    };

                    if step_idx == 0 && ctx.tap_enabled() {
                        ctx.tap_f32("v.step0", Some(0), vec![img_tokens, dit_cfg.out_channels], &vel_f32);
                    }
                    let dt = (sigma_next - sigma_now) as f32;
                    for (x, &v) in latent_f32.iter_mut().zip(vel_f32.iter()) { *x += dt * v; }
                    ctx.progress_with_sigma(step_idx + 1, active_steps, sigma_now);

                    if step_idx + 1 < active_steps && let Some(ref gate) = yield_gate {
                        let sess = ctx.session_as_mut::<Flux3KleinSession>()?;
                        gate.maybe_yield_at_step_boundary_with(
                            step_idx, Some(cancel.as_ref()), sess,
                            |s| { s.backend.drain_and_release_ephemeral(); Ok(0) },
                            |_| Ok(()),
                        )?;
                    }
                }
            }

            if let Some((used, _)) = ctx.engine().mem_info() { peak_vram_bytes = peak_vram_bytes.max(used); }
            if ctx.tap_enabled() { ctx.tap_f32("latent.final", None, vec![img_tokens, dit_cfg.in_channels], &latent_f32); }

            ctx.set_stage("decoding");
            if !vae.has_decoder() {
                return Err(ModelError::Weights("Flux2Vae decoder is not loaded; cannot decode latent image".into()));
            }
            let lat_out_bf16 = encode_f32_slice(&latent_f32, DType::Bf16).map_err(map_author_err)?;
            let decoded = {
                let vae_ctx = vae_ctx_owned.as_ref().unwrap_or_else(|| ctx.step_ctx());
                vae_ctx.begin_step();
                vae.decode_tokens_to_rgba8(vae_ctx, &lat_out_bf16, rows, cols, tile_config)?
            };
            let (rgba, out_w, out_h) = if let Some((l, t, cw, ch)) = single_ref_crop_box
                && cw > 0 && ch > 0 && l.saturating_add(cw) <= decoded.width && t.saturating_add(ch) <= decoded.height
            {
                (crop_rgba8(&decoded.rgba8, decoded.width, l, t, cw, ch), cw, ch)
            } else {
                (decoded.rgba8, decoded.width, decoded.height)
            };
            final_out_dims = (out_w, out_h);

            ctx.progress((img_idx as usize) + 1, num_images as usize);
            artifacts.push(emit_rgba8_image_with_taps(
                ctx, &rgba, out_w, out_h, req.output_format, Some(img_seed),
                Some(effective_prompt.clone()), false, ImageTaps::Every,
            )?);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = final_out_dims.0;
        meta_mut.height = final_out_dims.1;
        meta_mut.echo_input("steps", req.steps);
        meta_mut.echo_input("guidance", req.guidance_scale);
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        meta_mut.adjustments = req.adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi { artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect() })
        }
    }
}

impl ModelPlugin for Flux3KleinPlugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec { &FLUX3_KLEIN_SPEC }

    fn load_session(&self, engine: Arc<Engine>, weights: &WeightSlots) -> Result<Box<dyn ModelSession>> {
        let mut session = if let Some(ckpt) = weights.checkpoint("transformer") {
            let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
            let (cfg, resolver, source) = build_checkpoint_source(Arc::clone(ckpt), "transformer", Arc::clone(&loras))?;
            let fp = ckpt.component_weights_fingerprint("transformer").unwrap_or_else(|_| ckpt.id().sha256.clone());
            Flux3KleinSession::from_source(engine, cfg, resolver, source, loras, fp, DType::Bf16, self.use_graphs)
        } else if let Some(loader) = weights.loader("transformer") {
            let cfg = weights.resource::<Flux3KleinConfig>("transformer_config").map(|c| (*c).clone()).unwrap_or_else(Flux3KleinConfig::distilled);
            Flux3KleinSession::synthetic(engine, cfg, loader.synthetic_seed().unwrap_or(42), DType::Bf16, self.use_graphs)?
        } else {
            return Err(ModelError::Weights("FLUX.3 Klein requires `transformer` checkpoint or WeightLoader slot".into()));
        };
        if let Some(handle) = weights.resource::<SharedFlux2VaeHandle>(SHARED_FLUX2_VAE_RESOURCE_KEY) {
            session.shared_vae = Some((Arc::clone(&handle.vae), Some(Arc::clone(&handle.engine))));
        }
        Ok(Box::new(session))
    }

    fn prepare(&self, entrypoint: &str, payload: Value, meta: &PrepareMeta) -> Result<PreparedInvocation> {
        let ep = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" => "generate_turbo",
            "image" => "image",
            "upscale" => "upscale",
            other => return Err(ModelError::InvalidInput(format!("plugin `{}` does not support entrypoint `{other}`", FLUX3_KLEIN_SPEC.id))),
        };
        let mut norm = self.normalize_request(ep, payload)?;
        let (fields, opts) = match ep {
            "generate" => {
                let width_opt = take_wire_field(&mut norm, "generate", "width", &[])?;
                let height_opt = take_wire_field(&mut norm, "generate", "height", &[])?;
                (GenerateInput::from_wire_value(norm)?.into_fields(), RenderOptions { width_opt, height_opt, ..Default::default() })
            }
            "generate_turbo" => {
                let GenerateTurboInputFields { prompt, aspect_ratio, megapixels, seed, boxes, steps, regions, prompt_drafting } =
                    GenerateTurboInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt, aspect_ratio, megapixels, seed, steps, guidance: None, boxes, regions, prompt_drafting, negative_prompt: None },
                 RenderOptions { turbo: true, ..Default::default() })
            }
            "image" => {
                let ImageInputFields { prompt, turbo, aspect_ratio, megapixels, seed, boxes, regions, prompt_drafting } =
                    ImageInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt, aspect_ratio, megapixels: Some(megapixels as f64), seed, steps: None, guidance: None, boxes, regions, prompt_drafting, negative_prompt: None },
                 RenderOptions { turbo, ..Default::default() })
            }
            "upscale" => {
                let UpscaleInputFields { image, megapixels, denoise, seed } = UpscaleInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt: PromptInput::default(), aspect_ratio: None, megapixels: Some(megapixels as f64), seed, steps: None, guidance: None, boxes: BTreeMap::new(), regions: None, prompt_drafting: true, negative_prompt: None },
                 RenderOptions { init_image: Some(image), turbo: true, upscale: true, denoise_opt: Some(denoise), ..Default::default() })
            }
            _ => unreachable!(),
        };
        Ok(build_prepared_invocation(finalize_normalized_request(ep, fields, opts, meta)?, meta))
    }

    fn resolve_staged_prepared(&self, prepared: &mut PreparedInvocation, staged: &StagedInputs) -> Result<()> {
        let req = prepared.request_mut::<NormalizedFlux3Request>()?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(&format!("references[{i}]"), MediaKind::Image, staged)?;
        }
        if let Some(ref mut init) = req.init_image { init.resolve("image", MediaKind::Image, staged)?; }
        let first_dims = req.init_image.as_ref().and_then(probe_staged_image_dims)
            .or_else(|| req.references.first().and_then(|r| probe_staged_image_dims(&r.media)));
        if let Ok((ew, eh)) = resolve_flux3_klein_canvas_dimensions(
            req.width, req.height, req.explicit_dimensions, req.has_placed_references(),
            req.upscale || req.has_edit_target || req.init_image.is_some(), req.megapixels, first_dims,
        ) {
            prepared.geometry = Some(
                DenoiseGeometry::image(ew, eh)
                    .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
                    .with_reference_tokens(estimate_reference_tokens(ew, eh, flux3_conditioning_ref_count(req))),
            );
        }
        Ok(())
    }

    fn run_prepared(&self, ctx: &mut RunCtx<'_>, prepared: PreparedInvocation) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedFlux3Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut req = finalize_normalized_request("generate", inputs.into_fields(), RenderOptions::default(), &PrepareMeta::default())?;
        for (i, r) in req.references.iter_mut().enumerate() {
            r.media.resolve(&format!("references[{i}]"), MediaKind::Image, ctx.staged_inputs())?;
        }
        if let Some(ref mut init) = req.init_image { init.resolve("image", MediaKind::Image, ctx.staged_inputs())?; }
        self.execute_normalized(ctx, req)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn resize_to_canvas(rgb: &[u8], sw: u32, sh: u32, ew: u32, eh: u32) -> Result<Vec<u8>> {
    if sw == ew && sh == eh { return Ok(rgb.to_vec()); }
    resize_cover_crop_rgb8(rgb, sw as usize, sh as usize, ew as usize, eh as usize, RoundingMode::HalfAwayFromZero)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))
}

fn build_hardware_budget(ctx: &RunCtx<'_>, steps: usize) -> HardwareBudget {
    let vram_cap_bytes = ctx.invoke_meta().vram_cap_bytes
        .or_else(|| ctx.weights().resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY).map(|v| *v));
    let usable_vram_bytes = ctx.weights().resource::<u64>(VRAM_BUDGET_BYTES_RESOURCE_KEY).map(|v| *v)
        .or_else(|| ctx.engine().mem_info().map(|(_, total)| total))
        .unwrap_or(16 * 1024 * 1024 * 1024);
    HardwareBudget { usable_vram_bytes, vram_cap_bytes, pcie_h2d_gbps: 25.0, steps: steps.max(1), block_compute_ms_hint: 5.0 }
}

fn validate_text_embed_shape(shape: &[usize], expected_dim: usize, label: &str) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[0] > FLUX3_MAX_TEXT_TOKENS || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "FLUX.3 Klein {label} hidden states shape {shape:?} != expected [1..={FLUX3_MAX_TEXT_TOKENS}, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

fn convert_bf16_bytes_to_dtype(bf16_bytes: &[u8], target: DType) -> Result<Vec<u8>> {
    if target == DType::Bf16 { return Ok(bf16_bytes.to_vec()); }
    let vals = decode_f32_slice(bf16_bytes, DType::Bf16).map_err(map_author_err)?;
    encode_f32_slice(&vals, target).map_err(map_author_err)
}

fn map_author_err(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled => ModelError::Cancelled,
        AuthorError::Strassen(e) => ModelError::from(e),
        AuthorError::MissingWeight { .. } | AuthorError::UnknownSlot { .. } | AuthorError::WeightShapeMismatch { .. } => {
            ModelError::Weights(err.to_string())
        }
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_plan_err(err: PlanError) -> ModelError {
    match err {
        PlanError::InfeasibleFloor { .. } => ModelError::Strassen(strassen::Error::OutOfMemory(err.to_string())),
        other => ModelError::Execution(other.to_string()),
    }
}

fn map_exec_err(err: ExecError) -> ModelError {
    match err {
        ExecError::OutOfMemory { location, requested_bytes, available_bytes } => {
            ModelError::Strassen(strassen::Error::OutOfMemory(format!("{location}: requested {requested_bytes} B > available {available_bytes} B")))
        }
        ExecError::MissingWeight { .. } => ModelError::Weights(err.to_string()),
        other => ModelError::Execution(other.to_string()),
    }
}

#[cfg(test)]
mod normalize_and_noise_tests {
    use super::*;

    #[test]
    fn catalog_normalization_preserves_runtime_fields_and_rejects_ambiguous_input() {
        let plugin = Flux3KleinPlugin::new();
        let meta = PrepareMeta::default();
        let prepared = plugin.prepare("", json!({"prompt": "skyline", "width": 1024, "height": 1024, "seed": 42}), &meta).unwrap();
        let req = prepared.into_request::<NormalizedFlux3Request>().unwrap();
        assert_eq!((req.width, req.height, req.seed, req.num_images), (1024, 1024, 42, 1));
        assert!(plugin.prepare("generate", json!({"width": "bad"}), &meta).is_err());
        assert!(plugin.prepare("generate", json!({"prompt": "a", "unknown": 0}), &meta).is_err());
    }

    #[test]
    fn upscale_plans_conditioning_tokens_and_draws_torch_cpu_noise() {
        use cozy_plugin_spec::ResolvedStagedMedia;

        let plugin = Flux3KleinPlugin::new();
        let want: Vec<f32> = Noise::torch_cpu(42)
            .randn_f32(32)
            .into_iter()
            .map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
            .collect();
        assert_eq!(Flux3KleinPlugin::sample_initial_noise_f32(42, 32), want);

        let mut prep = plugin.prepare("upscale", json!({"image": {"file": "up0"}, "megapixels": 2}), &PrepareMeta::default()).unwrap();
        let g0 = prep.geometry.as_ref().unwrap();
        assert_eq!(g0.reference_tokens, (g0.width / FLUX3_PATCH_PX) * (g0.height / FLUX3_PATCH_PX));

        let mut staged = StagedInputs::new();
        let mut media = ResolvedStagedMedia::from_path("up0", MediaKind::Image, std::path::PathBuf::from("/tmp/fake.png"));
        (media.width, media.height) = (Some(1024), Some(512));
        staged.insert(media);
        ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
        let g1 = prep.geometry.as_ref().unwrap();
        assert!(g1.width > g1.height);
        assert_eq!(g1.reference_tokens, (g1.width / FLUX3_PATCH_PX) * (g1.height / FLUX3_PATCH_PX));
    }
}

#[cfg(test)]
mod quant_lane_tests {
    use strassen::SmArch;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
    use tensorfs::format::{Body, ClassRef, Component, Dtype, Encoding, Header, Metadata, Part, Tensor};
    use tensorfs::store::Store;

    use super::*;

    /// #5305 MF4: an int8.convrot block linear is registered as int8 at its packed size and served as its
    /// stored parts. It used to be registered as BF16 and decoded on the host on every load.
    #[test]
    fn checkpoint_keeps_quantized_weights_encoded_and_refuses_a_lora_merge() {
        let (module, n, k) = ("single_transformer_blocks.0.attn.to_q", 256usize, 256usize);
        let key = format!("{module}.weight");
        let scale: Vec<u8> = (0..n).flat_map(|_| 0.01f32.to_le_bytes()).collect();
        let mut chunk = vec![3u8; n * k];
        chunk.extend_from_slice(&scale);
        let part = |role: &str, dtype, shape: Vec<u64>, offset: usize, length: usize| Part {
            role: role.into(), dtype, shape, chunk: 0, offset: offset as u64, length: length as u64,
        };
        let parts = vec![
            part("weight", Dtype::I8, vec![n as u64, k as u64], 0, n * k),
            part("scale", Dtype::F32, vec![n as u64], n * k, n * 4),
        ];
        let body = Body::Encoded { encoding: Encoding::int8_convrot(256), parts };
        let tensor = Tensor { key: key.clone(), dtype: Dtype::BF16, shape: vec![n as u64, k as u64], body };
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunks = vec![store.put_bytes(&chunk).unwrap()];
        let class = ClassRef::new("flux3", "1", "Klein");
        let comp = Component { name: "transformer".into(), class, tensors: vec![tensor], ..Default::default() };
        let header = Header::new(chunks, None, vec![comp], Metadata::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&header_ref.sha256).unwrap());

        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (cfg, resolver, source) = build_checkpoint_source(ck, "transformer", Arc::clone(&loras)).unwrap();
        let meta = resolver.resolve("model", &key).unwrap();
        assert_eq!(meta.encoding, WeightEncoding::Int8);
        assert_eq!(Some(meta.bytes), WeightEncoding::Int8.device_bytes(&[n, k]));
        let served = source.load_weight_bytes("model", &key).unwrap();
        assert_eq!(served.len() as u64, meta.bytes);
        assert_eq!((&served[..n * k], &served[n * k..]), (&chunk[..n * k], &scale[..]));

        // A host LoRA merge needs the weight's values: refused when the LoRA is set, not dequantized.
        let engine = Engine::cpu(SmArch::Sm120);
        let mut session =
            Flux3KleinSession::from_source(engine, cfg, resolver, source, loras, "fp".into(), DType::Bf16, false);
        let delta =
            LoraLayerDelta::new(module, k, n, 1, 1.0, vec![0.0; k], vec![0.0; n], None, LoraFormat::StandardLora)
                .unwrap();
        let adapter = LoraAdapter::from_layers("l", LoraFormat::StandardLora, 1.0, vec![delta]);
        let err = session.set_loras(Arc::new(LoraSet::empty().with_adapter(adapter))).unwrap_err();
        assert!(err.to_string().contains("quantized weight"), "{err}");
    }
}
