//! Thin `ModelPlugin` and warm `ModelSession` adapter for FLUX.3 Image Klein (`_/flux.3-klein`)
//! authored on `strassen::prelude::*` (`Request<'r>`, `Tensor<'r>`, `State<'r>`, `Sampler`,
//! `NdRope`, `NoiseSpec`), `HostAuthorSession`, `CheckpointWeightStore` (native `int8.convrot` /
//! `fp8.rowwise` / `nvfp4` / `bf16` with zero CPU dequantization), unified `AutoencoderKLFlux2`,
//! and native `strassen_llm::qwen3_vl` text encoding.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::LoraSet;
use strassen::author::{AuthorError, AuthorResult, CheckpointMount, CheckpointWeightStore};
use strassen::engine::Engine;
use strassen::kernels::QuantLane;
use strassen::prelude::{
    DType, Grid, HostTensor, Layout, NoiseSpec, Prediction, PredictionKind, Request, Sampler,
    SamplerKind, Tensor, TensorDesc, TokenizeOpts, Truncation,
};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_llm::qwen3_vl::{Qwen3VlConfig, flux3_klein_encode};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::diffusion::{
    STAGE_DECODING, STAGE_DENOISING, STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER,
    detect_component_quant_lane, planar_bf16_neg1_pos1_to_rgba8,
    planar_f32_neg1_pos1_to_rgba8, resolve_dit_attention_decision,
    rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::media::probe_staged_image_dims;
use strassen_model::output::{ImageTaps, emit_rgba8_image_with_taps};
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance, take_wire_field};
use strassen_model::{
    BoundReferenceRecord, HostAuthorSession, ModelError, ModelPlugin, ModelSession,
    NormalizedModelPlugin, PrepareMeta, PreparedInvocation, Result, RunCtx, TextEncodeRequest,
    WeightSlots, decode_staged_image_rgb, mount_hf_llm_checkpoint_slot,
};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS,
    FLUX3_TEXT_MAX_LAYER, FLUX3_UPSCALE_DEFAULT_DENOISE, Flux3KleinConfig, default_guidance,
    default_steps, padded_text_token_len,
};
use crate::layout::{
    Flux3Region, crop_rgba8, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgb, prepare_single_reference_rgb, reference_canvas,
    resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size,
};
use crate::model::{
    KleinAttnPolicy, flux3_klein_cached_step_forward, flux3_klein_conditions_forward,
    flux3_klein_forward_preprojected, flux3_klein_project_text, flux3_rope_tables,
    timestep_sinusoidal_host_tensor,
};

pub type Flux3GenerateInputs = GenerateInput;
pub type Flux3GenerateInputsFields = GenerateInputFields;

const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";

#[derive(Debug, Clone)]
struct PreparedReference { key: String, media: StagedMedia, is_edit: bool, placement_box: Option<[f64; 4]> }

#[derive(Debug, Clone)]
struct NormalizedFlux3Request {
    entrypoint: String, prompt_text: String, negative_prompt: String,
    width: u32, height: u32, aspect_ratio: Option<String>, megapixels: Option<f64>,
    explicit_dimensions: bool, steps: usize, guidance_scale: f32, seed: u64, num_images: u32,
    turbo: bool, upscale: bool, denoise: f64, prompt_drafting: bool, has_edit_target: bool,
    references: Vec<PreparedReference>, init_image: Option<StagedMedia>, regions: Vec<Flux3Region>,
    output_format: ImageFormat, adjustments: Vec<Value>,
}

impl NormalizedFlux3Request {
    fn has_placed_references(&self) -> bool { self.references.iter().any(|r| r.placement_box.is_some()) }
    fn effective_prompt(&self) -> String {
        let boxes: Vec<_> = self.references.iter().map(|r| r.placement_box).collect();
        resolve_flux3_effective_prompt(&self.prompt_text, &boxes, !self.references.is_empty(), &self.regions)
    }
    fn conditioning_ref_count(&self) -> u32 {
        (self.references.len() + usize::from(self.upscale && self.references.is_empty() && self.init_image.is_some())) as u32
    }
}

fn format_klein_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

/// Canonical Qwen3-VL-4B [`TextEncodeRequest`] for FLUX.3 Klein (layers `[4..=32]`, `pad_multiple = 80`).
pub fn flux3_klein_text_encode_request(prompt: &str, expected_hidden_dim: Option<usize>) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(format_klein_chat_prompt(prompt), FLUX3_MAX_TEXT_TOKENS)
        .with_layer_indices(FLUX3_TEXT_LAYERS.iter().map(|&l| l as i32).collect())
        .with_pad_multiple(FLUX3_PAD_MULTIPLE).with_max_layer(FLUX3_TEXT_MAX_LAYER)
        .with_hf_hidden_state_index(true).with_concat_layers(true).with_chat_template_tokens(false, true);
    if let Some(dim) = expected_hidden_dim { req = req.with_expected_hidden_dim(dim); }
    req
}

#[derive(Default)]
struct RenderOptions {
    init_image: Option<StagedMedia>, width_opt: Option<u32>, height_opt: Option<u32>,
    turbo: bool, upscale: bool, denoise_opt: Option<f64>,
}

fn finalize_normalized_request(
    entrypoint: &str,
    fields: GenerateInputFields,
    opts: RenderOptions,
    meta: &PrepareMeta,
) -> Result<NormalizedFlux3Request> {
    let mut prompt = fields.prompt;
    let has_edit = strassen_model::media::order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let mut references: Vec<PreparedReference> = prompt.references.into_iter().enumerate()
        .map(|(i, r)| PreparedReference { key: r.name, media: r.media, placement_box: None, is_edit: i == 0 && has_edit })
        .collect();
    for (k, raw_coords) in fields.boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}")).map_err(ModelError::InvalidInput)?;
        let idx = references.iter().position(|r| !r.key.is_empty() && r.key == k)
            .or_else(|| k.strip_prefix("ref_image_").and_then(|s| s.parse::<usize>().ok()).filter(|&i| i < references.len()))
            .or_else(|| k.strip_prefix("image_").and_then(|s| s.parse::<usize>().ok()).and_then(|n| n.checked_sub(1)).filter(|&i| i < references.len()))
            .ok_or_else(|| ModelError::InvalidInput(format!("FLUX.3 Klein `boxes` key {k:?} does not match any reference image")))?;
        references[idx].placement_box = Some(norm_box);
    }

    let regions = match fields.regions { Some(raw) => parse_flux3_regions(&raw).map_err(ModelError::InvalidInput)?, None => Vec::new() };
    let denoise = denoise_strength(opts.denoise_opt)?.unwrap_or(if opts.upscale { FLUX3_UPSCALE_DEFAULT_DENOISE } else { 1.0 });
    let (rw, rh) = fields.aspect_ratio.as_ref().map_or((1, 1), |ar: &AspectRatio| {
        ((ar.width_part() * 1000.0).round().max(1.0) as u32, (ar.height_part() * 1000.0).round().max(1.0) as u32)
    });
    let (ar_w, ar_h) = resolve_flux3_klein_size(rw, rh, fields.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS)).map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let explicit_dimensions = opts.width_opt.is_some() || opts.height_opt.is_some() || fields.aspect_ratio.is_some();
    let (width, height) = if opts.width_opt.is_some() || opts.height_opt.is_some() {
        let (req_w, req_h) = (u64::from(opts.width_opt.unwrap_or(ar_w)), u64::from(opts.height_opt.unwrap_or(ar_h)));
        if req_w == 0 || req_h == 0 { return Err(ModelError::InvalidInput("`width` and `height` must be positive integers".into())); }
        let (sw, sh, warning) = SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE).snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({"field": "size", "kind": "adjusted", "requested": format!("{req_w}x{req_h}"), "applied": format!("{sw}x{sh}"), "reason": msg, "source": "handler"}));
        }
        (sw, sh)
    } else { (ar_w, ar_h) };

    Ok(NormalizedFlux3Request {
        entrypoint: entrypoint.to_owned(), prompt_text: prompt.text, negative_prompt: fields.negative_prompt.unwrap_or_default(),
        width, height, aspect_ratio: fields.aspect_ratio.map(|a| a.as_str().to_owned()), megapixels: fields.megapixels,
        explicit_dimensions, steps: bounded_steps(fields.steps, default_steps(&meta.variant_name, opts.turbo), FLUX3_BASE_MAX_STEPS as i64)?,
        guidance_scale: image_guidance(fields.guidance, default_guidance(&meta.variant_name, opts.turbo))?,
        seed: fields.seed.unwrap_or(42), num_images: 1, turbo: opts.turbo, upscale: opts.upscale, denoise,
        prompt_drafting: fields.prompt_drafting, has_edit_target: !opts.upscale && references.first().is_some_and(|r| r.is_edit),
        references, init_image: opts.init_image, regions, output_format: ImageFormat::Webp, adjustments,
    })
}

fn estimate_reference_tokens(width: u32, height: u32, ref_count: u32) -> u32 {
    if ref_count == 0 { return 0; }
    u64::from(width.div_ceil(FLUX3_PATCH_PX)).saturating_mul(u64::from(height.div_ceil(FLUX3_PATCH_PX)))
        .saturating_mul(u64::from(ref_count)).min(u64::from(u32::MAX)) as u32
}

fn build_prepared_invocation(req: NormalizedFlux3Request, meta: &PrepareMeta) -> PreparedInvocation {
    let mut features = BTreeMap::from([
        ("width".into(), Value::from(req.width)), ("height".into(), Value::from(req.height)),
        ("steps".into(), Value::from(req.steps)), ("guidance_scale".into(), Value::from(req.guidance_scale)),
        ("seed".into(), Value::from(req.seed)), ("num_images".into(), Value::from(req.num_images)),
        ("turbo".into(), Value::from(req.turbo)), ("block_count".into(), Value::from(meta.block_count)),
        ("prompt_drafting".into(), Value::from(req.prompt_drafting)),
        ("output_format".into(), Value::from(req.output_format.as_str())),
        ("reference_count".into(), Value::from(req.references.len())),
    ]);
    if let Some(ref ar) = req.aspect_ratio { features.insert("aspect_ratio".into(), Value::from(ar.as_str())); }
    if let Some(ref mode) = meta.residency_mode { features.insert("residency_mode".into(), mode.clone()); }
    if req.upscale { features.insert("upscale".into(), Value::from(true)); features.insert("denoise".into(), Value::from(req.denoise)); }
    if req.has_edit_target { features.insert("edit_preserve".into(), Value::from(true)); }
    let geometry = DenoiseGeometry::image(req.width, req.height).with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(estimate_reference_tokens(req.width, req.height, req.conditioning_ref_count()));
    let (entrypoint, adjustments, turbo) = (req.entrypoint.clone(), req.adjustments.clone(), req.turbo);
    PreparedInvocation {
        entrypoint, request: Box::new(req), features, geometry: Some(geometry), adjustments,
        text_pre_encode: None, turbo, variant_override: None, lora_activations: BTreeMap::new(), session_key_tags: BTreeMap::new(),
    }
}

type RopeCacheKey = (u32, u32, usize, Vec<(u32, u32)>);

/// Resident warm session for FLUX.3 Klein backed directly by [`HostAuthorSession`] and [`CheckpointWeightStore`].
pub struct Flux3KleinSession {
    pub config: Flux3KleinConfig, pub vae_config: AutoencoderKlConfig,
    pub quant_lane: QuantLane, pub native_te_mounted: bool, pub host: HostAuthorSession,
    rope_cache: Mutex<Option<(RopeCacheKey, HostTensor, HostTensor)>>,
}

impl Flux3KleinSession { #[inline] pub fn host(&self) -> &HostAuthorSession { &self.host } }

impl ModelSession for Flux3KleinSession {
    fn engines(&self) -> Vec<Arc<Engine>> { vec![Arc::clone(self.host.engine())] }
    fn author_host(&self) -> Option<&HostAuthorSession> { Some(&self.host) }
    fn author_host_mut(&mut self) -> Option<&mut HostAuthorSession> { Some(&mut self.host) }
    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> { let _ = self.host.sync_loras(&loras)?; Ok(()) }
    fn release_scratch(&mut self) { self.host.drain_for_yield(); }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

struct RunEnv<'a> {
    req: &'a NormalizedFlux3Request, dit_cfg: &'a Flux3KleinConfig, vae_cfg: &'a AutoencoderKlConfig,
    alpha: f64, attn_policy: KleinAttnPolicy, native_te_mounted: bool, effective_prompt: &'a str,
    effective_w: u32, effective_h: u32, rows: u32, cols: u32,
    decoded_refs: &'a [(u32, u32, Vec<u8>)], init_decoded: Option<&'a (u32, u32, Vec<u8>)>,
    single_ref_crop_box: Option<(u32, u32, u32, u32)>,
    rope_cache: &'a Mutex<Option<(RopeCacheKey, HostTensor, HostTensor)>>,
}

async fn encode_klein_prompt<'r>(
    req: &mut Request<'r>, prompt: &str, native_te_mounted: bool, expected_dim: usize,
) -> AuthorResult<(Tensor<'r>, usize)> {
    let formatted = format_klein_chat_prompt(prompt);
    let pad_to = if native_te_mounted {
        let toks = req.tokenize(TE_SLOT, &formatted, &TokenizeOpts {
            add_special_tokens: false, parse_special: true, max_tokens: Some(FLUX3_MAX_TEXT_TOKENS), pad_to: None,
        })?;
        Some(padded_text_token_len(toks.len()) as u32)
    } else { Some(FLUX3_PAD_MULTIPLE as u32) };
    let encoded = req.encode_text(TE_SLOT, &flux3_klein_encode(&formatted, pad_to)).reusable().await?;
    let seq = match encoded.hidden.shape() {
        &[s, d] | &[1, s, d] if d == expected_dim && s > 0 && s <= FLUX3_MAX_TEXT_TOKENS => s,
        other => return Err(AuthorError::InvalidShape {
            op: "flux3_klein::encode_prompt".into(),
            detail: format!("expected [S, {expected_dim}] or [1, S, {expected_dim}], got {other:?}"),
        }),
    };
    Ok((encoded.hidden, seq))
}

fn rgb_to_bf16_nchw_host(rgb: &[u8], w: u32, h: u32) -> AuthorResult<HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgb, 3, 3, w, h)
        .map_err(|e| AuthorError::InvalidOp { op: "rgb_to_bf16_nchw".into(), detail: e.to_string() })?;
    HostTensor::from_raw(TensorDesc::new(vec![1, 3, h as usize, w as usize], DType::Bf16, Layout::Nchw), bytes)
}

fn resize_to_canvas_author(rgb: &[u8], sw: u32, sh: u32, ew: u32, eh: u32) -> AuthorResult<Vec<u8>> {
    if sw == ew && sh == eh { return Ok(rgb.to_vec()); }
    resize_cover_crop_rgb8(rgb, sw as usize, sh as usize, ew as usize, eh as usize, RoundingMode::HalfAwayFromZero)
        .map_err(|e| AuthorError::InvalidOp { op: "resize_to_canvas".into(), detail: e.to_string() })
}

async fn execute_klein_request<'r>(
    req: &mut Request<'r>,
    env: &RunEnv<'_>,
) -> AuthorResult<Vec<(Vec<u8>, u32, u32, u64)>> {
    let cfg = env.dit_cfg;
    let patch_px = env.vae_cfg.patch_px();
    let img_tokens = (env.rows as usize) * (env.cols as usize);

    // 1. Text encoding (native `strassen_llm::qwen3_vl` on-device or `RunCtx::text_encoder()`).
    req.stage(if env.native_te_mounted { STAGE_ENCODING_PROMPT } else { STAGE_LOADING_TEXT_ENCODER });
    let (pos_embeds, pos_seq) = encode_klein_prompt(req, env.effective_prompt, env.native_te_mounted, cfg.joint_attention_dim).await?;
    req.tap("text.hidden", &pos_embeds)?;

    let use_cfg = !cfg.flow_map && env.req.guidance_scale > 1.0;
    let neg_pair = if use_cfg {
        Some(encode_klein_prompt(req, &env.req.negative_prompt, env.native_te_mounted, cfg.joint_attention_dim).await?)
    } else {
        None
    };

    // 2. Unified `AutoencoderKLFlux2` encoding for references & optional upscale/img2img start frame.
    let upscale_canvas_rgb = if env.req.upscale && env.decoded_refs.is_empty() && let Some(&(sw, sh, ref rgb)) = env.init_decoded {
        Some(resize_to_canvas_author(rgb, sw, sh, env.effective_w, env.effective_h)?)
    } else {
        None
    };

    let mut ref_tensors: Vec<Tensor<'r>> = Vec::new();
    let mut ref_grids: Vec<(u32, u32)> = Vec::new();
    let total_cond_refs = env.decoded_refs.len() + usize::from(upscale_canvas_rgb.is_some());
    for (w, h, rgb) in env.decoded_refs {
        let (prep_rgb, pw, ph) = if patch_px == FLUX3_PATCH_PX {
            if total_cond_refs <= 1 { let p = prepare_single_reference_rgb(rgb, *w, *h)?; (p.rgb8, p.width, p.height) }
            else { prepare_multi_reference_rgb(rgb, *w, *h)? }
        } else { (rgb.clone(), *w, *h) };
        ref_tensors.push(encode_flux2_rgb_adaptive(req, rgb_to_bf16_nchw_host(&prep_rgb, pw, ph)?, VAE_SLOT, env.vae_cfg).await?);
        ref_grids.push((ph / patch_px, pw / patch_px));
    }
    if let Some(ref canvas_rgb) = upscale_canvas_rgb {
        ref_tensors.push(encode_flux2_rgb_adaptive(req, rgb_to_bf16_nchw_host(canvas_rgb, env.effective_w, env.effective_h)?, VAE_SLOT, env.vae_cfg).await?);
        ref_grids.push((env.rows, env.cols));
    }
    let ref_latents = match ref_tensors.len() { 0 => None, 1 => ref_tensors.pop(), _ => Some(req.compute(&ref_tensors, |ops, ts| ops.concat(&ts, 0)).await?) };
    let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r as usize) * (c as usize)).sum();

    let start_latent = if env.req.denoise < 1.0 && let Some(&(sw, sh, ref rgb)) = env.init_decoded {
        let canvas = match upscale_canvas_rgb { Some(ref up) => up.clone(), None => resize_to_canvas_author(rgb, sw, sh, env.effective_w, env.effective_h)? };
        Some(encode_flux2_rgb_adaptive(req, rgb_to_bf16_nchw_host(&canvas, env.effective_w, env.effective_h)?, VAE_SLOT, env.vae_cfg).await?)
    } else { None };

    let mut sampler = Sampler::new(SamplerKind::Euler, Grid::flow_match_shifted(env.req.steps.max(1), env.alpha)?, PredictionKind::Velocity)?;
    if start_latent.is_some() { sampler = sampler.truncated(Truncation::InsertSigma(env.req.denoise as f32))?; }
    let steps: Vec<_> = sampler.steps().collect();

    let get_rope_host = |seq: usize| -> AuthorResult<(HostTensor, HostTensor)> {
        let key: RopeCacheKey = (env.rows, env.cols, seq, ref_grids.clone());
        if let Ok(guard) = env.rope_cache.lock()
            && let Some((ref k, ref c, ref s)) = *guard
            && *k == key
        {
            return Ok((c.clone(), s.clone()));
        }
        let tbl = flux3_rope_tables(env.rows, env.cols, seq, &ref_grids, cfg)?;
        let (c, s) = (tbl.cos_host_tensor(DType::F32)?, tbl.sin_host_tensor(DType::F32)?);
        if let Ok(mut guard) = env.rope_cache.lock() {
            *guard = Some((key, c.clone(), s.clone()));
        }
        Ok((c, s))
    };
    let (cos_pos_ht, sin_pos_ht) = get_rope_host(pos_seq)?;
    let (cos_pos, sin_pos) = (req.import(cos_pos_ht).await?, req.import(sin_pos_ht).await?);
    let neg_rope = match neg_pair.as_ref() {
        Some((_, n_seq)) if *n_seq != pos_seq => {
            let (cn_ht, sn_ht) = get_rope_host(*n_seq)?;
            Some((req.import(cn_ht).await?, req.import(sn_ht).await?))
        }
        Some(_) => Some((cos_pos.clone(), sin_pos.clone())),
        None => None,
    };

    let t_zero = req.import(timestep_sinusoidal_host_tensor(0.0, cfg.timestep_channels)?).await?;
    let mut t_sins = Vec::with_capacity(steps.len());
    let mut t_target_sins = Vec::with_capacity(if cfg.flow_map { steps.len() } else { 0 });
    for st in &steps {
        t_sins.push(req.import(timestep_sinusoidal_host_tensor(st.sigma(), cfg.timestep_channels)?).await?);
        if cfg.flow_map { t_target_sins.push(req.import(timestep_sinusoidal_host_tensor(st.sigma_next(), cfg.timestep_channels)?).await?); }
    }

    let cached_base = if !cfg.flow_map {
        let pos_cond = req.compute_many(&(&t_zero, &pos_embeds, &cos_pos, &sin_pos, &ref_latents), |ops, (tz, pe, cp, sp, rl)| {
            let ref_in = match rl {
                Some(r) => Some((r, ops.slice(cp, 0, img_tokens + pos_seq, total_ref_tokens)?, ops.slice(sp, 0, img_tokens + pos_seq, total_ref_tokens)?)),
                None => None,
            };
            flux3_klein_conditions_forward(ops, cfg, tz, pe, ops.slice(cp, 0, img_tokens, pos_seq)?, ops.slice(sp, 0, img_tokens, pos_seq)?, ref_in, &env.attn_policy)
        }).reusable().await?;
        let ref_cached = (pos_cond.len() >= 4).then(|| (pos_cond[2].clone(), pos_cond[3].clone()));
        let neg_cached = if let (Some((neg_emb, neg_seq)), Some((cn, sn))) = (neg_pair.as_ref(), neg_rope.as_ref()) {
            let neg_outs = req.compute_many(&(&t_zero, neg_emb, cn, sn), |ops, (tz, ne, cn_v, sn_v)| {
                flux3_klein_conditions_forward(ops, cfg, tz, ne, ops.slice(cn_v, 0, img_tokens, *neg_seq)?, ops.slice(sn_v, 0, img_tokens, *neg_seq)?, None, &env.attn_policy)
            }).reusable().await?;
            Some((neg_outs[0].clone(), neg_outs[1].clone()))
        } else { None };
        Some((pos_cond[0].clone(), pos_cond[1].clone(), ref_cached, neg_cached))
    } else { None };

    let turbo_txt_in = if cfg.flow_map {
        Some(req.compute(&pos_embeds, |ops, pe| flux3_klein_project_text(ops, cfg, pe)).reusable().await?)
    } else { None };

    // 5. On-device FP32 denoising loop (1 compile, 1 CUDA Graph capture, N-1 fast-path replays!).
    let num_images = env.req.num_images.max(1);
    let mut decoded_images = Vec::with_capacity(num_images as usize);
    let (s0, guidance) = (sampler.sigmas()[0], env.req.guidance_scale);

    for img_idx in 0..num_images {
        req.check_cancelled()?;
        let img_seed = env.req.seed.wrapping_add(u64::from(img_idx));
        let init_f32 = match start_latent.as_ref() {
            Some(start) => {
                let noise_bf16 = req.noise(&NoiseSpec::torch_cpu(img_seed, [img_tokens, cfg.in_channels], DType::Bf16))?;
                req.compute(&(&noise_bf16, start), |ops, (n, s)| {
                    ops.add(ops.scale(ops.cast(s, DType::F32)?, 1.0 - s0)?, ops.scale(ops.cast(n, DType::F32)?, s0)?)
                }).await?
            }
            None => req.noise(&NoiseSpec::torch_cpu(img_seed, [img_tokens, cfg.in_channels], DType::F32))?,
        };
        let mut latent_state = req.state(init_f32).await?;

        req.stage(STAGE_DENOISING);
        for (step_idx, step_info) in steps.iter().enumerate() {
            req.check_cancelled()?;
            if let Some((ref pth, ref pmt, ref ref_cached, ref neg_cached)) = cached_base {
                let neg_bundle = neg_cached.as_ref().zip(neg_rope.as_ref())
                    .map(|((nh, nm), (cn, sn))| (nh.clone(), nm.clone(), cn.clone(), sn.clone()));
                req.advance(
                    &mut latent_state,
                    &(step_info.clone(), &t_sins[step_idx], pth, pmt, &cos_pos, &sin_pos, ref_cached, &neg_bundle),
                    |ops, x_f32, (st, t_sin, pth, pmt, cp, sp, rc, nb)| {
                        let x_bf16 = ops.cast(x_f32, DType::Bf16)?;
                        let neg_arg = nb.map(|(nh, nm, cn, sn)| (nh, nm, cn, sn, guidance));
                        let vel = flux3_klein_cached_step_forward(ops, cfg, x_bf16, t_sin, pth, pmt, cp, sp, rc, neg_arg, &env.attn_policy)?;
                        Ok(sampler.step_op(ops, &st, x_f32, Prediction::Velocity(vel), &[])?.0)
                    },
                ).await?;
            } else {
                let t_tgt = t_target_sins.get(step_idx).cloned();
                let txt_in = turbo_txt_in.as_ref().expect("flow_map pre-projected text");
                req.advance(
                    &mut latent_state,
                    &(step_info.clone(), &t_sins[step_idx], &t_zero, txt_in, &cos_pos, &sin_pos, &t_tgt, &ref_latents),
                    |ops, x_f32, (st, t_sin, tz, ti, cp, sp, tt, rl)| {
                        let vel = flux3_klein_forward_preprojected(ops, cfg, ops.cast(x_f32, DType::Bf16)?, ti, t_sin, tz, cp, sp, tt, rl, &env.attn_policy)?;
                        Ok(sampler.step_op(ops, &st, x_f32, Prediction::Velocity(vel), &[])?.0)
                    },
                ).await?;
            }
            req.progress(step_idx + 1, steps.len(), "denoising");
            let _ = req.maybe_yield(step_idx, steps.len())?;
        }

        let final_latent = latent_state.finish();
        req.tap("latent.final", &final_latent)?;

        // 6. On-device unified `AutoencoderKLFlux2` decode (untiled-first, adaptive tile_map on OOM).
        req.stage(STAGE_DECODING);
        let rgb_dev = decode_flux2_tokens_adaptive(req, &final_latent, env.rows as usize, env.cols as usize, VAE_SLOT, env.vae_cfg).await?;
        let rgb_host = req.readback(&rgb_dev).await?;
        let rgba_full = if rgb_host.desc().dtype == DType::Bf16 {
            planar_bf16_neg1_pos1_to_rgba8(rgb_host.bytes(), env.vae_cfg.out_channels, env.effective_w, env.effective_h)
        } else {
            let rgb_f32 = rgb_host.to_f32()?;
            planar_f32_neg1_pos1_to_rgba8(&rgb_f32, env.vae_cfg.out_channels, env.effective_w, env.effective_h)
        }
        .map_err(|e| AuthorError::InvalidOp { op: "flux3_klein::decode".into(), detail: e.to_string() })?;
        let (rgba, out_w, out_h) = match env.single_ref_crop_box {
            Some((l, t, cw, ch)) if cw > 0 && ch > 0 && l + cw <= env.effective_w && t + ch <= env.effective_h => {
                (crop_rgba8(&rgba_full, env.effective_w, l, t, cw, ch), cw, ch)
            }
            _ => (rgba_full, env.effective_w, env.effective_h),
        };
        decoded_images.push((rgba, out_w, out_h, img_seed));
    }

    Ok(decoded_images)
}

// ============================================================================
// Flux3KleinPlugin (`ModelPlugin` Thin Adapter)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Flux3KleinPlugin {
    alpha: f64,
}

impl Default for Flux3KleinPlugin {
    fn default() -> Self { Self::new() }
}

impl Flux3KleinPlugin {
    pub fn new() -> Self { Self { alpha: FLUX3_ALPHA } }
    pub fn with_alpha(mut self, alpha: f64) -> Self { self.alpha = alpha; self }

    fn execute_normalized(&self, ctx: &mut RunCtx<'_>, req: NormalizedFlux3Request) -> Result<ModelOutput> {
        let (dit_cfg, vae_cfg, quant_lane, native_te_mounted) = {
            let sess = ctx.ensure_session::<Flux3KleinSession>(self)?;
            (sess.config.clone(), sess.vae_config.clone(), sess.quant_lane, sess.native_te_mounted)
        };

        let patch_px = vae_cfg.patch_px();
        let (mut init_decoded, mut first_media_dims) = (None, None);
        if let Some(ref init_media) = req.init_image {
            let (w, h, rgb, _) = decode_staged_image_rgb(init_media)?;
            first_media_dims = Some((w, h));
            init_decoded = Some((w, h, rgb));
        }
        let mut decoded_refs = Vec::with_capacity(req.references.len());
        let mut bound_refs = Vec::with_capacity(req.references.len());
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
        ).map_err(ModelError::InvalidInput)?;
        if effective_w == 0 || effective_h == 0 || !effective_w.is_multiple_of(patch_px) || !effective_h.is_multiple_of(patch_px) {
            return Err(ModelError::InvalidInput(format!("FLUX.3 Klein canvas {effective_w}x{effective_h} must be multiples of {patch_px}")));
        }

        let (rows, cols) = (effective_h / patch_px, effective_w / patch_px);
        let target_len = (rows as usize) * (cols as usize);
        let attn_decision = resolve_dit_attention_decision(
            ctx, "flux-3-klein", quant_lane, dit_cfg.head_dim, target_len,
        )?;
        let attn_policy = KleinAttnPolicy {
            use_int8: attn_decision.use_int8,
            min_seq_len: attn_decision.min_seq_len,
            exact_layers: attn_decision.exact_layers.clone(),
        };

        let single_ref_crop_box = if req.references.len() == 1 && req.init_image.is_none() && req.has_edit_target
            && !req.explicit_dimensions && !req.has_placed_references() && !req.upscale && req.megapixels.is_none()
            && let Some((rw, rh)) = first_media_dims
        {
            let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1))?;
            (effective_w == cw && effective_h == ch && (fw != cw || fh != ch)).then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
        } else {
            None
        };

        let effective_prompt = req.effective_prompt();
        let req_profile = ctx.profile();
        let req_attn_backend = ctx.attention_backend();
        let (decoded_images, vram_telemetry) = ctx
            .with_session_split(|sess_dyn, run_ctx| -> Result<_> {
                let sess = sess_dyn.as_any_mut().downcast_mut::<Flux3KleinSession>()
                    .ok_or_else(|| ModelError::Execution("expected Flux3KleinSession".into()))?;
                let env = RunEnv {
                    req: &req, dit_cfg: &dit_cfg, vae_cfg: &vae_cfg, alpha: self.alpha,
                    attn_policy: attn_policy.clone(), native_te_mounted,
                    effective_prompt: &effective_prompt, effective_w, effective_h,
                    rows, cols,
                    decoded_refs: &decoded_refs, init_decoded: init_decoded.as_ref(),
                    single_ref_crop_box, rope_cache: &sess.rope_cache,
                };
                let imgs = sess.host.run_request_with(run_ctx, req.steps.max(1), &env, |r, e| Box::pin(execute_klein_request(r, e)))?;
                let vram = sess.host.last_request_vram_telemetry();
                let stats = sess.host.backend_stats();
                tracing::info!(
                    plugin = FLUX3_KLEIN_SPEC.id, quant_lane = ?sess.quant_lane, native_te = sess.native_te_mounted,
                    profile = ?req_profile, attention_backend = ?req_attn_backend,
                    attn_use_int8 = attn_policy.use_int8, attn_min_seq_len = attn_policy.min_seq_len,
                    attn_exact_layers = ?attn_policy.exact_layers,
                    peak_vram_bytes = vram.peak_vram_bytes, end_used_vram_bytes = vram.end_residency_bytes,
                    end_resident_pinned_b = vram.end_resident_pinned_bytes, vram_cap_bytes = ?vram.vram_cap_bytes,
                    vram_sampling_source = vram.sample_source, vram_sampling_interval_ms = vram.sampling_interval_ms,
                    cuda_graph_captures = stats.cuda_graph_captures, cuda_graph_replays = stats.cuda_graph_replays,
                    pinned_uploaded_last_b = stats.pinned_bytes_uploaded_last_run,
                    pinned_evicted_total = stats.pinned_weights_evicted_total,
                    resident_pinned_b = stats.resident_pinned_bytes,
                    executed_kernels = ?sess.host.executed_kernels(), "FLUX.3 Klein request complete"
                );
                Ok((imgs, vram))
            })
            .ok_or_else(|| ModelError::Execution("Flux3KleinSession missing after ensure_session".into()))??;

        let num_images = decoded_images.len();
        let mut artifacts = Vec::with_capacity(num_images);
        let mut final_out_dims = (effective_w, effective_h);
        for (idx, (rgba, out_w, out_h, img_seed)) in decoded_images.into_iter().enumerate() {
            final_out_dims = (out_w, out_h);
            ctx.progress(idx + 1, num_images);
            artifacts.push(emit_rgba8_image_with_taps(
                ctx, &rgba, out_w, out_h, req.output_format, Some(img_seed), Some(effective_prompt.clone()), false, ImageTaps::Every,
            )?);
        }

        let meta = ctx.run_meta_mut();
        meta.prompt = effective_prompt;
        (meta.width, meta.height, meta.seed, meta.format) = (final_out_dims.0, final_out_dims.1, req.seed, req.output_format);
        meta.echo_input("steps", req.steps);
        meta.echo_input("guidance", req.guidance_scale);
        meta.references = bound_refs;
        meta.peak_vram_bytes = vram_telemetry.peak_vram_bytes;
        meta.adjustments = req.adjustments;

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
    fn uses_legacy_shared_flux2_vae(&self) -> bool { false }

    fn load_session(&self, engine: Arc<Engine>, weights: &WeightSlots) -> Result<Box<dyn ModelSession>> {
        let ckpt = weights.checkpoint("transformer")
            .ok_or_else(|| ModelError::Weights("FLUX.3 Klein requires `transformer` checkpoint slot".into()))?;
        let comp = ckpt.component("transformer")
            .map_err(|e| ModelError::Weights(format!("missing `transformer` component: {e}")))?;
        let config = Flux3KleinConfig::from_component(comp)?;
        let quant_lane = detect_component_quant_lane(comp);

        let store = Arc::new(CheckpointWeightStore::new());
        store.mount(CheckpointMount::new("model", Arc::clone(ckpt), "transformer"))
            .map_err(|e| ModelError::Weights(format!("mount FLUX.3 Klein transformer: {e}")))?;

        let vae_ckpt = weights.checkpoint(VAE_SLOT).or_else(|| weights.checkpoint_by_leaf(VAE_SLOT))
            .ok_or_else(|| ModelError::Weights("FLUX.3 Klein requires `vae` checkpoint slot".into()))?;
        let vae_config = mount_autoencoder_kl_slot(&store, VAE_SLOT, Arc::clone(vae_ckpt), VAE_SLOT)
            .map_err(|e| ModelError::Weights(format!("mount FLUX.3 Klein VAE: {e}")))?;

        let native_te = weights
            .checkpoint(TE_SLOT)
            .or_else(|| weights.checkpoint_by_leaf(TE_SLOT))
            .and_then(|te_ckpt| {
                let (cfg_bytes, tok) = mount_hf_llm_checkpoint_slot(&store, TE_SLOT, te_ckpt)?;
                let mut te_cfg = Qwen3VlConfig::from_hf_config_json(&cfg_bytes).ok()?;
                te_cfg.layers = te_cfg.layers.min(FLUX3_TEXT_MAX_LAYER);
                te_cfg.validate().ok()?;
                Some((te_cfg, tok))
            });

        let mut host = HostAuthorSession::open_for_session(engine, weights, store)?;
        let native_te_mounted = if let Some((te_cfg, te_tok)) = native_te {
            host = host.with_slot_config(TE_SLOT, &te_cfg)?.with_tokenizer(TE_SLOT, te_tok).without_text_encoder_role(TE_SLOT);
            true
        } else {
            host = host.with_text_encode_template(flux3_klein_text_encode_request("", Some(config.joint_attention_dim)));
            false
        };

        Ok(Box::new(Flux3KleinSession {
            config, vae_config, quant_lane, native_te_mounted, host, rope_cache: Mutex::new(None),
        }))
    }

    fn prepare(&self, entrypoint: &str, payload: Value, meta: &PrepareMeta) -> Result<PreparedInvocation> {
        let ep = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" | "image" | "upscale" => entrypoint,
            other => return Err(ModelError::InvalidInput(format!("plugin `{}` does not support entrypoint `{other}`", FLUX3_KLEIN_SPEC.id))),
        };
        let mut norm = self.normalize_request(ep, payload)?;
        let (fields, opts) = match ep {
            "generate" => {
                let (width_opt, height_opt) = (take_wire_field(&mut norm, "generate", "width", &[])?, take_wire_field(&mut norm, "generate", "height", &[])?);
                (GenerateInput::from_wire_value(norm)?.into_fields(), RenderOptions { width_opt, height_opt, ..Default::default() })
            }
            "generate_turbo" => {
                let GenerateTurboInputFields { prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting } =
                    GenerateTurboInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting, guidance: None, negative_prompt: None },
                 RenderOptions { turbo: true, ..Default::default() })
            }
            "image" => {
                let ImageInputFields { prompt, turbo, aspect_ratio, megapixels, seed, boxes, regions, prompt_drafting } =
                    ImageInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt, aspect_ratio, megapixels: Some(megapixels as f64), seed, steps: None, boxes, regions, prompt_drafting, guidance: None, negative_prompt: None },
                 RenderOptions { turbo, ..Default::default() })
            }
            "upscale" => {
                let UpscaleInputFields { image, megapixels, denoise, seed } = UpscaleInput::from_wire_value(norm)?.into_fields();
                (GenerateInputFields { prompt: PromptInput::default(), aspect_ratio: None, megapixels: Some(megapixels as f64), seed, steps: None, boxes: BTreeMap::new(), regions: None, prompt_drafting: true, guidance: None, negative_prompt: None },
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
                    .with_reference_tokens(estimate_reference_tokens(ew, eh, req.conditioning_ref_count())),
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

#[cfg(test)]
mod normalize_tests {
    use super::*;
    use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy};
    use strassen_model::LocalRunHarness;

    #[test]
    fn catalog_normalization_preserves_runtime_fields_and_rejects_unknown_fields() {
        let plugin = Flux3KleinPlugin::new();
        let meta = PrepareMeta::default();
        let prepared = plugin.prepare("", json!({"prompt": "skyline", "width": 1024, "height": 1024, "seed": 42}), &meta).unwrap();
        let req = prepared.into_request::<NormalizedFlux3Request>().unwrap();
        assert_eq!((req.width, req.height, req.seed, req.num_images), (1024, 1024, 42, 1));
        assert!(plugin.prepare("generate", json!({"width": "bad"}), &meta).is_err());
        assert!(plugin.prepare("generate", json!({"prompt": "a", "unknown": 0}), &meta).is_err());
    }

    #[test]
    fn turbo_and_base_plan_selection_and_sigma_schedule_match_upstream() {
        let plugin = Flux3KleinPlugin::new();
        let meta = PrepareMeta::default();

        let base = plugin.prepare("generate", json!({"prompt": "fox"}), &meta).unwrap();
        assert!(!base.turbo);
        let base_req = base.into_request::<NormalizedFlux3Request>().unwrap();
        assert_eq!(base_req.steps, crate::config::FLUX3_BASE_DEFAULT_STEPS);
        assert_eq!(base_req.guidance_scale, crate::config::FLUX3_BASE_DEFAULT_GUIDANCE);

        let turbo = plugin.prepare("generate_turbo", json!({"prompt": "fox"}), &meta).unwrap();
        assert!(turbo.turbo);
        let turbo_req = turbo.into_request::<NormalizedFlux3Request>().unwrap();
        assert_eq!(turbo_req.steps, crate::config::FLUX3_TURBO_DEFAULT_STEPS);
        assert_eq!(turbo_req.guidance_scale, 1.0);

        let img_turbo = plugin.prepare("image", json!({"prompt": "fox", "turbo": true}), &meta).unwrap();
        assert!(img_turbo.turbo);
        let img_base = plugin.prepare("image", json!({"prompt": "fox", "turbo": false}), &meta).unwrap();
        assert!(!img_base.turbo);

        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(16, FLUX3_ALPHA).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let sigmas = sampler.sigmas();
        assert_eq!(sigmas.len(), 17);
        assert_eq!(sigmas[0], 1.0);
        assert_eq!(*sigmas.last().unwrap(), 0.0);
        assert!((f64::from(sigmas[1]) - 0.995_850_6).abs() < 1e-5);
        assert!((f64::from(sigmas[15]) - 0.516_129).abs() < 1e-5);

        let trunc = sampler.truncated(Truncation::InsertSigma(0.6)).unwrap();
        assert!((trunc.sigmas()[0] - 0.6).abs() < 1e-6);
        assert_eq!(*trunc.sigmas().last().unwrap(), 0.0);
        assert!(trunc.sigmas().windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn prompt_wrapping_and_4081_to_4096_padding_match_klein_spec() {
        assert_eq!(padded_text_token_len(0), 80);
        assert_eq!(padded_text_token_len(1), 80);
        assert_eq!(padded_text_token_len(80), 80);
        assert_eq!(padded_text_token_len(81), 160);
        assert_eq!(padded_text_token_len(4080), 4080);
        assert_eq!(padded_text_token_len(4081), 4096);
        assert_eq!(padded_text_token_len(4096), 4096);
        assert_eq!(padded_text_token_len(5000), 4096);

        let req = flux3_klein_text_encode_request("alpine sunrise", Some(20_480));
        assert_eq!(req.prompt, "<|im_start|>user\nalpine sunrise<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(req.max_tokens, 4096);
        assert_eq!(req.pad_multiple, Some(80));
        assert_eq!(req.max_layer, Some(FLUX3_TEXT_MAX_LAYER));
        assert_eq!(req.layer_indices, FLUX3_TEXT_LAYERS.iter().map(|&l| l as i32).collect::<Vec<_>>());
        assert_eq!(req.expected_hidden_dim, Some(20_480));
        assert!(req.hf_hidden_state_index && req.concat_layers && !req.add_special_tokens && req.parse_special);
    }

    #[test]
    fn s4_attention_policy_honors_exact_flash_int8_and_refuses_cudnn_before_ready() {
        let mut harness = LocalRunHarness::new();

        // 1. Exact profile on INT8 weights disables INT8 attention.
        let ctx_exact = harness.ctx().unwrap().with_policies(InferenceProfile::Exact, None, QuantPolicy::auto());
        let d_exact = resolve_dit_attention_decision(&ctx_exact, "flux-3-klein", QuantLane::Int8ConvRot, 128, 4096).unwrap();
        assert!(!d_exact.use_int8);

        // 2. Explicit FlashAttention on INT8 weights disables INT8 attention.
        let ctx_flash = harness.ctx().unwrap().with_policies(InferenceProfile::Quality, Some(AttentionBackend::FlashAttention), QuantPolicy::auto());
        let d_flash = resolve_dit_attention_decision(&ctx_flash, "flux-3-klein", QuantLane::Int8ConvRot, 128, 4096).unwrap();
        assert!(!d_flash.use_int8);

        // 3. Explicit Int8Mma works independently of weight quantization (even on BF16 weights!).
        let ctx_int8 = harness.ctx().unwrap().with_policies(InferenceProfile::Quality, Some(AttentionBackend::Int8Mma), QuantPolicy::auto());
        let d_int8_bf16 = resolve_dit_attention_decision(&ctx_int8, "flux-3-klein", QuantLane::Bf16, 128, 512).unwrap();
        assert!(d_int8_bf16.use_int8);
        assert_eq!(d_int8_bf16.min_seq_len, 128);
        assert!(d_int8_bf16.exact_layers.is_empty());

        // 4. Default Quality auto on INT8 weights uses INT8 above 2048 tokens with block-0 exact protection.
        let ctx_qual = harness.ctx().unwrap().with_policies(InferenceProfile::Quality, None, QuantPolicy::auto());
        let d_qual = resolve_dit_attention_decision(&ctx_qual, "flux-3-klein", QuantLane::Int8ConvRot, 128, 4096).unwrap();
        assert!(d_qual.use_int8);
        assert_eq!(d_qual.exact_layers, vec![0]);

        // 5. Explicit Cudnn is refused loudly BEFORE Ready (cannot be distinguished from FA2 on d=128 MHA).
        let ctx_cudnn = harness.ctx().unwrap().with_policies(InferenceProfile::Quality, Some(AttentionBackend::Cudnn), QuantPolicy::auto());
        assert!(resolve_dit_attention_decision(&ctx_cudnn, "flux-3-klein", QuantLane::Int8ConvRot, 128, 4096).is_err());

        // 6. Contradictory Exact + Int8Mma is refused loudly BEFORE Ready.
        let ctx_conflict = harness.ctx().unwrap().with_policies(InferenceProfile::Exact, Some(AttentionBackend::Int8Mma), QuantPolicy::auto());
        assert!(resolve_dit_attention_decision(&ctx_conflict, "flux-3-klein", QuantLane::Int8ConvRot, 128, 4096).is_err());
    }
}
