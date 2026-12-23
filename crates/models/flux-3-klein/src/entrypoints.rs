//! Pure `#[entrypoint]` + `req.sample` implementation of FLUX.3 Image Klein (`_/flux.3-klein`)
//! with ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO handwritten denoise loop, and ONE immutable
//! resolved staged-media layout shared by both admission and execution (`GEMINI-NEXT-9` §3.1,
//! `GEMINI-NEXT-10` §4, `AUDIT.md` Pilot #1).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{AspectRatio, ImageFormat, ModelInputs, PromptInput, SchemaError, StagedInputs};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
};
use strassen_llm::qwen3_vl::flux3_klein_encode;
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::diffusion::{
    STAGE_DECODING, STAGE_DENOISING, STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER,
    planar_bf16_neg1_pos1_to_rgba8, planar_f32_neg1_pos1_to_rgba8,
    reference_conditioned_torch_cpu_noise, rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPackage, EntrypointPrepareHints, EntrypointSlotMount,
    PrepareMeta, SlotMountKind, StagedMediaRegistration,
};
use strassen_model::media::{
    order_edit_reference, probe_staged_image_dims, staged_image_path, staged_media_digest,
};
use strassen_model::prepare::{
    bounded_steps, denoise_strength, image_guidance, normalize_request_for_spec, take_wire_field,
};
use strassen_model::{BoundReferenceRecord, DeferredStagedMedia, ModelError, TextEncodeRequest, WeightSlots};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE, FLUX3_MULTI_REFERENCE_MAX_PIXELS, FLUX3_PAD_MULTIPLE,
    FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER, FLUX3_UPSCALE_DEFAULT_DENOISE,
    Flux3KleinConfig, default_guidance, default_steps, padded_text_token_len,
};
use crate::layout::{
    crop_rgba8, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgb, prepare_single_reference_rgb, reference_canvas,
    resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size,
};
use crate::model::{
    flux3_klein_cached_step_forward, flux3_klein_cached_step_pair,
    flux3_klein_conditions_forward, flux3_klein_forward_preprojected, flux3_klein_project_text,
    flux3_rope_tables, timestep_sinusoidal_host_tensor,
};

pub type Flux3GenerateInputs = GenerateInput;
pub type Flux3GenerateInputsFields = GenerateInputFields;

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const LAYOUT_CONFIG_SLOT: &str = "klein_layout";
const FLUX3_KLEIN_I2I_NOISE_DOMAIN: &str = "flux-3-klein.i2i-noise-stream/1:";

/// Derive FLUX.3 Klein's initial latent [`NoiseSpec`].
///
/// - **Text-to-image (`ref_digests.is_empty()`):** stream `0` (`NoiseKey::new(seed, 0, 0)`),
///   bit-identical to `NoiseSpec::torch_cpu(seed, [img_tokens, in_channels], dtype)`.
/// - **Reference editing / upscale (`!ref_digests.is_empty()`):** deterministic non-zero stream
///   (`| 1`) hashed from ordered reference content digests via
///   [`reference_conditioned_torch_cpu_noise`], preventing rectified-flow same-noise self-resonance.
pub fn flux3_klein_latent_noise_spec(
    seed: u64,
    img_tokens: usize,
    in_channels: usize,
    dtype: DType,
    ref_digests: &[String],
) -> NoiseSpec {
    reference_conditioned_torch_cpu_noise(
        seed,
        FLUX3_KLEIN_I2I_NOISE_DOMAIN,
        ref_digests,
        [img_tokens, in_channels],
        dtype,
    )
}

/// Immutable resolved reference entry computed ONCE after staging and reused by BOTH admission
/// geometry estimation and execution (`AUDIT.md` Pilot #1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KleinResolvedRef {
    pub artifact_id: String,
    #[serde(default)]
    pub digest: String,
    pub is_edit: bool,
    pub src_width: u32,
    pub src_height: u32,
    pub prep_width: u32,
    pub prep_height: u32,
}

/// Immutable resolved request geometry computed ONCE after staging and injected into
/// `req.config::<KleinResolvedLayout>("klein_layout")` so admission and execution NEVER drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KleinResolvedLayout {
    pub effective_prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub rows: u32,
    pub cols: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub turbo: bool,
    pub upscale: bool,
    pub denoise: f64,
    pub references: Vec<KleinResolvedRef>,
    pub init_artifact_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_digest: Option<String>,
    pub single_ref_crop_box: Option<(u32, u32, u32, u32)>,
    pub total_ref_tokens: u32,
}

/// Canonical Qwen3-VL-4B chat prompt framing for FLUX.3 Klein.
pub fn format_klein_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

/// Canonical Qwen3-VL-4B [`TextEncodeRequest`] for FLUX.3 Klein (layers `[4..=32]`, `pad_multiple = 80`).
pub fn flux3_klein_text_encode_request(
    prompt: &str,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(format_klein_chat_prompt(prompt), FLUX3_MAX_TEXT_TOKENS)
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

/// Exact prepared reference pixel dimensions matching `prepare_single_reference_rgb` /
/// `prepare_multi_reference_rgb` without decoding pixels, so admission and execution see identical
/// reference token counts (`AUDIT.md` Pilot #1: 512² target + 2048² ref => 16,384 ref tokens).
pub fn prepared_reference_dims(src_w: u32, src_h: u32, total_cond_refs: usize) -> strassen::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(strassen::Error::Config(format!(
            "reference image dimensions must be non-zero, got {src_w}x{src_h}"
        )));
    }
    if total_cond_refs <= 1 {
        let (_, (cw, ch)) = reference_canvas(src_w, src_h)?;
        return Ok((cw, ch));
    }
    let (mut w, mut h) = (src_w, src_h);
    if u64::from(w) * u64::from(h) > FLUX3_MULTI_REFERENCE_MAX_PIXELS {
        let scale = (FLUX3_MULTI_REFERENCE_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt();
        w = ((f64::from(w) * scale) as u32).max(FLUX3_PATCH_PX);
        h = ((f64::from(h) * scale) as u32).max(FLUX3_PATCH_PX);
    }
    let (crop_w, crop_h) = ((w / FLUX3_PATCH_PX) * FLUX3_PATCH_PX, (h / FLUX3_PATCH_PX) * FLUX3_PATCH_PX);
    if crop_w == 0 || crop_h == 0 {
        return Err(strassen::Error::Config("multi-reference image smaller than patch stride".into()));
    }
    Ok((crop_w, crop_h))
}

fn token_count_for_dims(w: u32, h: u32) -> u32 {
    u64::from(w.div_ceil(FLUX3_PATCH_PX))
        .saturating_mul(u64::from(h.div_ceil(FLUX3_PATCH_PX)))
        .min(u64::from(u32::MAX)) as u32
}

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `generate_turbo`, `image`, `upscale`)
// ============================================================================

#[entrypoint(package = "_/flux.3-klein")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let layout = resolve_or_fallback_layout(req, "generate", input.into_fields(), false, false, None)?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let GenerateTurboInputFields {
        prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
    } = input.into_fields();
    let fields = GenerateInputFields {
        prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
        guidance: None, negative_prompt: None,
    };
    let layout = resolve_or_fallback_layout(req, "generate_turbo", fields, true, false, None)?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let ImageInputFields {
        prompt, turbo, aspect_ratio, megapixels, seed, boxes, regions, prompt_drafting,
    } = input.into_fields();
    let fields = GenerateInputFields {
        prompt, aspect_ratio, megapixels: Some(megapixels as f64), seed, steps: None, boxes,
        regions, prompt_drafting, guidance: None, negative_prompt: None,
    };
    let layout = resolve_or_fallback_layout(req, "image", fields, turbo, false, None)?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let UpscaleInputFields { image: _init, megapixels, denoise, seed } = input.into_fields();
    let fields = GenerateInputFields {
        prompt: PromptInput::default(), aspect_ratio: None, megapixels: Some(megapixels as f64),
        seed, steps: None, boxes: BTreeMap::new(), regions: None, prompt_drafting: true,
        guidance: None, negative_prompt: None,
    };
    let layout = resolve_or_fallback_layout(req, "upscale", fields, true, true, Some(denoise))?;
    run_klein_entrypoint(req, &layout).await
}

fn resolve_or_fallback_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fields: GenerateInputFields,
    turbo: bool,
    upscale: bool,
    denoise_opt: Option<f64>,
) -> Result<KleinResolvedLayout> {
    if let Ok(resolved) = req.config::<KleinResolvedLayout>(LAYOUT_CONFIG_SLOT) {
        return Ok(resolved);
    }
    let meta = PrepareMeta::default();
    let built = build_resolved_layout(
        entrypoint, fields, RenderOpts { turbo, upscale, denoise_opt, ..Default::default() }, &meta, None,
    )
    .map_err(|e| AuthorError::InvalidOp { op: format!("flux3_klein::{entrypoint}"), detail: e.to_string() })?;
    Ok(built.layout)
}

async fn encode_klein_prompt<'r>(
    req: &mut Request<'r>,
    prompt: &str,
    expected_dim: usize,
) -> Result<(Tensor<'r>, usize)> {
    let formatted = format_klein_chat_prompt(prompt);
    let pad_to = match req.tokenize(
        TE_SLOT,
        &formatted,
        &TokenizeOpts {
            add_special_tokens: false,
            parse_special: true,
            max_tokens: Some(FLUX3_MAX_TEXT_TOKENS),
            pad_to: None,
        },
    ) {
        Ok(toks) => Some(padded_text_token_len(toks.len()) as u32),
        Err(_) => Some(FLUX3_PAD_MULTIPLE as u32),
    };
    let encoded = req
        .reusable()
        .encode_text(TE_SLOT, &flux3_klein_encode(&formatted, pad_to))
        .await?;
    let seq = match encoded.hidden.shape() {
        &[s, d] | &[1, s, d] if d == expected_dim && s > 0 && s <= FLUX3_MAX_TEXT_TOKENS => s,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "flux3_klein::encode_prompt".into(),
                detail: format!("expected [S, {expected_dim}] or [1, S, {expected_dim}], got {other:?}"),
            });
        }
    };
    Ok((encoded.hidden, seq))
}

fn rgb_to_bf16_nchw_host(rgb: &[u8], w: u32, h: u32) -> Result<HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgb, 3, 3, w, h)
        .map_err(|e| AuthorError::InvalidOp { op: "rgb_to_bf16_nchw".into(), detail: e.to_string() })?;
    HostTensor::from_raw(
        TensorDesc::new(vec![1, 3, h as usize, w as usize], DType::Bf16, Layout::Nchw),
        bytes,
    )
}

fn resize_to_canvas_author(rgb: &[u8], sw: u32, sh: u32, ew: u32, eh: u32) -> Result<Vec<u8>> {
    if sw == ew && sh == eh {
        return Ok(rgb.to_vec());
    }
    resize_cover_crop_rgb8(rgb, sw as usize, sh as usize, ew as usize, eh as usize, RoundingMode::HalfAwayFromZero)
        .map_err(|e| AuthorError::InvalidOp { op: "resize_to_canvas".into(), detail: e.to_string() })
}

async fn run_klein_entrypoint<'r>(req: &mut Request<'r>, layout: &KleinResolvedLayout) -> Result<Image> {
    let cfg: Flux3KleinConfig = req.config(DIT_SLOT)?;
    let vae_cfg: AutoencoderKlConfig = req.config(VAE_SLOT)?;
    let attention = req.dense_attention();
    let patch_px = vae_cfg.patch_px();
    let (rows, cols) = (layout.height / patch_px, layout.width / patch_px);
    let img_tokens = (rows as usize) * (cols as usize);

    // 1. Prompt encoding (native `strassen_llm::qwen3_vl` on-device or host TE bridge).
    let has_native_te = req.tokenizer(TE_SLOT).is_ok();
    req.stage(if has_native_te { STAGE_ENCODING_PROMPT } else { STAGE_LOADING_TEXT_ENCODER });
    let (pos_embeds, pos_seq) = encode_klein_prompt(req, &layout.effective_prompt, cfg.joint_attention_dim).await?;
    req.tap("text.hidden", &pos_embeds)?;

    let use_cfg = !cfg.flow_map && layout.guidance_scale > 1.0;
    let neg_pair = if use_cfg {
        Some(encode_klein_prompt(req, &layout.negative_prompt, cfg.joint_attention_dim).await?)
    } else {
        None
    };

    // 2. Unified `AutoencoderKLFlux2` encoding for references & optional upscale/img2img start frame.
    //    On upscale (`upscale && references.is_empty()`), VAE-encode the upscaled canvas ONCE and
    //    reuse the exact same device tensor handle for both reference conditioning and `start_latent`!
    let mut ref_tensors: Vec<Tensor<'r>> = Vec::new();
    let mut ref_grids: Vec<(u32, u32)> = Vec::new();
    let is_single_upscale_canvas = layout.upscale && layout.references.is_empty() && layout.init_artifact_id.is_some();
    let total_cond_refs = layout.references.len() + usize::from(is_single_upscale_canvas);

    for r in &layout.references {
        let img_handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&img_handle).await?;
        let rgb = host_img.to_rgb8()?;
        let (w, h) = (host_img.width(), host_img.height());
        let (prep_rgb, pw, ph) = if patch_px == FLUX3_PATCH_PX {
            if total_cond_refs <= 1 {
                let p = prepare_single_reference_rgb(&rgb, w, h)?;
                (p.rgb8, p.width, p.height)
            } else {
                prepare_multi_reference_rgb(&rgb, w, h)?
            }
        } else {
            (rgb, w, h)
        };
        ref_tensors.push(
            encode_flux2_rgb_adaptive(req, rgb_to_bf16_nchw_host(&prep_rgb, pw, ph)?, VAE_SLOT, &vae_cfg).await?,
        );
        ref_grids.push((ph / patch_px, pw / patch_px));
    }

    let mut start_latent: Option<Tensor<'r>> = None;
    if let Some(ref init_id) = layout.init_artifact_id {
        let needs_ref = is_single_upscale_canvas;
        let needs_start = layout.denoise < 1.0;
        if needs_ref || needs_start {
            let init_handle = req.staged_image(init_id)?;
            let host_img = req.open_image(&init_handle).await?;
            let rgb = host_img.to_rgb8()?;
            let canvas_rgb = resize_to_canvas_author(&rgb, host_img.width(), host_img.height(), layout.width, layout.height)?;
            let encoded_canvas = encode_flux2_rgb_adaptive(
                req,
                rgb_to_bf16_nchw_host(&canvas_rgb, layout.width, layout.height)?,
                VAE_SLOT,
                &vae_cfg,
            )
            .await?;
            if needs_ref {
                ref_tensors.push(encoded_canvas.clone());
                ref_grids.push((rows, cols));
            }
            if needs_start {
                start_latent = Some(encoded_canvas);
            }
        }
    }

    let ref_latents = match ref_tensors.len() {
        0 => None,
        1 => ref_tensors.pop(),
        _ => Some(req.compute(&ref_tensors, |ops, ts| ops.concat(&ts, 0)).await?),
    };
    let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r as usize) * (c as usize)).sum();

    // 3. Build Sampler with precomputed sinusoidal timestep tensor tables (1 CUDA Graph capture,
    //    N - 1 zero-copy replays with 0 B H2D per step!).
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(layout.steps.max(1), FLUX3_ALPHA)?,
        PredictionKind::Velocity,
    )?;
    if start_latent.is_some() {
        sampler = sampler.truncated(Truncation::InsertSigma(layout.denoise as f32))?;
    }
    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
    let mut t_sins = Vec::with_capacity(steps_vec.len());
    let mut t_target_sins = Vec::with_capacity(if cfg.flow_map { steps_vec.len() } else { 0 });
    for st in &steps_vec {
        t_sins.push(timestep_sinusoidal_host_tensor(st.sigma(), cfg.timestep_channels)?);
        if cfg.flow_map {
            t_target_sins.push(timestep_sinusoidal_host_tensor(st.sigma_next(), cfg.timestep_channels)?);
        }
    }
    sampler = sampler.with_tensor_table("t_sin", t_sins)?;
    if cfg.flow_map {
        sampler = sampler.with_tensor_table("t_target_sin", t_target_sins)?;
    }

    // 4. 4D interleaved RoPE tables + pre-computed text/reference condition caches.
    let rope_pos = flux3_rope_tables(rows, cols, pos_seq, &ref_grids, &cfg)?;
    let cos_pos = req.import(rope_pos.cos_host_tensor(DType::F32)?).await?;
    let sin_pos = req.import(rope_pos.sin_host_tensor(DType::F32)?).await?;
    let neg_rope = match neg_pair.as_ref() {
        Some((_, n_seq)) if *n_seq != pos_seq => {
            let rope_neg = flux3_rope_tables(rows, cols, *n_seq, &ref_grids, &cfg)?;
            Some((
                req.import(rope_neg.cos_host_tensor(DType::F32)?).await?,
                req.import(rope_neg.sin_host_tensor(DType::F32)?).await?,
            ))
        }
        Some(_) => Some((cos_pos.clone(), sin_pos.clone())),
        None => None,
    };
    let t_zero = req.import(timestep_sinusoidal_host_tensor(0.0, cfg.timestep_channels)?).await?;

    let mut ref_digests: Vec<String> = layout
        .references
        .iter()
        .map(|r| {
            if r.digest.is_empty() {
                r.artifact_id.clone()
            } else {
                r.digest.clone()
            }
        })
        .collect();
    if let Some(ref init_id) = layout.init_artifact_id {
        let init_dig = layout
            .init_digest
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(init_id.as_str());
        ref_digests.push(init_dig.to_owned());
    }

    let s0 = sampler.sigmas()[0];
    let init_f32 = match start_latent.as_ref() {
        Some(start) => {
            let noise_bf16 = req.noise(&flux3_klein_latent_noise_spec(
                layout.seed,
                img_tokens,
                cfg.in_channels,
                DType::Bf16,
                &ref_digests,
            ))?;
            req.compute(&(&noise_bf16, start), |ops, (n, s)| {
                ops.add(
                    ops.scale(ops.cast(s, DType::F32)?, 1.0 - s0)?,
                    ops.scale(ops.cast(n, DType::F32)?, s0)?,
                )
            })
            .await?
        }
        None => req.noise(&flux3_klein_latent_noise_spec(
            layout.seed,
            img_tokens,
            cfg.in_channels,
            DType::F32,
            &ref_digests,
        ))?,
    };

    // 5. On-device FP32 denoising through canonical `req.sample(...)`!
    req.stage(STAGE_DENOISING);
    let final_latent = if cfg.flow_map {
        let txt_in = req
            .reusable()
            .compute(&pos_embeds, |ops, pe| flux3_klein_project_text(ops, &cfg, pe))
            .await?;
        let cond = (&t_zero, &txt_in, &cos_pos, &sin_pos, &ref_latents);
        req.sample(init_f32, &sampler, &cond, |ops, x_f32, st, (tz, ti, cp, sp, rl)| {
            let t_sin = st.tensor("t_sin")?;
            let t_tgt = st.tensor("t_target_sin")?;
            flux3_klein_forward_preprojected(
                ops, &cfg, ops.cast(x_f32, DType::Bf16)?, ti, t_sin, tz, cp, sp, Some(t_tgt), rl, &attention,
            )
        })
        .await?
    } else {
        let pos_cond = req
            .reusable()
            .compute_many(&(&t_zero, &pos_embeds, &cos_pos, &sin_pos, &ref_latents), |ops, (tz, pe, cp, sp, rl)| {
                let ref_in = match rl {
                    Some(r) => Some((
                        r,
                        ops.slice(cp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                        ops.slice(sp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                    )),
                    None => None,
                };
                flux3_klein_conditions_forward(
                    ops, &cfg, tz, pe, ops.slice(cp, 0, img_tokens, pos_seq)?, ops.slice(sp, 0, img_tokens, pos_seq)?, ref_in, &attention,
                )
            })
            .await?;
        let ref_cached = (pos_cond.len() >= 4).then(|| (pos_cond[2].clone(), pos_cond[3].clone()));
        let pos_branch = (pos_cond[0].clone(), pos_cond[1].clone(), cos_pos.clone(), sin_pos.clone(), ref_cached.clone());

        if let (Some((neg_emb, neg_seq)), Some((cn, sn))) = (neg_pair.as_ref(), neg_rope.as_ref()) {
            let neg_outs = req
                .reusable()
                .compute_many(&(&t_zero, neg_emb, cn, sn), |ops, (tz, ne, cn_v, sn_v)| {
                    flux3_klein_conditions_forward(
                        ops, &cfg, tz, ne, ops.slice(cn_v, 0, img_tokens, *neg_seq)?, ops.slice(sn_v, 0, img_tokens, *neg_seq)?, None, &attention,
                    )
                })
                .await?;
            let neg_branch = (neg_outs[0].clone(), neg_outs[1].clone(), cn.clone(), sn.clone(), ref_cached);
            let guided = Guided::new(pos_branch, neg_branch, Guidance::Cfg { scale: layout.guidance_scale });
            req.sample(init_f32, &sampler, &guided, |ops, x_f32, st, br| {
                let t_sin = st.tensor("t_sin")?;
                flux3_klein_cached_step_pair(ops, &cfg, ops.cast(x_f32, DType::Bf16)?, t_sin, br, &attention)
            })
            .await?
        } else {
            req.sample(init_f32, &sampler, &pos_branch, |ops, x_f32, st, (ph, pm, cp, sp, rc)| {
                let t_sin = st.tensor("t_sin")?;
                flux3_klein_cached_step_forward(ops, &cfg, ops.cast(x_f32, DType::Bf16)?, t_sin, ph, pm, cp, sp, rc, None, &attention)
            })
            .await?
        }
    };
    req.tap("latent.final", &final_latent)?;

    // 6. On-device unified `AutoencoderKLFlux2` decode (untiled-first, adaptive tile_map on OOM).
    req.stage(STAGE_DECODING);
    let rgb_dev = decode_flux2_tokens_adaptive(req, &final_latent, rows as usize, cols as usize, VAE_SLOT, &vae_cfg).await?;
    let rgb_host = req.readback(&rgb_dev).await?;
    let rgba_full = if rgb_host.desc().dtype == DType::Bf16 {
        planar_bf16_neg1_pos1_to_rgba8(rgb_host.bytes(), vae_cfg.out_channels, layout.width, layout.height)
    } else {
        let rgb_f32 = rgb_host.to_f32()?;
        planar_f32_neg1_pos1_to_rgba8(&rgb_f32, vae_cfg.out_channels, layout.width, layout.height)
    }
    .map_err(|e| AuthorError::InvalidOp { op: "flux3_klein::decode".into(), detail: e.to_string() })?;

    let (rgba, out_w, out_h) = match layout.single_ref_crop_box {
        Some((l, t, cw, ch)) if cw > 0 && ch > 0 && l + cw <= layout.width && t + ch <= layout.height => {
            (crop_rgba8(&rgba_full, layout.width, l, t, cw, ch), cw, ch)
        }
        _ => (rgba_full, layout.width, layout.height),
    };

    req.set_output_meta("steps", json!(layout.steps));
    req.set_output_meta("guidance", json!(layout.guidance_scale));
    let host_image = HostImage::from_rgba8(out_w, out_h, rgba)?;
    req.image_from_host(host_image, &ImageEncode::webp()).await
}

// ============================================================================
// Pure Preparation & Declarative EntrypointPackage (`EntrypointPackage`)
// ============================================================================

#[derive(Default)]
struct RenderOpts {
    init_image: Option<DeferredStagedMedia>,
    deferred_media: BTreeMap<String, DeferredStagedMedia>,
    width_opt: Option<u32>,
    height_opt: Option<u32>,
    turbo: bool,
    upscale: bool,
    denoise_opt: Option<f64>,
}

struct BuiltLayout {
    layout: KleinResolvedLayout,
    aspect_ratio: Option<String>,
    prompt_drafting: bool,
    has_edit_target: bool,
    adjustments: Vec<Value>,
    staged_media: Vec<StagedMediaRegistration>,
    bound_refs: Vec<BoundReferenceRecord>,
}

fn build_resolved_layout(
    entrypoint: &str,
    fields: GenerateInputFields,
    mut opts: RenderOpts,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> strassen_model::Result<BuiltLayout> {
    let mut prompt = fields.prompt;
    let has_edit = order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let mut ref_entries: Vec<(String, DeferredStagedMedia, bool, Option<[f64; 4]>)> = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let media = opts
                .deferred_media
                .remove(r.media.id())
                .unwrap_or(DeferredStagedMedia::Staged(r.media));
            (r.name, media, i == 0 && has_edit, None)
        })
        .collect();
    for (k, raw_coords) in fields.boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}"))
            .map_err(ModelError::InvalidInput)?;
        let idx = ref_entries
            .iter()
            .position(|(name, _, _, _)| !name.is_empty() && name == &k)
            .or_else(|| k.strip_prefix("ref_image_").and_then(|s| s.parse::<usize>().ok()).filter(|&i| i < ref_entries.len()))
            .or_else(|| k.strip_prefix("image_").and_then(|s| s.parse::<usize>().ok()).and_then(|n| n.checked_sub(1)).filter(|&i| i < ref_entries.len()))
            .ok_or_else(|| ModelError::InvalidInput(format!("FLUX.3 Klein `boxes` key {k:?} does not match any reference image")))?;
        ref_entries[idx].3 = Some(norm_box);
    }

    let regions = match fields.regions {
        Some(raw) => parse_flux3_regions(&raw).map_err(ModelError::InvalidInput)?,
        None => Vec::new(),
    };
    let denoise = denoise_strength(opts.denoise_opt)?
        .unwrap_or(if opts.upscale { FLUX3_UPSCALE_DEFAULT_DENOISE } else { 1.0 });
    let (rw, rh) = fields.aspect_ratio.as_ref().map_or((1, 1), |ar: &AspectRatio| {
        (
            (ar.width_part() * 1000.0).round().max(1.0) as u32,
            (ar.height_part() * 1000.0).round().max(1.0) as u32,
        )
    });
    let (ar_w, ar_h) = resolve_flux3_klein_size(rw, rh, fields.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
        .map_err(ModelError::InvalidInput)?;

    let mut adjustments = Vec::new();
    let explicit_dimensions = opts.width_opt.is_some() || opts.height_opt.is_some() || fields.aspect_ratio.is_some();
    let (base_w, base_h) = if opts.width_opt.is_some() || opts.height_opt.is_some() {
        let (req_w, req_h) = (u64::from(opts.width_opt.unwrap_or(ar_w)), u64::from(opts.height_opt.unwrap_or(ar_h)));
        if req_w == 0 || req_h == 0 {
            return Err(ModelError::InvalidInput("`width` and `height` must be positive integers".into()));
        }
        let (sw, sh, warning) = SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE).snap_explicit_size(req_w, req_h);
        if let Some(msg) = warning {
            adjustments.push(json!({
                "field": "size", "kind": "adjusted",
                "requested": format!("{req_w}x{req_h}"), "applied": format!("{sw}x{sh}"),
                "reason": msg, "source": "handler"
            }));
        }
        (sw, sh)
    } else {
        (ar_w, ar_h)
    };

    let has_placed_refs = ref_entries.iter().any(|r| r.3.is_some());
    let has_edit_target = !opts.upscale && ref_entries.first().is_some_and(|r| r.2);
    let boxes_vec: Vec<_> = ref_entries.iter().map(|r| r.3).collect();
    let effective_prompt = resolve_flux3_effective_prompt(&prompt.text, &boxes_vec, !ref_entries.is_empty(), &regions);

    let mut staged_media = Vec::new();
    let mut bound_refs = Vec::new();
    let mut first_media_dims: Option<(u32, u32)> = None;
    let mut init_artifact_id = None;
    let mut init_digest = None;

    if let Some(staged_in) = staged {
        if let Some(ref mut init) = opts.init_image {
            init.resolve("image", staged_in)?;
            let DeferredStagedMedia::Staged(init) = init else {
                return Err(ModelError::InvalidInput("init image was not staged".into()));
            };
            let path = staged_image_path(init)?.to_path_buf();
            let dig = staged_media_digest(init);
            first_media_dims = probe_staged_image_dims(init);
            let art_id = format!("klein_init_{}", init.id().replace(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-', "_"));
            staged_media.push(StagedMediaRegistration {
                artifact_id: art_id.clone(),
                path,
                media_type: "image/png".into(),
            });
            init_artifact_id = Some(art_id);
            init_digest = (!dig.is_empty()).then_some(dig);
        }
        for (i, (_, media, _, _)) in ref_entries.iter_mut().enumerate() {
            media.resolve(&format!("references[{i}]"), staged_in)?;
            if first_media_dims.is_none()
                && let DeferredStagedMedia::Staged(m) = media
            {
                first_media_dims = probe_staged_image_dims(m);
            }
        }
    }

    let (effective_w, effective_h) = resolve_flux3_klein_canvas_dimensions(
        base_w,
        base_h,
        explicit_dimensions,
        has_placed_refs,
        opts.upscale || has_edit_target || opts.init_image.is_some(),
        fields.megapixels,
        first_media_dims,
    )
    .map_err(ModelError::InvalidInput)?;
    if effective_w == 0 || effective_h == 0 || !effective_w.is_multiple_of(FLUX3_PATCH_PX) || !effective_h.is_multiple_of(FLUX3_PATCH_PX) {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein canvas {effective_w}x{effective_h} must be multiples of {FLUX3_PATCH_PX}"
        )));
    }

    let is_single_upscale_canvas = opts.upscale && ref_entries.is_empty() && opts.init_image.is_some();
    let total_cond_refs = ref_entries.len() + usize::from(is_single_upscale_canvas);

    let mut resolved_refs = Vec::with_capacity(ref_entries.len());
    let mut total_ref_tokens = 0u32;
    for (idx, (_, media, is_edit, _)) in ref_entries.iter().enumerate() {
        let staged_ref = match media {
            DeferredStagedMedia::Staged(m) => Some(m),
            DeferredStagedMedia::Unstageable { .. } => None,
        };
        let (src_w, src_h) = staged_ref
            .and_then(probe_staged_image_dims)
            .unwrap_or((effective_w, effective_h));
        let (prep_w, prep_h) = prepared_reference_dims(src_w, src_h, total_cond_refs)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        total_ref_tokens = total_ref_tokens.saturating_add(token_count_for_dims(prep_w, prep_h));
        let art_id = format!("klein_ref_{idx}");
        let mut digest = String::new();
        if staged.is_some() {
            let Some(m) = staged_ref else {
                return Err(ModelError::InvalidInput("reference image was not staged".into()));
            };
            let path = staged_image_path(m)?.to_path_buf();
            digest = staged_media_digest(m);
            staged_media.push(StagedMediaRegistration {
                artifact_id: art_id.clone(),
                path,
                media_type: "image/png".into(),
            });
            bound_refs.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if has_edit_target && idx == 0 { "edit".into() } else { "reference".into() },
            });
        }
        resolved_refs.push(KleinResolvedRef {
            artifact_id: art_id,
            digest,
            is_edit: *is_edit,
            src_width: src_w,
            src_height: src_h,
            prep_width: prep_w,
            prep_height: prep_h,
        });
    }
    if is_single_upscale_canvas {
        total_ref_tokens = total_ref_tokens.saturating_add(token_count_for_dims(effective_w, effective_h));
    }

    let single_ref_crop_box = if resolved_refs.len() == 1
        && opts.init_image.is_none()
        && has_edit_target
        && !explicit_dimensions
        && !has_placed_refs
        && !opts.upscale
        && fields.megapixels.is_none()
        && let Some((rw, rh)) = first_media_dims
    {
        let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1))
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        (effective_w == cw && effective_h == ch && (fw != cw || fh != ch))
            .then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
    } else {
        None
    };

    let steps = bounded_steps(fields.steps, default_steps(&meta.variant_name, opts.turbo), FLUX3_BASE_MAX_STEPS as i64)?;
    let guidance_scale = image_guidance(fields.guidance, default_guidance(&meta.variant_name, opts.turbo))?;
    let _ = entrypoint;

    Ok(BuiltLayout {
        layout: KleinResolvedLayout {
            effective_prompt,
            negative_prompt: fields.negative_prompt.unwrap_or_default(),
            width: effective_w,
            height: effective_h,
            rows: effective_h / FLUX3_PATCH_PX,
            cols: effective_w / FLUX3_PATCH_PX,
            steps,
            guidance_scale,
            seed: fields.seed.unwrap_or(42),
            turbo: opts.turbo,
            upscale: opts.upscale,
            denoise,
            references: resolved_refs,
            init_artifact_id,
            init_digest,
            single_ref_crop_box,
            total_ref_tokens,
        },
        aspect_ratio: fields.aspect_ratio.map(|a| a.as_str().to_owned()),
        prompt_drafting: fields.prompt_drafting,
        has_edit_target,
        adjustments,
        staged_media,
        bound_refs,
    })
}

/// Capture unstageable raw paths (e.g. `/etc/passwd`) as [`DeferredStagedMedia::Unstageable`]
/// during `PrepareRequest` so `Invoke` refuses them with the canonical `cr-359` `input_not_staged`
/// diagnostic without ever touching the host filesystem, while keeping `data:` URIs, empty/padded
/// strings, control characters, and malformed objects rejected immediately at `PrepareRequest`.
fn defer_unstageable_media_value(
    field: &str,
    value: &mut Value,
    deferred: &mut BTreeMap<String, DeferredStagedMedia>,
) {
    if matches!(value, Value::String(s) if s.trim().is_empty()) {
        return;
    }
    let Ok(unstageable @ DeferredStagedMedia::Unstageable { .. }) =
        DeferredStagedMedia::from_wire_value(field, value.clone())
    else {
        return;
    };
    let placeholder = format!("__cozy_deferred_media_{}__", deferred.len());
    deferred.insert(placeholder.clone(), unstageable);
    match value {
        Value::String(_) => *value = Value::String(placeholder),
        Value::Object(obj) => {
            for key in ["id", "file", "asset"] {
                if obj.contains_key(key) {
                    obj.insert(key.into(), Value::String(placeholder));
                    break;
                }
            }
        }
        _ => {}
    }
}

fn defer_unstageable_prompt_refs(
    norm: &mut Value,
    deferred: &mut BTreeMap<String, DeferredStagedMedia>,
) {
    let Some(refs) = norm.get_mut("prompt").and_then(|p| p.get_mut("references")) else {
        return;
    };
    let defer_entry = |field: &str, entry: &mut Value, deferred: &mut BTreeMap<String, DeferredStagedMedia>| {
        if entry.is_string() {
            defer_unstageable_media_value(field, entry, deferred);
        } else if let Some(obj) = entry.as_object_mut() {
            for key in ["media", "file", "asset", "ref", "image"] {
                if let Some(v) = obj.get_mut(key)
                    && !v.is_null()
                {
                    defer_unstageable_media_value(field, v, deferred);
                    break;
                }
            }
        }
    };
    match refs {
        Value::Array(items) => {
            for (idx, item) in items.iter_mut().enumerate() {
                let field = format!("prompt.references[{idx}]");
                defer_entry(&field, item, deferred);
            }
        }
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                if !item.is_null() {
                    let field = format!("prompt.references.{key}");
                    defer_entry(&field, item, deferred);
                }
            }
        }
        _ => {}
    }
}

fn prepare_klein(
    entrypoint: &str,
    payload: Value,
    meta: &PrepareMeta,
    staged: Option<&StagedInputs>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let ep = match entrypoint {
        "" | "generate" => "generate",
        "generate_turbo" | "image" | "upscale" => entrypoint,
        other => {
            return Err(ModelError::InvalidInput(format!(
                "package `{}` does not support entrypoint `{other}`",
                FLUX3_KLEIN_SPEC.id
            )));
        }
    };
    let mut norm = normalize_request_for_spec(&FLUX3_KLEIN_SPEC, ep, payload)?;
    let mut deferred_media = BTreeMap::new();
    let (fields, opts, dispatch_payload) = match ep {
        "generate" => {
            let width_opt = take_wire_field(&mut norm, "generate", "width", &[])?;
            let height_opt = take_wire_field(&mut norm, "generate", "height", &[])?;
            let provided_num_images = norm
                .get("num_images")
                .or_else(|| norm.get("batch_size"))
                .is_some();
            let num_images = take_wire_field::<u32>(
                &mut norm,
                "generate",
                "num_images",
                &["batch_size"],
            )?;
            if provided_num_images && num_images.is_none() {
                return Err(SchemaError::InvalidType {
                    field: "num_images".into(),
                    message: "expected a count".into(),
                }
                .into());
            }
            let num_images = num_images.unwrap_or(1);
            if !(1..=16).contains(&num_images) {
                return Err(SchemaError::OutOfRangeI64 {
                    field: "num_images".into(),
                    value: num_images.into(),
                    min: 1,
                    max: 16,
                }
                .into());
            }
            if num_images > 1 {
                let reason = if meta.single_image_output {
                    format!(
                        "entrypoint {ep:?} declares a single-image output schema and cannot return num_images={num_images}"
                    )
                } else {
                    format!(
                        "FLUX.3 Klein entrypoint {ep:?} produces a single image and cannot return num_images={num_images}"
                    )
                };
                return Err(ModelError::InvalidInput(reason));
            }
            defer_unstageable_prompt_refs(&mut norm, &mut deferred_media);
            let parsed = GenerateInput::from_wire_value(norm.clone())?;
            (
                parsed.into_fields(),
                RenderOpts { width_opt, height_opt, deferred_media, ..Default::default() },
                norm,
            )
        }
        "generate_turbo" => {
            let width_opt = take_wire_field(&mut norm, "generate_turbo", "width", &[])?;
            let height_opt = take_wire_field(&mut norm, "generate_turbo", "height", &[])?;
            defer_unstageable_prompt_refs(&mut norm, &mut deferred_media);
            let parsed = GenerateTurboInput::from_wire_value(norm.clone())?;
            let GenerateTurboInputFields {
                prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
            } = parsed.into_fields();
            (
                GenerateInputFields {
                    prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
                    guidance: None, negative_prompt: None,
                },
                RenderOpts { width_opt, height_opt, deferred_media, turbo: true, ..Default::default() },
                norm,
            )
        }
        "image" => {
            let width_opt = take_wire_field(&mut norm, "image", "width", &[])?;
            let height_opt = take_wire_field(&mut norm, "image", "height", &[])?;
            defer_unstageable_prompt_refs(&mut norm, &mut deferred_media);
            let parsed = ImageInput::from_wire_value(norm.clone())?;
            let ImageInputFields {
                prompt, turbo, aspect_ratio, megapixels, seed, boxes, regions, prompt_drafting,
            } = parsed.into_fields();
            (
                GenerateInputFields {
                    prompt, aspect_ratio, megapixels: Some(megapixels as f64), seed, steps: None,
                    boxes, regions, prompt_drafting, guidance: None, negative_prompt: None,
                },
                RenderOpts { width_opt, height_opt, deferred_media, turbo, ..Default::default() },
                norm,
            )
        }
        "upscale" => {
            if let Some(img_val) = norm.get_mut("image")
                && !img_val.is_null()
            {
                defer_unstageable_media_value("image", img_val, &mut deferred_media);
            }
            let parsed = UpscaleInput::from_wire_value(norm.clone())?;
            let UpscaleInputFields { image, megapixels, denoise, seed } = parsed.into_fields();
            let init_image = deferred_media
                .remove(image.id())
                .unwrap_or(DeferredStagedMedia::Staged(image));
            (
                GenerateInputFields {
                    prompt: PromptInput::default(), aspect_ratio: None,
                    megapixels: Some(megapixels as f64), seed, steps: None, boxes: BTreeMap::new(),
                    regions: None, prompt_drafting: true, guidance: None, negative_prompt: None,
                },
                RenderOpts { init_image: Some(init_image), turbo: true, upscale: true, denoise_opt: Some(denoise), ..Default::default() },
                norm,
            )
        }
        _ => unreachable!(),
    };

    let built = build_resolved_layout(ep, fields, opts, meta, staged)?;
    let layout = &built.layout;

    let mut features = BTreeMap::from([
        ("width".into(), Value::from(layout.width)),
        ("height".into(), Value::from(layout.height)),
        ("steps".into(), Value::from(layout.steps)),
        ("guidance_scale".into(), Value::from(layout.guidance_scale)),
        ("seed".into(), Value::from(layout.seed)),
        ("num_images".into(), Value::from(1u32)),
        ("turbo".into(), Value::from(layout.turbo)),
        ("block_count".into(), Value::from(meta.block_count)),
        ("prompt_drafting".into(), Value::from(built.prompt_drafting)),
        ("output_format".into(), Value::from(ImageFormat::Webp.as_str())),
        ("reference_count".into(), Value::from(layout.references.len())),
    ]);
    if let Some(ref ar) = built.aspect_ratio {
        features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
    }
    if let Some(ref mode) = meta.residency_mode {
        features.insert("residency_mode".into(), mode.clone());
    }
    if layout.upscale {
        features.insert("upscale".into(), Value::from(true));
        features.insert("denoise".into(), Value::from(layout.denoise));
    }
    if built.has_edit_target {
        features.insert("edit_preserve".into(), Value::from(true));
    }

    let geometry = DenoiseGeometry::image(layout.width, layout.height)
        .with_text_tokens(DEFAULT_TEXT_TOKEN_BUDGET)
        .with_reference_tokens(layout.total_ref_tokens);

    let mut hints = EntrypointPrepareHints::new(ep, dispatch_payload);
    hints.features = features;
    hints.geometry = Some(geometry);
    hints.adjustments = built.adjustments.clone();
    hints.turbo = layout.turbo;
    hints.steps_hint = layout.steps.max(1);
    hints.staged_media = built.staged_media;
    hints.resolved_slot_configs.insert(
        LAYOUT_CONFIG_SLOT.into(),
        serde_json::to_value(layout).map_err(|e| ModelError::Execution(e.to_string()))?,
    );
    hints.output_meta.prompt = layout.effective_prompt.clone();
    hints.output_meta.width = layout.width;
    hints.output_meta.height = layout.height;
    hints.output_meta.seed = layout.seed;
    hints.output_meta.format = ImageFormat::Webp;
    hints.output_meta.single_image_result = true;
    hints.output_meta.references = built.bound_refs;
    hints.output_meta.adjustments = built.adjustments;
    hints.output_meta.echo_input("steps", layout.steps);
    hints.output_meta.echo_input("guidance", layout.guidance_scale);
    Ok(hints)
}

fn extract_klein_dit_config(
    ckpt: &tensorfs::store::Checkpoint,
    comp_name: &str,
) -> strassen_model::Result<Value> {
    let comp = ckpt
        .component(comp_name)
        .map_err(|e| ModelError::Weights(format!("missing `{comp_name}` component: {e}")))?;
    let cfg = Flux3KleinConfig::from_component(comp)?;
    serde_json::to_value(&cfg).map_err(|e| ModelError::Weights(e.to_string()))
}

fn klein_fallback_te_template() -> TextEncodeRequest {
    flux3_klein_text_encode_request("", Some(Flux3KleinConfig::distilled().joint_attention_dim))
}

fn klein_mount_plan(
    _weights: &WeightSlots,
    _hints: &EntrypointPrepareHints,
) -> strassen_model::Result<EntrypointMountPlan> {
    Ok(EntrypointMountPlan {
        default_slot: DIT_SLOT.into(),
        slots: vec![
            EntrypointSlotMount {
                slot_name: DIT_SLOT.into(),
                weight_slot: "transformer".into(),
                fallback_weight_slots: vec!["model".into()],
                required: true,
                kind: SlotMountKind::CheckpointComponent {
                    preferred_components: vec!["transformer".into(), "model".into()],
                    allow_fallback_component: false,
                    validate_config_json: None,
                    extract_slot_config: Some(extract_klein_dit_config),
                },
            },
            EntrypointSlotMount {
                slot_name: VAE_SLOT.into(),
                weight_slot: VAE_SLOT.into(),
                fallback_weight_slots: vec!["transformer".into(), "model".into()],
                required: true,
                kind: SlotMountKind::Flux2Vae {
                    preferred_components: vec![VAE_SLOT.into()],
                    fallback_from_primary: true,
                },
            },
            EntrypointSlotMount {
                slot_name: TE_SLOT.into(),
                weight_slot: TE_SLOT.into(),
                fallback_weight_slots: vec![],
                required: false,
                kind: SlotMountKind::NativeTextEncoder {
                    max_layers: Some(FLUX3_TEXT_MAX_LAYER),
                    fallback_template: Some(klein_fallback_te_template),
                },
            },
        ],
        extra_slot_configs: BTreeMap::new(),
        extra_resources: BTreeMap::new(),
        declared_roles: vec![DIT_SLOT.into(), VAE_SLOT.into(), TE_SLOT.into()],
        warm_key: None,
        primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
        text_encode_template: None,
        concurrent_llm_worker: false,
    })
}

/// Declarative [`EntrypointPackage`] registering FLUX.3 Klein's 4 `#[entrypoint]` operations
/// (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO `ModelPlugin` / `ModelSession`.
pub fn package() -> EntrypointPackage {
    EntrypointPackage {
        spec: &FLUX3_KLEIN_SPEC,
        companion_specs: &[],
        companion_slots: &[],
        entrypoints: &[
            &GENERATE_REGISTRATION,
            &GENERATE_TURBO_REGISTRATION,
            &IMAGE_REGISTRATION,
            &UPSCALE_REGISTRATION,
        ],
        workload: Some(ModelWorkload::ImageDit),
        resolve_alias: None,
        wire_fields: None,
        prepare: prepare_klein,
        mount_plan: Some(klein_mount_plan),
        validate_before_load: None,
        is_excluded_adapter_slot: None,
        resolve_request_adapters: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::MediaKind;
    use crate::config::{FLUX3_BASE_DEFAULT_STEPS, FLUX3_TURBO_DEFAULT_STEPS};
    use crate::model::derive_manifest_from_author_forward;

    #[test]
    fn entrypoints_register_with_real_wire_schema_hashes_and_executable_descriptors() {
        let pkg = package();
        let reg = pkg.build_registry().unwrap();
        for op in ["generate", "generate_turbo", "image", "upscale"] {
            let entry = pkg.find_registration(op).expect("registered entrypoint");
            assert_ne!(entry.schema_hash(), 0);
            let desc = (entry.descriptor)();
            let fn_json = desc.to_package_function_json();
            assert_eq!(fn_json["module"], "_/flux.3-klein");
            assert_eq!(fn_json["export"], op);
            assert_eq!(fn_json["schema_hash"], format!("{:016x}", entry.schema_hash()));
        }
        assert_eq!(GENERATE.schema_hash(), GENERATE_REGISTRATION.schema_hash());
        assert_eq!(GENERATE_TURBO.schema_hash(), GENERATE_TURBO_REGISTRATION.schema_hash());
        assert!(reg.describe("_/flux.3-klein", "generate_turbo").is_some());
    }

    #[test]
    fn catalog_normalization_preserves_runtime_fields_and_rejects_unknown_fields() {
        let pkg = package();
        let meta = PrepareMeta::default();
        let hints = pkg
            .prepare_invocation("", json!({"prompt": "skyline", "width": 1024, "height": 1024, "seed": 42}), &meta, None)
            .unwrap();
        assert_eq!(hints.canonical_entrypoint, "generate");
        let layout: KleinResolvedLayout = serde_json::from_value(hints.resolved_slot_configs[LAYOUT_CONFIG_SLOT].clone()).unwrap();
        assert_eq!((layout.width, layout.height, layout.seed, layout.steps), (1024, 1024, 42, FLUX3_BASE_DEFAULT_STEPS));
        assert!(pkg.prepare_invocation("generate", json!({"width": "bad"}), &meta, None).is_err());
        assert!(pkg.prepare_invocation("generate", json!({"prompt": "a", "unknown": 0}), &meta, None).is_err());

        let turbo_hints = pkg.prepare_invocation("generate_turbo", json!({"prompt": "fox", "seed": 7}), &meta, None).unwrap();
        assert!(turbo_hints.turbo);
        assert_eq!(turbo_hints.steps_hint, FLUX3_TURBO_DEFAULT_STEPS);
    }

    #[test]
    fn staged_512_target_with_2048_ref_resolves_exact_16384_reference_tokens_for_admission_and_execution() {
        // AUDIT.md Pilot #1 regression proof: 512x512 target + 2048x2048 ref MUST report 16,384
        // ref tokens (NOT 1,024 from target canvas!) in BOTH admission geometry AND KleinResolvedLayout.
        let dir = tempfile::tempdir().unwrap();
        let ref_path = dir.path().join("ref2048.png");
        let rgb = vec![128u8; 2048 * 2048 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 2048, 2048).unwrap();
        std::fs::write(&ref_path, png).unwrap();

        let mut staged = StagedInputs::default();
        let mut item = cozy_plugin_spec::ResolvedStagedMedia::from_path("img0", MediaKind::Image, ref_path);
        item.width = Some(2048);
        item.height = Some(2048);
        item.media_type = "image/png".into();
        staged.insert(item);
        let pkg = package();
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "edit <ref>", "references": { "ref": "img0" } },
                    "width": 512,
                    "height": 512
                }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .unwrap();
        let geom = hints.geometry.expect("geometry");
        assert_eq!(geom.reference_tokens, 16_384, "admission reference tokens must match 2048x2048 ref grid (16,384), not 512x512 target (1,024)");
        let layout: KleinResolvedLayout = serde_json::from_value(hints.resolved_slot_configs[LAYOUT_CONFIG_SLOT].clone()).unwrap();
        assert_eq!((layout.width, layout.height), (512, 512));
        assert_eq!(layout.total_ref_tokens, 16_384);
        assert_eq!(layout.references.len(), 1);
        assert_eq!((layout.references[0].prep_width, layout.references[0].prep_height), (2048, 2048));
    }

    #[test]
    fn behavior_invariants_sigma_schedule_padding_prompt_wrap_rope_and_manifest_357_359() {
        // 1. Shifted FlowMatch sigma schedule (alpha = 16).
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(16, FLUX3_ALPHA).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let sigmas = sampler.sigmas();
        assert_eq!(sigmas.len(), 17);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert!(sigmas[16].abs() < 1e-6);
        assert!(sigmas.windows(2).all(|w| w[0] > w[1]));

        // 2. Prompt wrapping & D8 4081..=4096 -> 4096 padding.
        assert_eq!(
            format_klein_chat_prompt("sunset"),
            "<|im_start|>user\nsunset<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(padded_text_token_len(0), 80);
        assert_eq!(padded_text_token_len(1), 80);
        assert_eq!(padded_text_token_len(80), 80);
        assert_eq!(padded_text_token_len(81), 160);
        assert_eq!(padded_text_token_len(4081), 4096);
        assert_eq!(padded_text_token_len(4096), 4096);

        // 3. 4D interleaved RoPE table shape.
        let cfg = Flux3KleinConfig::distilled();
        let rope = flux3_rope_tables(4, 4, 80, &[(2, 2)], &cfg).unwrap();
        assert_eq!(rope.cos_host_tensor(DType::F32).unwrap().shape(), &[16 + 80 + 4, 64]);

        // 4. Exact 359 (distilled) / 357 (base) tensor manifest bijection.
        let (dist_tensors, _) = derive_manifest_from_author_forward(&Flux3KleinConfig::distilled()).unwrap();
        let (base_tensors, _) = derive_manifest_from_author_forward(&Flux3KleinConfig::base()).unwrap();
        assert_eq!(dist_tensors.len(), 359);
        assert_eq!(base_tensors.len(), 357);
    }

    #[test]
    fn single_image_schema_num_images_and_deferred_input_not_staged() {
        let pkg = package();
        let single_meta = PrepareMeta {
            single_image_output: true,
            ..PrepareMeta::default()
        };

        // 1. Single-image output schema accepts num_images=1 and refuses num_images>1, 0, null, or duplicate alias.
        assert!(
            pkg.prepare_invocation("generate", json!({"width": 64, "height": 64, "steps": 2, "num_images": 1}), &single_meta, None)
                .is_ok()
        );
        let err = pkg
            .prepare_invocation("generate", json!({"width": 64, "height": 64, "steps": 2, "num_images": 2}), &single_meta, None)
            .unwrap_err();
        assert!(err.to_string().contains("single-image output schema"), "got: {err}");
        for bad in [
            json!({"num_images": 0}),
            json!({"num_images": null}),
            json!({"num_images": 1, "batch_size": 1}),
        ] {
            assert!(pkg.prepare_invocation("generate", bad, &single_meta, None).is_err());
        }

        // 2. Raw worker paths defer from PrepareRequest to staged resolution (`UnresolvedStagedMedia`)
        //    and NEVER resolve even against a poisoned `StagedInputs`; `data:` URIs still fail immediately.
        let mut poisoned = StagedInputs::default();
        poisoned.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "/etc/passwd",
            MediaKind::Image,
            std::path::PathBuf::from("/etc/passwd"),
        ));
        for (ep, payload, expected_field) in [
            (
                "generate",
                json!({"prompt": {"text": "restyle <img0>", "references": {"img0": "/etc/passwd"}}, "width": 64, "height": 64, "steps": 1}),
                "prompt.references.img0",
            ),
            (
                "upscale",
                json!({"image": "/etc/passwd"}),
                "image",
            ),
        ] {
            assert!(
                pkg.prepare_invocation(ep, payload.clone(), &single_meta, None).is_ok(),
                "{ep} raw path must defer to staged resolution"
            );
            let res_err = pkg
                .prepare_invocation(ep, payload, &single_meta, Some(&poisoned))
                .unwrap_err();
            assert!(
                matches!(
                    res_err,
                    ModelError::Schema(SchemaError::UnresolvedStagedMedia { ref field, ref id, .. })
                        if field == expected_field && id == "/etc/passwd"
                ),
                "{ep} expected UnresolvedStagedMedia for {expected_field}, got: {res_err:?}"
            );
        }
        assert!(matches!(
            pkg.prepare_invocation("upscale", json!({"image": "data:image/png;base64,AAAA"}), &single_meta, None).unwrap_err(),
            ModelError::Schema(SchemaError::InvalidStagedMediaRef { .. })
        ));
    }

    #[test]
    fn klein_noise_spec_preserves_t2i_and_mixes_ordered_ref_digests() {
        // 0-ref T2I preserves stream 0 bit-identically.
        let t2i = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &[]);
        assert_eq!(t2i, NoiseSpec::torch_cpu(42, [4096, 128], DType::F32));
        assert_eq!(t2i.key, NoiseKey::new(42, 0, 0));

        // 1-ref edit -> non-zero deterministic stream distinct per digest.
        let ref_a = vec!["sha256:aaaa1111".to_owned()];
        let ref_b = vec!["sha256:bbbb2222".to_owned()];
        let edit_a1 = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &ref_a);
        let edit_a2 = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &ref_a);
        let edit_b = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &ref_b);
        assert_eq!(edit_a1, edit_a2);
        assert_ne!(edit_a1.key.stream, 0);
        assert_ne!(edit_a1.key.stream, edit_b.key.stream);

        // Reversed reference order changes stream.
        let ab = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &["sha256:aaaa".into(), "sha256:bbbb".into()]);
        let ba = flux3_klein_latent_noise_spec(42, 4096, 128, DType::F32, &["sha256:bbbb".into(), "sha256:aaaa".into()]);
        assert_ne!(ab.key.stream, ba.key.stream);

        // Prepare carries `ResolvedStagedMedia.sha256` directly into `KleinResolvedRef.digest` without disk I/O.
        let mut staged = StagedInputs::default();
        let mut item = cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "img0",
            MediaKind::Image,
            std::path::PathBuf::from("/nonexistent/never-hashed.png"),
        );
        item.width = Some(512);
        item.height = Some(512);
        item.sha256 = Some("deadbeef".repeat(8));
        staged.insert(item);
        let hints = package()
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "edit <ref>", "references": { "ref": "img0" } },
                    "width": 512,
                    "height": 512,
                    "seed": 42
                }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .unwrap();
        let layout: KleinResolvedLayout =
            serde_json::from_value(hints.resolved_slot_configs[LAYOUT_CONFIG_SLOT].clone()).unwrap();
        let expected_digest = format!("sha256:{}", "deadbeef".repeat(8));
        assert_eq!(layout.references[0].digest, expected_digest);
        assert_eq!(hints.output_meta.references[0].digest, expected_digest);
    }
}
