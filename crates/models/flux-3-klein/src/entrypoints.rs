//! Pure typed `#[entrypoint]` + `req.sample` implementation of FLUX.3 Image Klein (`_/flux.3-klein`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip, ZERO
//! `ModelPlugin`/`ModelSession`, and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{AspectRatio, ModelInputs as _, PromptInput, StagedMedia};
use strassen::adapter::ModelWorkload;
use strassen::prelude::*;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
};
use strassen_llm::qwen3_vl::flux3_klein_encode;
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::fit::SizeRule;
use strassen_media::resize::RoundingMode;
use strassen_model::diffusion::{
    STAGE_DECODING, STAGE_DENOISING, bytes_to_vae_bf16_nchw, concat_optional_tensors,
    decoded_host_tensor_to_rgba8, enter_text_encode_stage, finish_rgba8_webp_output,
    import_rope_pair, reference_conditioned_torch_cpu_noise, resize_rgb8_to_canvas,
    validate_text_hidden_seq,
};
use strassen_model::geometry::{aspect_pair_u32, resolve_image_overrides};
use strassen_model::media::{order_edit_reference, probe_staged_image_dims};
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance};
use strassen_model::{
    BoundReferenceRecord, BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints,
    ImageDitPrepareSummary, ImageDitVaeKind, ModelError, PrepareMeta, StagedMediaRegistration,
    TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx,
};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE, FLUX3_MULTI_REFERENCE_MAX_PIXELS, FLUX3_PAD_MULTIPLE,
    FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER, FLUX3_UPSCALE_DEFAULT_DENOISE,
    Flux3KleinConfig, default_guidance, default_steps, padded_text_token_len,
};
use crate::layout::{
    Flux3Region, parse_flux3_normalized_box_slice, parse_flux3_regions,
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

/// Immutable resolved reference entry shared by admission geometry and execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KleinResolvedRef {
    pub artifact_id: String,
    pub digest: String,
    pub is_edit: bool,
    pub src_width: u32,
    pub src_height: u32,
    pub prep_width: u32,
    pub prep_height: u32,
}

/// Immutable resolved request geometry computed once in the typed prepare hook and passed
/// directly via `req.prepared::<KleinResolvedLayout>()` with zero JSON round-trip (`cr-455`).
#[derive(Debug, Clone, PartialEq)]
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
/// `prepare_multi_reference_rgb` without decoding pixels, so admission and execution agree.
pub fn prepared_reference_dims(
    src_w: u32,
    src_h: u32,
    total_cond_refs: usize,
) -> strassen::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(strassen::Error::Config(format!(
            "reference image dimensions must be non-zero, got {src_w}x{src_h}"
        )));
    }
    if total_cond_refs <= 1 {
        return Ok(reference_canvas(src_w, src_h)?.1);
    }
    let (mut w, mut h) = (src_w, src_h);
    if u64::from(w) * u64::from(h) > FLUX3_MULTI_REFERENCE_MAX_PIXELS {
        let scale =
            (FLUX3_MULTI_REFERENCE_MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt();
        w = ((f64::from(w) * scale) as u32).max(FLUX3_PATCH_PX);
        h = ((f64::from(h) * scale) as u32).max(FLUX3_PATCH_PX);
    }
    let (cw, ch) = ((w / FLUX3_PATCH_PX) * FLUX3_PATCH_PX, (h / FLUX3_PATCH_PX) * FLUX3_PATCH_PX);
    if cw == 0 || ch == 0 {
        return Err(strassen::Error::Config("multi-reference image smaller than patch stride".into()));
    }
    Ok((cw, ch))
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
    let layout = resolve_layout(req, "generate", || KleinPlanInput::from_generate(input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let layout = resolve_layout(req, "generate_turbo", || KleinPlanInput::from_turbo(input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let layout = resolve_layout(req, "image", || KleinPlanInput::from_image(input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let layout = resolve_layout(req, "upscale", || Ok(KleinPlanInput::from_upscale(input)))?;
    run_klein_entrypoint(req, &layout).await
}

fn resolve_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> strassen_model::Result<KleinPlanInput>,
) -> Result<Arc<KleinResolvedLayout>> {
    if let Some(prepared) = req.prepared::<KleinResolvedLayout>() {
        return Ok(prepared);
    }
    fallback()
        .and_then(|spec| build_klein_layout(spec, (None, None), &PrepareMeta::default(), false))
        .map(|(layout, _)| Arc::new(layout))
        .map_err(|e| AuthorError::InvalidOp {
            op: format!("flux3_klein::{entrypoint}"),
            detail: e.to_string(),
        })
}

async fn encode_klein_prompt<'r>(
    req: &mut Request<'r>,
    prompt: &str,
    expected_dim: usize,
) -> Result<(Tensor<'r>, usize)> {
    let formatted = format_klein_chat_prompt(prompt);
    let tok_opts = TokenizeOpts {
        add_special_tokens: false,
        parse_special: true,
        max_tokens: Some(FLUX3_MAX_TEXT_TOKENS),
        pad_to: None,
    };
    let pad_to = req
        .tokenize(TE_SLOT, &formatted, &tok_opts)
        .map_or(FLUX3_PAD_MULTIPLE, |toks| padded_text_token_len(toks.len())) as u32;
    let encoded = req
        .reusable()
        .encode_text(TE_SLOT, &flux3_klein_encode(&formatted, Some(pad_to)))
        .await?;
    let seq = validate_text_hidden_seq(
        &encoded.hidden,
        expected_dim,
        Some(FLUX3_MAX_TEXT_TOKENS),
        "flux3_klein::encode_prompt",
    )?;
    Ok((encoded.hidden, seq))
}

async fn run_klein_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &KleinResolvedLayout,
) -> Result<Image> {
    let cfg: Flux3KleinConfig = req.config(DIT_SLOT)?;
    let vae_cfg: AutoencoderKlConfig = req.config(VAE_SLOT)?;
    let attention = req.dense_attention();
    let patch_px = vae_cfg.patch_px();
    let (rows, cols) = (layout.height / patch_px, layout.width / patch_px);
    let img_tokens = (rows as usize) * (cols as usize);

    // 1. Prompt encoding (native on-device `strassen_llm::qwen3_vl` or host TE bridge).
    let _ = enter_text_encode_stage(req, TE_SLOT);
    let (pos_embeds, pos_seq) =
        encode_klein_prompt(req, &layout.effective_prompt, cfg.joint_attention_dim).await?;
    req.tap("text.hidden", &pos_embeds)?;

    let neg_pair = if !cfg.flow_map && layout.guidance_scale > 1.0 {
        Some(encode_klein_prompt(req, &layout.negative_prompt, cfg.joint_attention_dim).await?)
    } else {
        None
    };

    // 2. Unified `AutoencoderKLFlux2` encoding for references & optional upscale/img2img start.
    let mut ref_tensors: Vec<Tensor<'r>> = Vec::new();
    let mut ref_grids: Vec<(u32, u32)> = Vec::new();
    let is_single_upscale_canvas =
        layout.upscale && layout.references.is_empty() && layout.init_artifact_id.is_some();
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
        let ht = bytes_to_vae_bf16_nchw(&prep_rgb, 3, 3, pw, ph, "flux3_klein::vae_ref")?;
        ref_tensors.push(encode_flux2_rgb_adaptive(req, ht, VAE_SLOT, &vae_cfg).await?);
        ref_grids.push((ph / patch_px, pw / patch_px));
    }

    let mut start_latent: Option<Tensor<'r>> = None;
    if let Some(ref init_id) = layout.init_artifact_id
        && (is_single_upscale_canvas || layout.denoise < 1.0)
    {
        let init_handle = req.staged_image(init_id)?;
        let host_img = req.open_image(&init_handle).await?;
        let canvas_rgb = resize_rgb8_to_canvas(
            &host_img.to_rgb8()?,
            host_img.width(),
            host_img.height(),
            layout.width,
            layout.height,
            RoundingMode::HalfAwayFromZero,
            "flux3_klein::resize_canvas",
        )?;
        let ht = bytes_to_vae_bf16_nchw(
            &canvas_rgb, 3, 3, layout.width, layout.height, "flux3_klein::vae_init",
        )?;
        let encoded_canvas = encode_flux2_rgb_adaptive(req, ht, VAE_SLOT, &vae_cfg).await?;
        if is_single_upscale_canvas {
            ref_tensors.push(encoded_canvas.clone());
            ref_grids.push((rows, cols));
        }
        if layout.denoise < 1.0 {
            start_latent = Some(encoded_canvas);
        }
    }

    let ref_latents = concat_optional_tensors(req, ref_tensors, 0).await?;
    let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r as usize) * (c as usize)).sum();

    // 3. Sampler with precomputed sinusoidal timestep tensor tables (0 B H2D per step).
    let mut sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(layout.steps.max(1), FLUX3_ALPHA)?,
        PredictionKind::Velocity,
    )?;
    if start_latent.is_some() {
        sampler = sampler.truncated(Truncation::InsertSigma(layout.denoise as f32))?;
    }
    let steps_vec: Vec<StepInfo> = sampler.steps().collect();
    let t_sins: Vec<_> = steps_vec
        .iter()
        .map(|st| timestep_sinusoidal_host_tensor(st.sigma(), cfg.timestep_channels))
        .collect::<Result<_>>()?;
    sampler = sampler.with_tensor_table("t_sin", t_sins)?;
    if cfg.flow_map {
        let t_tgts: Vec<_> = steps_vec
            .iter()
            .map(|st| timestep_sinusoidal_host_tensor(st.sigma_next(), cfg.timestep_channels))
            .collect::<Result<_>>()?;
        sampler = sampler.with_tensor_table("t_target_sin", t_tgts)?;
    }

    // 4. 4D interleaved RoPE tables + initial latent noise.
    let rope_pos = flux3_rope_tables(rows, cols, pos_seq, &ref_grids, &cfg)?;
    let (cos_pos, sin_pos) = import_rope_pair(req, &rope_pos, DType::F32).await?;
    let neg_rope = match neg_pair.as_ref() {
        Some((_, n_seq)) if *n_seq != pos_seq => {
            let rope_neg = flux3_rope_tables(rows, cols, *n_seq, &ref_grids, &cfg)?;
            Some(import_rope_pair(req, &rope_neg, DType::F32).await?)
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

    // 5. On-device FP32 denoising strictly through canonical `req.sample(...)`.
    req.stage(STAGE_DENOISING);
    let final_latent = if cfg.flow_map {
        let txt_in = req
            .reusable()
            .compute(&pos_embeds, |ops, pe| flux3_klein_project_text(ops, &cfg, pe))
            .await?;
        let cond = (&t_zero, &txt_in, &cos_pos, &sin_pos, &ref_latents);
        req.sample(init_f32, &sampler, &cond, |ops, x_f32, st, (tz, ti, cp, sp, rl)| {
            flux3_klein_forward_preprojected(
                ops, &cfg, ops.cast(x_f32, DType::Bf16)?, ti, st.tensor("t_sin")?, tz, cp, sp,
                Some(st.tensor("t_target_sin")?), rl, &attention,
            )
        })
        .await?
    } else {
        let pos_cond = req
            .reusable()
            .compute_many(
                &(&t_zero, &pos_embeds, &cos_pos, &sin_pos, &ref_latents),
                |ops, (tz, pe, cp, sp, rl)| {
                    let ref_in = match rl {
                        Some(r) => Some((
                            r,
                            ops.slice(cp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                            ops.slice(sp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                        )),
                        None => None,
                    };
                    flux3_klein_conditions_forward(
                        ops, &cfg, tz, pe, ops.slice(cp, 0, img_tokens, pos_seq)?,
                        ops.slice(sp, 0, img_tokens, pos_seq)?, ref_in, &attention,
                    )
                },
            )
            .await?;
        let ref_cached = (pos_cond.len() >= 4).then(|| (pos_cond[2].clone(), pos_cond[3].clone()));
        let pos_branch = (
            pos_cond[0].clone(), pos_cond[1].clone(), cos_pos.clone(), sin_pos.clone(),
            ref_cached.clone(),
        );

        if let (Some((neg_emb, neg_seq)), Some((cn, sn))) = (neg_pair.as_ref(), neg_rope.as_ref()) {
            let neg_outs = req
                .reusable()
                .compute_many(&(&t_zero, neg_emb, cn, sn), |ops, (tz, ne, cn_v, sn_v)| {
                    flux3_klein_conditions_forward(
                        ops, &cfg, tz, ne, ops.slice(cn_v, 0, img_tokens, *neg_seq)?,
                        ops.slice(sn_v, 0, img_tokens, *neg_seq)?, None, &attention,
                    )
                })
                .await?;
            let neg_branch =
                (neg_outs[0].clone(), neg_outs[1].clone(), cn.clone(), sn.clone(), ref_cached);
            let guided =
                Guided::new(pos_branch, neg_branch, Guidance::Cfg { scale: layout.guidance_scale });
            req.sample(init_f32, &sampler, &guided, |ops, x_f32, st, br| {
                flux3_klein_cached_step_pair(
                    ops, &cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, br, &attention,
                )
            })
            .await?
        } else {
            req.sample(init_f32, &sampler, &pos_branch, |ops, x_f32, st, (ph, pm, cp, sp, rc)| {
                flux3_klein_cached_step_forward(
                    ops, &cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, ph, pm, cp, sp,
                    rc, None, &attention,
                )
            })
            .await?
        }
    };
    req.tap("latent.final", &final_latent)?;

    // 6. Unified `AutoencoderKLFlux2` decode + optional single-ref crop + WebP encode.
    req.stage(STAGE_DECODING);
    let rgb_dev = decode_flux2_tokens_adaptive(
        req, &final_latent, rows as usize, cols as usize, VAE_SLOT, &vae_cfg,
    )
    .await?;
    let rgb_host = req.readback(&rgb_dev).await?;
    let rgba_full = decoded_host_tensor_to_rgba8(
        &rgb_host, vae_cfg.out_channels, layout.width, layout.height, "flux3_klein::decode",
    )?;
    req.set_output_meta("steps", serde_json::json!(layout.steps));
    req.set_output_meta("guidance", serde_json::json!(layout.guidance_scale));
    finish_rgba8_webp_output(
        req, rgba_full, layout.width, layout.height, layout.single_ref_crop_box, false,
    )
    .await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage` (0 Raw JSON!)
// ============================================================================

struct KleinPlanInput {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    seed: Option<u64>,
    steps: Option<i64>,
    boxes: BTreeMap<String, Vec<f64>>,
    regions: Vec<Flux3Region>,
    prompt_drafting: bool,
    guidance: Option<f64>,
    negative_prompt: Option<String>,
    init_image: Option<StagedMedia>,
    turbo: bool,
    upscale: bool,
    denoise_opt: Option<f64>,
}

impl KleinPlanInput {
    fn from_generate(input: GenerateInput) -> strassen_model::Result<Self> {
        let GenerateInputFields {
            prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
            guidance, negative_prompt,
        } = input.into_fields();
        let regions = regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
        Ok(Self {
            prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
            guidance, negative_prompt, init_image: None, turbo: false, upscale: false, denoise_opt: None,
        })
    }

    fn from_turbo(input: GenerateTurboInput) -> strassen_model::Result<Self> {
        let GenerateTurboInputFields {
            prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
        } = input.into_fields();
        let regions = regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
        Ok(Self {
            prompt, aspect_ratio, megapixels, seed, steps, boxes, regions, prompt_drafting,
            guidance: None, negative_prompt: None, init_image: None, turbo: true, upscale: false, denoise_opt: None,
        })
    }

    fn from_image(input: ImageInput) -> strassen_model::Result<Self> {
        let ImageInputFields {
            prompt, turbo, aspect_ratio, megapixels, seed, boxes, regions, prompt_drafting,
        } = input.into_fields();
        let regions = regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
        Ok(Self {
            prompt, aspect_ratio, megapixels: Some(megapixels as f64), seed, steps: None, boxes,
            regions, prompt_drafting, guidance: None, negative_prompt: None, init_image: None,
            turbo, upscale: false, denoise_opt: None,
        })
    }

    fn from_upscale(input: UpscaleInput) -> Self {
        let UpscaleInputFields { image, megapixels, denoise, seed } = input.into_fields();
        Self {
            prompt: PromptInput::default(), aspect_ratio: None, megapixels: Some(megapixels as f64),
            seed, steps: None, boxes: BTreeMap::new(), regions: Vec::new(), prompt_drafting: true,
            guidance: None, negative_prompt: None, init_image: Some(image), turbo: true,
            upscale: true, denoise_opt: Some(denoise),
        }
    }
}

fn build_klein_layout(
    spec: KleinPlanInput,
    dim_overrides: (Option<u32>, Option<u32>),
    meta: &PrepareMeta,
    is_staged: bool,
) -> strassen_model::Result<(KleinResolvedLayout, ImageDitPrepareSummary)> {
    let mut prompt = spec.prompt;
    let has_edit = order_edit_reference(&mut prompt, true)?.is_some();
    if prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            prompt.references.len()
        )));
    }
    let mut ref_entries: Vec<(String, StagedMedia, bool, Option<[f64; 4]>)> = prompt
        .references
        .into_iter()
        .enumerate()
        .map(|(i, r)| (r.name, r.media, i == 0 && has_edit, None))
        .collect();
    for (k, raw_coords) in spec.boxes {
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

    let denoise = denoise_strength(spec.denoise_opt)?
        .unwrap_or(if spec.upscale { FLUX3_UPSCALE_DEFAULT_DENOISE } else { 1.0 });
    let (rw, rh) = aspect_pair_u32(spec.aspect_ratio.as_ref());
    let (ar_w, ar_h) = resolve_flux3_klein_size(rw, rh, spec.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
        .map_err(ModelError::InvalidInput)?;
    let explicit_dimensions =
        dim_overrides.0.is_some() || dim_overrides.1.is_some() || spec.aspect_ratio.is_some();
    let ((base_w, base_h), adjustments) = resolve_image_overrides(
        dim_overrides, (ar_w, ar_h), SizeRule::new(FLUX3_PATCH_PX, FLUX3_MIN_SIDE, FLUX3_MAX_SIDE),
    )?;

    let has_placed_refs = ref_entries.iter().any(|r| r.3.is_some());
    let has_edit_target = !spec.upscale && ref_entries.first().is_some_and(|r| r.2);
    let boxes_vec: Vec<_> = ref_entries.iter().map(|r| r.3).collect();
    let effective_prompt =
        resolve_flux3_effective_prompt(&prompt.text, &boxes_vec, !ref_entries.is_empty(), &spec.regions);

    let (mut staged_media, mut staged_media_digests, mut bound_references) =
        (Vec::new(), BTreeMap::new(), Vec::new());
    let mut first_media_dims: Option<(u32, u32)> = None;
    let mut init_artifact_id = None;
    let mut init_digest = None;
    if is_staged {
        if let Some(ref init) = spec.init_image {
            first_media_dims = probe_staged_image_dims(init);
            let art_id = format!(
                "klein_init_{}",
                init.id().replace(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-', "_")
            );
            let (reg, digest) = StagedMediaRegistration::from_staged_image(art_id.clone(), init)?;
            if !digest.is_empty() {
                staged_media_digests.insert(art_id.clone(), digest.clone());
                init_digest = Some(digest);
            }
            staged_media.push(reg);
            init_artifact_id = Some(art_id);
        }
        if first_media_dims.is_none() {
            first_media_dims = ref_entries.iter().find_map(|(_, m, _, _)| probe_staged_image_dims(m));
        }
    }

    let (effective_w, effective_h) = resolve_flux3_klein_canvas_dimensions(
        base_w, base_h, explicit_dimensions, has_placed_refs,
        spec.upscale || has_edit_target || spec.init_image.is_some(), spec.megapixels, first_media_dims,
    )
    .map_err(ModelError::InvalidInput)?;
    if effective_w == 0 || effective_h == 0 || !effective_w.is_multiple_of(FLUX3_PATCH_PX) || !effective_h.is_multiple_of(FLUX3_PATCH_PX) {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein canvas {effective_w}x{effective_h} must be multiples of {FLUX3_PATCH_PX}"
        )));
    }

    let is_single_upscale_canvas = spec.upscale && ref_entries.is_empty() && spec.init_image.is_some();
    let total_cond_refs = ref_entries.len() + usize::from(is_single_upscale_canvas);
    let mut resolved_refs = Vec::with_capacity(ref_entries.len());
    let mut total_ref_tokens = 0u32;
    for (idx, (_, media, is_edit, _)) in ref_entries.iter().enumerate() {
        let (src_w, src_h) = probe_staged_image_dims(media).unwrap_or((effective_w, effective_h));
        let (prep_w, prep_h) = prepared_reference_dims(src_w, src_h, total_cond_refs)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        total_ref_tokens = total_ref_tokens.saturating_add(token_count_for_dims(prep_w, prep_h));
        let art_id = format!("klein_ref_{idx}");
        let mut digest = String::new();
        if is_staged {
            let (reg, dig) = StagedMediaRegistration::from_staged_image(art_id.clone(), media)?;
            if !dig.is_empty() {
                staged_media_digests.insert(art_id.clone(), dig.clone());
            }
            digest = dig;
            staged_media.push(reg);
            bound_references.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if has_edit_target && idx == 0 { "edit".into() } else { "reference".into() },
            });
        }
        resolved_refs.push(KleinResolvedRef {
            artifact_id: art_id, digest, is_edit: *is_edit,
            src_width: src_w, src_height: src_h, prep_width: prep_w, prep_height: prep_h,
        });
    }
    if is_single_upscale_canvas {
        total_ref_tokens = total_ref_tokens.saturating_add(token_count_for_dims(effective_w, effective_h));
    }

    let single_ref_crop_box = if resolved_refs.len() == 1
        && spec.init_image.is_none()
        && has_edit_target
        && !explicit_dimensions
        && !has_placed_refs
        && !spec.upscale
        && spec.megapixels.is_none()
        && let Some((rw, rh)) = first_media_dims
    {
        let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1))
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        (effective_w == cw && effective_h == ch && (fw != cw || fh != ch))
            .then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
    } else {
        None
    };

    let steps = bounded_steps(spec.steps, default_steps(&meta.variant_name, spec.turbo), FLUX3_BASE_MAX_STEPS as i64)?;
    let guidance_scale = image_guidance(spec.guidance, default_guidance(&meta.variant_name, spec.turbo))?;
    let (seed, reference_count) = (spec.seed.unwrap_or(42), resolved_refs.len());

    let layout = KleinResolvedLayout {
        effective_prompt: effective_prompt.clone(),
        negative_prompt: spec.negative_prompt.unwrap_or_default(),
        width: effective_w, height: effective_h,
        rows: effective_h / FLUX3_PATCH_PX, cols: effective_w / FLUX3_PATCH_PX,
        steps, guidance_scale, seed, turbo: spec.turbo, upscale: spec.upscale, denoise,
        references: resolved_refs, init_artifact_id, init_digest, single_ref_crop_box,
        total_ref_tokens,
    };
    let summary = ImageDitPrepareSummary {
        prompt: effective_prompt, width: effective_w, height: effective_h, steps, seed,
        turbo: spec.turbo, text_tokens: DEFAULT_TEXT_TOKEN_BUDGET, reference_tokens: total_ref_tokens,
        reference_count, aspect_ratio: spec.aspect_ratio.map(|a| a.as_str().to_owned()),
        guidance_scale: Some(guidance_scale), prompt_drafting: Some(spec.prompt_drafting),
        upscale_denoise: spec.upscale.then_some(denoise), edit_preserve: has_edit_target,
        transparent: false, adjustments, staged_media, staged_media_digests, bound_references,
    };
    Ok((layout, summary))
}

fn finalize_klein_hints(
    spec: KleinPlanInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let (layout, summary) =
        build_klein_layout(spec, (ctx.overrides.width, ctx.overrides.height), ctx.meta, ctx.is_staged)?;
    Ok(EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout))
}

fn prepare_generate(input: &GenerateInput, ctx: &TypedPrepareCtx<'_>) -> strassen_model::Result<EntrypointPrepareHints> {
    let regions = input.regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
    finalize_klein_hints(KleinPlanInput {
        prompt: input.prompt.clone(), aspect_ratio: input.aspect_ratio.clone(), megapixels: input.megapixels,
        seed: input.seed, steps: input.steps, boxes: input.boxes.clone(), regions,
        prompt_drafting: input.prompt_drafting, guidance: input.guidance,
        negative_prompt: input.negative_prompt.clone(), init_image: None, turbo: false, upscale: false, denoise_opt: None,
    }, ctx)
}

fn prepare_generate_turbo(input: &GenerateTurboInput, ctx: &TypedPrepareCtx<'_>) -> strassen_model::Result<EntrypointPrepareHints> {
    let regions = input.regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
    finalize_klein_hints(KleinPlanInput {
        prompt: input.prompt.clone(), aspect_ratio: input.aspect_ratio.clone(), megapixels: input.megapixels,
        seed: input.seed, steps: input.steps, boxes: input.boxes.clone(), regions,
        prompt_drafting: input.prompt_drafting, guidance: None, negative_prompt: None,
        init_image: None, turbo: true, upscale: false, denoise_opt: None,
    }, ctx)
}

fn prepare_image(input: &ImageInput, ctx: &TypedPrepareCtx<'_>) -> strassen_model::Result<EntrypointPrepareHints> {
    let regions = input.regions.as_deref().map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
    finalize_klein_hints(KleinPlanInput {
        prompt: input.prompt.clone(), aspect_ratio: input.aspect_ratio.clone(),
        megapixels: Some(input.megapixels as f64), seed: input.seed, steps: None, boxes: input.boxes.clone(),
        regions, prompt_drafting: input.prompt_drafting, guidance: None, negative_prompt: None,
        init_image: None, turbo: input.turbo, upscale: false, denoise_opt: None,
    }, ctx)
}

fn prepare_upscale(input: &UpscaleInput, ctx: &TypedPrepareCtx<'_>) -> strassen_model::Result<EntrypointPrepareHints> {
    finalize_klein_hints(KleinPlanInput {
        prompt: PromptInput::default(), aspect_ratio: None, megapixels: Some(input.megapixels as f64),
        seed: input.seed, steps: None, boxes: BTreeMap::new(), regions: Vec::new(), prompt_drafting: true,
        guidance: None, negative_prompt: None, init_image: Some(input.image.clone()),
        turbo: true, upscale: true, denoise_opt: Some(input.denoise),
    }, ctx)
}

fn klein_fallback_te_template() -> TextEncodeRequest {
    flux3_klein_text_encode_request("", Some(Flux3KleinConfig::distilled().joint_attention_dim))
}

/// Declarative typed [`TypedEntrypointPackage`] registering FLUX.3 Klein's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&FLUX3_KLEIN_SPEC)
        .with_entrypoint(&GENERATE_REGISTRATION, prepare_generate)
        .with_entrypoint(&GENERATE_TURBO_REGISTRATION, prepare_generate_turbo)
        .with_entrypoint(&IMAGE_REGISTRATION, prepare_image)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_upscale)
        .with_workload(ModelWorkload::ImageDit)
        .with_wire_policy(BoundaryWirePolicy::image_dit_single())
        .with_mount_plan(|_, _| {
            Ok(EntrypointMountPlan::image_dit(
                ImageDitVaeKind::Flux2,
                Flux3KleinConfig::from_component,
                Some(FLUX3_TEXT_MAX_LAYER),
                Some(klein_fallback_te_template),
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::{MediaKind, SchemaError, StagedInputs};
    use serde_json::json;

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
            .prepare_invocation(
                "",
                json!({"prompt": "skyline", "width": 1024, "height": 1024, "seed": 42}),
                &meta,
                None,
            )
            .unwrap();
        assert_eq!(hints.canonical_entrypoint, "generate");
        assert!(hints.resolved_slot_configs.is_empty());
        assert!(hints.decoded_input.is_present());
        let layout = hints.prepared_state::<KleinResolvedLayout>().expect("typed layout");
        assert_eq!(
            (layout.width, layout.height, layout.seed, layout.steps),
            (1024, 1024, 42, FLUX3_BASE_DEFAULT_STEPS)
        );
        assert!(pkg.prepare_invocation("generate", json!({"width": "bad"}), &meta, None).is_err());
        assert!(
            pkg.prepare_invocation("generate", json!({"prompt": "a", "unknown": 0}), &meta, None)
                .is_err()
        );

        let turbo_hints = pkg
            .prepare_invocation("generate_turbo", json!({"prompt": "fox", "seed": 7}), &meta, None)
            .unwrap();
        assert!(turbo_hints.turbo);
        assert_eq!(turbo_hints.steps_hint, FLUX3_TURBO_DEFAULT_STEPS);
    }

    #[test]
    fn staged_512_target_with_2048_ref_resolves_exact_16384_reference_tokens_for_admission_and_execution() {
        let dir = tempfile::tempdir().unwrap();
        let ref_path = dir.path().join("ref2048.png");
        let rgb = vec![128u8; 2048 * 2048 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 2048, 2048).unwrap();
        std::fs::write(&ref_path, png).unwrap();

        let mut staged = StagedInputs::default();
        let mut item =
            cozy_plugin_spec::ResolvedStagedMedia::from_path("img0", MediaKind::Image, ref_path);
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
        assert_eq!(
            geom.reference_tokens, 16_384,
            "admission reference tokens must match 2048x2048 ref grid (16,384), not 512x512 target (1,024)"
        );
        let layout = hints.prepared_state::<KleinResolvedLayout>().expect("typed layout");
        assert_eq!((layout.width, layout.height), (512, 512));
        assert_eq!(layout.total_ref_tokens, 16_384);
        assert_eq!(layout.references.len(), 1);
        assert_eq!(
            (layout.references[0].prep_width, layout.references[0].prep_height),
            (2048, 2048)
        );
    }

    #[test]
    fn behavior_invariants_sigma_schedule_padding_prompt_wrap_rope_and_manifest_357_359() {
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

        let cfg = Flux3KleinConfig::distilled();
        let rope = flux3_rope_tables(4, 4, 80, &[(2, 2)], &cfg).unwrap();
        assert_eq!(rope.cos_host_tensor(DType::F32).unwrap().shape(), &[16 + 80 + 4, 64]);

        let (dist_tensors, _) =
            derive_manifest_from_author_forward(&Flux3KleinConfig::distilled()).unwrap();
        let (base_tensors, _) =
            derive_manifest_from_author_forward(&Flux3KleinConfig::base()).unwrap();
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

        assert!(
            pkg.prepare_invocation(
                "generate",
                json!({"width": 64, "height": 64, "steps": 2, "num_images": 1}),
                &single_meta,
                None
            )
            .is_ok()
        );
        let err = pkg
            .prepare_invocation(
                "generate",
                json!({"width": 64, "height": 64, "steps": 2, "num_images": 2}),
                &single_meta,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("single-image output schema"), "got: {err}");
        for bad in [
            json!({"num_images": 0}),
            json!({"num_images": null}),
            json!({"num_images": 1, "batch_size": 1}),
        ] {
            assert!(pkg.prepare_invocation("generate", bad, &single_meta, None).is_err());
        }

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
            ("upscale", json!({"image": "/etc/passwd"}), "image"),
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
            pkg.prepare_invocation(
                "upscale",
                json!({"image": "data:image/png;base64,AAAA"}),
                &single_meta,
                None
            )
            .unwrap_err(),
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
        let layout = hints.prepared_state::<KleinResolvedLayout>().unwrap();
        let expected_digest = format!("sha256:{}", "deadbeef".repeat(8));
        assert_eq!(layout.references[0].digest, expected_digest);
        assert_eq!(hints.output_meta.references[0].digest, expected_digest);
        assert_eq!(hints.staged_media_digests["klein_ref_0"], expected_digest);
    }
}
