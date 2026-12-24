//! Pure typed `#[entrypoint]` + `req.sample` implementation of FLUX.3 Image Klein (`_/flux.3-klein`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip, ZERO
//! `ModelPlugin`/`ModelSession`, and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput,
};
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use qwen_lm::qwen3_vl::{self, hf_hidden_state_to_tap};
use serde::{Deserialize, Serialize};
use strassen::prelude::*;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_media::edit_frame::{OutpaintBlendMode, OutpaintFill, OutpaintStrategy};
use strassen_media::edit_preserve::SourceImage;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, apply_flow_outpaint_preds,
    apply_flow_outpaint_velocity, attach_flow_outpaint_tables, bytes_to_vae_bf16_nchw,
    concat_optional_tensors, decoded_host_tensor_to_rgba8, enter_text_encode_stage,
    finish_rgba8_webp_output, import_rope_pair, prepare_flow_outpaint_from_device,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
    validate_text_hidden_seq,
};
use strassen_model::media::order_edit_reference;
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance};
use strassen_model::{
    BinaryPacketReader, BinaryPacketWriter, BoundaryWirePolicy, CustomSlotMountFn,
    EntrypointPrepareHints, ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary,
    ImageDitRequestInput, ImageDitResolvedLayout, ModelError, PrepareMeta, TextEncodeRequest,
    TypedEntrypointPackage, TypedPrepareCtx, active_primary_edit_frame, image_dit_package,
    plan_image_dit_geometry, preserve_outpaint_rgba8, resolve_prepared_or,
};

use crate::config::{
    FLUX3_ALPHA, FLUX3_BASE_MAX_STEPS, FLUX3_MAX_REFERENCES, FLUX3_MAX_TEXT_TOKENS,
    FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER,
    FLUX3_UPSCALE_DEFAULT_DENOISE, Flux3KleinConfig, default_guidance, default_steps,
    padded_text_token_len,
};
use crate::layout::{
    FLUX3_CANVAS, Flux3Region, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgba, prepare_single_reference_rgba, reference_canvas,
    resolve_flux3_effective_prompt,
};
pub use crate::layout::prepared_reference_dims;
use crate::model::{
    flux3_klein_cached_step_forward, flux3_klein_cached_step_pair,
    flux3_klein_conditions_forward, flux3_klein_forward_preprojected, flux3_klein_project_text,
    flux3_rope_tables, timestep_sinusoidal_host_tensor,
};

pub type KleinResolvedLayout = ImageDitResolvedLayout;

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const FLUX3_KLEIN_I2I_NOISE_DOMAIN: &str = "flux-3-klein.i2i-noise-stream/1:";

/// Canonical FLUX.3 Klein Qwen3-VL-4B tap selection: HF `hidden_states[4..=32 step 4]`
/// (`BlockOut(3), BlockOut(7), ..., BlockOut(31)`), concatenated.
pub fn flux3_klein_taps() -> Taps {
    Taps::new((4u32..=32).step_by(4).map(hf_hidden_state_to_tap).collect(), LayerPack::Concat)
}

/// Empirically proven FLUX.3 Klein outpaint strategy (`cl-1463`, 2026-12-23 GPU A/B):
/// `EdgeSmear` padded canvas anchored all 4 geometries without literal bars/picture-frames,
/// paired with `LatentEarly` to eliminate studio-backdrop pixel-paste halos.
pub const FLUX3_KLEIN_OUTPAINT_STRATEGY: OutpaintStrategy = OutpaintStrategy::PaddedCanvas {
    fill: OutpaintFill::EdgeSmear,
};
pub const FLUX3_KLEIN_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::LatentEarly;

pub fn flux3_klein_latent_noise_spec(
    seed: u64,
    img_tokens: usize,
    in_channels: usize,
    dtype: DType,
    ref_digests: &[String],
) -> NoiseSpec {
    reference_conditioned_torch_cpu_noise(
        seed, FLUX3_KLEIN_I2I_NOISE_DOMAIN, ref_digests, [img_tokens, in_channels], dtype,
    )
}

fn klein_ref_prep_policy(patch_px: u32, vae_in_channels: usize) -> ImageRefPrepPolicy<'static> {
    ImageRefPrepPolicy {
        op_prefix: "flux3_klein",
        vae_in_channels,
        patch_px,
        outpaint_fill: FLUX3_KLEIN_OUTPAINT_STRATEGY.fill_or(OutpaintFill::EdgeSmear),
        outpaint_blend: FLUX3_KLEIN_OUTPAINT_BLEND,
        allow_pixel_preserve: true,
        stage_vlm_media: false,
    }
}

fn klein_standard_ref_rgba(
    rgba: &[u8],
    (src_w, src_h): (u32, u32),
    total_cond_refs: usize,
    patch_px: u32,
) -> Result<(Vec<u8>, Option<Vec<u8>>, u32, u32)> {
    let (buf, w, h) = if patch_px == FLUX3_PATCH_PX {
        if total_cond_refs <= 1 {
            let p = prepare_single_reference_rgba(rgba, src_w, src_h)?;
            (p.rgba8, p.width, p.height)
        } else {
            prepare_multi_reference_rgba(rgba, src_w, src_h)?
        }
    } else {
        (rgba.to_vec(), src_w, src_h)
    };
    Ok((buf, None, w, h))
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

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `generate_turbo`, `image`, `upscale`)
// ============================================================================

#[entrypoint(package = "_/flux.3-klein")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let layout = resolve_klein_layout(req, "generate", || KleinPlanInput::from_generate(&input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let layout = resolve_klein_layout(req, "generate_turbo", || KleinPlanInput::from_turbo(&input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let layout = resolve_klein_layout(req, "image", || KleinPlanInput::from_image(&input))?;
    run_klein_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/flux.3-klein")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let layout = resolve_klein_layout(req, "upscale", || Ok(KleinPlanInput::from_upscale(&input)))?;
    run_klein_entrypoint(req, &layout).await
}

fn resolve_klein_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> strassen_model::Result<KleinPlanInput>,
) -> Result<Arc<KleinResolvedLayout>> {
    resolve_prepared_or(req, &format!("flux3_klein::{entrypoint}"), || {
        build_klein_layout(fallback()?, (None, None), &PrepareMeta::default(), false).map(|(l, _)| l)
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
    let te_spec = TextEncode::raw(&qwen3_vl::MODEL, &formatted)
        .with_taps(flux3_klein_taps())
        .with_special(false, true)
        .with_max_tokens(FLUX3_MAX_TEXT_TOKENS as u32)
        .with_overflow(Overflow::Truncate)
        .with_pad_to(pad_to);
    let encoded = req.reusable().encode_text(TE_SLOT, &te_spec).await?;
    let seq = validate_text_hidden_seq(
        &encoded.hidden,
        expected_dim,
        Some(FLUX3_MAX_TEXT_TOKENS),
        "flux3_klein::encode_prompt",
    )?;
    Ok((encoded.hidden, seq))
}

const KLEIN_STEP_CHECKPOINT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct KleinTensorMeta {
    shape: Vec<usize>,
    dtype: DType,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct KleinStepCheckpointMeta {
    version: u32,
    next_step: usize,
    total_steps: usize,
    seed: u64,
    rows: u32,
    cols: u32,
    pos_seq: usize,
    neg_seq: Option<usize>,
    ref_grids: Vec<(u32, u32)>,
    has_start_latent: bool,
    has_outpaint_mask: bool,
    edit_source_dims: Option<(usize, usize, usize)>,
    latent: KleinTensorMeta,
    pos_embeds: KleinTensorMeta,
    neg_embeds: Option<KleinTensorMeta>,
    ref_latents: Option<KleinTensorMeta>,
    blend_z_orig: Option<KleinTensorMeta>,
    blend_eps0: Option<KleinTensorMeta>,
    blend_keep: Option<KleinTensorMeta>,
}

struct KleinStepCheckpoint {
    meta: KleinStepCheckpointMeta,
    latent: HostTensor,
    pos_embeds: HostTensor,
    neg_embeds: Option<HostTensor>,
    ref_latents: Option<HostTensor>,
    latent_blend: Option<(HostTensor, HostTensor, HostTensor)>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
}

fn klein_tensor_meta(t: &HostTensor) -> KleinTensorMeta {
    KleinTensorMeta {
        shape: t.shape().to_vec(),
        dtype: t.dtype(),
    }
}

fn read_host_tensor_blob(
    r: &mut BinaryPacketReader<'_>,
    meta: &KleinTensorMeta,
) -> Result<HostTensor> {
    let bytes = r.next_bytes().map_err(|e| AuthorError::InvalidOp {
        op: "unpack_klein_step_checkpoint".into(),
        detail: e.to_string(),
    })?;
    HostTensor::from_raw(TensorDesc::contiguous(meta.shape.clone(), meta.dtype), bytes.to_vec())
}

#[allow(clippy::too_many_arguments)]
fn pack_klein_step_checkpoint(
    next_step: usize,
    total_steps: usize,
    seed: u64,
    rows: u32,
    cols: u32,
    pos_seq: usize,
    neg_seq: Option<usize>,
    ref_grids: &[(u32, u32)],
    has_start_latent: bool,
    latent: &HostTensor,
    pos_embeds: &HostTensor,
    neg_embeds: Option<&HostTensor>,
    ref_latents: Option<&HostTensor>,
    latent_blend: Option<&(HostTensor, HostTensor, HostTensor)>,
    outpaint_mask: Option<&[u8]>,
    edit_source: Option<&SourceImage>,
) -> Result<Vec<u8>> {
    let meta = KleinStepCheckpointMeta {
        version: KLEIN_STEP_CHECKPOINT_VERSION,
        next_step,
        total_steps,
        seed,
        rows,
        cols,
        pos_seq,
        neg_seq,
        ref_grids: ref_grids.to_vec(),
        has_start_latent,
        has_outpaint_mask: outpaint_mask.is_some(),
        edit_source_dims: edit_source.map(|s| (s.width, s.height, s.channels)),
        latent: klein_tensor_meta(latent),
        pos_embeds: klein_tensor_meta(pos_embeds),
        neg_embeds: neg_embeds.map(klein_tensor_meta),
        ref_latents: ref_latents.map(klein_tensor_meta),
        blend_z_orig: latent_blend.map(|(z, _, _)| klein_tensor_meta(z)),
        blend_eps0: latent_blend.map(|(_, e, _)| klein_tensor_meta(e)),
        blend_keep: latent_blend.map(|(_, _, k)| klein_tensor_meta(k)),
    };
    let mut w = BinaryPacketWriter::new(&meta).map_err(|e| AuthorError::InvalidOp {
        op: "pack_klein_step_checkpoint".into(),
        detail: e.to_string(),
    })?;
    w.push_bytes(latent.bytes());
    w.push_bytes(pos_embeds.bytes());
    if let Some(neg) = neg_embeds {
        w.push_bytes(neg.bytes());
    }
    if let Some(rl) = ref_latents {
        w.push_bytes(rl.bytes());
    }
    if let Some((z0, eps0, kw)) = latent_blend {
        w.push_bytes(z0.bytes());
        w.push_bytes(eps0.bytes());
        w.push_bytes(kw.bytes());
    }
    if let Some(mask) = outpaint_mask {
        w.push_bytes(mask);
    }
    if let Some(src) = edit_source {
        w.push_bytes(&src.pixels);
    }
    Ok(w.finish())
}

fn unpack_klein_step_checkpoint(raw: &[u8]) -> Result<KleinStepCheckpoint> {
    let (meta, mut r) = BinaryPacketReader::open::<KleinStepCheckpointMeta>(raw).map_err(|e| {
        AuthorError::InvalidOp {
            op: "unpack_klein_step_checkpoint".into(),
            detail: e.to_string(),
        }
    })?;
    if meta.version != KLEIN_STEP_CHECKPOINT_VERSION {
        return Err(AuthorError::InvalidOp {
            op: "unpack_klein_step_checkpoint".into(),
            detail: format!("unsupported checkpoint version {}", meta.version),
        });
    }
    let latent = read_host_tensor_blob(&mut r, &meta.latent)?;
    let pos_embeds = read_host_tensor_blob(&mut r, &meta.pos_embeds)?;
    let neg_embeds = match meta.neg_embeds.as_ref() {
        Some(tm) => Some(read_host_tensor_blob(&mut r, tm)?),
        None => None,
    };
    let ref_latents = match meta.ref_latents.as_ref() {
        Some(tm) => Some(read_host_tensor_blob(&mut r, tm)?),
        None => None,
    };
    let latent_blend = match (
        meta.blend_z_orig.as_ref(),
        meta.blend_eps0.as_ref(),
        meta.blend_keep.as_ref(),
    ) {
        (Some(zm), Some(em), Some(km)) => Some((
            read_host_tensor_blob(&mut r, zm)?,
            read_host_tensor_blob(&mut r, em)?,
            read_host_tensor_blob(&mut r, km)?,
        )),
        (None, None, None) => None,
        _ => {
            return Err(AuthorError::InvalidOp {
                op: "unpack_klein_step_checkpoint".into(),
                detail: "incomplete outpaint latent_blend checkpoint metadata".into(),
            });
        }
    };
    let outpaint_mask = if meta.has_outpaint_mask {
        Some(
            r.next_bytes()
                .map_err(|e| AuthorError::InvalidOp {
                    op: "unpack_klein_step_checkpoint".into(),
                    detail: e.to_string(),
                })?
                .to_vec(),
        )
    } else {
        None
    };
    let edit_source = if let Some((width, height, channels)) = meta.edit_source_dims {
        let pixels = r
            .next_bytes()
            .map_err(|e| AuthorError::InvalidOp {
                op: "unpack_klein_step_checkpoint".into(),
                detail: e.to_string(),
            })?
            .to_vec();
        Some(SourceImage {
            width,
            height,
            channels,
            pixels,
        })
    } else {
        None
    };
    r.finish().map_err(|e| AuthorError::InvalidOp {
        op: "unpack_klein_step_checkpoint".into(),
        detail: e.to_string(),
    })?;
    Ok(KleinStepCheckpoint {
        meta,
        latent,
        pos_embeds,
        neg_embeds,
        ref_latents,
        latent_blend,
        outpaint_mask,
        edit_source,
    })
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

    // Resume fast path (`cr-497`): when `Invoke.resume_checkpoint` is present, skip Qwen3-VL
    // text encoding and AutoencoderKLFlux2 reference/init VAE encoding completely!
    let (
        start_step,
        has_start_latent,
        init_f32,
        pos_embeds,
        pos_seq,
        neg_pair,
        ref_latents,
        ref_grids,
        latent_blend,
        outpaint_mask,
        raw_edit_source,
        sampler,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = unpack_klein_step_checkpoint(&resume_bytes)?;
        if ckpt.meta.rows != rows || ckpt.meta.cols != cols {
            return Err(AuthorError::InvalidShape {
                op: "flux3_klein::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint grid {}x{} != request grid {rows}x{cols}",
                    ckpt.meta.rows, ckpt.meta.cols
                ),
            });
        }
        let mut sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(layout.steps.max(1), FLUX3_ALPHA)?,
            PredictionKind::Velocity,
        )?;
        if ckpt.meta.has_start_latent {
            sampler = sampler.truncated(Truncation::InsertSigma(layout.denoise as f32))?;
        }
        if ckpt.meta.total_steps != sampler.num_steps() {
            return Err(AuthorError::InvalidOp {
                op: "flux3_klein::resume_checkpoint".into(),
                detail: format!(
                    "checkpoint total_steps {} != sampler num_steps {}",
                    ckpt.meta.total_steps,
                    sampler.num_steps()
                ),
            });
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
        let init_f32 = req.import(ckpt.latent).await?;
        let pos_embeds = req.import(ckpt.pos_embeds).await?;
        let neg_pair = match (ckpt.neg_embeds, ckpt.meta.neg_seq) {
            (Some(neg_ht), Some(n_seq)) => Some((req.import(neg_ht).await?, n_seq)),
            (None, None) => None,
            _ => {
                return Err(AuthorError::InvalidOp {
                    op: "flux3_klein::resume_checkpoint".into(),
                    detail: "inconsistent neg_embeds/neg_seq in checkpoint".into(),
                });
            }
        };
        let ref_latents = match ckpt.ref_latents {
            Some(rl_ht) => Some(req.import(rl_ht).await?),
            None => None,
        };
        let latent_blend = match ckpt.latent_blend {
            Some((z0, eps0, kw)) => {
                sampler = attach_flow_outpaint_tables(sampler, &steps_vec, false)?;
                Some((
                    req.import(z0).await?,
                    req.import(eps0).await?,
                    req.import(kw).await?,
                ))
            }
            None => None,
        };
        (
            ckpt.meta.next_step,
            ckpt.meta.has_start_latent,
            init_f32,
            pos_embeds,
            ckpt.meta.pos_seq,
            neg_pair,
            ref_latents,
            ckpt.meta.ref_grids,
            latent_blend,
            ckpt.outpaint_mask,
            ckpt.edit_source,
            sampler,
        )
    } else {
        // 1. Prompt encoding (native on-device `qwen_lm::qwen3_vl` or host TE bridge).
        let _ = enter_text_encode_stage(req, TE_SLOT);
        let (pos_embeds, pos_seq) =
            encode_klein_prompt(req, &layout.effective_prompt, cfg.joint_attention_dim).await?;
        req.tap("text.hidden", &pos_embeds)?;

        let neg_pair = if !cfg.flow_map && layout.guidance_scale > 1.0 {
            Some(
                encode_klein_prompt(req, &layout.negative_prompt, cfg.joint_attention_dim).await?,
            )
        } else {
            None
        };

        // 2. Unified `AutoencoderKLFlux2` encoding for references & optional upscale/img2img start.
        let is_single_upscale_canvas =
            layout.upscale && layout.references.is_empty() && layout.init_artifact_id.is_some();
        let total_cond_refs = layout.references.len() + usize::from(is_single_upscale_canvas);
        let prep_refs = prepare_staged_image_references(
            req,
            layout,
            klein_ref_prep_policy(patch_px, vae_cfg.in_channels),
            |_, canvas_dims| {
                if patch_px == FLUX3_PATCH_PX {
                    Ok(prepared_reference_dims(canvas_dims.0, canvas_dims.1, total_cond_refs)?)
                } else {
                    Ok(canvas_dims)
                }
            },
            |rgba, dims, _| klein_standard_ref_rgba(rgba, dims, total_cond_refs, patch_px),
        )
        .await?;
        let mut ref_tensors =
            Vec::with_capacity(prep_refs.vae_inputs.len() + usize::from(is_single_upscale_canvas));
        for ht in prep_refs.vae_inputs {
            ref_tensors.push(encode_flux2_rgb_adaptive(req, ht, VAE_SLOT, &vae_cfg).await?);
        }
        let mut ref_grids = prep_refs.grids;
        let primary_ref_latent = ref_tensors
            .first()
            .zip(ref_grids.first())
            .map(|(t, &(rr, rc))| (t.clone(), rr, rc));

        let mut start_latent: Option<Tensor<'r>> = None;
        if let Some(ref init_id) = layout.init_artifact_id
            && (is_single_upscale_canvas || layout.denoise < 1.0)
        {
            let init_handle = req.staged_image(init_id)?;
            let host_img = req.open_image(&init_handle).await?;
            let canvas_rgba = resize_cover_crop_rgba8(
                &host_img.to_rgba8()?,
                host_img.width() as usize,
                host_img.height() as usize,
                layout.width as usize,
                layout.height as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| AuthorError::InvalidOp {
                op: "flux3_klein::resize_canvas".into(),
                detail: e.to_string(),
            })?;
            let ht = bytes_to_vae_bf16_nchw(
                &canvas_rgba,
                4,
                vae_cfg.in_channels,
                layout.width,
                layout.height,
                "flux3_klein::vae_init",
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
        let has_start_latent = start_latent.is_some();

        // 3. Sampler with precomputed sinusoidal timestep tensor tables (0 B H2D per step).
        let mut sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(layout.steps.max(1), FLUX3_ALPHA)?,
            PredictionKind::Velocity,
        )?;
        if has_start_latent {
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

        let ref_digests = layout.ref_digests(true, true);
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

        // Rectified-flow early-step latent outpaint clamping (`FLUX3_KLEIN_OUTPAINT_BLEND`).
        let (sampler, latent_blend) = if !layout.upscale
            && FLUX3_KLEIN_OUTPAINT_BLEND == OutpaintBlendMode::LatentEarly
            && let Some(rect) = prep_refs.overlap_tok_rect
            && let Some((ref ref0_t, rr, rc)) = primary_ref_latent
            && (rr, rc) == (rows, cols)
        {
            prepare_flow_outpaint_from_device(
                req, sampler, ref0_t, &init_f32, rows, cols, rect, false,
            )
            .await?
        } else {
            (sampler, None)
        };

        (
            0usize,
            has_start_latent,
            init_f32,
            pos_embeds,
            pos_seq,
            neg_pair,
            ref_latents,
            ref_grids,
            latent_blend,
            prep_refs.outpaint_mask,
            prep_refs.edit_source,
            sampler,
        )
    };
    let total_ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r as usize) * (c as usize)).sum();

    // 4. 4D interleaved RoPE tables + zero timestep embedding (deterministic CPU rebuild < 1 ms).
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

    // 5. On-device FP32 denoising strictly through resumable `req.sample_resumable(...)`.
    req.stage(STAGE_DENOISING);
    let sample_outcome = if cfg.flow_map {
        let txt_in = req
            .reusable()
            .compute(&pos_embeds, |ops, pe| flux3_klein_project_text(ops, &cfg, pe))
            .await?;
        let cond = (&t_zero, &txt_in, &cos_pos, &sin_pos, &ref_latents, &latent_blend);
        req.sample_resumable(
            init_f32,
            start_step,
            &sampler,
            &cond,
            |ops, x_f32, st, (tz, ti, cp, sp, rl, lb)| {
                let v = flux3_klein_forward_preprojected(
                    ops, &cfg, ops.cast(x_f32, DType::Bf16)?, ti, st.tensor("t_sin")?, tz, cp, sp,
                    Some(st.tensor("t_target_sin")?), rl, &attention,
                )?;
                apply_flow_outpaint_velocity(ops, v, x_f32, st, lb)
            },
        )
        .await?
    } else {
        let pos_cond = req
            .reusable()
            .compute_many(
                &(&t_zero, &pos_embeds, &cos_pos, &sin_pos, &ref_latents),
                |ops, (tz, pe, cp, sp, rl)| {
                    let ref_in = rl.map(|r| -> Result<_> {
                        Ok((
                            r,
                            ops.slice(cp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                            ops.slice(sp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                        ))
                    }).transpose()?;
                    flux3_klein_conditions_forward(
                        ops, &cfg, tz, pe, ops.slice(cp, 0, img_tokens, pos_seq)?,
                        ops.slice(sp, 0, img_tokens, pos_seq)?, ref_in, &attention,
                    )
                },
            )
            .await?;
        let ref_cached = (pos_cond.len() >= 4).then(|| (pos_cond[2].clone(), pos_cond[3].clone()));
        let pos_core = (
            pos_cond[0].clone(), pos_cond[1].clone(), cos_pos.clone(), sin_pos.clone(),
            ref_cached.clone(),
        );
        let pos_branch = (pos_core, latent_blend.clone());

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
            let neg_branch = (
                (neg_outs[0].clone(), neg_outs[1].clone(), cn.clone(), sn.clone(), ref_cached),
                latent_blend.clone(),
            );
            let guided =
                Guided::new(pos_branch, neg_branch, Guidance::Cfg { scale: layout.guidance_scale });
            req.sample_resumable(init_f32, start_step, &sampler, &guided, |ops, x_f32, st, br| {
                let preds = flux3_klein_cached_step_pair(
                    ops, &cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?,
                    Branches { cond: br.cond.0, uncond: br.uncond.0 }, &attention,
                )?;
                apply_flow_outpaint_preds(ops, preds, x_f32, st, br.cond.1)
            })
            .await?
        } else {
            req.sample_resumable(
                init_f32,
                start_step,
                &sampler,
                &pos_branch,
                |ops, x_f32, st, ((ph, pm, cp, sp, rc), lb)| {
                    let v = flux3_klein_cached_step_forward(
                        ops, &cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, ph, pm, cp,
                        sp, rc, None, &attention,
                    )?;
                    apply_flow_outpaint_velocity(ops, v, x_f32, st, lb)
                },
            )
            .await?
        }
    };
    let final_latent = match sample_outcome {
        SampleOutcome::Completed(t) => t,
        SampleOutcome::Paused {
            state_tensors,
            next_step,
            total_steps,
        } => {
            let cur_lat_t = state_tensors.into_iter().next().ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "flux3_klein::pause".into(),
                    detail: "paused sampler returned empty state_tensors".into(),
                }
            })?;
            let latent_ht = req.readback(&cur_lat_t).await?;
            let pos_ht = req.readback(&pos_embeds).await?;
            let neg_ht = match neg_pair.as_ref() {
                Some((nt, _)) => Some(req.readback(nt).await?),
                None => None,
            };
            let ref_ht = match ref_latents.as_ref() {
                Some(rt) => Some(req.readback(rt).await?),
                None => None,
            };
            let blend_ht = match latent_blend.as_ref() {
                Some((z0, eps0, kw)) => Some((
                    req.readback(z0).await?,
                    req.readback(eps0).await?,
                    req.readback(kw).await?,
                )),
                None => None,
            };
            let bytes = pack_klein_step_checkpoint(
                next_step,
                total_steps,
                layout.seed,
                rows,
                cols,
                pos_seq,
                neg_pair.as_ref().map(|(_, s)| *s),
                &ref_grids,
                has_start_latent,
                &latent_ht,
                &pos_ht,
                neg_ht.as_ref(),
                ref_ht.as_ref(),
                blend_ht.as_ref(),
                outpaint_mask.as_deref(),
                raw_edit_source.as_ref(),
            )?;
            req.finish_paused(&bytes, next_step, total_steps)?;
            return Err(AuthorError::InvalidOp {
                op: "flux3_klein::pause".into(),
                detail: "finish_paused unexpectedly returned Ok".into(),
            });
        }
    };
    req.tap("latent.final", &final_latent)?;

    // 6. Unified `AutoencoderKLFlux2` decode + optional masked edit preservation / crop + WebP encode.
    req.stage(STAGE_DECODING);
    let rgb_dev = decode_flux2_tokens_adaptive(
        req, &final_latent, rows as usize, cols as usize, VAE_SLOT, &vae_cfg,
    )
    .await?;
    let rgb_host = req.readback(&rgb_dev).await?;
    let rgba_full = decoded_host_tensor_to_rgba8(
        &rgb_host, vae_cfg.out_channels, layout.width, layout.height, "flux3_klein::decode",
    )?;
    let rgba_full = if layout.upscale {
        rgba_full
    } else {
        preserve_outpaint_rgba8(
            rgba_full, layout.width, layout.height, outpaint_mask.as_deref(),
            raw_edit_source.as_ref(), "flux3_klein::edit_preserve",
        )?
    };
    req.set_output_meta("steps", serde_json::json!(layout.steps));
    req.set_output_meta("guidance", serde_json::json!(layout.guidance_scale));
    finish_rgba8_webp_output(
        req, rgba_full, layout.width, layout.height, layout.single_ref_crop_box,
    )
    .await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage` (0 Raw JSON!)
// ============================================================================

struct KleinPlanInput {
    common: ImageDitRequestInput,
    boxes: BTreeMap<String, Vec<f64>>,
    regions: Vec<Flux3Region>,
}

impl KleinPlanInput {
    fn build(
        mut common: ImageDitRequestInput,
        prompt_drafting: bool,
        boxes: &BTreeMap<String, Vec<f64>>,
        regions: Option<&[serde_json::Value]>,
    ) -> strassen_model::Result<Self> {
        common.prompt_drafting = Some(prompt_drafting);
        let regions = regions.map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
        Ok(Self { common, boxes: boxes.clone(), regions })
    }

    fn from_generate(i: &GenerateInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, false, i.edit_frame.as_ref().map(CatalogEditFrame::to_rect));
        (c.steps, c.guidance, c.negative_prompt) = (i.steps, i.guidance, i.negative_prompt.clone());
        Self::build(c, i.prompt_drafting, &i.boxes, i.regions.as_deref())
    }
    fn from_turbo(i: &GenerateTurboInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, true, i.edit_frame.as_ref().map(CatalogEditFrame::to_rect));
        c.steps = i.steps;
        Self::build(c, i.prompt_drafting, &i.boxes, i.regions.as_deref())
    }
    fn from_image(i: &ImageInput) -> strassen_model::Result<Self> {
        let c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels as f64), i.seed, i.turbo, i.edit_frame.as_ref().map(CatalogEditFrame::to_rect));
        Self::build(c, i.prompt_drafting, &i.boxes, i.regions.as_deref())
    }
    fn from_upscale(i: &UpscaleInput) -> Self {
        Self {
            common: ImageDitRequestInput {
                megapixels: Some(i.megapixels as f64), seed: i.seed, prompt_drafting: Some(true),
                init_image: Some(i.image.clone()), turbo: true, upscale: true,
                denoise: Some(i.denoise), ..Default::default()
            },
            boxes: BTreeMap::new(), regions: Vec::new(),
        }
    }
}

fn build_klein_layout(
    mut spec: KleinPlanInput,
    dim_overrides: (Option<u32>, Option<u32>),
    meta: &PrepareMeta,
    is_staged: bool,
) -> strassen_model::Result<(KleinResolvedLayout, ImageDitPrepareSummary)> {
    let has_edit = order_edit_reference(&mut spec.common.prompt, true)?.is_some();
    if spec.common.prompt.references.len() > FLUX3_MAX_REFERENCES {
        return Err(ModelError::InvalidInput(format!(
            "FLUX.3 Klein supports at most {FLUX3_MAX_REFERENCES} reference images (got {})",
            spec.common.prompt.references.len()
        )));
    }
    let (ref_names, ref_media): (Vec<_>, Vec<_>) =
        std::mem::take(&mut spec.common.prompt.references).into_iter().map(|r| (r.name, r.media)).unzip();
    let mut boxes_vec: Vec<Option<[f64; 4]>> = vec![None; ref_media.len()];
    for (k, raw_coords) in spec.boxes {
        let norm_box = parse_flux3_normalized_box_slice(&raw_coords, &format!("boxes.{k}")).map_err(ModelError::InvalidInput)?;
        let idx = ref_names.iter().position(|n| !n.is_empty() && n == &k)
            .or_else(|| k.strip_prefix("ref_image_").and_then(|s| s.parse::<usize>().ok()).filter(|&i| i < ref_media.len()))
            .or_else(|| k.strip_prefix("image_").and_then(|s| s.parse::<usize>().ok()).and_then(|n| n.checked_sub(1)).filter(|&i| i < ref_media.len()))
            .ok_or_else(|| ModelError::InvalidInput(format!("FLUX.3 Klein `boxes` key {k:?} does not match any reference image")))?;
        boxes_vec[idx] = Some(norm_box);
    }

    let denoise = denoise_strength(spec.common.denoise)?
        .unwrap_or(if spec.common.upscale { FLUX3_UPSCALE_DEFAULT_DENOISE } else { 1.0 });
    let has_placed_refs = boxes_vec.iter().any(Option::is_some);
    let has_edit_target = !spec.common.upscale && has_edit && !ref_media.is_empty();
    let effective_prompt = resolve_flux3_effective_prompt(
        &spec.common.prompt.text, &boxes_vec, !ref_media.is_empty(), &spec.regions,
    );
    let is_single_upscale_canvas = spec.common.upscale && ref_media.is_empty() && spec.common.init_image.is_some();
    let total_cond_refs = ref_media.len() + usize::from(is_single_upscale_canvas);

    let mut planned = plan_image_dit_geometry(
        ImageDitGeometryPolicy {
            model_name: "FLUX.3 Klein", ref_id_prefix: "klein_ref", init_id_prefix: "klein_init",
            canvas: FLUX3_CANVAS, block_inheritance: has_placed_refs,
            inherits_target: spec.common.upscale || has_edit_target || spec.common.init_image.is_some(),
            has_edit_target, fallback_ref_dims: None,
        },
        &spec.common, &ref_media, dim_overrides, is_staged,
        |idx, sw, sh, ew, eh, ef| {
            let (rw, rh) = if active_primary_edit_frame(idx, spec.common.upscale, has_edit_target, ef, (sw, sh), (ew, eh)).is_some() {
                (ew, eh)
            } else { (sw, sh) };
            prepared_reference_dims(rw, rh, total_cond_refs).map_err(|e| ModelError::InvalidInput(e.to_string()))
        },
    )?;
    if is_single_upscale_canvas {
        planned.total_ref_tokens = planned.total_ref_tokens.saturating_add(FLUX3_CANVAS.token_count(planned.width, planned.height));
    }

    let single_ref_crop_box = if planned.references.len() == 1
        && spec.common.init_image.is_none() && has_edit_target && !planned.explicit_dimensions
        && !has_placed_refs && !spec.common.upscale && spec.common.megapixels.is_none()
        && planned.edit_frame.is_none()
        && let Some((rw, rh)) = planned.first_media_dims
    {
        let ((fw, fh), (cw, ch)) = reference_canvas(rw.max(1), rh.max(1)).map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        (planned.width == cw && planned.height == ch && (fw != cw || fh != ch)).then(|| ((cw - fw) / 2, (ch - fh) / 2, fw, fh))
    } else { None };

    let edit_preserve = !spec.common.upscale && planned.edit_frame.is_some_and(|ef| ef.has_outpaint());
    let steps = bounded_steps(spec.common.steps, default_steps(&meta.variant_name, spec.common.turbo), FLUX3_BASE_MAX_STEPS as i64)?;
    let guidance_scale = image_guidance(spec.common.guidance, default_guidance(&meta.variant_name, spec.common.turbo))?;
    let upscale_denoise = spec.common.upscale.then_some(denoise);
    Ok(planned.finish(spec.common, ImageDitPlanExtras {
        effective_prompt, steps, guidance_scale: Some(guidance_scale), denoise, upscale_denoise,
        text_tokens: DEFAULT_TEXT_TOKEN_BUDGET, edit_preserve, single_ref_crop_box,
    }))
}

fn finalize_klein_hints(
    spec: KleinPlanInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let (layout, summary) =
        build_klein_layout(spec, (ctx.overrides.width, ctx.overrides.height), ctx.meta, ctx.is_staged)?;
    Ok(EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout))
}

fn flux2_vae_mount() -> CustomSlotMountFn {
    Arc::new(|_engine, store, weights, slot_configs, _resources| {
        let ckpt = weights
            .checkpoint(VAE_SLOT)
            .or_else(|| weights.checkpoint_by_leaf(VAE_SLOT))
            .or_else(|| weights.checkpoint("transformer"))
            .or_else(|| weights.checkpoint_by_leaf("transformer"))
            .or_else(|| weights.checkpoint(DIT_SLOT))
            .or_else(|| weights.checkpoint_by_leaf(DIT_SLOT))
            .ok_or_else(|| ModelError::Weights(format!("missing required VAE checkpoint slot `{VAE_SLOT}`")))?;
        let comp_name = if ckpt.header().component(VAE_SLOT).is_some() {
            VAE_SLOT
        } else {
            weights
                .component_name(VAE_SLOT)
                .filter(|c| ckpt.header().component(c).is_some())
                .unwrap_or(VAE_SLOT)
        };
        let vae_cfg = mount_autoencoder_kl_slot(store, VAE_SLOT, Arc::clone(ckpt), comp_name)
            .map_err(|e| ModelError::Weights(format!("mount AutoencoderKLFlux2 slot `{VAE_SLOT}`: {e}")))?;
        let vae_cfg_json = serde_json::to_value(&vae_cfg)
            .map_err(|e| ModelError::Weights(format!("serialize VAE config: {e}")))?;
        slot_configs.insert(VAE_SLOT.into(), vae_cfg_json);
        Ok(())
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering FLUX.3 Klein's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &FLUX3_KLEIN_SPEC,
        BoundaryWirePolicy::image_dit_single(),
        flux2_vae_mount(),
        Flux3KleinConfig::from_component,
        Some(FLUX3_TEXT_MAX_LAYER),
        Some((|| flux3_klein_text_encode_request("", Some(Flux3KleinConfig::distilled().joint_attention_dim))) as fn() -> TextEncodeRequest),
        false,
    )
    .with_entrypoint(&GENERATE_REGISTRATION, |i: &GenerateInput, ctx| finalize_klein_hints(KleinPlanInput::from_generate(i)?, ctx))
    .with_entrypoint(&GENERATE_TURBO_REGISTRATION, |i: &GenerateTurboInput, ctx| finalize_klein_hints(KleinPlanInput::from_turbo(i)?, ctx))
    .with_entrypoint(&IMAGE_REGISTRATION, |i: &ImageInput, ctx| finalize_klein_hints(KleinPlanInput::from_image(i)?, ctx))
    .with_entrypoint(&UPSCALE_REGISTRATION, |i: &UpscaleInput, ctx| finalize_klein_hints(KleinPlanInput::from_upscale(i), ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::{MediaKind, SchemaError, StagedInputs};
    use serde_json::json;
    use strassen_media::edit_frame::EditFrame;
    use strassen_model::diffusion::{PreparedImageRefRgba, prepare_image_reference_rgba};

    use crate::config::{FLUX3_BASE_DEFAULT_STEPS, FLUX3_TURBO_DEFAULT_STEPS};
    use crate::layout::resolve_flux3_klein_size;
    use crate::model::derive_manifest_from_author_forward;

    fn prepare_klein_reference_rgba(
        rgba: &[u8],
        src_dims: (u32, u32),
        idx: usize,
        layout: &KleinResolvedLayout,
        edit_frame: Option<EditFrame>,
        total_cond_refs: usize,
        patch_px: u32,
    ) -> Result<PreparedImageRefRgba> {
        prepare_image_reference_rgba(
            rgba,
            src_dims,
            idx,
            layout,
            edit_frame,
            klein_ref_prep_policy(patch_px, 4),
            |canvas_dims| {
                if patch_px == FLUX3_PATCH_PX {
                    Ok(prepared_reference_dims(canvas_dims.0, canvas_dims.1, total_cond_refs)?)
                } else {
                    Ok(canvas_dims)
                }
            },
            |buf, dims| klein_standard_ref_rgba(buf, dims, total_cond_refs, patch_px),
        )
    }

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

    #[test]
    fn edit_frame_accepted_under_strict_wire_policy_and_rejects_invalid_frames() {
        let pkg = package();
        let meta = PrepareMeta::default();
        let outpaint = json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0});
        let crop = json!({"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5});

        for (ep, reg) in [
            ("generate", &GENERATE_REGISTRATION),
            ("generate_turbo", &GENERATE_TURBO_REGISTRATION),
            ("image", &IMAGE_REGISTRATION),
        ] {
            // Strict wire policy accepts valid `edit_frame` directly through the catalog schema.
            let strict_state = strassen_model::decode_boundary_request(
                &FLUX3_KLEIN_SPEC,
                reg,
                BoundaryWirePolicy::strict(),
                json!({"prompt": "extend sky", "edit_frame": &outpaint}),
                &meta,
            )
            .unwrap_or_else(|e| panic!("{ep} must accept valid edit_frame under strict policy: {e}"));
            assert_eq!(strict_state.canonical_entrypoint, ep);

            // Outpaint sets `edit_preserve` feature; pure crop and omitted `edit_frame` do not.
            let outpaint_hints = pkg
                .prepare_invocation(ep, json!({"prompt": "extend sky", "edit_frame": &outpaint}), &meta, None)
                .unwrap();
            assert_eq!(outpaint_hints.features.get("edit_preserve"), Some(&json!(true)));
            let outpaint_layout = outpaint_hints.prepared_state::<KleinResolvedLayout>().unwrap();
            assert_eq!(outpaint_layout.edit_frame, Some([-0.5, 0.0, 2.0, 1.0]));

            let crop_hints = pkg
                .prepare_invocation(ep, json!({"prompt": "tight crop", "edit_frame": &crop}), &meta, None)
                .unwrap();
            assert!(crop_hints.features.get("edit_preserve").is_none());
            let crop_layout = crop_hints.prepared_state::<KleinResolvedLayout>().unwrap();
            assert_eq!(crop_layout.edit_frame, Some([0.25, 0.25, 0.5, 0.5]));

            // Invalid frames (non-overlapping, non-positive width/height, >8x span) fail cleanly.
            for bad_frame in [
                json!({"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}),
                json!({"x": 0.0, "y": 0.0, "w": 0.0, "h": 1.0}),
                json!({"x": 0.0, "y": 0.0, "w": -0.5, "h": 1.0}),
                json!({"x": 0.0, "y": 0.0, "w": 1.0, "h": 0.0}),
                json!({"x": -4.0, "y": 0.0, "w": 9.0, "h": 1.0}),
            ] {
                let err = pkg
                    .prepare_invocation(
                        ep,
                        json!({"prompt": "bad frame", "edit_frame": &bad_frame}),
                        &meta,
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, ModelError::InvalidInput(_)),
                    "{ep} expected InvalidInput for {bad_frame}, got: {err:?}"
                );
            }
        }

        // `upscale` does not declare `edit_frame` and must reject it under strict policy.
        assert!(
            strassen_model::decode_boundary_request(
                &FLUX3_KLEIN_SPEC,
                &UPSCALE_REGISTRATION,
                BoundaryWirePolicy::strict(),
                json!({"image": "img0", "edit_frame": &outpaint}),
                &meta,
            )
            .is_err()
        );
    }

    #[test]
    fn edit_frame_crop_and_outpaint_resolve_canvas_dimensions_and_prepare_reference() {
        let pkg = package();
        let meta = PrepareMeta::default();

        let make_staged = |entries: &[(&str, u32, u32)]| -> StagedInputs {
            let mut staged = StagedInputs::default();
            for (idx, &(id, w, h)) in entries.iter().enumerate() {
                let mut item = cozy_plugin_spec::ResolvedStagedMedia::from_path(
                    id,
                    MediaKind::Image,
                    std::path::PathBuf::from(format!("/virtual/{id}.png")),
                );
                item.width = Some(w);
                item.height = Some(h);
                item.sha256 = Some(format!("{:064x}", idx + 1));
                staged.insert(item);
            }
            staged
        };

        // 1. Outpaint `edit_frame` inherits 2:1 framed aspect ratio and sets `edit_preserve`.
        let staged_single = make_staged(&[("img0", 1024, 1024)]);
        let outpaint_hints = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": "extend horizon",
                        "references": [{"key": "ref0", "type": "image", "file": "img0", "role": "edit"}]
                    },
                    "megapixels": 1,
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
                }),
                &meta,
                Some(&staged_single),
            )
            .unwrap();
        let expected_wide = resolve_flux3_klein_size(2048, 1024, 1.0).unwrap();
        let out_layout = outpaint_hints.prepared_state::<KleinResolvedLayout>().unwrap();
        assert_eq!((out_layout.width, out_layout.height), expected_wide);
        assert!(out_layout.has_edit_target);
        assert!(out_layout.single_ref_crop_box.is_none());
        assert_eq!(outpaint_hints.features.get("edit_preserve"), Some(&json!(true)));
        assert_eq!(
            (out_layout.references[0].prep_width, out_layout.references[0].prep_height),
            expected_wide
        );
        let expected_wide_tokens =
            (expected_wide.0 / FLUX3_PATCH_PX) * (expected_wide.1 / FLUX3_PATCH_PX);
        assert_eq!(outpaint_hints.geometry.as_ref().unwrap().reference_tokens, expected_wide_tokens);

        // 2. Pure crop `edit_frame` inherits 1:2 portrait aspect ratio without `edit_preserve`.
        let crop_hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": {
                        "text": "focus center",
                        "references": [{"key": "ref0", "type": "image", "file": "img0", "role": "edit"}]
                    },
                    "megapixels": 1.0,
                    "edit_frame": {"x": 0.25, "y": 0.0, "w": 0.5, "h": 1.0}
                }),
                &meta,
                Some(&staged_single),
            )
            .unwrap();
        let expected_tall = resolve_flux3_klein_size(512, 1024, 1.0).unwrap();
        let crop_layout = crop_hints.prepared_state::<KleinResolvedLayout>().unwrap();
        assert_eq!((crop_layout.width, crop_layout.height), expected_tall);
        assert!(crop_hints.features.get("edit_preserve").is_none());
        assert_eq!(
            (crop_layout.references[0].prep_width, crop_layout.references[0].prep_height),
            expected_tall
        );

        // 3. Multi-ref with primary outpaint keeps admission ref tokens aligned with multi-ref cap.
        let staged_multi = make_staged(&[("img0", 1024, 1024), ("img1", 1024, 1024)]);
        let multi_hints = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": "extend with style",
                        "references": [
                            {"key": "ref0", "type": "image", "file": "img0", "role": "edit"},
                            {"key": "ref1", "type": "image", "file": "img1", "role": "reference"}
                        ]
                    },
                    "megapixels": 4,
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
                }),
                &meta,
                Some(&staged_multi),
            )
            .unwrap();
        let multi_layout = multi_hints.prepared_state::<KleinResolvedLayout>().unwrap();
        let expected_4mp_wide = resolve_flux3_klein_size(2048, 1024, 4.0).unwrap();
        assert_eq!((multi_layout.width, multi_layout.height), expected_4mp_wide);
        let expected_multi_prep =
            prepared_reference_dims(expected_4mp_wide.0, expected_4mp_wide.1, 2).unwrap();
        assert_eq!(
            (multi_layout.references[0].prep_width, multi_layout.references[0].prep_height),
            expected_multi_prep
        );

        // 4. Pixel-level verification of `prepare_klein_reference_rgba` for pure crop and outpaint.
        let (sw, sh) = (64u32, 64u32);
        let mut striped = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let off = ((y * sw + x) * 4) as usize;
                let rgba = if x < 16 {
                    [240u8, 20, 20, 255]
                } else if x < 48 {
                    [20u8, 220, 20, 255]
                } else {
                    [20u8, 20, 240, 255]
                };
                striped[off..off + 4].copy_from_slice(&rgba);
            }
        }

        let mut test_layout = (*out_layout).clone();
        test_layout.width = 128;
        test_layout.height = 64;
        test_layout.rows = 4;
        test_layout.cols = 8;
        let ef_outpaint = EditFrame { x: -0.5, y: 0.0, w: 2.0, h: 1.0 };
        let prep_out = prepare_klein_reference_rgba(
            &striped, (sw, sh), 0, &test_layout, Some(ef_outpaint), 1, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert_eq!((prep_out.width, prep_out.height), (128, 64));
        let mask = prep_out.outpaint_mask.as_ref().expect("outpaint mask");
        assert_eq!(mask.len(), 128 * 64);
        assert_eq!(mask[32 * 128 + 4], 255, "left outpaint margin must be 255");
        assert_eq!(mask[32 * 128 + 123], 255, "right outpaint margin must be 255");
        assert_eq!(mask[32 * 128 + 64], 0, "center source overlap must be 0");
        // Under `cl-1463`, single-ref 1x FLUX.3 Klein outpaint uses rectified-flow `LatentEarly`
        // (`overlap_tok_rect`) instead of pixel paste (`edit_source`), eliminating studio-backdrop
        // paste halos; multi-ref downscaled outpaint falls back to masked `edit_preserve`.
        assert_eq!(prep_out.overlap_tok_rect, Some((2, 0, 4, 4)));
        assert!(prep_out.edit_source.is_none(), "single-ref LatentEarly must not double-apply edit_preserve");
        let mut multi_fallback_layout = (*out_layout).clone();
        multi_fallback_layout.width = 2048;
        multi_fallback_layout.height = 1024;
        multi_fallback_layout.rows = 64;
        multi_fallback_layout.cols = 128;
        let big_src = [120u8, 120, 120, 255].repeat(1024 * 1024);
        let prep_multi_fallback = prepare_klein_reference_rgba(
            &big_src, (1024, 1024), 0, &multi_fallback_layout, Some(ef_outpaint), 2, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert_ne!((prep_multi_fallback.width, prep_multi_fallback.height), (2048, 1024));
        assert!(prep_multi_fallback.edit_source.is_some(), "multi-ref 1x downscaled outpaint must fall back to edit_preserve");
        let center_px = &prep_out.rgba[(32 * 128 + 64) * 4..(32 * 128 + 64) * 4 + 4];
        assert!(center_px[1] > 200 && center_px[0] < 40 && center_px[2] < 40 && center_px[3] == 255, "center overlap should stay opaque green: {center_px:?}");

        test_layout.width = 64;
        test_layout.height = 128;
        test_layout.rows = 8;
        test_layout.cols = 4;
        let ef_crop = EditFrame { x: 0.25, y: 0.0, w: 0.5, h: 1.0 };
        let prep_crop = prepare_klein_reference_rgba(
            &striped, (sw, sh), 0, &test_layout, Some(ef_crop), 1, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert_eq!((prep_crop.width, prep_crop.height), (64, 128));
        assert!(prep_crop.outpaint_mask.is_none());
        assert!(prep_crop.edit_source.is_none());
        let crop_px = &prep_crop.rgba[(64 * 64 + 32) * 4..(64 * 64 + 32) * 4 + 4];
        assert!(crop_px[1] > 200 && crop_px[0] < 40 && crop_px[2] < 40 && crop_px[3] == 255, "cropped center band should be opaque green: {crop_px:?}");

        // 5. Transparent RGBA `HostImage` preserves alpha through RGBA reference prep, composites
        //    over white at a 3-channel VAE boundary (no dark/green halos), and passes raw alpha
        //    through at a 4-channel `AlphaVAE` boundary.
        let mut rgba_in = Vec::with_capacity((sw * sh * 4) as usize);
        for _y in 0..sh {
            for x in 0..sw {
                if x < 32 {
                    rgba_in.extend_from_slice(&[240, 20, 20, 255]);
                } else {
                    rgba_in.extend_from_slice(&[0, 255, 0, 0]);
                }
            }
        }
        let host_rgba = HostImage::from_rgba8(sw, sh, rgba_in).unwrap();
        let rgba_raw = host_rgba.to_rgba8().unwrap();
        let prep_alpha = prepare_klein_reference_rgba(
            &rgba_raw, (sw, sh), 0, &test_layout, None, 1, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert_eq!(prep_alpha.rgba.len(), (prep_alpha.width * prep_alpha.height * 4) as usize);
        let left_px = &prep_alpha.rgba[(((prep_alpha.height / 2) * prep_alpha.width + 4) * 4) as usize..][..4];
        let right_px = &prep_alpha.rgba[(((prep_alpha.height / 2) * prep_alpha.width + prep_alpha.width - 4) * 4) as usize..][..4];
        assert!(left_px[0] > 220 && left_px[1] < 40 && left_px[2] < 40 && left_px[3] == 255, "opaque red subject drifted: {left_px:?}");
        assert_eq!(right_px[3], 0, "transparent bg must retain alpha=0 in RGBA prep: {right_px:?}");
        let ht_3ch = bytes_to_vae_bf16_nchw(
            &prep_alpha.rgba, 4, 3, prep_alpha.width, prep_alpha.height, "test::3ch",
        )
        .unwrap();
        assert_eq!(ht_3ch.shape(), &[1, 3, prep_alpha.height as usize, prep_alpha.width as usize]);
        let dec_3ch = decoded_host_tensor_to_rgba8(&ht_3ch, 3, prep_alpha.width, prep_alpha.height, "test::3ch_dec").unwrap();
        let right_3ch = &dec_3ch[(((prep_alpha.height / 2) * prep_alpha.width + prep_alpha.width - 4) * 4) as usize..][..4];
        assert!(right_3ch[0] > 245 && right_3ch[1] > 245 && right_3ch[2] > 245 && right_3ch[3] == 255, "3-ch VAE boundary must white-composite transparent bg: {right_3ch:?}");
        let ht_4ch = bytes_to_vae_bf16_nchw(
            &prep_alpha.rgba, 4, 4, prep_alpha.width, prep_alpha.height, "test::4ch",
        )
        .unwrap();
        assert_eq!(ht_4ch.shape(), &[1, 4, prep_alpha.height as usize, prep_alpha.width as usize]);
        let dec_4ch = decoded_host_tensor_to_rgba8(&ht_4ch, 4, prep_alpha.width, prep_alpha.height, "test::4ch_dec").unwrap();
        let right_4ch = &dec_4ch[(((prep_alpha.height / 2) * prep_alpha.width + prep_alpha.width - 4) * 4) as usize..][..4];
        assert_eq!(right_4ch[3], 0, "4-ch AlphaVAE boundary must preserve alpha=0: {right_4ch:?}");
    }

    #[test]
    fn flux2_adaptive_vae_cpu_roundtrip_supports_3ch_and_4ch_alphavae() {
        use strassen::author::CheckpointWeightStore;
        use strassen_model::{HostAuthorSession, LocalRunHarness};

        fn build_synthetic_flux2_vae(
            channels: usize,
            conv_out_bias: &[f32],
        ) -> (AutoencoderKlConfig, Arc<CheckpointWeightStore>) {
            let cfg = AutoencoderKlConfig {
                in_channels: channels, latent_channels: 4, out_channels: channels,
                block_out_channels: vec![4, 4], decoder_block_out_channels: None,
                layers_per_block: 1, norm_num_groups: 4, ..AutoencoderKlConfig::flux2()
            };
            let store = Arc::new(CheckpointWeightStore::new());
            let conv3 = |key: &str, oc: usize, ic: usize, val: f32, all_ic: bool| {
                let mut w = vec![0.0_f32; oc * ic * 9];
                for o in 0..oc {
                    for i in 0..ic {
                        if all_ic || o == i {
                            w[((o * ic + i) * 3 + 1) * 3 + 1] = val * (1.0 + (o as f32) * 0.2);
                        }
                    }
                }
                store.insert_bf16(VAE_SLOT, format!("{key}.weight"), [oc, ic, 3, 3], &w).unwrap();
                store.insert_bf16(VAE_SLOT, format!("{key}.bias"), [oc], &vec![0.0_f32; oc]).unwrap();
            };
            let eye = |c: usize, s: f32| -> Vec<f32> {
                let mut w = vec![0.0_f32; c * c];
                for i in 0..c { w[i * c + i] = s; }
                w
            };
            let norm = |key: &str, c: usize| {
                store.insert_bf16(VAE_SLOT, format!("{key}.weight"), [c], &vec![1.0_f32; c]).unwrap();
                store.insert_bf16(VAE_SLOT, format!("{key}.bias"), [c], &vec![0.0_f32; c]).unwrap();
            };
            let resnet = |pfx: &str| {
                norm(&format!("{pfx}.norm1"), 4);
                conv3(&format!("{pfx}.conv1"), 4, 4, 0.2, false);
                norm(&format!("{pfx}.norm2"), 4);
                conv3(&format!("{pfx}.conv2"), 4, 4, 0.2, false);
            };
            let mid = |pfx: &str| {
                resnet(&format!("{pfx}.resnets.0"));
                norm(&format!("{pfx}.attentions.0.group_norm"), 4);
                let attn_w = eye(4, 0.1);
                for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                    store.insert_bf16(VAE_SLOT, format!("{pfx}.attentions.0.{leaf}.weight"), [4, 4], &attn_w).unwrap();
                    store.insert_bf16(VAE_SLOT, format!("{pfx}.attentions.0.{leaf}.bias"), [4], &[0.0_f32; 4]).unwrap();
                }
                resnet(&format!("{pfx}.resnets.1"));
            };

            conv3("encoder.conv_in", 4, channels, 0.25, true);
            resnet("encoder.down_blocks.0.resnets.0");
            conv3("encoder.down_blocks.0.downsamplers.0.conv", 4, 4, 0.5, false);
            resnet("encoder.down_blocks.1.resnets.0");
            mid("encoder.mid_block");
            norm("encoder.conv_norm_out", 4);
            conv3("encoder.conv_out", 8, 4, 0.5, false);
            store.insert_bf16(VAE_SLOT, "quant_conv.weight", [8, 8, 1, 1], &eye(8, 1.0)).unwrap();
            store.insert_bf16(VAE_SLOT, "quant_conv.bias", [8], &[0.0_f32; 8]).unwrap();
            store.insert_bf16(VAE_SLOT, "post_quant_conv.weight", [4, 4, 1, 1], &eye(4, 1.0)).unwrap();
            store.insert_bf16(VAE_SLOT, "post_quant_conv.bias", [4], &[0.0_f32; 4]).unwrap();
            conv3("decoder.conv_in", 4, 4, 0.5, false);
            mid("decoder.mid_block");
            for pfx in [
                "decoder.up_blocks.0.resnets.0", "decoder.up_blocks.0.resnets.1",
                "decoder.up_blocks.1.resnets.0", "decoder.up_blocks.1.resnets.1",
            ] { resnet(pfx); }
            conv3("decoder.up_blocks.0.upsamplers.0.conv", 4, 4, 0.5, false);
            norm("decoder.conv_norm_out", 4);
            store.insert_bf16(VAE_SLOT, "decoder.conv_out.weight", [channels, 4, 3, 3], &vec![0.0_f32; channels * 4 * 9]).unwrap();
            store.insert_bf16(VAE_SLOT, "decoder.conv_out.bias", [channels], conv_out_bias).unwrap();
            let packed = cfg.packed_latent_channels();
            for pfx in ["bn", "bn.inv"] {
                store.insert_f32(VAE_SLOT, format!("{pfx}.weight"), [packed], &vec![1.0_f32; packed]).unwrap();
                store.insert_f32(VAE_SLOT, format!("{pfx}.bias"), [packed], &vec![0.0_f32; packed]).unwrap();
                store.insert_f32(VAE_SLOT, format!("{pfx}.running_mean"), [packed], &vec![0.0_f32; packed]).unwrap();
                store.insert_f32(VAE_SLOT, format!("{pfx}.running_var"), [packed], &vec![1.0_f32; packed]).unwrap();
            }
            (cfg, store)
        }

        let run_pair = |channels: usize, bias: &[f32], img_a: Vec<u8>, img_b: Vec<u8>| {
            let (cfg, store) = build_synthetic_flux2_vae(channels, bias);
            let out_c = cfg.out_channels;
            let mut harness = LocalRunHarness::new();
            let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store)
                .unwrap()
                .with_slot_config(VAE_SLOT, &cfg)
                .unwrap();
            let (ta, tb, dec_host) = {
                let mut ctx = harness.ctx().unwrap();
                host.run_request(&mut ctx, 1, move |req| {
                    Box::pin(async move {
                        let ht_a = bytes_to_vae_bf16_nchw(&img_a, 4, cfg.in_channels, 8, 8, "test::enc_a")?;
                        let ht_b = bytes_to_vae_bf16_nchw(&img_b, 4, cfg.in_channels, 8, 8, "test::enc_b")?;
                        assert_eq!(ht_a.shape(), &[1, channels, 8, 8]);
                        let t_a = encode_flux2_rgb_adaptive(req, ht_a, VAE_SLOT, &cfg).await?;
                        let t_b = encode_flux2_rgb_adaptive(req, ht_b, VAE_SLOT, &cfg).await?;
                        assert_eq!(t_a.shape(), &[4, 16]);
                        let dec = decode_flux2_tokens_adaptive(req, &t_a, 2, 2, VAE_SLOT, &cfg).await?;
                        let va = req.readback(&t_a).await?.to_f32()?;
                        let vb = req.readback(&t_b).await?.to_f32()?;
                        let dh = req.readback(&dec).await?;
                        Ok((va, vb, dh))
                    })
                })
                .unwrap()
            };
            assert_eq!(dec_host.shape(), &[1, out_c, 8, 8]);
            let rgba = decoded_host_tensor_to_rgba8(&dec_host, out_c, 8, 8, "test::dec").unwrap();
            (ta, tb, rgba)
        };

        // 1. 3-channel VAE: transparent garbage-green RGBA white-composites identically to opaque
        //    white on encode, and decodes to uniform RGBA8 with opaque A=255.
        let (toks_tr, toks_wh, dec3) = run_pair(
            3, &[0.5, -0.5, 0.0],
            [0u8, 255, 0, 0].repeat(8 * 8),
            [255u8, 255, 255, 255].repeat(8 * 8),
        );
        assert_eq!(toks_tr, toks_wh, "3-ch VAE must white-composite transparent pixels identically to opaque white");
        assert!(dec3.len() == 8 * 8 * 4 && dec3.chunks_exact(4).all(|px| px == [191, 64, 128, 255]));

        // 2. 4-channel AlphaVAE: encodes [1, 4, H, W] natively (alpha alters encoded tokens),
        //    decodes native 4-ch RGBA with A=64, and `preserve_outpaint_rgba8` keeps A=64 intact.
        let rgba_half_alpha: Vec<u8> = (0..8)
            .flat_map(|_| (0..8).flat_map(|x| [240u8, 20, 20, if x < 4 { 255 } else { 0 }]))
            .collect();
        let (toks_a, toks_o, dec4) = run_pair(
            4, &[1.0, -1.0, 0.0, -0.5],
            rgba_half_alpha.clone(),
            [240u8, 20, 20, 255].repeat(8 * 8),
        );
        assert_ne!(toks_a, toks_o, "4-ch AlphaVAE must encode alpha channel into latents");
        assert!(dec4.len() == 8 * 8 * 4 && dec4.chunks_exact(4).all(|px| px == [255, 0, 128, 64]));
        let edit_src = SourceImage::rgba8(8, 8, rgba_half_alpha).unwrap();
        let preserved = preserve_outpaint_rgba8(
            dec4, 8, 8, Some(&vec![0u8; 8 * 8]), Some(&edit_src), "flux3_klein::edit_preserve",
        )
        .unwrap();
        assert!(preserved.chunks_exact(4).all(|px| px == [255, 0, 128, 64]));
    }

    #[test]
    fn flux3_klein_taps_match_hf_hidden_states_4_to_32_step_4() {
        let klein = flux3_klein_taps();
        assert_eq!(klein.pack, LayerPack::Concat);
        assert_eq!(
            klein.ordered,
            vec![
                Tap::BlockOut(3),
                Tap::BlockOut(7),
                Tap::BlockOut(11),
                Tap::BlockOut(15),
                Tap::BlockOut(19),
                Tap::BlockOut(23),
                Tap::BlockOut(27),
                Tap::BlockOut(31),
            ]
        );
    }

    #[test]
    fn klein_step_checkpoint_roundtrips_t2i_and_full_cfg_ref_outpaint() {
        let latent = HostTensor::from_f32(&[0.25_f32, -0.5, 1.5, -2.0, 0.1, 0.2, 0.3, 0.4], [2, 4])
            .unwrap();
        let pos = HostTensor::from_f32_as(&[1.0_f32; 12], [3, 4], DType::Bf16).unwrap();

        // 1. Minimal T2I checkpoint (no CFG neg, no refs, no outpaint).
        let raw_t2i = pack_klein_step_checkpoint(
            2,
            8,
            42,
            2,
            1,
            3,
            None,
            &[],
            false,
            &latent,
            &pos,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let dec_t2i = unpack_klein_step_checkpoint(&raw_t2i).unwrap();
        assert_eq!(dec_t2i.meta.next_step, 2);
        assert_eq!(dec_t2i.meta.total_steps, 8);
        assert_eq!(dec_t2i.meta.seed, 42);
        assert_eq!((dec_t2i.meta.rows, dec_t2i.meta.cols), (2, 1));
        assert!(!dec_t2i.meta.has_start_latent);
        assert_eq!(dec_t2i.latent, latent);
        assert_eq!(dec_t2i.pos_embeds, pos);
        assert!(dec_t2i.neg_embeds.is_none());
        assert!(dec_t2i.ref_latents.is_none());
        assert!(dec_t2i.latent_blend.is_none());
        assert!(dec_t2i.outpaint_mask.is_none());
        assert!(dec_t2i.edit_source.is_none());

        // 2. Full CFG + multi-ref + outpaint blend + mask + SourceImage checkpoint.
        let neg = HostTensor::from_f32_as(&[-0.5_f32; 8], [2, 4], DType::Bf16).unwrap();
        let refs = HostTensor::from_f32_as(&[0.75_f32; 16], [4, 4], DType::Bf16).unwrap();
        let z0 = HostTensor::from_f32(&[0.5_f32; 8], [2, 4]).unwrap();
        let eps0 = HostTensor::from_f32(&[-0.25_f32; 8], [2, 4]).unwrap();
        let kw = HostTensor::from_f32(&[1.0_f32, 0.0], [2, 1]).unwrap();
        let mask = vec![255u8, 0, 128, 255];
        let edit_src = SourceImage::rgba8(2, 2, vec![10u8; 16]).unwrap();

        let raw_full = pack_klein_step_checkpoint(
            5,
            20,
            99,
            2,
            1,
            3,
            Some(2),
            &[(2, 1), (2, 1)],
            true,
            &latent,
            &pos,
            Some(&neg),
            Some(&refs),
            Some(&(z0.clone(), eps0.clone(), kw.clone())),
            Some(&mask),
            Some(&edit_src),
        )
        .unwrap();
        let dec_full = unpack_klein_step_checkpoint(&raw_full).unwrap();
        assert_eq!(dec_full.meta.next_step, 5);
        assert_eq!(dec_full.meta.total_steps, 20);
        assert_eq!(dec_full.meta.neg_seq, Some(2));
        assert_eq!(dec_full.meta.ref_grids, vec![(2, 1), (2, 1)]);
        assert!(dec_full.meta.has_start_latent);
        assert_eq!(dec_full.latent, latent);
        assert_eq!(dec_full.pos_embeds, pos);
        assert_eq!(dec_full.neg_embeds.as_ref(), Some(&neg));
        assert_eq!(dec_full.ref_latents.as_ref(), Some(&refs));
        assert_eq!(dec_full.latent_blend, Some((z0, eps0, kw)));
        assert_eq!(dec_full.outpaint_mask.as_deref(), Some(mask.as_slice()));
        let dec_src = dec_full.edit_source.expect("edit_source");
        assert_eq!((dec_src.width, dec_src.height, dec_src.channels), (2, 2, 4));
        assert_eq!(dec_src.pixels, edit_src.pixels);

        // 3. Truncated / corrupt bytes must fail cleanly.
        assert!(unpack_klein_step_checkpoint(&raw_t2i[..raw_t2i.len() - 3]).is_err());
    }
}
