//! Pure typed `#[entrypoint]` + `req.sample` implementation of FLUX.3 Image Klein (`_/flux.3-klein`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip,
//! and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_model_catalog::models::flux_3_klein::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as FLUX3_KLEIN_SPEC, UpscaleInput,
};
use qwen_lm::qwen3_vl::{self, hf_hidden_state_to_tap};
use serde::{Deserialize, Serialize};
use strassen::adapter::InferenceProfile;
use strassen::prelude::*;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_media::edit_frame::{
    OutpaintBlendMode, OutpaintFill, aspect_ratio_mismatches, is_blank_edit_prompt,
    is_pure_outpaint, outpaint_paste_allowed, plan_unpadded_overlap_placement, settle_pure_outpaint,
};
use strassen_media::edit_preserve::{KEEP_MAX_UPSCALE, SourceImage, paste_original_rgba8};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, StagedRefLatentRank,
    apply_flow_outpaint_preds, apply_flow_outpaint_velocity, attach_flow_outpaint_tables,
    bytes_to_vae_f16_nchw, compress_staged_ref_latents, concat_optional_tensors,
    decoded_host_tensor_to_rgba8, encode_image_dit_prompt, finish_rgba8_webp_output,
    import_rope_pair, log_spatial_prune_stats, prepare_flow_outpaint_from_device,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
};
use strassen_model::staged_media::order_edit_reference;
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance};
use strassen_model::{
    BoundaryWirePolicy, CustomSlotMountFn, EntrypointPrepareHints, FlowOutpaintHost,
    ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary, ImageDitRequestInput,
    ImageDitResolvedLayout, InPlaceEditSnapback, ModelError, PrepareMeta, RegionePauseDevice,
    RegionePauseHost, RegionePauseMeta, StepCheckpointReader, StepCheckpointWriter,
    TensorDtypeCheck, TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx,
    active_primary_edit_frame, catalog_edit_frame, checked_grid_area, crop_rgba8_box,
    image_dit_package, maybe_apply_in_place_edit_snapback_rgba8, plan_image_dit_geometry,
    resolve_prepared_or, should_apply_in_place_edit_snapback, vae_slot_mount,
    validate_compressed_ref_grids_and_offset,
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
    flux3_klein_build_joint_for_capture, flux3_klein_cached_step_forward,
    flux3_klein_cached_step_forward_with_bg_kv, flux3_klein_cached_step_pair,
    flux3_klein_conditions_forward, flux3_klein_forward_preprojected,
    flux3_klein_forward_preprojected_with_bg_kv, flux3_klein_head_and_euler,
    flux3_klein_mode_block_capture_bg_kv, flux3_klein_project_text,
    flux3_klein_single_block_capture_bg_kv, flux3_klein_step_prologue_cached,
    flux3_klein_step_prologue_flow_map, flux3_rope_tables_with_compressed_refs,
    timestep_sinusoidal_host_tensor,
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

/// What the VAE sees beside the source. The model gets the source's patches alone: any filling it may repeat (cr-629).
pub const FLUX3_KLEIN_OUTPAINT_FILL: OutpaintFill = OutpaintFill::EdgeSmear;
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

fn klein_ref_prep_policy(
    patch_px: u32,
    vae_in_channels: usize,
    allow_interior_preserve: bool,
) -> ImageRefPrepPolicy<'static> {
    ImageRefPrepPolicy {
        op_prefix: "flux3_klein",
        vae_in_channels,
        patch_px,
        outpaint_fill: FLUX3_KLEIN_OUTPAINT_FILL,
        outpaint_blend: if allow_interior_preserve {
            FLUX3_KLEIN_OUTPAINT_BLEND
        } else {
            OutpaintBlendMode::None
        },
        allow_outpaint_padding: allow_interior_preserve,
        allow_pixel_preserve: allow_interior_preserve,
        unpadded_outpaint_placement: !allow_interior_preserve,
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
    enter_stage: bool,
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
    let (encoded, seq) = encode_image_dit_prompt(
        req, TE_SLOT, &te_spec, expected_dim, Some(FLUX3_MAX_TEXT_TOKENS), enter_stage, "flux3_klein::encode_prompt",
    )
    .await?;
    Ok((encoded.hidden, seq))
}

const KLEIN_CHECKPOINT_KIND: &str = "flux.3-klein";

/// Pre-DiT spatial reference token compression and `cr-744` Level 2 `RegionE` early-step
/// Q-pruning policy for FLUX.3 Klein (first user of shared `strassen::diffusion::regione` on
/// Klein's 16-step Turbo default and Base unguided in-place edits, `cr-612`, `cr-744`).
#[derive(Debug, Clone, PartialEq)]
pub struct KleinPrefixOptPolicy {
    /// Optional thinning and 2×2 centroid pooling before the DiT, applied to reference image latents.
    pub spatial_prune: Option<SpatialRefPruneConfig>,
    /// Enable `cr-744` Level 2 early-step asymmetric Q-pruning + frozen background KV on eligible
    /// multi-step (`steps >= 10`, including 16-step Turbo default!) in-place edits (`false` on
    /// `InferenceProfile::Exact` or when `COZY_REGIONE=0`).
    pub regione_q_pruning: bool,
}

impl Default for KleinPrefixOptPolicy {
    fn default() -> Self {
        Self::for_profile(InferenceProfile::Quality)
    }
}

impl KleinPrefixOptPolicy {
    /// Derive the default FLUX.3 Klein optimization policy for `profile`:
    /// - `Exact`: references unpruned, Level 2 `RegionE` Q-pruning OFF.
    /// - `Quality`: references unpruned, Level 2 `RegionE` Q-pruning ON (unless `COZY_REGIONE=0`).
    /// - `Fast` / `Aggressive`: spatial reference pruning + Level 2 `RegionE` Q-pruning ON.
    pub fn for_profile(profile: InferenceProfile) -> Self {
        Self {
            spatial_prune: SpatialRefPruneConfig::for_profile(profile),
            regione_q_pruning: profile != InferenceProfile::Exact && regione_env_enabled(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct KleinResumeMeta {
    seed: u64,
    rows: u32,
    cols: u32,
    pos_seq: usize,
    neg_seq: Option<usize>,
    ref_grids: Vec<(u32, u32)>,
    #[serde(default)]
    ref_compressed_coords: Option<Vec<CompressedRefCoords>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    primary_ref_rope_offset: Option<(u32, u32)>,
    has_start_latent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    regione: Option<RegionePauseMeta>,
}

struct KleinResumeState {
    next_step: usize,
    meta: KleinResumeMeta,
    latent: HostTensor,
    pos_embeds: HostTensor,
    neg_embeds: Option<HostTensor>,
    ref_latents: Option<HostTensor>,
    latent_blend: Option<FlowOutpaintHost>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
    regione: Option<RegionePauseHost>,
}

#[allow(clippy::too_many_arguments)]
fn decode_klein_resume_checkpoint(
    raw: &[u8],
    layout: &KleinResolvedLayout,
    cfg: &Flux3KleinConfig,
    rows: u32,
    cols: u32,
    expected_has_start_latent: bool,
    expected_ref_count: usize,
    expected_steps: usize,
) -> Result<KleinResumeState> {
    let op = "flux3_klein::resume_checkpoint";
    let mut ckpt =
        StepCheckpointReader::<KleinResumeMeta>::open(raw, KLEIN_CHECKPOINT_KIND, expected_steps)?;
    if (ckpt.meta.rows, ckpt.meta.cols) != (rows, cols) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint grid {}x{} != request grid {rows}x{cols}", ckpt.meta.rows, ckpt.meta.cols),
        });
    }
    if ckpt.meta.seed != layout.seed || ckpt.meta.has_start_latent != expected_has_start_latent {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: format!(
                "checkpoint seed/start_latent ({}, {}) != request ({}, {expected_has_start_latent})",
                ckpt.meta.seed, ckpt.meta.has_start_latent, layout.seed
            ),
        });
    }
    let total_ref_tokens = validate_compressed_ref_grids_and_offset(
        &ckpt.meta.ref_grids,
        expected_ref_count,
        FLUX3_MAX_REFERENCES,
        1,
        1,
        ckpt.meta.ref_compressed_coords.as_deref(),
        ckpt.meta.primary_ref_rope_offset,
        (rows, cols),
        op,
    )?;
    let img_tokens = checked_grid_area(rows, cols, op)?;
    let (pos_seq_exp, neg_seq_exp) = (ckpt.meta.pos_seq, ckpt.meta.neg_seq);
    let latent = ckpt.take_host_tensor("latent", &[img_tokens, cfg.in_channels], TensorDtypeCheck::Exact(DType::F32))?;
    let (pos_embeds, _) = ckpt.take_seq_host_tensor(
        "pos_embeds", cfg.joint_attention_dim, Some(pos_seq_exp), Some(FLUX3_MAX_TEXT_TOKENS), TensorDtypeCheck::AnyFloat,
    )?;
    let expect_neg = !cfg.flow_map && layout.guidance_scale > 1.0;
    let neg_embeds = match (expect_neg, neg_seq_exp) {
        (true, Some(n_seq)) => Some(
            ckpt.take_seq_host_tensor(
                "neg_embeds", cfg.joint_attention_dim, Some(n_seq), Some(FLUX3_MAX_TEXT_TOKENS), TensorDtypeCheck::AnyFloat,
            )?
            .0,
        ),
        (false, None) => None,
        _ => {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("inconsistent neg_seq {neg_seq_exp:?} for expect_neg={expect_neg}"),
            });
        }
    };
    let ref_latents = (total_ref_tokens > 0)
        .then(|| {
            ckpt.take_host_tensor(
                "ref_latents",
                &[total_ref_tokens, cfg.cond_in_channels],
                TensorDtypeCheck::AnyFloat,
            )
        })
        .transpose()?;
    let allow_outpaint = !layout.upscale && !layout.references.is_empty() && layout.edit_frame.is_some();
    let latent_blend = ckpt.take_flow_outpaint_host(img_tokens, cfg.in_channels, allow_outpaint)?;
    let (outpaint_mask, edit_source) = ckpt.take_outpaint_artifacts(layout.width, layout.height, allow_outpaint)?;
    let regione = ckpt.take_regione_pause_state(
        ckpt.meta.regione.clone(),
        img_tokens,
        cfg.in_channels,
        false,
    )?;
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok(KleinResumeState { next_step, meta, latent, pos_embeds, neg_embeds, ref_latents, latent_blend, outpaint_mask, edit_source, regione })
}

#[derive(Clone, Copy)]
struct KleinRegioneTarget {
    rows: usize,
    cols: usize,
    schedule: RegioneSchedule,
    config: RegionePruneConfig,
}

struct KleinRegioneState<'r> {
    partition: RegionePartition,
    active_idx: Tensor<'r>,
    frozen_idx: Tensor<'r>,
    scatter_inv_perm: Tensor<'r>,
    cos_img_active: Tensor<'r>,
    sin_img_active: Tensor<'r>,
    cos_cond: Tensor<'r>,
    sin_cond: Tensor<'r>,
    z_src_frozen: Tensor<'r>,
    x_bg_anchor: Option<Tensor<'r>>,
    sigma_anchor: f64,
    x_kv_capture: Option<Tensor<'r>>,
    kv_capture_step: usize,
    refresh_performed: bool,
}

impl<'r> KleinRegioneState<'r> {
    #[allow(clippy::too_many_arguments)]
    async fn from_partition(
        req: &mut Request<'r>,
        partition: RegionePartition,
        ref_latents: &Tensor<'r>,
        cos_pos: &Tensor<'r>,
        sin_pos: &Tensor<'r>,
        img_tokens: usize,
        cond_tokens: usize,
    ) -> Result<Self> {
        let active_idx = req.import(i32_vec_to_host_tensor(&partition.active_indices)?).await?;
        let frozen_idx = req.import(i32_vec_to_host_tensor(&partition.frozen_indices)?).await?;
        let scatter_inv_perm = req
            .import(i32_vec_to_host_tensor(&partition.scatter_inv_perm)?)
            .await?;
        let mut rope_outs = req
            .compute_many(&(cos_pos, sin_pos, &active_idx), |ops, (cp, sp, ai)| {
                let cos_img = ops.slice(cp, 0, 0, img_tokens)?;
                let sin_img = ops.slice(sp, 0, 0, img_tokens)?;
                let cos_act = ops.gather_rows(cos_img, ai, 0)?;
                let sin_act = ops.gather_rows(sin_img, ai, 0)?;
                let cos_c = ops.slice(cp, 0, img_tokens, cond_tokens)?;
                let sin_c = ops.slice(sp, 0, img_tokens, cond_tokens)?;
                Ok(vec![cos_act, sin_act, cos_c, sin_c])
            })
            .await?;
        let sin_cond = rope_outs.pop().expect("sin_cond");
        let cos_cond = rope_outs.pop().expect("cos_cond");
        let sin_img_active = rope_outs.pop().expect("sin_img_active");
        let cos_img_active = rope_outs.pop().expect("cos_img_active");
        let z_src_frozen = req
            .compute(&(ref_latents, &frozen_idx), |ops, (rl, fi)| {
                let z0 = ops.slice(rl, 0, 0, img_tokens)?;
                let z0_f32 = if ops.dtype(z0)? == DType::F32 {
                    z0
                } else {
                    ops.cast(z0, DType::F32)?
                };
                ops.gather_rows(z0_f32, fi, 0)
            })
            .await?;
        Ok(Self {
            partition,
            active_idx,
            frozen_idx,
            scatter_inv_perm,
            cos_img_active,
            sin_img_active,
            cos_cond,
            sin_cond,
            z_src_frozen,
            x_bg_anchor: None,
            sigma_anchor: 1.0,
            x_kv_capture: None,
            kv_capture_step: 0,
            refresh_performed: false,
        })
    }

    async fn scatter_with_bg_at_sigma(
        &self,
        req: &mut Request<'r>,
        x_active: &Tensor<'r>,
        sigma: f64,
    ) -> Result<Tensor<'r>> {
        let x_bg_anchor = self.x_bg_anchor.as_ref().ok_or_else(|| AuthorError::InvalidOp {
            op: "flux3_klein::regione_scatter".into(),
            detail: "x_bg_anchor missing during scatter".into(),
        })?;
        let (w_src, w_anchor) = analytical_bg_weights(sigma, self.sigma_anchor)
            .map_err(|e| regione_author_err("flux3_klein::regione_bg_weights", e))?;
        req.compute(
            &(
                (x_active, &self.z_src_frozen),
                (x_bg_anchor, &self.scatter_inv_perm),
            ),
            |ops, ((xa, zf), (xb, inv_perm))| {
                let bg = interpolate_bg_tokens(ops, zf, xb, w_src, w_anchor)?;
                scatter_active_and_frozen_tokens(ops, xa, bg, inv_perm, 0)
            },
        )
        .await
    }

    fn to_pause_device(&self, before_transition: bool) -> RegionePauseDevice<'r> {
        let active_mask = Some(self.partition.active_mask());
        if before_transition {
            RegionePauseDevice {
                meta: RegionePauseMeta::BeforeTransition {
                    stats: self.partition.stats,
                },
                active_mask,
                x_bg_anchor: None,
                x_kv_capture: None,
            }
        } else {
            RegionePauseDevice {
                meta: RegionePauseMeta::Active {
                    kv_capture_step: self.kv_capture_step,
                    sigma_anchor: self.sigma_anchor,
                    refresh_performed: self.refresh_performed,
                    stats: self.partition.stats,
                },
                active_mask,
                x_bg_anchor: self.x_bg_anchor.clone(),
                x_kv_capture: self.x_kv_capture.clone(),
            }
        }
    }
}

#[derive(Clone, Copy)]
enum KleinSingleStreamMode<'a, 'r> {
    FlowMap {
        t_zero: &'a Tensor<'r>,
        txt_in: &'a Tensor<'r>,
        ref_latents: Option<&'a Tensor<'r>>,
    },
    Cached {
        txt_hidden: &'a Tensor<'r>,
        single_mod_txt: &'a Tensor<'r>,
        ref_cached: Option<(&'a Tensor<'r>, &'a Tensor<'r>)>,
    },
}

enum KleinRegioneOutcome<'r> {
    Completed {
        latent: Tensor<'r>,
        regione: RegioneTelemetry,
    },
    Paused {
        latent: Tensor<'r>,
        next_step: usize,
        total_steps: usize,
        regione_pause: Option<RegionePauseDevice<'r>>,
    },
}

fn build_klein_sub_sampler(
    sigmas: &[f32],
    lo: usize,
    hi: usize,
    total_steps: usize,
    timestep_channels: usize,
    flow_map: bool,
    progress_stage: Option<&'static str>,
) -> Result<Sampler> {
    let sub_sigmas = sigmas[lo..=hi].to_vec();
    let mut sub = Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sub_sigmas, SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )?
    .with_step_window(lo, total_steps)?
    .with_progress_stage(progress_stage);
    let steps_vec: Vec<StepInfo> = sub.steps().collect();
    let t_sins: Vec<HostTensor> = steps_vec
        .iter()
        .map(|st| timestep_sinusoidal_host_tensor(st.sigma(), timestep_channels))
        .collect::<Result<_>>()?;
    sub = sub.with_tensor_table("t_sin", t_sins)?;
    if flow_map {
        let t_tgts: Vec<HostTensor> = steps_vec
            .iter()
            .map(|st| timestep_sinusoidal_host_tensor(st.sigma_next(), timestep_channels))
            .collect::<Result<_>>()?;
        sub = sub.with_tensor_table("t_target_sin", t_tgts)?;
    }
    Ok(sub)
}

#[allow(clippy::too_many_arguments)]
async fn run_klein_full_sub_sample<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    attention: &DenseAttention,
    sub: &Sampler,
    start_local: usize,
    x_in: Tensor<'r>,
    mode: KleinSingleStreamMode<'_, 'r>,
    cos_pos: &Tensor<'r>,
    sin_pos: &Tensor<'r>,
) -> Result<SampleOutcome<'r, Tensor<'r>>> {
    match mode {
        KleinSingleStreamMode::FlowMap { t_zero, txt_in, ref_latents } => {
            let cond = (t_zero, txt_in, cos_pos, sin_pos, ref_latents);
            req.sample_resumable(
                x_in,
                start_local,
                sub,
                &cond,
                |ops, x_f32, st, (tz, ti, cp, sp, rl)| {
                    flux3_klein_forward_preprojected(
                        ops, cfg, ops.cast(x_f32, DType::Bf16)?, ti, st.tensor("t_sin")?, tz, cp,
                        sp, Some(st.tensor("t_target_sin")?), rl, attention,
                    )
                },
            )
            .await
        }
        KleinSingleStreamMode::Cached { txt_hidden, single_mod_txt, ref_cached } => {
            let cond = (txt_hidden, single_mod_txt, cos_pos, sin_pos, ref_cached);
            req.sample_resumable(
                x_in,
                start_local,
                sub,
                &cond,
                |ops, x_f32, st, (th, sm, cp, sp, rc)| {
                    flux3_klein_cached_step_forward(
                        ops, cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, th, sm, cp,
                        sp, rc, attention,
                    )
                },
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::ptr_arg)]
async fn run_klein_pruned_sub_sample<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    attention: &DenseAttention,
    sub: &Sampler,
    x_active: Tensor<'r>,
    mode: KleinSingleStreamMode<'_, 'r>,
    reg_state: &KleinRegioneState<'r>,
    bg_kv_mode: &Vec<(Tensor<'r>, Tensor<'r>)>,
    bg_kv_single: &Vec<(Tensor<'r>, Tensor<'r>)>,
) -> Result<SampleOutcome<'r, Tensor<'r>>> {
    match mode {
        KleinSingleStreamMode::FlowMap { t_zero, txt_in, ref_latents } => {
            let cond = (
                (t_zero, txt_in, ref_latents),
                (&reg_state.cos_img_active, &reg_state.sin_img_active),
                (&reg_state.cos_cond, &reg_state.sin_cond),
                (bg_kv_mode, bg_kv_single),
            );
            req.sample_resumable(
                x_active,
                0,
                sub,
                &cond,
                |ops, x_f32, st, ((tz, ti, rl), (cia, sia), (cc, sc), (bm, bs))| {
                    flux3_klein_forward_preprojected_with_bg_kv(
                        ops, cfg, ops.cast(x_f32, DType::Bf16)?, ti, st.tensor("t_sin")?, tz,
                        cia, sia, cc, sc, Some(st.tensor("t_target_sin")?), rl, &bm, &bs,
                        attention,
                    )
                },
            )
            .await
        }
        KleinSingleStreamMode::Cached { txt_hidden, single_mod_txt, ref_cached } => {
            let cond = (
                (txt_hidden, single_mod_txt, ref_cached),
                (&reg_state.cos_img_active, &reg_state.sin_img_active),
                (&reg_state.cos_cond, &reg_state.sin_cond),
                (bg_kv_mode, bg_kv_single),
            );
            req.sample_resumable(
                x_active,
                0,
                sub,
                &cond,
                |ops, x_f32, st, ((th, sm, rc), (cia, sia), (cc, sc), (bm, bs))| {
                    flux3_klein_cached_step_forward_with_bg_kv(
                        ops, cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, th, sm,
                        cia, sia, cc, sc, rc, &bm, &bs, attention,
                    )
                },
            )
            .await
        }
    }
}

/// Run ONE full-canvas FLUX.3 Klein step block-by-block while capturing post-RoPE frozen background
/// `(k_bg, v_bg)` for both `mode_blocks.image` (`5` layers) and `single_transformer_blocks`
/// (`28` layers). Keeps capture scratch to 1 block at a time and skips `proj_out`/Euler when
/// `compute_euler_next == false` (resume `bg_kv` reconstruction).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
async fn run_klein_capture_bg_kv_step<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    attention: &DenseAttention,
    cur_latent: &Tensor<'r>,
    step_idx: usize,
    sigmas: &[f32],
    mode: KleinSingleStreamMode<'_, 'r>,
    cos_pos: &Tensor<'r>,
    sin_pos: &Tensor<'r>,
    frozen_idx: &Tensor<'r>,
    img_tokens: usize,
    compute_euler_next: bool,
) -> Result<(
    Option<Tensor<'r>>,
    Vec<(Tensor<'r>, Tensor<'r>)>,
    Vec<(Tensor<'r>, Tensor<'r>)>,
)> {
    req.check_cancelled()?;
    let sigma = sigmas[step_idx];
    let sigma_next = sigmas[step_idx + 1];
    let t_sin_dev = req
        .import(timestep_sinusoidal_host_tensor(sigma, cfg.timestep_channels)?)
        .await?;

    let (mut img_h, early_mod_img, single_mod_img, mod_final, txt_h, single_mod_txt, ref_pair) =
        match mode {
            KleinSingleStreamMode::FlowMap { t_zero, txt_in, ref_latents } => {
                let t_tgt_dev = req
                    .import(timestep_sinusoidal_host_tensor(sigma_next, cfg.timestep_channels)?)
                    .await?;
                let mut outs = req
                    .compute_many(
                        &(
                            (cur_latent, txt_in),
                            (&t_sin_dev, t_zero, &t_tgt_dev),
                            (cos_pos, sin_pos),
                            ref_latents,
                        ),
                        |ops, ((lat, ti), (ts, tz, tt), (cp, sp), rl)| {
                            flux3_klein_step_prologue_flow_map(
                                ops, cfg, lat, ti, ts, tz, tt, cp, sp, rl, attention,
                            )
                        },
                    )
                    .await?;
                drop(t_tgt_dev);
                let ref_pair = if outs.len() >= 8 {
                    let sm = outs.pop().expect("single_mod_ref");
                    let rh = outs.pop().expect("ref_h");
                    Some((rh, sm))
                } else {
                    None
                };
                let sm_txt = outs.pop().expect("single_mod_txt");
                let th = outs.pop().expect("txt_h");
                let mf = outs.pop().expect("mod_final");
                let sm_img = outs.pop().expect("single_mod_img");
                let em_img = outs.pop().expect("early_mod_img");
                let ih = outs.pop().expect("img_in");
                (ih, em_img, sm_img, mf, th, sm_txt, ref_pair)
            }
            KleinSingleStreamMode::Cached { txt_hidden, single_mod_txt, ref_cached } => {
                let mut outs = req
                    .compute_many(&(cur_latent, &t_sin_dev), |ops, (lat, ts)| {
                        flux3_klein_step_prologue_cached(ops, cfg, lat, ts)
                    })
                    .await?;
                let mf = outs.pop().expect("mod_final");
                let sm_img = outs.pop().expect("single_mod_img");
                let em_img = outs.pop().expect("early_mod_img");
                let ih = outs.pop().expect("img_in");
                (
                    ih,
                    em_img,
                    sm_img,
                    mf,
                    txt_hidden.clone(),
                    single_mod_txt.clone(),
                    ref_cached.map(|(a, b)| (a.clone(), b.clone())),
                )
            }
        };
    drop(t_sin_dev);

    let mut cos_sin_img = req
        .compute_many(&(cos_pos, sin_pos), |ops, (cp, sp)| {
            Ok(vec![ops.slice(cp, 0, 0, img_tokens)?, ops.slice(sp, 0, 0, img_tokens)?])
        })
        .await?;
    let sin_img = cos_sin_img.pop().expect("sin_img");
    let cos_img = cos_sin_img.pop().expect("cos_img");

    let mut bg_kv_mode = Vec::with_capacity(cfg.num_mode_blocks);
    for idx in 0..cfg.num_mode_blocks {
        req.check_cancelled()?;
        let mut outs = req
            .compute_many(
                &((&img_h, &early_mod_img), (&cos_img, &sin_img), frozen_idx),
                |ops, ((h, em), (ci, si), fi)| {
                    flux3_klein_mode_block_capture_bg_kv(
                        ops, idx, h, em, ci, si, fi, attention, cfg,
                    )
                },
            )
            .await?;
        let v_bg = outs.pop().expect("mode_v_bg");
        let k_bg = outs.pop().expect("mode_k_bg");
        img_h = outs.pop().expect("img_h_next");
        bg_kv_mode.push((k_bg, v_bg));
    }
    drop((early_mod_img, cos_img, sin_img));

    let mut joint_outs = req
        .compute_many(
            &((&img_h, &txt_h), (&ref_pair, &single_mod_img, &single_mod_txt)),
            |ops, ((ih, th), (rp, smi, smt))| {
                flux3_klein_build_joint_for_capture(ops, ih, th, rp, smi, smt, cfg.dim)
            },
        )
        .await?;
    drop((img_h, txt_h, ref_pair, single_mod_img, single_mod_txt));
    let gate = joint_outs.pop().expect("gate");
    let scale = joint_outs.pop().expect("scale");
    let shift = joint_outs.pop().expect("shift");
    let mut joint = joint_outs.pop().expect("joint");

    let mut bg_kv_single = Vec::with_capacity(cfg.num_single_blocks);
    for idx in 0..cfg.num_single_blocks {
        req.check_cancelled()?;
        let mut outs = req
            .compute_many(
                &((&joint, &shift, &scale, &gate), (cos_pos, sin_pos), frozen_idx),
                |ops, ((j, sh, sc, gt), (cp, sp), fi)| {
                    flux3_klein_single_block_capture_bg_kv(
                        ops, idx, j, sh, sc, gt, cp, sp, fi, attention, cfg,
                    )
                },
            )
            .await?;
        let v_bg = outs.pop().expect("single_v_bg");
        let k_bg = outs.pop().expect("single_k_bg");
        joint = outs.pop().expect("joint_next");
        bg_kv_single.push((k_bg, v_bg));
    }
    drop((shift, scale, gate));

    let next_latent = if compute_euler_next {
        let dt_dev = req.import(HostTensor::from_f32(&[sigma_next - sigma], [1])?).await?;
        let out = req
            .compute(
                &((cur_latent, &joint), (&mod_final, &dt_dev)),
                |ops, ((x, j), (mf, dt))| {
                    flux3_klein_head_and_euler(ops, x, j, mf, dt, img_tokens, cfg)
                },
            )
            .await?;
        drop(dt_dev);
        Some(out)
    } else {
        None
    };
    drop((joint, mod_final));
    req.sync_compute()?;
    Ok((next_latent, bg_kv_mode, bg_kv_single))
}

#[allow(clippy::too_many_arguments)]
async fn finish_klein_full_canvas<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    attention: &DenseAttention,
    sampler: &Sampler,
    cur_lat: Tensor<'r>,
    from_step: usize,
    mode: KleinSingleStreamMode<'_, 'r>,
    cos_pos: &Tensor<'r>,
    sin_pos: &Tensor<'r>,
    telem: RegioneTelemetry,
    pause_meta: Option<RegionePauseMeta>,
) -> Result<KleinRegioneOutcome<'r>> {
    let outcome = run_klein_full_sub_sample(
        req, cfg, attention, sampler, from_step, cur_lat, mode, cos_pos, sin_pos,
    )
    .await?;
    Ok(match outcome {
        SampleOutcome::Completed(latent) => KleinRegioneOutcome::Completed { latent, regione: telem },
        SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
            let latent = state_tensors.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
                op: "flux3_klein::pause".into(),
                detail: "paused sampler returned empty state_tensors".into(),
            })?;
            KleinRegioneOutcome::Paused {
                latent,
                next_step,
                total_steps,
                regione_pause: pause_meta.map(|meta| RegionePauseDevice {
                    meta,
                    active_mask: None,
                    x_bg_anchor: None,
                    x_kv_capture: None,
                }),
            }
        }
    })
}

async fn read_klein_z_src_host<'r>(
    req: &mut Request<'r>,
    ref_latents: &Tensor<'r>,
    img_tokens: usize,
) -> Result<Vec<f32>> {
    let z_src_t = req
        .compute(ref_latents, |ops, rl| ops.slice(rl, 0, 0, img_tokens))
        .await?;
    req.readback(&z_src_t).await?.to_f32()
}

#[allow(clippy::too_many_arguments)]
async fn denoise_klein_regione<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    attention: &DenseAttention,
    sampler: &Sampler,
    start_step: usize,
    init_f32: Tensor<'r>,
    mode: KleinSingleStreamMode<'_, 'r>,
    cos_pos: &Tensor<'r>,
    sin_pos: &Tensor<'r>,
    ref_latents: &Tensor<'r>,
    reg_target: KleinRegioneTarget,
    resume_regione: Option<RegionePauseHost>,
) -> Result<KleinRegioneOutcome<'r>> {
    let sigmas_f32 = sampler.sigmas();
    let total_steps = sampler.num_steps();
    let img_tokens = reg_target.rows * reg_target.cols;
    let cond_tokens = cos_pos.shape()[0].saturating_sub(img_tokens);
    let progress_stage = sampler.progress_stage();

    let take_paused = |state_tensors: Vec<Tensor<'r>>| -> Result<Tensor<'r>> {
        state_tensors.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
            op: "flux3_klein::pause".into(),
            detail: "paused sampler returned empty state_tensors".into(),
        })
    };

    // Establish `(reg_state, cur_step, x_active, bg_kv_mode, bg_kv_single, x_full_at_refresh)`
    // in one ownership-clean match over `resume_regione`.
    let (mut reg_state, mut cur_step, mut x_active, mut bg_kv_mode, mut bg_kv_single, mut x_full_at_refresh) =
        match resume_regione {
            // Fast resume path when an earlier run already bypassed or unfroze at refresh.
            Some(RegionePauseHost {
                meta:
                    RegionePauseMeta::Bypassed {
                        reason,
                        stats,
                        unfrozen_at_refresh,
                    },
                ..
            }) => {
                let telem = if unfrozen_at_refresh {
                    RegioneTelemetry::unfrozen_at_refresh(
                        &stats,
                        reg_target.schedule.probe_steps,
                        reg_target.schedule.pruned_steps_before_refresh(),
                        reason,
                    )
                } else {
                    RegioneTelemetry::bypassed(img_tokens, reg_target.schedule.probe_steps, reason, &stats)
                };
                return finish_klein_full_canvas(
                    req,
                    cfg,
                    attention,
                    sampler,
                    init_f32,
                    start_step,
                    mode,
                    cos_pos,
                    sin_pos,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason,
                        stats,
                        unfrozen_at_refresh,
                    }),
                )
                .await;
            }
            // Legacy checkpoint without saved RegionE state resuming past probe: safely finish full canvas.
            None if start_step >= reg_target.schedule.probe_steps => {
                let stats = RegioneSelectionStats {
                    total_tokens: img_tokens,
                    probe_sigma: reg_target.schedule.probe_sigma,
                    ..RegioneSelectionStats::default()
                };
                let telem = RegioneTelemetry::bypassed(
                    img_tokens,
                    reg_target.schedule.probe_steps,
                    RegioneBypassReason::ResumedPastProbe,
                    &stats,
                );
                return finish_klein_full_canvas(
                    req, cfg, attention, sampler, init_f32, start_step, mode, cos_pos, sin_pos, telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::ResumedPastProbe,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
            Some(RegionePauseHost {
                meta:
                    RegionePauseMeta::Active {
                        kv_capture_step,
                        sigma_anchor,
                        refresh_performed,
                        ..
                    },
                partition: Some(partition),
                x_bg_anchor: Some(anchor_ht),
                x_kv_capture: Some(capture_ht),
            }) => {
                let mut rs = KleinRegioneState::from_partition(
                    req, partition, ref_latents, cos_pos, sin_pos, img_tokens, cond_tokens,
                )
                .await?;
                rs.x_bg_anchor = Some(req.import(anchor_ht).await?);
                rs.sigma_anchor = sigma_anchor;
                let x_kv_capture = req.import(capture_ht).await?;
                rs.x_kv_capture = Some(x_kv_capture.clone());
                rs.kv_capture_step = kv_capture_step;
                rs.refresh_performed = refresh_performed;

                let x_act = req
                    .compute(&(&init_f32, &rs.active_idx), |ops, (x, ai)| ops.gather_rows(x, ai, 0))
                    .await?;
                let resumed_exactly_at_refresh =
                    !refresh_performed && reg_target.schedule.refresh_step == Some(start_step);
                if resumed_exactly_at_refresh {
                    (rs, start_step, x_act, Vec::new(), Vec::new(), Some(init_f32))
                } else {
                    match run_klein_capture_bg_kv_step(
                        req,
                        cfg,
                        attention,
                        &x_kv_capture,
                        kv_capture_step,
                        sigmas_f32,
                        mode,
                        cos_pos,
                        sin_pos,
                        &rs.frozen_idx,
                        img_tokens,
                        false,
                    )
                    .await
                    {
                        Ok((_, bm, bs)) => (rs, start_step, x_act, bm, bs, None),
                        Err(err) if err.lacks_room_on_card() => {
                            tracing::info!("FLUX.3 Klein RegionE resume KV rebuild bypassed due to VRAM room: {err}");
                            let stats = rs.partition.stats;
                            let telem = RegioneTelemetry::bypassed(
                                img_tokens,
                                reg_target.schedule.probe_steps,
                                RegioneBypassReason::VramBudget,
                                &stats,
                            );
                            drop((rs, x_act, x_kv_capture));
                            return finish_klein_full_canvas(
                                req, cfg, attention, sampler, init_f32, start_step, mode, cos_pos,
                                sin_pos, telem,
                                Some(RegionePauseMeta::Bypassed {
                                    reason: RegioneBypassReason::VramBudget,
                                    stats,
                                    unfrozen_at_refresh: false,
                                }),
                            )
                            .await;
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            other_resume => {
                // Either fresh/pre-probe run OR resumed right at `BeforeTransition` (`start_step == transition_step`).
                let (cur_after_probe, partition) = if let Some(RegionePauseHost {
                    meta: RegionePauseMeta::BeforeTransition { .. },
                    partition: Some(partition),
                    ..
                }) = other_resume
                {
                    (init_f32, partition)
                } else {
                // Phase 1: Full-canvas probe steps `start_step..probe_steps`.
                let probe_steps = reg_target.schedule.probe_steps;
                let probe_step = probe_steps - 1;
                let cur_before_probe = if start_step < probe_step {
                    let sub_pre = build_klein_sub_sampler(
                        sigmas_f32, start_step, probe_step, total_steps, cfg.timestep_channels,
                        cfg.flow_map, progress_stage,
                    )?;
                    match run_klein_full_sub_sample(
                        req, cfg, attention, &sub_pre, 0, init_f32, mode, cos_pos, sin_pos,
                    )
                    .await?
                    {
                        SampleOutcome::Completed(lat) => lat,
                        SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
                            return Ok(KleinRegioneOutcome::Paused {
                                latent: take_paused(state_tensors)?,
                                next_step,
                                total_steps,
                                regione_pause: None,
                            });
                        }
                    }
                } else {
                    init_f32
                };

                let x_before_host = req.readback(&cur_before_probe).await?.to_f32()?;
                let sub_probe = build_klein_sub_sampler(
                    sigmas_f32, probe_step, probe_steps, total_steps, cfg.timestep_channels,
                    cfg.flow_map, progress_stage,
                )?;
                let (cur_after_probe, paused_at_probe) = match run_klein_full_sub_sample(
                    req, cfg, attention, &sub_probe, 0, cur_before_probe, mode, cos_pos, sin_pos,
                )
                .await?
                {
                    SampleOutcome::Completed(lat) => (lat, false),
                    SampleOutcome::Paused { state_tensors, .. } => (take_paused(state_tensors)?, true),
                };
                let x_after_host = req.readback(&cur_after_probe).await?.to_f32()?;

                // Phase 2: Shared scale-invariant `x0_hat` vs `z_src` ROI selection + directional/vignette guards.
                let x0_hat = estimate_x0_from_euler_step_f32(
                    &x_before_host,
                    &x_after_host,
                    f64::from(sigmas_f32[probe_step]),
                    f64::from(sigmas_f32[probe_steps]),
                )
                .map_err(|e| regione_author_err("flux3_klein::regione_x0_hat", e))?;
                drop((x_before_host, x_after_host));
                let z_src_host = read_klein_z_src_host(req, ref_latents, img_tokens).await?;
                let mut decision = select_regione_partition(
                    &x0_hat,
                    &z_src_host,
                    reg_target.rows,
                    reg_target.cols,
                    cfg.in_channels,
                    &reg_target.config,
                )
                .map_err(|e| regione_author_err("flux3_klein::regione_select", e))?;
                drop((x0_hat, z_src_host));
                decision.stats_mut().probe_sigma = f64::from(sigmas_f32[probe_step]);

                match decision {
                    RegioneDecision::Bypass { reason, stats } => {
                        if paused_at_probe {
                            return Ok(KleinRegioneOutcome::Paused {
                                latent: cur_after_probe,
                                next_step: probe_steps,
                                total_steps,
                                regione_pause: Some(RegionePauseDevice {
                                    meta: RegionePauseMeta::Bypassed {
                                        reason,
                                        stats,
                                        unfrozen_at_refresh: false,
                                    },
                                    active_mask: None,
                                    x_bg_anchor: None,
                                    x_kv_capture: None,
                                }),
                            });
                        }
                        let telem = RegioneTelemetry::bypassed(img_tokens, probe_steps, reason, &stats);
                        return finish_klein_full_canvas(
                            req, cfg, attention, sampler, cur_after_probe, probe_steps, mode,
                            cos_pos, sin_pos, telem,
                            Some(RegionePauseMeta::Bypassed {
                                reason,
                                stats,
                                unfrozen_at_refresh: false,
                            }),
                        )
                        .await;
                    }
                    RegioneDecision::Prune(partition) => {
                        if paused_at_probe {
                            let pause_dev = RegionePauseDevice {
                                meta: RegionePauseMeta::BeforeTransition { stats: partition.stats },
                                active_mask: Some(partition.active_mask()),
                                x_bg_anchor: None,
                                x_kv_capture: None,
                            };
                            return Ok(KleinRegioneOutcome::Paused {
                                latent: cur_after_probe,
                                next_step: probe_steps,
                                total_steps,
                                regione_pause: Some(pause_dev),
                            });
                        }
                        (cur_after_probe, partition)
                    }
                }
            };

            let mut rs = KleinRegioneState::from_partition(
                req, partition, ref_latents, cos_pos, sin_pos, img_tokens, cond_tokens,
            )
            .await?;

            // Phase 3: Transition capture step (`t_step == probe_steps`).
            let t_step = reg_target.schedule.transition_step;
            let x_kv_capture_bf16 = req
                .compute(&cur_after_probe, |ops, x| ops.cast(x, DType::Bf16))
                .await?;
            let (x_after_trans_opt, bm, bs) = match run_klein_capture_bg_kv_step(
                req,
                cfg,
                attention,
                &cur_after_probe,
                t_step,
                sigmas_f32,
                mode,
                cos_pos,
                sin_pos,
                &rs.frozen_idx,
                img_tokens,
                true,
            )
            .await
            {
                Ok(res) => res,
                Err(err) if err.lacks_room_on_card() => {
                    tracing::info!("FLUX.3 Klein RegionE transition bypassed due to VRAM room: {err}");
                    let stats = rs.partition.stats;
                    let telem = RegioneTelemetry::bypassed(
                        img_tokens,
                        reg_target.schedule.probe_steps,
                        RegioneBypassReason::VramBudget,
                        &stats,
                    );
                    drop((rs, x_kv_capture_bf16));
                    return finish_klein_full_canvas(
                        req, cfg, attention, sampler, cur_after_probe, t_step, mode, cos_pos,
                        sin_pos, telem,
                        Some(RegionePauseMeta::Bypassed {
                            reason: RegioneBypassReason::VramBudget,
                            stats,
                            unfrozen_at_refresh: false,
                        }),
                    )
                    .await;
                }
                Err(err) => return Err(err),
            };
            drop(cur_after_probe);
            let x_after_trans = x_after_trans_opt.expect("transition step computes next latent");

            let x_bg_anchor = req
                .compute(&(&x_after_trans, &rs.frozen_idx), |ops, (x, idx)| ops.gather_rows(x, idx, 0))
                .await?;
            rs.x_bg_anchor = Some(x_bg_anchor);
            rs.sigma_anchor = f64::from(sigmas_f32[t_step + 1]);
            rs.x_kv_capture = Some(x_kv_capture_bf16);
            rs.kv_capture_step = t_step;
            rs.refresh_performed = false;

            if let Some(stage) = progress_stage {
                req.sampled(t_step + 1, total_steps, stage, true);
            }
            if matches!(req.check_yield_at_step(t_step, total_steps)?, YieldCheck::YieldNow) {
                drop((bm, bs));
                let pause_dev = rs.to_pause_device(false);
                return Ok(KleinRegioneOutcome::Paused {
                    latent: x_after_trans,
                    next_step: t_step + 1,
                    total_steps,
                    regione_pause: Some(pause_dev),
                });
            }
            let _ = req.maybe_yield(t_step, total_steps)?;

            let x_act = req
                .compute(&(&x_after_trans, &rs.active_idx), |ops, (x, idx)| ops.gather_rows(x, idx, 0))
                .await?;
            drop(x_after_trans);
            (rs, t_step + 1, x_act, bm, bs, None)
            }
        };

    // Phase 4a: Pruned active denoising before mid-schedule refresh (`cur_step..phase1_end`).
    let phase1_end = if reg_state.refresh_performed {
        total_steps
    } else {
        reg_target.schedule.refresh_step.unwrap_or(total_steps)
    };
    if cur_step < phase1_end {
        let x_active_backup = x_active.clone();
        let sub_p1 = build_klein_sub_sampler(
            sigmas_f32, cur_step, phase1_end, total_steps, cfg.timestep_channels, cfg.flow_map,
            progress_stage,
        )?;
        match run_klein_pruned_sub_sample(
            req, cfg, attention, &sub_p1, x_active, mode, &reg_state, &bg_kv_mode, &bg_kv_single,
        )
        .await
        {
            Ok(SampleOutcome::Completed(lat)) => {
                drop(x_active_backup);
                x_active = lat;
                cur_step = phase1_end;
            }
            Ok(SampleOutcome::Paused { state_tensors, next_step, total_steps }) => {
                drop((x_active_backup, bg_kv_mode, bg_kv_single));
                let act_paused = take_paused(state_tensors)?;
                let full_paused = reg_state
                    .scatter_with_bg_at_sigma(req, &act_paused, f64::from(sigmas_f32[next_step]))
                    .await?;
                let pause_dev = reg_state.to_pause_device(false);
                return Ok(KleinRegioneOutcome::Paused {
                    latent: full_paused,
                    next_step,
                    total_steps,
                    regione_pause: Some(pause_dev),
                });
            }
            Err(err) if err.lacks_room_on_card() => {
                tracing::info!("FLUX.3 Klein RegionE Phase-1 pruned graph bypassed due to VRAM room: {err}");
                drop((bg_kv_mode, bg_kv_single));
                let x_full_fallback = reg_state
                    .scatter_with_bg_at_sigma(req, &x_active_backup, f64::from(sigmas_f32[cur_step]))
                    .await?;
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    img_tokens,
                    reg_target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((x_active_backup, reg_state));
                return finish_klein_full_canvas(
                    req, cfg, attention, sampler, x_full_fallback, cur_step, mode, cos_pos,
                    sin_pos, telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
            Err(err) => return Err(err),
        }
    }

    // Phase 4b: Mid-schedule full-canvas refresh + late-emerging frozen-region drift check!
    if let Some(r_step) = reg_target.schedule.refresh_step
        && !reg_state.refresh_performed
        && cur_step == r_step
    {
        drop((bg_kv_mode, bg_kv_single));
        let x_full_r = match x_full_at_refresh.take() {
            Some(x_resumed) => x_resumed,
            None => {
                reg_state
                    .scatter_with_bg_at_sigma(req, &x_active, f64::from(sigmas_f32[r_step]))
                    .await?
            }
        };
        let x_full_r_host = req.readback(&x_full_r).await?.to_f32()?;
        let x_kv_capture_r = req
            .compute(&x_full_r, |ops, x| ops.cast(x, DType::Bf16))
            .await?;
        let (x_full_after_r_opt, fresh_bm, fresh_bs) = match run_klein_capture_bg_kv_step(
            req,
            cfg,
            attention,
            &x_full_r,
            r_step,
            sigmas_f32,
            mode,
            cos_pos,
            sin_pos,
            &reg_state.frozen_idx,
            img_tokens,
            true,
        )
        .await
        {
            Ok(res) => res,
            Err(err) if err.lacks_room_on_card() => {
                tracing::info!("FLUX.3 Klein RegionE mid-refresh bypassed due to VRAM room: {err}");
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    img_tokens,
                    reg_target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((reg_state, x_active, x_full_r_host, x_kv_capture_r));
                return finish_klein_full_canvas(
                    req, cfg, attention, sampler, x_full_r, r_step, mode, cos_pos, sin_pos, telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
            Err(err) => return Err(err),
        };
        drop(x_full_r);
        let x_full_after_r = x_full_after_r_opt.expect("refresh step computes next latent");

        // Re-evaluate `x0_hat` vs `z_src` on previously frozen tokens: unfreeze if drift emerged!
        let x_full_after_r_host = req.readback(&x_full_after_r).await?.to_f32()?;
        let x0_hat_r = estimate_x0_from_euler_step_f32(
            &x_full_r_host,
            &x_full_after_r_host,
            f64::from(sigmas_f32[r_step]),
            f64::from(sigmas_f32[r_step + 1]),
        )
        .map_err(|e| regione_author_err("flux3_klein::regione_refresh_x0_hat", e))?;
        drop((x_full_r_host, x_full_after_r_host));
        let z_src_host = read_klein_z_src_host(req, ref_latents, img_tokens).await?;
        let verdict = check_regione_refresh_drift(
            &x0_hat_r,
            &z_src_host,
            &reg_state.partition,
            reg_target.rows,
            reg_target.cols,
            cfg.in_channels,
            &reg_target.config,
        )
        .map_err(|e| regione_author_err("flux3_klein::regione_refresh_drift", e))?;
        drop((x0_hat_r, z_src_host));

        if let RegioneRefreshVerdict::Unfreeze {
            reason,
            frozen_mean_energy,
            frozen_subtle_fraction,
            late_core_tokens,
            ..
        } = verdict
        {
            tracing::info!(
                r_step,
                reason = reason.as_str(),
                frozen_mean_energy,
                frozen_subtle_fraction,
                late_core_tokens,
                "FLUX.3 Klein RegionE unfroze back to 100% full canvas at mid-schedule refresh"
            );
            drop((fresh_bm, fresh_bs, x_kv_capture_r, x_active));
            let stats = reg_state.partition.stats;
            drop(reg_state);

            if let Some(stage) = progress_stage {
                req.sampled(r_step + 1, total_steps, stage, true);
            }
            if matches!(req.check_yield_at_step(r_step, total_steps)?, YieldCheck::YieldNow) {
                return Ok(KleinRegioneOutcome::Paused {
                    latent: x_full_after_r,
                    next_step: r_step + 1,
                    total_steps,
                    regione_pause: Some(RegionePauseDevice {
                        meta: RegionePauseMeta::Bypassed {
                            reason,
                            stats,
                            unfrozen_at_refresh: true,
                        },
                        active_mask: None,
                        x_bg_anchor: None,
                        x_kv_capture: None,
                    }),
                });
            }
            let _ = req.maybe_yield(r_step, total_steps)?;
            let telem = RegioneTelemetry::unfrozen_at_refresh(
                &stats,
                reg_target.schedule.probe_steps,
                reg_target.schedule.pruned_steps_before_refresh(),
                reason,
            );
            return finish_klein_full_canvas(
                req,
                cfg,
                attention,
                sampler,
                x_full_after_r,
                r_step + 1,
                mode,
                cos_pos,
                sin_pos,
                telem,
                Some(RegionePauseMeta::Bypassed {
                    reason,
                    stats,
                    unfrozen_at_refresh: true,
                }),
            )
            .await;
        }

        // Stay pruned with freshly captured mid-schedule `bg_kv`!
        bg_kv_mode = fresh_bm;
        bg_kv_single = fresh_bs;
        reg_state.x_kv_capture = Some(x_kv_capture_r);
        reg_state.kv_capture_step = r_step;
        reg_state.refresh_performed = true;
        x_active = req
            .compute(&(&x_full_after_r, &reg_state.active_idx), |ops, (x, idx)| {
                ops.gather_rows(x, idx, 0)
            })
            .await?;
        drop(x_full_after_r);
        cur_step = r_step + 1;

        if let Some(stage) = progress_stage {
            req.sampled(cur_step, total_steps, stage, true);
        }
        if matches!(req.check_yield_at_step(r_step, total_steps)?, YieldCheck::YieldNow) {
            drop((bg_kv_mode, bg_kv_single));
            let full_paused = reg_state
                .scatter_with_bg_at_sigma(req, &x_active, f64::from(sigmas_f32[cur_step]))
                .await?;
            let pause_dev = reg_state.to_pause_device(false);
            return Ok(KleinRegioneOutcome::Paused {
                latent: full_paused,
                next_step: cur_step,
                total_steps,
                regione_pause: Some(pause_dev),
            });
        }
        let _ = req.maybe_yield(r_step, total_steps)?;
    }

    // Phase 4c: Pruned Phase 2 (`cur_step..total_steps`).
    if cur_step < total_steps {
        let x_active_backup = x_active.clone();
        let sub_p2 = build_klein_sub_sampler(
            sigmas_f32, cur_step, total_steps, total_steps, cfg.timestep_channels, cfg.flow_map,
            progress_stage,
        )?;
        match run_klein_pruned_sub_sample(
            req, cfg, attention, &sub_p2, x_active, mode, &reg_state, &bg_kv_mode, &bg_kv_single,
        )
        .await
        {
            Ok(SampleOutcome::Completed(lat)) => {
                drop(x_active_backup);
                x_active = lat;
            }
            Ok(SampleOutcome::Paused { state_tensors, next_step, total_steps }) => {
                drop((x_active_backup, bg_kv_mode, bg_kv_single));
                let act_paused = take_paused(state_tensors)?;
                let full_paused = reg_state
                    .scatter_with_bg_at_sigma(req, &act_paused, f64::from(sigmas_f32[next_step]))
                    .await?;
                let pause_dev = reg_state.to_pause_device(false);
                return Ok(KleinRegioneOutcome::Paused {
                    latent: full_paused,
                    next_step,
                    total_steps,
                    regione_pause: Some(pause_dev),
                });
            }
            Err(err) if err.lacks_room_on_card() => {
                tracing::info!("FLUX.3 Klein RegionE Phase-2 pruned graph bypassed due to VRAM room: {err}");
                drop((bg_kv_mode, bg_kv_single));
                let x_full_fallback = reg_state
                    .scatter_with_bg_at_sigma(req, &x_active_backup, f64::from(sigmas_f32[cur_step]))
                    .await?;
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    img_tokens,
                    reg_target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((x_active_backup, reg_state));
                return finish_klein_full_canvas(
                    req, cfg, attention, sampler, x_full_fallback, cur_step, mode, cos_pos,
                    sin_pos, telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
            Err(err) => return Err(err),
        }
    }

    // Phase 5: Scatter active tokens + exact `z_src_frozen` (sigma = 0.0) into full `[N, C]`.
    drop((bg_kv_mode, bg_kv_single));
    let final_latent = reg_state.scatter_with_bg_at_sigma(req, &x_active, 0.0).await?;
    let telem = RegioneTelemetry::pruned(
        &reg_state.partition.stats,
        reg_target.schedule.probe_steps,
        reg_target.schedule.pruned_step_count(),
        reg_state.refresh_performed,
    );
    Ok(KleinRegioneOutcome::Completed {
        latent: final_latent,
        regione: telem,
    })
}

/// Klein's schedule or, for a picture to start from, what's left of it at that `denoise`. An upscale takes one step, on purpose:
/// four took 15.9 s instead of 5.2 (4 MP, RTX PRO 4500), and nobody has shown a better picture (cr-668, cr-709).
fn klein_sampler(steps: usize, start_at: Option<f64>) -> Result<Sampler> {
    let full = Sampler::new(SamplerKind::Euler, Grid::flow_match_shifted(steps.max(1), FLUX3_ALPHA)?, PredictionKind::Velocity)?;
    match start_at {
        Some(denoise) => full.truncated(Truncation::InsertSigma(denoise as f32)),
        None => Ok(full),
    }
}

async fn run_klein_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &KleinResolvedLayout,
) -> Result<Image> {
    let cfg: Flux3KleinConfig = req.config(DIT_SLOT)?;
    let vae_cfg: AutoencoderKlConfig = req.config(VAE_SLOT)?;
    // INT8 as the profile has it: exact attention in the reference's, the text's and the outlier blocks made a step up to 5.3 % slower and
    // came no nearer to BF16 (4 of 12 pictures, RTX 4090, cr-709).
    let attention = req.dense_attention();
    let patch_px = vae_cfg.patch_px();
    let (rows, cols) = (layout.height / patch_px, layout.width / patch_px);
    let img_tokens = (rows as usize) * (cols as usize);
    let is_single_upscale_canvas =
        layout.upscale && layout.references.is_empty() && layout.init_artifact_id.is_some();
    let total_cond_refs = layout.references.len() + usize::from(is_single_upscale_canvas);
    let has_start_latent = layout.init_artifact_id.is_some() && layout.denoise < 1.0;
    let policy = KleinPrefixOptPolicy::for_profile(req.inference_profile());

    // Precompute deterministic flow schedule & sinusoidal timestep tables (shared by fresh + resume).
    let mut sampler = klein_sampler(layout.steps, has_start_latent.then_some(layout.denoise))?;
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

    // Resume fast path (`cr-497`): when `Invoke.resume_checkpoint` is present, skip Qwen3-VL
    // text encoding and AutoencoderKLFlux2 reference/init VAE encoding completely!
    let (
        start_step,
        init_f32,
        pos_embeds,
        pos_seq,
        neg_pair,
        ref_latents,
        ref_grids,
        ref_compressed_coords,
        primary_ref_rope_offset,
        latent_blend,
        outpaint_mask,
        raw_edit_source,
        resume_regione,
        sampler,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = decode_klein_resume_checkpoint(
            &resume_bytes,
            layout,
            &cfg,
            rows,
            cols,
            has_start_latent,
            total_cond_refs,
            sampler.num_steps(),
        )?;
        let init_f32 = req.import(ckpt.latent).await?;
        let pos_embeds = req.import(ckpt.pos_embeds).await?;
        let neg_pair = match (ckpt.neg_embeds, ckpt.meta.neg_seq) {
            (Some(neg_ht), Some(n_seq)) => Some((req.import(neg_ht).await?, n_seq)),
            _ => None,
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
            ckpt.next_step,
            init_f32,
            pos_embeds,
            ckpt.meta.pos_seq,
            neg_pair,
            ref_latents,
            ckpt.meta.ref_grids,
            ckpt.meta.ref_compressed_coords,
            ckpt.meta.primary_ref_rope_offset,
            latent_blend,
            ckpt.outpaint_mask,
            ckpt.edit_source,
            ckpt.regione,
            sampler,
        )
    } else {
        // 1. Prompt encoding (native on-device `qwen_lm::qwen3_vl` or host TE bridge).
        let (pos_embeds, pos_seq) =
            encode_klein_prompt(req, &layout.effective_prompt, cfg.joint_attention_dim, true).await?;
        req.tap("text.hidden", &pos_embeds)?;

        let neg_pair = if !cfg.flow_map && layout.guidance_scale > 1.0 {
            Some(
                encode_klein_prompt(req, &layout.negative_prompt, cfg.joint_attention_dim, false).await?,
            )
        } else {
            None
        };

        // 2. Unified `AutoencoderKLFlux2` encoding for references & optional upscale/img2img start.
        let interior_preserve = !layout.upscale
            && is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, total_cond_refs);
        let prep_refs = prepare_staged_image_references(
            req,
            layout,
            klein_ref_prep_policy(patch_px, vae_cfg.in_channels, interior_preserve),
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
        let mut ref_rgb_guides = prep_refs.rgb_guides;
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
            let ht = bytes_to_vae_f16_nchw(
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
                ref_rgb_guides.push(
                    SpatialRgbGuide::from_rgba8_for_vae(
                        &canvas_rgba,
                        layout.width as usize,
                        layout.height as usize,
                        vae_cfg.in_channels,
                        rows as usize,
                        cols as usize,
                    )
                    .map_err(|e| AuthorError::InvalidOp {
                        op: "flux3_klein::rgb_guide_init".into(),
                        detail: e.to_string(),
                    })?,
                );
            }
            if layout.denoise < 1.0 {
                start_latent = Some(encoded_canvas);
            }
        }

        let protect_first_ref =
            layout.has_edit_target || layout.edit_frame.is_some() || interior_preserve || layout.upscale;
        let source = prep_refs.overlap_tok_rect.filter(|_| interior_preserve && ref_grids.first() == Some(&(rows, cols)));
        let (ref_tensors, ref_compressed_coords, spatial_stats) = compress_staged_ref_latents(
            req,
            ref_tensors,
            &ref_grids,
            Some(&ref_rgb_guides),
            cfg.cond_in_channels,
            StagedRefLatentRank::Rank2,
            protect_first_ref,
            source,
            1,
            policy.spatial_prune.as_ref(),
            "flux3_klein::spatial_prune",
        )
        .await?;
        log_spatial_prune_stats(
            "FLUX.3 Klein", policy.spatial_prune.is_some(), &spatial_stats, !ref_rgb_guides.is_empty(),
        );

        let ref_latents = concat_optional_tensors(req, ref_tensors, 0).await?;

        // 3. Initial FP32 latent noise & rectified-flow early-step outpaint clamping.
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

        let (sampler, latent_blend) = if interior_preserve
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
            init_f32,
            pos_embeds,
            pos_seq,
            neg_pair,
            ref_latents,
            ref_grids,
            ref_compressed_coords,
            prep_refs.primary_ref_rope_offset,
            latent_blend,
            prep_refs.outpaint_mask,
            prep_refs.edit_source,
            None,
            sampler,
        )
    };
    let total_ref_tokens: usize = match ref_compressed_coords.as_deref() {
        Some(compressed) => validate_compressed_ref_coords(&ref_grids, compressed, 1)
            .map_err(|e| AuthorError::InvalidShape {
                op: "flux3_klein::compressed_refs".into(),
                detail: e.to_string(),
            })?,
        None => ref_grids.iter().map(|&(r, c)| (r as usize) * (c as usize)).sum(),
    };

    // 4. 4D interleaved RoPE tables + zero timestep embedding (deterministic CPU rebuild < 1 ms).
    let ref_specs: Vec<(u32, u32, u32, u32)> = ref_grids
        .iter()
        .enumerate()
        .map(|(idx, &(r, c))| {
            let (ro, co) = if idx == 0 {
                primary_ref_rope_offset.unwrap_or((0, 0))
            } else {
                (0, 0)
            };
            (r, c, ro, co)
        })
        .collect();
    let rope_pos = flux3_rope_tables_with_compressed_refs(
        rows,
        cols,
        pos_seq,
        &ref_specs,
        ref_compressed_coords.as_deref(),
        &cfg,
    )?;
    let (cos_pos, sin_pos) = import_rope_pair(req, &rope_pos, DType::F32).await?;
    let neg_rope = match neg_pair.as_ref() {
        Some((_, n_seq)) if *n_seq != pos_seq => {
            let rope_neg = flux3_rope_tables_with_compressed_refs(
                rows,
                cols,
                *n_seq,
                &ref_specs,
                ref_compressed_coords.as_deref(),
                &cfg,
            )?;
            Some(import_rope_pair(req, &rope_neg, DType::F32).await?)
        }
        Some(_) => Some((cos_pos.clone(), sin_pos.clone())),
        None => None,
    };
    let t_zero = req.import(timestep_sinusoidal_host_tensor(0.0, cfg.timestep_channels)?).await?;

    // 5. On-device FP32 denoising via resumable `req.sample_resumable(...)` with optional `cr-744`
    //    Level 2 `RegionE` Q-pruning + frozen BG KV on eligible multi-step in-place edits
    //    (16-step Turbo default and Base unguided!).
    req.stage(STAGE_DENOISING);
    let t_denoise0 = std::time::Instant::now();
    let interior_preserve_edit = !layout.upscale
        && !layout.references.is_empty()
        && is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, total_cond_refs);
    let regione_cfg = RegionePruneConfig::default();
    let sigmas_f64: Vec<f64> = sampler.sigmas().iter().map(|&s| f64::from(s)).collect();
    let primary_ref_eligible = layout.references.len() == 1
        && layout.references.first().is_some_and(|r0| {
            if r0.src_width == 0 || r0.src_height == 0 {
                return false;
            }
            let area_scale = ((f64::from(layout.width) * f64::from(layout.height))
                / (f64::from(r0.src_width) * f64::from(r0.src_height)))
            .sqrt();
            area_scale <= KEEP_MAX_UPSCALE
                && !aspect_ratio_mismatches(r0.src_width, r0.src_height, layout.width, layout.height)
        });
    let regione_eligible = policy.regione_q_pruning
        && !has_start_latent
        && latent_blend.is_none()
        && layout.single_ref_crop_box.is_none()
        && (cfg.flow_map || neg_pair.is_none())
        && primary_ref_eligible
        && should_apply_in_place_edit_snapback(
            layout.has_edit_target,
            layout.upscale,
            interior_preserve_edit,
            layout.edit_frame,
            !layout.references.is_empty(),
        )
        && !layout.edit_frame.is_some_and(|ef| ef.is_pure_crop() || ef.has_outpaint())
        && ref_grids.first().copied() == Some((rows, cols))
        && primary_ref_rope_offset.unwrap_or((0, 0)) == (0, 0)
        && ref_compressed_coords
            .as_deref()
            .and_then(|c| c.first())
            .and_then(|o| o.as_ref())
            .is_none()
        && ref_latents.is_some();
    let regione_target = regione_eligible
        .then(|| RegioneSchedule::plan(&sigmas_f64, &regione_cfg))
        .flatten()
        .map(|schedule| KleinRegioneTarget {
            rows: rows as usize,
            cols: cols as usize,
            schedule,
            config: regione_cfg,
        });

    let mut regione_telem: Option<RegioneTelemetry> = None;
    let mut paused_regione: Option<RegionePauseDevice<'_>> = None;
    let sample_outcome = if cfg.flow_map {
        let txt_in = req
            .reusable()
            .compute(&pos_embeds, |ops, pe| flux3_klein_project_text(ops, &cfg, pe))
            .await?;
        if let (Some(reg_target), Some(ref_lat)) = (regione_target, ref_latents.as_ref()) {
            let mode = KleinSingleStreamMode::FlowMap {
                t_zero: &t_zero,
                txt_in: &txt_in,
                ref_latents: Some(ref_lat),
            };
            match denoise_klein_regione(
                req, &cfg, &attention, &sampler, start_step, init_f32, mode, &cos_pos, &sin_pos,
                ref_lat, reg_target, resume_regione,
            )
            .await?
            {
                KleinRegioneOutcome::Completed { latent, regione } => {
                    regione_telem = Some(regione);
                    SampleOutcome::Completed(latent)
                }
                KleinRegioneOutcome::Paused {
                    latent,
                    next_step,
                    total_steps,
                    regione_pause,
                } => {
                    paused_regione = regione_pause;
                    SampleOutcome::Paused {
                        state_tensors: vec![latent],
                        next_step,
                        total_steps,
                    }
                }
            }
        } else {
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
        }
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
        } else if let (Some(reg_target), Some(ref_lat)) = (regione_target, ref_latents.as_ref()) {
            let mode = KleinSingleStreamMode::Cached {
                txt_hidden: &pos_cond[0],
                single_mod_txt: &pos_cond[1],
                ref_cached: ref_cached.as_ref().map(|(a, b)| (a, b)),
            };
            match denoise_klein_regione(
                req, &cfg, &attention, &sampler, start_step, init_f32, mode, &cos_pos, &sin_pos,
                ref_lat, reg_target, resume_regione,
            )
            .await?
            {
                KleinRegioneOutcome::Completed { latent, regione } => {
                    regione_telem = Some(regione);
                    SampleOutcome::Completed(latent)
                }
                KleinRegioneOutcome::Paused {
                    latent,
                    next_step,
                    total_steps,
                    regione_pause,
                } => {
                    paused_regione = regione_pause;
                    SampleOutcome::Paused {
                        state_tensors: vec![latent],
                        next_step,
                        total_steps,
                    }
                }
            }
        } else {
            req.sample_resumable(
                init_f32,
                start_step,
                &sampler,
                &pos_branch,
                |ops, x_f32, st, ((ph, pm, cp, sp, rc), lb)| {
                    let v = flux3_klein_cached_step_forward(
                        ops, &cfg, ops.cast(x_f32, DType::Bf16)?, st.tensor("t_sin")?, ph, pm, cp,
                        sp, rc, &attention,
                    )?;
                    apply_flow_outpaint_velocity(ops, v, x_f32, st, lb)
                },
            )
            .await?
        }
    };
    let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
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
            let meta = KleinResumeMeta {
                seed: layout.seed,
                rows,
                cols,
                pos_seq,
                neg_seq: neg_pair.as_ref().map(|(_, s)| *s),
                ref_grids,
                ref_compressed_coords,
                primary_ref_rope_offset,
                has_start_latent,
                regione: paused_regione.as_ref().map(|r| r.meta.clone()),
            };
            let mut w = StepCheckpointWriter::new(KLEIN_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_tensor(req, "latent", &cur_lat_t).await?;
            w.push_tensor(req, "pos_embeds", &pos_embeds).await?;
            w.push_opt_tensor(req, "neg_embeds", neg_pair.as_ref().map(|(t, _)| t)).await?;
            w.push_opt_tensor(req, "ref_latents", ref_latents.as_ref()).await?;
            w.push_flow_outpaint(req, latent_blend.as_ref()).await?;
            w.push_outpaint_artifacts(outpaint_mask.as_deref(), raw_edit_source.as_ref())?;
            w.push_regione_pause_state(req, paused_regione.as_ref()).await?;
            match w.finish_paused(req)? {}
        }
    };
    req.tap("latent.final", &final_latent)?;
    if let Some(ref r) = regione_telem {
        tracing::info!(
            resumed = start_step > 0,
            start_step,
            flow_map = cfg.flow_map,
            steps = sampler.num_steps(),
            regione_pruned = r.regione_pruned,
            regione_unfrozen_at_refresh = r.unfrozen_at_refresh,
            regione_probe_steps = r.probe_steps,
            regione_probe_sigma = r.probe_sigma,
            regione_raw_active_tokens = r.raw_active_tokens,
            regione_dilated_active_tokens = r.dilated_active_tokens,
            active_tokens = r.active_tokens,
            bucket_tokens = r.bucket_tokens,
            total_tokens = r.total_tokens,
            regione_pruned_steps = r.pruned_steps,
            regione_refresh = r.refresh_performed,
            bypass_reason = r.bypass_reason.map_or("none", RegioneBypassReason::as_str),
            regione_global_mean_shift = r.global_mean_shift,
            regione_max_channel_mean_shift = r.max_channel_mean_shift,
            regione_max_quadrant_mean_shift = r.max_quadrant_mean_shift,
            regione_quadrant_contrast_shift = r.quadrant_contrast_shift,
            regione_radial_contrast_shift = r.radial_contrast_shift,
            regione_ring_p50_energy = r.ring_p50_energy,
            regione_inactive_mean_energy = r.inactive_mean_energy,
            regione_p50_energy = r.p50_energy,
            regione_max_cell_energy = r.max_cell_energy,
            denoise_ms = format_args!("{denoise_ms:.1}"),
            "FLUX.3 Klein Level 2 RegionE Q-pruning telemetry"
        );
    }

    // 6. Unified `AutoencoderKLFlux2` decode + optional masked edit preservation / crop + WebP encode.
    req.stage(STAGE_DECODING);
    let rgb_host = decode_flux2_tokens_adaptive(
        req, &final_latent, rows as usize, cols as usize, VAE_SLOT, &vae_cfg,
    )
    .await?;
    let mut rgba_full = decoded_host_tensor_to_rgba8(
        &rgb_host, vae_cfg.out_channels, layout.width, layout.height, "flux3_klein::decode",
    )?;
    let interior_preserve_post = !layout.upscale
        && !layout.references.is_empty()
        && is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, total_cond_refs);
    let (rgba_out, out_w, out_h) = if let (Some(mask), Some(canvas), Some(frame), Some(source)) =
        (&outpaint_mask, &raw_edit_source, &layout.edit_frame, layout.references.first())
    {
        let paste = outpaint_paste_allowed(
            Some(mask), frame, source.src_width, source.src_height, layout.width, layout.height,
        );
        paste_original_rgba8(&mut rgba_full, canvas, mask, paste).map_err(|e| AuthorError::InvalidOp {
            op: "flux3_klein::paste_original".into(),
            detail: e.to_string(),
        })?;
        crop_rgba8_box(rgba_full, layout.width, layout.height, layout.single_ref_crop_box)
    } else {
        let (cropped, cw, ch) =
            crop_rgba8_box(rgba_full, layout.width, layout.height, layout.single_ref_crop_box);
        let snapped = maybe_apply_in_place_edit_snapback_rgba8(
            req,
            cropped,
            cw,
            ch,
            InPlaceEditSnapback {
                has_edit_target: layout.has_edit_target,
                upscale: layout.upscale,
                interior_preserve: interior_preserve_post,
                edit_frame: layout.edit_frame,
                primary_ref_artifact_id: layout.references.first().map(|r| r.artifact_id.as_str()),
                model_label: "flux.3-klein",
            },
        )
        .await?;
        (snapped, cw, ch)
    };
    req.set_output_meta("steps", serde_json::json!(layout.steps));
    req.set_output_meta("guidance", serde_json::json!(layout.guidance_scale));
    finish_rgba8_webp_output(req, rgba_out, out_w, out_h, None).await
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
        common: ImageDitRequestInput,
        boxes: &BTreeMap<String, Vec<f64>>,
        regions: Option<&[serde_json::Value]>,
    ) -> strassen_model::Result<Self> {
        let regions = regions.map(parse_flux3_regions).transpose().map_err(ModelError::InvalidInput)?.unwrap_or_default();
        Ok(Self { common, boxes: boxes.clone(), regions })
    }

    fn from_generate(i: &GenerateInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, false, i.edit_frame.as_ref().map(catalog_edit_frame));
        (c.steps, c.guidance, c.negative_prompt) = (i.steps, i.guidance, i.negative_prompt.clone());
        Self::build(c, &i.boxes, i.regions.as_deref())
    }
    fn from_turbo(i: &GenerateTurboInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, true, i.edit_frame.as_ref().map(catalog_edit_frame));
        c.steps = i.steps;
        Self::build(c, &i.boxes, i.regions.as_deref())
    }
    fn from_image(i: &ImageInput) -> strassen_model::Result<Self> {
        let c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels as f64), i.seed, i.turbo, i.edit_frame.as_ref().map(catalog_edit_frame));
        Self::build(c, &i.boxes, i.regions.as_deref())
    }
    fn from_upscale(i: &UpscaleInput) -> Self {
        Self {
            common: ImageDitRequestInput {
                megapixels: Some(i.megapixels as f64), seed: i.seed,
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
    let mut effective_prompt = resolve_flux3_effective_prompt(
        &spec.common.prompt.text, &boxes_vec, !ref_media.is_empty(), &spec.regions,
    );
    let is_single_upscale_canvas = spec.common.upscale && ref_media.is_empty() && spec.common.init_image.is_some();
    let total_cond_refs = ref_media.len() + usize::from(is_single_upscale_canvas);

    let interior_preserve = !spec.common.upscale
        && settle_pure_outpaint(&mut spec.common.edit_frame, &mut effective_prompt, total_cond_refs, "image 1");
    let mut planned = plan_image_dit_geometry(
        ImageDitGeometryPolicy {
            model_name: "FLUX.3 Klein", ref_id_prefix: "klein_ref", init_id_prefix: "klein_init",
            canvas: FLUX3_CANVAS, block_inheritance: has_placed_refs,
            inherits_target: spec.common.upscale || has_edit_target || spec.common.init_image.is_some(),
            has_edit_target, fallback_ref_dims: None,
        },
        &spec.common, &ref_media, dim_overrides, is_staged,
        |idx, sw, sh, ew, eh, ef| {
            if let Some(active_ef) = active_primary_edit_frame(idx, spec.common.upscale, has_edit_target, ef, (sw, sh), (ew, eh)) {
                if active_ef.has_outpaint() && !interior_preserve {
                    let place = plan_unpadded_overlap_placement(sw, sh, ew, eh, &active_ef, FLUX3_PATCH_PX)
                        .map_err(ModelError::InvalidInput)?;
                    return Ok(place.dst_dims());
                }
                return prepared_reference_dims(ew, eh, total_cond_refs)
                    .map_err(|e| ModelError::InvalidInput(e.to_string()));
            }
            prepared_reference_dims(sw, sh, total_cond_refs).map_err(|e| ModelError::InvalidInput(e.to_string()))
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

    let edit_preserve = !spec.common.upscale
        && (interior_preserve
            || (total_cond_refs == 0
                && planned.edit_frame.is_some_and(|ef| {
                    ef.has_outpaint()
                        && (ef.preserve_interior || is_blank_edit_prompt(&effective_prompt))
                })));
    let steps = bounded_steps(spec.common.steps, default_steps(&meta.variant_name, spec.common.turbo), FLUX3_BASE_MAX_STEPS as i64)?;
    let guidance_scale = image_guidance(spec.common.guidance, default_guidance(&meta.variant_name, spec.common.turbo))?;
    let upscale_denoise = spec.common.upscale.then_some(denoise);
    const DEFAULT_TEXT_TOKEN_BUDGET: u32 = 512;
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
    vae_slot_mount(VAE_SLOT, DIT_SLOT, |store, slot, ckpt, comp| {
        mount_autoencoder_kl_slot(store, slot, ckpt, comp)
            .map_err(|e| ModelError::Weights(format!("mount AutoencoderKLFlux2 slot `{slot}`: {e}")))
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering FLUX.3 Klein's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &FLUX3_KLEIN_SPEC,
        BoundaryWirePolicy::image_dit_single(),
        flux2_vae_mount(),
        Flux3KleinConfig::from_config,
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
    use strassen_model::diffusion::{
        PreparedImageRefRgba, bytes_to_vae_bf16_nchw, prepare_image_reference_rgba,
    };

    use crate::config::{FLUX3_BASE_DEFAULT_STEPS, FLUX3_TURBO_DEFAULT_STEPS};
    use crate::layout::resolve_flux3_klein_size;
    use crate::model::{derive_manifest_from_author_forward, flux3_rope_tables};

    fn prepare_klein_reference_rgba(
        rgba: &[u8],
        src_dims: (u32, u32),
        idx: usize,
        layout: &KleinResolvedLayout,
        edit_frame: Option<EditFrame>,
        total_cond_refs: usize,
        patch_px: u32,
    ) -> Result<PreparedImageRefRgba> {
        let interior_preserve = !layout.upscale
            && is_pure_outpaint(edit_frame, &layout.effective_prompt, total_cond_refs);
        prepare_image_reference_rgba(
            rgba,
            src_dims,
            idx,
            layout,
            edit_frame,
            klein_ref_prep_policy(patch_px, 4, interior_preserve),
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

        let dist_manifest =
            derive_manifest_from_author_forward(&Flux3KleinConfig::distilled()).unwrap();
        let base_manifest =
            derive_manifest_from_author_forward(&Flux3KleinConfig::base()).unwrap();
        assert_eq!(dist_manifest.weights.len(), 359);
        assert_eq!(base_manifest.weights.len(), 357);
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

            // Workflow (1) Pure Outpainting (`preserve_interior: true`) sets `edit_preserve`;
            // Workflow (2) edit-with-outpainting (`preserve_interior: false` + non-empty prompt)
            // and pure crop do not.
            let pure_outpaint = json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0, "preserve_interior": true});
            let outpaint_hints = pkg
                .prepare_invocation(ep, json!({"prompt": "extend sky", "edit_frame": &pure_outpaint}), &meta, None)
                .unwrap();
            assert_eq!(outpaint_hints.features.get("edit_preserve"), Some(&json!(true)));
            let outpaint_layout = outpaint_hints.prepared_state::<KleinResolvedLayout>().unwrap();
            assert_eq!(
                outpaint_layout.edit_frame,
                Some(EditFrame::rect(-0.5, 0.0, 2.0, 1.0).with_preserve_interior(true))
            );

            let edit_outpaint_hints = pkg
                .prepare_invocation(ep, json!({"prompt": "replace studio with dungeon", "edit_frame": &outpaint}), &meta, None)
                .unwrap();
            assert!(edit_outpaint_hints.features.get("edit_preserve").is_none());

            let crop_hints = pkg
                .prepare_invocation(ep, json!({"prompt": "tight crop", "edit_frame": &crop}), &meta, None)
                .unwrap();
            assert!(crop_hints.features.get("edit_preserve").is_none());
            let crop_layout = crop_hints.prepared_state::<KleinResolvedLayout>().unwrap();
            assert_eq!(crop_layout.edit_frame, Some(EditFrame::rect(0.25, 0.25, 0.5, 0.5)));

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

        // 1. Workflow (1) Pure Outpainting (`preserve_interior: true`) inherits 2:1 framed aspect
        //    ratio and sets `edit_preserve`.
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
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0, "preserve_interior": true}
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
        // Under `cr-584` + `cr-665`, Workflow (2) multi-ref edits disable `edit_preserve` interior
        // locking/pasting AND size reference 0 to its exact `FLUX3_PATCH_PX`-aligned overlap
        // sub-rectangle inside the expanded target canvas (`1440x1440` inside `2880x1440`).
        assert!(multi_hints.features.get("edit_preserve").is_none());
        let expected_multi_prep = plan_unpadded_overlap_placement(
            1024,
            1024,
            expected_4mp_wide.0,
            expected_4mp_wide.1,
            &EditFrame::rect(-0.5, 0.0, 2.0, 1.0),
            FLUX3_PATCH_PX,
        )
        .unwrap()
        .dst_dims();
        assert_eq!(expected_multi_prep, (1440, 1440));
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
        let ef_outpaint = EditFrame::rect(-0.5, 0.0, 2.0, 1.0).with_preserve_interior(true);
        let ef_edit_outpaint = EditFrame::rect(-0.5, 0.0, 2.0, 1.0);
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
        // Under `cl-1463` + `cr-584`:
        // - Workflow (1) single-ref pure outpaint (`preserve_interior: true` or blank prompt) uses
        //   rectified-flow `LatentEarly` (`overlap_tok_rect`), and gets the original back at the end (`edit_source`, `cr-629`).
        // - Workflow (2) multi-ref edits AND prompt-driven edits (`preserve_interior: false`)
        //   disable BOTH `LatentEarly` and `PixelPaste` and keep reference 0 cleanly unpadded.
        assert_eq!(prep_out.overlap_tok_rect, Some((2, 0, 4, 4)));
        assert!(prep_out.edit_source.is_some());
        let mut blank_prompt_layout = test_layout.clone();
        blank_prompt_layout.effective_prompt = String::new();
        let prep_blank = prepare_klein_reference_rgba(
            &striped, (sw, sh), 0, &blank_prompt_layout, Some(ef_edit_outpaint), 1, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert_eq!(prep_blank.overlap_tok_rect, Some((2, 0, 4, 4)), "blank single-ref outpaint uses Workflow (1) LatentEarly");

        let prep_multi = prepare_klein_reference_rgba(
            &striped, (sw, sh), 0, &test_layout, Some(ef_outpaint), 2, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert!(prep_multi.overlap_tok_rect.is_none(), "multi-ref must disable LatentEarly");
        assert!(prep_multi.edit_source.is_none(), "multi-ref must disable PixelPaste");
        assert!(prep_multi.outpaint_mask.is_none(), "multi-ref must not pad/mask reference 0");
        assert_eq!((prep_multi.width, prep_multi.height), (64, 64));
        assert_eq!(prep_multi.primary_ref_rope_offset, Some((0, 2)));
        let mut interior_layout = test_layout.clone();
        interior_layout.effective_prompt =
            "Replace the grey studio background with a dark stone dungeon and remove watermarks".into();
        let prep_interior = prepare_klein_reference_rgba(
            &striped, (sw, sh), 0, &interior_layout, Some(ef_edit_outpaint), 1, FLUX3_PATCH_PX,
        )
        .unwrap();
        assert!(prep_interior.overlap_tok_rect.is_none(), "Workflow (2) interior edit must disable LatentEarly");
        assert!(prep_interior.edit_source.is_none(), "Workflow (2) interior edit must disable PixelPaste");
        assert!(prep_interior.outpaint_mask.is_none(), "Workflow (2) interior edit must not pad reference 0");
        assert_eq!((prep_interior.width, prep_interior.height), (64, 64));
        assert_eq!(prep_interior.primary_ref_rope_offset, Some((0, 2)));
        let center_px = &prep_out.rgba[(32 * 128 + 64) * 4..(32 * 128 + 64) * 4 + 4];
        assert!(center_px[1] > 200 && center_px[0] < 40 && center_px[2] < 40 && center_px[3] == 255, "center overlap should stay opaque green: {center_px:?}");

        test_layout.width = 64;
        test_layout.height = 128;
        test_layout.rows = 8;
        test_layout.cols = 4;
        let ef_crop = EditFrame::rect(0.25, 0.0, 0.5, 1.0);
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

    /// Of a canvas of 4×6 patches an extended picture gives the model the source's 2×3 alone, each with its place on the canvas (cr-629). None
    /// is thinned out, though a flat wall is just what the thinning drops.
    #[test]
    fn an_extended_picture_gives_the_model_the_sources_patches_alone() {
        use strassen::author::CheckpointWeightStore;
        use strassen_model::{HostAuthorSession, LocalRunHarness};

        for prune in [None, Some(SpatialRefPruneConfig::conservative())] {
            let mut harness = LocalRunHarness::new();
            let store = Arc::new(CheckpointWeightStore::new());
            let mut host = HostAuthorSession::open_cpu(Arc::clone(&harness.engine), store).unwrap();
            let mut env = harness.env();
            let (first, places) = host
                .run_request(&mut env, 1, move |req| {
                    Box::pin(async move {
                        let canvas: Vec<f32> = (0..24).flat_map(|patch| [patch as f32, 1.0]).collect();
                        let refs = vec![
                            req.import(HostTensor::from_f32(&canvas, [24, 2])?).await?,
                            req.import(HostTensor::from_f32(&[2.0; 8], [4, 2])?).await?,
                        ];
                        let wall = |rows: usize, cols: usize| {
                            SpatialRgbGuide::from_rgb8(&vec![255u8; rows * cols * 16 * 16 * 3], cols * 16, rows * 16, rows, cols).unwrap()
                        };
                        let (refs, places, _) = compress_staged_ref_latents(
                            req,
                            refs,
                            &[(4, 6), (2, 2)],
                            Some(&[wall(4, 6), wall(2, 2)]),
                            2,
                            StagedRefLatentRank::Rank2,
                            true,
                            Some((1, 1, 3, 2)),
                            1,
                            prune.as_ref(),
                            "flux3_klein::spatial_prune",
                        )
                        .await?;
                        Ok((req.readback(&refs[0]).await?.to_f32()?, places.unwrap()))
                    })
                })
                .unwrap();
            assert_eq!(first, [7.0, 1.0, 8.0, 1.0, 9.0, 1.0, 13.0, 1.0, 14.0, 1.0, 15.0, 1.0]);
            assert_eq!(places[0].as_deref(), Some(&[(1.0, 1.0), (1.0, 2.0), (1.0, 3.0), (2.0, 1.0), (2.0, 2.0), (2.0, 3.0)][..]));
        }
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
                let mut env = harness.env();
                host.run_request(&mut env, 1, move |req| {
                    Box::pin(async move {
                        let ht_a = bytes_to_vae_bf16_nchw(&img_a, 4, cfg.in_channels, 8, 8, "test::enc_a")?;
                        let ht_b = bytes_to_vae_bf16_nchw(&img_b, 4, cfg.in_channels, 8, 8, "test::enc_b")?;
                        assert_eq!(ht_a.shape(), &[1, channels, 8, 8]);
                        let t_a = encode_flux2_rgb_adaptive(req, ht_a, VAE_SLOT, &cfg).await?;
                        let t_b = encode_flux2_rgb_adaptive(req, ht_b, VAE_SLOT, &cfg).await?;
                        assert_eq!(t_a.shape(), &[4, 16]);
                        let dh = decode_flux2_tokens_adaptive(req, &t_a, 2, 2, VAE_SLOT, &cfg).await?;
                        let va = req.readback(&t_a).await?.to_f32()?;
                        let vb = req.readback(&t_b).await?.to_f32()?;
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
        //    decodes native 4-ch RGBA with A=64, and only opaque pixels of the original go back into it.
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
        let mut pasted = dec4;
        paste_original_rgba8(&mut pasted, &edit_src, &[0u8; 8 * 8], true).unwrap();
        for (i, px) in pasted.chunks_exact(4).enumerate() {
            assert_eq!(px, [240, 20, 20, if i % 8 < 4 { 255 } else { 64 }]);
        }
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
        let mut tiny_cfg = Flux3KleinConfig::base();
        tiny_cfg.in_channels = 4;
        tiny_cfg.cond_in_channels = 4;
        tiny_cfg.joint_attention_dim = 4;

        let make_layout = |seed: u64, guidance: f32, upscale: bool| {
            let mut l = package()
                .prepare_invocation(
                    "generate",
                    json!({"prompt": "fox", "width": 64, "height": 64, "seed": seed, "guidance": guidance}),
                    &PrepareMeta::default(),
                    None,
                )
                .unwrap()
                .prepared_state::<KleinResolvedLayout>()
                .unwrap()
                .as_ref()
                .clone();
            l.width = 2;
            l.height = 2;
            l.upscale = upscale;
            l
        };

        let latent = HostTensor::from_f32(&[0.25_f32, -0.5, 1.5, -2.0, 0.1, 0.2, 0.3, 0.4], [2, 4])
            .unwrap();
        let pos = HostTensor::from_f32_as(&[1.0_f32; 12], [3, 4], DType::Bf16).unwrap();

        // 1. Minimal T2I checkpoint (no CFG neg, no refs, no outpaint).
        let mut w_t2i = StepCheckpointWriter::new(
            KLEIN_CHECKPOINT_KIND,
            2,
            8,
            KleinResumeMeta {
                seed: 42,
                rows: 2,
                cols: 1,
                pos_seq: 3,
                neg_seq: None,
                ref_grids: vec![],
                ref_compressed_coords: None,
                primary_ref_rope_offset: None,
                has_start_latent: false,
                regione: None,
            },
        );
        w_t2i.push_host_tensor("latent", latent.clone()).unwrap();
        w_t2i.push_host_tensor("pos_embeds", pos.clone()).unwrap();
        let raw_t2i = w_t2i.finish().unwrap();

        let t2i_layout = make_layout(42, 1.0, false);
        let dec_t2i = decode_klein_resume_checkpoint(
            &raw_t2i, &t2i_layout, &tiny_cfg, 2, 1, false, 0, 8,
        )
        .unwrap();
        assert_eq!((dec_t2i.next_step, dec_t2i.meta.seed), (2, 42));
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

        let mut w_full = StepCheckpointWriter::new(
            KLEIN_CHECKPOINT_KIND,
            5,
            20,
            KleinResumeMeta {
                seed: 99,
                rows: 2,
                cols: 1,
                pos_seq: 3,
                neg_seq: Some(2),
                ref_grids: vec![(2, 1), (2, 1)],
                ref_compressed_coords: None,
                primary_ref_rope_offset: None,
                has_start_latent: true,
                regione: None,
            },
        );
        w_full.push_host_tensor("latent", latent.clone()).unwrap();
        w_full.push_host_tensor("pos_embeds", pos.clone()).unwrap();
        w_full.push_host_tensor("neg_embeds", neg.clone()).unwrap();
        w_full.push_host_tensor("ref_latents", refs.clone()).unwrap();
        w_full
            .push_flow_outpaint_host(Some((z0.clone(), eps0.clone(), kw.clone())))
            .unwrap();
        w_full
            .push_outpaint_artifacts(Some(&mask), Some(&edit_src))
            .unwrap();
        let raw_full = w_full.finish().unwrap();

        let mut cfg_layout = package()
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": {
                        "text": "extend <r0> with <r1>",
                        "references": { "r0": "img0", "r1": "img1" }
                    },
                    "width": 64,
                    "height": 64,
                    "seed": 99,
                    "guidance": 4.0,
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<KleinResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        cfg_layout.width = 2;
        cfg_layout.height = 2;
        let dec_full = decode_klein_resume_checkpoint(
            &raw_full, &cfg_layout, &tiny_cfg, 2, 1, true, 2, 20,
        )
        .unwrap();
        assert_eq!(dec_full.next_step, 5);
        assert_eq!(dec_full.meta.neg_seq, Some(2));
        assert_eq!(dec_full.meta.ref_grids, vec![(2, 1), (2, 1)]);

        // 2b. Workflow (2) `primary_ref_rope_offset` round-trips cleanly and rejects out-of-bounds
        //     offsets fail-closed (`cr-665`).
        let lat_2x2 = HostTensor::from_f32(&[0.25_f32; 16], [4, 4]).unwrap();
        let ref_1x1 = HostTensor::from_f32_as(&[0.5_f32; 8], [2, 4], DType::Bf16).unwrap();
        let make_wf2_ckpt = |offset: Option<(u32, u32)>| {
            let mut w = StepCheckpointWriter::new(
                KLEIN_CHECKPOINT_KIND,
                2,
                20,
                KleinResumeMeta {
                    seed: 99,
                    rows: 2,
                    cols: 2,
                    pos_seq: 3,
                    neg_seq: Some(2),
                    ref_grids: vec![(1, 1), (1, 1)],
                    ref_compressed_coords: None,
                    primary_ref_rope_offset: offset,
                    has_start_latent: false,
                    regione: None,
                },
            );
            w.push_host_tensor("latent", lat_2x2.clone()).unwrap();
            w.push_host_tensor("pos_embeds", pos.clone()).unwrap();
            w.push_host_tensor("neg_embeds", neg.clone()).unwrap();
            w.push_host_tensor("ref_latents", ref_1x1.clone()).unwrap();
            w.finish().unwrap()
        };
        let dec_wf2 = decode_klein_resume_checkpoint(
            &make_wf2_ckpt(Some((1, 1))), &cfg_layout, &tiny_cfg, 2, 2, false, 2, 20,
        )
        .unwrap();
        assert_eq!(dec_wf2.meta.primary_ref_rope_offset, Some((1, 1)));
        assert!(dec_wf2.latent_blend.is_none());
        assert!(dec_wf2.outpaint_mask.is_none());
        assert!(
            decode_klein_resume_checkpoint(
                &make_wf2_ckpt(Some((1, 2))), &cfg_layout, &tiny_cfg, 2, 2, false, 2, 20,
            )
            .is_err(),
            "out-of-bounds primary_ref_rope_offset must fail closed"
        );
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

        // 3. Truncated bytes and fail-closed resume mismatches must reject cleanly.
        assert!(
            decode_klein_resume_checkpoint(
                &raw_t2i[..raw_t2i.len() - 3], &t2i_layout, &tiny_cfg, 2, 1, false, 0, 8,
            )
            .is_err()
        );
        assert!(
            decode_klein_resume_checkpoint(&raw_t2i, &t2i_layout, &tiny_cfg, 4, 1, false, 0, 8)
                .is_err()
        );
        assert!(
            decode_klein_resume_checkpoint(&raw_t2i, &t2i_layout, &tiny_cfg, 2, 1, true, 0, 8)
                .is_err()
        );
        assert!(
            decode_klein_resume_checkpoint(&raw_t2i, &t2i_layout, &tiny_cfg, 2, 1, false, 0, 12)
                .is_err()
        );
        // Plain T2I (no refs/edit_frame), multi-ref without edit_frame, and upscale must all reject outpaint artifacts.
        let plain_no_edit_layout = make_layout(99, 4.0, false);
        assert!(
            decode_klein_resume_checkpoint(&raw_full, &plain_no_edit_layout, &tiny_cfg, 2, 1, true, 2, 20)
                .is_err(),
            "plain T2I request must reject outpaint/latent_blend artifacts in checkpoint"
        );
        let mut refs_no_edit_frame = cfg_layout.clone();
        refs_no_edit_frame.edit_frame = None;
        assert!(
            decode_klein_resume_checkpoint(&raw_full, &refs_no_edit_frame, &tiny_cfg, 2, 1, true, 2, 20)
                .is_err(),
            "multi-ref request without edit_frame must reject outpaint/latent_blend artifacts in checkpoint"
        );
        let mut upscale_layout = cfg_layout.clone();
        upscale_layout.upscale = true;
        assert!(
            decode_klein_resume_checkpoint(&raw_full, &upscale_layout, &tiny_cfg, 2, 1, true, 2, 20)
                .is_err(),
            "upscale must reject outpaint/latent_blend artifacts in checkpoint"
        );
    }

    #[test]
    fn flux3_klein_prefix_opt_policy_matches_spatial_prune_profiles() {
        assert_eq!(KleinPrefixOptPolicy::for_profile(InferenceProfile::Exact).spatial_prune, None);
        assert!(!KleinPrefixOptPolicy::for_profile(InferenceProfile::Exact).regione_q_pruning);
        assert_eq!(KleinPrefixOptPolicy::for_profile(InferenceProfile::Quality).spatial_prune, None);
        assert_eq!(
            KleinPrefixOptPolicy::for_profile(InferenceProfile::Fast).spatial_prune,
            Some(SpatialRefPruneConfig::default())
        );
        assert_eq!(
            KleinPrefixOptPolicy::for_profile(InferenceProfile::Aggressive).spatial_prune,
            Some(SpatialRefPruneConfig::aggressive())
        );
        assert_eq!(KleinPrefixOptPolicy::default().spatial_prune, None);
    }

    #[test]
    fn klein_workflow2_unpadded_placement_aligns_4d_rope_and_pure_crop_multi_ref() {
        use crate::config::FLUX3_IMAGE_ROPE_SCALE;
        use crate::model::flux3_4d_positions_with_compressed_refs;

        let mut base_layout = package()
            .prepare_invocation(
                "image",
                json!({
                    "prompt": "Swap the person in <r0> with <r1> inside a stone dungeon",
                    "width": 128,
                    "height": 64
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<KleinResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        base_layout.has_edit_target = true;

        // 1. Workflow (2) Edit + Canvas Expansion across all 5 outpaint geometries:
        //    ZERO padding, ZERO outpaint_mask, ZERO LatentEarly, exact overlap sub-rect dims,
        //    and 4D RoPE `(h, w)` coordinates of ref 0 match the exact target canvas patches!
        let cases = [
            ("symmetric", EditFrame::rect(-0.25, 0.0, 1.50, 1.0), 64u32, 64u32, 96u32, 64u32),
            ("right_only", EditFrame::rect(0.0, 0.0, 1.50, 1.0), 64, 64, 96, 64),
            ("left_only", EditFrame::rect(-0.50, 0.0, 1.50, 1.0), 64, 64, 96, 64),
            ("zoom_4side", EditFrame::rect(-0.25, -0.25, 1.50, 1.50), 64, 64, 96, 96),
            ("crop_plus_outpaint", EditFrame::rect(0.20, 0.0, 1.20, 1.0), 100, 100, 192, 160),
        ];
        for (name, ef, sw, sh, tw, th) in cases {
            let mut l = base_layout.clone();
            l.width = tw;
            l.height = th;
            l.rows = th / FLUX3_PATCH_PX;
            l.cols = tw / FLUX3_PATCH_PX;
            l.edit_frame = Some(ef);
            let rgba = vec![40u8, 190, 60, 255].repeat((sw * sh) as usize);
            let prep = prepare_klein_reference_rgba(&rgba, (sw, sh), 0, &l, Some(ef), 3, FLUX3_PATCH_PX).unwrap();
            assert!(prep.outpaint_mask.is_none(), "{name}: no mask in Workflow (2)");
            assert!(prep.overlap_tok_rect.is_none(), "{name}: no LatentEarly in Workflow (2)");
            assert!(prep.edit_source.is_none(), "{name}: no PixelPaste in Workflow (2)");
            let (ro, co) = prep.primary_ref_rope_offset.expect("shifted RoPE offset");
            let (rr, rc) = (prep.height / FLUX3_PATCH_PX, prep.width / FLUX3_PATCH_PX);
            assert!(ro + rr <= l.rows && co + rc <= l.cols, "{name}: ref0 sub-rect fits inside target");
            let txt_tokens = 4usize;
            let ref_specs = vec![(rr, rc, ro, co), (4, 4, 0, 0)];
            let coords = flux3_4d_positions_with_compressed_refs(
                l.rows, l.cols, txt_tokens, &ref_specs, None, FLUX3_IMAGE_ROPE_SCALE,
            )
            .unwrap();
            let img_tokens = (l.rows as usize) * (l.cols as usize);
            let ref0_start = img_tokens + txt_tokens;
            for r in 0..(rr as usize) {
                for c in 0..(rc as usize) {
                    let ref_pos = &coords[ref0_start + r * (rc as usize) + c];
                    let tgt_pos = &coords[(ro as usize + r) * (l.cols as usize) + (co as usize + c)];
                    assert_eq!(
                        (ref_pos[1].to_bits(), ref_pos[2].to_bits()),
                        (tgt_pos[1].to_bits(), tgt_pos[2].to_bits()),
                        "{name}: Klein ref0 ({r},{c}) 4D RoPE must match target ({},{})",
                        ro as usize + r,
                        co as usize + c
                    );
                    assert_eq!(ref_pos[3], -1.0);
                }
            }
            // Ref 2 stays unshifted on layer -2.
            let ref1_pos = &coords[ref0_start + (rr as usize) * (rc as usize)];
            assert_eq!(ref1_pos.as_slice(), &[0.0, 0.0, 0.0, -2.0]);
        }

        // 2. Multi-ref pure crop (`{x: 0.20, y: 0.05, w: 0.55, h: 0.65}`): clean crop with zero
        //    stretch, zero outpaint mask, and `primary_ref_rope_offset == None`.
        let pure_crop = EditFrame::rect(0.20, 0.05, 0.55, 0.65);
        let mut l_crop = base_layout;
        l_crop.width = 96;
        l_crop.height = 112;
        l_crop.rows = 7;
        l_crop.cols = 6;
        l_crop.edit_frame = Some(pure_crop);
        let mut img = Vec::with_capacity(100 * 100 * 4);
        for y in 0..100u32 {
            for x in 0..100u32 {
                let inside = (20..75).contains(&x) && (5..70).contains(&y);
                img.extend_from_slice(if inside { &[20, 220, 40, 255] } else { &[220, 20, 20, 255] });
            }
        }
        let prep_crop = prepare_klein_reference_rgba(&img, (100, 100), 0, &l_crop, Some(pure_crop), 3, FLUX3_PATCH_PX).unwrap();
        assert!(prep_crop.outpaint_mask.is_none());
        assert!(prep_crop.overlap_tok_rect.is_none());
        assert!(prep_crop.primary_ref_rope_offset.is_none());
        let mid = (((prep_crop.height / 2) * prep_crop.width + prep_crop.width / 2) * 4) as usize;
        assert!(prep_crop.rgba[mid + 1] > 200 && prep_crop.rgba[mid] < 40, "cropped interior must stay green");
    }

    #[test]
    fn an_upscale_takes_one_step() {
        use cozy_plugin_spec::ModelInputs as _;
        let asked = UpscaleInput::from_wire_value(json!({"image": "img0"})).unwrap();
        assert_eq!(asked.denoise, FLUX3_UPSCALE_DEFAULT_DENOISE);
        let sampler = klein_sampler(FLUX3_TURBO_DEFAULT_STEPS, Some(asked.denoise)).unwrap();
        assert_eq!(sampler.sigmas(), [asked.denoise as f32, 0.0]);
        assert_eq!(klein_sampler(FLUX3_TURBO_DEFAULT_STEPS, None).unwrap().num_steps(), 16);
    }

    #[test]
    fn flux3_klein_16_step_turbo_regione_pause_resume_is_bit_exact_across_all_phases() {
        use strassen::StepYieldGate;
        use strassen::author::CheckpointWeightStore;
        use strassen_model::{
            HostAuthorSession, InvocationEnv, InvokeMeta, LocalRunHarness, RunProgressSink,
        };
        use crate::model::derive_manifest_from_author_forward;

        struct PauseAtStepSink {
            target_next_step: Option<usize>,
            gate: Arc<StepYieldGate>,
        }
        impl RunProgressSink for PauseAtStepSink {
            fn on_progress(&mut self, _step: usize, _total: usize, _sigma: Option<f64>) {}
            fn on_step(&mut self, step: usize, _total: usize) {
                if self.target_next_step == Some(step) {
                    self.gate.request_clean_yield();
                }
            }
        }

        // Tiny distilled (`flow_map = true`) Klein config with non-zero weights on an 8×8 grid.
        let cfg = Flux3KleinConfig {
            dim: 32,
            num_heads: 2,
            head_dim: 16,
            mlp_ratio: 1.0,
            in_channels: 8,
            cond_in_channels: 8,
            out_channels: 8,
            joint_attention_dim: 16,
            timestep_channels: 16,
            num_mode_blocks: 1,
            num_single_blocks: 1,
            eps: 1e-6,
            rope_theta: 10_000.0,
            axes_dims_rope: [4, 4, 4, 4],
            flow_map: true,
        };
        let (rows, cols) = (8usize, 8usize);
        let img_tokens = rows * cols;
        let pos_seq = 4usize;
        let store = Arc::new(CheckpointWeightStore::new());
        for (idx, t) in derive_manifest_from_author_forward(&cfg).unwrap().weights.iter().enumerate() {
            let shape: Vec<usize> = t.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
            let elems: usize = shape.iter().product();
            let vals: Vec<f32> = if t.key.contains(".norm_") {
                vec![1.0; elems]
            } else {
                (0..elems)
                    .map(|k| (((k * 13 + idx * 7) % 19) as f32 - 9.0) * 0.015)
                    .collect()
            };
            store.insert_bf16(DIT_SLOT, &t.key, shape, &vals).unwrap();
        }

        let init_vals: Vec<f32> = (0..img_tokens * cfg.in_channels)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let pos_vals: Vec<f32> = (0..pos_seq * cfg.joint_attention_dim)
            .map(|i| ((i as f32) * 0.11).cos() * 0.4)
            .collect();
        let init_ht = HostTensor::from_f32(&init_vals, [img_tokens, cfg.in_channels]).unwrap();
        let pos_ht =
            HostTensor::from_f32_as(&pos_vals, [pos_seq, cfg.joint_attention_dim], DType::Bf16)
                .unwrap();

        let mut sampler = klein_sampler(FLUX3_TURBO_DEFAULT_STEPS, None).unwrap();
        let steps_vec: Vec<StepInfo> = sampler.steps().collect();
        let t_sins: Vec<_> = steps_vec
            .iter()
            .map(|st| timestep_sinusoidal_host_tensor(st.sigma(), cfg.timestep_channels))
            .collect::<Result<_>>()
            .unwrap();
        let t_tgts: Vec<_> = steps_vec
            .iter()
            .map(|st| timestep_sinusoidal_host_tensor(st.sigma_next(), cfg.timestep_channels))
            .collect::<Result<_>>()
            .unwrap();
        sampler = sampler
            .with_tensor_table("t_sin", t_sins)
            .unwrap()
            .with_tensor_table("t_target_sin", t_tgts)
            .unwrap();
        let sigmas_f64: Vec<f64> = sampler.sigmas().iter().map(|&s| f64::from(s)).collect();

        // Calibrate `z_src` to match the real full-canvas `x0_hat` at probe_step (4) on all
        // background tokens, plus a strong localized 2×2 edit core at `(3..5, 3..5)`, so RegionE
        // deterministically prunes into the 25% bucket (`16 / 64` tokens) with non-zero weights
        // and full mid-schedule refresh!
        let reg_cfg = RegionePruneConfig {
            bucket_align: 16,
            min_halo_tokens: 1,
            halo_side_fraction: 0.0,
            ..RegionePruneConfig::default()
        };
        let schedule = RegioneSchedule::plan(&sigmas_f64, &reg_cfg).unwrap();
        assert_eq!((schedule.probe_steps, schedule.transition_step, schedule.refresh_step), (5, 5, Some(11)));

        let rope_pos = flux3_rope_tables_with_compressed_refs(
            rows as u32,
            cols as u32,
            pos_seq,
            &[(rows as u32, cols as u32, 0, 0)],
            None,
            &cfg,
        )
        .unwrap();

        let probe_x0: Vec<f32> = {
            let mut harness = LocalRunHarness::new();
            let mut host =
                HostAuthorSession::open_cpu(Arc::clone(&harness.engine), Arc::clone(&store))
                    .unwrap()
                    .with_default_slot(DIT_SLOT);
            let mut env = harness.env();
            let cfg_c = cfg.clone();
            let init_c = init_ht.clone();
            let pos_c = pos_ht.clone();
            let rope_c = rope_pos.clone();
            let sigmas_c = sampler.sigmas().to_vec();
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let (cp, sp) = import_rope_pair(req, &rope_c, DType::F32).await?;
                    let tz = req
                        .import(timestep_sinusoidal_host_tensor(0.0, cfg_c.timestep_channels)?)
                        .await?;
                    let pe = req.import(pos_c).await?;
                    let ti = req
                        .compute(&pe, |ops, p| flux3_klein_project_text(ops, &cfg_c, p))
                        .await?;
                    let init_dev = req.import(init_c).await?;
                    let ref0 = req.compute(&init_dev, |ops, x| ops.cast(x, DType::Bf16)).await?;
                    let attn = req.dense_attention();
                    let sub_pre = build_klein_sub_sampler(
                        &sigmas_c, 0, 4, 16, cfg_c.timestep_channels, true, None,
                    )?;
                    let mode = KleinSingleStreamMode::FlowMap {
                        t_zero: &tz,
                        txt_in: &ti,
                        ref_latents: Some(&ref0),
                    };
                    let SampleOutcome::Completed(x4) = run_klein_full_sub_sample(
                        req, &cfg_c, &attn, &sub_pre, 0, init_dev, mode, &cp, &sp,
                    )
                    .await?
                    else {
                        unreachable!()
                    };
                    let xb = req.readback(&x4).await?.to_f32()?;
                    let sub_p = build_klein_sub_sampler(
                        &sigmas_c, 4, 5, 16, cfg_c.timestep_channels, true, None,
                    )?;
                    let SampleOutcome::Completed(x5) = run_klein_full_sub_sample(
                        req, &cfg_c, &attn, &sub_p, 0, x4, mode, &cp, &sp,
                    )
                    .await?
                    else {
                        unreachable!()
                    };
                    let xa = req.readback(&x5).await?.to_f32()?;
                    estimate_x0_from_euler_step_f32(&xb, &xa, f64::from(sigmas_c[4]), f64::from(sigmas_c[5]))
                        .map_err(|e| regione_author_err("test", e))
                })
            })
            .unwrap()
        };

        let mut z_src_vals = probe_x0.clone();
        for y in 3..5 {
            for x in 3..5 {
                let off = (y * cols + x) * cfg.in_channels;
                for ch in 0..cfg.in_channels {
                    z_src_vals[off + ch] += if (y + x + ch) % 2 == 0 { 2.0 } else { -2.0 };
                }
            }
        }
        let ref_ht =
            HostTensor::from_f32_as(&z_src_vals, [img_tokens, cfg.cond_in_channels], DType::Bf16)
                .unwrap();

        let run_once = |resume_bytes: Option<Vec<u8>>, pause_at: Option<usize>| -> std::result::Result<(Vec<f32>, RegioneTelemetry), (usize, Vec<u8>)> {
            let harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            let mut sink = PauseAtStepSink {
                target_next_step: pause_at,
                gate: Arc::clone(&gate),
            };
            let mut host =
                HostAuthorSession::open_cpu(Arc::clone(&harness.engine), Arc::clone(&store))
                    .unwrap()
                    .with_default_slot(DIT_SLOT);
            let meta = InvokeMeta {
                resume_checkpoint: resume_bytes.map(Arc::from),
                ..Default::default()
            };
            let mut env = InvocationEnv::new(
                Arc::clone(&harness.engine),
                &harness.weights,
                &*harness.text_encoder,
                &mut sink,
                Some(Arc::clone(&gate)),
                Arc::clone(&harness.cancel),
            )
            .with_invoke_meta(meta);
            let cfg_c = cfg.clone();
            let init_c = init_ht.clone();
            let pos_c = pos_ht.clone();
            let ref_c = ref_ht.clone();
            let rope_c = rope_pos.clone();
            let sampler_c = sampler.clone();
            let reg_target = KleinRegioneTarget {
                rows,
                cols,
                schedule,
                config: reg_cfg,
            };
            let res = host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let (start_step, lat_dev, pos_dev, ref_dev, resume_reg) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let mut ck = StepCheckpointReader::<KleinResumeMeta>::open(
                                &raw,
                                KLEIN_CHECKPOINT_KIND,
                                16,
                            )?;
                            let lat_h = ck.take_host_tensor(
                                "latent",
                                &[img_tokens, cfg_c.in_channels],
                                TensorDtypeCheck::Exact(DType::F32),
                            )?;
                            let (pos_h, _) = ck.take_seq_host_tensor(
                                "pos_embeds",
                                cfg_c.joint_attention_dim,
                                Some(pos_seq),
                                Some(FLUX3_MAX_TEXT_TOKENS),
                                TensorDtypeCheck::AnyFloat,
                            )?;
                            let ref_h = ck.take_host_tensor(
                                "ref_latents",
                                &[img_tokens, cfg_c.cond_in_channels],
                                TensorDtypeCheck::AnyFloat,
                            )?;
                            let reg_h = ck.take_regione_pause_state(
                                ck.meta.regione.clone(),
                                img_tokens,
                                cfg_c.in_channels,
                                false,
                            )?;
                            let ns = ck.next_step;
                            let _ = ck.finish()?;
                            (
                                ns,
                                req.import(lat_h).await?,
                                req.import(pos_h).await?,
                                req.import(ref_h).await?,
                                reg_h,
                            )
                        } else {
                            (
                                0usize,
                                req.import(init_c).await?,
                                req.import(pos_c).await?,
                                req.import(ref_c).await?,
                                None,
                            )
                        };
                    let (cp, sp) = import_rope_pair(req, &rope_c, DType::F32).await?;
                    let tz = req
                        .import(timestep_sinusoidal_host_tensor(0.0, cfg_c.timestep_channels)?)
                        .await?;
                    let ti = req
                        .compute(&pos_dev, |ops, p| flux3_klein_project_text(ops, &cfg_c, p))
                        .await?;
                    let attn = req.dense_attention();
                    let mode = KleinSingleStreamMode::FlowMap {
                        t_zero: &tz,
                        txt_in: &ti,
                        ref_latents: Some(&ref_dev),
                    };
                    match denoise_klein_regione(
                        req, &cfg_c, &attn, &sampler_c, start_step, lat_dev, mode, &cp, &sp,
                        &ref_dev, reg_target, resume_reg,
                    )
                    .await?
                    {
                        KleinRegioneOutcome::Completed { latent, regione } => {
                            Ok((req.readback(&latent).await?.to_f32()?, regione))
                        }
                        KleinRegioneOutcome::Paused {
                            latent,
                            next_step,
                            total_steps,
                            regione_pause,
                        } => {
                            let meta = KleinResumeMeta {
                                seed: 7,
                                rows: rows as u32,
                                cols: cols as u32,
                                pos_seq,
                                neg_seq: None,
                                ref_grids: vec![(rows as u32, cols as u32)],
                                ref_compressed_coords: None,
                                primary_ref_rope_offset: None,
                                has_start_latent: false,
                                regione: regione_pause.as_ref().map(|r| r.meta.clone()),
                            };
                            let mut w = StepCheckpointWriter::new(
                                KLEIN_CHECKPOINT_KIND,
                                next_step,
                                total_steps,
                                meta,
                            );
                            w.push_tensor(req, "latent", &latent).await?;
                            w.push_tensor(req, "pos_embeds", &pos_dev).await?;
                            w.push_tensor(req, "ref_latents", &ref_dev).await?;
                            w.push_regione_pause_state(req, regione_pause.as_ref()).await?;
                            match w.finish_paused(req)? {}
                        }
                    }
                })
            });
            match res {
                Ok(done) => Ok(done),
                Err(ModelError::Paused {
                    state: Some(state),
                    next_step,
                    ..
                }) => Err((next_step, state.bytes().to_vec())),
                Err(other) => panic!("unexpected Klein RegionE error: {other:?}"),
            }
        };

        // 1. Unpaused baseline: MUST prune cleanly into 25% bucket (`16/64`) with mid-refresh!
        let (baseline, base_telem) = run_once(None, None).expect("unpaused Klein RegionE run");
        assert!(base_telem.regione_pruned, "Klein 16-step Turbo test must activate pruning: {base_telem:?}");
        assert_eq!(base_telem.bucket_tokens, 16);
        assert!(base_telem.refresh_performed);
        assert!(!base_telem.unfrozen_at_refresh);

        // 2. Pause right at probe boundary (`next_step = 5`), right after transition (`6`),
        //    mid-Phase-1 pruned (`8`), right at refresh (`11`), and mid-Phase-2 after refresh (`13`)!
        //    EVERY paused+resumed render MUST match the unpaused baseline bit-for-bit!
        for pause_step in [5usize, 6, 8, 11, 13] {
            let (paused_at, ckpt_bytes) =
                run_once(None, Some(pause_step)).expect_err("expected pause");
            assert_eq!(paused_at, pause_step);
            let (resumed, res_telem) =
                run_once(Some(ckpt_bytes), None).expect("resumed Klein RegionE run");
            assert!(res_telem.regione_pruned, "resumed run at step {pause_step} must stay pruned");
            assert_eq!(res_telem.bucket_tokens, 16);
            assert_eq!(
                resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Klein 16-step Turbo RegionE pause/resume at step {pause_step} must be bit-exact"
            );
        }
    }
}
