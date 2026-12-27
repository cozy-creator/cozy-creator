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
use cozy_model_catalog::shared::EditFrame as CatalogEditFrame;
use qwen_lm::qwen3_vl::{self, hf_hidden_state_to_tap};
use serde::{Deserialize, Serialize};
use strassen::adapter::InferenceProfile;
use strassen::prelude::*;
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::vae::autoencoder_kl_net::{
    AutoencoderKlConfig, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    mount_autoencoder_kl_slot,
};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, is_blank_edit_prompt, is_pure_outpaint,
    outpaint_paste_allowed, plan_unpadded_overlap_placement, settle_pure_outpaint,
};
use strassen_media::edit_preserve::{SourceImage, paste_original_rgba8};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    FlowOutpaintDevice, ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, StagedRefLatentRank,
    apply_flow_outpaint_preds, apply_flow_outpaint_velocity, attach_flow_outpaint_tables,
    blend_flow_outpaint_velocity, bytes_to_vae_bf16_nchw, compress_staged_ref_latents,
    concat_optional_tensors, decoded_host_tensor_to_rgba8, encode_image_dit_prompt,
    finish_rgba8_webp_output, import_rope_pair, log_spatial_prune_stats,
    outpaint_early_clamp_steps, prepare_flow_outpaint_from_device,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
};
use strassen_model::staged_media::order_edit_reference;
use strassen_model::prepare::{bounded_steps, denoise_strength, image_guidance};
use strassen_model::{
    BoundaryWirePolicy, CustomSlotMountFn, EntrypointPrepareHints, FlowOutpaintHost,
    ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary, ImageDitRequestInput,
    ImageDitResolvedLayout, ModelError, PrepareMeta, StepCheckpointReader, StepCheckpointWriter,
    TensorDtypeCheck, TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx,
    active_primary_edit_frame, apply_in_place_edit_snapback_rgba8, checked_grid_area,
    image_dit_package, load_full_res_edit_snapback_source, plan_image_dit_geometry,
    resolve_prepared_or, should_apply_in_place_edit_snapback, vae_slot_mount,
    validate_ref_grids_tokens,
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
    detect_flux3_klein_outlier_qk_layers, flux3_image_mode_layer_id,
    flux3_klein_cached_step_forward, flux3_klein_cached_step_pair,
    flux3_klein_conditions_forward, flux3_klein_forward_preprojected, flux3_klein_project_head,
    flux3_klein_project_text, flux3_klein_single_block_capture, flux3_klein_single_block_reuse,
    flux3_klein_step_image_prologue, flux3_rope_tables_with_compressed_refs,
    flux3_single_block_layer_id, timestep_sinusoidal_host_tensor,
};

pub type KleinResolvedLayout = ImageDitResolvedLayout;

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const FLUX3_KLEIN_OUTLIER_QK_LAYERS_RESOURCE_KEY: &str = "flux_3_klein.outlier_qk_layers";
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

/// Minimum conditioning reference token count required before engaging per-block 3-tier
/// `strassen::KvCache` in FLUX.3 Klein Base (`cr-612`). Tiny single-reference runs stay on the
/// monolithic CUDA-graphed sampler; larger / multi-reference runs engage 3-tier FP8 KV caching.
/// Configurable on [`KleinPrefixOptPolicy`] so unit tests can set `0`.
pub const KLEIN_DEFAULT_KV_MIN_COND_TOKENS: usize = 1024;

/// Whether Klein Base keeps the K and V of prompt and references between steps. Off in every profile: with four live steps and one refresh it
/// destroyed the small text of a menu that was to be kept, prices included (cr-612).
const KEEPS_KV: bool = false;

/// Mid-loop KV refresh cadence for FLUX.3 Klein Base (`cfg.flow_map == false`), where
/// `cond_act(t_zero, None)` is strictly step-invariant while early steps form global layout via
/// live warmup (`kv_warmup_steps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KleinKvRefreshSchedule {
    /// Zero mid-loop refreshes (`Aggressive`).
    None,
    /// One refresh at `total_steps / 3` (`Fast`).
    OneThird,
    /// One mid-loop refresh at `total_steps / 2` (`Quality`, paired with `kv_warmup_steps = 4`).
    Half,
}

impl KleinKvRefreshSchedule {
    /// Resolve valid refresh step indices strictly in `(first_capture_step .. total_steps - 1)`.
    /// Always safe even when `first_capture_step + 2 >= total_steps` (never clamps an inverted range).
    pub fn resolve(self, first_capture_step: usize, total_steps: usize) -> Vec<usize> {
        if first_capture_step.saturating_add(2) >= total_steps {
            return Vec::new();
        }
        let candidates: &[usize] = match self {
            Self::None => &[],
            Self::OneThird => &[total_steps / 3],
            Self::Half => &[total_steps / 2],
        };
        let mut steps = Vec::with_capacity(candidates.len());
        for &rs in candidates {
            if rs > first_capture_step && rs + 1 < total_steps && !steps.contains(&rs) {
                steps.push(rs);
            }
        }
        steps
    }
}

/// Modular prefix 3-tier `strassen::KvCache` (Base `cfg.flow_map == false` only) and pre-DiT
/// spatial reference token compression (Base + Distilled `flow_map`) policy for FLUX.3 Klein
/// (`cr-612`).
///
/// NOTE: When `cfg.flow_map == true` (Distilled / Turbo / Upscale), `t_target_sin = sigma_next`
/// changes on EVERY step and modulates both `txt` and `refs`, so `KvCache` is intentionally
/// disabled for `flow_map == true` while step-invariant `spatial_prune` + continuous 4D RoPE
/// remain active on both Base and Distilled.
#[derive(Debug, Clone, PartialEq)]
pub struct KleinPrefixOptPolicy {
    /// Enable per-block 3-tier `strassen::KvCache` across `single_transformer_blocks` on Base
    /// (`!cfg.flow_map`) when `total_ref_tokens >= kv_min_cond_tokens`.
    pub kv_enabled: bool,
    /// Storage precision inside `strassen::KvCache` (`Bf16` for parity tests, `Fp8E4m3` default).
    pub kv_storage_dtype: KvStorageDType,
    /// Residency placement policy for `strassen::KvCache` (default `KvResidencyPolicy::Auto`).
    pub kv_policy: KvResidencyPolicy,
    /// Encrypt Tier 2 ephemeral disk spills with AES-256-GCM (`aws-lc-rs`).
    pub kv_encrypt_disk: bool,
    /// Minimum reference tokens required to engage `KvCache` (`KLEIN_DEFAULT_KV_MIN_COND_TOKENS`).
    pub kv_min_cond_tokens: usize,
    /// Number of initial live uncached warmup steps (`0..kv_warmup_steps`) run with full
    /// bidirectional `[img, txt, refs]` attention so global composition & subject count lock in
    /// before capturing static `[txt, refs]` K/V at `first_capture_step = kv_warmup_steps.max(start_step)`.
    pub kv_warmup_steps: usize,
    /// Mid-loop KV refresh schedule for Base (`!cfg.flow_map`).
    pub kv_refresh_schedule: KleinKvRefreshSchedule,
    /// Optional pre-DiT Spatial-PCRG + 2×2 centroid pooling applied to reference image latents.
    pub spatial_prune: Option<SpatialRefPruneConfig>,
}

impl Default for KleinPrefixOptPolicy {
    fn default() -> Self {
        Self::for_profile(InferenceProfile::Quality)
    }
}

impl KleinPrefixOptPolicy {
    /// Derive the default FLUX.3 Klein policy for `profile`: `Exact` is unpruned and uncached, `Quality` unpruned, `Fast` prunes
    /// references by default, `Aggressive` aggressively. Where [`KEEPS_KV`], all three keep K and V from Step 4 on, not earlier: taken in the first
    /// step, a woman was in the picture twice. `Quality` refreshes them once at `total_steps / 2`, `Fast` at `total_steps / 3`.
    pub fn for_profile(profile: InferenceProfile) -> Self {
        let spatial_prune = SpatialRefPruneConfig::for_profile(profile);
        match profile {
            InferenceProfile::Exact => Self {
                kv_enabled: false,
                kv_storage_dtype: KvStorageDType::Bf16,
                kv_policy: KvResidencyPolicy::Auto,
                kv_encrypt_disk: false,
                kv_min_cond_tokens: KLEIN_DEFAULT_KV_MIN_COND_TOKENS,
                kv_warmup_steps: 0,
                kv_refresh_schedule: KleinKvRefreshSchedule::None,
                spatial_prune: None,
            },
            InferenceProfile::Quality => Self {
                kv_enabled: KEEPS_KV,
                kv_storage_dtype: KvStorageDType::Fp8E4m3,
                kv_policy: KvResidencyPolicy::Auto,
                kv_encrypt_disk: false,
                kv_min_cond_tokens: KLEIN_DEFAULT_KV_MIN_COND_TOKENS,
                kv_warmup_steps: 4,
                kv_refresh_schedule: KleinKvRefreshSchedule::Half,
                spatial_prune,
            },
            InferenceProfile::Fast => Self {
                kv_enabled: KEEPS_KV,
                kv_storage_dtype: KvStorageDType::Fp8E4m3,
                kv_policy: KvResidencyPolicy::Auto,
                kv_encrypt_disk: false,
                kv_min_cond_tokens: KLEIN_DEFAULT_KV_MIN_COND_TOKENS,
                kv_warmup_steps: 4,
                kv_refresh_schedule: KleinKvRefreshSchedule::OneThird,
                spatial_prune,
            },
            InferenceProfile::Aggressive => Self {
                kv_enabled: KEEPS_KV,
                kv_storage_dtype: KvStorageDType::Fp8E4m3,
                kv_policy: KvResidencyPolicy::Auto,
                kv_encrypt_disk: false,
                kv_min_cond_tokens: KLEIN_DEFAULT_KV_MIN_COND_TOKENS,
                kv_warmup_steps: 4,
                kv_refresh_schedule: KleinKvRefreshSchedule::None,
                spatial_prune,
            },
            _ => Self {
                kv_enabled: KEEPS_KV,
                kv_storage_dtype: KvStorageDType::Fp8E4m3,
                kv_policy: KvResidencyPolicy::Auto,
                kv_encrypt_disk: false,
                kv_min_cond_tokens: KLEIN_DEFAULT_KV_MIN_COND_TOKENS,
                kv_warmup_steps: 4,
                kv_refresh_schedule: KleinKvRefreshSchedule::Half,
                spatial_prune,
            },
        }
    }
}

/// Decide whether and where (`ForceVram`, `ForceHost`, or `None`) the FLUX.3 Klein Base
/// (`!cfg.flow_map`) prefix KV cache fits beside a whole DiT step via Strassen's unified
/// [`Request::place_kv_cache`] planner (`cr-595`, zero manual weight-byte heuristics).
#[allow(clippy::too_many_arguments)]
fn flux3_klein_kv_cache_place(
    req: &mut Request<'_>,
    cfg: &Flux3KleinConfig,
    img_tokens: usize,
    pos_seq: usize,
    neg_seq: Option<usize>,
    total_ref_tokens: usize,
    dtype: KvStorageDType,
    attention: &DenseAttention,
) -> Result<Option<KvResidencyPolicy>> {
    let pos_prefix = pos_seq + total_ref_tokens;
    let total_prefix = match neg_seq {
        Some(ns) if ns == pos_seq => 2 * pos_prefix,
        Some(ns) => pos_prefix + ns + total_ref_tokens,
        None => pos_prefix,
    };
    let values = 2 * total_prefix as u64 * cfg.dim as u64;
    let needs = KvCacheNeeds {
        layers: cfg.num_single_blocks,
        layer: values * if dtype == KvStorageDType::Bf16 { 2 } else { 1 },
        // Pre-projected `[txt, ref]` conditions wait beside the steps, and the active single block
        // holds BF16 K/V while reading and concatenating for SDPA.
        beside: 4 * values + (total_prefix * cfg.dim * 2) as u64,
        // Where the 28 single blocks cannot stay resident on the card beside the cache (e.g. 6–8
        // GiB caps), reloading every block every step would thrash PCIe; keep whole-step streaming.
        outweighs_loading: false,
        only_on_card: false,
    };
    let d = cfg.dim;
    let half = cfg.head_dim / 2;
    let joint_len = img_tokens + pos_seq + total_ref_tokens;
    let rope = TensorDesc::contiguous([joint_len, half], DType::F32);
    let mod_row = TensorDesc::contiguous([1, 3 * d], DType::Bf16);
    let mut inputs = vec![
        ("latent", TensorDesc::contiguous([img_tokens, cfg.in_channels], DType::Bf16)),
        ("t_sin", TensorDesc::contiguous([1, cfg.timestep_channels], DType::Bf16)),
        ("txt_h", TensorDesc::contiguous([pos_seq, d], DType::Bf16)),
        ("txt_mod", mod_row.clone()),
        ("cos", rope.clone()),
        ("sin", rope),
        ("ref_h", TensorDesc::contiguous([total_ref_tokens, d], DType::Bf16)),
        ("ref_mod", mod_row.clone()),
    ];
    if let Some(ns) = neg_seq {
        let neg_rope = TensorDesc::contiguous([img_tokens + ns + total_ref_tokens, half], DType::F32);
        inputs.push(("neg_txt_h", TensorDesc::contiguous([ns, d], DType::Bf16)));
        inputs.push(("neg_txt_mod", mod_row));
        inputs.push(("neg_cos", neg_rope.clone()));
        inputs.push(("neg_sin", neg_rope));
    }
    let guidance = if neg_seq.is_some() { 4.0 } else { 1.0 };
    req.place_kv_cache(&inputs, needs, |ops, v| {
        let neg_branch = neg_seq.map(|_| (v[8], v[9], v[10], v[11], guidance));
        flux3_klein_cached_step_forward(
            ops,
            cfg,
            v[0],
            v[1],
            v[2],
            v[3],
            v[4],
            v[5],
            Some((v[6], v[7])),
            neg_branch,
            attention,
        )
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_klein_single_branch_blocks<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    img_h: &Tensor<'r>,
    txt_h: Option<&Tensor<'r>>,
    ref_h: Option<&Tensor<'r>>,
    single_mod_img: &Tensor<'r>,
    single_mod_txt: Option<&Tensor<'r>>,
    single_mod_ref: Option<&Tensor<'r>>,
    cos_joint: &Tensor<'r>,
    sin_joint: &Tensor<'r>,
    cos_img: &Tensor<'r>,
    sin_img: &Tensor<'r>,
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    is_capture: bool,
    mut write_kv: bool,
    kv_cache: &mut KvCache<'r>,
    attention: &DenseAttention,
) -> Result<(Tensor<'r>, bool)> {
    if is_capture {
        let txt_h = txt_h.expect("capture branch requires txt_h");
        let single_mod_txt = single_mod_txt.expect("capture branch requires single_mod_txt");
        let mut joint = req
            .compute(&(img_h, txt_h, ref_h), |ops, (ih, th, rh)| match rh {
                Some(r) => ops.concat(&[ih, th, r], 0),
                None => ops.concat(&[ih, th], 0),
            })
            .await?;
        let mut cache_ok = write_kv;
        for idx in 0..cfg.num_single_blocks {
            req.check_cancelled()?;
            if write_kv {
                let filled = req
                    .compute_many(
                        &(
                            (&joint, single_mod_img, single_mod_txt),
                            (single_mod_ref, cos_joint, sin_joint),
                        ),
                        |ops, ((j, smi, smt), (smr, cj, sj))| {
                            flux3_klein_single_block_capture(
                                ops, cfg, idx, j, smi, smt, smr, None, cj, sj, img_tokens,
                                txt_tokens, ref_tokens, true, attention,
                            )
                        },
                    )
                    .await;
                let computed = filled.is_ok();
                let kept = filled.and_then(|mut outs| {
                    let v_p = outs.pop().expect("v_prefix");
                    let k_p = outs.pop().expect("k_prefix");
                    // Reclaim previous full-sequence activation BEFORE writing `(k_p, v_p)` into KV cache.
                    joint = outs.pop().expect("next_joint");
                    kv_cache.write_layer(idx, &k_p, &v_p)
                });
                if let Err(err) = kept {
                    if !err.is_oom() {
                        return Err(err);
                    }
                    tracing::warn!(
                        block = idx,
                        error = %err,
                        "FLUX.3 Klein K/V cache given up during capture on OOM; continuing with whole steps"
                    );
                    kv_cache.clear()?;
                    write_kv = false;
                    cache_ok = false;
                }
                if computed {
                    continue;
                }
            }
            let mut outs = req
                .compute_many(
                    &(
                        (&joint, single_mod_img, single_mod_txt),
                        (single_mod_ref, cos_joint, sin_joint),
                    ),
                    |ops, ((j, smi, smt), (smr, cj, sj))| {
                        flux3_klein_single_block_capture(
                            ops, cfg, idx, j, smi, smt, smr, None, cj, sj, img_tokens,
                            txt_tokens, ref_tokens, false, attention,
                        )
                    },
                )
                .await?;
            joint = outs.pop().expect("next_joint");
        }
        let img_out = req.compute(&joint, |ops, j| ops.slice(j, 0, 0, img_tokens)).await?;
        Ok((img_out, cache_ok))
    } else {
        let mut h = img_h.clone();
        kv_cache.prefetch_layer(0)?;
        for idx in 0..cfg.num_single_blocks {
            req.check_cancelled()?;
            let (k_p, v_p) = kv_cache.read_layer(idx)?;
            if idx + 1 < cfg.num_single_blocks {
                kv_cache.prefetch_layer(idx + 1)?;
            }
            let next_h = req
                .compute(
                    &((&h, single_mod_img), (cos_img, sin_img), (&k_p, &v_p)),
                    |ops, ((x, smi), (ci, si), (kp, vp))| {
                        flux3_klein_single_block_reuse(
                            ops, cfg, idx, x, smi, ci, si, (kp, vp), 1, attention,
                        )
                    },
                )
                .await?;
            drop((k_p, v_p));
            h = next_h;
        }
        Ok((h, true))
    }
}

/// Execute per-block FLUX.3 Klein Base (`cfg.flow_map == false`) denoising with 3-tier FP8/BF16
/// [`strassen::KvCache`] placed by [`Request::place_kv_cache`] (`cr-595`), caching strictly
/// step-invariant `[txt + compressed refs]` K/V across all `single_transformer_blocks`, supporting:
/// - Base unguided (`guidance_scale <= 1.0`),
/// - Base CFG (batched `B = 2` `KvCache` when `pos_seq == neg_seq`, dual `KvCache`s when
///   `pos_seq != neg_seq`),
/// - Mid-loop refresh schedule (`KleinKvRefreshSchedule`) to refresh Step-0 Gaussian-noise
///   bidirectional cross-attention,
/// - Graceful runtime OOM fallback (`give_up`) retrying any failed reuse step as a whole step,
/// - `LatentEarly` outpaint velocity blending and `cr-497` step-boundary pause/resume!
///
/// Refuses `cfg.flow_map == true` loudly because `t_target_sin = sigma_next` varies every step
/// for both `txt` and `refs`.
#[allow(clippy::too_many_arguments)]
async fn run_klein_kv_cache_denoise<'r>(
    req: &mut Request<'r>,
    cfg: &Flux3KleinConfig,
    mut cur_latent: Tensor<'r>,
    pos_embeds: &Tensor<'r>,
    pos_seq: usize,
    neg_pair: Option<&(Tensor<'r>, usize)>,
    ref_latents: &Tensor<'r>,
    img_tokens: usize,
    total_ref_tokens: usize,
    cos_pos: &Tensor<'r>,
    sin_pos: &Tensor<'r>,
    neg_rope: Option<&(Tensor<'r>, Tensor<'r>)>,
    t_zero: &Tensor<'r>,
    steps_vec: &[StepInfo],
    start_step: usize,
    guidance_scale: f32,
    latent_blend: Option<&FlowOutpaintDevice<'r>>,
    policy: &KleinPrefixOptPolicy,
    resolved_kv_policy: KvResidencyPolicy,
    attention: &DenseAttention,
    resumable: bool,
) -> Result<SampleOutcome<'r, Tensor<'r>>> {
    if cfg.flow_map {
        return Err(AuthorError::InvalidOp {
            op: "flux3_klein::kv_cache_denoise".into(),
            detail: "KvCache is disabled when cfg.flow_map == true because t_target_sin varies per step for both txt and refs".into(),
        });
    }
    let total_steps = steps_vec.len();
    if total_steps == 0 || start_step >= total_steps {
        return Ok(SampleOutcome::Completed(cur_latent));
    }

    let cos_img = req.compute(cos_pos, |ops, c| ops.slice(c, 0, 0, img_tokens)).await?;
    let sin_img = req.compute(sin_pos, |ops, s| ops.slice(s, 0, 0, img_tokens)).await?;

    let has_cfg = neg_pair.is_some();
    let neg_seq_opt = has_cfg.then(|| neg_pair.expect("neg_pair").1);
    let batched_cfg = has_cfg && neg_seq_opt == Some(pos_seq);
    let dual_cfg = has_cfg && neg_seq_opt != Some(pos_seq);

    let pos_prefix_len = pos_seq + total_ref_tokens;
    let max_prefix_len = neg_seq_opt.map_or(pos_prefix_len, |ns| pos_prefix_len.max(ns + total_ref_tokens));
    let pre_denoise_rows = if batched_cfg {
        2 * (img_tokens + max_prefix_len)
    } else {
        img_tokens + max_prefix_len
    };
    let _ = req.memory_phase(MemoryPhase::PreDenoise {
        rows: pre_denoise_rows,
        ffn_dim: cfg.ff_inner_dim(),
    });

    let kv_cfg = KvCacheConfig::for_diffusion_prefix(
        cfg.num_single_blocks,
        policy.kv_storage_dtype,
        resolved_kv_policy,
        policy.kv_encrypt_disk,
    );
    let (mut kv_cache, mut neg_kv_cache) = if dual_cfg {
        (
            req.create_kv_cache(kv_cfg.clone())?,
            Some(req.create_kv_cache(kv_cfg)?),
        )
    } else {
        (req.create_kv_cache(kv_cfg)?, None)
    };

    // Pre-run strictly step-invariant Base (`flow_map == false`) conditioning once for `pos`
    // (and `neg`); retained across the loop (~16–32 MiB) so scheduled refreshes AND any runtime
    // `give_up` OOM retry can always execute whole steps cleanly, then dropped before VAE decode.
    let base_pos_cond = {
        let outs = req
            .reusable()
            .compute_many(
                &(t_zero, pos_embeds, cos_pos, sin_pos, ref_latents),
                |ops, (tz, pe, cp, sp, rl)| {
                    let ref_in = Some((
                        rl,
                        ops.slice(cp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                        ops.slice(sp, 0, img_tokens + pos_seq, total_ref_tokens)?,
                    ));
                    flux3_klein_conditions_forward(
                        ops, cfg, tz, pe, ops.slice(cp, 0, img_tokens, pos_seq)?,
                        ops.slice(sp, 0, img_tokens, pos_seq)?, ref_in, attention,
                    )
                },
            )
            .await?;
        (
            outs[0].clone(),
            outs[1].clone(),
            outs[2].clone(),
            outs[3].clone(),
        )
    };
    let base_neg_cond = if has_cfg
        && let (Some((neg_emb, neg_seq)), Some((cn, sn))) = (neg_pair, neg_rope)
    {
        let outs = req
            .reusable()
            .compute_many(&(t_zero, neg_emb, cn, sn), |ops, (tz, ne, cn_v, sn_v)| {
                flux3_klein_conditions_forward(
                    ops, cfg, tz, ne, ops.slice(cn_v, 0, img_tokens, *neg_seq)?,
                    ops.slice(sn_v, 0, img_tokens, *neg_seq)?, None, attention,
                )
            })
            .await?;
        Some((outs[0].clone(), outs[1].clone()))
    } else {
        None
    };

    let give_up = |cache: &mut KvCache<'r>, neg: &mut Option<KvCache<'r>>, s_idx: usize, err: AuthorError| {
        if !err.is_oom() {
            return Err(err);
        }
        tracing::warn!(
            step = s_idx,
            error = %err,
            "FLUX.3 Klein K/V cache given up on OOM; continuing with whole steps"
        );
        cache.clear()?;
        if let Some(nk) = neg.as_mut() {
            nk.clear()?;
        }
        Ok(())
    };

    let first_capture_step = policy.kv_warmup_steps.max(start_step);
    let refresh_steps = policy.kv_refresh_schedule.resolve(first_capture_step, total_steps);
    let clamp_steps = outpaint_early_clamp_steps(total_steps);

    let t_run = std::time::Instant::now();
    let (mut caches, mut kv_populated) = (true, false);
    let mut warmup_steps = 0usize;
    let mut capture_steps = 0usize;
    let mut cached_steps = 0usize;

    let mut s_idx = start_step;
    while s_idx < total_steps {
        let st = &steps_vec[s_idx];
        req.check_cancelled()?;
        let is_warmup = s_idx < first_capture_step;
        let is_capture = is_warmup || !kv_populated || refresh_steps.contains(&s_idx);
        let mut write_kv = caches && !is_warmup && is_capture && s_idx + 1 < total_steps;
        if is_warmup {
            warmup_steps += 1;
        }

        let t_sin_dev = req
            .import(timestep_sinusoidal_host_tensor(st.sigma(), cfg.timestep_channels)?)
            .await?;

        let mut pro = req
            .compute_many(
                &((&cur_latent, &t_sin_dev), (&cos_img, &sin_img)),
                |ops, ((x, ts), (ci, si))| {
                    flux3_klein_step_image_prologue(ops, cfg, x, ts, ci, si, attention)
                },
            )
            .await?;
        let mod_final = pro.pop().expect("mod_final");
        let single_mod_img = pro.pop().expect("single_mod_img");
        let img_h = pro.pop().expect("img_h");
        drop(t_sin_dev);

        let dt = st.sigma_next() - st.sigma();
        let dt_dev = req.import(HostTensor::from_f32(&[dt], [1])?).await?;
        let op_scalars = if latent_blend.is_some() {
            let sn = st.sigma_next();
            let inv_dt = if dt.abs() > 1e-6 { 1.0 / dt } else { 0.0 };
            let strength = if s_idx < clamp_steps && dt.abs() > 1e-6 { 1.0 } else { 0.0 };
            Some((
                req.import(HostTensor::from_f32(&[1.0 - sn], [1, 1])?).await?,
                req.import(HostTensor::from_f32(&[sn], [1, 1])?).await?,
                req.import(HostTensor::from_f32(&[inv_dt], [1, 1])?).await?,
                req.import(HostTensor::from_f32(&[strength], [1, 1])?).await?,
            ))
        } else {
            None
        };

        let next_latent = if batched_cfg {
            // Batched `B = 2` CFG (cond + uncond share ONE `[2, prefix_len, H, HD]` KvCache!).
            let both_img = if is_capture {
                if !is_warmup {
                    capture_steps += 1;
                }
                let (pos_txt, pos_mod_txt, ref_h, ref_mod) = &base_pos_cond;
                let (neg_txt, neg_mod_txt) = base_neg_cond.as_ref().expect("base_neg_cond");
                let joint_seq = img_tokens + pos_seq + total_ref_tokens;
                let mut joint2 = req
                    .compute(
                        &((&img_h, pos_txt, ref_h), neg_txt),
                        |ops, ((ih, pt, rh), nt)| {
                            let cj = ops.concat(&[ih, pt, rh], 0)?;
                            let uj = ops.concat(&[ih, nt, rh], 0)?;
                            ops.concat(&[cj, uj], 0)
                        },
                    )
                    .await?;
                for idx in 0..cfg.num_single_blocks {
                    req.check_cancelled()?;
                    if write_kv {
                        let filled = req
                            .compute_many(
                                &(
                                    (&joint2, &single_mod_img, pos_mod_txt),
                                    (Some(ref_mod), Some(neg_mod_txt), cos_pos, sin_pos),
                                ),
                                |ops, ((j2, smi, smt), (smr, nmt, cj, sj))| {
                                    flux3_klein_single_block_capture(
                                        ops, cfg, idx, j2, smi, smt, smr, nmt, cj, sj, img_tokens,
                                        pos_seq, total_ref_tokens, true, attention,
                                    )
                                },
                            )
                            .await;
                        let computed = filled.is_ok();
                        let kept = filled.and_then(|mut outs| {
                            let v_p = outs.pop().expect("v_prefix");
                            let k_p = outs.pop().expect("k_prefix");
                            joint2 = outs.pop().expect("next_joint2");
                            kv_cache.write_layer(idx, &k_p, &v_p)
                        });
                        if let Err(err) = kept {
                            give_up(&mut kv_cache, &mut neg_kv_cache, s_idx, err)?;
                            (caches, kv_populated, write_kv) = (false, false, false);
                        }
                        if computed {
                            continue;
                        }
                    }
                    let mut outs = req
                        .compute_many(
                            &(
                                (&joint2, &single_mod_img, pos_mod_txt),
                                (Some(ref_mod), Some(neg_mod_txt), cos_pos, sin_pos),
                            ),
                            |ops, ((j2, smi, smt), (smr, nmt, cj, sj))| {
                                flux3_klein_single_block_capture(
                                    ops, cfg, idx, j2, smi, smt, smr, nmt, cj, sj, img_tokens,
                                    pos_seq, total_ref_tokens, false, attention,
                                )
                            },
                        )
                        .await?;
                    joint2 = outs.pop().expect("next_joint2");
                }
                if write_kv {
                    kv_populated = true;
                }
                req.compute(&joint2, |ops, j2| {
                    ops.concat(
                        &[
                            ops.slice(j2, 0, 0, img_tokens)?,
                            ops.slice(j2, 0, joint_seq, img_tokens)?,
                        ],
                        0,
                    )
                })
                .await?
            } else {
                let mut h2 = req.compute(&img_h, |ops, ih| ops.concat(&[ih, ih], 0)).await?;
                let passed = async {
                    kv_cache.prefetch_layer(0)?;
                    for idx in 0..cfg.num_single_blocks {
                        req.check_cancelled()?;
                        let (k_p, v_p) = kv_cache.read_layer(idx)?;
                        if idx + 1 < cfg.num_single_blocks {
                            kv_cache.prefetch_layer(idx + 1)?;
                        }
                        let next_h2 = req
                            .compute(
                                &((&h2, &single_mod_img), (&cos_img, &sin_img), (&k_p, &v_p)),
                                |ops, ((x, smi), (ci, si), (kp, vp))| {
                                    flux3_klein_single_block_reuse(
                                        ops, cfg, idx, x, smi, ci, si, (kp, vp), 2, attention,
                                    )
                                },
                            )
                            .await?;
                        drop((k_p, v_p));
                        h2 = next_h2;
                    }
                    Ok::<_, AuthorError>(())
                };
                if let Err(err) = passed.await {
                    give_up(&mut kv_cache, &mut neg_kv_cache, s_idx, err)?;
                    (caches, kv_populated) = (false, false);
                    continue;
                }
                cached_steps += 1;
                h2
            };

            req.compute(
                &(
                    (&cur_latent, &both_img, &mod_final, &dt_dev),
                    latent_blend,
                    &op_scalars,
                ),
                |ops, ((x, b_img, mf, dtv), lb, opsc)| {
                    let both_v = flux3_klein_project_head(ops, cfg, b_img, mf, img_tokens, 2)?;
                    let c_raw = ops.slice(both_v, 0, 0, img_tokens)?;
                    let u_raw = ops.slice(both_v, 0, img_tokens, img_tokens)?;
                    let (c32, u32) = match (lb, opsc) {
                        (Some((z0, eps0, kw)), Some((w_z0, w_eps0, inv_dt, str_v))) => (
                            blend_flow_outpaint_velocity(
                                ops, c_raw, x, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                            )?,
                            blend_flow_outpaint_velocity(
                                ops, u_raw, x, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                            )?,
                        ),
                        _ => (
                            if ops.dtype(c_raw)? == DType::F32 { c_raw } else { ops.cast(c_raw, DType::F32)? },
                            if ops.dtype(u_raw)? == DType::F32 { u_raw } else { ops.cast(u_raw, DType::F32)? },
                        ),
                    };
                    let v_cfg = ops.add(u32, ops.scale(ops.subtract(c32, u32)?, guidance_scale)?)?;
                    ops.add(x, ops.scale_by(v_cfg, dtv)?)
                },
            )
            .await?
        } else if dual_cfg {
            // Dual-cache CFG (`pos_seq != neg_seq`): separate cond & uncond KvCaches.
            let neg_seq = neg_seq_opt.expect("neg_seq");
            let (cn, sn) = neg_rope.expect("neg_rope");
            let cond_res = run_klein_single_branch_blocks(
                req,
                cfg,
                &img_h,
                Some(&base_pos_cond.0),
                Some(&base_pos_cond.2),
                &single_mod_img,
                Some(&base_pos_cond.1),
                Some(&base_pos_cond.3),
                cos_pos,
                sin_pos,
                &cos_img,
                &sin_img,
                img_tokens,
                pos_seq,
                total_ref_tokens,
                is_capture,
                write_kv,
                &mut kv_cache,
                attention,
            )
            .await;
            let (cond_img, cond_ok) = match cond_res {
                Ok(pair) => pair,
                Err(err) if !is_capture => {
                    give_up(&mut kv_cache, &mut neg_kv_cache, s_idx, err)?;
                    (caches, kv_populated) = (false, false);
                    continue;
                }
                Err(err) => return Err(err),
            };
            if is_capture && write_kv && !cond_ok {
                if let Some(nk) = neg_kv_cache.as_mut() {
                    nk.clear()?;
                }
                (caches, kv_populated, write_kv) = (false, false, false);
            }
            let uncond_res = run_klein_single_branch_blocks(
                req,
                cfg,
                &img_h,
                base_neg_cond.as_ref().map(|c| &c.0),
                Some(&base_pos_cond.2),
                &single_mod_img,
                base_neg_cond.as_ref().map(|c| &c.1),
                Some(&base_pos_cond.3),
                cn,
                sn,
                &cos_img,
                &sin_img,
                img_tokens,
                neg_seq,
                total_ref_tokens,
                is_capture,
                write_kv,
                neg_kv_cache.as_mut().expect("neg_kv_cache"),
                attention,
            )
            .await;
            let (uncond_img, uncond_ok) = match uncond_res {
                Ok(pair) => pair,
                Err(err) if !is_capture => {
                    give_up(&mut kv_cache, &mut neg_kv_cache, s_idx, err)?;
                    (caches, kv_populated) = (false, false);
                    continue;
                }
                Err(err) => return Err(err),
            };
            if is_capture {
                if !is_warmup {
                    capture_steps += 1;
                }
                if write_kv && !uncond_ok {
                    kv_cache.clear()?;
                    (caches, kv_populated) = (false, false);
                } else if write_kv {
                    kv_populated = true;
                }
            } else {
                cached_steps += 1;
            }
            req.compute(
                &(
                    (&cur_latent, &cond_img, &uncond_img, &mod_final, &dt_dev),
                    latent_blend,
                    &op_scalars,
                ),
                |ops, ((x, ci, ui, mf, dtv), lb, opsc)| {
                    let c_raw = flux3_klein_project_head(ops, cfg, ci, mf, img_tokens, 1)?;
                    let u_raw = flux3_klein_project_head(ops, cfg, ui, mf, img_tokens, 1)?;
                    let (c32, u32) = match (lb, opsc) {
                        (Some((z0, eps0, kw)), Some((w_z0, w_eps0, inv_dt, str_v))) => (
                            blend_flow_outpaint_velocity(
                                ops, c_raw, x, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                            )?,
                            blend_flow_outpaint_velocity(
                                ops, u_raw, x, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                            )?,
                        ),
                        _ => (
                            if ops.dtype(c_raw)? == DType::F32 { c_raw } else { ops.cast(c_raw, DType::F32)? },
                            if ops.dtype(u_raw)? == DType::F32 { u_raw } else { ops.cast(u_raw, DType::F32)? },
                        ),
                    };
                    let v_cfg = ops.add(u32, ops.scale(ops.subtract(c32, u32)?, guidance_scale)?)?;
                    ops.add(x, ops.scale_by(v_cfg, dtv)?)
                },
            )
            .await?
        } else {
            // Base unguided (`guidance_scale <= 1.0`).
            let res = run_klein_single_branch_blocks(
                req,
                cfg,
                &img_h,
                Some(&base_pos_cond.0),
                Some(&base_pos_cond.2),
                &single_mod_img,
                Some(&base_pos_cond.1),
                Some(&base_pos_cond.3),
                cos_pos,
                sin_pos,
                &cos_img,
                &sin_img,
                img_tokens,
                pos_seq,
                total_ref_tokens,
                is_capture,
                write_kv,
                &mut kv_cache,
                attention,
            )
            .await;
            let (img_out, branch_ok) = match res {
                Ok(pair) => pair,
                Err(err) if !is_capture => {
                    give_up(&mut kv_cache, &mut neg_kv_cache, s_idx, err)?;
                    (caches, kv_populated) = (false, false);
                    continue;
                }
                Err(err) => return Err(err),
            };
            if is_capture {
                if !is_warmup {
                    capture_steps += 1;
                }
                if write_kv && !branch_ok {
                    (caches, kv_populated) = (false, false);
                } else if write_kv {
                    kv_populated = true;
                }
            } else {
                cached_steps += 1;
            }
            req.compute(
                &(
                    (&cur_latent, &img_out, &mod_final, &dt_dev),
                    latent_blend,
                    &op_scalars,
                ),
                |ops, ((x, ih, mf, dtv), lb, opsc)| {
                    let v = flux3_klein_project_head(ops, cfg, ih, mf, img_tokens, 1)?;
                    let v_eff = match (lb, opsc) {
                        (Some((z0, eps0, kw)), Some((w_z0, w_eps0, inv_dt, str_v))) => {
                            blend_flow_outpaint_velocity(
                                ops, v, x, z0, eps0, kw, w_z0, w_eps0, inv_dt, str_v,
                            )?
                        }
                        _ => if ops.dtype(v)? == DType::F32 { v } else { ops.cast(v, DType::F32)? },
                    };
                    ops.add(x, ops.scale_by(v_eff, dtv)?)
                },
            )
            .await?
        };

        drop((img_h, single_mod_img, mod_final, dt_dev, op_scalars));
        cur_latent = next_latent;
        req.sync_compute()?;
        req.sampled(s_idx + 1, total_steps, STAGE_DENOISING, resumable);

        if resumable
            && matches!(
                req.check_yield_at_step(s_idx, total_steps)?,
                YieldCheck::YieldNow
            )
        {
            drop(base_neg_cond);
            drop(base_pos_cond);
            drop(neg_kv_cache);
            drop(kv_cache);
            return Ok(SampleOutcome::Paused {
                state_tensors: vec![cur_latent],
                next_step: s_idx + 1,
                total_steps,
            });
        }
        let _ = req.maybe_yield(s_idx, total_steps)?;
        s_idx += 1;
    }

    let kv_stats = kv_cache.stats().ok();
    // Release all pre-projected conditions + Tier 0 VRAM / Tier 1 pinned host RAM / Tier 2 disk
    // files immediately BEFORE VAE decode.
    drop(base_neg_cond);
    drop(base_pos_cond);
    drop(neg_kv_cache);
    drop(kv_cache);

    tracing::info!(
        batched_cfg,
        dual_cfg,
        kv_policy = ?resolved_kv_policy,
        warmup_steps,
        first_capture_step,
        capture_steps,
        cached_steps,
        refresh_steps = ?refresh_steps,
        img_tokens,
        prefix_tokens = pos_prefix_len,
        kv_storage = ?policy.kv_storage_dtype,
        vram_layers = kv_stats.as_ref().map_or(0, |s| s.vram_layers),
        host_layers = kv_stats.as_ref().map_or(0, |s| s.host_layers),
        disk_layers = kv_stats.as_ref().map_or(0, |s| s.disk_layers),
        prefetch_hits = kv_stats.as_ref().map_or(0, |s| s.prefetch_hits),
        prefetch_misses = kv_stats.as_ref().map_or(0, |s| s.prefetch_misses),
        elapsed_ms = format_args!("{:.1}", t_run.elapsed().as_secs_f64() * 1000.0),
        "FLUX.3 Klein Base 3-tier KvCache denoising complete"
    );

    Ok(SampleOutcome::Completed(cur_latent))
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
    let raw_ref_tokens = validate_ref_grids_tokens(
        &ckpt.meta.ref_grids, expected_ref_count, FLUX3_MAX_REFERENCES, 1, 1, op,
    )?;
    let total_ref_tokens = match ckpt.meta.ref_compressed_coords.as_deref() {
        Some(compressed) => validate_compressed_ref_coords(&ckpt.meta.ref_grids, compressed, 1)
            .map_err(|e| AuthorError::InvalidShape {
                op: op.into(),
                detail: e.to_string(),
            })?,
        None => raw_ref_tokens,
    };
    if let Some((ro, co)) = ckpt.meta.primary_ref_rope_offset {
        let Some(&(rr, rc)) = ckpt.meta.ref_grids.first() else {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: "checkpoint primary_ref_rope_offset present with empty ref_grids".into(),
            });
        };
        if ro.checked_add(rr).is_none_or(|end| end > rows)
            || co.checked_add(rc).is_none_or(|end| end > cols)
        {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "checkpoint primary_ref_rope_offset ({ro}, {co}) + grid ({rr}x{rc}) exceeds target ({rows}x{cols})"
                ),
            });
        }
    }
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
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok(KleinResumeState { next_step, meta, latent, pos_embeds, neg_embeds, ref_latents, latent_blend, outpaint_mask, edit_source })
}

/// Build the deterministic FLUX.3 Klein flow-matching sampler (`FLUX3_ALPHA = 16.0`).
///
/// When `has_start_latent` is `true` (`upscale` / img2img with `denoise < 1.0`), starts from the
/// canonical `Truncation::InsertSigma(denoise)` schedule and returns it verbatim whenever it
/// already provides `>= 4` steps (preserving high-`denoise` Turbo runs `0.85..0.99` and 50-step
/// Base schedules cleanly). Only when truncation collapses below 4 steps (low/medium `denoise`,
/// including `0.10..=0.75` and default `0.35`) does it build a compact shifted sub-schedule of
/// `ceil(denoise * steps).clamp(2, 4)` steps from `sigma = denoise` down to `0.0` along the
/// `FLUX3_ALPHA = 16.0` shifted flow curve (`cr-709`, avoiding `#6112`'s 5-step latency
/// regression reverted in `#6125`).
pub fn build_klein_sampler(steps: usize, denoise: f64, has_start_latent: bool) -> Result<Sampler> {
    let base_steps = steps.max(1);
    let full = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(base_steps, FLUX3_ALPHA)?,
        PredictionKind::Velocity,
    )?;
    if !has_start_latent || !denoise.is_finite() || denoise >= 1.0 {
        return Ok(full);
    }
    let s_max = denoise.clamp(1e-4, 1.0 - 1e-6);
    let truncated = full.truncated(Truncation::InsertSigma(s_max as f32))?;
    if truncated.num_steps() >= 4 {
        return Ok(truncated);
    }
    let sub_steps = ((s_max * (base_steps as f64)).ceil() as usize).clamp(2, 4);
    let alpha = FLUX3_ALPHA;
    let t_start = s_max / (alpha - (alpha - 1.0) * s_max);
    let mut sigmas = Vec::with_capacity(sub_steps + 1);
    sigmas.push(s_max as f32);
    for i in 1..sub_steps {
        let t = t_start * ((sub_steps - i) as f64) / (sub_steps as f64);
        let s = (alpha * t) / (1.0 + (alpha - 1.0) * t);
        sigmas.push(s as f32);
    }
    sigmas.push(0.0_f32);
    Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sigmas, SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )
}

fn resolve_klein_attention(req: &Request<'_>, cfg: &Flux3KleinConfig) -> DenseAttention {
    let base = req.dense_attention();
    match req.host_resource::<Vec<usize>>(FLUX3_KLEIN_OUTLIER_QK_LAYERS_RESOURCE_KEY) {
        Some(layers) => base.with_outlier_layers(layers.iter().copied()),
        None => {
            let mut defaults = Vec::with_capacity(2);
            if cfg.num_mode_blocks > 0 {
                defaults.push(flux3_image_mode_layer_id(0));
            }
            if cfg.num_single_blocks > 0 {
                defaults.push(flux3_single_block_layer_id(cfg, 0));
            }
            base.with_outlier_layers(defaults)
        }
    }
}

async fn run_klein_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &KleinResolvedLayout,
) -> Result<Image> {
    let cfg: Flux3KleinConfig = req.config(DIT_SLOT)?;
    let vae_cfg: AutoencoderKlConfig = req.config(VAE_SLOT)?;
    let attention = resolve_klein_attention(req, &cfg);
    let patch_px = vae_cfg.patch_px();
    let (rows, cols) = (layout.height / patch_px, layout.width / patch_px);
    let img_tokens = (rows as usize) * (cols as usize);
    let is_single_upscale_canvas =
        layout.upscale && layout.references.is_empty() && layout.init_artifact_id.is_some();
    let total_cond_refs = layout.references.len() + usize::from(is_single_upscale_canvas);
    let has_start_latent = layout.init_artifact_id.is_some() && layout.denoise < 1.0;
    let policy = KleinPrefixOptPolicy::for_profile(req.inference_profile());

    // Precompute deterministic flow schedule & sinusoidal timestep tables (shared by fresh + resume).
    let mut sampler = build_klein_sampler(layout.steps, layout.denoise, has_start_latent)?;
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

    // 5. On-device FP32 denoising:
    //    - For Base (`!cfg.flow_map`) on non-`Exact` profiles when sufficient reference tokens
    //      are present (`total_ref_tokens >= policy.kv_min_cond_tokens`) AND
    //      `Request::place_kv_cache` confirms the 28 single blocks stay resident beside the cache
    //      (`cr-595` / `cr-612`), stream strictly step-invariant `[txt + compressed refs]` K/V
    //      through 3-tier FP8 `strassen::KvCache`.
    //    - For Distilled/Upscale (`cfg.flow_map == true`), `t_target_sin = sigma_next` varies on
    //      every step for BOTH `txt` and `refs`, so `KvCache` is intentionally disabled (while
    //      step-invariant `spatial_prune` + continuous 4D RoPE remain active!).
    //    - On `Exact` (100% unpruned + uncached), T2I (`total_ref_tokens == 0`), tiny single-ref
    //      runs, or tight cards where `place_kv_cache` returns `None`, run the monolithic
    //      resumable `req.sample_resumable(...)` path.
    req.stage(STAGE_DENOISING);
    let first_capture_step = policy.kv_warmup_steps.max(start_step);
    let resolved_kv_policy = if !cfg.flow_map
        && policy.kv_enabled
        && total_ref_tokens > 0
        && total_ref_tokens >= policy.kv_min_cond_tokens
        && cfg.num_single_blocks > 0
        && first_capture_step.saturating_add(1) < steps_vec.len()
        && ref_latents.is_some()
    {
        flux3_klein_kv_cache_place(
            req,
            &cfg,
            img_tokens,
            pos_seq,
            neg_pair.as_ref().map(|(_, s)| *s),
            total_ref_tokens,
            policy.kv_storage_dtype,
            &attention,
        )?
        .map(|place| {
            if policy.kv_policy == KvResidencyPolicy::Auto {
                place
            } else {
                policy.kv_policy
            }
        })
    } else {
        None
    };
    let sample_outcome = if let (Some(kv_place), Some(ref_lat)) =
        (resolved_kv_policy, ref_latents.as_ref())
    {
        run_klein_kv_cache_denoise(
            req,
            &cfg,
            init_f32,
            &pos_embeds,
            pos_seq,
            neg_pair.as_ref(),
            ref_lat,
            img_tokens,
            total_ref_tokens,
            &cos_pos,
            &sin_pos,
            neg_rope.as_ref(),
            &t_zero,
            &steps_vec,
            start_step,
            layout.guidance_scale,
            latent_blend.as_ref(),
            &policy,
            kv_place,
            &attention,
            true,
        )
        .await?
    } else if cfg.flow_map {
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
            };
            let mut w = StepCheckpointWriter::new(KLEIN_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_tensor(req, "latent", &cur_lat_t).await?;
            w.push_tensor(req, "pos_embeds", &pos_embeds).await?;
            w.push_opt_tensor(req, "neg_embeds", neg_pair.as_ref().map(|(t, _)| t)).await?;
            w.push_opt_tensor(req, "ref_latents", ref_latents.as_ref()).await?;
            w.push_flow_outpaint(req, latent_blend.as_ref()).await?;
            w.push_outpaint_artifacts(outpaint_mask.as_deref(), raw_edit_source.as_ref())?;
            match w.finish_paused(req)? {}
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
    let mut rgba_full = decoded_host_tensor_to_rgba8(
        &rgb_host, vae_cfg.out_channels, layout.width, layout.height, "flux3_klein::decode",
    )?;
    let interior_preserve_post = !layout.upscale
        && !layout.references.is_empty()
        && is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, total_cond_refs);
    let (rgba_out, out_w, out_h, remaining_crop_box) = if let (Some(mask), Some(canvas), Some(frame), Some(source)) =
        (&outpaint_mask, &raw_edit_source, &layout.edit_frame, layout.references.first())
    {
        let paste = outpaint_paste_allowed(
            Some(mask), frame, source.src_width, source.src_height, layout.width, layout.height,
        );
        paste_original_rgba8(&mut rgba_full, canvas, mask, paste).map_err(|e| AuthorError::InvalidOp {
            op: "flux3_klein::paste_original".into(),
            detail: e.to_string(),
        })?;
        (rgba_full, layout.width, layout.height, layout.single_ref_crop_box)
    } else if should_apply_in_place_edit_snapback(
        layout.has_edit_target,
        layout.upscale,
        interior_preserve_post,
        layout.edit_frame,
        !layout.references.is_empty(),
    ) {
        let (cropped, cw, ch) = match layout.single_ref_crop_box {
            Some((l, t, cw, ch))
                if cw > 0 && ch > 0 && l + cw <= layout.width && t + ch <= layout.height =>
            {
                let (sw, lu, tu, cwu, chu) = (
                    layout.width as usize,
                    l as usize,
                    t as usize,
                    cw as usize,
                    ch as usize,
                );
                let mut out = Vec::with_capacity(cwu * chu * 4);
                for y in tu..(tu + chu) {
                    let start = (y * sw + lu) * 4;
                    out.extend_from_slice(&rgba_full[start..start + cwu * 4]);
                }
                (out, cw, ch)
            }
            _ => (rgba_full, layout.width, layout.height),
        };
        let src = load_full_res_edit_snapback_source(
            req,
            &layout.references[0].artifact_id,
            layout.edit_frame,
            "flux3_klein::edit_snapback",
        )
        .await?;
        let snapped = apply_in_place_edit_snapback_rgba8(&src, cropped, cw, ch, "flux.3-klein")?;
        (snapped, cw, ch, None)
    } else {
        (rgba_full, layout.width, layout.height, layout.single_ref_crop_box)
    };
    req.set_output_meta("steps", serde_json::json!(sampler.num_steps()));
    req.set_output_meta("guidance", serde_json::json!(layout.guidance_scale));
    finish_rgba8_webp_output(req, rgba_out, out_w, out_h, remaining_crop_box).await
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

    fn catalog_edit_frame(f: &CatalogEditFrame) -> EditFrame {
        EditFrame::rect(f.x, f.y, f.w, f.h).with_preserve_interior(f.preserve_interior)
    }

    fn from_generate(i: &GenerateInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, false, i.edit_frame.as_ref().map(Self::catalog_edit_frame));
        (c.steps, c.guidance, c.negative_prompt) = (i.steps, i.guidance, i.negative_prompt.clone());
        Self::build(c, &i.boxes, i.regions.as_deref())
    }
    fn from_turbo(i: &GenerateTurboInput) -> strassen_model::Result<Self> {
        let mut c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), i.megapixels, i.seed, true, i.edit_frame.as_ref().map(Self::catalog_edit_frame));
        c.steps = i.steps;
        Self::build(c, &i.boxes, i.regions.as_deref())
    }
    fn from_image(i: &ImageInput) -> strassen_model::Result<Self> {
        let c = ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels as f64), i.seed, i.turbo, i.edit_frame.as_ref().map(Self::catalog_edit_frame));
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

fn flux3_klein_custom_mounts() -> CustomSlotMountFn {
    let mount_vae = vae_slot_mount(VAE_SLOT, DIT_SLOT, |store, slot, ckpt, comp| {
        mount_autoencoder_kl_slot(store, slot, ckpt, comp)
            .map_err(|e| ModelError::Weights(format!("mount AutoencoderKLFlux2 slot `{slot}`: {e}")))
    });
    Arc::new(move |engine, store, weights, slot_configs, resources| {
        mount_vae(engine, store, weights, slot_configs, resources)?;
        let cfg = slot_configs
            .get(DIT_SLOT)
            .and_then(|v| serde_json::from_value::<Flux3KleinConfig>(v.clone()).ok())
            .unwrap_or_else(Flux3KleinConfig::distilled);
        let outlier_layers = detect_flux3_klein_outlier_qk_layers(store, DIT_SLOT, &cfg);
        if outlier_layers.len() > 2 {
            tracing::info!(
                ?outlier_layers,
                "FLUX.3 Klein QK-norm outlier blocks protected with lossless exact attention"
            );
        }
        resources.insert(
            FLUX3_KLEIN_OUTLIER_QK_LAYERS_RESOURCE_KEY.to_owned(),
            Arc::new(outlier_layers),
        );
        Ok(())
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering FLUX.3 Klein's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &FLUX3_KLEIN_SPEC,
        BoundaryWirePolicy::image_dit_single(),
        flux3_klein_custom_mounts(),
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
    use strassen_model::diffusion::{PreparedImageRefRgba, prepare_image_reference_rgba};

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
    fn flux3_klein_kv_cache_base_parity_refreshes_3tier_cfg_and_pause_resume() {
        use strassen::author::CheckpointWeightStore;
        use strassen::yield_gate::StepYieldGate;
        use strassen_model::{HostAuthorSession, InvokeMeta, LocalRunHarness};

        // 1. Policy, warmup & refresh-schedule invariants (B3, B4, M2, M4, Fix 2):
        let exact = KleinPrefixOptPolicy::for_profile(InferenceProfile::Exact);
        assert!(
            !exact.kv_enabled
                && exact.spatial_prune.is_none()
                && exact.kv_warmup_steps == 0
                && exact.kv_refresh_schedule == KleinKvRefreshSchedule::None
        );
        let quality = KleinPrefixOptPolicy::for_profile(InferenceProfile::Quality);
        assert!(
            quality.spatial_prune.is_none()
                && quality.kv_warmup_steps == 4
                && quality.kv_refresh_schedule == KleinKvRefreshSchedule::Half
                && quality.kv_min_cond_tokens == KLEIN_DEFAULT_KV_MIN_COND_TOKENS
        );
        let fast = KleinPrefixOptPolicy::for_profile(InferenceProfile::Fast);
        assert!(
            fast.spatial_prune == Some(SpatialRefPruneConfig::default())
                && fast.kv_warmup_steps == 4
                && fast.kv_refresh_schedule == KleinKvRefreshSchedule::OneThird
                && fast.kv_min_cond_tokens == KLEIN_DEFAULT_KV_MIN_COND_TOKENS
        );
        let aggr = KleinPrefixOptPolicy::for_profile(InferenceProfile::Aggressive);
        assert!(
            aggr.spatial_prune == Some(SpatialRefPruneConfig::aggressive())
                && aggr.kv_warmup_steps == 4
                && aggr.kv_refresh_schedule == KleinKvRefreshSchedule::None
                && aggr.kv_min_cond_tokens == KLEIN_DEFAULT_KV_MIN_COND_TOKENS
        );
        for policy in [exact, quality, fast, aggr, KleinPrefixOptPolicy::default()] {
            assert!(!policy.kv_enabled, "small text and prices were wrong with it: {policy:?}");
        }
        // Refresh schedule bounds (always strictly `> first_capture_step` and `< total_steps - 1`, never panics!).
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(4, 50), vec![25]);
        assert_eq!(KleinKvRefreshSchedule::OneThird.resolve(2, 50), vec![16]);
        assert_eq!(KleinKvRefreshSchedule::None.resolve(0, 50), Vec::<usize>::new());
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(15, 50), vec![25]);
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(25, 50), Vec::<usize>::new());
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(0, 1), Vec::<usize>::new());
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(0, 2), Vec::<usize>::new());
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(4, 5), Vec::<usize>::new());
        assert_eq!(KleinKvRefreshSchedule::Half.resolve(5, 5), Vec::<usize>::new());

        let make_store = |cfg: &Flux3KleinConfig| -> Arc<CheckpointWeightStore> {
            let store = Arc::new(CheckpointWeightStore::new());
            let manifest = derive_manifest_from_author_forward(cfg).unwrap();
            for (t_idx, w) in manifest.weights.iter().enumerate() {
                let shape: Vec<usize> = w.shape.to_u64_vec().into_iter().map(|d| d as usize).collect();
                let numel: usize = shape.iter().product();
                let is_norm = w.key.contains(".norm_");
                let vals: Vec<f32> = (0..numel)
                    .map(|i| {
                        if is_norm {
                            1.0 + (((t_idx * 7 + i * 3) % 11) as f32 - 5.0) * 0.01
                        } else {
                            let h = (t_idx as u64 + 1)
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add((i as u64).wrapping_mul(2654435761));
                            (((h >> 16) % 97) as f32 - 48.0) * 0.008
                        }
                    })
                    .collect();
                store.insert_bf16("model", w.key.clone(), shape, &vals).unwrap();
            }
            store
        };

        let base_cfg = Flux3KleinConfig {
            dim: 16,
            num_heads: 2,
            head_dim: 8,
            mlp_ratio: 2.0,
            in_channels: 8,
            cond_in_channels: 8,
            out_channels: 8,
            joint_attention_dim: 16,
            timestep_channels: 16,
            num_mode_blocks: 1,
            num_single_blocks: 2,
            eps: 1e-6,
            rope_theta: 10_000.0,
            axes_dims_rope: [2, 2, 2, 2],
            flow_map: false,
        };
        let store = make_store(&base_cfg);
        let mut host = HostAuthorSession::open_cpu(
            strassen::engine::Engine::cpu(strassen::SmArch::Sm89),
            store,
        )
        .unwrap()
        .with_default_slot("model");

        let (rows, cols, pos_seq, neg_seq_eq, neg_seq_diff) = (2u32, 2u32, 3usize, 3usize, 2usize);
        let img_tokens = 4usize;
        let ref_specs = vec![(2u32, 2u32, 0u32, 0u32)];
        let rope_pos = flux3_rope_tables_with_compressed_refs(rows, cols, pos_seq, &ref_specs, None, &base_cfg).unwrap();
        let rope_neg_diff = flux3_rope_tables_with_compressed_refs(rows, cols, neg_seq_diff, &ref_specs, None, &base_cfg).unwrap();

        let x_vals: Vec<f32> = (0..img_tokens * 8).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();
        let pos_vals: Vec<f32> = (0..pos_seq * 16).map(|i| ((i % 11) as f32 - 5.0) * 0.12).collect();
        let neg_eq_vals: Vec<f32> = (0..neg_seq_eq * 16).map(|i| ((i % 9) as f32 - 4.0) * 0.10).collect();
        let neg_diff_vals: Vec<f32> = (0..neg_seq_diff * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.11).collect();
        let ref_vals: Vec<f32> = (0..4 * 8).map(|i| ((i % 15) as f32 - 7.0) * 0.14).collect();

        // 2. B3 invariant: `run_klein_kv_cache_denoise` MUST refuse `cfg.flow_map == true` loudly!
        {
            let mut fm_cfg = base_cfg.clone();
            fm_cfg.flow_map = true;
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            let (rp_c, xv, pv, rv) = (rope_pos.clone(), x_vals.clone(), pos_vals.clone(), ref_vals.clone());
            let err = host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let attn = DenseAttention::default();
                    let cur = req.import(HostTensor::from_f32(&xv, [img_tokens, 8])?).await?;
                    let pos_dev = req.import(HostTensor::from_f32_as(&pv, [pos_seq, 16], DType::Bf16)?).await?;
                    let ref_dev = req.import(HostTensor::from_f32_as(&rv, [4, 8], DType::Bf16)?).await?;
                    let (cp, sp) = import_rope_pair(req, &rp_c, DType::F32).await?;
                    let tz = req.import(timestep_sinusoidal_host_tensor(0.0, 16)?).await?;
                    let sampler = Sampler::new(SamplerKind::Euler, Grid::flow_match_shifted(4, FLUX3_ALPHA)?, PredictionKind::Velocity)?;
                    let sv: Vec<StepInfo> = sampler.steps().collect();
                    let pol = KleinPrefixOptPolicy { kv_min_cond_tokens: 0, ..KleinPrefixOptPolicy::default() };
                    run_klein_kv_cache_denoise(
                        req, &fm_cfg, cur, &pos_dev, pos_seq, None, &ref_dev,
                        img_tokens, 4, &cp, &sp, None, &tz, &sv, 0, 1.0, None, &pol,
                        KvResidencyPolicy::ForceVram, &attn, false,
                    )
                    .await
                    .map(|_| ())
                })
            });
            assert!(err.is_err(), "run_klein_kv_cache_denoise must refuse cfg.flow_map == true");
        }

        // 2b. `cr-595` `Request::place_kv_cache` integration: fits cleanly on a roomy card
        //     (`ForceVram`) and declines cleanly (`None`) on a tight card (1 KiB cap) so 6 GiB
        //     cards never thrash blocks off VRAM.
        {
            let check_place = |budget_bytes: u64| -> Option<KvResidencyPolicy> {
                let mut harness = LocalRunHarness::new().with_engine(
                    strassen::engine::Engine::cpu_with_vram_budget(strassen::SmArch::Sm120, budget_bytes),
                );
                let mut h_card = HostAuthorSession::open_cpu(
                    Arc::clone(&harness.engine),
                    make_store(&base_cfg),
                )
                .unwrap()
                .with_default_slot("model");
                let mut env = harness.env();
                let cfg_c = base_cfg.clone();
                h_card
                    .run_request(&mut env, 1, move |req| {
                        Box::pin(async move {
                            let attn = DenseAttention::default();
                            flux3_klein_kv_cache_place(
                                req, &cfg_c, img_tokens, pos_seq, Some(neg_seq_eq), 4,
                                KvStorageDType::Fp8E4m3, &attn,
                            )
                        })
                    })
                    .unwrap()
            };
            assert_eq!(check_place(64 << 20), Some(KvResidencyPolicy::ForceVram));
            assert_eq!(check_place(1024), None);
        }

        // 3. Single-step BF16 Capture -> Reuse exact parity vs uncached Base batched `B = 2` CFG!
        let (uncached_v, reused_v) = {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            let (cfg_c, rp_c) = (base_cfg.clone(), rope_pos.clone());
            let (xv, pv, nev, rv) = (x_vals.clone(), pos_vals.clone(), neg_eq_vals.clone(), ref_vals.clone());
            host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    let attn = DenseAttention::default();
                    let x_dev = req.import(HostTensor::from_f32_as(&xv, [img_tokens, 8], DType::Bf16)?).await?;
                    let pos_dev = req.import(HostTensor::from_f32_as(&pv, [pos_seq, 16], DType::Bf16)?).await?;
                    let neg_dev = req.import(HostTensor::from_f32_as(&nev, [neg_seq_eq, 16], DType::Bf16)?).await?;
                    let ref_dev = req.import(HostTensor::from_f32_as(&rv, [4, 8], DType::Bf16)?).await?;
                    let (cp, sp) = import_rope_pair(req, &rp_c, DType::F32).await?;
                    let ci = req.compute(&cp, |ops, c| ops.slice(c, 0, 0, img_tokens)).await?;
                    let si = req.compute(&sp, |ops, s| ops.slice(s, 0, 0, img_tokens)).await?;
                    let tz = req.import(timestep_sinusoidal_host_tensor(0.0, 16)?).await?;
                    let ts = req.import(timestep_sinusoidal_host_tensor(0.8, 16)?).await?;

                    let pos_c = req
                        .compute_many(&(&tz, &pos_dev, &cp, &sp, &ref_dev), |ops, (t_z, pe, c, s, rl)| {
                            let ri = Some((rl, ops.slice(c, 0, img_tokens + pos_seq, 4)?, ops.slice(s, 0, img_tokens + pos_seq, 4)?));
                            flux3_klein_conditions_forward(
                                ops, &cfg_c, t_z, pe, ops.slice(c, 0, img_tokens, pos_seq)?,
                                ops.slice(s, 0, img_tokens, pos_seq)?, ri, &attn,
                            )
                        })
                        .await?;
                    let neg_c = req
                        .compute_many(&(&tz, &neg_dev, &cp, &sp), |ops, (t_z, ne, c, s)| {
                            flux3_klein_conditions_forward(
                                ops, &cfg_c, t_z, ne, ops.slice(c, 0, img_tokens, neg_seq_eq)?,
                                ops.slice(s, 0, img_tokens, neg_seq_eq)?, None, &attn,
                            )
                        })
                        .await?;
                    let uncached = req
                        .compute(
                            &(
                                (&x_dev, &ts, &pos_c[0], &pos_c[1]),
                                (&cp, &sp, (&pos_c[2], &pos_c[3])),
                                (&neg_c[0], &neg_c[1]),
                            ),
                            |ops, ((x, t_s, ph, pm), (c, s, rc), (nh, nm))| {
                                flux3_klein_cached_step_forward(
                                    ops, &cfg_c, x, t_s, ph, pm, c, s, Some(rc),
                                    Some((nh, nm, c, s, 4.0)), &attn,
                                )
                            },
                        )
                        .await?;

                    let mut pro = req
                        .compute_many(&((&x_dev, &ts), (&ci, &si)), |ops, ((x, t_s), (c, s))| {
                            flux3_klein_step_image_prologue(ops, &cfg_c, x, t_s, c, s, &attn)
                        })
                        .await?;
                    let mod_final = pro.pop().unwrap();
                    let smi = pro.pop().unwrap();
                    let img_h = pro.pop().unwrap();
                    let mut kv = req.create_kv_cache(KvCacheConfig::new(cfg_c.num_single_blocks))?;
                    let mut joint2 = req
                        .compute(&((&img_h, &pos_c[0], &pos_c[2]), &neg_c[0]), |ops, ((ih, pt, rh), nt)| {
                            let cj = ops.concat(&[ih, pt, rh], 0)?;
                            let uj = ops.concat(&[ih, nt, rh], 0)?;
                            ops.concat(&[cj, uj], 0)
                        })
                        .await?;
                    for l in 0..cfg_c.num_single_blocks {
                        let mut outs = req
                            .compute_many(
                                &((&joint2, &smi, &pos_c[1]), (Some(&pos_c[3]), Some(&neg_c[1]), &cp, &sp)),
                                |ops, ((j2, m_i, m_t), (m_r, m_n, c, s))| {
                                    flux3_klein_single_block_capture(
                                        ops, &cfg_c, l, j2, m_i, m_t, m_r, m_n, c, s,
                                        img_tokens, pos_seq, 4, true, &attn,
                                    )
                                },
                            )
                            .await?;
                        let vp = outs.pop().unwrap();
                        let kp = outs.pop().unwrap();
                        joint2 = outs.pop().unwrap();
                        kv.write_layer(l, &kp, &vp)?;
                    }
                    let mut h2 = req.compute(&img_h, |ops, ih| ops.concat(&[ih, ih], 0)).await?;
                    for l in 0..cfg_c.num_single_blocks {
                        let (kp, vp) = kv.read_layer(l)?;
                        h2 = req
                            .compute(&((&h2, &smi), (&ci, &si), (&kp, &vp)), |ops, ((x, m_i), (c, s), (k, v))| {
                                flux3_klein_single_block_reuse(ops, &cfg_c, l, x, m_i, c, s, (k, v), 2, &attn)
                            })
                            .await?;
                    }
                    let reused = req
                        .compute(&(&h2, &mod_final), |ops, (b_img, mf)| {
                            let bv = flux3_klein_project_head(ops, &cfg_c, b_img, mf, img_tokens, 2)?;
                            let c32 = ops.cast(ops.slice(bv, 0, 0, img_tokens)?, DType::F32)?;
                            let u32 = ops.cast(ops.slice(bv, 0, img_tokens, img_tokens)?, DType::F32)?;
                            ops.add(u32, ops.scale(ops.subtract(c32, u32)?, 4.0)?)
                        })
                        .await?;
                    Ok((req.readback(&uncached).await?.to_f32()?, req.readback(&reused).await?.to_f32()?))
                })
            })
            .unwrap()
        };
        let max_diff = uncached_v
            .iter()
            .zip(reused_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "FLUX.3 Klein Base BF16 KvCache single-step reuse must match uncached full-seq (max_diff={max_diff})"
        );

        // 4. B4: Multi-step (6-step) Base uncached vs `run_klein_kv_cache_denoise` parity
        //    (QuarterAndHalf refreshes at steps 1 and 3, BF16 + FP8, batched CFG AND unguided) +
        //    3-tier (`ForceVram`, `ForceHost`, `ForceDisk` encrypted) bit-identical execution!
        let mut sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(6, FLUX3_ALPHA).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let steps_vec: Vec<StepInfo> = sampler.steps().collect();
        let t_sins: Vec<_> = steps_vec
            .iter()
            .map(|st| timestep_sinusoidal_host_tensor(st.sigma(), base_cfg.timestep_channels))
            .collect::<Result<_>>()
            .unwrap();
        sampler = sampler.with_tensor_table("t_sin", t_sins).unwrap();

        let run_uncached_base = |host: &mut HostAuthorSession, with_cfg: bool| -> Vec<f32> {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            let (cfg_c, rp_c, samp_c) = (base_cfg.clone(), rope_pos.clone(), sampler.clone());
            let (xv, pv, nev, rv) = (x_vals.clone(), pos_vals.clone(), neg_eq_vals.clone(), ref_vals.clone());
            host.run_request(&mut env, 6, move |req| {
                Box::pin(async move {
                    let attn = DenseAttention::default();
                    let cur = req.import(HostTensor::from_f32(&xv, [img_tokens, 8])?).await?;
                    let pos_dev = req.import(HostTensor::from_f32_as(&pv, [pos_seq, 16], DType::Bf16)?).await?;
                    let neg_dev = req.import(HostTensor::from_f32_as(&nev, [neg_seq_eq, 16], DType::Bf16)?).await?;
                    let ref_dev = req.import(HostTensor::from_f32_as(&rv, [4, 8], DType::Bf16)?).await?;
                    let (cp, sp) = import_rope_pair(req, &rp_c, DType::F32).await?;
                    let tz = req.import(timestep_sinusoidal_host_tensor(0.0, 16)?).await?;
                    let pos_c = req
                        .compute_many(&(&tz, &pos_dev, &cp, &sp, &ref_dev), |ops, (t_z, pe, c, s, rl)| {
                            let ri = Some((rl, ops.slice(c, 0, img_tokens + pos_seq, 4)?, ops.slice(s, 0, img_tokens + pos_seq, 4)?));
                            flux3_klein_conditions_forward(
                                ops, &cfg_c, t_z, pe, ops.slice(c, 0, img_tokens, pos_seq)?,
                                ops.slice(s, 0, img_tokens, pos_seq)?, ri, &attn,
                            )
                        })
                        .await?;
                    let neg_c = if with_cfg {
                        let o = req
                            .compute_many(&(&tz, &neg_dev, &cp, &sp), |ops, (t_z, ne, c, s)| {
                                flux3_klein_conditions_forward(
                                    ops, &cfg_c, t_z, ne, ops.slice(c, 0, img_tokens, neg_seq_eq)?,
                                    ops.slice(s, 0, img_tokens, neg_seq_eq)?, None, &attn,
                                )
                            })
                            .await?;
                        Some((o[0].clone(), o[1].clone()))
                    } else {
                        None
                    };
                    let ref_cached = (pos_c[2].clone(), pos_c[3].clone());
                    let cond = ((pos_c[0].clone(), pos_c[1].clone(), cp, sp, ref_cached), neg_c);
                    let fin = req
                        .sample(cur, &samp_c, &cond, |ops, x_f32, st, ((ph, pm, c, s, rc), nc)| {
                            flux3_klein_cached_step_forward(
                                ops,
                                &cfg_c,
                                ops.cast(x_f32, DType::Bf16)?,
                                st.tensor("t_sin")?,
                                ph,
                                pm,
                                c,
                                s,
                                Some(rc),
                                nc.map(|(nh, nm)| (nh, nm, c, s, 4.0)),
                                &attn,
                            )
                        })
                        .await?;
                    req.readback(&fin).await?.to_f32()
                })
            })
            .unwrap()
        };

        let work_dir = tempfile::tempdir().unwrap();
        let run_kv_base = |host: &mut HostAuthorSession,
                           dtype: KvStorageDType,
                           tier: KvResidencyPolicy,
                           encrypt: bool,
                           with_cfg: bool,
                           use_diff_neg: bool,
                           warmup_steps: usize| -> Vec<f32> {
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env().with_work_dir(work_dir.path());
            let (cfg_c, rp_c, rn_c, sv_c) = (base_cfg.clone(), rope_pos.clone(), rope_neg_diff.clone(), steps_vec.clone());
            let (xv, pv, rv) = (x_vals.clone(), pos_vals.clone(), ref_vals.clone());
            let nv = if use_diff_neg { neg_diff_vals.clone() } else { neg_eq_vals.clone() };
            let n_seq = if use_diff_neg { neg_seq_diff } else { neg_seq_eq };
            host.run_request(&mut env, 6, move |req| {
                Box::pin(async move {
                    let attn = DenseAttention::default();
                    let cur = req.import(HostTensor::from_f32(&xv, [img_tokens, 8])?).await?;
                    let pos_dev = req.import(HostTensor::from_f32_as(&pv, [pos_seq, 16], DType::Bf16)?).await?;
                    let neg_pair = with_cfg
                        .then_some((req.import(HostTensor::from_f32_as(&nv, [n_seq, 16], DType::Bf16)?).await?, n_seq));
                    let ref_dev = req.import(HostTensor::from_f32_as(&rv, [4, 8], DType::Bf16)?).await?;
                    let (cp, sp) = import_rope_pair(req, &rp_c, DType::F32).await?;
                    let neg_rope = if with_cfg {
                        if use_diff_neg {
                            Some(import_rope_pair(req, &rn_c, DType::F32).await?)
                        } else {
                            Some((cp.clone(), sp.clone()))
                        }
                    } else {
                        None
                    };
                    let tz = req.import(timestep_sinusoidal_host_tensor(0.0, 16)?).await?;
                    let pol = KleinPrefixOptPolicy {
                        kv_enabled: true,
                        kv_storage_dtype: dtype,
                        kv_policy: tier,
                        kv_encrypt_disk: encrypt,
                        kv_min_cond_tokens: 0,
                        kv_warmup_steps: warmup_steps,
                        kv_refresh_schedule: KleinKvRefreshSchedule::Half,
                        spatial_prune: None,
                    };
                    let SampleOutcome::Completed(fin) = run_klein_kv_cache_denoise(
                        req, &cfg_c, cur, &pos_dev, pos_seq, neg_pair.as_ref(), &ref_dev,
                        img_tokens, 4, &cp, &sp, neg_rope.as_ref(), &tz, &sv_c, 0,
                        if with_cfg { 4.0 } else { 1.0 }, None, &pol, tier, &attn, false,
                    )
                    .await?
                    else {
                        panic!("unexpected pause");
                    };
                    req.readback(&fin).await?.to_f32()
                })
            })
            .unwrap()
        };

        let uncached_cfg = run_uncached_base(&mut host, true);
        let uncached_unguided = run_uncached_base(&mut host, false);
        // Verify BOTH `kv_warmup_steps = 0` AND `kv_warmup_steps = 2` (live early layout warmup)!
        for warmup in [0usize, 2] {
            let kv_bf16_cfg = run_kv_base(&mut host, KvStorageDType::Bf16, KvResidencyPolicy::ForceVram, false, true, false, warmup);
            let kv_bf16_unguided = run_kv_base(&mut host, KvStorageDType::Bf16, KvResidencyPolicy::ForceVram, false, false, false, warmup);
            let cfg_bf16_diff = uncached_cfg.iter().zip(kv_bf16_cfg.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            let ung_bf16_diff = uncached_unguided.iter().zip(kv_bf16_unguided.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(cfg_bf16_diff < 5e-2, "FLUX.3 Klein Base multi-step CFG BF16 KvCache (warmup={warmup}) must track uncached (max_diff={cfg_bf16_diff})");
            assert!(ung_bf16_diff < 5e-2, "FLUX.3 Klein Base multi-step unguided BF16 KvCache (warmup={warmup}) must track uncached (max_diff={ung_bf16_diff})");
        }

        let vram = run_kv_base(&mut host, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceVram, false, true, false, 2);
        let host_t = run_kv_base(&mut host, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceHost, false, true, false, 2);
        let disk = run_kv_base(&mut host, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceDisk, true, true, false, 2);
        let cfg_fp8_diff = uncached_cfg.iter().zip(vram.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(cfg_fp8_diff < 5e-2, "FLUX.3 Klein Base multi-step CFG FP8 KvCache (warmup=2) must track uncached (max_diff={cfg_fp8_diff})");
        assert_eq!(vram.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), host_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(vram.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), disk.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let dual_vram = run_kv_base(&mut host, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceVram, false, true, true, 2);
        let dual_host = run_kv_base(&mut host, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceHost, false, true, true, 2);
        assert_eq!(
            dual_vram.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            dual_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "dual-cache CFG (pos_seq != neg_seq) must match bit-for-bit across tiers"
        );

        // 5. M3: `cr-497` pause/resume round-trip with `KvCache` enabled + `ref_compressed_coords = Some(...)`!
        let mut comp_layout = package()
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "portrait of <r0>", "references": { "r0": "img0" } },
                    "width": 64, "height": 64, "seed": 77, "guidance": 4.0
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<KleinResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        comp_layout.width = 32;
        comp_layout.height = 32;
        // 3×3 uncompressed ref grid compressed down to 4 mixed 1×1 + 2×2 centroid tokens!
        let comp_ref_grids = vec![(3u32, 3u32)];
        let comp_coords = vec![Some(vec![(0.0_f32, 0.0_f32), (0.5_f32, 1.5_f32), (2.0_f32, 0.0_f32), (2.0_f32, 2.0_f32)])];
        let rope_comp = flux3_rope_tables_with_compressed_refs(
            rows, cols, pos_seq, &[(3, 3, 0, 0)], Some(&comp_coords), &base_cfg,
        )
        .unwrap();

        let run_kv_pause_seg = |host: &mut HostAuthorSession, resume: Option<Vec<u8>>, pause_immediately: bool|
            -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)>
        {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_immediately {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            });
            let (cfg_c, lay_c, rp_c, sv_c, rg_c, cc_c) = (
                base_cfg.clone(), comp_layout.clone(), rope_comp.clone(),
                steps_vec.clone(), comp_ref_grids.clone(), comp_coords.clone(),
            );
            let (xv, pv, nev, rv, gate_c) = (
                x_vals.clone(), pos_vals.clone(), neg_eq_vals.clone(), ref_vals.clone(), Arc::clone(&gate),
            );
            let res = host.run_request(&mut env, 6, move |req| {
                Box::pin(async move {
                    let attn = DenseAttention::default();
                    let (start_step, cur, pos_dev, neg_dev, ref_dev) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let ck = decode_klein_resume_checkpoint(
                                &raw, &lay_c, &cfg_c, rows, cols, false, 1, 6,
                            )?;
                            assert_eq!(ck.meta.ref_compressed_coords.as_ref(), Some(&cc_c));
                            (
                                ck.next_step,
                                req.import(ck.latent).await?,
                                req.import(ck.pos_embeds).await?,
                                req.import(ck.neg_embeds.expect("neg_embeds")).await?,
                                req.import(ck.ref_latents.expect("ref_latents")).await?,
                            )
                        } else {
                            (
                                0usize,
                                req.import(HostTensor::from_f32(&xv, [img_tokens, 8])?).await?,
                                req.import(HostTensor::from_f32_as(&pv, [pos_seq, 16], DType::Bf16)?).await?,
                                req.import(HostTensor::from_f32_as(&nev, [neg_seq_eq, 16], DType::Bf16)?).await?,
                                req.import(HostTensor::from_f32_as(&rv, [4, 8], DType::Bf16)?).await?,
                            )
                        };
                    if pause_immediately {
                        gate_c.request_clean_yield();
                    }
                    let (cp, sp) = import_rope_pair(req, &rp_c, DType::F32).await?;
                    let tz = req.import(timestep_sinusoidal_host_tensor(0.0, 16)?).await?;
                    let pol = KleinPrefixOptPolicy {
                        kv_enabled: true,
                        kv_storage_dtype: KvStorageDType::Fp8E4m3,
                        kv_policy: KvResidencyPolicy::ForceVram,
                        kv_encrypt_disk: false,
                        kv_min_cond_tokens: 0,
                        kv_warmup_steps: 2,
                        kv_refresh_schedule: KleinKvRefreshSchedule::Half,
                        spatial_prune: None,
                    };
                    let neg_pair = (neg_dev.clone(), neg_seq_eq);
                    let neg_rope = (cp.clone(), sp.clone());
                    match run_klein_kv_cache_denoise(
                        req, &cfg_c, cur, &pos_dev, pos_seq, Some(&neg_pair), &ref_dev,
                        img_tokens, 4, &cp, &sp, Some(&neg_rope), &tz, &sv_c, start_step,
                        4.0, None, &pol, KvResidencyPolicy::ForceVram, &attn, true,
                    )
                    .await?
                    {
                        SampleOutcome::Completed(fin) => req.readback(&fin).await?.to_f32(),
                        SampleOutcome::Paused { state_tensors, next_step, total_steps } => {
                            let mut w = StepCheckpointWriter::new(
                                KLEIN_CHECKPOINT_KIND,
                                next_step,
                                total_steps,
                                KleinResumeMeta {
                                    seed: lay_c.seed,
                                    rows,
                                    cols,
                                    pos_seq,
                                    neg_seq: Some(neg_seq_eq),
                                    ref_grids: rg_c,
                                    ref_compressed_coords: Some(cc_c),
                                    primary_ref_rope_offset: None,
                                    has_start_latent: false,
                                },
                            );
                            w.push_tensor(req, "latent", &state_tensors[0]).await?;
                            w.push_tensor(req, "pos_embeds", &pos_dev).await?;
                            w.push_tensor(req, "neg_embeds", &neg_dev).await?;
                            w.push_tensor(req, "ref_latents", &ref_dev).await?;
                            match w.finish_paused(req)? {}
                        }
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused { state: Some(state), next_step, total_steps }) => {
                    Err((next_step, total_steps, state.bytes().to_vec()))
                }
                Err(other) => panic!("unexpected klein kv pause/resume error: {other:?}"),
            }
        };
        let uninterrupted_comp = run_kv_pause_seg(&mut host, None, false).unwrap();
        let (ns, tot, ckpt_bytes) = run_kv_pause_seg(&mut host, None, true).unwrap_err();
        assert_eq!((ns, tot), (1, 6));
        let resumed_comp = run_kv_pause_seg(&mut host, Some(ckpt_bytes), false).unwrap();
        let resume_diff = uninterrupted_comp
            .iter()
            .zip(resumed_comp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            resume_diff < 5e-2,
            "FLUX.3 Klein KvCache cr-497 pause/resume with ref_compressed_coords must match uninterrupted run (max_diff={resume_diff})"
        );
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
    fn upscale_sampler_multistep_shifted_schedule_and_unified_default_denoise() {
        use cozy_plugin_spec::ModelInputs as _;

        // 1. Default denoise constant matches catalog wire default (`0.35`).
        assert_eq!(FLUX3_UPSCALE_DEFAULT_DENOISE, 0.35);
        let parsed = UpscaleInput::from_wire_value(json!({"image": "img0"})).unwrap();
        assert_eq!(parsed.denoise, FLUX3_UPSCALE_DEFAULT_DENOISE);

        // 2. Low/medium denoise (`0.10..=0.75`) where `InsertSigma` collapses to `< 4` steps runs
        //    the compact shifted sub-schedule of `ceil(denoise * steps).clamp(2, 4)` steps from
        //    `denoise` down to `0.0` (never collapsing to 1 step for `denoise <= 0.5161` and
        //    never exceeding 4 steps like #6112's 5-step latency regression).
        for (denoise, expected_steps) in [
            (0.10, 2usize),
            (0.15, 3usize),
            (0.35, 4usize),
            (0.50, 4usize),
            (0.60, 4usize),
            (0.75, 4usize),
        ] {
            let sampler = build_klein_sampler(16, denoise, true).unwrap();
            assert_eq!(
                sampler.num_steps(),
                expected_steps,
                "upscale steps=16 denoise={denoise} expected {expected_steps} steps"
            );
            let sigmas = sampler.sigmas();
            assert_eq!(sigmas.len(), expected_steps + 1);
            assert!(
                (sigmas[0] - denoise as f32).abs() < 1e-6,
                "denoise={denoise}: sigmas[0]={} != {denoise}",
                sigmas[0]
            );
            assert_eq!(sigmas[expected_steps], 0.0_f32);
            assert!(
                sigmas.windows(2).all(|w| w[0] > w[1]),
                "denoise={denoise}: sigmas must strictly decrease: {sigmas:?}"
            );
        }

        // 3. High denoise (`0.85..0.99`) on 16-step Turbo and 50-step Base (`denoise = 0.80`)
        //    preserve the full canonical `InsertSigma` step counts (never collapsed to 4!).
        for (steps, denoise, expected_steps) in [
            (16usize, 0.85, 5usize),
            (16usize, 0.95, 9usize),
            (16usize, 0.99, 14usize),
            (50usize, 0.80, 10usize),
        ] {
            let sampler = build_klein_sampler(steps, denoise, true).unwrap();
            assert_eq!(
                sampler.num_steps(),
                expected_steps,
                "steps={steps} denoise={denoise} must keep canonical truncated step count {expected_steps}"
            );
            let sigmas = sampler.sigmas();
            assert!((sigmas[0] - denoise as f32).abs() < 1e-6);
            assert_eq!(sigmas[expected_steps], 0.0_f32);
            assert!(sigmas.windows(2).all(|w| w[0] > w[1]));
        }

        // 4. Full schedule (no start latent / `denoise == 1.0`) stays the canonical 16-step
        //    `FLUX3_ALPHA = 16.0` shifted schedule verbatim.
        let full = build_klein_sampler(16, 1.0, false).unwrap();
        assert_eq!(full.num_steps(), 16);
        assert!((full.sigmas()[0] - 1.0).abs() < 1e-6);
        assert_eq!(full.sigmas()[16], 0.0);
    }
}
