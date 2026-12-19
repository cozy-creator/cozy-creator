//! End-to-end Bria Fibo 2.0 denoising & VAE pipeline (`FlowMatchEulerDiscreteScheduler`,
//! strict-FP32 latents, 2-pass CFG, text-image noise gate `t <= 0.9`, `Flux2Vae`, and `LoraSet`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use strassen::adapter::{AttentionPolicy, LoraSet};
use strassen::ctx::StepCtx;
use strassen::diffusion::{CfgArgs, cfg_blend_f32_or_bf16, cfg_blend_slice_f32};
use strassen::engine::Engine;
use strassen::graph::{GraphStats, StepGraph};
use strassen::nn::{self, RopeTable};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result, StepYieldGate};
use strassen_components::fixture::{DeterministicNormalRng, bf16_bytes_to_f32, f32_to_bf16_bytes};
use strassen_components::hires::{
    hiflow_anchor_weight, hiflow_guide_velocity_host_f32, inverse_exp_shift_schedule,
};
use strassen_components::rope::{persist_rope, persist_tensor};
use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae, VaeTileConfig};
use strassen_media::image::RgbImage;
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8, resize_lanczos3_rgb8};

use crate::caption::BriaFibo2ImageProcessor;
use crate::config::{
    FIBO2_DEV_DEFAULT_GUIDANCE, FIBO2_DEV_DEFAULT_STEPS, FIBO2_MAX_TEXT_TOKENS,
    FIBO2_NATIVE_MAX_MEGAPIXELS, FIBO2_PIXEL_STRIDE, FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
    FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS, fibo2_resolution_mu,
    fibo2_sigmas_with_terminal,
};
use crate::model::{
    BriaFibo2Transformer2DModel, FIBO2_TEXT_PAD_LOGIT_BIAS, Fibo2PrecomputedText,
    build_fibo2_image_rope_scaled, build_fibo2_joint_rope_scaled,
};

/// Seed salt XOR'd with `params.seed` to draw independent Pass-2 hires refinement noise.
pub const FIBO2_HIRES_PASS2_SEED_SALT: u64 = 0x4849_5245_5302;

/// Fixed token-length bucket granularity (`128` tokens) for exact-masked Fibo 2.0 text
/// cross-injection bundles (`layers.{6, 14, 22, 30, 38}`).
///
/// Rounding cross-injection text sequence length up to multiples of `128` (while keeping
/// `bundles[0]` unpadded for the Perceiver Resampler and masking padded tail tokens with
/// [`crate::model::FIBO2_TEXT_PAD_LOGIT_BIAS`] via `AttnSpec::with_row_bias`) eliminates
/// per-prompt `StepGraph` invalidation (`inv=46`) across varying edit prompt lengths with
/// exact mathematical parity to unpadded execution and optimal 16-byte cuDNN bias alignment.
pub const FIBO2_TEXT_TOKEN_BUCKET_STEP: usize = 128;

/// Round `text_len` up to the next multiple of [`FIBO2_TEXT_TOKEN_BUCKET_STEP`] (`128`), clamping
/// inputs within `1..=FIBO2_MAX_TEXT_TOKENS` to `FIBO2_MAX_TEXT_TOKENS` (`0` passes through as `0`).
pub fn bucket_fibo2_text_len(text_len: usize) -> usize {
    if text_len == 0 {
        return 0;
    }
    let rounded = text_len
        .div_ceil(FIBO2_TEXT_TOKEN_BUCKET_STEP)
        .saturating_mul(FIBO2_TEXT_TOKEN_BUCKET_STEP);
    if text_len <= FIBO2_MAX_TEXT_TOKENS {
        rounded.min(FIBO2_MAX_TEXT_TOKENS)
    } else {
        rounded
    }
}

/// HiFlow-Lite low-frequency velocity anchor and high-frequency acceleration parameters for
/// Fibo 2.0 Pass-2 high-resolution refinement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fibo2HiFlowConfig {
    pub t_start: f64,
    pub t_end: f64,
    pub lambda0: f64,
    pub beta_hf: f64,
    pub beta_hf_t_min: f64,
    pub beta_hf_t_max: f64,
}

impl Fibo2HiFlowConfig {
    /// Evaluate `(lambda, beta_hf)` at rectified-flow timestep `sigma`.
    #[inline]
    pub fn weights_at(&self, sigma: f64) -> (f64, f64) {
        let lambda = hiflow_anchor_weight(sigma, self.t_start, self.t_end, self.lambda0);
        let beta_hf = if self.beta_hf > 0.0
            && (self.beta_hf_t_min..=self.beta_hf_t_max).contains(&sigma)
        {
            self.beta_hf
        } else {
            0.0
        };
        (lambda, beta_hf)
    }
}

/// Computed Pass-2 high-resolution refinement plan (schedule, guidance, and HiFlow-Lite config).
#[derive(Debug, Clone, PartialEq)]
pub struct Fibo2HiresPass2Plan {
    pub t_start: f64,
    pub refine_steps: usize,
    pub guidance_scale: f32,
    pub mu: f64,
    pub sigmas: Vec<f64>,
    pub hiflow: Fibo2HiFlowConfig,
}

/// Compute Pass-1 native 1 MP dimensions preserving `(target_width, target_height)` aspect ratio.
pub fn fibo2_hires_base_size(target_width: u32, target_height: u32) -> (u32, u32) {
    let aspect = f64::from(target_width.max(1)) / f64::from(target_height.max(1));
    let area = (FIBO2_NATIVE_MAX_MEGAPIXELS * 1_048_576.0).round() as u32;
    BriaFibo2ImageProcessor::default().get_image_size(aspect, area)
}

/// Build the Pass-2 refinement plan for a `(target_width, target_height)` hires generation:
/// - **Dev (`!turbo`):** `t_start = 0.40` / `10` steps (≤2.5 MP) or `0.38` / `12` steps (>2.5 MP),
///   `guidance = guidance_scale.min(4.5)`, HiFlow-Lite `lambda0 = 0.30, t_end = 0.12`,
///   `beta_hf = 0.05` on `[0.10, 0.35]`.
/// - **Edit Turbo (`turbo`):** `t_start = 0.50`, `2` steps, `guidance = 1.0`,
///   HiFlow-Lite `lambda0 = 0.25, t_end = 0.12, beta_hf = 0.0`.
pub fn fibo2_hires_pass2_plan(
    target_width: u32,
    target_height: u32,
    turbo: bool,
    guidance_scale: f32,
) -> Fibo2HiresPass2Plan {
    let rows = (target_height / FIBO2_PIXEL_STRIDE).max(1) as usize;
    let cols = (target_width / FIBO2_PIXEL_STRIDE).max(1) as usize;
    let img_tokens = rows * cols;
    let mu = fibo2_resolution_mu(img_tokens);
    let target_mp = (f64::from(target_width) * f64::from(target_height)) / 1_048_576.0;

    if turbo {
        let t_start = 0.50;
        let refine_steps = 2;
        let sigmas = inverse_exp_shift_schedule(t_start, mu, refine_steps);
        Fibo2HiresPass2Plan {
            t_start,
            refine_steps,
            guidance_scale: 1.0,
            mu,
            sigmas,
            hiflow: Fibo2HiFlowConfig {
                t_start,
                t_end: 0.12,
                lambda0: 0.25,
                beta_hf: 0.0,
                beta_hf_t_min: 0.0,
                beta_hf_t_max: 0.0,
            },
        }
    } else {
        let (t_start, refine_steps) = if target_mp <= 2.5 {
            (0.40, 10)
        } else {
            (0.38, 12)
        };
        let sigmas = inverse_exp_shift_schedule(t_start, mu, refine_steps);
        Fibo2HiresPass2Plan {
            t_start,
            refine_steps,
            guidance_scale: guidance_scale.min(4.5),
            mu,
            sigmas,
            hiflow: Fibo2HiFlowConfig {
                t_start,
                t_end: 0.12,
                lambda0: 0.30,
                beta_hf: 0.05,
                beta_hf_t_min: 0.10,
                beta_hf_t_max: 0.35,
            },
        }
    }
}

fn tokens_to_chw_f32(tokens: &[f32], hw: usize, channels: usize) -> Vec<f32> {
    debug_assert_eq!(tokens.len(), hw * channels);
    let mut chw = vec![0.0_f32; hw * channels];
    for pos in 0..hw {
        let base = pos * channels;
        for c in 0..channels {
            chw[c * hw + pos] = tokens[base + c];
        }
    }
    chw
}

/// Generation parameters for [`Fibo2Pipeline::denoise`] / [`Fibo2Pipeline::generate_rgb8`].
#[derive(Debug, Clone)]
pub struct Fibo2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    /// Noise threshold `t <= text_images_max_noise_level` for enabling T2I `text_render` images
    /// (default `0.9`, matching Diffusers `BriaFibo2Pipeline.text_images_max_noise_level`).
    pub text_images_max_noise_level: f64,
}

impl Fibo2GenerateParams {
    pub fn dev(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_DEV_DEFAULT_STEPS,
            guidance_scale: FIBO2_DEV_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }

    pub fn edit_turbo(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_TURBO_DEFAULT_STEPS,
            guidance_scale: FIBO2_TURBO_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }
}

/// Packed BF16 latent tokens for one edit reference image (`[rows * cols, 128]`).
#[derive(Debug, Clone)]
pub struct Fibo2ContextLatent {
    pub tokens_bf16: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

/// Six-bundle text conditioning (`[6, seq_len, cap_feat_dim]` tightly packed BF16).
#[derive(Debug, Clone)]
pub struct Fibo2TextBundles {
    /// Tightly-packed BF16 bytes for 6 bundles, each `[seq_len, cap_feat_dim]`.
    pub bundles_bf16: [Vec<u8>; 6],
    pub seq_len: usize,
    pub cap_feat_dim: usize,
}

impl Fibo2TextBundles {
    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 || self.cap_feat_dim == 0 {
            return Err(Error::Config(
                "Fibo2TextBundles seq_len and cap_feat_dim must be non-zero".into(),
            ));
        }
        let expected = self.seq_len * self.cap_feat_dim * 2;
        for (i, b) in self.bundles_bf16.iter().enumerate() {
            if b.len() != expected {
                return Err(Error::Config(format!(
                    "Fibo2TextBundles bundle[{i}] byte length {} != expected {expected} ([{}, {}] BF16)",
                    b.len(),
                    self.seq_len,
                    self.cap_feat_dim
                )));
            }
        }
        Ok(())
    }

    /// Upload all 6 bundles to persistent `[1, seq_len, cap_feat_dim]` BF16 tensors with zero
    /// redundant D2D copies (`from_host_bf16` already allocates persistent storage) and aliasing
    /// bundle 3 to bundle 0 whenever their bytes are identical (`[8, 19, 30]`, 75 MiB vs 90 MiB).
    pub fn upload(&self, ctx: &StepCtx) -> Result<Vec<Tensor>> {
        self.upload_with_injection_bucket(ctx, None)
    }

    /// Upload bundle `0` unpadded (`[1, seq_len, cap_feat_dim]`, for the Perceiver Resampler) and
    /// bundles `1..=5` optionally zero-padded on the host to `[1, bucket_len, cap_feat_dim]`
    /// before H2D upload (for exact-masked cross-injection CUDA Graph reuse).
    pub fn upload_with_injection_bucket(
        &self,
        ctx: &StepCtx,
        injection_bucket_len: Option<usize>,
    ) -> Result<Vec<Tensor>> {
        self.validate()?;
        if let Some(bucket_len) = injection_bucket_len
            && bucket_len < self.seq_len
        {
            return Err(Error::Config(format!(
                "Fibo2TextBundles injection_bucket_len ({bucket_len}) < seq_len ({})",
                self.seq_len
            )));
        }
        let unpadded_injection = injection_bucket_len.is_none_or(|b| b == self.seq_len);
        let alias_b3 = unpadded_injection && self.bundles_bf16[3] == self.bundles_bf16[0];
        let mut out: Vec<Tensor> = Vec::with_capacity(6);
        for (idx, raw) in self.bundles_bf16.iter().enumerate() {
            if idx == 3 && alias_b3 {
                out.push(out[0].clone());
            } else if idx == 0 || unpadded_injection {
                out.push(ctx.from_host_bf16(raw, [1, self.seq_len, self.cap_feat_dim])?);
            } else {
                let bucket_len = injection_bucket_len.expect("checked above");
                let mut padded = vec![0u8; bucket_len * self.cap_feat_dim * 2];
                padded[..raw.len()].copy_from_slice(raw);
                out.push(ctx.from_host_bf16(&padded, [1, bucket_len, self.cap_feat_dim])?);
            }
        }
        Ok(out)
    }
}

/// Complete conditioning bundle passed to [`Fibo2Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseConditioning {
    /// Primary prompt bundles (with edit images & text images if any).
    pub prompt: Fibo2TextBundles,
    /// Optional base T2I prompt bundles without `text_render` images (used while
    /// `sigma > text_images_max_noise_level`).
    pub base: Option<Fibo2TextBundles>,
    /// Optional negative prompt bundles (required when `guidance_scale > 1.0`).
    pub negative: Option<Fibo2TextBundles>,
    /// Optional encoded edit reference image latents (0..=5).
    pub context_latents: Vec<Fibo2ContextLatent>,
}

/// Output of [`Fibo2Pipeline::denoise`]: final denoised FP32 packed latent tokens.
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseOutput {
    /// Final denoised packed tokens `[rows * cols, 128]` in FP32.
    pub latents_f32: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Generated Fibo-2 pixels, optionally encoded as a PNG.
#[derive(Debug, Clone)]
pub struct Fibo2GenerateOutput {
    pub image: DecodedFlux2Image,
    /// Empty on cancellation or when the caller requested raw pixels.
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

impl Fibo2GenerateOutput {
    fn cancelled(params: &Fibo2GenerateParams, steps_executed: usize) -> Self {
        Self {
            image: DecodedFlux2Image {
                rgba8: Vec::new(),
                width: params.width,
                height: params.height,
                stats: strassen_media::image::PixelIntegrityStats {
                    width: params.width,
                    height: params.height,
                    elements: 0,
                    non_finite: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                },
            },
            png_bytes: Vec::new(),
            steps_executed,
            cancelled: true,
        }
    }
}

/// Strict-FP32 CFG + FlowMatch Euler update executed entirely on-device (GPU or CPU),
/// eliminating per-step D2H/H2D round-trips while keeping `latents_f32` in exact FP32:
/// - Non-CFG: `latents_f32 += dt * f32(pred_cond)`
/// - CFG: `latents_f32 += dt * cfg_blend_f32_or_bf16(CfgArgs { cond, uncond, scale })`
///   using compile-time-safe named [`CfgArgs`].
pub fn fibo2_gpu_cfg_euler_step_f32(
    ctx: &StepCtx,
    latents_f32: &mut Tensor,
    pred_cond: &Tensor,
    pred_uncond: Option<&Tensor>,
    guidance_scale: f32,
    dt: f32,
) -> Result<()> {
    ctx.scope(|s| {
        let v_cond = nn::to_dtype(s, pred_cond, DType::F32)?;
        if let Some(pu) = pred_uncond {
            let v_uncond = nn::to_dtype(s, pu, DType::F32)?;
            let blended = cfg_blend_f32_or_bf16(
                s,
                CfgArgs {
                    cond: &v_cond,
                    uncond: &v_uncond,
                    scale: guidance_scale,
                },
            )?;
            nn::euler_step_in_place(s, latents_f32, &blended, dt)
        } else {
            nn::euler_step_in_place(s, latents_f32, &v_cond, dt)
        }
    })
}

/// Callback receiving final host FP32 latents and their `(tokens, channels)` dimensions.
pub type Fibo2FinalLatentsTap<'a> = &'a mut dyn FnMut(&[f32], usize, usize);

/// Optional cooperative preemption & parity-tap hooks for [`Fibo2Pipeline`] denoising runs.
#[derive(Default)]
pub struct Fibo2DenoiseHooks<'a> {
    pub yield_gate: Option<&'a Arc<StepYieldGate>>,
    pub cancel_flag: Option<&'a AtomicBool>,
    pub on_step0_velocity: Option<&'a mut dyn FnMut(Vec<f32>, usize, usize)>,
    pub on_final_latents: Option<Fibo2FinalLatentsTap<'a>>,
}

/// Geometry key determining whether cached persistent staging buffers and captured
/// `StepGraph` instances in [`Fibo2Pipeline`] can be reused verbatim across steps & warm requests.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fibo2CachedGeometry {
    rows: usize,
    cols: usize,
    rope_base_grid: Option<(usize, usize)>,
    cond_text_len: usize,
    cond_gist_tokens: usize,
    cond_has_bias: bool,
    neg_text_len: usize,
    neg_gist_tokens: usize,
    neg_has_bias: bool,
    do_cfg: bool,
    ctx_grids: Vec<(usize, usize)>,
    attn_policy: AttentionPolicy,
    lora_count: usize,
    lora_fingerprint: usize,
}

/// Maximum number of distinct geometry states (`StepGraph` + fixed-VA staging buffers) retained
/// in [`Fibo2Pipeline`]'s warm LRU cache.
///
/// Exact-masked 128-token text bucketing collapses small prompt-length variations into a single
/// warm state, while the 4-entry LRU keeps both `base` and `prompt` T2I text-image noise-gate
/// branches as well as distinct gist buckets / resolutions hot simultaneously.
const FIBO2_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// Fixed-VA persistent buffers and captured [`StepGraph`] cached across steps and warm requests
/// on [`Fibo2Pipeline`] (sharing a single reusable `StepCtx` owned by [`Fibo2Pipeline`]).
///
/// Field declaration order is safety-critical: `graph` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graph.
struct Fibo2WarmGraphState {
    graph: StepGraph,
    geometry: Fibo2CachedGeometry,
    captured_scratch_capacity: usize,
    latents_f32: Tensor,
    pred_cond_bf16: Tensor,
    pred_uncond_bf16: Option<Tensor>,
    zero_shift: Tensor,
    /// Fixed-VA `[2, adaln_embed_dim]` BF16 buffer `[adaln_noisy; adaln_clean]` whose row 1 holds
    /// `t_embedder(0.0)` and whose row 0 receives each step's precomputed `adaln_noisy` via an
    /// async 512-byte D2D copy (zero per-step H2D syncs, zero `nn::cat`).
    step_adaln_noisy_clean: Tensor,
    cached_sigmas_bits: Vec<u32>,
    cached_adaln_noisy_all: Option<Tensor>,
    img_rope: RopeTable,
    cond_rope: RopeTable,
    neg_rope: Option<RopeTable>,
    cond_text: Fibo2PrecomputedText,
    neg_text: Option<Fibo2PrecomputedText>,
    ctx_tensors: Vec<Tensor>,
    cond_fingerprint: Option<(u64, u64)>,
    neg_fingerprint: Option<(u64, u64)>,
    ctx_fingerprint: Option<(u64, u64)>,
}

/// Fast two-lane 128-bit content fingerprint over `bytes` (word-granular so 14 MiB of prompt
/// bundles hashes in <0.5 ms while distinguishing any single-byte difference).
fn mix_bytes_128(mut h1: u64, mut h2: u64, bytes: &[u8]) -> (u64, u64) {
    const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    const K2: u64 = 0xbf58_476d_1ce4_e5b9;
    h1 = (h1 ^ (bytes.len() as u64)).wrapping_mul(K1);
    h2 = (h2 ^ (bytes.len() as u64).rotate_left(17)).wrapping_mul(K2);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_le_bytes(chunk);
        h1 = (h1 ^ w).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ w.wrapping_add(K2)).wrapping_mul(K2).rotate_left(31);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(tail);
        h1 = (h1 ^ w).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ w.wrapping_add(K2)).wrapping_mul(K2).rotate_left(31);
    }
    (h1, h2)
}

fn fibo2_text_bundles_fingerprint(raw: &Fibo2TextBundles) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325_u64 ^ (raw.seq_len as u64);
    let mut h2 = 0x8422_2325_cbf2_9ce4_u64 ^ ((raw.cap_feat_dim as u64) << 16) ^ (raw.bundles_bf16.len() as u64);
    for b in &raw.bundles_bf16 {
        (h1, h2) = mix_bytes_128(h1, h2, b);
    }
    (h1, h2)
}

fn fibo2_context_latents_fingerprint(context_latents: &[Fibo2ContextLatent]) -> (u64, u64) {
    let mut h1 = 0x9e37_79b9_7f4a_7c15_u64 ^ (context_latents.len() as u64);
    let mut h2 = 0xd1b5_4a32_d192_ed03_u64;
    for clat in context_latents {
        h1 = (h1 ^ ((clat.rows as u64) << 32 | (clat.cols as u64))).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (h1, h2) = mix_bytes_128(h1, h2, &clat.tokens_bf16);
    }
    (h1, h2)
}

/// Upload host [`Fibo2TextBundles`] directly into existing fixed-VA `dst` buffers (zero extra
/// allocation, zero D2D copy on injection bundles) and recompute Perceiver gist tokens in-place.
///
fn build_injection_bias_f32(actual_len: usize, bucket_len: usize) -> Vec<f32> {
    let mut bias_vals = vec![0.0_f32; bucket_len];
    for v in &mut bias_vals[actual_len..bucket_len] {
        *v = FIBO2_TEXT_PAD_LOGIT_BIAS;
    }
    bias_vals
}

/// Upload host [`Fibo2TextBundles`] directly into existing fixed-VA `dst` buffers (zero extra
/// allocation, zero D2D copy on injection bundles) and recompute Perceiver gist tokens in-place.
///
/// When `injection_bucket_len` is `Some(bucket_len)`, injection bundles `[1..=5]` are zero-padded
/// on the host to `bucket_len` and `dst.injection_bias` is updated in-place with `0.0` on
/// `[0..raw.seq_len)` and [`FIBO2_TEXT_PAD_LOGIT_BIAS`] on `[raw.seq_len..bucket_len)`, while
/// bundle `0` stays unpadded for the Perceiver Resampler.
///
/// When bundle 0 equals bundle 3 (standard Fibo-2 `[8, 19, 30]`) and injection bundles are not
/// padded past `raw.seq_len`, `perceiver` reads directly from the already-uploaded
/// `dst.injection_bundles[2]` without a duplicate H2D upload.
fn stage_text_bundles_into(
    transformer: &BriaFibo2Transformer2DModel,
    ctx: &StepCtx,
    raw: &Fibo2TextBundles,
    injection_bucket_len: Option<usize>,
    dst: &mut Fibo2PrecomputedText,
) -> Result<()> {
    raw.validate()?;
    if let Some(bucket_len) = injection_bucket_len
        && bucket_len < raw.seq_len
    {
        return Err(Error::Config(format!(
            "Fibo2 stage_text_bundles_into injection_bucket_len ({bucket_len}) < seq_len ({})",
            raw.seq_len
        )));
    }
    let expected = transformer.config.injection_layer_ids.len();
    if dst.injection_bundles.len() != expected || expected + 1 != raw.bundles_bf16.len() {
        return Err(Error::Config(format!(
            "Fibo2 stage_text_bundles_into expected {} injection bundles, got {} (raw={})",
            expected,
            dst.injection_bundles.len(),
            raw.bundles_bf16.len()
        )));
    }
    let target_len = injection_bucket_len.unwrap_or(raw.seq_len);
    if target_len == raw.seq_len {
        for (i, dst_b) in dst.injection_bundles.iter_mut().enumerate() {
            ctx.upload_bf16_into(dst_b, &raw.bundles_bf16[i + 1])?;
        }
    } else {
        let mut padded = vec![0u8; target_len * raw.cap_feat_dim * 2];
        for (i, dst_b) in dst.injection_bundles.iter_mut().enumerate() {
            let src_bytes = &raw.bundles_bf16[i + 1];
            padded[..src_bytes.len()].copy_from_slice(src_bytes);
            padded[src_bytes.len()..].fill(0);
            ctx.upload_bf16_into(dst_b, &padded)?;
        }
    }
    if expected > 2 && raw.bundles_bf16[0] == raw.bundles_bf16[3] {
        // Because `B == 1`, narrowing `dst.injection_bundles[2]` (`[1, target_len, cap_feat_dim]`)
        // to `[1, raw.seq_len, cap_feat_dim]` is a zero-copy contiguous prefix view of bundle 0
        // even when token bucketing padded `injection_bundles` to `target_len > raw.seq_len`.
        let b0_view = if target_len == raw.seq_len {
            dst.injection_bundles[2].clone()
        } else {
            dst.injection_bundles[2].narrow(1, 0, raw.seq_len)?
        };
        dst.num_gist_tokens = transformer.precompute_gist_into(ctx, &b0_view, &mut dst.gist)?;
    } else {
        let b0 = ctx.from_host_bf16(&raw.bundles_bf16[0], [1, raw.seq_len, raw.cap_feat_dim])?;
        dst.num_gist_tokens = transformer.precompute_gist_into(ctx, &b0, &mut dst.gist)?;
    }
    match (injection_bucket_len, dst.injection_bias.as_mut()) {
        (Some(bucket_len), Some(db)) => {
            let bias_vals = build_injection_bias_f32(raw.seq_len, bucket_len);
            let bias_tmp = ctx.from_host_f32(&bias_vals, [1, 1, 1, bucket_len])?;
            nn::copy_into(ctx, &bias_tmp, db)?;
        }
        (None, None) => {}
        _ => {
            return Err(Error::Config(
                "Fibo2 staged text injection_bias presence mismatch".into(),
            ));
        }
    }
    Ok(())
}

/// Allocate fixed-VA persistent staging buffers for [`Fibo2TextBundles`] by uploading the 5
/// injection bundles once directly into their final persistent buffers (zero D2D copy),
/// optionally host-padding them to `injection_bucket_len` with an exact additive logit mask, and
/// computing Perceiver gist tokens on unpadded bundle 0 (aliased to bundle 3 when identical and
/// unpadded).
fn stage_text_bundles_new(
    transformer: &BriaFibo2Transformer2DModel,
    ctx: &StepCtx,
    raw: &Fibo2TextBundles,
    injection_bucket_len: Option<usize>,
) -> Result<Fibo2PrecomputedText> {
    raw.validate()?;
    if let Some(bucket_len) = injection_bucket_len
        && bucket_len < raw.seq_len
    {
        return Err(Error::Config(format!(
            "Fibo2 stage_text_bundles_new injection_bucket_len ({bucket_len}) < seq_len ({})",
            raw.seq_len
        )));
    }
    let expected = transformer.config.injection_layer_ids.len();
    if expected + 1 != raw.bundles_bf16.len() {
        return Err(Error::Config(format!(
            "Fibo2 stage_text_bundles_new expected {} bundles, got {}",
            expected + 1,
            raw.bundles_bf16.len()
        )));
    }
    let target_len = injection_bucket_len.unwrap_or(raw.seq_len);
    let mut injection_bundles = Vec::with_capacity(expected);
    if target_len == raw.seq_len {
        for b in &raw.bundles_bf16[1..] {
            injection_bundles.push(ctx.from_host_bf16(b, [1, raw.seq_len, raw.cap_feat_dim])?);
        }
    } else {
        let mut padded = vec![0u8; target_len * raw.cap_feat_dim * 2];
        for b in &raw.bundles_bf16[1..] {
            padded[..b.len()].copy_from_slice(b);
            padded[b.len()..].fill(0);
            injection_bundles.push(ctx.from_host_bf16(&padded, [1, target_len, raw.cap_feat_dim])?);
        }
    }
    let (gist, num_gist_tokens) =
        if expected > 2 && raw.bundles_bf16[0] == raw.bundles_bf16[3] {
            let b0_view = if target_len == raw.seq_len {
                injection_bundles[2].clone()
            } else {
                injection_bundles[2].narrow(1, 0, raw.seq_len)?
            };
            transformer.precompute_gist(ctx, &b0_view)?
        } else {
            let b0 =
                ctx.from_host_bf16(&raw.bundles_bf16[0], [1, raw.seq_len, raw.cap_feat_dim])?;
            transformer.precompute_gist(ctx, &b0)?
        };
    let injection_bias = match injection_bucket_len {
        Some(bucket_len) => {
            let bias_vals = build_injection_bias_f32(raw.seq_len, bucket_len);
            Some(ctx.from_host_f32(&bias_vals, [1, 1, 1, bucket_len])?)
        }
        None => None,
    };
    Ok(Fibo2PrecomputedText {
        gist,
        num_gist_tokens,
        injection_bundles,
        injection_bias,
    })
}

/// End-to-end Bria Fibo 2.0 pipeline (transformer + optional `Flux2Vae` + optional caller `LoraSet`
/// + persistent LRU `StepGraph` cache & strict-FP32 GPU Euler state).
pub struct Fibo2Pipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to `FIBO2_WARM_GRAPH_LRU_CAPACITY`
    /// fixed-VA staging + `StepGraph` states. Dropped BEFORE `step_ctx`, `transformer`, and
    /// `engine` so every `StepGraph` (`cuGraphExecDestroy`) and persistent buffer releases before
    /// the shared scratch arena or CUDA context.
    warm_states: Vec<Fibo2WarmGraphState>,
    step_ctx: Option<StepCtx>,
    vae_ctx: std::sync::Mutex<Option<StepCtx>>,
    engine: Arc<Engine>,
    transformer: BriaFibo2Transformer2DModel,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    tile_config: VaeTileConfig,
    attn_policy: AttentionPolicy,
    loras: Option<Arc<LoraSet>>,
    graphs_enabled: bool,
    token_bucketing_enabled: bool,
    last_graph_stats: GraphStats,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
}

impl Fibo2Pipeline {
    pub fn new(engine: Arc<Engine>, transformer: BriaFibo2Transformer2DModel) -> Self {
        let tile_config = VaeTileConfig::for_vram(engine.vram_budget_bytes());
        Self {
            warm_states: Vec::new(),
            step_ctx: None,
            vae_ctx: std::sync::Mutex::new(None),
            engine,
            transformer,
            vae: None,
            vae_engine: None,
            tile_config,
            attn_policy: AttentionPolicy::auto(),
            loras: None,
            graphs_enabled: true,
            token_bucketing_enabled: true,
            last_graph_stats: GraphStats::default(),
            graph_cache_hits: 0,
            graph_cache_misses: 0,
        }
    }

    pub fn with_vae(mut self, vae: Flux2Vae) -> Self {
        self.vae = Some(Arc::new(vae));
        self.vae_engine = None;
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        self
    }

    /// Attach a shared resident [`Flux2Vae`] backed by its own `vae_engine` (reused across
    /// `flux-2`, `fibo-2`, and `flux-3-klein` via weight-tensor-hash keying).
    pub fn with_shared_vae(mut self, vae: Arc<Flux2Vae>, vae_engine: Arc<Engine>) -> Self {
        self.set_shared_vae(vae, vae_engine);
        self
    }

    /// Re-attach or replace the shared resident [`Flux2Vae`] and its owning `vae_engine` on a
    /// warm [`Fibo2Pipeline`] (e.g. after re-promoting from `HostRam`).
    pub fn set_shared_vae(&mut self, vae: Arc<Flux2Vae>, vae_engine: Arc<Engine>) {
        self.vae = Some(vae);
        self.vae_engine = Some(vae_engine);
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
    }

    /// Detach strong `Arc<Flux2Vae>` and `Arc<Engine>` references (plus `vae_ctx`) so demoting
    /// this pipeline to host RAM never pins the shared non-VMM `Flux2Vae` in VRAM after
    /// `SharedFlux2VaePool::trim()` or `clear_device()`.
    pub fn detach_shared_vae(&mut self) {
        self.release_vae_ephemera();
        self.vae = None;
        self.vae_engine = None;
    }

    /// Whether a VAE is currently attached to this pipeline.
    pub fn has_vae(&self) -> bool {
        self.vae.is_some()
    }

    /// Underlying `vae_engine` when a shared VAE is attached.
    pub fn vae_engine(&self) -> Option<&Arc<Engine>> {
        self.vae_engine.as_ref()
    }

    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    /// Attach an [`AttentionPolicy`] (defaults to lossless [`AttentionPolicy::auto()`], i.e.
    /// `InferenceProfile::Quality` -> cuDNN 9 BF16 FlashAttention).
    pub fn with_attn_policy(mut self, attn_policy: AttentionPolicy) -> Self {
        self.set_attn_policy(attn_policy);
        self
    }

    /// Update the active [`AttentionPolicy`] on a warm [`Fibo2Pipeline`], clearing cached
    /// `StepGraph`s only when the policy actually changes.
    pub fn set_attn_policy(&mut self, attn_policy: AttentionPolicy) {
        if self.attn_policy != attn_policy {
            self.clear_graph_cache();
            self.attn_policy = attn_policy;
        }
    }

    pub fn attn_policy(&self) -> &AttentionPolicy {
        &self.attn_policy
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.set_loras(Some(loras));
        self
    }

    /// Hot-swap or clear the active runtime [`LoraSet`] on a warm [`Fibo2Pipeline`] without
    /// reloading base DiT or VAE weights.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.clear_graph_cache();
        self.loras = loras;
    }

    /// Enable or disable per-block [`StepGraph`] capture/replay on CUDA.
    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        if self.graphs_enabled != enabled {
            self.clear_graph_cache();
            self.graphs_enabled = enabled;
        }
        self
    }

    /// Enable or disable exact-masked 128-token text bucketing for cross-injection bundles
    /// (enabled by default whenever the engine supports `AttnSpec::row_bias`).
    pub fn with_token_bucketing(mut self, enabled: bool) -> Self {
        if self.token_bucketing_enabled != enabled {
            self.clear_graph_cache();
            self.token_bucketing_enabled = enabled;
        }
        self
    }

    /// Whether exact-masked text-token bucketing is active on this pipeline's engine.
    pub fn token_bucketing_active(&self) -> bool {
        self.token_bucketing_enabled
            && (self.engine.is_cpu()
                || (self.engine.is_cuda() && self.engine.has_cudnn_sdpa_causal()))
    }

    /// Drop any cached warm `StepGraph` + persistent staging buffers cleanly.
    pub fn clear_graph_cache(&mut self) {
        if (!self.warm_states.is_empty() || self.step_ctx.is_some()) && self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
        }
        for st in &mut self.warm_states {
            st.graph.invalidate_all();
        }
        self.warm_states.clear();
        self.step_ctx = None;
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
    }

    /// Release ephemeral GPU buffers owned by the VAE execution context (`vae_ctx` + non-VMM
    /// `vae_engine` scratch slabs / cuDNN workspace) without invalidating the DiT's cached
    /// `StepGraph`s (`warm_states`).
    pub fn release_vae_ephemera(&self) {
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        if let Some(vae_engine) = &self.vae_engine {
            vae_engine.release_ephemeral_buffers();
        }
    }

    /// Number of warm geometry states currently resident in the LRU graph cache.
    pub fn cached_graph_count(&self) -> usize {
        self.warm_states.len()
    }

    /// Allocate the smallest unused `StepGraph` slot namespace in `0..FIBO2_WARM_GRAPH_LRU_CAPACITY`.
    fn next_free_slot_namespace(&self) -> u16 {
        for ns in 0..(FIBO2_WARM_GRAPH_LRU_CAPACITY as u16) {
            if !self
                .warm_states
                .iter()
                .any(|w| w.graph.slot_namespace() == ns)
            {
                return ns;
            }
        }
        0
    }

    /// Activate (or allocate and insert at MRU) a warm state matching `target_geom`, uploading
    /// `context_latents`, `cond_raw`, and optional `neg_raw` directly into its fixed-VA staging
    /// buffers (75 MiB H2D per prompt, zero redundant D2D copies).
    ///
    /// On a cache hit, moves the entry to the MRU back and returns `true`; on a miss (evicting
    /// the LRU entry if full), allocates fresh fixed-VA buffers + `StepGraph` and returns `false`.
    #[allow(clippy::too_many_arguments)]
    fn activate_warm_state(
        &mut self,
        target_geom: Fibo2CachedGeometry,
        graphs_active: bool,
        rows: usize,
        cols: usize,
        img_tokens: usize,
        patch_c: usize,
        context_latents: &[Fibo2ContextLatent],
        cond_raw: &Fibo2TextBundles,
        cond_bucket: Option<usize>,
        neg_raw: Option<&Fibo2TextBundles>,
        neg_bucket: Option<usize>,
    ) -> Result<bool> {
        let cur_cap = self
            .step_ctx
            .as_ref()
            .expect("step_ctx initialized")
            .scratch()
            .capacity_bytes();

        let ctx_fp = fibo2_context_latents_fingerprint(context_latents);
        let cond_fp = fibo2_text_bundles_fingerprint(cond_raw);
        let neg_fp = neg_raw.map(fibo2_text_bundles_fingerprint);

        if let Some(pos) = self.warm_states.iter().position(|w| w.geometry == target_geom) {
            let is_valid = self.warm_states[pos].captured_scratch_capacity == cur_cap
                && self.warm_states[pos].graph.is_enabled() == graphs_active;
            if is_valid {
                let mut w = self.warm_states.remove(pos);
                let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                let ctx_changed = w.ctx_fingerprint != Some(ctx_fp);
                let cond_changed = w.cond_fingerprint != Some(cond_fp);
                let neg_changed = neg_raw.is_some() && w.neg_fingerprint != neg_fp;
                if ctx_changed || cond_changed || neg_changed {
                    step_ctx.begin_step();
                    if ctx_changed {
                        for (clat, dst) in context_latents.iter().zip(w.ctx_tensors.iter_mut()) {
                            step_ctx.upload_bf16_into(dst, &clat.tokens_bf16)?;
                        }
                        w.ctx_fingerprint = Some(ctx_fp);
                    }
                    if cond_changed {
                        stage_text_bundles_into(
                            &self.transformer,
                            step_ctx,
                            cond_raw,
                            cond_bucket,
                            &mut w.cond_text,
                        )?;
                        w.cond_fingerprint = Some(cond_fp);
                    }
                    if neg_changed
                        && let (Some(src_n), Some(dst_n)) = (neg_raw, w.neg_text.as_mut())
                    {
                        stage_text_bundles_into(
                            &self.transformer,
                            step_ctx,
                            src_n,
                            neg_bucket,
                            dst_n,
                        )?;
                        w.neg_fingerprint = neg_fp;
                    }
                    // Guard against the unlikely case where Perceiver expanded scratch capacity.
                    let post_cap = step_ctx.scratch().capacity_bytes();
                    if post_cap != w.captured_scratch_capacity {
                        if self.engine.is_cuda() {
                            self.engine.sync_compute()?;
                        }
                        w.graph.invalidate_all();
                        w.captured_scratch_capacity = post_cap;
                    }
                }
                self.warm_states.push(w);
                self.graph_cache_hits += 1;
                return Ok(true);
            }
            // Stale entry (scratch capacity grew or graphs toggled): invalidate & drop before rebuild.
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            let mut stale = self.warm_states.remove(pos);
            stale.graph.invalidate_all();
            drop(stale);
        }

        while self.warm_states.len() >= FIBO2_WARM_GRAPH_LRU_CAPACITY {
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            let mut evicted = self.warm_states.remove(0);
            evicted.graph.invalidate_all();
            drop(evicted);
        }

        let ns = self.next_free_slot_namespace();
        let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
        step_ctx.begin_step();

        let latents_gpu = step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::F32)?;
        let pred_cond_bf16 = step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::Bf16)?;
        let pred_uncond_bf16 = if target_geom.do_cfg {
            Some(step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::Bf16)?)
        } else {
            None
        };
        let zero_shift_tmp = step_ctx.from_host_f32_as_bf16(
            &vec![0.0_f32; self.transformer.config.dim],
            [1, self.transformer.config.dim],
        )?;
        let zero_shift = persist_tensor(step_ctx, &zero_shift_tmp)?;
        let step_adaln_noisy_clean = step_ctx.alloc_persistent(
            [2, self.transformer.config.adaln_embed_dim],
            DType::Bf16,
        )?;

        let mut ctx_tensors = Vec::with_capacity(context_latents.len());
        for clat in context_latents {
            let mut dst =
                step_ctx.alloc_persistent([1, clat.rows * clat.cols, patch_c], DType::Bf16)?;
            step_ctx.upload_bf16_into(&mut dst, &clat.tokens_bf16)?;
            ctx_tensors.push(dst);
        }

        let cond_text =
            stage_text_bundles_new(&self.transformer, step_ctx, cond_raw, cond_bucket)?;
        let neg_text = match neg_raw {
            Some(nr) => Some(stage_text_bundles_new(
                &self.transformer,
                step_ctx,
                nr,
                neg_bucket,
            )?),
            None => None,
        };

        let img_rope = persist_rope(
            step_ctx,
            &build_fibo2_image_rope_scaled(
                step_ctx,
                &self.transformer.config,
                rows,
                cols,
                &target_geom.ctx_grids,
                target_geom.rope_base_grid,
            )?,
        )?;
        let cond_rope = persist_rope(
            step_ctx,
            &build_fibo2_joint_rope_scaled(
                step_ctx,
                &self.transformer.config,
                cond_text.num_gist_tokens,
                rows,
                cols,
                &target_geom.ctx_grids,
                target_geom.rope_base_grid,
            )?,
        )?;
        let neg_rope = match neg_text.as_ref() {
            Some(nt) => Some(persist_rope(
                step_ctx,
                &build_fibo2_joint_rope_scaled(
                    step_ctx,
                    &self.transformer.config,
                    nt.num_gist_tokens,
                    rows,
                    cols,
                    &target_geom.ctx_grids,
                    target_geom.rope_base_grid,
                )?,
            )?),
            None => None,
        };

        self.graph_cache_misses += 1;
        let cap = step_ctx.scratch().capacity_bytes();
        self.warm_states.push(Fibo2WarmGraphState {
            graph: StepGraph::with_slot_namespace(graphs_active, ns),
            geometry: target_geom,
            captured_scratch_capacity: cap,
            latents_f32: latents_gpu,
            pred_cond_bf16,
            pred_uncond_bf16,
            zero_shift,
            step_adaln_noisy_clean,
            cached_sigmas_bits: Vec::new(),
            cached_adaln_noisy_all: None,
            img_rope,
            cond_rope,
            neg_rope,
            cond_text,
            neg_text,
            ctx_tensors,
            cond_fingerprint: Some(cond_fp),
            neg_fingerprint: neg_fp,
            ctx_fingerprint: Some(ctx_fp),
        });
        Ok(false)
    }

    /// Ensure the active MRU warm state holds precomputed AdaLN timestep embeddings for
    /// `sigmas_f32` (plus constant `t_clean = 0.0` in row 1 of `step_adaln_noisy_clean`).
    fn ensure_warm_adaln_schedule(
        &mut self,
        sigmas_f32: &[f32],
        sigmas_bits: &[u32],
    ) -> Result<()> {
        let needs_compute = {
            let active = self.warm_states.last().expect("active warm state");
            active.cached_adaln_noisy_all.is_none() || active.cached_sigmas_bits != sigmas_bits
        };
        if !needs_compute {
            return Ok(());
        }
        let step_ctx = self.step_ctx.as_mut().expect("step_ctx initialized");
        step_ctx.begin_step();
        let (noisy_all, clean_row) =
            self.transformer
                .precompute_adaln_schedule(step_ctx, sigmas_f32, DType::Bf16)?;
        let active = self.warm_states.last_mut().expect("active warm state");
        let mut clean_slot = active.step_adaln_noisy_clean.narrow(0, 1, 1)?;
        nn::copy_into(step_ctx, &clean_row, &mut clean_slot)?;
        active.cached_sigmas_bits = sigmas_bits.to_vec();
        active.cached_adaln_noisy_all = Some(noisy_all);
        let post_cap = step_ctx.scratch().capacity_bytes();
        if post_cap != active.captured_scratch_capacity {
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            active.graph.invalidate_all();
            active.captured_scratch_capacity = post_cap;
        }
        Ok(())
    }

    /// [`StepGraph`] statistics from the most recent [`Self::denoise`] call.
    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    /// Number of warm graph-cache hits across [`Self::denoise`] calls.
    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    /// Number of warm graph-cache misses / geometry rebuilds across [`Self::denoise`] calls.
    pub fn graph_cache_misses(&self) -> u64 {
        self.graph_cache_misses
    }

    pub fn transformer(&self) -> &BriaFibo2Transformer2DModel {
        &self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_deref()
    }

    /// Encode preprocessed edit crops through the shared `Flux2Vae` (BN-normalized packed BF16).
    pub fn encode_reference_crops(&self, crops: &[RgbImage]) -> Result<Vec<Fibo2ContextLatent>> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported("Fibo2Pipeline::encode_reference_crops requires a loaded Flux2Vae".into())
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        let mut out = Vec::with_capacity(crops.len());
        for crop in crops {
            ctx.begin_step();
            let (tokens_bf16, rows, cols) = vae.encode_rgb8_to_tokens(
                ctx,
                &crop.data,
                crop.width as u32,
                crop.height as u32,
            )?;
            out.push(Fibo2ContextLatent {
                tokens_bf16,
                rows: rows as usize,
                cols: cols as usize,
            });
        }
        Ok(out)
    }

    /// Run Fibo 2.0's `FlowMatchEulerDiscreteScheduler` denoising loop on initial FP32 noise
    /// `initial_latents_f32` (`[rows * cols * patch_channels]`, exact `(c, dy, dx)` patch order).
    ///
    /// - Keeps `latents_f32` resident on-device in strict FP32 across all steps
    ///   (`latents += (sigma_next - sigma) * v`, zero per-step D2H/H2D round-trips!).
    /// - Precomputes Perceiver gist tokens & 3D RoPE tables ONCE before the loop.
    /// - Captures/replays a single cached [`StepGraph`] across `noise_refiner` + `layers`
    ///   (running both CFG branches inside one block-streaming pass) and reuses persistent
    ///   staging buffers across warm requests with matching geometry.
    /// - Switches between `base` and `prompt` at `sigma <= text_images_max_noise_level`.
    pub fn denoise<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let img_tokens =
            ((params.height / FIBO2_PIXEL_STRIDE) * (params.width / FIBO2_PIXEL_STRIDE)) as usize;
        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        self.denoise_with_schedule_and_hooks(
            params,
            cond,
            latents_f32,
            &sigmas,
            None,
            None,
            &mut Fibo2DenoiseHooks::default(),
            on_step,
            is_cancelled,
        )
    }

    /// Core Fibo 2.0 denoising loop parameterized over an explicit `sigmas` schedule (length
    /// `steps + 1`, ending at `0.0`), optional NTK-by-parts `rope_base_grid`, optional
    /// HiFlow-Lite `(anchor_f32, config)` for Pass-2 high-resolution refinement, and optional
    /// [`Fibo2DenoiseHooks`] for cooperative `StepYieldGate` preemption and `v.step0` /
    /// `latent.final` parity taps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_with_schedule_and_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        latents_f32: Vec<f32>,
        sigmas: &[f64],
        rope_base_grid: Option<(usize, usize)>,
        hiflow: Option<(&[f32], Fibo2HiFlowConfig)>,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        if sigmas.len() < 2 {
            return Err(Error::Config(format!(
                "Fibo2Pipeline requires sigmas length >= 2, got {}",
                sigmas.len()
            )));
        }
        let rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;
        let img_tokens = rows * cols;
        let patch_c = self.transformer.config.patch_channels();
        let expected_elems = img_tokens * patch_c;
        if latents_f32.len() != expected_elems {
            return Err(Error::Config(format!(
                "initial_latents_f32 length ({}) != expected {expected_elems} ([{rows}x{cols}, {patch_c}])",
                latents_f32.len()
            )));
        }
        let hiflow_anchor_chw = match hiflow {
            Some((anchor_f32, hf_cfg)) => {
                if anchor_f32.len() != expected_elems {
                    return Err(Error::Config(format!(
                        "hiflow_anchor_f32 length ({}) != expected {expected_elems} ([{rows}x{cols}, {patch_c}])",
                        anchor_f32.len()
                    )));
                }
                Some((tokens_to_chw_f32(anchor_f32, img_tokens, patch_c), hf_cfg))
            }
            None => None,
        };

        let do_cfg = params.guidance_scale > 1.0;
        if do_cfg && cond.negative.is_none() {
            return Err(Error::Config(
                "Fibo2Pipeline requires negative text bundles when guidance_scale > 1.0".into(),
            ));
        }

        let ctx_grids: Vec<(usize, usize)> = cond
            .context_latents
            .iter()
            .map(|c| (c.rows, c.cols))
            .collect();

        // Validate all conditioning bundles up front before mutating warm cache state.
        cond.prompt.validate()?;
        if let Some(ref b) = cond.base {
            b.validate()?;
        }
        if do_cfg {
            cond.negative.as_ref().expect("checked above").validate()?;
        }

        // Ensure the reusable StepCtx exists (keeping the same scratch arena across warm calls!).
        if self.step_ctx.is_none() {
            let mut c = StepCtx::with_engine(Arc::clone(&self.engine), 256 * 1024 * 1024)?
                .with_attn_policy(self.attn_policy.clone());
            if let Some(ref loras) = self.loras {
                c = c.with_loras(Arc::clone(loras));
            }
            self.step_ctx = Some(c);
        }

        // When the engine supports exact additive attention masking (`AttnSpec::row_bias`),
        // bucket-pad cross-injection bundles `[1..=5]` to multiples of 128 tokens while keeping
        // bundle `0` unpadded for the Perceiver Resampler so varying edit prompt lengths share
        // captured CUDA Graphs (`inv=0`) with exact output parity and zero redundant D2D copies.
        let use_token_bucket = self.token_bucketing_active();
        let (lora_count, lora_fp) = {
            let prep_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
            (prep_ctx.loras().len(), prep_ctx.loras().fingerprint() as usize)
        };

        let total_steps = sigmas.len() - 1;

        let initial_use_base =
            cond.base.is_some() && sigmas[0] > params.text_images_max_noise_level;
        let initial_cond_raw = if initial_use_base {
            cond.base.as_ref().expect("checked")
        } else {
            &cond.prompt
        };
        let neg_raw = do_cfg.then(|| cond.negative.as_ref().expect("checked above"));

        let initial_cond_bucket =
            use_token_bucket.then(|| bucket_fibo2_text_len(initial_cond_raw.seq_len));
        let initial_cond_text_len = initial_cond_bucket.unwrap_or(initial_cond_raw.seq_len);
        let initial_cond_gist_tokens = self
            .transformer
            .compute_gist_for_len(initial_cond_raw.seq_len);
        let initial_cond_has_bias = initial_cond_bucket.is_some();
        let neg_bucket =
            neg_raw.and_then(|nr| use_token_bucket.then(|| bucket_fibo2_text_len(nr.seq_len)));
        let (neg_text_len, neg_gist_tokens, neg_has_bias) = match neg_raw {
            Some(nr) => (
                neg_bucket.unwrap_or(nr.seq_len),
                self.transformer.compute_gist_for_len(nr.seq_len),
                neg_bucket.is_some(),
            ),
            None => (0, 0, false),
        };

        let target_geom = Fibo2CachedGeometry {
            rows,
            cols,
            rope_base_grid,
            cond_text_len: initial_cond_text_len,
            cond_gist_tokens: initial_cond_gist_tokens,
            cond_has_bias: initial_cond_has_bias,
            neg_text_len,
            neg_gist_tokens,
            neg_has_bias,
            do_cfg,
            ctx_grids: ctx_grids.clone(),
            attn_policy: self.attn_policy.clone(),
            lora_count,
            lora_fingerprint: lora_fp,
        };

        let graphs_active = self.graphs_enabled && self.engine.is_cuda();
        self.activate_warm_state(
            target_geom,
            graphs_active,
            rows,
            cols,
            img_tokens,
            patch_c,
            &cond.context_latents,
            initial_cond_raw,
            initial_cond_bucket,
            neg_raw,
            neg_bucket,
        )?;

        // Precompute/reuse AdaLN timestep embeddings for the entire schedule once (1 batched
        // `t_embedder` pass on schedule miss; 0 passes on warm schedule hit!).
        let sigmas_f32: Vec<f32> = sigmas[..total_steps].iter().map(|&s| s as f32).collect();
        let sigmas_bits: Vec<u32> = sigmas_f32.iter().map(|s| s.to_bits()).collect();
        self.ensure_warm_adaln_schedule(&sigmas_f32, &sigmas_bits)?;

        // Upload initial FP32 latents into the active warm entry's fixed-VA `latents_f32`.
        {
            let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
            let active = self.warm_states.last_mut().expect("active warm state");
            step_ctx.begin_step();
            let lat_tmp = step_ctx.from_host_f32(&latents_f32, [1, img_tokens, patch_c])?;
            nn::copy_into(step_ctx, &lat_tmp, &mut active.latents_f32)?;
        }

        let mut active_is_base = initial_use_base;
        let mut steps_executed = 0usize;
        let mut cancelled = false;
        let _yield_loop_guard = hooks.yield_gate.map(|g| g.enter_loop());
        let _plan_guard = self.engine.denoise_plan_guard();

        for step_idx in 0..total_steps {
            if is_cancelled() {
                cancelled = true;
                break;
            }

            let sigma = sigmas[step_idx];
            let next_sigma = sigmas[step_idx + 1];
            let dt = (next_sigma - sigma) as f32;

            // T2I text-image noise gate: switch `base` -> `prompt` once `sigma <= max_noise_level`.
            let use_base = cond.base.is_some() && sigma > params.text_images_max_noise_level;
            if use_base != active_is_base {
                let next_raw = if use_base {
                    cond.base.as_ref().expect("checked")
                } else {
                    &cond.prompt
                };
                let next_bucket =
                    use_token_bucket.then(|| bucket_fibo2_text_len(next_raw.seq_len));
                let next_text_len = next_bucket.unwrap_or(next_raw.seq_len);
                let next_gist_tokens = self.transformer.compute_gist_for_len(next_raw.seq_len);
                let next_has_bias = next_bucket.is_some();
                let same_text_geom = {
                    let active = self.warm_states.last().expect("active warm state");
                    next_text_len == active.geometry.cond_text_len
                        && next_gist_tokens == active.geometry.cond_gist_tokens
                        && next_has_bias == active.geometry.cond_has_bias
                };
                if same_text_geom {
                    // Matching text geometry: upload directly into staging buffers with ZERO graph switch!
                    let next_fp = fibo2_text_bundles_fingerprint(next_raw);
                    let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                    let active = self.warm_states.last_mut().expect("active warm state");
                    if active.cond_fingerprint != Some(next_fp) {
                        stage_text_bundles_into(
                            &self.transformer,
                            step_ctx,
                            next_raw,
                            next_bucket,
                            &mut active.cond_text,
                        )?;
                        active.cond_fingerprint = Some(next_fp);
                        let post_cap = step_ctx.scratch().capacity_bytes();
                        if post_cap != active.captured_scratch_capacity {
                            if self.engine.is_cuda() {
                                self.engine.sync_compute()?;
                            }
                            active.graph.invalidate_all();
                            active.captured_scratch_capacity = post_cap;
                        }
                    }
                } else {
                    // Text length or gist count changed: switch to (or allocate) the matching LRU
                    // entry while keeping BOTH `base` and `prompt` graphs warm across requests,
                    // carrying on-device FP32 `latents_f32` via async D2D copy!
                    let prev_latents = self
                        .warm_states
                        .last()
                        .expect("active warm state")
                        .latents_f32
                        .clone();
                    let next_geom = Fibo2CachedGeometry {
                        rows,
                        cols,
                        rope_base_grid,
                        cond_text_len: next_text_len,
                        cond_gist_tokens: next_gist_tokens,
                        cond_has_bias: next_has_bias,
                        neg_text_len,
                        neg_gist_tokens,
                        neg_has_bias,
                        do_cfg,
                        ctx_grids: ctx_grids.clone(),
                        attn_policy: self.attn_policy.clone(),
                        lora_count,
                        lora_fingerprint: lora_fp,
                    };
                    self.activate_warm_state(
                        next_geom,
                        graphs_active,
                        rows,
                        cols,
                        img_tokens,
                        patch_c,
                        &cond.context_latents,
                        next_raw,
                        next_bucket,
                        neg_raw,
                        neg_bucket,
                    )?;
                    self.ensure_warm_adaln_schedule(&sigmas_f32, &sigmas_bits)?;
                    let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                    let active = self.warm_states.last_mut().expect("active warm state");
                    nn::copy_into(step_ctx, &prev_latents, &mut active.latents_f32)?;
                }
                active_is_base = use_base;
            }

            {
                let step_ctx = self.step_ctx.as_mut().expect("step_ctx initialized");
                let warm = self.warm_states.last_mut().expect("active warm state");
                step_ctx.begin_step();
                let adaln_row = warm
                    .cached_adaln_noisy_all
                    .as_ref()
                    .expect("precomputed adaln schedule")
                    .narrow(0, step_idx, 1)?;
                let mut noisy_slot = warm.step_adaln_noisy_clean.narrow(0, 0, 1)?;
                nn::copy_into(step_ctx, &adaln_row, &mut noisy_slot)?;
                let hidden_bf16 = nn::to_dtype(step_ctx, &warm.latents_f32, DType::Bf16)?;
                let ctx_refs: Vec<&Tensor> = warm.ctx_tensors.iter().collect();
                self.transformer.forward_tokens_cfg_with_adaln_into(
                    step_ctx,
                    &hidden_bf16,
                    &ctx_refs,
                    &warm.step_adaln_noisy_clean,
                    &warm.cond_text,
                    warm.neg_text.as_ref(),
                    &warm.img_rope,
                    &warm.cond_rope,
                    warm.neg_rope.as_ref(),
                    &warm.zero_shift,
                    step_idx,
                    total_steps,
                    Some(&mut warm.graph),
                    &mut warm.pred_cond_bf16,
                    warm.pred_uncond_bf16.as_mut(),
                )?;

                let active_hiflow = hiflow_anchor_chw.as_ref().and_then(|(anchor_chw, hf_cfg)| {
                    let (lambda, beta_hf) = hf_cfg.weights_at(sigma);
                    (lambda > 0.0 || beta_hf > 0.0).then_some((anchor_chw.as_slice(), lambda, beta_hf))
                });
                if let Some((anchor_chw, lambda, beta_hf)) = active_hiflow {
                    // HiFlow-Lite low-frequency velocity anchor & HF acceleration in host FP32 CHW
                    // (`[patch_c, rows, cols]`), writing back into fixed-VA `warm.latents_f32`.
                    let v_cond = step_ctx.to_host_f32(&warm.pred_cond_bf16)?;
                    let v_hi = if let Some(ref pu) = warm.pred_uncond_bf16 {
                        let v_uncond = step_ctx.to_host_f32(pu)?;
                        let mut blended = vec![0.0_f32; v_cond.len()];
                        cfg_blend_slice_f32(
                            CfgArgs {
                                cond: &v_cond,
                                uncond: &v_uncond,
                                scale: params.guidance_scale,
                            },
                            &mut blended,
                        )?;
                        blended
                    } else {
                        v_cond
                    };
                    if step_idx == 0
                        && let Some(tap_v0) = hooks.on_step0_velocity.as_deref_mut()
                    {
                        tap_v0(v_hi.clone(), img_tokens, patch_c);
                    }
                    let mut z_t = step_ctx.to_host_f32(&warm.latents_f32)?;
                    let v_hi_chw = tokens_to_chw_f32(&v_hi, img_tokens, patch_c);
                    let z_t_chw = tokens_to_chw_f32(&z_t, img_tokens, patch_c);
                    let v_guided_chw = hiflow_guide_velocity_host_f32(
                        &v_hi_chw,
                        &z_t_chw,
                        anchor_chw,
                        patch_c,
                        rows,
                        cols,
                        sigma,
                        lambda,
                        beta_hf,
                    );
                    for pos in 0..img_tokens {
                        let base = pos * patch_c;
                        for c in 0..patch_c {
                            z_t[base + c] += dt * v_guided_chw[c * img_tokens + pos];
                        }
                    }
                    step_ctx.scope(|s| {
                        let lat_tmp = s.from_host_f32(&z_t, [1, img_tokens, patch_c])?;
                        nn::copy_into(s, &lat_tmp, &mut warm.latents_f32)
                    })?;
                } else {
                    if step_idx == 0
                        && let Some(tap_v0) = hooks.on_step0_velocity.as_deref_mut()
                    {
                        let v_cond = step_ctx.to_host_f32(&warm.pred_cond_bf16)?;
                        let v0 = if let Some(ref pu) = warm.pred_uncond_bf16 {
                            let v_uncond = step_ctx.to_host_f32(pu)?;
                            let mut blended = vec![0.0_f32; v_cond.len()];
                            cfg_blend_slice_f32(
                                CfgArgs {
                                    cond: &v_cond,
                                    uncond: &v_uncond,
                                    scale: params.guidance_scale,
                                },
                                &mut blended,
                            )?;
                            blended
                        } else {
                            v_cond
                        };
                        tap_v0(v0, img_tokens, patch_c);
                    }
                    // Strict-FP32 CFG blend + FlowMatch Euler update 100% on-device!
                    fibo2_gpu_cfg_euler_step_f32(
                        step_ctx,
                        &mut warm.latents_f32,
                        &warm.pred_cond_bf16,
                        warm.pred_uncond_bf16.as_ref(),
                        params.guidance_scale,
                        dt,
                    )?;
                }

                warm.captured_scratch_capacity = step_ctx.scratch().capacity_bytes();
            }
            steps_executed += 1;
            on_step(steps_executed, total_steps);

            // Cooperative Tier-2 step-boundary preemption (`xs-262`).
            if steps_executed < total_steps
                && let Some(gate) = hooks.yield_gate
            {
                let loras_resume = self
                    .loras
                    .clone()
                    .unwrap_or_else(LoraSet::empty_arc);
                let allow_plan_activate = !graphs_active || step_idx >= 1;
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    hooks.cancel_flag,
                    &mut self.transformer,
                    |tf| {
                        self.engine.sync_compute()?;
                        tf.suspend_vmm_plans();
                        Ok(self.engine.reclaim_own_vmm_weights() as u64)
                    },
                    |tf| tf.resume_vmm_plans(&loras_resume, allow_plan_activate),
                )?;
            }
        }

        let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
        let warm = self.warm_states.last().expect("active warm state");
        self.last_graph_stats = warm.graph.stats();
        let out_latents_f32 = step_ctx.to_host_f32(&warm.latents_f32)?;
        if let Some(tap_lat) = hooks.on_final_latents.as_deref_mut() {
            tap_lat(&out_latents_f32, img_tokens, patch_c);
        }

        Ok(Fibo2DenoiseOutput {
            latents_f32: out_latents_f32,
            rows,
            cols,
            steps_executed,
            cancelled,
        })
    }

    /// Decode FP32 packed latent tokens `[rows * cols, patch_c]` via `Flux2Vae` (BN denorm +
    /// `check_finite_rgb`) using `self.tile_config`.
    pub fn decode_latents_to_rgb8(
        &self,
        latents_f32: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<DecodedFlux2Image> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Fibo2Pipeline::decode_latents_to_rgb8 requires a loaded Flux2Vae".into(),
            )
        })?;
        let tokens_bf16 = f32_to_bf16_bytes(latents_f32);
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        ctx.begin_step();
        vae.decode_tokens_to_rgb8(
            ctx,
            &tokens_bf16,
            rows as u32,
            cols as u32,
            self.tile_config,
        )
    }

    /// Encode an interleaved RGBA8 image through `Flux2Vae` with spatial tiling (`self.tile_config`)
    /// into FP32 packed latent tokens `[rows * cols * patch_c]`.
    pub fn encode_rgba8_to_tokens_tiled_f32(
        &self,
        rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Fibo2Pipeline::encode_rgba8_to_tokens_tiled_f32 requires a loaded Flux2Vae".into(),
            )
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        ctx.begin_step();
        let (tokens_bf16, rows, cols) =
            vae.encode_rgba8_to_tokens_tiled(ctx, rgba8, width, height, self.tile_config)?;
        Ok((bf16_bytes_to_f32(&tokens_bf16), rows as usize, cols as usize))
    }

    /// Encode an interleaved RGB8 image through `Flux2Vae` with spatial tiling (`self.tile_config`)
    /// into FP32 packed latent tokens `[rows * cols * patch_c]`.
    pub fn encode_rgb8_to_tokens_tiled_f32(
        &self,
        rgb8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Fibo2Pipeline::encode_rgb8_to_tokens_tiled_f32 requires a loaded Flux2Vae".into(),
            )
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        ctx.begin_step();
        let (tokens_bf16, rows, cols) =
            vae.encode_rgb8_to_tokens_tiled(ctx, rgb8, width, height, self.tile_config)?;
        Ok((bf16_bytes_to_f32(&tokens_bf16), rows as usize, cols as usize))
    }

    /// Denoise and decode to RGBA8 without encoding a container. The caller can apply
    /// pixel edits before encoding in its requested format.
    pub fn generate_rgba8<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        self.generate_rgba8_with_hooks(
            params,
            cond,
            initial_latents_f32,
            &mut Fibo2DenoiseHooks::default(),
            on_step,
            is_cancelled,
        )
    }

    /// Same as [`Self::generate_rgba8`] with [`Fibo2DenoiseHooks`] for preemption and parity taps.
    pub fn generate_rgba8_with_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let img_tokens =
            ((params.height / FIBO2_PIXEL_STRIDE) * (params.width / FIBO2_PIXEL_STRIDE)) as usize;
        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        let denoise = self.denoise_with_schedule_and_hooks(
            params,
            cond,
            initial_latents_f32,
            &sigmas,
            None,
            None,
            hooks,
            on_step,
            is_cancelled,
        )?;
        if denoise.cancelled {
            return Ok(Fibo2GenerateOutput::cancelled(
                params,
                denoise.steps_executed,
            ));
        }
        let image =
            self.decode_latents_to_rgb8(&denoise.latents_f32, denoise.rows, denoise.cols)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes: Vec::new(),
            steps_executed: denoise.steps_executed,
            cancelled: false,
        })
    }

    /// Native training-free two-stage 2–4 MP high-resolution generation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_hires_rgba8<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        turbo: bool,
        base_dims: Option<(u32, u32)>,
        cond: &Fibo2DenoiseConditioning,
        pass1_initial_latents_f32: Vec<f32>,
        on_progress: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(&str, usize, usize),
        C: FnMut() -> bool,
    {
        self.generate_hires_rgba8_with_hooks(
            params,
            turbo,
            base_dims,
            cond,
            pass1_initial_latents_f32,
            &mut Fibo2DenoiseHooks::default(),
            on_progress,
            is_cancelled,
        )
    }

    /// Same as [`Self::generate_hires_rgba8`] with [`Fibo2DenoiseHooks`] for preemption and parity taps.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_hires_rgba8_with_hooks<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        turbo: bool,
        base_dims: Option<(u32, u32)>,
        cond: &Fibo2DenoiseConditioning,
        pass1_initial_latents_f32: Vec<f32>,
        hooks: &mut Fibo2DenoiseHooks<'_>,
        mut on_progress: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(&str, usize, usize),
        C: FnMut() -> bool,
    {
        if self.vae.is_none() {
            return Err(Error::Unsupported(
                "Fibo2Pipeline hires generation requires a loaded Flux2Vae".into(),
            ));
        }
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline hires target dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let (base_w, base_h) =
            base_dims.unwrap_or_else(|| fibo2_hires_base_size(params.width, params.height));
        if base_w == 0
            || base_h == 0
            || !base_w.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !base_h.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline hires base dimensions ({base_w}x{base_h}) must be positive multiples of {FIBO2_PIXEL_STRIDE}"
            )));
        }

        let base_rows = (base_h / FIBO2_PIXEL_STRIDE) as usize;
        let base_cols = (base_w / FIBO2_PIXEL_STRIDE) as usize;
        let target_rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let target_cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;

        // Pass 1: native 1 MP generation with unmodified RoPE and full step count.
        let pass1_params = Fibo2GenerateParams {
            width: base_w,
            height: base_h,
            ..params.clone()
        };
        let pass1_steps = pass1_params.steps.max(1);
        if !is_cancelled() {
            on_progress("denoising (1 MP)", 0, pass1_steps);
        }
        let pass1_img_tokens = base_rows * base_cols;
        let pass1_sigmas = fibo2_sigmas_with_terminal(pass1_params.steps, pass1_img_tokens);
        let mut pass1_hooks = Fibo2DenoiseHooks {
            yield_gate: hooks.yield_gate,
            cancel_flag: hooks.cancel_flag,
            on_step0_velocity: hooks.on_step0_velocity.take(),
            on_final_latents: None,
        };
        let pass1 = self.denoise_with_schedule_and_hooks(
            &pass1_params,
            cond,
            pass1_initial_latents_f32,
            &pass1_sigmas,
            None,
            None,
            &mut pass1_hooks,
            |step, total| on_progress("denoising (1 MP)", step, total),
            &mut is_cancelled,
        )?;
        if pass1.cancelled || is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }

        // Pixel-space transition: 1 MP VAE decode -> Lanczos-3 RGBA8 upscale -> tiled VAE encode.
        on_progress("upscaling", 0, 0);
        let pass1_img = self.decode_latents_to_rgb8(&pass1.latents_f32, pass1.rows, pass1.cols)?;
        if is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }
        let pass1_rgb = pass1_img.to_rgb8();
        let upscaled_rgb8 = resize_lanczos3_rgb8(
            &pass1_rgb,
            pass1_img.width as usize,
            pass1_img.height as usize,
            params.width as usize,
            params.height as usize,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| Error::Media(format!("Fibo2 hires Lanczos-3 upscale failed: {e}")))?;
        let upscaled_rgba8 = if pass1_img.has_transparency() {
            let alpha_src: Vec<u8> = pass1_img
                .rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3])
                .collect();
            let alpha_up = resize_lanczos3_plane_u8(
                &alpha_src,
                pass1_img.width as usize,
                pass1_img.height as usize,
                params.width as usize,
                params.height as usize,
                RoundingMode::TiesToEven,
            )
            .map_err(|e| Error::Media(format!("Fibo2 hires alpha Lanczos-3 upscale failed: {e}")))?;
            let mut out = Vec::with_capacity(alpha_up.len() * 4);
            for (rgb_px, a) in upscaled_rgb8.as_chunks::<3>().0.iter().zip(alpha_up) {
                out.extend_from_slice(&[rgb_px[0], rgb_px[1], rgb_px[2], a]);
            }
            out
        } else {
            strassen_media::image::rgb8_to_rgba8(&upscaled_rgb8)
        };
        let (x_0_hi, enc_rows, enc_cols) =
            self.encode_rgba8_to_tokens_tiled_f32(&upscaled_rgba8, params.width, params.height)?;
        if enc_rows != target_rows || enc_cols != target_cols {
            return Err(Error::Config(format!(
                "Fibo2 hires encoded token grid ({enc_rows}x{enc_cols}) != target ({target_rows}x{target_cols})"
            )));
        }
        if is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, pass1.steps_executed));
        }

        // Pass 2: high-res refinement with NTK-by-parts RoPE, inverse-exp-shift schedule, and HiFlow-Lite.
        let plan =
            fibo2_hires_pass2_plan(params.width, params.height, turbo, params.guidance_scale);
        let pass2_seed = params.seed ^ FIBO2_HIRES_PASS2_SEED_SALT;
        let eps = DeterministicNormalRng::new(pass2_seed).next_gaussian_vec(x_0_hi.len());
        let keep = (1.0 - plan.t_start) as f32;
        let add = plan.t_start as f32;
        let pass2_init_f32: Vec<f32> = x_0_hi
            .iter()
            .zip(eps.iter())
            .map(|(&x0, &e)| keep * x0 + add * e)
            .collect();

        let pass2_params = Fibo2GenerateParams {
            width: params.width,
            height: params.height,
            steps: plan.refine_steps,
            guidance_scale: plan.guidance_scale,
            seed: pass2_seed,
            text_images_max_noise_level: params.text_images_max_noise_level,
        };
        on_progress("refining", 0, plan.refine_steps);
        let mut pass2_hooks = Fibo2DenoiseHooks {
            yield_gate: hooks.yield_gate,
            cancel_flag: hooks.cancel_flag,
            on_step0_velocity: None,
            on_final_latents: hooks.on_final_latents.take(),
        };
        let pass2 = self.denoise_with_schedule_and_hooks(
            &pass2_params,
            cond,
            pass2_init_f32,
            &plan.sigmas,
            Some((base_rows, base_cols)),
            Some((&x_0_hi, plan.hiflow)),
            &mut pass2_hooks,
            |step, total| on_progress("refining", step, total),
            &mut is_cancelled,
        )?;
        let total_steps_executed = pass1.steps_executed + pass2.steps_executed;
        if pass2.cancelled || is_cancelled() {
            return Ok(Fibo2GenerateOutput::cancelled(params, total_steps_executed));
        }

        let image = self.decode_latents_to_rgb8(&pass2.latents_f32, pass2.rows, pass2.cols)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes: Vec::new(),
            steps_executed: total_steps_executed,
            cancelled: false,
        })
    }
}
