//! End-to-end Ideogram 4.6 dev denoising, `(ph, pw, C=32)` patchification/unpatchification with
//! hardcoded `LATENT_SHIFT`/`LATENT_SCALE`, shared `Flux2Vae` integration, 12-step CFG-free
//! logit-normal Euler loop (`V4_6_TURBO_12`), and optional pixel-space `diff_snapback`.

use std::sync::Arc;

use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::adapter::{AttentionPolicy, LoraSet};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::{GraphStats, StepGraph};
use strassen::nn::{self, RopeTable};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};
use strassen_components::rope::persist_rope;
use strassen_components::vae::autoencoder_kl::{
    DecodedFlux2Image, Flux2Vae, VaeTileConfig, flux2_unpatchify_bn_f32,
};
use strassen_media::image::{RgbImage, encode_png_rgba_auto};

use crate::config::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_LATENT_SCALE, IDEOGRAM46_LATENT_SHIFT,
    IDEOGRAM46_MAX_REFERENCE_TOKENS, IDEOGRAM46_PATCH_SIZE, IDEOGRAM46_PIXEL_STRIDE,
    IDEOGRAM46_REF_IN_CHANNELS, IDEOGRAM46_REF_PATCH_SIZE, IDEOGRAM46_VAE_CHANNELS,
    check_image_size, snap_reference_size, snapped_reference_tokens, v4_6_turbo_12_timesteps,
};
use crate::dit::{
    Ideogram46PrecomputedCond, Ideogram46Transformer, build_ideogram46_mrope,
    ideogram46_sequence_position_ids,
};
use crate::snapback::{SnapbackParams, diff_snapback};

/// Optional Flux2 VAE BatchNorm statistics carried by a shared [`Flux2Vae`] instance so Ideogram
/// 4.6 can reuse `SharedFlux2VaeCache` with exact `(ph, pw, C)` <-> `(C, ph, pw)` conversion.
#[derive(Debug, Clone, Default)]
pub struct Ideogram46Flux2VaeBnStats {
    pub bn_mean: Option<Vec<f32>>,
    pub bn_var: Option<Vec<f32>>,
    pub bn_eps: f32,
}

impl Ideogram46Flux2VaeBnStats {
    pub fn none() -> Self {
        Self {
            bn_mean: None,
            bn_var: None,
            bn_eps: 1e-4,
        }
    }
}

/// Denormalize Ideogram 4.6 output tokens `[grid_h * grid_w, 128]` (in `(ph=2, pw=2, C=32)` order)
/// with `IDEOGRAM46_LATENT_SHIFT` / `IDEOGRAM46_LATENT_SCALE` and unpatchify to raw Flux2 KL VAE
/// latent NCHW `[1, 32, grid_h * 2, grid_w * 2]`.
///
/// Matches `pipeline_ideogram4_6.py::_decode` verbatim:
/// `z = z * LATENT_SCALE + LATENT_SHIFT`
/// `z.view(1, grid_h, grid_w, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).reshape(1, 32, grid_h*2, grid_w*2)`
pub fn ideogram46_unpatchify_denorm_f32(
    tokens_f32: &[f32],
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae; // 128
    let expected = grid_h * grid_w * packed_c;
    if tokens_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_unpatchify_denorm_f32 length {} != expected {expected} ([{grid_h}x{grid_w}, {packed_c}])",
            tokens_f32.len()
        )));
    }
    let h_lat = grid_h * p;
    let w_lat = grid_w * p;
    let mut nchw = vec![0.0_f32; c_ae * h_lat * w_lat];

    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * packed_c;
            for ph in 0..p {
                for pw in 0..p {
                    let slot_base = (ph * p + pw) * c_ae;
                    let y = r * p + ph;
                    let x = col * p + pw;
                    for c in 0..c_ae {
                        let slot = slot_base + c;
                        let val = tokens_f32[tok_base + slot] * IDEOGRAM46_LATENT_SCALE[slot]
                            + IDEOGRAM46_LATENT_SHIFT[slot];
                        nchw[(c * h_lat + y) * w_lat + x] = val;
                    }
                }
            }
        }
    }
    Ok(nchw)
}

/// Normalize raw Flux2 KL VAE posterior mean NCHW `[1, 32, latent_h, latent_w]` with tiled 2×2
/// `(ph, pw, C=32)` `LATENT_SHIFT`/`LATENT_SCALE`, then pack into 4×4 `(ph4, pw4, C=32)` reference
/// tokens `[grid_h * grid_w, 512]` where `grid_h = latent_h / 4`, `grid_w = latent_w / 4`.
///
/// Matches `pipeline_ideogram4_6.py::_encode_reference_image` verbatim.
pub fn ideogram46_patchify_ref_norm_f32(
    raw_nchw_f32: &[f32],
    latent_h: usize,
    latent_w: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let p_norm = IDEOGRAM46_PATCH_SIZE; // 2
    let p_ref = IDEOGRAM46_REF_PATCH_SIZE; // 4
    if latent_h == 0
        || latent_w == 0
        || !latent_h.is_multiple_of(p_ref)
        || !latent_w.is_multiple_of(p_ref)
    {
        return Err(Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 latent ({latent_h}x{latent_w}) must be positive multiples of {p_ref}"
        )));
    }
    let expected = c_ae * latent_h * latent_w;
    if raw_nchw_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 length {} != expected {expected} ([1, {c_ae}, {latent_h}, {latent_w}])",
            raw_nchw_f32.len()
        )));
    }

    let grid_h = latent_h / p_ref;
    let grid_w = latent_w / p_ref;
    let mut out = vec![0.0_f32; grid_h * grid_w * IDEOGRAM46_REF_IN_CHANNELS];

    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * IDEOGRAM46_REF_IN_CHANNELS;
            for ph in 0..p_ref {
                let y = r * p_ref + ph;
                let ny = y % p_norm;
                for pw in 0..p_ref {
                    let x = col * p_ref + pw;
                    let nx = x % p_norm;
                    let norm_base = (ny * p_norm + nx) * c_ae;
                    let out_base = tok_base + (ph * p_ref + pw) * c_ae;
                    for c in 0..c_ae {
                        let raw = raw_nchw_f32[(c * latent_h + y) * latent_w + x];
                        let nslot = norm_base + c;
                        out[out_base + c] =
                            (raw - IDEOGRAM46_LATENT_SHIFT[nslot]) / IDEOGRAM46_LATENT_SCALE[nslot];
                    }
                }
            }
        }
    }

    Ok((out, grid_h, grid_w))
}

/// Convert Ideogram 4.6 denoised FP32 tokens (`(ph, pw, C)` order, `LATENT_SHIFT`/`LATENT_SCALE`)
/// into Flux2-packed BF16 tokens (`(C, ph, pw)` order, Flux2 BN) so [`Flux2Vae::decode_tokens_to_rgb8`]
/// decodes the exact raw Flux2 latent through the shared `SharedFlux2VaeCache`.
///
/// Fused single-pass conversion (zero intermediate NCHW/patchified `Vec<f32>` allocations,
/// bit-exact with `ideogram46_unpatchify_denorm_f32` -> `flux2_patchify_bn_f32` -> BF16).
pub fn ideogram46_tokens_to_flux2_bf16(
    tokens_f32: &[f32],
    grid_h: usize,
    grid_w: usize,
    bn: &Ideogram46Flux2VaeBnStats,
) -> Result<Vec<u8>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae; // 128
    let num_tokens = grid_h * grid_w;
    let expected = num_tokens * packed_c;
    if tokens_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_tokens_to_flux2_bf16 length {} != expected {expected} ([{grid_h}x{grid_w}, {packed_c}])",
            tokens_f32.len()
        )));
    }
    let bn_mean = bn.bn_mean.as_deref();
    if let Some(m) = bn_mean
        && m.len() != packed_c
    {
        return Err(Error::Config(format!(
            "ideogram46_tokens_to_flux2_bf16 bn_mean length {} != expected {packed_c}",
            m.len()
        )));
    }
    let bn_std: Option<[f32; 128]> = match bn.bn_var.as_deref() {
        Some(v) => {
            if v.len() != packed_c {
                return Err(Error::Config(format!(
                    "ideogram46_tokens_to_flux2_bf16 bn_var length {} != expected {packed_c}",
                    v.len()
                )));
            }
            Some(std::array::from_fn(|cp| (v[cp] + bn.bn_eps).sqrt()))
        }
        None => None,
    };

    let mut out = Vec::with_capacity(expected * 2);
    for tok in 0..num_tokens {
        let tok_base = tok * packed_c;
        for c in 0..c_ae {
            for ph in 0..p {
                for pw in 0..p {
                    let cp = (c << 2) | (ph << 1) | pw;
                    let slot = ((ph << 1) | pw) * c_ae + c;
                    let mut v = tokens_f32[tok_base + slot] * IDEOGRAM46_LATENT_SCALE[slot]
                        + IDEOGRAM46_LATENT_SHIFT[slot];
                    if let Some(mean) = bn_mean {
                        v -= mean[cp];
                    }
                    if let Some(ref stds) = bn_std {
                        v /= stds[cp];
                    }
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Convert Flux2-packed BF16 tokens returned by [`Flux2Vae::encode_rgb8_to_tokens`] back into raw
/// latent NCHW, then normalize with Ideogram 4.6's `(ph, pw, C)` `LATENT_SHIFT`/`LATENT_SCALE`
/// and pack into 4×4 reference tokens `[grid_h * grid_w, 512]`.
pub fn flux2_tokens_to_ideogram46_ref_f32(
    flux2_tokens_bf16: &[u8],
    rows_2x2: usize,
    cols_2x2: usize,
    bn: &Ideogram46Flux2VaeBnStats,
) -> Result<(Vec<f32>, usize, usize)> {
    let f32_tokens: Vec<f32> = flux2_tokens_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
        .collect();
    let raw_nchw = flux2_unpatchify_bn_f32(
        &f32_tokens,
        bn.bn_mean.as_deref(),
        bn.bn_var.as_deref(),
        rows_2x2,
        cols_2x2,
        IDEOGRAM46_VAE_CHANNELS,
        bn.bn_eps,
    );
    ideogram46_patchify_ref_norm_f32(&raw_nchw, rows_2x2 * 2, cols_2x2 * 2)
}

/// Zero-stretch cover-crop Catmull-Rom bicubic resize matching PIL `Image.Resampling.BICUBIC`.
pub fn resize_rgb8_bicubic(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let src_f32: Vec<f32> = src.data.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized = strassen_media::resize::resize_cover_crop_bicubic_interleaved_f32(
        &src_f32, src.width, src.height, dst_w, dst_h, 3,
    )
    .expect("valid RGB8 dimensions for resize_rgb8_bicubic");
    let out: Vec<u8> = resized
        .into_iter()
        .map(|v| (v * 255.0).clamp(0.0, 255.0).round() as u8)
        .collect();
    RgbImage {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Generation parameters for [`Ideogram46Pipeline::denoise`] / [`Ideogram46Pipeline::generate_rgb8`].
#[derive(Debug, Clone)]
pub struct Ideogram46GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub seed: u64,
    /// Apply pixel-space `diff_snapback` when editing at the first reference image's exact size.
    pub snapback: bool,
    pub snapback_params: SnapbackParams,
}

impl Ideogram46GenerateParams {
    /// Default `V4_6_TURBO_12` preset (12 CFG-free steps, `mu=1.25, std=2.25, alpha=0.25`, `snapback=false`).
    ///
    /// Owner decision (2026-12-18): keep raw model output (no paste-back) by default, matching xs-261 C1.
    pub fn turbo_12(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: IDEOGRAM46_DEFAULT_STEPS,
            mu: IDEOGRAM46_DEFAULT_MU,
            std: IDEOGRAM46_DEFAULT_STD,
            alpha: IDEOGRAM46_DEFAULT_ALPHA,
            seed,
            snapback: false,
            snapback_params: SnapbackParams::default(),
        }
    }
}

/// One encoded 4×4 reference image latent (`[grid_h * grid_w, 512]` BF16 tokens).
#[derive(Debug, Clone)]
pub struct Ideogram46ReferenceLatent {
    pub tokens_bf16: Vec<u8>,
    pub grid_h: usize,
    pub grid_w: usize,
}

/// Complete conditioning bundle passed to [`Ideogram46Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Ideogram46DenoiseConditioning {
    /// Qwen3-VL-8B 13-layer `GemmaInterleaved` text features (`[num_text, llm_features_dim]` BF16).
    pub llm_features_bf16: Vec<u8>,
    pub num_text_tokens: usize,
    pub llm_features_dim: usize,
    /// Optional encoded reference images (0..N, total tokens <= `20480`).
    pub reference_latents: Vec<Ideogram46ReferenceLatent>,
}

/// Output of [`Ideogram46Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Ideogram46DenoiseOutput {
    /// Denoised FP32 packed tokens `[grid_h * grid_w, in_channels]` in `(ph, pw, C)` order.
    pub latents_f32: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Generated Ideogram 4.6 pixels, optionally encoded as a PNG.
#[derive(Debug, Clone)]
pub struct Ideogram46GenerateOutput {
    pub image: DecodedFlux2Image,
    /// Empty on cancellation or when the caller requested raw pixels.
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Strict-FP32 CFG-free Euler update on-device: `latents_f32 += delta * f32(v_pred)`.
pub fn ideogram46_gpu_euler_step_f32(
    ctx: &StepCtx,
    latents_f32: &mut Tensor,
    v_pred: &Tensor,
    delta: f32,
) -> Result<()> {
    ctx.scope(|s| {
        let mut v_f32 = nn::to_dtype(s, v_pred, DType::F32)?;
        nn::scale_in_place(s, &mut v_f32, delta)?;
        nn::add_in_place(s, latents_f32, &v_f32)
    })
}

/// Maximum number of distinct geometry states (`StepGraph` + fixed-VA staging buffers) retained
/// in [`Ideogram46Pipeline`]'s warm LRU cache.
const IDEOGRAM46_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// Fast deterministic 128-bit content fingerprint over `(llm_features_bf16, reference_latents)`
/// so repeated prompts / seed sweeps reuse already-projected `cond_tokens` with zero H2D upload
/// and zero 245M-param `llm_cond_proj` execution.
fn ideogram46_cond_fingerprint(cond: &Ideogram46DenoiseConditioning) -> (u64, u64) {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    #[inline]
    fn mix_bytes(h1: &mut u64, h2: &mut u64, bytes: &[u8]) {
        *h1 ^= bytes.len() as u64;
        *h1 = h1.wrapping_mul(FNV_PRIME);
        *h2 = h2.wrapping_add(bytes.len() as u64).rotate_left(13);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            let w = u64::from_le_bytes(c);
            *h1 ^= w;
            *h1 = h1.wrapping_mul(FNV_PRIME);
            *h2 = h2.wrapping_add(w ^ 0x517c_c1b7_2722_0a95).rotate_left(17);
            *h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        for &b in rem {
            *h1 ^= u64::from(b);
            *h1 = h1.wrapping_mul(FNV_PRIME);
            *h2 = h2.wrapping_add(u64::from(b)).rotate_left(7);
        }
    }
    let mut h1 = FNV_OFFSET ^ (cond.num_text_tokens as u64);
    let mut h2 = 0x9e37_79b9_7f4a_7c15_u64 ^ (cond.llm_features_dim as u64);
    mix_bytes(&mut h1, &mut h2, &cond.llm_features_bf16);
    h1 ^= cond.reference_latents.len() as u64;
    h1 = h1.wrapping_mul(FNV_PRIME);
    for r in &cond.reference_latents {
        h1 ^= ((r.grid_h as u64) << 32) | (r.grid_w as u64);
        h1 = h1.wrapping_mul(FNV_PRIME);
        mix_bytes(&mut h1, &mut h2, &r.tokens_bf16);
    }
    (h1, h2)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Ideogram46CachedGeometry {
    grid_h: usize,
    grid_w: usize,
    num_text: usize,
    ref_grids: Vec<(usize, usize)>,
    attn_policy: AttentionPolicy,
    lora_count: usize,
    lora_fingerprint: usize,
}

/// Persistent buffers & captured [`StepGraph`] cached across steps and warm requests
/// (sharing a single reusable `StepCtx` owned by [`Ideogram46Pipeline`]).
///
/// Safety-critical drop order: `graph` MUST drop BEFORE persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graph.
struct Ideogram46WarmGraphState {
    graph: StepGraph,
    geometry: Ideogram46CachedGeometry,
    captured_scratch_capacity: usize,
    latents_f32: Tensor,
    v_pred_bf16: Tensor,
    zero_shift: Tensor,
    img_indicator: Tensor,
    step_adaln_input: Tensor,
    cached_timesteps_bits: Vec<u32>,
    cached_adaln_all: Option<Tensor>,
    cond_fingerprint: Option<(u64, u64)>,
    rope: RopeTable,
    cond: Ideogram46PrecomputedCond,
}

/// End-to-end Ideogram 4.6 dev pipeline (transformer + optional shared `Flux2Vae` + optional
/// runtime `LoraSet` + cached LRU `StepGraph`s & strict-FP32 on-device Euler loop).
pub struct Ideogram46Pipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to
    /// `IDEOGRAM46_WARM_GRAPH_LRU_CAPACITY` fixed-VA staging + `StepGraph` states.
    /// Drops BEFORE `step_ctx`, `transformer`, and `engine`.
    warm_states: Vec<Ideogram46WarmGraphState>,
    step_ctx: Option<StepCtx>,
    vae_ctx: std::sync::Mutex<Option<StepCtx>>,
    engine: Arc<Engine>,
    transformer: Ideogram46Transformer,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    vae_bn_stats: Ideogram46Flux2VaeBnStats,
    tile_config: VaeTileConfig,
    attn_policy: AttentionPolicy,
    loras: Option<Arc<LoraSet>>,
    graphs_enabled: bool,
    last_graph_stats: GraphStats,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
}

impl Ideogram46Pipeline {
    pub fn new(engine: Arc<Engine>, transformer: Ideogram46Transformer) -> Self {
        let tile_config = VaeTileConfig::full();
        Self {
            warm_states: Vec::new(),
            step_ctx: None,
            vae_ctx: std::sync::Mutex::new(None),
            engine,
            transformer,
            vae: None,
            vae_engine: None,
            vae_bn_stats: Ideogram46Flux2VaeBnStats::none(),
            tile_config,
            attn_policy: AttentionPolicy::auto(),
            loras: None,
            graphs_enabled: true,
            last_graph_stats: GraphStats::default(),
            graph_cache_hits: 0,
            graph_cache_misses: 0,
        }
    }

    pub fn with_vae(mut self, vae: Flux2Vae, bn_stats: Ideogram46Flux2VaeBnStats) -> Self {
        self.vae = Some(Arc::new(vae));
        self.vae_engine = None;
        self.vae_bn_stats = bn_stats;
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        self
    }

    /// Pre-configure optional Flux2 VAE batch-norm stats before attaching a shared [`Flux2Vae`]
    /// via [`Self::set_shared_vae`].
    pub fn with_vae_bn_stats(mut self, bn_stats: Ideogram46Flux2VaeBnStats) -> Self {
        self.vae_bn_stats = bn_stats;
        self
    }

    /// Attach a shared resident [`Flux2Vae`] from `SharedFlux2VaeCache` with its optional BN stats.
    pub fn with_shared_vae(
        mut self,
        vae: Arc<Flux2Vae>,
        vae_engine: Arc<Engine>,
        bn_stats: Ideogram46Flux2VaeBnStats,
    ) -> Self {
        self.vae_bn_stats = bn_stats;
        self.set_shared_vae(vae, vae_engine);
        self
    }

    /// Re-attach or replace the shared resident [`Flux2Vae`] and its owning `vae_engine` on a
    /// warm [`Ideogram46Pipeline`] (preserving existing `vae_bn_stats`).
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

    pub fn with_attn_policy(mut self, attn_policy: AttentionPolicy) -> Self {
        self.set_attn_policy(attn_policy);
        self
    }

    /// Update the active [`AttentionPolicy`] on a warm [`Ideogram46Pipeline`], clearing cached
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

    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.clear_graph_cache();
        self.loras = loras;
    }

    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        if self.graphs_enabled != enabled {
            self.clear_graph_cache();
            self.graphs_enabled = enabled;
        }
        self
    }

    /// Release idle scratch leases and auto-pinned weight regions held by cached `step_ctx` and
    /// `vae_ctx` while preserving fixed-VA reservations and warm `StepGraph`s so sibling models on
    /// the same GPU can reclaim weights without hitting `Exhausted`.
    pub fn release_idle_run_leases(&mut self) -> Result<()> {
        if let Some(ref mut ctx) = self.step_ctx {
            ctx.release_idle_run_leases()?;
        }
        if let Ok(mut guard) = self.vae_ctx.lock()
            && let Some(ref mut ctx) = *guard
        {
            ctx.release_idle_run_leases()?;
        }
        Ok(())
    }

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

    /// Number of warm geometry states currently resident in the LRU graph cache.
    pub fn cached_graph_count(&self) -> usize {
        self.warm_states.len()
    }

    fn next_free_slot_namespace(&self) -> u16 {
        for ns in 0..(IDEOGRAM46_WARM_GRAPH_LRU_CAPACITY as u16) {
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

    /// Release ephemeral GPU buffers owned by the VAE execution context (`vae_ctx` + non-VMM
    /// `vae_engine` scratch slabs / cuDNN workspace).
    pub fn release_vae_ephemera(&self) {
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        if let Some(vae_engine) = &self.vae_engine {
            vae_engine.release_ephemeral_buffers();
        }
    }

    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    pub fn graph_cache_misses(&self) -> u64 {
        self.graph_cache_misses
    }

    pub fn transformer(&self) -> &Ideogram46Transformer {
        &self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_deref()
    }

    /// Encode reference RGB images into 4×4 `(ph, pw, C=32)` normalized BF16 latent tokens
    /// (`[grid_h * grid_w, 512]` each) via the shared `Flux2Vae`.
    pub fn encode_reference_images(
        &self,
        images: &[RgbImage],
    ) -> Result<Vec<Ideogram46ReferenceLatent>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Ideogram46Pipeline::encode_reference_images requires a loaded Flux2Vae".into(),
            )
        })?;

        // Validate snapped sizes & total token cap before invoking VAE.
        let mut snapped_sizes = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for (i, img) in images.iter().enumerate() {
            let (sw, sh) = snap_reference_size(img.width as u32, img.height as u32);
            check_image_size(&format!("reference image {i}"), sw, sh)?;
            total_tokens += snapped_reference_tokens(sw, sh) as usize;
            snapped_sizes.push((sw, sh));
        }
        if total_tokens > IDEOGRAM46_MAX_REFERENCE_TOKENS {
            return Err(Error::Config(format!(
                "{} reference image(s) need {total_tokens} tokens, exceeding max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}",
                images.len()
            )));
        }

        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let _lease_guard = vae_engine.idle_run_lease_guard();
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Ideogram46 vae_ctx initialized");

        let mut out = Vec::with_capacity(images.len());
        for (img, (sw, sh)) in images.iter().zip(snapped_sizes) {
            let resized;
            let src = if img.width as u32 == sw && img.height as u32 == sh {
                img
            } else {
                resized = resize_rgb8_bicubic(img, sw as usize, sh as usize);
                &resized
            };
            ctx.begin_step();
            let (flux2_bf16, rows_2x2, cols_2x2) =
                vae.encode_rgb8_to_tokens(ctx, &src.data, sw, sh)?;
            let (ref_f32, grid_h, grid_w) = flux2_tokens_to_ideogram46_ref_f32(
                &flux2_bf16,
                rows_2x2 as usize,
                cols_2x2 as usize,
                &self.vae_bn_stats,
            )?;
            let mut tokens_bf16 = Vec::with_capacity(ref_f32.len() * 2);
            for v in ref_f32 {
                tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            out.push(Ideogram46ReferenceLatent {
                tokens_bf16,
                grid_h,
                grid_w,
            });
        }
        Ok(out)
    }

    /// Run Ideogram 4.6's 12-step CFG-free logit-normal Euler denoising loop on initial FP32 noise
    /// `initial_latents_f32` (`[grid_h * grid_w * in_channels]`, exact `(ph, pw, C)` patch order).
    pub fn denoise<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Ideogram46DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
            || !params.height.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Ideogram46Pipeline dimensions ({}x{}) must be positive multiples of {IDEOGRAM46_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let grid_h = (params.height / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let grid_w = (params.width / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let num_img = grid_h * grid_w;
        let in_ch = self.transformer.config.in_channels;
        let expected_elems = num_img * in_ch;
        if initial_latents_f32.len() != expected_elems {
            return Err(Error::Config(format!(
                "initial_latents_f32 length ({}) != expected {expected_elems} ([{grid_h}x{grid_w}, {in_ch}])",
                initial_latents_f32.len()
            )));
        }
        let expected_llm_bytes = cond.num_text_tokens * cond.llm_features_dim * 2;
        if cond.llm_features_bf16.len() != expected_llm_bytes {
            return Err(Error::Config(format!(
                "llm_features_bf16 length ({}) != expected {expected_llm_bytes} ([{}, {}] BF16)",
                cond.llm_features_bf16.len(),
                cond.num_text_tokens,
                cond.llm_features_dim
            )));
        }

        let ref_grids: Vec<(usize, usize)> = cond
            .reference_latents
            .iter()
            .map(|r| (r.grid_h, r.grid_w))
            .collect();
        let num_ref: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();
        if num_ref > IDEOGRAM46_MAX_REFERENCE_TOKENS {
            return Err(Error::Config(format!(
                "reference tokens ({num_ref}) exceed max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}"
            )));
        }

        let timesteps = v4_6_turbo_12_timesteps(
            params.width,
            params.height,
            params.steps,
            params.mu,
            params.std,
            params.alpha,
        );
        let steps = timesteps.len() - 1;

        let act_dtype = if self.engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };

        // Check whether cached warm StepGraph + persistent buffers match this request's geometry.
        let (lora_count, lora_fp) = if let Some(ref loras) = self.loras {
            (loras.len(), loras.fingerprint() as usize)
        } else {
            (0, 0)
        };

        let target_geom = Ideogram46CachedGeometry {
            grid_h,
            grid_w,
            num_text: cond.num_text_tokens,
            ref_grids: ref_grids.clone(),
            attn_policy: self.attn_policy.clone(),
            lora_count,
            lora_fingerprint: lora_fp,
        };

        let _lease_guard = self.engine.idle_run_lease_guard();

        // Ensure the shared reusable StepCtx exists (preserving its scratch slab across LRU warm states).
        if self.step_ctx.is_none() {
            let total_seq = cond.num_text_tokens + num_ref + num_img;
            let d = self.transformer.config.emb_dim;
            let ff = self.transformer.config.intermediate_size;
            let min_scratch = if self.engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            let scratch_bytes =
                ((total_seq * (d * 8 + ff * 3) * 2) + 64 * 1024 * 1024).max(min_scratch);
            let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), scratch_bytes)?
                .with_attn_policy(self.attn_policy.clone());
            if let Some(ref loras) = self.loras {
                ctx.set_loras(Arc::clone(loras));
            }
            self.step_ctx = Some(ctx);
        }

        let graphs_active = self.graphs_enabled && self.engine.is_cuda();
        let cur_cap = self
            .step_ctx
            .as_ref()
            .expect("Ideogram46 step_ctx initialized")
            .scratch()
            .capacity_bytes();

        let matched_pos = self
            .warm_states
            .iter()
            .position(|ws| ws.geometry == target_geom);
        let mut cache_hit = false;
        if let Some(pos) = matched_pos {
            let is_valid = self.warm_states[pos].captured_scratch_capacity == cur_cap
                && self.warm_states[pos].graph.is_enabled() == graphs_active;
            if is_valid {
                let ws = self.warm_states.remove(pos);
                self.warm_states.push(ws);
                self.graph_cache_hits += 1;
                cache_hit = true;
            } else {
                if self.engine.is_cuda() {
                    self.engine.sync_compute()?;
                }
                let mut stale = self.warm_states.remove(pos);
                stale.graph.invalidate_all();
                drop(stale);
            }
        }

        if !cache_hit {
            self.graph_cache_misses += 1;
            while self.warm_states.len() >= IDEOGRAM46_WARM_GRAPH_LRU_CAPACITY {
                if self.engine.is_cuda() {
                    self.engine.sync_compute()?;
                }
                let mut evicted = self.warm_states.remove(0);
                evicted.graph.invalidate_all();
                drop(evicted);
            }

            let ns = self.next_free_slot_namespace();
            let ctx = self
                .step_ctx
                .as_ref()
                .expect("Ideogram46 step_ctx initialized");
            ctx.begin_step();
            let d = self.transformer.config.emb_dim;
            let adaln_dim = self.transformer.config.adaln_dim;

            let zero_shift = {
                let zeros = vec![0.0_f32; d];
                let z = match act_dtype {
                    DType::Bf16 => ctx.from_host_f32_as_bf16(&zeros, [d])?,
                    DType::F32 => ctx.from_host_f32(&zeros, [d])?,
                    other => {
                        let tmp = ctx.from_host_f32(&zeros, [d])?;
                        nn::to_dtype(ctx, &tmp, other)?
                    }
                };
                let mut p = ctx.alloc_persistent([d], act_dtype)?;
                nn::copy_into(ctx, &z, &mut p)?;
                p
            };

            let img_indicator = self
                .transformer
                .precompute_output_image_indicator(ctx, act_dtype)?;
            let step_adaln_input = ctx.alloc_persistent([1, adaln_dim], act_dtype)?;

            let positions =
                ideogram46_sequence_position_ids(cond.num_text_tokens, &ref_grids, grid_h, grid_w);
            let rope_scratch = build_ideogram46_mrope(ctx, &self.transformer.config, &positions)?;
            let rope = persist_rope(ctx, &rope_scratch)?;

            let latents_f32 = ctx.alloc_persistent([1, num_img, in_ch], DType::F32)?;
            let v_pred_bf16 = ctx.alloc_persistent([1, num_img, in_ch], act_dtype)?;
            let cond_placeholder = Ideogram46PrecomputedCond {
                cond_tokens: ctx
                    .alloc_persistent([1, cond.num_text_tokens + num_ref, d], act_dtype)?,
                num_text_tokens: cond.num_text_tokens,
                num_ref_tokens: num_ref,
            };

            let captured_scratch_capacity = ctx.scratch().capacity_bytes();
            let graph = StepGraph::with_slot_namespace(graphs_active, ns);

            self.warm_states.push(Ideogram46WarmGraphState {
                graph,
                geometry: target_geom,
                captured_scratch_capacity,
                latents_f32,
                v_pred_bf16,
                zero_shift,
                img_indicator,
                step_adaln_input,
                cached_timesteps_bits: Vec::new(),
                cached_adaln_all: None,
                cond_fingerprint: None,
                rope,
                cond: cond_placeholder,
            });
        }

        let step_ctx = self
            .step_ctx
            .as_mut()
            .expect("Ideogram46 step_ctx initialized");
        let ws = self
            .warm_states
            .last_mut()
            .expect("Ideogram46WarmGraphState initialized");

        // Stage initial latents once, and precompute `[text | ref]` conditioning & batched timestep
        // AdaLN embeddings ONLY when their inputs changed (zero 245M `llm_cond_proj` or
        // `t_embedding` H2D overhead on warm seed-sweep / repeated-prompt runs!).
        step_ctx.begin_step();
        let init_t = step_ctx.from_host_f32(&initial_latents_f32, [1, num_img, in_ch])?;
        nn::copy_into(step_ctx, &init_t, &mut ws.latents_f32)?;

        let cond_fp = ideogram46_cond_fingerprint(cond);
        if ws.cond_fingerprint != Some(cond_fp) {
            let llm_t = {
                let raw = step_ctx.from_host_bf16(
                    &cond.llm_features_bf16,
                    [1, cond.num_text_tokens, cond.llm_features_dim],
                )?;
                if act_dtype == DType::Bf16 {
                    raw
                } else {
                    nn::to_dtype(step_ctx, &raw, act_dtype)?
                }
            };
            let ref_t = if num_ref > 0 {
                let ref_ch = self.transformer.config.ref_in_channels;
                let mut cat_bf16 = Vec::with_capacity(num_ref * ref_ch * 2);
                for r in &cond.reference_latents {
                    cat_bf16.extend_from_slice(&r.tokens_bf16);
                }
                let raw = step_ctx.from_host_bf16(&cat_bf16, [1, num_ref, ref_ch])?;
                Some(if act_dtype == DType::Bf16 {
                    raw
                } else {
                    nn::to_dtype(step_ctx, &raw, act_dtype)?
                })
            } else {
                None
            };

            let (fresh_cond, _, _) = self.transformer.precompute_conditioning_scratch(
                step_ctx,
                &llm_t,
                ref_t.as_ref(),
                &ws.zero_shift,
            )?;
            nn::copy_into(step_ctx, &fresh_cond, &mut ws.cond.cond_tokens)?;
            ws.cond_fingerprint = Some(cond_fp);
        }

        let step_timesteps = &timesteps[..steps];
        let step_t_bits: Vec<u32> = step_timesteps.iter().map(|t| t.to_bits()).collect();
        if ws.cached_adaln_all.is_none() || ws.cached_timesteps_bits != step_t_bits {
            let adaln_all =
                self.transformer
                    .precompute_adaln_inputs(step_ctx, step_timesteps, act_dtype)?;
            ws.cached_adaln_all = Some(adaln_all);
            ws.cached_timesteps_bits = step_t_bits;
        }
        let adaln_all = ws
            .cached_adaln_all
            .as_ref()
            .expect("Ideogram46 precomputed adaln_all present")
            .clone();
        let post_prep_cap = step_ctx.scratch().capacity_bytes();
        if post_prep_cap != ws.captured_scratch_capacity {
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            ws.graph.invalidate_all();
            ws.captured_scratch_capacity = post_prep_cap;
        }

        let mut steps_executed = 0usize;
        let mut cancelled = false;

        let _plan_guard = self.engine.denoise_plan_guard();
        for step_idx in 0..steps {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let t_val = timesteps[step_idx];
            let s_val = timesteps[step_idx + 1];
            let delta = s_val - t_val;

            step_ctx.begin_step();
            let x_step = if act_dtype == DType::F32 {
                ws.latents_f32.clone()
            } else {
                nn::to_dtype(step_ctx, &ws.latents_f32, act_dtype)?
            };
            let step_adaln_slice = adaln_all.narrow(0, step_idx, 1)?;
            nn::copy_into(step_ctx, &step_adaln_slice, &mut ws.step_adaln_input)?;

            let graph_opt = if self.graphs_enabled && self.engine.is_cuda() {
                Some(&mut ws.graph)
            } else {
                None
            };
            self.transformer.forward_with_precomputed_adaln_into(
                step_ctx,
                &x_step,
                &ws.cond,
                &ws.step_adaln_input,
                &ws.img_indicator,
                &ws.rope,
                &ws.zero_shift,
                step_idx,
                steps,
                graph_opt,
                &mut ws.v_pred_bf16,
            )?;

            if step_ctx.scratch().capacity_bytes() != ws.captured_scratch_capacity {
                ws.captured_scratch_capacity = step_ctx.scratch().capacity_bytes();
                ws.graph.invalidate_all();
            }

            ideogram46_gpu_euler_step_f32(step_ctx, &mut ws.latents_f32, &ws.v_pred_bf16, delta)?;
            steps_executed += 1;
            on_step(step_idx + 1, steps);
        }

        self.last_graph_stats = ws.graph.stats();
        let final_latents_f32 = step_ctx.to_host_f32(&ws.latents_f32)?;

        Ok(Ideogram46DenoiseOutput {
            latents_f32: final_latents_f32,
            grid_h,
            grid_w,
            steps_executed,
            cancelled,
        })
    }

    /// Decode denoised FP32 Ideogram 4.6 tokens (`(ph, pw, C)` order) through the shared `Flux2Vae`
    /// into verified interleaved RGB8 pixels.
    pub fn decode_latents_to_rgb8(
        &self,
        latents_f32: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<DecodedFlux2Image> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Ideogram46Pipeline::decode_latents_to_rgb8 requires a loaded Flux2Vae".into(),
            )
        })?;
        let flux2_bf16 =
            ideogram46_tokens_to_flux2_bf16(latents_f32, grid_h, grid_w, &self.vae_bn_stats)?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let _lease_guard = vae_engine.idle_run_lease_guard();
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let vae_scratch = if vae_engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), vae_scratch)?);
        }
        let ctx = guard.as_ref().expect("Ideogram46 vae_ctx initialized");
        ctx.begin_step();
        vae.decode_tokens_to_rgb8(
            ctx,
            &flux2_bf16,
            grid_h as u32,
            grid_w as u32,
            self.tile_config,
        )
    }

    /// Run [`Self::generate_rgba8`] and encode the final image as PNG.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_rgb8<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        first_reference: Option<&RgbImage>,
        snapback_mask: Option<(&[u8], usize, usize)>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Ideogram46GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let mut out = self.generate_rgba8(
            params,
            cond,
            initial_latents_f32,
            first_reference,
            snapback_mask,
            on_step,
            is_cancelled,
        )?;
        if !out.cancelled {
            out.png_bytes =
                encode_png_rgba_auto(&out.image.rgba8, out.image.width, out.image.height)
                    .map_err(|e| Error::Kernel(e.to_string()))?;
        }
        Ok(out)
    }

    /// Denoise, decode and apply optional pixel-space snapback without encoding a container.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_rgba8<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        first_reference: Option<&RgbImage>,
        snapback_mask: Option<(&[u8], usize, usize)>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Ideogram46GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let denoise_out = self.denoise(params, cond, initial_latents_f32, on_step, is_cancelled)?;
        if denoise_out.cancelled {
            return Ok(Ideogram46GenerateOutput {
                image: DecodedFlux2Image {
                    rgba8: Vec::new(),
                    width: 0,
                    height: 0,
                    stats: strassen_media::image::PixelIntegrityStats {
                        width: 0,
                        height: 0,
                        elements: 0,
                        non_finite: 0,
                        min: 0.0,
                        max: 0.0,
                        mean: 0.0,
                        std: 0.0,
                    },
                },
                png_bytes: Vec::new(),
                steps_executed: denoise_out.steps_executed,
                cancelled: true,
            });
        }

        let mut decoded = self.decode_latents_to_rgb8(
            &denoise_out.latents_f32,
            denoise_out.grid_h,
            denoise_out.grid_w,
        )?;

        if params.snapback
            && let Some(ref0) = first_reference
            && decoded.width as usize == ref0.width
            && decoded.height as usize == ref0.height
        {
            let out_rgb = RgbImage {
                width: decoded.width as usize,
                height: decoded.height as usize,
                data: decoded.to_rgb8(),
            };
            let snapped = diff_snapback(&out_rgb, ref0, snapback_mask, None, params.snapback_params)?;
            for (dst, src) in decoded
                .rgba8
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(snapped.data.as_chunks::<3>().0)
            {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
            }
        }

        Ok(Ideogram46GenerateOutput {
            image: decoded,
            png_bytes: Vec::new(),
            steps_executed: denoise_out.steps_executed,
            cancelled: false,
        })
    }
}
