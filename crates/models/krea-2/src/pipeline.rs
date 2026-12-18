//! Krea 2 denoising pipeline (`Krea2Pipeline`), `Krea2ShiftSchedule` (`generate` 52 steps /
//! guidance 3.5, `generate_turbo` 8 steps / guidance 0.0), Krea CFG (`krea_cfg_combine`),
//! 2×2 latent patch packing/unpacking, and shared 194-tensor `AutoencoderKLQwenImage` VAE hookup.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::graph::{GraphStats, StepGraph};
use strassen::nn::{self, RopeTable};
use strassen::scheduler::Krea2ShiftSchedule;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::{Error, Result};
use strassen_components::rope::{persist_rope, persist_tensor};
use strassen_components::vae::qwen_image::{
    DecodedImage, QwenImage21Vae, QwenImage21VaeConfig, RowStripConfig, denormalize_latents_nchw,
    postprocess_decoded_tensor,
};

use crate::config::{
    KREA2_MAX_GUIDANCE, KREA2_PIXEL_STRIDE, KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS,
    KREA2_TURBO_DEFAULT_GUIDANCE, KREA2_TURBO_DEFAULT_STEPS,
};
use crate::model::{
    Krea2ControlMode, Krea2ForwardConditioning, Krea2Transformer2DModel,
    build_krea2_rope_with_specs,
};

/// Shared 194-tensor RGB 8× `AutoencoderKLQwenImage` VAE type reused from `qwen-image-2`.
pub type Krea2Vae = QwenImage21Vae;

/// Canonical 194-tensor lone-frame RGB `AutoencoderKLQwenImage` VAE configuration for Krea 2.
pub fn krea2_vae_config() -> QwenImage21VaeConfig {
    QwenImage21VaeConfig::qwen_image_rgb()
}

/// Pack `[B, C, H_lat, W_lat]` NCHW VAE latents into Krea 2 DiT patch tokens
/// `[B, (H_lat / p) * (W_lat / p), C * p * p]` (`p = 2` -> `16` ch to `64` ch).
///
/// Exact inverse of [`unpack_krea2_latents`], matching `packages/krea-2/krea_2/model.py` and
/// Diffusers `Krea2Pipeline._pack_latents` via GPU-native 6D view + permute + strided copy.
pub fn pack_krea2_latents(ctx: &StepCtx, z_nchw: &Tensor, patch_size: usize) -> Result<Tensor> {
    z_nchw.validate_live()?;
    if z_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "pack_krea2_latents expects 4D [B, C, H_lat, W_lat], got {:?}",
            z_nchw.shape()
        )));
    }
    if patch_size == 0 {
        return Err(Error::Config("pack_krea2_latents patch_size must be >= 1".into()));
    }
    let (b, c, h_lat, w_lat) = (z_nchw.dim(0)?, z_nchw.dim(1)?, z_nchw.dim(2)?, z_nchw.dim(3)?);
    if b == 0 || c == 0 {
        return Err(Error::Config(format!(
            "pack_krea2_latents requires positive batch ({b}) and channels ({c})"
        )));
    }
    if h_lat == 0 || w_lat == 0 || !h_lat.is_multiple_of(patch_size) || !w_lat.is_multiple_of(patch_size) {
        return Err(Error::Config(format!(
            "pack_krea2_latents spatial dims ({h_lat}, {w_lat}) must be non-zero multiples of patch_size {patch_size}"
        )));
    }
    let rows = h_lat / patch_size;
    let cols = w_lat / patch_size;
    let packed_c = c
        .checked_mul(patch_size)
        .and_then(|v| v.checked_mul(patch_size))
        .ok_or_else(|| Error::Config("pack_krea2_latents channel count overflow".into()))?;

    ctx.scoped_out([b, rows * cols, packed_c], z_nchw.dtype(), |s, out| {
        let z_c = nn::contiguous(s, z_nchw)?;
        let reshaped = z_c.view([b, c, rows, patch_size, cols, patch_size])?;
        let permuted = reshaped.permute(&[0, 2, 4, 1, 3, 5])?;
        let mut out_6d = out.view([b, rows, cols, c, patch_size, patch_size])?;
        nn::copy_into(s, &permuted, &mut out_6d)
    })
}

/// Unpack Krea 2 DiT patch tokens `[B, grid_h * grid_w, C * p * p]` into NCHW VAE latents
/// `[B, C, grid_h * p, grid_w * p]` (`p = 2` -> `64` ch to `16` ch).
///
/// Matches `packages/krea-2/krea_2/model.py::unpack` and Diffusers `Krea2Pipeline._unpack_latents`
/// via GPU-native 6D view + permute + strided copy.
pub fn unpack_krea2_latents(
    ctx: &StepCtx,
    packed: &Tensor,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
) -> Result<Tensor> {
    packed.validate_live()?;
    if packed.ndim() != 3 {
        return Err(Error::Config(format!(
            "unpack_krea2_latents expects 3D [B, S, C_packed], got {:?}",
            packed.shape()
        )));
    }
    if patch_size == 0 || grid_h == 0 || grid_w == 0 {
        return Err(Error::Config(format!(
            "unpack_krea2_latents requires positive grid_h ({grid_h}), grid_w ({grid_w}), and patch_size ({patch_size})"
        )));
    }
    let (b, seq, packed_c) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    if b == 0 {
        return Err(Error::Config(
            "unpack_krea2_latents requires positive batch size".into(),
        ));
    }
    let expected_seq = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| Error::Config("unpack_krea2_latents grid_h * grid_w overflow".into()))?;
    if seq != expected_seq {
        return Err(Error::Config(format!(
            "unpack_krea2_latents seq_len {seq} != grid_h ({grid_h}) * grid_w ({grid_w}) = {expected_seq}"
        )));
    }
    let p2 = patch_size
        .checked_mul(patch_size)
        .ok_or_else(|| Error::Config("unpack_krea2_latents patch_size^2 overflow".into()))?;
    if packed_c == 0 || !packed_c.is_multiple_of(p2) {
        return Err(Error::Config(format!(
            "unpack_krea2_latents channels {packed_c} must be a positive multiple of patch_size^2 ({p2})"
        )));
    }
    let c = packed_c / p2;
    let h_lat = grid_h * patch_size;
    let w_lat = grid_w * patch_size;

    ctx.scoped_out([b, c, h_lat, w_lat], packed.dtype(), |s, out| {
        let p_c = nn::contiguous(s, packed)?;
        let reshaped = p_c.view([b, grid_h, grid_w, c, patch_size, patch_size])?;
        let permuted = reshaped.permute(&[0, 3, 1, 4, 2, 5])?;
        let mut out_6d = out.view([b, c, grid_h, patch_size, grid_w, patch_size])?;
        nn::copy_into(s, &permuted, &mut out_6d)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

/// Krea 2 classifier-free guidance velocity combine (`packages/krea-2/krea_2/model.py::Krea2.denoise`):
/// `v_cond + guidance * (v_cond - v_uncond)` (identity `v_cond` when `guidance == 0.0`).
pub fn krea_cfg_combine(v_cond: &[f32], v_uncond: &[f32], guidance: f32, out: &mut [f32]) {
    assert_eq!(v_cond.len(), v_uncond.len());
    assert_eq!(v_cond.len(), out.len());
    for i in 0..out.len() {
        out[i] = v_cond[i] + guidance * (v_cond[i] - v_uncond[i]);
    }
}

/// Apply Krea 2 classifier-free guidance velocity combine:
/// `pred = v_cond + guidance * (v_cond - v_uncond)`.
///
/// - When `guidance == 0.0`, returns a contiguous copy of `v_cond`.
/// - On CUDA, dispatches GPU-native `nn::cfg_blend(ctx, v_uncond, v_cond, 1.0 + guidance)`
///   (algebraically identical: `v_uncond + (1 + g) * (v_cond - v_uncond) = v_cond + g * (v_cond - v_uncond)`).
/// - On CPU, executes `strassen::v1::scheduler::krea_cfg_combine` directly in FP32.
pub fn krea_cfg_combine_tensor(
    ctx: &StepCtx,
    v_cond: &Tensor,
    v_uncond: &Tensor,
    guidance: f32,
) -> Result<Tensor> {
    v_cond.validate_live()?;
    v_uncond.validate_live()?;
    if !guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&guidance) {
        return Err(Error::Config(format!(
            "Krea 2 guidance must be finite and in [0.0, {KREA2_MAX_GUIDANCE}], got {guidance}"
        )));
    }
    if v_cond.shape() != v_uncond.shape() || v_cond.dtype() != v_uncond.dtype() {
        return Err(Error::Config(format!(
            "krea_cfg_combine_tensor mismatch: v_cond={:?} ({}), v_uncond={:?} ({})",
            v_cond.shape(),
            v_cond.dtype(),
            v_uncond.shape(),
            v_uncond.dtype()
        )));
    }
    if guidance == 0.0 {
        return nn::contiguous(ctx, v_cond);
    }

    if ctx.engine().is_cuda() {
        return nn::cfg_blend(ctx, v_uncond, v_cond, 1.0 + guidance);
    }

    let c_vals = v_cond.to_host_f32(ctx)?;
    let u_vals = v_uncond.to_host_f32(ctx)?;
    let mut combined = vec![0.0f32; c_vals.len()];
    krea_cfg_combine(&c_vals, &u_vals, guidance, &mut combined);
    match v_cond.dtype() {
        DType::Bf16 => ctx.from_host_f32_as_bf16(&combined, v_cond.dim_vec()),
        DType::F32 => ctx.from_host_f32(&combined, v_cond.dim_vec()),
        other => Err(Error::Config(format!(
            "krea_cfg_combine_tensor requires BF16 or F32, got {other}"
        ))),
    }
}

/// Generation regime and sampling parameters for [`Krea2Pipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Krea2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Krea CFG scale (`pred = v_cond + guidance * (v_cond - v_uncond)`). `0.0` disables negative branch.
    pub guidance: f32,
    /// `false` for Raw (resolution-shifted `mu`), `true` for Turbo (`mu = 1.15`).
    pub distilled: bool,
}

impl Krea2GenerateParams {
    /// Krea 2 Raw defaults (`generate`: 52 steps, guidance 3.5, resolution-shifted schedule).
    pub fn raw(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            steps: KREA2_RAW_DEFAULT_STEPS,
            guidance: KREA2_RAW_DEFAULT_GUIDANCE,
            distilled: false,
        }
    }

    /// Krea 2 Turbo defaults (`generate_turbo`: 8 steps, guidance 0.0, fixed `mu = 1.15`).
    pub fn turbo(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            steps: KREA2_TURBO_DEFAULT_STEPS,
            guidance: KREA2_TURBO_DEFAULT_GUIDANCE,
            distilled: true,
        }
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = guidance;
        self
    }

    /// Validate canvas geometry, step count, and Krea CFG guidance scale.
    pub fn validate(&self, pixel_stride: u32) -> Result<()> {
        if pixel_stride == 0 {
            return Err(Error::Config("pixel_stride must be > 0".into()));
        }
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(pixel_stride)
            || !self.height.is_multiple_of(pixel_stride)
        {
            return Err(Error::Config(format!(
                "Krea 2 canvas ({}x{}) must be non-zero multiples of {pixel_stride}",
                self.width, self.height
            )));
        }
        if self.steps == 0 {
            return Err(Error::Config("Krea 2 steps must be >= 1".into()));
        }
        if !self.guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&self.guidance) {
            return Err(Error::Config(format!(
                "Krea 2 guidance ({}) must be finite and in [0.0, {KREA2_MAX_GUIDANCE}]",
                self.guidance
            )));
        }
        Ok(())
    }

    /// Compute `(grid_h, grid_w)` in DiT patch tokens for `pixel_stride`.
    #[inline]
    pub fn patch_grid(&self, pixel_stride: u32) -> (usize, usize) {
        (
            (self.height / pixel_stride) as usize,
            (self.width / pixel_stride) as usize,
        )
    }

    /// Build the exact [`Krea2ShiftSchedule`] sigma schedule (`steps + 1` entries from `1.0` to `0.0`).
    pub fn schedule(&self, pixel_stride: u32) -> Result<Vec<f64>> {
        self.validate(pixel_stride)?;
        let (gh, gw) = self.patch_grid(pixel_stride);
        let sched = if self.distilled {
            Krea2ShiftSchedule::turbo()
        } else {
            Krea2ShiftSchedule::raw(gh * gw)
        };
        Ok(sched.sigmas(self.steps))
    }
}

/// Output of [`Krea2Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Krea2DenoiseOutput {
    /// Final denoised packed latents `[B, grid_h * grid_w, out_channels]`.
    pub latents: Tensor,
    /// Executed sigma schedule (`steps + 1` entries).
    pub sigmas: Vec<f64>,
    /// Per-call `StepGraph` statistics after the denoising run (covers both CFG branches when active).
    pub graph_stats: GraphStats,
}

/// End-to-end output of [`Krea2Pipeline::generate`] (latents + optional decoded image).
#[derive(Debug, Clone)]
pub struct Krea2GenerateOutput {
    pub denoise: Krea2DenoiseOutput,
    /// Decoded RGB8 image when a 194-tensor `AutoencoderKLQwenImage` VAE is attached.
    pub image: Option<DecodedImage>,
}

/// Geometry key determining whether cached persistent staging buffers and captured
/// `StepGraph` instances in [`Krea2Pipeline`] can be reused verbatim across calls.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Krea2CachedGeometry {
    arena_id: u64,
    batch: usize,
    grid_h: usize,
    grid_w: usize,
    pos_text_len: usize,
    neg_text_len: usize,
    dtype: DType,
    mode: Krea2ControlMode,
    ref_grid_shapes: Vec<(usize, usize)>,
    ref_specs_key: Vec<(usize, usize, u32, u32, u32, bool, u32)>,
    isolate_after_refs: bool,
    after_refs_zero_timestep: bool,
    channel_control_shape: Option<Vec<usize>>,
    row_bias_shape: Option<Vec<usize>>,
    neg_row_bias_shape: Option<Vec<usize>>,
    geom_hash: u64,
}

/// Fixed-VA persistent staging buffers + captured [`StepGraph`] cached across warm `denoise()`
/// calls on [`Krea2Pipeline`].
///
/// Field declaration order is safety-critical: `step_graph` MUST drop FIRST so
/// `cuGraphExecDestroy` always runs before freeing any persistent buffer VAs baked into the graph.
struct Krea2WarmGraphState {
    step_graph: StepGraph,
    geometry: Krea2CachedGeometry,
    captured_scratch_capacity: usize,
    latents: Tensor,
    fused_pos: Tensor,
    fused_neg: Option<Tensor>,
    rope_pos: RopeTable,
    rope_neg: Option<RopeTable>,
    channel_control: Option<Tensor>,
    ref_latents: Option<Tensor>,
    row_bias: Option<Tensor>,
    neg_row_bias: Option<Tensor>,
    v_cond_buf: Tensor,
    v_uncond_buf: Option<Tensor>,
}

/// Maximum number of distinct geometry states (`StepGraph` + fixed-VA staging buffers) retained
/// in [`Krea2Pipeline`]'s LRU warm graph cache.
pub const KREA2_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// End-to-end Krea 2 inference pipeline combining [`Krea2Transformer2DModel`], warm cross-request
/// single-pass [`StepGraph`] LRU caching (running both CFG branches per streamed block),
/// `Krea2ShiftSchedule`, Krea CFG, and optional shared 194-tensor [`AutoencoderKLQwenImage`](Krea2Vae).
pub struct Krea2Pipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to `KREA2_WARM_GRAPH_LRU_CAPACITY`
    /// fixed-VA staging + `StepGraph` states. Dropped FIRST so cached `StepGraph`s destroy
    /// `CUgraphExec` before transformer/VAE teardown.
    graph_cache: Vec<Krea2WarmGraphState>,
    pub transformer: Krea2Transformer2DModel,
    pub vae: Option<Krea2Vae>,
    last_graph_stats: GraphStats,
    graphs_enabled: bool,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
}

impl Krea2Pipeline {
    /// Create a new Krea 2 pipeline with optional attached 194-tensor `AutoencoderKLQwenImage`.
    ///
    /// `StepGraph` capture/replay is enabled by default on CUDA (and automatically runs eagerly
    /// on CPU so CPU execution never skips blocks on Step 2+); toggle via [`Self::with_graphs_enabled`].
    pub fn new(transformer: Krea2Transformer2DModel, vae: Option<Krea2Vae>) -> Self {
        Self {
            graph_cache: Vec::new(),
            transformer,
            vae,
            last_graph_stats: GraphStats::default(),
            graphs_enabled: true,
            graph_cache_hits: 0,
            graph_cache_misses: 0,
        }
    }

    /// Enable or disable per-block [`StepGraph`] capture/replay on CUDA.
    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        if self.graphs_enabled != enabled {
            self.clear_graph_cache();
            self.graphs_enabled = enabled;
        }
        self
    }

    /// Drop any cached warm `StepGraph` + persistent staging buffers cleanly.
    pub fn clear_graph_cache(&mut self) {
        for st in &mut self.graph_cache {
            st.step_graph.invalidate_all();
        }
        self.graph_cache.clear();
    }

    /// Number of warm graph-cache hits across [`Self::denoise`] calls.
    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    /// Number of warm graph-cache misses / geometry rebuilds across [`Self::denoise`] calls.
    pub fn graph_cache_misses(&self) -> u64 {
        self.graph_cache_misses
    }

    /// Whether any warm [`StepGraph`] + persistent buffer set is currently cached on this pipeline.
    pub fn has_cached_graph(&self) -> bool {
        !self.graph_cache.is_empty()
    }

    /// Number of warm geometry states currently resident in the LRU graph cache.
    pub fn cached_graph_count(&self) -> usize {
        self.graph_cache.len()
    }

    /// Allocate the smallest unused `StepGraph` slot namespace in `0..KREA2_WARM_GRAPH_LRU_CAPACITY`.
    fn next_free_slot_namespace(&self) -> u16 {
        for ns in 0..(KREA2_WARM_GRAPH_LRU_CAPACITY as u16) {
            if !self
                .graph_cache
                .iter()
                .any(|w| w.step_graph.slot_namespace() == ns)
            {
                return ns;
            }
        }
        0
    }

    /// Pixel-to-DiT-token stride (`vae_scale_factor * patch_size`, `16` canonically).
    pub fn pixel_stride(&self) -> u32 {
        let vae_scale = self
            .vae
            .as_ref()
            .map_or(KREA2_PIXEL_STRIDE / (self.transformer.config.patch_size.max(1) as u32), |v| {
                v.config.spatial_scale_factor()
            });
        vae_scale * (self.transformer.config.patch_size.max(1) as u32)
    }

    /// [`StepGraph`] statistics from the most recent [`Self::denoise`] call.
    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    /// Build Krea 2's sigma schedule for `params`.
    pub fn schedule(&self, params: &Krea2GenerateParams) -> Result<Vec<f64>> {
        params.schedule(self.pixel_stride())
    }

    /// Run a single Krea 2 denoising step (positive + optional negative CFG branch inside a single
    /// block-streaming pass via [`Krea2Transformer2DModel::forward_cfg_with_fused_text_into`] +
    /// [`krea_cfg_combine_tensor`]) and update `latents` in-place via Euler integration:
    /// `latents += (sigma_next - sigma) * v_pred`.
    ///
    /// `step_graph` is only engaged when `self.graphs_enabled && ctx.engine().is_cuda()`, preventing
    /// silent CPU block-skipping on Step 2+.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        latents: &mut Tensor,
        fused_pos: &Tensor,
        fused_neg: Option<&Tensor>,
        rope_pos: &strassen::nn::RopeTable,
        rope_neg: Option<&strassen::nn::RopeTable>,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        cond: &Krea2ForwardConditioning<'_>,
        step_graph: Option<&mut StepGraph>,
        v_cond_buf: &mut Tensor,
        mut v_uncond_buf: Option<&mut Tensor>,
    ) -> Result<()> {
        if !guidance.is_finite() || !(0.0..=KREA2_MAX_GUIDANCE).contains(&guidance) {
            return Err(Error::Config(format!(
                "Krea 2 guidance ({guidance}) must be finite and in [0.0, {KREA2_MAX_GUIDANCE}]"
            )));
        }
        let batch = latents.dim(0)?;
        let timesteps = vec![sigma as f32; batch];
        let use_cfg = guidance > 0.0;
        if use_cfg && fused_neg.is_none() {
            return Err(Error::Config(
                "Krea 2 CFG (guidance > 0) requires negative prompt embeddings".into(),
            ));
        }
        if use_cfg && v_uncond_buf.is_none() {
            return Err(Error::Config(
                "Krea 2 CFG requires a persistent v_uncond output buffer".into(),
            ));
        }

        let active_graph = if self.graphs_enabled && ctx.engine().is_cuda() {
            step_graph
        } else {
            None
        };

        ctx.begin_step();
        self.transformer.forward_cfg_with_fused_text_into(
            ctx,
            latents,
            fused_pos,
            if use_cfg { fused_neg } else { None },
            &timesteps,
            rope_pos,
            if use_cfg { rope_neg } else { None },
            cond,
            active_graph,
            v_cond_buf,
            if use_cfg {
                v_uncond_buf.as_deref_mut()
            } else {
                None
            },
        )?;

        let dt = (sigma_next - sigma) as f32;
        if use_cfg {
            let neg_buf = v_uncond_buf.as_deref().expect("validated v_uncond_buf");
            ctx.scope(|s| {
                let pred = krea_cfg_combine_tensor(s, v_cond_buf, neg_buf, guidance)?;
                nn::euler_step_in_place(s, latents, &pred, dt)
            })
        } else {
            nn::euler_step_in_place(ctx, latents, v_cond_buf, dt)
        }
    }

    /// Execute the full Krea 2 multi-step denoising loop:
    /// 1. Pre-fuses positive (and optional negative) tapped text states once before the loop.
    /// 2. Pre-builds 3D interleaved RoPE tables and persists all step-invariant conditioning
    ///    tensors (`channel_control`, `ref_latents`, `row_bias`, `neg_row_bias`) so
    ///    `ctx.begin_step()` never invalidates scratch-backed inputs.
    /// 3. Runs `params.steps` Euler steps over `Krea2ShiftSchedule` with Krea CFG and a fresh
    ///    per-call [`StepGraph`] (scoped strictly to this call's persistent buffers, active on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        ctx: &mut StepCtx,
        initial_latents: &Tensor,
        positive_text: &Tensor,
        negative_text: Option<&Tensor>,
        params: &Krea2GenerateParams,
        cond: &Krea2ForwardConditioning<'_>,
        mut on_step: impl FnMut(usize, usize, f64),
    ) -> Result<Krea2DenoiseOutput> {
        let stride = self.pixel_stride();
        let sigmas = params.schedule(stride)?;
        let (grid_h, grid_w) = params.patch_grid(stride);
        let expected_img_seq = grid_h * grid_w;
        if initial_latents.ndim() != 3 || initial_latents.dim(1)? != expected_img_seq {
            return Err(Error::Config(format!(
                "Krea2Pipeline::denoise latents shape {:?} does not match {}x{} patch grid ({expected_img_seq} tokens)",
                initial_latents.shape(),
                grid_h,
                grid_w
            )));
        }
        let use_cfg = params.guidance > 0.0;
        if use_cfg && negative_text.is_none() {
            return Err(Error::Config(
                "Krea2Pipeline::denoise with guidance > 0 requires negative_text embeddings".into(),
            ));
        }

        let batch = initial_latents.dim(0)?;
        let lat_c = initial_latents.dim(2)?;
        let dtype = initial_latents.dtype();
        let out_c = self.transformer.config.out_channels;
        let pos_text_len = positive_text.dim(1)?;
        let neg_text_len = if use_cfg {
            negative_text.expect("validated negative_text").dim(1)?
        } else {
            0
        };
        let eff_in_channels = match cond.channel_control {
            Some(ctrl) => lat_c
                .checked_add(ctrl.dim(2)?)
                .ok_or_else(|| Error::Config("channel_control channel sum overflow".into()))?,
            None => lat_c,
        };
        let ref_seq_len = match cond.ref_latents {
            Some(rl) => rl.dim(1)?,
            None => 0,
        };
        let effective_neg_row_bias = if use_cfg {
            match (cond.neg_row_bias, cond.row_bias) {
                (Some(nb), _) => Some(nb),
                (None, Some(pb)) if neg_text_len == pos_text_len => Some(pb),
                _ => None,
            }
        } else {
            None
        };
        let geom_hash = self.transformer.compute_geometry_hash(
            ctx,
            batch,
            pos_text_len,
            neg_text_len,
            expected_img_seq,
            ref_seq_len,
            eff_in_channels,
            cond,
            effective_neg_row_bias,
        );

        let resolved_specs = cond.resolved_ref_specs();
        let target_geom = Krea2CachedGeometry {
            arena_id: ctx.scratch().arena_id(),
            batch,
            grid_h,
            grid_w,
            pos_text_len,
            neg_text_len,
            dtype,
            mode: cond.mode,
            ref_grid_shapes: cond.ref_grid_shapes.clone(),
            ref_specs_key: resolved_specs.iter().map(|s| s.cache_key()).collect(),
            isolate_after_refs: cond.isolate_after_refs,
            after_refs_zero_timestep: cond.after_refs_zero_timestep,
            channel_control_shape: cond.channel_control.map(|t| t.shape().to_vec()),
            row_bias_shape: cond.row_bias.map(|t| t.shape().to_vec()),
            neg_row_bias_shape: cond.neg_row_bias.map(|t| t.shape().to_vec()),
            geom_hash,
        };

        // Pre-fuse positive (and optional negative) tapped text states once before stepping.
        let fused_pos_tmp = self
            .transformer
            .fuse_text(ctx, positive_text, cond.text_row_bias)?;
        let fused_neg_tmp = if use_cfg {
            let neg_in = negative_text.expect("validated negative_text");
            let neg_text_bias = match (cond.neg_text_row_bias, cond.text_row_bias) {
                (Some(nb), _) => Some(nb),
                (None, Some(pb)) if neg_text_len == pos_text_len => Some(pb),
                (None, Some(_)) => {
                    return Err(Error::Config(format!(
                        "Krea2Pipeline::denoise CFG with text_row_bias and mismatched text lengths (pos={pos_text_len}, neg={neg_text_len}) requires explicit cond.neg_text_row_bias"
                    )));
                }
                (None, None) => None,
            };
            Some(self.transformer.fuse_text(ctx, neg_in, neg_text_bias)?)
        } else {
            None
        };

        let graphs_active = self.graphs_enabled && ctx.engine().is_cuda();
        let hit_pos = self.graph_cache.iter().position(|c| c.geometry == target_geom);
        let hit_entry = if let Some(pos) = hit_pos {
            let is_valid = ctx.scratch().capacity_bytes()
                == self.graph_cache[pos].captured_scratch_capacity
                && self.graph_cache[pos].step_graph.is_enabled() == graphs_active;
            if is_valid {
                Some(self.graph_cache.remove(pos))
            } else {
                if ctx.engine().is_cuda() {
                    ctx.engine().sync_compute()?;
                }
                let mut stale = self.graph_cache.remove(pos);
                stale.step_graph.invalidate_all();
                drop(stale);
                None
            }
        } else {
            None
        };
        let mut cache = if let Some(mut c) = hit_entry {
            // Warm cache HIT: reuse fixed-VA persistent staging buffers + captured StepGraph!
            // RoPE tables are identical for matching `(grid_h, grid_w, text_len, ref_grid_shapes)`.
            nn::copy_into(ctx, initial_latents, &mut c.latents)?;
            nn::copy_into(ctx, &fused_pos_tmp, &mut c.fused_pos)?;
            if let (Some(src_n), Some(dst_n)) = (fused_neg_tmp.as_ref(), c.fused_neg.as_mut()) {
                nn::copy_into(ctx, src_n, dst_n)?;
            }
            if let (Some(src), Some(dst)) = (cond.channel_control, c.channel_control.as_mut()) {
                nn::copy_into(ctx, src, dst)?;
            }
            if let (Some(src), Some(dst)) = (cond.ref_latents, c.ref_latents.as_mut()) {
                nn::copy_into(ctx, src, dst)?;
            }
            if let (Some(src), Some(dst)) = (cond.row_bias, c.row_bias.as_mut()) {
                nn::copy_into(ctx, src, dst)?;
            }
            if let (Some(src), Some(dst)) = (cond.neg_row_bias, c.neg_row_bias.as_mut()) {
                nn::copy_into(ctx, src, dst)?;
            }
            self.graph_cache_hits += 1;
            c
        } else {
            // Warm cache MISS: evict LRU entry when full (invalidating its StepGraph BEFORE
            // dropping persistent buffers) and allocate a distinct slot namespace.
            while self.graph_cache.len() >= KREA2_WARM_GRAPH_LRU_CAPACITY {
                if ctx.engine().is_cuda() {
                    ctx.engine().sync_compute()?;
                }
                let mut evicted = self.graph_cache.remove(0);
                evicted.step_graph.invalidate_all();
                drop(evicted);
            }
            let ns = self.next_free_slot_namespace();
            let step_graph = StepGraph::with_slot_namespace(graphs_active, ns);

            let latents = persist_tensor(ctx, initial_latents)?;
            let channel_control = match cond.channel_control {
                Some(ctrl) => Some(persist_tensor(ctx, ctrl)?),
                None => None,
            };
            let ref_latents = match cond.ref_latents {
                Some(rl) => Some(persist_tensor(ctx, rl)?),
                None => None,
            };
            let row_bias = match cond.row_bias {
                Some(rb) => Some(persist_tensor(ctx, rb)?),
                None => None,
            };
            let neg_row_bias = match cond.neg_row_bias {
                Some(nrb) => Some(persist_tensor(ctx, nrb)?),
                None => None,
            };
            let fused_pos = persist_tensor(ctx, &fused_pos_tmp)?;
            let rope_pos = {
                let r_tmp = build_krea2_rope_with_specs(
                    ctx,
                    &self.transformer.config,
                    pos_text_len,
                    grid_h,
                    grid_w,
                    &resolved_specs,
                )?;
                persist_rope(ctx, &r_tmp)?
            };
            let (fused_neg, rope_neg) = if let Some(ref f_neg_tmp) = fused_neg_tmp {
                let f_neg = persist_tensor(ctx, f_neg_tmp)?;
                let r_neg_tmp = build_krea2_rope_with_specs(
                    ctx,
                    &self.transformer.config,
                    neg_text_len,
                    grid_h,
                    grid_w,
                    &resolved_specs,
                )?;
                let r_neg = persist_rope(ctx, &r_neg_tmp)?;
                (Some(f_neg), Some(r_neg))
            } else {
                (None, None)
            };
            let v_cond_buf = ctx.alloc_persistent([batch, expected_img_seq, out_c], dtype)?;
            let v_uncond_buf = if use_cfg {
                Some(ctx.alloc_persistent([batch, expected_img_seq, out_c], dtype)?)
            } else {
                None
            };

            self.graph_cache_misses += 1;
            Krea2WarmGraphState {
                step_graph,
                geometry: target_geom,
                captured_scratch_capacity: ctx.scratch().capacity_bytes(),
                latents,
                fused_pos,
                fused_neg,
                rope_pos,
                rope_neg,
                channel_control,
                ref_latents,
                row_bias,
                neg_row_bias,
                v_cond_buf,
                v_uncond_buf,
            }
        };

        let total_steps = sigmas.len().saturating_sub(1);
        let _plan_guard = ctx.engine().denoise_plan_guard();
        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_cond = Krea2ForwardConditioning {
                mode: cond.mode,
                channel_control: cache.channel_control.as_ref(),
                ref_latents: cache.ref_latents.as_ref(),
                ref_grid_shapes: cond.ref_grid_shapes.clone(),
                ref_specs: resolved_specs.clone(),
                isolate_after_refs: cond.isolate_after_refs,
                after_refs_zero_timestep: cond.after_refs_zero_timestep,
                row_bias: cache.row_bias.as_ref(),
                neg_row_bias: cache.neg_row_bias.as_ref(),
                text_row_bias: None,
                neg_text_row_bias: None,
                step_idx,
                total_steps,
            };
            self.denoise_step(
                ctx,
                &mut cache.latents,
                &cache.fused_pos,
                cache.fused_neg.as_ref(),
                &cache.rope_pos,
                cache.rope_neg.as_ref(),
                win[0],
                win[1],
                params.guidance,
                &step_cond,
                Some(&mut cache.step_graph),
                &mut cache.v_cond_buf,
                cache.v_uncond_buf.as_mut(),
            )?;
            cache.captured_scratch_capacity = ctx.scratch().capacity_bytes();
            on_step(step_idx, total_steps, win[0]);
        }

        let graph_stats = cache.step_graph.stats();
        self.last_graph_stats = graph_stats;

        // Drain the CUDA compute stream BEFORE copying/returning so all graph launches complete cleanly!
        if ctx.engine().is_cuda() {
            ctx.engine().sync_compute()?;
        }

        // Return an independent persistent copy so subsequent warm calls never overwrite caller output.
        let out_latents = persist_tensor(ctx, &cache.latents)?;
        self.graph_cache.push(cache);

        Ok(Krea2DenoiseOutput {
            latents: out_latents,
            sigmas,
            graph_stats,
        })
    }

    /// Encode `[B, 3, H, W]` RGB pixels in `[-1, 1]` through the shared 194-tensor
    /// `AutoencoderKLQwenImage` VAE and 2×2 patch-pack to `[B, (H/16)*(W/16), 64]`.
    pub fn encode_image_to_latents(&self, ctx: &StepCtx, pixels_nchw: &Tensor) -> Result<Tensor> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Config("Krea2Pipeline::encode_image_to_latents requires an attached VAE".into())
        })?;
        let patch_size = self.transformer.config.patch_size;
        let z_norm = vae.encode_nchw(ctx, pixels_nchw)?;
        pack_krea2_latents(ctx, &z_norm, patch_size)
    }

    /// Unpack 2×2 patched Krea 2 latents `[B, (H/16)*(W/16), 64]`, denormalize with the
    /// 16-channel `AutoencoderKLQwenImage` mean/std, and decode to `[B, 3, H, W]` NCHW pixels.
    pub fn decode_latents_nchw(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<Tensor> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Config("Krea2Pipeline::decode_latents_nchw requires an attached VAE".into())
        })?;
        let stride = self.pixel_stride();
        if width == 0
            || height == 0
            || !width.is_multiple_of(stride)
            || !height.is_multiple_of(stride)
        {
            return Err(Error::Config(format!(
                "Krea2Pipeline::decode_latents_nchw canvas ({width}x{height}) must be non-zero multiples of {stride}"
            )));
        }
        let grid_h = (height / stride) as usize;
        let grid_w = (width / stride) as usize;
        let patch_size = self.transformer.config.patch_size;
        let b = packed_latents.dim(0)?;
        let out_c = vae.config.out_channels;

        let vae_dtype = vae.weight_dtype();
        let target_dtype = match vae_dtype {
            DType::Bf16 | DType::F32 => vae_dtype,
            _ => packed_latents.dtype(),
        };

        ctx.scoped_out([b, out_c, height as usize, width as usize], target_dtype, |s, out| {
            let unpacked = unpack_krea2_latents(s, packed_latents, grid_h, grid_w, patch_size)?;
            let denorm = denormalize_latents_nchw(
                s,
                &unpacked,
                &vae.config.latents_mean,
                &vae.config.latents_std,
            )
            ?;
            let denorm_cast = if denorm.dtype() == target_dtype {
                denorm
            } else {
                nn::to_dtype(s, &denorm, target_dtype)?
            };
            let decoded = match strip_cfg {
                Some(cfg) => vae.decode_nchw_row_strips(s, &denorm_cast, cfg)?,
                None => vae.decode_nchw(s, &denorm_cast)?,
            };
            nn::copy_into(s, &decoded, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    /// Full decode from packed Krea 2 latents to a validated RGB8 [`DecodedImage`] via the
    /// shared 194-tensor `AutoencoderKLQwenImage` VAE.
    pub fn decode_latents_image(
        &self,
        ctx: &StepCtx,
        packed_latents: &Tensor,
        width: u32,
        height: u32,
        strip_cfg: Option<&RowStripConfig>,
    ) -> Result<DecodedImage> {
        ctx.scope(|s| {
            let decoded = self.decode_latents_nchw(s, packed_latents, width, height, strip_cfg)?;
            postprocess_decoded_tensor(s, &decoded)
        })
    }

    /// End-to-end generation: denoise packed latents and decode to [`DecodedImage`] if a VAE
    /// is attached.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        ctx: &mut StepCtx,
        initial_latents: &Tensor,
        positive_text: &Tensor,
        negative_text: Option<&Tensor>,
        params: &Krea2GenerateParams,
        cond: &Krea2ForwardConditioning<'_>,
        strip_cfg: Option<&RowStripConfig>,
        on_step: impl FnMut(usize, usize, f64),
    ) -> Result<Krea2GenerateOutput> {
        let denoise = self.denoise(
            ctx,
            initial_latents,
            positive_text,
            negative_text,
            params,
            cond,
            on_step,
        )?;
        let image = if self.vae.is_some() {
            // Reset transient denoising scratch to 0 before VAE decode (`denoise.latents` is
            // persistent and survives `begin_step()` intact).
            ctx.begin_step();
            Some(self.decode_latents_image(
                ctx,
                &denoise.latents,
                params.width,
                params.height,
                strip_cfg,
            )?)
        } else {
            None
        };
        Ok(Krea2GenerateOutput { denoise, image })
    }
}
