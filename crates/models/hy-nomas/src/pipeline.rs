//! End-to-end `HyNomasPipeline`: single-turn T2V, I2V repeated-frame reference seeding,
//! and persistent multi-turn interactive world continuation (`HyNomasSession`), with
//! 8-step distilled FlowMatch Euler (`shift = 5.0, CFG = 1.0`, FP32 accumulation),
//! post-segment noised KV write (`cache_noise_sigma = 0.206897`, `t = 206.897`),
//! authors' default `PixelUMM` 1-step DMD2 decoder + optional `DC-AE-V` decoder/I2V encoder,
//! and 24 fps H.264 MP4 muxing via `strassen-media`.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use strassen::QuantLane;
use strassen::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::StepGraph;
use strassen::nn;
use strassen::noise::Noise;
use strassen::tensor::{DType, Tensor};
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_media::mux::{Mp4StreamWriter, Mp4StreamWriterConfig};

use crate::camera::{
    CameraTrajectory, normalize_camera_extrinsics, pack_extrinsics_to_latent_frames,
};
use crate::config::{
    DecoderKind, HY_NOMAS_DEFAULT_FRAMES, HY_NOMAS_DEFAULT_HEIGHT, HY_NOMAS_DEFAULT_STEPS,
    HY_NOMAS_DEFAULT_WIDTH, HY_NOMAS_FLOW_SHIFT, HY_NOMAS_FPS, HY_NOMAS_MAX_FRAMES,
    HY_NOMAS_MAX_SIDE, HyNomasTurnMemoryRequest, estimate_hy_nomas_resident_weight_floor_bytes,
    hy_nomas_distilled_sigmas, plan_hy_nomas_kv_admission,
};
use crate::dcae_v::{DcaeVDecoder, DcaeVEncoder, DcaeVTileConfig};
use crate::dit::{HyNomasDiT, HyNomasForwardInput};
use crate::kv_cache::{HyNomasKvCache, KvCacheConfig, KvStorageDtype, apply_cache_noise_f32};
use crate::pixelumm::PixelUmmDecoder;

/// Unique `StepGraph` slot namespace reserved for Hy-Nomas (`"HN"` = `0x484E`).
pub const HY_NOMAS_GRAPH_SLOT_NAMESPACE: u16 = 0x484E;

/// Active video decoder backend held by [`HyNomasPipeline`].
///
/// Defaults to [`Self::PixelUmm`] (matching upstream `tencent/Hy-Nomas`); [`Self::DcAeV`]
/// remains available as an explicit option.
#[allow(clippy::large_enum_variant)]
pub enum HyNomasVideoDecoder {
    /// Optional Apache/MIT-clean `DC-AE-V` (`f32t4c32`) decoder.
    DcAeV(DcaeVDecoder),
    /// Default 36-layer Qwen3-8B 1-step DMD2 `PixelUMM` decoder.
    PixelUmm(PixelUmmDecoder),
}

impl HyNomasVideoDecoder {
    pub fn kind(&self) -> DecoderKind {
        match self {
            Self::DcAeV(_) => DecoderKind::DcAeV,
            Self::PixelUmm(_) => DecoderKind::PixelUmm,
        }
    }

    pub fn spatial_compression(&self) -> usize {
        match self {
            Self::DcAeV(dec) => dec.config.spatial_compression(),
            Self::PixelUmm(dec) => dec.config.tubelet.1 * 2,
        }
    }

    pub fn temporal_compression(&self) -> usize {
        match self {
            Self::DcAeV(dec) => dec.config.temporal_compression(),
            Self::PixelUmm(dec) => dec.config.tubelet.0,
        }
    }

    pub fn decode(
        &mut self,
        ctx: &mut StepCtx,
        latents: &Tensor,
        tile_config: DcaeVTileConfig,
    ) -> Result<Tensor> {
        match self {
            Self::DcAeV(dec) => dec.decode(ctx, latents, tile_config),
            Self::PixelUmm(dec) => dec.decode(ctx, latents),
        }
    }
}

/// Text conditioning hidden states extracted from `Qwen2.5-VL-7B` (`hidden_states[-3]` = `l_out-25`,
/// NO final norm, cropped right after `<|im_start|>user\n`).
#[derive(Debug, Clone)]
pub struct HyNomasConditioning {
    /// Flattened FP32 hidden states `[1, seq_len, text_embed_dim]` (`text_embed_dim = 3584` canonical).
    pub text_hidden_states: Vec<f32>,
    /// Number of valid prompt tokens (`>= 1`).
    pub seq_len: usize,
    /// Hidden width per token (`3584` canonical).
    pub hidden_dim: usize,
    /// Number of leading text-head tokens retained in cross-segment KV history
    /// (tokens in `text_head_len..seq_len` are action-tail tokens hidden on future turns).
    pub text_head_len: usize,
}

impl HyNomasConditioning {
    pub fn new(text_hidden_states: Vec<f32>, seq_len: usize, hidden_dim: usize) -> Result<Self> {
        if seq_len == 0 || hidden_dim == 0 || text_hidden_states.len() != seq_len * hidden_dim {
            return Err(Error::Config(format!(
                "HyNomasConditioning shape mismatch: len={}, seq_len={seq_len}, hidden_dim={hidden_dim}",
                text_hidden_states.len()
            )));
        }
        Ok(Self {
            text_hidden_states,
            seq_len,
            hidden_dim,
            text_head_len: seq_len,
        })
    }

    /// Specify how many leading tokens belong to the segment head (retained across turns) vs
    /// trailing `contained_actions` tail tokens (hidden on subsequent turns).
    pub fn with_text_head_len(mut self, head_len: usize) -> Self {
        self.text_head_len = head_len.clamp(1, self.seq_len);
        self
    }
}

/// Parameters for one segment turn of Hy-Nomas generation.
#[derive(Debug, Clone)]
pub struct HyNomasTurnParams {
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub steps: usize,
    pub flow_shift: f64,
    pub seed: u64,
    pub camera: CameraTrajectory,
    /// Write post-segment noised KV cache (`sigma = 0.206897, t = 206.897`) after denoising
    /// so subsequent turns can continue seamlessly.
    pub update_kv_cache: bool,
}

impl Default for HyNomasTurnParams {
    fn default() -> Self {
        Self {
            width: HY_NOMAS_DEFAULT_WIDTH,
            height: HY_NOMAS_DEFAULT_HEIGHT,
            num_frames: HY_NOMAS_DEFAULT_FRAMES,
            fps: HY_NOMAS_FPS,
            steps: HY_NOMAS_DEFAULT_STEPS,
            flow_shift: HY_NOMAS_FLOW_SHIFT,
            seed: 42,
            camera: CameraTrajectory::None,
            update_kv_cache: true,
        }
    }
}

/// Step progress & cancellation hook.
pub trait HyNomasCallback {
    fn on_step(&mut self, step: usize, total_steps: usize);
    fn is_cancelled(&self) -> bool {
        false
    }
    /// Optional cancellation token polled while paused inside a Tier 2 [`StepYieldGate`].
    fn cancel_token(&self) -> Option<Arc<AtomicBool>> {
        None
    }
    /// Optional Tier 2 step-boundary VMM yield gate (`xs-262`). Returns `None` when preemption
    /// is not attached for this invocation (0 ns fast path).
    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        None
    }
}

/// Persistent interactive world session carrying multi-turn KV cache & frame counter.
pub struct HyNomasSession {
    pub kv_cache: HyNomasKvCache,
}

impl HyNomasSession {
    pub fn new(config: KvCacheConfig) -> Result<Self> {
        Ok(Self {
            kv_cache: HyNomasKvCache::new(config, 1)?,
        })
    }

    #[inline]
    pub fn global_frame_counter(&self) -> usize {
        self.kv_cache.global_frame_counter()
    }

    #[inline]
    pub fn committed_turns(&self) -> usize {
        self.kv_cache.committed_turns()
    }

    pub fn reset(&mut self) {
        self.kv_cache.reset();
    }
}

/// Output of one generated Hy-Nomas video segment turn.
#[derive(Debug, Clone)]
pub struct HyNomasTurnResult {
    /// Decoded RGB8 frames laid out as `[num_frames][height][width][3]`.
    pub rgb_frames: Vec<u8>,
    /// Clean denoised latents `[1, C_lat, T_lat, H_lat, W_lat]` in FP32.
    pub latents_f32: Vec<f32>,
    pub latent_shape: [usize; 5],
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub turn_index: usize,
    pub global_frame_start: usize,
    pub global_frame_end: usize,
    pub decoder_kind: DecoderKind,
}

/// Initial latent noise PRNG selection for Hy-Nomas (`cr-402` / `cr-420`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HyNomasNoiseSource {
    /// Existing SplitMix64 + Box-Muller PRNG (default, preserving exact legacy parity).
    #[default]
    SplitMix64Legacy,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, `--parity` mode).
    TorchCpu,
}

/// Optional parity-oracle tap snapshots captured during [`HyNomasPipeline::generate_turn_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct HyNomasParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// Complete Hy-Nomas interactive world-model pipeline.
pub struct HyNomasPipeline {
    pub engine: Arc<Engine>,
    pub dit: HyNomasDiT,
    pub dcae_encoder: Option<DcaeVEncoder>,
    pub decoder: HyNomasVideoDecoder,
    pub tile_config: DcaeVTileConfig,
    pub kv_storage: KvStorageDtype,
    pub compute_dtype: DType,
    pub quant_policy: QuantPolicy,
    pub attention_policy: AttentionPolicy,
    pub loras: Option<Arc<LoraSet>>,
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub noise_source: HyNomasNoiseSource,
    pub graph: StepGraph,
}

impl HyNomasPipeline {
    pub fn new(
        engine: Arc<Engine>,
        dit: HyNomasDiT,
        decoder: HyNomasVideoDecoder,
        dcae_encoder: Option<DcaeVEncoder>,
    ) -> Self {
        let compute_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let enable_graphs = engine.is_cuda();
        let tile_config = engine
            .mem_info()
            .map(|(_, total)| DcaeVTileConfig::for_vram(total))
            .unwrap_or_default();
        Self {
            engine,
            dit,
            dcae_encoder,
            decoder,
            tile_config,
            kv_storage: KvStorageDtype::Float,
            compute_dtype,
            quant_policy: QuantPolicy::default(),
            attention_policy: AttentionPolicy::default(),
            loras: None,
            yield_gate: None,
            noise_source: HyNomasNoiseSource::SplitMix64Legacy,
            graph: StepGraph::with_slot_namespace(enable_graphs, HY_NOMAS_GRAPH_SLOT_NAMESPACE),
        }
    }

    pub fn with_kv_storage(mut self, storage: KvStorageDtype) -> Self {
        self.kv_storage = storage;
        self
    }

    pub fn with_tile_config(mut self, tile_config: DcaeVTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self {
        self.quant_policy = policy;
        self
    }

    pub fn with_attention_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attention_policy = policy;
        self
    }

    /// Update the active [`AttentionPolicy`] on a warm [`HyNomasPipeline`], invalidating captured
    /// `StepGraph`s only when the policy actually changes.
    pub fn set_attention_policy(&mut self, policy: AttentionPolicy) {
        if self.attention_policy != policy {
            self.graph.clear_and_destroy(&self.engine);
            self.attention_policy = policy;
        }
    }

    pub fn with_loras(mut self, loras: Option<Arc<LoraSet>>) -> Self {
        self.loras = loras;
        self
    }

    /// Replace or clear the active runtime [`LoraSet`] on this pipeline, invalidating any
    /// captured CUDA graphs so hot-swapped LoRA adapters take effect immediately.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.graph.clear_and_destroy(&self.engine);
        self.loras = loras;
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim DiT VMM weight slabs without losing
    /// latent or KV-cache progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline without touching cached
    /// `StepGraph` or session KV-cache state.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    /// Select initial latent noise PRNG (`SplitMix64Legacy` default vs `TorchCpu` parity).
    pub fn set_noise_source(&mut self, source: HyNomasNoiseSource) {
        self.noise_source = source;
    }

    /// Replace the active video decoder backend on a warm pipeline without reloading the DiT.
    pub fn set_decoder(&mut self, decoder: HyNomasVideoDecoder) {
        self.decoder = decoder;
    }

    /// Replace or attach the optional `DC-AE-V` I2V reference encoder on a warm pipeline.
    pub fn set_dcae_encoder(&mut self, encoder: Option<DcaeVEncoder>) {
        self.dcae_encoder = encoder;
    }

    fn sample_latent_noise(&self, seed: u64, len: usize) -> Vec<f32> {
        match self.noise_source {
            HyNomasNoiseSource::SplitMix64Legacy => sample_gaussian_f32(seed, len),
            HyNomasNoiseSource::TorchCpu => Noise::torch_cpu(seed).randn_f32(len),
        }
    }

    /// Create a fresh multi-turn interactive session matching this pipeline's DiT & KV settings.
    pub fn new_session(&self) -> Result<HyNomasSession> {
        let mut kv_cfg = KvCacheConfig::canonical(
            self.dit.config.num_layers,
            self.dit.config.num_heads,
            self.dit.config.head_dim,
        );
        kv_cfg.past_frames = self.dit.config.past_frames;
        kv_cfg.temporal_context_gamma = self.dit.config.temporal_context_gamma;
        kv_cfg.storage = self.kv_storage;
        kv_cfg.cross_segment_text_head_only = self.dit.config.cross_segment_text_head_only;
        kv_cfg.cache_noise_sigma = self.dit.config.cache_noise_sigma;
        HyNomasSession::new(kv_cfg)
    }

    /// Roll back the last committed turn in `session` using the CPU archive ring.
    pub fn rollback_last_turn(&self, session: &mut HyNomasSession) -> Result<bool> {
        let ctx = self.make_ctx()?;
        session.kv_cache.rollback_last_turn(&ctx, self.compute_dtype)
    }

    /// Release ephemeral scratch / CUDA graph state when demoting to host RAM.
    pub fn release_gpu_ephemera(&mut self) {
        self.graph.clear_and_destroy(&self.engine);
        self.dit.clear_cached_ropes();
    }

    fn make_ctx(&self) -> Result<StepCtx> {
        let scratch = if self.engine.is_cuda() {
            512 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        };
        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), scratch)?
            .with_quant_policy(self.quant_policy.clone())
            .with_attn_policy(self.attention_policy.clone());
        if let Some(loras) = &self.loras {
            ctx = ctx.with_loras(Arc::clone(loras));
        }
        Ok(ctx)
    }

    /// I2V reference image seeding (`reference_image.py`):
    ///
    /// Repeats a normalized RGB8 reference image `num_frames` times, encodes via `DC-AE-V`
    /// encoder (`latent_dist.mode()`, no scaling factor), skips the 8 denoising steps, and
    /// executes the post-segment noised KV write pass (`cache_noise_sigma = 0.206897, t = 206.897`)
    /// to seed Turn 0's persistent KV cache!
    #[allow(clippy::too_many_arguments)]
    pub fn seed_reference_image(
        &mut self,
        session: &mut HyNomasSession,
        rgb_image: &[u8],
        width: u32,
        height: u32,
        num_frames: u32,
        cond: &HyNomasConditioning,
        seed: u64,
    ) -> Result<[usize; 5]> {
        let encoder = self.dcae_encoder.as_ref().ok_or_else(|| {
            Error::Config(
                "HyNomasPipeline::seed_reference_image requires a loaded DC-AE-V encoder".into(),
            )
        })?;
        let w = width as usize;
        let h = height as usize;
        let nf = num_frames as usize;
        if width == 0 || height == 0 || num_frames == 0 {
            return Err(Error::Config(
                "I2V reference width, height, and num_frames must be positive".into(),
            ));
        }
        if width > HY_NOMAS_MAX_SIDE || height > HY_NOMAS_MAX_SIDE {
            return Err(Error::Config(format!(
                "I2V reference geometry ({width}x{height}) exceeds maximum side {HY_NOMAS_MAX_SIDE}"
            )));
        }
        if num_frames > HY_NOMAS_MAX_FRAMES {
            return Err(Error::Config(format!(
                "I2V reference num_frames ({num_frames}) exceeds maximum {HY_NOMAS_MAX_FRAMES}"
            )));
        }
        let expected_rgb = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| Error::Config("I2V reference image dimensions overflow".into()))?;
        if rgb_image.len() != expected_rgb {
            return Err(Error::Config(format!(
                "I2V reference image len {} != width*height*3 ({expected_rgb})",
                rgb_image.len(),
            )));
        }
        let s_comp = encoder.config.spatial_compression();
        let t_comp = encoder.config.temporal_compression();
        if !w.is_multiple_of(s_comp) || !h.is_multiple_of(s_comp) || !nf.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "I2V geometry ({nf}f, {h}x{w}) must be divisible by DC-AE-V compression (t={t_comp}, s={s_comp})"
            )));
        }

        // Convert RGB8 [H, W, 3] -> NCHW float in [-1, 1] with shape [1, 3, 1, H, W].
        let mut img_f32 = vec![0.0_f32; 3 * h * w];
        for y in 0..h {
            for x in 0..w {
                let src = (y * w + x) * 3;
                for c in 0..3 {
                    let v = (f32::from(rgb_image[src + c]) / 127.5) - 1.0;
                    img_f32[(c * h + y) * w + x] = v;
                }
            }
        }

        let mut ctx = self.make_ctx()?;
        let frame_t = upload_persistent_5d(&ctx, &img_f32, [1, 3, 1, h, w], self.compute_dtype)?;
        let txt_tensor = upload_persistent_3d(
            &ctx,
            &cond.text_hidden_states,
            [1, cond.seq_len, cond.hidden_dim],
            self.compute_dtype,
        )?;
        ctx.begin_step();
        let ref_latents =
            encoder.encode_repeated_reference_image(&ctx, &frame_t, nf, self.tile_config)?;
        let lat_shape = [
            ref_latents.dim(0)?,
            ref_latents.dim(1)?,
            ref_latents.dim(2)?,
            ref_latents.dim(3)?,
            ref_latents.dim(4)?,
        ];
        let x0_f32 = ctx.to_host_f32(&ref_latents)?;

        // Immediately run the post-segment noised KV write pass (`t = 206.897`) with no denoising steps.
        ctx.begin_step();
        self.write_noised_kv_segment(
            &mut ctx,
            session,
            &x0_f32,
            lat_shape,
            &txt_tensor,
            cond,
            None,
            seed,
        )?;
        Ok(lat_shape)
    }

    /// Generate one segment turn (single-turn T2V or multi-turn interactive continuation on `session`).
    pub fn generate_turn(
        &mut self,
        session: &mut HyNomasSession,
        params: &HyNomasTurnParams,
        cond: &HyNomasConditioning,
        callback: Option<&mut dyn HyNomasCallback>,
    ) -> Result<HyNomasTurnResult> {
        self.generate_turn_with_taps(session, params, cond, callback, None)
    }

    /// Generate one segment turn with optional [`HyNomasParityTaps`] capture (`cr-420`).
    pub fn generate_turn_with_taps(
        &mut self,
        session: &mut HyNomasSession,
        params: &HyNomasTurnParams,
        cond: &HyNomasConditioning,
        mut callback: Option<&mut dyn HyNomasCallback>,
        mut parity_taps: Option<&mut HyNomasParityTaps>,
    ) -> Result<HyNomasTurnResult> {
        let s_comp = self.decoder.spatial_compression();
        let t_comp = self.decoder.temporal_compression();
        let w = params.width as usize;
        let h = params.height as usize;
        let nf = params.num_frames as usize;

        if w == 0 || h == 0 || nf == 0 {
            return Err(Error::Config(
                "HyNomasTurnParams width, height, and num_frames must be positive".into(),
            ));
        }
        if params.width > HY_NOMAS_MAX_SIDE || params.height > HY_NOMAS_MAX_SIDE {
            return Err(Error::Config(format!(
                "Hy-Nomas geometry ({}x{}) exceeds maximum supported side {HY_NOMAS_MAX_SIDE}",
                params.width, params.height
            )));
        }
        if params.num_frames > HY_NOMAS_MAX_FRAMES {
            return Err(Error::Config(format!(
                "Hy-Nomas num_frames ({}) exceeds maximum supported frame count ({HY_NOMAS_MAX_FRAMES})",
                params.num_frames
            )));
        }
        if !w.is_multiple_of(s_comp) || !h.is_multiple_of(s_comp) || !nf.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "Hy-Nomas geometry ({nf} frames, {h}x{w}) must be divisible by codec compression (t={t_comp}, s={s_comp})"
            )));
        }

        let t_lat = nf / t_comp;
        let h_lat = h / s_comp;
        let w_lat = w / s_comp;
        let c_lat = self.dit.config.in_channels;
        let lat_shape = [1, c_lat, t_lat, h_lat, w_lat];

        let turn_index = session.committed_turns();
        let global_frame_start = session.global_frame_counter();

        let (denoise_floor, decode_floor) = estimate_hy_nomas_resident_weight_floor_bytes(
            &self.dit.config, self.decoder.kind(), QuantLane::Int8ConvRot, self.engine.is_cuda(),
        );
        let kv_admission = plan_hy_nomas_kv_admission(
            &self.dit.config,
            &HyNomasTurnMemoryRequest {
                batch: 1, frames: params.num_frames, height: params.height, width: params.width,
                text_tokens: cond.seq_len.min(u32::MAX as usize) as u32,
                committed_history_frames: global_frame_start,
                retained_text_tokens: session.kv_cache.retained_text_tokens(h_lat * w_lat),
                commit_text_head_tokens: cond.text_head_len,
                kv_storage: session.kv_cache.config().storage,
                decoder: self.decoder.kind(), active_dtype: self.compute_dtype,
                update_kv_cache: params.update_kv_cache,
            },
            self.engine.vram_budget_bytes(), denoise_floor, decode_floor,
        )?;
        if kv_admission.downgraded_to_int8 {
            session.kv_cache.set_storage(KvStorageDtype::Int8);
        }

        let mut ctx = self.make_ctx()?;
        // Stage cross-step conditioning tensors in persistent storage so `ctx.begin_step()` can
        // safely reset the bump arena to byte 0 before every denoising step (required by StepGraph!).
        let txt_tensor = upload_persistent_3d(
            &ctx,
            &cond.text_hidden_states,
            [1, cond.seq_len, cond.hidden_dim],
            self.compute_dtype,
        )?;

        // Resolve optional SE(3) camera extrinsics -> normalized (2.5x SO(3) rotation scale) -> [1, T_lat, 64].
        let cam_tensor = match params.camera.resolve_poses(nf, params.fps)? {
            Some(raw_poses) => {
                let norm = normalize_camera_extrinsics(
                    &raw_poses,
                    self.dit.config.translation_scale,
                    self.dit.config.rotation_scale,
                )?;
                let (packed, packed_t) = pack_extrinsics_to_latent_frames(&norm)?;
                // When testing with non-4 temporal compression (e.g. tiny_test t=2), align to t_lat.
                let aligned = align_packed_camera(&packed, packed_t, t_lat);
                Some(upload_persistent_3d(&ctx, &aligned, [1, t_lat, 64], self.compute_dtype)?)
            }
            None => None,
        };

        // 1. Sample deterministic initial Gaussian noise latents in FP32 and keep resident on device.
        let num_lat_elems = c_lat * t_lat * h_lat * w_lat;
        let init_latents_f32 = self.sample_latent_noise(params.seed, num_lat_elems);
        let mut latents_dev = ctx.from_host_f32(&init_latents_f32, lat_shape)?;
        let mut lat_in_buf = ctx.alloc_persistent(lat_shape, self.compute_dtype)?;

        // 2. Distilled FlowMatch Euler denoising loop (`shift = 5.0, CFG = 1.0`, FP32 accumulation).
        let steps = params.steps.max(1);
        let sigmas = hy_nomas_distilled_sigmas(steps, params.flow_shift);
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = callback
            .as_deref()
            .and_then(|cb| cb.yield_gate())
            .or_else(|| self.yield_gate.clone());
        let cancel_token = callback.as_deref().and_then(|cb| cb.cancel_token());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());

        for step in 0..steps {
            if let Some(cb) = callback.as_deref_mut()
                && cb.is_cancelled()
            {
                return Err(Error::Runtime("hy-nomas generation cancelled".into()));
            }
            ctx.begin_step();
            let sigma_cur = sigmas[step];
            let sigma_next = sigmas[step + 1];
            let dt = (sigma_next - sigma_cur) as f32;
            let t_scalar = (sigma_cur * 1000.0) as f32;

            ctx.scope(|s| {
                let lat_cast = nn::to_dtype(s, &latents_dev, self.compute_dtype)?;
                nn::copy_into(s, &lat_cast, &mut lat_in_buf)
            })?;
            let fwd_in = HyNomasForwardInput {
                latents: &lat_in_buf,
                text_hidden_states: &txt_tensor,
                timesteps: &[t_scalar],
                camera_extrinsics: cam_tensor.as_ref(),
                global_frame_counter: global_frame_start,
                update_cache: false,
                step_idx: step,
                total_steps: steps,
            };
            let v_pred = self.dit.forward(
                &mut ctx,
                &fwd_in,
                Some(&mut session.kv_cache),
                Some(&mut self.graph),
            )?;
            if step == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                let v0 = ctx.to_host_f32(&v_pred)?;
                taps.v_step0 = Some((lat_shape.to_vec(), v0));
            }
            ctx.scope(|s| {
                let v_f32 = nn::to_dtype(s, &v_pred, DType::F32)?;
                nn::euler_step_in_place(s, &mut latents_dev, &v_f32, dt)
            })?;

            if let Some(cb) = callback.as_deref_mut() {
                cb.on_step(step + 1, steps);
            }
            if let Some(ref gate) = active_yield_gate
                && step + 1 < steps
            {
                let allow_plan_activate = !self.graph.is_enabled() || step >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step,
                    cancel_token.as_deref(),
                    &mut self.dit.layers,
                    |layers| {
                        engine.sync_compute()?;
                        layers.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |layers| layers.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        // Single host readback after all denoising steps complete.
        let latents_f32 = ctx.to_host_f32(&latents_dev)?;
        if let Some(taps) = parity_taps {
            taps.latent_final = Some((lat_shape.to_vec(), latents_f32.clone()));
        }

        // 3. Post-segment noised KV cache write (`cache_noise_sigma = 0.206897`, `t = 206.897`).
        if params.update_kv_cache {
            ctx.begin_step();
            let kv_noise_seed = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.write_noised_kv_segment(
                &mut ctx,
                session,
                &latents_f32,
                lat_shape,
                &txt_tensor,
                cond,
                cam_tensor.as_ref(),
                kv_noise_seed,
            )?;
        }

        // 4. Decode clean latents via default `PixelUMM` or optional `DC-AE-V`.
        //    When persistent GPU Float KV + decoder working set exceeds VRAM budget, release the
        //    GPU KV tensors cleanly to the lossless CPU archive before decoding (lazily rebuilt on
        //    the next turn by `HyNomasKvCache::ensure_active_ready`).
        drop(_plan_guard);
        if kv_admission.release_gpu_kv_before_decode {
            session.kv_cache.release_gpu_active();
        }
        ctx.begin_step();
        ctx.scope(|s| {
            let clean_cast = nn::to_dtype(s, &latents_dev, self.compute_dtype)?;
            nn::copy_into(s, &clean_cast, &mut lat_in_buf)
        })?;
        let decoded = self.decoder.decode(&mut ctx, &lat_in_buf, self.tile_config)?;
        let decoded_f32 = ctx.to_host_f32(&decoded)?;
        let rgb_frames = video_ncthw_f32_to_rgb8(&decoded_f32, nf, h, w)?;

        Ok(HyNomasTurnResult {
            rgb_frames,
            latents_f32,
            latent_shape: lat_shape,
            width: params.width,
            height: params.height,
            num_frames: params.num_frames,
            fps: params.fps,
            turn_index,
            global_frame_start,
            global_frame_end: session.global_frame_counter(),
            decoder_kind: self.decoder.kind(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_noised_kv_segment(
        &mut self,
        ctx: &mut StepCtx,
        session: &mut HyNomasSession,
        x0_f32: &[f32],
        lat_shape: [usize; 5],
        txt_tensor: &Tensor,
        cond: &HyNomasConditioning,
        cam_tensor: Option<&Tensor>,
        noise_seed: u64,
    ) -> Result<()> {
        let sigma = self.dit.config.cache_noise_sigma;
        let t_cache = sigma * 1000.0;
        let eps = sample_gaussian_f32(noise_seed, x0_f32.len());
        let x_cache_f32 = apply_cache_noise_f32(x0_f32, &eps, sigma)?;
        let x_cache_t = upload_5d(ctx, &x_cache_f32, lat_shape, self.compute_dtype)?;
        let global_frame_start = session.global_frame_counter();
        let fwd_in = HyNomasForwardInput {
            latents: &x_cache_t,
            text_hidden_states: txt_tensor,
            timesteps: &[t_cache],
            camera_extrinsics: cam_tensor,
            global_frame_counter: global_frame_start,
            update_cache: true,
            step_idx: 0,
            total_steps: 1,
        };
        let _ = self
            .dit
            .forward(ctx, &fwd_in, Some(&mut session.kv_cache), None)?;
        let t_lat = lat_shape[2];
        let hw = lat_shape[3] * lat_shape[4];
        session.kv_cache.commit_staged_segment(
            ctx,
            t_lat,
            hw,
            cond.seq_len,
            cond.text_head_len,
            None,
            self.compute_dtype,
        )
    }
}

/// Encode `[num_frames, height, width, 3]` RGB8 frames into a 24 fps BT.709 H.264 MP4 file
/// via `strassen_media::mux::Mp4StreamWriter`.
pub fn encode_rgb_frames_to_mp4(
    output_path: &Path,
    width: u32,
    height: u32,
    fps: f64,
    num_frames: u32,
    rgb_frames: &[u8],
) -> Result<()> {
    let expected = (num_frames as usize) * (width as usize) * (height as usize) * 3;
    if rgb_frames.len() != expected {
        return Err(Error::Config(format!(
            "encode_rgb_frames_to_mp4 len {} != expected {expected}",
            rgb_frames.len()
        )));
    }
    let mut cfg = Mp4StreamWriterConfig::new(output_path, width, height).with_preset("ultrafast");
    cfg.fps = (fps.round() as u32).max(1);
    let mut writer =
        Mp4StreamWriter::start(cfg).map_err(|e| Error::Kernel(format!("MP4 mux start: {e}")))?;
    writer
        .push_rgb8_chunk(rgb_frames, num_frames as usize)
        .map_err(|e| Error::Kernel(format!("MP4 mux frame push: {e}")))?;
    writer
        .finish()
        .map_err(|e| Error::Kernel(format!("MP4 mux finish: {e}")))?;
    Ok(())
}

/// Convert decoded video tensor `[1, 3, T, H, W]` in `[-1, 1]` to packed RGB8 `[T, H, W, 3]`.
pub fn video_ncthw_f32_to_rgb8(
    data: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let expected = 3 * num_frames * height * width;
    if data.len() != expected {
        return Err(Error::Config(format!(
            "video_ncthw_f32_to_rgb8 len {} != expected {expected}",
            data.len()
        )));
    }
    let mut out = vec![0u8; num_frames * height * width * 3];
    let hw = height * width;
    let thw = num_frames * hw;
    for t in 0..num_frames {
        for y in 0..height {
            for x in 0..width {
                let dst = ((t * height + y) * width + x) * 3;
                let spatial = t * hw + y * width + x;
                for c in 0..3 {
                    let v = data[c * thw + spatial];
                    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    out[dst + c] = u;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Internal helpers
// ============================================================================

fn align_packed_camera(packed: &[f32], packed_t: usize, target_t: usize) -> Vec<f32> {
    if packed_t == target_t {
        return packed.to_vec();
    }
    let mut out = vec![0.0_f32; target_t * 64];
    for t in 0..target_t {
        let src_t = t.min(packed_t.saturating_sub(1));
        out[t * 64..(t + 1) * 64].copy_from_slice(&packed[src_t * 64..(src_t + 1) * 64]);
    }
    out
}

fn sample_gaussian_f32(seed: u64, len: usize) -> Vec<f32> {
    let mut state = splitmix64(seed);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = splitmix64(state);
        let u1 = (((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
        state = splitmix64(state);
        let u2 = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn upload_5d(ctx: &StepCtx, vals: &[f32], shape: [usize; 5], dtype: DType) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, shape),
        DType::F32 => ctx.from_host_f32(vals, shape),
        other => {
            let t = ctx.from_host_f32(vals, shape)?;
            nn::to_dtype(ctx, &t, other)
        }
    }
}

fn upload_persistent_5d(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 5],
    dtype: DType,
) -> Result<Tensor> {
    let mut persistent = ctx.alloc_persistent(shape, dtype)?;
    ctx.scope(|s| {
        let scratch = upload_5d(s, vals, shape, dtype)?;
        nn::copy_into(s, &scratch, &mut persistent)
    })?;
    Ok(persistent)
}

fn upload_persistent_3d(
    ctx: &StepCtx,
    vals: &[f32],
    shape: [usize; 3],
    dtype: DType,
) -> Result<Tensor> {
    let mut persistent = ctx.alloc_persistent(shape, dtype)?;
    ctx.scope(|s| {
        let scratch = upload_3d(s, vals, shape, dtype)?;
        nn::copy_into(s, &scratch, &mut persistent)
    })?;
    Ok(persistent)
}

fn upload_3d(ctx: &StepCtx, vals: &[f32], shape: [usize; 3], dtype: DType) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(vals, shape),
        DType::F32 => ctx.from_host_f32(vals, shape),
        other => {
            let t = ctx.from_host_f32(vals, shape)?;
            nn::to_dtype(ctx, &t, other)
        }
    }
}
