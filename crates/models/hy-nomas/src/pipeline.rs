//! End-to-end `HyNomasPipeline`: single-turn T2V, I2V repeated-frame reference seeding,
//! and persistent multi-turn interactive world continuation (`HyNomasSession`), built purely on
//! `strassen::author` + `CudaExecBackend` + `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! Preserves 8-step distilled FlowMatch Euler (`shift = 5.0, CFG = 1.0`, FP32 accumulation),
//! post-segment noised KV write (`cache_noise_sigma = 0.206897`, `t = 206.897`), authors'
//! default `PixelUMM` 1-step DMD2 decoder + optional `DC-AE-V` decoder/I2V encoder,
//! cooperative `StepYieldGate`, and 24 fps H.264 MP4 muxing via `strassen-media`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use strassen::DType;
use strassen::QuantLane;
use strassen::adapter::LoraSet;
use strassen::engine::Engine;
use strassen::exec::HardwareBudget;
use strassen::noise::Noise;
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
use crate::dit::{HyNomasDiT, HyNomasForwardInput, default_hw_budget};
use crate::kv_cache::{HyNomasKvCache, KvCacheConfig, KvStorageDtype, apply_cache_noise_f32};
use crate::pixelumm::PixelUmmDecoder;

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

    pub fn decode_f32(
        &mut self,
        latents_f32: &[f32],
        latent_shape: [usize; 5],
        tile_config: DcaeVTileConfig,
    ) -> Result<Vec<f32>> {
        match self {
            Self::DcAeV(dec) => Ok(dec.decode_f32(latents_f32, latent_shape, tile_config)?.0),
            Self::PixelUmm(dec) => dec.decode_f32(latents_f32, latent_shape),
        }
    }

    pub fn release_ephemera(&mut self) {
        match self {
            Self::DcAeV(dec) => dec.release_ephemera(),
            Self::PixelUmm(dec) => dec.release_ephemera(),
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
    /// Number of leading text-head tokens retained in cross-segment KV history.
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
    /// Optional Tier 2 step-boundary yield gate (`xs-262`).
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

/// Optional parity-oracle tap snapshots captured during [`HyNomasPipeline::generate_turn_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct HyNomasParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// Complete Hy-Nomas interactive world-model pipeline on `strassen::author`.
pub struct HyNomasPipeline {
    pub engine: Arc<Engine>,
    pub dit: HyNomasDiT,
    pub dcae_encoder: Option<DcaeVEncoder>,
    pub decoder: HyNomasVideoDecoder,
    pub tile_config: DcaeVTileConfig,
    pub kv_storage: KvStorageDtype,
    pub compute_dtype: DType,
    pub hw_budget: HardwareBudget,
    pub yield_gate: Option<Arc<StepYieldGate>>,
}

impl HyNomasPipeline {
    pub fn new(
        engine: Arc<Engine>,
        dit: HyNomasDiT,
        decoder: HyNomasVideoDecoder,
        dcae_encoder: Option<DcaeVEncoder>,
    ) -> Self {
        let compute_dtype = dit.compute_dtype;
        let hw_budget = default_hw_budget(&engine, Some(dit.hw_budget.usable_vram_bytes), dit.hw_budget.vram_cap_bytes);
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
            hw_budget,
            yield_gate: None,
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

    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.dit.set_hw_budget(hw_budget.clone());
        self.hw_budget = hw_budget;
        self
    }

    pub fn with_loras(mut self, loras: Option<Arc<LoraSet>>) -> Self {
        self.set_loras(loras);
        self
    }

    /// Replace or clear the active runtime [`LoraSet`] on this pipeline.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.dit.set_loras(loras.unwrap_or_else(LoraSet::empty_arc));
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] checked between denoise steps.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    pub fn set_decoder(&mut self, decoder: HyNomasVideoDecoder) {
        self.decoder = decoder;
    }

    pub fn set_dcae_encoder(&mut self, encoder: Option<DcaeVEncoder>) {
        self.dcae_encoder = encoder;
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
        session.kv_cache.rollback_last_turn(self.compute_dtype)
    }

    /// Release ephemeral workspace and cached backend state across DiT, decoder, and encoder.
    pub fn release_gpu_ephemera(&mut self) {
        self.dit.release_ephemera();
        self.decoder.release_ephemera();
        if let Some(enc) = self.dcae_encoder.as_mut() {
            enc.release_ephemera();
        }
    }

    fn effective_budget_bytes(&self) -> u64 {
        match self.hw_budget.vram_cap_bytes {
            Some(cap) => self.hw_budget.usable_vram_bytes.min(cap),
            None => self.hw_budget.usable_vram_bytes,
        }
    }

    /// I2V reference image seeding (`reference_image.py`):
    /// repeats a normalized RGB8 reference image `num_frames` times, encodes via `DC-AE-V`
    /// encoder, skips denoising steps, and writes post-segment noised KV cache (`t = 206.897`).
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
        let (s_comp, t_comp) = {
            let encoder = self.dcae_encoder.as_ref().ok_or_else(|| {
                Error::Config(
                    "HyNomasPipeline::seed_reference_image requires a loaded DC-AE-V encoder"
                        .into(),
                )
            })?;
            (
                encoder.config.spatial_compression(),
                encoder.config.temporal_compression(),
            )
        };
        if !w.is_multiple_of(s_comp) || !h.is_multiple_of(s_comp) || !nf.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "I2V geometry ({nf}f, {h}x{w}) must be divisible by DC-AE-V compression (t={t_comp}, s={s_comp})"
            )));
        }

        let mut img_f32 = vec![0.0_f32; 3 * h * w];
        for y in 0..h {
            for x in 0..w {
                let src = (y * w + x) * 3;
                for c in 0..3 {
                    img_f32[(c * h + y) * w + x] = (f32::from(rgb_image[src + c]) / 127.5) - 1.0;
                }
            }
        }

        let tile_cfg = self.tile_config;
        let (x0_f32, lat_shape) = self
            .dcae_encoder
            .as_mut()
            .expect("encoder verified above")
            .encode_repeated_reference_image_f32(&img_f32, [1, 3, 1, h, w], nf, tile_cfg)?;

        self.write_noised_kv_segment(session, &x0_f32, lat_shape, cond, None, seed)?;
        Ok(lat_shape)
    }

    /// Generate one segment turn (single-turn T2V or multi-turn interactive continuation).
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
            &self.dit.config,
            self.decoder.kind(),
            QuantLane::Bf16,
            self.engine.is_cuda(),
        );
        let kv_admission = plan_hy_nomas_kv_admission(
            &self.dit.config,
            &HyNomasTurnMemoryRequest {
                batch: 1,
                frames: params.num_frames,
                height: params.height,
                width: params.width,
                text_tokens: cond.seq_len.min(u32::MAX as usize) as u32,
                committed_history_frames: global_frame_start,
                retained_text_tokens: session.kv_cache.retained_text_tokens(h_lat * w_lat),
                commit_text_head_tokens: cond.text_head_len,
                kv_storage: session.kv_cache.config().storage,
                decoder: self.decoder.kind(),
                active_dtype: self.compute_dtype,
                update_kv_cache: params.update_kv_cache,
            },
            self.effective_budget_bytes(),
            denoise_floor,
            decode_floor,
        )?;
        if kv_admission.downgraded_to_int8 {
            session.kv_cache.set_storage(KvStorageDtype::Int8);
        }

        // Resolve optional SE(3) camera extrinsics -> normalized (2.5x SO(3)) -> [1, T_lat, 64].
        let cam_aligned = match params.camera.resolve_poses(nf, params.fps)? {
            Some(raw_poses) => {
                let norm = normalize_camera_extrinsics(
                    &raw_poses,
                    self.dit.config.translation_scale,
                    self.dit.config.rotation_scale,
                )?;
                let (packed, packed_t) = pack_extrinsics_to_latent_frames(&norm)?;
                Some(align_packed_camera(&packed, packed_t, t_lat))
            }
            None => None,
        };

        // 1. Sample deterministic initial Gaussian noise latents in FP32.
        let num_lat_elems = c_lat * t_lat * h_lat * w_lat;
        let mut latents_f32 = Noise::torch_cpu(params.seed).randn_f32(num_lat_elems);

        // 2. Distilled FlowMatch Euler denoising loop (`shift = 5.0, CFG = 1.0`, FP32 accumulation).
        let steps = params.steps.max(1);
        let sigmas = hy_nomas_distilled_sigmas(steps, params.flow_shift);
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
                return Err(Error::Cancelled);
            }
            let sigma_cur = sigmas[step];
            let sigma_next = sigmas[step + 1];
            let dt = (sigma_next - sigma_cur) as f32;
            let t_scalar = (sigma_cur * 1000.0) as f32;

            let fwd_in = HyNomasForwardInput {
                latents_f32: &latents_f32,
                latent_shape: lat_shape,
                text_hidden_states_f32: &cond.text_hidden_states,
                text_shape: [1, cond.seq_len, cond.hidden_dim],
                timesteps: &[t_scalar],
                camera_extrinsics_f32: cam_aligned.as_deref(),
                global_frame_counter: global_frame_start,
                update_cache: false,
                step_idx: step,
                total_steps: steps,
            };
            let v_pred = self.dit.forward(&fwd_in, Some(&mut session.kv_cache))?;
            if step == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                taps.v_step0 = Some((lat_shape.to_vec(), v_pred.clone()));
            }
            for (lat, &v) in latents_f32.iter_mut().zip(v_pred.iter()) {
                *lat += dt * v;
            }

            if let Some(cb) = callback.as_deref_mut() {
                cb.on_step(step + 1, steps);
            }
            if let Some(ref gate) = active_yield_gate
                && step + 1 < steps
            {
                gate.maybe_yield_at_step_boundary_with(
                    step,
                    cancel_token.as_deref(),
                    &mut self.dit,
                    |dit| {
                        dit.release_ephemera();
                        Ok(0)
                    },
                    |_dit| Ok(()),
                )?;
            }
        }
        drop(_yield_loop_guard);

        if let Some(taps) = parity_taps {
            taps.latent_final = Some((lat_shape.to_vec(), latents_f32.clone()));
        }

        // 3. Post-segment noised KV cache write (`cache_noise_sigma = 0.206897`, `t = 206.897`).
        if params.update_kv_cache {
            let kv_noise_seed = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            self.write_noised_kv_segment(
                session,
                &latents_f32,
                lat_shape,
                cond,
                cam_aligned.as_deref(),
                kv_noise_seed,
            )?;
        }

        // 4. Decode clean latents via default `PixelUMM` or optional `DC-AE-V`.
        if kv_admission.release_gpu_kv_before_decode {
            session.kv_cache.release_gpu_active();
        }
        self.dit.release_ephemera();
        let decoded_f32 = self
            .decoder
            .decode_f32(&latents_f32, lat_shape, self.tile_config)?;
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
        session: &mut HyNomasSession,
        x0_f32: &[f32],
        lat_shape: [usize; 5],
        cond: &HyNomasConditioning,
        cam_f32: Option<&[f32]>,
        noise_seed: u64,
    ) -> Result<()> {
        let sigma = self.dit.config.cache_noise_sigma;
        let t_cache = sigma * 1000.0;
        let eps = Noise::torch_cpu(noise_seed).randn_f32(x0_f32.len());
        let x_cache_f32 = apply_cache_noise_f32(x0_f32, &eps, sigma)?;
        let global_frame_start = session.global_frame_counter();
        let fwd_in = HyNomasForwardInput {
            latents_f32: &x_cache_f32,
            latent_shape: lat_shape,
            text_hidden_states_f32: &cond.text_hidden_states,
            text_shape: [1, cond.seq_len, cond.hidden_dim],
            timesteps: &[t_cache],
            camera_extrinsics_f32: cam_f32,
            global_frame_counter: global_frame_start,
            update_cache: true,
            step_idx: 0,
            total_steps: 1,
        };
        let _ = self.dit.forward(&fwd_in, Some(&mut session.kv_cache))?;
        let t_lat = lat_shape[2];
        let hw = lat_shape[3] * lat_shape[4];
        session.kv_cache.commit_staged_segment(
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
