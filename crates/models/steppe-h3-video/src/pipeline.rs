//! End-to-end `SteppeH3VideoPipeline` on `strassen::author` + `CudaExecBackend` +
//! `OomStepDownRunner`, supporting **`SteppeMode::Fast4Step`** (4-step distilled student,
//! `shift = 1.0`, embedded `guidance`) and **`SteppeMode::Base`** (30-step rectified flow,
//! SD3 `shift = 2.0`, optional CFG on HFF), spatial 2× / temporal 2× / spatiotemporal 2×+2×
//! upscaling, exact block-level spatial tiling, and chunk-aligned temporal windowing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use strassen::StepYieldGate;
use strassen::author::{
    MemoryWeightResolver, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, LiveBackendStats,
    OpGraph, PlanError, PlanLadder, ResidencyMode, ValId, WeightByteSource,
};
use strassen::tensor::DType;

use crate::config::{
    STEPPE_H3_LATENTS_PER_CHUNK, STEPPE_NUM_PHASES, SteppeH3VideoConfig, SteppeUpscaleMode,
    pixel_frames_of, source_spatial_padding, target_frame_count, temporal_interpolation,
    validate_source_frames,
};
use crate::model::{
    PreparedSteppeSource, SpatialTilingConfig, SteppeH3VideoTransformer, align_source_f32,
    bthwc_to_ncthw_f32, compute_rope_2d_cos_sin, compute_rope_3d_cos_sin, default_hw_budget,
    execute_plan_with_stepdown, map_author_err, map_exec_err, map_plan_err, nchw_to_nhwc_f32,
    ncthw_to_btchw_f32, pixel_shuffle_2d_f32, record_steppe_block_ffn_graph,
    record_steppe_block_mixing_graph, record_steppe_block_mod_graph,
    record_steppe_blocks_and_head_graph, record_steppe_conditioning_graph, record_steppe_head_graph,
    record_steppe_source_backbone_graph, record_steppe_source_head_graph, record_steppe_stem_graph,
    replicate_pad_2d_f32, roll_hw_f32, sinusoidal_embedding,
};
use crate::{Result, SteppeH3VideoError};

/// Sampling preset matching the two official `TensorForger/Steppe-H3-Video` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteppeMode {
    /// 4-step distilled student (`steppe_h3_video_259M_4step.safetensors`):
    /// uniform Euler steps (`steps = 4`, `shift = 1.0`, `hff = None`, `guidance = 1.0` embedded).
    Fast4Step,
    /// 30-step rectified flow base model (`steppe_h3_video_259M_base.safetensors`):
    /// SD3 shifted Euler (`steps = 30`, `shift = 2.0`, optional HFF + CFG).
    Base,
}

impl SteppeMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "4step" | "fast4step" | "fast_4step" | "fast" | "student" | "distilled" => {
                Ok(Self::Fast4Step)
            }
            "base" | "30step" | "flow" | "quality" => Ok(Self::Base),
            other => Err(SteppeH3VideoError::Config(format!(
                "unknown Steppe sampling mode {other:?}; expected fast4step|base"
            ))),
        }
    }

    #[inline]
    pub const fn default_steps(self) -> usize {
        match self {
            Self::Fast4Step => 4,
            Self::Base => 30,
        }
    }

    #[inline]
    pub const fn default_shift(self) -> f64 {
        match self {
            Self::Fast4Step => 1.0,
            Self::Base => 2.0,
        }
    }
}

/// Resolved rectified-flow sampler schedule `(steps, shift, sigmas)` for one Steppe denoise run.
#[derive(Debug, Clone, PartialEq)]
pub struct SteppeSamplerSchedule {
    pub steps: usize,
    pub shift: f64,
    pub sigmas: Vec<f32>,
}

/// Chunk-aligned temporal windowing configuration for long MiniMax-H3 clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TemporalTilingConfig {
    /// Maximum source latent frames per window (`0` = disabled / full clip at once).
    /// Snapped to multiples of `H3_LATENTS_PER_CHUNK = 5` (e.g. `12` or `17`).
    pub window_frames: usize,
    /// Overlap context in source latent frames between consecutive windows (e.g. `5`).
    pub context_frames: usize,
    /// When `false` (default, matching `ComfyUI-Steppe`), discard overlap frames from the new
    /// window and concatenate cleanly. When `true`, apply smooth linear ramp cross-fading across
    /// the overlapping target frames.
    pub blend_overlap: bool,
}

impl TemporalTilingConfig {
    pub const fn disabled() -> Self {
        Self {
            window_frames: 0,
            context_frames: 0,
            blend_overlap: false,
        }
    }

    /// Consumer-GPU-friendly default (`12` source latents/window with `5`-frame chunk-aligned
    /// context and smooth overlap blending).
    pub const fn consumer_gpu_default() -> Self {
        Self {
            window_frames: 12,
            context_frames: 5,
            blend_overlap: true,
        }
    }
}

/// One planned chunk-aligned temporal window `(src_start..src_end) -> (target_start..target_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalWindow {
    pub src_start: usize,
    pub src_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    /// Number of leading target frames overlapping the previous window.
    pub keep_from: usize,
}

impl TemporalWindow {
    #[inline]
    pub const fn src_len(&self) -> usize {
        self.src_end - self.src_start
    }

    #[inline]
    pub const fn target_len(&self) -> usize {
        self.target_end - self.target_start
    }
}

/// Plan chunk-aligned temporal windows preserving MiniMax-H3's `2 + 5n` latent grid and
/// `phase_embedding[frame % 5]` alignment (`steppe/sampling.py::temporal_windows`).
pub fn plan_temporal_windows(
    t_src: usize,
    temporal: bool,
    cfg: TemporalTilingConfig,
) -> Result<Vec<TemporalWindow>> {
    validate_source_frames(t_src, temporal)?;
    let t_tgt_total = target_frame_count(t_src, temporal)?;

    if cfg.window_frames == 0 || t_src <= cfg.window_frames {
        return Ok(vec![TemporalWindow {
            src_start: 0,
            src_end: t_src,
            target_start: 0,
            target_end: t_tgt_total,
            keep_from: 0,
        }]);
    }

    let stride = (cfg.window_frames / STEPPE_H3_LATENTS_PER_CHUNK).max(1)
        * STEPPE_H3_LATENTS_PER_CHUNK;
    let mut ends = Vec::new();
    let mut cursor = 2 + stride;
    while cursor < t_src {
        ends.push(cursor);
        cursor += stride;
    }
    ends.push(t_src);

    let scale = if temporal { 2 } else { 1 };
    let min_src = if temporal { 7 } else { 2 };
    let mut windows = Vec::with_capacity(ends.len());
    let mut prev_end = 0usize;
    let mut prev_target_end = 0usize;

    for end in ends {
        let mut first = if prev_end == 0 {
            0
        } else {
            prev_end.saturating_sub(cfg.context_frames.max(1))
        };
        // Snap down to a 5-frame H3 chunk boundary to preserve phase_embedding[frame % 5].
        first -= first % STEPPE_H3_LATENTS_PER_CHUNK;
        if end.saturating_sub(first) < min_src {
            let needed = end.saturating_sub(min_src);
            first = needed - (needed % STEPPE_H3_LATENTS_PER_CHUNK);
        }
        let target_start = scale * first;
        let target_end = target_frame_count(end, temporal)?;
        let keep_from = prev_target_end.saturating_sub(target_start);
        windows.push(TemporalWindow {
            src_start: first,
            src_end: end,
            target_start,
            target_end,
            keep_from,
        });
        prev_end = end;
        prev_target_end = target_end;
    }

    Ok(windows)
}

/// Compute the Steppe rectified-flow sampler sigma schedule:
/// `u = linspace(1.0, 0.0, steps + 1)`, `sigma = shift * u / (1 + (shift - 1) * u)`.
pub fn compute_sigma_schedule(steps: usize, shift: f64) -> Result<Vec<f32>> {
    if steps == 0 {
        return Err(SteppeH3VideoError::Schedule(
            "Steppe sigma schedule requires steps >= 1".into(),
        ));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(SteppeH3VideoError::Schedule(format!(
            "Steppe sigma shift must be positive and finite, got {shift}"
        )));
    }
    Ok(strassen::diffusion::shifted_linear_schedule(steps, shift)
        .into_iter()
        .map(|s| s as f32)
        .collect())
}

/// Complete options for running [`SteppeH3VideoPipeline::upscale`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteppeUpscaleOptions {
    pub upscale_mode: SteppeUpscaleMode,
    pub sampling_mode: SteppeMode,
    /// Number of Euler sampler steps (`None` -> `4` for `Fast4Step`, `30` for `Base`).
    pub steps: Option<usize>,
    /// SD3 sigma shift (`None` -> `1.0` for `Fast4Step`, `2.0` for `Base`).
    pub shift: Option<f64>,
    /// High-frequency factor in `[0.0, 1.0]`, or `None` (or negative) for learned `null_hff`.
    pub hff: Option<f32>,
    /// Guidance scale (`1.0` default; embedded in `Fast4Step`, HFF-CFG in `Base`).
    pub guidance: f32,
    /// Initial Gaussian noise scale (`1.0` default for H3 video).
    pub noise_scale: f32,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Exact block-level spatial tiling config.
    pub spatial_tiling: SpatialTilingConfig,
    /// Chunk-aligned temporal windowing config.
    pub temporal_tiling: TemporalTilingConfig,
    /// Enable verified CUDA Graph capture/replay inside `CudaExecBackend` when running on CUDA.
    pub use_cuda_graphs: bool,
}

impl SteppeUpscaleOptions {
    /// Default fast 4-step distilled upscaling options for `upscale_mode`.
    pub fn fast_4step(upscale_mode: SteppeUpscaleMode) -> Self {
        Self {
            upscale_mode,
            sampling_mode: SteppeMode::Fast4Step,
            steps: None,
            shift: None,
            hff: None,
            guidance: 1.0,
            noise_scale: 1.0,
            seed: 42,
            spatial_tiling: SpatialTilingConfig::untiled(),
            temporal_tiling: TemporalTilingConfig::disabled(),
            use_cuda_graphs: true,
        }
    }

    /// Default 30-step base flow upscaling options for `upscale_mode` (optional HFF + CFG).
    pub fn base_30step(upscale_mode: SteppeUpscaleMode) -> Self {
        Self {
            upscale_mode,
            sampling_mode: SteppeMode::Base,
            steps: None,
            shift: None,
            hff: None,
            guidance: 1.0,
            noise_scale: 1.0,
            seed: 42,
            spatial_tiling: SpatialTilingConfig::untiled(),
            temporal_tiling: TemporalTilingConfig::disabled(),
            use_cuda_graphs: true,
        }
    }

    /// Resolve effective `(steps, shift, sigmas)` and refuse unsupported settings loudly.
    pub fn resolve_schedule(&self, cfg: &SteppeH3VideoConfig) -> Result<(usize, f64, Vec<f32>)> {
        let sched = self.resolve_sampler_schedule(cfg)?;
        Ok((sched.steps, sched.shift, sched.sigmas))
    }

    /// Resolve effective [`SteppeSamplerSchedule`] and validate against `cfg`.
    pub fn resolve_sampler_schedule(
        &self,
        cfg: &SteppeH3VideoConfig,
    ) -> Result<SteppeSamplerSchedule> {
        let steps = self.steps.unwrap_or_else(|| self.sampling_mode.default_steps());
        let shift = self.shift.unwrap_or_else(|| self.sampling_mode.default_shift());
        if !self.guidance.is_finite() || self.guidance < 0.0 {
            return Err(SteppeH3VideoError::Config(format!(
                "Steppe `guidance` must be finite and >= 0.0, got {}",
                self.guidance
            )));
        }
        if !self.noise_scale.is_finite() || self.noise_scale < 0.0 {
            return Err(SteppeH3VideoError::Config(format!(
                "Steppe `noise_scale` must be finite and >= 0.0, got {}",
                self.noise_scale
            )));
        }
        match self.sampling_mode {
            SteppeMode::Fast4Step => {
                if !cfg.guided {
                    return Err(SteppeH3VideoError::Config(
                        "SteppeMode::Fast4Step requires a guided 4-step checkpoint (`conditioning.guidance_projection` present); use SteppeMode::Base for the 30-step base checkpoint".into(),
                    ));
                }
                if !(1..=4).contains(&steps) {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Fast4Step requires steps in 1..=4, got {steps}"
                    )));
                }
                if (shift - 1.0).abs() > 1e-6 {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Fast4Step requires shift == 1.0, got {shift}"
                    )));
                }
            }
            SteppeMode::Base => {
                if steps == 0 || steps > 200 {
                    return Err(SteppeH3VideoError::Schedule(format!(
                        "SteppeMode::Base requires steps in 1..=200, got {steps}"
                    )));
                }
            }
        }
        if let Some(h) = self.hff
            && (!h.is_finite() || h > 1.0)
        {
            return Err(SteppeH3VideoError::Config(format!(
                "Steppe `hff` must be negative/None (null) or finite in [0.0, 1.0], got {h}"
            )));
        }
        let sigmas = compute_sigma_schedule(steps, shift)?;
        Ok(SteppeSamplerSchedule {
            steps,
            shift,
            sigmas,
        })
    }
}

/// Output of [`SteppeH3VideoPipeline::upscale`]: normalized MiniMax-H3 video latents ready for
/// `H3ViTDecoder::decode_video_streaming_rgb8`.
#[derive(Debug, Clone)]
pub struct SteppeUpscaleResult {
    /// Normalized upscaled latents flattened in `[B, C, T_out, H_out, W_out]` order (FP32).
    pub latents_f32: Vec<f32>,
    pub batch: usize,
    pub channels: usize,
    pub t_out: usize,
    pub h_out: usize,
    pub w_out: usize,
    /// Equivalent decoded MiniMax-H3 pixel frame count (`pixel_frames_of(t_out)`).
    pub pixel_frames_out: usize,
    pub mode: SteppeUpscaleMode,
    pub steps: usize,
    pub num_temporal_windows: usize,
}

/// Step-progress callback signature: `(step_1_based, total_steps, sigma)`.
pub type SteppeStepCallback<'a> = &'a mut dyn FnMut(usize, usize, f64);

/// Parity-tap callback signature: `(name, step_index, shape, f32_values)`.
pub type SteppeTapCallback<'a> = &'a mut dyn FnMut(&str, Option<usize>, Vec<usize>, &[f32]);

/// Runtime execution hooks for [`SteppeH3VideoPipeline::upscale_with_hooks`].
///
/// Wires Tier-2 [`StepYieldGate`] preemption checkpoints, cooperative cancellation, 1-based step
/// progress callbacks, and optional `cr-420` parity tap recording onto every denoise step.
#[derive(Default)]
pub struct SteppeRunHooks<'a> {
    pub yield_gate: Option<Arc<StepYieldGate>>,
    pub cancel: Option<&'a AtomicBool>,
    pub on_step: Option<SteppeStepCallback<'a>>,
    pub on_tap: Option<SteppeTapCallback<'a>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SteppePlanKey {
    Conditioning {
        has_hff: bool,
    },
    SourceBackbone {
        chunk_n: usize,
        h_src: usize,
        w_src: usize,
        spatial: bool,
    },
    SourceHead {
        chunk_n: usize,
        h_t: usize,
        w_t: usize,
        temporal: bool,
    },
    Stem {
        bt: usize,
        h: usize,
        w: usize,
    },
    BlocksAndHead {
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
    },
    BlockMod {
        block_idx: usize,
        batch: usize,
    },
    BlockMixing {
        block_idx: usize,
        batch: usize,
        t: usize,
        th: usize,
        tw: usize,
    },
    BlockFfn {
        block_idx: usize,
        batch: usize,
        t: usize,
        halo_h: usize,
        halo_w: usize,
        crop_top: usize,
        core_h: usize,
        crop_left: usize,
        core_w: usize,
    },
    Head {
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
    },
}

impl SteppePlanKey {
    fn is_body(&self) -> bool {
        matches!(
            self,
            Self::BlocksAndHead { .. }
                | Self::BlockMod { .. }
                | Self::BlockMixing { .. }
                | Self::BlockFfn { .. }
                | Self::Head { .. }
        )
    }
}

struct SteppeExecRuntime {
    /// Dedicated backend for the main multi-block transformer body + output head so pinned
    /// transformer weights stay 100% resident across Euler steps and warm invokes.
    body_backend: CudaExecBackend,
    /// Separate backend for lightweight stem / conditioning / source-encoder subgraphs so
    /// running them never evicts pinned body weights from `body_backend`.
    aux_backend: CudaExecBackend,
    resolver: MemoryWeightResolver,
    act_dtype: DType,
    hw_budget: HardwareBudget,
    plan_cache: HashMap<SteppePlanKey, (OpGraph, PlanLadder)>,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
}

impl SteppeExecRuntime {
    fn new(
        engine: Arc<Engine>,
        model: &SteppeH3VideoTransformer,
        act_dtype: DType,
        hw_budget: HardwareBudget,
        enable_cuda_graphs: bool,
    ) -> Result<Self> {
        let resolver = model.build_resolver(act_dtype)?;
        let weight_source: Arc<dyn WeightByteSource> = model.weight_source_for_dtype(act_dtype);
        let mut body_backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs,
                oom_limit_bytes: None,
            },
        );
        body_backend.bind_weight_source(Arc::clone(&weight_source));
        let mut aux_backend = CudaExecBackend::with_config(
            engine,
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: None,
            },
        );
        aux_backend.bind_weight_source(weight_source);
        Ok(Self {
            body_backend,
            aux_backend,
            resolver,
            act_dtype,
            hw_budget,
            plan_cache: HashMap::new(),
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
        })
    }

    fn run_cached(
        &mut self,
        key: SteppePlanKey,
        record_fn: impl FnOnce(&MemoryWeightResolver, DType) -> strassen::author::AuthorResult<OpGraph>,
        input_payloads: Vec<Vec<u8>>,
        allow_graph_capture: bool,
    ) -> std::result::Result<Vec<u8>, SteppeRunErr> {
        let is_body = key.is_body();
        if self.plan_cache.contains_key(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        } else {
            self.plan_cache_misses = self.plan_cache_misses.saturating_add(1);
            let graph = record_fn(&self.resolver, self.act_dtype)
                .map_err(|e| SteppeRunErr::Other(map_author_err(e)))?;
            let backend = if is_body {
                &self.body_backend
            } else {
                &self.aux_backend
            };
            let ladder =
                compile_plan_for(&graph, backend, &self.hw_budget).map_err(|e| match e {
                    PlanError::InfeasibleFloor { .. } => SteppeRunErr::NeedSmallerTile(map_plan_err(e)),
                    other => SteppeRunErr::Other(map_plan_err(other)),
                })?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&key).expect("plan just cached");
        if graph.inputs.len() != input_payloads.len() {
            return Err(SteppeRunErr::Other(SteppeH3VideoError::Geometry(format!(
                "Steppe graph input arity mismatch: expected {}, got {}",
                graph.inputs.len(),
                input_payloads.len()
            ))));
        }
        let mut inputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(input_payloads.into_iter()) {
            inputs.insert(val_id, bytes);
        }

        let backend = if is_body {
            &mut self.body_backend
        } else {
            &mut self.aux_backend
        };
        let (exec_out, receipt) = execute_plan_with_stepdown(
            backend,
            graph,
            ladder,
            &inputs,
            allow_graph_capture,
        )
        .map_err(|e| match e {
            ExecError::LadderExhausted { .. } | ExecError::OutOfMemory { .. } => {
                SteppeRunErr::NeedSmallerTile(map_exec_err(e))
            }
            other => SteppeRunErr::Other(map_exec_err(other)),
        })?;

        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        let out_id = graph.outputs[0];
        exec_out.outputs.get(&out_id).cloned().ok_or_else(|| {
            SteppeRunErr::Other(SteppeH3VideoError::Strassen(strassen::Error::Kernel(
                format!("Steppe graph missing output {out_id}"),
            )))
        })
    }
}

enum SteppeRunErr {
    NeedSmallerTile(SteppeH3VideoError),
    Other(SteppeH3VideoError),
}

impl SteppeRunErr {
    fn into_err(self) -> SteppeH3VideoError {
        match self {
            Self::NeedSmallerTile(e) | Self::Other(e) => e,
        }
    }
}

/// High-level inference runner owning an [`Engine`], loaded [`SteppeH3VideoTransformer`], and
/// `strassen::exec::CudaExecBackend` + cached `PlanLadder`s.
pub struct SteppeH3VideoPipeline {
    engine: Arc<Engine>,
    model: SteppeH3VideoTransformer,
    runtime: Mutex<SteppeExecRuntime>,
}

impl SteppeH3VideoPipeline {
    /// Wrap a loaded [`SteppeH3VideoTransformer`] and Strassen [`Engine`].
    pub fn new(engine: Arc<Engine>, model: SteppeH3VideoTransformer) -> Self {
        let act_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let hw_budget = default_hw_budget(&engine, None, None);
        let rt = SteppeExecRuntime::new(
            Arc::clone(&engine),
            &model,
            act_dtype,
            hw_budget,
            engine.is_cuda(),
        )
        .expect("valid SteppeH3VideoTransformer resolver");
        Self {
            engine,
            model,
            runtime: Mutex::new(rt),
        }
    }

    /// Compatibility builder retained for external callers; arena sizing is now computed
    /// automatically by `strassen::exec::compile_plan_for`.
    pub fn with_scratch_bytes(self, _scratch_bytes: usize) -> Self {
        self
    }

    /// Override the [`HardwareBudget`] used by `compile_plan_for` (clears cached plans).
    pub fn with_hw_budget(self, hw_budget: HardwareBudget) -> Self {
        {
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.hw_budget = hw_budget;
            rt.plan_cache.clear();
        }
        self
    }

    /// Override the working activation/weight dtype (rebuilds resolver + weight byte source).
    pub fn with_activation_dtype(self, dtype: DType) -> Result<Self> {
        {
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            let hw = rt.hw_budget.clone();
            let graphs = rt.body_backend.config().enable_cuda_graphs;
            *rt = SteppeExecRuntime::new(
                Arc::clone(&self.engine),
                &self.model,
                dtype,
                hw,
                graphs,
            )?;
        }
        Ok(self)
    }

    /// Set a synthetic VRAM ceiling on the main transformer-body `CudaExecBackend`
    /// (deterministic OOM step-down testing).
    pub fn set_oom_limit_bytes(&self, limit: Option<u64>) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.body_backend.config_mut().oom_limit_bytes = limit;
    }

    /// Release ephemeral arenas and staging buffers while keeping pinned resident weights warm.
    pub fn drain_ephemeral(&self) {
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.body_backend.drain_and_release_ephemeral();
        rt.aux_backend.drain_and_release_ephemeral();
    }

    /// Snapshot live residency, transfer, allocation, and graph-capture telemetry for the main
    /// transformer body.
    pub fn backend_stats(&self) -> LiveBackendStats {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.body_backend.stats().clone()
    }

    /// Winning residency modes recorded during the most recent `upscale*` / `forward_velocity`.
    pub fn last_residency_modes(&self) -> Vec<ResidencyMode> {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.last_residency_modes.clone()
    }

    /// Cumulative OOM step-downs observed during the most recent `upscale*` / `forward_velocity`.
    pub fn last_step_downs(&self) -> usize {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.last_step_downs
    }

    /// Number of distinct compiled `(OpGraph, PlanLadder)` entries currently cached.
    pub fn cached_plan_count(&self) -> usize {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.plan_cache.len()
    }

    /// Total cached plan hits across this pipeline's lifetime.
    pub fn plan_cache_hits(&self) -> u64 {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.plan_cache_hits
    }

    /// Total cached plan misses across this pipeline's lifetime.
    pub fn plan_cache_misses(&self) -> u64 {
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.plan_cache_misses
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn model(&self) -> &SteppeH3VideoTransformer {
        &self.model
    }

    #[inline]
    pub fn config(&self) -> &SteppeH3VideoConfig {
        self.model.config()
    }

    /// Precompute source encoder features + phase bias and aligned source latents for one padded
    /// source window `[B, in_channels, T_src, H_pad_src, W_pad_src]`.
    pub fn prepare_source(
        &self,
        padded_src_f32: &[f32],
        shape: [usize; 5],
        mode: SteppeUpscaleMode,
        t_target: usize,
    ) -> Result<PreparedSteppeSource> {
        let [batch, c, t_src, h_src, w_src] = shape;
        let cfg = self.model.config();
        if c != cfg.in_channels || padded_src_f32.len() != batch * c * t_src * h_src * w_src {
            return Err(SteppeH3VideoError::Geometry(format!(
                "prepare_source invalid buffer len {} for shape {shape:?}",
                padded_src_f32.len()
            )));
        }
        let spatial = mode.is_spatial();
        let temporal = mode.is_temporal();
        let h_t = if spatial { h_src * 2 } else { h_src };
        let w_t = if spatial { w_src * 2 } else { w_src };

        let aligned_source_f32 = align_source_f32(padded_src_f32, shape, t_target, h_t, w_t)?;
        let bt_src = batch * t_src;
        let src_btchw = ncthw_to_btchw_f32(padded_src_f32, batch, c, t_src, h_src, w_src);

        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let act_dtype = rt.act_dtype;

        // Stage 1: Frame-batched `SourceEncoder` backbone (up to 4 frames per call) + host PixelShuffle(2).
        let frame_batch_size = 4usize.min(bt_src.max(1));
        let in_frame_elems = c * h_src * w_src;
        let out_frame_elems = cfg.width * h_t * w_t;
        let mut spatial_feats_f32 = Vec::with_capacity(bt_src * out_frame_elems);

        let mut start = 0usize;
        while start < bt_src {
            let chunk_n = (bt_src - start).min(frame_batch_size);
            let slice_f32 = &src_btchw[start * in_frame_elems..(start + chunk_n) * in_frame_elems];
            let in_bytes = encode_f32_slice(slice_f32, act_dtype).map_err(map_author_err)?;
            let out_bytes = rt
                .run_cached(
                    SteppePlanKey::SourceBackbone {
                        chunk_n,
                        h_src,
                        w_src,
                        spatial,
                    },
                    |res, dt| {
                        record_steppe_source_backbone_graph(
                            cfg, chunk_n, h_src, w_src, spatial, dt, res,
                        )
                    },
                    vec![in_bytes],
                    false,
                )
                .map_err(SteppeRunErr::into_err)?;
            let mut feat_f32 = decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
            if spatial {
                feat_f32 = pixel_shuffle_2d_f32(&feat_f32, chunk_n, cfg.width * 4, h_src, w_src, 2)?;
            }
            spatial_feats_f32.extend_from_slice(&feat_f32);
            start += chunk_n;
        }

        // Stage 2: Optional temporal pair interpolation + `temporal_correction` + `output` 1×1 conv.
        let bt_t = batch * t_target;
        let hw_t = h_t * w_t;
        let mut blended_all = vec![0.0_f32; bt_t * out_frame_elems];
        let mut pair_all = if temporal {
            Some(vec![0.0_f32; bt_t * 2 * out_frame_elems])
        } else {
            None
        };

        if temporal {
            let steps = temporal_interpolation(t_src, t_target)?;
            let pair_buf = pair_all.as_mut().expect("pair_all allocated");
            for bi in 0..batch {
                for (ti, st) in steps.iter().enumerate() {
                    let f0 = &spatial_feats_f32
                        [(bi * t_src + st.first) * out_frame_elems..(bi * t_src + st.first + 1) * out_frame_elems];
                    let f1 = &spatial_feats_f32
                        [(bi * t_src + st.second) * out_frame_elems..(bi * t_src + st.second + 1) * out_frame_elems];
                    let b_dst = &mut blended_all
                        [(bi * t_target + ti) * out_frame_elems..(bi * t_target + ti + 1) * out_frame_elems];
                    let p_dst = &mut pair_buf
                        [(bi * t_target + ti) * 2 * out_frame_elems..(bi * t_target + ti + 1) * 2 * out_frame_elems];
                    let w0 = 1.0 - st.weight;
                    let w1 = st.weight;
                    for i in 0..out_frame_elems {
                        b_dst[i] = f0[i] * w0 + f1[i] * w1;
                    }
                    p_dst[..out_frame_elems].copy_from_slice(f0);
                    p_dst[out_frame_elems..].copy_from_slice(f1);
                }
            }
        } else {
            blended_all.copy_from_slice(&spatial_feats_f32);
        }

        let mut source_out_f32 = Vec::with_capacity(bt_t * out_frame_elems);
        let head_batch_size = 4usize.min(bt_t.max(1));
        let mut cursor = 0usize;
        while cursor < bt_t {
            let chunk_n = (bt_t - cursor).min(head_batch_size);
            let b_slice = &blended_all[cursor * out_frame_elems..(cursor + chunk_n) * out_frame_elems];
            let mut payloads = vec![encode_f32_slice(b_slice, act_dtype).map_err(map_author_err)?];
            if let Some(ref p_buf) = pair_all {
                let p_slice = &p_buf[cursor * 2 * out_frame_elems..(cursor + chunk_n) * 2 * out_frame_elems];
                payloads.push(encode_f32_slice(p_slice, act_dtype).map_err(map_author_err)?);
            }
            let out_bytes = rt
                .run_cached(
                    SteppePlanKey::SourceHead {
                        chunk_n,
                        h_t,
                        w_t,
                        temporal,
                    },
                    |res, dt| {
                        record_steppe_source_head_graph(cfg, chunk_n, h_t, w_t, temporal, dt, res)
                    },
                    payloads,
                    false,
                )
                .map_err(SteppeRunErr::into_err)?;
            let chunk_f32 = decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
            source_out_f32.extend_from_slice(&chunk_f32);
            cursor += chunk_n;
        }

        // Add per-frame `phase_embedding[ti % 5]` directly onto NCHW `[B*T_t, width, H_t, W_t]`.
        let phase_tbl = &self.model.host_params().phase_embedding;
        for bi in 0..batch {
            for ti in 0..t_target {
                let phase_row = &phase_tbl[(ti % STEPPE_NUM_PHASES) * cfg.width..((ti % STEPPE_NUM_PHASES) + 1) * cfg.width];
                let frame_off = (bi * t_target + ti) * out_frame_elems;
                for ci in 0..cfg.width {
                    let bias = phase_row[ci];
                    let ch_off = frame_off + ci * hw_t;
                    for p in &mut source_out_f32[ch_off..ch_off + hw_t] {
                        *p += bias;
                    }
                }
            }
        }

        let source_plus_phase_bytes =
            encode_f32_slice(&source_out_f32, act_dtype).map_err(map_author_err)?;

        Ok(PreparedSteppeSource {
            batch,
            t_target,
            h_pad_target: h_t,
            w_pad_target: w_t,
            mode,
            aligned_source_f32,
            source_plus_phase_bytes,
            act_dtype,
        })
    }

    /// Execute one Steppe velocity prediction `v(noisy_ncthw, prepared, sigma, hff, guidance)`
    /// returning FP32 `[B, in_channels, T_target, H_pad_target, W_pad_target]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &self,
        noisy_ncthw_f32: &[f32],
        prepared: &PreparedSteppeSource,
        sigma: f32,
        hff: Option<f32>,
        guidance: f32,
        tiling: SpatialTilingConfig,
        use_cuda_graphs: bool,
    ) -> Result<Vec<f32>> {
        let cfg = self.model.config();
        let (batch, c, t, h, w) = (
            prepared.batch,
            cfg.in_channels,
            prepared.t_target,
            prepared.h_pad_target,
            prepared.w_pad_target,
        );
        let expected = batch * c * t * h * w;
        if noisy_ncthw_f32.len() != expected {
            return Err(SteppeH3VideoError::Geometry(format!(
                "forward_velocity noisy len {} != expected {expected}",
                noisy_ncthw_f32.len()
            )));
        }
        let bt = batch * t;
        let hw = h * w;

        // Validate explicit spatial tiling upfront.
        let (tile_h, tile_w) = tiling.resolve(h, w, cfg.window_size)?;

        // Build stacked NCHW input `[B*T, 2*in_channels, H, W] = cat([noisy, aligned], dim=1)`.
        let noisy_btchw = ncthw_to_btchw_f32(noisy_ncthw_f32, batch, c, t, h, w);
        let aligned_btchw = ncthw_to_btchw_f32(&prepared.aligned_source_f32, batch, c, t, h, w);
        let mut stacked_f32 = Vec::with_capacity(bt * 2 * c * hw);
        for f in 0..bt {
            stacked_f32.extend_from_slice(&noisy_btchw[f * c * hw..(f + 1) * c * hw]);
            stacked_f32.extend_from_slice(&aligned_btchw[f * c * hw..(f + 1) * c * hw]);
        }

        // Precompute RoPE tables (FP32 `[S, head_dim / 2]`).
        let (cos_2d_f32, sin_2d_f32) =
            compute_rope_2d_cos_sin(cfg.window_size, cfg.head_dim, cfg.rope_base);
        let cos_2d_bytes = encode_f32_slice(&cos_2d_f32, DType::F32).map_err(map_author_err)?;
        let sin_2d_bytes = encode_f32_slice(&sin_2d_f32, DType::F32).map_err(map_author_err)?;
        let has_st = (0..cfg.depth).any(|i| cfg.is_spatiotemporal_block(i));
        let rope_3d_bytes = if has_st {
            let (c3, s3) = compute_rope_3d_cos_sin(t, cfg.window_size, cfg.head_dim, cfg.rope_base);
            Some((
                encode_f32_slice(&c3, DType::F32).map_err(map_author_err)?,
                encode_f32_slice(&s3, DType::F32).map_err(map_author_err)?,
            ))
        } else {
            None
        };

        let host_params = self.model.host_params();
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.body_backend.config_mut().enable_cuda_graphs = use_cuda_graphs && self.engine.is_cuda();
        let act_dtype = rt.act_dtype;

        // 1. Conditioning encoder (`[B, condition_dim]`).
        let has_hff = hff.is_some();
        let sigma_sin = sinusoidal_embedding(sigma, 1000.0, cfg.frequency_dim);
        let hff_vec: Vec<f32> = match hff {
            Some(v) => sinusoidal_embedding(v, 1000.0, cfg.frequency_dim),
            None => host_params.null_hff.clone(),
        };
        let m_id = prepared.mode.mode_id();
        let mode_row = &host_params.mode_embedding
            [m_id * cfg.condition_dim..(m_id + 1) * cfg.condition_dim];
        let mut cond_payloads = vec![
            encode_f32_slice(&sigma_sin, act_dtype).map_err(map_author_err)?,
            encode_f32_slice(&hff_vec, act_dtype).map_err(map_author_err)?,
            encode_f32_slice(mode_row, act_dtype).map_err(map_author_err)?,
        ];
        if cfg.guided {
            let g_sin = sinusoidal_embedding(guidance, 1000.0, cfg.frequency_dim);
            cond_payloads.push(encode_f32_slice(&g_sin, act_dtype).map_err(map_author_err)?);
        }
        let cond_1_bytes = rt
            .run_cached(
                SteppePlanKey::Conditioning { has_hff },
                |res, dt| record_steppe_conditioning_graph(cfg, has_hff, dt, res),
                cond_payloads,
                false,
            )
            .map_err(SteppeRunErr::into_err)?;
        let cond_bytes = if batch == 1 {
            cond_1_bytes
        } else {
            let mut rep = Vec::with_capacity(cond_1_bytes.len() * batch);
            for _ in 0..batch {
                rep.extend_from_slice(&cond_1_bytes);
            }
            rep
        };

        // 2. Stem (`input_conv` + `source_plus_phase`) in NCHW -> NHWC `[B*T, H, W, width]`.
        let stacked_bytes = encode_f32_slice(&stacked_f32, act_dtype).map_err(map_author_err)?;
        let stem_nchw_bytes = rt
            .run_cached(
                SteppePlanKey::Stem { bt, h, w },
                |res, dt| record_steppe_stem_graph(cfg, bt, h, w, dt, res),
                vec![stacked_bytes, prepared.source_plus_phase_bytes.clone()],
                false,
            )
            .map_err(SteppeRunErr::into_err)?;
        let stem_nchw_f32 = decode_f32_slice(&stem_nchw_bytes, act_dtype).map_err(map_author_err)?;
        let tokens_nhwc_f32 = nchw_to_nhwc_f32(&stem_nchw_f32, bt, cfg.width, h, w);

        let ones_bc_bytes =
            encode_f32_slice(&vec![1.0_f32; batch * cfg.width], act_dtype).map_err(map_author_err)?;
        let zeros_1c_bytes =
            encode_f32_slice(&vec![0.0_f32; cfg.width], act_dtype).map_err(map_author_err)?;
        let zeros_1f_bytes =
            encode_f32_slice(&vec![0.0_f32; cfg.ffn_dim()], act_dtype).map_err(map_author_err)?;

        // 3. Untiled path (ONE `OpGraph` over all `depth` blocks + head) with automatic tiled
        //    fallback if `InfeasibleFloor` or `LadderExhausted` triggers under tight VRAM.
        if !tiling.is_active_for(h, w) {
            let tokens_bytes =
                encode_f32_slice(&tokens_nhwc_f32, act_dtype).map_err(map_author_err)?;
            let tw_bytes =
                encode_f32_slice(&host_params.temporal_weights, act_dtype).map_err(map_author_err)?;
            let taps_bytes =
                encode_f32_slice(&host_params.ffn_conv_taps, act_dtype).map_err(map_author_err)?;
            let biases_bytes =
                encode_f32_slice(&host_params.ffn_conv_biases, act_dtype).map_err(map_author_err)?;
            let mut body_payloads = vec![
                tokens_bytes,
                cond_bytes.clone(),
                ones_bc_bytes.clone(),
                zeros_1c_bytes.clone(),
                zeros_1f_bytes.clone(),
                cos_2d_bytes.clone(),
                sin_2d_bytes.clone(),
                tw_bytes,
                taps_bytes,
                biases_bytes,
            ];
            if let Some((ref c3, ref s3)) = rope_3d_bytes {
                body_payloads.push(c3.clone());
                body_payloads.push(s3.clone());
            }

            match rt.run_cached(
                SteppePlanKey::BlocksAndHead { batch, t, h, w },
                |res, dt| record_steppe_blocks_and_head_graph(cfg, batch, t, h, w, dt, res),
                body_payloads,
                use_cuda_graphs,
            ) {
                Ok(out_bytes) => {
                    let out_nhwc_f32 =
                        decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
                    return Ok(bthwc_to_ncthw_f32(&out_nhwc_f32, batch, t, h, w, c));
                }
                Err(SteppeRunErr::NeedSmallerTile(_)) if h > cfg.window_size || w > cfg.window_size => {
                    rt.body_backend.drain_and_release_ephemeral();
                    let fb_h = (h / 2)
                        .max(cfg.window_size)
                        / cfg.window_size
                        * cfg.window_size;
                    let fb_w = (w / 2)
                        .max(cfg.window_size)
                        / cfg.window_size
                        * cfg.window_size;
                    return Self::run_tiled_blocks_and_head(
                        &mut rt,
                        cfg,
                        host_params,
                        tokens_nhwc_f32,
                        &cond_bytes,
                        &ones_bc_bytes,
                        &zeros_1c_bytes,
                        &zeros_1f_bytes,
                        &cos_2d_bytes,
                        &sin_2d_bytes,
                        rope_3d_bytes.as_ref(),
                        batch,
                        t,
                        h,
                        w,
                        fb_h,
                        fb_w,
                        use_cuda_graphs,
                    );
                }
                Err(err) => return Err(err.into_err()),
            }
        }

        // 4. Explicit block-level spatial tiling path (exact circular shift + 1-pixel FFN halo).
        Self::run_tiled_blocks_and_head(
            &mut rt,
            cfg,
            host_params,
            tokens_nhwc_f32,
            &cond_bytes,
            &ones_bc_bytes,
            &zeros_1c_bytes,
            &zeros_1f_bytes,
            &cos_2d_bytes,
            &sin_2d_bytes,
            rope_3d_bytes.as_ref(),
            batch,
            t,
            h,
            w,
            tile_h,
            tile_w,
            use_cuda_graphs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiled_blocks_and_head(
        rt: &mut SteppeExecRuntime,
        cfg: &SteppeH3VideoConfig,
        host_params: &crate::model::SteppeHostParams,
        mut tokens: Vec<f32>,
        cond_bytes: &[u8],
        ones_bc_bytes: &[u8],
        zeros_1c_bytes: &[u8],
        zeros_1f_bytes: &[u8],
        cos_2d_bytes: &[u8],
        sin_2d_bytes: &[u8],
        rope_3d_bytes: Option<&(Vec<u8>, Vec<u8>)>,
        batch: usize,
        t: usize,
        h: usize,
        w: usize,
        tile_h: usize,
        tile_w: usize,
        use_cuda_graphs: bool,
    ) -> Result<Vec<f32>> {
        let bt = batch * t;
        let width = cfg.width;
        let ffn_dim = cfg.ffn_dim();
        let act_dtype = rt.act_dtype;

        for idx in 0..cfg.depth {
            let mod_bytes = rt
                .run_cached(
                    SteppePlanKey::BlockMod {
                        block_idx: idx,
                        batch,
                    },
                    |res, dt| record_steppe_block_mod_graph(cfg, idx, batch, dt, res),
                    vec![cond_bytes.to_vec()],
                    false,
                )
                .map_err(SteppeRunErr::into_err)?;

            let tw_slice = &host_params.temporal_weights[idx * 3 * width..(idx + 1) * 3 * width];
            let tw_bytes = encode_f32_slice(tw_slice, act_dtype).map_err(map_author_err)?;

            let shift = cfg.block_shift(idx) as isize;
            let working = if shift != 0 {
                roll_hw_f32(&tokens, [bt, h, w, width], -shift, -shift)?
            } else {
                tokens
            };

            let mut mixed = vec![0.0_f32; bt * h * w * width];
            let is_st = cfg.is_spatiotemporal_block(idx);
            let mut r0 = 0usize;
            while r0 < h {
                let th = tile_h.min(h - r0);
                let mut c0 = 0usize;
                while c0 < w {
                    let tw = tile_w.min(w - c0);
                    let tile_in = extract_bthwc_tile(&working, bt, h, w, width, r0, th, c0, tw);
                    let tile_bytes = encode_f32_slice(&tile_in, act_dtype).map_err(map_author_err)?;
                    let mut payloads = vec![
                        tile_bytes,
                        mod_bytes.clone(),
                        ones_bc_bytes.to_vec(),
                        zeros_1c_bytes.to_vec(),
                        tw_bytes.clone(),
                        cos_2d_bytes.to_vec(),
                        sin_2d_bytes.to_vec(),
                    ];
                    if is_st {
                        let (c3, s3) = rope_3d_bytes.ok_or_else(|| {
                            SteppeH3VideoError::Geometry(
                                "spatiotemporal block missing 3D RoPE tables".into(),
                            )
                        })?;
                        payloads.push(c3.clone());
                        payloads.push(s3.clone());
                    }
                    let out_bytes = rt
                        .run_cached(
                            SteppePlanKey::BlockMixing {
                                block_idx: idx,
                                batch,
                                t,
                                th,
                                tw,
                            },
                            |res, dt| {
                                record_steppe_block_mixing_graph(
                                    cfg, idx, batch, t, th, tw, dt, res,
                                )
                            },
                            payloads,
                            use_cuda_graphs,
                        )
                        .map_err(SteppeRunErr::into_err)?;
                    let out_tile = decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
                    scatter_bthwc_tile(&mut mixed, &out_tile, bt, h, w, width, r0, th, c0, tw);
                    c0 += tw;
                }
                r0 += th;
            }

            let restored = if shift != 0 {
                roll_hw_f32(&mixed, [bt, h, w, width], shift, shift)?
            } else {
                mixed
            };

            let taps_slice =
                &host_params.ffn_conv_taps[idx * 9 * ffn_dim..(idx + 1) * 9 * ffn_dim];
            let bias_slice =
                &host_params.ffn_conv_biases[idx * ffn_dim..(idx + 1) * ffn_dim];
            let taps_bytes = encode_f32_slice(taps_slice, act_dtype).map_err(map_author_err)?;
            let bias_bytes = encode_f32_slice(bias_slice, act_dtype).map_err(map_author_err)?;

            let mut next_tokens = vec![0.0_f32; bt * h * w * width];
            let mut r0 = 0usize;
            while r0 < h {
                let th = tile_h.min(h - r0);
                let r_lo = r0.saturating_sub(1);
                let r_hi = (r0 + th + 1).min(h);
                let halo_h = r_hi - r_lo;
                let crop_top = r0 - r_lo;

                let mut c0 = 0usize;
                while c0 < w {
                    let tw = tile_w.min(w - c0);
                    let c_lo = c0.saturating_sub(1);
                    let c_hi = (c0 + tw + 1).min(w);
                    let halo_w = c_hi - c_lo;
                    let crop_left = c0 - c_lo;

                    let halo_in =
                        extract_bthwc_tile(&restored, bt, h, w, width, r_lo, halo_h, c_lo, halo_w);
                    let core_in =
                        extract_bthwc_tile(&restored, bt, h, w, width, r0, th, c0, tw);
                    let out_bytes = rt
                        .run_cached(
                            SteppePlanKey::BlockFfn {
                                block_idx: idx,
                                batch,
                                t,
                                halo_h,
                                halo_w,
                                crop_top,
                                core_h: th,
                                crop_left,
                                core_w: tw,
                            },
                            |res, dt| {
                                record_steppe_block_ffn_graph(
                                    cfg, idx, batch, t, halo_h, halo_w, crop_top, th, crop_left, tw,
                                    dt, res,
                                )
                            },
                            vec![
                                encode_f32_slice(&halo_in, act_dtype).map_err(map_author_err)?,
                                encode_f32_slice(&core_in, act_dtype).map_err(map_author_err)?,
                                mod_bytes.clone(),
                                ones_bc_bytes.to_vec(),
                                zeros_1f_bytes.to_vec(),
                                taps_bytes.clone(),
                                bias_bytes.clone(),
                            ],
                            use_cuda_graphs,
                        )
                        .map_err(SteppeRunErr::into_err)?;
                    let out_tile = decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
                    scatter_bthwc_tile(&mut next_tokens, &out_tile, bt, h, w, width, r0, th, c0, tw);
                    c0 += tw;
                }
                r0 += th;
            }
            tokens = next_tokens;
        }

        // Pixel-local output head tiled over the exact same `(tile_h, tile_w)` grid.
        let mut out_nhwc = vec![0.0_f32; bt * h * w * cfg.in_channels];
        let mut r0 = 0usize;
        while r0 < h {
            let th = tile_h.min(h - r0);
            let mut c0 = 0usize;
            while c0 < w {
                let tw = tile_w.min(w - c0);
                let tile_in = extract_bthwc_tile(&tokens, bt, h, w, width, r0, th, c0, tw);
                let out_bytes = rt
                    .run_cached(
                        SteppePlanKey::Head {
                            batch,
                            t,
                            h: th,
                            w: tw,
                        },
                        |res, dt| record_steppe_head_graph(cfg, batch, t, th, tw, dt, res),
                        vec![
                            encode_f32_slice(&tile_in, act_dtype).map_err(map_author_err)?,
                            cond_bytes.to_vec(),
                            ones_bc_bytes.to_vec(),
                        ],
                        false,
                    )
                    .map_err(SteppeRunErr::into_err)?;
                let out_tile = decode_f32_slice(&out_bytes, act_dtype).map_err(map_author_err)?;
                scatter_bthwc_tile(
                    &mut out_nhwc,
                    &out_tile,
                    bt,
                    h,
                    w,
                    cfg.in_channels,
                    r0,
                    th,
                    c0,
                    tw,
                );
                c0 += tw;
            }
            r0 += th;
        }

        Ok(bthwc_to_ncthw_f32(&out_nhwc, batch, t, h, w, cfg.in_channels))
    }

    /// Upscale normalized MiniMax-H3 video latents `src_ncthw_f32` of shape
    /// `[batch, in_channels, t_src, h_src, w_src]` according to `opts`.
    pub fn upscale(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
    ) -> Result<SteppeUpscaleResult> {
        self.upscale_with_noise(src_ncthw_f32, shape, opts, None)
    }

    /// Upscale normalized MiniMax-H3 video latents with an optional caller-supplied initial
    /// Gaussian noise tensor (`[batch, in_channels, t_out, h_pad_out, w_pad_out]`).
    pub fn upscale_with_noise(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
        initial_noise: Option<&[f32]>,
    ) -> Result<SteppeUpscaleResult> {
        self.upscale_with_hooks(
            src_ncthw_f32,
            shape,
            opts,
            initial_noise,
            SteppeRunHooks::default(),
        )
    }

    /// Upscale normalized MiniMax-H3 video latents with preemption [`StepYieldGate`] checkpoints,
    /// cooperative cancellation, progress reporting, and `cr-420` parity tap recording.
    pub fn upscale_with_hooks(
        &self,
        src_ncthw_f32: &[f32],
        shape: [usize; 5],
        opts: &SteppeUpscaleOptions,
        initial_noise: Option<&[f32]>,
        mut hooks: SteppeRunHooks<'_>,
    ) -> Result<SteppeUpscaleResult> {
        let [batch, c, t_src, h_src, w_src] = shape;
        let cfg = self.model.config();
        if batch == 0 || c != cfg.in_channels || t_src == 0 || h_src == 0 || w_src == 0 {
            return Err(SteppeH3VideoError::Geometry(format!(
                "invalid Steppe source latent shape {shape:?} (expected in_channels={})",
                cfg.in_channels
            )));
        }
        let expected_src = batch * c * t_src * h_src * w_src;
        if src_ncthw_f32.len() != expected_src {
            return Err(SteppeH3VideoError::Geometry(format!(
                "source latent length {} != shape {shape:?} ({expected_src})",
                src_ncthw_f32.len()
            )));
        }

        let mode = opts.upscale_mode;
        let sampler_sched = opts.resolve_sampler_schedule(cfg)?;
        let steps = sampler_sched.steps;
        let sigmas = &sampler_sched.sigmas;
        let windows = plan_temporal_windows(t_src, mode.is_temporal(), opts.temporal_tiling)?;
        let t_out = target_frame_count(t_src, mode.is_temporal())?;
        let h_out = if mode.is_spatial() { h_src * 2 } else { h_src };
        let w_out = if mode.is_spatial() { w_src * 2 } else { w_src };

        let (pad_h_src, pad_w_src) =
            source_spatial_padding(h_src, w_src, mode.is_spatial(), cfg.window_size);
        let h_pad_src = h_src + pad_h_src;
        let w_pad_src = w_src + pad_w_src;
        let h_pad_out = if mode.is_spatial() { h_pad_src * 2 } else { h_pad_src };
        let w_pad_out = if mode.is_spatial() { w_pad_src * 2 } else { w_pad_src };

        // Validate explicit spatial tiling upfront before any compute.
        let _ = opts
            .spatial_tiling
            .resolve(h_pad_out, w_pad_out, cfg.window_size)?;

        // Clip-wide initial Gaussian noise `[batch, c, t_out, h_pad_out, w_pad_out]`.
        let noise_numel = batch * c * t_out * h_pad_out * w_pad_out;
        let clip_noise: Vec<f32> = match initial_noise {
            Some(buf) => {
                if buf.len() != noise_numel {
                    return Err(SteppeH3VideoError::Geometry(format!(
                        "initial_noise length {} != expected {noise_numel} ([{batch},{c},{t_out},{h_pad_out},{w_pad_out}])",
                        buf.len()
                    )));
                }
                buf.to_vec()
            }
            None => sample_gaussian_f32(noise_numel, opts.seed, opts.noise_scale),
        };
        if let Some(ref mut on_tap) = hooks.on_tap {
            on_tap(
                "initial_noise",
                None,
                vec![batch, c, t_out, h_pad_out, w_pad_out],
                &clip_noise,
            );
        }

        // Reset per-run telemetry counters.
        {
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.last_residency_modes.clear();
            rt.last_step_downs = 0;
        }

        let (res_mean, res_std) = self.model.residual_stats().for_mode(mode);
        let mut out_full = vec![0.0_f32; batch * c * t_out * h_out * w_out];
        let total_global_steps = windows.len().saturating_mul(steps);
        let mut global_step: usize = 0;
        let _yield_loop_guard = hooks.yield_gate.as_ref().map(|g| g.enter_loop());

        for win in &windows {
            if hooks
                .cancel
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return Err(SteppeH3VideoError::Strassen(strassen::Error::Cancelled));
            }
            let t_s_win = win.src_len();
            let t_t_win = win.target_len();

            let src_win_host = slice_frames_ncthw(
                src_ncthw_f32,
                batch,
                c,
                t_src,
                h_src,
                w_src,
                win.src_start,
                t_s_win,
            );
            let padded_src_f32 = replicate_pad_2d_f32(
                &src_win_host,
                [batch, c, t_s_win, h_src, w_src],
                pad_h_src,
                pad_w_src,
            )?;
            let prepared = self.prepare_source(
                &padded_src_f32,
                [batch, c, t_s_win, h_pad_src, w_pad_src],
                mode,
                t_t_win,
            )?;

            let mut sample_f32 = slice_frames_ncthw(
                &clip_noise,
                batch,
                c,
                t_out,
                h_pad_out,
                w_pad_out,
                win.target_start,
                t_t_win,
            );

            let eff_hff = opts.hff.filter(|&v| v >= 0.0);
            let run_cfg = opts.sampling_mode == SteppeMode::Base
                && !cfg.guided
                && (opts.guidance - 1.0).abs() > 1e-6
                && eff_hff.is_some();

            // Rectified-flow Euler sampler loop in FP32 latent state.
            for step_idx in 0..steps {
                if hooks
                    .cancel
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    return Err(SteppeH3VideoError::Strassen(strassen::Error::Cancelled));
                }
                let sigma = sigmas[step_idx];
                let next_sigma = sigmas[step_idx + 1];
                let dt = next_sigma - sigma;

                let vel_f32 = if run_cfg {
                    let v_pos = self.forward_velocity(
                        &sample_f32,
                        &prepared,
                        sigma,
                        eff_hff,
                        1.0,
                        opts.spatial_tiling,
                        opts.use_cuda_graphs,
                    )?;
                    let v_neg = self.forward_velocity(
                        &sample_f32,
                        &prepared,
                        sigma,
                        None,
                        1.0,
                        opts.spatial_tiling,
                        opts.use_cuda_graphs,
                    )?;
                    let mut blended = vec![0.0_f32; v_pos.len()];
                    cfg_blend_slice_f32(
                        CfgArgs {
                            cond: v_pos.as_slice(),
                            uncond: v_neg.as_slice(),
                            scale: opts.guidance,
                        },
                        &mut blended,
                    )?;
                    blended
                } else {
                    self.forward_velocity(
                        &sample_f32,
                        &prepared,
                        sigma,
                        eff_hff,
                        opts.guidance,
                        opts.spatial_tiling,
                        opts.use_cuda_graphs,
                    )?
                };

                for (s_val, &v_val) in sample_f32.iter_mut().zip(vel_f32.iter()) {
                    *s_val += dt * v_val;
                }

                let step_zero_based = global_step;
                global_step = global_step.saturating_add(1);
                if let Some(ref mut on_tap) = hooks.on_tap {
                    on_tap(
                        "denoise_step",
                        Some(step_zero_based),
                        vec![batch, c, t_t_win, h_pad_out, w_pad_out],
                        &sample_f32,
                    );
                }
                if let Some(ref mut on_step) = hooks.on_step {
                    on_step(global_step, total_global_steps, f64::from(sigma));
                }
                if let Some(ref gate) = hooks.yield_gate
                    && global_step < total_global_steps
                {
                    gate.maybe_yield_at_step_boundary(
                        step_zero_based,
                        hooks.cancel,
                        || {
                            self.drain_ephemeral();
                            Ok(0)
                        },
                        || Ok(()),
                    )?;
                }
            }

            // FP32 residual reconstruction + spatial crop back to (h_out, w_out) + window merge.
            let hw_pad = h_pad_out * w_pad_out;
            let hw_out = h_out * w_out;
            for bi in 0..batch {
                for ci in 0..c {
                    let mean_c = res_mean[ci];
                    let std_c = res_std[ci];
                    let src_bc = (bi * c + ci) * t_t_win * hw_pad;
                    let dst_bc = (bi * c + ci) * t_out * hw_out;

                    for ti in 0..t_t_win {
                        let global_t = win.target_start + ti;
                        if ti < win.keep_from && !opts.temporal_tiling.blend_overlap {
                            continue;
                        }
                        let alpha = if ti < win.keep_from && opts.temporal_tiling.blend_overlap {
                            ((ti + 1) as f32) / ((win.keep_from + 1) as f32)
                        } else {
                            1.0
                        };
                        let src_t_base = src_bc + ti * hw_pad;
                        let dst_t_base = dst_bc + global_t * hw_out;
                        for y in 0..h_out {
                            let src_row = src_t_base + y * w_pad_out;
                            let dst_row = dst_t_base + y * w_out;
                            for x in 0..w_out {
                                let idx = src_row + x;
                                let recon = prepared.aligned_source_f32[idx]
                                    + mean_c
                                    + std_c * sample_f32[idx];
                                if alpha >= 1.0 {
                                    out_full[dst_row + x] = recon;
                                } else {
                                    out_full[dst_row + x] =
                                        out_full[dst_row + x] * (1.0 - alpha) + recon * alpha;
                                }
                            }
                        }
                    }
                }
            }
        }

        drop(_yield_loop_guard);
        if let Some(ref mut on_tap) = hooks.on_tap {
            on_tap(
                "final_latents",
                None,
                vec![batch, c, t_out, h_out, w_out],
                &out_full,
            );
        }

        let pixel_frames_out = pixel_frames_of(t_out)?;
        Ok(SteppeUpscaleResult {
            latents_f32: out_full,
            batch,
            channels: c,
            t_out,
            h_out,
            w_out,
            pixel_frames_out,
            mode,
            steps,
            num_temporal_windows: windows.len(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_bthwc_tile(
    buf: &[f32],
    bt: usize,
    h: usize,
    w: usize,
    c: usize,
    r0: usize,
    th: usize,
    c0: usize,
    tw: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; bt * th * tw * c];
    let row_elems = tw * c;
    for fi in 0..bt {
        for r in 0..th {
            let src_off = ((fi * h + (r0 + r)) * w + c0) * c;
            let dst_off = (fi * th + r) * row_elems;
            out[dst_off..dst_off + row_elems].copy_from_slice(&buf[src_off..src_off + row_elems]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_bthwc_tile(
    dst: &mut [f32],
    tile: &[f32],
    bt: usize,
    h: usize,
    w: usize,
    c: usize,
    r0: usize,
    th: usize,
    c0: usize,
    tw: usize,
) {
    let row_elems = tw * c;
    for fi in 0..bt {
        for r in 0..th {
            let src_off = (fi * th + r) * row_elems;
            let dst_off = ((fi * h + (r0 + r)) * w + c0) * c;
            dst[dst_off..dst_off + row_elems].copy_from_slice(&tile[src_off..src_off + row_elems]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn slice_frames_ncthw(
    buf: &[f32],
    batch: usize,
    c: usize,
    t_total: usize,
    h: usize,
    w: usize,
    t_start: usize,
    t_len: usize,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0_f32; batch * c * t_len * hw];
    for bi in 0..batch {
        for ci in 0..c {
            let src_bc = (bi * c + ci) * t_total * hw;
            let dst_bc = (bi * c + ci) * t_len * hw;
            let src_start = src_bc + t_start * hw;
            let copy_len = t_len * hw;
            out[dst_bc..dst_bc + copy_len].copy_from_slice(&buf[src_start..src_start + copy_len]);
        }
    }
    out
}

/// Deterministic Box-Muller standard normal sampler (SplitMix64 PRNG) scaled by `noise_scale`.
pub(crate) fn sample_gaussian_f32(n: usize, seed: u64, noise_scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        let bits = next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32 * noise_scale);
        if out.len() < n {
            out.push((r * theta.sin()) as f32 * noise_scale);
        }
    }
    out
}
