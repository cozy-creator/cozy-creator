//! Strassen v1 [`ModelPlugin`] and warm [`ModelSession`] for **`TensorForger/Steppe-H3-Video`**
//! (`cr-408` Wave 3B).
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![deny(unused_variables)]`, and
//! `#![deny(clippy::rest_pat_in_fully_bound_structs)]`, zero `cozy-runtime` dependency, and zero
//! hand-rolled VRAM estimation formulas (Stage-1 [`DryRunTape`] + [`DynamicBound`] + [`GraphKey`]).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cozy_plugin_spec::{
    EntrypointSpec, ModelInputs, ModelOutput, ModelSpec, OutputKind, PromptingSpec, RuntimeKind,
    SlotKind, SlotSpec, TextArtifact, entrypoint_spec,
};
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen::noise::Noise;
use strassen::plan::{DryRunTape, DynamicBound, TapeOp};
use strassen::tensor::DType;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    WeightSlots,
};

use crate::config::{
    STEPPE_H3_SPATIAL_COMPRESSION, SteppeH3VideoConfig, SteppeUpscaleMode,
    source_spatial_padding, target_frame_count,
};
#[cfg(feature = "cuda")]
use crate::config::looks_like_steppe_h3_video_component;
use crate::model::SpatialTilingConfig;
#[cfg(feature = "cuda")]
use crate::model::SteppeH3VideoTransformer;
use crate::pipeline::{
    SteppeH3VideoPipeline, SteppeMode, SteppeRunHooks, SteppeUpscaleOptions, SteppeUpscaleResult,
    TemporalTilingConfig, plan_temporal_windows, sample_gaussian_f32,
};

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Resource key under [`WeightSlots`] carrying source MiniMax-H3 video latents `[B, 24, T, H, W]`.
pub const STEPPE_LATENT_INPUT_RESOURCE_KEY: &str = "steppe_h3_video.latent_input";

/// Resource key under [`WeightSlots`] optionally capturing the raw [`SteppeUpscaleResult`].
pub const STEPPE_LATENT_OUTPUT_RESOURCE_KEY: &str = "steppe_h3_video.latent_output";

/// In-memory MiniMax-H3 latent input passed into [`SteppeH3VideoPlugin::run`] via
/// [`WeightSlots::insert_resource`] under [`STEPPE_LATENT_INPUT_RESOURCE_KEY`].
#[derive(Debug, Clone)]
pub struct SteppeLatentInput {
    pub latents_f32: Vec<f32>,
    pub shape: [usize; 5],
}

/// Shared output slot passed via [`WeightSlots::insert_resource`] under
/// [`STEPPE_LATENT_OUTPUT_RESOURCE_KEY`] so callers receive the upscaled FP32 latents without
/// serializing multi-hundred-megabyte tensors through JSON.
#[derive(Debug, Default)]
pub struct SteppeLatentOutputSlot(pub Mutex<Option<SteppeUpscaleResult>>);

impl SteppeLatentOutputSlot {
    pub fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub fn take(&self) -> Option<SteppeUpscaleResult> {
        self.0.lock().ok().and_then(|mut guard| guard.take())
    }
}

/// Noise generator selector preserving legacy SplitMix64 default parity while supporting
/// `strassen::toolkit::noise::Noise::torch_cpu` (`cr-408`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SteppeNoiseSource {
    /// Legacy SplitMix64 Box-Muller sampler matching `SteppeH3VideoPipeline::upscale` bit-for-bit.
    #[default]
    SplitMix64,
    /// PyTorch CPU MT19937 Box-Muller sampler via `strassen::toolkit::noise::Noise::torch_cpu`.
    TorchCpu,
}

impl SteppeNoiseSource {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "splitmix64" | "legacy" => Ok(Self::SplitMix64),
            "torch_cpu" | "torch" | "mt19937" => Ok(Self::TorchCpu),
            other => Err(ModelError::InvalidInput(format!(
                "unsupported Steppe-H3-Video `noise_rng` {other:?} (expected `splitmix64` or `torch_cpu`)"
            ))),
        }
    }

    pub fn sample_f32(self, count: usize, seed: u64, noise_scale: f32) -> Vec<f32> {
        match self {
            Self::SplitMix64 => sample_gaussian_f32(count, seed, noise_scale),
            Self::TorchCpu => {
                let mut rng = Noise::torch_cpu(seed);
                let mut out = rng.randn_f32(count);
                if (noise_scale - 1.0).abs() > f32::EPSILON {
                    for v in &mut out {
                        *v *= noise_scale;
                    }
                }
                out
            }
        }
    }
}

/// Single-source-of-truth typed wire inputs for `steppe-h3-video/upscale`.
#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "TensorForger/Steppe-H3-Video 259.9M shifted-window DiT latent 2x spatial / 2x temporal / 2x+2x spatiotemporal upscaler for MiniMax-H3 video latents."
)]
pub struct SteppeH3VideoUpscaleInputs {
    #[cozy(choices("spatial", "temporal", "spatiotemporal"), default = "spatial")]
    pub mode: String,
    #[cozy(choices("auto", "guided_4step", "base"), default = "auto")]
    pub sampling_mode: String,
    #[cozy(range(1..=100), alias = "num_inference_steps")]
    pub steps: Option<i64>,
    #[cozy(range(0.1..=20.0))]
    pub shift: Option<f64>,
    #[cozy(range(0.0..=1.0))]
    pub hff: Option<f64>,
    #[cozy(default = 1.0, range(0.0..=30.0), alias = "guidance_scale")]
    pub guidance: f64,
    #[cozy(default = 1.0, range(0.01..=10.0))]
    pub noise_scale: f64,
    #[cozy(default = 42)]
    pub seed: u64,
    #[cozy(range(8..=512))]
    pub tile_rows: Option<i64>,
    #[cozy(range(8..=512))]
    pub tile_cols: Option<i64>,
    #[cozy(default = 12, range(0..=127))]
    pub temporal_window_frames: i64,
    #[cozy(default = 5, range(0..=62))]
    pub temporal_context_frames: i64,
    #[cozy(default = true)]
    pub blend_temporal_overlap: bool,
    #[cozy(default = true)]
    pub use_cuda_graphs: bool,
    #[cozy(choices("splitmix64", "torch_cpu"), default = "splitmix64")]
    pub noise_rng: String,
}

const STEPPE_SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Upsampler,
    required: true,
    default_ref: Some("tensorforger/steppe-h3-video-259m-4step@0.1.0"),
    class: Some("SteppeH3Video"),
    components: &["upscaler"],
    component_use: &[("upscale", &["upscaler"])],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

const STEPPE_ENTRYPOINTS: &[EntrypointSpec] =
    &[entrypoint_spec::<SteppeH3VideoUpscaleInputs>(OutputKind::Text)
        .with_slots(STEPPE_SLOTS)
        .with_module("steppe_h3_video")
        .with_memoize(true, &["seed"])];

/// Canonical static [`ModelSpec`] for `_/steppe-h3-video`.
pub const STEPPE_H3_VIDEO_SPEC: ModelSpec = ModelSpec {
    id: "_/steppe-h3-video",
    aliases: &["_/steppe_h3_video", "_/steppe-h3"],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-18T00:00:00Z",
    title: "Steppe-H3-Video",
    summary: "TensorForger/Steppe-H3-Video 259.9M shifted-window DiT latent 2x spatial / 2x temporal upscaler for MiniMax-H3",
    runtime: RuntimeKind::Strassen,
    family: "steppe-h3-video",
    application: "steppe_h3_video:app",
    entrypoints: STEPPE_ENTRYPOINTS,
    slots: STEPPE_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "none",
        edit_first: false,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: &[],
    recipes: &[],
    retired_fields: &[],
};

fn parse_upscale_mode(raw: &str) -> Result<SteppeUpscaleMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "spatial" | "2x_spatial" => Ok(SteppeUpscaleMode::Spatial),
        "temporal" | "2x_temporal" => Ok(SteppeUpscaleMode::Temporal),
        "spatiotemporal" | "both" => Ok(SteppeUpscaleMode::Spatiotemporal),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported Steppe-H3-Video `mode` {other:?} (expected `spatial`, `temporal`, or `spatiotemporal`)"
        ))),
    }
}

fn resolve_sampling_mode(raw: &str, model_guided: bool) -> Result<SteppeMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(if model_guided {
            SteppeMode::Fast4Step
        } else {
            SteppeMode::Base
        }),
        "guided_4step" | "4step" | "fast4step" => Ok(SteppeMode::Fast4Step),
        "base" => Ok(SteppeMode::Base),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported Steppe-H3-Video `sampling_mode` {other:?} (expected `auto`, `guided_4step`, or `base`)"
        ))),
    }
}

#[derive(Debug, Clone)]
struct NormalizedSteppeRequest {
    mode: SteppeUpscaleMode,
    sampling_mode_raw: String,
    steps: Option<usize>,
    shift: Option<f64>,
    hff: Option<f32>,
    guidance: f32,
    noise_scale: f32,
    seed: u64,
    spatial_tiling: SpatialTilingConfig,
    temporal_tiling: TemporalTilingConfig,
    use_cuda_graphs: bool,
    noise_rng: SteppeNoiseSource,
}

fn consume_upscale_inputs(inputs: SteppeH3VideoUpscaleInputs) -> Result<NormalizedSteppeRequest> {
    let SteppeH3VideoUpscaleInputsFields {
        mode,
        sampling_mode,
        steps,
        shift,
        hff,
        guidance,
        noise_scale,
        seed,
        tile_rows,
        tile_cols,
        temporal_window_frames,
        temporal_context_frames,
        blend_temporal_overlap,
        use_cuda_graphs,
        noise_rng,
    } = inputs.into_fields();

    let mode = parse_upscale_mode(&mode)?;
    let noise_rng = SteppeNoiseSource::parse(&noise_rng)?;
    let steps = steps.map(|s| s as usize);
    let hff = hff.map(|v| v as f32);
    let spatial_tiling = match (tile_rows, tile_cols) {
        (Some(tr), Some(tc)) => SpatialTilingConfig::new(tr as usize, tc as usize),
        (Some(tr), None) => SpatialTilingConfig::new(tr as usize, tr as usize),
        (None, Some(tc)) => SpatialTilingConfig::new(tc as usize, tc as usize),
        (None, None) => SpatialTilingConfig::untiled(),
    };
    let temporal_tiling = TemporalTilingConfig {
        window_frames: temporal_window_frames as usize,
        context_frames: temporal_context_frames as usize,
        blend_overlap: blend_temporal_overlap,
    };

    Ok(NormalizedSteppeRequest {
        mode,
        sampling_mode_raw: sampling_mode,
        steps,
        shift,
        hff,
        guidance: guidance as f32,
        noise_scale: noise_scale as f32,
        seed,
        spatial_tiling,
        temporal_tiling,
        use_cuda_graphs,
        noise_rng,
    })
}

/// Build a Stage-1 [`DryRunTape`] capturing Steppe-H3-Video's exact tensor geometry, spatial tile
/// bound (`DynamicBound::TilePlanBound`), temporal windowing, and Base HFF-CFG regime transition
/// (`DynamicBound::RegimeTransition`) with zero hand-rolled VRAM formulas (`cr-415`).
pub fn build_steppe_dry_run_tape(
    cfg: &SteppeH3VideoConfig,
    src_shape: [usize; 5],
    opts: &SteppeUpscaleOptions,
    dtype: DType,
) -> Result<DryRunTape> {
    let [batch, c, t_src, h_src, w_src] = src_shape;
    let mode = opts.upscale_mode;
    let windows = plan_temporal_windows(t_src, mode.is_temporal(), opts.temporal_tiling)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    let t_win = windows.iter().map(|w| w.target_len()).max().unwrap_or(t_src);
    let (pad_h_src, pad_w_src) =
        source_spatial_padding(h_src, w_src, mode.is_spatial(), cfg.window_size);
    let h_pad_src = h_src + pad_h_src;
    let w_pad_src = w_src + pad_w_src;
    let h_pad_out = if mode.is_spatial() {
        h_pad_src * 2
    } else {
        h_pad_src
    };
    let w_pad_out = if mode.is_spatial() {
        w_pad_src * 2
    } else {
        w_pad_src
    };
    let (tile_h, tile_w) = opts
        .spatial_tiling
        .resolve(h_pad_out, w_pad_out, cfg.window_size)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

    let mut tape = DryRunTape::new("steppe_h3_video_upscale");

    // Op 0: SourceEncoder (2-block residual + PixelShuffle(2) + temporal alignment).
    let src_win_shape = vec![batch, c, t_src.min(t_win), h_pad_src, w_pad_src];
    let enc_shape = vec![batch, c, t_win, h_pad_out, w_pad_out];
    let op_src = tape.record_op(TapeOp::new(
        "source_encoder",
        vec![src_win_shape],
        vec![enc_shape.clone()],
        dtype,
    ));

    // Op 1: DiT shifted-window velocity step with explicit spatial tiling bound.
    let tiles_y = h_pad_out.div_ceil(tile_h.max(1));
    let tiles_x = w_pad_out.div_ceil(tile_w.max(1));
    let max_tiles = tiles_y.saturating_mul(tiles_x).max(1);
    let tile_tokens = (batch * t_win * tile_h * tile_w) as u64;
    let elem_bytes = dtype.byte_size() as u64;
    let tile_activation_bytes = tile_tokens
        .saturating_mul(cfg.width as u64)
        .saturating_mul(elem_bytes);
    // 1-pixel neighbor halo for depthwise 3x3 FFN conv across tile borders.
    let spatial_overlap_bytes = (batch as u64)
        .saturating_mul(t_win as u64)
        .saturating_mul((2 * (tile_h + tile_w + 2)) as u64)
        .saturating_mul(cfg.width as u64)
        .saturating_mul(elem_bytes);

    let dit_op = TapeOp::new(
        "dit_shifted_window_step",
        vec![
            enc_shape.clone(),
            vec![batch, t_win, tile_h, tile_w, cfg.width],
        ],
        vec![enc_shape.clone()],
        dtype,
    )
    .with_dynamic_bound(DynamicBound::TilePlanBound {
        max_tiles,
        tile_activation_bytes,
        spatial_overlap_bytes,
    })
    .with_vendor_plan(format!(
        "sdpa_win_{}x{}_d{}_t{}",
        cfg.window_size, cfg.window_size, cfg.head_dim, t_win
    ));
    let op_dit = tape.record_op(dit_op);

    // Op 2: Optional Base HFF-CFG dual-pass regime transition + residual reconstruction.
    let run_cfg = opts.sampling_mode == SteppeMode::Base
        && !cfg.guided
        && (opts.guidance - 1.0).abs() > 1e-6
        && opts.hff.is_some_and(|v| v >= 0.0);
    let latent_f32_bytes = (batch * c * t_win * h_pad_out * w_pad_out * 4) as u64;
    let mut recon_op = TapeOp::new(
        "residual_reconstruct",
        vec![enc_shape.clone(), enc_shape],
        vec![vec![
            batch,
            c,
            t_win,
            if mode.is_spatial() { h_src * 2 } else { h_src },
            if mode.is_spatial() { w_src * 2 } else { w_src },
        ]],
        DType::F32,
    )
    .with_release_after(op_dit + 1);
    if run_cfg {
        recon_op = recon_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "base_hff_cfg".to_owned(),
            transition_step: 0,
            worst_case_batch: 2,
            extra_bytes: latent_f32_bytes,
        });
    } else if windows.len() > 1 {
        recon_op = recon_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: format!("temporal_windows_{}", windows.len()),
            transition_step: 0,
            worst_case_batch: 1,
            extra_bytes: latent_f32_bytes,
        });
    }
    let op_recon = tape.record_op(recon_op);
    tape.record_transfer("latent_window_h2d", latent_f32_bytes, op_src, op_recon);
    tape.set_persistent_bytes(latent_f32_bytes);

    Ok(tape)
}

/// Build a structural [`GraphKey`] (`cr-416`) that automatically invalidates across spatial
/// resolution, temporal window length, upscale mode, sampling mode, tile geometry, dtype, or
/// model instance changes.
#[allow(clippy::too_many_arguments)]
pub fn build_steppe_graph_key(
    model_instance_id: u64,
    block_idx: usize,
    phase: u16,
    shape: [usize; 5],
    mode: SteppeUpscaleMode,
    sampling_mode: SteppeMode,
    tile_hw: (usize, usize),
    dtype: DType,
    use_cfg: bool,
) -> Result<GraphKey> {
    let [batch, c, t_win, h_pad, w_pad] = shape;
    let mode_tag = match mode {
        SteppeUpscaleMode::Spatial => 0u32,
        SteppeUpscaleMode::Temporal => 1u32,
        SteppeUpscaleMode::Spatiotemporal => 2u32,
    };
    let regime = ExecutionRegime::new(format!(
        "steppe:{:?}:{:?}:cfg={use_cfg}:tile={}x{}",
        mode, sampling_mode, tile_hw.0, tile_hw.1
    ))
    .with_segments(vec![
        RefSegmentMeta {
            role_tag: mode_tag,
            token_len: t_win,
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 0x5449_4C45, // "TILE"
            token_len: tile_hw.0 * tile_hw.1,
            start_offset: h_pad * w_pad,
        },
    ]);
    let io_sig = TensorSig::from_contiguous(&[batch, c, t_win, h_pad, w_pad], dtype, 0)?;
    Ok(GraphKey::builder(block_idx, phase)
        .model_instance_id(model_instance_id)
        .regime(&regime)
        .io_sigs(vec![io_sig])
        .captured_scalars_f32(&[
            mode_tag as f32,
            t_win as f32,
            h_pad as f32,
            w_pad as f32,
            tile_hw.0 as f32,
            tile_hw.1 as f32,
            if use_cfg { 1.0 } else { 0.0 },
        ])
        .build())
}

/// Warm resident Steppe-H3-Video session owned by `ConstructionWarmCache`.
///
/// Field drop order invariant: `pipeline` drops BEFORE `engine` so device allocations are freed
/// while the CUDA context is still live.
pub struct SteppeH3VideoSession {
    instance_id: u64,
    pipeline: SteppeH3VideoPipeline,
    // Declared LAST so `Engine` outlives `SteppeH3VideoPipeline` weight tensors on Drop.
    engine: Arc<Engine>,
}

impl SteppeH3VideoSession {
    /// Wrap a pre-constructed [`SteppeH3VideoPipeline`] into a warm [`ModelSession`].
    pub fn from_pipeline(pipeline: SteppeH3VideoPipeline) -> Self {
        let engine = Arc::clone(pipeline.engine());
        Self {
            instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            pipeline,
            engine,
        }
    }

    /// Load a [`SteppeH3VideoSession`] from `engine` and `weights` (`"upscaler"` or `"transformer"`).
    pub fn load(engine: Arc<Engine>, weights: &WeightSlots) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let (slot_name, ckpt) = ["upscaler", "latent_upscaler", "transformer"]
                .into_iter()
                .find_map(|name| weights.checkpoint(name).map(|c| (name, Arc::clone(c))))
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Steppe-H3-Video requires an `upscaler` (or `transformer`) checkpoint slot"
                            .into(),
                    )
                })?;

            let comp_name = weights
                .component_name(slot_name)
                .filter(|name| ckpt.header().component(name).is_some())
                .or_else(|| {
                    ["upscaler", "latent_upscaler", "transformer"]
                        .into_iter()
                        .find(|name| ckpt.header().component(name).is_some())
                })
                .or_else(|| {
                    ckpt.header()
                        .components()
                        .iter()
                        .find(|comp| looks_like_steppe_h3_video_component(comp))
                        .map(|comp| comp.name.as_str())
                })
                .ok_or_else(|| {
                    ModelError::Weights(
                        "Steppe-H3-Video checkpoint does not contain a recognized `upscaler` component"
                            .into(),
                    )
                })?
                .to_owned();

            let comp = ckpt.header().component(&comp_name).ok_or_else(|| {
                ModelError::Weights(format!(
                    "Steppe-H3-Video component `{comp_name}` vanished from checkpoint header"
                ))
            })?;
            let cfg = SteppeH3VideoConfig::from_component(comp)
                .map_err(|e| ModelError::Weights(e.to_string()))?;

            let quant_policy = weights
                .resource::<QuantPolicy>("quant_policy")
                .map(|p| (*p).clone())
                .unwrap_or_else(QuantPolicy::auto);
            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                ckpt,
                &comp_name,
                quant_policy,
            )?;
            let model = SteppeH3VideoTransformer::load(cfg, &loader)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let pipeline = SteppeH3VideoPipeline::new(Arc::clone(&engine), model);

            Ok(Self {
                instance_id: NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
                pipeline,
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, weights);
            Err(ModelError::Execution(
                "Steppe-H3-Video checkpoint loading requires a CUDA build (`steppe-h3-video/cuda`)"
                    .into(),
            ))
        }
    }

    #[inline]
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    #[inline]
    pub fn pipeline(&self) -> &SteppeH3VideoPipeline {
        &self.pipeline
    }
}

impl ModelSession for SteppeH3VideoSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **`TensorForger/Steppe-H3-Video`**.
#[derive(Debug, Default, Clone, Copy)]
pub struct SteppeH3VideoPlugin;

impl SteppeH3VideoPlugin {
    pub const fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedSteppeRequest,
    ) -> Result<ModelOutput> {
        let latent_in = ctx
            .weights()
            .resource::<SteppeLatentInput>(STEPPE_LATENT_INPUT_RESOURCE_KEY)
            .ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "Steppe-H3-Video requires source latents attached under WeightSlots resource `{STEPPE_LATENT_INPUT_RESOURCE_KEY}`"
                ))
            })?;

        let has_session = ctx.session_mut().is_some();
        if !has_session {
            let loaded = SteppeH3VideoSession::load(Arc::clone(ctx.engine()), ctx.weights())?;
            ctx.set_local_session(Box::new(loaded));
        }

        let (instance_id, cfg, dtype) = {
            let sess = ctx
                .session_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<SteppeH3VideoSession>())
                .ok_or_else(|| {
                    ModelError::Execution("expected SteppeH3VideoSession on RunCtx".into())
                })?;
            let dtype = if sess.engine.is_cuda() {
                DType::Bf16
            } else {
                DType::F32
            };
            (sess.instance_id, sess.pipeline.config().clone(), dtype)
        };

        let sampling_mode = resolve_sampling_mode(&req.sampling_mode_raw, cfg.guided)?;
        let opts = SteppeUpscaleOptions {
            upscale_mode: req.mode,
            sampling_mode,
            steps: req.steps,
            shift: req.shift,
            hff: req.hff,
            guidance: req.guidance,
            noise_scale: req.noise_scale,
            seed: req.seed,
            spatial_tiling: req.spatial_tiling,
            temporal_tiling: req.temporal_tiling,
            use_cuda_graphs: req.use_cuda_graphs,
        };

        let [batch, c, t_src, h_src, w_src] = latent_in.shape;
        let t_out = target_frame_count(t_src, req.mode.is_temporal())
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        let (pad_h_src, pad_w_src) =
            source_spatial_padding(h_src, w_src, req.mode.is_spatial(), cfg.window_size);
        let h_pad_out = if req.mode.is_spatial() {
            (h_src + pad_h_src) * 2
        } else {
            h_src + pad_h_src
        };
        let w_pad_out = if req.mode.is_spatial() {
            (w_src + pad_w_src) * 2
        } else {
            w_src + pad_w_src
        };
        let tile_hw = opts
            .spatial_tiling
            .resolve(h_pad_out, w_pad_out, cfg.window_size)
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;

        // Build Stage-1 DryRunTape and structural GraphKey for planning & telemetry parity.
        let tape = build_steppe_dry_run_tape(&cfg, latent_in.shape, &opts, dtype)?;
        let use_cfg = opts.sampling_mode == SteppeMode::Base
            && !cfg.guided
            && (opts.guidance - 1.0).abs() > 1e-6
            && opts.hff.is_some_and(|v| v >= 0.0);
        let graph_key = build_steppe_graph_key(
            instance_id,
            0,
            0,
            [batch, c, t_out, h_pad_out, w_pad_out],
            req.mode,
            sampling_mode,
            tile_hw,
            dtype,
            use_cfg,
        )?;

        let noise_numel = batch * c * t_out * h_pad_out * w_pad_out;
        let initial_noise = req.noise_rng.sample_f32(noise_numel, req.seed, req.noise_scale);

        ctx.set_stage("upscaling_latents");
        let yield_gate = ctx.yield_gate().cloned();
        let cancel = Arc::clone(ctx.cancellation());

        let result = {
            let (sess_opt, sink, taps) = ctx.split_session_sink_and_taps_mut();
            let sess = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<SteppeH3VideoSession>())
                .ok_or_else(|| {
                    ModelError::Execution("expected SteppeH3VideoSession on RunCtx".into())
                })?;

            let mut on_step = |step: usize, total: usize, sigma: f64| {
                sink.on_progress(step, total, Some(sigma));
            };
            let taps_enabled = taps.is_enabled();
            let mut on_tap =
                |name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]| {
                    taps.record_f32(name, step, shape, values);
                };

            let hooks = SteppeRunHooks {
                yield_gate,
                cancel: Some(cancel.as_ref()),
                on_step: Some(&mut on_step),
                on_tap: taps_enabled.then_some(&mut on_tap),
            };
            sess.pipeline
                .upscale_with_hooks(
                    &latent_in.latents_f32,
                    latent_in.shape,
                    &opts,
                    Some(&initial_noise),
                    hooks,
                )
                .map_err(|err| match err {
                    crate::SteppeH3VideoError::Strassen(strassen::Error::Cancelled) => {
                        ModelError::Cancelled
                    }
                    other => ModelError::Execution(other.to_string()),
                })?
        };

        let summary = json!({
            "batch": result.batch,
            "channels": result.channels,
            "t_out": result.t_out,
            "h_out": result.h_out,
            "w_out": result.w_out,
            "pixel_frames_out": result.pixel_frames_out,
            "mode": format!("{:?}", result.mode).to_ascii_lowercase(),
            "steps": result.steps,
            "num_temporal_windows": result.num_temporal_windows,
            "dry_run_ops": tape.ops.len(),
            "dry_run_fingerprint": tape.op_sequence_fingerprint(),
            "graph_key_fingerprint": graph_key.fingerprint(),
        });

        {
            let meta = ctx.run_meta_mut();
            meta.width = (result.w_out * STEPPE_H3_SPATIAL_COMPRESSION) as u32;
            meta.height = (result.h_out * STEPPE_H3_SPATIAL_COMPRESSION) as u32;
            meta.steps = result.steps;
            meta.guidance_scale = req.guidance;
            meta.seed = req.seed;
            meta.extra_doc_fields
                .insert("steppe_summary".into(), summary.clone());
        }

        if let Some(out_slot) = ctx
            .weights()
            .resource::<SteppeLatentOutputSlot>(STEPPE_LATENT_OUTPUT_RESOURCE_KEY)
            && let Ok(mut guard) = out_slot.0.lock()
        {
            *guard = Some(result);
        }

        Ok(ModelOutput::Text(TextArtifact {
            text: summary.to_string(),
            finish_reason: Some("stop".to_owned()),
            prompt_tokens: None,
            completion_tokens: None,
        }))
    }
}

impl ModelPlugin for SteppeH3VideoPlugin {
    type Inputs = SteppeH3VideoUpscaleInputs;

    fn spec(&self) -> &'static ModelSpec {
        &STEPPE_H3_VIDEO_SPEC
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "upscale" => Some(SteppeH3VideoUpscaleInputs::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(SteppeH3VideoSession::load(engine, weights)?))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let expected = Self::Inputs::ENTRYPOINT;
        if !entrypoint.is_empty() && entrypoint != expected {
            return Err(ModelError::InvalidInput(format!(
                "Steppe-H3-Video plugin does not support entrypoint `{entrypoint}` (expected `{expected}`)"
            )));
        }
        let inputs = Self::Inputs::from_wire_value(payload)?;
        let req = consume_upscale_inputs(inputs)?;
        let mut features = BTreeMap::new();
        features.insert("mode".into(), Value::from(format!("{:?}", req.mode).to_ascii_lowercase()));
        features.insert("sampling_mode".into(), Value::from(req.sampling_mode_raw.clone()));
        features.insert("seed".into(), Value::from(req.seed));
        features.insert("guidance".into(), Value::from(req.guidance));
        if let Some(steps) = req.steps {
            features.insert("steps".into(), Value::from(steps as u64));
        }

        let geometry = Some(DenoiseGeometry::video(
            1280,
            768,
            req.temporal_tiling.window_frames as u32,
        ));

        Ok(PreparedInvocation {
            entrypoint: expected.to_owned(),
            request: Box::new(req),
            features,
            geometry,
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
    }

    fn resolve_staged_prepared(
        &self,
        _prepared: &mut PreparedInvocation,
        _staged: &cozy_plugin_spec::StagedInputs,
    ) -> Result<()> {
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let req = *prepared
            .request
            .downcast::<NormalizedSteppeRequest>()
            .map_err(|_| {
                ModelError::InvalidInput(
                    "Steppe-H3-Video received mismatched prepared request type".into(),
                )
            })?;
        self.execute_normalized(ctx, req)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let req = consume_upscale_inputs(inputs)?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{ModelInputs, SchemaError};
    use serde_json::json;
    use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
    use strassen::engine::Engine;
    use strassen::plan::{
        DevicePrepPlan, DeviceRankCapacity, DynamicBound, MapWorkspaceResolver,
        OfflineUnknownResolver,
    };
    use strassen::tensor::DType;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
    use strassen_model::{LocalRunHarness, ModelPlugin};

    use crate::model::SteppeH3VideoTransformer;

    use super::*;

    fn tiny_cfg(guided: bool) -> SteppeH3VideoConfig {
        SteppeH3VideoConfig {
            in_channels: 24,
            width: 32,
            depth: 2,
            head_dim: 16,
            mlp_ratio: 2,
            condition_dim: 32,
            frequency_dim: 16,
            source_encoder_blocks: 1,
            source_encoder_groups: 8,
            spatiotemporal_every: 2,
            window_size: 8,
            rope_base: 100.0,
            norm_eps: 1e-6,
            guided,
        }
    }

    fn build_tiny_cpu_pipeline(cfg: SteppeH3VideoConfig) -> SteppeH3VideoPipeline {
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
        let model = SteppeH3VideoTransformer::load(cfg, &loader).expect("tiny model loads");
        SteppeH3VideoPipeline::new(engine, model)
    }

    #[test]
    fn spec_matches_inputs_and_rejects_unknown_fields() {
        let plugin = SteppeH3VideoPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/steppe-h3-video");
        assert_eq!(spec.entrypoints.len(), 1);
        assert_eq!(spec.entrypoints[0].name, "upscale");
        assert_eq!(
            spec.entrypoints[0].fields.len(),
            SteppeH3VideoUpscaleInputs::FIELDS.len()
        );

        let parsed = SteppeH3VideoUpscaleInputs::from_wire_value(json!({
            "mode": "spatiotemporal",
            "num_inference_steps": 4,
            "guidance_scale": 1.5,
            "seed": 77,
            "noise_rng": "torch_cpu",
        }))
        .expect("aliases and defaults parse cleanly");
        assert_eq!(parsed.mode, "spatiotemporal");
        assert_eq!(parsed.steps, Some(4));
        assert!((parsed.guidance - 1.5).abs() < 1e-6);
        assert_eq!(parsed.seed, 77);
        assert_eq!(parsed.noise_rng, "torch_cpu");

        let err = SteppeH3VideoUpscaleInputs::from_wire_value(json!({
            "mode": "spatial",
            "nonexistent_flag": true
        }))
        .unwrap_err();
        assert!(matches!(err, SchemaError::UnknownField { .. }));
    }

    #[test]
    fn dry_run_tape_captures_tiling_and_cfg_bounds_without_model_name_bias() {
        let cfg = tiny_cfg(false);
        let mut opts = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
        opts.hff = Some(0.5);
        opts.guidance = 3.0;
        opts.spatial_tiling = SpatialTilingConfig::new(16, 16);

        let tape = build_steppe_dry_run_tape(&cfg, [1, 24, 7, 16, 16], &opts, DType::Bf16)
            .expect("tape builds");
        assert_eq!(tape.ops.len(), 3);
        assert!(matches!(
            tape.ops[1].dynamic_bound,
            Some(DynamicBound::TilePlanBound { max_tiles: 4, .. })
        ));
        assert!(matches!(
            tape.ops[2].dynamic_bound,
            Some(DynamicBound::RegimeTransition {
                worst_case_batch: 2,
                ..
            })
        ));

        let mut renamed = tape.clone();
        renamed.label = "completely_different_label".to_owned();
        assert_eq!(
            tape.op_sequence_fingerprint(),
            renamed.op_sequence_fingerprint()
        );

        let offline = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1).offline_quote();
        assert!(offline.has_unknowns());

        let tag = tape.ops[1].vendor_plan_tag.clone().unwrap();
        let resolver = MapWorkspaceResolver::new().with_plan(tag, 4 * 1024 * 1024);
        let plan = DevicePrepPlan::prepare(&tape, &resolver, 1);
        assert!(plan.max_rank_peak_bytes() > 0);
        let cap = DeviceRankCapacity {
            rank: 0,
            total_bytes: Some(16 * 1024 * 1024 * 1024),
            usable_bytes: Some(12 * 1024 * 1024 * 1024),
        };
        assert!(plan.check_admission(&[cap]).is_ok());
    }

    #[test]
    fn graph_key_invalidates_across_resolution_frames_mode_and_tile_changes() {
        let k_base = build_steppe_graph_key(
            1,
            0,
            0,
            [1, 24, 7, 32, 32],
            SteppeUpscaleMode::Spatial,
            SteppeMode::Fast4Step,
            (32, 32),
            DType::Bf16,
            false,
        )
        .unwrap();
        let k_res = build_steppe_graph_key(
            1,
            0,
            0,
            [1, 24, 7, 48, 32],
            SteppeUpscaleMode::Spatial,
            SteppeMode::Fast4Step,
            (48, 32),
            DType::Bf16,
            false,
        )
        .unwrap();
        let k_frames = build_steppe_graph_key(
            1,
            0,
            0,
            [1, 24, 12, 32, 32],
            SteppeUpscaleMode::Spatial,
            SteppeMode::Fast4Step,
            (32, 32),
            DType::Bf16,
            false,
        )
        .unwrap();
        let k_mode = build_steppe_graph_key(
            1,
            0,
            0,
            [1, 24, 7, 32, 32],
            SteppeUpscaleMode::Temporal,
            SteppeMode::Fast4Step,
            (32, 32),
            DType::Bf16,
            false,
        )
        .unwrap();
        let k_tile = build_steppe_graph_key(
            1,
            0,
            0,
            [1, 24, 7, 32, 32],
            SteppeUpscaleMode::Spatial,
            SteppeMode::Fast4Step,
            (16, 16),
            DType::Bf16,
            false,
        )
        .unwrap();

        assert_ne!(k_base.fingerprint(), k_res.fingerprint());
        assert_ne!(k_base.fingerprint(), k_frames.fingerprint());
        assert_ne!(k_base.fingerprint(), k_mode.fingerprint());
        assert_ne!(k_base.fingerprint(), k_tile.fingerprint());
    }

    #[test]
    fn named_cfg_args_matches_exact_uncond_plus_scale_times_cond_minus_uncond() {
        let cond = [2.0_f32, -1.0, 5.0];
        let uncond = [0.5_f32, 1.0, 1.0];
        let mut out = [0.0_f32; 3];
        cfg_blend_slice_f32(
            CfgArgs {
                cond: &cond,
                uncond: &uncond,
                scale: 3.0,
            },
            &mut out,
        )
        .unwrap();
        assert!((out[0] - 5.0).abs() < 1e-6);
        assert!((out[1] - (-5.0)).abs() < 1e-6);
        assert!((out[2] - 13.0).abs() < 1e-6);
    }

    #[test]
    fn plugin_cpu_e2e_records_taps_and_honors_step_yield_gate_preemption() {
        let cfg = tiny_cfg(true);
        let pipe = build_tiny_cpu_pipeline(cfg);
        let engine = Arc::clone(pipe.engine());
        let gate = StepYieldGate::new_arc();
        let gate_worker = Arc::clone(&gate);

        let src = vec![0.1_f32; 24 * 2 * 4 * 4];
        let out_slot = Arc::new(SteppeLatentOutputSlot::new());

        let mut harness = LocalRunHarness::new()
            .with_engine(engine)
            .with_yield_gate(Arc::clone(&gate))
            .with_taps_enabled()
            .with_session(Box::new(SteppeH3VideoSession::from_pipeline(pipe)));
        harness.weights.insert_resource(
            STEPPE_LATENT_INPUT_RESOURCE_KEY,
            Arc::new(SteppeLatentInput {
                latents_f32: src,
                shape: [1, 24, 2, 4, 4],
            }),
        );
        harness
            .weights
            .insert_resource(STEPPE_LATENT_OUTPUT_RESOURCE_KEY, Arc::clone(&out_slot));

        // Request preemption before step 0 completes and resume from a helper thread once yielded.
        let handle = gate_worker.request_yield();
        let preemptor = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let plugin = SteppeH3VideoPlugin::new();
        let inputs = SteppeH3VideoUpscaleInputs::from_wire_value(json!({
            "mode": "spatial",
            "steps": 3,
            "seed": 11,
            "use_cuda_graphs": false,
        }))
        .unwrap();
        let mut ctx = harness.ctx().unwrap();
        let output = plugin.run(&mut ctx, inputs).expect("plugin run succeeds");
        let report = ctx.oracle_report(plugin.spec().id, "cpu", 11);
        drop(ctx);

        let wait_outcome = preemptor.join().expect("preemptor thread finished");
        assert!(
            matches!(wait_outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }),
            "expected StepYieldGate yield after step 0, got: {wait_outcome:?}"
        );
        assert_eq!(harness.sink.progress_events.len(), 3);
        assert!(report.taps.iter().any(|t| t.name == "initial_noise"));
        assert_eq!(
            report
                .taps
                .iter()
                .filter(|t| t.name == "denoise_step")
                .count(),
            3
        );
        assert!(report.taps.iter().any(|t| t.name == "final_latents"));
        assert!(matches!(output, ModelOutput::Text(_)));

        let upscaled = out_slot.take().expect("output slot populated");
        assert_eq!(upscaled.t_out, 2);
        assert_eq!(upscaled.h_out, 8);
        assert_eq!(upscaled.w_out, 8);
    }
}
