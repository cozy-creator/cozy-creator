//! Reusable platform execution pipelines (`run_tiled_2d`, `run_diffusion_loop`, and the
//! single-machine-first `Request` / `ComputeHost` `compute` + async `spawn` seam) deleting ~80%
//! of duplicated `plugin.rs`, `runner.rs`, and `tiling.rs` boilerplate across model crates
//! (`strassen::author::pipeline`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::child::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, SharedChildWaitPermit,
    spawn_via_dispatcher,
};
use crate::author::net::{AuthorError, AuthorResult, Net, Value, WeightResolver, WeightSlot};
use crate::author::tiling::{
    TileGrid2d, accumulate_tile_nchw_f32, extract_tile_nchw_f32, feather_weights_2d,
    normalize_accumulated_nchw_f32,
};
use crate::exec::executor::{
    ExecBackend, ExecError, ExecOutput, OomStepDownRunner, StepDownReceipt,
};
use crate::exec::graph::{DType, GraphFingerprint, Layout, OpGraph, OpNode, TensorDesc, ValId};
use crate::exec::kernels::{KernelChoice, PlanError};
use crate::exec::planner::{
    HardwareBudget, PlanLadder, PlanSearchPolicy, ResidencyMode, compile_plan_ladder_prepared,
    compile_plan_ladder_prepared_with_policy,
};
use crate::model::RunCallbacks;
use crate::toolkit::diffusion::{TimestepSchedule, bf16_bits_to_f32, f32_to_bf16_bits};
use crate::toolkit::noise::TorchCpuRng;
use crate::v1::adapter::{f16_bits_to_f32, f32_to_f16_bits};

/// Plan `graph` for `backend`, asking the backend to prepare each kernel whose workspace only
/// preparation can measure (cuDNN / cuBLASLt plans, D18) instead of planning on a guess.
///
/// Validates that bound weight sources declare packed-layout support for encoded weights
/// (`review-5400-ulysses-kernels` S4) and uses `hw_budget` directly without implicit `cr-431`
/// cost-profile feedback (`cr-444` Standards #3).
pub fn compile_plan_for<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    backend.validate_weight_sources(graph)?;
    compile_plan_ladder_prepared(
        graph,
        backend.target(),
        hw_budget,
        |node: &OpNode, choice: &KernelChoice| backend.workspace_bytes(graph, node, choice),
    )
}

/// [`compile_plan_for`] with an explicit [`PlanSearchPolicy`].
pub fn compile_plan_for_with_policy<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
    policy: PlanSearchPolicy,
) -> Result<PlanLadder, PlanError> {
    backend.validate_weight_sources(graph)?;
    compile_plan_ladder_prepared_with_policy(
        graph,
        backend.target(),
        hw_budget,
        policy,
        |node: &OpNode, choice: &KernelChoice| backend.workspace_bytes(graph, node, choice),
    )
}

// ============================================================================
// Reusable 2D Overlapping Tiled Execution Pipeline (`run_tiled_2d`)
// ============================================================================

/// Configuration for [`run_tiled_2d`] (super-resolution upscalers, 2D VAEs, segmentation models).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tiled2dConfig {
    /// Initial tile height in input pixels.
    pub tile_height: usize,
    /// Initial tile width in input pixels.
    pub tile_width: usize,
    /// Vertical overlap band in input pixels for linear feather seam blending.
    pub overlap_y: usize,
    /// Horizontal overlap band in input pixels for linear feather seam blending.
    pub overlap_x: usize,
    /// Output spatial scale factor (`1` for VAEs/BiRefNet, `2` or `4` for DAT2 upscalers).
    pub scale_factor: usize,
    /// Minimum tile dimension allowed during automatic OOM-triggered tile halving.
    pub min_tile_size: usize,
    /// Activation scalar dtype passed into the recorded `OpGraph`.
    pub dtype: DType,
    /// Semantic 4D layout (`Layout::Nchw` by default).
    pub layout: Layout,
    /// Default checkpoint weight slot name (`"model"` by default).
    pub weight_slot: String,
    /// Hardware VRAM / cap / bandwidth hints for `compile_plan_ladder`.
    pub hw_budget: HardwareBudget,
}

impl Tiled2dConfig {
    /// Construct a standard 1x NCHW tiled configuration under `hw_budget`.
    pub fn new(
        tile_height: usize,
        tile_width: usize,
        overlap_y: usize,
        overlap_x: usize,
        hw_budget: HardwareBudget,
    ) -> Self {
        Self {
            tile_height,
            tile_width,
            overlap_y,
            overlap_x,
            scale_factor: 1,
            min_tile_size: 16,
            dtype: DType::F32,
            layout: Layout::Nchw,
            weight_slot: WeightSlot::DEFAULT.to_owned(),
            hw_budget,
        }
    }

    pub fn with_scale_factor(mut self, scale_factor: usize) -> Self {
        self.scale_factor = scale_factor.max(1);
        self
    }

    pub fn with_min_tile_size(mut self, min_tile_size: usize) -> Self {
        self.min_tile_size = min_tile_size.max(1);
        self
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn with_weight_slot(mut self, slot: impl Into<String>) -> Self {
        self.weight_slot = slot.into();
        self
    }
}

/// Complete blended output and execution telemetry returned by [`run_tiled_2d`].
#[derive(Debug, Clone)]
pub struct Tiled2dOutcome {
    /// Blended NCHW `f32` image of shape `[out_channels, out_height, out_width]`.
    pub output: Vec<f32>,
    pub out_channels: usize,
    pub out_height: usize,
    pub out_width: usize,
    pub tiles_processed: usize,
    pub tile_halvings: usize,
    pub final_tile_height: usize,
    pub final_tile_width: usize,
    pub step_down_receipts: Vec<StepDownReceipt>,
    pub total_allocations_during_run: u64,
}

/// Generic platform 2D overlapping tile loop replacing per-model `tiling.rs` & tile runners.
///
/// Handles:
/// - Deterministic overlapping [`TileGrid2d`] covering `[in_height, in_width]`.
/// - Plan caching per unique `(tile_h, tile_w)` geometry (one single `Net::record` +
///   `compile_plan_ladder` shared across all matching tiles!).
/// - Automatic OOM step-down: first steps down residency tiers via [`OomStepDownRunner`], and if
///   the ladder is exhausted or `InfeasibleFloor` occurs for the current tile size, halves the
///   tile size via [`TileGrid2d::halve_tile_size`] and retries cleanly!
/// - Cooperative cancellation check BEFORE every tile + progress callbacks via [`RunCallbacks`].
/// - Exact linear feather seam blending across overlapping tiles.
#[allow(clippy::too_many_arguments)]
pub fn run_tiled_2d<B, F>(
    image_nchw: &[f32],
    in_channels: usize,
    in_height: usize,
    in_width: usize,
    out_channels: usize,
    config: &Tiled2dConfig,
    resolver: &dyn WeightResolver,
    backend: &mut B,
    callbacks: &mut dyn RunCallbacks,
    forward: F,
) -> AuthorResult<Tiled2dOutcome>
where
    B: ExecBackend,
    F: for<'p> Fn(&Net<'p>, Value<'p>) -> AuthorResult<Value<'p>>,
{
    let expected_in = in_channels
        .checked_mul(in_height)
        .and_then(|v| v.checked_mul(in_width))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "run_tiled_2d".to_owned(),
            detail: "input image dimensions overflow".to_owned(),
        })?;
    if image_nchw.len() != expected_in {
        return Err(AuthorError::InvalidShape {
            op: "run_tiled_2d".to_owned(),
            detail: format!(
                "input image len {} != {in_channels}*{in_height}*{in_width} ({expected_in})",
                image_nchw.len()
            ),
        });
    }

    let scale = config.scale_factor.max(1);
    let out_height = in_height * scale;
    let out_width = in_width * scale;
    let cancel = callbacks.cancel_token();

    let mut grid = TileGrid2d::new(
        in_height,
        in_width,
        config.tile_height,
        config.tile_width,
        config.overlap_y,
        config.overlap_x,
    )
    .map_err(|e| AuthorError::Strassen(crate::Error::Config(e.to_string())))?;
    let mut tile_halvings = 0usize;

    'grid_attempt: loop {
        let mut plan_cache: BTreeMap<(usize, usize), (OpGraph, PlanLadder)> = BTreeMap::new();
        let mut acc = vec![0.0_f32; out_channels * out_height * out_width];
        let mut weight_sum = vec![0.0_f32; out_height * out_width];
        let mut receipts = Vec::with_capacity(grid.len());
        let mut total_allocs: u64 = 0;

        let total_tiles = grid.len();
        for (tile_idx, &rect) in grid.tiles().iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(AuthorError::Cancelled);
            }

            let geom_key = (rect.height, rect.width);
            if !plan_cache.contains_key(&geom_key) {
                let in_desc = TensorDesc::new(
                    vec![1, in_channels, rect.height, rect.width],
                    config.dtype,
                    config.layout,
                );
                let graph = Net::record_with_slot(
                    config.weight_slot.clone(),
                    &[("tile_in", in_desc)],
                    resolver,
                    |net, inputs| forward(net, inputs[0]),
                )?;
                match compile_plan_for(&graph, backend, &config.hw_budget) {
                    Ok(ladder) => {
                        plan_cache.insert(geom_key, (graph, ladder));
                    }
                    Err(err @ PlanError::InfeasibleFloor { .. }) => {
                        backend.drain_and_release_ephemeral();
                        if let Some(smaller) = grid.halve_tile_size(config.min_tile_size) {
                            grid = smaller;
                            tile_halvings += 1;
                            continue 'grid_attempt;
                        }
                        return Err(AuthorError::Plan(err));
                    }
                    Err(err) => return Err(AuthorError::Plan(err)),
                }
            }

            let (graph, ladder) = &plan_cache[&geom_key];
            let tile_f32 =
                extract_tile_nchw_f32(image_nchw, in_channels, in_height, in_width, rect);
            let tile_bytes = encode_f32_slice(&tile_f32, config.dtype)?;
            let mut inputs = BTreeMap::new();
            inputs.insert(graph.inputs[0], tile_bytes);

            let (exec_out, receipt) = match OomStepDownRunner::run(graph, ladder, backend, &inputs)
            {
                Ok(pair) => pair,
                Err(ExecError::LadderExhausted { .. }) => {
                    backend.drain_and_release_ephemeral();
                    if let Some(smaller) = grid.halve_tile_size(config.min_tile_size) {
                        grid = smaller;
                        tile_halvings += 1;
                        continue 'grid_attempt;
                    }
                    return Err(AuthorError::Exec(ExecError::LadderExhausted {
                        attempted: ladder.plans.len(),
                        last_error: format!(
                            "tile size {}x{} exhausted all OOM step-down tiers and reached min_tile_size={}",
                            grid.tile_height, grid.tile_width, config.min_tile_size
                        ),
                    }));
                }
                Err(err) => return Err(AuthorError::Exec(err)),
            };

            total_allocs = total_allocs.saturating_add(exec_out.allocations_during_run);
            receipts.push(receipt);

            let out_val = graph.outputs[0];
            let out_desc = graph
                .value_desc(out_val)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "run_tiled_2d".to_owned(),
                    detail: "missing output tensor descriptor".to_owned(),
                })?;
            let out_tile_f32 = decode_f32_slice(&exec_out.outputs[&out_val], out_desc.dtype)?;
            let out_rect = rect.scale(scale);
            let expected_tile_out = out_channels * out_rect.height * out_rect.width;
            if out_tile_f32.len() != expected_tile_out {
                return Err(AuthorError::InvalidShape {
                    op: "run_tiled_2d".to_owned(),
                    detail: format!(
                        "tile output len {} != expected {} ([1, {out_channels}, {}, {}])",
                        out_tile_f32.len(),
                        expected_tile_out,
                        out_rect.height,
                        out_rect.width
                    ),
                });
            }

            let feather = feather_weights_2d(
                out_rect,
                out_height,
                out_width,
                grid.overlap_y * scale,
                grid.overlap_x * scale,
            );
            accumulate_tile_nchw_f32(
                &mut acc,
                &mut weight_sum,
                &out_tile_f32,
                out_channels,
                out_height,
                out_width,
                out_rect,
                &feather,
            );

            callbacks.on_progress(tile_idx + 1, total_tiles, 0.0);
        }

        normalize_accumulated_nchw_f32(&mut acc, &weight_sum, out_channels, out_height, out_width);
        return Ok(Tiled2dOutcome {
            output: acc,
            out_channels,
            out_height,
            out_width,
            tiles_processed: total_tiles,
            tile_halvings,
            final_tile_height: grid.tile_height,
            final_tile_width: grid.tile_width,
            step_down_receipts: receipts,
            total_allocations_during_run: total_allocs,
        });
    }
}

// ============================================================================
// Reusable Diffusion / Flow-Matching Denoising Loop (`run_diffusion_loop`)
// ============================================================================

/// First- or second-order ODE step integrator used by [`run_diffusion_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoiseIntegrator {
    /// Flow-matching / rectified-flow 1st-order Euler step: `x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v_i`.
    FlowMatchEuler,
    /// 2nd-order Heun predictor-corrector step (falls back to Euler on the terminal `sigma_next == 0` step).
    Heun,
}

/// Denoising sigma schedule paired with its ODE integrator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenoiseSchedule {
    pub schedule: TimestepSchedule,
    pub integrator: DenoiseIntegrator,
}

impl DenoiseSchedule {
    /// Uniform linear flow-matching Euler schedule of `steps` steps (`1.0 -> 0.0`).
    pub fn flow_match_euler(steps: usize) -> Self {
        Self {
            schedule: TimestepSchedule::linear(steps),
            integrator: DenoiseIntegrator::FlowMatchEuler,
        }
    }

    /// Shifted rational flow-matching Euler schedule (`shift * t / (1 + (shift - 1) * t)`).
    pub fn shifted_flow_match_euler(steps: usize, shift: f64) -> Self {
        Self {
            schedule: TimestepSchedule::shifted_rational(steps, shift),
            integrator: DenoiseIntegrator::FlowMatchEuler,
        }
    }

    /// 2nd-order Heun schedule of `steps` steps.
    pub fn heun(steps: usize) -> Self {
        Self {
            schedule: TimestepSchedule::linear(steps),
            integrator: DenoiseIntegrator::Heun,
        }
    }

    /// Number of denoising steps (`sigmas.len() - 1`).
    #[inline]
    pub fn num_steps(&self) -> usize {
        self.schedule.sigmas().len().saturating_sub(1)
    }
}

/// Classifier-Free Guidance execution strategy for [`run_diffusion_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CfgMode {
    /// Single conditional pass per step (distilled / CFG-free models).
    Disabled,
    /// Two sequential passes per step (conditional + unconditional) under tight VRAM budgets,
    /// blended in FP32 as `uncond + guidance_scale * (cond - uncond)`.
    Sequential { guidance_scale: f32 },
}

/// Per-step context handed to the caller's input builder closure in [`run_diffusion_loop`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepInput {
    pub step_index: usize,
    pub total_steps: usize,
    pub sigma: f64,
    pub sigma_next: f64,
    pub dt: f64,
    pub is_uncond_pass: bool,
    pub prefix_kv_version: u64,
}

/// Configuration for [`run_diffusion_loop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffusionRunConfig {
    /// Concrete latent tensor shape (e.g., `[1, seq_len, dim]`).
    pub latent_shape: Vec<usize>,
    /// Latent activation scalar dtype.
    pub dtype: DType,
    /// Deterministic PyTorch-CPU (`MT19937` + ATen Box-Muller) noise seed.
    pub seed: u64,
    /// Optional caller-supplied starting latent (`f32`) for img2img / editing instead of pure noise.
    pub initial_latent: Option<Vec<f32>>,
    /// Denoising sigma schedule and integrator.
    pub schedule: DenoiseSchedule,
    /// Optional CFG mode.
    pub cfg: CfgMode,
    /// Enable explicit prefix-KV cache reuse across steps (step 0 populates prefix state v1,
    /// steps 1..N read v1 with zero prefix recomputation).
    pub use_prefix_kv_reuse: bool,
    /// Optional LoRA / PDD adapter slot mappings (`logical_target -> weight_slot`).
    pub adapter_slots: BTreeMap<String, String>,
    /// Default checkpoint weight slot name (`"model"` by default).
    pub weight_slot: String,
    /// Hardware VRAM / cap / bandwidth hints for `compile_plan_ladder`.
    pub hw_budget: HardwareBudget,
}

impl DiffusionRunConfig {
    /// Construct a standard flow-matching Euler denoising configuration.
    pub fn new(
        latent_shape: impl Into<Vec<usize>>,
        dtype: DType,
        seed: u64,
        steps: usize,
        hw_budget: HardwareBudget,
    ) -> Self {
        Self {
            latent_shape: latent_shape.into(),
            dtype,
            seed,
            initial_latent: None,
            schedule: DenoiseSchedule::flow_match_euler(steps),
            cfg: CfgMode::Disabled,
            use_prefix_kv_reuse: false,
            adapter_slots: BTreeMap::new(),
            weight_slot: WeightSlot::DEFAULT.to_owned(),
            hw_budget,
        }
    }

    pub fn with_initial_latent(mut self, latent: Vec<f32>) -> Self {
        self.initial_latent = Some(latent);
        self
    }

    pub fn with_schedule(mut self, schedule: DenoiseSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    pub fn with_cfg(mut self, cfg: CfgMode) -> Self {
        self.cfg = cfg;
        self
    }

    pub fn with_prefix_kv_reuse(mut self, enabled: bool) -> Self {
        self.use_prefix_kv_reuse = enabled;
        self
    }

    pub fn with_adapter_slot(mut self, target: impl Into<String>, slot: impl Into<String>) -> Self {
        self.adapter_slots.insert(target.into(), slot.into());
        self
    }

    pub fn with_weight_slot(mut self, slot: impl Into<String>) -> Self {
        self.weight_slot = slot.into();
        self
    }
}

/// Complete denoised latent and execution telemetry returned by [`run_diffusion_loop`].
#[derive(Debug, Clone)]
pub struct DiffusionOutcome {
    pub latent_f32: Vec<f32>,
    pub latent_bytes: Vec<u8>,
    pub steps_completed: usize,
    pub plan_fingerprint: GraphFingerprint,
    pub residency_modes: Vec<ResidencyMode>,
    pub step_downs_total: usize,
    pub total_allocations_during_run: u64,
    pub prefix_kv_version: u64,
}

/// Generic platform diffusion / flow-matching denoising loop replacing per-model `runner.rs`.
///
/// Records `forward` ONCE into an immutable [`OpGraph`], compiles its [`PlanLadder`] under
/// `config.hw_budget`, initializes deterministic `TorchCpuRng` noise (or `initial_latent`), and
/// executes every step through [`OomStepDownRunner`] with cancellation, progress callbacks,
/// optional sequential CFG, Euler/Heun stepping, and prefix-KV reuse versioning.
#[allow(clippy::too_many_arguments)]
pub fn run_diffusion_loop<B, F, I>(
    extra_input_descs: &[(&str, TensorDesc)],
    config: &DiffusionRunConfig,
    resolver: &dyn WeightResolver,
    backend: &mut B,
    callbacks: &mut dyn RunCallbacks,
    forward: F,
    mut build_extra_inputs: I,
) -> AuthorResult<DiffusionOutcome>
where
    B: ExecBackend,
    F: for<'p> FnOnce(&Net<'p>, &[Value<'p>]) -> AuthorResult<Value<'p>>,
    I: FnMut(&StepInput, &[ValId]) -> AuthorResult<BTreeMap<ValId, Vec<u8>>>,
{
    let latent_desc = TensorDesc::contiguous(config.latent_shape.clone(), config.dtype);
    let latent_numel = latent_desc.numel()?;

    // Input 0 is always the current latent tensor; inputs 1..N are caller conditioning/RoPE tables.
    let mut all_descs: Vec<(&str, TensorDesc)> = Vec::with_capacity(1 + extra_input_descs.len());
    all_descs.push(("latent", latent_desc));
    all_descs.extend(extra_input_descs.iter().cloned());

    let graph = Net::record_with_slot(config.weight_slot.clone(), &all_descs, resolver, forward)?;
    // Reject incompatible vector fields before allocating or evaluating any step.
    // Matching byte counts alone would also accept, for example, [2, 1] for [1, 2].
    let out_val = graph.outputs[0];
    let velocity_desc = graph
        .value_desc(out_val)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "run_diffusion_loop".to_owned(),
            detail: "missing velocity descriptor".to_owned(),
        })?;
    if velocity_desc.shape != config.latent_shape {
        return Err(AuthorError::InvalidShape {
            op: "run_diffusion_loop".to_owned(),
            detail: format!(
                "velocity shape {:?} does not match latent shape {:?}",
                velocity_desc.shape, config.latent_shape
            ),
        });
    }
    let velocity_bytes = velocity_desc.byte_len()?;
    let ladder = compile_plan_for(&graph, backend, &config.hw_budget)?;

    let mut latent_f32 = match &config.initial_latent {
        Some(init) => {
            if init.len() != latent_numel {
                return Err(AuthorError::InvalidShape {
                    op: "run_diffusion_loop".to_owned(),
                    detail: format!(
                        "initial_latent len {} != latent_shape {:?} ({latent_numel} elems)",
                        init.len(),
                        config.latent_shape
                    ),
                });
            }
            init.clone()
        }
        None => {
            let mut rng = TorchCpuRng::manual_seed(config.seed);
            rng.randn_f32(latent_numel)
        }
    };

    let sigmas = config.schedule.schedule.sigmas();
    let total_steps = config.schedule.num_steps();
    let cancel = callbacks.cancel_token();
    let latent_val = graph.inputs[0];
    let extra_val_ids = &graph.inputs[1..];
    let mut residency_modes = Vec::with_capacity(total_steps);
    let mut step_downs_total = 0usize;
    let mut total_allocs = 0u64;
    let mut prefix_kv_version = 0u64;

    // Both Heun slopes evaluate the same guided vector field, at different latents.
    let mut velocity_at = |step: StepInput, latent: &[f32]| -> AuthorResult<Vec<f32>> {
        let mut evaluate = |is_uncond_pass| -> AuthorResult<Vec<f32>> {
            if cancel.load(Ordering::Acquire) {
                return Err(AuthorError::Cancelled);
            }
            let pass = StepInput {
                is_uncond_pass,
                ..step
            };
            let mut inputs = build_extra_inputs(&pass, extra_val_ids)?;
            inputs.insert(latent_val, encode_f32_slice(latent, config.dtype)?);
            if cancel.load(Ordering::Acquire) {
                return Err(AuthorError::Cancelled);
            }
            let (out, receipt) = OomStepDownRunner::run(&graph, &ladder, backend, &inputs)?;
            residency_modes.push(receipt.winning_mode);
            step_downs_total = step_downs_total.saturating_add(receipt.step_downs);
            total_allocs = total_allocs.saturating_add(out.allocations_during_run);
            let bytes = out
                .outputs
                .get(&out_val)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "run_diffusion_loop".to_owned(),
                    detail: "missing velocity output".to_owned(),
                })?;
            if bytes.len() as u64 != velocity_bytes {
                return Err(AuthorError::InvalidShape {
                    op: "run_diffusion_loop".to_owned(),
                    detail: format!(
                        "expected {velocity_bytes} velocity bytes, got {}",
                        bytes.len()
                    ),
                });
            }
            decode_f32_slice(bytes, velocity_desc.dtype)
        };
        let mut velocity = evaluate(false)?;
        if let CfgMode::Sequential { guidance_scale } = config.cfg {
            for (cond, uncond) in velocity.iter_mut().zip(evaluate(true)?) {
                *cond = uncond + guidance_scale * (*cond - uncond);
            }
        }
        Ok(velocity)
    };

    for step_idx in 0..total_steps {
        if cancel.load(Ordering::Acquire) {
            return Err(AuthorError::Cancelled);
        }

        let sigma = sigmas[step_idx];
        let sigma_next = sigmas[step_idx + 1];
        let dt = sigma_next - sigma;

        let cond_step = StepInput {
            step_index: step_idx,
            total_steps,
            sigma,
            sigma_next,
            dt,
            is_uncond_pass: false,
            prefix_kv_version,
        };

        let velocity = velocity_at(cond_step, &latent_f32)?;
        let dt_f32 = dt as f32;
        match config.schedule.integrator {
            DenoiseIntegrator::FlowMatchEuler => {
                for (x, &v) in latent_f32.iter_mut().zip(velocity.iter()) {
                    *x += dt_f32 * v;
                }
            }
            DenoiseIntegrator::Heun => {
                let mut x_euler: Vec<f32> = latent_f32
                    .iter()
                    .zip(velocity.iter())
                    .map(|(&x, &v)| x + dt_f32 * v)
                    .collect();
                if sigma_next > 0.0 {
                    // Conditioning follows the schedule point being sampled. A schedule
                    // ending above zero has no remaining interval at that endpoint.
                    let following = sigmas.get(step_idx + 2).copied().unwrap_or(sigma_next);
                    let next_step = StepInput {
                        step_index: step_idx + 1,
                        sigma: sigma_next,
                        sigma_next: following,
                        dt: following - sigma_next,
                        ..cond_step
                    };
                    let v_next = velocity_at(next_step, &x_euler)?;
                    for ((x, &v0), &v1) in latent_f32
                        .iter_mut()
                        .zip(velocity.iter())
                        .zip(v_next.iter())
                    {
                        *x += 0.5_f32 * dt_f32 * (v0 + v1);
                    }
                } else {
                    std::mem::swap(&mut latent_f32, &mut x_euler);
                }
            }
        }

        if config.use_prefix_kv_reuse && prefix_kv_version == 0 {
            prefix_kv_version = 1;
        }
        callbacks.on_progress(step_idx + 1, total_steps, sigma);
    }

    let latent_bytes = encode_f32_slice(&latent_f32, config.dtype)?;
    Ok(DiffusionOutcome {
        latent_f32,
        latent_bytes,
        steps_completed: total_steps,
        plan_fingerprint: graph.fingerprint,
        residency_modes,
        step_downs_total,
        total_allocations_during_run: total_allocs,
        prefix_kv_version,
    })
}

#[cfg(test)]
mod diffusion_tests {
    use super::*;
    use crate::author::MemoryWeightResolver;
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::{Engine, kernels::SmArch};

    #[derive(Default)]
    struct Progress {
        cancel: Arc<AtomicBool>,
        calls: Vec<(usize, usize, f64)>,
    }

    impl RunCallbacks for Progress {
        fn on_progress(&mut self, step: usize, total: usize, sigma: f64) {
            self.calls.push((step, total, sigma));
        }

        fn cancel_token(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }
    }

    fn config() -> DiffusionRunConfig {
        let budget = HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 1.0,
        };
        DiffusionRunConfig::new([1], DType::F32, 0, 2, budget)
            .with_schedule(DenoiseSchedule {
                schedule: TimestepSchedule::from_sigmas(vec![1.0, 0.75, 0.0]).unwrap(),
                integrator: DenoiseIntegrator::Heun,
            })
            .with_cfg(CfgMode::Sequential {
                guidance_scale: 2.0,
            })
            .with_initial_latent(vec![5.0])
    }

    // Scalar vector field with conditional x+1 and unconditional x-1. All constants
    // are dyadic, so the independent hand-calculated answers are exact in FP32.
    fn scalar(
        cfg: &DiffusionRunConfig,
        callbacks: &mut Progress,
        mut observe: impl FnMut(StepInput),
    ) -> AuthorResult<DiffusionOutcome> {
        run_diffusion_loop(
            &[("bias", TensorDesc::contiguous([1], DType::F32))],
            cfg,
            &MemoryWeightResolver::new(),
            &mut LiveExecBackend::new(Engine::cpu(SmArch::Sm120)),
            callbacks,
            |net, x| net.add(x[0], x[1]),
            |step, ids| {
                observe(*step);
                let bias = if step.is_uncond_pass { -1.0f32 } else { 1.0 };
                Ok(BTreeMap::from([(ids[0], bias.to_le_bytes().to_vec())]))
            },
        )
    }

    #[test]
    fn heun_guides_both_evaluations_and_uses_euler_at_zero() {
        let mut progress = Progress::default();
        let mut passes = Vec::new();
        let result = scalar(&config(), &mut progress, |s| passes.push(s.is_uncond_pass)).unwrap();
        // Guided v=x+3. First slope 8 predicts 3, corrected slope 6 gives 3.25.
        // The final Euler step subtracts 0.75 * 6.25.
        assert_eq!(result.latent_f32, [-1.4375]);
        assert_eq!(passes, [false, true, false, true, false, true]);
        assert_eq!(result.residency_modes.len(), 6);
        assert_eq!(result.steps_completed, 2);
        assert_eq!(progress.calls, [(1, 2, 1.0), (2, 2, 0.75)]);
    }

    #[test]
    fn heun_corrector_describes_the_endpoint_on_a_nonuniform_schedule() {
        let mut points = Vec::new();
        let cfg = config().with_cfg(CfgMode::Disabled);
        let result = scalar(&cfg, &mut Progress::default(), |s| {
            points.push((s.step_index, s.sigma, s.sigma_next, s.dt));
        })
        .unwrap();
        // Without guidance the first step gives 3.6875 and the final slope is 4.6875.
        assert_eq!(result.latent_f32, [0.171875]);
        assert_eq!(
            points,
            [
                (0, 1.0, 0.75, -0.25),
                (1, 0.75, 0.0, -0.75),
                (1, 0.75, 0.0, -0.75)
            ]
        );
    }

    #[test]
    fn euler_uses_one_guided_slope_per_interval() {
        let mut cfg = config();
        cfg.schedule.integrator = DenoiseIntegrator::FlowMatchEuler;
        let result = scalar(&cfg, &mut Progress::default(), |_| {}).unwrap();
        // x=5 -> 3 -> -1.5 under the same x+3 field.
        assert_eq!(result.latent_f32, [-1.5]);
        assert_eq!(result.residency_modes.len(), 4);
    }

    #[test]
    fn heun_nonzero_final_endpoint_has_no_later_interval() {
        let mut cfg = config();
        cfg.schedule.schedule = TimestepSchedule::from_sigmas(vec![1.0, 0.75]).unwrap();
        let mut last = None;
        let result = scalar(&cfg, &mut Progress::default(), |s| last = Some(s)).unwrap();
        assert_eq!(result.latent_f32, [3.25]);
        let last = last.unwrap();
        assert_eq!((last.sigma, last.sigma_next, last.dt), (0.75, 0.75, 0.0));
    }

    #[test]
    fn cancelling_before_the_unconditional_corrector_never_reports_a_finished_step() {
        let mut progress = Progress::default();
        let cancel = progress.cancel_token();
        let mut count = 0;
        let result = scalar(&config(), &mut progress, |_| {
            count += 1;
            if count == 3 {
                cancel.store(true, Ordering::Release);
            }
        });
        assert!(matches!(result, Err(AuthorError::Cancelled)));
        assert_eq!(count, 3);
        assert!(progress.calls.is_empty());
    }

    #[test]
    fn velocity_must_match_latent_shape_before_any_evaluation() {
        let mut cfg = config().with_initial_latent(vec![2.0, 3.0]);
        cfg.latent_shape = vec![1, 2];
        cfg.schedule.integrator = DenoiseIntegrator::FlowMatchEuler;
        for shorter in [true, false] {
            let mut evaluations = 0;
            let result = run_diffusion_loop(
                &[],
                &cfg,
                &MemoryWeightResolver::new(),
                &mut LiveExecBackend::new(Engine::cpu(SmArch::Sm120)),
                &mut Progress::default(),
                |net, x| {
                    if shorter {
                        net.slice(x[0], 1, 0, 1)
                    } else {
                        net.reshape(x[0], [2, 1])
                    }
                },
                |_, _| {
                    evaluations += 1;
                    Ok(BTreeMap::new())
                },
            );
            assert!(
                matches!(result, Err(AuthorError::InvalidShape { .. })),
                "{result:?}"
            );
            assert_eq!(evaluations, 0);
        }
    }
}

// ============================================================================
// Single-Machine-First `Request` / `ComputeHost` Seam (`compute` + async `spawn`)
// ============================================================================

/// Strongly-typed public operation identifier (e.g. `OperationId::new("klein", "generate")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OperationId {
    pub package: &'static str,
    pub operation: &'static str,
}

impl OperationId {
    pub const fn new(package: &'static str, operation: &'static str) -> Self {
        Self { package, operation }
    }
}

/// Immutable request metadata governing scheduling, cancellation, and memory budgets.
///
/// Cancellation is owned by ONE single [`CancelToken`] authority (`review-5400-author.md` S14):
/// child specs inherit the parent token downward while never mutating the parent on child cancel.
#[derive(Debug, Clone)]
pub struct RequestSpec {
    pub request_id: u64,
    pub operation: OperationId,
    pub hw_budget: HardwareBudget,
    pub engine_request_id: Option<String>,
    pub operation_label: Option<(String, String)>,
    /// Optional block-weight byte ceiling above which 1-step multi-block graphs prefer
    /// `FullDoubleBuffered` streaming instead of pinning & immediately unpinning weights.
    pub streaming_block_threshold_bytes: Option<u64>,
    cancel_token: CancelToken,
}

impl RequestSpec {
    pub fn new(request_id: u64, operation: OperationId, hw_budget: HardwareBudget) -> Self {
        Self {
            request_id,
            operation,
            hw_budget,
            engine_request_id: None,
            operation_label: None,
            streaming_block_threshold_bytes: None,
            cancel_token: CancelToken::new(),
        }
    }

    pub fn with_streaming_block_threshold_bytes(mut self, bytes: u64) -> Self {
        self.streaming_block_threshold_bytes = Some(bytes);
        self
    }

    pub(crate) fn plan_search_policy_for(&self, graph: &OpGraph) -> PlanSearchPolicy {
        if let Some(thresh) = self.streaming_block_threshold_bytes
            && graph.blocks.len() >= 2
        {
            let total_block_bytes: u64 = graph
                .blocks
                .iter()
                .fold(0u64, |acc, b| acc.saturating_add(b.weight_bytes));
            if total_block_bytes > thresh {
                return PlanSearchPolicy {
                    allow_full_resident: false,
                    allow_partial_resident_pin: false,
                    ..PlanSearchPolicy::default()
                };
            }
        }
        PlanSearchPolicy::default()
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel_token = CancelToken::from_flag(cancel);
        self
    }

    pub fn with_cancel_token(mut self, token: CancelToken) -> Self {
        self.cancel_token = token;
        self
    }

    /// Attach the host Engine's canonical string request ID (`review-5400-author.md` S10).
    pub fn with_engine_request_id(mut self, id: impl Into<String>) -> Self {
        self.engine_request_id = Some(id.into());
        self
    }

    /// Attach a dynamic `(package, operation)` label when invoked from a runtime package manifest.
    pub fn with_operation_label(
        mut self,
        package: impl Into<String>,
        operation: impl Into<String>,
    ) -> Self {
        self.operation_label = Some((package.into(), operation.into()));
        self
    }

    /// Derive a child [`RequestSpec`] with a child-derived cancellation token (downward only:
    /// child sees `parent.is_cancelled() || self.is_cancelled()`, never mutating parent).
    pub fn child(&self, child_request_id: u64, operation: OperationId) -> Self {
        Self {
            request_id: child_request_id,
            operation,
            hw_budget: self.hw_budget,
            engine_request_id: self.engine_request_id.clone(),
            operation_label: None,
            streaming_block_threshold_bytes: self.streaming_block_threshold_bytes,
            cancel_token: self.cancel_token.child(),
        }
    }

    /// Hierarchical cancellation token for this request.
    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }

    /// Cooperatively cancel this request (propagates downward to derived child specs, never upward).
    #[inline]
    pub fn cancel(&self) {
        self.cancel_token.cancel();
    }

    /// Returns `true` if this request or any ancestor has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    /// Canonical `package.operation` label, preferring dynamic [`Self::operation_label`] when set.
    pub fn operation_display(&self) -> String {
        match &self.operation_label {
            Some((pkg, op)) => format!("{pkg}.{op}"),
            None => format!("{}.{}", self.operation.package, self.operation.operation),
        }
    }
}

/// Output of one admitted `r.compute(...)` tensor calculation.
#[derive(Debug, Clone)]
pub struct ComputeOutcome {
    pub exec: ExecOutput,
    pub step_down: StepDownReceipt,
    pub graph_fingerprint: GraphFingerprint,
    pub cache_hit: bool,
}

/// Host execution boundary isolating models from `cozy-runtime`, `varena`, `StepGraph`, and
/// `cuda_ffi` (`08-execution.md`: single-machine first, with clean seam for Phase 2 remote placement).
pub trait ComputeHost {
    /// Active request metadata, budget ceiling, and cancellation token.
    fn request_spec(&self) -> &RequestSpec;

    /// Allocate a fresh child request ID under the current root request.
    fn next_child_id(&mut self) -> u64;

    /// Compile (or reuse cached [`PlanLadder`] by [`GraphFingerprint`]), verify, and execute
    /// `graph` via [`OomStepDownRunner`].
    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome>;

    /// Optional nonblocking child-operation dispatcher wired to `Engine::calls`.
    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        None
    }
    /// Optional parent wait-permit hook released while awaiting pending children.
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        None
    }
}

/// Ergonomic request handle passed into thin-model entrypoints (`r.compute(...)` & `r.spawn(...)`).
pub struct Request<'a, H: ComputeHost> {
    host: &'a mut H,
}

impl<'a, H: ComputeHost> Request<'a, H> {
    /// Wrap a [`ComputeHost`] in a request handle.
    pub fn new(host: &'a mut H) -> Self {
        Self { host }
    }

    /// Inspect request metadata, budget, and cancellation token.
    #[inline]
    pub fn spec(&self) -> &RequestSpec {
        self.host.request_spec()
    }

    /// Check cooperative cancellation.
    pub fn check_cancelled(&self) -> AuthorResult<()> {
        if self.host.request_spec().is_cancelled() {
            Err(AuthorError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Execute one scoped tensor calculation belonging to the current request (`r.compute(...)`).
    ///
    /// Records `forward` ONCE into an [`OpGraph`], resolves weights & kernels, plans liveness &
    /// residency (cached by [`GraphFingerprint`]), verifies the schedule, and runs through
    /// [`OomStepDownRunner`].
    pub fn compute<F>(
        &mut self,
        input_descs: &[(&str, TensorDesc)],
        input_bytes: &[Vec<u8>],
        resolver: &dyn WeightResolver,
        forward: F,
    ) -> AuthorResult<ComputeOutcome>
    where
        F: for<'p> FnOnce(&Net<'p>, &[Value<'p>]) -> AuthorResult<Value<'p>>,
    {
        self.check_cancelled()?;
        if input_descs.len() != input_bytes.len() {
            return Err(AuthorError::InvalidOp {
                op: "Request::compute".to_owned(),
                detail: format!(
                    "input_descs len {} != input_bytes len {}",
                    input_descs.len(),
                    input_bytes.len()
                ),
            });
        }
        let graph = Net::record(input_descs, resolver, forward)?;
        let mut map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(input_bytes.iter()) {
            map.insert(val_id, bytes.clone());
        }
        self.host.run_graph(&graph, &map)
    }

    /// Eagerly enqueue a typed child operation (`cr-434` §8), returning immediately without running inline.
    pub fn spawn<I: Serialize, O: DeserializeOwned + 'a>(
        &mut self,
        op: Operation<I, O>,
        args: I,
    ) -> Child<'a, O> {
        let id = self
            .host
            .child_dispatcher()
            .and_then(|d| d.next_call_index())
            .unwrap_or_else(|| self.host.next_child_id());
        let cancel = self.host.request_spec().cancel_token();
        spawn_via_dispatcher(
            id,
            op,
            args,
            &cancel,
            self.host.child_dispatcher(),
            self.host.wait_permit(),
        )
    }
}

/// Concrete single-machine [`ComputeHost`] backed by any [`ExecBackend`] (such as
/// [`crate::exec::LiveExecBackend`]) with automatic [`PlanLadder`] caching by [`GraphFingerprint`].
pub struct LocalComputeHost<B: ExecBackend> {
    spec: RequestSpec,
    backend: B,
    plan_cache: BTreeMap<GraphFingerprint, PlanLadder>,
    next_child_seq: u64,
    dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
}

impl<B: ExecBackend> LocalComputeHost<B> {
    /// Construct a local single-machine host wrapping `backend`.
    pub fn new(spec: RequestSpec, backend: B) -> Self {
        Self {
            spec,
            backend,
            plan_cache: BTreeMap::new(),
            next_child_seq: 0,
            dispatcher: None,
            wait_permit: None,
        }
    }

    pub fn with_child_dispatcher(mut self, d: Arc<dyn ChildDispatcher>) -> Self {
        self.dispatcher = Some(d);
        self
    }
    pub fn with_wait_permit(mut self, p: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(Arc::new(SharedChildWaitPermit::new(p)));
        self
    }

    /// Borrow the underlying backend (e.g., to inspect [`crate::exec::LiveBackendStats`]).
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrow the underlying backend.
    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Number of compiled [`PlanLadder`]s cached by [`GraphFingerprint`].
    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }
}

impl<B: ExecBackend> ComputeHost for LocalComputeHost<B> {
    fn request_spec(&self) -> &RequestSpec {
        &self.spec
    }

    fn next_child_id(&mut self) -> u64 {
        let id = self.next_child_seq;
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if let Some(permit) = self.wait_permit.as_deref() {
            permit.ensure_device_ready()?;
        }
        let cache_hit = self.plan_cache.contains_key(&graph.fingerprint);
        if !cache_hit {
            let policy = self.spec.plan_search_policy_for(graph);
            let ladder =
                compile_plan_for_with_policy(graph, &self.backend, &self.spec.hw_budget, policy)?;
            self.plan_cache.insert(graph.fingerprint, ladder);
        }
        let ladder = &self.plan_cache[&graph.fingerprint];
        let (exec, step_down) = OomStepDownRunner::run(graph, ladder, &mut self.backend, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down,
            graph_fingerprint: graph.fingerprint,
            cache_hit,
        })
    }

    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        self.dispatcher.as_deref()
    }
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.clone()
    }
}

// ============================================================================
// Typed Slice Encoding Helpers (F32 / BF16 / FP16)
// ============================================================================

/// Encode an `f32` slice into raw little-endian bytes for `dtype` (`F32`, `Bf16`, or `Fp16`).
pub fn encode_f32_slice(values: &[f32], dtype: DType) -> AuthorResult<Vec<u8>> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Ok(out)
        }
        DType::Fp16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(AuthorError::InvalidOp {
            op: "encode_f32_slice".to_owned(),
            detail: format!("unsupported activation dtype {other}"),
        }),
    }
}

/// Decode raw little-endian bytes of `dtype` (`F32`, `Bf16`, or `Fp16`) into `Vec<f32>`.
pub fn decode_f32_slice(bytes: &[u8], dtype: DType) -> AuthorResult<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(F32)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 4", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(Bf16)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 2", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        DType::Fp16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(Fp16)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 2", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        other => Err(AuthorError::InvalidOp {
            op: "decode_f32_slice".to_owned(),
            detail: format!("unsupported activation dtype {other}"),
        }),
    }
}

#[cfg(test)]
mod streaming_policy_tests {
    use super::*;
    use crate::exec::graph::{BlockId, BlockSummary, GraphFingerprint, NodeId, OpGraph};
    use crate::exec::ulysses::UlyssesRankConfig;

    fn dummy_block_graph(num_blocks: usize, bytes_per_block: u64) -> OpGraph {
        let blocks = (0..num_blocks)
            .map(|i| BlockSummary {
                id: BlockId(i as u32),
                name: format!("blk.{i}"),
                enter_node: NodeId(0),
                exit_node: NodeId(0),
                weights: Vec::new(),
                weight_bytes: bytes_per_block,
                is_stripeable: true,
            })
            .collect();
        OpGraph {
            values: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            states: Vec::new(),
            nodes: Vec::new(),
            blocks,
            pinned_weights: Vec::new(),
            pinned_weight_bytes: 0,
            is_stripeable: true,
            ulysses_rank: UlyssesRankConfig::default(),
            fingerprint: GraphFingerprint([0; 4]),
        }
    }

    #[test]
    fn streaming_block_threshold_skips_pinning_only_above_threshold() {
        let gib = 1024u64 * 1024 * 1024;
        let spec = RequestSpec::new(
            1,
            crate::author::OperationId::new("test", "te"),
            HardwareBudget {
                usable_vram_bytes: 30 * gib,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 16.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .with_streaming_block_threshold_bytes(6 * gib);

        // Large 50-block TE backbone (25 GiB > 6 GiB) disables pinning -> FullDoubleBuffered.
        let big_te = dummy_block_graph(50, 512 * 1024 * 1024);
        let big_pol = spec.plan_search_policy_for(&big_te);
        assert!(!big_pol.allow_full_resident);
        assert!(!big_pol.allow_partial_resident_pin);
        assert!(big_pol.allow_double_buffered);

        // Smaller 27-block vision tower (1.3 GiB <= 6 GiB) retains FullResident pinning.
        let vis = dummy_block_graph(27, 48 * 1024 * 1024);
        let vis_pol = spec.plan_search_policy_for(&vis);
        assert!(vis_pol.allow_full_resident);
        assert!(vis_pol.allow_partial_resident_pin);

        // Child spec propagates threshold downward.
        let child = spec.child(2, crate::author::OperationId::new("test", "sub"));
        assert_eq!(child.streaming_block_threshold_bytes, Some(6 * gib));
    }
}
