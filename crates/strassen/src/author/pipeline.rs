//! Reusable platform execution pipelines (`run_tiled_2d`, `run_diffusion_loop`, and the
//! single-machine-first `Request` / `ComputeHost` `compute` + `spawn_child` seam) deleting ~80%
//! of duplicated `plugin.rs`, `runner.rs`, and `tiling.rs` boilerplate across model crates
//! (`strassen::author::pipeline`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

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
    HardwareBudget, PlanLadder, ResidencyMode, compile_plan_ladder_prepared,
};
use crate::model::RunCallbacks;
use crate::toolkit::diffusion::{TimestepSchedule, bf16_bits_to_f32, f32_to_bf16_bits};
use crate::toolkit::noise::TorchCpuRng;
use crate::v1::adapter::{f16_bits_to_f32, f32_to_f16_bits};

// Clamp an already net caller grant against the independent backend ceiling.
fn plan_budget(mut budget: HardwareBudget, capacity: Option<u64>) -> HardwareBudget {
    if let Some(bytes) = capacity {
        budget.usable_vram_bytes = budget.usable_vram_bytes.min(bytes);
    }
    budget
}

/// Plan `graph` for `backend`, asking the backend to prepare each kernel whose workspace only
/// preparation can measure (cuDNN / cuBLASLt plans, D18) instead of planning on a guess.
pub fn compile_plan_for<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    let budget = plan_budget(*hw_budget, backend.plan_capacity_bytes());
    compile_plan_ladder_prepared(
        graph,
        backend.target(),
        &budget,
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
    )?;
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
            let tile_f32 = extract_tile_nchw_f32(image_nchw, in_channels, in_height, in_width, rect);
            let tile_bytes = encode_f32_slice(&tile_f32, config.dtype)?;
            let mut inputs = BTreeMap::new();
            inputs.insert(graph.inputs[0], tile_bytes);

            let (exec_out, receipt) = match OomStepDownRunner::run(graph, ladder, backend, &inputs) {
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
            let out_desc = graph.value_desc(out_val).ok_or_else(|| AuthorError::InvalidOp {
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

    pub fn with_adapter_slot(
        mut self,
        target: impl Into<String>,
        slot: impl Into<String>,
    ) -> Self {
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
    let velocity_desc = graph.value_desc(out_val).ok_or_else(|| AuthorError::InvalidOp {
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
            let pass = StepInput { is_uncond_pass, ..step };
            let mut inputs = build_extra_inputs(&pass, extra_val_ids)?;
            inputs.insert(latent_val, encode_f32_slice(latent, config.dtype)?);
            if cancel.load(Ordering::Acquire) {
                return Err(AuthorError::Cancelled);
            }
            let (out, receipt) = OomStepDownRunner::run(&graph, &ladder, backend, &inputs)?;
            residency_modes.push(receipt.winning_mode);
            step_downs_total = step_downs_total.saturating_add(receipt.step_downs);
            total_allocs = total_allocs.saturating_add(out.allocations_during_run);
            let bytes = out.outputs.get(&out_val).ok_or_else(|| AuthorError::InvalidOp {
                op: "run_diffusion_loop".to_owned(),
                detail: "missing velocity output".to_owned(),
            })?;
            if bytes.len() as u64 != velocity_bytes {
                return Err(AuthorError::InvalidShape {
                    op: "run_diffusion_loop".to_owned(),
                    detail: format!("expected {velocity_bytes} velocity bytes, got {}", bytes.len()),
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
            .with_cfg(CfgMode::Sequential { guidance_scale: 2.0 })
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
        }).unwrap();
        // Without guidance the first step gives 3.6875 and the final slope is 4.6875.
        assert_eq!(result.latent_f32, [0.171875]);
        assert_eq!(points, [(0, 1.0, 0.75, -0.25), (1, 0.75, 0.0, -0.75), (1, 0.75, 0.0, -0.75)]);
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
                |net, x| if shorter { net.slice(x[0], 1, 0, 1) } else { net.reshape(x[0], [2, 1]) },
                |_, _| {
                    evaluations += 1;
                    Ok(BTreeMap::new())
                },
            );
            assert!(matches!(result, Err(AuthorError::InvalidShape { .. })), "{result:?}");
            assert_eq!(evaluations, 0);
        }
    }
}

// ============================================================================
// Single-Machine-First `Request` / `ComputeHost` Seam (`compute` + `spawn_child`)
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
#[derive(Debug, Clone)]
pub struct RequestSpec {
    pub request_id: u64,
    pub operation: OperationId,
    pub hw_budget: HardwareBudget,
    pub cancel: Arc<AtomicBool>,
}

impl RequestSpec {
    pub fn new(request_id: u64, operation: OperationId, hw_budget: HardwareBudget) -> Self {
        Self {
            request_id,
            operation,
            hw_budget,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    /// One process-local request ID for standalone hosts without a scheduler ID.
    /// Allocation is independent of the plan cache and the engine's job IDs.
    pub fn next_local_id() -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }

    /// Standalone invocations have no worker grant. Use the configured engine ceiling
    /// so that the same backend's warm weights are never deducted twice.
    pub fn standalone(engine: &crate::Engine, operation: OperationId, cap: Option<u64>) -> Self {
        Self::for_limits(Self::next_local_id(), operation, engine.vram_budget_bytes(), cap, 1)
    }

    /// Planning estimates shared by live invocation and standalone callers.
    pub fn for_limits(
        request_id: u64,
        operation: OperationId,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
        steps: usize,
    ) -> Self {
        Self::new(request_id, operation, HardwareBudget {
            usable_vram_bytes,
            vram_cap_bytes,
            pcie_h2d_gbps: 25.0,
            steps: steps.max(1),
            block_compute_ms_hint: 5.0,
        })
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Derive a child [`RequestSpec`] sharing the root cancellation token and budget ceiling.
    pub fn child(&self, child_request_id: u64, operation: OperationId) -> Self {
        Self {
            request_id: child_request_id,
            operation,
            hw_budget: self.hw_budget,
            cancel: Arc::clone(&self.cancel),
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

/// Must-use eager handle returned synchronously by [`Request::spawn_child`] (`07-authoring-contract.md`).
///
/// Dropping an unjoined `ChildHandle` cancels its child token cleanly so no orphan work detaches.
#[must_use = "ChildHandle must be joined (or explicitly cancelled) so child work cannot orphan"]
pub struct ChildHandle<O> {
    child_request_id: u64,
    operation: OperationId,
    cancel: Arc<AtomicBool>,
    outcome: Option<AuthorResult<O>>,
}

impl<O> ChildHandle<O> {
    /// Construct a handle holding an already-resolved eager single-machine child outcome.
    pub fn resolved(
        child_request_id: u64,
        operation: OperationId,
        cancel: Arc<AtomicBool>,
        outcome: AuthorResult<O>,
    ) -> Self {
        Self {
            child_request_id,
            operation,
            cancel,
            outcome: Some(outcome),
        }
    }

    #[inline]
    pub const fn request_id(&self) -> u64 {
        self.child_request_id
    }

    #[inline]
    pub const fn operation(&self) -> OperationId {
        self.operation
    }

    /// Propagate cancellation to this child request.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    /// Consume the handle and return the child's typed result.
    pub fn join(mut self) -> AuthorResult<O> {
        self.outcome.take().unwrap_or(Err(AuthorError::Cancelled))
    }
}

impl<O> Drop for ChildHandle<O> {
    fn drop(&mut self) {
        if self.outcome.is_some() {
            // Unjoined handle dropped: mark child cancelled to guarantee zero orphaned work.
            self.cancel.store(true, Ordering::Release);
        }
    }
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
}

/// Ergonomic request handle passed into thin-model entrypoints (`r.compute(...)` & `r.spawn_child(...)`).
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
        if self.host.request_spec().cancel.load(Ordering::Acquire) {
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

    /// Eagerly spawn a typed child operation under the current request tree (`r.spawn_child(...)`),
    /// returning a must-use [`ChildHandle`] without leaking internal runtime or GPU handles.
    pub fn spawn_child<I, O, F>(
        &mut self,
        operation: OperationId,
        args: I,
        entrypoint: F,
    ) -> ChildHandle<O>
    where
        F: FnOnce(&RequestSpec, I) -> AuthorResult<O>,
    {
        let child_id = self.host.next_child_id();
        let child_spec = self.host.request_spec().child(child_id, operation);
        let cancel = Arc::clone(&child_spec.cancel);
        let outcome = if cancel.load(Ordering::Acquire) {
            Err(AuthorError::Cancelled)
        } else {
            entrypoint(&child_spec, args)
        };
        ChildHandle::resolved(child_id, operation, cancel, outcome)
    }
}

/// Concrete single-machine [`ComputeHost`] backed by any [`ExecBackend`] (such as
/// [`crate::exec::LiveExecBackend`]) with automatic [`PlanLadder`] caching by [`GraphFingerprint`].
pub struct LocalComputeHost<B: ExecBackend> {
    spec: RequestSpec,
    backend: B,
    plan_cache: VecDeque<CachedPlan>,
    next_child_seq: u64,
}

#[cfg(test)]
mod host_tests;

// Bound metadata across arbitrary prompt lengths, tiles and aspect ratios.
// Plans are cheap to reconstruct and never own the backend's resident weights.
const HOT_PLANS: usize = 8;

struct CachedPlan {
    fingerprint: GraphFingerprint,
    target: crate::exec::ExecTarget,
    budget: HardwareBudget,
    ladder: PlanLadder,
}

impl<B: ExecBackend> LocalComputeHost<B> {
    /// Attach the next admitted request to this warm backend. A request replaces
    /// its predecessor's cancellation scope and grant, never its bound weights.
    /// The owner supplies the spec. A model receives the returned request.
    pub fn begin_request(&mut self, spec: RequestSpec) -> Request<'_, Self> {
        if self.spec.request_id != spec.request_id {
            self.next_child_seq = 1;
        }
        self.spec = spec;
        Request::new(self)
    }

    /// Construct a local single-machine host wrapping `backend`.
    pub fn new(spec: RequestSpec, backend: B) -> Self {
        Self {
            spec,
            backend,
            plan_cache: VecDeque::new(),
            next_child_seq: 1,
        }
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

    /// Number of cached plans across graph shapes, target devices and admitted budgets.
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
        let id = self
            .spec
            .request_id
            .saturating_mul(1000)
            .saturating_add(self.next_child_seq);
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome> {
        if self.spec.cancel.load(Ordering::Acquire) {
            return Err(AuthorError::Cancelled);
        }
        let target = self.backend.target();
        let budget = plan_budget(self.spec.hw_budget, self.backend.plan_capacity_bytes());
        let fingerprint = graph.fingerprint;
        let hit = self.plan_cache.iter().position(|cached| {
            cached.fingerprint == fingerprint && cached.target == target && cached.budget == budget
        });
        let cached = match hit.and_then(|pos| self.plan_cache.remove(pos)) {
            Some(cached) => cached,
            None => {
                let prepared = compile_plan_for(graph, &self.backend, &budget);
                // Workspace queries may have blocked. A cancelled request must
                // not evict a hot plan or start preparing device allocations.
                Request::new(self).check_cancelled()?;
                CachedPlan { fingerprint, target, budget, ladder: prepared? }
            }
        };
        if self.plan_cache.len() == HOT_PLANS {
            self.plan_cache.pop_back();
        }
        self.plan_cache.push_front(cached);
        let cache_hit = hit.is_some();
        let ladder = &self.plan_cache[0].ladder;
        let (exec, step_down) = OomStepDownRunner::run(graph, ladder, &mut self.backend, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down,
            graph_fingerprint: graph.fingerprint,
            cache_hit,
        })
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
