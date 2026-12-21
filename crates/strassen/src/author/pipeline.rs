//! Reusable platform execution pipelines (`run_tiled_2d`, `run_diffusion_loop`, and the
//! single-machine-first `Request` / `ComputeHost` `compute` + `spawn_child` seam) deleting ~80%
//! of duplicated `plugin.rs`, `runner.rs`, and `tiling.rs` boilerplate across model crates
//! (`strassen::author::pipeline`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult, Net, Value, WeightResolver, WeightSlot};
use crate::author::tiling::{TileRect2d, extract_tile_nchw_f32, open_ramp_1d, plan_tile_axis};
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

/// Plan `graph` for `backend`, asking the backend to prepare each kernel whose workspace only
/// preparation can measure (cuDNN / cuBLASLt plans, D18) instead of planning on a guess.
pub fn compile_plan_for<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    compile_plan_ladder_prepared(
        graph,
        backend.target(),
        hw_budget,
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
    /// Minimum vertical overlap in input pixels; also the seam ramp width.
    pub overlap_y: usize,
    /// Minimum horizontal overlap in input pixels; also the seam ramp width.
    pub overlap_x: usize,
    /// Tile sizes are multiples of this (DAT2: 32), unless one tile covers the axis.
    pub align: usize,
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
            align: 1,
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

    pub fn with_align(mut self, align: usize) -> Self {
        self.align = align.max(1);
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
/// - Each axis gets the fewest equal tiles ([`plan_tile_axis`]), so one recorded graph and one
///   plan ladder serve every tile.
/// - Seams blend with the open-interval ramp ([`open_ramp_1d`], `overlap * scale` wide),
///   accumulated in f64.
/// - OOM: first the residency tiers via [`OomStepDownRunner`]; when those are exhausted, or the
///   floor is infeasible, the tile is halved toward `min_tile_size` and the grid is replanned.
/// - Cancellation is checked before every tile; progress is reported after each.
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
    let out_hw = out_height * out_width;
    let cancel = callbacks.cancel_token();
    let mut tile = (config.tile_height, config.tile_width);
    let mut overlap = (config.overlap_y, config.overlap_x);
    let mut tile_halvings = 0usize;

    'grid_attempt: loop {
        let rows = plan_tile_axis(in_height, tile.0, overlap.0, config.align)?;
        let cols = plan_tile_axis(in_width, tile.1, overlap.1, config.align)?;
        let (th, tw) = (rows.size, cols.size);
        // Halve from the planned size, keeping the overlap below the tile; `None` at the floor.
        let halved = |(oy, ox): (usize, usize)| {
            let floor = config.min_tile_size.max(1);
            let next = ((th / 2).max(floor).min(th), (tw / 2).max(floor).min(tw));
            let next_overlap = (oy.min(next.0 / 2), ox.min(next.1 / 2));
            (next != (th, tw)).then_some((next, next_overlap))
        };

        let in_desc = TensorDesc::new(vec![1, in_channels, th, tw], config.dtype, config.layout);
        let graph = Net::record_with_slot(
            config.weight_slot.clone(),
            &[("tile_in", in_desc)],
            resolver,
            |net, inputs| forward(net, inputs[0]),
        )?;
        let ladder = match compile_plan_for(&graph, backend, &config.hw_budget) {
            Ok(ladder) => ladder,
            Err(err @ PlanError::InfeasibleFloor { .. }) => {
                backend.drain_and_release_ephemeral();
                if let Some((next, next_overlap)) = halved(overlap) {
                    (tile, overlap) = (next, next_overlap);
                    tile_halvings += 1;
                    continue 'grid_attempt;
                }
                return Err(AuthorError::Plan(err));
            }
            Err(err) => return Err(AuthorError::Plan(err)),
        };
        let out_val = graph.outputs[0];
        let out_dtype = graph
            .value_desc(out_val)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "run_tiled_2d".to_owned(),
                detail: "missing output tensor descriptor".to_owned(),
            })?
            .dtype;

        let (oth, otw) = (th * scale, tw * scale);
        let mut acc = vec![0.0_f64; out_channels * out_hw];
        let mut weight_sum = vec![0.0_f64; out_hw];
        let total_tiles = rows.origins.len() * cols.origins.len();
        let mut receipts = Vec::with_capacity(total_tiles);
        let mut total_allocs: u64 = 0;

        for &y in &rows.origins {
            let ramp_y = open_ramp_1d(oth, y > 0, y + th < in_height, overlap.0 * scale);
            for &x in &cols.origins {
                if cancel.load(Ordering::Acquire) {
                    return Err(AuthorError::Cancelled);
                }
                let rect = TileRect2d {
                    y,
                    x,
                    height: th,
                    width: tw,
                };
                let tile_f32 =
                    extract_tile_nchw_f32(image_nchw, in_channels, in_height, in_width, rect);
                let tile_bytes = encode_f32_slice(&tile_f32, config.dtype)?;
                let inputs = BTreeMap::from([(graph.inputs[0], tile_bytes)]);

                let (exec_out, receipt) =
                    match OomStepDownRunner::run(&graph, &ladder, backend, &inputs) {
                        Ok(pair) => pair,
                        Err(ExecError::LadderExhausted { .. }) => {
                            backend.drain_and_release_ephemeral();
                            let Some((next, next_overlap)) = halved(overlap) else {
                                let last_error = format!("{th}x{tw} tiles OOM at min_tile_size");
                                let attempted = ladder.plans.len();
                                return Err(AuthorError::Exec(ExecError::LadderExhausted {
                                    attempted,
                                    last_error,
                                }));
                            };
                            (tile, overlap) = (next, next_overlap);
                            tile_halvings += 1;
                            continue 'grid_attempt;
                        }
                        Err(err) => return Err(AuthorError::Exec(err)),
                    };
                total_allocs = total_allocs.saturating_add(exec_out.allocations_during_run);
                receipts.push(receipt);

                let out_tile = decode_f32_slice(&exec_out.outputs[&out_val], out_dtype)?;
                if out_tile.len() != out_channels * oth * otw {
                    return Err(AuthorError::InvalidShape {
                        op: "run_tiled_2d".to_owned(),
                        detail: format!(
                            "tile output len {} != [1, {out_channels}, {oth}, {otw}]",
                            out_tile.len()
                        ),
                    });
                }
                let ramp_x = open_ramp_1d(otw, x > 0, x + tw < in_width, overlap.1 * scale);
                for (r, &wy) in ramp_y.iter().enumerate() {
                    let row = (y * scale + r) * out_width + x * scale;
                    for (c, &wx) in ramp_x.iter().enumerate() {
                        let w = f64::from(wy * wx);
                        weight_sum[row + c] += w;
                        for ch in 0..out_channels {
                            let v = f64::from(out_tile[(ch * oth + r) * otw + c]);
                            acc[ch * out_hw + row + c] += v * w;
                        }
                    }
                }
                callbacks.on_progress(receipts.len(), total_tiles, 0.0);
            }
        }

        // Every pixel has positive weight: the open ramp never reaches zero.
        let output = acc
            .iter()
            .enumerate()
            .map(|(i, &v)| (v / weight_sum[i % out_hw]) as f32)
            .collect();
        return Ok(Tiled2dOutcome {
            output,
            out_channels,
            out_height,
            out_width,
            tiles_processed: total_tiles,
            tile_halvings,
            final_tile_height: th,
            final_tile_width: tw,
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
    let out_val = graph.outputs[0];
    let out_dtype = graph
        .value_desc(out_val)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "run_diffusion_loop".to_owned(),
            detail: "missing output descriptor".to_owned(),
        })?
        .dtype;

    let mut residency_modes = Vec::with_capacity(total_steps);
    let mut step_downs_total = 0usize;
    let mut total_allocs = 0u64;
    let mut prefix_kv_version = 0u64;

    let mut eval_model = |step_in: &StepInput,
                          cur_latent: &[f32],
                          backend: &mut B,
                          residency_modes: &mut Vec<ResidencyMode>,
                          step_downs_total: &mut usize,
                          total_allocs: &mut u64|
     -> AuthorResult<Vec<f32>> {
        let mut inputs = build_extra_inputs(step_in, extra_val_ids)?;
        inputs.insert(latent_val, encode_f32_slice(cur_latent, config.dtype)?);
        let (exec_out, receipt) = OomStepDownRunner::run(&graph, &ladder, backend, &inputs)?;
        residency_modes.push(receipt.winning_mode);
        *step_downs_total = step_downs_total.saturating_add(receipt.step_downs);
        *total_allocs = total_allocs.saturating_add(exec_out.allocations_during_run);
        decode_f32_slice(&exec_out.outputs[&out_val], out_dtype)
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

        let pred_cond = eval_model(
            &cond_step,
            &latent_f32,
            backend,
            &mut residency_modes,
            &mut step_downs_total,
            &mut total_allocs,
        )?;

        let velocity = match config.cfg {
            CfgMode::Disabled => pred_cond,
            CfgMode::Sequential { guidance_scale } => {
                if cancel.load(Ordering::Acquire) {
                    return Err(AuthorError::Cancelled);
                }
                let uncond_step = StepInput {
                    is_uncond_pass: true,
                    ..cond_step
                };
                let pred_uncond = eval_model(
                    &uncond_step,
                    &latent_f32,
                    backend,
                    &mut residency_modes,
                    &mut step_downs_total,
                    &mut total_allocs,
                )?;
                pred_uncond
                    .iter()
                    .zip(pred_cond.iter())
                    .map(|(&u, &c)| u + guidance_scale * (c - u))
                    .collect()
            }
        };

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
                    let next_step = StepInput {
                        sigma: sigma_next,
                        ..cond_step
                    };
                    let v_next = eval_model(
                        &next_step,
                        &x_euler,
                        backend,
                        &mut residency_modes,
                        &mut step_downs_total,
                        &mut total_allocs,
                    )?;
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
    plan_cache: BTreeMap<GraphFingerprint, PlanLadder>,
    next_child_seq: u64,
}

impl<B: ExecBackend> LocalComputeHost<B> {
    /// Construct a local single-machine host wrapping `backend`.
    pub fn new(spec: RequestSpec, backend: B) -> Self {
        Self {
            spec,
            backend,
            plan_cache: BTreeMap::new(),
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
        let cache_hit = self.plan_cache.contains_key(&graph.fingerprint);
        if !cache_hit {
            let ladder = compile_plan_for(graph, &self.backend, &self.spec.hw_budget)?;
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
