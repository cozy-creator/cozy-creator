//! Shared 5-phase `RegionE` early-step Q-pruning + frozen background KV driver (`cr-744`).
//!
//! Unifies probe, scale-invariant ROI selection, proactive free-VRAM headroom gating,
//! frozen-KV capture, pruned active-token denoising, mid-schedule refresh + late-change drift
//! unfreeze, OOM fallback, structured telemetry (`output_meta` + `tracing`), and `cr-497`
//! step-boundary pause/resume determinism across all multi-step image-edit DiTs (`flux-3-klein`,
//! `qwen-image-2`, `ideogram-4-6`, `minimax-h3`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.

#![forbid(unsafe_code)]

use strassen::diffusion::{
    analytical_bg_weights, check_regione_refresh_drift, estimate_x0_from_euler_step_f32,
    i32_vec_to_host_tensor, interpolate_bg_tokens, regione_author_err,
    scatter_active_and_frozen_tokens, select_regione_partition,
};
use strassen::prelude::{
    AuthorError, AuthorResult, DType, MemoryPhase, RegioneBypassReason, RegioneDecision,
    RegionePartition, RegionePruneConfig, RegioneRefreshVerdict, RegioneSchedule,
    RegioneSelectionStats, RegioneTelemetry, Request, SampleOutcome, Tensor, YieldCheck,
};

use crate::step_checkpoint::{RegionePauseDevice, RegionePauseHost, RegionePauseMeta};

/// Static geometry, token axis, schedule, and config for a RegionE-enabled image-edit DiT.
#[derive(Clone, Copy, Debug)]
pub struct RegioneTarget {
    pub rows: usize,
    pub cols: usize,
    pub channels: usize,
    /// Latent token axis (`0` for 2D `[N, C]` models like FLUX.3 Klein; `1` for 3D `[1, N, C]`
    /// models like Qwen-Image 2.1).
    pub token_axis: usize,
    pub schedule: RegioneSchedule,
    pub config: RegionePruneConfig,
}

impl RegioneTarget {
    #[inline]
    pub const fn total_tokens(&self) -> usize {
        self.rows * self.cols
    }
}

/// Unified outcome returned by [`run_regione_denoise`].
pub enum RegioneOutcome<'r> {
    Completed {
        latent: Tensor<'r>,
        telemetry: RegioneTelemetry,
        /// Coarse `M_dit` row-major `(rows, cols)` boolean active grid when RegionE stayed pruned
        /// to completion (`None` when bypassed or unfrozen at refresh), retained for downstream
        /// post-VAE Pixel-Snapback handoff (`cr-767` / `cr-766`).
        active_mask: Option<Vec<bool>>,
    },
    Paused {
        latent: Tensor<'r>,
        next_step: usize,
        total_steps: usize,
        regione_pause: Option<RegionePauseDevice<'r>>,
    },
}

/// Outcome of a model's single-step frozen-KV capture callback [`RegioneStepper::run_capture_step`].
pub enum RegioneCaptureOutcome<'r, BgKv> {
    /// Capture succeeded; `next_latent` is `Some` when `compute_euler_next == true`.
    Captured {
        next_latent: Option<Tensor<'r>>,
        bg_kv: BgKv,
        /// Whether `bg_kv` uses FP8 `KvCache` storage (`true`) vs BF16 tensors (`false`),
        /// persisted in [`RegionePauseMeta::Active`] for bit-exact pause/resume determinism.
        bg_kv_fp8: bool,
    },
    /// Insufficient remaining VRAM/RAM headroom to capture `bg_kv` without evicting pinned
    /// weights; driver cleanly bypasses RegionE (`RegioneBypassReason::VramBudget`) and finishes
    /// on 100% full canvas.
    BypassVram,
}

/// Outcome of a model's pruned active-token denoising range [`RegioneStepper::run_pruned_range`].
pub enum RegionePrunedOutcome<'r> {
    Completed(Tensor<'r>),
    Paused {
        x_active: Tensor<'r>,
        next_step: usize,
        total_steps: usize,
    },
    /// Memory pressure hit at `at_step` (`lo <= at_step < hi`); driver drops `bg_kv`, scatters
    /// `x_active` with analytical background at `sigmas[at_step]`, and finishes full canvas.
    FallbackVram {
        x_active: Tensor<'r>,
        at_step: usize,
    },
}

/// Result of checking live remaining GPU VRAM headroom before allocating RegionE frozen `bg_kv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegioneHeadroom {
    /// CPU host (`!snap.has_live_vram`) or GPU has enough remaining
    /// free VRAM after releasing finished ephemeral arenas (without evicting pinned weights).
    Fits {
        free_vram_bytes: u64,
        vram_budget_bytes: u64,
        is_cpu: bool,
    },
    /// Remaining free VRAM after releasing ephemera is below `required_bytes`.
    Insufficient {
        free_vram_bytes: u64,
        required_bytes: u64,
        vram_budget_bytes: u64,
    },
}

impl RegioneHeadroom {
    #[inline]
    pub const fn fits(self) -> bool {
        matches!(self, Self::Fits { .. })
    }

    #[inline]
    pub const fn free_vram_bytes(self) -> u64 {
        match self {
            Self::Fits { free_vram_bytes, .. } | Self::Insufficient { free_vram_bytes, .. } => {
                free_vram_bytes
            }
        }
    }
}

/// Reclaim dropped handles, release finished probe/phase ephemeral arenas (preserving ALL resident
/// pinned weights!), trim empty `varena` slabs + CUDA graph mempool, and verify that live remaining
/// GPU free VRAM is at least `required_bytes`.
///
/// Always returns [`RegioneHeadroom::Fits`] with `is_cpu = true` on CPU hosts
/// (`!snap.has_live_vram`); on any live GPU (`snap.has_live_vram == true`), ALWAYS checks live
/// remaining `free_vram_bytes >= required_bytes` (even when `vram_budget_bytes == 0` or
/// `free_vram_bytes == 0`).
pub fn check_regione_vram_headroom(
    req: &mut Request<'_>,
    required_bytes: u64,
) -> RegioneHeadroom {
    let snap0 = req.memory_phase(MemoryPhase::Inspect);
    if !snap0.has_live_vram {
        return RegioneHeadroom::Fits {
            free_vram_bytes: 0,
            vram_budget_bytes: snap0.vram_budget_bytes,
            is_cpu: true,
        };
    }
    let snap = req.memory_phase(MemoryPhase::ReleaseEphemera);
    if snap.free_vram_bytes >= required_bytes {
        RegioneHeadroom::Fits {
            free_vram_bytes: snap.free_vram_bytes,
            vram_budget_bytes: snap.vram_budget_bytes,
            is_cpu: false,
        }
    } else {
        RegioneHeadroom::Insufficient {
            free_vram_bytes: snap.free_vram_bytes,
            required_bytes,
            vram_budget_bytes: snap.vram_budget_bytes,
        }
    }
}

/// Record structured `regione` telemetry into BOTH `req.set_output_meta("regione", ...)` (so
/// `cozy run show --json` always exposes `regione_pruned`, `active_tokens`, `total_tokens`,
/// `bypass_reason`, `unfrozen_at_refresh` directly) and `tracing::info!`.
pub fn record_regione_telemetry(
    req: &mut Request<'_>,
    model_label: &str,
    telem: &RegioneTelemetry,
) {
    req.set_output_meta("regione", telem.to_output_meta());
    tracing::info!(
        model = model_label,
        regione_pruned = telem.regione_pruned,
        unfrozen_at_refresh = telem.unfrozen_at_refresh,
        probe_steps = telem.probe_steps,
        probe_sigma = telem.probe_sigma,
        raw_active_tokens = telem.raw_active_tokens,
        dilated_active_tokens = telem.dilated_active_tokens,
        active_tokens = telem.active_tokens,
        bucket_tokens = telem.bucket_tokens,
        total_tokens = telem.total_tokens,
        pruned_steps = telem.pruned_steps,
        refresh_performed = telem.refresh_performed,
        bypass_reason = telem
            .bypass_reason
            .map_or("none", RegioneBypassReason::as_str),
        global_mean_shift = telem.global_mean_shift,
        max_channel_mean_shift = telem.max_channel_mean_shift,
        max_quadrant_mean_shift = telem.max_quadrant_mean_shift,
        quadrant_contrast_shift = telem.quadrant_contrast_shift,
        radial_contrast_shift = telem.radial_contrast_shift,
        ring_p50_energy = telem.ring_p50_energy,
        inactive_mean_energy = telem.inactive_mean_energy,
        p50_energy = telem.p50_energy,
        max_cell_energy = telem.max_cell_energy,
        "Level 2 RegionE Q-pruning telemetry"
    );
}

/// Model-specific step callbacks plugged into the single shared 5-phase RegionE driver
/// [`run_regione_denoise`].
#[allow(async_fn_in_trait)]
pub trait RegioneStepper<'r> {
    /// Per-partition model-specific device tensors derived from `active_idx` (e.g., gathered active
    /// RoPE tables).
    type ActiveAux;
    /// Captured frozen background KV storage (e.g., BF16 `Vec<(Tensor, Tensor)>` pairs or a
    /// tiered FP8 `KvCache`).
    type BgKv;

    fn model_label(&self) -> &'static str;

    fn progress_stage(&self) -> Option<&'static str>;

    /// Full denoising sigma schedule (`len == total_steps + 1`, ending at `0.0`).
    fn sigmas(&self) -> &[f64];

    /// Extract the clean source latent `z_src` corresponding to the target spatial grid on device.
    async fn slice_z_src(&mut self, req: &mut Request<'r>) -> AuthorResult<Tensor<'r>>;

    /// Prepare model-specific active-token auxiliary tensors once when a [`RegionePartition`] is
    /// selected or restored from a checkpoint.
    async fn prepare_active_aux(
        &mut self,
        req: &mut Request<'r>,
        active_idx: &Tensor<'r>,
    ) -> AuthorResult<Self::ActiveAux>;

    /// Execute full-canvas denoising over step range `lo..hi` (`0 <= lo < hi <= total_steps`).
    async fn run_full_range(
        &mut self,
        req: &mut Request<'r>,
        latent: Tensor<'r>,
        lo: usize,
        hi: usize,
    ) -> AuthorResult<SampleOutcome<'r, Tensor<'r>>>;

    /// Execute ONE full-canvas step at `step_idx` while capturing post-RoPE frozen background KV
    /// at `frozen_idx`.
    #[allow(clippy::too_many_arguments)]
    async fn run_capture_step(
        &mut self,
        req: &mut Request<'r>,
        latent: &Tensor<'r>,
        step_idx: usize,
        frozen_idx: &Tensor<'r>,
        bucket_tokens: usize,
        frozen_tokens: usize,
        compute_euler_next: bool,
        force_fp8: Option<bool>,
    ) -> AuthorResult<RegioneCaptureOutcome<'r, Self::BgKv>>;

    /// Execute pruned active-token denoising over `lo..hi` using `active_aux` and `bg_kv`.
    #[allow(clippy::too_many_arguments)]
    async fn run_pruned_range(
        &mut self,
        req: &mut Request<'r>,
        x_active: Tensor<'r>,
        lo: usize,
        hi: usize,
        active_aux: &Self::ActiveAux,
        bg_kv: &mut Self::BgKv,
    ) -> AuthorResult<RegionePrunedOutcome<'r>>;
}

struct RegioneDriverState<'r, Aux> {
    partition: RegionePartition,
    active_idx: Tensor<'r>,
    frozen_idx: Tensor<'r>,
    scatter_inv_perm: Tensor<'r>,
    z_src_frozen: Tensor<'r>,
    aux: Aux,
    x_bg_anchor: Option<Tensor<'r>>,
    sigma_anchor: f64,
    x_kv_capture: Option<Tensor<'r>>,
    kv_capture_step: usize,
    refresh_performed: bool,
    bg_kv_fp8: bool,
    token_axis: usize,
    model_label: &'static str,
}

impl<'r, Aux> RegioneDriverState<'r, Aux> {
    async fn from_partition<S>(
        req: &mut Request<'r>,
        stepper: &mut S,
        partition: RegionePartition,
        token_axis: usize,
    ) -> AuthorResult<Self>
    where
        S: RegioneStepper<'r, ActiveAux = Aux>,
    {
        let active_idx = req
            .import(i32_vec_to_host_tensor(&partition.active_indices)?)
            .await?;
        let frozen_idx = req
            .import(i32_vec_to_host_tensor(&partition.frozen_indices)?)
            .await?;
        let scatter_inv_perm = req
            .import(i32_vec_to_host_tensor(&partition.scatter_inv_perm)?)
            .await?;
        let aux = stepper.prepare_active_aux(req, &active_idx).await?;
        let z_src = stepper.slice_z_src(req).await?;
        let z_src_frozen = req
            .compute(&(&z_src, &frozen_idx), |ops, (z0, fi)| {
                let z0_f32 = if ops.dtype(z0)? == DType::F32 {
                    z0
                } else {
                    ops.cast(z0, DType::F32)?
                };
                ops.gather_rows(z0_f32, fi, token_axis)
            })
            .await?;
        Ok(Self {
            partition,
            active_idx,
            frozen_idx,
            scatter_inv_perm,
            z_src_frozen,
            aux,
            x_bg_anchor: None,
            sigma_anchor: 1.0,
            x_kv_capture: None,
            kv_capture_step: 0,
            refresh_performed: false,
            bg_kv_fp8: false,
            token_axis,
            model_label: stepper.model_label(),
        })
    }

    async fn scatter_with_bg_at_sigma(
        &self,
        req: &mut Request<'r>,
        x_active: &Tensor<'r>,
        sigma: f64,
    ) -> AuthorResult<Tensor<'r>> {
        let x_bg_anchor = self
            .x_bg_anchor
            .as_ref()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: format!("{}::regione_scatter", self.model_label),
                detail: "x_bg_anchor missing during scatter".into(),
            })?;
        let (w_src, w_anchor) = analytical_bg_weights(sigma, self.sigma_anchor)
            .map_err(|e| regione_author_err(&format!("{}::regione_bg_weights", self.model_label), e))?;
        let axis = self.token_axis;
        req.compute(
            &(
                (x_active, &self.z_src_frozen),
                (x_bg_anchor, &self.scatter_inv_perm),
            ),
            |ops, ((xa, zf), (xb, inv_perm))| {
                let bg = interpolate_bg_tokens(ops, zf, xb, w_src, w_anchor)?;
                scatter_active_and_frozen_tokens(ops, xa, bg, inv_perm, axis)
            },
        )
        .await
    }

    fn to_pause_device(&self, before_transition: bool) -> RegionePauseDevice<'r> {
        let active_mask = Some(self.partition.active_mask());
        if before_transition {
            RegionePauseDevice {
                meta: RegionePauseMeta::BeforeTransition {
                    stats: self.partition.stats,
                },
                active_mask,
                x_bg_anchor: None,
                x_kv_capture: None,
            }
        } else {
            RegionePauseDevice {
                meta: RegionePauseMeta::Active {
                    kv_capture_step: self.kv_capture_step,
                    sigma_anchor: self.sigma_anchor,
                    refresh_performed: self.refresh_performed,
                    bg_kv_fp8: self.bg_kv_fp8,
                    stats: self.partition.stats,
                },
                active_mask,
                x_bg_anchor: self.x_bg_anchor.clone(),
                x_kv_capture: self.x_kv_capture.clone(),
            }
        }
    }
}

fn take_paused_latent<'r>(
    model_label: &str,
    state_tensors: Vec<Tensor<'r>>,
) -> AuthorResult<Tensor<'r>> {
    state_tensors
        .into_iter()
        .next()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: format!("{model_label}::pause"),
            detail: "paused sampler returned empty state_tensors".into(),
        })
}

async fn read_z_src_host<'r, S: RegioneStepper<'r>>(
    req: &mut Request<'r>,
    stepper: &mut S,
) -> AuthorResult<Vec<f32>> {
    let z_src = stepper.slice_z_src(req).await?;
    req.readback(&z_src).await?.to_f32()
}

#[allow(clippy::too_many_arguments)]
async fn finish_full_canvas<'r, S: RegioneStepper<'r>>(
    req: &mut Request<'r>,
    stepper: &mut S,
    cur_lat: Tensor<'r>,
    from_step: usize,
    total_steps: usize,
    telemetry: RegioneTelemetry,
    pause_meta: Option<RegionePauseMeta>,
) -> AuthorResult<RegioneOutcome<'r>> {
    if from_step >= total_steps {
        return Ok(RegioneOutcome::Completed {
            latent: cur_lat,
            telemetry,
            active_mask: None,
        });
    }
    let model_label = stepper.model_label();
    match stepper.run_full_range(req, cur_lat, from_step, total_steps).await? {
        SampleOutcome::Completed(latent) => Ok(RegioneOutcome::Completed {
            latent,
            telemetry,
            active_mask: None,
        }),
        SampleOutcome::Paused {
            state_tensors,
            next_step,
            total_steps,
        } => Ok(RegioneOutcome::Paused {
            latent: take_paused_latent(model_label, state_tensors)?,
            next_step,
            total_steps,
            regione_pause: pause_meta.map(|meta| RegionePauseDevice {
                meta,
                active_mask: None,
                x_bg_anchor: None,
                x_kv_capture: None,
            }),
        }),
    }
}

/// Run the unified 5-phase `RegionE` early-step Q-pruning + frozen background KV denoising driver
/// for any multi-step image-edit DiT implementing [`RegioneStepper`].
pub async fn run_regione_denoise<'r, S: RegioneStepper<'r>>(
    req: &mut Request<'r>,
    stepper: &mut S,
    target: RegioneTarget,
    start_step: usize,
    init_latent: Tensor<'r>,
    resume_regione: Option<&RegionePauseHost>,
) -> AuthorResult<RegioneOutcome<'r>> {
    let sigmas: Vec<f64> = stepper.sigmas().to_vec();
    let total_steps = sigmas.len().saturating_sub(1);
    let total_tokens = target.total_tokens();
    let token_axis = target.token_axis;
    let model_label = stepper.model_label();
    let progress_stage = stepper.progress_stage();

    if start_step >= total_steps {
        let stats = RegioneSelectionStats {
            total_tokens,
            probe_sigma: target.schedule.probe_sigma,
            ..RegioneSelectionStats::default()
        };
        return Ok(RegioneOutcome::Completed {
            latent: init_latent,
            telemetry: RegioneTelemetry::bypassed(
                total_tokens,
                target.schedule.probe_steps,
                RegioneBypassReason::ResumedPastProbe,
                &stats,
            ),
            active_mask: None,
        });
    }

    // Establish `(reg_state, cur_step, x_active, bg_kv, x_full_at_refresh)` across fresh runs and
    // every `cr-497` pause/resume phase boundary.
    let (mut reg_state, mut cur_step, mut x_active, mut bg_kv, mut x_full_at_refresh) =
        match resume_regione {
            Some(RegionePauseHost {
                meta:
                    RegionePauseMeta::Bypassed {
                        reason,
                        stats,
                        unfrozen_at_refresh,
                    },
                ..
            }) => {
                let telem = if *unfrozen_at_refresh {
                    RegioneTelemetry::unfrozen_at_refresh(
                        stats,
                        target.schedule.probe_steps,
                        target.schedule.pruned_steps_before_refresh(),
                        *reason,
                    )
                } else {
                    RegioneTelemetry::bypassed(
                        total_tokens,
                        target.schedule.probe_steps,
                        *reason,
                        stats,
                    )
                };
                return finish_full_canvas(
                    req,
                    stepper,
                    init_latent,
                    start_step,
                    total_steps,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: *reason,
                        stats: *stats,
                        unfrozen_at_refresh: *unfrozen_at_refresh,
                    }),
                )
                .await;
            }
            None if start_step >= target.schedule.probe_steps => {
                let stats = RegioneSelectionStats {
                    total_tokens,
                    probe_sigma: target.schedule.probe_sigma,
                    ..RegioneSelectionStats::default()
                };
                let telem = RegioneTelemetry::bypassed(
                    total_tokens,
                    target.schedule.probe_steps,
                    RegioneBypassReason::ResumedPastProbe,
                    &stats,
                );
                return finish_full_canvas(
                    req,
                    stepper,
                    init_latent,
                    start_step,
                    total_steps,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::ResumedPastProbe,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
            Some(RegionePauseHost {
                meta:
                    RegionePauseMeta::Active {
                        kv_capture_step,
                        sigma_anchor,
                        refresh_performed,
                        bg_kv_fp8,
                        ..
                    },
                partition: Some(partition),
                x_bg_anchor: Some(anchor_ht),
                x_kv_capture: Some(capture_ht),
            }) => {
                let mut rs = RegioneDriverState::from_partition(
                    req,
                    stepper,
                    partition.clone(),
                    token_axis,
                )
                .await?;
                rs.x_bg_anchor = Some(req.import(anchor_ht.clone()).await?);
                rs.sigma_anchor = *sigma_anchor;
                let x_kv_capture = req.import(capture_ht.clone()).await?;
                rs.x_kv_capture = Some(x_kv_capture.clone());
                rs.kv_capture_step = *kv_capture_step;
                rs.refresh_performed = *refresh_performed;
                rs.bg_kv_fp8 = *bg_kv_fp8;

                let x_act = req
                    .compute(&(&init_latent, &rs.active_idx), |ops, (x, ai)| {
                        ops.gather_rows(x, ai, token_axis)
                    })
                    .await?;
                let resumed_at_refresh =
                    !*refresh_performed && target.schedule.refresh_step == Some(start_step);
                if resumed_at_refresh {
                    (rs, start_step, x_act, None, Some(init_latent))
                } else {
                    match stepper
                        .run_capture_step(
                            req,
                            &x_kv_capture,
                            *kv_capture_step,
                            &rs.frozen_idx,
                            rs.partition.stats.bucket_tokens,
                            rs.partition.stats.frozen_tokens,
                            false,
                            Some(*bg_kv_fp8),
                        )
                        .await?
                    {
                        RegioneCaptureOutcome::Captured {
                            bg_kv: rebuilt,
                            bg_kv_fp8: actual_fp8,
                            ..
                        } => {
                            rs.bg_kv_fp8 = actual_fp8;
                            (rs, start_step, x_act, Some(rebuilt), None)
                        }
                        RegioneCaptureOutcome::BypassVram => {
                            let stats = rs.partition.stats;
                            let telem = RegioneTelemetry::bypassed(
                                total_tokens,
                                target.schedule.probe_steps,
                                RegioneBypassReason::VramBudget,
                                &stats,
                            );
                            drop((rs, x_act, x_kv_capture));
                            return finish_full_canvas(
                                req,
                                stepper,
                                init_latent,
                                start_step,
                                total_steps,
                                telem,
                                Some(RegionePauseMeta::Bypassed {
                                    reason: RegioneBypassReason::VramBudget,
                                    stats,
                                    unfrozen_at_refresh: false,
                                }),
                            )
                            .await;
                        }
                    }
                }
            }
            other_resume => {
                // Fresh/pre-probe run OR resumed right at `BeforeTransition` (`start_step == transition_step`).
                let (cur_after_probe, partition) = if let Some(RegionePauseHost {
                    meta: RegionePauseMeta::BeforeTransition { .. },
                    partition: Some(partition),
                    ..
                }) = other_resume
                {
                    (init_latent, partition.clone())
                } else {
                    // Phase 1: Full-canvas probe steps `start_step..probe_steps`.
                    let probe_steps = target.schedule.probe_steps;
                    let probe_step = probe_steps - 1;
                    let cur_before_probe = if start_step < probe_step {
                        match stepper
                            .run_full_range(req, init_latent, start_step, probe_step)
                            .await?
                        {
                            SampleOutcome::Completed(lat) => lat,
                            SampleOutcome::Paused {
                                state_tensors,
                                next_step,
                                total_steps,
                            } => {
                                return Ok(RegioneOutcome::Paused {
                                    latent: take_paused_latent(model_label, state_tensors)?,
                                    next_step,
                                    total_steps,
                                    regione_pause: None,
                                });
                            }
                        }
                    } else {
                        init_latent
                    };

                    let x_before_host = req.readback(&cur_before_probe).await?.to_f32()?;
                    let (cur_after_probe, paused_at_probe) = match stepper
                        .run_full_range(req, cur_before_probe, probe_step, probe_steps)
                        .await?
                    {
                        SampleOutcome::Completed(lat) => (lat, false),
                        SampleOutcome::Paused { state_tensors, .. } => {
                            (take_paused_latent(model_label, state_tensors)?, true)
                        }
                    };
                    let x_after_host = req.readback(&cur_after_probe).await?.to_f32()?;

                    // Phase 2: Shared scale-invariant `x0_hat` vs `z_src` ROI selection + guards.
                    let x0_hat = estimate_x0_from_euler_step_f32(
                        &x_before_host,
                        &x_after_host,
                        sigmas[probe_step],
                        sigmas[probe_steps],
                    )
                    .map_err(|e| regione_author_err(&format!("{model_label}::regione_x0_hat"), e))?;
                    drop((x_before_host, x_after_host));
                    let z_src_host = read_z_src_host(req, stepper).await?;
                    let mut decision = select_regione_partition(
                        &x0_hat,
                        &z_src_host,
                        target.rows,
                        target.cols,
                        target.channels,
                        &target.config,
                    )
                    .map_err(|e| regione_author_err(&format!("{model_label}::regione_select"), e))?;
                    drop((x0_hat, z_src_host));
                    decision.stats_mut().probe_sigma = sigmas[probe_step];

                    match decision {
                        RegioneDecision::Bypass { reason, stats } => {
                            if paused_at_probe {
                                return Ok(RegioneOutcome::Paused {
                                    latent: cur_after_probe,
                                    next_step: probe_steps,
                                    total_steps,
                                    regione_pause: Some(RegionePauseDevice {
                                        meta: RegionePauseMeta::Bypassed {
                                            reason,
                                            stats,
                                            unfrozen_at_refresh: false,
                                        },
                                        active_mask: None,
                                        x_bg_anchor: None,
                                        x_kv_capture: None,
                                    }),
                                });
                            }
                            let telem = RegioneTelemetry::bypassed(
                                total_tokens,
                                probe_steps,
                                reason,
                                &stats,
                            );
                            return finish_full_canvas(
                                req,
                                stepper,
                                cur_after_probe,
                                probe_steps,
                                total_steps,
                                telem,
                                Some(RegionePauseMeta::Bypassed {
                                    reason,
                                    stats,
                                    unfrozen_at_refresh: false,
                                }),
                            )
                            .await;
                        }
                        RegioneDecision::Prune(partition) => {
                            if paused_at_probe {
                                return Ok(RegioneOutcome::Paused {
                                    latent: cur_after_probe,
                                    next_step: probe_steps,
                                    total_steps,
                                    regione_pause: Some(RegionePauseDevice {
                                        meta: RegionePauseMeta::BeforeTransition {
                                            stats: partition.stats,
                                        },
                                        active_mask: Some(partition.active_mask()),
                                        x_bg_anchor: None,
                                        x_kv_capture: None,
                                    }),
                                });
                            }
                            (cur_after_probe, partition)
                        }
                    }
                };

                let mut rs =
                    RegioneDriverState::from_partition(req, stepper, partition, token_axis).await?;

                // Phase 3: Transition capture step (`t_step == probe_steps`).
                let t_step = target.schedule.transition_step;
                let x_kv_capture_bf16 = req
                    .compute(&cur_after_probe, |ops, x| ops.cast(x, DType::Bf16))
                    .await?;
                let (x_after_trans, captured_bg_kv, bg_kv_fp8) = match stepper
                    .run_capture_step(
                        req,
                        &cur_after_probe,
                        t_step,
                        &rs.frozen_idx,
                        rs.partition.stats.bucket_tokens,
                        rs.partition.stats.frozen_tokens,
                        true,
                        None,
                    )
                    .await?
                {
                    RegioneCaptureOutcome::Captured {
                        next_latent,
                        bg_kv,
                        bg_kv_fp8,
                    } => (
                        next_latent.expect("transition capture step must compute next latent"),
                        bg_kv,
                        bg_kv_fp8,
                    ),
                    RegioneCaptureOutcome::BypassVram => {
                        let stats = rs.partition.stats;
                        let telem = RegioneTelemetry::bypassed(
                            total_tokens,
                            target.schedule.probe_steps,
                            RegioneBypassReason::VramBudget,
                            &stats,
                        );
                        drop((rs, x_kv_capture_bf16));
                        return finish_full_canvas(
                            req,
                            stepper,
                            cur_after_probe,
                            t_step,
                            total_steps,
                            telem,
                            Some(RegionePauseMeta::Bypassed {
                                reason: RegioneBypassReason::VramBudget,
                                stats,
                                unfrozen_at_refresh: false,
                            }),
                        )
                        .await;
                    }
                };
                drop(cur_after_probe);

                let x_bg_anchor = req
                    .compute(&(&x_after_trans, &rs.frozen_idx), |ops, (x, idx)| {
                        ops.gather_rows(x, idx, token_axis)
                    })
                    .await?;
                rs.x_bg_anchor = Some(x_bg_anchor);
                rs.sigma_anchor = sigmas[t_step + 1];
                rs.x_kv_capture = Some(x_kv_capture_bf16);
                rs.kv_capture_step = t_step;
                rs.refresh_performed = false;
                rs.bg_kv_fp8 = bg_kv_fp8;

                if let Some(stage) = progress_stage {
                    req.sampled(t_step + 1, total_steps, stage, true);
                }
                if matches!(req.check_yield_at_step(t_step, total_steps)?, YieldCheck::YieldNow) {
                    drop(captured_bg_kv);
                    let pause_dev = rs.to_pause_device(false);
                    return Ok(RegioneOutcome::Paused {
                        latent: x_after_trans,
                        next_step: t_step + 1,
                        total_steps,
                        regione_pause: Some(pause_dev),
                    });
                }
                let _ = req.maybe_yield(t_step, total_steps)?;

                let x_act = req
                    .compute(&(&x_after_trans, &rs.active_idx), |ops, (x, idx)| {
                        ops.gather_rows(x, idx, token_axis)
                    })
                    .await?;
                drop(x_after_trans);
                (rs, t_step + 1, x_act, Some(captured_bg_kv), None)
            }
        };

    // Phase 4a: Pruned active denoising before mid-schedule refresh (`cur_step..phase1_end`).
    let phase1_end = if reg_state.refresh_performed {
        total_steps
    } else {
        target.schedule.refresh_step.unwrap_or(total_steps)
    };
    if cur_step < phase1_end {
        let kv = bg_kv.as_mut().expect("bg_kv must be live in Phase 4a");
        match stepper
            .run_pruned_range(req, x_active, cur_step, phase1_end, &reg_state.aux, kv)
            .await?
        {
            RegionePrunedOutcome::Completed(lat) => {
                x_active = lat;
                cur_step = phase1_end;
            }
            RegionePrunedOutcome::Paused {
                x_active: act_paused,
                next_step,
                total_steps,
            } => {
                drop(bg_kv);
                let full_paused = reg_state
                    .scatter_with_bg_at_sigma(req, &act_paused, sigmas[next_step])
                    .await?;
                let pause_dev = reg_state.to_pause_device(false);
                return Ok(RegioneOutcome::Paused {
                    latent: full_paused,
                    next_step,
                    total_steps,
                    regione_pause: Some(pause_dev),
                });
            }
            RegionePrunedOutcome::FallbackVram {
                x_active: act_fb,
                at_step,
            } => {
                drop(bg_kv);
                let x_full_fb = reg_state
                    .scatter_with_bg_at_sigma(req, &act_fb, sigmas[at_step])
                    .await?;
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    total_tokens,
                    target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((act_fb, reg_state));
                return finish_full_canvas(
                    req,
                    stepper,
                    x_full_fb,
                    at_step,
                    total_steps,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
        }
    }

    // Phase 4b: Mid-schedule full-canvas refresh + frozen-background drift check!
    if let Some(r_step) = target.schedule.refresh_step
        && !reg_state.refresh_performed
        && cur_step == r_step
    {
        // Drop old `bg_kv` BEFORE scattering and capturing fresh `bg_kv` so old and new frozen
        // KV slabs NEVER coexist in VRAM.
        drop(bg_kv.take());
        let x_full_r = match x_full_at_refresh.take() {
            Some(x_resumed) => x_resumed,
            None => {
                reg_state
                    .scatter_with_bg_at_sigma(req, &x_active, sigmas[r_step])
                    .await?
            }
        };
        let x_full_r_host = req.readback(&x_full_r).await?.to_f32()?;
        let x_kv_capture_r = req
            .compute(&x_full_r, |ops, x| ops.cast(x, DType::Bf16))
            .await?;
        let (x_full_after_r, fresh_bg_kv, fresh_fp8) = match stepper
            .run_capture_step(
                req,
                &x_full_r,
                r_step,
                &reg_state.frozen_idx,
                reg_state.partition.stats.bucket_tokens,
                reg_state.partition.stats.frozen_tokens,
                true,
                Some(reg_state.bg_kv_fp8),
            )
            .await?
        {
            RegioneCaptureOutcome::Captured {
                next_latent,
                bg_kv,
                bg_kv_fp8,
            } => (
                next_latent.expect("refresh capture step must compute next latent"),
                bg_kv,
                bg_kv_fp8,
            ),
            RegioneCaptureOutcome::BypassVram => {
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    total_tokens,
                    target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((reg_state, x_active, x_full_r_host, x_kv_capture_r));
                return finish_full_canvas(
                    req,
                    stepper,
                    x_full_r,
                    r_step,
                    total_steps,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
        };
        drop(x_full_r);

        // Re-evaluate `x0_hat` vs `z_src` strictly on frozen background tokens: unfreeze if drift emerged!
        let x_full_after_r_host = req.readback(&x_full_after_r).await?.to_f32()?;
        let x0_hat_r = estimate_x0_from_euler_step_f32(
            &x_full_r_host,
            &x_full_after_r_host,
            sigmas[r_step],
            sigmas[r_step + 1],
        )
        .map_err(|e| regione_author_err(&format!("{model_label}::regione_refresh_x0_hat"), e))?;
        drop((x_full_r_host, x_full_after_r_host));
        let z_src_host = read_z_src_host(req, stepper).await?;
        let verdict = check_regione_refresh_drift(
            &x0_hat_r,
            &z_src_host,
            &reg_state.partition,
            target.rows,
            target.cols,
            target.channels,
            &target.config,
        )
        .map_err(|e| regione_author_err(&format!("{model_label}::regione_refresh_drift"), e))?;
        drop((x0_hat_r, z_src_host));

        if let RegioneRefreshVerdict::Unfreeze {
            reason,
            frozen_mean_energy,
            frozen_subtle_fraction,
            late_core_tokens,
            ..
        } = verdict
        {
            tracing::info!(
                model = model_label,
                r_step,
                reason = reason.as_str(),
                frozen_mean_energy,
                frozen_subtle_fraction,
                late_core_tokens,
                "RegionE unfroze back to 100% full canvas at mid-schedule refresh"
            );
            drop((fresh_bg_kv, x_kv_capture_r, x_active));
            let stats = reg_state.partition.stats;
            drop(reg_state);

            if let Some(stage) = progress_stage {
                req.sampled(r_step + 1, total_steps, stage, true);
            }
            if matches!(req.check_yield_at_step(r_step, total_steps)?, YieldCheck::YieldNow) {
                return Ok(RegioneOutcome::Paused {
                    latent: x_full_after_r,
                    next_step: r_step + 1,
                    total_steps,
                    regione_pause: Some(RegionePauseDevice {
                        meta: RegionePauseMeta::Bypassed {
                            reason,
                            stats,
                            unfrozen_at_refresh: true,
                        },
                        active_mask: None,
                        x_bg_anchor: None,
                        x_kv_capture: None,
                    }),
                });
            }
            let _ = req.maybe_yield(r_step, total_steps)?;
            let telem = RegioneTelemetry::unfrozen_at_refresh(
                &stats,
                target.schedule.probe_steps,
                target.schedule.pruned_steps_before_refresh(),
                reason,
            );
            return finish_full_canvas(
                req,
                stepper,
                x_full_after_r,
                r_step + 1,
                total_steps,
                telem,
                Some(RegionePauseMeta::Bypassed {
                    reason,
                    stats,
                    unfrozen_at_refresh: true,
                }),
            )
            .await;
        }

        // Stay pruned with freshly captured mid-schedule `bg_kv`!
        bg_kv = Some(fresh_bg_kv);
        reg_state.x_kv_capture = Some(x_kv_capture_r);
        reg_state.kv_capture_step = r_step;
        reg_state.refresh_performed = true;
        reg_state.bg_kv_fp8 = fresh_fp8;
        x_active = req
            .compute(&(&x_full_after_r, &reg_state.active_idx), |ops, (x, idx)| {
                ops.gather_rows(x, idx, token_axis)
            })
            .await?;
        drop(x_full_after_r);
        cur_step = r_step + 1;

        if let Some(stage) = progress_stage {
            req.sampled(cur_step, total_steps, stage, true);
        }
        if matches!(req.check_yield_at_step(r_step, total_steps)?, YieldCheck::YieldNow) {
            drop(bg_kv);
            let full_paused = reg_state
                .scatter_with_bg_at_sigma(req, &x_active, sigmas[cur_step])
                .await?;
            let pause_dev = reg_state.to_pause_device(false);
            return Ok(RegioneOutcome::Paused {
                latent: full_paused,
                next_step: cur_step,
                total_steps,
                regione_pause: Some(pause_dev),
            });
        }
        let _ = req.maybe_yield(r_step, total_steps)?;
    }

    // Phase 4c: Pruned Phase 2 (`cur_step..total_steps`).
    if cur_step < total_steps {
        let kv = bg_kv.as_mut().expect("bg_kv must be live in Phase 4c");
        match stepper
            .run_pruned_range(req, x_active, cur_step, total_steps, &reg_state.aux, kv)
            .await?
        {
            RegionePrunedOutcome::Completed(lat) => {
                x_active = lat;
            }
            RegionePrunedOutcome::Paused {
                x_active: act_paused,
                next_step,
                total_steps,
            } => {
                drop(bg_kv);
                let full_paused = reg_state
                    .scatter_with_bg_at_sigma(req, &act_paused, sigmas[next_step])
                    .await?;
                let pause_dev = reg_state.to_pause_device(false);
                return Ok(RegioneOutcome::Paused {
                    latent: full_paused,
                    next_step,
                    total_steps,
                    regione_pause: Some(pause_dev),
                });
            }
            RegionePrunedOutcome::FallbackVram {
                x_active: act_fb,
                at_step,
            } => {
                drop(bg_kv);
                let x_full_fb = reg_state
                    .scatter_with_bg_at_sigma(req, &act_fb, sigmas[at_step])
                    .await?;
                let stats = reg_state.partition.stats;
                let telem = RegioneTelemetry::bypassed(
                    total_tokens,
                    target.schedule.probe_steps,
                    RegioneBypassReason::VramBudget,
                    &stats,
                );
                drop((act_fb, reg_state));
                return finish_full_canvas(
                    req,
                    stepper,
                    x_full_fb,
                    at_step,
                    total_steps,
                    telem,
                    Some(RegionePauseMeta::Bypassed {
                        reason: RegioneBypassReason::VramBudget,
                        stats,
                        unfrozen_at_refresh: false,
                    }),
                )
                .await;
            }
        }
    }

    // Phase 5: Drop frozen `bg_kv` and scatter active tokens + exact `z_src_frozen` (sigma = 0.0).
    drop(bg_kv);
    let final_latent = reg_state
        .scatter_with_bg_at_sigma(req, &x_active, 0.0)
        .await?;
    let telemetry = RegioneTelemetry::pruned(
        &reg_state.partition.stats,
        target.schedule.probe_steps,
        target.schedule.pruned_step_count(),
        reg_state.refresh_performed,
    );
    let active_mask = Some(reg_state.partition.active_mask());
    Ok(RegioneOutcome::Completed {
        latent: final_latent,
        telemetry,
        active_mask,
    })
}
