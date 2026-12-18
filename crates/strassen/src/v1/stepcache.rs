//! Generic residual-delta step-caching primitive for diffusion / flow-matching transformers
//! (`strassen::stepcache`, `xs-258`).
//!
//! Strictly `#![forbid(unsafe_code)]`, default-disabled (`StepCacheMode::Off`), and 100% CUDA Graph
//! capture/replay safe when disabled:
//! - [`StepCacheMode::Off`]: zero-overhead pass-through — zero host reads, zero allocations, zero
//!   synchronization (100% CUDA Graph safe).
//! - [`StepCacheMode::FirstBlock`]: FirstBlockCache — runs transformer block 0 (`h0`), compares the
//!   first-block residual `r0 = h0 - x` against the last computed step's `r0_ref` via exact relative
//!   L1 distance (`sum(|r0 - r0_ref|) / max(sum(|r0_ref|), 1e-8)`), and on cache hit skips blocks
//!   `1..N` by adding the cached on-device trunk residual delta (`h0 + cached_residual`).
//! - [`StepCacheMode::EasyCache`]: EasyCache — predicts output drift before block 0 using the
//!   accumulated transformation rate (`acc += rate * mean(|x - x_prev|) / max(mean(|y_last|), 1e-8)`),
//!   and on cache hit skips the entire block stack `0..N` by returning `x + cached_residual`.
//!
//! Supports both single-stream (`&Tensor`) and multi-stream (`&[&Tensor]`, e.g. dual-stream
//! video+audio or MMDiT) stacks as well as multiple forward slots per step (e.g. uncond + cond CFG).
//! Automatically forces exact computation on distributed multi-rank process groups (`world_size > 1`)
//! and during CUDA Graph capture to guarantee zero cross-rank divergence or capture faults.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::v1::ctx::StepCtx;
use crate::v1::nn::ops::{add_in_place, copy_into, scale_in_place};
use crate::v1::telemetry;
use crate::v1::tensor::Tensor;
use crate::{Error, Result};

const NORM_EPS: f64 = 1e-8;
const MAX_SLOTS_PER_STEP: usize = 64;

/// Step-caching algorithm selector (defaults to [`StepCacheMode::Off`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCacheMode {
    /// Disabled (default): every step computes exactly with zero overhead and full CUDA Graph safety.
    #[default]
    Off,
    /// FirstBlockCache: runs block 0, gates blocks `1..N` on relative L1 delta of `r0 = h0 - x`.
    FirstBlock,
    /// EasyCache: gates blocks `0..N` on accumulated input-to-output transformation rate.
    EasyCache,
}

/// Configuration for [`StepCache`].
///
/// Defaults to [`StepCacheMode::Off`] so default inference preserves 100% exact quality unless
/// explicitly opted in by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepCacheConfig {
    /// Caching strategy (`Off`, `FirstBlock`, or `EasyCache`).
    pub mode: StepCacheMode,
    /// Relative L1 threshold below which the cached trunk residual delta is reused.
    pub rel_l1_threshold: f32,
    /// Maximum number of consecutive skipped steps before forcing a fresh full computation.
    pub max_consecutive_skips: u32,
    /// Number of initial denoising steps (`step_idx < warmup_steps`) forced to compute exactly.
    pub warmup_steps: u32,
    /// Number of trailing denoising steps forced to compute exactly.
    ///
    /// - Under [`StepCacheMode::EasyCache`], matches upstream `stepcache.py`:
    ///   `step_idx >= (total_steps - 1).saturating_sub(cooldown_steps)` (always protects the final
    ///   step when `cooldown_steps == 0`, and the final `cooldown_steps + 1` steps when `> 0`).
    /// - Under [`StepCacheMode::FirstBlock`], protects the final `cooldown_steps` steps when
    ///   `cooldown_steps > 0` (and leaves trailing steps eligible when `cooldown_steps == 0`).
    pub cooldown_steps: u32,
}

impl Default for StepCacheConfig {
    fn default() -> Self {
        Self::off()
    }
}

impl StepCacheConfig {
    /// Disabled step-cache configuration (zero overhead, 100% CUDA Graph safe).
    #[inline]
    pub const fn off() -> Self {
        Self {
            mode: StepCacheMode::Off,
            rel_l1_threshold: 0.0,
            max_consecutive_skips: 0,
            warmup_steps: 0,
            cooldown_steps: 0,
        }
    }

    /// FirstBlockCache configuration with relative L1 threshold `rel_l1_threshold`.
    #[inline]
    pub const fn first_block(rel_l1_threshold: f32) -> Self {
        Self {
            mode: StepCacheMode::FirstBlock,
            rel_l1_threshold,
            max_consecutive_skips: u32::MAX,
            warmup_steps: 0,
            cooldown_steps: 0,
        }
    }

    /// EasyCache configuration matching upstream `EasyCache(threshold, retain, cooldown, max_hits)`.
    #[inline]
    pub const fn easy_cache(
        rel_l1_threshold: f32,
        warmup_steps: u32,
        cooldown_steps: u32,
        max_consecutive_skips: u32,
    ) -> Self {
        Self {
            mode: StepCacheMode::EasyCache,
            rel_l1_threshold,
            max_consecutive_skips,
            warmup_steps,
            cooldown_steps,
        }
    }

    /// Override `warmup_steps` (`retain`).
    #[inline]
    pub const fn with_warmup_steps(mut self, warmup_steps: u32) -> Self {
        self.warmup_steps = warmup_steps;
        self
    }

    /// Override `cooldown_steps`.
    #[inline]
    pub const fn with_cooldown_steps(mut self, cooldown_steps: u32) -> Self {
        self.cooldown_steps = cooldown_steps;
        self
    }

    /// Override `max_consecutive_skips` (`max_hits`).
    #[inline]
    pub const fn with_max_consecutive_skips(mut self, max_consecutive_skips: u32) -> Self {
        self.max_consecutive_skips = max_consecutive_skips;
        self
    }

    /// Whether step caching is enabled (`mode != StepCacheMode::Off`).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, StepCacheMode::Off)
    }

    /// Validate threshold and bounds before constructing a [`StepCache`].
    pub fn validate(&self) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        if !self.rel_l1_threshold.is_finite() || self.rel_l1_threshold < 0.0 {
            return Err(Error::Config(format!(
                "StepCacheConfig rel_l1_threshold must be finite and >= 0.0 (got {})",
                self.rel_l1_threshold
            )));
        }
        Ok(())
    }
}

/// Decision returned by [`StepCache`] for the current forward slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepCacheDecision {
    /// Cache miss (or forced compute): run the transformer blocks and record the output residual.
    Compute,
    /// Cache hit: skip the cached transformer blocks and apply the stored residual delta.
    Skip,
}

impl StepCacheDecision {
    /// Returns `true` when the cached trunk residual can be reused.
    #[inline]
    pub const fn is_skip(self) -> bool {
        matches!(self, Self::Skip)
    }

    /// Returns `true` when the caller must execute the transformer blocks.
    #[inline]
    pub const fn is_compute(self) -> bool {
        matches!(self, Self::Compute)
    }
}

/// Per-instance telemetry counters for a [`StepCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct StepCacheStats {
    /// Number of skipped forwards (cache hits).
    pub hits: u64,
    /// Number of computed forwards (cache misses / forced steps).
    pub misses: u64,
    /// Consecutive skips observed on the most recently queried slot.
    pub consecutive_skips: u32,
    /// Most recent relative L1 / accumulated error metric evaluated.
    pub last_rel_l1: Option<f32>,
    /// Most recent EasyCache input-to-output transformation rate.
    pub last_rate: Option<f32>,
}

impl StepCacheStats {
    /// Total decisions recorded (`hits + misses`).
    #[inline]
    pub const fn total(&self) -> u64 {
        self.hits + self.misses
    }

    /// Fraction of forwards served from cache in `[0.0, 1.0]`.
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

#[derive(Debug, Default)]
struct SlotState {
    // Shared persistent device-resident trunk residual delta (`y - h0` or `y - x`).
    cached_residual: Vec<Tensor>,
    consecutive_skips: u32,
    // FirstBlockCache state
    has_ref: bool,
    r0_ref: Vec<Vec<f32>>,
    pending_r0: Vec<Vec<f32>>,
    // EasyCache state
    has_prev: bool,
    has_computed: bool,
    has_rate: bool,
    x_prev: Vec<Vec<f32>>,
    x_last_computed: Vec<Vec<f32>>,
    y_last_computed: Vec<Vec<f32>>,
    pending_x: Vec<Vec<f32>>,
    rate: f64,
    accumulated_err: f64,
}

impl SlotState {
    fn reset(&mut self) {
        self.cached_residual.clear();
        self.consecutive_skips = 0;
        self.has_ref = false;
        self.r0_ref.clear();
        self.pending_r0.clear();
        self.has_prev = false;
        self.has_computed = false;
        self.has_rate = false;
        self.x_prev.clear();
        self.x_last_computed.clear();
        self.y_last_computed.clear();
        self.pending_x.clear();
        self.rate = 0.0;
        self.accumulated_err = 0.0;
    }

    fn residual_matches_shapes(&self, tensors: &[&Tensor]) -> bool {
        if self.cached_residual.len() != tensors.len() {
            return false;
        }
        self.cached_residual
            .iter()
            .zip(tensors.iter())
            .all(|(c, t)| c.shape() == t.shape() && c.dtype() == t.dtype())
    }
}

/// Reusable residual-delta step cache (`FirstBlockCache` / `EasyCache`) for `strassen` DiT loops.
///
/// Typical per-step usage:
/// - **FirstBlockCache**:
///   1. Call `cache.begin_step(step_idx, total_steps)` at the start of each denoising step.
///   2. Run block 0 on `x` to produce `h0`.
///   3. Call `cache.check_first_block(ctx, &x, &h0)?`:
///      - On [`StepCacheDecision::Skip`]: call `let y = cache.apply_first_block_hit(ctx, &h0)?;`
///      - On [`StepCacheDecision::Compute`]: run blocks `1..N` -> `y`, then call
///        `cache.record_first_block_miss(ctx, &h0, &y)?;`
/// - **EasyCache**:
///   1. Call `cache.begin_step(step_idx, total_steps)` at the start of each denoising step.
///   2. Call `cache.check_easy_cache(ctx, &x)?` before block 0:
///      - On [`StepCacheDecision::Skip`]: call `let y = cache.apply_easy_cache_hit(ctx, &x)?;`
///      - On [`StepCacheDecision::Compute`]: run blocks `0..N` -> `y`, then call
///        `cache.record_easy_cache_miss(ctx, &x, &y)?;`
/// - Call `cache.reset()` between independent generation requests.
#[derive(Debug)]
pub struct StepCache {
    config: StepCacheConfig,
    step_idx: usize,
    total_steps: usize,
    next_slot: usize,
    active_slot: Option<usize>,
    slots: Vec<SlotState>,
    stats: StepCacheStats,
}

impl StepCache {
    /// Construct a new [`StepCache`] after validating `config`.
    pub fn new(config: StepCacheConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            step_idx: 0,
            total_steps: 0,
            next_slot: 0,
            active_slot: None,
            slots: Vec::new(),
            stats: StepCacheStats::default(),
        })
    }

    /// Construct a disabled (`StepCacheMode::Off`) cache.
    #[inline]
    pub fn off() -> Self {
        Self {
            config: StepCacheConfig::off(),
            step_idx: 0,
            total_steps: 0,
            next_slot: 0,
            active_slot: None,
            slots: Vec::new(),
            stats: StepCacheStats::default(),
        }
    }

    /// Active [`StepCacheConfig`].
    #[inline]
    pub const fn config(&self) -> StepCacheConfig {
        self.config
    }

    /// Whether step caching is enabled (`mode != StepCacheMode::Off`).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    /// Current cumulative telemetry statistics for this cache instance.
    #[inline]
    pub const fn stats(&self) -> StepCacheStats {
        self.stats
    }

    /// Clear all cached persistent tensors, reference statistics, and counters between requests.
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.reset();
        }
        self.slots.clear();
        self.step_idx = 0;
        self.total_steps = 0;
        self.next_slot = 0;
        self.active_slot = None;
        self.stats = StepCacheStats::default();
    }

    /// Begin denoising step `step_idx` (0-based out of `total_steps`), resetting the per-step slot
    /// cursor so multiple forward passes per step (e.g. uncond + cond CFG) map to stable slots.
    #[inline]
    pub fn begin_step(&mut self, step_idx: usize, total_steps: usize) {
        self.step_idx = step_idx;
        self.total_steps = total_steps;
        self.next_slot = 0;
        self.active_slot = None;
    }

    #[inline]
    fn bypass_for_runtime(&self, ctx: &StepCtx) -> bool {
        !self.config.is_enabled()
            || ctx.is_capturing()
            || ctx.dist().is_some_and(|pg| pg.is_distributed())
    }

    fn claim_slot(&mut self) -> Result<usize> {
        let idx = self.next_slot;
        if idx >= MAX_SLOTS_PER_STEP {
            return Err(Error::Config(format!(
                "StepCache supports at most {MAX_SLOTS_PER_STEP} forward slots per step"
            )));
        }
        self.next_slot += 1;
        if self.slots.len() <= idx {
            self.slots.resize_with(idx + 1, SlotState::default);
        }
        self.active_slot = Some(idx);
        Ok(idx)
    }

    fn active_slot_idx(&self) -> Result<usize> {
        self.active_slot.ok_or_else(|| {
            Error::Config(
                "StepCache has no active slot; call check_first_block* or check_easy_cache* first"
                    .into(),
            )
        })
    }

    // -------------------------------------------------------------------------
    // FirstBlockCache API (single-stream and multi-stream)
    // -------------------------------------------------------------------------

    /// Evaluate the FirstBlockCache gate after block 0 for a single carried activation stream.
    pub fn check_first_block(
        &mut self,
        ctx: &StepCtx,
        x: &Tensor,
        h0: &Tensor,
    ) -> Result<StepCacheDecision> {
        self.check_first_block_multi(ctx, &[x], &[h0])
    }

    /// Evaluate the FirstBlockCache gate after block 0 for one or more carried activation streams.
    pub fn check_first_block_multi(
        &mut self,
        ctx: &StepCtx,
        xs: &[&Tensor],
        h0s: &[&Tensor],
    ) -> Result<StepCacheDecision> {
        if self.config.mode != StepCacheMode::FirstBlock || self.bypass_for_runtime(ctx) {
            return Ok(StepCacheDecision::Compute);
        }
        if xs.is_empty() || xs.len() != h0s.len() {
            return Err(Error::Config(format!(
                "StepCache::check_first_block_multi requires non-empty equal-length slices (got xs={}, h0s={})",
                xs.len(),
                h0s.len()
            )));
        }
        for (x, h0) in xs.iter().zip(h0s.iter()) {
            x.validate_live()?;
            h0.validate_live()?;
            if x.shape() != h0.shape() || x.dtype() != h0.dtype() {
                return Err(Error::Config(format!(
                    "StepCache::check_first_block shape/dtype mismatch: x={:?} ({}), h0={:?} ({})",
                    x.shape(),
                    x.dtype(),
                    h0.shape(),
                    h0.dtype()
                )));
            }
        }

        let slot_idx = self.claim_slot()?;
        let mut r0s = Vec::with_capacity(xs.len());
        for (x, h0) in xs.iter().zip(h0s.iter()) {
            let x_vals = ctx.to_host_f32(x)?;
            let h0_vals = ctx.to_host_f32(h0)?;
            let r0: Vec<f32> = h0_vals
                .iter()
                .zip(x_vals.iter())
                .map(|(&h, &xi)| h - xi)
                .collect();
            r0s.push(r0);
        }

        let in_warmup = (self.step_idx as u64) < u64::from(self.config.warmup_steps);
        let in_cooldown = self.config.cooldown_steps > 0
            && self.total_steps > 0
            && self.step_idx >= self.total_steps.saturating_sub(self.config.cooldown_steps as usize);

        let slot = &mut self.slots[slot_idx];
        let shape_ok = slot.residual_matches_shapes(h0s) && slot.r0_ref.len() == r0s.len();
        if !shape_ok && slot.has_ref {
            slot.reset();
        }

        let skip_cap_reached = slot.consecutive_skips >= self.config.max_consecutive_skips;
        let (should_compute, rel_l1_opt) = if !slot.has_ref {
            (true, None)
        } else {
            let sum_diff = diff_sum_abs(&r0s, &slot.r0_ref);
            let sum_ref = sum_abs(&slot.r0_ref).max(NORM_EPS);
            let rel_l1 = (sum_diff / sum_ref) as f32;
            let exceeds = sum_diff > f64::from(self.config.rel_l1_threshold) * sum_ref;
            let compute = in_warmup || in_cooldown || skip_cap_reached || exceeds;
            (compute, Some(rel_l1))
        };

        self.stats.last_rel_l1 = rel_l1_opt;
        if should_compute {
            slot.pending_r0 = r0s;
            self.stats.misses += 1;
            self.stats.consecutive_skips = slot.consecutive_skips;
            telemetry::inc_stepcache_miss();
            Ok(StepCacheDecision::Compute)
        } else {
            slot.consecutive_skips = slot.consecutive_skips.saturating_add(1);
            self.stats.hits += 1;
            self.stats.consecutive_skips = slot.consecutive_skips;
            telemetry::inc_stepcache_hit();
            Ok(StepCacheDecision::Skip)
        }
    }

    /// Apply the cached FirstBlockCache trunk residual (`h0 + cached_residual`) on-device.
    pub fn apply_first_block_hit(&self, ctx: &StepCtx, h0: &Tensor) -> Result<Tensor> {
        let mut outs = self.apply_first_block_hit_multi(ctx, &[h0])?;
        Ok(outs.remove(0))
    }

    /// Apply cached FirstBlockCache trunk residuals (`h0_i + cached_residual_i`) on-device.
    pub fn apply_first_block_hit_multi(
        &self,
        ctx: &StepCtx,
        h0s: &[&Tensor],
    ) -> Result<Vec<Tensor>> {
        self.apply_cached_residuals(ctx, h0s)
    }

    /// Record the freshly computed trunk output after a FirstBlockCache miss (`residual = y - h0`).
    pub fn record_first_block_miss(
        &mut self,
        ctx: &StepCtx,
        h0: &Tensor,
        y: &Tensor,
    ) -> Result<()> {
        self.record_first_block_miss_multi(ctx, &[h0], &[y])
    }

    /// Record freshly computed trunk outputs after a FirstBlockCache miss (`residual_i = y_i - h0_i`).
    pub fn record_first_block_miss_multi(
        &mut self,
        ctx: &StepCtx,
        h0s: &[&Tensor],
        ys: &[&Tensor],
    ) -> Result<()> {
        if self.config.mode != StepCacheMode::FirstBlock || self.bypass_for_runtime(ctx) {
            return Ok(());
        }
        if h0s.is_empty() || h0s.len() != ys.len() {
            return Err(Error::Config(format!(
                "StepCache::record_first_block_miss_multi requires non-empty equal-length slices (got h0s={}, ys={})",
                h0s.len(),
                ys.len()
            )));
        }
        let slot_idx = self.active_slot_idx()?;
        store_residuals_into_slot(ctx, &mut self.slots[slot_idx], h0s, ys)?;
        let slot = &mut self.slots[slot_idx];
        slot.r0_ref = std::mem::take(&mut slot.pending_r0);
        slot.has_ref = !slot.r0_ref.is_empty();
        slot.consecutive_skips = 0;
        self.stats.consecutive_skips = 0;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // EasyCache API (single-stream and multi-stream)
    // -------------------------------------------------------------------------

    /// Evaluate the EasyCache gate before block 0 for a single carried activation stream.
    pub fn check_easy_cache(&mut self, ctx: &StepCtx, x: &Tensor) -> Result<StepCacheDecision> {
        self.check_easy_cache_multi(ctx, &[x])
    }

    /// Evaluate the EasyCache gate before block 0 for one or more carried activation streams.
    pub fn check_easy_cache_multi(
        &mut self,
        ctx: &StepCtx,
        xs: &[&Tensor],
    ) -> Result<StepCacheDecision> {
        if self.config.mode != StepCacheMode::EasyCache || self.bypass_for_runtime(ctx) {
            return Ok(StepCacheDecision::Compute);
        }
        if xs.is_empty() {
            return Err(Error::Config(
                "StepCache::check_easy_cache_multi requires at least one tensor".into(),
            ));
        }
        for x in xs {
            x.validate_live()?;
        }

        let slot_idx = self.claim_slot()?;
        let mut xs_host = Vec::with_capacity(xs.len());
        for x in xs {
            xs_host.push(ctx.to_host_f32(x)?);
        }

        let slot = &mut self.slots[slot_idx];
        let shape_ok = slot.residual_matches_shapes(xs)
            && (!slot.has_prev || slot.x_prev.len() == xs_host.len())
            && (!slot.has_computed || slot.y_last_computed.len() == xs_host.len());
        if !shape_ok && (slot.has_prev || slot.has_computed) {
            slot.reset();
        }

        let in_warmup = (self.step_idx as u64) < u64::from(self.config.warmup_steps);
        let in_cooldown = self.total_steps > 0
            && self.step_idx
                >= (self.total_steps - 1).saturating_sub(self.config.cooldown_steps as usize);
        let skip_cap_reached = slot.consecutive_skips >= self.config.max_consecutive_skips;
        let forced = in_warmup || in_cooldown || !slot.has_rate || skip_cap_reached;

        let (accumulated, rel_l1_opt) = if slot.has_prev && slot.has_computed {
            let change =
                diff_mean_abs(&xs_host, &slot.x_prev) / mean_abs(&slot.y_last_computed).max(NORM_EPS);
            let acc = slot.accumulated_err + slot.rate * change;
            (acc, Some(acc as f32))
        } else {
            (slot.accumulated_err, None)
        };

        if !forced {
            slot.accumulated_err = accumulated;
        }
        slot.x_prev = xs_host.clone();
        slot.has_prev = true;

        let should_compute = forced || accumulated >= f64::from(self.config.rel_l1_threshold);
        self.stats.last_rel_l1 = rel_l1_opt;
        self.stats.last_rate = if slot.has_rate {
            Some(slot.rate as f32)
        } else {
            None
        };

        if should_compute {
            slot.pending_x = xs_host;
            self.stats.misses += 1;
            self.stats.consecutive_skips = slot.consecutive_skips;
            telemetry::inc_stepcache_miss();
            Ok(StepCacheDecision::Compute)
        } else {
            slot.consecutive_skips = slot.consecutive_skips.saturating_add(1);
            self.stats.hits += 1;
            self.stats.consecutive_skips = slot.consecutive_skips;
            telemetry::inc_stepcache_hit();
            Ok(StepCacheDecision::Skip)
        }
    }

    /// Apply the cached EasyCache trunk residual (`x + cached_residual`) on-device.
    pub fn apply_easy_cache_hit(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let mut outs = self.apply_easy_cache_hit_multi(ctx, &[x])?;
        Ok(outs.remove(0))
    }

    /// Apply cached EasyCache trunk residuals (`x_i + cached_residual_i`) on-device.
    pub fn apply_easy_cache_hit_multi(
        &self,
        ctx: &StepCtx,
        xs: &[&Tensor],
    ) -> Result<Vec<Tensor>> {
        self.apply_cached_residuals(ctx, xs)
    }

    /// Record the freshly computed full-trunk output after an EasyCache miss (`residual = y - x`).
    pub fn record_easy_cache_miss(
        &mut self,
        ctx: &StepCtx,
        x: &Tensor,
        y: &Tensor,
    ) -> Result<()> {
        self.record_easy_cache_miss_multi(ctx, &[x], &[y])
    }

    /// Record freshly computed full-trunk outputs after an EasyCache miss (`residual_i = y_i - x_i`).
    pub fn record_easy_cache_miss_multi(
        &mut self,
        ctx: &StepCtx,
        xs: &[&Tensor],
        ys: &[&Tensor],
    ) -> Result<()> {
        if self.config.mode != StepCacheMode::EasyCache || self.bypass_for_runtime(ctx) {
            return Ok(());
        }
        if xs.is_empty() || xs.len() != ys.len() {
            return Err(Error::Config(format!(
                "StepCache::record_easy_cache_miss_multi requires non-empty equal-length slices (got xs={}, ys={})",
                xs.len(),
                ys.len()
            )));
        }
        let slot_idx = self.active_slot_idx()?;
        let mut ys_host = Vec::with_capacity(ys.len());
        for y in ys {
            ys_host.push(ctx.to_host_f32(y)?);
        }
        store_residuals_into_slot(ctx, &mut self.slots[slot_idx], xs, ys)?;
        let slot = &mut self.slots[slot_idx];
        let xs_host = if slot.pending_x.len() == xs.len() {
            std::mem::take(&mut slot.pending_x)
        } else {
            let mut v = Vec::with_capacity(xs.len());
            for x in xs {
                v.push(ctx.to_host_f32(x)?);
            }
            v
        };
        if slot.has_computed && slot.x_last_computed.len() == xs_host.len() {
            let dy = diff_mean_abs(&ys_host, &slot.y_last_computed);
            let dx = diff_mean_abs(&xs_host, &slot.x_last_computed).max(NORM_EPS);
            slot.rate = dy / dx;
            slot.has_rate = true;
            self.stats.last_rate = Some(slot.rate as f32);
        }
        slot.x_last_computed = xs_host;
        slot.y_last_computed = ys_host;
        slot.accumulated_err = 0.0;
        slot.consecutive_skips = 0;
        slot.has_computed = true;
        self.stats.consecutive_skips = 0;
        Ok(())
    }

    fn apply_cached_residuals(&self, ctx: &StepCtx, bases: &[&Tensor]) -> Result<Vec<Tensor>> {
        let slot_idx = self.active_slot_idx()?;
        let slot = &self.slots[slot_idx];
        if !slot.residual_matches_shapes(bases) {
            return Err(Error::Schedule(
                "StepCache::apply_*_hit called without a matching cached residual buffer".into(),
            ));
        }
        let mut outputs = Vec::with_capacity(bases.len());
        for (base, residual) in bases.iter().zip(slot.cached_residual.iter()) {
            let mut out = ctx.alloc_like(base)?;
            copy_into(ctx, base, &mut out)?;
            add_in_place(ctx, &mut out, residual)?;
            outputs.push(out);
        }
        Ok(outputs)
    }
}

fn store_residuals_into_slot(
    ctx: &StepCtx,
    slot: &mut SlotState,
    bases: &[&Tensor],
    outputs: &[&Tensor],
) -> Result<()> {
    for (base, out) in bases.iter().zip(outputs.iter()) {
        base.validate_live()?;
        out.validate_live()?;
        if base.shape() != out.shape() || base.dtype() != out.dtype() {
            return Err(Error::Config(format!(
                "StepCache residual shape/dtype mismatch: base={:?} ({}), out={:?} ({})",
                base.shape(),
                base.dtype(),
                out.shape(),
                out.dtype()
            )));
        }
    }
    if !slot.residual_matches_shapes(outputs) {
        let mut fresh = Vec::with_capacity(outputs.len());
        for out in outputs {
            fresh.push(ctx.alloc_persistent(out.dim_vec(), out.dtype())?);
        }
        slot.cached_residual = fresh;
    }
    ctx.scope(|s| {
        for ((base, out), dst) in bases
            .iter()
            .zip(outputs.iter())
            .zip(slot.cached_residual.iter_mut())
        {
            let mut neg_base = s.alloc_like(base)?;
            copy_into(s, base, &mut neg_base)?;
            scale_in_place(s, &mut neg_base, -1.0)?;
            copy_into(s, out, dst)?;
            add_in_place(s, dst, &neg_base)?;
        }
        Ok(())
    })
}

fn sum_abs(tensors: &[Vec<f32>]) -> f64 {
    let mut total = 0.0_f64;
    for t in tensors {
        for &v in t {
            total += f64::from(v.abs());
        }
    }
    total
}

fn mean_abs(tensors: &[Vec<f32>]) -> f64 {
    let count: usize = tensors.iter().map(Vec::len).sum();
    if count == 0 {
        0.0
    } else {
        sum_abs(tensors) / (count as f64)
    }
}

fn diff_sum_abs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let mut total = 0.0_f64;
    for (ta, tb) in a.iter().zip(b.iter()) {
        for (&va, &vb) in ta.iter().zip(tb.iter()) {
            total += f64::from((va - vb).abs());
        }
    }
    total
}

fn diff_mean_abs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let count: usize = a.iter().map(Vec::len).sum();
    if count == 0 {
        0.0
    } else {
        diff_sum_abs(a, b) / (count as f64)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::kernels::SmArch;
    use crate::v1::engine::Engine;

    fn test_ctx() -> StepCtx {
        let engine = Engine::cpu(SmArch::Sm89);
        StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).expect("cpu StepCtx")
    }

    #[test]
    fn default_off_mode_never_skips_and_is_zero_overhead() {
        let ctx = test_ctx();
        let mut cache = StepCache::new(StepCacheConfig::default()).unwrap();
        assert!(!cache.is_enabled());
        assert_eq!(cache.config().mode, StepCacheMode::Off);

        let x = ctx.from_host_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4]).unwrap();
        let h0 = ctx.from_host_f32(&[1.5, 2.5, 3.5, 4.5], [1, 4]).unwrap();
        let y = ctx.from_host_f32(&[2.5, 3.5, 4.5, 5.5], [1, 4]).unwrap();

        for step in 0..4 {
            cache.begin_step(step, 4);
            assert_eq!(
                cache.check_first_block(&ctx, &x, &h0).unwrap(),
                StepCacheDecision::Compute
            );
            cache.record_first_block_miss(&ctx, &h0, &y).unwrap();
            assert_eq!(
                cache.check_easy_cache(&ctx, &x).unwrap(),
                StepCacheDecision::Compute
            );
            cache.record_easy_cache_miss(&ctx, &x, &y).unwrap();
        }
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 0);
    }

    #[test]
    fn config_validation_rejects_negative_or_nan_threshold() {
        assert!(StepCacheConfig::first_block(-0.01).validate().is_err());
        assert!(StepCacheConfig::first_block(f32::NAN).validate().is_err());
        assert!(StepCacheConfig::first_block(f32::INFINITY).validate().is_err());
        assert!(StepCacheConfig::first_block(0.0).validate().is_ok());
        assert!(StepCacheConfig::easy_cache(0.3, 10, 4, 1).validate().is_ok());
    }

    #[test]
    fn first_block_threshold_boundary_and_residual_reconstruction() {
        let ctx = test_ctx();
        let mut cache = StepCache::new(
            StepCacheConfig::first_block(0.125)
                .with_warmup_steps(1)
                .with_cooldown_steps(1)
                .with_max_consecutive_skips(2),
        )
        .unwrap();

        // Step 0 (warmup): forced compute. r0_ref = [1, 1, 1, 1], trunk residual = y - h0 = [10, 20, 30, 40].
        let x0 = ctx.from_host_f32(&[0.0, 0.0, 0.0, 0.0], [1, 4]).unwrap();
        let h0 = ctx.from_host_f32(&[1.0, 1.0, 1.0, 1.0], [1, 4]).unwrap();
        let y0 = ctx.from_host_f32(&[11.0, 21.0, 31.0, 41.0], [1, 4]).unwrap();
        cache.begin_step(0, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x0, &h0).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_first_block_miss(&ctx, &h0, &y0).unwrap();

        // Step 1: exact binary boundary rel_l1 == 0.125 (sum_diff = 0.5, sum_ref = 4.0) -> Skip (`>` is strict).
        let x1 = ctx.from_host_f32(&[2.0, 2.0, 2.0, 2.0], [1, 4]).unwrap();
        let h1 = ctx.from_host_f32(&[3.125, 3.125, 3.125, 3.125], [1, 4]).unwrap();
        cache.begin_step(1, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x1, &h1).unwrap(),
            StepCacheDecision::Skip
        );
        let skipped = cache.apply_first_block_hit(&ctx, &h1).unwrap();
        let got = ctx.to_host_f32(&skipped).unwrap();
        assert!((got[0] - 13.125).abs() < 1e-5);
        assert!((got[1] - 23.125).abs() < 1e-5);
        assert!((got[2] - 33.125).abs() < 1e-5);
        assert!((got[3] - 43.125).abs() < 1e-5);
        assert_eq!(cache.stats().consecutive_skips, 1);

        // Step 2: rel_l1 == 0.0625 -> Skip #2 (reaches max_consecutive_skips = 2).
        let h2 = ctx.from_host_f32(&[3.0625, 3.0625, 3.0625, 3.0625], [1, 4]).unwrap();
        cache.begin_step(2, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x1, &h2).unwrap(),
            StepCacheDecision::Skip
        );
        assert_eq!(cache.stats().consecutive_skips, 2);

        // Step 3: rel_l1 == 0.0 but max_consecutive_skips (2) reached -> forced Compute.
        let h3 = ctx.from_host_f32(&[3.0, 3.0, 3.0, 3.0], [1, 4]).unwrap();
        let y3 = ctx.from_host_f32(&[5.0, 5.0, 5.0, 5.0], [1, 4]).unwrap();
        cache.begin_step(3, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x1, &h3).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_first_block_miss(&ctx, &h3, &y3).unwrap();
        assert_eq!(cache.stats().consecutive_skips, 0);

        // Step 4: rel_l1 == 0.25 (> 0.125) -> Compute.
        let h4 = ctx.from_host_f32(&[3.25, 3.25, 3.25, 3.25], [1, 4]).unwrap();
        cache.begin_step(4, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x1, &h4).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_first_block_miss(&ctx, &h4, &y3).unwrap();

        // Step 5 (cooldown_steps = 1, last step): rel_l1 == 0.0 -> forced Compute.
        cache.begin_step(5, 6);
        assert_eq!(
            cache.check_first_block(&ctx, &x1, &h4).unwrap(),
            StepCacheDecision::Compute
        );
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().misses, 4);
    }

    #[test]
    fn easy_cache_warmup_rate_accumulation_max_skips_and_cooldown() {
        let ctx = test_ctx();
        let mut cache = StepCache::new(StepCacheConfig::easy_cache(0.30, 2, 1, 1)).unwrap();

        let total_steps = 8;
        // Steps 0 and 1: warmup (retain = 2).
        // Step 0: x = 0, y = 10 -> residual = +10.
        // Step 1: x = 1, y = 12 -> dy = 2, dx = 1 => rate = 2.0, residual = +11.
        let x0 = ctx.from_host_f32(&[0.0, 0.0, 0.0, 0.0], [1, 4]).unwrap();
        let y0 = ctx.from_host_f32(&[10.0, 10.0, 10.0, 10.0], [1, 4]).unwrap();
        cache.begin_step(0, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x0).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_easy_cache_miss(&ctx, &x0, &y0).unwrap();

        let x1 = ctx.from_host_f32(&[1.0, 1.0, 1.0, 1.0], [1, 4]).unwrap();
        let y1 = ctx.from_host_f32(&[12.0, 12.0, 12.0, 12.0], [1, 4]).unwrap();
        cache.begin_step(1, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x1).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_easy_cache_miss(&ctx, &x1, &y1).unwrap();
        assert!((cache.stats().last_rate.unwrap() - 2.0).abs() < 1e-5);

        // Step 2: x = 1.5 -> change = 0.5 / 12.0, acc = 2.0 * (0.5 / 12.0) = 0.0833 < 0.30 -> Skip!
        let x2 = ctx.from_host_f32(&[1.5, 1.5, 1.5, 1.5], [1, 4]).unwrap();
        cache.begin_step(2, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x2).unwrap(),
            StepCacheDecision::Skip
        );
        let y2_skip = cache.apply_easy_cache_hit(&ctx, &x2).unwrap();
        let got = ctx.to_host_f32(&y2_skip).unwrap();
        // x2 (1.5) + cached_residual (11.0) = 12.5
        assert!((got[0] - 12.5).abs() < 1e-5);

        // Step 3: identical x2, but max_consecutive_skips == 1 -> forced Compute!
        let y3 = ctx.from_host_f32(&[13.0, 13.0, 13.0, 13.0], [1, 4]).unwrap();
        cache.begin_step(3, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x2).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_easy_cache_miss(&ctx, &x2, &y3).unwrap();

        // Step 4: huge jump x = 5.0 -> change = 3.5 / 13.0, acc = 2.0 * 3.5 / 13.0 = 0.538 >= 0.30 -> Compute!
        let x4 = ctx.from_host_f32(&[5.0, 5.0, 5.0, 5.0], [1, 4]).unwrap();
        let y4 = ctx.from_host_f32(&[20.0, 20.0, 20.0, 20.0], [1, 4]).unwrap();
        cache.begin_step(4, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x4).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_easy_cache_miss(&ctx, &x4, &y4).unwrap();

        // Step 5: tiny delta -> Skip!
        let x5 = ctx.from_host_f32(&[5.1, 5.1, 5.1, 5.1], [1, 4]).unwrap();
        cache.begin_step(5, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x5).unwrap(),
            StepCacheDecision::Skip
        );

        // Step 6 & 7: cooldown = 1 protects steps >= (8 - 1) - 1 = 6 -> both forced Compute!
        cache.begin_step(6, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x5).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_easy_cache_miss(&ctx, &x5, &y4).unwrap();

        cache.begin_step(7, total_steps);
        assert_eq!(
            cache.check_easy_cache(&ctx, &x5).unwrap(),
            StepCacheDecision::Compute
        );
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().misses, 6);
    }

    #[test]
    fn reset_clears_all_state_and_stats_between_requests() {
        let ctx = test_ctx();
        let mut cache = StepCache::new(StepCacheConfig::first_block(0.25)).unwrap();
        let x = ctx.from_host_f32(&[0.0, 0.0], [1, 2]).unwrap();
        let h = ctx.from_host_f32(&[1.0, 1.0], [1, 2]).unwrap();
        let y = ctx.from_host_f32(&[5.0, 6.0], [1, 2]).unwrap();

        cache.begin_step(0, 4);
        assert_eq!(
            cache.check_first_block(&ctx, &x, &h).unwrap(),
            StepCacheDecision::Compute
        );
        cache.record_first_block_miss(&ctx, &h, &y).unwrap();
        cache.begin_step(1, 4);
        assert_eq!(
            cache.check_first_block(&ctx, &x, &h).unwrap(),
            StepCacheDecision::Skip
        );
        assert_eq!(cache.stats().hits, 1);

        // Reset between requests: next step 0 must miss even with identical tensors.
        cache.reset();
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().last_rel_l1, None);
        cache.begin_step(0, 4);
        assert_eq!(
            cache.check_first_block(&ctx, &x, &h).unwrap(),
            StepCacheDecision::Compute
        );
    }

    #[test]
    fn multi_stream_and_multi_slot_cfg_isolate_state_cleanly() {
        let ctx = test_ctx();
        let mut cache = StepCache::new(StepCacheConfig::first_block(0.15)).unwrap();

        let x_vid = ctx.from_host_f32(&[0.0, 0.0], [1, 2]).unwrap();
        let h_vid = ctx.from_host_f32(&[1.0, 1.0], [1, 2]).unwrap();
        let y_vid = ctx.from_host_f32(&[4.0, 5.0], [1, 2]).unwrap();
        let x_aud = ctx.from_host_f32(&[0.0, 0.0], [1, 2]).unwrap();
        let h_aud = ctx.from_host_f32(&[2.0, 2.0], [1, 2]).unwrap();
        let y_aud = ctx.from_host_f32(&[8.0, 9.0], [1, 2]).unwrap();

        // Step 0: slot 0 (uncond) and slot 1 (cond) both compute.
        cache.begin_step(0, 4);
        assert_eq!(
            cache
                .check_first_block_multi(&ctx, &[&x_vid, &x_aud], &[&h_vid, &h_aud])
                .unwrap(),
            StepCacheDecision::Compute
        );
        cache
            .record_first_block_miss_multi(&ctx, &[&h_vid, &h_aud], &[&y_vid, &y_aud])
            .unwrap();
        assert_eq!(
            cache
                .check_first_block_multi(&ctx, &[&x_vid, &x_aud], &[&h_vid, &h_aud])
                .unwrap(),
            StepCacheDecision::Compute
        );
        cache
            .record_first_block_miss_multi(&ctx, &[&h_vid, &h_aud], &[&y_vid, &y_aud])
            .unwrap();

        // Step 1: slot 0 hits, slot 1 has large change so misses independently.
        cache.begin_step(1, 4);
        assert_eq!(
            cache
                .check_first_block_multi(&ctx, &[&x_vid, &x_aud], &[&h_vid, &h_aud])
                .unwrap(),
            StepCacheDecision::Skip
        );
        let outs = cache
            .apply_first_block_hit_multi(&ctx, &[&h_vid, &h_aud])
            .unwrap();
        assert_eq!(ctx.to_host_f32(&outs[0]).unwrap(), vec![4.0, 5.0]);
        assert_eq!(ctx.to_host_f32(&outs[1]).unwrap(), vec![8.0, 9.0]);

        let h_vid_big = ctx.from_host_f32(&[5.0, 5.0], [1, 2]).unwrap();
        assert_eq!(
            cache
                .check_first_block_multi(&ctx, &[&x_vid, &x_aud], &[&h_vid_big, &h_aud])
                .unwrap(),
            StepCacheDecision::Compute
        );
    }
}
