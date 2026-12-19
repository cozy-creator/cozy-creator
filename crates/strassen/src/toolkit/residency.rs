//! Shared stage VRAM residency, ephemeral `StepCtx` scoping, adaptive VAE tiling, and
//! deterministic attention-policy hashing (`strassen::toolkit::residency`, `cr-402`).
//!
//! Replaces per-model copy-pasted `Coresident`/`Phased` state machines, ad-hoc `StepCtx::with_engine`
//! calls (eliminating persistent `vae_ctx` VRAM leaks by construction), repeated VRAM tile
//! heuristics, and 10× copy-pasted `hash_attention_policy` helpers.

#![forbid(unsafe_code)]

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload};
use crate::ctx::StepCtx;
use crate::engine::Engine;
use crate::internal::kernels::{QuantLane, SmArch};
use crate::{Error, Result};

const GIB: u64 = 1024 * 1024 * 1024;

// ============================================================================
// ResidencyPolicy & StageSlot<T>
// ============================================================================

/// Policy deciding whether a heavy pipeline stage (e.g., text encoder, UNet/DiT, VAE, ControlNet)
/// remains resident across invocations or runs phased (load lazily -> execute -> drop & reclaim).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidencyPolicy {
    /// Always keep the loaded stage resident across invocations.
    Coresident,
    /// Keep the stage resident when `engine.vram_budget_bytes() >= min_coresident_vram`; otherwise
    /// load lazily for a single stage scope, drop immediately on exit, and reclaim GPU scratch /
    /// VMM weight pages automatically.
    Phased { min_coresident_vram: u64 },
}

impl ResidencyPolicy {
    /// Returns `true` when `engine` has sufficient VRAM budget to keep this stage co-resident.
    #[inline]
    pub fn keeps_resident(self, engine: &Engine) -> bool {
        match self {
            Self::Coresident => true,
            Self::Phased {
                min_coresident_vram,
            } => engine.vram_budget_bytes() >= min_coresident_vram,
        }
    }
}

/// Manages a single pipeline stage `T` under a [`ResidencyPolicy`], letting models write each
/// stage execution body ONCE instead of duplicating co-resident vs. phased branches.
///
/// - When [`ResidencyPolicy::keeps_resident`] is `true`, `load()` runs at most once and `T` stays
///   cached inside the slot across invocations.
/// - When `keeps_resident` is `false`, `load()` runs per call, `T` is dropped unconditionally
///   before `with_stage` returns (even on `Err` or panic), and `engine.release_ephemeral_buffers()`
///   (plus `engine.reclaim_own_vmm_weights()` when VMM streaming is active) runs automatically.
#[derive(Debug)]
pub struct StageSlot<T> {
    policy: ResidencyPolicy,
    reclaim_vmm_on_evict: bool,
    resident: Option<T>,
}

impl<T> StageSlot<T> {
    /// Create an empty slot governed by `policy`.
    #[inline]
    pub const fn new(policy: ResidencyPolicy) -> Self {
        Self {
            policy,
            reclaim_vmm_on_evict: true,
            resident: None,
        }
    }

    /// Shorthand for an always-co-resident slot.
    #[inline]
    pub const fn coresident() -> Self {
        Self::new(ResidencyPolicy::Coresident)
    }

    /// Shorthand for a threshold-gated phased slot (`min_coresident_vram` in bytes).
    #[inline]
    pub const fn phased(min_coresident_vram: u64) -> Self {
        Self::new(ResidencyPolicy::Phased {
            min_coresident_vram,
        })
    }

    /// Wrap an already-loaded stage `value` in a [`StageSlot`].
    #[inline]
    pub fn with_resident(policy: ResidencyPolicy, value: T) -> Self {
        Self {
            policy,
            reclaim_vmm_on_evict: true,
            resident: Some(value),
        }
    }

    /// Control whether phased teardown also calls [`Engine::reclaim_own_vmm_weights`] when
    /// `engine.use_vmm_streaming()` is enabled (defaults to `true`).
    #[inline]
    pub const fn with_reclaim_vmm_on_evict(mut self, enabled: bool) -> Self {
        self.reclaim_vmm_on_evict = enabled;
        self
    }

    /// Active [`ResidencyPolicy`] for this slot.
    #[inline]
    pub const fn policy(&self) -> ResidencyPolicy {
        self.policy
    }

    /// Update the residency policy (does not immediately drop an already-resident value; call
    /// [`Self::evict`] if immediate teardown is desired).
    #[inline]
    pub fn set_policy(&mut self, policy: ResidencyPolicy) {
        self.policy = policy;
    }

    /// Returns `true` if a stage value is currently resident in this slot.
    #[inline]
    pub fn is_loaded(&self) -> bool {
        self.resident.is_some()
    }

    /// Borrow the resident stage value, if loaded.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        self.resident.as_ref()
    }

    /// Mutably borrow the resident stage value, if loaded.
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.resident.as_mut()
    }

    /// Drop any resident value without touching an engine.
    #[inline]
    pub fn clear(&mut self) {
        self.resident = None;
    }

    /// Drop any resident value and immediately release ephemeral buffers (and VMM weights when
    /// configured) on `engine`.
    pub fn evict(&mut self, engine: &Engine) {
        let _ = engine.sync_compute();
        self.resident = None;
        engine.release_ephemeral_buffers();
        if self.reclaim_vmm_on_evict && engine.use_vmm_streaming() {
            let _ = engine.reclaim_own_vmm_weights();
        }
    }

    /// Execute `run` against the stage `T`, loading via `load` when needed and honoring
    /// [`Self::policy`] (co-resident reuse vs. phased drop + GPU reclaim on exit).
    pub fn with_stage<R>(
        &mut self,
        engine: &Arc<Engine>,
        load: impl FnOnce() -> Result<T>,
        run: impl FnOnce(&mut T) -> Result<R>,
    ) -> Result<R> {
        self.with_stage_try(engine, load, run)
    }

    /// Error-generic variant of [`Self::with_stage`] (e.g., for `strassen_model::Result<R>`).
    pub fn with_stage_try<R, E>(
        &mut self,
        engine: &Arc<Engine>,
        load: impl FnOnce() -> std::result::Result<T, E>,
        run: impl FnOnce(&mut T) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        if self.policy.keeps_resident(engine) {
            if self.resident.is_none() {
                self.resident = Some(load()?);
            }
            let stage = self
                .resident
                .as_mut()
                .expect("resident stage just populated");
            return run(stage);
        }

        // Phased execution: drop any stale cached stage before loading the fresh one, and wrap
        // the temporary stage in an RAII drop guard so it ALWAYS drops before returning and
        // before reclaiming ephemeral / VMM GPU buffers (including on Err or unwind).
        if self.resident.is_some() {
            self.evict(engine);
        }
        let value = load()?;
        let mut guard = PhasedStageDropGuard {
            value: Some(value),
            engine: engine.as_ref(),
            reclaim_vmm: self.reclaim_vmm_on_evict,
        };
        let stage = guard.value.as_mut().expect("phased stage just loaded");
        run(stage)
    }
}

struct PhasedStageDropGuard<'a, T> {
    value: Option<T>,
    engine: &'a Engine,
    reclaim_vmm: bool,
}

impl<T> Drop for PhasedStageDropGuard<'_, T> {
    fn drop(&mut self) {
        let _ = self.engine.sync_compute();
        drop(self.value.take());
        self.engine.release_ephemeral_buffers();
        if self.reclaim_vmm && self.engine.use_vmm_streaming() {
            let _ = self.engine.reclaim_own_vmm_weights();
        }
    }
}

// ============================================================================
// StageGuard (Ephemeral StepCtx RAII Scope)
// ============================================================================

/// RAII scope owning an ephemeral [`StepCtx`] bound to an [`Engine`].
///
/// Guarantees that the ephemeral [`StepCtx`] and its scratch arena are ALWAYS dropped on scope
/// exit (normal return, error, or panic) BEFORE `engine.release_ephemeral_buffers()` runs,
/// preventing leaked persistent stage contexts (such as `warm.vae_ctx`) by construction.
pub struct StageGuard {
    ctx: Option<StepCtx>,
    engine: Arc<Engine>,
    release_ephemeral_on_drop: bool,
}

impl StageGuard {
    /// Allocate an ephemeral [`StepCtx`] on `engine` with `scratch_bytes` capacity and call
    /// [`StepCtx::begin_step`].
    pub fn enter(engine: &Arc<Engine>, scratch_bytes: usize) -> Result<Self> {
        let ctx = StepCtx::with_engine(Arc::clone(engine), scratch_bytes)?;
        ctx.begin_step();
        Ok(Self {
            ctx: Some(ctx),
            engine: Arc::clone(engine),
            release_ephemeral_on_drop: true,
        })
    }

    /// Control whether [`Drop`] invokes [`Engine::release_ephemeral_buffers`] after dropping the
    /// ephemeral [`StepCtx`] (defaults to `true`).
    #[inline]
    pub fn with_release_ephemeral_on_drop(mut self, enabled: bool) -> Self {
        self.release_ephemeral_on_drop = enabled;
        self
    }

    /// Borrow the ephemeral [`StepCtx`].
    #[inline]
    pub fn step_ctx(&self) -> &StepCtx {
        self.ctx.as_ref().expect("StageGuard ctx live until drop")
    }

    /// Mutably borrow the ephemeral [`StepCtx`].
    #[inline]
    pub fn step_ctx_mut(&mut self) -> &mut StepCtx {
        self.ctx.as_mut().expect("StageGuard ctx live until drop")
    }

    /// Allocate an ephemeral [`StepCtx`], invoke `begin_step()`, run `f`, and unconditionally
    /// drop the [`StepCtx`] and release ephemeral buffers on exit.
    pub fn run_stage<R>(
        engine: &Arc<Engine>,
        scratch_bytes: usize,
        f: impl FnOnce(&StepCtx) -> Result<R>,
    ) -> Result<R> {
        let guard = Self::enter(engine, scratch_bytes)?;
        f(guard.step_ctx())
    }

    /// Mutable-context variant of [`Self::run_stage`].
    pub fn run_stage_mut<R>(
        engine: &Arc<Engine>,
        scratch_bytes: usize,
        f: impl FnOnce(&mut StepCtx) -> Result<R>,
    ) -> Result<R> {
        let mut guard = Self::enter(engine, scratch_bytes)?;
        f(guard.step_ctx_mut())
    }

    /// Error-generic variant of [`Self::run_stage`] (e.g., for `strassen_model::Result<R>`).
    pub fn run_stage_try<R, E>(
        engine: &Arc<Engine>,
        scratch_bytes: usize,
        f: impl FnOnce(&StepCtx) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E>
    where
        E: From<Error>,
    {
        let guard = Self::enter(engine, scratch_bytes).map_err(E::from)?;
        f(guard.step_ctx())
    }

    /// Mutable-context, error-generic variant of [`Self::run_stage`].
    pub fn run_stage_mut_try<R, E>(
        engine: &Arc<Engine>,
        scratch_bytes: usize,
        f: impl FnOnce(&mut StepCtx) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E>
    where
        E: From<Error>,
    {
        let mut guard = Self::enter(engine, scratch_bytes).map_err(E::from)?;
        f(guard.step_ctx_mut())
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        // Drop `StepCtx` FIRST so its scratch arena is released back before trimming engine pools.
        drop(self.ctx.take());
        if self.release_ephemeral_on_drop {
            self.engine.release_ephemeral_buffers();
        }
    }
}

// ============================================================================
// OOM Classification & VaeDecodePolicy
// ============================================================================

/// Returns `true` when `msg` indicates a recoverable GPU / VRAM out-of-memory failure.
pub fn is_oom_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("cuda_error_out_of_memory")
        || lower.contains("insufficient vram")
        || lower.contains("foreign gpu memory pressure")
}

/// Returns `true` when `err` is a recoverable GPU / `varena` out-of-memory error suitable for
/// adaptive tile step-down retry.
pub fn is_oom_error(err: &Error) -> bool {
    err.is_oom()
        || matches!(err, Error::ForeignMemoryPressure { .. })
        || match err {
            Error::Kernel(msg) | Error::Runtime(msg) => is_oom_message(msg),
            _ => false,
        }
}

/// Model-agnostic spatial VAE tile sizing parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VaeTileConfig {
    /// Tile extent in latent pixels (`usize::MAX` denotes untiled full-frame decode).
    pub tile_latent_size: usize,
    /// Spatial overlap between adjacent tiles in latent pixels (`0` for untiled full-frame).
    pub overlap_latents: usize,
}

impl VaeTileConfig {
    /// Construct a validated tiled configuration (`tile_latent_size >= 1`,
    /// `overlap_latents < tile_latent_size`).
    pub fn new(tile_latent_size: usize, overlap_latents: usize) -> Result<Self> {
        if tile_latent_size == 0 {
            return Err(Error::Config(
                "VaeTileConfig tile_latent_size must be >= 1".into(),
            ));
        }
        if overlap_latents >= tile_latent_size {
            return Err(Error::Config(format!(
                "VaeTileConfig overlap_latents ({overlap_latents}) must be < tile_latent_size ({tile_latent_size})"
            )));
        }
        Ok(Self {
            tile_latent_size,
            overlap_latents,
        })
    }

    /// Untiled full-frame decode configuration.
    #[inline]
    pub const fn full() -> Self {
        Self {
            tile_latent_size: usize::MAX,
            overlap_latents: 0,
        }
    }

    /// Returns `true` when this configuration requests an untiled full-frame pass.
    #[inline]
    pub const fn is_full(self) -> bool {
        self.tile_latent_size == usize::MAX
    }
}

/// Adaptive VAE decode tiling and OOM step-down policy.
///
/// Default VRAM thresholds match production SDXL / FLUX / Krea behavior:
/// - `> 20 GiB` VRAM (24–80+ GiB) or `<= 1024×1024` pixels or unbounded (`vram_budget == 0`):
///   `VaeTileConfig::full()` (fast single untiled pass, stepping down reactively if OOM occurs).
/// - `10..=20 GiB` VRAM and `> 1024×1024` pixels: `128`-latent tiles (`overlap = 16`).
/// - `< 10 GiB` VRAM and `> 1024×1024` pixels: `64`-latent tiles (`overlap = 16`).
///
/// On recoverable OOM, [`Self::decode_with_retry`] steps down strictly through
/// `Full -> 256 -> 128 -> 64 -> 32` (skipping candidates larger than the image latent extent)
/// and invokes the caller's `relieve_vram` callback before each retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaeDecodePolicy {
    /// Above this VRAM budget (strictly `>`), decode starts untiled (`Full`). Default: `20 GiB`.
    pub high_vram_threshold_bytes: u64,
    /// Below this VRAM budget (strictly `<`) above `tiled_pixel_threshold`, decode starts at
    /// `low_vram_tile_latents` (`64`). Default: `10 GiB`.
    pub low_vram_threshold_bytes: u64,
    /// Pixel count (`width * height`) at or below which decode starts untiled. Default: `1024 * 1024`.
    pub tiled_pixel_threshold: u64,
    /// Tile size (latents) for medium VRAM (`low..=high`) above `tiled_pixel_threshold`. Default: `128`.
    pub mid_vram_tile_latents: usize,
    /// Tile size (latents) for low VRAM (`< low`) above `tiled_pixel_threshold`. Default: `64`.
    pub low_vram_tile_latents: usize,
    /// Default spatial tile overlap in latents. Default: `16`.
    pub overlap_latents: usize,
    /// Smallest atomic tile size attempted during OOM step-down. Default: `32`.
    pub min_tile_latent_size: usize,
    /// Spatial VAE downsample factor (`pixels / latent`, typically `8`). Default: `8`.
    pub latent_scale: u32,
    /// Target free VRAM headroom hint passed to host relievers on OOM step-down. Default: `2 GiB`.
    pub min_free_vram_bytes: u64,
}

impl Default for VaeDecodePolicy {
    fn default() -> Self {
        Self {
            high_vram_threshold_bytes: 20 * GIB,
            low_vram_threshold_bytes: 10 * GIB,
            tiled_pixel_threshold: 1024 * 1024,
            mid_vram_tile_latents: 128,
            low_vram_tile_latents: 64,
            overlap_latents: 16,
            min_tile_latent_size: 32,
            latent_scale: 8,
            min_free_vram_bytes: 2 * GIB,
        }
    }
}

impl VaeDecodePolicy {
    /// Select the initial [`VaeTileConfig`] for an output image of `(width, height)` pixels under
    /// `vram_budget_bytes`.
    pub fn select_tile_config(
        &self,
        width: u32,
        height: u32,
        vram_budget_bytes: u64,
    ) -> VaeTileConfig {
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if vram_budget_bytes > 0
            && vram_budget_bytes <= self.high_vram_threshold_bytes
            && pixels > self.tiled_pixel_threshold
        {
            let tile_latent_size = if vram_budget_bytes < self.low_vram_threshold_bytes {
                self.low_vram_tile_latents
            } else {
                self.mid_vram_tile_latents
            };
            let overlap_latents = self.overlap_latents.min(tile_latent_size / 2);
            VaeTileConfig {
                tile_latent_size: tile_latent_size.max(1),
                overlap_latents,
            }
        } else {
            VaeTileConfig::full()
        }
    }

    /// Convenience wrapper over [`Self::select_tile_config`] using `engine.vram_budget_bytes()`.
    #[inline]
    pub fn select_for_engine(&self, width: u32, height: u32, engine: &Engine) -> VaeTileConfig {
        self.select_tile_config(width, height, engine.vram_budget_bytes())
    }

    /// Compute the next strictly smaller [`VaeTileConfig`] for OOM retry on `(width, height)`.
    ///
    /// Returns `None` once the minimum tile size has already been attempted or no strictly smaller
    /// tiling exists for the image's latent extent.
    pub fn step_down(
        &self,
        current: VaeTileConfig,
        width: u32,
        height: u32,
    ) -> Option<VaeTileConfig> {
        let scale = self.latent_scale.max(1);
        let h_lat = width.max(1).div_ceil(scale) as usize;
        let w_lat = height.max(1).div_ceil(scale) as usize;
        let max_lat = h_lat.max(w_lat);
        let min_tile = self.min_tile_latent_size.max(1);

        let current_eff = if current.is_full() {
            max_lat
        } else {
            current.tile_latent_size
        };

        const LADDER: [usize; 4] = [256, 128, 64, 32];
        for cand in LADDER {
            if cand < min_tile {
                continue;
            }
            if cand < current_eff && (cand < max_lat || cand == min_tile) {
                let overlap = if cand <= 32 {
                    self.overlap_latents.min(8).min(cand / 2)
                } else {
                    self.overlap_latents.min(cand / 2)
                };
                return Some(VaeTileConfig {
                    tile_latent_size: cand,
                    overlap_latents: overlap,
                });
            }
        }
        None
    }

    /// Execute `decode_fn` starting from [`Self::select_tile_config`], automatically retrying with
    /// strictly smaller tiles on recoverable OOM errors and invoking `relieve_vram(next_tile,
    /// force_aggressive)` before each retry.
    ///
    /// Non-OOM errors propagate immediately without retrying. Returns `(result, tile_used)`.
    pub fn decode_with_retry<R, E>(
        &self,
        width: u32,
        height: u32,
        vram_budget_bytes: u64,
        is_oom: impl Fn(&E) -> bool,
        mut relieve_vram: impl FnMut(VaeTileConfig, bool),
        mut decode_fn: impl FnMut(VaeTileConfig) -> std::result::Result<R, E>,
    ) -> std::result::Result<(R, VaeTileConfig), E> {
        let mut tile = self.select_tile_config(width, height, vram_budget_bytes);
        loop {
            match decode_fn(tile) {
                Ok(out) => return Ok((out, tile)),
                Err(err) if is_oom(&err) => {
                    let Some(next) = self.step_down(tile, width, height) else {
                        return Err(err);
                    };
                    let force_aggressive = next.tile_latent_size <= self.low_vram_tile_latents;
                    tracing::warn!(
                        prev_tile = tile.tile_latent_size,
                        next_tile = next.tile_latent_size,
                        next_overlap = next.overlap_latents,
                        width,
                        height,
                        force_aggressive,
                        "VAE decode OOM; stepping down tile size and retrying"
                    );
                    relieve_vram(next, force_aggressive);
                    tile = next;
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// [`Engine`]-bound convenience wrapper around [`Self::decode_with_retry`] using
    /// [`is_oom_error`] and automatically releasing `engine` ephemeral buffers before invoking
    /// `relieve_vram`.
    pub fn decode_with_engine<R>(
        &self,
        engine: &Engine,
        width: u32,
        height: u32,
        mut relieve_vram: impl FnMut(VaeTileConfig, bool),
        decode_fn: impl FnMut(VaeTileConfig) -> Result<R>,
    ) -> Result<(R, VaeTileConfig)> {
        self.decode_with_retry(
            width,
            height,
            engine.vram_budget_bytes(),
            is_oom_error,
            |next_tile, aggressive| {
                engine.release_ephemeral_buffers();
                relieve_vram(next_tile, aggressive);
            },
            decode_fn,
        )
    }
}

// ============================================================================
// AttentionPolicyKey (Unified Policy Resolution + Deterministic Hash)
// ============================================================================

/// Zero-allocation deterministic 64-bit FNV-1a hasher for structural policy hashing.
struct Fnv1aHasher(u64);

impl Fnv1aHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }
}

impl Hasher for Fnv1aHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

/// Resolved [`AttentionPolicy`] paired with its deterministic 64-bit structural hash for
/// [`crate::toolkit::graph_cache::GraphKey::attention_policy_hash`].
///
/// Replaces 10× copy-pasted `hash_attention_policy` helpers across model crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionPolicyKey {
    policy: AttentionPolicy,
    hash: u64,
}

impl AttentionPolicyKey {
    /// Resolve an [`AttentionPolicy`] from the declarative [`crate::adapter::AttentionTable`] for
    /// `(workload, profile, arch, lane)`, apply any validated caller `override_backend`, and
    /// compute its deterministic 64-bit structural hash.
    pub fn resolve_and_hash(
        workload: ModelWorkload,
        profile: InferenceProfile,
        arch: SmArch,
        lane: QuantLane,
        override_backend: Option<AttentionBackend>,
    ) -> Result<Self> {
        let mut policy = AttentionPolicy::from_table_for_lane(workload, profile, arch, lane);
        if let Some(backend) = override_backend {
            policy = policy.with_validated_backend(backend, arch)?;
        }
        Ok(Self::from_policy(policy))
    }

    /// Wrap an already-constructed [`AttentionPolicy`] with its deterministic structural hash.
    #[inline]
    pub fn from_policy(policy: AttentionPolicy) -> Self {
        let hash = Self::hash_policy(&policy);
        Self { policy, hash }
    }

    /// Transform the underlying [`AttentionPolicy`] (e.g. setting `protected_prefix` or
    /// `dense_layers`) and automatically recompute [`Self::hash`] so policy and hash never drift.
    #[inline]
    pub fn map_policy(self, f: impl FnOnce(AttentionPolicy) -> AttentionPolicy) -> Self {
        Self::from_policy(f(self.policy))
    }

    /// Compute the deterministic 64-bit FNV-1a structural hash of an [`AttentionPolicy`].
    pub fn hash_policy(policy: &AttentionPolicy) -> u64 {
        let mut h = Fnv1aHasher::new();
        policy.profile.hash(&mut h);
        policy.backend.hash(&mut h);
        policy.dense_step_backend.hash(&mut h);
        policy.exact_backend.hash(&mut h);
        (policy.dense_first_steps as u64).hash(&mut h);
        (policy.dense_last_steps as u64).hash(&mut h);
        (policy.dense_layers.len() as u64).hash(&mut h);
        for &l in &policy.dense_layers {
            (l as u64).hash(&mut h);
        }
        (policy.outlier_layers.len() as u64).hash(&mut h);
        for &l in &policy.outlier_layers {
            (l as u64).hash(&mut h);
        }
        (policy.protected_prefix as u64).hash(&mut h);
        policy.tau.to_bits().hash(&mut h);
        (policy.sol_block_size as u64).hash(&mut h);
        (policy.min_seq_len as u64).hash(&mut h);
        policy.explicit_backend.hash(&mut h);
        h.finish()
    }

    /// Borrow the resolved [`AttentionPolicy`].
    #[inline]
    pub fn policy(&self) -> &AttentionPolicy {
        &self.policy
    }

    /// Consume this key and return the resolved [`AttentionPolicy`].
    #[inline]
    pub fn into_policy(self) -> AttentionPolicy {
        self.policy
    }

    /// Deterministic 64-bit hash suitable for `GraphKey::builder(...).attention_policy_hash(...)`.
    #[inline]
    pub const fn hash(&self) -> u64 {
        self.hash
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct TrackedStage {
        id: usize,
        live_count: Arc<AtomicUsize>,
        drop_count: Arc<AtomicUsize>,
    }

    impl TrackedStage {
        fn new(id: usize, live_count: &Arc<AtomicUsize>, drop_count: &Arc<AtomicUsize>) -> Self {
            live_count.fetch_add(1, Ordering::SeqCst);
            Self {
                id,
                live_count: Arc::clone(live_count),
                drop_count: Arc::clone(drop_count),
            }
        }
    }

    impl Drop for TrackedStage {
        fn drop(&mut self) {
            self.live_count.fetch_sub(1, Ordering::SeqCst);
            self.drop_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn stage_slot_coresident_reuses_stage_across_calls() {
        let engine = Engine::cpu_with_vram_budget(SmArch::Sm89, 6 * GIB);
        let live = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let loads = AtomicUsize::new(0);

        let mut slot: StageSlot<TrackedStage> = StageSlot::coresident();

        let id1 = slot
            .with_stage(
                &engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |s| Ok(s.id),
            )
            .unwrap();
        assert_eq!(id1, 1);
        assert!(slot.is_loaded());
        assert_eq!(live.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let id2 = slot
            .with_stage(
                &engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |s| Ok(s.id),
            )
            .unwrap();
        assert_eq!(id2, 1, "Coresident slot must reuse existing stage T");
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(live.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        slot.evict(&engine);
        assert!(!slot.is_loaded());
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn stage_slot_phased_drops_immediately_below_threshold_on_ok_and_err() {
        let low_engine = Engine::cpu_with_vram_budget(SmArch::Sm89, 6 * GIB);
        let high_engine = Engine::cpu_with_vram_budget(SmArch::Sm89, 16 * GIB);
        let live = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let loads = AtomicUsize::new(0);

        let mut slot: StageSlot<TrackedStage> = StageSlot::phased(10 * GIB);

        // Call 1 on 6 GiB (< 10 GiB): loads, runs, drops immediately on Ok.
        let id1 = slot
            .with_stage(
                &low_engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |s| {
                    assert_eq!(live.load(Ordering::SeqCst), 1);
                    Ok(s.id)
                },
            )
            .unwrap();
        assert_eq!(id1, 1);
        assert!(!slot.is_loaded());
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Call 2 on 6 GiB returning Err: MUST still drop stage unconditionally.
        let err = slot
            .with_stage(
                &low_engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |_s| -> Result<()> { Err(Error::Runtime("synthetic stage failure".into())) },
            )
            .unwrap_err();
        assert!(err.to_string().contains("synthetic stage failure"));
        assert!(!slot.is_loaded());
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        assert_eq!(loads.load(Ordering::SeqCst), 2);

        // Same slot on 16 GiB (>= 10 GiB): switches cleanly to co-resident reuse.
        let id3 = slot
            .with_stage(
                &high_engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |s| Ok(s.id),
            )
            .unwrap();
        let id4 = slot
            .with_stage(
                &high_engine,
                || {
                    let id = loads.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(TrackedStage::new(id, &live, &drops))
                },
                |s| Ok(s.id),
            )
            .unwrap();
        assert_eq!(id3, 3);
        assert_eq!(id4, 3);
        assert!(slot.is_loaded());
        assert_eq!(live.load(Ordering::SeqCst), 1);
        assert_eq!(loads.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn stage_guard_unconditionally_drops_step_ctx_on_ok_and_err() {
        let engine = Engine::cpu(SmArch::Sm89);
        assert_eq!(Arc::strong_count(&engine), 1);

        let observed_count_ok = StageGuard::run_stage(&engine, 1024 * 1024, |ctx| {
            // `StageGuard` + `StepCtx` both hold Arc clones while inside the stage.
            assert!(Arc::strong_count(&engine) >= 3);
            assert_eq!(ctx.step_index(), 1, "enter() must invoke begin_step()");
            Ok(Arc::strong_count(&engine))
        })
        .unwrap();
        assert!(observed_count_ok >= 3);
        assert_eq!(
            Arc::strong_count(&engine),
            1,
            "StepCtx and StageGuard must drop before run_stage returns Ok"
        );

        let err: Result<()> = StageGuard::run_stage(&engine, 1024 * 1024, |ctx| {
            assert!(Arc::strong_count(&engine) >= 3);
            assert_eq!(ctx.step_index(), 1);
            Err(Error::OutOfMemory("synthetic OOM".into()))
        });
        assert!(err.unwrap_err().is_oom());
        assert_eq!(
            Arc::strong_count(&engine),
            1,
            "StepCtx and StageGuard must drop before run_stage returns Err"
        );
    }

    #[test]
    fn vae_decode_policy_selects_tiles_across_vram_tiers_and_steps_down_on_oom() {
        let policy = VaeDecodePolicy::default();

        // <= 1 MP stays untiled (Full) across all VRAM tiers.
        assert_eq!(policy.select_tile_config(1024, 1024, 6 * GIB), VaeTileConfig::full());
        assert_eq!(policy.select_tile_config(1024, 1024, 16 * GIB), VaeTileConfig::full());
        assert_eq!(policy.select_tile_config(1024, 1024, 24 * GIB), VaeTileConfig::full());

        // > 1 MP (2048x2048) adapts cleanly across 6 GiB / 16 GiB / 24+ GiB.
        assert_eq!(
            policy.select_tile_config(2048, 2048, 6 * GIB),
            VaeTileConfig {
                tile_latent_size: 64,
                overlap_latents: 16,
            }
        );
        assert_eq!(
            policy.select_tile_config(2048, 2048, 16 * GIB),
            VaeTileConfig {
                tile_latent_size: 128,
                overlap_latents: 16,
            }
        );
        assert_eq!(
            policy.select_tile_config(2048, 2048, 24 * GIB),
            VaeTileConfig::full()
        );
        assert_eq!(
            policy.select_tile_config(2048, 2048, 80 * GIB),
            VaeTileConfig::full()
        );

        // OOM step-down ladder on 24 GiB 2048x2048 (max_lat = 256):
        // Full -> 128 -> 64 -> 32 (skipping redundant 256 == max_lat!).
        let mut attempted = Vec::new();
        let mut reliefs = Vec::new();
        let (val, used_tile) = policy
            .decode_with_retry(
                2048,
                2048,
                24 * GIB,
                is_oom_error,
                |next_tile, aggressive| reliefs.push((next_tile.tile_latent_size, aggressive)),
                |tile| {
                    attempted.push(tile.tile_latent_size);
                    if tile.tile_latent_size > 64 {
                        Err(Error::OutOfMemory("simulated VAE decode OOM".into()))
                    } else {
                        Ok(42usize)
                    }
                },
            )
            .unwrap();
        assert_eq!(val, 42);
        assert_eq!(attempted, vec![usize::MAX, 128, 64]);
        assert_eq!(used_tile.tile_latent_size, 64);
        assert_eq!(reliefs, vec![(128, false), (64, true)]);

        // Non-OOM error fails immediately without stepping down or calling relieve_vram.
        let mut non_oom_attempts = 0usize;
        let mut non_oom_reliefs = 0usize;
        let non_oom_err = policy
            .decode_with_retry(
                2048,
                2048,
                24 * GIB,
                is_oom_error,
                |_, _| non_oom_reliefs += 1,
                |_tile| -> Result<()> {
                    non_oom_attempts += 1;
                    Err(Error::Config("bad latent channel count".into()))
                },
            )
            .unwrap_err();
        assert!(matches!(non_oom_err, Error::Config(_)));
        assert_eq!(non_oom_attempts, 1);
        assert_eq!(non_oom_reliefs, 0);

        // Exhausting all tile sizes returns the final OOM error cleanly.
        let mut exhaust_attempts = Vec::new();
        let exhaust_err = policy
            .decode_with_retry(
                2048,
                2048,
                6 * GIB,
                is_oom_error,
                |_, _| {},
                |tile| -> Result<()> {
                    exhaust_attempts.push(tile.tile_latent_size);
                    Err(Error::OutOfMemory("still OOM at 32".into()))
                },
            )
            .unwrap_err();
        assert!(exhaust_err.is_oom());
        assert_eq!(exhaust_attempts, vec![64, 32]);
    }

    #[test]
    fn attention_policy_key_resolves_deterministically_and_validates_override() {
        let k1 = AttentionPolicyKey::resolve_and_hash(
            ModelWorkload::ImageDit,
            InferenceProfile::Quality,
            SmArch::Sm89,
            QuantLane::Fp8Rowwise,
            None,
        )
        .unwrap();
        let k2 = AttentionPolicyKey::resolve_and_hash(
            ModelWorkload::ImageDit,
            InferenceProfile::Quality,
            SmArch::Sm89,
            QuantLane::Fp8Rowwise,
            None,
        )
        .unwrap();
        assert_eq!(k1, k2);
        assert_eq!(k1.hash(), k2.hash());

        let k_exact = AttentionPolicyKey::resolve_and_hash(
            ModelWorkload::ImageDit,
            InferenceProfile::Exact,
            SmArch::Sm89,
            QuantLane::Fp8Rowwise,
            None,
        )
        .unwrap();
        assert_ne!(k1.hash(), k_exact.hash());

        let k_prefix = k1.clone().map_policy(|p| p.with_protected_prefix(256));
        assert_ne!(k1.hash(), k_prefix.hash());
        assert_eq!(k_prefix.policy().protected_prefix, 256);

        // Invalid arch override (e.g. Fp8Tcgen05 on Sm89) must fail loudly.
        let invalid = AttentionPolicyKey::resolve_and_hash(
            ModelWorkload::ImageDit,
            InferenceProfile::Quality,
            SmArch::Sm89,
            QuantLane::Bf16,
            Some(AttentionBackend::Fp8Tcgen05),
        );
        assert!(invalid.is_err());
    }
}
