//! Unified, memory-safe warm GPU runner cache for `cozy-runtime` (`LoadedConstruction`).
//!
//! Keeps loaded Strassen GPU pipelines (DiT/UNet weights, companion VAEs, connectors, and
//! captured `StepGraph`s) resident across consecutive `Invoke` calls on the same construction
//! whenever every caching invariant matches exactly:
//! - GPU device ordinal & VRAM budget
//! - Primary checkpoint SHA-256 + companion checkpoint SHA-256s (VAE, text connector, audio VAE,
//!   PDD-8 overlay, FlashVSR, LTX connectors/upsampler/vocoder, etc.)
//! - Active adapter / LoRA stack (slot/adapter name, identity digest/fingerprint, kind, and
//!   canonicalized IEEE-754 strength bits)
//! - Active [`QuantPolicy`] (preference + layer overrides)
//! - Model-specific execution flags (`turbo`, trunk, geometry, variant, etc.)
//!
//! Any mismatch evicts and drops the previous runner *before* allocating the replacement so two
//! multi-GiB GPU pipelines are never co-resident during a cache miss. Unloading a construction
//! (`Command::Release`), demoting residency to host RAM (`Command::Map(Level::Ram)`), or dropping
//! `LoadedConstruction` clears the slot deterministically with zero `unsafe` code.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

pub use tensorfs::store::component_weights_fingerprint;

static NEXT_WARM_USE_SEQ: AtomicU64 = AtomicU64::new(1);
static NEXT_WARM_LEASE_ID: AtomicU64 = AtomicU64::new(1);

fn next_warm_use_seq() -> u64 {
    NEXT_WARM_USE_SEQ.fetch_add(1, Ordering::Relaxed)
}

fn next_warm_lease_id() -> u64 {
    NEXT_WARM_LEASE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Outcome of [`WarmRunnerCache::demote_to_ram_or_evict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmDemoteOutcome {
    /// Slot was empty (nothing resident to demote or evict).
    Empty,
    /// Runner is actively leased by an in-flight run on `device` and was left untouched on GPU.
    Leased(i32),
    /// Runner supports host-RAM demotion (VMM-backed): GPU ephemera & VMM weight pages were
    /// released and residency transitioned to [`WarmResidency::HostRam`] on `device`.
    DemotedToHostRam(i32),
    /// Runner holds non-VMM GPU weights that cannot be demoted to host RAM: the runner was
    /// dropped outside the lock to genuinely free 100% of its GPU allocations on `device`.
    EvictedToCold(i32),
}

impl WarmDemoteOutcome {
    pub fn device(self) -> Option<i32> {
        match self {
            Self::Empty => None,
            Self::Leased(dev) | Self::DemotedToHostRam(dev) | Self::EvictedToCold(dev) => Some(dev),
        }
    }

    pub fn is_changed(self) -> bool {
        matches!(self, Self::DemotedToHostRam(_) | Self::EvictedToCold(_))
    }
}

/// Lifecycle, metadata, and cleanup hooks for values stored inside [`WarmRunnerCache`] when
/// checked out through an RAII [`WarmLease`] / [`TypedWarmLease`] (`cr-358`, `#4710`).
///
/// On CUDA, warm runners bind their owning [`strassen::engine::Engine`]'s primary CUDA context onto
/// the calling thread (`Engine::bind_current_thread_context`) in [`Self::on_checkout`] so
/// multi-lane worker threads never enter driver, cuDNN, cuBLASLt, or `varena` calls with a null or
/// stale thread context.
pub trait WarmCacheValue {
    /// Lifecycle hook invoked whenever a cached runner is checked out from [`WarmRunnerCache`].
    fn on_checkout(&self) {}

    /// Return every `strassen::engine::Engine` owned by this runner so a `Leased` slot remains
    /// visible to `vram_authority` and sibling lanes while checked out.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn warm_engines(&self) -> Vec<Arc<strassen::engine::Engine>> {
        Vec::new()
    }

    /// Release ephemeral GPU scratch buffers without dropping weights (called on recoverable
    /// varena OOM before returning the runner to the warm cache).
    fn release_ephemera(&mut self) {}
}

impl WarmCacheValue for () {}

/// Returns `true` when `err` is a sticky CUDA/NCCL device fault that poisons the device context
/// and requires dropping the warm runner (`cr-358`).
pub fn is_sticky_device_fault_error(err: &strassen::Error) -> bool {
    if err.is_device_fault() {
        return true;
    }
    let msg = err.to_string();
    executor_api::is_sticky_cuda_fault(&msg) || msg.to_ascii_lowercase().contains("nccl") && msg.to_ascii_lowercase().contains("fault")
}

/// Residency tier of a cached warm runner inside [`WarmRunnerCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmResidency {
    /// Runner is mapped on GPU (weight regions and captured graphs live in VRAM / paging).
    Gpu,
    /// Runner has been demoted to host RAM via `Command::Map(Level::Ram)`: all idle GPU physical
    /// pages were reclaimed through `varena::reclaim_idle`, while pre-packed host-RAM weight
    /// buffers (`CheckpointRegionSource`) and stable-VA `StepGraph`s remain resident in host RAM
    /// for fast PCIe H2D reload on the next `Invoke` or `Map(Level::Gpu)`.
    HostRam,
}

use strassen::adapter::QuantPolicy;
use crate::dispatch::ModelFamily;

/// Canonicalize an `f32` strength/weight into deterministic IEEE-754 bits:
/// - `-0.0` and `+0.0` map to identical bits (`0.0_f32.to_bits()`)
/// - All NaN payloads collapse to canonical `f32::NAN.to_bits()`
#[inline]
pub fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Deterministic fingerprint for a local adapter/overlay file on disk (`canonical_path|len|mtime_ns`)
/// so replacing a local `.safetensors` file in-place invalidates the warm cache.
pub fn local_file_fingerprint(path: &Path) -> String {
    let display = fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string();
    match fs::metadata(path) {
        Ok(meta) => {
            let len = meta.len();
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            format!("file:{display}|len={len}|mtime={mtime_ns}")
        }
        Err(_) => format!("file:{display}|missing"),
    }
}

/// Canonicalize an `f64` scalar into deterministic IEEE-754 bits (`-0.0` == `+0.0`, NaNs collapsed).
#[inline]
pub fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Compute a deterministic SHA-256 fingerprint over all structural and numerical scalar fields of
/// a [`strassen_components::vae::VaeConfig`] (`scaling_factor`, `shift_factor`, `batch_norm_eps`,
/// `norm_num_groups`, `norm_eps`, `patch_size`, channel widths, variant, and conv/BN flags) so
/// shared VAE cache entries never alias checkpoints with identical weights but differing configs.
pub fn vae_config_fingerprint(cfg: &strassen_components::vae::VaeConfig) -> String {
    let mut h = tensorfs::sha256::Sha256::new();
    h.update(b"cozy-vae-config-v1\0");
    let variant_tag: u8 = match cfg.variant {
        strassen_components::vae::VaeVariant::Sdxl => 1,
        strassen_components::vae::VaeVariant::Flux2 => 2,
    };
    h.update(&[variant_tag]);
    h.update(&cfg.in_channels.to_le_bytes());
    h.update(&cfg.latent_channels.to_le_bytes());
    h.update(&cfg.out_channels.to_le_bytes());
    h.update(&(cfg.block_out_channels.len() as u64).to_le_bytes());
    for &c in &cfg.block_out_channels {
        h.update(&c.to_le_bytes());
    }
    match &cfg.decoder_block_out_channels {
        Some(ch) => {
            h.update(&[1u8]);
            h.update(&(ch.len() as u64).to_le_bytes());
            for &c in ch {
                h.update(&c.to_le_bytes());
            }
        }
        None => h.update(&[0u8]),
    }
    h.update(&(cfg.layers_per_block as u64).to_le_bytes());
    h.update(&(cfg.norm_num_groups as u64).to_le_bytes());
    h.update(&canonical_f32_bits(cfg.norm_eps).to_le_bytes());
    h.update(&canonical_f64_bits(cfg.scaling_factor).to_le_bytes());
    h.update(&canonical_f64_bits(cfg.shift_factor).to_le_bytes());
    h.update(&[
        u8::from(cfg.has_quant_conv),
        u8::from(cfg.has_post_quant_conv),
        u8::from(cfg.has_batch_norm),
    ]);
    h.update(&canonical_f32_bits(cfg.batch_norm_eps).to_le_bytes());
    h.update(&(cfg.patch_size as u64).to_le_bytes());
    tensorfs::sha256::hex(&h.finish())
}

/// Resolve a deterministic weight-only identity for `component` in `checkpoint` via
/// [`component_weights_fingerprint`], falling back to `checkpoint.id().sha256` if the named
/// component is absent or has no weight tensors.
pub fn component_weights_fingerprint_or_sha(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
) -> String {
    component_weights_fingerprint(checkpoint, component)
        .unwrap_or_else(|_| checkpoint.id().sha256.clone())
}

/// Key identifying a resident shared component (such as `Flux2Vae` across `flux-2`, `fibo-2`,
/// and `flux-3-klein`) by `(device, weights_fingerprint, config_fingerprint)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedVaeKey {
    pub device: i32,
    pub weights_fingerprint: String,
    pub config_fingerprint: String,
}

impl SharedVaeKey {
    pub fn new(
        device: i32,
        weights_fingerprint: impl Into<String>,
        config_fingerprint: impl Into<String>,
    ) -> Self {
        Self {
            device,
            weights_fingerprint: weights_fingerprint.into(),
            config_fingerprint: config_fingerprint.into(),
        }
    }

    /// Derive the exact `(device, weights_fingerprint, vae_config_fingerprint)` key for a
    /// checkpoint's `"vae"` component (falling back cleanly to the checkpoint SHA when the
    /// component or config cannot be parsed).
    pub fn from_flux2_vae_checkpoint(
        device: i32,
        checkpoint: &tensorfs::store::Checkpoint,
    ) -> Self {
        let weights_fp = component_weights_fingerprint_or_sha(checkpoint, "vae");
        let config_fp = checkpoint
            .component("vae")
            .ok()
            .and_then(|comp| strassen_components::vae::VaeConfig::from_component(comp).ok())
            .map(|cfg| vae_config_fingerprint(&cfg))
            .unwrap_or_else(|| checkpoint.id().sha256.clone());
        Self::new(device, weights_fp, config_fp)
    }

    /// Combined `weights_fingerprint:config_fingerprint` tag for [`WarmRunnerKey::vae_sha256`].
    pub fn warm_key_tag(&self) -> String {
        format!("{}:{}", self.weights_fingerprint, self.config_fingerprint)
    }
}

/// Thread-safe, zero-`unsafe` shared component cache keyed by [`SharedVaeKey`]
/// (`(device, component_weights_fingerprint)`).
///
/// Initialization closures run *outside* the mutex lock so multi-hundred-MiB GPU uploads never
/// hold the cache lock, and [`Self::clear`] drops cached entries outside the lock before
/// returning distinct GPU device ordinals for `varena::reclaim_idle`.
pub struct SharedComponentCache<V> {
    inner: Arc<Mutex<HashMap<SharedVaeKey, V>>>,
}

impl<V> Clone for SharedComponentCache<V> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<V> Default for SharedComponentCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> SharedComponentCache<V> {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, key: &SharedVaeKey) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(key)
    }

    pub fn get(&self, key: &SharedVaeKey) -> Option<V>
    where
        V: Clone,
    {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    /// Fetch the cached entry for `key`, or build it via `init()` outside the lock and insert it.
    /// Returns `(value, cache_hit)`.
    pub fn get_or_try_insert_with<E>(
        &self,
        key: SharedVaeKey,
        init: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<(V, bool), E>
    where
        V: Clone,
    {
        if let Some(existing) = self.get(&key) {
            return Ok((existing, true));
        }
        let built = init()?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(&key) {
            return Ok((existing.clone(), true));
        }
        guard.insert(key, built.clone());
        Ok((built, false))
    }

    /// Run `f` on every currently cached entry (e.g. to release non-`varena` GPU scratch slabs
    /// during `Map(Level::Ram)`), returning the distinct GPU device ordinals visited.
    pub fn visit_all(&self, mut f: impl FnMut(&V)) -> Vec<i32> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut devices = Vec::new();
        for (k, v) in guard.iter() {
            f(v);
            if !devices.contains(&k.device) {
                devices.push(k.device);
            }
        }
        devices
    }

    /// Count cached entries resident on a specific GPU device ordinal.
    pub fn count_on_device(&self, device: i32) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .filter(|k| k.device == device)
            .count()
    }

    /// Run `f` on every cached entry belonging strictly to `device` (leaving other GPUs untouched).
    pub fn visit_device(&self, device: i32, mut f: impl FnMut(&V)) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0usize;
        for (k, v) in guard.iter() {
            if k.device == device {
                f(v);
                count += 1;
            }
        }
        count
    }

    /// Pop and return ONLY cached entries belonging to `device` under the mutex lock, releasing
    /// the lock before the caller runs any GPU/CUDA sync, `varena` reclaim, or drop work.
    pub fn take_device(&self, device: i32) -> Vec<V> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<SharedVaeKey> = guard
            .keys()
            .filter(|k| k.device == device)
            .cloned()
            .collect();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(v) = guard.remove(&k) {
                out.push(v);
            }
        }
        out
    }

    /// Evict and drop ONLY cached entries belonging to `device` outside the mutex lock, leaving
    /// entries on all other physical GPUs untouched. Returns the number of entries evicted.
    pub fn clear_device(&self, device: i32) -> usize {
        let evicted = self.take_device(device);
        let count = evicted.len();
        drop(evicted);
        count
    }

    /// Evict and drop all cached entries outside the mutex lock, returning distinct GPU device
    /// ordinals that held entries.
    pub fn clear(&self) -> Vec<i32> {
        let evicted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        let mut devices = Vec::new();
        for k in evicted.keys() {
            if !devices.contains(&k.device) {
                devices.push(k.device);
            }
        }
        drop(evicted);
        devices
    }
}

/// Resident shared `Flux2Vae` entry paired with its owning `Engine` (shared across `flux-2`,
/// `fibo-2`, and `flux-3-klein` when their `"vae"` weight-tensor fingerprints match).
///
/// Field declaration order is safety-critical: `vae` drops BEFORE `engine`.
#[cfg(any(feature = "cuda", feature = "metal"))]
#[derive(Clone)]
pub(crate) struct SharedFlux2VaeEntry {
    pub(crate) vae: std::sync::Arc<flux_2::Flux2Vae>,
    pub(crate) engine: std::sync::Arc<strassen::engine::Engine>,
}

/// Process-wide shared `Flux2Vae` cache keyed by `(device, vae_weights_fingerprint)`.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) type SharedFlux2VaeCache = SharedComponentCache<SharedFlux2VaeEntry>;

/// Canonical fingerprint of one active adapter / LoRA entry (used to track hot-swapped runtime
/// `LoraSet` state on immutable-base warm runners, and in [`WarmRunnerKey::baked_adapters`] ONLY
/// for runners that mutate base weights at construction time).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WarmAdapterKey {
    pub name: String,
    /// SHA-256 digest (for TensorFS checkpoints), `local_file_fingerprint`, or `model_ref`.
    pub identity: String,
    /// Adapter kind discriminator (e.g. `"lora"`, `"fun_acc_pdd"`, `"pdd8_overlay"`, `"plate_lora"`).
    pub kind: String,
    /// Canonical IEEE-754 bit pattern of `strength` via [`canonical_f32_bits`].
    pub strength_bits: u32,
}

impl WarmAdapterKey {
    pub fn new(
        name: impl Into<String>,
        identity: impl Into<String>,
        kind: impl Into<String>,
        strength: f32,
    ) -> Self {
        Self {
            name: name.into(),
            identity: identity.into(),
            kind: kind.into(),
            strength_bits: canonical_f32_bits(strength),
        }
    }
}

/// Exact cache key governing reuse of a warm GPU runner on `LoadedConstruction`.
///
/// Owner decision (2026-12-10, #4296): runtime-applied LoRAs (`LoraSet`) are intentionally
/// **excluded** from `WarmRunnerKey` for all immutable-base pipelines (`flux-2`, `fibo-2`,
/// `krea-2`, `flux-3-klein`, `qwen-image-2`, `moss-image`, `minimax-h3`, `minimax-h3-image`,
/// `p-h3-image`, `ltx-2.5`, `anima`, etc.) so toggling/swapping LoRAs or changing strengths
/// hits the resident base runner in VRAM and swaps ONLY `Arc<LoraSet>` (`<50 ms`).
///
/// [`Self::baked_adapters`] is reserved strictly for pipelines whose base weights are mutated
/// in-place at construction time (e.g. non-reversible construction-time DoRA/LoKr bakes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmRunnerKey {
    pub family: ModelFamily,
    pub device: i32,
    pub vram_budget_bytes: u64,
    pub primary_sha256: String,
    pub vae_sha256: String,
    pub companion_digests: Vec<(String, String)>,
    pub baked_adapters: Vec<WarmAdapterKey>,
    pub quant_policy: QuantPolicy,
    pub extra_flags: Vec<(String, String)>,
}

impl WarmRunnerKey {
    pub fn new(
        family: ModelFamily,
        device: i32,
        vram_budget_bytes: u64,
        primary_sha256: impl Into<String>,
        vae_sha256: impl Into<String>,
        quant_policy: QuantPolicy,
    ) -> Self {
        Self {
            family,
            device,
            vram_budget_bytes,
            primary_sha256: primary_sha256.into(),
            vae_sha256: vae_sha256.into(),
            companion_digests: Vec::new(),
            baked_adapters: Vec::new(),
            quant_policy,
            extra_flags: Vec::new(),
        }
    }

    /// Record a companion checkpoint / component identity (kept sorted by label for determinism).
    pub fn with_companion(mut self, label: impl Into<String>, digest: impl Into<String>) -> Self {
        self.companion_digests.push((label.into(), digest.into()));
        self.companion_digests.sort();
        self
    }

    /// Append a construction-time **baked** adapter entry in application order.
    ///
    /// Immutable-base pipelines that apply LoRAs via runtime `LoraSet` MUST NOT call this so
    /// LoRA swaps hit the resident base runner instead of triggering a 10–30 GB weight reload.
    pub fn with_baked_adapter(mut self, adapter: WarmAdapterKey) -> Self {
        self.baked_adapters.push(adapter);
        self
    }

    /// Append multiple construction-time **baked** adapter entries in application order.
    pub fn with_baked_adapters(
        mut self,
        adapters: impl IntoIterator<Item = WarmAdapterKey>,
    ) -> Self {
        self.baked_adapters.extend(adapters);
        self
    }

    /// Record a model-specific execution flag (kept sorted by key for determinism).
    pub fn with_flag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_flags.push((key.into(), value.into()));
        self.extra_flags.sort();
        self
    }
}

/// Entry stored inside [`WarmRunnerCache`].
pub struct WarmCacheEntry<T> {
    pub key: WarmRunnerKey,
    pub value: T,
    pub residency: WarmResidency,
    pub last_used_seq: u64,
}

/// Metadata retained inside [`WarmSlot::Leased`] while a runner is actively checked out by a run
/// so `vram_authority` and sibling lanes never observe the construction as `Cold` (`cr-358`).
struct LeasedSlotMeta {
    lease_id: u64,
    key: WarmRunnerKey,
    last_used_seq: u64,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    engines: Vec<Arc<strassen::engine::Engine>>,
}

/// Explicit state machine of one [`WarmRunnerCache`] slot (`cr-358`):
/// `Empty | Warm(Runner) | Leased { device, engines }`.
enum WarmSlot<T> {
    Empty,
    Warm(WarmCacheEntry<T>),
    Leased(LeasedSlotMeta),
}

/// Thread-safe, zero-`unsafe` warm runner cache slot guarded by `Mutex<WarmSlot<T>>`.
///
/// Dropping a stale or cleared runner always happens *outside* the mutex lock, and
/// [`Self::take_matching_or_evict`] / [`Self::checkout_matching_or_evict`] drop any mismatched
/// runner *before* returning `None` so rebuild paths never hold two multi-GiB GPU pipelines
/// resident at the same time.
pub struct WarmRunnerCache<T> {
    inner: Mutex<WarmSlot<T>>,
}

impl<T> Default for WarmRunnerCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> WarmRunnerCache<T> {
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(WarmSlot::Empty),
        }
    }

    /// Returns `true` when a warm runner is currently cached OR actively leased by an in-flight run.
    pub fn is_occupied(&self) -> bool {
        !matches!(
            *self.inner.lock().unwrap_or_else(|e| e.into_inner()),
            WarmSlot::Empty
        )
    }

    /// Returns `true` when a runner is currently checked out under an active [`WarmLease`].
    pub fn is_leased(&self) -> bool {
        matches!(
            *self.inner.lock().unwrap_or_else(|e| e.into_inner()),
            WarmSlot::Leased(_)
        )
    }

    /// Returns the current [`WarmResidency`] tier if a runner is cached or actively leased on GPU.
    ///
    /// An actively `Leased` slot ALWAYS reports `Some(WarmResidency::Gpu)` so `vram_authority` and
    /// sibling lanes never observe an executing model as `Cold` (`cr-358`).
    pub fn residency(&self) -> Option<WarmResidency> {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Empty => None,
            WarmSlot::Warm(entry) => Some(entry.residency),
            WarmSlot::Leased(_) => Some(WarmResidency::Gpu),
        }
    }

    /// Returns the monotonic last-use sequence number for LRU host-RAM eviction, if occupied.
    pub fn last_used_seq(&self) -> Option<u64> {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Empty => None,
            WarmSlot::Warm(entry) => Some(entry.last_used_seq),
            WarmSlot::Leased(meta) => Some(meta.last_used_seq),
        }
    }

    /// Inspect the idle cached runner under the slot lock without removing it.
    pub fn with_runner<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            WarmSlot::Warm(entry) => Some(f(&entry.value)),
            WarmSlot::Empty | WarmSlot::Leased(_) => None,
        }
    }

    /// Return all `Engine` instances owned by this slot whether idle (`Warm`) or active (`Leased`).
    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub fn resident_engines(&self) -> Vec<Arc<strassen::engine::Engine>>
    where
        T: WarmCacheValue,
    {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            WarmSlot::Empty => Vec::new(),
            WarmSlot::Warm(entry) => entry.value.warm_engines(),
            WarmSlot::Leased(meta) => meta.engines.clone(),
        }
    }

    /// Demote the cached runner from GPU residency to host-RAM residency (`WarmResidency::HostRam`)
    /// WITHOUT dropping the underlying runner (preserving pre-packed `CheckpointRegionSource` host
    /// buffers and stable-VA `StepGraph`s). Returns the runner's GPU device ordinal so the caller
    /// can reclaim 100% of its idle GPU physical pages via `varena::reclaim_idle`.
    pub fn demote_to_ram(&self) -> Option<i32> {
        self.demote_to_ram_with(|_| {})
    }

    /// Same as [`Self::demote_to_ram`], running `on_demote` on the cached runner (e.g. to release
    /// non-`varena` GPU step scratch tensors) before transitioning residency to `HostRam`.
    pub fn demote_to_ram_with(&self, on_demote: impl FnOnce(&mut T)) -> Option<i32> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let WarmSlot::Warm(entry) = &mut *guard else {
            return None;
        };
        on_demote(&mut entry.value);
        entry.residency = WarmResidency::HostRam;
        entry.last_used_seq = next_warm_use_seq();
        Some(entry.key.device)
    }

    /// Demote a host-RAM-capable runner (`can_demote(&val) == true`) to [`WarmResidency::HostRam`]
    /// after calling `on_demote(&mut val)`, OR evict and drop a non-VMM runner
    /// (`can_demote(&val) == false`) completely outside the mutex lock so non-VMM GPU weights are
    /// never stranded as un-evictable `HostRam` zombies.
    ///
    /// If the slot is currently `Leased` by an active run, leaves it untouched and returns
    /// [`WarmDemoteOutcome::Leased`].
    pub fn demote_to_ram_or_evict(
        &self,
        can_demote: impl FnOnce(&T) -> bool,
        on_demote: impl FnOnce(&mut T),
    ) -> WarmDemoteOutcome {
        let evicted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *guard {
                WarmSlot::Empty => return WarmDemoteOutcome::Empty,
                WarmSlot::Leased(meta) => return WarmDemoteOutcome::Leased(meta.key.device),
                WarmSlot::Warm(entry) => {
                    if can_demote(&entry.value) {
                        on_demote(&mut entry.value);
                        entry.residency = WarmResidency::HostRam;
                        entry.last_used_seq = next_warm_use_seq();
                        return WarmDemoteOutcome::DemotedToHostRam(entry.key.device);
                    }
                    match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                        WarmSlot::Warm(entry) => Some(entry),
                        _ => None,
                    }
                }
            }
        };
        let device = evicted.as_ref().map(|entry| entry.key.device);
        drop(evicted);
        match device {
            Some(dev) => WarmDemoteOutcome::EvictedToCold(dev),
            None => WarmDemoteOutcome::Empty,
        }
    }

    /// Promote a host-RAM resident runner back to [`WarmResidency::Gpu`] without rebuilding it.
    pub fn promote_to_gpu(&self) -> Option<i32> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *guard {
            WarmSlot::Empty => None,
            WarmSlot::Leased(meta) => Some(meta.key.device),
            WarmSlot::Warm(entry) => {
                entry.residency = WarmResidency::Gpu;
                entry.last_used_seq = next_warm_use_seq();
                Some(entry.key.device)
            }
        }
    }

    /// Returns a clone of the cached or leased [`WarmRunnerKey`], if occupied.
    pub fn cached_key(&self) -> Option<WarmRunnerKey> {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Empty => None,
            WarmSlot::Warm(entry) => Some(entry.key.clone()),
            WarmSlot::Leased(meta) => Some(meta.key.clone()),
        }
    }

    /// Evicts and drops the cached runner immediately (outside the lock).
    /// Returns the evicted entry's GPU device ordinal if a runner was present.
    pub fn clear(&self) -> Option<i32> {
        let (evicted, leased_dev) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                WarmSlot::Empty => (None, None),
                WarmSlot::Warm(entry) => (Some(entry), None),
                WarmSlot::Leased(meta) => (None, Some(meta.key.device)),
            }
        };
        let device = evicted.as_ref().map(|entry| entry.key.device).or(leased_dev);
        drop(evicted);
        device
    }

    /// Takes the cached runner if its key equals `key`.
    ///
    /// If a runner is cached under a *different* key, it is evicted and dropped outside the lock
    /// before returning `(None, Some(evicted_device))` so callers can reclaim CUDA driver room
    /// prior to constructing the replacement runner.
    pub fn take_matching_or_evict(&self, key: &WarmRunnerKey) -> (Option<T>, Option<i32>)
    where
        T: WarmCacheValue,
    {
        let (matched, stale) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                WarmSlot::Warm(entry) if &entry.key == key => {
                    match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                        WarmSlot::Warm(e) => (Some(e.value), None),
                        _ => (None, None),
                    }
                }
                WarmSlot::Warm(_) => match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                    WarmSlot::Warm(e) => (None, Some(e)),
                    _ => (None, None),
                },
                WarmSlot::Empty | WarmSlot::Leased(_) => (None, None),
            }
        };
        let evicted_device = stale.as_ref().map(|entry| entry.key.device);
        drop(stale);
        if let Some(ref runner) = matched {
            runner.on_checkout();
        }
        (matched, evicted_device)
    }

    /// Atomically check out a matching cached runner into an RAII [`WarmLease`] (transitioning the
    /// slot from `Warm` -> `Leased` without ever exposing `Empty`/`Cold`), OR evict and drop any
    /// mismatched runner outside the lock and return `(None, evicted_device)`.
    pub fn checkout_matching_or_evict(
        &self,
        key: &WarmRunnerKey,
    ) -> (Option<WarmLease<'_, T>>, Option<i32>)
    where
        T: WarmCacheValue,
    {
        let (matched, stale) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                WarmSlot::Warm(entry) if &entry.key == key => {
                    let lease_id = next_warm_lease_id();
                    let seq = next_warm_use_seq();
                    #[cfg(any(feature = "cuda", feature = "metal"))]
                    let engines = entry.value.warm_engines();
                    let meta = LeasedSlotMeta {
                        lease_id,
                        key: entry.key.clone(),
                        last_used_seq: seq,
                        #[cfg(any(feature = "cuda", feature = "metal"))]
                        engines,
                    };
                    match std::mem::replace(&mut *guard, WarmSlot::Leased(meta)) {
                        WarmSlot::Warm(e) => (
                            Some(WarmLease {
                                cache: self,
                                key: e.key,
                                lease_id,
                                value: Some(e.value),
                                discard: false,
                            }),
                            None,
                        ),
                        _ => (None, None),
                    }
                }
                WarmSlot::Warm(_) => match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                    WarmSlot::Warm(e) => (None, Some(e)),
                    _ => (None, None),
                },
                WarmSlot::Empty | WarmSlot::Leased(_) => (None, None),
            }
        };
        let evicted_device = stale.as_ref().map(|entry| entry.key.device);
        drop(stale);
        if let Some(ref lease) = matched
            && let Some(ref runner) = lease.value
        {
            runner.on_checkout();
        }
        (matched, evicted_device)
    }

    /// Enter [`WarmSlot::Leased`] for a freshly constructed runner and return an RAII
    /// [`WarmLease`] that returns the runner to [`WarmSlot::Warm`] on drop (`cr-358`).
    pub fn lease(&self, key: WarmRunnerKey, value: T) -> WarmLease<'_, T>
    where
        T: WarmCacheValue,
    {
        let lease_id = next_warm_lease_id();
        let seq = next_warm_use_seq();
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let engines = value.warm_engines();
        let meta = LeasedSlotMeta {
            lease_id,
            key: key.clone(),
            last_used_seq: seq,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            engines,
        };
        let previous = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, WarmSlot::Leased(meta))
        };
        if let WarmSlot::Warm(entry) = previous {
            drop(entry);
        }
        WarmLease {
            cache: self,
            key,
            lease_id,
            value: Some(value),
            discard: false,
        }
    }

    /// Checkout a matching typed runner `U` from this cache into a [`TypedWarmLease`] (keeping
    /// the slot `Leased` across any post-checkout LoRA swap or execution), OR evict any stale
    /// runner, call `on_evict(dev)`, build a fresh `U` via `build()`, and lease it immediately.
    pub fn acquire_typed_lease<U, E>(
        &self,
        key: WarmRunnerKey,
        mut extract: impl FnMut(T) -> std::result::Result<U, T>,
        wrap: fn(U) -> T,
        mut on_evict: impl FnMut(i32),
        build: impl FnOnce() -> std::result::Result<U, E>,
    ) -> std::result::Result<TypedWarmLease<'_, T, U>, E>
    where
        T: WarmCacheValue,
    {
        let (cached, evicted_dev) = self.checkout_matching_or_evict(&key);
        if let Some(dev) = evicted_dev {
            on_evict(dev);
        }
        if let Some(mut lease) = cached {
            let raw = lease.value.take().expect("fresh WarmLease holds runner");
            match extract(raw) {
                Ok(typed) => {
                    let typed_lease = TypedWarmLease {
                        cache: self,
                        key: lease.key.clone(),
                        lease_id: lease.lease_id,
                        value: Some(typed),
                        wrap,
                        discard: false,
                        release_ephemera_on_return: false,
                    };
                    // Transfer lease ownership without triggering `WarmLease::drop` slot clear.
                    std::mem::forget(lease);
                    return Ok(typed_lease);
                }
                Err(wrong_variant) => {
                    // Wrong runner variant for this key: discard and drop outside lock.
                    let dev = lease.key.device;
                    lease.discard();
                    drop(lease);
                    drop(wrong_variant);
                    on_evict(dev);
                }
            }
        }
        let fresh = build()?;
        let wrapped = wrap(fresh);
        let mut lease = self.lease(key, wrapped);
        let raw = lease.value.take().expect("fresh WarmLease holds runner");
        let typed = match extract(raw) {
            Ok(u) => u,
            Err(_) => unreachable!("wrap(fresh) must match extract"),
        };
        let typed_lease = TypedWarmLease {
            cache: self,
            key: lease.key.clone(),
            lease_id: lease.lease_id,
            value: Some(typed),
            wrap,
            discard: false,
            release_ephemera_on_return: false,
        };
        std::mem::forget(lease);
        Ok(typed_lease)
    }

    /// Return a leased runner to `WarmSlot::Warm` if `lease_id` is still active; otherwise drop
    /// it outside the lock.
    fn release_lease(&self, lease_id: u64, key: WarmRunnerKey, value: Option<T>) {
        let drop_outside = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let still_ours = matches!(&*guard, WarmSlot::Leased(meta) if meta.lease_id == lease_id);
            if still_ours {
                match value {
                    Some(v) => {
                        *guard = WarmSlot::Warm(WarmCacheEntry {
                            key,
                            value: v,
                            residency: WarmResidency::Gpu,
                            last_used_seq: next_warm_use_seq(),
                        });
                        None
                    }
                    None => {
                        *guard = WarmSlot::Empty;
                        None
                    }
                }
            } else {
                // Slot was cleared/replaced while leased: drop returned runner outside lock.
                value
            }
        };
        drop(drop_outside);
    }

    /// Stores a warm runner under `key` at [`WarmResidency::Gpu`], dropping any previous entry
    /// outside the lock.
    pub fn insert(&self, key: WarmRunnerKey, value: T) {
        let previous = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(
                &mut *guard,
                WarmSlot::Warm(WarmCacheEntry {
                    key,
                    value,
                    residency: WarmResidency::Gpu,
                    last_used_seq: next_warm_use_seq(),
                }),
            )
        };
        if let WarmSlot::Warm(entry) = previous {
            drop(entry);
        }
    }
}

/// RAII lease holding a warm runner checked out of [`WarmRunnerCache`] (`cr-358`).
///
/// On drop:
/// - Returns the runner to `WarmSlot::Warm` on `Ok`, `Cancel`, request errors, and varena OOM.
/// - Drops the runner and clears the slot to `Empty` ONLY when [`Self::discard`] was called (on a
///   typed sticky CUDA/NCCL device fault) or when unwinding from a panic (`std::thread::panicking()`).
pub struct WarmLease<'a, T: WarmCacheValue> {
    cache: &'a WarmRunnerCache<T>,
    key: WarmRunnerKey,
    lease_id: u64,
    value: Option<T>,
    discard: bool,
}

impl<T: WarmCacheValue> WarmLease<'_, T> {
    /// Mark this runner poisoned/faulted so dropping the lease drops the runner instead of
    /// returning it to the warm cache.
    #[inline]
    pub fn discard(&mut self) {
        self.discard = true;
    }

    /// Apply the host error retention policy to a `strassen::Error`:
    /// - Typed sticky CUDA/NCCL device fault -> [`Self::discard`]
    /// - Recoverable varena OOM -> release ephemeral scratch buffers and keep runner warm
    /// - Cancel / request error / LLM error / fetch error -> keep runner warm
    pub fn inspect_error(&mut self, err: &strassen::Error) {
        if is_sticky_device_fault_error(err) {
            self.discard = true;
        } else if err.is_oom()
            && let Some(val) = self.value.as_mut()
        {
            val.release_ephemera();
        }
    }

    /// Apply the host error retention policy to a `strassen::Result<R>`.
    #[inline]
    pub fn finish_result<R>(&mut self, res: &strassen::Result<R>) {
        if let Err(err) = res {
            self.inspect_error(err);
        }
    }
}

impl<T: WarmCacheValue> std::ops::Deref for WarmLease<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value.as_ref().expect("WarmLease value present")
    }
}

impl<T: WarmCacheValue> std::ops::DerefMut for WarmLease<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value.as_mut().expect("WarmLease value present")
    }
}

impl<T: WarmCacheValue> Drop for WarmLease<'_, T> {
    fn drop(&mut self) {
        let val = self.value.take();
        if self.discard || std::thread::panicking() {
            self.cache.release_lease(self.lease_id, self.key.clone(), None);
            drop(val);
        } else {
            self.cache.release_lease(self.lease_id, self.key.clone(), val);
        }
    }
}

/// Typed RAII lease unwrapping a concrete runner `U` out of `WarmRunnerCache<T>` (e.g.
/// `WarmFlux3KleinRunner` out of `ConstructionWarmCache`) and wrapping it back on drop (`cr-358`).
pub struct TypedWarmLease<'a, T: WarmCacheValue, U> {
    cache: &'a WarmRunnerCache<T>,
    key: WarmRunnerKey,
    lease_id: u64,
    value: Option<U>,
    wrap: fn(U) -> T,
    discard: bool,
    release_ephemera_on_return: bool,
}

impl<T: WarmCacheValue, U> TypedWarmLease<'_, T, U> {
    /// Mark this runner poisoned/faulted so dropping the lease drops the runner instead of
    /// returning it to the warm cache.
    #[inline]
    pub fn discard(&mut self) {
        self.discard = true;
    }

    /// Apply the host error retention policy to a `strassen::Error`:
    /// - Sticky CUDA/NCCL device fault -> drop runner
    /// - Recoverable varena OOM -> release ephemeral scratch buffers and keep runner warm
    /// - Cancel / request error / LLM error / fetch error -> keep runner warm
    pub fn inspect_error(&mut self, err: &strassen::Error) {
        if is_sticky_device_fault_error(err) {
            self.discard = true;
        } else if err.is_oom() {
            self.release_ephemera_on_return = true;
        }
    }

    /// Apply the host error retention policy to a `strassen::Result<R>`.
    #[inline]
    pub fn finish_result<R>(&mut self, res: &strassen::Result<R>) {
        if let Err(err) = res {
            self.inspect_error(err);
        }
    }
}

impl<T: WarmCacheValue, U> std::ops::Deref for TypedWarmLease<'_, T, U> {
    type Target = U;

    fn deref(&self) -> &Self::Target {
        self.value.as_ref().expect("TypedWarmLease value present")
    }
}

impl<T: WarmCacheValue, U> std::ops::DerefMut for TypedWarmLease<'_, T, U> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value.as_mut().expect("TypedWarmLease value present")
    }
}

impl<T: WarmCacheValue, U> Drop for TypedWarmLease<'_, T, U> {
    fn drop(&mut self) {
        let val = self.value.take();
        if self.discard || std::thread::panicking() {
            self.cache.release_lease(self.lease_id, self.key.clone(), None);
            drop(val);
        } else if let Some(u) = val {
            let mut wrapped = (self.wrap)(u);
            if self.release_ephemera_on_return {
                wrapped.release_ephemera();
            }
            self.cache
                .release_lease(self.lease_id, self.key.clone(), Some(wrapped));
        }
    }
}

impl<T> Drop for WarmRunnerCache<T> {
    fn drop(&mut self) {
        if let Ok(slot) = self.inner.get_mut() {
            *slot = WarmSlot::Empty;
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
macro_rules! define_warm_runner {
    (
        $(
            $(#[$meta:meta])*
            $variant:ident($ty:ty)
        ),* $(,)?
    ) => {
        /// Unified resident GPU runner enum cached on `LoadedConstruction` under `--features cuda`
        /// or `--features metal`.
        pub(crate) enum WarmRunner {
            $(
                $(#[$meta])*
                $variant(Box<$ty>),
            )*
        }

        impl WarmRunner {
            /// Release non-`varena` GPU ephemeral activation caches, scratch slabs (`cuMemAlloc`),
            /// conv/LoRA scratch buffers, and captured `CUgraphExec`s across EVERY warm runner
            /// variant when demoting to host RAM, so `varena::reclaim_idle` returns ~100% of GPU
            /// VRAM while pre-packed weight regions (`CheckpointRegionSource`) remain resident in
            /// host RAM.
            pub(crate) fn release_gpu_ephemera(&mut self) {
                match self {
                    $(
                        $(#[$meta])*
                        Self::$variant(r) => r.release_gpu_ephemera(),
                    )*
                }
            }

            /// Return all `strassen::engine::Engine` instances owned by this warm runner so
            /// `GpuMemoryAuthority` can register their `VmmScratchPool`s and read live `varena`
            /// weight residency bytes.
            #[cfg_attr(
                not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
                allow(dead_code)
            )]
            pub(crate) fn engines(&self) -> Vec<Arc<strassen::engine::Engine>> {
                match self {
                    $(
                        $(#[$meta])*
                        Self::$variant(r) => r.engines(),
                    )*
                }
            }

            /// Bind this warm runner's owning CUDA primary context onto the calling thread
            /// (no-op on CPU/Metal).
            pub(crate) fn bind_current_thread_context(&self) {
                if let Some(engine) = self.engines().first() {
                    let _ = engine.bind_current_thread_context();
                }
            }
        }

        impl WarmCacheValue for WarmRunner {
            fn on_checkout(&self) {
                self.bind_current_thread_context();
            }

            fn warm_engines(&self) -> Vec<Arc<strassen::engine::Engine>> {
                self.engines()
            }

            fn release_ephemera(&mut self) {
                self.release_gpu_ephemera();
            }
        }
    };
}

#[cfg(any(feature = "cuda", feature = "metal"))]
define_warm_runner! {
    Flux2(crate::flux2_app::WarmFlux2Runner),
    Sdxl(crate::sdxl_app::WarmSdxlRunner),
    #[cfg(feature = "cuda")]
    PH3Image(crate::p_h3_image_app::WarmPH3ImageRunner),
    #[cfg(feature = "cuda")]
    QwenImage2(crate::qwen_image_2_app::WarmQwenImage2Runner),
    #[cfg(feature = "cuda")]
    Flux3Klein(crate::flux3_klein_app::WarmFlux3KleinRunner),
    #[cfg(feature = "cuda")]
    Krea2(crate::krea2_app::WarmKrea2Runner),
    #[cfg(feature = "cuda")]
    MossImage(crate::moss_image_app::WarmMossImageRunner),
    #[cfg(feature = "cuda")]
    Fibo2(crate::fibo2_app::WarmFibo2Runner),
    #[cfg(feature = "cuda")]
    Ideogram46(crate::ideogram_4_6_app::WarmIdeogram46Runner),
    #[cfg(feature = "cuda")]
    HyNomas(crate::hy_nomas_app::WarmHyNomasRunner),
    #[cfg(feature = "cuda")]
    MinimaxH3Image(crate::minimax_h3_image_app::WarmMinimaxH3ImageRunner),
    #[cfg(feature = "cuda")]
    MinimaxH3(crate::minimax_h3_app::WarmMinimaxH3Runner),
    #[cfg(feature = "cuda")]
    Ltx25(crate::ltx25_app::WarmLtx25Runner),
    #[cfg(feature = "cuda")]
    Kandinsky6(crate::kandinsky_6_app::WarmKandinsky6Runner),
    #[cfg(feature = "cuda")]
    RelayVsr(crate::relayvsr_app::WarmRelayVsrRunner),
    #[cfg(feature = "cuda")]
    BiRefNet(crate::birefnet_app::WarmBiRefNetRunner),
    #[cfg(feature = "cuda")]
    FaceIdentity(crate::face_identity_app::WarmFaceIdentityRunner),
    #[cfg(feature = "cuda")]
    UpscaleDat2(crate::upscale_dat2_app::WarmUpscaleDat2Runner),
    #[cfg(feature = "cuda")]
    Anima(crate::anima_app::WarmAnimaRunner),
    #[cfg(feature = "cuda")]
    HiDreamO1(crate::hidream_o1_app::WarmHiDreamO1Runner),
    #[cfg(feature = "cuda")]
    HunyuanImage3(crate::hunyuan_image_3_app::WarmHunyuanImage3Runner),
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl WarmRunner {
    /// Returns `true` when this warm runner's primary weights are VMM-backed and can be cleanly
    /// unmapped to host RAM (`Map(Level::Ram)`) leaving 0 resident GPU weight bytes.
    ///
    /// Non-VMM utility runners (`BiRefNet`, `FaceIdentity`, `UpscaleDat2`) or any runner with zero
    /// VMM engines return `false` so demotion drops the runner instead of stranding un-evictable
    /// non-VMM GPU allocations under `WarmResidency::HostRam`.
    pub(crate) fn supports_host_ram_demotion(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::BiRefNet(_) | Self::FaceIdentity(_) | Self::UpscaleDat2(_) => false,
            _ => {
                #[cfg(feature = "cuda")]
                {
                    self.engines().iter().any(|e| e.use_vmm_streaming())
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            }
        }
    }
}

/// Type alias for the warm runner cache slot carried on `LoadedConstruction`.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) type ConstructionWarmCache = WarmRunnerCache<WarmRunner>;

/// Type alias for the warm runner cache slot when built without `--features cuda` or `--features metal`
/// (preserves identical unload / `Map(Level::Ram)` / key-invalidation lifecycle on CPU builds).
#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub(crate) type ConstructionWarmCache = WarmRunnerCache<()>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use strassen::QuantLane;

    use super::*;

    struct DropTracker {
        id: usize,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl WarmCacheValue for DropTracker {}

    fn base_key() -> WarmRunnerKey {
        WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_baked_adapter(WarmAdapterKey::new(
            "dora_baked",
            "sha-adapter-a",
            "dora",
            1.0,
        ))
        .with_flag("variant", "base")
    }

    #[test]
    fn warm_runner_key_invalidates_on_every_invariant_change() {
        let k = base_key();
        assert_eq!(k, base_key());

        // 1. Device change invalidates.
        let mut diff_dev = k.clone();
        diff_dev.device = 1;
        assert_ne!(k, diff_dev);

        // 2. VRAM budget change invalidates.
        let mut diff_vram = k.clone();
        diff_vram.vram_budget_bytes = 16 * 1024 * 1024 * 1024;
        assert_ne!(k, diff_vram);

        // 3. Primary checkpoint SHA change invalidates.
        let mut diff_primary = k.clone();
        diff_primary.primary_sha256 = "sha-primary-b".into();
        assert_ne!(k, diff_primary);

        // 4. VAE SHA change invalidates.
        let mut diff_vae = k.clone();
        diff_vae.vae_sha256 = "sha-vae-b".into();
        assert_ne!(k, diff_vae);

        // 5. Execution flag change invalidates.
        let diff_flag = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_baked_adapter(WarmAdapterKey::new(
            "dora_baked",
            "sha-adapter-a",
            "dora",
            1.0,
        ))
        .with_flag("variant", "alt");
        assert_ne!(k, diff_flag);

        // 6. Baked adapter strength tweak invalidates.
        let diff_strength = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_baked_adapter(WarmAdapterKey::new(
            "dora_baked",
            "sha-adapter-a",
            "dora",
            0.75,
        ))
        .with_flag("variant", "base");
        assert_ne!(k, diff_strength);

        // 7. Baked adapter SHA change invalidates.
        let diff_adapter_sha = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_baked_adapter(WarmAdapterKey::new(
            "dora_baked",
            "sha-adapter-b",
            "dora",
            1.0,
        ))
        .with_flag("variant", "base");
        assert_ne!(k, diff_adapter_sha);

        // 8. QuantPolicy change (preference or layer override) invalidates.
        let mut diff_quant = k.clone();
        diff_quant.quant_policy = QuantPolicy::force_bf16();
        assert_ne!(k, diff_quant);

        let mut diff_layer_quant = k.clone();
        diff_layer_quant
            .quant_policy
            .layer_overrides
            .insert("transformer_blocks.0".into(), QuantLane::Int8ConvRot);
        assert_ne!(k, diff_layer_quant);

        // 9. Canonical signed zeros compare equal; non-zero strengths compare strictly.
        assert_eq!(canonical_f32_bits(-0.0), canonical_f32_bits(0.0));
        assert_ne!(canonical_f32_bits(0.5), canonical_f32_bits(0.5001));
    }

    #[test]
    fn warm_runner_cache_hits_evicts_before_rebuild_and_clears_on_drop() {
        let drops = Arc::new(AtomicUsize::new(0));
        let k1 = base_key();
        let mut k2 = k1.clone();
        k2.device = 1;

        {
            let cache: WarmRunnerCache<DropTracker> = WarmRunnerCache::new();
            assert!(!cache.is_occupied());

            cache.insert(
                k1.clone(),
                DropTracker {
                    id: 1,
                    drops: Arc::clone(&drops),
                },
            );
            assert!(cache.is_occupied());
            assert_eq!(cache.cached_key().as_ref(), Some(&k1));

            // Exact key match returns runner without dropping it.
            let (hit, evicted) = cache.take_matching_or_evict(&k1);
            assert!(evicted.is_none());
            let runner = hit.expect("exact key must hit");
            assert_eq!(runner.id, 1);
            assert_eq!(drops.load(Ordering::SeqCst), 0);

            // Restore runner, then query with mismatched key -> stale runner dropped immediately!
            cache.insert(k1.clone(), runner);
            let (miss, evicted_dev) = cache.take_matching_or_evict(&k2);
            assert!(miss.is_none());
            assert_eq!(evicted_dev, Some(0));
            assert!(!cache.is_occupied());
            assert_eq!(
                drops.load(Ordering::SeqCst),
                1,
                "stale runner must be dropped before rebuild"
            );

            // Insert replacement under k2, verify clear() drops it immediately.
            cache.insert(
                k2.clone(),
                DropTracker {
                    id: 2,
                    drops: Arc::clone(&drops),
                },
            );
            assert_eq!(cache.clear(), Some(1));
            assert!(!cache.is_occupied());
            assert_eq!(drops.load(Ordering::SeqCst), 2);

            // Insert again and verify Drop of WarmRunnerCache releases it.
            cache.insert(
                k2.clone(),
                DropTracker {
                    id: 3,
                    drops: Arc::clone(&drops),
                },
            );
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            3,
            "dropping WarmRunnerCache must drop resident runner"
        );
    }

    #[test]
    fn local_file_fingerprint_detects_content_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("adapter.safetensors");
        fs::write(&path, b"v1").unwrap();
        let fp1 = local_file_fingerprint(&path);
        fs::write(&path, b"version-2-longer").unwrap();
        let fp2 = local_file_fingerprint(&path);
        assert_ne!(fp1, fp2);
    }

    #[test]
    fn per_app_warm_keys_invalidate_on_turbo_lora_strength_adapter_sha_and_quant_changes() {
        use std::collections::BTreeMap;

        use minimax_h3::MinimaxH3Variant;
        use minimax_h3::plates::H3AdapterKind;
        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};
        use tensorfs::store::Store;

        use crate::anima_app::{AnimaLoraSource, anima_adapter_keys, build_anima_warm_key};
        use crate::birefnet_app::build_birefnet_warm_key;
        use crate::fibo2_app::{build_fibo2_warm_key, fibo2_adapter_keys};
        use crate::flux2_app::{Flux2LoraSlot, build_flux2_warm_key, flux2_adapter_keys};
        use crate::flux3_klein_app::build_flux3_klein_warm_key;
        use crate::krea2_app::build_krea2_warm_key;
        use crate::ltx25_app::build_ltx25_warm_key;
        use crate::minimax_h3_app::{
            H3LoraRequest, MinimaxH3Request, build_minimax_h3_warm_key, minimax_h3_adapter_keys,
        };
        use crate::minimax_h3_image_app::build_minimax_h3_image_warm_key;
        use crate::moss_image_app::build_moss_image_warm_key;
        use crate::p_h3_image_app::build_p_h3_image_warm_key;
        use crate::qwen_image_2_app::{
            QwenImage2AdapterKind, QwenImage2AdapterSlot, build_qwen_image_2_warm_key,
            qwen_image_2_adapter_keys,
        };
        use crate::relayvsr_app::build_relayvsr_warm_key;
        use crate::sdxl_app::build_sdxl_warm_key;
        use crate::upscale_dat2_app::build_upscale_dat2_warm_key;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let make_dummy_ck = |tag: &str| -> Arc<tensorfs::store::Checkpoint> {
            let obj = store.put_bytes(tag.as_bytes()).unwrap();
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", tag),
                config: Config::default(),
                tensors: vec![],
                assets: BTreeMap::new(),
                ..Default::default()
            };
            let hdr = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };
        let ck_a = make_dummy_ck("adapter-a");
        let ck_b = make_dummy_ck("adapter-b");

        // 1. FLUX.2: decoupled LoRAs, turbo, resolution, and `txt_tokens` hit the resident base
        //    WarmRunnerKey (0 base reload via `Flux2GpuRunner::ensure_geometry` & `set_loras`),
        //    while `flux2_adapter_keys` strictly tracks LoRA SHA changes for <50 ms hot-swap,
        //    and variant/quant/base SHA/VAE changes still invalidate WarmRunnerKey!
        let lora_a = vec![Flux2LoraSlot {
            slot_name: "turbo_lora".into(),
            checkpoint: Arc::clone(&ck_a),
            sha256: ck_a.id().sha256.clone(),
        }];
        let lora_b = vec![Flux2LoraSlot {
            slot_name: "turbo_lora".into(),
            checkpoint: Arc::clone(&ck_b),
            sha256: ck_b.id().sha256.clone(),
        }];
        let f2_turbo = build_flux2_warm_key(
            0,
            24 << 30,
            "flux-2-dev",
            "prim",
            "vae",
            1024,
            1024,
            512,
            true,
            &lora_a,
            QuantPolicy::auto(),
        );
        let f2_base = build_flux2_warm_key(
            0,
            24 << 30,
            "flux-2-dev",
            "prim",
            "vae",
            1024,
            1024,
            512,
            false,
            &[],
            QuantPolicy::auto(),
        );
        let f2_diff_lora = build_flux2_warm_key(
            0,
            24 << 30,
            "flux-2-dev",
            "prim",
            "vae",
            1024,
            1024,
            512,
            true,
            &lora_b,
            QuantPolicy::auto(),
        );
        let f2_diff_res = build_flux2_warm_key(
            0,
            24 << 30,
            "flux-2-dev",
            "prim",
            "vae",
            768,
            1024,
            256,
            true,
            &lora_a,
            QuantPolicy::auto(),
        );
        let f2_diff_variant = build_flux2_warm_key(
            0,
            24 << 30,
            "flux-2-klein-9b",
            "prim",
            "vae",
            1024,
            1024,
            512,
            true,
            &lora_a,
            QuantPolicy::auto(),
        );
        assert_eq!(
            f2_turbo, f2_base,
            "FLUX.2 turbo/LoRA toggle must hit resident base WarmRunnerKey"
        );
        assert_eq!(
            f2_turbo, f2_diff_lora,
            "FLUX.2 LoRA swap must hit resident base WarmRunnerKey"
        );
        assert_eq!(
            f2_turbo, f2_diff_res,
            "FLUX.2 aspect/resolution/txt_tokens change must hit resident base WarmRunnerKey (rebound in place)"
        );
        assert_ne!(
            f2_turbo, f2_diff_variant,
            "FLUX.2 variant change must invalidate WarmRunnerKey"
        );
        assert_ne!(
            flux2_adapter_keys(&lora_a),
            flux2_adapter_keys(&lora_b),
            "FLUX.2 runtime adapter keys must distinguish swapped LoRA SHAs"
        );
        assert_ne!(flux2_adapter_keys(&lora_a), flux2_adapter_keys(&[]));

        // 2. Qwen-Image 2.1: turbo & LoRA swaps hit resident base WarmRunnerKey while
        //    `qwen_image_2_adapter_keys` strictly toggles FunAccPdd inclusion.
        let qwen_slots = vec![
            QwenImage2AdapterSlot {
                slot_name: "restore_lora".into(),
                kind: QwenImage2AdapterKind::StandardLora,
                checkpoint: Arc::clone(&ck_a),
                sha256: ck_a.id().sha256.clone(),
            },
            QwenImage2AdapterSlot {
                slot_name: "turbo_lora".into(),
                kind: QwenImage2AdapterKind::FunAccPdd,
                checkpoint: Arc::clone(&ck_b),
                sha256: ck_b.id().sha256.clone(),
            },
        ];
        let q_turbo = build_qwen_image_2_warm_key(
            0,
            24 << 30,
            "prim",
            "vae",
            &qwen_slots,
            true,
            QuantPolicy::auto(),
        );
        let q_base = build_qwen_image_2_warm_key(
            0,
            24 << 30,
            "prim",
            "vae",
            &qwen_slots,
            false,
            QuantPolicy::auto(),
        );
        assert!(q_turbo.baked_adapters.is_empty());
        assert_eq!(
            q_turbo, q_base,
            "Qwen-Image 2.1 turbo toggle must hit resident base WarmRunnerKey"
        );
        let q_ad_turbo = qwen_image_2_adapter_keys(&qwen_slots, true);
        let q_ad_base = qwen_image_2_adapter_keys(&qwen_slots, false);
        assert_eq!(q_ad_turbo.len(), 2);
        assert_eq!(q_ad_base.len(), 1);
        assert_ne!(q_ad_turbo, q_ad_base);

        // 3. MiniMax-H3 & Orbit: LoRA swaps, strength tweaks, and turbo/PDD-8 toggles hit
        //    resident base WarmRunnerKey while `minimax_h3_adapter_keys` detects every change;
        //    trunk switches still invalidate WarmRunnerKey!
        let lora_path = dir.path().join("orb360.safetensors");
        fs::write(&lora_path, b"fake-orb360-weights").unwrap();
        let mut h3_req = MinimaxH3Request::from_payload(
            &serde_json::json!({ "prompt": "a glass sphere", "turbo": true }),
            "generate",
            &crate::media_io::StagedInputs::empty(),
        )
        .unwrap();
        h3_req.loras.push(H3LoraRequest {
            name: "orb360".into(),
            path: Some(lora_path.clone()),
            model_ref: None,
            strength: 1.0,
            kind: H3AdapterKind::Orb360,
        });
        let h3_k1 = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer",
            MinimaxH3Variant::Fl2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-1"),
            None,
            &h3_req,
            None,
            QuantPolicy::auto(),
        );
        let h3_k1_dup = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer",
            MinimaxH3Variant::Fl2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-1"),
            None,
            &h3_req,
            None,
            QuantPolicy::auto(),
        );
        assert_eq!(h3_k1, h3_k1_dup);

        // Changing LoRA strength hits base WarmRunnerKey, but changes runtime adapter keys!
        let mut h3_req_strength = h3_req.clone();
        h3_req_strength.loras[0].strength = 0.65;
        let h3_k_strength = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer",
            MinimaxH3Variant::Fl2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-1"),
            None,
            &h3_req_strength,
            None,
            QuantPolicy::auto(),
        );
        assert_eq!(
            h3_k1, h3_k_strength,
            "MiniMax-H3 LoRA strength tweak must hit resident base WarmRunnerKey"
        );
        assert_ne!(
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-1"),
                None,
                None,
                &h3_req
            ),
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-1"),
                None,
                None,
                &h3_req_strength
            ),
            "MiniMax-H3 runtime adapter keys must detect strength change"
        );

        // Flipping turbo hits base WarmRunnerKey, but changes runtime adapter keys!
        let mut h3_req_base = h3_req.clone();
        h3_req_base.turbo = false;
        let h3_k_base = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer",
            MinimaxH3Variant::Fl2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-1"),
            None,
            &h3_req_base,
            None,
            QuantPolicy::auto(),
        );
        assert_eq!(
            h3_k1, h3_k_base,
            "MiniMax-H3 turbo toggle must hit resident base WarmRunnerKey"
        );
        assert_ne!(
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-1"),
                None,
                None,
                &h3_req
            ),
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-1"),
                None,
                None,
                &h3_req_base
            ),
        );

        // Changing PDD-8 checkpoint SHA hits base WarmRunnerKey, but changes runtime adapter keys!
        let h3_k_pdd8 = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer",
            MinimaxH3Variant::Fl2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-2"),
            None,
            &h3_req,
            None,
            QuantPolicy::auto(),
        );
        assert_eq!(
            h3_k1, h3_k_pdd8,
            "MiniMax-H3 PDD-8 SHA swap must hit resident base WarmRunnerKey"
        );
        assert_ne!(
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-1"),
                None,
                None,
                &h3_req
            ),
            minimax_h3_adapter_keys(
                MinimaxH3Variant::Fl2va,
                Some("pdd8-sha-2"),
                None,
                None,
                &h3_req
            ),
        );

        // Switching trunk (`fl2va` -> `ref2va`) MUST still invalidate base WarmRunnerKey!
        let h3_k_ref = build_minimax_h3_warm_key(
            0,
            48 << 30,
            "prim",
            "transformer_ref",
            MinimaxH3Variant::Ref2va,
            "vvae",
            "video_vae",
            "avae",
            Some("pdd8-sha-1"),
            None,
            &h3_req,
            None,
            QuantPolicy::auto(),
        );
        assert_ne!(h3_k1, h3_k_ref, "MiniMax-H3 trunk change must invalidate key");

        // 4. Verify Fibo 2.0 & Anima LoRA decoupling + remaining app key builders enforce base/companion/quant isolation.
        assert_ne!(
            build_p_h3_image_warm_key(0, 48 << 30, "p", "v", "vae", "c1", "text_connector", QuantPolicy::auto()),
            build_p_h3_image_warm_key(0, 48 << 30, "p", "v", "vae", "c2", "text_connector", QuantPolicy::auto()),
        );
        assert_ne!(
            build_minimax_h3_image_warm_key(0, 48 << 30, "p", Some("e1"), Some("vae"), "d1", "vae", QuantPolicy::auto()),
            build_minimax_h3_image_warm_key(0, 48 << 30, "p", Some("e2"), Some("vae"), "d1", "vae", QuantPolicy::auto()),
        );
        assert_ne!(
            build_minimax_h3_image_warm_key(0, 48 << 30, "p", None, None, "d1", "vae_decoder", QuantPolicy::auto()),
            build_minimax_h3_image_warm_key(0, 48 << 30, "p", Some("e1"), Some("vae_encoder"), "d1", "vae_decoder", QuantPolicy::auto()),
        );
        assert_ne!(
            build_flux3_klein_warm_key(0, 24 << 30, "p", "v", QuantPolicy::auto()),
            build_flux3_klein_warm_key(0, 24 << 30, "p", "v", QuantPolicy::force_bf16()),
        );
        assert_ne!(
            build_krea2_warm_key(0, 24 << 30, "p", "v", QuantPolicy::auto()),
            build_krea2_warm_key(1, 24 << 30, "p", "v", QuantPolicy::auto()),
        );
        assert_ne!(
            build_moss_image_warm_key(0, 24 << 30, "p1", "v", QuantPolicy::auto()),
            build_moss_image_warm_key(0, 24 << 30, "p2", "v", QuantPolicy::auto()),
        );
        assert_ne!(
            build_fibo2_warm_key(0, 24 << 30, "dev-sha", "v", &[], QuantPolicy::auto()),
            build_fibo2_warm_key(0, 24 << 30, "turbo-sha", "v", &[], QuantPolicy::auto()),
        );
        // Fibo 2.0 LoRA swap hits resident base WarmRunnerKey while adapter keys differ!
        let fibo_l1 = [("style".to_owned(), "lora-1".to_owned())];
        let fibo_l2 = [("style".to_owned(), "lora-2".to_owned())];
        assert_eq!(
            build_fibo2_warm_key(0, 24 << 30, "dev-sha", "v", &fibo_l1, QuantPolicy::auto()),
            build_fibo2_warm_key(0, 24 << 30, "dev-sha", "v", &fibo_l2, QuantPolicy::auto()),
        );
        assert_ne!(fibo2_adapter_keys(&fibo_l1), fibo2_adapter_keys(&fibo_l2));

        // Anima LoRA swap & strength tweak hit resident base WarmRunnerKey while adapter keys differ!
        let anima_l1 = vec![AnimaLoraSource::Checkpoint {
            slot_name: "style".into(),
            sha256: ck_a.id().sha256.clone(),
            checkpoint: Arc::clone(&ck_a),
            strength: 1.0,
        }];
        let anima_l2 = vec![AnimaLoraSource::Checkpoint {
            slot_name: "style".into(),
            sha256: ck_a.id().sha256.clone(),
            checkpoint: Arc::clone(&ck_a),
            strength: 0.5,
        }];
        assert_eq!(
            build_anima_warm_key(0, 24 << 30, "p", "v", "c", &anima_l1, QuantPolicy::auto()),
            build_anima_warm_key(0, 24 << 30, "p", "v", "c", &anima_l2, QuantPolicy::auto()),
        );
        assert_ne!(anima_adapter_keys(&anima_l1), anima_adapter_keys(&anima_l2));
        assert_ne!(
            build_sdxl_warm_key(0, 16 << 30, "p", "v", Some("te1-a"), Some("te2"), false, QuantPolicy::auto()),
            build_sdxl_warm_key(0, 16 << 30, "p", "v", Some("te1-b"), Some("te2"), false, QuantPolicy::auto()),
        );
        assert_ne!(
            build_ltx25_warm_key(0, 48 << 30, "p", "c", "connectors", "u", "upsampler", "vv", "vae", "av", "audio_vae", "voc1", "vocoder", QuantPolicy::auto()),
            build_ltx25_warm_key(0, 48 << 30, "p", "c", "connectors", "u", "upsampler", "vv", "vae", "av", "audio_vae", "voc2", "vocoder", QuantPolicy::auto()),
        );
        assert_ne!(
            build_relayvsr_warm_key(0, 24 << 30, "p", "f1", "flash", QuantPolicy::auto()),
            build_relayvsr_warm_key(0, 24 << 30, "p", "f2", "flash", QuantPolicy::auto()),
        );
        assert_ne!(
            build_birefnet_warm_key(0, 24 << 30, "p1", "model", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
            build_birefnet_warm_key(0, 24 << 30, "p2", "model", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
        );
        assert_ne!(
            build_birefnet_warm_key(0, 24 << 30, "p1", "model", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
            build_birefnet_warm_key(0, 24 << 30, "p1", "model", "", Path::new("/b/lib.so"), QuantPolicy::force_bf16()),
        );
        assert_ne!(
            build_upscale_dat2_warm_key(0, 24 << 30, "p1", "upscaler", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
            build_upscale_dat2_warm_key(0, 24 << 30, "p2", "upscaler", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
        );
        assert_ne!(
            build_upscale_dat2_warm_key(0, 24 << 30, "p1", "upscaler", "net.", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
            build_upscale_dat2_warm_key(0, 24 << 30, "p1", "upscaler", "", Path::new("/a/lib.so"), QuantPolicy::force_bf16()),
        );
    }

    #[test]
    fn demote_to_ram_preserves_runner_for_host_ram_hit_and_promote_to_gpu() {
        let drops = Arc::new(AtomicUsize::new(0));
        let cache = WarmRunnerCache::new();
        let key = base_key();

        cache.insert(
            key.clone(),
            DropTracker {
                id: 7,
                drops: Arc::clone(&drops),
            },
        );
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Demoting to host RAM transitions residency to `HostRam` WITHOUT dropping the runner.
        let mut ephemeral_cleared = false;
        let dev = cache.demote_to_ram_with(|tracker| {
            assert_eq!(tracker.id, 7);
            ephemeral_cleared = true;
        });
        assert_eq!(dev, Some(0));
        assert!(ephemeral_cleared);
        assert_eq!(cache.residency(), Some(WarmResidency::HostRam));
        assert!(cache.is_occupied());
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "demote_to_ram must NOT drop the cached runner"
        );

        // Promoting back to GPU flips residency without dropping.
        assert_eq!(cache.promote_to_gpu(), Some(0));
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Demote again and verify `take_matching_or_evict` hits the `HostRam` runner cleanly!
        assert_eq!(cache.demote_to_ram(), Some(0));
        assert_eq!(cache.residency(), Some(WarmResidency::HostRam));
        let (hit, evicted_dev) = cache.take_matching_or_evict(&key);
        assert_eq!(evicted_dev, None);
        let tracker = hit.expect("HostRam runner must still satisfy matching WarmRunnerKey");
        assert_eq!(tracker.id, 7);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(tracker);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn shared_component_cache_reuses_identical_vae_weight_hash_across_different_checkpoints() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let vae_chunk = store.put_bytes(&[7u8; 64]).unwrap();
        let diff_vae_chunk = store.put_bytes(&[9u8; 64]).unwrap();
        let meta_a = store.put_bytes(b"{\"source\":\"flux-2\"}").unwrap();
        let meta_b = store.put_bytes(b"{\"source\":\"fibo-2-different\"}").unwrap();

        let make_vae_ck = |chunk: tensorfs::format::ObjectRef,
                           asset: tensorfs::format::ObjectRef,
                           scaling_factor: f64| {
            let mut assets = BTreeMap::new();
            assets.insert("config_extra.json".into(), asset);
            let mut config = Config::default();
            config.insert("in_channels".into(), serde_json::json!(3));
            config.insert("out_channels".into(), serde_json::json!(3));
            config.insert("latent_channels".into(), serde_json::json!(32));
            config.insert("block_out_channels".into(), serde_json::json!([128, 256, 512, 512]));
            config.insert("layers_per_block".into(), serde_json::json!(2));
            config.insert("norm_num_groups".into(), serde_json::json!(32));
            config.insert("scaling_factor".into(), serde_json::json!(scaling_factor));
            config.insert("shift_factor".into(), serde_json::json!(0.0));
            config.insert("batch_norm_eps".into(), serde_json::json!(1e-4));
            config.insert("patch_size".into(), serde_json::json!([2, 2]));
            let comp = Component {
                name: "vae".into(),
                class: ClassRef::new("diffusers", "0.35", "AutoencoderKLFlux2"),
                config,
                tensors: vec![Tensor {
                    key: "decoder.conv_in.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                }],
                assets,
                ..Default::default()
            };
            let hdr = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            store.checkpoint_by_digest(&href.sha256).unwrap()
        };

        let flux2_ck = make_vae_ck(vae_chunk.clone(), meta_a, 0.3611);
        let fibo2_ck = make_vae_ck(vae_chunk.clone(), meta_b.clone(), 0.3611);
        let diff_cfg_ck = make_vae_ck(vae_chunk, meta_b.clone(), 0.18215);
        let other_ck = make_vae_ck(diff_vae_chunk, meta_b, 0.3611);
        assert_ne!(flux2_ck.id().sha256, fibo2_ck.id().sha256);

        let key_flux2 = SharedVaeKey::from_flux2_vae_checkpoint(0, &flux2_ck);
        let key_fibo2 = SharedVaeKey::from_flux2_vae_checkpoint(0, &fibo2_ck);
        let key_diff_cfg = SharedVaeKey::from_flux2_vae_checkpoint(0, &diff_cfg_ck);
        let key_other = SharedVaeKey::from_flux2_vae_checkpoint(0, &other_ck);
        assert_eq!(
            key_flux2, key_fibo2,
            "identical VAE weights + identical VaeConfig must share SharedVaeKey"
        );
        assert_eq!(
            key_flux2.weights_fingerprint, key_diff_cfg.weights_fingerprint,
            "same weights have same weights_fingerprint"
        );
        assert_ne!(
            key_flux2, key_diff_cfg,
            "differing VaeConfig scaling_factor must produce a distinct SharedVaeKey"
        );
        assert_ne!(
            key_flux2, key_other,
            "distinct VAE weights must produce a distinct SharedVaeKey"
        );

        let drops = Arc::new(AtomicUsize::new(0));
        let builds = Arc::new(AtomicUsize::new(0));
        let cache: SharedComponentCache<Arc<DropTracker>> = SharedComponentCache::new();

        // First access (flux-2) builds once.
        let (v1, hit1) = cache
            .get_or_try_insert_with(key_flux2.clone(), || -> Result<_, ()> {
                builds.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(DropTracker {
                    id: 1,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        assert!(!hit1);
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        // Second access (fibo-2 with different header SHA, same VAE weights + config) hits!
        let (v2, hit2) = cache
            .get_or_try_insert_with(key_fibo2, || -> Result<_, ()> {
                builds.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(DropTracker {
                    id: 2,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        assert!(hit2);
        assert!(Arc::ptr_eq(&v1, &v2));
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        // Same weights with different VaeConfig scalar MUST miss!
        let (_v_cfg, hit_cfg) = cache
            .get_or_try_insert_with(key_diff_cfg, || -> Result<_, ()> {
                builds.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(DropTracker {
                    id: 5,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        assert!(!hit_cfg);

        // Different device or different weights misses and allocates separately.
        let (_v3, hit3) = cache
            .get_or_try_insert_with(
                SharedVaeKey::from_flux2_vae_checkpoint(1, &flux2_ck),
                || -> Result<_, ()> {
                    builds.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::new(DropTracker {
                        id: 3,
                        drops: Arc::clone(&drops),
                    }))
                },
            )
            .unwrap();
        assert!(!hit3);
        let (_v4, hit4) = cache
            .get_or_try_insert_with(key_other, || -> Result<_, ()> {
                builds.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(DropTracker {
                    id: 4,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        assert!(!hit4);
        assert_eq!(cache.len(), 4);

        drop((v1, v2, _v_cfg, _v3, _v4));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        let devs = cache.clear();
        assert!(devs.contains(&0) && devs.contains(&1));
        assert!(cache.is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn shared_component_cache_clear_device_isolates_multi_gpu_entries() {
        let drops = Arc::new(AtomicUsize::new(0));
        let cache: SharedComponentCache<Arc<DropTracker>> = SharedComponentCache::new();
        let k0 = SharedVaeKey::new(0, "w0", "c0");
        let k1 = SharedVaeKey::new(1, "w1", "c1");
        let _ = cache
            .get_or_try_insert_with(k0.clone(), || -> Result<_, ()> {
                Ok(Arc::new(DropTracker {
                    id: 0,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        let _ = cache
            .get_or_try_insert_with(k1.clone(), || -> Result<_, ()> {
                Ok(Arc::new(DropTracker {
                    id: 1,
                    drops: Arc::clone(&drops),
                }))
            })
            .unwrap();
        assert_eq!(cache.count_on_device(0), 1);
        assert_eq!(cache.count_on_device(1), 1);

        // Clearing GPU 0 must drop ONLY GPU 0's entry and leave GPU 1 untouched!
        assert_eq!(cache.clear_device(0), 1);
        assert_eq!(cache.count_on_device(0), 0);
        assert_eq!(cache.count_on_device(1), 1);
        assert!(cache.contains(&k1));
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // `take_device(1)` pops GPU 1 entries and RELEASES the cache mutex before caller drops them:
        // verify a re-entrant `cache.len()` inside a drop hook cannot deadlock!
        let taken = cache.take_device(1);
        assert_eq!(taken.len(), 1);
        assert_eq!(cache.len(), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1, "not dropped yet while caller holds taken Vec");
        drop(taken);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn demote_to_ram_or_evict_drops_non_vmm_runners_and_keeps_vmm_runners_in_host_ram() {
        let drops = Arc::new(AtomicUsize::new(0));
        let cache = WarmRunnerCache::new();
        let key = base_key();

        // 1. VMM-capable runner transitions to HostRam without dropping.
        cache.insert(
            key.clone(),
            DropTracker {
                id: 1,
                drops: Arc::clone(&drops),
            },
        );
        let mut hook_called = false;
        let outcome = cache.demote_to_ram_or_evict(
            |_| true,
            |_| {
                hook_called = true;
            },
        );
        assert_eq!(outcome, WarmDemoteOutcome::DemotedToHostRam(0));
        assert!(hook_called);
        assert_eq!(cache.residency(), Some(WarmResidency::HostRam));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 2. Non-VMM runner is evicted and dropped (outside lock), leaving slot empty (Cold).
        cache.insert(
            key,
            DropTracker {
                id: 2,
                drops: Arc::clone(&drops),
            },
        );
        assert_eq!(drops.load(Ordering::SeqCst), 1, "insert replaced entry 1");
        let mut non_vmm_hook_called = false;
        let non_vmm_outcome = cache.demote_to_ram_or_evict(
            |_| false,
            |_| {
                non_vmm_hook_called = true;
            },
        );
        assert_eq!(non_vmm_outcome, WarmDemoteOutcome::EvictedToCold(0));
        assert!(!non_vmm_hook_called);
        assert_eq!(cache.residency(), None);
        assert!(!cache.is_occupied());
        assert_eq!(
            drops.load(Ordering::SeqCst),
            2,
            "non-VMM runner must be dropped on demote instead of becoming a HostRam zombie"
        );

        // 3. Empty cache returns Empty.
        assert_eq!(
            cache.demote_to_ram_or_evict(|_| true, |_| {}),
            WarmDemoteOutcome::Empty
        );
    }

    struct LeaseTestRunner {
        id: usize,
        drops: Arc<AtomicUsize>,
        ephemera_releases: Arc<AtomicUsize>,
    }

    impl Drop for LeaseTestRunner {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl WarmCacheValue for LeaseTestRunner {
        fn release_ephemera(&mut self) {
            self.ephemera_releases.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn cr358_warm_lease_keeps_runner_on_cancel_request_err_and_oom_and_never_reports_cold_while_leased() {
        let drops = Arc::new(AtomicUsize::new(0));
        let ephemera = Arc::new(AtomicUsize::new(0));
        let cache: WarmRunnerCache<LeaseTestRunner> = WarmRunnerCache::new();
        let key = base_key();

        // 1. Acquire lease on cold slot -> slot is immediately Leased (GPU, occupied, NEVER Cold!).
        {
            let lease = cache.lease(
                key.clone(),
                LeaseTestRunner {
                    id: 1,
                    drops: Arc::clone(&drops),
                    ephemera_releases: Arc::clone(&ephemera),
                },
            );
            assert!(cache.is_occupied());
            assert!(cache.is_leased());
            assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
            assert_eq!(cache.cached_key().as_ref(), Some(&key));
            assert_eq!(
                cache.demote_to_ram_or_evict(|_| true, |_| {}),
                WarmDemoteOutcome::Leased(key.device),
                "actively leased runner must never be demoted or marked Cold"
            );
            assert_eq!(lease.id, 1);
        }
        assert!(!cache.is_leased());
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 2. Checkout and fail with Cancelled -> runner stays warm!
        {
            let (hit, evicted) = cache.checkout_matching_or_evict(&key);
            assert!(evicted.is_none());
            let mut lease = hit.expect("runner must stay warm after Ok");
            assert!(cache.is_leased());
            assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
            let res: strassen::Result<()> = Err(strassen::Error::Cancelled);
            lease.finish_result(&res);
        }
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 3. Checkout and fail with request error (Config / TextEncoder) -> runner stays warm!
        {
            let (hit, _) = cache.checkout_matching_or_evict(&key);
            let mut lease = hit.expect("runner must stay warm after cancel");
            let res: strassen::Result<()> = Err(strassen::Error::Config("bad reference".into()));
            lease.finish_result(&res);
        }
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 4. Checkout and fail with varena OutOfMemory -> ephemera released, runner stays warm!
        {
            let (hit, _) = cache.checkout_matching_or_evict(&key);
            let mut lease = hit.expect("runner must stay warm after request error");
            let res: strassen::Result<()> = Err(strassen::Error::OutOfMemory("scratch OOM".into()));
            lease.finish_result(&res);
        }
        assert_eq!(cache.residency(), Some(WarmResidency::Gpu));
        assert_eq!(ephemera.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 5. Checkout and fail with typed sticky DeviceFault -> runner IS dropped, slot Empty!
        {
            let (hit, _) = cache.checkout_matching_or_evict(&key);
            let mut lease = hit.expect("runner must stay warm after OOM");
            let res: strassen::Result<()> =
                Err(strassen::Error::DeviceFault("CUDA_ERROR_ILLEGAL_ADDRESS".into()));
            lease.finish_result(&res);
        }
        assert_eq!(cache.residency(), None);
        assert!(!cache.is_occupied());
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // 6. Panic while holding lease -> runner IS dropped on unwind, slot Empty!
        cache.insert(
            key.clone(),
            LeaseTestRunner {
                id: 2,
                drops: Arc::clone(&drops),
                ephemera_releases: Arc::clone(&ephemera),
            },
        );
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (hit, _) = cache.checkout_matching_or_evict(&key);
            let _lease = hit.expect("fresh runner must hit");
            panic!("simulated model code panic");
        }));
        assert!(panicked.is_err());
        assert_eq!(cache.residency(), None);
        assert!(!cache.is_occupied());
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }
}
