//! Unified, memory-safe warm GPU runner cache for `gpu-worker` (`LoadedConstruction`).
//!
//! Keeps loaded Strassen GPU pipelines (DiT/UNet weights, companion VAEs, connectors, and
//! captured CUDA graphs) resident across consecutive `Invoke` calls on the same construction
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
    /// varena OOM before returning the runner to the warm cache, `cr-378` RT-4).
    fn release_scratch(&mut self) {}

    /// Live VMM weight residency telemetry (`cr-378` RT-4):
    /// - `Some(true)` when VMM-streaming engines currently have mapped weight pages in GPU VRAM.
    /// - `Some(false)` when VMM-streaming engines have `0` mapped weight bytes (weights in Host RAM).
    /// - `None` for non-VMM runners, Metal, or CPU test stubs (falls back to stored slot residency).
    fn has_mapped_gpu_weights(&self) -> Option<bool> {
        None
    }

    fn take_vram_telemetry(
        &mut self,
        _request_id: &str,
    ) -> Option<(strassen_model::RequestVramTelemetry, Option<u64>)> {
        None
    }

    /// Whether it keeps anything in the computer's RAM while its model is on the GPU (cr-514).
    fn keeps_host_ram(&self) -> bool {
        false
    }

    /// What its weights hold of the memory of GPU `_dev`, if that can be told.
    fn weight_vram_bytes(&self, _dev: i32) -> Option<u64> {
        None
    }

    /// Returns `true` when this shared runner (e.g. a concurrent `WorkerLlmHost`) currently has
    /// one or more active requests in flight and therefore MUST NOT be demoted or evicted.
    fn is_busy(&self) -> bool {
        false
    }

    /// Last live software VRAM cap committed to this runner (`None` when untracked).
    fn applied_vram_cap(&self) -> Option<Option<u64>> {
        None
    }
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
    /// Runner's weights and captured graphs are on the GPU.
    Gpu,
    /// Runner was demoted by `Command::Map(Level::Ram)`: its GPU weights, scratch and captured
    /// graphs are freed, and its session stays, so the next `Invoke` uploads the weights again
    /// without rebuilding it.
    HostRam,
}

use strassen::adapter::QuantPolicy;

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

fn hash_canonical_json(h: &mut tensorfs::sha256::Sha256, val: &serde_json::Value) {
    match val {
        serde_json::Value::Null => h.update(b"N"),
        serde_json::Value::Bool(b) => h.update(if *b { b"T" } else { b"F" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                h.update(b"I");
                h.update(&i.to_le_bytes());
            } else if let Some(u) = n.as_u64() {
                h.update(b"U");
                h.update(&u.to_le_bytes());
            } else if let Some(f) = n.as_f64() {
                h.update(b"D");
                h.update(&canonical_f64_bits(f).to_le_bytes());
            } else {
                h.update(b"X");
                let s = n.to_string();
                h.update(&(s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
        }
        serde_json::Value::String(s) => {
            h.update(b"S");
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        serde_json::Value::Array(arr) => {
            h.update(b"A");
            h.update(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                hash_canonical_json(h, item);
            }
        }
        serde_json::Value::Object(map) => {
            h.update(b"O");
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            h.update(&(keys.len() as u64).to_le_bytes());
            for k in keys {
                h.update(&(k.len() as u64).to_le_bytes());
                h.update(k.as_bytes());
                hash_canonical_json(h, &map[k]);
            }
        }
    }
}

/// Compute a deterministic SHA-256 fingerprint over a checkpoint [`tensorfs::format::Component`]'s
/// class name and canonicalized configuration JSON so shared component cache entries never alias
/// checkpoints with identical weights but differing configs (regardless of JSON key insertion
/// order or unrelated metadata/assets).
pub fn component_config_fingerprint(comp: &tensorfs::format::Component) -> String {
    let mut h = tensorfs::sha256::Sha256::new();
    h.update(b"cozy-component-config-v1\0");
    h.update(&(comp.name.len() as u64).to_le_bytes());
    h.update(comp.name.as_bytes());
    h.update(&(comp.class.name.len() as u64).to_le_bytes());
    h.update(comp.class.name.as_bytes());
    let cfg_val = serde_json::to_value(&comp.config).unwrap_or(serde_json::Value::Null);
    hash_canonical_json(&mut h, &cfg_val);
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

/// Key identifying a resident shared checkpoint component (such as a `"vae"` component shared
/// across model families) by `(device, component, weights_fingerprint, config_fingerprint)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedComponentKey {
    pub device: i32,
    pub component: String,
    pub weights_fingerprint: String,
    pub config_fingerprint: String,
}

impl SharedComponentKey {
    pub fn new(
        device: i32,
        component: impl Into<String>,
        weights_fingerprint: impl Into<String>,
        config_fingerprint: impl Into<String>,
    ) -> Self {
        Self {
            device,
            component: component.into(),
            weights_fingerprint: weights_fingerprint.into(),
            config_fingerprint: config_fingerprint.into(),
        }
    }

    /// Derive the exact `(device, component, weights_fingerprint, config_fingerprint)` key for a
    /// checkpoint's named component by hashing component weights + canonical config JSON
    /// (falling back cleanly to the checkpoint SHA when the component is absent).
    pub fn from_checkpoint_component(
        device: i32,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
    ) -> Self {
        let weights_fp = component_weights_fingerprint_or_sha(checkpoint, component);
        let config_fp = checkpoint
            .component(component)
            .ok()
            .map(component_config_fingerprint)
            .unwrap_or_else(|| checkpoint.id().sha256.clone());
        Self::new(device, component, weights_fp, config_fp)
    }

    /// Combined `weights_fingerprint:config_fingerprint` tag for [`WarmRunnerKey::vae_sha256`].
    pub fn warm_key_tag(&self) -> String {
        format!("{}:{}", self.weights_fingerprint, self.config_fingerprint)
    }
}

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
    pub family: String,
    pub device: i32,
    pub primary_sha256: String,
    pub vae_sha256: String,
    pub companion_digests: Vec<(String, String)>,
    pub baked_adapters: Vec<WarmAdapterKey>,
    pub quant_policy: QuantPolicy,
    pub extra_flags: Vec<(String, String)>,
}

impl WarmRunnerKey {
    pub fn new(
        family: impl Into<String>,
        device: i32,
        primary_sha256: impl Into<String>,
        vae_sha256: impl Into<String>,
        quant_policy: QuantPolicy,
    ) -> Self {
        Self {
            family: family.into(),
            device,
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
    /// Last live software VRAM cap applied to this warm runner (`None` = no explicit live cap
    /// pushed yet; `Some(cap)` = committed software cap in bytes, or `Some(None)` = uncapped).
    pub applied_vram_cap: Option<Option<u64>>,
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
    init_lock: Mutex<()>,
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
            init_lock: Mutex::new(()),
        }
    }

    /// Returns `true` when a warm runner is currently cached OR actively leased by an in-flight run.
    pub fn is_occupied(&self) -> bool {
        !matches!(
            *self.inner.lock().unwrap_or_else(|e| e.into_inner()),
            WarmSlot::Empty
        )
    }

    /// Returns `true` when a runner is currently checked out under an active [`WarmLease`] or has
    /// active concurrent shared work in flight.
    pub fn is_leased(&self) -> bool
    where
        T: WarmCacheValue,
    {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Leased(_) => true,
            WarmSlot::Warm(entry) => entry.value.is_busy(),
            WarmSlot::Empty => false,
        }
    }

    /// Returns the current [`WarmResidency`] tier derived from live mapped GPU weight bytes
    /// (`WarmCacheValue::has_mapped_gpu_weights`, `cr-378` RT-4) when available, falling back to
    /// the stored slot residency for non-VMM/CPU runners.
    ///
    /// An actively `Leased` slot (or busy shared LLM worker) ALWAYS reports
    /// `Some(WarmResidency::Gpu)` so `vram_authority` and sibling lanes never observe an executing
    /// model as `Cold` (`cr-358`).
    pub fn residency(&self) -> Option<WarmResidency>
    where
        T: WarmCacheValue,
    {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Empty => None,
            WarmSlot::Warm(entry) => {
                if entry.value.is_busy() {
                    return Some(WarmResidency::Gpu);
                }
                Some(entry.value.has_mapped_gpu_weights().map_or(
                    entry.residency,
                    |mapped| {
                        if mapped {
                            WarmResidency::Gpu
                        } else {
                            WarmResidency::HostRam
                        }
                    },
                ))
            }
            WarmSlot::Leased(_) => Some(WarmResidency::Gpu),
        }
    }

    /// Whether letting go of it gives the computer RAM back: it is parked there, or keeps some while on the GPU.
    pub fn holds_ram(&self) -> bool
    where
        T: WarmCacheValue,
    {
        self.residency() == Some(WarmResidency::HostRam)
            || self.with_runner(T::keeps_host_ram) == Some(true)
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

    /// Mutate the idle cached runner under the slot lock without removing it.
    pub fn with_runner_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *guard {
            WarmSlot::Warm(entry) => Some(f(&mut entry.value)),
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
    /// without dropping it. Returns the runner's GPU device ordinal so the caller can reclaim that
    /// GPU's idle pages.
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
    ) -> WarmDemoteOutcome
    where
        T: WarmCacheValue,
    {
        let evicted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *guard {
                WarmSlot::Empty => return WarmDemoteOutcome::Empty,
                WarmSlot::Leased(meta) => return WarmDemoteOutcome::Leased(meta.key.device),
                WarmSlot::Warm(entry) => {
                    if entry.value.is_busy() {
                        return WarmDemoteOutcome::Leased(entry.key.device);
                    }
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
        if let Some(entry) = &stale {
            tracing::info!(held = ?entry.key, wanted = ?key, "a loaded model leaves the GPU: another is wanted in its place");
        }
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
        if let Some(entry) = &stale {
            tracing::info!(held = ?entry.key, wanted = ?key, "a loaded model leaves the GPU: another is wanted in its place");
        }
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
    /// it outside the lock. Derives returned residency from live mapped GPU weight bytes (`cr-378`
    /// RT-4) rather than unconditionally assuming `Gpu`.
    fn release_lease(&self, lease_id: u64, key: WarmRunnerKey, value: Option<T>)
    where
        T: WarmCacheValue,
    {
        let drop_outside = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let still_ours = matches!(&*guard, WarmSlot::Leased(meta) if meta.lease_id == lease_id);
            if still_ours {
                match value {
                    Some(v) => {
                        let residency = v.has_mapped_gpu_weights().map_or(
                            WarmResidency::Gpu,
                            |mapped| {
                                if mapped {
                                    WarmResidency::Gpu
                                } else {
                                    WarmResidency::HostRam
                                }
                            },
                        );
                        let applied_vram_cap = v.applied_vram_cap();
                        *guard = WarmSlot::Warm(WarmCacheEntry {
                            key,
                            value: v,
                            residency,
                            last_used_seq: next_warm_use_seq(),
                            applied_vram_cap,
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

    /// Concurrently fetch (or lazily construct under a cold-init guard) a shared handle `U`
    /// (such as `Arc<WorkerLlmHost>`) WITHOUT taking an exclusive lease or holding any lock
    /// across caller execution (`cr-445`).
    pub fn get_or_open_shared<U, E>(
        &self,
        key: WarmRunnerKey,
        extract_clone: impl Fn(&T) -> Option<U>,
        wrap: fn(U) -> T,
        mut on_evict: impl FnMut(i32),
        build: impl FnOnce() -> std::result::Result<U, E>,
    ) -> std::result::Result<U, E>
    where
        U: Clone,
        T: WarmCacheValue,
    {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let WarmSlot::Warm(entry) = &mut *guard
                && entry.key == key
                && let Some(handle) = extract_clone(&entry.value)
            {
                entry.residency = WarmResidency::Gpu;
                entry.last_used_seq = next_warm_use_seq();
                return Ok(handle);
            }
        }
        let _init_guard = self.init_lock.lock().unwrap_or_else(|e| e.into_inner());
        let stale = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let WarmSlot::Warm(entry) = &mut *guard
                && entry.key == key
                && let Some(handle) = extract_clone(&entry.value)
            {
                entry.residency = WarmResidency::Gpu;
                entry.last_used_seq = next_warm_use_seq();
                return Ok(handle);
            }
            match std::mem::replace(&mut *guard, WarmSlot::Empty) {
                WarmSlot::Warm(e) => Some(e),
                other => {
                    *guard = other;
                    None
                }
            }
        };
        if let Some(evicted) = stale {
            let dev = evicted.key.device;
            drop(evicted);
            on_evict(dev);
        }
        let fresh = build()?;
        let out = fresh.clone();
        self.insert(key, wrap(fresh));
        Ok(out)
    }

    /// Stores a warm runner under `key` at [`WarmResidency::Gpu`], dropping any previous entry
    /// outside the lock.
    pub fn insert(&self, key: WarmRunnerKey, value: T)
    where
        T: WarmCacheValue,
    {
        let applied_vram_cap = value.applied_vram_cap();
        let previous = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(
                &mut *guard,
                WarmSlot::Warm(WarmCacheEntry {
                    key,
                    value,
                    residency: WarmResidency::Gpu,
                    last_used_seq: next_warm_use_seq(),
                    applied_vram_cap,
                }),
            )
        };
        if let WarmSlot::Warm(entry) = previous {
            drop(entry);
        }
    }

    /// Last live software VRAM cap recorded on the idle warm runner in this slot, if any.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal", test)), allow(dead_code))]
    pub(crate) fn applied_vram_cap(&self) -> Option<Option<u64>> {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Warm(entry) => entry.applied_vram_cap,
            WarmSlot::Empty | WarmSlot::Leased(_) => None,
        }
    }

    /// Record the software VRAM cap currently applied on an idle warm runner in this slot.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal", test)), allow(dead_code))]
    pub(crate) fn set_applied_vram_cap(&self, cap_bytes: Option<u64>) {
        let normalized = cap_bytes.filter(|&c| c > 0);
        if let WarmSlot::Warm(entry) = &mut *self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            entry.applied_vram_cap = Some(normalized);
        }
    }

    /// True when an idle warm runner is present and its last applied live VRAM cap differs from
    /// `target_cap` (for example, after an active sibling model consumed `ExpandVram` mid-run).
    pub(crate) fn needs_vram_cap_sync(&self, target_cap: Option<u64>) -> bool {
        let normalized = target_cap.filter(|&c| c > 0);
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            WarmSlot::Warm(entry) => matches!(entry.applied_vram_cap, Some(applied) if applied != normalized),
            WarmSlot::Empty | WarmSlot::Leased(_) => false,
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
            val.release_scratch();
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
            tracing::info!(key = ?self.key, "a loaded model leaves the GPU: its run hit a device fault or panicked, or a part of it couldn't be loaded");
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
            tracing::info!(key = ?self.key, "a loaded model leaves the GPU: its run hit a device fault or panicked, or a part of it couldn't be loaded");
            self.cache.release_lease(self.lease_id, self.key.clone(), None);
            drop(val);
        } else if let Some(u) = val {
            let mut wrapped = (self.wrap)(u);
            if self.release_ephemera_on_return {
                wrapped.release_scratch();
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

/// Unified resident GPU `#[entrypoint]` session or concurrent cooperative [`WorkerLlmHost`]
/// cached on `LoadedConstruction` under `--features cuda` or `--features metal`
/// (`Owner decision 2026-12-22`, `cr-445`).
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) enum WarmRunner {
    Entrypoint(Box<crate::plugin_host::WarmEntrypointSession>),
    LlmWorker(Arc<strassen_model::WorkerLlmHost>),
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl WarmRunner {
    /// Release ephemeral GPU scratch buffers WITHOUT unmapping VMM weights (used on recoverable
    /// OOM so resident weights stay mapped when they fit, `cr-378` RT-4).
    pub(crate) fn release_scratch(&mut self) {
        match self {
            Self::Entrypoint(s) => s.release_scratch(),
            Self::LlmWorker(w) => w.release_scratch(),
        }
    }

    /// Demote this runner to host RAM (`Map(Level::Ram)`): release non-`varena` GPU ephemeral
    /// activation caches, scratch slabs, captured `CUgraphExec`s, AND reclaim every owned VMM
    /// engine's mapped GPU weight pages while preserving pre-packed host-RAM weight regions
    /// (`cr-378` RT-4).
    pub(crate) fn demote(&mut self) {
        match self {
            Self::Entrypoint(s) => s.demote(),
            Self::LlmWorker(w) => w.demote(),
        }
    }

    /// Return all `strassen::engine::Engine` instances owned by this warm runner so
    /// `GpuMemoryAuthority` can register their `VmmScratchPool`s and read live `varena` weight
    /// residency bytes.
    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn engines(&self) -> Vec<Arc<strassen::engine::Engine>> {
        match self {
            Self::Entrypoint(s) => s.engines(),
            Self::LlmWorker(w) => vec![Arc::clone(w.engine())],
        }
    }

    /// Bind this warm runner's owning CUDA primary context onto the calling thread (no-op on
    /// CPU/Metal).
    pub(crate) fn bind_current_thread_context(&self) {
        if let Some(engine) = self.engines().first() {
            let _ = engine.bind_current_thread_context();
        }
    }

    /// Returns `true` when this warm runner's primary weights are VMM-backed and can be cleanly
    /// unmapped to host RAM (`Map(Level::Ram)`) leaving 0 resident GPU weight bytes.
    pub(crate) fn supports_host_ram_demotion(&self) -> bool {
        match self {
            Self::Entrypoint(s) => s.supports_host_ram_demotion(),
            Self::LlmWorker(w) => w.supports_host_ram_demotion(),
        }
    }

    /// Live GPU-resident weight bytes on `dev`.
    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn resident_weight_vram_bytes(&self, dev: i32) -> u64 {
        match self {
            Self::Entrypoint(s) => s.resident_weight_vram_bytes(dev),
            Self::LlmWorker(w) => {
                if w.engine().device_ordinal() == dev {
                    w.resident_pinned_bytes()
                } else {
                    0
                }
            }
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl WarmCacheValue for WarmRunner {
    fn on_checkout(&self) {
        self.bind_current_thread_context();
    }

    fn warm_engines(&self) -> Vec<Arc<strassen::engine::Engine>> {
        self.engines()
    }

    fn release_scratch(&mut self) {
        WarmRunner::release_scratch(self);
    }

    fn is_busy(&self) -> bool {
        match self {
            Self::Entrypoint(_) => false,
            Self::LlmWorker(w) => w.is_busy(),
        }
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn weight_vram_bytes(&self, dev: i32) -> Option<u64> {
        (!self.is_busy()).then(|| self.resident_weight_vram_bytes(dev))
    }

    fn keeps_host_ram(&self) -> bool {
        let keeps = match self {
            Self::Entrypoint(s) => s.keeps_host_ram(),
            Self::LlmWorker(w) => w.keeps_host_ram(),
        };
        #[cfg(feature = "cuda")]
        let shares = |gpu: i32| {
            strassen::internal::cuda_ffi::CudaBlockGraphRuntime::shares_host_ram(gpu)
                .unwrap_or(false)
        };
        // Metal: always.
        #[cfg(not(feature = "cuda"))]
        let shares = |_: i32| true;
        keeps
            || self
                .engines()
                .iter()
                .any(|engine| shares(engine.device_ordinal()))
    }

    fn has_mapped_gpu_weights(&self) -> Option<bool> {
        match self {
            Self::Entrypoint(s) => s.has_mapped_gpu_weights(),
            Self::LlmWorker(w) => Some(w.has_mapped_gpu_weights()),
        }
    }

    fn take_vram_telemetry(
        &mut self,
        request_id: &str,
    ) -> Option<(strassen_model::RequestVramTelemetry, Option<u64>)> {
        match self {
            Self::Entrypoint(s) => s.take_vram_telemetry(request_id),
            Self::LlmWorker(_) => None,
        }
    }

    fn applied_vram_cap(&self) -> Option<Option<u64>> {
        match self {
            Self::Entrypoint(s) => Some(s.host().applied_vram_cap_bytes()),
            Self::LlmWorker(_) => None,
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

#[cfg(any(feature = "cuda", feature = "metal"))]
impl ConstructionWarmCache {
    /// Evict all project-scoped LLM prefix cache entries belonging to `project` without blocking
    /// the warm cache mutex across IPC/worker teardown.
    pub(crate) fn forget_project(&self, project: &str) -> usize {
        enum Target {
            Worker(Arc<strassen_model::WorkerLlmHost>),
            EntrypointDone(usize),
            None,
        }
        let target = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *guard {
                WarmSlot::Warm(entry) => match &mut entry.value {
                    WarmRunner::LlmWorker(w) => Target::Worker(Arc::clone(w)),
                    WarmRunner::Entrypoint(s) => {
                        Target::EntrypointDone(s.host_mut().forget_project(project))
                    }
                },
                WarmSlot::Empty | WarmSlot::Leased(_) => Target::None,
            }
        };
        match target {
            Target::Worker(w) => w.forget_project(project),
            Target::EntrypointDone(n) => n,
            Target::None => 0,
        }
    }

    /// Apply a live VRAM cap change to an idle warm runner without blocking the warm cache mutex
    /// across worker IPC. Returns `(actual_vram_bytes, invalidated_graphs)`.
    pub(crate) fn apply_live_vram_cap(&self, cap_bytes: Option<u64>) -> (u64, u64) {
        enum Target {
            Worker(Arc<strassen_model::WorkerLlmHost>),
            EntrypointDone((u64, u64)),
            None,
        }
        let normalized = cap_bytes.filter(|&c| c > 0);
        let target = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *guard {
                WarmSlot::Warm(entry) => {
                    entry.applied_vram_cap = Some(normalized);
                    match &mut entry.value {
                        WarmRunner::LlmWorker(w) => Target::Worker(Arc::clone(w)),
                        WarmRunner::Entrypoint(s) => {
                            Target::EntrypointDone(s.host_mut().apply_live_vram_cap(normalized))
                        }
                    }
                }
                WarmSlot::Empty | WarmSlot::Leased(_) => Target::None,
            }
        };
        match target {
            Target::Worker(w) => w.apply_live_vram_cap(normalized),
            Target::EntrypointDone(out) => out,
            Target::None => (0, 0),
        }
    }
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
impl ConstructionWarmCache {
    pub(crate) fn forget_project(&self, _project: &str) -> usize {
        0
    }

    pub(crate) fn apply_live_vram_cap(&self, cap_bytes: Option<u64>) -> (u64, u64) {
        let normalized = cap_bytes.filter(|&c| c > 0);
        if let WarmSlot::Warm(entry) = &mut *self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            entry.applied_vram_cap = Some(normalized);
        }
        (0, 0)
    }
}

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
            "qwen-image-2",
            0,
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

        // 2. Primary checkpoint SHA change invalidates.
        let mut diff_primary = k.clone();
        diff_primary.primary_sha256 = "sha-primary-b".into();
        assert_ne!(k, diff_primary);

        // 3. VAE SHA change invalidates.
        let mut diff_vae = k.clone();
        diff_vae.vae_sha256 = "sha-vae-b".into();
        assert_ne!(k, diff_vae);

        // 4. Execution flag change invalidates.
        let diff_flag = WarmRunnerKey::new(
            "qwen-image-2",
            0,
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

        // 5. Baked adapter strength tweak invalidates.
        let diff_strength = WarmRunnerKey::new(
            "qwen-image-2",
            0,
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

        // 6. Baked adapter SHA change invalidates.
        let diff_adapter_sha = WarmRunnerKey::new(
            "qwen-image-2",
            0,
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

        use tensorfs::format::{ClassRef, Component, Config, Header, Metadata};
        use tensorfs::store::Store;

        use crate::lora_slots::transformer_adapter_keys;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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

        // 1. Decoupled LoRAs hit the resident base WarmRunnerKey while `transformer_adapter_keys`
        //    strictly tracks LoRA SHA & strength changes for hot-swap, and variant/quant/base/VAE
        //    changes invalidate WarmRunnerKey!
        let lora_a = vec![("turbo_lora".to_owned(), Arc::clone(&ck_a), 1.0_f32)];
        let lora_a_half = vec![("turbo_lora".to_owned(), Arc::clone(&ck_a), 0.5_f32)];
        let lora_b = vec![("turbo_lora".to_owned(), Arc::clone(&ck_b), 1.0_f32)];
        let k_base = WarmRunnerKey::new("flux3-klein", 0, "prim", "vae", QuantPolicy::auto())
            .with_flag("variant", "flux3-klein-9b-base");
        let k_turbo = WarmRunnerKey::new("flux3-klein", 0, "prim", "vae", QuantPolicy::auto())
            .with_flag("variant", "flux3-klein-9b-distilled");
        assert_ne!(k_base, k_turbo, "variant change must invalidate WarmRunnerKey");
        assert_ne!(
            transformer_adapter_keys(&lora_a),
            transformer_adapter_keys(&lora_b),
            "runtime adapter keys must distinguish swapped LoRA SHAs"
        );
        assert_ne!(
            transformer_adapter_keys(&lora_a),
            transformer_adapter_keys(&lora_a_half),
            "runtime adapter keys must distinguish strength changes"
        );
        assert_ne!(
            transformer_adapter_keys(&lora_a),
            transformer_adapter_keys(&[])
        );

        // 2. Quant policy, companion checkpoint, trunk, and device changes invalidate WarmRunnerKey.
        let q_key = WarmRunnerKey::new(
            "qwen-image-2",
            0,
            "prim",
            "vae",
            QuantPolicy::auto(),
        );
        assert!(q_key.baked_adapters.is_empty());
        assert_ne!(
            q_key,
            WarmRunnerKey::new(
                "qwen-image-2",
                0,
                "prim",
                "vae",
                QuantPolicy::force_bf16(),
            )
        );
        let h3_k1 = WarmRunnerKey::new("minimax-h3", 0, "prim", "vvae", QuantPolicy::auto())
            .with_flag("trunk_name", "transformer");
        let h3_k_ref = WarmRunnerKey::new("minimax-h3", 0, "prim", "vvae", QuantPolicy::auto())
            .with_flag("trunk_name", "transformer_ref");
        assert_ne!(h3_k1, h3_k_ref, "trunk change must invalidate key");

        assert_ne!(
            WarmRunnerKey::new("p-h3-image", 0, "p", "v", QuantPolicy::auto())
                .with_flag("text_connector", "c1:text_connector"),
            WarmRunnerKey::new("p-h3-image", 0, "p", "v", QuantPolicy::auto())
                .with_flag("text_connector", "c2:text_connector"),
        );
        assert_ne!(
            WarmRunnerKey::new("minimax-h3-image", 0, "p", "d1", QuantPolicy::auto())
                .with_flag("vae_encoder", "e1:vae"),
            WarmRunnerKey::new("minimax-h3-image", 0, "p", "d1", QuantPolicy::auto())
                .with_flag("vae_encoder", "e2:vae"),
        );
        assert_ne!(
            WarmRunnerKey::new("minimax-h3-image", 0, "p", "d1", QuantPolicy::auto())
                .with_flag("vae_encoder", "none"),
            WarmRunnerKey::new("minimax-h3-image", 0, "p", "d1", QuantPolicy::auto())
                .with_flag("vae_encoder", "e1:vae_encoder"),
        );
        assert_ne!(
            WarmRunnerKey::new("flux3-klein", 0, "p", "v", QuantPolicy::auto()),
            WarmRunnerKey::new("flux3-klein", 0, "p", "v", QuantPolicy::force_bf16()),
        );
        assert_ne!(
            WarmRunnerKey::new("krea2", 0, "p", "v", QuantPolicy::auto()),
            WarmRunnerKey::new("krea2", 1, "p", "v", QuantPolicy::auto()),
        );
        assert_ne!(
            WarmRunnerKey::new("moss-image", 0, "p1", "v", QuantPolicy::auto()),
            WarmRunnerKey::new("moss-image", 0, "p2", "v", QuantPolicy::auto()),
        );
        assert_ne!(
            WarmRunnerKey::new("fibo-2", 0, "dev-sha", "v", QuantPolicy::auto()),
            WarmRunnerKey::new("fibo-2", 0, "turbo-sha", "v", QuantPolicy::auto()),
        );
        assert_ne!(
            WarmRunnerKey::new("ideogram-4-6", 0, "p", "v", QuantPolicy::auto()),
            WarmRunnerKey::new("ideogram-4-6", 0, "p", "v", QuantPolicy::force_bf16()),
        );

        // Generic companion-key + adapter-key decoupling for migrated plugins (e.g. Anima).
        let anima_k1 = WarmRunnerKey::new("anima", 0, "p", "v", QuantPolicy::auto())
            .with_companion("text_conditioner", "c1");
        let anima_k2 = WarmRunnerKey::new("anima", 0, "p", "v", QuantPolicy::auto())
            .with_companion("text_conditioner", "c2");
        assert_ne!(anima_k1, anima_k2);
        let a_l1 = WarmAdapterKey::new("style", ck_a.id().sha256.clone(), "lora", 1.0);
        let a_l2 = WarmAdapterKey::new("style", ck_a.id().sha256.clone(), "lora", 0.5);
        assert_ne!(a_l1, a_l2);
        assert_ne!(
            WarmRunnerKey::new("sdxl", 0, "p", "v", QuantPolicy::auto())
                .with_companion("text_encoder", "te1-a")
                .with_companion("text_encoder_2", "te2"),
            WarmRunnerKey::new("sdxl", 0, "p", "v", QuantPolicy::auto())
                .with_companion("text_encoder", "te1-b")
                .with_companion("text_encoder_2", "te2"),
        );
        assert_ne!(
            WarmRunnerKey::new("ltx25", 0, "p", "vv", QuantPolicy::auto())
                .with_companion("connectors", "c")
                .with_companion("latent_upsampler", "u")
                .with_companion("audio_vae", "av")
                .with_companion("vocoder", "voc1"),
            WarmRunnerKey::new("ltx25", 0, "p", "vv", QuantPolicy::auto())
                .with_companion("connectors", "c")
                .with_companion("latent_upsampler", "u")
                .with_companion("audio_vae", "av")
                .with_companion("vocoder", "voc2"),
        );
        assert_ne!(
            WarmRunnerKey::new("relay-vsr", 0, "p", "", QuantPolicy::auto())
                .with_companion("flash", "f1"),
            WarmRunnerKey::new("relay-vsr", 0, "p", "", QuantPolicy::auto())
                .with_companion("flash", "f2"),
        );
        assert_ne!(
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16()),
            WarmRunnerKey::new("bi-ref-net", 0, "p2", "", QuantPolicy::force_bf16()),
        );
        assert_ne!(
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16())
                .with_flag("sidecar", "/a/lib.so"),
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16())
                .with_flag("sidecar", "/b/lib.so"),
        );
        assert_ne!(
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16()),
            WarmRunnerKey::new("bi-ref-net", 0, "p2", "", QuantPolicy::force_bf16()),
        );
        assert_ne!(
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16())
                .with_flag("key_prefix", "net."),
            WarmRunnerKey::new("bi-ref-net", 0, "p1", "", QuantPolicy::force_bf16())
                .with_flag("key_prefix", ""),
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

        // Verify `take_matching_or_evict` hits the `HostRam` runner cleanly!
        let (hit, evicted_dev) = cache.take_matching_or_evict(&key);
        assert_eq!(evicted_dev, None);
        let tracker = hit.expect("HostRam runner must still satisfy matching WarmRunnerKey");
        assert_eq!(tracker.id, 7);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(tracker);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn shared_vae_key_matches_identical_vae_weights_and_config_across_checkpoints() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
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

        let key_flux2 = SharedComponentKey::from_checkpoint_component(0, &flux2_ck, "vae");
        let key_fibo2 = SharedComponentKey::from_checkpoint_component(0, &fibo2_ck, "vae");
        let key_diff_cfg = SharedComponentKey::from_checkpoint_component(0, &diff_cfg_ck, "vae");
        let key_other = SharedComponentKey::from_checkpoint_component(0, &other_ck, "vae");
        assert_eq!(
            key_flux2, key_fibo2,
            "identical component weights + identical canonical config must share SharedComponentKey"
        );
        assert_eq!(
            key_flux2.weights_fingerprint, key_diff_cfg.weights_fingerprint,
            "same weights have same weights_fingerprint"
        );
        assert_ne!(
            key_flux2, key_diff_cfg,
            "differing config scaling_factor must produce a distinct SharedComponentKey"
        );
        assert_ne!(
            key_flux2, key_other,
            "distinct component weights must produce a distinct SharedComponentKey"
        );
        assert_ne!(
            key_flux2,
            SharedComponentKey::from_checkpoint_component(1, &flux2_ck, "vae"),
            "different GPU ordinal must produce a distinct SharedComponentKey"
        );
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
        fn release_scratch(&mut self) {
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
            let res: strassen::Result<()> = Err(strassen::Error::OutOfMemory(strassen::OutOfMemory::gpu("scratch OOM")));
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

    #[test]
    fn poisoned_varena_manager_triggers_sticky_device_fault_and_drops_warm_lease() {
        let mapped = strassen::Error::DeviceFault(
            "cuda_context_poisoned: varena GPU memory manager poisoned: sticky fault".into(),
        );
        assert!(is_sticky_device_fault_error(&mapped));
        assert!(executor_api::is_sticky_cuda_fault(&mapped.to_string()));

        let raw_varena = strassen::Error::Kernel(
            "varena VMM error: device poisoned; reservations retained: accounting underflow".into(),
        );
        assert!(is_sticky_device_fault_error(&raw_varena));
        assert!(executor_api::is_sticky_cuda_fault(&raw_varena.to_string()));

        let drops = Arc::new(AtomicUsize::new(0));
        let ephemera = Arc::new(AtomicUsize::new(0));
        let cache: WarmRunnerCache<LeaseTestRunner> = WarmRunnerCache::new();
        let key = base_key();
        {
            let mut lease = cache.lease(
                key.clone(),
                LeaseTestRunner {
                    id: 99,
                    drops: Arc::clone(&drops),
                    ephemera_releases: Arc::clone(&ephemera),
                },
            );
            let res: strassen::Result<()> = Err(raw_varena);
            lease.finish_result(&res);
        }
        assert!(!cache.is_occupied());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
