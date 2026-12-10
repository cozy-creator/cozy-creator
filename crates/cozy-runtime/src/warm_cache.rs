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

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

static NEXT_WARM_USE_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_warm_use_seq() -> u64 {
    NEXT_WARM_USE_SEQ.fetch_add(1, Ordering::Relaxed)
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
use strassen::models::ModelFamily;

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

/// Canonical fingerprint of one active adapter / LoRA entry in [`WarmRunnerKey`].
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmRunnerKey {
    pub family: ModelFamily,
    pub device: i32,
    pub vram_budget_bytes: u64,
    pub primary_sha256: String,
    pub vae_sha256: String,
    pub companion_digests: Vec<(String, String)>,
    pub adapters: Vec<WarmAdapterKey>,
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
            adapters: Vec::new(),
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

    /// Append an active adapter / LoRA entry in application order.
    pub fn with_adapter(mut self, adapter: WarmAdapterKey) -> Self {
        self.adapters.push(adapter);
        self
    }

    /// Append multiple active adapter / LoRA entries in application order.
    pub fn with_adapters(mut self, adapters: impl IntoIterator<Item = WarmAdapterKey>) -> Self {
        self.adapters.extend(adapters);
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

/// Thread-safe, zero-`unsafe` warm runner cache slot guarded by `Mutex<Option<WarmCacheEntry<T>>>`.
///
/// Dropping a stale or cleared runner always happens *outside* the mutex lock, and
/// [`Self::take_matching_or_evict`] drops any mismatched runner *before* returning `None` so
/// rebuild paths never hold two multi-GiB GPU pipelines resident at the same time.
pub struct WarmRunnerCache<T> {
    inner: Mutex<Option<WarmCacheEntry<T>>>,
}

impl<T> Default for WarmRunnerCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> WarmRunnerCache<T> {
    pub const fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    /// Returns `true` when a warm runner is currently cached (either on GPU or in host RAM).
    pub fn is_occupied(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Returns the current [`WarmResidency`] tier if a runner is cached.
    pub fn residency(&self) -> Option<WarmResidency> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|entry| entry.residency)
    }

    /// Returns the monotonic last-use sequence number for LRU host-RAM eviction, if occupied.
    pub fn last_used_seq(&self) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|entry| entry.last_used_seq)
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
        let entry = guard.as_mut()?;
        on_demote(&mut entry.value);
        entry.residency = WarmResidency::HostRam;
        entry.last_used_seq = next_warm_use_seq();
        Some(entry.key.device)
    }

    /// Promote a host-RAM resident runner back to [`WarmResidency::Gpu`] without rebuilding it.
    pub fn promote_to_gpu(&self) -> Option<i32> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.as_mut()?;
        entry.residency = WarmResidency::Gpu;
        entry.last_used_seq = next_warm_use_seq();
        Some(entry.key.device)
    }

    /// Returns a clone of the cached [`WarmRunnerKey`], if occupied.
    pub fn cached_key(&self) -> Option<WarmRunnerKey> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|entry| entry.key.clone())
    }

    /// Evicts and drops the cached runner immediately (outside the lock).
    /// Returns the evicted entry's GPU device ordinal if a runner was present.
    pub fn clear(&self) -> Option<i32> {
        let evicted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        let device = evicted.as_ref().map(|entry| entry.key.device);
        drop(evicted);
        device
    }

    /// Takes the cached runner if its key equals `key`.
    ///
    /// If a runner is cached under a *different* key, it is evicted and dropped outside the lock
    /// before returning `(None, Some(evicted_device))` so callers can reclaim CUDA driver room
    /// prior to constructing the replacement runner.
    pub fn take_matching_or_evict(&self, key: &WarmRunnerKey) -> (Option<T>, Option<i32>) {
        let (matched, stale) = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                Some(entry) if &entry.key == key => (guard.take().map(|e| e.value), None),
                Some(_) => (None, guard.take()),
                None => (None, None),
            }
        };
        let evicted_device = stale.as_ref().map(|entry| entry.key.device);
        drop(stale);
        (matched, evicted_device)
    }

    /// Stores a warm runner under `key` at [`WarmResidency::Gpu`], dropping any previous entry
    /// outside the lock.
    pub fn insert(&self, key: WarmRunnerKey, value: T) {
        let previous = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.replace(WarmCacheEntry {
                key,
                value,
                residency: WarmResidency::Gpu,
                last_used_seq: next_warm_use_seq(),
            })
        };
        drop(previous);
    }
}

impl<T> Drop for WarmRunnerCache<T> {
    fn drop(&mut self) {
        if let Ok(slot) = self.inner.get_mut() {
            *slot = None;
        }
    }
}

/// Unified resident GPU runner enum cached on `LoadedConstruction` under `--features cuda`.
#[cfg(feature = "cuda")]
pub(crate) enum WarmRunner {
    Flux2(Box<crate::flux2_app::WarmFlux2Runner>),
    Sdxl(Box<crate::sdxl_app::WarmSdxlRunner>),
    PH3Image(Box<crate::p_h3_image_app::WarmPH3ImageRunner>),
    QwenImage2(Box<crate::qwen_image_2_app::WarmQwenImage2Runner>),
    Flux3Klein(Box<crate::flux3_klein_app::WarmFlux3KleinRunner>),
    Krea2(Box<crate::krea2_app::WarmKrea2Runner>),
    MossImage(Box<crate::moss_image_app::WarmMossImageRunner>),
    Fibo2(Box<crate::fibo2_app::WarmFibo2Runner>),
    MinimaxH3Image(Box<crate::minimax_h3_image_app::WarmMinimaxH3ImageRunner>),
    MinimaxH3(Box<crate::minimax_h3_app::WarmMinimaxH3Runner>),
    Ltx25(Box<crate::ltx25_app::WarmLtx25Runner>),
    RelayVsr(Box<crate::relayvsr_app::WarmRelayVsrRunner>),
    BiRefNet(Box<crate::birefnet_app::WarmBiRefNetRunner>),
    UpscaleDat2(Box<crate::upscale_dat2_app::WarmUpscaleDat2Runner>),
    Anima(Box<crate::anima_app::WarmAnimaRunner>),
}

#[cfg(feature = "cuda")]
impl WarmRunner {
    /// Release non-`varena` GPU ephemeral activation caches, scratch slabs (`cuMemAlloc`),
    /// conv/LoRA scratch buffers, and captured `CUgraphExec`s across EVERY warm runner variant
    /// when demoting to host RAM, so `varena::reclaim_idle` returns ~100% of GPU VRAM while
    /// pre-packed weight regions (`CheckpointRegionSource`) remain resident in host RAM.
    pub(crate) fn release_gpu_ephemera(&mut self) {
        match self {
            Self::Flux2(r) => r.release_gpu_ephemera(),
            Self::Sdxl(r) => r.release_gpu_ephemera(),
            Self::PH3Image(r) => r.release_gpu_ephemera(),
            Self::QwenImage2(r) => r.release_gpu_ephemera(),
            Self::Flux3Klein(r) => r.release_gpu_ephemera(),
            Self::Krea2(r) => r.release_gpu_ephemera(),
            Self::MossImage(r) => r.release_gpu_ephemera(),
            Self::Fibo2(r) => r.release_gpu_ephemera(),
            Self::MinimaxH3Image(r) => r.release_gpu_ephemera(),
            Self::MinimaxH3(r) => r.release_gpu_ephemera(),
            Self::Ltx25(r) => r.release_gpu_ephemera(),
            Self::RelayVsr(r) => r.release_gpu_ephemera(),
            Self::BiRefNet(r) => r.release_gpu_ephemera(),
            Self::UpscaleDat2(r) => r.release_gpu_ephemera(),
            Self::Anima(r) => r.release_gpu_ephemera(),
        }
    }
}

/// Type alias for the warm runner cache slot carried on `LoadedConstruction`.
#[cfg(feature = "cuda")]
pub(crate) type ConstructionWarmCache = WarmRunnerCache<WarmRunner>;

/// Type alias for the warm runner cache slot when built without `--features cuda`
/// (preserves identical unload / `Map(Level::Ram)` / key-invalidation lifecycle on CPU builds).
#[cfg(not(feature = "cuda"))]
pub(crate) type ConstructionWarmCache = WarmRunnerCache<()>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use strassen::kernels::QuantLane;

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

    fn base_key() -> WarmRunnerKey {
        WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_adapter(WarmAdapterKey::new(
            "turbo_lora",
            "sha-adapter-a",
            "fun_acc_pdd",
            1.0,
        ))
        .with_flag("turbo", "true")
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

        // 5. Turbo flag flip invalidates.
        let diff_turbo = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_adapter(WarmAdapterKey::new(
            "turbo_lora",
            "sha-adapter-a",
            "fun_acc_pdd",
            1.0,
        ))
        .with_flag("turbo", "false");
        assert_ne!(k, diff_turbo);

        // 6. Adapter / LoRA strength tweak invalidates.
        let diff_strength = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_adapter(WarmAdapterKey::new(
            "turbo_lora",
            "sha-adapter-a",
            "fun_acc_pdd",
            0.75,
        ))
        .with_flag("turbo", "true");
        assert_ne!(k, diff_strength);

        // 7. Adapter SHA change invalidates.
        let diff_adapter_sha = WarmRunnerKey::new(
            ModelFamily::QwenImage2,
            0,
            24 * 1024 * 1024 * 1024,
            "sha-primary-a",
            "sha-vae-a",
            QuantPolicy::auto(),
        )
        .with_adapter(WarmAdapterKey::new(
            "turbo_lora",
            "sha-adapter-b",
            "fun_acc_pdd",
            1.0,
        ))
        .with_flag("turbo", "true");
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

        use crate::birefnet_app::build_birefnet_warm_key;
        use crate::flux2_app::{Flux2LoraSlot, build_flux2_warm_key};
        use crate::flux3_klein_app::build_flux3_klein_warm_key;
        use crate::krea2_app::build_krea2_warm_key;
        use crate::ltx25_app::build_ltx25_warm_key;
        use crate::minimax_h3_app::{H3LoraRequest, MinimaxH3Request, build_minimax_h3_warm_key};
        use crate::minimax_h3_image_app::build_minimax_h3_image_warm_key;
        use crate::moss_image_app::build_moss_image_warm_key;
        use crate::p_h3_image_app::build_p_h3_image_warm_key;
        use crate::qwen_image_2_app::{
            QwenImage2AdapterKind, QwenImage2AdapterSlot, build_qwen_image_2_warm_key,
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

        // 1. FLUX.2: turbo flip, LoRA SHA change, resolution change, quant policy change.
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
            &lora_a,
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
        assert_ne!(f2_turbo, f2_base, "FLUX.2 turbo toggle must invalidate key");
        assert_ne!(
            f2_turbo, f2_diff_lora,
            "FLUX.2 adapter SHA change must invalidate key"
        );

        // 2. Qwen-Image 2.1: turbo toggles FunAccPdd inclusion while keeping StandardLora.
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
        assert_eq!(q_turbo.adapters.len(), 2);
        assert_eq!(q_base.adapters.len(), 1);
        assert_ne!(q_turbo, q_base, "Qwen-Image 2.1 turbo toggle must invalidate key");

        // 3. MiniMax-H3 & Orbit: turbo, trunk switch, LoRA strength, adapter path, PDD-8 digest.
        let lora_path = dir.path().join("orb360.safetensors");
        fs::write(&lora_path, b"fake-orb360-weights").unwrap();
        let mut h3_req = MinimaxH3Request::from_payload(
            &serde_json::json!({ "prompt": "a glass sphere", "turbo": true }),
            "generate",
            &BTreeMap::new(),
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
        // Same parameters produce identical key.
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

        // Changing LoRA strength invalidates!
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
        assert_ne!(
            h3_k1, h3_k_strength,
            "MiniMax-H3 LoRA strength change must invalidate key"
        );

        // Flipping turbo invalidates!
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
        assert_ne!(h3_k1, h3_k_base, "MiniMax-H3 turbo flip must invalidate key");

        // Changing PDD-8 checkpoint SHA invalidates!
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
        assert_ne!(
            h3_k1, h3_k_pdd8,
            "MiniMax-H3 PDD-8 SHA change must invalidate key"
        );

        // Switching trunk (`fl2va` -> `ref2va`) invalidates!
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

        // 4. Verify remaining app key builders enforce companion / quant / device isolation.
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
            crate::fibo2_app::build_fibo2_warm_key(0, 24 << 30, "dev-sha", "v", &[], QuantPolicy::auto()),
            crate::fibo2_app::build_fibo2_warm_key(0, 24 << 30, "turbo-sha", "v", &[], QuantPolicy::auto()),
        );
        assert_ne!(
            crate::fibo2_app::build_fibo2_warm_key(
                0,
                24 << 30,
                "dev-sha",
                "v",
                &[("style".to_owned(), "lora-1".to_owned())],
                QuantPolicy::auto(),
            ),
            crate::fibo2_app::build_fibo2_warm_key(
                0,
                24 << 30,
                "dev-sha",
                "v",
                &[("style".to_owned(), "lora-2".to_owned())],
                QuantPolicy::auto(),
            ),
        );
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
}
