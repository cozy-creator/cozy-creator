//! Lightweight multi-GPU model/gang residency index and direct `varena::GpuMemoryManager`
//! bridge for `cozy-runtime`.
//!
//! **Single VRAM authority (`var-043`):** `varena::GpuMemoryManager` is the sole authority for
//! VRAM budgets, 2 MiB VMM allocations, `ReclaimHook`s (cuDNN scratch, `cuDeviceGraphMemTrim`,
//! engine `GraphCache`, `SharedFlux2VaeCache`, idle `cozy-llama` sidecars), and the 4-rung
//! `reclaim()` ladder. This module holds ONLY node-wide multi-GPU model residency metadata
//! (for `TePlacementRouter`, `Map` replies, and multi-GPU Ulysses gang reservations) and thin
//! calls straight into `varena::GpuMemoryManager`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::llm_client::LlmMemorySnapshot;

/// Fallback physical driver/runtime reserve (`384 MiB`, matching
/// `varena::FALLBACK_PHYSICAL_RESERVE_BYTES`) used only before `varena::GpuMemoryManager` has
/// measured the live CUDA/cuBLAS/cuDNN baseline overhead (`var-048`).
pub const DEFAULT_DRIVER_OVERHEAD_BYTES: u64 = varena::FALLBACK_PHYSICAL_RESERVE_BYTES as u64;

/// Residency tier of a tracked model construction on one physical GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelResidencyTier {
    Gpu,
    HostRam,
    Cold,
}

/// Per-model residency record tracked across concurrent lanes on one GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelVramRecord {
    pub name: String,
    pub residency: ModelResidencyTier,
    pub weight_vram_bytes: u64,
    pub verified_peak_vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub last_used_seq: u64,
    pub active_leases: u32,
}

/// Provenance of tracked `cozy-llama` sidecar memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LlmMemorySource {
    #[default]
    None,
    RpcSnapshot,
    LoadFacts,
    NvmlFallback,
}

/// Authoritative per-GPU residency state of the owned `cozy-llama` sidecar.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlmSidecarResidency {
    pub vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub active_allocations: u64,
    pub loaded_constructions: u64,
    pub in_flight: bool,
    pub source: LlmMemorySource,
}

/// Immediately reconcile `varena`'s single-authority `ExternalVramKind::InProcessLlmGrant` charge
/// against `vram_bytes` (`0` clears the grant via `credit_external_vram` so post-reclaim
/// `try_reserve_vram_no_reclaim_on_stream` retries immediately see freed headroom).
/// Returns the number of external VRAM bytes released (`prev.saturating_sub(vram_bytes)`).
#[cfg(feature = "cuda")]
pub(crate) fn reconcile_varena_external_llm_charge(
    mgr: &varena::GpuMemoryManager,
    vram_bytes: u64,
) -> u64 {
    let prev = mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant);
    if vram_bytes > 0 {
        mgr.debit_external_vram(
            varena::ExternalVramKind::InProcessLlmGrant,
            0,
            vram_bytes,
        );
    } else {
        let _ = mgr.credit_external_vram(varena::ExternalVramKind::InProcessLlmGrant, 0);
    }
    prev.saturating_sub(vram_bytes)
}

/// Point-in-time residency breakdown for one physical GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuResidencySnapshot {
    pub gpu_id: i32,
    pub total_vram_bytes: u64,
    pub software_cap_bytes: Option<u64>,
    pub effective_capacity_bytes: u64,
    pub driver_overhead_bytes: u64,
    pub usable_capacity_bytes: u64,
    pub model_weight_vram_bytes: u64,
    pub llm_sidecar_vram_bytes: u64,
    pub llm_sidecar_host_ram_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub accounted_used_vram_bytes: u64,
    pub accounted_free_vram_bytes: u64,
    pub host_ram_models_bytes: u64,
    pub gpu_model_count: usize,
    pub host_ram_model_count: usize,
}

/// Error returned when a multi-GPU gang floor reservation cannot fit on a target GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsufficientVram {
    pub gpu_id: i32,
    pub needed_bytes: u64,
    pub usable_capacity_bytes: u64,
    pub shortfall_bytes: u64,
    pub snapshot: GpuResidencySnapshot,
}

impl fmt::Display for InsufficientVram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "insufficient VRAM on GPU {}: need {} MiB, usable {} MiB, shortfall {} MiB",
            self.gpu_id,
            self.needed_bytes >> 20,
            self.usable_capacity_bytes >> 20,
            self.shortfall_bytes >> 20,
        )
    }
}

impl std::error::Error for InsufficientVram {}

#[derive(Debug, Clone)]
struct ActiveReservation {
    bytes: u64,
}

struct DeviceResidencyState {
    total_vram_bytes: u64,
    software_cap_bytes: Option<u64>,
    driver_overhead_bytes: u64,
    models: BTreeMap<String, ModelVramRecord>,
    llm: LlmSidecarResidency,
    next_reservation_id: u64,
    reservations: BTreeMap<u64, ActiveReservation>,
}

impl DeviceResidencyState {
    fn effective_capacity_bytes(&self) -> u64 {
        match self.software_cap_bytes.filter(|&cap| cap > 0) {
            Some(cap) if self.total_vram_bytes > 0 => self.total_vram_bytes.min(cap),
            Some(cap) => cap,
            None => self.total_vram_bytes,
        }
    }

    fn snapshot(&self, gpu_id: i32) -> GpuResidencySnapshot {
        let mut effective_capacity_bytes = self.effective_capacity_bytes();
        let mut driver_overhead_bytes = self.driver_overhead_bytes;
        let mut usable_capacity_bytes =
            effective_capacity_bytes.saturating_sub(driver_overhead_bytes);

        // Single VRAM authority (`var-043` / `var-048`): reconcile capacity directly against the
        // live `varena::GpuMemoryManager` (including measured library baseline + external VRAM
        // debits + `--vram-cap`) so `GpuDeviceResidency` never diverges from `varena`.
        #[cfg(feature = "cuda")]
        if let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) {
            let st = mgr.stats();
            driver_overhead_bytes =
                (st.baseline_overhead_bytes.saturating_add(st.physical_reserve_bytes)) as u64;
            // `mgr.usable_capacity_bytes()` already subtracts `InProcessLlmGrant`, whereas
            // `GpuResidencySnapshot` subtracts `llm_sidecar_vram_bytes` below — add the current
            // `InProcessLlmGrant` charge back so the LLM sidecar is never double-subtracted.
            let llm_grant =
                mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant);
            let v_usable = (st.usable_capacity_bytes as u64).saturating_add(llm_grant);
            usable_capacity_bytes = if usable_capacity_bytes > 0 {
                usable_capacity_bytes.min(v_usable)
            } else {
                v_usable
            };
            if effective_capacity_bytes == 0 {
                effective_capacity_bytes = (mgr
                    .effective_ceiling_bytes()
                    .saturating_add(st.physical_reserve_bytes))
                    as u64;
            }
        } else if effective_capacity_bytes == 0
            && let Some(nvml_total) = varena::query_nvml_total_bytes(gpu_id)
        {
            let cap = self.software_cap_bytes.filter(|&c| c > 0);
            effective_capacity_bytes = match cap {
                Some(c) => nvml_total.min(c),
                None => nvml_total,
            };
            usable_capacity_bytes = varena::measured_usable_vram_bytes(
                usize::try_from(nvml_total).unwrap_or(usize::MAX),
                0,
                usize::try_from(driver_overhead_bytes).unwrap_or(usize::MAX),
                cap.and_then(|c| usize::try_from(c).ok()),
            ) as u64;
        }

        let mut model_weight_vram_bytes = 0u64;
        let mut host_ram_models_bytes = 0u64;
        let mut gpu_model_count = 0usize;
        let mut host_ram_model_count = 0usize;
        for m in self.models.values() {
            match m.residency {
                ModelResidencyTier::Gpu => {
                    model_weight_vram_bytes =
                        model_weight_vram_bytes.saturating_add(m.weight_vram_bytes);
                    host_ram_models_bytes = host_ram_models_bytes.saturating_add(m.host_ram_bytes);
                    gpu_model_count += 1;
                }
                ModelResidencyTier::HostRam => {
                    host_ram_models_bytes = host_ram_models_bytes.saturating_add(m.host_ram_bytes);
                    host_ram_model_count += 1;
                }
                ModelResidencyTier::Cold => {}
            }
        }
        let llm_sidecar_vram_bytes = self.llm.vram_bytes;
        let reserved_vram_bytes = self
            .reservations
            .values()
            .map(|r| r.bytes)
            .fold(0u64, u64::saturating_add);
        let accounted_used_vram_bytes = model_weight_vram_bytes
            .saturating_add(llm_sidecar_vram_bytes)
            .saturating_add(reserved_vram_bytes);
        let accounted_free_vram_bytes =
            usable_capacity_bytes.saturating_sub(accounted_used_vram_bytes);
        GpuResidencySnapshot {
            gpu_id,
            total_vram_bytes: self.total_vram_bytes,
            software_cap_bytes: self.software_cap_bytes,
            effective_capacity_bytes,
            driver_overhead_bytes,
            usable_capacity_bytes,
            model_weight_vram_bytes,
            llm_sidecar_vram_bytes,
            llm_sidecar_host_ram_bytes: self.llm.host_ram_bytes,
            reserved_vram_bytes,
            accounted_used_vram_bytes,
            accounted_free_vram_bytes,
            host_ram_models_bytes,
            gpu_model_count,
            host_ram_model_count,
        }
    }
}

/// Per-GPU model & gang-reservation metadata view (all actual VRAM management lives in `varena::GpuMemoryManager`).
pub struct GpuDeviceResidency {
    gpu_id: i32,
    state: Mutex<DeviceResidencyState>,
}

impl GpuDeviceResidency {
    pub fn new(gpu_id: i32, total_vram_bytes: u64) -> Self {
        Self {
            gpu_id,
            state: Mutex::new(DeviceResidencyState {
                total_vram_bytes,
                software_cap_bytes: None,
                driver_overhead_bytes: DEFAULT_DRIVER_OVERHEAD_BYTES,
                models: BTreeMap::new(),
                llm: LlmSidecarResidency::default(),
                next_reservation_id: 1,
                reservations: BTreeMap::new(),
            }),
        }
    }

    #[inline]
    pub fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    pub fn total_vram_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_vram_bytes
    }

    pub fn effective_capacity_bytes(&self) -> u64 {
        self.snapshot().effective_capacity_bytes
    }

    /// Deterministically select one of `varena`'s 4 execution regimes (`FullResident`,
    /// `DoubleBuffered`, `SingleBlock`, `TiledFallback`) against this GPU's authoritative usable
    /// VRAM budget.
    pub fn select_regime(&self, mut input: varena::RegimeInput) -> varena::RegimeDecision {
        if input.usable_vram_bytes == 0 {
            input.usable_vram_bytes =
                usize::try_from(self.snapshot().usable_capacity_bytes).unwrap_or(usize::MAX);
        }
        varena::select_regime(input)
    }

    pub fn init_physical_total_vram_bytes(&self, total_vram_bytes: u64) {
        if total_vram_bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.total_vram_bytes == 0 {
            st.total_vram_bytes = total_vram_bytes;
        }
    }

    pub fn set_software_vram_cap(&self, cap_bytes: Option<u64>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.software_cap_bytes = cap_bytes.filter(|&c| c > 0);
        #[cfg(feature = "cuda")]
        if let Some(mgr) = varena::GpuMemoryManager::get(self.gpu_id) {
            mgr.set_vram_cap(st.software_cap_bytes.and_then(|c| usize::try_from(c).ok()));
        }
    }

    pub fn snapshot(&self) -> GpuResidencySnapshot {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot(self.gpu_id)
    }

    pub fn upsert_model(&self, record: ModelVramRecord) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.models.insert(record.name.clone(), record);
    }

    pub fn set_model_residency(
        &self,
        name: &str,
        residency: ModelResidencyTier,
        weight_vram_bytes: u64,
        verified_peak_vram_bytes: u64,
        host_ram_bytes: u64,
        last_used_seq: u64,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let active_leases = st.models.get(name).map_or(0, |m| m.active_leases);
        st.models.insert(
            name.to_owned(),
            ModelVramRecord {
                name: name.to_owned(),
                residency,
                weight_vram_bytes: if residency == ModelResidencyTier::Gpu {
                    weight_vram_bytes
                } else {
                    0
                },
                verified_peak_vram_bytes,
                host_ram_bytes: if residency == ModelResidencyTier::Cold {
                    0
                } else {
                    host_ram_bytes
                },
                last_used_seq,
                active_leases,
            },
        );
    }

    pub fn remove_model(&self, name: &str) -> Option<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .remove(name)
    }

    pub fn model(&self, name: &str) -> Option<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .get(name)
            .cloned()
    }

    pub fn models(&self) -> Vec<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .values()
            .cloned()
            .collect()
    }

    pub fn has_active_model_leases(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .values()
            .any(|m| m.active_leases > 0)
    }

    pub fn acquire_model_lease(self: &Arc<Self>, name: &str) -> ModelLeaseGuard {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st
            .models
            .entry(name.to_owned())
            .or_insert_with(|| ModelVramRecord {
                name: name.to_owned(),
                residency: ModelResidencyTier::Cold,
                weight_vram_bytes: 0,
                verified_peak_vram_bytes: 0,
                host_ram_bytes: 0,
                last_used_seq: 0,
                active_leases: 0,
            });
        entry.active_leases = entry.active_leases.saturating_add(1);
        ModelLeaseGuard {
            ctx: Arc::clone(self),
            name: name.to_owned(),
        }
    }

    pub fn update_llm_residency(&self, residency: LlmSidecarResidency) {
        #[cfg(feature = "cuda")]
        let vram_bytes = residency.vram_bytes;
        self.state.lock().unwrap_or_else(|e| e.into_inner()).llm = residency;
        // Account the LLM sidecar / in-process LLM grant inside `varena::GpuMemoryManager`'s
        // single device-level table so `--vram-cap` covers the whole device (`var-048`).
        #[cfg(feature = "cuda")]
        if let Some(mgr) = varena::GpuMemoryManager::get(self.gpu_id) {
            let _ = reconcile_varena_external_llm_charge(&mgr, vram_bytes);
        }
    }

    pub fn update_llm_from_rpc_snapshot(&self, snap: &LlmMemorySnapshot, in_flight: bool) {
        let vram_bytes = snap.authoritative_vram_bytes().unwrap_or(0);
        let active_allocations = snap.allocator.as_ref().map_or(0, |a| a.active_allocations);
        let host_ram_bytes = snap.host_rss_bytes.unwrap_or(0);
        self.update_llm_residency(LlmSidecarResidency {
            vram_bytes,
            host_ram_bytes,
            active_allocations,
            loaded_constructions: snap.loaded_constructions,
            in_flight,
            source: LlmMemorySource::RpcSnapshot,
        });
    }

    pub fn llm_residency(&self) -> LlmSidecarResidency {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .llm
            .clone()
    }

    pub fn try_reserve_floor(
        self: &Arc<Self>,
        bytes: u64,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let snap = st.snapshot(self.gpu_id);
        let effective_usable = snap.usable_capacity_bytes;
        // Count non-evictable held bytes: active reservations + active-leased models + in-flight LLM.
        // Idle unleased models and idle LLM are reclaimable by `varena::GpuMemoryManager`.
        let pinned_models: u64 = st
            .models
            .values()
            .filter(|m| {
                m.residency == ModelResidencyTier::Gpu
                    && m.active_leases > 0
                    && !protected_models.contains(&m.name)
            })
            .map(|m| m.weight_vram_bytes)
            .fold(0u64, u64::saturating_add);
        let pinned_llm = if st.llm.in_flight {
            st.llm.vram_bytes
        } else {
            0
        };
        let non_evictable = snap
            .reserved_vram_bytes
            .saturating_add(pinned_models)
            .saturating_add(pinned_llm);
        let available = effective_usable.saturating_sub(non_evictable);
        // Fail closed whenever capacity is unknown (`effective_usable == 0`) or insufficient
        // (`bytes > available`) — never silently bypass admission on unknown capacity (#11).
        if bytes > 0 && (effective_usable == 0 || bytes > available) {
            return Err(InsufficientVram {
                gpu_id: self.gpu_id,
                needed_bytes: bytes,
                usable_capacity_bytes: effective_usable,
                shortfall_bytes: bytes.saturating_sub(available),
                snapshot: snap,
            });
        }
        let id = st.next_reservation_id;
        st.next_reservation_id += 1;
        st.reservations.insert(id, ActiveReservation { bytes });
        Ok(VramReservationGuard {
            ctx: Arc::clone(self),
            id,
        })
    }
}

/// RAII lease preventing sibling demotion while a model is actively running.
pub struct ModelLeaseGuard {
    ctx: Arc<GpuDeviceResidency>,
    name: String,
}

impl Drop for ModelLeaseGuard {
    fn drop(&mut self) {
        let mut st = self.ctx.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = st.models.get_mut(&self.name) {
            m.active_leases = m.active_leases.saturating_sub(1);
        }
    }
}

/// RAII single-GPU floor reservation guard.
pub struct VramReservationGuard {
    ctx: Arc<GpuDeviceResidency>,
    id: u64,
}

impl Drop for VramReservationGuard {
    fn drop(&mut self) {
        let mut st = self.ctx.state.lock().unwrap_or_else(|e| e.into_inner());
        st.reservations.remove(&self.id);
    }
}

/// RAII atomic multi-GPU Ulysses gang floor reservation.
pub struct GangVramReservation {
    guards: Vec<VramReservationGuard>,
}

impl GangVramReservation {
    pub fn gpu_count(&self) -> usize {
        self.guards.len()
    }
}

/// Node-wide multi-GPU residency index coordinating per-GPU [`GpuDeviceResidency`] records
/// (`0..N-1`) and multi-GPU Ulysses gang reservations.
pub struct NodeGpuResidency {
    devices: RwLock<BTreeMap<i32, Arc<GpuDeviceResidency>>>,
    host_ram_budget_bytes: AtomicU64,
}

impl Default for NodeGpuResidency {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeGpuResidency {
    pub fn new() -> Self {
        let budget = varena::global_pinned_host_budget().limit_bytes() as u64;
        Self::with_host_ram_budget_bytes(budget)
    }

    pub fn with_host_ram_budget_bytes(host_ram_budget_bytes: u64) -> Self {
        Self {
            devices: RwLock::new(BTreeMap::new()),
            host_ram_budget_bytes: AtomicU64::new(host_ram_budget_bytes),
        }
    }

    pub fn host_ram_budget_bytes(&self) -> u64 {
        self.host_ram_budget_bytes.load(Ordering::Acquire)
    }

    pub fn set_host_ram_budget_bytes(&self, bytes: u64) {
        self.host_ram_budget_bytes.store(bytes, Ordering::Release);
    }

    pub fn get_or_create_device(
        &self,
        gpu_id: i32,
        total_vram_bytes: u64,
    ) -> Arc<GpuDeviceResidency> {
        if let Some(existing) = self
            .devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&gpu_id)
            .cloned()
        {
            if total_vram_bytes > 0 && existing.total_vram_bytes() == 0 {
                existing.init_physical_total_vram_bytes(total_vram_bytes);
            }
            return existing;
        }
        let mut map = self.devices.write().unwrap_or_else(|e| e.into_inner());
        let ctx = map
            .entry(gpu_id)
            .or_insert_with(|| Arc::new(GpuDeviceResidency::new(gpu_id, total_vram_bytes)));
        if total_vram_bytes > 0 && ctx.total_vram_bytes() == 0 {
            ctx.init_physical_total_vram_bytes(total_vram_bytes);
        }
        Arc::clone(ctx)
    }

    pub fn device(&self, gpu_id: i32) -> Option<Arc<GpuDeviceResidency>> {
        self.devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&gpu_id)
            .cloned()
    }

    pub fn device_contexts(&self) -> Vec<Arc<GpuDeviceResidency>> {
        self.devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect()
    }

    pub fn try_reserve(
        &self,
        gpu_id: i32,
        bytes: u64,
        _owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let ctx = self.get_or_create_device(gpu_id, 0);
        ctx.try_reserve_floor(bytes, protected_models)
    }

    pub fn reserve_gang(
        &self,
        gpu_ids: &[i32],
        bytes_per_gpu: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        let reqs: Vec<(i32, u64)> = gpu_ids.iter().map(|&id| (id, bytes_per_gpu)).collect();
        self.reserve_gang_floor_per_gpu(&reqs, owner, protected_models)
    }

    pub fn reserve_gang_floor_per_gpu(
        &self,
        gpu_requirements: &[(i32, u64)],
        _owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        let mut by_gpu: BTreeMap<i32, u64> = BTreeMap::new();
        for &(gpu_id, bytes) in gpu_requirements {
            by_gpu
                .entry(gpu_id)
                .and_modify(|e| *e = (*e).max(bytes))
                .or_insert(bytes);
        }
        let mut guards = Vec::with_capacity(by_gpu.len());
        for (gpu_id, bytes) in by_gpu {
            let ctx = self.get_or_create_device(gpu_id, 0);
            match ctx.try_reserve_floor(bytes, protected_models) {
                Ok(g) => guards.push(g),
                Err(err) => {
                    drop(guards);
                    return Err(err);
                }
            }
        }
        Ok(GangVramReservation { guards })
    }
}

// ---------------------------------------------------------------------------
// Direct `varena::GpuMemoryManager` VRAM query & reclaim helpers
// ---------------------------------------------------------------------------

/// Cap-aware effective free VRAM calculation.
pub(crate) fn effective_free_vram_bytes(
    physical_free: u64,
    physical_total: u64,
    software_cap_bytes: Option<u64>,
    fallback_used_bytes: u64,
) -> u64 {
    let Some(cap) = software_cap_bytes.filter(|&c| c > 0) else {
        return physical_free;
    };
    let used_on_device = if physical_total > 0 {
        physical_total.saturating_sub(physical_free)
    } else {
        fallback_used_bytes
    };
    physical_free.min(cap.saturating_sub(used_on_device))
}

/// Query cap-aware free GPU VRAM bytes on `gpu_id` (`min(driver_free, cap_remaining)`):
/// ALWAYS consults an open `varena::GpuMemoryManager::free_bytes()` first so `--vram-cap` and
/// external VRAM debits are never bypassed by reading raw NVML free memory alone (`var-048`).
#[cfg(feature = "cuda")]
pub(crate) fn query_cuda_free_vram_bytes(gpu_id: i32) -> Option<u64> {
    if gpu_id < 0 {
        return None;
    }
    if let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) {
        return Some(mgr.free_bytes() as u64);
    }
    varena::device_free_bytes(gpu_id)
}

/// Rung-1 zero-sync fast trim on `gpu_id`: polls already-completed 2 MiB `PersistentPool` slabs
/// and invokes `ZeroCost` hooks (`cuDeviceGraphMemTrim`) — ZERO `ctx_synchronize()`, NEVER
/// evicting resident weights or warm cuDNN/LoRA caches (`var-048`).
pub(crate) fn trim_gpu_fast(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        varena::GpuMemoryManager::get(gpu_id)
            .and_then(|m| m.trim_fast().ok())
            .unwrap_or(0) as u64
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Ensure at least `min_free_bytes` are free on `gpu_id` via `varena::GpuMemoryManager`, strictly
/// obeying `vram_cap_bytes` (`min(driver_free, cap_remaining)`) and reclaiming ONLY the exact
/// aligned shortfall needed (`var-048`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn ensure_free_vram(gpu_id: i32, min_free_bytes: u64) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return 0;
        };
        let target = usize::try_from(min_free_bytes).unwrap_or(usize::MAX);
        mgr.ensure_free_vram(target).unwrap_or(0) as u64
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpu_id, min_free_bytes);
        0
    }
}

/// Reclaim zero-cost Rung-1 completed slabs after runner eviction (no hardcoded headroom cliff;
/// demand allocations trigger exact shortfall-sized `reclaim()` when needed, `var-048`).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn reclaim_after_eviction(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        trim_gpu_fast(gpu_id)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Shortfall-bounded 4-rung reclaim on `gpu_id`: runs Rung-1 zero-sync `trim_fast()` when
/// `shortfall_bytes == 0`, otherwise asks `varena::GpuMemoryManager::reclaim(aligned)` for ONLY
/// the exact aligned shortfall needed (never `usize::MAX`, `var-048`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn reclaim_device_shortfall(gpu_id: i32, shortfall_bytes: u64) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return 0;
        };
        if shortfall_bytes == 0 {
            return mgr.trim_fast().unwrap_or(0) as u64;
        }
        let gran = mgr.granularity().max(1);
        let raw = usize::try_from(shortfall_bytes).unwrap_or_else(|_| mgr.tracked_resident_bytes());
        let rem = raw % gran;
        let aligned = if rem == 0 {
            raw
        } else {
            raw.saturating_add(gran - rem)
        };
        mgr.reclaim(aligned)
            .map_or(0, |r| r.reclaimed_bytes as u64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpu_id, shortfall_bytes);
        0
    }
}

/// Bounded idle reclaim on `gpu_id` for explicit unload/quiesce paths without issuing a blind
/// `reclaim(usize::MAX)` sweep that smashes cuDNN workspaces and `StepGraph` generations:
/// 1. Runs Rung-1 zero-sync `trim_fast()` (completed `PersistentPool` frees + graph mempool).
/// 2. If unpinned resident weight bytes remain, runs shortfall-bounded `reclaim(unpinned_weights)`
///    so Rung 2 evicts only idle unpinned weights without needlessly reaching Rung 3's cuDNN hook.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn reclaim_device_vram(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return 0;
        };
        let mut freed = mgr.trim_fast().unwrap_or(0) as u64;
        let st = mgr.stats();
        let unpinned_weights = st.weight_resident_bytes.saturating_sub(st.pinned_bytes);
        if unpinned_weights > 0 {
            freed = freed.saturating_add(
                mgr.reclaim(unpinned_weights)
                    .map_or(0, |r| r.reclaimed_bytes as u64),
            );
        }
        freed
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Check whether `varena::host_cache` admission has room to hold demoted VMM weights.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn pinned_host_backing_available_for_vmm(
    total_vmm_bytes: u64,
    unpinned_vmm_bytes: u64,
) -> bool {
    unpinned_vmm_bytes == 0
        || (usize::try_from(unpinned_vmm_bytes).is_ok_and(varena::live_host_admission_allows)
            && usize::try_from(total_vmm_bytes)
                .is_ok_and(|total| varena::global_pinned_host_budget().limit_bytes() >= total))
}

/// Ensure headroom on `gpu_id` before spawning a `cozy-llama` sidecar by trimming idle slabs on
/// `varena::GpuMemoryManager`.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn ensure_cuda_peer_headroom_for_llm_spawn(
    gpu_id: i32,
    compute_headroom: impl FnOnce(u64) -> u64,
) {
    let total_vram = varena::query_nvml_total_bytes(gpu_id).unwrap_or(0);
    let headroom = compute_headroom(total_vram);
    let _ = ensure_free_vram(gpu_id, headroom);
}

/// Thin per-GPU probe/reclaimer for `llm_client` backed directly by `varena::GpuMemoryManager`.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) struct CudaDeviceVramReclaimer {
    gpu_id: i32,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl CudaDeviceVramReclaimer {
    pub(crate) fn new(gpu_id: i32) -> Self {
        Self { gpu_id }
    }

    pub(crate) fn query_free_bytes(&self) -> Option<u64> {
        query_cuda_free_vram_bytes(self.gpu_id)
    }

    pub(crate) fn reclaim_cuda_ephemera_for_llm_load(
        &self,
        incoming_engines: &[Arc<strassen::engine::Engine>],
        vram_host: Option<&Arc<dyn crate::llm_client::PreLlmVramHost>>,
    ) -> u64 {
        let mut freed = 0u64;
        for eng in incoming_engines {
            freed = freed.saturating_add(eng.release_ephemeral_buffers_reporting());
            let _ = eng.trim_device_graph_mempool();
            let _ = eng.release_cudnn_scratch();
        }
        freed = freed.saturating_add(trim_gpu_fast(self.gpu_id));
        if let Some(host) = vram_host {
            freed = freed.saturating_add(host.trim_ephemeral_pools(self.gpu_id));
        }
        freed
    }

    pub(crate) fn reclaim_device_shortfall_bytes(&self, shortfall_bytes: u64) -> u64 {
        reclaim_device_shortfall(self.gpu_id, shortfall_bytes)
    }
}

/// Register a `HookPriority::WarmCache` `varena::ReclaimHook` for `SharedFlux2VaeCache` on
/// `gpu_id`'s `GpuMemoryManager` so Rung 2 automatically evicts cached VAE weights on pressure.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn register_shared_vae_reclaim_hook(
    mgr: &Arc<varena::GpuMemoryManager>,
    cache: crate::warm_cache::SharedFlux2VaeCache,
) -> varena::HookGuard {
    let gpu_id = mgr.device_ordinal();
    mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
        format!("gpu{gpu_id}:shared_flux2_vae"),
        varena::HookPriority::WarmCache,
        move |_| {
            let entries = cache.take_device(gpu_id);
            let mut freed = 0usize;
            for entry in entries {
                let ephem = entry.engine.release_ephemeral_buffers_reporting() as usize;
                let vmm = entry.engine.reclaim_own_vmm_weights() as usize;
                freed = freed.saturating_add(ephem).saturating_add(vmm);
                drop(entry);
            }
            freed
        },
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn try_reserve_floor_fails_closed_when_capacity_is_unknown() {
        // Negative/invalid ordinal has no NVML device and `total_vram_bytes == 0` -> unknown capacity.
        let dev = Arc::new(GpuDeviceResidency::new(-1, 0));
        let err = match dev.try_reserve_floor(256 * MIB, &BTreeSet::new()) {
            Ok(_) => panic!("unknown/zero capacity MUST fail closed, never silently bypass"),
            Err(e) => e,
        };
        assert_eq!(err.usable_capacity_bytes, 0);
        assert_eq!(err.needed_bytes, 256 * MIB);
        assert_eq!(err.shortfall_bytes, 256 * MIB);
    }

    #[test]
    fn device_select_regime_delegates_to_varena_with_authoritative_usable_vram() {
        let dev = Arc::new(GpuDeviceResidency::new(0, 6 * GIB));
        let input = varena::RegimeInput {
            usable_vram_bytes: 0,
            total_weight_bytes: (12 * GIB) as usize,
            pinned_weight_bytes: (1 * GIB) as usize,
            max_block_bytes: (400 * MIB) as usize,
            peak_activation_bytes: (1536 * MIB) as usize,
            tiled_activation_bytes: (256 * MIB) as usize,
        };
        let decision = dev.select_regime(input);
        assert_eq!(decision.regime, varena::ExecutionRegime::DoubleBuffered);
        assert!(decision.fits);
        assert_eq!(
            decision.usable_vram_bytes as u64,
            dev.snapshot().usable_capacity_bytes
        );
    }

    #[test]
    fn gpu_device_residency_llm_sidecar_is_never_double_subtracted() {
        let dev = Arc::new(GpuDeviceResidency::new(-1, 24 * GIB));
        dev.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 8 * GIB,
            host_ram_bytes: 0,
            active_allocations: 1,
            loaded_constructions: 1,
            in_flight: true,
            source: LlmMemorySource::RpcSnapshot,
        });
        let snap = dev.snapshot();
        assert_eq!(snap.usable_capacity_bytes, 24 * GIB - DEFAULT_DRIVER_OVERHEAD_BYTES);
        assert_eq!(snap.llm_sidecar_vram_bytes, 8 * GIB);
        assert_eq!(
            snap.accounted_free_vram_bytes,
            24 * GIB - DEFAULT_DRIVER_OVERHEAD_BYTES - 8 * GIB
        );
        // Active in-flight LLM reserves only 8 GiB once, so 15 GiB still fits!
        let _guard = dev
            .try_reserve_floor(15 * GIB, &BTreeSet::new())
            .expect("8 GiB in-flight LLM on 24 GiB GPU must leave >= 15 GiB available");
        // Clearing LLM residency restores full usable headroom immediately.
        drop(_guard);
        dev.update_llm_residency(LlmSidecarResidency::default());
        assert_eq!(
            dev.snapshot().accounted_free_vram_bytes,
            24 * GIB - DEFAULT_DRIVER_OVERHEAD_BYTES
        );
    }
}
