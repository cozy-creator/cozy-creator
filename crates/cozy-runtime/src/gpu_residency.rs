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

/// Lazily query the physical GPU UUID (`"GPU-..."` / `"MIG-..."`) for CUDA ordinal `gpu_id` via
/// `cuDeviceGetUuid` without retaining any primary context (matching `varena/src/backend.rs`).
pub fn query_physical_gpu_uuid(gpu_id: i32) -> Option<String> {
    if gpu_id < 0 { return None; }
    #[cfg(feature = "cuda")]
    {
        use std::sync::OnceLock;
        static UUID_CACHE: OnceLock<Mutex<BTreeMap<i32, Option<String>>>> = OnceLock::new();
        let cache = UUID_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
        if let Some(cached) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&gpu_id) {
            return cached.clone();
        }
        let uuid = strassen::internal::cuda_ffi::CudaDriver::load()
            .ok()
            .and_then(|drv| drv.device_get(gpu_id).ok().and_then(|d| drv.device_uuid(d).ok()))
            .filter(|u| is_hardware_gpu_uuid(u));
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(gpu_id, uuid.clone());
        uuid
    }
    #[cfg(not(feature = "cuda"))]
    { None }
}

fn is_hardware_gpu_uuid(uuid: &str) -> bool { uuid.starts_with("GPU-") || uuid.starts_with("MIG-") }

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
    /// Physical hardware UUID (`"GPU-..."` / `"MIG-..."`) when known, distinguishing physical
    /// devices from remapped local ordinals under `CUDA_VISIBLE_DEVICES`.
    pub gpu_uuid: Option<String>,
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

/// Explicit model weight/block footprint inputs for [`varena::select_regime`] (zero subtraction).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegimeWeightProfile {
    pub total_weight_bytes: u64,
    pub pinned_weight_bytes: u64,
    pub max_block_bytes: u64,
    pub tiled_activation_bytes: u64,
}

impl RegimeWeightProfile {
    pub fn to_regime_input(self, usable_vram_bytes: u64, peak_activation_bytes: u64) -> varena::RegimeInput {
        let sat = |b: u64| usize::try_from(b).unwrap_or(usize::MAX);
        let tiled = if self.tiled_activation_bytes > 0 { self.tiled_activation_bytes.min(peak_activation_bytes) } else { peak_activation_bytes };
        varena::RegimeInput {
            usable_vram_bytes: sat(usable_vram_bytes),
            total_weight_bytes: sat(self.total_weight_bytes),
            pinned_weight_bytes: sat(self.pinned_weight_bytes),
            max_block_bytes: sat(self.max_block_bytes),
            peak_activation_bytes: sat(peak_activation_bytes),
            tiled_activation_bytes: sat(tiled),
        }
    }
}

/// Round a positive byte size up to [`strassen::exec::VMM_PAGE_GRANULARITY_BYTES`] (2 MiB)
/// without overflowing.
pub(crate) fn vmm_align_saturating(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    strassen::exec::round_vmm_window(bytes).unwrap_or(u64::MAX)
}

/// Estimate non-zero per-rank `(peak_activation_bytes, min_activation_bytes)` working-set floors
/// from concrete request geometry (`DenoiseGeometry`) and model hidden dimension (zero `DryRun`,
/// zero hardcoded model names; always `>= VMM_PAGE_GRANULARITY_BYTES`).
pub fn estimate_invoke_activation_working_set(
    geometry: Option<strassen::DenoiseGeometry>,
    hidden_dim: usize,
    total_weight_bytes: u64,
    ranks: usize,
) -> (u64, u64) {
    let min_page = strassen::exec::VMM_PAGE_GRANULARITY_BYTES;
    if let Some(g) = geometry {
        let spatial = (u64::from(g.width).div_ceil(16).max(1))
            .saturating_mul(u64::from(g.height).div_ceil(16).max(1));
        let temporal = u64::from(g.frames).max(1).div_ceil(4).max(1);
        let tokens = u64::from(g.batch)
            .max(1)
            .saturating_mul(spatial)
            .saturating_mul(temporal)
            .saturating_add(u64::from(g.text_tokens))
            .saturating_add(u64::from(g.reference_tokens));
        let rank_tokens = tokens.div_ceil(ranks.max(1) as u64).max(1);
        let h = (hidden_dim as u64).max(256);
        // 8 concurrent BF16 live working tensors `[rank_tokens, h]` (residual + QKV/MLP ping-pong).
        let raw_peak = rank_tokens.saturating_mul(h).saturating_mul(16);
        let peak_vmm = vmm_align_saturating(raw_peak).max(min_page);
        let min_vmm = vmm_align_saturating(raw_peak.div_ceil(4)).max(min_page);
        (peak_vmm, min_vmm)
    } else {
        let max_default = 256 * 1024 * 1024;
        let raw = (total_weight_bytes / 16).clamp(min_page, max_default);
        let peak_vmm = vmm_align_saturating(raw).max(min_page);
        let min_vmm = vmm_align_saturating(raw.div_ceil(4)).max(min_page);
        (peak_vmm, min_vmm)
    }
}

/// Explicit per-invoke weight, block, and activation working-set inputs for live
/// `strassen::exec` + `varena` admission (zero `DryRun`, always non-zero working-set floor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveAdmissionSpec {
    pub total_weight_bytes: u64,
    pub pinned_weight_bytes: u64,
    pub block_vmm_bytes: Vec<u64>,
    pub peak_activation_bytes: u64,
    pub min_activation_bytes: u64,
    pub steps: usize,
}

/// Admitted optimistic lookahead residency plan and non-zero floor reservation for one GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveAdmissionDecision {
    pub gpu_id: i32,
    pub hardware_budget: strassen::exec::HardwareBudget,
    pub residency_mode: strassen::exec::ResidencyMode,
    pub varena_regime: varena::ExecutionRegime,
    pub min_floor_bytes: u64,
    pub peak_total_vram_bytes: u64,
    pub available_bytes: u64,
    pub pinned_prefix_blocks: usize,
    pub tail_ring_slots: usize,
    pub peak_activation_bytes: u64,
    pub min_activation_bytes: u64,
}

/// Upfront admission refusal emitted when device capacity is unknown/zero or the true minimum
/// viable memory floor (`pinned + largest_block + min_activation`) exceeds available VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveAdmissionRefusal {
    UnknownDeviceCapacity {
        gpu_id: i32,
    },
    ZeroUsableCapacity {
        gpu_id: i32,
    },
    InfeasibleFloor {
        gpu_id: i32,
        required_bytes: u64,
        available_bytes: u64,
        shortfall_bytes: u64,
        pinned_bytes: u64,
        largest_block_bytes: u64,
        min_activation_bytes: u64,
    },
}

/// Map a [`strassen::exec::ResidencyMode`] onto the corresponding [`varena::ExecutionRegime`].
pub fn residency_mode_to_varena_regime(mode: strassen::exec::ResidencyMode) -> varena::ExecutionRegime {
    match mode {
        strassen::exec::ResidencyMode::FullResident => varena::ExecutionRegime::FullResident,
        strassen::exec::ResidencyMode::PartialResidentPin { .. }
        | strassen::exec::ResidencyMode::FullDoubleBuffered { .. } => {
            varena::ExecutionRegime::DoubleBuffered
        }
        strassen::exec::ResidencyMode::SingleSlot => varena::ExecutionRegime::SingleBlock,
        strassen::exec::ResidencyMode::ActivationStriped { .. } => {
            varena::ExecutionRegime::TiledFallback
        }
    }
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
    gpu_uuid: Option<String>,
    total_vram_bytes: u64,
    software_cap_bytes: Option<u64>,
    driver_overhead_bytes: u64,
    models: BTreeMap<String, ModelVramRecord>,
    llm: LlmSidecarResidency,
    next_reservation_id: u64,
    reservations: BTreeMap<u64, ActiveReservation>,
}

impl DeviceResidencyState {
    fn non_evictable_bytes(&self, snap: &GpuResidencySnapshot, protected: &BTreeSet<String>) -> u64 {
        let pinned_models = self.models.values()
            .filter(|m| m.residency == ModelResidencyTier::Gpu && m.active_leases > 0 && !protected.contains(&m.name))
            .fold(0u64, |acc, m| acc.saturating_add(m.weight_vram_bytes));
        snap.reserved_vram_bytes
            .saturating_add(pinned_models)
            .saturating_add(if self.llm.in_flight { self.llm.vram_bytes } else { 0 })
    }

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
            gpu_uuid: self.gpu_uuid.clone(),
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
                gpu_uuid: query_physical_gpu_uuid(gpu_id),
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

    pub fn gpu_uuid(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).gpu_uuid.clone()
    }

    /// Record physical GPU UUID (`"GPU-..."` / `"MIG-..."`), never downgrading a real UUID to a placeholder.
    pub fn set_gpu_uuid(&self, uuid: impl Into<String>) {
        let candidate = uuid.into();
        let trimmed = candidate.trim();
        if trimmed.is_empty() { return; }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.gpu_uuid.as_deref().is_some_and(is_hardware_gpu_uuid) && !is_hardware_gpu_uuid(trimmed) {
            return;
        }
        st.gpu_uuid = Some(trimmed.to_owned());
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
    /// VRAM budget. Fails closed (`fits == false`) when usable capacity is `0` / unknown.
    pub fn select_regime(&self, mut input: varena::RegimeInput) -> varena::RegimeDecision {
        if input.usable_vram_bytes == 0 {
            input.usable_vram_bytes =
                usize::try_from(self.snapshot().usable_capacity_bytes).unwrap_or(usize::MAX);
        }
        if input.usable_vram_bytes == 0 {
            let req = input.pinned_weight_bytes.saturating_add(input.max_block_bytes).saturating_add(input.tiled_activation_bytes);
            return varena::RegimeDecision { regime: varena::ExecutionRegime::TiledFallback, required_bytes: req, usable_vram_bytes: 0, fits: false };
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

    pub fn has_active_lease(&self, name: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .get(name)
            .is_some_and(|m| m.active_leases > 0)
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

    /// Evaluate live non-zero `strassen::exec` lookahead admission against this GPU's live
    /// `varena`-reconciled capacity and active non-evictable holdings (`Zero DryRun`).
    ///
    /// Refuses upfront ONLY when device capacity is unknown/zero or the true minimum viable floor
    /// (`pinned + largest_block + min_activation`, strictly `> 0`) exceeds live available VRAM.
    /// Otherwise returns the optimistic fastest [`strassen::exec::ResidencyMode`] and exact
    /// non-zero `min_floor_bytes` to reserve before execution.
    pub fn evaluate_live_admission(
        &self,
        spec: &LiveAdmissionSpec,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<LiveAdmissionDecision, LiveAdmissionRefusal> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let snap = st.snapshot(self.gpu_id);
        if snap.effective_capacity_bytes == 0 {
            return Err(LiveAdmissionRefusal::UnknownDeviceCapacity {
                gpu_id: self.gpu_id,
            });
        }
        if snap.usable_capacity_bytes == 0 {
            return Err(LiveAdmissionRefusal::ZeroUsableCapacity {
                gpu_id: self.gpu_id,
            });
        }
        let non_evictable = st.non_evictable_bytes(&snap, protected_models);
        let available_bytes = snap.usable_capacity_bytes.saturating_sub(non_evictable);
        drop(st);

        let min_page = strassen::exec::VMM_PAGE_GRANULARITY_BYTES;
        let pinned_vmm = vmm_align_saturating(spec.pinned_weight_bytes);
        let peak_act_vmm = vmm_align_saturating(spec.peak_activation_bytes).max(min_page);
        let min_act_vmm = vmm_align_saturating(spec.min_activation_bytes)
            .max(min_page)
            .min(peak_act_vmm);
        let aligned_blocks: Vec<u64> = spec
            .block_vmm_bytes
            .iter()
            .map(|&b| vmm_align_saturating(b))
            .collect();

        let hardware_budget = strassen::exec::HardwareBudget {
            usable_vram_bytes: available_bytes,
            vram_cap_bytes: snap.software_cap_bytes.map(|c| c.min(available_bytes)),
            pcie_h2d_gbps: 25.0,
            steps: spec.steps.max(1),
            block_compute_ms_hint: 5.0,
        };

        let lookahead = strassen::exec::planner::select_lookahead_residency_mode(
            pinned_vmm,
            &aligned_blocks,
            peak_act_vmm,
            min_act_vmm,
            &hardware_budget,
        )
        .map_err(|err| match err {
            strassen::exec::PlanError::InfeasibleFloor {
                min_floor_bytes,
                cap_bytes,
                min_activation_bytes,
                largest_block_bytes,
                pinned_bytes,
            } => LiveAdmissionRefusal::InfeasibleFloor {
                gpu_id: self.gpu_id,
                required_bytes: min_floor_bytes,
                available_bytes: cap_bytes,
                shortfall_bytes: min_floor_bytes.saturating_sub(cap_bytes),
                pinned_bytes,
                largest_block_bytes,
                min_activation_bytes,
            },
            _ => {
                let largest = aligned_blocks.iter().copied().max().unwrap_or(0);
                let req = pinned_vmm
                    .saturating_add(largest)
                    .saturating_add(min_act_vmm);
                LiveAdmissionRefusal::InfeasibleFloor {
                    gpu_id: self.gpu_id,
                    required_bytes: req,
                    available_bytes,
                    shortfall_bytes: req.saturating_sub(available_bytes),
                    pinned_bytes: pinned_vmm,
                    largest_block_bytes: largest,
                    min_activation_bytes: min_act_vmm,
                }
            }
        })?;

        Ok(LiveAdmissionDecision {
            gpu_id: self.gpu_id,
            hardware_budget,
            residency_mode: lookahead.mode,
            varena_regime: residency_mode_to_varena_regime(lookahead.mode),
            min_floor_bytes: lookahead.min_floor_bytes,
            peak_total_vram_bytes: lookahead.peak_total_vram_bytes,
            available_bytes,
            pinned_prefix_blocks: lookahead.pinned_prefix_blocks,
            tail_ring_slots: lookahead.ring_slots,
            peak_activation_bytes: peak_act_vmm,
            min_activation_bytes: min_act_vmm,
        })
    }

    pub fn try_reserve_floor(
        self: &Arc<Self>,
        bytes: u64,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let snap = st.snapshot(self.gpu_id);
        let effective_usable = snap.usable_capacity_bytes;
        let non_evictable = st.non_evictable_bytes(&snap, protected_models);
        let available = effective_usable.saturating_sub(non_evictable);
        // Fail closed whenever capacity is unknown (`effective_capacity_bytes == 0`), zero usable
        // (`effective_usable == 0`), or insufficient (`bytes > available`) — never silently bypass
        // admission even for a 0-byte floor (`cr-415`, Codex #11).
        if snap.effective_capacity_bytes == 0 || effective_usable == 0 || bytes > available {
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

    /// Resolve a tracked GPU by its physical hardware UUID (`"GPU-..."` / `"MIG-..."`).
    pub fn device_by_uuid(&self, uuid: &str) -> Option<Arc<GpuDeviceResidency>> {
        if uuid.trim().is_empty() { return None; }
        self.devices.read().unwrap_or_else(|e| e.into_inner()).values()
            .find(|ctx| ctx.gpu_uuid().as_deref() == Some(uuid))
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

/// Cap-aware local effective free VRAM calculation:
/// bounded by BOTH the local software cap (`cap.saturating_sub(local_used_bytes)`) AND actual
/// physical free VRAM on the device (`physical_free`).
///
/// Foreign processes' VRAM usage reduces `physical_free`, NEVER the local software cap allowance
/// (`cap - local_used_bytes`). For example, on a 24 GiB GPU with 8 GiB foreign usage, 1 GiB local
/// usage (`physical_free = 15 GiB`), and a 6 GiB local cap, local headroom is
/// `min(6 - 1, 15) = 5 GiB` (never `0`).
pub(crate) fn effective_free_vram_bytes(
    physical_free: u64,
    physical_total: u64,
    software_cap_bytes: Option<u64>,
    local_used_bytes: u64,
) -> u64 {
    let _ = physical_total;
    let Some(cap) = software_cap_bytes.filter(|&c| c > 0) else {
        return physical_free;
    };
    let local_cap_remaining = cap.saturating_sub(local_used_bytes);
    physical_free.min(local_cap_remaining)
}

/// Resolve cap-aware local headroom on a device: lets an open [`varena::GpuMemoryManager`]
/// determine local headroom authoritatively (`mgr.free_bytes()`, which bounds by both
/// `cap - local_used` and live physical free), falling back to [`effective_free_vram_bytes`]
/// only when no manager is open on that device.
#[cfg(feature = "cuda")]
#[allow(dead_code)]
pub(crate) fn local_free_vram_bytes_with_manager(
    mgr: Option<&varena::GpuMemoryManager>,
    physical_free: u64,
    physical_total: u64,
    software_cap_bytes: Option<u64>,
    local_used_bytes: u64,
) -> u64 {
    if let Some(mgr) = mgr {
        return mgr.free_bytes() as u64;
    }
    effective_free_vram_bytes(
        physical_free,
        physical_total,
        software_cap_bytes,
        local_used_bytes,
    )
}

/// Compute the diffusion worker's own committed GPU VRAM on `mgr` (VMM mapped/pending slabs +
/// worker's own non-LLM external debits such as `LibraryBaseline`, `ModuleCode`, `GraphExec`,
/// `NcclComm`), strictly EXCLUDING `ExternalVramKind::InProcessLlmGrant` so `cozy-llama`'s own
/// VRAM is never double-subtracted when computing its `Start.gpu_memory_limit` share.
#[cfg(feature = "cuda")]
pub(crate) fn worker_committed_vram_bytes_excluding_llm_on_manager(
    mgr: &varena::GpuMemoryManager,
) -> u64 {
    let tracked = mgr.tracked_resident_bytes() as u64;
    let own_external = mgr.own_external_vram_bytes() as u64;
    let llm_external =
        mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant);
    let non_llm_external = own_external.saturating_sub(llm_external);
    tracked.saturating_add(non_llm_external)
}

/// Live diffusion-worker committed GPU VRAM on `gpu_id`, strictly excluding `cozy-llama`'s own
/// `ExternalVramKind::InProcessLlmGrant` debit (`0` when no manager is open or on non-CUDA builds).
pub(crate) fn worker_committed_vram_bytes_excluding_llm(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return 0;
        };
        worker_committed_vram_bytes_excluding_llm_on_manager(&mgr)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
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

/// Ensure at least `min_free_bytes` are free on `mgr`, propagating `varena::Error` separately
/// from a successful `Ok(0)` no-op when headroom is already sufficient (`var-048`).
#[cfg(feature = "cuda")]
pub(crate) fn ensure_free_vram_on_manager(
    mgr: &varena::GpuMemoryManager,
    min_free_bytes: u64,
) -> varena::Result<u64> {
    let target = usize::try_from(min_free_bytes).unwrap_or(usize::MAX);
    mgr.ensure_free_vram(target).map(|freed| freed as u64)
}

/// Shortfall-bounded 4-rung reclaim on `mgr`, propagating `varena::Error` separately from a
/// successful `Ok(0)` no-op (`var-048`).
#[cfg(feature = "cuda")]
pub(crate) fn reclaim_shortfall_on_manager(
    mgr: &varena::GpuMemoryManager,
    shortfall_bytes: u64,
) -> varena::Result<u64> {
    if shortfall_bytes == 0 {
        return mgr.trim_fast().map(|freed| freed as u64);
    }
    let gran = mgr.granularity().max(1);
    let raw = usize::try_from(shortfall_bytes).unwrap_or_else(|_| mgr.tracked_resident_bytes());
    let rem = raw % gran;
    let aligned = if rem == 0 {
        raw
    } else {
        raw.saturating_add(gran - rem)
    };
    mgr.reclaim(aligned).map(|r| r.reclaimed_bytes as u64)
}

/// Fallible Rung-1 zero-sync fast trim on `gpu_id`, propagating `varena::Error` separately from
/// a successful `Ok(0)` no-op (`var-048`).
pub(crate) fn try_trim_gpu_fast(gpu_id: i32) -> varena::Result<u64> {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return Ok(0);
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return Ok(0);
        };
        mgr.trim_fast().map(|freed| freed as u64)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        Ok(0)
    }
}

/// Rung-1 zero-sync fast trim on `gpu_id`: polls already-completed 2 MiB `PersistentPool` slabs
/// and invokes `ZeroCost` hooks (`cuDeviceGraphMemTrim`) — ZERO `ctx_synchronize()`, NEVER
/// evicting resident weights or warm cuDNN/LoRA caches (`var-048`).
pub(crate) fn trim_gpu_fast(gpu_id: i32) -> u64 {
    match try_trim_gpu_fast(gpu_id) {
        Ok(freed) => freed,
        Err(err) => {
            tracing::warn!(gpu_id, error = %err, "varena trim_fast failed");
            0
        }
    }
}

/// Fallible `ensure_free_vram` on `gpu_id` via `varena::GpuMemoryManager`, strictly obeying
/// `vram_cap_bytes` (`min(driver_free, cap_remaining)`) and propagating `varena::Error`
/// separately from a successful `Ok(0)` no-op (`var-048`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn try_ensure_free_vram(gpu_id: i32, min_free_bytes: u64) -> varena::Result<u64> {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return Ok(0);
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return Ok(0);
        };
        ensure_free_vram_on_manager(&mgr, min_free_bytes)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpu_id, min_free_bytes);
        Ok(0)
    }
}

/// Run a fallible reclaim action across every target GPU in `devices`, summing reclaimed bytes on
/// success and propagating the first `varena::Error` instead of collapsing errors into `Ok(0)`.
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn try_ensure_free_vram_across_devices_with(
    devices: &[i32],
    min_free_bytes: u64,
    mut ensure_on_device: impl FnMut(i32, u64) -> varena::Result<u64>,
) -> varena::Result<u64> {
    let mut total_freed = 0u64;
    for &gpu_id in devices {
        let freed = ensure_on_device(gpu_id, min_free_bytes)?;
        total_freed = total_freed.saturating_add(freed);
    }
    Ok(total_freed)
}

/// Ensure at least `min_free_bytes` are free on `gpu_id` via `varena::GpuMemoryManager`, strictly
/// obeying `vram_cap_bytes` (`min(driver_free, cap_remaining)`) and reclaiming ONLY the exact
/// aligned shortfall needed (`var-048`).
///
/// Compatibility wrapper for callers expecting `u64`; prefer [`try_ensure_free_vram`] to handle
/// `varena::Error` separately from a successful `Ok(0)` no-op.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn ensure_free_vram(gpu_id: i32, min_free_bytes: u64) -> u64 {
    match try_ensure_free_vram(gpu_id, min_free_bytes) {
        Ok(freed) => freed,
        Err(err) => {
            tracing::warn!(
                gpu_id,
                min_free_mib = min_free_bytes >> 20,
                error = %err,
                "varena ensure_free_vram failed"
            );
            0
        }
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

/// Fallible shortfall-bounded 4-rung reclaim on `gpu_id`: runs Rung-1 zero-sync `trim_fast()`
/// when `shortfall_bytes == 0`, otherwise asks `varena::GpuMemoryManager::reclaim(aligned)` for
/// ONLY the exact aligned shortfall needed (never `usize::MAX`, `var-048`), propagating
/// `varena::Error` separately from a successful `Ok(0)` no-op.
#[cfg_attr(
    not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) fn try_reclaim_device_shortfall(
    gpu_id: i32,
    shortfall_bytes: u64,
) -> varena::Result<u64> {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return Ok(0);
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return Ok(0);
        };
        reclaim_shortfall_on_manager(&mgr, shortfall_bytes)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpu_id, shortfall_bytes);
        Ok(0)
    }
}

/// Wait directly on any pending stream-fenced `PersistentPool` retirements after a zero-sync
/// `trim_fast()`, unmapping freshly-dropped `LiveExecBackend` `DeviceBuf` slabs without invoking
/// Rung-2 weight eviction or Rung-3 scratch / cuDNN / VAE warm-cache hooks.
#[cfg(feature = "cuda")]
fn try_reclaim_pending_persistent_on_manager(
    mgr: &varena::GpuMemoryManager,
) -> varena::Result<u64> {
    let mut freed = mgr.trim_fast()? as u64;
    if mgr.persistent_stats().pending_fence_bytes > 0 {
        freed = freed.saturating_add(mgr.sync_pending_persistent_fences()? as u64);
        freed = freed.saturating_add(mgr.trim_fast()? as u64);
    }
    Ok(freed)
}

/// Reclaim completed Rung-1 slabs and wait directly on pending stream-fenced `PersistentPool`
/// retirements on `gpu_id` (used for partial `Command::Release` when sibling models stay warm).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn reclaim_pending_persistent_vram(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return 0;
        };
        match try_reclaim_pending_persistent_on_manager(&mgr) {
            Ok(freed) => freed,
            Err(err) => {
                tracing::warn!(
                    gpu_id,
                    error = %err,
                    "varena pending persistent fence reclaim failed"
                );
                0
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Fallible bounded idle reclaim on `gpu_id` for explicit unload/quiesce paths without issuing a
/// blind `reclaim(usize::MAX)` sweep that smashes cuDNN workspaces and `StepGraph` generations:
/// 1. Runs Rung-1 zero-sync `trim_fast()` (completed `PersistentPool` frees + graph mempool).
/// 2. If pending `PersistentPool` stream-fenced frees remain (e.g. just-dropped `LiveExecBackend`
///    `DeviceBuf` slabs), waits directly on those individual fences off-lock via
///    `sync_pending_persistent_fences()` followed by `trim_fast()` without triggering Rung 3's
///    scratch / cuDNN / VAE hooks.
/// 3. If unpinned resident weight bytes remain, runs shortfall-bounded `reclaim(unpinned_weights)`
///    so Rung 2 evicts only idle unpinned weights without needlessly reaching Rung 3's cuDNN hook.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn try_reclaim_device_vram(gpu_id: i32) -> varena::Result<u64> {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return Ok(0);
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return Ok(0);
        };
        let mut freed = try_reclaim_pending_persistent_on_manager(&mgr)?;
        let st = mgr.stats();
        let unpinned_weights = st.weight_resident_bytes.saturating_sub(st.pinned_bytes);
        if unpinned_weights > 0 {
            let report = mgr.reclaim(unpinned_weights)?;
            freed = freed.saturating_add(report.reclaimed_bytes as u64);
        }
        Ok(freed)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        Ok(0)
    }
}

/// Compatibility wrapper for [`try_reclaim_device_vram`] logging any `varena::Error`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn reclaim_device_vram(gpu_id: i32) -> u64 {
    match try_reclaim_device_vram(gpu_id) {
        Ok(freed) => freed,
        Err(err) => {
            tracing::warn!(gpu_id, error = %err, "varena idle reclaim failed");
            0
        }
    }
}

/// Live available host/cgroup RAM bytes matching `cozy-llama`'s `admit_llm_attempt` preflight
/// (`host.room().min(admission(&host))`, clamped at `0`; `None` when telemetry is unreadable).
#[cfg_attr(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))), allow(dead_code))]
pub(crate) fn available_host_ram_bytes() -> Option<u64> {
    let host = varena::ledger::host::budget();
    (host.total > 0).then(|| host.room().min(varena::ledger::host::admission(&host)).max(0) as u64)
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
    if let Err(err) = try_ensure_free_vram(gpu_id, headroom) {
        tracing::warn!(
            gpu_id,
            headroom_mib = headroom >> 20,
            error = %err,
            "varena ensure_free_vram failed before cozy-llama spawn"
        );
    }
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

    pub(crate) fn try_reclaim_device_shortfall_bytes(
        &self,
        shortfall_bytes: u64,
    ) -> varena::Result<u64> {
        try_reclaim_device_shortfall(self.gpu_id, shortfall_bytes)
    }
}

/// Apply persistent `varena::PinClass::LoopPrefix` / `StreamTail` classification to an ordered
/// block region sequence on `mgr`, reserving `activation_reserve_bytes` and `stream_slots`
/// concurrent ring slots (`#5263`, Owner decision 2026-12-21).
#[cfg(feature = "cuda")]
#[cfg_attr(
    not(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows")))),
    allow(dead_code)
)]
pub(crate) fn apply_live_loop_prefix_pinning(
    mgr: &varena::GpuMemoryManager,
    regions: &[varena::RegionId],
    activation_reserve_bytes: u64,
    stream_slots: usize,
) -> Option<varena::PrefixPinSummary> {
    if regions.is_empty() {
        return None;
    }
    let reserve = usize::try_from(activation_reserve_bytes).unwrap_or(usize::MAX);
    let weight_budget = mgr.usable_capacity_bytes().saturating_sub(reserve);
    Some(mgr.pin_loop_prefix_with_stream_slots(regions, weight_budget, stream_slots.max(1)))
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
        // Even a 0-byte floor reservation fails closed when device capacity is unknown.
        assert!(dev.try_reserve_floor(0, &BTreeSet::new()).is_err());
    }

    #[test]
    fn gpu_residency_tracks_hardware_uuid_and_selects_four_regimes() {
        let profile = RegimeWeightProfile {
            total_weight_bytes: 18 * GIB,
            pinned_weight_bytes: 2 * GIB,
            max_block_bytes: 1536 * MIB,
            tiled_activation_bytes: 256 * MIB,
        };
        let run = |gb: u64| {
            varena::select_regime(profile.to_regime_input(gb * GIB, 1536 * MIB)).regime
        };
        assert_eq!(
            [run(4), run(6), run(16), run(32)],
            [
                varena::ExecutionRegime::TiledFallback,
                varena::ExecutionRegime::SingleBlock,
                varena::ExecutionRegime::DoubleBuffered,
                varena::ExecutionRegime::FullResident,
            ]
        );
        assert!(!GpuDeviceResidency::new(-1, 0).select_regime(profile.to_regime_input(0, 0)).fits);

        let node = NodeGpuResidency::new();
        let dev = node.get_or_create_device(7, 4 * GIB);
        let uuid = "GPU-11112222-3333-4444-5555-666677778888";
        dev.set_gpu_uuid(uuid);
        dev.set_gpu_uuid("gpu-7");
        assert_eq!(
            (
                dev.gpu_uuid().as_deref(),
                dev.snapshot().gpu_uuid.as_deref(),
                node.device_by_uuid(uuid).map(|d| d.gpu_id())
            ),
            (Some(uuid), Some(uuid), Some(7))
        );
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

    #[test]
    fn local_headroom_excludes_foreign_usage_from_local_cap_and_avoids_eviction() {
        // Codex credit_probe.rs scenario: 24 GiB physical GPU, 8 GiB foreign usage, 1 GiB local
        // usage -> 15 GiB physical free, 6 GiB local cap -> MUST report 5 GiB available (NOT 0!).
        let local_free = effective_free_vram_bytes(15 * GIB, 24 * GIB, Some(6 * GIB), 1 * GIB);
        assert_eq!(
            local_free,
            5 * GIB,
            "local cap headroom must be min(local_cap - local_used, physical_free) = 5 GiB"
        );

        // Fitting 4 GiB warm request (and 2 GiB request) sees sufficient headroom -> ZERO evictions.
        let mut evicted_llm = false;
        let mut evicted_follower = false;
        let mut evicted_vae = false;
        let required_warm = 4 * GIB;
        if local_free < required_warm {
            evicted_llm = true;
            evicted_follower = true;
            evicted_vae = true;
        }
        assert!(
            !evicted_llm && !evicted_follower && !evicted_vae,
            "fitting 4 GiB warm request under 5 GiB local headroom must trigger zero evictions"
        );

        // Foreign usage squeezing physical free BELOW cap remaining still clamps to physical free;
        // local usage at/above cap yields 0; uncapped returns physical free directly.
        assert_eq!(effective_free_vram_bytes(2 * GIB, 24 * GIB, Some(6 * GIB), 1 * GIB), 2 * GIB);
        assert_eq!(effective_free_vram_bytes(18 * GIB, 24 * GIB, Some(6 * GIB), 6 * GIB), 0);
        assert_eq!(effective_free_vram_bytes(17 * GIB, 24 * GIB, Some(6 * GIB), 7 * GIB), 0);
        assert_eq!(effective_free_vram_bytes(15 * GIB, 24 * GIB, None, 1 * GIB), 15 * GIB);
        assert_eq!(effective_free_vram_bytes(15 * GIB, 24 * GIB, Some(0), 1 * GIB), 15 * GIB);
    }

    #[test]
    fn partial_offload_rpc_snapshot_updates_device_residency_with_gpu_live_bytes() {
        use crate::llm_client::LlmAllocatorSnapshot;

        let dev = Arc::new(GpuDeviceResidency::new(-1, 24 * GIB));
        let partial_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 12 * GIB,
                peak_bytes: 12 * GIB,
                active_allocations: 10,
                ..Default::default()
            }),
            vram_live_bytes: Some(12 * GIB),
            resident_vram_bytes: None,
            resident_weight_bytes: 30 * GIB,
            loaded_constructions: 1,
            host_rss_bytes: Some(18 * GIB),
            peak_host_rss_bytes: Some(18 * GIB),
            device: Some(0),
        };
        dev.update_llm_from_rpc_snapshot(&partial_snap, false);
        assert_eq!(
            dev.llm_residency().vram_bytes,
            12 * GIB,
            "partial-offload GPU residency must charge 12 GiB live GPU, not 30 GiB total weights"
        );
        assert_eq!(dev.llm_residency().host_ram_bytes, 18 * GIB);
    }

    #[test]
    fn try_ensure_free_vram_across_devices_propagates_errors_separately_from_ok_zero() {
        // Successful no-op returns `Ok(0)`.
        let noop = try_ensure_free_vram_across_devices_with(&[0, 1], 4 * GIB, |_, _| Ok(0));
        assert_eq!(noop.expect("successful no-op must return Ok(0)"), 0);

        // Successful reclaim sums freed bytes across devices.
        let freed = try_ensure_free_vram_across_devices_with(&[0, 1], 4 * GIB, |dev, _| {
            Ok(if dev == 0 { 1 * GIB } else { 2 * GIB })
        });
        assert_eq!(freed.expect("sum freed bytes across devices"), 3 * GIB);

        // Reclaim error MUST propagate as `Err`, never collapsed into `Ok(0)`.
        let err = try_ensure_free_vram_across_devices_with(&[0, 1], 4 * GIB, |dev, _| {
            if dev == 1 {
                Err(varena::Error::CaptureMap {
                    requested_bytes: (4 * GIB) as usize,
                })
            } else {
                Ok(0)
            }
        })
        .expect_err("reclaim failure must propagate cleanly as Err");
        assert!(matches!(err, varena::Error::CaptureMap { .. }));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_manager_partial_offload_varena_charge_local_headroom_and_reclaim_error_propagation() {
        use std::collections::HashMap;
        use std::sync::atomic::AtomicUsize;

        use crate::llm_client::LlmAllocatorSnapshot;

        struct SharedGpuMockBackend {
            total: usize,
            foreign_used: usize,
            local_used: AtomicUsize,
            next_va: AtomicU64,
            next_handle: AtomicU64,
            handles: Mutex<HashMap<u64, usize>>,
        }

        impl SharedGpuMockBackend {
            fn new(total: usize, foreign_used: usize) -> Self {
                Self {
                    total,
                    foreign_used,
                    local_used: AtomicUsize::new(0),
                    next_va: AtomicU64::new(0x1000_0000_0000),
                    next_handle: AtomicU64::new(1),
                    handles: Mutex::new(HashMap::new()),
                }
            }
        }

        impl varena::VmmBackend for SharedGpuMockBackend {
            fn device_ordinal(&self) -> i32 { 0 }
            fn granularity(&self) -> usize { varena::SLAB_GRANULARITY }
            fn nvml_free_at_open(&self) -> usize { self.total.saturating_sub(self.foreign_used) }
            fn measured_ctx_overhead(&self) -> usize { 0 }
            fn reserve_va(&self, bytes: usize) -> varena::Result<u64> {
                Ok(self.next_va.fetch_add(bytes as u64, Ordering::AcqRel))
            }
            fn free_va(&self, _va: u64, _bytes: usize) -> varena::Result<()> { Ok(()) }
            fn create_physical(&self, bytes: usize) -> varena::Result<u64> {
                let prev = self.local_used.fetch_add(bytes, Ordering::AcqRel);
                if self.foreign_used.saturating_add(prev).saturating_add(bytes) > self.total {
                    self.local_used.fetch_sub(bytes, Ordering::AcqRel);
                    return Err(varena::Error::Exhausted {
                        requested_bytes: bytes,
                        available_bytes: self.total.saturating_sub(self.foreign_used.saturating_add(prev)),
                    });
                }
                let h = self.next_handle.fetch_add(1, Ordering::AcqRel);
                self.handles.lock().unwrap().insert(h, bytes);
                Ok(h)
            }
            fn map(&self, _va: u64, _bytes: usize, _handle: u64) -> varena::Result<()> { Ok(()) }
            fn unmap(&self, _va: u64, _bytes: usize) -> varena::Result<()> { Ok(()) }
            fn release_physical(&self, handle: u64) -> varena::Result<()> {
                if let Some(bytes) = self.handles.lock().unwrap().remove(&handle) {
                    self.local_used.fetch_sub(bytes, Ordering::AcqRel);
                }
                Ok(())
            }
            fn record_event(&self, _stream: u64) -> varena::Result<u64> { Ok(1) }
            fn query_event(&self, _event: u64) -> varena::Result<bool> { Ok(true) }
            fn sync_event(&self, _event: u64) -> varena::Result<()> { Ok(()) }
            fn destroy_event(&self, _event: u64) -> varena::Result<()> { Ok(()) }
            fn stream_wait_event(&self, _stream: u64, _event: u64) -> varena::Result<()> { Ok(()) }
            fn stream_is_capturing(&self, _stream: u64) -> varena::Result<bool> { Ok(false) }
            fn ctx_synchronize(&self) -> varena::Result<()> { Ok(()) }
            fn copy_dtoh_sync(&self, _dst: &mut [u8], _src_va: u64, _stream: u64) -> varena::Result<()> { Ok(()) }
            fn copy_htod_sync(&self, _dst_va: u64, _src: &[u8], _stream: u64) -> varena::Result<()> { Ok(()) }
            fn memset_async(&self, _dst_va: u64, _value: u8, _bytes: usize, _stream: u64) -> varena::Result<()> { Ok(()) }
            fn mem_info(&self) -> varena::Result<(usize, usize)> {
                let used = self.foreign_used.saturating_add(self.local_used.load(Ordering::Acquire));
                Ok((self.total.saturating_sub(used), self.total))
            }
            fn nvml_free_bytes(&self) -> Option<u64> {
                let used = self.foreign_used.saturating_add(self.local_used.load(Ordering::Acquire));
                Some(self.total.saturating_sub(used) as u64)
            }
            fn nvml_process_used_bytes(&self, _pid: u32) -> Option<u64> {
                Some(self.local_used.load(Ordering::Acquire) as u64)
            }
            fn device_graph_mem_trim(&self) -> varena::Result<()> { Ok(()) }
        }

        const GIB_USIZE: usize = 1024 * 1024 * 1024;

        // 1. Partial-offload split model (12 GiB live GPU + 18 GiB CPU = 30 GiB total weights)
        //    MUST charge 12 GiB (not 30 GiB!) to Varena `InProcessLlmGrant`.
        let llm_mgr = varena::GpuMemoryManager::with_backend_and_reserve(
            Arc::new(SharedGpuMockBackend::new(24 * GIB_USIZE, 0)),
            0,
        );
        let partial_snap = LlmMemorySnapshot {
            allocator: Some(LlmAllocatorSnapshot {
                live_bytes: 12 * GIB,
                peak_bytes: 12 * GIB,
                active_allocations: 10,
                ..Default::default()
            }),
            vram_live_bytes: Some(12 * GIB),
            resident_vram_bytes: None,
            resident_weight_bytes: 30 * GIB,
            loaded_constructions: 1,
            host_rss_bytes: Some(18 * GIB),
            peak_host_rss_bytes: Some(18 * GIB),
            device: Some(0),
        };
        let charge = partial_snap
            .authoritative_vram_bytes()
            .expect("positive GPU telemetry");
        assert_eq!(charge, 12 * GIB);
        let _ = reconcile_varena_external_llm_charge(&llm_mgr, charge);
        assert_eq!(
            llm_mgr.external_vram_bytes_by_kind(varena::ExternalVramKind::InProcessLlmGrant),
            12 * GIB,
            "varena external LLM charge must reflect 12 GiB GPU live, not 30 GiB total weights"
        );
        assert_eq!(llm_mgr.usable_capacity_bytes(), 12 * GIB_USIZE);

        // 2. 24 GiB GPU, 8 GiB foreign usage, 1 GiB local usage, 6 GiB local cap:
        //    manager reports 5 GiB available, and a fitting 4 GiB request causes ZERO evictions!
        let mgr = varena::GpuMemoryManager::with_backend_and_reserve(
            Arc::new(SharedGpuMockBackend::new(24 * GIB_USIZE, 8 * GIB_USIZE)),
            0,
        );
        mgr.set_vram_cap(Some(6 * GIB_USIZE));
        let ptr = mgr
            .alloc_persistent(GIB_USIZE, 0)
            .expect("allocate 1 GiB local");
        assert_ne!(ptr, 0);

        let local_free =
            local_free_vram_bytes_with_manager(Some(&mgr), 15 * GIB, 24 * GIB, Some(6 * GIB), GIB);
        assert_eq!(local_free, 5 * GIB);

        let eviction_calls = Arc::new(AtomicUsize::new(0));
        let eviction_calls_hook = Arc::clone(&eviction_calls);
        let _hook = mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
            "test-warm-cache-eviction-canary",
            varena::HookPriority::WarmCache,
            move |_| {
                eviction_calls_hook.fetch_add(1, Ordering::AcqRel);
                0
            },
        )));
        assert_eq!(
            ensure_free_vram_on_manager(&mgr, 4 * GIB).expect("fitting 4 GiB warm request"),
            0
        );
        assert_eq!(
            eviction_calls.load(Ordering::Acquire),
            0,
            "fitting 4 GiB warm request under 5 GiB local headroom must trigger zero evictions"
        );

        // 3. Reclaim error (CUDA Graph capture active) propagates as `Err`, NOT `Ok(0)`.
        let cap_guard = mgr.enter_capture(1).expect("enter capture");
        let ensure_err = ensure_free_vram_on_manager(&mgr, 4 * GIB)
            .expect_err("ensure_free_vram during capture must propagate Err, not Ok(0)");
        assert!(matches!(ensure_err, varena::Error::CaptureMap { .. }));
        let shortfall_err = reclaim_shortfall_on_manager(&mgr, 4 * GIB)
            .expect_err("reclaim_shortfall during capture must propagate Err, not Ok(0)");
        assert!(matches!(shortfall_err, varena::Error::CaptureMap { .. }));
        drop(cap_guard);

        assert_eq!(
            ensure_free_vram_on_manager(&mgr, 4 * GIB)
                .expect("after capture exit, fitting request returns Ok(0)"),
            0
        );

        // 4. `worker_committed_vram_bytes_excluding_llm_on_manager` under a 6 GiB cap with
        //    3.5 GiB worker-committed VRAM (3.0 GiB VMM + 0.5 GiB baseline) PLUS 1.5 GiB
        //    `InProcessLlmGrant` MUST report exactly 3.5 GiB (never double-subtracting the
        //    sidecar's own 1.5 GiB external charge), yielding `6.0 - 3.5 = 2.5 GiB` for
        //    `cozy-llama`'s `Start.gpu_memory_limit`!
        let split_mgr = varena::GpuMemoryManager::with_backend_and_reserve(
            Arc::new(SharedGpuMockBackend::new(24 * GIB_USIZE, 0)),
            0,
        );
        split_mgr.set_vram_cap(Some(6 * GIB_USIZE));
        let half_gib = GIB_USIZE / 2;
        let worker_vmm = split_mgr
            .alloc_persistent(3 * GIB_USIZE, 0)
            .expect("allocate 3.0 GiB worker VMM");
        assert_ne!(worker_vmm, 0);
        split_mgr.record_baseline_overhead(half_gib);
        let _ = reconcile_varena_external_llm_charge(&split_mgr, GIB + GIB / 2);
        let committed = worker_committed_vram_bytes_excluding_llm_on_manager(&split_mgr);
        assert_eq!(
            committed,
            3 * GIB + GIB / 2,
            "worker committed VRAM must count 3.0 GiB VMM + 0.5 GiB baseline and exclude 1.5 GiB InProcessLlmGrant"
        );
        assert_eq!(
            crate::llm_client::compute_cozy_llama_start_gpu_memory_limit(
                Some(6 * GIB),
                committed,
            ),
            Some(2 * GIB + GIB / 2),
            "cozy-llama Start cap under 6 GiB cap with 3.5 GiB worker committed must be 2.5 GiB"
        );

        // 5. `apply_live_loop_prefix_pinning` wires `varena::GpuMemoryManager::pin_loop_prefix_with_stream_slots`
        //    to classify the maximum fitting prefix `0..K` as persistent `LoopPrefix` and tail
        //    `K..N` as `StreamTail` after subtracting `activation_reserve_bytes`.
        struct NoopWeightSource;
        impl varena::Source for NoopWeightSource {
            fn fill(
                &self,
                _fill: varena::Fill,
                _consumer: Option<u64>,
            ) -> varena::Result<Option<varena::Pin>> {
                Err(varena::Error::Busy)
            }
        }
        let pin_mgr = varena::GpuMemoryManager::with_backend_and_reserve(
            Arc::new(SharedGpuMockBackend::new(24 * MIB as usize, 0)),
            0,
        );
        let mut regs = Vec::new();
        for _ in 0..8 {
            regs.push(
                pin_mgr
                    .weight_region(2 * MIB as usize, Arc::new(NoopWeightSource), Some("blk"), None)
                    .expect("register 2 MiB region"),
            );
        }
        let ids: Vec<varena::RegionId> = regs.iter().map(|r| r.id()).collect();
        // Usable = 24 MiB, activation_reserve = 8 MiB -> weight budget = 16 MiB (exact fit for 8x2 MiB).
        let full_pin = apply_live_loop_prefix_pinning(&pin_mgr, &ids, 8 * MIB, 2)
            .expect("non-empty region list returns PrefixPinSummary");
        assert!(full_pin.full_resident && full_pin.pinned_count == 8 && full_pin.streamed_count == 0);
        // Reserve 12 MiB activations -> weight budget = 12 MiB with 2 stream slots -> 4 pinned + 4 tail!
        let partial_pin = apply_live_loop_prefix_pinning(&pin_mgr, &ids, 12 * MIB, 2)
            .expect("partial prefix pin");
        assert!(!partial_pin.full_resident);
        assert_eq!(partial_pin.pinned_count, 4);
        assert_eq!(partial_pin.streamed_count, 4);
    }

    #[test]
    fn live_admission_refuses_impossible_floor_and_admits_feasible_with_nonzero_reservation() {
        let dev_tight = Arc::new(GpuDeviceResidency::new(-1, 2 * GIB));
        let impossible_spec = LiveAdmissionSpec {
            total_weight_bytes: 18 * GIB,
            pinned_weight_bytes: 1500 * MIB,
            block_vmm_bytes: vec![800 * MIB; 20],
            peak_activation_bytes: 512 * MIB,
            min_activation_bytes: 256 * MIB,
            steps: 20,
        };
        let refusal = dev_tight
            .evaluate_live_admission(&impossible_spec, &BTreeSet::new())
            .expect_err("2.5 GiB floor on 2 GiB GPU must be refused upfront");
        match refusal {
            LiveAdmissionRefusal::InfeasibleFloor {
                required_bytes,
                available_bytes,
                shortfall_bytes,
                pinned_bytes,
                largest_block_bytes,
                min_activation_bytes,
                ..
            } => {
                assert!(required_bytes > available_bytes && available_bytes > 0);
                assert_eq!(shortfall_bytes, required_bytes - available_bytes);
                assert!(pinned_bytes > 0 && largest_block_bytes > 0 && min_activation_bytes > 0);
            }
            other => panic!("expected InfeasibleFloor, got {other:?}"),
        }

        // Feasible nonmonotonic block sequence under 6 GiB cap: admitted with non-zero floor reservation!
        let dev_6g = Arc::new(GpuDeviceResidency::new(-1, 6 * GIB));
        let feasible_spec = LiveAdmissionSpec {
            total_weight_bytes: 10 * GIB,
            pinned_weight_bytes: 1 * GIB,
            block_vmm_bytes: vec![200 * MIB, 1600 * MIB, 200 * MIB, 200 * MIB, 200 * MIB],
            peak_activation_bytes: 256 * MIB,
            min_activation_bytes: 64 * MIB,
            steps: 8,
        };
        let decision = dev_6g
            .evaluate_live_admission(&feasible_spec, &BTreeSet::new())
            .expect("feasible request must be admitted");
        assert!(decision.min_floor_bytes > 0);
        assert!(decision.peak_activation_bytes > 0);
        assert!(decision.min_floor_bytes <= decision.available_bytes);

        let guard = dev_6g
            .try_reserve_floor(decision.min_floor_bytes, &BTreeSet::new())
            .expect("non-zero floor reservation must succeed");
        assert_eq!(
            dev_6g.snapshot().reserved_vram_bytes,
            decision.min_floor_bytes
        );
        drop(guard);
        assert_eq!(dev_6g.snapshot().reserved_vram_bytes, 0);
    }
}
