//! Lightweight multi-GPU model/gang residency index and direct `varena::GpuMemoryManager`
//! bridge for `gpu-worker`.
//!
//! **Single VRAM authority (`var-043`):** `varena::GpuMemoryManager` is the sole authority for
//! VRAM budgets, 2 MiB VMM allocations, `ReclaimHook`s (cuDNN scratch, `cuDeviceGraphMemTrim`,
//! captured graphs), and the 4-rung
//! `reclaim()` ladder. This module holds ONLY node-wide multi-GPU model residency metadata
//! (for `TePlacementRouter`, `Map` replies, and multi-GPU Ulysses gang reservations) and thin
//! calls straight into `varena::GpuMemoryManager`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use strassen::SmArch;
use strassen::adapter::{ArchClass, AttentionBackend, AttentionTable, InferenceProfile};
use strassen::engine::Engine;
use strassen::internal::kernels::QuantLane;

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
    /// What more is usable at most once the GPU's libraries are loaded.
    pub unmeasured_reserve_bytes: u64,
    pub model_weight_vram_bytes: u64,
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

/// What a run's attention kernel keeps beside Q, K and V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionCopies {
    /// Nothing, in 16 bits.
    None,
    /// Each of them in 8 bits.
    EightBit,
    /// The same, and with Sol a scale for each row and what it chose for each pair of blocks.
    Sol,
}

impl AttentionCopies {
    pub(crate) fn of(profile: InferenceProfile, pinned: Option<AttentionBackend>, arch: SmArch) -> Self {
        let class = ArchClass::from_sm_arch(arch);
        let backend = pinned.filter(|&backend| backend != AttentionBackend::Auto).unwrap_or_else(|| {
            match AttentionTable::dense_step_backend(profile, class) {
                dense if dense.is_quantized() => class.sol_sparse_backend(),
                dense => dense,
            }
        });
        match backend {
            backend if backend.is_sparse() => Self::Sol,
            backend if backend.is_quantized() => Self::EightBit,
            _ => Self::None,
        }
    }
}

/// Whether [`strassen::exec::heads`] takes attention apart whose projections are in this format, and a step needs no more than in
/// 8 bits. W4A8 needs a layer's unpacked weights on top, so it's counted whole; no H3 file has it.
const fn attention_goes_by_heads(lane: QuantLane) -> bool {
    matches!(lane, QuantLane::Bf16 | QuantLane::Fp16 | QuantLane::Int8ConvRot)
}

/// Estimate non-zero per-rank `(peak_activation_bytes, min_activation_bytes)` working-set floors
/// from concrete request geometry (`DenoiseGeometry`) and model hidden dimension (zero `DryRun`,
/// zero hardcoded model names; always `>= VMM_PAGE_GRANULARITY_BYTES`).
pub fn estimate_invoke_activation_working_set(
    geometry: Option<strassen::DenoiseGeometry>,
    hidden_dim: usize,
    total_weight_bytes: u64,
    ranks: usize,
    copies: AttentionCopies,
    lane: QuantLane,
) -> (u64, u64) {
    let min_page = strassen::exec::VMM_PAGE_GRANULARITY_BYTES;
    if let Some(g) = geometry {
        let (fewest, most) = g.sequence_tokens.map_or_else(
            || {
                let spatial = (u64::from(g.width).div_ceil(16).max(1))
                    .saturating_mul(u64::from(g.height).div_ceil(16).max(1));
                let temporal = u64::from(g.frames).max(1).div_ceil(4).max(1);
                let tokens = u64::from(g.batch)
                    .max(1)
                    .saturating_mul(spatial)
                    .saturating_mul(temporal)
                    .saturating_add(u64::from(g.text_tokens))
                    .saturating_add(u64::from(g.reference_tokens));
                (tokens, tokens)
            },
            |(fewest, most)| (fewest.into(), most.into()),
        );
        let (h, read) = ((hidden_dim as u64).max(256), u64::from(g.reference_tokens).min(fewest));
        // Bytes for each token and third of its width, with the MLP whole and cut. For models that state their tokens these are
        // MiniMax H3's, whose attention is 4/3 as wide as the rest; LTX 2.5 and SeedVR2 state their need beside them
        // (`beside_steps_bytes`). Whole, H3 takes 124 KB a token at 5,376 (measured, cr-590).
        // Cut, attention needs the most. On one card it goes by up to 8 groups of heads (`strassen::exec::heads`,
        // `least_step_bytes`). On several cards it's whole: the hidden rows, Q, K, V and the result, 68 KB, and in 8 bits copies of
        // Q, K and V, together 90 (measured, cr-619). Sol adds a scale for each row, and two bytes and a bit for each pair of
        // blocks of 64 and each of H3's 56 heads. The buffers to exchange them come on top: Q, K, V and the result by heads, and
        // packed without a card's own share (`UlyssesRankWorkspace`), 86 KB a token on two cards (measured, cr-590) and 108 on
        // eight. For the others it's a guess: 8 BF16 tensors `[tokens of the card, h]`, and a quarter of that.
        let cards = ranks.max(1) as u64;
        let exchange = if cards > 1 { (32 * (2 * cards - 1)).div_ceil(cards) } else { 0 };
        let sol = copies == AttentionCopies::Sol && g.sol_steps;
        let (whole, cut) = match (g.sequence_tokens, copies) {
            (None, _) => (48, 12),
            (Some(_), _) if cards == 1 => (69, 0),
            (Some(_), AttentionCopies::None) => (69 + exchange, 38 + exchange),
            (Some(_), _) => (69 + exchange, if sol { 51 } else { 50 } + exchange),
        };
        let pairs = if sol && cards > 1 { fewest.saturating_mul(fewest) / 4096 * 119 / cards } else { 0 };
        let bytes = |tokens: u64, each: u64, beside: u64| {
            let tokens = tokens.div_ceil(cards).max(1);
            vmm_align_saturating(tokens.saturating_mul(h).saturating_mul(each).div_ceil(3).saturating_add(beside)).max(min_page)
        };
        let least = match cut {
            // LTX 2.5 and SeedVR2 state no tables, and what they state beside them holds for every format.
            0 if g.tables_bytes > 0 && !attention_goes_by_heads(lane) => {
                vmm_align_saturating(strassen::models::whole_step_bytes(fewest.saturating_sub(read), read, h, g.tables_bytes)).max(min_page)
            }
            0 => vmm_align_saturating(strassen::models::least_step_bytes(fewest.saturating_sub(read), read, h, g.tables_bytes)).max(min_page),
            cut => bytes(fewest, cut, pairs),
        };
        let beside_steps = vmm_align_saturating(g.beside_steps_bytes);
        (bytes(most, whole, 0).max(beside_steps), least.max(beside_steps))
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
    /// All weights of the component the blocks belong to.
    pub total_weight_bytes: u64,
    /// What every pass reads beside its blocks.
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
    pub resident_blocks: usize,
    pub ring_slots: usize,
    pub peak_activation_bytes: u64,
    pub min_activation_bytes: u64,
}

impl LiveAdmissionDecision {
    /// Activation bytes the admitted plan reserves: its minimum when striped, else its peak.
    pub fn activation_reservation_bytes(&self) -> u64 {
        if matches!(
            self.residency_mode,
            strassen::exec::ResidencyMode::ActivationStriped { .. }
        ) {
            self.min_activation_bytes
        } else {
            self.peak_activation_bytes
        }
    }

    /// Weight bytes the admitted plan reserves (pinned regions, resident blocks and stream slots):
    /// what varena is asked for.
    pub fn weight_reservation_bytes(&self) -> u64 {
        self.peak_total_vram_bytes
            .saturating_sub(self.activation_reservation_bytes())
    }
}

/// Upfront admission refusal emitted when device capacity is unknown or the true minimum
/// viable memory floor (`pinned + largest_block + min_activation`) exceeds available VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveAdmissionRefusal {
    UnknownDeviceCapacity {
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
    next_reservation_id: u64,
    reservations: BTreeMap<u64, ActiveReservation>,
}

impl DeviceResidencyState {
    fn non_evictable_bytes(&self, snap: &GpuResidencySnapshot, protected: &BTreeSet<String>) -> u64 {
        let pinned_models = self.models.values()
            .filter(|m| m.residency == ModelResidencyTier::Gpu && m.active_leases > 0 && !protected.contains(&m.name))
            .fold(0u64, |acc, m| acc.saturating_add(m.weight_vram_bytes));
        snap.reserved_vram_bytes.saturating_add(pinned_models)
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

        #[cfg(feature = "cuda")]
        let unmeasured_reserve_bytes =
            varena::GpuMemoryManager::get(gpu_id).map_or(0, |mgr| mgr.unmeasured_reserve_bytes() as u64);
        #[cfg(not(feature = "cuda"))]
        let unmeasured_reserve_bytes = 0;

        // Single VRAM authority (`var-043` / `var-048`): reconcile capacity directly against the
        // live `varena::GpuMemoryManager` (including measured library baseline + external VRAM
        // debits + `--vram-cap`) so `GpuDeviceResidency` never diverges from `varena`.
        #[cfg(feature = "cuda")]
        if let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) {
            let st = mgr.stats();
            driver_overhead_bytes =
                (st.baseline_overhead_bytes.saturating_add(st.physical_reserve_bytes)) as u64;
            let v_usable = st.usable_capacity_bytes as u64;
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
        let reserved_vram_bytes = self
            .reservations
            .values()
            .map(|r| r.bytes)
            .fold(0u64, u64::saturating_add);
        let accounted_used_vram_bytes = model_weight_vram_bytes.saturating_add(reserved_vram_bytes);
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
            unmeasured_reserve_bytes,
            model_weight_vram_bytes,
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
    #[cfg(test)]
    reclaim_invocations: std::sync::atomic::AtomicU64,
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
                next_reservation_id: 1,
                reservations: BTreeMap::new(),
            }),
            #[cfg(test)]
            reclaim_invocations: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub fn reclaim_invocations(&self) -> u64 {
        self.reclaim_invocations
            .load(std::sync::atomic::Ordering::Acquire)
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

    /// Update this GPU's software VRAM cap and cooperatively reclaim any over-cap `varena`
    /// allocation, returning `(actual_vram_bytes, reclaimed_bytes)`.
    pub fn apply_software_vram_cap_and_reclaim(&self, cap_bytes: Option<u64>) -> (u64, u64) {
        #[cfg(test)]
        self.reclaim_invocations
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let normalized = cap_bytes.filter(|&c| c > 0);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.software_cap_bytes = normalized;
        }
        #[cfg(feature = "cuda")]
        if let Some(mgr) = varena::GpuMemoryManager::get(self.gpu_id) {
            let cap_usize = normalized.and_then(|c| usize::try_from(c).ok());
            let nvml_used = || -> u64 {
                varena::nvml_process_used_bytes(self.gpu_id, std::process::id()).unwrap_or(0)
            };
            match mgr.apply_vram_cap_and_reclaim(cap_usize) {
                Ok(report) => {
                    return (
                        (report.actual_vram_bytes as u64).max(nvml_used()),
                        report.reclaimed_bytes as u64,
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        gpu_id = self.gpu_id,
                        cap_mib = normalized.map(|c| c >> 20),
                        error = %err,
                        "varena apply_vram_cap_and_reclaim failed"
                    );
                    return ((mgr.total_accounted_bytes() as u64).max(nvml_used()), 0);
                }
            }
        }
        let snap = self.snapshot();
        (snap.model_weight_vram_bytes, 0)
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

    /// Evaluate live non-zero `strassen::exec` lookahead admission against this GPU's live
    /// `varena`-reconciled capacity and active non-evictable holdings (`Zero DryRun`).
    ///
    /// Refuses upfront ONLY when device capacity is unknown or the true minimum viable floor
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
        let non_evictable = st.non_evictable_bytes(&snap, protected_models);
        drop(st);
        self.admit(spec, &snap, non_evictable)
    }

    /// The decision for a card in the state `snap`, of which `non_evictable` bytes can't leave.
    pub(crate) fn admit(
        &self,
        spec: &LiveAdmissionSpec,
        snap: &GpuResidencySnapshot,
        non_evictable: u64,
    ) -> std::result::Result<LiveAdmissionDecision, LiveAdmissionRefusal> {
        let available = snap.usable_capacity_bytes.saturating_sub(non_evictable);
        match self.admit_within(spec, snap, available) {
            // The libraries are loaded only by a run that is let in, so nobody would ever learn what they leave free.
            Err(_) if snap.unmeasured_reserve_bytes > 0 => {
                self.admit_within(spec, snap, available + snap.unmeasured_reserve_bytes)
            }
            decided => decided,
        }
    }

    fn admit_within(
        &self,
        spec: &LiveAdmissionSpec,
        snap: &GpuResidencySnapshot,
        available_bytes: u64,
    ) -> std::result::Result<LiveAdmissionDecision, LiveAdmissionRefusal> {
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
            steps: spec.steps.max(1),
        };

        let lookahead = strassen::exec::planner::select_lookahead_residency_mode(
            vmm_align_saturating(spec.total_weight_bytes),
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
            resident_blocks: lookahead.resident_blocks,
            ring_slots: lookahead.ring_slots,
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
        let available = effective_usable.saturating_sub(non_evictable).saturating_add(snap.unmeasured_reserve_bytes);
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

/// Wait directly on any pending stream-fenced `PersistentPool` retirements after a zero-sync
/// `trim_fast()`, unmapping freshly-dropped `CudaExecBackend` `DeviceBuf` slabs without invoking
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

/// Fallible Rung-1 ephemeral VRAM drain on `gpu_id`: runs zero-sync `trim_fast()` and waits
/// directly on pending stream-fenced `PersistentPool` retirements WITHOUT evicting cached Rung-2
/// weights or Rung-3 scratch / cuDNN / VAE warm-cache hooks (`GEMINI-NEXT-11` §4 #5).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn try_reclaim_pending_persistent_vram(gpu_id: i32) -> varena::Result<u64> {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return Ok(0);
        }
        let Some(mgr) = varena::GpuMemoryManager::get(gpu_id) else {
            return Ok(0);
        };
        try_reclaim_pending_persistent_on_manager(&mgr)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        Ok(0)
    }
}

/// Reclaim completed Rung-1 slabs and wait directly on pending stream-fenced `PersistentPool`
/// retirements on `gpu_id` (used for partial `Command::Release` when sibling models stay warm).
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn reclaim_pending_persistent_vram(gpu_id: i32) -> u64 {
    match try_reclaim_pending_persistent_vram(gpu_id) {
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

/// Fallible bounded idle reclaim on `gpu_id` for explicit unload/quiesce paths without issuing a
/// blind `reclaim(usize::MAX)` sweep that smashes cuDNN workspaces and captured CUDA graphs:
/// 1. Runs Rung-1 zero-sync `trim_fast()` (completed `PersistentPool` frees + graph mempool).
/// 2. If pending `PersistentPool` stream-fenced frees remain (e.g. just-dropped `CudaExecBackend`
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

/// Query live free VRAM bytes `(total - used)` on `engine` when available (`Some`), or `None`.
#[inline]
pub(crate) fn query_engine_free_vram(engine: &Engine) -> Option<u64> {
    engine
        .mem_info()
        .map(|(used, total)| total.saturating_sub(used))
}

/// Stage 1 non-evicting trim before VAE decode: the CUDA Graph mempool and completed/idle
/// `varena` working slabs. Resident weights and captured CUDA graphs stay.
pub(crate) fn release_engine_ephemera_only(engine: &Engine) {
    engine.trim_vram();
    let _ = trim_gpu_fast(engine.device_ordinal());
}

/// Staged pre-VAE-decode / OOM-retry VRAM reclaim: trims first (Stage 1), then asks `varena` to
/// reclaim (Stage 2) while free VRAM stays below `min_free_bytes` (or always, when
/// `force == true`).
pub(crate) fn reclaim_vram_for_vae_decode(engine: &Engine, min_free_bytes: u64, force: bool) {
    release_engine_ephemera_only(engine);
    if !force
        && let Some(free) = query_engine_free_vram(engine)
        && free >= min_free_bytes
    {
        return;
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        let dev = engine.device_ordinal();
        if dev >= 0 {
            if min_free_bytes > 0 {
                let _ = ensure_free_vram(dev, min_free_bytes);
            } else if force {
                let _ = reclaim_device_vram(dev);
            }
        }
    }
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
    fn cuda_manager_local_headroom_and_reclaim_error_propagation() {
        use std::collections::HashMap;
        use std::sync::atomic::AtomicUsize;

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

        // 1. 24 GiB GPU, 8 GiB foreign usage, 1 GiB local usage, 6 GiB local cap:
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

        // 2. Reclaim error (CUDA Graph capture active) propagates as `Err`, NOT `Ok(0)`.
        let cap_guard = mgr.enter_capture(1).expect("enter capture");
        let ensure_err = ensure_free_vram_on_manager(&mgr, 4 * GIB)
            .expect_err("ensure_free_vram during capture must propagate Err, not Ok(0)");
        assert!(matches!(ensure_err, varena::Error::CaptureMap { .. }));
        drop(cap_guard);

        assert_eq!(
            ensure_free_vram_on_manager(&mgr, 4 * GIB)
                .expect("after capture exit, fitting request returns Ok(0)"),
            0
        );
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

    #[test]
    fn a_model_that_says_its_tokens_is_let_in_by_those() {
        // MiniMax H3 in int8.
        use super::AttentionCopies::{EightBit, Sol};
        // A limit of so many GiB leaves 701 MiB less on an RTX 4090 (cr-619).
        let admit_as = |lane, copies, limit: u64, geometry| {
            let (peak_activation_bytes, min_activation_bytes) =
                estimate_invoke_activation_working_set(Some(geometry), 5376, 0, 1, copies, lane);
            let card = limit * GIB - 701 * MIB + DEFAULT_DRIVER_OVERHEAD_BYTES;
            Arc::new(GpuDeviceResidency::new(-1, card)).evaluate_live_admission(
                &LiveAdmissionSpec {
                    total_weight_bytes: 18 * GIB,
                    pinned_weight_bytes: 80 * MIB,
                    block_vmm_bytes: vec![370 * MIB; 50],
                    peak_activation_bytes,
                    min_activation_bytes,
                    steps: 8,
                },
                &BTreeSet::new(),
            )
        };
        let admit_in = |copies, limit, geometry| admit_as(QuantLane::Int8ConvRot, copies, limit, geometry);
        let admit = |limit, geometry| admit_in(EightBit, limit, geometry);
        let refused = |decision| matches!(decision, Err(LiveAdmissionRefusal::InfeasibleFloor { .. }));
        // 15 s with much to go by don't fit in 10 GiB, though they would by the video's size.
        let sized = strassen::DenoiseGeometry::video(1344, 768, 362);
        let video = |tokens| sized.with_sequence_tokens(tokens, tokens);
        assert!(admit(10, sized).is_ok());
        assert!(refused(admit(10, video(300_000))));
        // An upscale to 2160p computes one window at a time, and that does fit.
        let upscale = strassen::DenoiseGeometry::video(3840, 2176, 124);
        assert!(refused(admit(12, upscale)));
        let by_windows = upscale.with_sequence_tokens(97_920, 97_920);
        assert!(admit(12, by_windows).is_ok());
        // Its latents are upscaled whole before that, which needs more than a window.
        let with_latents = by_windows.with_beside_steps_bytes(8_256 * MIB);
        assert!(admit(6, by_windows).is_ok() && refused(admit(8, with_latents)) && admit(10, with_latents).is_ok());
        // One of two cards in cr-590: 19,902 tokens took 2,356 MiB to work in and 1,634 to exchange them.
        let (taken, _) = estimate_invoke_activation_working_set(Some(video(39_804)), 5376, 0, 2, EightBit, QuantLane::Int8ConvRot);
        assert!(taken.abs_diff(3990 * MIB) < 20 * MIB, "{} MiB", taken / MIB);
        // On every number of cards H3 offers, the least holds whole attention, 90 KB a token, and what the exchange allocates,
        // and at most 2 % of that more.
        for cards in [2, 4, 7, 8] {
            let plan = strassen::dist::UlyssesPlan::new(cards, 20_000 * cards, 56, 128).unwrap();
            let packed: usize = (1..cards).map(|other| plan.transfer_elems(0, other)).sum();
            let exchanged = (4 * 2 * (plan.head_shard_elems(0) + packed)) as u64;
            let geometry = video(20_000 * cards as u32);
            let held = estimate_invoke_activation_working_set(Some(geometry), 5376, 0, cards, EightBit, QuantLane::Int8ConvRot).1 - 20_000 * 50 * 5376 / 3;
            let page = 2 * MIB;
            assert!(held + page >= exchanged, "{cards} cards: {held} for {exchanged}");
            assert!(held <= exchanged + exchanged / 50 + page, "{cards} cards: {held} for {exchanged}");
        }
        // On one card the attention goes by groups of heads where a step doesn't fit whole. The planner's least for 15 s from
        // text is 3,560 MiB beside the weights, dense and with Sol, and the run's own tensors take 300 (minimax-h3's
        // `a_step_fits_wherever_admission_lets_it_in`).
        let least = |tokens| estimate_invoke_activation_working_set(Some(video(tokens)), 5376, 0, 1, Sol, QuantLane::Int8ConvRot).1 / MIB;
        assert!((3560 + 300..3560 + 500).contains(&least(109_190)), "{} MiB", least(109_190));
        for copies in [AttentionCopies::None, EightBit, Sol] {
            // Each stretch of tokens has 6 rows of modulation in each of 50 blocks.
            let admit = |limit, made, read, stretches: u64| {
                let video = video(made + read).with_reference_tokens(read).with_sol_steps(true);
                admit_in(copies, limit, video.with_tables_bytes(stretches * 50 * 6 * 5376 * 2))
            };
            assert!(admit(6, 37_746, 43_410, 17).is_ok(), "5 s with a clip as long");
            assert!(admit(6, 109_190, 0, 3).is_ok(), "15 s from text");
            assert!(admit(6, 37_746, 124_160, 37).is_ok(), "5 s with a clip of 15");
            assert!(refused(admit(6, 150_000, 0, 3)));
            assert!(refused(admit(6, 109_098, 124_160, 37)));
            assert!(admit(8, 109_098, 124_160, 37).is_ok(), "15 s with a clip as long");
        }
        // In 4 bits and in `fp8` the attention stays whole, and 5 s by a clip that groups let in on 6 GB would end in the first step.
        for lane in [QuantLane::Nvfp4, QuantLane::Fp8Rowwise] {
            let by_a_clip = video(81_156).with_reference_tokens(43_410).with_sol_steps(true).with_tables_bytes(17 * 50 * 6 * 5376 * 2);
            assert!(refused(admit_as(lane, Sol, 6, by_a_clip)) && admit_as(lane, Sol, 12, by_a_clip).is_ok());
        }
        // 15 s from text ran in 4 bits with 12 GiB (#6356).
        let from_text = video(109_190).with_sol_steps(true).with_tables_bytes(3 * 50 * 6 * 5376 * 2);
        assert!(admit_as(QuantLane::Nvfp4, Sol, 12, from_text).is_ok());
        // On several it stays whole, and in 16 bits needs less, whoever chose it.
        let on_two = |copies| estimate_invoke_activation_working_set(Some(video(90_000).with_sol_steps(true)), 5376, 0, 2, copies, QuantLane::Int8ConvRot).1;
        assert!(on_two(AttentionCopies::None) < on_two(EightBit) && on_two(EightBit) < on_two(Sol));
        for (profile, pinned, arch, copies) in [
            (InferenceProfile::Fast, None, SmArch::Sm89, Sol),
            (InferenceProfile::Fast, Some(AttentionBackend::Auto), SmArch::Sm120, Sol),
            (InferenceProfile::Fast, Some(AttentionBackend::Int8Mma), SmArch::Sm120, EightBit),
            (InferenceProfile::Fast, Some(AttentionBackend::Cudnn), SmArch::Sm89, AttentionCopies::None),
            (InferenceProfile::Exact, None, SmArch::Sm89, AttentionCopies::None),
            (InferenceProfile::Quality, None, SmArch::Sm120, AttentionCopies::None),
            (InferenceProfile::Quality, Some(AttentionBackend::BlockSparseInt8Mma), SmArch::Sm89, Sol),
            (InferenceProfile::Fast, None, SmArch::Sm90, AttentionCopies::None),
        ] {
            assert_eq!(AttentionCopies::of(profile, pinned, arch), copies, "{profile:?} {pinned:?} {arch:?}");
        }
        // A clip counts as thinned out as it can be, but others make room for all of it.
        let thinned = admit_in(AttentionCopies::None, 6, sized.with_sequence_tokens(56_940, 81_182)).unwrap();
        assert_eq!(thinned.peak_activation_bytes, admit(24, video(81_182)).unwrap().peak_activation_bytes);
        assert!(thinned.min_activation_bytes < 2300 * MIB);
    }

    #[test]
    fn prefix_request_budget_is_the_admitted_plans_weight_reservation() {
        // #5295 requested `usable - activation estimate`; for a striped plan (a quarter of the
        // estimate) that pinned most of the blocks the plan streams.
        let dev = Arc::new(GpuDeviceResidency::new(-1, 6 * GIB));
        let spec = |peak_activation_bytes, min_activation_bytes| LiveAdmissionSpec {
            total_weight_bytes: GIB + 30 * 200 * MIB,
            pinned_weight_bytes: GIB,
            block_vmm_bytes: vec![200 * MIB; 30],
            peak_activation_bytes,
            min_activation_bytes,
            steps: 8,
        };

        let striped = dev
            .evaluate_live_admission(&spec(5632 * MIB, 1280 * MIB), &BTreeSet::new())
            .expect("striped floor fits");
        assert!(matches!(
            striped.residency_mode,
            strassen::exec::ResidencyMode::ActivationStriped { .. }
        ));
        assert_eq!(striped.activation_reservation_bytes(), 1280 * MIB);
        assert_eq!(striped.weight_reservation_bytes(), GIB + 200 * MIB);

        let partial = dev
            .evaluate_live_admission(&spec(GIB, 512 * MIB), &BTreeSet::new())
            .expect("partial prefix fits");
        let strassen::exec::ResidencyMode::PartialResidentPin {
            resident_blocks,
            ring_slots,
        } = partial.residency_mode
        else {
            panic!(
                "expected PartialResidentPin, got {:?}",
                partial.residency_mode
            );
        };
        assert_eq!(partial.activation_reservation_bytes(), GIB);
        assert_eq!(
            partial.weight_reservation_bytes(),
            GIB + (resident_blocks + ring_slots) as u64 * 200 * MIB
        );
    }
}
