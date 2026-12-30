//! Runtime-owned device-resident tensor store (`DeviceTensorStore`) backing immutable
//! `Tensor<'r>` and mutable versioned `State<'r>` across separate [`CompiledPlan`] executions
//! with zero per-step host D2H/H2D round-trips (`cr-434` §6 & §7, `cr-444` P0-2).
//!
//! Security & safety invariants:
//! - Every [`DeviceTensorStore`] owns a process-global monotonic `store_id` and optional
//!   `device_ordinal`. Both [`DeviceTensorId`] and [`StateSlotId`] embed `(store_id, device_ordinal)`
//!   and intentionally do NOT implement `Serialize` or `Deserialize`, preventing handle forgery
//!   and cross-store aliasing.
//! - Every [`StateSlot`] mutation requires the consumed `expected_version`, and multi-slot
//!   updates publish atomically through [`DeviceTensorStore::commit_state_group`].
//! - No public host spill tier exists; the planner-owned host-RAM tier (`Q1 Option-B`) is
//!   strictly crate-private, `varena::PinnedHostBudget`-governed, and performs zero disk I/O.
//!   Missing or invalidated backing fails loudly with [`ExecError::ValueLost`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::Engine;
use crate::exec::check::CheckReceipt;
use crate::exec::copies_ahead;
use crate::ShortAt;
use crate::exec::executor::ExecError;
#[cfg(feature = "cuda")]
use crate::exec::executor::map_strassen_err;
use crate::exec::graph::{TensorDesc, ValId};
use crate::exec::planner::ResidencyMode;

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{ContextHandle, CuDevicePtr, CudaDriver, DeviceBuf, InitProof, PinnedHostBuf, RamToLock, UninitByteSlice};
#[cfg(feature = "cuda")]
use crate::engine::CudaEngineInner;

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_store_id() -> u64 {
    NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Opaque, non-serializable handle to a tensor owned by one [`DeviceTensorStore`] instance.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceTensorId {
    pub(crate) store_id: u64,
    pub(crate) device_ordinal: Option<usize>,
    id: u64,
    generation: u64,
    desc: TensorDesc,
    byte_len: u64,
}

impl DeviceTensorId {
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }
    #[inline]
    pub fn store_id(&self) -> u64 {
        self.store_id
    }
    #[inline]
    pub fn device_ordinal(&self) -> Option<usize> {
        self.device_ordinal
    }
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// Graph input supplied to [`crate::exec::execute_plan_with_bindings`] or
/// [`crate::exec::LiveExecBackend::execute_plan_with_bindings`].
#[derive(Debug, Clone)]
pub enum ExecInput<'a> {
    /// Borrowed host bytes uploaded via H2D into the planned arena slice.
    Host(&'a [u8]),
    /// Backend-owned device tensor copied directly DtoD on `compute_stream` (zero host transfer).
    Device(DeviceTensorId),
    /// Backend-owned resident CUDA device tensor bound directly by VA with ZERO arena DtoD copy
    /// (used for unaliased persistent KV buffers during capture-safe single-token LLM decode).
    DeviceDirect(DeviceTensorId),
}

impl<'a> From<&'a [u8]> for ExecInput<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self::Host(bytes)
    }
}
impl<'a> From<&'a Vec<u8>> for ExecInput<'a> {
    fn from(bytes: &'a Vec<u8>) -> Self {
        Self::Host(bytes.as_slice())
    }
}
impl From<DeviceTensorId> for ExecInput<'_> {
    fn from(handle: DeviceTensorId) -> Self {
        Self::Device(handle)
    }
}

/// Destination storage class for one declared graph output after `TerminalJoin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecOutputBinding {
    Host,
    Device,
}

/// One output value in exact `graph.outputs` declaration order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundOutputValue {
    Host(Vec<u8>),
    Device(DeviceTensorId),
}

/// Output handles, host buffers, and execution receipt returned by `execute_plan_with_bindings`.
///
/// `ordered_outputs` owns one logical reference per `Device` position in `graph.outputs` (so
/// repeated `[y, y]` shares one physical allocation with refcount 2, charged once).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundExecOutput {
    pub ordered_outputs: Vec<BoundOutputValue>,
    pub host_outputs: BTreeMap<ValId, Vec<u8>>,
    pub device_outputs: BTreeMap<ValId, DeviceTensorId>,
    pub residency_mode: ResidencyMode,
    pub allocations_during_run: u64,
    pub check_receipt: CheckReceipt,
}

/// Opaque, non-serializable identifier for a transactional versioned state slot inside one
/// [`DeviceTensorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSlotId {
    pub(crate) store_id: u64,
    pub(crate) device_ordinal: Option<usize>,
    id: u64,
}

impl StateSlotId {
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }
    #[inline]
    pub fn store_id(&self) -> u64 {
        self.store_id
    }
    #[inline]
    pub fn device_ordinal(&self) -> Option<usize> {
        self.device_ordinal
    }
}

/// Committed snapshot of a versioned state slot (`cr-434` §6 & §7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSlot {
    pub current: DeviceTensorId,
    pub version: u64,
}

/// Undo backup covering ONLY the overwritten sub-region of an in-place `write_slice` state
/// transition (`API-REVISION` A5 / P13), restored automatically if the group commit aborts.
pub struct SliceUndoRegion {
    pub(crate) slot_id: StateSlotId,
    pub(crate) target: DeviceTensorId,
    pub(crate) runs: Vec<(usize, usize, usize)>,
    pub(crate) saved_cpu: Option<Vec<u8>>,
    #[cfg(feature = "cuda")]
    pub(crate) saved_cuda: Option<DeviceBuf>,
}

impl SliceUndoRegion {
    /// Owning state slot whose sub-region was saved.
    #[inline]
    pub fn slot_id(&self) -> StateSlotId {
        self.slot_id
    }

    /// Total bytes backed up for undo (equal to the written slice, never the whole ring buffer).
    #[inline]
    pub fn undo_bytes(&self) -> usize {
        self.runs.iter().map(|&(_, _, len)| len).sum()
    }
}

/// Compute contiguous `(dst_byte_offset, src_byte_offset, byte_len)` copy runs for writing
/// `update_shape` into `base_shape` at per-axis start offsets `axis_starts` (length == rank).
pub(crate) fn compute_write_slice_runs(
    base_shape: &[usize],
    update_shape: &[usize],
    axis_starts: &[usize],
    elem_bytes: usize,
    context: &str,
) -> Result<Vec<(usize, usize, usize)>, ExecError> {
    if base_shape.len() != update_shape.len() || base_shape.len() != axis_starts.len() {
        return Err(ExecError::Backend {
            context: context.to_owned(),
            detail: format!(
                "write_slice rank mismatch: base={base_shape:?} update={update_shape:?} starts={axis_starts:?}"
            ),
        });
    }
    let rank = base_shape.len();
    for a in 0..rank {
        let end =
            axis_starts[a]
                .checked_add(update_shape[a])
                .ok_or_else(|| ExecError::Backend {
                    context: context.to_owned(),
                    detail: format!("write_slice axis {a} offset overflow"),
                })?;
        if end > base_shape[a] {
            return Err(ExecError::Backend {
                context: context.to_owned(),
                detail: format!(
                    "write_slice axis {a} range {}..{end} out of bounds for dim {}",
                    axis_starts[a], base_shape[a]
                ),
            });
        }
    }
    if update_shape.contains(&0) {
        return Ok(Vec::new());
    }
    let mut split = rank;
    while split > 0
        && update_shape[split - 1] == base_shape[split - 1]
        && axis_starts[split - 1] == 0
    {
        split -= 1;
    }
    let outer_rank = split.saturating_sub(1);
    let inner_elems: usize = update_shape[outer_rank..].iter().product();
    let run_bytes = inner_elems * elem_bytes;

    let mut base_strides = vec![1usize; rank];
    let mut upd_strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        base_strides[a] = base_strides[a + 1] * base_shape[a + 1];
        upd_strides[a] = upd_strides[a + 1] * update_shape[a + 1];
    }

    let outer_count: usize = update_shape[..outer_rank].iter().product();
    let mut runs = Vec::with_capacity(outer_count);
    let mut coords = vec![0usize; outer_rank];
    let tail_dst_base = if outer_rank < rank {
        axis_starts[outer_rank] * base_strides[outer_rank]
    } else {
        0
    };
    for _ in 0..outer_count {
        let mut dst_elem = tail_dst_base;
        let mut src_elem = 0usize;
        for a in 0..outer_rank {
            dst_elem += (axis_starts[a] + coords[a]) * base_strides[a];
            src_elem += coords[a] * upd_strides[a];
        }
        runs.push((dst_elem * elem_bytes, src_elem * elem_bytes, run_bytes));
        for a in (0..outer_rank).rev() {
            coords[a] += 1;
            if coords[a] < update_shape[a] {
                break;
            }
            coords[a] = 0;
        }
    }
    Ok(runs)
}

/// Two-phase transactional run applier (`A15` / `cr-447`):
/// 1. Saves EVERY overwritten run into the undo buffer BEFORE modifying any destination bytes.
/// 2. Applies each run; if run `idx` returns `Err`, immediately attempts EVERY rollback across
///    `0..=idx` in reverse order and surfaces `lost(err, rollback_failure)` if any restore fails.
fn apply_write_slice_runs_transactional<C, E>(
    ctx: &mut C,
    runs: &[(usize, usize, usize)],
    mut save_run: impl FnMut(&mut C, usize, usize, usize, usize) -> Result<(), E>,
    mut apply_run: impl FnMut(&mut C, usize, usize, usize, usize) -> Result<(), E>,
    mut restore_run: impl FnMut(&mut C, usize, usize, usize) -> Result<(), E>,
    lost: impl FnOnce(E, E) -> E,
) -> Result<(), E> {
    let mut cursor = 0usize;
    let mut saved_offsets = Vec::with_capacity(runs.len());
    for (idx, &(dst_off, _, len)) in runs.iter().enumerate() {
        save_run(ctx, idx, cursor, dst_off, len)?;
        saved_offsets.push((dst_off, cursor, len));
        cursor += len;
    }
    for (idx, &(dst_off, src_off, len)) in runs.iter().enumerate() {
        if let Err(err) = apply_run(ctx, idx, dst_off, src_off, len) {
            let mut rollback_failure = None;
            for &(r_dst, r_undo, r_len) in saved_offsets[..=idx].iter().rev() {
                if let Err(failure) = restore_run(ctx, r_dst, r_undo, r_len) {
                    rollback_failure.get_or_insert(failure);
                }
            }
            return Err(match rollback_failure {
                Some(failure) => lost(err, failure),
                None => err,
            });
        }
    }
    Ok(())
}

fn failed_slice_restore(
    target: &DeviceTensorId,
    original: ExecError,
    rollback: ExecError,
) -> ExecError {
    ExecError::ValueLost {
        tensor_id: target.id,
        handle_generation: target.generation,
        live_generation: target.generation,
        reason: format!("{original}. Slice rollback failed: {rollback}"),
    }
}

/// A tensor's bytes in the computer's RAM.
pub struct HostBytes(Bytes);

enum Bytes {
    Ordinary(Vec<u8>),
    /// Page-locked: the card copies from there by itself, and twice as fast.
    #[cfg(feature = "cuda")]
    Locked(PinnedHostBuf),
}

#[cfg(feature = "cuda")]
impl HostBytes {
    /// `len` page-locked bytes, if the machine has room for them. Who asks has them in the budget.
    pub(crate) fn lock(driver: &Arc<CudaDriver>, context: ContextHandle, len: usize) -> Option<Self> {
        Self::lock_filled(driver, context, len, |ram| ram.zero())
    }

    fn lock_filled(driver: &Arc<CudaDriver>, context: ContextHandle, len: usize, fill: fn(UninitByteSlice<'_>) -> InitProof) -> Option<Self> {
        let mut ram = RamToLock::counted_elsewhere(len)?;
        let filled = fill(ram.as_uninit());
        let locked = driver.push_context(context).and_then(|_current| ram.lock(Arc::clone(driver), filled));
        locked.map(|locked| Self(Bytes::Locked(locked))).inspect_err(|err| tracing::info!("RAM isn't page-locked: {err}")).ok()
    }

    pub(crate) fn locked(&self) -> Option<&PinnedHostBuf> {
        if let Bytes::Locked(locked) = &self.0 { Some(locked) } else { None }
    }

    pub(crate) fn locked_mut(&mut self) -> Option<&mut PinnedHostBuf> {
        if let Bytes::Locked(locked) = &mut self.0 { Some(locked) } else { None }
    }
}

impl HostBytes {
    /// `len` bytes for what is kept of a chat: page-locked ones. `None` if there are none to be had.
    pub(crate) fn for_chat(engine: &Engine, len: usize) -> Option<Self> {
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = engine.cuda_inner() {
            return Self::lock_filled(&cuda.driver_arc(), cuda.context_handle(), len, zero_by_threads);
        }
        let _ = engine;
        cfg!(test).then(|| vec![0; len].into())
    }

    /// Whether they are such bytes. Without a card only this crate's own tests have some.
    fn is_for_chat(&self) -> bool {
        match &self.0 {
            Bytes::Ordinary(_) => cfg!(test),
            #[cfg(feature = "cuda")]
            Bytes::Locked(_) => true,
        }
    }
}

impl From<Vec<u8>> for HostBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Bytes::Ordinary(bytes))
    }
}

impl Clone for HostBytes {
    fn clone(&self) -> Self {
        self.to_vec().into()
    }
}

impl std::ops::Deref for HostBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Bytes::Ordinary(bytes) => bytes,
            #[cfg(feature = "cuda")]
            Bytes::Locked(locked) => locked.as_slice(),
        }
    }
}

impl std::ops::DerefMut for HostBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            Bytes::Ordinary(bytes) => bytes,
            #[cfg(feature = "cuda")]
            Bytes::Locked(locked) => locked.as_mut_slice(),
        }
    }
}

impl AsRef<[u8]> for HostBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

enum TensorBacking {
    #[cfg(feature = "cuda")]
    CudaDevice(DeviceBuf),
    CpuResident(Arc<HostBytes>),
    /// Planner-owned host-RAM tier (`Q1 Option-B`): strictly crate-private, charged against
    /// `varena::PinnedHostBudget`, zero disk I/O.
    HostRamTier {
        bytes: Arc<HostBytes>,
        _budget_reservation: varena::PinnedHostReservation,
    },
}

/// Later each time it's asked, whichever model's tensor or chat it's for.
pub(crate) fn now() -> u64 {
    static CLOCK: AtomicU64 = AtomicU64::new(1);
    CLOCK.fetch_add(1, Ordering::Relaxed)
}

/// Something of a saved chat without a store, mostly a tensor, in [RAM for that](HostBytes::for_chat). Nobody needs it just then, so that RAM is
/// [spare](varena::PinnedHostBudget::gives_way).
pub(crate) struct InRam {
    desc: TensorDesc,
    bytes: Arc<HostBytes>,
    reservation: varena::PinnedHostReservation,
    touch_seq: u64,
}

impl InRam {
    /// Zeroes, if the budget has room for them. With `takes_place`, what's spare already makes way.
    fn zeros(engine: &Engine, desc: TensorDesc, len: usize, budget: &Arc<varena::PinnedHostBudget>, takes_place: bool) -> Option<Self> {
        let reservation = budget.try_reserve_spare(len, takes_place)?;
        Some(Self { desc, bytes: Arc::new(HostBytes::for_chat(engine, len)?), reservation, touch_seq: now() })
    }

    /// The tokens of a chat. With `takes_place`, what's spare already makes way.
    pub(crate) fn tokens(engine: &Engine, tokens: &[u32], budget: &Arc<varena::PinnedHostBudget>, takes_place: bool) -> Option<Self> {
        let desc = TensorDesc::contiguous([tokens.len()], crate::exec::graph::DType::I32);
        let mut kept = Self::zeros(engine, desc, size_of_val(tokens), budget, takes_place)?;
        let bytes = Arc::get_mut(&mut kept.bytes)?;
        bytes.chunks_exact_mut(4).zip(tokens).for_each(|(at, token)| at.copy_from_slice(&token.to_le_bytes()));
        Some(kept)
    }

    pub(crate) fn as_tokens(&self) -> Vec<u32> {
        self.bytes.as_chunks().0.iter().map(|&token| u32::from_le_bytes(token)).collect()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn for_test(len: usize, budget: &Arc<varena::PinnedHostBudget>) -> Option<Self> {
        let desc = TensorDesc::contiguous([len], crate::exec::graph::DType::U8);
        Some(Self { desc, bytes: Arc::new(vec![0u8; len].into()), reservation: budget.try_reserve_spare(len, false)?, touch_seq: now() })
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
}

/// Several threads fill it. The system gives memory a page at a time as each is first written, which takes one of them three times as long as
/// the copy from the card that follows (4 GB: 3.4 s, and 1.1 s with eight).
#[cfg(feature = "cuda")]
fn zero_by_threads(ram: UninitByteSlice<'_>) -> InitProof {
    let threads = std::thread::available_parallelism().map_or(1, |all| all.get().min(8));
    let part = ram.len().div_ceil(threads).max(1 << 20);
    std::thread::scope(|scope| {
        let (mut rest, mut parts) = (ram, vec![]);
        while rest.len() > part {
            let (one, more) = rest.split_at(part);
            parts.push(scope.spawn(move || one.zero()));
            rest = more;
        }
        let last = rest.zero();
        parts.into_iter().map(|part| part.join().expect("it only writes")).fold(last, InitProof::combine)
    })
}

impl TensorBacking {
    #[inline]
    fn kind_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::CudaDevice(_) => "CudaDevice",
            Self::CpuResident(_) => "CpuResident",
            Self::HostRamTier { .. } => "HostRamTier",
        }
    }
}

fn validate_write_slice_run_bounds(
    runs: &[(usize, usize, usize)],
    dst_len: usize,
    src_len: usize,
    context: &str,
) -> Result<(), ExecError> {
    for &(dst_off, src_off, len) in runs {
        let dst_end = dst_off.checked_add(len).ok_or_else(|| ExecError::Backend {
            context: context.to_owned(),
            detail: format!("destination range overflow: {dst_off} + {len}"),
        })?;
        if dst_end > dst_len {
            return Err(ExecError::Backend {
                context: context.to_owned(),
                detail: format!("destination range {dst_off}..{dst_end} out of bounds (len={dst_len})"),
            });
        }
        let src_end = src_off.checked_add(len).ok_or_else(|| ExecError::Backend {
            context: context.to_owned(),
            detail: format!("source range overflow: {src_off} + {len}"),
        })?;
        if src_end > src_len {
            return Err(ExecError::Backend {
                context: context.to_owned(),
                detail: format!("source range {src_off}..{src_end} out of bounds (len={src_len})"),
            });
        }
    }
    Ok(())
}

/// Where RAM lacks for what travels with a graph's blocks.
pub(crate) const TRAVELLING: &str = "what_travels_with_blocks";

/// RAM for a tensor that leaves the device, and its bytes, if a [copy](copies_ahead) was made before.
type RamToLeaveFor = (varena::PinnedHostReservation, Option<Arc<HostBytes>>);

/// See [`DeviceTensorStore::ram_for`].
pub(crate) struct RamForTensor {
    pub(crate) bytes: HostBytes,
    reserved: varena::PinnedHostReservation,
}

struct TensorEntry {
    generation: u64,
    desc: TensorDesc,
    byte_len: u64,
    refcount: usize,
    /// How many of `refcount` are [saved chats'](DeviceTensorStore::retain_saved).
    saved: usize,
    /// Its rows of the tokens before this one are a saved chat's, or were. Nobody writes them any more.
    saved_to: usize,
    /// The running chat that writes the rows behind those, by its request and its handle.
    writer: Option<(u64, u64)>,
    touch_seq: u64,
    /// [`DeviceTensorStore::stays_on_device`].
    stays: bool,
    /// There's a [copy](copies_ahead) of it, and nobody could write it since.
    copied: bool,
    backing: TensorBacking,
}

impl TensorEntry {
    fn only_saved(&self) -> bool {
        self.saved > 0 && self.writer.is_none()
    }

    /// Nobody but saved chats holds it.
    fn is_idle(&self) -> bool {
        self.saved > 0 && self.refcount == self.saved
    }
}

/// Runtime-owned store for device-resident immutable tensors, generation fencing
/// (`ExecError::ValueLost`), alias refcounting, planner-owned host-RAM tiering (`Q1 Option-B`),
/// and atomic versioned `StateSlot` commits.
pub struct DeviceTensorStore {
    store_id: u64,
    device_ordinal: Option<usize>,
    generation: u64,
    next_tensor_id: u64,
    next_state_id: u64,
    entries: BTreeMap<u64, TensorEntry>,
    states: BTreeMap<StateSlotId, StateSlot>,
    resident_tensor_bytes: u64,
    host_ram_tier_bytes: u64,
    /// See [`Self::set_earlier_points`].
    earlier_points: BTreeSet<u64>,
    host_ram_budget: Arc<varena::PinnedHostBudget>,
    use_live_host_admission: bool,
    /// Something of a saved chat was forgotten since this was last asked.
    forgot: bool,
    host_ram_reclaim: Option<Arc<dyn Fn(usize) -> usize + Send + Sync>>,
    #[cfg(feature = "cuda")]
    readback_staging: std::sync::Mutex<Option<crate::cuda_ffi::PinnedHostBuf>>,
}

impl Default for DeviceTensorStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceTensorStore {
    pub fn new() -> Self {
        Self::with_device_ordinal(None)
    }

    pub fn with_device_ordinal(device_ordinal: Option<usize>) -> Self {
        Self::with_host_ram_budget_inner(
            device_ordinal,
            Arc::clone(varena::global_pinned_host_budget()),
            true,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn with_host_ram_budget(
        device_ordinal: Option<usize>,
        host_ram_budget: Arc<varena::PinnedHostBudget>,
    ) -> Self {
        Self::with_host_ram_budget_inner(device_ordinal, host_ram_budget, false)
    }

    fn with_host_ram_budget_inner(
        device_ordinal: Option<usize>,
        host_ram_budget: Arc<varena::PinnedHostBudget>,
        use_live_host_admission: bool,
    ) -> Self {
        Self {
            store_id: next_store_id(),
            device_ordinal,
            generation: 1,
            next_tensor_id: 1,
            next_state_id: 1,
            entries: BTreeMap::new(),
            states: BTreeMap::new(),
            resident_tensor_bytes: 0,
            host_ram_tier_bytes: 0,
            earlier_points: BTreeSet::new(),
            host_ram_budget,
            use_live_host_admission,
            forgot: false,
            host_ram_reclaim: None,
            #[cfg(feature = "cuda")]
            readback_staging: std::sync::Mutex::new(None),
        }
    }

    /// A reusable snapshot is independent of any host-tier source or DMA staging buffer.
    pub(crate) fn reserve_snapshot(&self, bytes: usize) -> Option<varena::PinnedHostReservation> {
        if self.use_live_host_admission {
            self.host_ram_budget.try_reserve_live(bytes)
        } else {
            self.host_ram_budget.try_reserve(bytes)
        }
    }

    /// Reserve `bytes` of pinned host RAM for a Tier 1 `KvCache` slab against the single
    /// authoritative `varena::PinnedHostBudget` (plus cross-process `RS-10` host ledger admission
    /// when live admission is enabled, and optional host-RAM reclaim hook on contention). Last, idle
    /// models make way.
    pub(crate) fn reserve_kv_host_budget(
        &self,
        bytes: usize,
    ) -> Option<(
        varena::PinnedHostReservation,
        Option<varena::ledger::host::HostPinReservation>,
    )> {
        let try_once = || {
            if self.use_live_host_admission {
                self.host_ram_budget
                    .try_reserve_live_for_alloc(bytes)
                    .map(|(res, pin)| (res, Some(pin)))
            } else {
                self.host_ram_budget
                    .try_reserve(bytes)
                    .map(|res| (res, None))
            }
        };
        if let Some(got) = try_once() {
            return Some(got);
        }
        if let Some(reclaim) = self.host_ram_reclaim.as_ref() {
            loop {
                let limit = self.host_ram_budget.limit_bytes();
                if bytes > limit {
                    break;
                }
                let budget_deficit = bytes.saturating_sub(self.host_ram_budget.remaining_bytes());
                // When live RS-10 admission rejects while `budget_deficit == 0` (system RAM below
                // the safety floor despite local budget headroom), still ask the reclaim hook to
                // evict `bytes.max(1)` of idle/reclaimable host pages before giving up.
                let ask = if budget_deficit > 0 {
                    budget_deficit
                } else {
                    bytes.max(1)
                };
                let freed = reclaim(ask);
                if let Some(got) = try_once() {
                    return Some(got);
                }
                if freed == 0 {
                    break;
                }
            }
        }
        self.host_ram_budget.or_from_idle(bytes, try_once)
    }

    pub(crate) fn snapshot_admission_allows(&self, bytes: usize) -> bool {
        !self.use_live_host_admission || varena::live_host_admission_allows(bytes)
    }

    pub(crate) fn host_ram_budget(&self) -> &Arc<varena::PinnedHostBudget> {
        &self.host_ram_budget
    }

    pub(crate) fn set_host_ram_budget(&mut self, budget: Arc<varena::PinnedHostBudget>) {
        self.host_ram_budget = budget;
        self.use_live_host_admission = false;
    }

    pub(crate) fn set_host_ram_reclaim(
        &mut self,
        reclaim: Arc<dyn Fn(usize) -> usize + Send + Sync>,
    ) {
        self.host_ram_reclaim = Some(reclaim);
    }

    /// RAM for tensors that have to leave the device. What this session only caches there makes way first, then idle models do.
    fn try_reserve_host_ram_tier(
        &self,
        len: usize,
        at: ShortAt,
        location: &'static str,
    ) -> Result<varena::PinnedHostReservation, ExecError> {
        if let Some(res) = self.host_ram_budget.try_reserve(len) {
            return Ok(res);
        }
        if let Some(reclaim) = self.host_ram_reclaim.as_ref() {
            loop {
                let limit = self.host_ram_budget.limit_bytes();
                if len > limit {
                    break;
                }
                let deficit = len.saturating_sub(self.host_ram_budget.remaining_bytes());
                if deficit == 0 {
                    if let Some(res) = self.host_ram_budget.try_reserve(len) {
                        return Ok(res);
                    }
                    break;
                }
                let freed = reclaim(deficit);
                if let Some(res) = self.host_ram_budget.try_reserve(len) {
                    return Ok(res);
                }
                if freed == 0 {
                    break;
                }
            }
        }
        let ram = &self.host_ram_budget;
        ram.or_from_idle(len, || ram.try_reserve(len)).ok_or_else(|| ExecError::out_of_ram(at, location, len, ram))
    }

    /// RAM for a tensor of `len` bytes that leaves the device. An earlier point of a chat takes no place of [other models' chats](InRam).
    fn ram_to_leave_for(&mut self, tensor: &DeviceTensorId, len: usize, location: &'static str) -> Result<RamToLeaveFor, ExecError> {
        let copy = self.take_copy(tensor).map(|copy| copy.bytes);
        let ram = &self.host_ram_budget;
        let reserved = if self.is_earlier_point(tensor.id) && ram.spare_bytes() > 0 {
            ram.try_reserve_beside_spare(len).ok_or_else(|| ExecError::out_of_ram(ShortAt::HostRamTier, location, len, ram))
        } else {
            self.try_reserve_host_ram_tier(len, ShortAt::HostRamTier, location)
        };
        Ok((reserved?, copy))
    }

    /// Whether a [copy](copies_ahead) of it would save time when its model leaves the card. An earlier point of a chat isn't worth one.
    pub(crate) fn wants_copy(&self, tensor: &DeviceTensorId) -> bool {
        self.idle_bytes_on_device(tensor).is_some_and(|bytes| bytes > 0) && !self.is_earlier_point(tensor.id) && !self.is_copied(tensor)
    }

    fn is_copied(&self, tensor: &DeviceTensorId) -> bool {
        self.entries.get(&tensor.id).is_some_and(|entry| entry.copied)
    }

    /// Whether there is one that counts, and that hasn't made way since.
    pub(crate) fn has_copy(&self, tensor: &DeviceTensorId) -> bool {
        self.is_copied(tensor) && copies_ahead::has((self.store_id, tensor.id))
    }

    /// Makes one, in the place of the last one or of an old one, or where RAM is free; with `takes_place`, others' make way. Says whether there is one now.
    pub(crate) fn copy_ahead(&mut self, engine: &Engine, tensor: &DeviceTensorId, takes_place: bool) -> bool {
        let of = (self.store_id, tensor.id);
        let Some(entry) = self.entries.get(&tensor.id).filter(|entry| entry.is_idle()) else { return false };
        let (len, desc) = (entry.byte_len as usize, entry.desc.clone());
        let last = copies_ahead::take(of).filter(|last| last.len() == len).or_else(|| self.take_old_copy(Some(len)));
        let Some(mut copy) = last.or_else(|| InRam::zeros(engine, desc.clone(), len, &self.host_ram_budget, takes_place)) else { return false };
        copy.desc = desc;
        let (Some(to), Some(entry)) = (Arc::get_mut(&mut copy.bytes), self.entries.get_mut(&tensor.id)) else { return false };
        entry.copied = match &entry.backing {
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(buf) => {
                let read = |cuda: &Arc<CudaEngineInner>| cuda.bind_thread_context().and_then(|()| buf.download_sync(to, cuda.compute_stream()));
                engine.cuda_inner().and_then(read).inspect_err(|err| tracing::debug!("no copy of a saved chat is made ahead: {err}")).is_ok()
            }
            TensorBacking::CpuResident(bytes) => {
                to.copy_from_slice(bytes);
                true
            }
            TensorBacking::HostRamTier { .. } => false,
        };
        if entry.copied {
            copies_ahead::keep(of, copy);
        }
        entry.copied
    }

    /// Takes a tensor that only saved chats have out of the store and into RAM, by its copy if there is one. `None`: there's no RAM for it, or it
    /// isn't [RAM for chats](HostBytes::for_chat); it's still here then.
    pub(crate) fn take_to_ram(&mut self, engine: &Engine, tensor: &DeviceTensorId) -> Option<InRam> {
        if self.idle_bytes_on_device(tensor)? == 0 {
            return self.take_from_ram(tensor);
        }
        // An earlier point of a chat takes no other's place.
        let copy = self.take_copy(tensor).or_else(|| {
            let made = self.copy_ahead(engine, tensor, !self.is_earlier_point(tensor.id));
            made.then(|| self.take_copy(tensor))?
        })?;
        let entry = self.entries.remove(&tensor.id)?;
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(entry.byte_len);
        Some(InRam { touch_seq: entry.touch_seq, ..copy })
    }

    fn take_copy(&mut self, tensor: &DeviceTensorId) -> Option<InRam> {
        let entry = self.entries.get_mut(&tensor.id)?;
        std::mem::take(&mut entry.copied).then(|| copies_ahead::take((self.store_id, tensor.id)))?
    }

    /// A copy of a tensor that isn't here any more, or that only earlier points of a chat have by now.
    fn take_old_copy(&mut self, len: Option<usize>) -> Option<InRam> {
        let (tensor, copy) = copies_ahead::take_old(self.store_id, len, |tensor| !self.entries.contains_key(&tensor) || self.is_earlier_point(tensor))?;
        if let Some(entry) = self.entries.get_mut(&tensor) {
            entry.copied = false;
        }
        Some(copy)
    }

    /// Lets go of one of these. Not of all at once: unlocking takes 0.15 s a GB, and somebody may come meanwhile. Says whether there was one.
    pub(crate) fn drop_an_old_copy(&mut self) -> bool {
        self.take_old_copy(None).is_some()
    }

    /// As [`Self::release_saved`], for a chat that is saved anew. The RAM it had goes to the next copy, so a question that's being read needn't
    /// wait until it is unlocked.
    pub(crate) fn release_replaced(&mut self, handle: &DeviceTensorId) -> Result<(), ExecError> {
        self.validate_handle(handle, None, None, "release_replaced")?;
        if self.entries[&handle.id].refcount == 1 && self.host_ram_budget.can_give_way() && let Some(ram) = self.take_from_ram(handle) {
            copies_ahead::keep((self.store_id, handle.id), ram);
            return Ok(());
        }
        self.release_saved(handle).map(drop)
    }

    #[inline]
    pub fn store_id(&self) -> u64 {
        self.store_id
    }
    #[inline]
    pub fn device_ordinal(&self) -> Option<usize> {
        self.device_ordinal
    }
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }
    #[inline]
    pub fn live_tensor_count(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn resident_tensor_bytes(&self) -> u64 {
        self.resident_tensor_bytes
    }
    /// What the tensors `ids` take on the device, or will once they are back there.
    pub(crate) fn bytes_of(&self, ids: &BTreeSet<u64>) -> u64 {
        ids.iter().filter_map(|id| self.entries.get(id)).map(|entry| entry.byte_len).sum()
    }
    /// [`Self::bytes_of`] with every tensor that [`Self::stays_on_device`].
    pub(crate) fn bytes_kept_with(&self, ids: &BTreeSet<u64>) -> u64 {
        self.entries.iter().filter(|(id, entry)| entry.stays || ids.contains(*id)).map(|(_, entry)| entry.byte_len).sum()
    }
    /// What those of the tensors `ids` take that are on the device now.
    pub(crate) fn bytes_on_device(&self, ids: &BTreeSet<u64>) -> u64 {
        let there = self.places().filter(|(id, in_ram)| !in_ram && ids.contains(id)).map(|(id, _)| id).collect();
        self.bytes_of(&there)
    }
    /// Every tensor, and whether it is in RAM.
    pub(crate) fn places(&self) -> impl Iterator<Item = (u64, bool)> + '_ {
        self.entries.iter().map(|(&id, entry)| (id, matches!(entry.backing, TensorBacking::HostRamTier { .. })))
    }
    #[inline]
    pub fn host_ram_tier_bytes(&self) -> u64 {
        self.host_ram_tier_bytes
    }
    #[inline]
    pub fn host_ram_tier_tensor_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.backing, TensorBacking::HostRamTier { .. }))
            .count()
    }

    fn value_lost(&self, tensor_id: u64, handle_generation: u64, reason: String) -> ExecError {
        ExecError::ValueLost {
            tensor_id,
            handle_generation,
            live_generation: self.generation,
            reason,
        }
    }

    fn insert_resident(
        &mut self,
        desc: TensorDesc,
        byte_len: u64,
        backing: TensorBacking,
        context: &str,
    ) -> Result<DeviceTensorId, ExecError> {
        let declared = desc
            .byte_len()
            .map_err(|e| ExecError::InvalidTensorBinding {
                context: context.to_owned(),
                detail: e.to_string(),
            })?;
        if byte_len != declared {
            return Err(ExecError::ByteLengthMismatch {
                context: context.to_owned(),
                expected: usize::try_from(declared).unwrap_or(usize::MAX),
                actual: usize::try_from(byte_len).unwrap_or(usize::MAX),
            });
        }
        let id = self.next_tensor_id;
        self.next_tensor_id = self.next_tensor_id.saturating_add(1);
        let touch_seq = now();
        let is_host_tier = matches!(backing, TensorBacking::HostRamTier { .. });
        let handle = DeviceTensorId {
            store_id: self.store_id,
            device_ordinal: self.device_ordinal,
            id,
            generation: self.generation,
            desc: desc.clone(),
            byte_len: declared,
        };
        self.entries.insert(
            id,
            TensorEntry {
                generation: self.generation,
                desc,
                byte_len: declared,
                refcount: 1,
                saved: 0,
                saved_to: 0,
                writer: None,
                touch_seq,
                stays: false,
                copied: false,
                backing,
            },
        );
        if is_host_tier {
            self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_add(declared);
        } else {
            self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(declared);
        }
        Ok(handle)
    }

    fn lookup_entry(&self, handle: &DeviceTensorId, ctx: &str) -> Result<&TensorEntry, ExecError> {
        if handle.store_id != self.store_id {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!(
                    "foreign tensor handle {} belongs to store {} (live store is {})",
                    handle.id, handle.store_id, self.store_id
                ),
            });
        }
        if handle.device_ordinal != self.device_ordinal {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!(
                    "tensor handle {} device ordinal {:?} != store device ordinal {:?}",
                    handle.id, handle.device_ordinal, self.device_ordinal
                ),
            });
        }
        if handle.generation != self.generation {
            return Err(self.value_lost(
                handle.id,
                handle.generation,
                format!("{ctx}: stale generation"),
            ));
        }
        let Some(entry) = self.entries.get(&handle.id) else {
            return Err(self.value_lost(
                handle.id,
                handle.generation,
                format!("{ctx}: backing released"),
            ));
        };
        if entry.generation != handle.generation {
            return Err(self.value_lost(
                handle.id,
                handle.generation,
                format!("{ctx}: generation mismatch"),
            ));
        }
        if entry.desc != handle.desc || entry.byte_len != handle.byte_len {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!(
                    "handle {:?} ({} B) != entry {:?} ({} B)",
                    handle.desc, handle.byte_len, entry.desc, entry.byte_len
                ),
            });
        }
        Ok(entry)
    }

    fn validate_state_slot_id(
        &self,
        slot_id: StateSlotId,
        ctx: &str,
    ) -> Result<&StateSlot, ExecError> {
        if slot_id.store_id != self.store_id {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!(
                    "foreign state slot {} belongs to store {} (live store is {})",
                    slot_id.id, slot_id.store_id, self.store_id
                ),
            });
        }
        if slot_id.device_ordinal != self.device_ordinal {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!(
                    "state slot {} device ordinal {:?} != store device ordinal {:?}",
                    slot_id.id, slot_id.device_ordinal, self.device_ordinal
                ),
            });
        }
        let Some(slot) = self.states.get(&slot_id) else {
            return Err(self.value_lost(
                slot_id.id,
                0,
                format!("{ctx}: state slot does not exist or was invalidated"),
            ));
        };
        self.validate_handle(&slot.current, None, None, ctx)?;
        Ok(slot)
    }

    /// Validate that `handle` belongs to this store/device, is live and current-generation, and
    /// matches `expected_desc` / `expected_bytes`.
    pub fn validate_handle(
        &self,
        handle: &DeviceTensorId,
        expected_desc: Option<&TensorDesc>,
        expected_bytes: Option<u64>,
        context: &str,
    ) -> Result<(), ExecError> {
        let entry = self.lookup_entry(handle, context)?;
        if let Some(desc) = expected_desc
            && entry.desc != *desc
        {
            return Err(ExecError::InvalidTensorBinding {
                context: context.to_owned(),
                detail: format!("expected descriptor {:?}, got {:?}", desc, entry.desc),
            });
        }
        if let Some(exp) = expected_bytes
            && entry.byte_len != exp
        {
            return Err(ExecError::ByteLengthMismatch {
                context: context.to_owned(),
                expected: usize::try_from(exp).unwrap_or(usize::MAX),
                actual: usize::try_from(entry.byte_len).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }

    pub fn refcount(&self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        Ok(self.lookup_entry(handle, "refcount")?.refcount)
    }

    pub fn insert_cpu_resident(
        &mut self,
        desc: TensorDesc,
        bytes: Vec<u8>,
    ) -> Result<DeviceTensorId, ExecError> {
        let len = bytes.len() as u64;
        self.insert_resident(
            desc,
            len,
            TensorBacking::CpuResident(Arc::new(bytes.into())),
            "insert_cpu_resident",
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn insert_cuda_device(
        &mut self,
        desc: TensorDesc,
        buf: DeviceBuf,
        byte_len: u64,
    ) -> Result<DeviceTensorId, ExecError> {
        if (buf.bytes() as u64) < byte_len {
            return Err(ExecError::InvalidTensorBinding {
                context: "insert_cuda_device".to_owned(),
                detail: format!("DeviceBuf {} B < tensor {} B", buf.bytes(), byte_len),
            });
        }
        self.insert_resident(
            desc,
            byte_len,
            TensorBacking::CudaDevice(buf),
            "insert_cuda_device",
        )
    }

    /// Insert bytes directly into the planner-owned, `PinnedHostBudget`-charged host-RAM tier
    /// (`Q1 Option-B`, crate-private, zero disk I/O).
    pub(crate) fn insert_host_ram_tier(
        &mut self,
        desc: TensorDesc,
        bytes: Vec<u8>,
    ) -> Result<DeviceTensorId, ExecError> {
        let reserved = self.try_reserve_host_ram_tier(bytes.len(), ShortAt::GpuFull, "host_ram_tier_insert")?;
        self.insert_in_ram(desc, RamForTensor { bytes: bytes.into(), reserved })
    }

    /// Refuses `bytes` that RAM has no room for, like [`Self::ram_for`], and takes none.
    pub(crate) fn has_ram_for(&self, bytes: u64) -> Result<(), ExecError> {
        self.try_reserve_host_ram_tier(bytes as usize, ShortAt::HostRamTier, TRAVELLING).map(drop)
    }

    /// Whether RAM has room for `bytes` now, without anything there making way.
    pub(crate) fn has_free_ram_for(&self, bytes: u64) -> bool {
        self.host_ram_budget.try_reserve_beside_spare(bytes as usize).is_some() && varena::live_host_admission_allows(bytes as usize)
    }

    /// RAM for tensors of `lens` bytes that are still to be made: what `lock` gives, or ordinary RAM. The first write to it
    /// takes one thread longer than the card's copy, so several do it, and get it themselves: the allocator already writes.
    pub(crate) fn ram_for(
        &self,
        lens: &[usize],
        lock: &(dyn Fn(usize) -> Option<HostBytes> + Sync),
    ) -> Result<Vec<RamForTensor>, ExecError> {
        let of = |&len: &usize| {
            let reserved = self.try_reserve_host_ram_tier(len, ShortAt::HostRamTier, TRAVELLING)?;
            Ok(RamForTensor { bytes: Vec::new().into(), reserved })
        };
        let mut ram = lens.iter().map(of).collect::<Result<Vec<_>, ExecError>>()?;
        let left = Mutex::new(ram.iter_mut());
        let write = || loop {
            let Some(ram) = left.lock().unwrap_or_else(|e| e.into_inner()).next() else { return };
            let len = ram.reserved.bytes();
            ram.bytes = lock(len).unwrap_or_else(|| vec![1; len].into());
        };
        std::thread::scope(|scope| {
            for _ in 1..lens.len().min(8) {
                // If there's no other thread, this one writes it all.
                let _ = std::thread::Builder::new().spawn_scoped(scope, &write);
            }
            write();
        });
        Ok(ram)
    }

    pub(crate) fn insert_in_ram(&mut self, desc: TensorDesc, ram: RamForTensor) -> Result<DeviceTensorId, ExecError> {
        let len = ram.bytes.len() as u64;
        let backing = TensorBacking::HostRamTier { bytes: Arc::new(ram.bytes), _budget_reservation: ram.reserved };
        self.insert_resident(desc, len, backing, "insert_host_ram_tier")
    }

    /// Borrow bytes directly from the planner-owned host-RAM tier if `handle` currently resides
    /// there, or `Ok(None)` if `handle` is resident on device/CPU (`Q1 Option-B`).
    pub(crate) fn read_host_ram_tier(
        &self,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
    ) -> Result<Option<Arc<HostBytes>>, ExecError> {
        let exp = expected_desc
            .byte_len()
            .map_err(|e| ExecError::InvalidTensorBinding {
                context: "read_host_ram_tier".to_owned(),
                detail: e.to_string(),
            })?;
        self.validate_handle(handle, Some(expected_desc), Some(exp), "read_host_ram_tier")?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::HostRamTier { bytes, .. } => Ok(Some(Arc::clone(bytes))),
            _ => Ok(None),
        }
    }

    /// The same for one that's in the host-RAM tier. Whoever has a handle of it has nothing then.
    fn take_from_ram(&mut self, handle: &DeviceTensorId) -> Option<InRam> {
        let TensorBacking::HostRamTier { bytes, .. } = &self.entries.get(&handle.id)?.backing else { return None };
        if !bytes.is_for_chat() {
            return None;
        }
        let entry = self.entries.remove(&handle.id)?;
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_sub(entry.byte_len);
        match entry.backing {
            TensorBacking::HostRamTier { bytes, _budget_reservation: mut reservation } => {
                reservation.set_spare(true);
                Some(InRam { desc: entry.desc, bytes, reservation, touch_seq: entry.touch_seq })
            }
            _ => None,
        }
    }

    /// Puts it into this store's host-RAM tier, as last used when it was.
    pub(crate) fn put_in_ram(&mut self, InRam { desc, bytes, mut reservation, touch_seq }: InRam) -> Result<DeviceTensorId, ExecError> {
        reservation.set_spare(false);
        let len = bytes.len() as u64;
        let tensor = self.insert_resident(desc, len, TensorBacking::HostRamTier { bytes, _budget_reservation: reservation }, "put_in_ram")?;
        self.entries.get_mut(&tensor.id).expect("inserted").touch_seq = touch_seq;
        Ok(tensor)
    }

    /// The bytes on the device that go with a tensor which only saved chats have. `None`: somebody else has it too.
    pub(crate) fn idle_bytes_on_device(&self, handle: &DeviceTensorId) -> Option<u64> {
        let entry = self.lookup_entry(handle, "idle_bytes_on_device").ok().filter(|entry| entry.is_idle())?;
        Some(if matches!(entry.backing, TensorBacking::HostRamTier { .. }) { 0 } else { entry.byte_len })
    }

    pub(crate) fn is_in_host_ram_tier(&self, handle: &DeviceTensorId) -> Result<bool, ExecError> {
        let entry = self.lookup_entry(handle, "is_in_host_ram_tier")?;
        Ok(matches!(entry.backing, TensorBacking::HostRamTier { .. }))
    }

    /// True when `handle` is currently backed by a live `CudaDevice` allocation (NOT host RAM).
    pub(crate) fn is_cuda_device(&self, handle: &DeviceTensorId) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.lookup_entry(handle, "is_cuda_device")
                .is_ok_and(|entry| matches!(entry.backing, TensorBacking::CudaDevice(_)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = handle;
            false
        }
    }

    /// The GPU memory of a tensor that nobody but `handle` and saved chats hold.
    #[cfg(feature = "cuda")]
    pub(crate) fn sole_cuda_device(&mut self, handle: &DeviceTensorId) -> Option<&mut DeviceBuf> {
        self.lookup_entry(handle, "sole_cuda_device").ok()?;
        match self.entries.get_mut(&handle.id)? {
            TensorEntry { refcount, saved, backing: TensorBacking::CudaDevice(buf), .. } if *refcount == *saved + 1 => Some(buf),
            _ => None,
        }
    }

    /// Where the tensors on the GPU are, and the bytes of each.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_places(&self) -> BTreeSet<(CuDevicePtr, u64)> {
        let place = |entry: &TensorEntry| match &entry.backing {
            TensorBacking::CudaDevice(buf) => Some((buf.ptr(), entry.byte_len)),
            _ => None,
        };
        self.entries.values().filter_map(place).collect()
    }

    /// `handle`'s tensor under another shape that its memory has room for. `handle` is gone then, and those of the saved
    /// chats that have the tensor too: they need the new one.
    #[cfg(feature = "cuda")]
    pub(crate) fn reshape_cuda_device(
        &mut self,
        handle: &DeviceTensorId,
        desc: TensorDesc,
    ) -> Result<DeviceTensorId, ExecError> {
        let room = self.sole_cuda_device(handle).map(|buf| buf.bytes() as u64);
        let bytes = desc.byte_len().ok().filter(|&bytes| room.is_some_and(|room| bytes <= room));
        let entry = bytes.and_then(|bytes| Some((bytes, self.entries.remove(&handle.id)?)));
        let Some((bytes, entry)) = entry else {
            return Err(ExecError::InvalidTensorBinding {
                context: "reshape_cuda_device".to_owned(),
                detail: format!("{desc:?} doesn't fit where {:?} is", handle.desc),
            });
        };
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(entry.byte_len);
        let TensorEntry { refcount, saved, saved_to, writer, backing, .. } = entry;
        let new = self.insert_resident(desc, bytes, backing, "reshape_cuda_device")?;
        let entry = self.entries.get_mut(&new.id).expect("inserted");
        (entry.refcount, entry.saved, entry.saved_to, entry.writer) = (refcount, saved, saved_to, writer);
        Ok(new)
    }

    pub(crate) fn touch_handle(&mut self, handle: &DeviceTensorId) {
        let seq = now();
        if let Some(entry) = self.entries.get_mut(&handle.id)
            && entry.generation == handle.generation
        {
            entry.touch_seq = seq;
        }
    }

    /// `handle` isn't moved to host RAM when a step lacks memory, however long nobody has used it.
    pub(crate) fn stays_on_device(&mut self, handle: &DeviceTensorId) {
        if let Some(entry) = self.entries.get_mut(&handle.id).filter(|entry| entry.generation == handle.generation) {
            entry.stays = true;
        }
    }

    /// The bytes on the card that can go to RAM without those in `in_use`: all that
    /// [`Self::evict_lru_to_host_ram_candidates_excluding`] would name.
    pub(crate) fn bytes_that_can_leave(&self, in_use: &BTreeSet<u64>) -> u64 {
        self.evict_lru_to_host_ram_candidates_excluding(u64::MAX, &BTreeSet::new(), in_use).iter().map(DeviceTensorId::byte_len).sum()
    }

    /// Return currently device-resident handles covering at least `target_bytes`: [saved](Self::is_saved) ones, of them
    /// [what's needed least](Self::set_earlier_points) first, then the coldest (LRU), preferring tensors NOT in `protected_ids` first (`Q1 Option-B`) and strictly excluding any
    /// handle in `never_evict_ids` (such as active in-place `DeviceDirect` decode state buffers) and those that
    /// [`Self::stays_on_device`].
    pub(crate) fn evict_lru_to_host_ram_candidates_excluding(
        &self,
        target_bytes: u64,
        protected_ids: &BTreeSet<u64>,
        never_evict_ids: &BTreeSet<u64>,
    ) -> Vec<DeviceTensorId> {
        if target_bytes == 0 {
            return Vec::new();
        }
        let mut cold: Vec<(bool, bool, bool, u64, u64, DeviceTensorId)> = self
            .entries
            .iter()
            .filter_map(|(&id, e)| {
                if matches!(e.backing, TensorBacking::HostRamTier { .. })
                    || e.byte_len == 0
                    || e.stays
                    || never_evict_ids.contains(&id)
                {
                    return None;
                }
                let is_protected = protected_ids.contains(&id);
                let handle = DeviceTensorId {
                    store_id: self.store_id,
                    device_ordinal: self.device_ordinal,
                    id,
                    generation: e.generation,
                    desc: e.desc.clone(),
                    byte_len: e.byte_len,
                };
                Some((is_protected, !e.only_saved(), !self.is_earlier_point(id), e.touch_seq, id, handle))
            })
            .collect();
        // Evict non-protected coldest tensors first; fall back to protected inputs only if still
        // needed (host-RAM-tier inputs stream directly into the pre-allocated arena via H2D).
        cold.sort_by_key(|&(prot, unsaved, latest, seq, id, _)| (prot, unsaved, latest, seq, id));
        let mut picked = Vec::new();
        let mut acc = 0u64;
        for (.., handle) in cold {
            if acc >= target_bytes {
                break;
            }
            acc = acc.saturating_add(handle.byte_len);
            picked.push(handle);
        }
        picked
    }

    /// Return coldest (LRU) currently device-resident handles covering at least `target_bytes`,
    /// preferring tensors NOT in `protected_ids` first (`Q1 Option-B`).
    #[allow(dead_code)]
    pub(crate) fn evict_lru_to_host_ram_candidates(
        &self,
        target_bytes: u64,
        protected_ids: &BTreeSet<u64>,
    ) -> Vec<DeviceTensorId> {
        self.evict_lru_to_host_ram_candidates_excluding(target_bytes, protected_ids, &BTreeSet::new())
    }

    /// Planner-owned eviction from CPU-resident backing into the `PinnedHostBudget`-charged
    /// host-RAM tier (`Q1 Option-B`, crate-private, zero disk I/O).
    pub(crate) fn evict_to_host_ram_cpu(
        &mut self,
        handle: &DeviceTensorId,
    ) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "evict_to_host_ram_cpu")?;
        let byte_len = self.entries[&handle.id].byte_len;
        if matches!(
            self.entries[&handle.id].backing,
            TensorBacking::HostRamTier { .. }
        ) {
            return Ok(0);
        }
        let len = usize::try_from(byte_len).map_err(|_| ExecError::Backend {
            context: "evict_to_host_ram_cpu".to_owned(),
            detail: "tensor length exceeds usize".to_owned(),
        })?;
        let res = self.ram_to_leave_for(handle, len, "evict_to_host_ram_cpu")?;
        self.move_to_ram_cpu(handle, res)
    }

    /// Moves it into RAM that is `reserved` for it. It isn't there yet.
    fn move_to_ram_cpu(&mut self, handle: &DeviceTensorId, (reserved, copy): RamToLeaveFor) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "move_to_ram_cpu")?;
        let byte_len = self.entries[&handle.id].byte_len;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        let bytes = match &entry.backing {
            TensorBacking::CpuResident(arc) => copy.unwrap_or_else(|| Arc::clone(arc)),
            TensorBacking::HostRamTier { .. } => return Ok(0),
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => {
                return Err(ExecError::Backend {
                    context: "evict_to_host_ram_cpu".to_owned(),
                    detail: "CUDA device tensor requires evict_to_host_ram_cuda".to_owned(),
                });
            }
        };
        entry.backing = TensorBacking::HostRamTier {
            bytes,
            _budget_reservation: reserved,
        };
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(byte_len);
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_add(byte_len);
        Ok(byte_len)
    }

    /// Planner-owned restore from the `PinnedHostBudget`-charged host-RAM tier back to
    /// CPU-resident backing (`Q1 Option-B`, crate-private, zero disk I/O).
    pub(crate) fn restore_from_host_ram_cpu(
        &mut self,
        handle: &DeviceTensorId,
    ) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "restore_from_host_ram_cpu")?;
        let byte_len = self.entries[&handle.id].byte_len;
        let bytes = match &self.entries[&handle.id].backing {
            TensorBacking::HostRamTier { bytes, .. } => Arc::clone(bytes),
            TensorBacking::CpuResident(_) => return Ok(0),
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => return Ok(0),
        };
        let seq = now();
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        // Replacing `backing` drops `_budget_reservation`, crediting `host_ram_budget` immediately.
        entry.backing = TensorBacking::CpuResident(bytes);
        entry.touch_seq = seq;
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_sub(byte_len);
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(byte_len);
        Ok(byte_len)
    }

    /// Planner-owned eviction from CUDA VRAM into the `PinnedHostBudget`-charged host-RAM tier
    /// (`Q1 Option-B`, crate-private, zero disk I/O). With `lock` into page-locked RAM, if there is any.
    #[cfg(feature = "cuda")]
    pub(crate) fn evict_to_host_ram_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
        lock: bool,
    ) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "evict_to_host_ram_cuda")?;
        let byte_len = self.entries[&handle.id].byte_len;
        if matches!(
            self.entries[&handle.id].backing,
            TensorBacking::HostRamTier { .. }
        ) {
            return Ok(0);
        }
        let len = usize::try_from(byte_len).map_err(|_| ExecError::Backend {
            context: "evict_to_host_ram_cuda".to_owned(),
            detail: "tensor length exceeds usize".to_owned(),
        })?;
        let res = self.ram_to_leave_for(handle, len, "evict_to_host_ram_cuda")?;
        self.move_to_ram_cuda(cuda, handle, lock, res)
    }

    /// Moves it into RAM that is `reserved` for it. It isn't there yet.
    #[cfg(feature = "cuda")]
    fn move_to_ram_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
        lock: bool,
        (reserved, copy): RamToLeaveFor,
    ) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "move_to_ram_cuda")?;
        let byte_len = self.entries[&handle.id].byte_len;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        let read = || -> Result<_, ExecError> {
            let len = reserved.bytes();
            // So a saved chat can go on lying there once its model leaves.
            let locked = (lock || entry.is_idle()).then(|| HostBytes::lock_filled(&cuda.driver_arc(), cuda.context_handle(), len, zero_by_threads)).flatten();
            let mut bytes = locked.unwrap_or_else(|| vec![0; len].into());
            match &entry.backing {
                TensorBacking::CudaDevice(buf) => {
                    buf.download_sync(&mut bytes, cuda.compute_stream()).map_err(|e| map_strassen_err("evict_to_host_ram_cuda_dtoh", byte_len, e))?;
                }
                TensorBacking::CpuResident(arc) => bytes.copy_from_slice(arc),
                TensorBacking::HostRamTier { .. } => {}
            }
            Ok(Arc::new(bytes))
        };
        if matches!(entry.backing, TensorBacking::HostRamTier { .. }) {
            return Ok(0);
        }
        let bytes = copy.map_or_else(read, Ok)?;
        // Dropping the prior `CudaDevice(DeviceBuf)` immediately releases GPU VRAM.
        entry.backing = TensorBacking::HostRamTier {
            bytes,
            _budget_reservation: reserved,
        };
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(byte_len);
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_add(byte_len);
        Ok(byte_len)
    }

    /// Moves a tensor from the host-RAM tier back to the device, into `buf`.
    #[cfg(feature = "cuda")]
    pub(crate) fn restore_from_host_ram_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
        buf: DeviceBuf,
    ) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "restore_from_host_ram_cuda")?;
        let byte_len = self.entries[&handle.id].byte_len;
        let bytes = match &self.entries[&handle.id].backing {
            TensorBacking::HostRamTier { bytes, .. } => Arc::clone(bytes),
            TensorBacking::CudaDevice(_) | TensorBacking::CpuResident(_) => return Ok(0),
        };
        if !bytes.is_empty() {
            buf.upload_sync(&bytes, cuda.compute_stream())
                .map_err(|e| map_strassen_err("restore_from_host_ram_cuda_h2d", byte_len, e))?;
        }
        let seq = now();
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        entry.backing = TensorBacking::CudaDevice(buf);
        entry.touch_seq = seq;
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_sub(byte_len);
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(byte_len);
        Ok(byte_len)
    }

    /// Borrow resident CPU (or planner host-RAM-tier) bytes directly.
    pub fn read_cpu_resident(
        &self,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
    ) -> Result<Arc<HostBytes>, ExecError> {
        let exp = expected_desc
            .byte_len()
            .map_err(|e| ExecError::InvalidTensorBinding {
                context: "read_cpu_resident".to_owned(),
                detail: e.to_string(),
            })?;
        self.validate_handle(handle, Some(expected_desc), Some(exp), "read_cpu_resident")?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CpuResident(arc) => Ok(Arc::clone(arc)),
            TensorBacking::HostRamTier { bytes, .. } => Ok(Arc::clone(bytes)),
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => Err(ExecError::Backend {
                context: "read_cpu_resident".to_owned(),
                detail: "CUDA device tensor cannot be consumed on CPU path".to_owned(),
            }),
        }
    }

    /// Borrow the live resident CUDA [`DeviceBuf`] of `handle` with zero copy.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_device_buf(
        &self,
        handle: &DeviceTensorId,
        context: &str,
    ) -> Result<&DeviceBuf, ExecError> {
        self.validate_handle(handle, None, None, context)?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => Ok(buf),
            TensorBacking::HostRamTier { .. } => Err(ExecError::Backend {
                context: context.to_owned(),
                detail: "HostRamTier tensor has no live CUDA DeviceBuf".to_owned(),
            }),
            TensorBacking::CpuResident(_) => Err(ExecError::Unsupported {
                context: context.to_owned(),
                detail: "CPU-resident tensor has no live CUDA DeviceBuf".to_owned(),
            }),
        }
    }

    /// Resolve the live resident CUDA device pointer of `handle` with ZERO copy (for `DeviceDirect`).
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_device_ptr(
        &self,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
        expected_len: usize,
    ) -> Result<CuDevicePtr, ExecError> {
        self.validate_handle(
            handle,
            Some(expected_desc),
            Some(expected_len as u64),
            "cuda_device_ptr",
        )?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => Ok(buf.ptr()),
            TensorBacking::HostRamTier { .. } => Err(ExecError::Backend {
                context: "cuda_device_ptr".to_owned(),
                detail: "HostRamTier tensor cannot be bound via DeviceDirect".to_owned(),
            }),
            TensorBacking::CpuResident(_) => Err(ExecError::Unsupported {
                context: "cuda_device_ptr".to_owned(),
                detail: "CPU-resident tensor cannot be bound via DeviceDirect".to_owned(),
            }),
        }
    }

    /// Resolve the live resident CUDA device pointer validating store ID, generation, and exact
    /// byte length without cloning/comparing `TensorDesc` (used on warm CUDA Graph decode fast path).
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_device_ptr_len_only(
        &self,
        handle: &DeviceTensorId,
        expected_len: u64,
    ) -> Result<CuDevicePtr, ExecError> {
        self.validate_handle(handle, None, Some(expected_len), "cuda_device_ptr_len_only")?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => Ok(buf.ptr()),
            TensorBacking::HostRamTier { .. } => Err(ExecError::Backend {
                context: "cuda_device_ptr_len_only".to_owned(),
                detail: "HostRamTier tensor cannot be bound via DeviceDirect".to_owned(),
            }),
            TensorBacking::CpuResident(_) => Err(ExecError::Unsupported {
                context: "cuda_device_ptr_len_only".to_owned(),
                detail: "CPU-resident tensor cannot be bound via DeviceDirect".to_owned(),
            }),
        }
    }

    /// Copy resident CUDA `handle` DtoD on `compute_stream` into `dst_ptr` with zero allocations.
    #[cfg(feature = "cuda")]
    pub(crate) fn copy_to_cuda_arena(
        &self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
        dst_ptr: CuDevicePtr,
        expected_len: usize,
    ) -> Result<u64, ExecError> {
        self.validate_handle(
            handle,
            Some(expected_desc),
            Some(expected_len as u64),
            "copy_to_cuda_arena",
        )?;
        let entry = self.entries.get(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => {
                if expected_len > 0 {
                    cuda.dtod_async(dst_ptr, buf.ptr(), expected_len)
                        .map_err(|e| {
                            map_strassen_err(
                                &format!(
                                    "copy_device_input_dtod(dst=0x{dst_ptr:x},src=0x{:x},buf_bytes={},len={expected_len})",
                                    buf.ptr(),
                                    buf.bytes()
                                ),
                                expected_len as u64,
                                e,
                            )
                        })?;
                }
                Ok(expected_len as u64)
            }
            TensorBacking::HostRamTier { .. } => Err(ExecError::Backend {
                context: "copy_to_cuda_arena".to_owned(),
                detail: "HostRamTier tensor must stream through arena.upload_at_sync".to_owned(),
            }),
            TensorBacking::CpuResident(_) => Err(ExecError::Unsupported {
                context: "copy_to_cuda_arena".to_owned(),
                detail: "CPU-resident tensor cannot be consumed on CUDA path without host import"
                    .to_owned(),
            }),
        }
    }

    pub fn readback_cpu(&self, handle: &DeviceTensorId) -> Result<(Vec<u8>, bool), ExecError> {
        let entry = self.lookup_entry(handle, "readback_tensor")?;
        match &entry.backing {
            TensorBacking::CpuResident(arc) => Ok((arc.to_vec(), true)),
            TensorBacking::HostRamTier { bytes, .. } => Ok((bytes.to_vec(), false)),
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => Err(ExecError::Backend {
                context: "readback_cpu".to_owned(),
                detail: "CUDA device tensor requires readback_cuda".to_owned(),
            }),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn readback_cuda(
        &self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
    ) -> Result<(Vec<u8>, bool), ExecError> {
        let entry = self.lookup_entry(handle, "readback_tensor")?;
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => {
                let len = usize::try_from(entry.byte_len).map_err(|_| ExecError::Backend {
                    context: "readback_cuda".to_owned(),
                    detail: "tensor length exceeds usize".to_owned(),
                })?;
                let mut out = vec![0u8; len];
                if !out.is_empty() {
                    const PINNED_READBACK_THRESHOLD: usize = 1024 * 1024;
                    const PINNED_READBACK_CHUNK: usize = 32 * 1024 * 1024;
                    let stream = cuda.compute_stream();
                    let mut used_pinned = false;
                    if len >= PINNED_READBACK_THRESHOLD
                        && let Ok(mut guard) = self.readback_staging.lock()
                    {
                        let want = len.min(PINNED_READBACK_CHUNK);
                        if guard.as_ref().is_none_or(|b| b.len() < want) {
                            *guard = None;
                            if let Ok(Some(buf_pinned)) =
                                crate::cuda_ffi::PinnedHostBuf::try_alloc_zeroed_budgeted(
                                    cuda.driver_arc(),
                                    want,
                                    &self.host_ram_budget,
                                )
                            {
                                *guard = Some(buf_pinned);
                            }
                        }
                        if let Some(pinned) = guard.as_mut() {
                            let mut off = 0usize;
                            while off < len {
                                let n = (len - off).min(pinned.len());
                                buf.download_at_sync(off, &mut pinned.as_mut_slice()[..n], stream)
                                    .map_err(|e| {
                                        map_strassen_err("readback_cuda_dtoh_pinned", n as u64, e)
                                    })?;
                                out[off..off + n].copy_from_slice(&pinned.as_slice()[..n]);
                                off += n;
                            }
                            used_pinned = true;
                        }
                    }
                    if !used_pinned {
                        buf.download_sync(&mut out, stream).map_err(|e| {
                            map_strassen_err("readback_cuda_dtoh", entry.byte_len, e)
                        })?;
                    }
                }
                Ok((out, true))
            }
            TensorBacking::HostRamTier { bytes, .. } => Ok((bytes.to_vec(), false)),
            TensorBacking::CpuResident(arc) => Ok((arc.to_vec(), true)),
        }
    }

    pub fn retain_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.validate_handle(handle, None, None, "retain_tensor")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        entry.copied = false;
        entry.refcount = entry
            .refcount
            .checked_add(1)
            .ok_or_else(|| ExecError::Backend {
                context: "retain_tensor".to_owned(),
                detail: "refcount overflow".to_owned(),
            })?;
        Ok(entry.refcount)
    }

    /// Retains a tensor for a saved chat of `tokens` tokens, until [`Self::release_saved`].
    pub(crate) fn retain_saved(&mut self, handle: &DeviceTensorId, tokens: usize) -> Result<usize, ExecError> {
        let refs = self.retain_tensor(handle)?;
        let entry = self.entries.get_mut(&handle.id).expect("retained");
        entry.saved += 1;
        entry.saved_to = entry.saved_to.max(tokens);
        Ok(refs)
    }

    /// Whether `writer` may write the rows of the tokens from `from` on, though saved chats have the tensor too. Only one
    /// may, for as long as it holds the tensor, and only behind all that was saved. What never was may be shared by others.
    pub(crate) fn write_behind(&mut self, handle: &DeviceTensorId, writer: (u64, u64), from: usize) -> bool {
        let Some(entry) = self.entries.get_mut(&handle.id).filter(|entry| entry.writer.is_none_or(|now| now == writer)) else {
            return false;
        };
        entry.writer = (entry.saved_to > 0 && from >= entry.saved_to).then_some(writer);
        entry.writer.is_some()
    }

    /// Whether `writer` may write the tensor where it is, as nobody else holds it or [`Self::write_behind`] let it. With
    /// `from`, only if that's still behind all that was saved.
    pub(crate) fn may_write(&self, handle: &DeviceTensorId, writer: (u64, u64), from: Option<usize>) -> bool {
        self.lookup_entry(handle, "may_write").is_ok_and(|entry| {
            entry.refcount == 1 || entry.writer == Some(writer) && from.is_none_or(|from| from >= entry.saved_to)
        })
    }

    pub(crate) fn writes_behind(&self, handle: &DeviceTensorId, writer: (u64, u64)) -> bool {
        self.entries.get(&handle.id).is_some_and(|entry| entry.writer == Some(writer))
    }

    /// The handle of the tensor's writer is a new one.
    pub(crate) fn writer_is_now(&mut self, handle: &DeviceTensorId, writer: (u64, u64)) {
        if let Some(entry) = self.entries.get_mut(&handle.id) {
            entry.writer = Some(writer);
        }
    }

    pub(crate) fn release_saved(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.validate_handle(handle, None, None, "release_saved")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        entry.saved = entry.saved.saturating_sub(1);
        self.release_tensor(handle)
    }

    /// What saved chats need least: the next message goes on from a later point of the same chat.
    pub(crate) fn set_earlier_points(&mut self, tensors: BTreeSet<u64>) {
        self.earlier_points = tensors;
    }

    pub(crate) fn is_earlier_point(&self, id: u64) -> bool {
        self.earlier_points.contains(&id)
    }

    /// The bytes in RAM of [earlier points](Self::set_earlier_points) that a message going on from them still reads. After its first
    /// graph it reads a copy or what it has written itself. Not those it [writes on behind](Self::write_behind): it has them to its end.
    pub(crate) fn earlier_points_in_use(&self) -> u64 {
        let in_use = self.entries.iter().filter(|&(&id, entry)| entry.only_saved() && entry.refcount > entry.saved && self.is_earlier_point(id));
        in_use.filter(|(_, entry)| matches!(entry.backing, TensorBacking::HostRamTier { .. })).map(|(_, entry)| entry.byte_len).sum()
    }

    /// What only saved chats have in RAM: whether it's of a chat's latest point, the tensor and its bytes. [What they need
    /// least](Self::set_earlier_points) first, then what was used longest ago.
    fn saved_in_ram(&self) -> Vec<(bool, u64, u64)> {
        let in_ram = |entry: &TensorEntry| matches!(entry.backing, TensorBacking::HostRamTier { .. });
        let idle = self.entries.iter().filter(|(_, entry)| entry.is_idle() && in_ram(entry));
        let mut idle: Vec<_> = idle.map(|(&id, entry)| (!self.is_earlier_point(id), entry.touch_seq, id, entry.byte_len)).collect();
        idle.sort_unstable();
        idle.into_iter().map(|(is_latest, _, id, len)| (is_latest, id, len)).collect()
    }

    /// The bytes of those, or `only_earlier` points'.
    pub(crate) fn saved_bytes_in_ram(&self, only_earlier: bool) -> u64 {
        self.saved_in_ram().into_iter().filter(|&(is_latest, ..)| !(is_latest && only_earlier)).map(|(.., bytes)| bytes).sum()
    }

    /// Drops what only saved chats have in RAM, [in this order](Self::saved_in_ram): earlier points until `bytes` are free there, then
    /// latest ones until `from_latest` are. Those chats have to be read again. Returns how many are.
    pub(crate) fn forget_saved(&mut self, bytes: u64, from_latest: u64) -> u64 {
        let mut freed = 0;
        for (is_latest, id, len) in self.saved_in_ram() {
            if freed >= if is_latest { from_latest } else { bytes } {
                break;
            }
            self.entries.remove(&id);
            freed += len;
        }
        self.host_ram_tier_bytes = self.host_ram_tier_bytes.saturating_sub(freed);
        self.forgot |= freed > 0;
        freed
    }

    pub(crate) fn is_only_saved(&self, handle: &DeviceTensorId) -> bool {
        self.entries.get(&handle.id).is_some_and(TensorEntry::is_idle)
    }

    /// Drops a tensor from the device that only saved chats have. Returns its bytes, or `None` if somebody else needs it.
    pub(crate) fn forget_on_device(&mut self, handle: &DeviceTensorId) -> Option<u64> {
        self.is_only_saved(handle).then_some(())?;
        let gone = self.entries.remove(&handle.id)?;
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(gone.byte_len);
        self.forgot = true;
        Some(gone.byte_len)
    }

    /// Whether some saved chat lost anything since the last time this was asked.
    pub(crate) fn has_forgotten(&mut self) -> bool {
        std::mem::take(&mut self.forgot)
    }

    /// Whether the tensor is still kept.
    pub(crate) fn has(&self, handle: &DeviceTensorId) -> bool {
        self.validate_handle(handle, None, None, "has").is_ok()
    }

    /// Whether the tensor belongs to a saved chat and no running one writes behind it. So it's the first to leave the card,
    /// even if a running one still holds it: that one goes on in a copy.
    pub(crate) fn is_saved(&self, id: u64) -> bool {
        self.entries.get(&id).is_some_and(TensorEntry::only_saved)
    }

    pub fn release_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.validate_handle(handle, None, None, "release_tensor")?;
        let remaining = {
            let entry = self.entries.get_mut(&handle.id).expect("validated");
            entry.refcount = entry.refcount.saturating_sub(1);
            if entry.refcount == entry.saved {
                entry.writer = None;
            }
            entry.refcount
        };
        if remaining == 0
            && let Some(removed) = self.entries.remove(&handle.id)
        {
            if matches!(removed.backing, TensorBacking::HostRamTier { .. }) {
                self.host_ram_tier_bytes =
                    self.host_ram_tier_bytes.saturating_sub(removed.byte_len);
            } else {
                self.resident_tensor_bytes =
                    self.resident_tensor_bytes.saturating_sub(removed.byte_len);
            }
        }
        Ok(remaining)
    }

    pub fn invalidate_generation(&mut self) -> u64 {
        self.generation = self.generation.saturating_add(1);
        self.entries.clear();
        self.states.clear();
        self.resident_tensor_bytes = 0;
        self.host_ram_tier_bytes = 0;
        #[cfg(feature = "cuda")]
        if let Ok(mut guard) = self.readback_staging.lock() {
            *guard = None;
        }
        self.generation
    }

    pub fn create_state(&mut self, initial: DeviceTensorId) -> Result<StateSlotId, ExecError> {
        self.validate_handle(&initial, None, None, "create_state")?;
        let slot_id = StateSlotId {
            store_id: self.store_id,
            device_ordinal: self.device_ordinal,
            id: self.next_state_id,
        };
        self.next_state_id = self.next_state_id.saturating_add(1);
        self.states.insert(
            slot_id,
            StateSlot {
                current: initial,
                version: 0,
            },
        );
        Ok(slot_id)
    }

    pub fn state_slot(&self, slot_id: StateSlotId) -> Result<StateSlot, ExecError> {
        Ok(self.validate_state_slot_id(slot_id, "state_slot")?.clone())
    }

    /// Version-checked single-slot commit requiring the consumed `expected_version`.
    /// A failed or stale commit leaves the prior version, bytes, and refcounts untouched.
    pub fn commit_state(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        next: DeviceTensorId,
    ) -> Result<StateSlot, ExecError> {
        let (mut committed, _) =
            self.commit_state_group(&[(slot_id, expected_version, next)], None)?;
        Ok(committed.pop().expect("single update produces single slot"))
    }

    /// Atomically commit one or more `(slot_id, expected_version, next_handle)` state transitions
    /// (plus an optional co-published output handle).
    ///
    /// Phase 1 prevalidates EVERY slot (`store_id`, `device_ordinal`, existence, no duplicate
    /// slots, `expected_version == current.version`), EVERY `next_handle` (`store_id`,
    /// `device_ordinal`, live generation, descriptor and byte-length match, refcount sufficiency),
    /// and `optional_output` BEFORE mutating any state.
    ///
    /// Phase 2 infallibly publishes all new handles & versions and releases superseded old handles
    /// whose refcount reaches 0.
    pub fn commit_state_group(
        &mut self,
        updates: &[(StateSlotId, u64, DeviceTensorId)],
        optional_output: Option<DeviceTensorId>,
    ) -> Result<(Vec<StateSlot>, Option<DeviceTensorId>), ExecError> {
        // Phase 1: complete read-only prevalidation (zero mutations on any error).
        let mut seen_slots = BTreeSet::new();
        let mut updating_slots = BTreeSet::new();
        for (slot_id, expected_version, next_handle) in updates {
            if !seen_slots.insert(*slot_id) {
                return Err(ExecError::InvalidTensorBinding {
                    context: "commit_state_group".to_owned(),
                    detail: format!("duplicate state slot {} in atomic group commit", slot_id.id),
                });
            }
            let prior = self.validate_state_slot_id(*slot_id, "commit_state_group")?;
            if prior.version != *expected_version {
                return Err(ExecError::InvalidTensorBinding {
                    context: "commit_state_group".to_owned(),
                    detail: format!(
                        "stale state commit for slot {}: expected version {}, live version is {}",
                        slot_id.id, expected_version, prior.version
                    ),
                });
            }
            self.validate_handle(
                next_handle,
                Some(&prior.current.desc),
                Some(prior.current.byte_len),
                "commit_state_group",
            )?;
            updating_slots.insert(*slot_id);
        }
        if let Some(ref out_handle) = optional_output {
            self.validate_handle(out_handle, None, None, "commit_state_group_output")?;
        }

        // Verify every handle referenced by resulting live slots has sufficient refcount to back
        // all slots referencing it after the atomic swap.
        let mut required_slot_refs: BTreeMap<u64, usize> = BTreeMap::new();
        for (sid, slot) in &self.states {
            if !updating_slots.contains(sid) {
                *required_slot_refs.entry(slot.current.id).or_insert(0) += 1;
            }
        }
        for (_, _, next_handle) in updates {
            *required_slot_refs.entry(next_handle.id).or_insert(0) += 1;
        }
        for (&hid, &needed) in &required_slot_refs {
            let live_rc = self.entries.get(&hid).map_or(0, |e| e.refcount);
            if live_rc < needed {
                return Err(ExecError::InvalidTensorBinding {
                    context: "commit_state_group".to_owned(),
                    detail: format!(
                        "tensor handle {hid} refcount {live_rc} is insufficient for {needed} owning state slot(s)"
                    ),
                });
            }
        }

        // Phase 2: infallible atomic publication.
        let mut committed = Vec::with_capacity(updates.len());
        let mut old_handles = Vec::with_capacity(updates.len());
        for (slot_id, _, next_handle) in updates {
            let slot = self.states.get_mut(slot_id).expect("prevalidated");
            let old = std::mem::replace(&mut slot.current, next_handle.clone());
            slot.version = slot.version.saturating_add(1);
            committed.push(slot.clone());
            old_handles.push(old);
        }

        // Release each superseded reference while never dropping a handle below the number of live
        // state slots that still point to it (e.g., self-commit or two-slot swap).
        for old in old_handles {
            let min_keep = required_slot_refs.get(&old.id).copied().unwrap_or(0);
            if let Some(entry) = self.entries.get(&old.id)
                && entry.refcount > min_keep
            {
                let _ = self.release_tensor(&old);
            }
        }

        Ok((committed, optional_output))
    }

    /// Apply an in-place sub-region update directly to a resident unaliased CPU state slot,
    /// saving ONLY the overwritten region bytes into a [`SliceUndoRegion`] (`API-REVISION` A5).
    ///
    /// Returns `Ok(None)` when the slot is externally aliased (`refcount > max_unaliased_refs`)
    /// so callers preserve immutable snapshot semantics via copy-on-write instead.
    pub fn in_place_write_slice_cpu(
        &mut self,
        slot_id: StateSlotId,
        expected_version: u64,
        update: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> Result<Option<SliceUndoRegion>, ExecError> {
        let prior = self
            .validate_state_slot_id(slot_id, "in_place_write_slice_cpu")?
            .clone();
        if prior.version != expected_version {
            return Err(ExecError::InvalidTensorBinding {
                context: "in_place_write_slice_cpu".to_owned(),
                detail: format!(
                    "stale state version {expected_version} != current {}",
                    prior.version
                ),
            });
        }
        if self.refcount(&prior.current)? > max_unaliased_refs || update.id == prior.current.id {
            return Ok(None);
        }
        self.validate_handle(update, None, None, "in_place_write_slice_cpu")?;
        if update.desc.dtype != prior.current.desc.dtype {
            return Err(ExecError::InvalidTensorBinding {
                context: "in_place_write_slice_cpu".to_owned(),
                detail: format!(
                    "update dtype {} != state dtype {}",
                    update.desc.dtype, prior.current.desc.dtype
                ),
            });
        }
        let runs = compute_write_slice_runs(
            &prior.current.desc.shape,
            &update.desc.shape,
            axis_starts,
            prior.current.desc.dtype.byte_size(),
            "in_place_write_slice_cpu",
        )?;
        let update_bytes = {
            let upd_entry = self.lookup_entry(update, "in_place_write_slice_cpu")?;
            match &upd_entry.backing {
                TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => {
                    Arc::clone(arc)
                }
                #[cfg(feature = "cuda")]
                TensorBacking::CudaDevice(_) => {
                    return Err(ExecError::Backend {
                        context: "in_place_write_slice_cpu".to_owned(),
                        detail: "cannot write CudaDevice update via CPU-only slice path".to_owned(),
                    });
                }
            }
        };

        let entry = self.entries.get_mut(&prior.current.id).expect("validated");
        let arc = match &mut entry.backing {
            TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => arc,
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => {
                return Err(ExecError::Backend {
                    context: "in_place_write_slice_cpu".to_owned(),
                    detail: "cannot write CudaDevice target via CPU-only slice path".to_owned(),
                });
            }
        };
        let Some(base_mut) = Arc::get_mut(arc) else {
            return Ok(None);
        };
        validate_write_slice_run_bounds(&runs, base_mut.len(), update_bytes.len(), "in_place_write_slice_cpu")?;
        let total_undo: usize = runs.iter().map(|&(_, _, len)| len).sum();
        let mut saved = vec![0u8; total_undo];
        let mut copy_ctx = (&mut *base_mut, &mut saved);
        apply_write_slice_runs_transactional(
            &mut copy_ctx,
            &runs,
            |(base, undo), _, undo_off, dst_off, len| -> Result<(), ExecError> {
                let src = base
                    .get(dst_off..dst_off + len)
                    .ok_or_else(|| ExecError::Backend {
                        context: "in_place_write_slice_cpu_save".to_owned(),
                        detail: format!(
                            "destination range {dst_off}..{} out of bounds (len={})",
                            dst_off + len,
                            base.len()
                        ),
                    })?;
                undo[undo_off..undo_off + len].copy_from_slice(src);
                Ok(())
            },
            |(base, _), _, dst_off, src_off, len| {
                let src =
                    update_bytes
                        .get(src_off..src_off + len)
                        .ok_or_else(|| ExecError::Backend {
                            context: "in_place_write_slice_cpu_apply".to_owned(),
                            detail: format!(
                                "update range {src_off}..{} out of bounds (len={})",
                                src_off + len,
                                update_bytes.len()
                            ),
                        })?;
                let base_len = base.len();
                let dst =
                    base.get_mut(dst_off..dst_off + len)
                        .ok_or_else(|| ExecError::Backend {
                            context: "in_place_write_slice_cpu_apply".to_owned(),
                            detail: format!(
                                "destination range {dst_off}..{} out of bounds (len={base_len})",
                                dst_off + len
                            ),
                        })?;
                dst.copy_from_slice(src);
                Ok(())
            },
            |(base, undo), dst_off, undo_off, len| {
                if let Some(dst) = base.get_mut(dst_off..dst_off + len) {
                    dst.copy_from_slice(&undo[undo_off..undo_off + len]);
                }
                Ok(())
            },
            |original, rollback| failed_slice_restore(&prior.current, original, rollback),
        )?;
        Ok(Some(SliceUndoRegion {
            slot_id,
            target: prior.current,
            runs,
            saved_cpu: Some(saved),
            #[cfg(feature = "cuda")]
            saved_cuda: None,
        }))
    }

    /// Restore a CPU or `HostRamTier` [`SliceUndoRegion`] after an aborted state group commit.
    pub fn restore_undo_region_cpu(&mut self, undo: SliceUndoRegion) -> Result<(), ExecError> {
        let Some(saved) = undo.saved_cpu else {
            return Ok(());
        };
        self.validate_handle(&undo.target, None, None, "restore_undo_region_cpu")?;
        let entry = self.entries.get_mut(&undo.target.id).expect("validated");
        let arc = match &mut entry.backing {
            TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => arc,
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => {
                return Err(ExecError::Backend {
                    context: "restore_undo_region_cpu".to_owned(),
                    detail: "target backing is CudaDevice; requires restore_undo_region_cuda"
                        .to_owned(),
                });
            }
        };
        let base_mut = Arc::make_mut(arc);
        let mut cursor = 0usize;
        for &(dst_off, _, len) in &undo.runs {
            let base_len = base_mut.len();
            let dst = base_mut
                .get_mut(dst_off..dst_off + len)
                .ok_or_else(|| ExecError::Backend {
                    context: "restore_undo_region_cpu".to_owned(),
                    detail: format!(
                        "restore range {dst_off}..{} out of bounds (len={base_len})",
                        dst_off + len
                    ),
                })?;
            dst.copy_from_slice(&saved[cursor..cursor + len]);
            cursor += len;
        }
        Ok(())
    }

    /// CUDA counterpart of [`Self::in_place_write_slice_cpu`]: supports all resident backing
    /// combinations (`CudaDevice`, `HostRamTier`, `CpuResident`), returning `Ok(None)` strictly
    /// when the state slot is aliased (`refcount > max_unaliased_refs`, self-alias, or shared host
    /// `Arc`). Saves ONLY the overwritten runs for transactional rollback (`A15`) and falls back to
    /// host-RAM undo storage if GPU undo allocation hits OOM under tight VRAM caps (`cr-454`).
    #[cfg(feature = "cuda")]
    pub(crate) fn in_place_write_slice_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        slot_id: StateSlotId,
        expected_version: u64,
        update: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> Result<Option<SliceUndoRegion>, ExecError> {
        let prior = self
            .validate_state_slot_id(slot_id, "in_place_write_slice_cuda")?
            .clone();
        if prior.version != expected_version {
            return Err(ExecError::InvalidTensorBinding {
                context: "in_place_write_slice_cuda".to_owned(),
                detail: format!(
                    "stale state version {expected_version} != current {}",
                    prior.version
                ),
            });
        }
        if self.refcount(&prior.current)? > max_unaliased_refs || update.id == prior.current.id {
            return Ok(None);
        }
        self.validate_handle(update, None, None, "in_place_write_slice_cuda")?;
        if update.desc.dtype != prior.current.desc.dtype {
            return Err(ExecError::InvalidTensorBinding {
                context: "in_place_write_slice_cuda".to_owned(),
                detail: format!(
                    "update dtype {} != state dtype {}",
                    update.desc.dtype, prior.current.desc.dtype
                ),
            });
        }
        let runs = compute_write_slice_runs(
            &prior.current.desc.shape,
            &update.desc.shape,
            axis_starts,
            prior.current.desc.dtype.byte_size(),
            "in_place_write_slice_cuda",
        )?;
        let (base_is_cuda, upd_is_cuda) = {
            let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
            let upd_entry = self.lookup_entry(update, "in_place_write_slice_cuda")?;
            (
                matches!(base_entry.backing, TensorBacking::CudaDevice(_)),
                matches!(upd_entry.backing, TensorBacking::CudaDevice(_)),
            )
        };
        let total_undo: usize = runs.iter().map(|&(_, _, len)| len).sum();
        let stream = cuda.compute_stream();

        match (base_is_cuda, upd_is_cuda) {
            (false, false) => {
                return self.in_place_write_slice_cpu(
                    slot_id,
                    expected_version,
                    update,
                    axis_starts,
                    max_unaliased_refs,
                );
            }
            (true, true) => {
                let (base_ptr, base_len, upd_ptr, upd_len) = {
                    let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
                    let upd_entry = self.lookup_entry(update, "in_place_write_slice_cuda")?;
                    match (&base_entry.backing, &upd_entry.backing) {
                        (TensorBacking::CudaDevice(b), TensorBacking::CudaDevice(u)) => {
                            (b.ptr(), b.bytes(), u.ptr(), u.bytes())
                        }
                        _ => unreachable!("verified both CudaDevice"),
                    }
                };
                validate_write_slice_run_bounds(
                    &runs,
                    base_len,
                    upd_len,
                    "in_place_write_slice_cuda(cuda<-cuda)",
                )?;
                let alloc_len = if total_undo == 0 {
                    0
                } else {
                    total_undo.max(256)
                };
                match DeviceBuf::alloc_on_stream(
                    cuda.driver_arc(),
                    cuda.device(),
                    alloc_len,
                    stream,
                ) {
                    Ok(undo_buf) => {
                        let undo_ptr = undo_buf.ptr();
                        let mut unit_ctx = ();
                        apply_write_slice_runs_transactional(
                            &mut unit_ctx,
                            &runs,
                            |(), _, undo_off, dst_off, len| {
                                cuda.dtod_async(undo_ptr + undo_off as u64, base_ptr + dst_off as u64, len)
                                    .map_err(|e| {
                                        map_strassen_err("in_place_write_slice_save_undo", len as u64, e)
                                    })
                            },
                            |(), _, dst_off, src_off, len| {
                                cuda.dtod_async(base_ptr + dst_off as u64, upd_ptr + src_off as u64, len)
                                    .map_err(|e| map_strassen_err("in_place_write_slice_apply", len as u64, e))
                            },
                            |(), dst_off, undo_off, len| {
                                cuda.dtod_async(base_ptr + dst_off as u64, undo_ptr + undo_off as u64, len)
                                    .map_err(|e| map_strassen_err("in_place_write_slice_rollback", len as u64, e))
                            },
                            |original, rollback| failed_slice_restore(&prior.current, original, rollback),
                        )?;
                        Ok(Some(SliceUndoRegion {
                            slot_id,
                            target: prior.current,
                            runs,
                            saved_cpu: None,
                            saved_cuda: Some(undo_buf),
                        }))
                    }
                    Err(crate::Error::OutOfMemory(_))
                    | Err(crate::Error::ForeignMemoryPressure { .. }) => {
                        let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
                        let TensorBacking::CudaDevice(base_buf) = &base_entry.backing else {
                            unreachable!("verified CudaDevice");
                        };
                        let mut saved = vec![0u8; total_undo];
                        apply_write_slice_runs_transactional(
                            &mut saved,
                            &runs,
                            |undo, _, undo_off, dst_off, len| {
                                base_buf
                                    .download_at_sync(dst_off, &mut undo[undo_off..undo_off + len], stream)
                                    .map_err(|e| {
                                        map_strassen_err("in_place_write_slice_save_undo_host", len as u64, e)
                                    })
                            },
                            |_, _, dst_off, src_off, len| {
                                cuda.dtod_async(base_ptr + dst_off as u64, upd_ptr + src_off as u64, len)
                                    .map_err(|e| map_strassen_err("in_place_write_slice_apply", len as u64, e))
                            },
                            |undo, dst_off, undo_off, len| {
                                base_buf
                                    .upload_at_sync(dst_off, &undo[undo_off..undo_off + len], stream)
                                    .map_err(|e| {
                                        map_strassen_err("in_place_write_slice_rollback_host", len as u64, e)
                                    })
                            },
                            |original, rollback| failed_slice_restore(&prior.current, original, rollback),
                        )?;
                        Ok(Some(SliceUndoRegion {
                            slot_id,
                            target: prior.current,
                            runs,
                            saved_cpu: Some(saved),
                            saved_cuda: None,
                        }))
                    }
                    Err(e) => Err(map_strassen_err(
                        "in_place_write_slice_undo_alloc",
                        alloc_len as u64,
                        e,
                    )),
                }
            }
            (true, false) => {
                // Destination is CudaDevice; update is HostRamTier/CpuResident.
                let upd_bytes = {
                    let upd_entry = self.lookup_entry(update, "in_place_write_slice_cuda")?;
                    match &upd_entry.backing {
                        TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                            Arc::clone(bytes)
                        }
                        TensorBacking::CudaDevice(_) => unreachable!("verified host backing"),
                    }
                };
                let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
                let TensorBacking::CudaDevice(base_buf) = &base_entry.backing else {
                    unreachable!("verified CudaDevice");
                };
                validate_write_slice_run_bounds(
                    &runs,
                    base_buf.bytes(),
                    upd_bytes.len(),
                    "in_place_write_slice_cuda(cuda<-host)",
                )?;
                let mut saved = vec![0u8; total_undo];
                apply_write_slice_runs_transactional(
                    &mut saved,
                    &runs,
                    |undo, _, undo_off, dst_off, len| {
                        base_buf
                            .download_at_sync(dst_off, &mut undo[undo_off..undo_off + len], stream)
                            .map_err(|e| {
                                map_strassen_err("in_place_write_slice_save_undo_host", len as u64, e)
                            })
                    },
                    |_, _, dst_off, src_off, len| {
                        base_buf
                            .upload_at_sync(dst_off, &upd_bytes[src_off..src_off + len], stream)
                            .map_err(|e| {
                                map_strassen_err("in_place_write_slice_apply_htod", len as u64, e)
                            })
                    },
                    |undo, dst_off, undo_off, len| {
                        base_buf
                            .upload_at_sync(dst_off, &undo[undo_off..undo_off + len], stream)
                            .map_err(|e| {
                                map_strassen_err("in_place_write_slice_rollback_htod", len as u64, e)
                            })
                    },
                    |original, rollback| failed_slice_restore(&prior.current, original, rollback),
                )?;
                Ok(Some(SliceUndoRegion {
                    slot_id,
                    target: prior.current,
                    runs,
                    saved_cpu: Some(saved),
                    saved_cuda: None,
                }))
            }
            (false, true) => {
                // Destination is HostRamTier/CpuResident; update is CudaDevice.
                // Check host Arc exclusivity BEFORE downloading from GPU so an aliased host buffer
                // cleanly declines without wasting PCIe traffic.
                let base_len = {
                    let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
                    match &base_entry.backing {
                        TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                            if Arc::strong_count(bytes) > 1 {
                                return Ok(None);
                            }
                            bytes.len()
                        }
                        TensorBacking::CudaDevice(_) => unreachable!("verified host backing"),
                    }
                };
                // Download only the required source runs before mutating host destination.
                let mut downloaded = vec![0u8; total_undo];
                {
                    let upd_entry = self.lookup_entry(update, "in_place_write_slice_cuda")?;
                    let TensorBacking::CudaDevice(upd_buf) = &upd_entry.backing else {
                        unreachable!("verified CudaDevice");
                    };
                    validate_write_slice_run_bounds(
                        &runs,
                        base_len,
                        upd_buf.bytes(),
                        "in_place_write_slice_cuda(host<-cuda)",
                    )?;
                    let mut cursor = 0usize;
                    for &(_, src_off, len) in &runs {
                        upd_buf
                            .download_at_sync(src_off, &mut downloaded[cursor..cursor + len], stream)
                            .map_err(|e| {
                                map_strassen_err("in_place_write_slice_dtoh_src", len as u64, e)
                            })?;
                        cursor += len;
                    }
                }
                let entry = self.entries.get_mut(&prior.current.id).expect("validated");
                let arc = match &mut entry.backing {
                    TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                        bytes
                    }
                    TensorBacking::CudaDevice(_) => unreachable!("verified host backing"),
                };
                let Some(base_mut) = Arc::get_mut(arc) else {
                    return Ok(None);
                };
                let mut saved = vec![0u8; total_undo];
                let mut src_offsets = Vec::with_capacity(runs.len());
                let mut cur = 0usize;
                for &(_, _, len) in &runs {
                    src_offsets.push(cur);
                    cur += len;
                }
                let mut copy_ctx = (&mut *base_mut, &mut saved);
                apply_write_slice_runs_transactional(
                    &mut copy_ctx,
                    &runs,
                    |(base, undo), _, undo_off, dst_off, len| {
                        undo[undo_off..undo_off + len]
                            .copy_from_slice(&base[dst_off..dst_off + len]);
                        Ok(())
                    },
                    |(base, _), idx, dst_off, _, len| {
                        let d_off = src_offsets[idx];
                        base[dst_off..dst_off + len]
                            .copy_from_slice(&downloaded[d_off..d_off + len]);
                        Ok(())
                    },
                    |(base, undo), dst_off, undo_off, len| {
                        base[dst_off..dst_off + len]
                            .copy_from_slice(&undo[undo_off..undo_off + len]);
                        Ok(())
                    },
                    |original, rollback| failed_slice_restore(&prior.current, original, rollback),
                )?;
                Ok(Some(SliceUndoRegion {
                    slot_id,
                    target: prior.current,
                    runs,
                    saved_cpu: Some(saved),
                    saved_cuda: None,
                }))
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn restore_undo_region_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        undo: SliceUndoRegion,
    ) -> Result<(), ExecError> {
        let stream = cuda.compute_stream();
        if let Some(undo_buf) = undo.saved_cuda {
            self.validate_handle(&undo.target, None, None, "restore_undo_region_cuda")?;
            let entry = self.entries.get_mut(&undo.target.id).expect("validated");
            match &mut entry.backing {
                TensorBacking::CudaDevice(base_buf) => {
                    let base_ptr = base_buf.ptr();
                    let mut cursor = 0u64;
                    for &(dst_off, _, len) in &undo.runs {
                        cuda.dtod_async(base_ptr + dst_off as u64, undo_buf.ptr() + cursor, len)
                            .map_err(|e| {
                                map_strassen_err("restore_undo_region_cuda", len as u64, e)
                            })?;
                        cursor += len as u64;
                    }
                    return Ok(());
                }
                TensorBacking::HostRamTier { bytes: arc, .. } | TensorBacking::CpuResident(arc) => {
                    let base_mut = Arc::make_mut(arc);
                    let mut cursor = 0usize;
                    for &(dst_off, _, len) in &undo.runs {
                        let base_len = base_mut.len();
                        let dst = base_mut
                            .get_mut(dst_off..dst_off + len)
                            .ok_or_else(|| ExecError::Backend {
                                context: "restore_undo_region_cuda(host)".to_owned(),
                                detail: format!(
                                    "restore range {dst_off}..{} out of bounds (len={base_len})",
                                    dst_off + len
                                ),
                            })?;
                        undo_buf
                            .download_at_sync(cursor, dst, stream)
                            .map_err(|e| {
                                map_strassen_err("restore_undo_region_cuda_dtoh", len as u64, e)
                            })?;
                        cursor += len;
                    }
                    return Ok(());
                }
            }
        }
        let Some(saved) = undo.saved_cpu else {
            return Ok(());
        };
        self.validate_handle(&undo.target, None, None, "restore_undo_region_cuda")?;
        let entry = self.entries.get_mut(&undo.target.id).expect("validated");
        match &mut entry.backing {
            TensorBacking::CudaDevice(base_buf) => {
                let mut cursor = 0usize;
                for &(dst_off, _, len) in &undo.runs {
                    base_buf
                        .upload_at_sync(dst_off, &saved[cursor..cursor + len], stream)
                        .map_err(|e| {
                            map_strassen_err("restore_undo_region_cuda_htod", len as u64, e)
                        })?;
                    cursor += len;
                }
                Ok(())
            }
            TensorBacking::HostRamTier { bytes: arc, .. } | TensorBacking::CpuResident(arc) => {
                let base_mut = Arc::make_mut(arc);
                let mut cursor = 0usize;
                for &(dst_off, _, len) in &undo.runs {
                    let base_len = base_mut.len();
                    let dst = base_mut
                        .get_mut(dst_off..dst_off + len)
                        .ok_or_else(|| ExecError::Backend {
                            context: "restore_undo_region_cuda(cpu_saved)".to_owned(),
                            detail: format!(
                                "restore range {dst_off}..{} out of bounds (len={base_len})",
                                dst_off + len
                            ),
                        })?;
                    dst.copy_from_slice(&saved[cursor..cursor + len]);
                    cursor += len;
                }
                Ok(())
            }
        }
    }

    /// Initialize an unpublished, uniquely owned destination tensor from `src` at `axis_starts`
    /// with validated source and destination ranges and ZERO undo allocation (`cr-454`).
    ///
    /// If the copy fails, the caller discards the unpublished destination; no published state is
    /// modified. Any unexpected aliasing reports the exact refcount and both tensor backings.
    pub fn write_slice_unpublished_cpu(
        &mut self,
        dst: &DeviceTensorId,
        src: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> Result<(), ExecError> {
        self.validate_handle(dst, None, None, "write_slice_unpublished_cpu(dst)")?;
        self.validate_handle(src, None, None, "write_slice_unpublished_cpu(src)")?;
        let rc = self.refcount(dst)?;
        let (dst_kind, src_kind) = (
            self.lookup_entry(dst, "write_slice_unpublished_cpu(dst)")?.backing.kind_name(),
            self.lookup_entry(src, "write_slice_unpublished_cpu(src)")?.backing.kind_name(),
        );
        if rc > max_unaliased_refs || dst.id == src.id {
            return Err(ExecError::InvalidTensorBinding {
                context: "write_slice_unpublished_cpu".to_owned(),
                detail: format!(
                    "unpublished destination handle {} aliased (refcount={rc}, max_unaliased_refs={max_unaliased_refs}, self_alias={}, dst_backing={dst_kind}, src_backing={src_kind})",
                    dst.id,
                    dst.id == src.id,
                ),
            });
        }
        if src.desc.dtype != dst.desc.dtype {
            return Err(ExecError::InvalidTensorBinding {
                context: "write_slice_unpublished_cpu".to_owned(),
                detail: format!("source dtype {} != destination dtype {}", src.desc.dtype, dst.desc.dtype),
            });
        }
        let runs = compute_write_slice_runs(
            &dst.desc.shape,
            &src.desc.shape,
            axis_starts,
            dst.desc.dtype.byte_size(),
            "write_slice_unpublished_cpu",
        )?;
        let src_bytes = {
            let s_entry = self.lookup_entry(src, "write_slice_unpublished_cpu(src)")?;
            match &s_entry.backing {
                TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => {
                    Arc::clone(arc)
                }
                #[cfg(feature = "cuda")]
                TensorBacking::CudaDevice(_) => {
                    return Err(ExecError::Backend {
                        context: "write_slice_unpublished_cpu".to_owned(),
                        detail: format!(
                            "cannot copy CudaDevice source on CPU path (dst_backing={dst_kind}, src_backing={src_kind})"
                        ),
                    });
                }
            }
        };
        let d_entry = self.entries.get_mut(&dst.id).expect("validated");
        let arc = match &mut d_entry.backing {
            TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => arc,
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => {
                return Err(ExecError::Backend {
                    context: "write_slice_unpublished_cpu".to_owned(),
                    detail: format!(
                        "cannot write CudaDevice destination on CPU path (dst_backing={dst_kind}, src_backing={src_kind})"
                    ),
                });
            }
        };
        let Some(dst_mut) = Arc::get_mut(arc) else {
            return Err(ExecError::InvalidTensorBinding {
                context: "write_slice_unpublished_cpu".to_owned(),
                detail: format!(
                    "unpublished destination handle {} host Arc is shared (strong_count={}, dst_backing={dst_kind}, src_backing={src_kind})",
                    dst.id,
                    Arc::strong_count(arc),
                ),
            });
        };
        validate_write_slice_run_bounds(&runs, dst_mut.len(), src_bytes.len(), "write_slice_unpublished_cpu")?;
        for &(dst_off, src_off, len) in &runs {
            dst_mut[dst_off..dst_off + len].copy_from_slice(&src_bytes[src_off..src_off + len]);
        }
        Ok(())
    }

    /// CUDA counterpart of [`Self::write_slice_unpublished_cpu`]: supports all 4 combinations of
    /// `CudaDevice` and `HostRamTier`/`CpuResident` under the active VRAM grant with zero undo
    /// allocation and full range + backing diagnostics (`cr-454`).
    #[cfg(feature = "cuda")]
    pub(crate) fn write_slice_unpublished_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        dst: &DeviceTensorId,
        src: &DeviceTensorId,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> Result<(), ExecError> {
        self.validate_handle(dst, None, None, "write_slice_unpublished_cuda(dst)")?;
        self.validate_handle(src, None, None, "write_slice_unpublished_cuda(src)")?;
        let rc = self.refcount(dst)?;
        let (dst_kind, src_kind, dst_is_cuda, src_is_cuda) = {
            let d = self.lookup_entry(dst, "write_slice_unpublished_cuda(dst)")?;
            let s = self.lookup_entry(src, "write_slice_unpublished_cuda(src)")?;
            (
                d.backing.kind_name(),
                s.backing.kind_name(),
                matches!(d.backing, TensorBacking::CudaDevice(_)),
                matches!(s.backing, TensorBacking::CudaDevice(_)),
            )
        };
        if rc > max_unaliased_refs || dst.id == src.id {
            return Err(ExecError::InvalidTensorBinding {
                context: "write_slice_unpublished_cuda".to_owned(),
                detail: format!(
                    "unpublished destination handle {} aliased (refcount={rc}, max_unaliased_refs={max_unaliased_refs}, self_alias={}, dst_backing={dst_kind}, src_backing={src_kind})",
                    dst.id,
                    dst.id == src.id,
                ),
            });
        }
        if src.desc.dtype != dst.desc.dtype {
            return Err(ExecError::InvalidTensorBinding {
                context: "write_slice_unpublished_cuda".to_owned(),
                detail: format!("source dtype {} != destination dtype {}", src.desc.dtype, dst.desc.dtype),
            });
        }
        let runs = compute_write_slice_runs(
            &dst.desc.shape,
            &src.desc.shape,
            axis_starts,
            dst.desc.dtype.byte_size(),
            "write_slice_unpublished_cuda",
        )?;
        let stream = cuda.compute_stream();

        match (dst_is_cuda, src_is_cuda) {
            (false, false) => {
                self.write_slice_unpublished_cpu(dst, src, axis_starts, max_unaliased_refs)
            }
            (true, true) => {
                let (dst_ptr, dst_len, src_ptr, src_len) = {
                    let d = self.lookup_entry(dst, "write_slice_unpublished_cuda(dst)")?;
                    let s = self.lookup_entry(src, "write_slice_unpublished_cuda(src)")?;
                    match (&d.backing, &s.backing) {
                        (TensorBacking::CudaDevice(db), TensorBacking::CudaDevice(sb)) => {
                            (db.ptr(), db.bytes(), sb.ptr(), sb.bytes())
                        }
                        _ => unreachable!("verified both CudaDevice"),
                    }
                };
                validate_write_slice_run_bounds(
                    &runs,
                    dst_len,
                    src_len,
                    "write_slice_unpublished_cuda(cuda<-cuda)",
                )?;
                for &(dst_off, src_off, len) in &runs {
                    cuda.dtod_async(dst_ptr + dst_off as u64, src_ptr + src_off as u64, len)
                        .map_err(|e| {
                            map_strassen_err("write_slice_unpublished_dtod", len as u64, e)
                        })?;
                }
                Ok(())
            }
            (true, false) => {
                let src_bytes = {
                    let s = self.lookup_entry(src, "write_slice_unpublished_cuda(src)")?;
                    match &s.backing {
                        TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                            Arc::clone(bytes)
                        }
                        TensorBacking::CudaDevice(_) => unreachable!("verified host src"),
                    }
                };
                let d = self.lookup_entry(dst, "write_slice_unpublished_cuda(dst)")?;
                let TensorBacking::CudaDevice(dst_buf) = &d.backing else {
                    unreachable!("verified CudaDevice dst");
                };
                validate_write_slice_run_bounds(
                    &runs,
                    dst_buf.bytes(),
                    src_bytes.len(),
                    "write_slice_unpublished_cuda(cuda<-host)",
                )?;
                for &(dst_off, src_off, len) in &runs {
                    dst_buf
                        .upload_at_sync(dst_off, &src_bytes[src_off..src_off + len], stream)
                        .map_err(|e| {
                            map_strassen_err("write_slice_unpublished_htod", len as u64, e)
                        })?;
                }
                Ok(())
            }
            (false, true) => {
                let (dst_len, dst_strong) = {
                    let d = self.lookup_entry(dst, "write_slice_unpublished_cuda(dst)")?;
                    match &d.backing {
                        TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                            (bytes.len(), Arc::strong_count(bytes))
                        }
                        TensorBacking::CudaDevice(_) => unreachable!("verified host dst"),
                    }
                };
                if dst_strong > 1 {
                    return Err(ExecError::InvalidTensorBinding {
                        context: "write_slice_unpublished_cuda".to_owned(),
                        detail: format!(
                            "unpublished destination handle {} host Arc is shared (strong_count={dst_strong}, dst_backing={dst_kind}, src_backing={src_kind})",
                            dst.id,
                        ),
                    });
                }
                let total_bytes: usize = runs.iter().map(|&(_, _, len)| len).sum();
                let mut downloaded = vec![0u8; total_bytes];
                {
                    let s = self.lookup_entry(src, "write_slice_unpublished_cuda(src)")?;
                    let TensorBacking::CudaDevice(src_buf) = &s.backing else {
                        unreachable!("verified CudaDevice src");
                    };
                    validate_write_slice_run_bounds(
                        &runs,
                        dst_len,
                        src_buf.bytes(),
                        "write_slice_unpublished_cuda(host<-cuda)",
                    )?;
                    let mut cursor = 0usize;
                    for &(_, src_off, len) in &runs {
                        src_buf
                            .download_at_sync(src_off, &mut downloaded[cursor..cursor + len], stream)
                            .map_err(|e| {
                                map_strassen_err("write_slice_unpublished_dtoh", len as u64, e)
                            })?;
                        cursor += len;
                    }
                }
                let d_entry = self.entries.get_mut(&dst.id).expect("validated");
                let arc = match &mut d_entry.backing {
                    TensorBacking::HostRamTier { bytes, .. } | TensorBacking::CpuResident(bytes) => {
                        bytes
                    }
                    TensorBacking::CudaDevice(_) => unreachable!("verified host dst"),
                };
                let Some(dst_mut) = Arc::get_mut(arc) else {
                    return Err(ExecError::InvalidTensorBinding {
                        context: "write_slice_unpublished_cuda".to_owned(),
                        detail: format!(
                            "unpublished destination handle {} host Arc became shared (dst_backing={dst_kind}, src_backing={src_kind})",
                            dst.id,
                        ),
                    });
                };
                let mut cursor = 0usize;
                for &(dst_off, _, len) in &runs {
                    dst_mut[dst_off..dst_off + len]
                        .copy_from_slice(&downloaded[cursor..cursor + len]);
                    cursor += len;
                }
                Ok(())
            }
        }
    }

    pub fn copy_device_bytes_cpu(
        &mut self,
        dst: &DeviceTensorId,
        dst_offset: usize,
        src: &DeviceTensorId,
        src_offset: usize,
        len_bytes: usize,
    ) -> Result<(), ExecError> {
        if len_bytes == 0 {
            return Ok(());
        }
        self.validate_handle(dst, None, None, "copy_device_bytes_cpu(dst)")?;
        self.validate_handle(src, None, None, "copy_device_bytes_cpu(src)")?;
        let src_bytes: Vec<u8> = {
            let entry = self.lookup_entry(src, "copy_device_bytes_cpu(src)")?;
            let arc = match &entry.backing {
                TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => {
                    arc
                }
                #[cfg(feature = "cuda")]
                TensorBacking::CudaDevice(_) => {
                    return Err(ExecError::Backend {
                        context: "copy_device_bytes_cpu".to_owned(),
                        detail: "source backing is CudaDevice".to_owned(),
                    });
                }
            };
            let end = src_offset.checked_add(len_bytes).ok_or_else(|| ExecError::Backend {
                context: "copy_device_bytes_cpu".to_owned(),
                detail: "source range overflow".to_owned(),
            })?;
            arc.get(src_offset..end)
                .ok_or_else(|| ExecError::Backend {
                    context: "copy_device_bytes_cpu".to_owned(),
                    detail: format!("source slice {src_offset}..{end} out of bounds {}", arc.len()),
                })?
                .to_vec()
        };
        let dst_entry = self.entries.get_mut(&dst.id).ok_or_else(|| ExecError::Backend {
            context: "copy_device_bytes_cpu".to_owned(),
            detail: "destination handle missing".to_owned(),
        })?;
        let arc = match &mut dst_entry.backing {
            TensorBacking::CpuResident(arc) | TensorBacking::HostRamTier { bytes: arc, .. } => arc,
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => {
                return Err(ExecError::Backend {
                    context: "copy_device_bytes_cpu".to_owned(),
                    detail: "destination backing is CudaDevice".to_owned(),
                });
            }
        };
        let end = dst_offset.checked_add(len_bytes).ok_or_else(|| ExecError::Backend {
            context: "copy_device_bytes_cpu".to_owned(),
            detail: "destination range overflow".to_owned(),
        })?;
        let base_mut = Arc::make_mut(arc);
        let dst_len = base_mut.len();
        let dst_slice = base_mut.get_mut(dst_offset..end).ok_or_else(|| ExecError::Backend {
            context: "copy_device_bytes_cpu".to_owned(),
            detail: format!(
                "destination slice {dst_offset}..{end} out of bounds {dst_len}"
            ),
        })?;
        dst_slice.copy_from_slice(&src_bytes);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn copy_device_bytes_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        dst: &DeviceTensorId,
        dst_offset: usize,
        src: &DeviceTensorId,
        src_offset: usize,
        len_bytes: usize,
    ) -> Result<(), ExecError> {
        if len_bytes == 0 {
            return Ok(());
        }
        self.validate_handle(dst, None, None, "copy_device_bytes_cuda(dst)")?;
        self.validate_handle(src, None, None, "copy_device_bytes_cuda(src)")?;
        let (dst_is_cuda, src_is_cuda) = {
            let d_entry = self.lookup_entry(dst, "copy_device_bytes_cuda(dst)")?;
            let s_entry = self.lookup_entry(src, "copy_device_bytes_cuda(src)")?;
            (
                matches!(d_entry.backing, TensorBacking::CudaDevice(_)),
                matches!(s_entry.backing, TensorBacking::CudaDevice(_)),
            )
        };
        let stream = cuda.compute_stream();
        match (dst_is_cuda, src_is_cuda) {
            (false, false) => {
                self.copy_device_bytes_cpu(dst, dst_offset, src, src_offset, len_bytes)
            }
            (true, true) => {
                let (dst_ptr, dst_len, src_ptr, src_len) = {
                    let d_entry = self.lookup_entry(dst, "copy_device_bytes_cuda(dst)")?;
                    let s_entry = self.lookup_entry(src, "copy_device_bytes_cuda(src)")?;
                    match (&d_entry.backing, &s_entry.backing) {
                        (TensorBacking::CudaDevice(db), TensorBacking::CudaDevice(sb)) => {
                            (db.ptr(), db.bytes(), sb.ptr(), sb.bytes())
                        }
                        _ => unreachable!("verified both CudaDevice"),
                    }
                };
                if dst_offset.checked_add(len_bytes).is_none_or(|e| e > dst_len)
                    || src_offset.checked_add(len_bytes).is_none_or(|e| e > src_len)
                {
                    return Err(ExecError::Backend {
                        context: "copy_device_bytes_cuda".to_owned(),
                        detail: format!(
                            "out-of-bounds copy dst={dst_offset}+{len_bytes}/{dst_len} src={src_offset}+{len_bytes}/{src_len}"
                        ),
                    });
                }
                cuda.dtod_async(
                    dst_ptr.saturating_add(dst_offset as u64),
                    src_ptr.saturating_add(src_offset as u64),
                    len_bytes,
                )
                .map_err(|e| map_strassen_err("copy_device_bytes_cuda", len_bytes as u64, e))
            }
            (true, false) => {
                let src_bytes = {
                    let s_entry = self.lookup_entry(src, "copy_device_bytes_cuda(src)")?;
                    match &s_entry.backing {
                        TensorBacking::CpuResident(arc)
                        | TensorBacking::HostRamTier { bytes: arc, .. } => Arc::clone(arc),
                        TensorBacking::CudaDevice(_) => unreachable!("verified host src"),
                    }
                };
                let src_end = src_offset
                    .checked_add(len_bytes)
                    .ok_or_else(|| ExecError::Backend {
                        context: "copy_device_bytes_cuda".to_owned(),
                        detail: "source range overflow".to_owned(),
                    })?;
                let slice = src_bytes.get(src_offset..src_end).ok_or_else(|| ExecError::Backend {
                    context: "copy_device_bytes_cuda".to_owned(),
                    detail: format!(
                        "source slice {src_offset}..{src_end} out of bounds {}",
                        src_bytes.len()
                    ),
                })?;
                let d_entry = self.lookup_entry(dst, "copy_device_bytes_cuda(dst)")?;
                let TensorBacking::CudaDevice(db) = &d_entry.backing else {
                    unreachable!("verified CudaDevice dst");
                };
                db.upload_at_sync(dst_offset, slice, stream)
                    .map_err(|e| map_strassen_err("copy_device_bytes_cuda_htod", len_bytes as u64, e))
            }
            (false, true) => {
                let mut downloaded = vec![0u8; len_bytes];
                {
                    let s_entry = self.lookup_entry(src, "copy_device_bytes_cuda(src)")?;
                    let TensorBacking::CudaDevice(sb) = &s_entry.backing else {
                        unreachable!("verified CudaDevice src");
                    };
                    sb.download_at_sync(src_offset, &mut downloaded, stream)
                        .map_err(|e| {
                            map_strassen_err("copy_device_bytes_cuda_dtoh", len_bytes as u64, e)
                        })?;
                }
                let d_entry = self.entries.get_mut(&dst.id).expect("validated");
                let arc = match &mut d_entry.backing {
                    TensorBacking::CpuResident(arc)
                    | TensorBacking::HostRamTier { bytes: arc, .. } => arc,
                    TensorBacking::CudaDevice(_) => unreachable!("verified host dst"),
                };
                let base_mut = Arc::make_mut(arc);
                let dst_end = dst_offset
                    .checked_add(len_bytes)
                    .ok_or_else(|| ExecError::Backend {
                        context: "copy_device_bytes_cuda".to_owned(),
                        detail: "destination range overflow".to_owned(),
                    })?;
                let base_len = base_mut.len();
                let dst_slice = base_mut.get_mut(dst_offset..dst_end).ok_or_else(|| {
                    ExecError::Backend {
                        context: "copy_device_bytes_cuda".to_owned(),
                        detail: format!(
                            "destination slice {dst_offset}..{dst_end} out of bounds {base_len}"
                        ),
                    }
                })?;
                dst_slice.copy_from_slice(&downloaded);
                Ok(())
            }
        }
    }

    pub fn abort_state(
        &mut self,
        slot_id: StateSlotId,
        tentative_outputs: &[DeviceTensorId],
    ) -> Result<StateSlot, ExecError> {
        let prior = self.validate_state_slot_id(slot_id, "abort_state")?.clone();
        for tentative in tentative_outputs {
            if tentative.store_id != self.store_id
                || tentative.device_ordinal != self.device_ordinal
            {
                return Err(ExecError::InvalidTensorBinding {
                    context: "abort_state".to_owned(),
                    detail: format!(
                        "foreign tentative handle {} belongs to store {} (device {:?}), live store is {} (device {:?})",
                        tentative.id,
                        tentative.store_id,
                        tentative.device_ordinal,
                        self.store_id,
                        self.device_ordinal
                    ),
                });
            }
        }
        for tentative in tentative_outputs {
            if tentative.id == prior.current.id && self.refcount(tentative).unwrap_or(0) <= 1 {
                continue;
            }
            let _ = self.release_tensor(tentative);
        }
        self.state_slot(slot_id)
    }

    pub fn drop_state(&mut self, slot_id: StateSlotId) -> Result<(), ExecError> {
        let _ = self.validate_state_slot_id(slot_id, "drop_state")?;
        let slot = self.states.remove(&slot_id).expect("validated");
        let _ = self.release_tensor(&slot.current);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::{Memory, Shortage, SmArch};
    use crate::exec::graph::{DType, ElementwiseOp, GraphBuilder, OpKind, PrecisionReq};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};
    use crate::engine::Engine;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn foreign_handles_rejected_without_mutation_and_stale_commits_preserve_state() {
        let desc = TensorDesc::contiguous([1], DType::F32);
        let mut a = DeviceTensorStore::new();
        let mut b = DeviceTensorStore::new();
        assert_ne!(a.store_id(), b.store_id());

        let ah = a
            .insert_cpu_resident(desc.clone(), 11f32.to_le_bytes().to_vec())
            .unwrap();
        let bh = b
            .insert_cpu_resident(desc.clone(), 22f32.to_le_bytes().to_vec())
            .unwrap();
        assert_ne!(ah, bh);
        assert_eq!(a.readback_cpu(&ah).unwrap().0, 11f32.to_le_bytes());
        assert_eq!(b.readback_cpu(&bh).unwrap().0, 22f32.to_le_bytes());

        // Foreign handle from A must fail on B across EVERY operation without mutating either store!
        assert!(matches!(
            b.readback_cpu(&ah),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        assert!(matches!(
            b.retain_tensor(&ah),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        assert!(matches!(
            b.release_tensor(&ah),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        assert!(matches!(
            b.create_state(ah.clone()),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        let slot_a = a.create_state(ah.clone()).unwrap();
        assert!(matches!(
            b.state_slot(slot_a),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        assert!(matches!(
            b.commit_state(slot_a, 0, bh.clone()),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        assert!(matches!(
            b.abort_state(slot_a, &[bh.clone()]),
            Err(ExecError::InvalidTensorBinding { .. })
        ));
        // Neither store was mutated by any rejected foreign call.
        assert_eq!(a.readback_cpu(&ah).unwrap().0, 11f32.to_le_bytes());
        assert_eq!(b.readback_cpu(&bh).unwrap().0, 22f32.to_le_bytes());
        assert_eq!((a.refcount(&ah).unwrap(), b.refcount(&bh).unwrap()), (1, 1));

        // Version-checked commit rejects stale writer and preserves v1, its bytes, and refs.
        let mut s = DeviceTensorStore::new();
        let mut put = |n: f32| {
            s.insert_cpu_resident(desc.clone(), n.to_le_bytes().to_vec())
                .unwrap()
        };
        let initial = put(0.0);
        let first = put(1.0);
        let stale = put(2.0);
        let slot = s.create_state(initial).unwrap();
        let start = s.state_slot(slot).unwrap().version;
        assert_eq!(start, 0);
        let committed = s.commit_state(slot, start, first.clone()).unwrap();
        assert_eq!(committed.version, 1);

        let late = s.commit_state(slot, start, stale.clone());
        assert!(matches!(late, Err(ExecError::InvalidTensorBinding { .. })));
        let kept = s.state_slot(slot).unwrap();
        assert_eq!(kept.version, 1);
        assert_eq!(kept.current, first);
        assert_eq!(s.readback_cpu(&kept.current).unwrap().0, 1f32.to_le_bytes());
        assert_eq!(s.refcount(&kept.current).unwrap(), 1);
        assert_eq!(s.refcount(&stale).unwrap(), 1);
    }

    #[test]
    fn commit_state_group_is_all_or_nothing_across_coupled_slots() {
        let desc = TensorDesc::contiguous([1], DType::F32);
        let wrong_desc = TensorDesc::contiguous([2], DType::F32);
        let mut s = DeviceTensorStore::new();
        let v0 = s
            .insert_cpu_resident(desc.clone(), f32_bytes(&[10.0]))
            .unwrap();
        let a0 = s
            .insert_cpu_resident(desc.clone(), f32_bytes(&[20.0]))
            .unwrap();
        let sv = s.create_state(v0.clone()).unwrap();
        let sa = s.create_state(a0.clone()).unwrap();

        // Inject failure on slot 2 (wrong shape): slot 1 MUST remain completely untouched!
        let v1 = s
            .insert_cpu_resident(desc.clone(), f32_bytes(&[11.0]))
            .unwrap();
        let bad_a1 = s
            .insert_cpu_resident(wrong_desc, f32_bytes(&[21.0, 22.0]))
            .unwrap();
        assert!(
            s.commit_state_group(&[(sv, 0, v1.clone()), (sa, 0, bad_a1)], None)
                .is_err()
        );
        assert_eq!(
            (
                s.state_slot(sv).unwrap().version,
                s.state_slot(sa).unwrap().version
            ),
            (0, 0)
        );
        assert_eq!(
            s.readback_cpu(&s.state_slot(sv).unwrap().current)
                .unwrap()
                .0,
            f32_bytes(&[10.0])
        );
        assert_eq!(
            s.readback_cpu(&s.state_slot(sa).unwrap().current)
                .unwrap()
                .0,
            f32_bytes(&[20.0])
        );

        // Valid coupled group commit + optional output publishes atomically and frees old handles.
        let a1 = s
            .insert_cpu_resident(desc.clone(), f32_bytes(&[21.0]))
            .unwrap();
        let extra = s.insert_cpu_resident(desc, f32_bytes(&[99.0])).unwrap();
        let (slots, out) = s
            .commit_state_group(
                &[(sv, 0, v1.clone()), (sa, 0, a1.clone())],
                Some(extra.clone()),
            )
            .unwrap();
        assert_eq!(
            (slots[0].version, slots[1].version, out),
            (1, 1, Some(extra))
        );
        assert!(matches!(
            s.readback_cpu(&v0),
            Err(ExecError::ValueLost { .. })
        ));
        assert!(matches!(
            s.readback_cpu(&a0),
            Err(ExecError::ValueLost { .. })
        ));
        assert_eq!(s.readback_cpu(&v1).unwrap().0, f32_bytes(&[11.0]));
        assert_eq!(s.readback_cpu(&a1).unwrap().0, f32_bytes(&[21.0]));
    }

    #[test]
    fn device_residency_alias_refcount_transactional_state_and_value_lost() {
        let desc = TensorDesc::contiguous([1, 4], DType::F32);
        let mut gb = GraphBuilder::new();
        let (x_id, ref_id) = (
            gb.input("x", desc.clone()),
            gb.input("ref_kv", desc.clone()),
        );
        let y_id = gb.push_op(
            "step_add",
            OpKind::Elementwise(ElementwiseOp::Add),
            vec![x_id, ref_id],
            vec![("y".to_owned(), desc.clone())],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        gb.mark_output(y_id);
        gb.mark_output(y_id);
        let graph = gb.finish().unwrap();
        let plan = compile_plan_ladder(
            &graph,
            ExecTarget::CpuRef,
            &HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .unwrap()
        .primary()
        .unwrap()
        .clone();

        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let ref_kv = backend
            .import_tensor(desc.clone(), &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        let init_lat = backend
            .import_tensor(desc.clone(), &f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
            .unwrap();
        let state_id = backend.create_state(init_lat).unwrap();
        let dev_out = BTreeMap::from([(y_id, ExecOutputBinding::Device)]);

        for step in 0..2 {
            let cur = backend.state_slot(state_id).unwrap().current;
            let ins = BTreeMap::from([
                (x_id, ExecInput::Device(cur)),
                (ref_id, ExecInput::Device(ref_kv.clone())),
            ]);
            let out = backend
                .execute_plan_with_bindings(&graph, &plan, &ins, &dev_out)
                .unwrap();
            assert_eq!(out.allocations_during_run, 0);
            assert_eq!(
                (
                    backend.stats().host_to_device_input_bytes_last_run,
                    backend.stats().device_to_host_output_bytes_last_run,
                    backend.stats().device_to_device_bytes_last_run,
                ),
                (0, 0, 48)
            );
            let (BoundOutputValue::Device(h0), BoundOutputValue::Device(h1)) =
                (&out.ordered_outputs[0], &out.ordered_outputs[1])
            else {
                panic!("expected repeated Device outputs");
            };
            assert_eq!(h0, h1);
            assert_eq!(
                (
                    backend.tensor_store().refcount(h0).unwrap(),
                    backend.stats().resident_tensor_bytes
                ),
                (2, 48)
            );
            assert_eq!(backend.release_tensor(h1).unwrap(), 1);
            let committed = backend
                .commit_state(state_id, step as u64, h0.clone())
                .unwrap();
            assert_eq!(
                (committed.version, backend.stats().resident_tensor_bytes),
                ((step + 1) as u64, 32)
            );
        }

        // Abort tentative outputs keeps version 2 intact.
        let cur = backend.state_slot(state_id).unwrap().current;
        let out3 = backend
            .execute_plan_with_bindings(
                &graph,
                &plan,
                &BTreeMap::from([
                    (x_id, ExecInput::Device(cur)),
                    (ref_id, ExecInput::Device(ref_kv.clone())),
                ]),
                &dev_out,
            )
            .unwrap();
        assert_eq!(backend.stats().host_to_device_input_bytes_last_run, 0);
        let (BoundOutputValue::Device(t0), BoundOutputValue::Device(t1)) =
            (&out3.ordered_outputs[0], &out3.ordered_outputs[1])
        else {
            panic!("expected Device");
        };
        let kept = backend
            .abort_state(state_id, &[t0.clone(), t1.clone()])
            .unwrap();
        assert_eq!(kept.version, 2);
        assert!(matches!(
            backend.readback_tensor(t0),
            Err(ExecError::ValueLost { .. })
        ));
        assert_eq!(
            backend.readback_tensor(&kept.current).unwrap(),
            f32_bytes(&[12.0, 24.0, 36.0, 48.0])
        );

        // Generation fence rejects stale handles before prepare().
        assert_eq!(backend.invalidate_tensor_generation(), 2);
        let err = backend
            .execute_plan_with_bindings(
                &graph,
                &plan,
                &BTreeMap::from([
                    (x_id, ExecInput::Device(kept.current)),
                    (ref_id, ExecInput::Device(ref_kv)),
                ]),
                &dev_out,
            )
            .expect_err("stale generation must return ValueLost");
        assert!(matches!(
            err,
            ExecError::ValueLost {
                handle_generation: 1,
                live_generation: 2,
                ..
            }
        ));
    }

    #[test]
    fn mid_write_slice_driver_error_restores_already_written_runs_atomically() {
        // A15: 3-run strided write where run 1 fails mid-apply -> run 0 MUST be restored!
        let mut dst = vec![10u8, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61];
        let original = dst.clone();
        let upd = vec![99u8, 98, 97, 96, 95, 94];
        let runs = vec![(0usize, 0usize, 2usize), (4, 2, 2), (8, 4, 2)];
        let mut undo = vec![0u8; 6];
        let mut ctx = (&mut dst, &mut undo);

        let err = apply_write_slice_runs_transactional(
            &mut ctx,
            &runs,
            |(base, u), _, undo_off, dst_off, len| {
                u[undo_off..undo_off + len].copy_from_slice(&base[dst_off..dst_off + len]);
                Ok::<(), &'static str>(())
            },
            |(base, _), idx, dst_off, src_off, len| {
                if idx == 1 {
                    // Simulate partial corruption/error on run 1 after run 0 succeeded.
                    base[dst_off] = 0xEE;
                    return Err("injected mid-write driver error on run 1");
                }
                base[dst_off..dst_off + len].copy_from_slice(&upd[src_off..src_off + len]);
                Ok(())
            },
            |(base, u), dst_off, undo_off, len| {
                base[dst_off..dst_off + len].copy_from_slice(&u[undo_off..undo_off + len]);
                Ok(())
            },
            |_, _| panic!("restoring the saved CPU runs must succeed"),
        )
        .expect_err("mid-write failure must propagate Err");
        assert_eq!(err, "injected mid-write driver error on run 1");
        assert_eq!(
            dst, original,
            "all already-written runs must be restored identically on mid-write error"
        );
    }

    #[test]
    fn planner_host_ram_tier_evict_restore_and_budget_accounting() {
        let budget = varena::PinnedHostBudget::with_limit(32);
        let mut store = DeviceTensorStore::with_host_ram_budget(None, Arc::clone(&budget));
        let desc = TensorDesc::contiguous([4], DType::F32); // 16 B
        let a = store
            .insert_cpu_resident(desc.clone(), f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        let b = store
            .insert_cpu_resident(desc.clone(), f32_bytes(&[5.0, 6.0, 7.0, 8.0]))
            .unwrap();
        let c = store
            .insert_cpu_resident(desc.clone(), f32_bytes(&[9.0, 10.0, 11.0, 12.0]))
            .unwrap();
        assert_eq!(store.resident_tensor_bytes(), 48);
        assert_eq!(store.host_ram_tier_bytes(), 0);
        assert_eq!(budget.used_bytes(), 0);

        // Touch `a` so `b` is coldest (LRU) and evicted first.
        store.touch_handle(&a);
        let candidates = store.evict_lru_to_host_ram_candidates(16, &BTreeSet::new());
        assert_eq!(candidates, vec![b.clone()]);

        assert_eq!(store.evict_to_host_ram_cpu(&b).unwrap(), 16);
        assert_eq!(store.evict_to_host_ram_cpu(&c).unwrap(), 16);
        assert_eq!(store.resident_tensor_bytes(), 16);
        assert_eq!(store.host_ram_tier_bytes(), 32);
        assert_eq!(store.host_ram_tier_tensor_count(), 2);
        assert_eq!(budget.used_bytes(), 32);
        assert!(store.is_in_host_ram_tier(&b).unwrap());
        assert_eq!(
            store.readback_cpu(&b).unwrap(),
            (f32_bytes(&[5.0, 6.0, 7.0, 8.0]), false)
        );

        // Budget is now full (32/32 B) -> evicting `a` refuses honestly with OutOfMemory!
        let refused = store.evict_to_host_ram_cpu(&a).unwrap_err();
        assert!(matches!(refused, ExecError::OutOfMemory { .. }));
        let numbers = Shortage { asked: Some(16), free: Some(0), reserved: Some(32), limit: Some(32), ..Shortage::of(Memory::Ram, ShortAt::HostRamTier) };
        assert_eq!(refused.out_of_memory().unwrap().short, numbers);

        // Restoring `b` returns it to resident storage and immediately credits HostMemoryBudget!
        assert_eq!(store.restore_from_host_ram_cpu(&b).unwrap(), 16);
        assert_eq!(budget.used_bytes(), 16);
        assert_eq!(store.resident_tensor_bytes(), 32);
        assert_eq!(store.host_ram_tier_bytes(), 16);
        assert!(!store.is_in_host_ram_tier(&b).unwrap());
        assert_eq!(
            store.readback_cpu(&b).unwrap(),
            (f32_bytes(&[5.0, 6.0, 7.0, 8.0]), true)
        );

        // Releasing `c` while in host-RAM tier credits HostMemoryBudget cleanly back to 0!
        assert_eq!(store.release_tensor(&c).unwrap(), 0);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(store.host_ram_tier_bytes(), 0);
    }
}
