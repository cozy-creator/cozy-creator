//! High-level declarative GPU memory authority API (`#4654`).
//!
//! Callers declare **what** they own ([`OwnerHandle`]), **what** execution phases run in what
//! order ([`PipelinePlan`], [`PhaseSpec`], [`PhaseGuard`], [`BlockPin`]), **what** temporary
//! working memory is lexically scoped to an op ([`WorkingScope`], [`WorkingBuf`]), **how** a
//! splittable op steps down under live VRAM pressure ([`AdaptiveOp`], [`run_adaptive`]), and
//! **when** execution is physically impossible on the GPU ([`PhysicalFloor`],
//! [`Device::check_physical_fit`]).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::chunk_slab;

use super::{
    Device, Error, Pin, Region, Result, Source, enter_capture, next_identity, plan, reclaim,
    working,
};

/// Physical impossibility check input — the ONLY upfront refusal condition in `varena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalFloor {
    /// Largest single indivisible weight unit (`max_i |block_i|`) pinned concurrently.
    pub max_atomic_weight_bytes: usize,
    /// Peak working memory of 1 minimum atomic tile/chunk (`AdaptiveOp::step_down == None`).
    pub min_atomic_working_bytes: usize,
    /// Minimum fixed pinned state held concurrently during an atomic op (e.g. 1 KV slice / latent).
    pub min_pinned_state_bytes: usize,
}

impl PhysicalFloor {
    /// Checked sum of the three minimum concurrent atomic footprints (`None` on `usize` overflow).
    pub const fn total_required_bytes(self) -> Option<usize> {
        match self
            .max_atomic_weight_bytes
            .checked_add(self.min_atomic_working_bytes)
        {
            Some(sum) => sum.checked_add(self.min_pinned_state_bytes),
            None => None,
        }
    }
}

/// Pure physical-fit validation against known `effective_vram_bytes` and `driver_reserve_bytes`.
///
/// Refuses with [`Error::InsufficientPhysicalVram`] if and only if
/// `max_atomic_weight + min_atomic_working + min_pinned_state + driver_reserve > effective_vram`.
pub fn check_physical_fit_against(
    effective_vram_bytes: usize,
    driver_reserve_bytes: usize,
    floor: PhysicalFloor,
) -> Result<()> {
    let Some(required) = floor
        .total_required_bytes()
        .and_then(|base| base.checked_add(driver_reserve_bytes))
    else {
        return Err(Error::InsufficientPhysicalVram {
            required_bytes: usize::MAX,
            available_bytes: effective_vram_bytes,
        });
    };
    if required > effective_vram_bytes {
        return Err(Error::InsufficientPhysicalVram {
            required_bytes: required,
            available_bytes: effective_vram_bytes,
        });
    }
    Ok(())
}

/// Minimum VRAM headroom gain above the headroom recorded at a stepped-down `AdaptiveOp` level
/// that triggers automatic step-up recovery (`tfs-313` / TV-7).
const ADAPTIVE_HEADROOM_RECOVERY_BYTES: usize = 128 << 20;

/// Per-device proven [`AdaptiveOp::Level`] cache keyed by `(site_key, TypeId)` and invalidated
/// automatically whenever [`Device::room_epoch`] advances OR available VRAM headroom grows by at
/// least [`ADAPTIVE_HEADROOM_RECOVERY_BYTES`] (`tfs-313` / TV-7).
#[derive(Default)]
pub(crate) struct AdaptiveCache {
    entries: HashMap<(String, TypeId), (u64, usize, Box<dyn Any + Send + Sync>)>,
}

impl AdaptiveCache {
    fn get<L: Copy + Send + Sync + 'static>(
        &self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
    ) -> Option<L> {
        let (stored_epoch, stored_headroom, boxed) =
            self.entries.get(&(key.to_owned(), TypeId::of::<L>()))?;
        if *stored_epoch != epoch {
            return None;
        }
        if headroom_bytes >= stored_headroom.saturating_add(ADAPTIVE_HEADROOM_RECOVERY_BYTES) {
            return None;
        }
        boxed.downcast_ref::<L>().copied()
    }

    fn set<L: Copy + Send + Sync + 'static>(
        &mut self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
        level: L,
    ) {
        self.entries.insert(
            (key.to_owned(), TypeId::of::<L>()),
            (epoch, headroom_bytes, Box::new(level)),
        );
    }
}

/// RAII request boundary guard returned by [`Device::enter_request`].
#[must_use]
pub struct RequestGuard {
    device: i32,
    work_key: String,
    completed: bool,
}

impl RequestGuard {
    /// Mark this request as completed cleanly before dropping the guard.
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }

    /// GPU device ordinal bound to this request.
    pub fn device(&self) -> i32 {
        self.device
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        super::request_boundary(self.device, false, Some(&self.work_key), self.completed);
    }
}

/// Scoped ownership domain on a [`Device`].
///
/// All regions and working scopes created through this handle belong strictly to `owner_id`:
/// demoting or releasing an owner NEVER evicts sibling owners' resident pages.
pub struct OwnerHandle {
    device: &'static Device,
    owner_id: u64,
    label: &'static str,
    regions: Mutex<Vec<Weak<Region>>>,
}

impl OwnerHandle {
    /// Unique monotonic owner identity within this process.
    pub fn id(&self) -> u64 {
        self.owner_id
    }

    /// Human-readable label identifying this owner (e.g. `"flux2-dit"`, `"shared-vae"`).
    pub fn label(&self) -> &'static str {
        self.label
    }

    /// Underlying [`Device`] authority.
    pub fn device(&self) -> &'static Device {
        self.device
    }

    /// Reserve a stable-VA weight region backed by `source` (with optional SHA-256 physical slab
    /// dedup and automatic sub-page packing for small regions). Zero physical VRAM until used.
    pub fn weight_region(
        &self,
        bytes: usize,
        source: Arc<dyn Source>,
        content_sha: Option<chunk_slab::ChunkSha256>,
    ) -> Result<Arc<Region>> {
        let region =
            self.device
                .region_with_content_sha(bytes, source, Some(self.label), content_sha)?;
        let mut guard = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(Arc::downgrade(&region));
        Ok(region)
    }

    /// Live region IDs currently owned strictly by this handle.
    pub fn region_ids(&self) -> Vec<u64> {
        let mut guard = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids = Vec::with_capacity(guard.len());
        guard.retain(|w| match w.upgrade() {
            Some(r) => {
                ids.push(r.id());
                true
            }
            None => false,
        });
        ids
    }

    /// Open a lexical working-memory scope on `stream`. Every [`WorkingBuf`] allocated inside
    /// is stream-fenced and returned to `varena` on drop (including OOM unwind in [`Self::run_adaptive`]).
    pub fn working_scope(&self, stream: u64) -> WorkingScope<'_> {
        WorkingScope {
            owner: self,
            stream,
        }
    }

    /// Demote ONLY this owner's idle weight physical pages, preserving stable VAs (captured graphs
    /// stay valid) and leaving every sibling owner untouched. Returns physical bytes released.
    pub fn demote_to_host(&self) -> Result<usize> {
        let ids = self.region_ids();
        if ids.is_empty() {
            return Ok(0);
        }
        reclaim::reclaim_regions(self.device.ordinal(), &ids, true)
    }

    /// Release all idle physical VRAM slabs owned strictly by this handle.
    pub fn release(self) -> Result<usize> {
        self.demote_to_host()
    }

    /// Run `op` at the fastest granularity that fits live VRAM without OOM:
    /// 1. Starts from the cached proven level for `(site_key, room_epoch)` or `op.max_level()`.
    /// 2. Suppresses pinned-host spillover while `op.step_down(level).is_some()`.
    /// 3. On `OutOfMemory` / `Exhausted`, drops the partial [`WorkingScope`], records the stepped-down
    ///    level, and retries.
    /// 4. At the minimum atomic unit (`step_down == None`), unlocks `working::host` pinned-RAM
    ///    spillover as the final safety net.
    pub fn run_adaptive<Op: AdaptiveOp>(&self, stream: u64, op: &mut Op) -> Result<Op::Output> {
        run_adaptive_on_device(self.device, self, stream, op)
    }
}

/// Lexical working-memory arena bound to one CUDA stream.
pub struct WorkingScope<'a> {
    owner: &'a OwnerHandle,
    stream: u64,
}

impl<'a> WorkingScope<'a> {
    /// CUDA stream bound to this scope.
    pub fn stream(&self) -> u64 {
        self.stream
    }

    /// GPU device ordinal bound to this scope.
    pub fn device(&self) -> i32 {
        self.owner.device.ordinal()
    }

    /// Allocate `bytes` of stream-fenced working memory from `varena::working`.
    pub fn alloc(&mut self, bytes: usize) -> Result<WorkingBuf> {
        let device = self.owner.device.ordinal();
        if bytes == 0 {
            return Ok(WorkingBuf {
                device,
                stream: self.stream,
                ptr: 0,
                bytes: 0,
            });
        }
        let ptr = working::alloc(device, bytes, self.stream, None)?;
        Ok(WorkingBuf {
            device,
            stream: self.stream,
            ptr,
            bytes,
        })
    }

    /// Trim completed idle working chunks & pools on this device without touching ANY weights.
    pub fn trim_completed(&mut self) -> Result<usize> {
        reclaim::trim_working(self.owner.device.ordinal())
    }
}

/// RAII stream-fenced working buffer owned by a [`WorkingScope`].
pub struct WorkingBuf {
    device: i32,
    stream: u64,
    ptr: u64,
    bytes: usize,
}

impl WorkingBuf {
    /// Device virtual address (`0` for zero-length buffers).
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    /// Requested byte length.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether this buffer is zero-length.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// GPU device ordinal.
    pub fn device(&self) -> i32 {
        self.device
    }

    /// CUDA stream that owns this working allocation.
    pub fn stream(&self) -> u64 {
        self.stream
    }
}

impl Drop for WorkingBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = working::free(self.device, self.ptr, self.stream);
            self.ptr = 0;
        }
    }
}

/// Stable-VA VMM scratch slab managed strictly through `varena` (`cuMemAddressReserve` +
/// demand-mapped granularity-aligned physical chunks accounted under `Device::working` and
/// backed by `varena`'s unified reclaim sequence).
///
/// Reserves a dedicated virtual address range once (0 physical bytes), maps physical pages on
/// demand via [`Self::ensure_mapped`], and releases 100% of physical VRAM on
/// [`Self::unmap_physical`] while preserving the exact base VA so captured CUDA graphs survive
/// `Map(Level::Ram)` -> `Map(Level::Gpu)` swaps with zero recapture.
pub struct StableScratch {
    device: &'static Device,
    base: u64,
    reserved_bytes: usize,
    granularity: usize,
    chunks: Vec<u64>,
    mapped_bytes: usize,
    high_water_mapped_bytes: usize,
    pid: u32,
}

impl StableScratch {
    /// Reserve a stable virtual address span of `reserve_bytes` (rounded up to device VMM
    /// granularity) with 0 bytes of physical VRAM mapped initially.
    pub fn reserve(device: &'static Device, reserve_bytes: usize) -> Result<Self> {
        super::check_process()?;
        if reserve_bytes == 0 {
            return Err(Error::Invalid("StableScratch reserve_bytes must be non-zero"));
        }
        let granularity = device.granularity().max(1);
        let reserved_bytes = reserve_bytes
            .checked_add(granularity - 1)
            .ok_or(Error::Invalid("StableScratch reserve_bytes overflow"))?
            / granularity
            * granularity;
        let _gate = super::gate(device.ordinal())?;
        _gate.not_capturing()?;
        let driver = device.driver();
        let _ctx = driver.enter()?;
        let base = driver.reserve(reserved_bytes)?;
        Ok(Self {
            device,
            base,
            reserved_bytes,
            granularity,
            chunks: Vec::new(),
            mapped_bytes: 0,
            high_water_mapped_bytes: 0,
            pid: std::process::id(),
        })
    }

    /// Ensure at least `min_bytes` of physical VRAM are mapped starting at [`Self::ptr`],
    /// preserving the exact base VA.
    ///
    /// Returns `Ok(true)` if mapped, or `Ok(false)` if `min_bytes` exceeds [`Self::reserved_bytes`].
    pub fn ensure_mapped(&mut self, min_bytes: usize) -> Result<bool> {
        super::check_process()?;
        if self.pid != std::process::id() {
            return Err(Error::Invalid("StableScratch used after fork"));
        }
        if min_bytes <= self.mapped_bytes {
            return Ok(true);
        }
        let gran = self.granularity;
        let target = min_bytes
            .checked_add(gran - 1)
            .ok_or(Error::Invalid("StableScratch min_bytes overflow"))?
            / gran
            * gran;
        if target > self.reserved_bytes {
            return Ok(false);
        }
        let delta = target - self.mapped_bytes;
        let start_offset = self.mapped_bytes;
        let num_new = delta / gran;
        let ordinal = self.device.ordinal();
        let base = self.base;
        let device = self.device;

        let new_handles = reclaim::acquire(
            ordinal,
            delta,
            reclaim::Wait::Yes,
            reclaim::Protect::default(),
            || {
                let _gate = super::gate(ordinal)?;
                _gate.not_capturing()?;
                let driver = device.driver();
                let _ctx = driver.enter()?;
                device.admit(delta)?;
                let mut created: Vec<u64> = Vec::with_capacity(num_new);
                let mut mapped_count = 0usize;
                let rollback = |driver: &super::cuda::Driver,
                                device: &Device,
                                created: &[u64],
                                mapped_count: usize| {
                    if mapped_count > 0 {
                        let mapped_span = mapped_count * gran;
                        let _ = driver.unmap(base + start_offset as u64, mapped_span);
                    }
                    for &h in created {
                        let _ = driver.release(h);
                    }
                    if !created.is_empty() {
                        let released_bytes = created.len() * gran;
                        device.working.fetch_sub(released_bytes, Ordering::AcqRel);
                        device
                            .released
                            .fetch_add(released_bytes as u64, Ordering::AcqRel);
                    }
                };
                for idx in 0..num_new {
                    let handle = match driver.create(gran) {
                        Ok(h) => h,
                        Err(failure) => {
                            rollback(driver, device, &created, mapped_count);
                            return Err(match failure {
                                super::AllocationFailure::DriverOutOfMemory(_) => {
                                    super::AllocationFailure::DriverOutOfMemory(delta)
                                }
                                other => other,
                            });
                        }
                    };
                    created.push(handle);
                    device.working.fetch_add(gran, Ordering::AcqRel);
                    let off = start_offset + idx * gran;
                    if let Err(err) = driver.map_only(base + off as u64, gran, handle) {
                        rollback(driver, device, &created, mapped_count);
                        return Err(err.into());
                    }
                    mapped_count += 1;
                }
                if let Err(err) = driver.grant(base + start_offset as u64, delta) {
                    rollback(driver, device, &created, mapped_count);
                    return Err(err.into());
                }
                Ok(created)
            },
        )?;

        self.chunks.extend(new_handles);
        self.mapped_bytes = target;
        self.high_water_mapped_bytes = self.high_water_mapped_bytes.max(self.mapped_bytes);
        Ok(true)
    }

    /// Unmap and release all physical VRAM chunks while preserving the exact VA reservation and
    /// [`Self::high_water_mapped_bytes`]. Returns the physical bytes freed.
    ///
    /// Acquires `varena`'s capture gate, refuses while CUDA graph capture is active, and fences
    /// in-flight GPU work before unmapping (`tfs-313` / TV-6).
    pub fn unmap_physical(&mut self) -> Result<usize> {
        self.unmap_physical_on_stream(None)
    }

    /// Unmap and release all physical VRAM chunks after fencing `stream` (or synchronizing the
    /// device context when `stream` is `None`), guarded by `varena`'s gate and capture rule
    /// (`tfs-313` / TV-6).
    pub fn unmap_physical_on_stream(&mut self, stream: Option<u64>) -> Result<usize> {
        if self.mapped_bytes == 0 && self.chunks.is_empty() {
            return Ok(0);
        }
        super::check_process()?;
        if self.pid != std::process::id() {
            return Err(Error::Invalid("StableScratch used after fork"));
        }
        let _gate = super::gate(self.device.ordinal())?;
        _gate.not_capturing()?;
        let driver = self.device.driver();
        let _ctx = driver.enter()?;
        match stream {
            Some(stream) => driver.stream_synchronize(stream)?,
            None => driver.synchronize()?,
        }
        let freed = self.mapped_bytes;
        let unmap_res = if freed > 0 {
            driver.unmap(self.base, freed)
        } else {
            Ok(())
        };
        let mut release_res = Ok(());
        for handle in self.chunks.drain(..) {
            if let Err(err) = driver.release(handle)
                && release_res.is_ok()
            {
                release_res = Err(err);
            }
        }
        if freed > 0 {
            self.device.working.fetch_sub(freed, Ordering::AcqRel);
            self.device
                .released
                .fetch_add(freed as u64, Ordering::AcqRel);
            self.mapped_bytes = 0;
        }
        unmap_res?;
        release_res?;
        Ok(freed)
    }

    /// Remap physical pages back up to [`Self::high_water_mapped_bytes`] at the identical VA.
    pub fn remap_high_water(&mut self) -> Result<bool> {
        self.ensure_mapped(self.high_water_mapped_bytes)
    }

    /// Base 64-bit CUDA device virtual address — invariant for the slab's lifetime.
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.base
    }

    /// Currently mapped physical capacity in bytes.
    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// Total reserved virtual address span in bytes.
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Peak mapped physical capacity remembered across [`Self::unmap_physical`].
    #[inline]
    pub fn high_water_mapped_bytes(&self) -> usize {
        self.high_water_mapped_bytes
    }

    /// Device VMM physical allocation granularity in bytes (typically 2 MiB).
    #[inline]
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    /// Number of currently mapped physical chunks.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

impl Drop for StableScratch {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            return;
        }
        // Destructors must never run `cuMemUnmap` / `cuMemAddressFree` during CUDA graph capture
        // (matching `Region::drop`; TV-6).
        let Ok(gate) = super::gate(self.device.ordinal()) else {
            return;
        };
        if gate.not_capturing().is_err() {
            return;
        }
        drop(gate);
        if self.unmap_physical_on_stream(None).is_err() {
            return;
        }
        if self.base != 0 {
            let Ok(_gate) = super::gate(self.device.ordinal()) else {
                return;
            };
            if _gate.not_capturing().is_err() {
                return;
            }
            let driver = self.device.driver();
            if let Ok(_ctx) = driver.enter() {
                let _ = driver.free_address(self.base, self.reserved_bytes);
            }
            self.base = 0;
        }
    }
}

/// Execution cadence of a declarative pipeline phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    /// Runs once per request (text encoding, reference encode, VAE encode/decode).
    /// Ranks below active looping phases under pressure, but stays resident when VRAM allows.
    SinglePass,
    /// Repeats across steps (DiT denoising, autoregressive LLM decode).
    /// `varena` keeps the largest fitting prefix resident, streams the tail via Belady
    /// furthest-next-use + automatic `varena-ahead` prefetch, and retains loop working pages.
    Looping,
}

/// Declarative description of one ordered phase inside a [`PipelinePlan`].
#[derive(Clone)]
pub struct PhaseSpec {
    pub name: &'static str,
    pub kind: PhaseKind,
    /// Ordered weight regions touched during this phase.
    pub regions: Vec<Arc<Region>>,
}

/// Declarative multi-phase execution plan on one [`Device`].
pub struct PipelinePlan {
    device: &'static Device,
    plan: Arc<plan::Plan>,
    kinds: HashMap<&'static str, PhaseKind>,
    active: AtomicBool,
}

impl PipelinePlan {
    /// Underlying GPU ordinal.
    pub fn device(&self) -> i32 {
        self.device.ordinal()
    }

    /// Whether this plan is currently active on its device.
    pub fn is_active(&self) -> bool {
        self.plan.is_active()
    }

    /// Enter `phase_name` and return an RAII [`PhaseGuard`]. Dropping `PhaseGuard` cleanly exits
    /// the phase on normal return, error, cancellation, or unwind.
    ///
    /// Rejects overlapping `enter()` calls on the same plan with [`Error::PhaseOverlap`].
    pub fn enter(self: &Arc<Self>, phase_name: &str) -> Result<PhaseGuard> {
        let kind = *self
            .kinds
            .get(phase_name)
            .ok_or(Error::Invalid("unknown phase in pipeline plan"))?;
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::PhaseOverlap);
        }
        // Construct the RAII guard immediately after claiming `active` so any error or panic in
        // `activate` / `set_active_phase_kind` cleanly rolls back both `plan` and `active`.
        let guard = PhaseGuard {
            plan: Arc::clone(self),
            phase_name: phase_name.to_owned(),
        };
        self.plan.activate(phase_name)?;
        self.device.set_active_phase_kind(kind)?;
        Ok(guard)
    }
}

/// RAII active-phase guard; automatically deactivates its [`PipelinePlan`] on drop.
#[must_use]
pub struct PhaseGuard {
    plan: Arc<PipelinePlan>,
    phase_name: String,
}

impl PhaseGuard {
    /// Name of the active phase.
    pub fn phase_name(&self) -> &str {
        &self.phase_name
    }

    /// Pin `region` for `stream`. Transparently awaits ANY active filler (`varena-ahead`,
    /// `preupload_if_free`, or concurrent thread) via `Contents::Loading` condvar — NEVER returns
    /// transient `Error::Busy`.
    ///
    /// Dropping [`BlockPin`] stamps `stream` automatically (no forgotten unpins, no context sync).
    pub fn use_region(&self, region: &Arc<Region>, stream: u64) -> Result<BlockPin> {
        if region.device() != self.plan.device() {
            return Err(Error::Invalid(
                "region belongs to a different GPU than phase plan",
            ));
        }
        let pin = region.pin_for_phase(stream)?;
        Ok(BlockPin {
            pin: Some(pin),
            stream,
            _not_send: PhantomData,
        })
    }

    /// Execute CUDA graph capture for one block. `varena` automatically stops and drains
    /// background lookahead during capture and resumes immediately on drop — zero capture races.
    pub fn capture_block<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let _capture_guard = enter_capture(self.plan.device())?;
        f()
    }
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        let _ = self.plan.plan.deactivate();
        self.plan.active.store(false, Ordering::Release);
    }
}

/// Scoped, `!Send` RAII pin returned by [`PhaseGuard::use_region`].
///
/// Dropping `BlockPin` stamps its declared CUDA stream so reclamation waits only on that stream's
/// fence without ever requiring `cuCtxSynchronize`.
#[must_use]
pub struct BlockPin {
    pin: Option<Pin>,
    stream: u64,
    _not_send: PhantomData<*const ()>,
}

impl BlockPin {
    /// Stable device virtual address of the pinned region.
    pub fn ptr(&self) -> u64 {
        self.pin.as_ref().expect("live BlockPin").ptr()
    }

    /// Logical byte length of the pinned region.
    pub fn len(&self) -> usize {
        self.pin.as_ref().expect("live BlockPin").len()
    }

    /// Whether the pinned region is empty (always `false`).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// GPU device ordinal.
    pub fn device(&self) -> i32 {
        self.pin.as_ref().expect("live BlockPin").device()
    }

    /// Declared consumer stream stamped on drop.
    pub fn stream(&self) -> u64 {
        self.stream
    }

    /// Underlying [`Region`].
    pub fn region(&self) -> &Arc<Region> {
        self.pin.as_ref().expect("live BlockPin").region()
    }
}

impl Drop for BlockPin {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.take() {
            let _ = pin.release_fenced(self.stream);
        }
    }
}

/// Implemented ONCE per splittable GPU operation (VAE spatial/temporal tiling, attention/FFN
/// sequence chunking, batch splitting, MoE micro-batching). Zero VRAM math in callers.
pub trait AdaptiveOp {
    type Level: Copy + Eq + Ord + Hash + Debug + Send + Sync + 'static;
    type Output;

    /// Stable site key for caching the proven level for the current `room_epoch`.
    fn site_key(&self) -> String;

    /// Coarsest (fastest) legal granularity to attempt first (e.g. full untiled image/sequence).
    fn max_level(&self) -> Self::Level;

    /// Next strictly smaller granularity on `OutOfMemory`, or `None` at the minimum atomic unit.
    fn step_down(&self, current: Self::Level) -> Option<Self::Level>;

    /// Execute at `level` using a fresh [`WorkingScope`]. On `OutOfMemory`, `varena` drops `scope`
    /// (freeing all partial scratch immediately), records the refusal, calls `step_down`, and retries.
    fn execute(&mut self, level: Self::Level, scope: &mut WorkingScope<'_>)
    -> Result<Self::Output>;
}

/// RAII guard restoring `working::host::set_fallback` on normal exit, error, or panic unwind.
struct HostSpilloverGuard {
    previous: bool,
}

impl HostSpilloverGuard {
    fn suppress_while(can_step_down: bool) -> Self {
        let previous = working::set_fallback(can_step_down);
        Self { previous }
    }
}

impl Drop for HostSpilloverGuard {
    fn drop(&mut self) {
        working::set_fallback(self.previous);
    }
}

/// Standalone declarative combinator running `op` at the fastest granularity fitting live VRAM.
pub fn run_adaptive<Op: AdaptiveOp>(
    owner: &OwnerHandle,
    stream: u64,
    op: &mut Op,
) -> Result<Op::Output> {
    owner.run_adaptive(stream, op)
}

fn run_adaptive_on_device<Op: AdaptiveOp>(
    device: &Device,
    owner: &OwnerHandle,
    stream: u64,
    op: &mut Op,
) -> Result<Op::Output> {
    let key = op.site_key();
    let initial_headroom = device.adaptive_headroom_bytes();
    let initial_epoch = device.room_epoch();
    let mut level = device
        .cached_adaptive_level::<Op::Level>(&key, initial_epoch, initial_headroom)
        .unwrap_or_else(|| op.max_level());

    loop {
        let can_step_down = op.step_down(level).is_some();
        let _host_guard = HostSpilloverGuard::suppress_while(can_step_down);
        let outcome = {
            let mut scope = owner.working_scope(stream);
            op.execute(level, &mut scope)
        };

        match outcome {
            Ok(out) => {
                let proven_epoch = device.room_epoch();
                let proven_headroom = device.headroom();
                device.record_adaptive_level(&key, proven_epoch, proven_headroom, level);
                return Ok(out);
            }
            Err(Error::OutOfMemory { .. } | Error::Exhausted { .. }) if can_step_down => {
                let next = op.step_down(level).expect("checked can_step_down");
                if next >= level {
                    return Err(Error::Invalid(
                        "AdaptiveOp::step_down must return a strictly smaller level",
                    ));
                }
                let refusal_epoch = device.room_epoch();
                let refusal_headroom = device.headroom();
                device.record_adaptive_level(&key, refusal_epoch, refusal_headroom, next);
                level = next;
            }
            Err(err) => return Err(err),
        }
    }
}

impl Device {
    /// Create an isolated ownership domain (e.g., one model runner, shared VAE, or LLM).
    ///
    /// All regions and working scopes belong to their [`OwnerHandle`]; demoting or dropping an
    /// owner can NEVER evict a sibling owner's resident pages.
    pub fn register_owner(&'static self, label: &'static str) -> Result<OwnerHandle> {
        Ok(OwnerHandle {
            device: self,
            owner_id: next_identity()?,
            label,
            regions: Mutex::new(Vec::new()),
        })
    }

    /// Declare an ordered multi-phase execution plan (e.g. `text_encode -> denoise -> vae_decode`).
    pub fn plan(&'static self, phases: Vec<PhaseSpec>) -> Result<Arc<PipelinePlan>> {
        if phases.is_empty() {
            return Err(Error::Invalid("pipeline plan is empty"));
        }
        let mut kinds = HashMap::with_capacity(phases.len());
        let mut defs = Vec::with_capacity(phases.len());
        for spec in phases {
            if spec.name.is_empty() || kinds.insert(spec.name, spec.kind).is_some() {
                return Err(Error::Invalid(
                    "pipeline plan phase names must be nonempty and unique",
                ));
            }
            defs.push((spec.name.to_owned(), spec.regions));
        }
        let plan = plan::Plan::new(self.ordinal(), defs)?;
        Ok(Arc::new(PipelinePlan {
            device: self,
            plan,
            kinds,
            active: AtomicBool::new(false),
        }))
    }

    /// The ONLY upfront refusal check in the entire codebase: verifies
    /// `max_atomic_weight + min_atomic_working + min_pinned_state + driver_reserve <= physical_card_vram`.
    ///
    /// Validates strictly against physical GPU capacity (or configured ceiling cap) minus
    /// non-reclaimable driver reserve — NEVER subtracting transient reclaimable `outside` usage
    /// (such as an idle `cozy-llama` sidecar or idle sibling peer) that `varena` reclaims on demand.
    /// Refuses with [`Error::InsufficientPhysicalVram`] ONLY when execution is physically
    /// impossible on this GPU.
    pub fn check_physical_fit(&self, floor: PhysicalFloor) -> Result<()> {
        if let Some(driver) = self.driver.get() {
            let _ctx = driver.enter()?;
            let _ = self.sample()?;
        }
        let total = self.total.load(Ordering::Acquire);
        let ceiling = self.ceiling.load(Ordering::Acquire);
        let reserved = self.reservation.get().copied().unwrap_or(0);
        let card = if ceiling == usize::MAX {
            total
        } else {
            ceiling.saturating_sub(reserved).min(total)
        };
        if card == usize::MAX {
            if floor.total_required_bytes().is_none() {
                return Err(Error::InsufficientPhysicalVram {
                    required_bytes: usize::MAX,
                    available_bytes: usize::MAX,
                });
            }
            return Ok(());
        }
        check_physical_fit_against(card, self.driver_room(), floor)
    }

    /// Begin a request boundary (RAII). Resets per-request high-water telemetry, prepares driver
    /// room, marks the OS ledger busy, and releases host spillover on drop.
    pub fn enter_request(&'static self, work_key: &str) -> RequestGuard {
        super::request_boundary(self.ordinal(), true, Some(work_key), false);
        RequestGuard {
            device: self.ordinal(),
            work_key: work_key.to_owned(),
            completed: false,
        }
    }

    pub(crate) fn cached_adaptive_level<L: Copy + Send + Sync + 'static>(
        &self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
    ) -> Option<L> {
        self.adaptive_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key, epoch, headroom_bytes)
    }

    pub(crate) fn record_adaptive_level<L: Copy + Send + Sync + 'static>(
        &self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
        level: L,
    ) {
        self.adaptive_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set(key, epoch, headroom_bytes, level);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_vmm::{Contents, Uses, gpu, trim_working};
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Duration;

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;

    fn mock_device(
        ordinal: i32,
        total: usize,
        ceiling: Option<usize>,
        outside: usize,
        room: usize,
    ) -> &'static Device {
        let dev = gpu(ordinal).expect("in-range test device");
        dev.total.store(total, Ordering::Release);
        dev.ceiling
            .store(ceiling.unwrap_or(usize::MAX), Ordering::Release);
        dev.outside.store(outside, Ordering::Release);
        dev.expect_driver(room, 0, 0, 0);
        dev
    }

    #[test]
    fn check_physical_fit_accepts_fitting_floor_and_refuses_impossible_floor() {
        let floor_ok = PhysicalFloor {
            max_atomic_weight_bytes: 2 * GIB,
            min_atomic_working_bytes: 1 * GIB,
            min_pinned_state_bytes: 512 * MIB,
        };
        // 12 GiB card, 1 GiB outside, 512 MiB driver reserve => 11 GiB effective, 4 GiB required -> fits!
        assert!(check_physical_fit_against(11 * GIB, 512 * MIB, floor_ok).is_ok());

        // Exact boundary: 3.5 GiB floor + 512 MiB reserve == 4 GiB effective -> fits!
        assert!(check_physical_fit_against(4 * GIB, 512 * MIB, floor_ok).is_ok());

        // 1 byte short -> InsufficientPhysicalVram!
        let err = check_physical_fit_against(4 * GIB - 1, 512 * MIB, floor_ok).unwrap_err();
        assert!(matches!(
            err,
            Error::InsufficientPhysicalVram {
                required_bytes,
                available_bytes,
            } if required_bytes == 4 * GIB && available_bytes == 4 * GIB - 1
        ));

        // Overflow refuses cleanly instead of wrapping!
        let overflow = PhysicalFloor {
            max_atomic_weight_bytes: usize::MAX,
            min_atomic_working_bytes: 1,
            min_pinned_state_bytes: 0,
        };
        assert!(matches!(
            check_physical_fit_against(80 * GIB, 0, overflow),
            Err(Error::InsufficientPhysicalVram { .. })
        ));

        // Device::check_physical_fit validates against physical card capacity (respecting ceiling)
        // minus non-reclaimable driver_room — transient reclaimable `outside` (e.g. a 28 GiB idle
        // cozy-llama sidecar on a 32 GiB GPU) must NOT trigger a spurious refusal!
        let dev = mock_device(31, 32 * GIB, None, 28 * GIB, 512 * MIB);
        assert!(dev.check_physical_fit(floor_ok).is_ok());

        let capped = mock_device(31, 24 * GIB, Some(12 * GIB), 10 * GIB, 512 * MIB);
        assert!(capped.check_physical_fit(floor_ok).is_ok());
        let impossible = PhysicalFloor {
            max_atomic_weight_bytes: 10 * GIB,
            min_atomic_working_bytes: 2 * GIB,
            min_pinned_state_bytes: 0,
        };
        assert!(matches!(
            capped.check_physical_fit(impossible),
            Err(Error::InsufficientPhysicalVram { .. })
        ));
    }

    #[test]
    fn trim_working_unopened_returns_zero_and_validates_ordinal() {
        assert_eq!(trim_working(30).unwrap(), 0);
        assert!(matches!(trim_working(-1), Err(Error::Invalid(_))));
        assert!(matches!(trim_working(99), Err(Error::Invalid(_))));
    }

    #[test]
    fn contents_loading_condvar_wait_eliminates_error_busy_race() {
        // Case 1: Concurrent filler holds `Contents::Loading`, then commits `Ready`.
        let uses = Arc::new(Uses::new());
        uses.set(Contents::Loading);
        let seq_before = uses.fill_seq();

        let filler_uses = Arc::clone(&uses);
        let filler = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            filler_uses.set(Contents::Ready);
        });
        assert!(
            uses.wait_for_fill_settlement(seq_before),
            "waiter must wake and retry when Loading transitions to Ready"
        );
        assert!(uses.state() == Contents::Ready);
        filler.join().unwrap();

        // Case 2: Concurrent filler holds `Contents::Loading`, then aborts back to `Cold`.
        uses.set(Contents::Loading);
        let seq_before = uses.fill_seq();
        let abort_uses = Arc::clone(&uses);
        let aborter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            abort_uses.set(Contents::Cold);
        });
        assert!(
            uses.wait_for_fill_settlement(seq_before),
            "waiter must wake and retry when Loading aborts to Cold"
        );
        assert!(uses.state() == Contents::Cold);
        aborter.join().unwrap();

        // Case 3: TOCTOU race — filler transitions `Loading -> Cold` AFTER `seq_before` was read
        // and BEFORE `wait_for_fill_settlement` runs. Must still return `true` (zero lost wakeup!).
        uses.set(Contents::Loading);
        let seq_before = uses.fill_seq();
        uses.set(Contents::Cold);
        assert!(
            uses.wait_for_fill_settlement(seq_before),
            "post-seq_before Loading->Cold transition must still trigger retry"
        );

        // Case 4: Genuine non-loading `Busy` (state stayed `Cold` with no transition) must return
        // `false` so callers never spin forever on escaped foreign storage.
        let steady_seq = uses.fill_seq();
        assert!(
            !uses.wait_for_fill_settlement(steady_seq),
            "steady Cold state with unchanged seq must not spin"
        );

        // Case 5: Quarantined/poisoned fill stuck in `Contents::Loading` must wake waiters via
        // `notify_poisoned()` instead of deadlocking forever.
        let poisoned_uses = Arc::new(Uses::new());
        poisoned_uses.set(Contents::Loading);
        let seq_before = poisoned_uses.fill_seq();
        let p_clone = Arc::clone(&poisoned_uses);
        let poisoner = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            p_clone.notify_poisoned();
        });
        assert!(
            poisoned_uses.wait_for_fill_settlement(seq_before),
            "poisoning must wake Loading waiters immediately so prepare_on surfaces Error::Poisoned"
        );
        poisoner.join().unwrap();
    }

    #[test]
    fn run_adaptive_steps_down_on_oom_caches_proven_level_and_unlocks_host_at_floor() {
        struct MockTileOp {
            site: &'static str,
            fit_threshold: u32,
            attempts: Vec<(u32, bool)>,
            calls: Arc<AtomicUsize>,
        }

        impl AdaptiveOp for MockTileOp {
            type Level = u32;
            type Output = u32;

            fn site_key(&self) -> String {
                self.site.to_owned()
            }

            fn max_level(&self) -> u32 {
                256
            }

            fn step_down(&self, current: u32) -> Option<u32> {
                if current <= 32 {
                    None
                } else {
                    Some(current / 2)
                }
            }

            fn execute(&mut self, level: u32, _scope: &mut WorkingScope<'_>) -> Result<u32> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                // Record whether host spillover was suppressed (`working::fallback() == true`).
                self.attempts.push((level, working::fallback()));
                if level > self.fit_threshold {
                    Err(Error::OutOfMemory {
                        requested_bytes: (level as usize) * MIB,
                    })
                } else {
                    Ok(level)
                }
            }
        }

        let dev = mock_device(32, 12 * GIB, None, 0, 0);
        let owner = dev.register_owner("test-vae").unwrap();
        let calls = Arc::new(AtomicUsize::new(0));

        // 1. First run: 256 (OOM, host suppressed) -> 128 (OOM, host suppressed) -> 64 (Ok, host suppressed).
        let mut op = MockTileOp {
            site: "vae_decode_4k",
            fit_threshold: 64,
            attempts: Vec::new(),
            calls: Arc::clone(&calls),
        };
        let chosen = run_adaptive(&owner, 0, &mut op).unwrap();
        assert_eq!(chosen, 64);
        assert_eq!(op.attempts, vec![(256, true), (128, true), (64, true)]);
        assert!(
            !working::fallback(),
            "fallback flag must be restored after run_adaptive"
        );

        // 2. Second run in same `room_epoch`: starts directly at cached level 64 (0 OOM retries!).
        op.attempts.clear();
        let chosen2 = owner.run_adaptive(0, &mut op).unwrap();
        assert_eq!(chosen2, 64);
        assert_eq!(op.attempts, vec![(64, true)]);

        // 3. After `room_shrank()` advances `room_epoch`, cache invalidates and steps down to the
        //    minimum atomic unit (32) where host spillover IS unlocked (`fallback() == false`).
        dev.room_shrank();
        op.fit_threshold = 32;
        op.attempts.clear();
        let chosen3 = owner.run_adaptive(0, &mut op).unwrap();
        assert_eq!(chosen3, 32);
        assert_eq!(
            op.attempts,
            vec![(256, true), (128, true), (64, true), (32, false)],
            "host spillover must be suppressed while stepping down and unlocked at minimum atomic unit"
        );
        assert!(!working::fallback());

        // 4. Unrecoverable OOM even at minimum atomic unit propagates cleanly.
        dev.room_shrank();
        op.fit_threshold = 0;
        op.attempts.clear();
        let err = owner.run_adaptive(0, &mut op).unwrap_err();
        assert!(matches!(err, Error::OutOfMemory { .. }));
        assert_eq!(op.attempts.last(), Some(&(32, false)));
        assert!(!working::fallback());

        // 5. Buggy non-decreasing `step_down` fails fast with `Error::Invalid` instead of looping.
        struct NonMonotonicOp;
        impl AdaptiveOp for NonMonotonicOp {
            type Level = u32;
            type Output = ();
            fn site_key(&self) -> String {
                "non_monotonic_op".to_owned()
            }
            fn max_level(&self) -> u32 {
                64
            }
            fn step_down(&self, current: u32) -> Option<u32> {
                Some(current) // Buggy: fails to strictly decrease
            }
            fn execute(&mut self, _level: u32, _scope: &mut WorkingScope<'_>) -> Result<()> {
                Err(Error::OutOfMemory {
                    requested_bytes: 64 * MIB,
                })
            }
        }
        let err = owner.run_adaptive(0, &mut NonMonotonicOp).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));
        assert!(!working::fallback());
    }

    #[test]
    fn pipeline_plan_phase_guard_raii_activates_seeds_phase_kind_and_deactivates_on_drop() {
        let dev = mock_device(33, 24 * GIB, None, 0, 0);
        let plan = dev
            .plan(vec![
                PhaseSpec {
                    name: "text_encode",
                    kind: PhaseKind::SinglePass,
                    regions: Vec::new(),
                },
                PhaseSpec {
                    name: "denoise",
                    kind: PhaseKind::Looping,
                    regions: Vec::new(),
                },
                PhaseSpec {
                    name: "vae_decode",
                    kind: PhaseKind::SinglePass,
                    regions: Vec::new(),
                },
            ])
            .unwrap();
        assert!(!plan.is_active());

        {
            let guard = plan.enter("text_encode").unwrap();
            assert!(plan.is_active());
            assert_eq!(guard.phase_name(), "text_encode");
            // Overlapping `enter()` on the same plan must be refused without deactivating `guard`.
            assert!(matches!(plan.enter("denoise"), Err(Error::PhaseOverlap)));
            assert!(plan.is_active());
            let state = dev.lock().unwrap();
            let active = state.plan_phase.as_ref().expect("active phase");
            assert!(
                !active.keeps(),
                "SinglePass must not keep working pages as looping"
            );
        }
        assert!(
            !plan.is_active(),
            "dropping PhaseGuard must deactivate plan"
        );

        {
            let guard = plan.enter("denoise").unwrap();
            assert!(plan.is_active());
            assert_eq!(guard.phase_name(), "denoise");
            let state = dev.lock().unwrap();
            let active = state.plan_phase.as_ref().expect("active phase");
            assert!(active.keeps(), "Looping must seed keeps() on pass 1");
        }
        assert!(!plan.is_active());

        // Unknown phase name is rejected cleanly.
        assert!(matches!(plan.enter("nonexistent"), Err(Error::Invalid(_))));
    }

    #[test]
    fn acquire_with_reclaim_escalates_non_evicting_then_blocking_before_oom() {
        use crate::cuda_vmm::acquire_with_reclaim;

        // 1. Fast path: succeeds on first try -> zero reclaim callbacks.
        let mut reclaim_calls = Vec::new();
        let val = acquire_with_reclaim(
            34,
            64 * MIB,
            |blocking| reclaim_calls.push(blocking),
            || Ok::<_, Error>(42usize),
        )
        .unwrap();
        assert_eq!(val, 42);
        assert!(reclaim_calls.is_empty());

        // 2. Non-OOM error propagates immediately without invoking reclaim.
        reclaim_calls.clear();
        let err = acquire_with_reclaim(
            34,
            64 * MIB,
            |blocking| reclaim_calls.push(blocking),
            || Err::<usize, _>(Error::Invalid("bad arg")),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Invalid("bad arg")));
        assert!(reclaim_calls.is_empty());

        // 3. OOM solved by non-evicting trim (`on_reclaim(false)`): never escalates to `true`.
        reclaim_calls.clear();
        let mut attempt = 0usize;
        let val = acquire_with_reclaim(
            34,
            64 * MIB,
            |blocking| reclaim_calls.push(blocking),
            || {
                attempt += 1;
                if attempt == 1 {
                    Err(Error::OutOfMemory {
                        requested_bytes: 64 * MIB,
                    })
                } else {
                    Ok(7usize)
                }
            },
        )
        .unwrap();
        assert_eq!(val, 7);
        assert_eq!(reclaim_calls, vec![false]);

        // 4. OOM requiring blocking scratch release (`on_reclaim(true)`) succeeds on try 3.
        reclaim_calls.clear();
        let mut attempt = 0usize;
        let val = acquire_with_reclaim(
            34,
            64 * MIB,
            |blocking| reclaim_calls.push(blocking),
            || {
                attempt += 1;
                if attempt <= 2 {
                    Err(Error::OutOfMemory {
                        requested_bytes: 64 * MIB,
                    })
                } else {
                    Ok(99usize)
                }
            },
        )
        .unwrap();
        assert_eq!(val, 99);
        assert_eq!(reclaim_calls, vec![false, true]);
    }
}
