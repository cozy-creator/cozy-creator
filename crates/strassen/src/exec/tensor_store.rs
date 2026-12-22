//! Runtime-owned device-resident tensor store (`DeviceTensorStore`) backing immutable
//! `Tensor<'r>` and mutable versioned `State<'r>` across separate [`CompiledPlan`] executions
//! with zero per-step host D2H/H2D round-trips (`cr-434` §6 & §7).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::exec::check::CheckReceipt;
use crate::exec::executor::ExecError;
use crate::exec::graph::{TensorDesc, ValId};
use crate::exec::planner::ResidencyMode;

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CuDevicePtr, DeviceBuf};
#[cfg(feature = "cuda")]
use crate::v1::engine::CudaEngineInner;

#[cfg(feature = "cuda")]
fn map_cuda_store_err(location: &str, requested_bytes: u64, err: crate::Error) -> ExecError {
    match err {
        crate::Error::OutOfMemory(msg) => ExecError::OutOfMemory {
            location: format!("{location}: {msg}"),
            requested_bytes,
            available_bytes: 0,
        },
        crate::Error::ForeignMemoryPressure {
            requested_bytes: req,
            available_driver_bytes,
            ..
        } => ExecError::OutOfMemory {
            location: location.to_owned(),
            requested_bytes: req as u64,
            available_bytes: available_driver_bytes as u64,
        },
        other => ExecError::Backend {
            context: location.to_owned(),
            detail: other.to_string(),
        },
    }
}

/// Opaque handle `(id, generation, desc, byte_len)` to a tensor owned by [`DeviceTensorStore`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceTensorId {
    id: u64,
    generation: u64,
    desc: TensorDesc,
    byte_len: u64,
}

impl DeviceTensorId {
    #[inline] pub fn id(&self) -> u64 { self.id }
    #[inline] pub fn generation(&self) -> u64 { self.generation }
    #[inline] pub fn desc(&self) -> &TensorDesc { &self.desc }
    #[inline] pub fn byte_len(&self) -> u64 { self.byte_len }
}

/// Graph input supplied to [`crate::exec::execute_plan_with_bindings`] or
/// [`crate::exec::LiveExecBackend::execute_plan_with_bindings`].
#[derive(Debug, Clone)]
pub enum ExecInput<'a> {
    /// Borrowed host bytes uploaded via H2D into the planned arena slice.
    Host(&'a [u8]),
    /// Backend-owned device tensor copied directly DtoD on `compute_stream` (zero host transfer;
    /// transparently restored if previously spilled).
    Device(DeviceTensorId),
}

impl<'a> From<&'a [u8]> for ExecInput<'a> {
    fn from(bytes: &'a [u8]) -> Self { Self::Host(bytes) }
}
impl<'a> From<&'a Vec<u8>> for ExecInput<'a> {
    fn from(bytes: &'a Vec<u8>) -> Self { Self::Host(bytes.as_slice()) }
}
impl From<DeviceTensorId> for ExecInput<'_> {
    fn from(handle: DeviceTensorId) -> Self { Self::Device(handle) }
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

/// Opaque identifier for a transactional versioned state slot inside [`DeviceTensorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StateSlotId(pub u64);

/// Committed snapshot of a versioned state slot (`cr-434` §6 & §7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        let end = axis_starts[a]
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

enum TensorBacking {
    #[cfg(feature = "cuda")]
    CudaDevice(DeviceBuf),
    CpuResident(Arc<Vec<u8>>),
    SpilledHost(Arc<Vec<u8>>),
}

impl TensorBacking {
    #[inline]
    fn is_spilled(&self) -> bool {
        matches!(self, Self::SpilledHost(_))
    }
}

struct TensorEntry {
    generation: u64,
    desc: TensorDesc,
    byte_len: u64,
    refcount: usize,
    backing: TensorBacking,
}

/// Runtime-owned store for device-resident immutable tensors, spill/restore, generation fencing
/// (`ExecError::ValueLost`), alias refcounting, and transactional `StateSlot` versioning.
pub struct DeviceTensorStore {
    generation: u64,
    next_tensor_id: u64,
    next_state_id: u64,
    entries: BTreeMap<u64, TensorEntry>,
    states: BTreeMap<StateSlotId, StateSlot>,
    resident_tensor_bytes: u64,
    spilled_tensor_bytes: u64,
}

impl Default for DeviceTensorStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceTensorStore {
    pub fn new() -> Self {
        Self {
            generation: 1,
            next_tensor_id: 1,
            next_state_id: 1,
            entries: BTreeMap::new(),
            states: BTreeMap::new(),
            resident_tensor_bytes: 0,
            spilled_tensor_bytes: 0,
        }
    }

    #[inline] pub fn generation(&self) -> u64 { self.generation }
    #[inline] pub fn live_tensor_count(&self) -> usize { self.entries.len() }
    #[inline] pub fn resident_tensor_bytes(&self) -> u64 { self.resident_tensor_bytes }
    #[inline] pub fn spilled_tensor_bytes(&self) -> u64 { self.spilled_tensor_bytes }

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
        let declared = desc.byte_len().map_err(|e| ExecError::InvalidTensorBinding {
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
        let handle = DeviceTensorId { id, generation: self.generation, desc: desc.clone(), byte_len: declared };
        self.entries.insert(
            id,
            TensorEntry { generation: self.generation, desc, byte_len: declared, refcount: 1, backing },
        );
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(declared);
        Ok(handle)
    }

    fn lookup_entry(&self, handle: &DeviceTensorId, ctx: &str) -> Result<&TensorEntry, ExecError> {
        if handle.generation != self.generation {
            return Err(self.value_lost(handle.id, handle.generation, format!("{ctx}: stale generation")));
        }
        let Some(entry) = self.entries.get(&handle.id) else {
            return Err(self.value_lost(handle.id, handle.generation, format!("{ctx}: backing released")));
        };
        if entry.generation != handle.generation {
            return Err(self.value_lost(handle.id, handle.generation, format!("{ctx}: generation mismatch")));
        }
        if entry.desc != handle.desc || entry.byte_len != handle.byte_len {
            return Err(ExecError::InvalidTensorBinding {
                context: ctx.to_owned(),
                detail: format!("handle {:?} ({} B) != entry {:?} ({} B)", handle.desc, handle.byte_len, entry.desc, entry.byte_len),
            });
        }
        Ok(entry)
    }

    /// Validate that `handle` is live, current-generation, and matches `expected_desc` / `expected_bytes`.
    pub fn validate_handle(
        &self,
        handle: &DeviceTensorId,
        expected_desc: Option<&TensorDesc>,
        expected_bytes: Option<u64>,
        context: &str,
    ) -> Result<(), ExecError> {
        let entry = self.lookup_entry(handle, context)?;
        if let Some(desc) = expected_desc && entry.desc != *desc {
            return Err(ExecError::InvalidTensorBinding {
                context: context.to_owned(),
                detail: format!("expected descriptor {:?}, got {:?}", desc, entry.desc),
            });
        }
        if let Some(exp) = expected_bytes && entry.byte_len != exp {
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

    pub fn is_spilled(&self, handle: &DeviceTensorId) -> Result<bool, ExecError> {
        Ok(self.lookup_entry(handle, "is_spilled")?.backing.is_spilled())
    }

    pub fn insert_cpu_resident(&mut self, desc: TensorDesc, bytes: Vec<u8>) -> Result<DeviceTensorId, ExecError> {
        let len = bytes.len() as u64;
        self.insert_resident(desc, len, TensorBacking::CpuResident(Arc::new(bytes)), "insert_cpu_resident")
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
        self.insert_resident(desc, byte_len, TensorBacking::CudaDevice(buf), "insert_cuda_device")
    }

    /// Borrow resident CPU bytes, transparently restoring from `SpilledHost`. Returns `(bytes, restored_h2d_bytes)`.
    pub fn read_cpu_or_restore(
        &mut self,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
    ) -> Result<(Arc<Vec<u8>>, u64), ExecError> {
        let exp = expected_desc.byte_len().map_err(|e| ExecError::InvalidTensorBinding {
            context: "read_cpu_or_restore".to_owned(),
            detail: e.to_string(),
        })?;
        self.validate_handle(handle, Some(expected_desc), Some(exp), "read_cpu_or_restore")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::CpuResident(arc) => Ok((Arc::clone(arc), 0)),
            TensorBacking::SpilledHost(arc) => {
                let bytes = Arc::clone(arc);
                entry.backing = TensorBacking::CpuResident(Arc::clone(&bytes));
                self.spilled_tensor_bytes = self.spilled_tensor_bytes.saturating_sub(entry.byte_len);
                self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(entry.byte_len);
                Ok((bytes, entry.byte_len))
            }
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => Err(ExecError::Backend {
                context: "read_cpu_or_restore".to_owned(),
                detail: "CUDA device tensor cannot be consumed on CPU path".to_owned(),
            }),
        }
    }

    /// Copy `handle` DtoD on `compute_stream` into `dst_ptr`, transparently restoring from spill
    /// if needed. Returns `(restored_h2d_bytes, dtod_bytes)`.
    #[cfg(feature = "cuda")]
    pub(crate) fn copy_to_cuda_arena(
        &mut self,
        cuda: &CudaEngineInner,
        handle: &DeviceTensorId,
        expected_desc: &TensorDesc,
        dst_ptr: CuDevicePtr,
        expected_len: usize,
    ) -> Result<(u64, u64), ExecError> {
        self.validate_handle(handle, Some(expected_desc), Some(expected_len as u64), "copy_to_cuda_arena")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        let mut restored_h2d = 0u64;
        let need_upload = match &entry.backing {
            TensorBacking::CudaDevice(_) => None,
            TensorBacking::SpilledHost(arc) => Some((Arc::clone(arc), true)),
            TensorBacking::CpuResident(arc) => Some((Arc::clone(arc), false)),
        };
        if let Some((host, was_spilled)) = need_upload {
            let alloc_len = if expected_len == 0 { 0 } else { expected_len.max(256) };
            let buf = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), alloc_len, cuda.compute_stream())
                .map_err(|e| map_cuda_store_err("restore_device_tensor", alloc_len as u64, e))?;
            if !host.is_empty() {
                buf.upload_sync(&host, cuda.compute_stream())
                    .map_err(|e| map_cuda_store_err("restore_device_tensor_h2d", host.len() as u64, e))?;
            }
            entry.backing = TensorBacking::CudaDevice(buf);
            if was_spilled {
                self.spilled_tensor_bytes = self.spilled_tensor_bytes.saturating_sub(entry.byte_len);
                self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_add(entry.byte_len);
            }
            restored_h2d = entry.byte_len;
        }
        let TensorBacking::CudaDevice(ref buf) = entry.backing else { unreachable!() };
        cuda.dtod_async(dst_ptr, buf.ptr(), expected_len)
            .map_err(|e| map_cuda_store_err("copy_device_input_dtod", expected_len as u64, e))?;
        Ok((restored_h2d, expected_len as u64))
    }

    pub fn spill_cpu(&mut self, handle: &DeviceTensorId) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "spill_tensor")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        match &entry.backing {
            TensorBacking::SpilledHost(_) => Ok(0),
            TensorBacking::CpuResident(arc) => {
                entry.backing = TensorBacking::SpilledHost(Arc::clone(arc));
                self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(entry.byte_len);
                self.spilled_tensor_bytes = self.spilled_tensor_bytes.saturating_add(entry.byte_len);
                Ok(entry.byte_len)
            }
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => Err(ExecError::Backend {
                context: "spill_cpu".to_owned(),
                detail: "CUDA device tensor requires spill_cuda".to_owned(),
            }),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn spill_cuda(&mut self, cuda: &CudaEngineInner, handle: &DeviceTensorId) -> Result<u64, ExecError> {
        self.validate_handle(handle, None, None, "spill_tensor")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        let host = match &entry.backing {
            TensorBacking::SpilledHost(_) => return Ok(0),
            TensorBacking::CpuResident(arc) => Arc::clone(arc),
            TensorBacking::CudaDevice(buf) => {
                let len = usize::try_from(entry.byte_len).map_err(|_| ExecError::Backend {
                    context: "spill_cuda".to_owned(),
                    detail: "tensor length exceeds usize".to_owned(),
                })?;
                let mut dst = vec![0u8; len];
                if !dst.is_empty() {
                    buf.download_sync(&mut dst, cuda.compute_stream())
                        .map_err(|e| map_cuda_store_err("spill_cuda_dtoh", entry.byte_len, e))?;
                }
                Arc::new(dst)
            }
        };
        entry.backing = TensorBacking::SpilledHost(host);
        self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(entry.byte_len);
        self.spilled_tensor_bytes = self.spilled_tensor_bytes.saturating_add(entry.byte_len);
        Ok(entry.byte_len)
    }

    pub fn readback_cpu(&self, handle: &DeviceTensorId) -> Result<(Vec<u8>, bool), ExecError> {
        let entry = self.lookup_entry(handle, "readback_tensor")?;
        match &entry.backing {
            TensorBacking::CpuResident(arc) => Ok((arc.as_ref().clone(), true)),
            TensorBacking::SpilledHost(arc) => Ok((arc.as_ref().clone(), false)),
            #[cfg(feature = "cuda")]
            TensorBacking::CudaDevice(_) => Err(ExecError::Backend {
                context: "readback_cpu".to_owned(),
                detail: "CUDA device tensor requires readback_cuda".to_owned(),
            }),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn readback_cuda(&self, cuda: &CudaEngineInner, handle: &DeviceTensorId) -> Result<(Vec<u8>, bool), ExecError> {
        let entry = self.lookup_entry(handle, "readback_tensor")?;
        match &entry.backing {
            TensorBacking::CudaDevice(buf) => {
                let len = usize::try_from(entry.byte_len).map_err(|_| ExecError::Backend {
                    context: "readback_cuda".to_owned(),
                    detail: "tensor length exceeds usize".to_owned(),
                })?;
                let mut out = vec![0u8; len];
                if !out.is_empty() {
                    buf.download_sync(&mut out, cuda.compute_stream())
                        .map_err(|e| map_cuda_store_err("readback_cuda_dtoh", entry.byte_len, e))?;
                }
                Ok((out, true))
            }
            TensorBacking::CpuResident(arc) => Ok((arc.as_ref().clone(), true)),
            TensorBacking::SpilledHost(arc) => Ok((arc.as_ref().clone(), false)),
        }
    }

    pub fn retain_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.validate_handle(handle, None, None, "retain_tensor")?;
        let entry = self.entries.get_mut(&handle.id).expect("validated");
        entry.refcount = entry.refcount.checked_add(1).ok_or_else(|| ExecError::Backend {
            context: "retain_tensor".to_owned(),
            detail: "refcount overflow".to_owned(),
        })?;
        Ok(entry.refcount)
    }

    pub fn release_tensor(&mut self, handle: &DeviceTensorId) -> Result<usize, ExecError> {
        self.validate_handle(handle, None, None, "release_tensor")?;
        let remaining = {
            let entry = self.entries.get_mut(&handle.id).expect("validated");
            entry.refcount = entry.refcount.saturating_sub(1);
            entry.refcount
        };
        if remaining == 0 && let Some(removed) = self.entries.remove(&handle.id) {
            if removed.backing.is_spilled() {
                self.spilled_tensor_bytes = self.spilled_tensor_bytes.saturating_sub(removed.byte_len);
            } else {
                self.resident_tensor_bytes = self.resident_tensor_bytes.saturating_sub(removed.byte_len);
            }
        }
        Ok(remaining)
    }

    pub fn invalidate_generation(&mut self) -> u64 {
        self.generation = self.generation.saturating_add(1);
        self.entries.clear();
        self.states.clear();
        self.resident_tensor_bytes = 0;
        self.spilled_tensor_bytes = 0;
        self.generation
    }

    pub fn create_state(&mut self, initial: DeviceTensorId) -> Result<StateSlotId, ExecError> {
        self.validate_handle(&initial, None, None, "create_state")?;
        let slot_id = StateSlotId(self.next_state_id);
        self.next_state_id = self.next_state_id.saturating_add(1);
        self.states.insert(slot_id, StateSlot { current: initial, version: 0 });
        Ok(slot_id)
    }

    pub fn state_slot(&self, slot_id: StateSlotId) -> Result<StateSlot, ExecError> {
        let Some(slot) = self.states.get(&slot_id) else {
            return Err(self.value_lost(slot_id.0, 0, "state slot does not exist or was invalidated".to_owned()));
        };
        self.validate_handle(&slot.current, None, None, "state_slot")?;
        Ok(slot.clone())
    }

    pub fn commit_state(&mut self, slot_id: StateSlotId, next: DeviceTensorId) -> Result<StateSlot, ExecError> {
        let prior = self.state_slot(slot_id)?;
        self.validate_handle(&next, Some(&prior.current.desc), Some(prior.current.byte_len), "commit_state")?;
        let (old, updated) = {
            let slot = self.states.get_mut(&slot_id).expect("validated");
            let old = std::mem::replace(&mut slot.current, next);
            slot.version = slot.version.saturating_add(1);
            (old, slot.clone())
        };
        if old.id != updated.current.id || self.refcount(&old).unwrap_or(0) > 1 {
            let _ = self.release_tensor(&old);
        }
        Ok(updated)
    }

    /// Atomically validate and publish a coupled group of state slots against their expected
    /// versions plus an optional co-published output tensor (`cr-444` Spec #3, `API-REVISION` A5).
    ///
    /// Every slot lookup, duplicate check, expected-version check, descriptor/byte-length check,
    /// and optional output validation runs BEFORE any slot is mutated or any prior handle is
    /// released. If any check fails, ZERO slots advance and ZERO handles are released.
    pub fn commit_state_group(
        &mut self,
        updates: &[(StateSlotId, u64, DeviceTensorId)],
        optional_output: Option<DeviceTensorId>,
    ) -> Result<Vec<StateSlot>, ExecError> {
        // Phase 1: pure read-only prevalidation (fallible, zero mutation).
        for (i, &(slot_id, expected_version, ref next)) in updates.iter().enumerate() {
            if updates[..i].iter().any(|&(prev_id, _, _)| prev_id == slot_id) {
                return Err(ExecError::InvalidTensorBinding {
                    context: "commit_state_group".to_owned(),
                    detail: format!("duplicate state slot {} in coupled commit", slot_id.0),
                });
            }
            let prior = self.state_slot(slot_id)?;
            if prior.version != expected_version {
                return Err(ExecError::InvalidTensorBinding {
                    context: "commit_state_group".to_owned(),
                    detail: format!(
                        "stale state version {expected_version} != current {} for slot {}",
                        prior.version, slot_id.0
                    ),
                });
            }
            self.validate_handle(
                next,
                Some(&prior.current.desc),
                Some(prior.current.byte_len),
                "commit_state_group",
            )?;
        }
        if let Some(ref out_dev) = optional_output {
            self.validate_handle(out_dev, None, None, "commit_state_group_output")?;
        }

        // Phase 2: infallible atomic publication across the entire coupled group.
        let mut olds = Vec::with_capacity(updates.len());
        let mut committed = Vec::with_capacity(updates.len());
        for &(slot_id, _, ref next) in updates {
            let slot = self.states.get_mut(&slot_id).expect("validated in phase 1");
            let old = std::mem::replace(&mut slot.current, next.clone());
            slot.version = slot.version.saturating_add(1);
            olds.push((old, slot.current.id));
            committed.push(slot.clone());
        }
        for (old, new_id) in olds {
            if old.id != new_id || self.refcount(&old).unwrap_or(0) > 1 {
                let _ = self.release_tensor(&old);
            }
        }
        Ok(committed)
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
        let prior = self.state_slot(slot_id)?;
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
        let (update_bytes, _) = self.read_cpu_or_restore(update, &update.desc)?;
        let (base_bytes_arc, _) = self.read_cpu_or_restore(&prior.current, &prior.current.desc)?;
        drop(base_bytes_arc);

        let entry = self.entries.get_mut(&prior.current.id).expect("validated");
        let TensorBacking::CpuResident(ref mut arc) = entry.backing else {
            return Ok(None);
        };
        let Some(base_mut) = Arc::get_mut(arc) else {
            return Ok(None);
        };
        let total_undo: usize = runs.iter().map(|&(_, _, len)| len).sum();
        let mut saved = vec![0u8; total_undo];
        let mut cursor = 0usize;
        for &(dst_off, src_off, len) in &runs {
            saved[cursor..cursor + len].copy_from_slice(&base_mut[dst_off..dst_off + len]);
            base_mut[dst_off..dst_off + len]
                .copy_from_slice(&update_bytes[src_off..src_off + len]);
            cursor += len;
        }
        Ok(Some(SliceUndoRegion {
            slot_id,
            target: prior.current,
            runs,
            saved_cpu: Some(saved),
            #[cfg(feature = "cuda")]
            saved_cuda: None,
        }))
    }

    /// Restore a CPU [`SliceUndoRegion`] after an aborted state group commit.
    pub fn restore_undo_region_cpu(&mut self, undo: SliceUndoRegion) -> Result<(), ExecError> {
        let Some(saved) = undo.saved_cpu else {
            return Ok(());
        };
        self.validate_handle(&undo.target, None, None, "restore_undo_region_cpu")?;
        let entry = self.entries.get_mut(&undo.target.id).expect("validated");
        let TensorBacking::CpuResident(ref mut arc) = entry.backing else {
            return Err(ExecError::Backend {
                context: "restore_undo_region_cpu".to_owned(),
                detail: "target backing is no longer CpuResident".to_owned(),
            });
        };
        let base_mut = Arc::make_mut(arc);
        let mut cursor = 0usize;
        for &(dst_off, _, len) in &undo.runs {
            base_mut[dst_off..dst_off + len].copy_from_slice(&saved[cursor..cursor + len]);
            cursor += len;
        }
        Ok(())
    }

    /// CUDA counterpart of [`Self::in_place_write_slice_cpu`]: allocates undo scratch sized ONLY
    /// to `update.byte_len()`, saves the overwritten region, and copies `update` directly into
    /// the resident device buffer.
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
        let prior = self.state_slot(slot_id)?;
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
        let (base_ptr, upd_ptr) = {
            let base_entry = self.lookup_entry(&prior.current, "in_place_write_slice_cuda")?;
            let upd_entry = self.lookup_entry(update, "in_place_write_slice_cuda")?;
            match (&base_entry.backing, &upd_entry.backing) {
                (TensorBacking::CudaDevice(b), TensorBacking::CudaDevice(u)) => (b.ptr(), u.ptr()),
                _ => return Ok(None),
            }
        };
        let total_undo: usize = runs.iter().map(|&(_, _, len)| len).sum();
        let alloc_len = if total_undo == 0 {
            0
        } else {
            total_undo.max(256)
        };
        let undo_buf = DeviceBuf::alloc_on_stream(
            cuda.driver_arc(),
            cuda.device(),
            alloc_len,
            cuda.compute_stream(),
        )
        .map_err(|e| map_cuda_store_err("in_place_write_slice_undo_alloc", alloc_len as u64, e))?;
        let mut cursor = 0u64;
        for &(dst_off, src_off, len) in &runs {
            cuda.dtod_async(undo_buf.ptr() + cursor, base_ptr + dst_off as u64, len)
                .map_err(|e| map_cuda_store_err("in_place_write_slice_save_undo", len as u64, e))?;
            cuda.dtod_async(base_ptr + dst_off as u64, upd_ptr + src_off as u64, len)
                .map_err(|e| map_cuda_store_err("in_place_write_slice_apply", len as u64, e))?;
            cursor += len as u64;
        }
        Ok(Some(SliceUndoRegion {
            slot_id,
            target: prior.current,
            runs,
            saved_cpu: None,
            saved_cuda: Some(undo_buf),
        }))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn restore_undo_region_cuda(
        &mut self,
        cuda: &CudaEngineInner,
        undo: SliceUndoRegion,
    ) -> Result<(), ExecError> {
        let Some(undo_buf) = undo.saved_cuda else {
            return self.restore_undo_region_cpu(undo);
        };
        let entry = self.lookup_entry(&undo.target, "restore_undo_region_cuda")?;
        let TensorBacking::CudaDevice(ref base_buf) = entry.backing else {
            return Err(ExecError::Backend {
                context: "restore_undo_region_cuda".to_owned(),
                detail: "target backing is no longer CudaDevice".to_owned(),
            });
        };
        let base_ptr = base_buf.ptr();
        let mut cursor = 0u64;
        for &(dst_off, _, len) in &undo.runs {
            cuda.dtod_async(base_ptr + dst_off as u64, undo_buf.ptr() + cursor, len)
                .map_err(|e| map_cuda_store_err("restore_undo_region_cuda", len as u64, e))?;
            cursor += len as u64;
        }
        Ok(())
    }

    pub fn abort_state(&mut self, slot_id: StateSlotId, tentative_outputs: &[DeviceTensorId]) -> Result<StateSlot, ExecError> {
        let prior = self.state_slot(slot_id)?;
        for tentative in tentative_outputs {
            if tentative.id == prior.current.id && self.refcount(tentative).unwrap_or(0) <= 1 {
                continue;
            }
            let _ = self.release_tensor(tentative);
        }
        self.state_slot(slot_id)
    }

    pub fn drop_state(&mut self, slot_id: StateSlotId) -> Result<(), ExecError> {
        let Some(slot) = self.states.remove(&slot_id) else {
            return Err(self.value_lost(slot_id.0, 0, "state slot does not exist or was invalidated".to_owned()));
        };
        let _ = self.release_tensor(&slot.current);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SmArch;
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::graph::{DType, ElementwiseOp, GraphBuilder, OpKind, PrecisionReq};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};
    use crate::v1::engine::Engine;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn device_residency_alias_refcount_spill_restore_transactional_state_and_value_lost() {
        let desc = TensorDesc::contiguous([1, 4], DType::F32);
        let mut gb = GraphBuilder::new();
        let (x_id, ref_id) = (gb.input("x", desc.clone()), gb.input("ref_kv", desc.clone()));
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
        .plans
        .remove(0);

        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let ref_kv = backend.import_tensor(desc.clone(), &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        let init_lat = backend.import_tensor(desc.clone(), &f32_bytes(&[10.0, 20.0, 30.0, 40.0])).unwrap();
        let state_id = backend.create_state(init_lat).unwrap();
        let dev_out = BTreeMap::from([(y_id, ExecOutputBinding::Device)]);

        for step in 0..2 {
            let cur = backend.state_slot(state_id).unwrap().current;
            let ins = BTreeMap::from([(x_id, ExecInput::Device(cur)), (ref_id, ExecInput::Device(ref_kv.clone()))]);
            let out = backend.execute_plan_with_bindings(&graph, &plan, &ins, &dev_out).unwrap();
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
            assert_eq!((backend.tensor_store().refcount(h0).unwrap(), backend.stats().resident_tensor_bytes), (2, 48));
            assert_eq!(backend.release_tensor(h1).unwrap(), 1);
            let committed = backend.commit_state(state_id, h0.clone()).unwrap();
            assert_eq!((committed.version, backend.stats().resident_tensor_bytes), ((step + 1) as u64, 32));
        }

        // Spill ref_kv -> transparent restore on next step -> abort tentative outputs keeps v2.
        assert_eq!(backend.spill_tensor(&ref_kv).unwrap(), 16);
        assert_eq!((backend.stats().spilled_tensor_bytes, backend.tensor_store().is_spilled(&ref_kv).unwrap()), (16, true));
        let cur = backend.state_slot(state_id).unwrap().current;
        let out3 = backend
            .execute_plan_with_bindings(
                &graph,
                &plan,
                &BTreeMap::from([(x_id, ExecInput::Device(cur)), (ref_id, ExecInput::Device(ref_kv.clone()))]),
                &dev_out,
            )
            .unwrap();
        assert_eq!((backend.stats().host_to_device_input_bytes_last_run, backend.stats().spilled_tensor_bytes), (16, 0));
        let (BoundOutputValue::Device(t0), BoundOutputValue::Device(t1)) =
            (&out3.ordered_outputs[0], &out3.ordered_outputs[1])
        else {
            panic!("expected Device");
        };
        let kept = backend.abort_state(state_id, &[t0.clone(), t1.clone()]).unwrap();
        assert_eq!(kept.version, 2);
        assert!(matches!(backend.readback_tensor(t0), Err(ExecError::ValueLost { .. })));
        assert_eq!(backend.readback_tensor(&kept.current).unwrap(), f32_bytes(&[12.0, 24.0, 36.0, 48.0]));

        // Generation fence rejects stale handles before prepare().
        assert_eq!(backend.invalidate_tensor_generation(), 2);
        let err = backend
            .execute_plan_with_bindings(
                &graph,
                &plan,
                &BTreeMap::from([(x_id, ExecInput::Device(kept.current)), (ref_id, ExecInput::Device(ref_kv))]),
                &dev_out,
            )
            .expect_err("stale generation must return ValueLost");
        assert!(matches!(err, ExecError::ValueLost { handle_generation: 1, live_generation: 2, .. }));
    }
}
