use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use cozytensors::sha256::Sha256;

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::Ops;
use crate::author::sampler::ResolvedDynamicInput;
use crate::author::session::ReusableResultKey;
use crate::exec::graph::{DType, Layout, OpGraph, OpKind, TensorDesc, ValId};
use crate::exec::tensor_store::SliceUndoRegion;

use super::bindings::__bindings_private::{BindContext, BoundInput};
use super::request::collect_ordered_dynamic_inputs;
use super::{Bindings, Brand, HandleRecord, Request, StateBindings};

struct TensorDropGuard {
    handle_id: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
}

impl Drop for TensorDropGuard {
    fn drop(&mut self) {
        if let Ok(mut q) = self.drop_queue.lock() {
            q.push(self.handle_id);
        }
    }
}

/// Immutable, request-branded logical tensor handle surviving across forwards (`cr-434` §6).
///
/// Cheap `Clone` (increments handle interest count), invariant in `'r`, exposes NO device
/// pointers, raw bytes, internal handle IDs, or serialization (`review-5400-author.md` S12).
/// Dropping the final clone enqueues immediate device reclamation on the owning host
/// (`cr-444` Standards #2).
#[derive(Clone)]
pub struct Tensor<'r> {
    request_id: u64,
    request_nonce: u64,
    handle_id: u64,
    backing_id: u64,
    lineage_digest: Option<[u8; 32]>,
    desc: TensorDesc,
    drop_guard: Arc<TensorDropGuard>,
    _brand: Brand<'r>,
}

impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("request_id", &self.request_id)
            .field("handle_id", &self.handle_id)
            .field("backing_id", &self.backing_id)
            .field("desc", &self.desc)
            .finish()
    }
}

impl<'r> Tensor<'r> {
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.desc.shape
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        self.desc.dtype
    }
    #[inline]
    pub fn layout(&self) -> Layout {
        self.desc.layout
    }
    #[inline]
    pub(crate) fn from_handle_record(
        (handle_id, backing_id, desc): HandleRecord,
        request_id: u64,
        request_nonce: u64,
        drop_queue: Arc<Mutex<Vec<u64>>>,
        lineage_digest: Option<[u8; 32]>,
    ) -> Self {
        Self {
            request_id,
            request_nonce,
            handle_id,
            backing_id,
            lineage_digest,
            desc,
            drop_guard: Arc::new(TensorDropGuard {
                handle_id,
                drop_queue,
            }),
            _brand: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn request_id(&self) -> u64 {
        self.request_id
    }

    #[inline]
    pub(crate) fn request_nonce(&self) -> u64 {
        self.request_nonce
    }

    #[inline]
    pub(crate) fn handle_id(&self) -> u64 {
        self.handle_id
    }
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn backing_id(&self) -> u64 {
        self.backing_id
    }
    #[inline]
    pub(crate) fn lineage_digest(&self) -> Option<[u8; 32]> {
        self.lineage_digest
    }
    #[inline]
    pub(crate) fn interest_count(&self) -> usize {
        Arc::strong_count(&self.drop_guard)
    }
}

pub(crate) fn lineage_for_host_tensor(tag: &str, t: &HostTensor, extra: Option<&[u8]>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.host/1:");
    h.update(tag.as_bytes());
    h.update(&[0u8]);
    let desc = t.desc();
    h.update(&(desc.shape.len() as u64).to_le_bytes());
    for &d in &desc.shape {
        h.update(&(d as u64).to_le_bytes());
    }
    h.update(desc.dtype.as_str().as_bytes());
    h.update(&[desc.layout as u8]);
    if let Some(ex) = extra {
        h.update(&(ex.len() as u64).to_le_bytes());
        h.update(ex);
    } else {
        h.update(&0u64.to_le_bytes());
    }
    h.update(&(t.bytes().len() as u64).to_le_bytes());
    h.update(t.bytes());
    h.finish()
}

pub(super) fn lineage_for_scalar_f32(v: f32) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.f32/1:");
    h.update(&v.to_bits().to_le_bytes());
    h.finish()
}

pub(super) fn lineage_for_scalar_i64(v: i64) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.i64/1:");
    h.update(&v.to_le_bytes());
    h.finish()
}

pub(super) fn lineage_for_tokens_i32(ids: &[i32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.tokens_i32/1:");
    h.update(&(ids.len() as u64).to_le_bytes());
    for &id in ids {
        h.update(&id.to_le_bytes());
    }
    h.finish()
}

pub(crate) fn lineage_for_llm_encoded(
    cond_digest: &[u8; 32],
    graph_fp: [u64; 4],
    weight_ctx: (u64, u64, [u8; 32]),
    output_tag: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.llm_encoded/1:");
    h.update(cond_digest);
    for w in &graph_fp {
        h.update(&w.to_le_bytes());
    }
    h.update(&weight_ctx.0.to_le_bytes());
    h.update(&weight_ctx.1.to_le_bytes());
    h.update(&weight_ctx.2);
    h.update(output_tag.as_bytes());
    h.finish()
}

pub(super) fn lineage_for_compute_output(key: &ReusableResultKey, output_idx: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.compute/1:");
    for word in &key.graph_fingerprint.0 {
        h.update(&word.to_le_bytes());
    }
    h.update(&key.weight_source_id.to_le_bytes());
    h.update(&key.weight_revision.to_le_bytes());
    h.update(&key.adapter_digest);
    h.update(&(key.input_lineage_digests.len() as u64).to_le_bytes());
    for d in &key.input_lineage_digests {
        h.update(d);
    }
    h.update(&(output_idx as u64).to_le_bytes());
    h.finish()
}

pub(super) fn lineage_for_zeros(desc: &TensorDesc) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.lineage.zeros/1:");
    h.update(&(desc.shape.len() as u64).to_le_bytes());
    for &d in &desc.shape {
        h.update(&(d as u64).to_le_bytes());
    }
    h.update(desc.dtype.as_str().as_bytes());
    h.update(&[desc.layout as u8]);
    h.finish()
}

struct StateDropGuard {
    slot_ids: Vec<u64>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
}

impl Drop for StateDropGuard {
    fn drop(&mut self) {
        if let Ok(mut q) = self.state_drop_queue.lock() {
            q.extend_from_slice(&self.slot_ids);
        }
    }
}

/// Exclusive mutable versioned state handle owned by one writer (`&mut State<'r, S>`) (`cr-434` §6).
///
/// Defaults to a single [`Tensor<'r>`] and supports owned tuples/collections/records for atomic
/// coupled transitions (e.g. `(video, audio)`). Intentionally NOT `Clone` and NOT `Copy`.
pub struct State<'r, S = Tensor<'r>> {
    request_id: u64,
    request_nonce: u64,
    slot_ids: Vec<u64>,
    version: u64,
    current: S,
    drop_guard: Option<StateDropGuard>,
    _brand: Brand<'r>,
}

impl<S: std::fmt::Debug> std::fmt::Debug for State<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State")
            .field("request_id", &self.request_id)
            .field("slot_ids", &self.slot_ids)
            .field("version", &self.version)
            .field("current", &self.current)
            .finish()
    }
}

impl<'r, S> State<'r, S> {
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Relinquish exclusive writer access, retire the writer state slot(s), and return the latest
    /// committed handles with zero copy.
    #[inline]
    pub fn finish(mut self) -> S {
        // Retire the writer slot(s) while transferring the live `Tensor<'r>` interest to the caller.
        let _ = self.drop_guard.take();
        self.current
    }
}

impl<'r, S: Clone> State<'r, S> {
    /// Take an explicit immutable snapshot of the current committed state handles with zero copy.
    ///
    /// The snapshot remains valid across subsequent [`Request::advance`] calls and releases its
    /// device backing as soon as all snapshot clones drop.
    #[inline]
    pub fn snapshot(&self) -> S {
        self.current.clone()
    }
}

impl<'r> State<'r, Tensor<'r>> {
    #[inline]
    pub fn desc(&self) -> &TensorDesc {
        self.current.desc()
    }
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.current.shape()
    }
    #[inline]
    pub fn dtype(&self) -> DType {
        self.current.dtype()
    }
    #[inline]
    pub fn layout(&self) -> Layout {
        self.current.layout()
    }
}


impl<'r> Request<'r> {

    /// Initialize an exclusive transactional versioned [`State<'r, S>`] backed directly by
    /// `DeviceTensorStore` (`cr-434` §6 & §7, `API-REVISION` A5).
    ///
    /// Accepts ONLY owned [`StateBindings<'r>`] containers (borrowed `&T` is rejected at compile
    /// time AND validated at runtime before creating any state slot!).
    pub async fn state<S: StateBindings<'r>>(&mut self, initial: S) -> AuthorResult<State<'r, S>> {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: "State".into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        let tensors = self.collect_owned_tensors("Request::state", &initial)?;
        let mut slot_ids = Vec::with_capacity(tensors.len());
        for t in &tensors {
            let state_res = self.host.borrow_mut().create_state(t.handle_id);
            match state_res {
                Ok((slot_id, _version, _desc)) => slot_ids.push(slot_id),
                Err(err) => {
                    let mut h = self.host.borrow_mut();
                    for sid in slot_ids {
                        h.drop_state(sid);
                    }
                    return Err(err);
                }
            }
        }
        let guard = StateDropGuard {
            slot_ids: slot_ids.clone(),
            state_drop_queue: Arc::clone(&self.state_drop_queue),
        };
        Ok(State {
            request_id: self.request_id,
            request_nonce: self.request_nonce,
            slot_ids,
            version: 0,
            current: initial,
            drop_guard: Some(guard),
            _brand: PhantomData,
        })
    }

    /// Detect direct top-level `OpKind::WriteSlice` state transitions on unaliased state slots so
    /// ring-buffer / KV-cache updates run IN PLACE with an undo backup sized ONLY to `update`
    /// (`API-REVISION` A5 / P13).
    fn try_in_place_write_slice_advance<S: StateBindings<'r>>(
        &mut self,
        state: &mut State<'r, S>,
        state_tensors: &[Tensor<'r>],
        old_handles: &[u64],
        bound_inputs: &[BoundInput<'r>],
        in_handles: &[u64],
        graph: &OpGraph,
    ) -> AuthorResult<Option<()>> {
        let state_count = state_tensors.len();
        if state_count == 0
            || graph.nodes.len() != state_count
            || graph.outputs.len() != state_count
        {
            return Ok(None);
        }
        // Only apply in-place when EVERY state tensor is uniquely owned by `state.current`
        // (strong_count == 2: one in `state.current`, one clone in `state_tensors`). If ANY
        // external snapshot/clone exists (`strong_count > 2`), fall back to copy-on-write!
        if state_tensors.iter().any(|t| t.interest_count() > 2) {
            return Ok(None);
        }
        // A7: Never mutate in place if two state slots alias the same backing OR if ANY
        // bound input tensor aliases a state slot's backing.
        let state_backing_ids: BTreeSet<u64> =
            state_tensors.iter().map(|t| t.backing_id()).collect();
        if state_backing_ids.len() != state_count {
            return Ok(None);
        }
        if bound_inputs.iter().any(|b| match b {
            BoundInput::Tensor(t) => state_backing_ids.contains(&t.backing_id()),
            BoundInput::ScalarF32(_) | BoundInput::ScalarI64(_) | BoundInput::TokensI32(_) => false,
        }) {
            return Ok(None);
        }

        // Map graph input ValIds to their position in `in_handles`.
        let mut val_to_in_idx = HashMap::with_capacity(graph.inputs.len());
        for (pos, &vid) in graph.inputs.iter().enumerate() {
            val_to_in_idx.insert(vid, pos);
        }

        struct DirectWritePlan {
            slot_idx: usize,
            update_handle: u64,
            axis_starts: Vec<usize>,
        }

        let mut plans = Vec::with_capacity(state_count);
        for i in 0..state_count {
            let out_val = graph.outputs[i];
            let Some(node) = graph
                .nodes
                .iter()
                .find(|n| n.outputs.first() == Some(&out_val))
            else {
                return Ok(None);
            };
            let OpKind::WriteSlice { axes, const_starts } = &node.op else {
                return Ok(None);
            };
            // Must write directly into state slot `i` (`graph.inputs[i]`).
            if node.inputs.first() != Some(&graph.inputs[i]) {
                return Ok(None);
            }
            let Some(&upd_in_pos) = node.inputs.get(1).and_then(|v| val_to_in_idx.get(v)) else {
                return Ok(None);
            };
            // A7: Coupled state-to-state write hazard! If ANY write_slice's update operand is
            // ALSO one of the state handles being mutated in this `advance` group (e.g.
            // `(write_slice(last, 0, new), write_slice(ring, i, last))`), decline in-place so
            // COW reads the pre-advance state identically regardless of slot order or snapshots.
            if upd_in_pos < state_count || old_handles.contains(&in_handles[upd_in_pos]) {
                return Ok(None);
            }
            let mut axis_starts = vec![0usize; state_tensors[i].shape().len()];
            let mut bound_cursor = 2usize;
            for (&ax, &st) in axes.iter().zip(const_starts.iter()) {
                let s = match st {
                    Some(v) => v,
                    None => {
                        let Some(&idx_in_pos) = node
                            .inputs
                            .get(bound_cursor)
                            .and_then(|v| val_to_in_idx.get(v))
                        else {
                            return Ok(None);
                        };
                        bound_cursor += 1;
                        if idx_in_pos < state_count
                            || idx_in_pos - state_count >= bound_inputs.len()
                        {
                            return Ok(None);
                        }
                        let BoundInput::ScalarI64(raw_i64) = bound_inputs[idx_in_pos - state_count]
                        else {
                            return Ok(None);
                        };
                        usize::try_from(raw_i64).map_err(|_| AuthorError::InvalidShape {
                            op: "Request::advance(write_slice)".into(),
                            detail: format!("negative write_slice index {raw_i64} on axis {ax}"),
                        })?
                    }
                };
                axis_starts[ax] = s;
            }
            plans.push(DirectWritePlan {
                slot_idx: i,
                update_handle: in_handles[upd_in_pos],
                axis_starts,
            });
        }

        // Pre-build the lineage-stripped replacement state BEFORE mutating any live slot so
        // publishing after commit is infallible and a rebuild error can never leave partial writes.
        let cleared_tensors: Vec<Tensor<'r>> = state_tensors
            .iter()
            .map(|t| {
                let mut c = t.clone();
                c.lineage_digest = None;
                c
            })
            .collect();
        let mut cursor = 0;
        let cleared_state = state
            .current
            .rebuild_from_tensors(&cleared_tensors, &mut cursor)?;
        drop(cleared_tensors);

        // Attempt EVERY undo in reverse order; if ANY restore fails, retire/cancel the entire
        // attempt and surface BOTH the original failure and the restore failure so no copy
        // fallback can ever read a partially restored source (`cr-447`, Codex #5423 item 4).
        let undo_writes = |undos: Vec<SliceUndoRegion>, cause: Option<&AuthorError>| {
            let mut host = self.host.borrow_mut();
            let mut first_failure = None;
            for region in undos.into_iter().rev() {
                if let Err(err) = host.restore_undo_region(region) {
                    first_failure.get_or_insert(err);
                }
            }
            if let Some(err) = first_failure {
                host.cancel_token().cancel();
                let original = cause.map_or_else(
                    || "in-place write declined".into(),
                    ToString::to_string,
                );
                return Err(AuthorError::InvalidOp {
                    op: "Request::advance(rollback)".into(),
                    detail: format!("{original}. Could not restore state: {err}"),
                });
            }
            Ok(())
        };

        // Apply every in-place slice write, collecting minimal SliceUndoRegions.
        let mut undos = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sid = state.slot_ids[plan.slot_idx];
            let write_res = self.host.borrow_mut().in_place_write_slice(
                sid,
                state.version,
                plan.update_handle,
                &plan.axis_starts,
            );
            match write_res {
                Ok(Some(undo)) => undos.push(undo),
                Ok(None) => {
                    // Host declined in-place (e.g., aliased backing); restore EVERY prior undo.
                    // If any restore fails, `undo_writes` retires the attempt and returns `Err`
                    // (NEVER falling back to COW copy from a partially restored source!).
                    undo_writes(undos, None)?;
                    return Ok(None);
                }
                Err(err) => {
                    undo_writes(undos, Some(&err))?;
                    return Err(err);
                }
            }
        }

        // Atomically commit the group with the same handles (version bumps by +1).
        let updates: Vec<(u64, u64, u64)> = state
            .slot_ids
            .iter()
            .zip(old_handles.iter())
            .map(|(&sid, &hid)| (sid, state.version, hid))
            .collect();
        let commit_res = self.host.borrow_mut().commit_state_group(&updates, None);
        match commit_res {
            Ok(versions) => {
                // Infallible publish of pre-built lineage-stripped state.
                state.current = cleared_state;
                if let Some(&v) = versions.first() {
                    state.version = v;
                }
                // Drop `undos` cleanly now that commit succeeded.
                Ok(Some(()))
            }
            Err(err) => {
                undo_writes(undos, Some(&err))?;
                Err(err)
            }
        }
    }

    fn advance_inner<S, I, F>(
        &mut self,
        op_name: &str,
        state: &mut State<'r, S>,
        inputs: &I,
        has_extra_output: bool,
        step: F,
    ) -> AuthorResult<Option<Tensor<'r>>>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(
            &Ops<'g>,
            S::Values<'g>,
            I::Values<'g>,
        ) -> AuthorResult<(S::Values<'g>, Option<Value<'g>>)>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if !S::is_owned_binding() {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "State requires owned Tensor bindings, not borrowed references".into(),
            });
        }
        if state.request_nonce != self.request_nonce || state.request_id != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "state handle belongs to a different request".into(),
            });
        }
        let state_tensors = self.collect_owned_tensors(op_name, &state.current)?;
        if state_tensors.len() != state.slot_ids.len() {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: "state slot count diverged from bindings".into(),
            });
        }
        let mut old_handles = Vec::with_capacity(state.slot_ids.len());
        {
            let h = self.host.borrow();
            for &slot_id in &state.slot_ids {
                old_handles.push(h.state_handle(slot_id, state.version)?);
            }
        }
        let bound_inputs = self.collect_bound_inputs(op_name, inputs)?;

        let state_count = state_tensors.len();
        let mut names = Vec::with_capacity(state_count + bound_inputs.len());
        for i in 0..state_count {
            names.push(format!("state_{i}"));
        }
        for i in 0..bound_inputs.len() {
            names.push(format!("in_{i}"));
        }
        let mut descs = Vec::with_capacity(names.len());
        for (i, t) in state_tensors.iter().enumerate() {
            descs.push((names[i].as_str(), t.desc.clone()));
        }
        for (i, b) in bound_inputs.iter().enumerate() {
            descs.push((names[state_count + i].as_str(), Self::bound_input_desc(b)));
        }

        let expected_shape = state.current.binding_shape();
        let dynamic_sink = Rc::new(RefCell::new(BTreeMap::<ValId, ResolvedDynamicInput>::new()));
        let auto_i64 = RefCell::new(BTreeMap::<ValId, i64>::new());
        let graph = {
            let h = self.host.borrow();
            let slot_configs = h.slot_configs_map();
            Ops::record_multi_with_context(
                h.default_weight_slot(),
                h.ulysses_rank(),
                &descs,
                h.weight_resolver(),
                slot_configs.as_deref(),
                |ops, vals| {
                    let mut ctx = BindContext::new(
                        vals,
                        Some(ops.input_recorder()),
                        Some(Rc::clone(&dynamic_sink)),
                    );
                    let state_vals = state.current.bind_values(&mut ctx);
                    let input_vals = inputs.bind_values(&mut ctx);
                    let (next_state_vals, extra_out) = step(ops, state_vals, input_vals)?;
                    let actual_shape = S::values_shape(&next_state_vals);
                    if actual_shape != expected_shape {
                        return Err(AuthorError::InvalidShape {
                            op: op_name.into(),
                            detail: format!(
                                "next state container shape {actual_shape:?} != committed state shape {expected_shape:?}"
                            ),
                        });
                    }
                    let mut out_vals =
                        Vec::with_capacity(state_count + usize::from(has_extra_output));
                    S::collect_values(next_state_vals, &mut out_vals);
                    if let Some(extra) = extra_out {
                        out_vals.push(extra);
                    }
                    *auto_i64.borrow_mut() = ops.input_recorder().auto_i64_inputs();
                    Ok(out_vals)
                },
            )?
        };

        let expected_outs = state_count + usize::from(has_extra_output);
        if graph.outputs.len() != expected_outs {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: format!(
                    "expected {expected_outs} transition output(s), got {}",
                    graph.outputs.len()
                ),
            });
        }
        for (i, t) in state_tensors.iter().enumerate() {
            let next_desc =
                graph
                    .value_desc(graph.outputs[i])
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: op_name.into(),
                        detail: format!("missing descriptor for next state output {i}"),
                    })?;
            if *next_desc != t.desc {
                return Err(AuthorError::InvalidShape {
                    op: op_name.into(),
                    detail: format!(
                        "next state[{i}] descriptor {next_desc:?} != committed state {:?}",
                        t.desc
                    ),
                });
            }
        }

        let resolved_dynamic = collect_ordered_dynamic_inputs(
            op_name,
            &graph,
            descs.len(),
            &dynamic_sink.borrow(),
            &auto_i64.borrow(),
        )?;
        let (mut input_handles, mut ephemeral) = self.materialize_bound_handles(&bound_inputs)?;
        self.materialize_dynamic_inputs(&resolved_dynamic, &mut input_handles, &mut ephemeral)?;
        let mut in_handles = Vec::with_capacity(old_handles.len() + input_handles.len());
        in_handles.extend_from_slice(&old_handles);
        in_handles.extend_from_slice(&input_handles);
        let stay = self.inputs_in_place(&graph, state_count, &input_handles[..bound_inputs.len()]);
        let graph = if stay.is_empty() { graph } else { graph.with_in_place(stay).with_room_beside() };

        // Fast path: direct unaliased in-place `write_slice` state update with minimal undo region.
        if !has_extra_output {
            let in_place_res = self.try_in_place_write_slice_advance(
                state,
                &state_tensors,
                &old_handles,
                &bound_inputs,
                &in_handles,
                &graph,
            );
            match in_place_res {
                Ok(Some(())) => {
                    self.release_ephemeral(&ephemeral);
                    self.host.borrow_mut().reclaim_dropped_handles();
                    return Ok(None);
                }
                Ok(None) => {}
                Err(err) => {
                    self.release_ephemeral(&ephemeral);
                    self.host.borrow_mut().reclaim_dropped_handles();
                    return Err(err);
                }
            }
        }

        let run_res = self.host.borrow_mut().run_graph_handles(&graph, &in_handles);
        let outs = match run_res {
            Ok(outs) => {
                self.release_ephemeral(&ephemeral);
                outs
            }
            Err(err) => {
                self.release_ephemeral(&ephemeral);
                let mut h = self.host.borrow_mut();
                h.abort_state_group(&state.slot_ids, &[]);
                h.reclaim_dropped_handles();
                return Err(err);
            }
        };

        let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();

        // Pre-wrap and pre-rebuild `S` BEFORE publishing ANY slot so a rebuild error can NEVER
        // leave the store mutated while the caller remains at the prior version (`cr-444` Spec #3).
        // Mutable state transitions do not automatically carry pure cross-request lineage.
        let next_tensors: Vec<Tensor<'r>> = outs[..state_count]
            .iter()
            .cloned()
            .map(|rec| self.wrap_tensor(rec, None))
            .collect();
        let mut cursor = 0;
        let rebuilt = match state
            .current
            .rebuild_from_tensors(&next_tensors, &mut cursor)
        {
            Ok(r) => r,
            Err(err) => {
                self.host
                    .borrow_mut()
                    .abort_state_group(&state.slot_ids, &tentative_ids);
                drop(next_tensors);
                self.host.borrow_mut().reclaim_dropped_handles();
                return Err(err);
            }
        };
        let extra = if has_extra_output {
            Some(self.wrap_tensor(outs[state_count].clone(), None))
        } else {
            None
        };

        // Publish ALL coupled slots + optional extra output in ONE atomic host commit!
        let updates: Vec<(u64, u64, u64)> = state
            .slot_ids
            .iter()
            .enumerate()
            .map(|(i, &slot_id)| (slot_id, state.version, outs[i].0))
            .collect();
        let opt_extra_hid = has_extra_output.then(|| outs[state_count].0);
        let commit_res = self
            .host
            .borrow_mut()
            .commit_state_group(&updates, opt_extra_hid);
        let new_versions = match commit_res {
            Ok(vs) => vs,
            Err(err) => {
                self.host
                    .borrow_mut()
                    .abort_state_group(&state.slot_ids, &tentative_ids);
                drop(rebuilt);
                drop(next_tensors);
                drop(extra);
                self.host.borrow_mut().reclaim_dropped_handles();
                return Err(err);
            }
        };

        // Infallible commit finalization: drop `state_tensors` + old `state.current` handles and
        // immediately reclaim superseded device tensors that have zero remaining clones!
        drop(state_tensors);
        drop(next_tensors);
        state.current = rebuilt;
        if let Some(&v) = new_versions.first() {
            state.version = v;
        }
        self.host.borrow_mut().reclaim_dropped_handles();

        Ok(extra)
    }

    /// Transactionally advance `state` returning `()` (`cr-434` §7, `API-REVISION` A5).
    /// Any recording, schema, or execution error rolls back all tentative handles (and restores
    /// any in-place slice undo regions) while preserving the prior committed version.
    pub async fn advance<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<()>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, S::Values<'g>, I::Values<'g>) -> AuthorResult<S::Values<'g>>,
    {
        let _ = self.advance_inner("Request::advance", state, inputs, false, |ops, s, i| {
            Ok((step(ops, s, i)?, None))
        })?;
        Ok(())
    }

    /// Transactionally advance `state` and publish an additional immutable output `Tensor<'r>`
    /// at the same atomic commit point (`cr-434` §7, `API-REVISION` A5).
    pub async fn advance_with_output<S, I, F>(
        &mut self,
        state: &mut State<'r, S>,
        inputs: &I,
        step: F,
    ) -> AuthorResult<Tensor<'r>>
    where
        S: StateBindings<'r>,
        I: Bindings<'r>,
        F: for<'g> FnOnce(
            &Ops<'g>,
            S::Values<'g>,
            I::Values<'g>,
        ) -> AuthorResult<(S::Values<'g>, Value<'g>)>,
    {
        let out = self.advance_inner(
            "Request::advance_with_output",
            state,
            inputs,
            true,
            |ops, s, i| {
                let (next_s, extra) = step(ops, s, i)?;
                Ok((next_s, Some(extra)))
            },
        )?;
        out.ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::advance_with_output".into(),
            detail: "missing extra output tensor".into(),
        })
    }
}
