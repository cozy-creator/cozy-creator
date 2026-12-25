//! A captured graph follows its in-place inputs when they move or get more rows. Only the operations
//! that read them launch again, into a graph that never runs, and those launches are set in the nodes
//! of the graph that is there.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use super::residency::Places;
use super::{
    CachedActQuant, CachedGgmlQ81, CachedQuantAct, CudaExecState, LiveExecBackend,
    PendingActPrologue, map_strassen_err,
};
use crate::cuda_ffi::{CapturedBlockGraph, CuDevicePtr, GraphReader};
use crate::exec::executor::{ExecBackend as _, ExecError};
use crate::exec::graph::{GraphFingerprint, OpGraph, TensorDesc, ValId};
use crate::exec::planner::CompiledPlan;
use crate::exec::tensor_store::{ExecInput, ExecOutputBinding};
use crate::graph_nodes::{Launch, Node, Stretch, Walk};

/// The in-place inputs bound for a run.
#[derive(Default)]
pub(super) struct DirectInputs {
    bound: BTreeMap<ValId, (CuDevicePtr, TensorDesc)>,
    /// Those looked up since [`Self::take_reads`].
    read: Mutex<BTreeSet<ValId>>,
}

impl DirectInputs {
    pub(super) fn get(&self, val: &ValId) -> Option<&CuDevicePtr> {
        let (ptr, _) = self.bound.get(val)?;
        self.read.lock().unwrap_or_else(|e| e.into_inner()).insert(*val);
        Some(ptr)
    }

    pub(super) fn insert(&mut self, val: ValId, ptr: CuDevicePtr, desc: TensorDesc) {
        self.bound.insert(val, (ptr, desc));
    }

    pub(super) fn clear(&mut self) {
        self.bound.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bound.is_empty()
    }

    pub(super) fn vals(&self) -> BTreeSet<ValId> {
        self.bound.keys().copied().collect()
    }

    pub(super) fn desc(&self, val: ValId) -> Option<&TensorDesc> {
        self.bound.get(&val).map(|(_, desc)| desc)
    }

    pub(super) fn places(&self) -> Places {
        let place = |(&val, (ptr, desc)): (&ValId, &(CuDevicePtr, TensorDesc))| {
            (val, (*ptr, desc.byte_len().unwrap_or(0)))
        };
        self.bound.iter().map(place).collect()
    }

    fn take_reads(&self) -> BTreeSet<ValId> {
        std::mem::take(&mut self.read.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// What an operation leaves for the ones after it, such as an activation it has quantized.
#[derive(Clone, Copy)]
struct Left {
    quant_act: Option<CachedQuantAct>,
    act_quant: Option<CachedActQuant>,
    act_prologue: Option<PendingActPrologue>,
    ggml_q8_1: Option<CachedGgmlQ81>,
    ggml_f32_act: Option<(ValId, CuDevicePtr, usize)>,
}

impl Left {
    fn of(state: &CudaExecState) -> Self {
        fn get<T: Copy>(cell: &Mutex<Option<T>>) -> Option<T> {
            *cell.lock().unwrap_or_else(|e| e.into_inner())
        }
        Self {
            quant_act: state.cached_quant_act,
            act_quant: get(&state.last_act_quant),
            act_prologue: get(&state.pending_act_prologue),
            ggml_q8_1: get(&state.cached_ggml_q8_1),
            ggml_f32_act: get(&state.cached_ggml_f32_act),
        }
    }

    fn put_back(self, state: &mut CudaExecState) {
        fn set<T>(cell: &mut Mutex<Option<T>>, value: Option<T>) {
            *cell.get_mut().unwrap_or_else(|e| e.into_inner()) = value;
        }
        state.cached_quant_act = self.quant_act;
        set(&mut state.last_act_quant, self.act_quant);
        set(&mut state.pending_act_prologue, self.act_prologue);
        set(&mut state.cached_ggml_q8_1, self.ggml_q8_1);
        set(&mut state.cached_ggml_f32_act, self.ggml_f32_act);
    }
}

/// The last nodes captured on each stream.
type Ends = Vec<Vec<Node>>;

/// An operation that reads where inputs are.
struct Site {
    op: usize,
    reads: BTreeSet<ValId>,
    /// What the operations before it had left.
    found: Left,
    /// Its nodes are those captured from the first to the second.
    between: [Ends; 2],
}

/// What each of `sites` launched. `None` if the driver or the nodes don't say.
fn launched(reader: &GraphReader, sites: &[Site]) -> Option<Vec<Stretch>> {
    let mut walk = Walk::default();
    let launched = sites.iter().map(|Site { between: [before, after], .. }| {
        walk.pass(reader, before)?;
        walk.stretch(reader, after)
    });
    launched.collect()
}

/// The operations of a captured graph that read where its in-place inputs are.
pub(super) struct Sites {
    /// The executable graph's nodes are named by those of the one it was made from.
    _source: Mutex<CapturedBlockGraph>,
    reader: GraphReader,
    ends: Ends,
    sites: Vec<Site>,
    /// What each of them launches now. Read when the graph first has to follow, which most never do.
    launched: Option<Vec<Stretch>>,
    scratch: BTreeMap<ValId, CuDevicePtr>,
    /// What the nodes launched in other places, for each chat that still has its state there. So
    /// chats that take turns share this graph, and the card's memory bounds how many there are.
    earlier: BTreeMap<Places, Vec<Launch>>,
}

/// Finds the [`Site`]s while a graph is captured.
pub(super) struct Trace {
    reader: GraphReader,
    /// The operation that launches now, and what it found.
    open: Option<(usize, Left)>,
    /// If not all are to launch: those that are, each with what it is to find.
    only: Option<BTreeMap<usize, Left>>,
    sites: Vec<Site>,
    scratch: BTreeMap<ValId, CuDevicePtr>,
    ends: Ends,
    readable: bool,
}

impl Trace {
    fn new(reader: GraphReader) -> Self {
        Self {
            reader,
            open: None,
            only: None,
            sites: Vec::new(),
            scratch: BTreeMap::new(),
            ends: Vec::new(),
            readable: true,
        }
    }

    /// `left` is what the operation has left to be launched by a later one, which wouldn't be known
    /// to read an input's address in it.
    fn close(&mut self, reads: BTreeSet<ValId>, left: Option<PendingActPrologue>) {
        if let Some((op, found)) = self.open.take().filter(|_| self.readable) {
            let hidden = left.is_some() && !reads.is_empty();
            self.readable = !hidden && self.note(op, found, reads).is_some();
        }
    }

    fn note(&mut self, op: usize, found: Left, reads: BTreeSet<ValId>) -> Option<()> {
        let before = std::mem::replace(&mut self.ends, self.reader.ends()?);
        if !reads.is_empty() {
            self.sites.push(Site { op, reads, found, between: [before, self.ends.clone()] });
        }
        Some(())
    }

    /// Ready to follow, now that `source` has been made executable.
    pub(super) fn into_sites(self, source: CapturedBlockGraph) -> Sites {
        Sites {
            _source: Mutex::new(source),
            reader: self.reader,
            ends: self.ends,
            sites: self.sites,
            launched: None,
            scratch: self.scratch,
            earlier: BTreeMap::new(),
        }
    }
}

impl LiveExecBackend {
    /// Before the operations of a graph with in-place inputs are captured.
    pub(super) fn start_trace(&mut self) {
        let Some(state) = self.cuda_state.as_mut() else { return };
        state.trace = None;
        if !state.direct_device_input_ptrs.is_empty()
            && let Ok(cuda) = self.engine.cuda_inner()
        {
            state.trace = cuda.graph_reader().map(Trace::new);
        }
    }

    pub(super) fn take_trace(&mut self) -> Option<Trace> {
        self.cuda_state.as_mut()?.trace.take().filter(|trace| trace.readable)
    }

    /// Before operations launch one after another, with nothing left by others.
    pub(super) fn trace_range(&mut self) {
        if let Some(state) = self.cuda_state.as_mut()
            && let Some(trace) = state.trace.as_ref().filter(|trace| trace.only.is_some())
        {
            state.scratch_val_ptrs = trace.scratch.clone();
        }
    }

    /// Before operation `next` launches, or after the last one. Says whether it is to launch.
    pub(super) fn trace_next(&mut self, next: Option<usize>) -> bool {
        let Some(state) = self.cuda_state.as_mut() else { return true };
        let Some(mut trace) = state.trace.take() else { return true };
        let left = *state.pending_act_prologue.lock().unwrap_or_else(|e| e.into_inner());
        trace.close(state.direct_device_input_ptrs.take_reads(), left);
        let mut launches = true;
        if let Some(op) = next {
            if let Some(only) = &trace.only {
                match only.get(&op) {
                    Some(found) => found.put_back(state),
                    None => launches = false,
                }
            }
            trace.open = launches.then(|| (op, Left::of(state)));
        } else {
            trace.scratch.extend(&state.scratch_val_ptrs);
        }
        state.trace = Some(trace);
        launches
    }

    /// Lets the graph captured for `plan` work where its in-place inputs are bound. `false` if it has
    /// to be captured anew: then it is gone.
    pub(super) fn follow_places(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
    ) -> Result<bool, ExecError> {
        let Some(state) = self.cuda_state.as_ref() else { return Ok(false) };
        let places = state.direct_device_input_ptrs.places();
        self.go_to(plan.graph_fingerprint, places, Some((graph, plan)))
    }

    /// Lets the graph captured as `of` work in `places` where it has been before, as it does when
    /// chats take turns. `false` if it hasn't.
    pub(super) fn follow_back(
        &mut self,
        of: GraphFingerprint,
        places: Places,
    ) -> Result<bool, ExecError> {
        let Some(state) = self.cuda_state.as_ref() else { return Ok(false) };
        let known = state.captured_plans.sites(of).is_some_and(|s| s.earlier.contains_key(&places));
        Ok(known && !self.check_followed_graphs && self.go_to(of, places, None)?)
    }

    /// Without `run`, `places` must be known.
    fn go_to(
        &mut self,
        of: GraphFingerprint,
        places: Places,
        run: Option<(&OpGraph, &CompiledPlan)>,
    ) -> Result<bool, ExecError> {
        let Some(mut captured) =
            self.cuda_state.as_mut().and_then(|state| state.captured_plans.take_entry(of))
        else {
            return Ok(false);
        };
        let followed = match captured.sites.as_mut() {
            _ if captured.places == places => Ok(true),
            Some(sites) => {
                let slot = captured.lease.slot_idx;
                self.move_sites(run, slot, sites, &captured.places, &places)
            }
            None => Ok(false),
        };
        let kept = self.cuda_state.as_mut().filter(|_| matches!(followed, Ok(true)));
        let left = match kept {
            Some(state) => {
                captured.places = places;
                state.captured_plans.insert(captured)
            }
            None => vec![captured.lease],
        };
        self.engine.destroy_graph_slots(&left);
        followed
    }

    /// [`Self::follow_places`] for a run whose graph would otherwise be replayed as it is.
    pub(super) fn follow_inputs(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
        output_bindings: &BTreeMap<ValId, ExecOutputBinding>,
    ) -> Result<bool, ExecError> {
        self.bind_for_launches(graph, plan, inputs)?;
        let warm = |state: &mut CudaExecState| {
            state.warm_graph_fast_paths.remove(&plan.graph_fingerprint)
        };
        let Some(warm) = self.cuda_state.as_mut().and_then(warm) else { return Ok(false) };
        if !self.follow_places(graph, plan)? {
            return Ok(false);
        }
        if let Some(state) = self.cuda_state.as_mut() {
            let entry = Self::build_warm_graph_fast_entry(
                graph,
                plan,
                inputs,
                output_bindings,
                state,
                warm.prepared_exec_generation,
                warm.arena_va,
                warm.slot_idx,
                warm.check_receipt,
            );
            state.warm_graph_fast_paths.insert(plan.graph_fingerprint, entry);
        }
        Ok(true)
    }

    /// Binds what operations look at when they launch.
    fn bind_for_launches(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        inputs: &BTreeMap<ValId, ExecInput<'_>>,
    ) -> Result<(), ExecError> {
        self.begin_run_telemetry();
        for (&val, input) in inputs {
            match input {
                ExecInput::Host(bytes) => self.remember_scalar(graph, val, bytes),
                ExecInput::Device(_) => {}
                ExecInput::DeviceDirect(handle) => {
                    if let Some(slice) = plan.arena.value_slices.get(&val)
                        && let Some(desc) = graph.bound_desc(val, handle.desc())
                    {
                        self.bind_direct_device_input(val, slice, desc, handle)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn move_sites(
        &mut self,
        run: Option<(&OpGraph, &CompiledPlan)>,
        slot: usize,
        sites: &mut Sites,
        from: &Places,
        to: &Places,
    ) -> Result<bool, ExecError> {
        if sites.launched.is_none() {
            sites.launched = launched(&sites.reader, &sites.sites);
        }
        let known = sites.earlier.remove(to);
        let new = known.is_none();
        let captured = || run.and_then(|(graph, plan)| self.launches_at(graph, plan, sites, from, to));
        let Some(launches) = known.or_else(captured) else { return Ok(false) };
        let Some(launched) = sites.launched.as_mut() else { return Ok(false) };
        let mut forget_one = std::mem::take(&mut self.inject_node_left_as_it_was);
        let nodes = launched.iter().flat_map(|stretch| &stretch.nodes);
        let changed = nodes
            .zip(&launches)
            .filter(|(placed, launch)| placed.launch != **launch)
            .filter(|_| !std::mem::take(&mut forget_one))
            .map(|(placed, launch)| (placed.node, launch));
        let set = self
            .engine
            .cuda_inner()
            .map_err(|e| map_strassen_err("cuda_graph_follow", 0, e))?
            .set_launches(slot, changed, self.check_followed_graphs);
        if let Err(error) = set {
            tracing::warn!("a captured graph can't follow its inputs: {error}");
            return Ok(false);
        }
        let nodes = launched.iter_mut().flat_map(|stretch| &mut stretch.nodes);
        let before = nodes
            .zip(launches)
            .map(|(placed, launch)| std::mem::replace(&mut placed.launch, launch))
            .collect();
        sites.earlier.insert(from.clone(), before);
        if new {
            // A state that grew or is gone leaves places nobody comes back to.
            let there = self.tensor_store.cuda_places();
            sites.earlier.retain(|places, _| places.values().all(|place| there.contains(place)));
        }
        self.stats.cuda_graph_follows = self.stats.cuda_graph_follows.saturating_add(1);
        if let Some((graph, plan)) = run.filter(|_| self.check_followed_graphs) {
            self.check_followed(graph, plan, sites)?;
        }
        Ok(true)
    }

    /// What the nodes of `sites` launch once its inputs are at `to`, if they are the same nodes.
    fn launches_at(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        sites: &Sites,
        from: &Places,
        to: &Places,
    ) -> Option<Vec<Launch>> {
        let moved = |site: &&Site| site.reads.iter().any(|val| from.get(val) != to.get(val));
        let mut trace = Trace::new(self.engine.cuda_inner().ok()?.graph_reader()?);
        trace.only = Some(sites.sites.iter().filter(moved).map(|s| (s.op, s.found)).collect());
        trace.scratch = sites.scratch.clone();
        self.cuda_state.as_mut()?.trace = Some(trace);
        let again = self.launch_unrun(graph, plan, |be| {
            let trace = be.take_trace()?;
            let ops = trace.sites.iter().map(|site| site.op).collect::<Vec<_>>();
            Some(ops.into_iter().zip(launched(&trace.reader, &trace.sites)?))
        });
        self.cuda_state.as_mut()?.trace = None;
        let mut again = again?;
        let mut launches = Vec::new();
        for (site, mut launched) in sites.sites.iter().zip(sites.launched.as_ref()?) {
            let next;
            if moved(&site) {
                next = again.next().filter(|(op, _)| *op == site.op)?.1;
                if !launched.can_become(&next) {
                    tracing::debug!(op = site.op, "launched other kernels in another place");
                    return None;
                }
                launched = &next;
            }
            launches.extend(launched.nodes.iter().map(|placed| placed.launch.clone()));
        }
        Some(launches)
    }

    /// Captures the operations of `plan` into a graph that is only read.
    fn launch_unrun<T>(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        read: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        let capture = self.engine.cuda_inner().ok()?.begin_capture().ok()?;
        let launched = self.run_schedule_compute_only(graph, plan);
        let read = read(self);
        if let Ok(cuda) = self.engine.cuda_inner() {
            cuda.abort_capture_segment(capture);
        }
        launched.inspect_err(|error| tracing::debug!("launches to read failed: {error}")).ok()?;
        read
    }

    /// Captures all of `plan` anew and compares it, node by node, with the graph that followed.
    fn check_followed(
        &mut self,
        graph: &OpGraph,
        plan: &CompiledPlan,
        sites: &Sites,
    ) -> Result<(), ExecError> {
        let all = |ends: &[Vec<Node>]| Walk::default().stretch(&sites.reader, ends);
        let followed = all(&sites.ends);
        let anew = self.launch_unrun(graph, plan, |_| all(&sites.reader.ends()?));
        let difference = match (followed, anew) {
            (Some(followed), Some(anew)) => followed.difference(&anew),
            _ => Some("nodes that can't be read".to_owned()),
        };
        if let Some(difference) = difference {
            return Err(ExecError::Backend {
                context: "a captured graph that followed its inputs".to_owned(),
                detail: format!("isn't what a new capture gives: {difference}"),
            });
        }
        Ok(())
    }
}
