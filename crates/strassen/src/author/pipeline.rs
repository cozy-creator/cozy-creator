//! Single-machine-first `Request` / `ComputeHost` (`compute` + async `spawn`) seam,
//! plan compilation helpers (`compile_plan_for*`), and typed slice encoding helpers
//! (`strassen::author::pipeline`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` / `varena` / `cuda_ffi` exposure.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};
use crate::author::child::{
    CancelToken, Child, ChildDispatcher, ChildWaitPermit, Operation, SharedChildWaitPermit,
    spawn_via_dispatcher,
};
use crate::author::net::{AuthorError, AuthorResult, Net, Value, WeightResolver};
use crate::exec::executor::{ExecBackend, ExecOutput, OomStepDownRunner, StepDownReceipt};
use crate::exec::expert_slots::SlotLayers;
use crate::exec::graph::{DType, GraphFingerprint, OpGraph, OpNode, TensorDesc, ValId};
use crate::exec::kernels::{KernelChoice, PlanError};
use crate::exec::planner::{
    HardwareBudget, PlanLadder, PlanSearchPolicy, compile_plan_ladder_prepared,
    compile_plan_ladder_prepared_with_policy,
};
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

/// Plan `graph` for `backend`, asking the backend to prepare each kernel whose workspace only
/// preparation can measure (cuDNN / cuBLASLt plans, D18) instead of planning on a guess.
///
/// Validates that bound weight sources declare packed-layout support for encoded weights
/// (`review-5400-ulysses-kernels` S4) and uses `hw_budget` directly without implicit `cr-431`
/// cost-profile feedback (`cr-444` Standards #3).
pub fn compile_plan_for<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
) -> Result<PlanLadder, PlanError> {
    backend.validate_weight_sources(graph)?;
    compile_plan_ladder_prepared(
        graph,
        backend.target(),
        hw_budget,
        |node: &OpNode, choice: &KernelChoice| backend.workspace_bytes(graph, node, choice),
    )
}

/// [`compile_plan_for`] with an explicit [`PlanSearchPolicy`].
pub fn compile_plan_for_with_policy<B: ExecBackend>(
    graph: &OpGraph,
    backend: &B,
    hw_budget: &HardwareBudget,
    policy: PlanSearchPolicy,
) -> Result<PlanLadder, PlanError> {
    backend.validate_weight_sources(graph)?;
    compile_plan_ladder_prepared_with_policy(
        graph,
        backend.target(),
        hw_budget,
        policy,
        |node: &OpNode, choice: &KernelChoice| backend.workspace_bytes(graph, node, choice),
    )
}

// ============================================================================
// Single-Machine-First `Request` / `ComputeHost` Seam (`compute` + async `spawn`)
// ============================================================================

/// Strongly-typed public operation identifier (e.g. `OperationId::new("klein", "generate")`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OperationId {
    pub package: &'static str,
    pub operation: &'static str,
}

impl OperationId {
    pub const fn new(package: &'static str, operation: &'static str) -> Self {
        Self { package, operation }
    }
}

/// Immutable request metadata governing scheduling, cancellation, and memory budgets.
///
/// Cancellation is owned by ONE single [`CancelToken`] authority (`review-5400-author.md` S14):
/// child specs inherit the parent token downward while never mutating the parent on child cancel.
#[derive(Debug, Clone)]
pub struct RequestSpec {
    pub request_id: u64,
    pub operation: OperationId,
    pub hw_budget: HardwareBudget,
    pub engine_request_id: Option<String>,
    pub operation_label: Option<(String, String)>,
    /// Optional block-weight byte ceiling above which 1-step multi-block graphs prefer
    /// `FullDoubleBuffered` streaming instead of pinning & immediately unpinning weights.
    pub streaming_block_threshold_bytes: Option<u64>,
    /// Which mixtures keep only some experts on the card, and how many; `None` leaves that to the session.
    pub expert_slots: Option<SlotLayers>,
    cancel_token: CancelToken,
}

impl RequestSpec {
    pub fn new(request_id: u64, operation: OperationId, hw_budget: HardwareBudget) -> Self {
        Self {
            request_id,
            operation,
            hw_budget,
            engine_request_id: None,
            operation_label: None,
            streaming_block_threshold_bytes: None,
            expert_slots: None,
            cancel_token: CancelToken::new(),
        }
    }

    pub fn with_streaming_block_threshold_bytes(mut self, bytes: u64) -> Self {
        self.streaming_block_threshold_bytes = Some(bytes);
        self
    }

    pub fn with_expert_slots(mut self, slots: SlotLayers) -> Self {
        self.expert_slots = Some(slots);
        self
    }

    pub(crate) fn plan_search_policy_for(&self, graph: &OpGraph) -> PlanSearchPolicy {
        if let Some(thresh) = self.streaming_block_threshold_bytes
            && graph.blocks.len() >= 2
        {
            let total_block_bytes: u64 = graph
                .blocks
                .iter()
                .fold(0u64, |acc, b| acc.saturating_add(b.weight_bytes));
            if total_block_bytes > thresh {
                return PlanSearchPolicy {
                    allow_full_resident: false,
                    allow_partial_resident_pin: false,
                    ..PlanSearchPolicy::default()
                };
            }
        }
        PlanSearchPolicy::default()
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel_token = CancelToken::from_flag(cancel);
        self
    }

    pub fn with_cancel_token(mut self, token: CancelToken) -> Self {
        self.cancel_token = token;
        self
    }

    /// Attach the host Engine's canonical string request ID (`review-5400-author.md` S10).
    pub fn with_engine_request_id(mut self, id: impl Into<String>) -> Self {
        self.engine_request_id = Some(id.into());
        self
    }

    /// Attach a dynamic `(package, operation)` label when invoked from a runtime package manifest.
    pub fn with_operation_label(
        mut self,
        package: impl Into<String>,
        operation: impl Into<String>,
    ) -> Self {
        self.operation_label = Some((package.into(), operation.into()));
        self
    }

    /// Derive a child [`RequestSpec`] with a child-derived cancellation token (downward only:
    /// child sees `parent.is_cancelled() || self.is_cancelled()`, never mutating parent).
    pub fn child(&self, child_request_id: u64, operation: OperationId) -> Self {
        Self {
            request_id: child_request_id,
            operation,
            hw_budget: self.hw_budget,
            engine_request_id: self.engine_request_id.clone(),
            operation_label: None,
            streaming_block_threshold_bytes: self.streaming_block_threshold_bytes,
            expert_slots: self.expert_slots,
            cancel_token: self.cancel_token.child(),
        }
    }

    /// Hierarchical cancellation token for this request.
    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }

    /// Cooperatively cancel this request (propagates downward to derived child specs, never upward).
    #[inline]
    pub fn cancel(&self) {
        self.cancel_token.cancel();
    }

    /// Returns `true` if this request or any ancestor has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    /// Canonical `package.operation` label, preferring dynamic [`Self::operation_label`] when set.
    pub fn operation_display(&self) -> String {
        match &self.operation_label {
            Some((pkg, op)) => format!("{pkg}.{op}"),
            None => format!("{}.{}", self.operation.package, self.operation.operation),
        }
    }
}

/// Output of one admitted `r.compute(...)` tensor calculation.
#[derive(Debug, Clone)]
pub struct ComputeOutcome {
    pub exec: ExecOutput,
    pub step_down: StepDownReceipt,
    pub graph_fingerprint: GraphFingerprint,
    pub cache_hit: bool,
}

/// Host execution boundary isolating models from `cozy-runtime`, `varena`, graph capture, and
/// `cuda_ffi` (`08-execution.md`: single-machine first, with clean seam for Phase 2 remote placement).
pub trait ComputeHost {
    /// Active request metadata, budget ceiling, and cancellation token.
    fn request_spec(&self) -> &RequestSpec;

    /// Allocate a fresh child request ID under the current root request.
    fn next_child_id(&mut self) -> u64;

    /// Compile (or reuse cached [`PlanLadder`] by [`GraphFingerprint`]), verify, and execute
    /// `graph` via [`OomStepDownRunner`].
    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome>;

    /// Optional nonblocking child-operation dispatcher wired to `Engine::calls`.
    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        None
    }
    /// Optional parent wait-permit hook released while awaiting pending children.
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        None
    }
}

/// Ergonomic request handle passed into thin-model entrypoints (`r.compute(...)` & `r.spawn(...)`).
pub struct Request<'a, H: ComputeHost> {
    host: &'a mut H,
}

impl<'a, H: ComputeHost> Request<'a, H> {
    /// Wrap a [`ComputeHost`] in a request handle.
    pub fn new(host: &'a mut H) -> Self {
        Self { host }
    }

    /// Inspect request metadata, budget, and cancellation token.
    #[inline]
    pub fn spec(&self) -> &RequestSpec {
        self.host.request_spec()
    }

    /// Check cooperative cancellation.
    pub fn check_cancelled(&self) -> AuthorResult<()> {
        if self.host.request_spec().is_cancelled() {
            Err(AuthorError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Execute one scoped tensor calculation belonging to the current request (`r.compute(...)`).
    ///
    /// Records `forward` ONCE into an [`OpGraph`], resolves weights & kernels, plans liveness &
    /// residency (cached by [`GraphFingerprint`]), verifies the schedule, and runs through
    /// [`OomStepDownRunner`].
    pub fn compute<F>(
        &mut self,
        input_descs: &[(&str, TensorDesc)],
        input_bytes: &[Vec<u8>],
        resolver: &dyn WeightResolver,
        forward: F,
    ) -> AuthorResult<ComputeOutcome>
    where
        F: for<'p> FnOnce(&Net<'p>, &[Value<'p>]) -> AuthorResult<Value<'p>>,
    {
        self.check_cancelled()?;
        if input_descs.len() != input_bytes.len() {
            return Err(AuthorError::InvalidOp {
                op: "Request::compute".to_owned(),
                detail: format!(
                    "input_descs len {} != input_bytes len {}",
                    input_descs.len(),
                    input_bytes.len()
                ),
            });
        }
        let graph = Net::record(input_descs, resolver, forward)?;
        let mut map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(input_bytes.iter()) {
            map.insert(val_id, bytes.clone());
        }
        self.host.run_graph(&graph, &map)
    }

    /// Eagerly enqueue a typed child operation (`cr-434` §8), returning immediately without running inline.
    pub fn spawn<I: Serialize, O: DeserializeOwned + 'a>(
        &mut self,
        op: Operation<I, O>,
        args: I,
    ) -> Child<'a, O> {
        let id = self
            .host
            .child_dispatcher()
            .and_then(|d| d.next_call_index())
            .unwrap_or_else(|| self.host.next_child_id());
        let cancel = self.host.request_spec().cancel_token();
        spawn_via_dispatcher(
            id,
            op,
            args,
            &cancel,
            self.host.child_dispatcher(),
            self.host.wait_permit(),
        )
    }
}

/// Concrete single-machine [`ComputeHost`] backed by any [`ExecBackend`] (such as
/// [`crate::exec::LiveExecBackend`]) with automatic [`PlanLadder`] caching by [`GraphFingerprint`].
pub struct LocalComputeHost<B: ExecBackend> {
    spec: RequestSpec,
    backend: B,
    plan_cache: BTreeMap<GraphFingerprint, PlanLadder>,
    next_child_seq: u64,
    dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
}

impl<B: ExecBackend> LocalComputeHost<B> {
    /// Construct a local single-machine host wrapping `backend`.
    pub fn new(spec: RequestSpec, backend: B) -> Self {
        Self {
            spec,
            backend,
            plan_cache: BTreeMap::new(),
            next_child_seq: 0,
            dispatcher: None,
            wait_permit: None,
        }
    }

    pub fn with_child_dispatcher(mut self, d: Arc<dyn ChildDispatcher>) -> Self {
        self.dispatcher = Some(d);
        self
    }
    pub fn with_wait_permit(mut self, p: Arc<dyn ChildWaitPermit>) -> Self {
        self.wait_permit = Some(Arc::new(SharedChildWaitPermit::new(p)));
        self
    }

    /// Borrow the underlying backend (e.g., to inspect [`crate::exec::LiveBackendStats`]).
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrow the underlying backend.
    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Number of compiled [`PlanLadder`]s cached by [`GraphFingerprint`].
    #[inline]
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache.len()
    }
}

impl<B: ExecBackend> ComputeHost for LocalComputeHost<B> {
    fn request_spec(&self) -> &RequestSpec {
        &self.spec
    }

    fn next_child_id(&mut self) -> u64 {
        let id = self.next_child_seq;
        self.next_child_seq = self.next_child_seq.saturating_add(1);
        id
    }

    fn run_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
    ) -> AuthorResult<ComputeOutcome> {
        if self.spec.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if let Some(permit) = self.wait_permit.as_deref() {
            permit.ensure_device_ready()?;
        }
        let cache_hit = self.plan_cache.contains_key(&graph.fingerprint);
        if !cache_hit {
            let policy = self.spec.plan_search_policy_for(graph);
            let ladder =
                compile_plan_for_with_policy(graph, &self.backend, &self.spec.hw_budget, policy)?;
            self.plan_cache.insert(graph.fingerprint, ladder);
        }
        let ladder = &self.plan_cache[&graph.fingerprint];
        let (exec, step_down) = OomStepDownRunner::run(graph, ladder, &mut self.backend, inputs)?;
        Ok(ComputeOutcome {
            exec,
            step_down,
            graph_fingerprint: graph.fingerprint,
            cache_hit,
        })
    }

    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        self.dispatcher.as_deref()
    }
    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.clone()
    }
}

// ============================================================================
// Typed Slice Encoding Helpers (F32 / BF16 / FP16)
// ============================================================================

/// Encode `values` as raw little-endian bytes of `dtype` (`F32`, `Bf16`, or `Fp16`).
pub fn encode_f32_slice(values: &[f32], dtype: DType) -> AuthorResult<Vec<u8>> {
    let mut out = vec![0; values.len() * dtype.byte_size()];
    encode_f32_into(values, dtype, &mut out)?;
    Ok(out)
}

/// [`encode_f32_slice`] into bytes that are there already, as many as `values` take.
pub(crate) fn encode_f32_into(values: &[f32], dtype: DType, out: &mut [u8]) -> AuthorResult<()> {
    debug_assert_eq!(out.len(), values.len() * dtype.byte_size());
    match dtype {
        DType::F32 => out.chunks_exact_mut(4).zip(values).for_each(|(o, v)| o.copy_from_slice(&v.to_le_bytes())),
        DType::Bf16 => out.as_chunks_mut().0.iter_mut().zip(values).for_each(|(o, v)| *o = f32_to_bf16_bits(*v).to_le_bytes()),
        DType::Fp16 => out.chunks_exact_mut(2).zip(values).for_each(|(o, v)| o.copy_from_slice(&f32_to_f16_bits(*v).to_le_bytes())),
        other => {
            return Err(AuthorError::InvalidOp {
                op: "encode_f32_slice".to_owned(),
                detail: format!("unsupported activation dtype {other}"),
            });
        }
    }
    Ok(())
}

/// Decode raw little-endian bytes of `dtype` (`F32`, `Bf16`, or `Fp16`) into `Vec<f32>`.
pub fn decode_f32_slice(bytes: &[u8], dtype: DType) -> AuthorResult<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(F32)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 4", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(Bf16)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 2", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        DType::Fp16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "decode_f32_slice(Fp16)".to_owned(),
                    detail: format!("byte length {} is not a multiple of 2", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        other => Err(AuthorError::InvalidOp {
            op: "decode_f32_slice".to_owned(),
            detail: format!("unsupported activation dtype {other}"),
        }),
    }
}

#[cfg(test)]
mod streaming_policy_tests {
    use super::*;
    use crate::exec::graph::{BlockId, BlockSummary, GraphFingerprint, NodeId, OpGraph};
    use crate::exec::ulysses::UlyssesRankConfig;

    fn dummy_block_graph(num_blocks: usize, bytes_per_block: u64) -> OpGraph {
        let blocks = (0..num_blocks)
            .map(|i| BlockSummary {
                id: BlockId(i as u32),
                name: format!("blk.{i}"),
                enter_node: NodeId(0),
                exit_node: NodeId(0),
                weights: Vec::new(),
                weight_bytes: bytes_per_block,
                is_stripeable: true,
            })
            .collect();
        OpGraph {
            values: Vec::new(),
            inputs: Vec::new(),
            in_place: Default::default(),
            by_segment: Default::default(),
            growing: Default::default(),
            outputs: Vec::new(),
            leaving: Default::default(),
            travels: Default::default(),
            beside: 0,
            states: Vec::new(),
            nodes: Vec::new(),
            blocks,
            pinned_weights: Vec::new(),
            pinned_weight_bytes: 0,
            is_stripeable: true,
            ulysses_rank: UlyssesRankConfig::default(),
            fingerprint: GraphFingerprint([0; 4]),
        }
    }

    #[test]
    fn streaming_block_threshold_skips_pinning_only_above_threshold() {
        let gib = 1024u64 * 1024 * 1024;
        let spec = RequestSpec::new(
            1,
            crate::author::OperationId::new("test", "te"),
            HardwareBudget {
                usable_vram_bytes: 30 * gib,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 16.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        )
        .with_streaming_block_threshold_bytes(6 * gib);

        // Large 50-block TE backbone (25 GiB > 6 GiB) disables pinning -> FullDoubleBuffered.
        let big_te = dummy_block_graph(50, 512 * 1024 * 1024);
        let big_pol = spec.plan_search_policy_for(&big_te);
        assert!(!big_pol.allow_full_resident);
        assert!(!big_pol.allow_partial_resident_pin);
        assert!(big_pol.allow_double_buffered);

        // Smaller 27-block vision tower (1.3 GiB <= 6 GiB) retains FullResident pinning.
        let vis = dummy_block_graph(27, 48 * 1024 * 1024);
        let vis_pol = spec.plan_search_policy_for(&vis);
        assert!(vis_pol.allow_full_resident);
        assert!(vis_pol.allow_partial_resident_pin);

        // Child spec propagates threshold downward.
        let child = spec.child(2, crate::author::OperationId::new("test", "sub"));
        assert_eq!(child.streaming_block_threshold_bytes, Some(6 * gib));
    }
}
