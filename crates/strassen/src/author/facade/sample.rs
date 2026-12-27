use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use crate::author::multi_stream::{MultiStreamSampler, apply_stream_euler_update_op};
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::Ops;
use crate::author::pending::Pending;
use crate::author::sampler::{
    DynamicStepInput, Guidance, Interval, Prediction, Sampler, Step, StepFactReads, StepInfo,
};
use crate::exec::graph::{DType, OpGraph, TensorDesc, ValId};

use super::bindings::__bindings_private::BindContext;
use super::{
    Bindings, Conditioning, MemoryPhase, Request, SampleOutcome, SharedHost, Tensor, YieldCheck,
};

struct SampleRecordedCase {
    graph: OpGraph,
    facts: StepFactReads,
    auto_i64_inputs: BTreeMap<ValId, i64>,
    matched_index: Option<usize>,
    matched_regime: Option<u32>,
    matched_stream_active: Option<u64>,
    matched_guided: Option<bool>,
    matched_terminal: Option<bool>,
    matched_zero_init: Option<bool>,
    matched_apg_first: Option<bool>,
}

impl SampleRecordedCase {
    fn matches(&self, step: &StepInfo, guided: bool, is_terminal: bool, apg_first: bool) -> bool {
        if let Some(idx) = self.matched_index
            && idx != step.index()
        {
            return false;
        }
        if let Some(regime) = self.matched_regime
            && regime != step.regime()
        {
            return false;
        }
        if let Some(active) = self.matched_stream_active
            && (step.stream_active_mask() & self.facts.read_stream_active_mask) != active
        {
            return false;
        }
        if let Some(g) = self.matched_guided
            && g != guided
        {
            return false;
        }
        if let Some(term) = self.matched_terminal
            && term != is_terminal
        {
            return false;
        }
        if let Some(zi_steps) = self.facts.read_zero_init
            && let Some(zi_val) = self.matched_zero_init
        {
            let cur_zi = step.index() < (zi_steps as usize);
            if cur_zi != zi_val {
                return false;
            }
        }
        if let Some(first) = self.matched_apg_first
            && first != apg_first
        {
            return false;
        }
        true
    }
}

impl<'r> Request<'r> {

    /// Execute a denoising sampler loop strictly on device (`API-REVISION` A1–A3 & A7).
    ///
    /// - Unified single `sample` entry point handling BOTH plain conditioning (`C::Pred<'g> = Value<'g>`)
    ///   and [`Guided<T>`] joint conditioning (`C::Pred<'g> = Preds<'g>`, `C::Values<'g> = Branches<T::Values<'g>>`).
    /// - Binds ALL step scalars (`sigma`, `sigma_next`, `dt`, `timestep`, tables, guidance params,
    ///   multistep coefficients) as data inputs so changing schedule scalars causes **0 compiles
    ///   after Ready**!
    /// - Executes `Cfg`, `CfgZeroStar`, and `Apg` (including momentum & norm threshold) **100% on
    ///   device** with **0 B readback** and **0 host syncs**.
    /// - Commits latent + history + APG momentum atomically once per accepted logical update.
    pub fn sample<C, F>(
        &mut self,
        x: Tensor<'r>,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, Tensor<'r>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        let res = self
            .sample_inner(x, 0, false, sampler, cond, predict)
            .and_then(|outcome| match outcome {
                SampleOutcome::Completed(t) => Ok(t),
                SampleOutcome::Paused { .. } => Err(AuthorError::InvalidOp {
                    op: "Request::sample".into(),
                    detail: "non-resumable sample unexpectedly paused".into(),
                }),
            });
        Pending::ready(res)
    }

    /// Resumable variant of [`Request::sample`] starting at `start_step` (`0..sampler.num_steps()`)
    /// and checking [`Request::check_yield_at_step`] after each step's handle reclamation (`cr-497`).
    ///
    /// On [`YieldCheck::YieldNow`], cleans up temporary writer slots and caches while keeping the
    /// committed `state_tensors` alive in [`SampleOutcome::Paused`].
    pub fn sample_resumable<C, F>(
        &mut self,
        x: Tensor<'r>,
        start_step: usize,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, SampleOutcome<'r, Tensor<'r>>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        let res = self.sample_inner(x, start_step, true, sampler, cond, predict);
        Pending::ready(res)
    }

    fn sample_inner<C, F>(
        &mut self,
        initial: Tensor<'r>,
        start_step: usize,
        resumable: bool,
        sampler: &Sampler,
        cond: &C,
        predict: F,
    ) -> AuthorResult<SampleOutcome<'r, Tensor<'r>>>
    where
        C: Conditioning<'r>,
        F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        self.check_tensor("Request::sample", &initial)?;
        let total = sampler.num_steps();
        if total == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "sampler has 0 steps".into(),
            });
        }
        if start_step > total {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_resumable".into(),
                detail: format!("start_step {start_step} exceeds total steps {total}"),
            });
        }
        if start_step == total {
            return Ok(SampleOutcome::Completed(initial));
        }
        if sampler.requires_noise() && sampler.noise_stream().is_none() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "stochastic sampler {:?} requires Sampler::with_noise(NoiseStream); refusing implicit seed 0",
                    sampler.kind()
                ),
            });
        }

        if cond.contains_nested_guided() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "Guided<T> conditioning must be top-level and cannot be nested inside Option, Vec, tuples, structs, or another Guided".into(),
            });
        }
        let guidance_spec = cond.__guidance_spec();
        if let Some((ref g, ref interval)) = guidance_spec {
            g.validate()?;
            interval.validate()?;
        }

        let hist_len = sampler.history_len();
        let has_apg_mom = matches!(
            guidance_spec,
            Some((Guidance::Apg { momentum, .. }, _)) if momentum != 0.0
        );
        if start_step > 0 && (hist_len > 0 || has_apg_mom) {
            return Err(AuthorError::Unsupported {
                op: "Request::sample_resumable".into(),
                detail: format!(
                    "cannot resume at start_step={start_step} with stateful sampler/guidance \
                     (history_len={hist_len}, apg_momentum={has_apg_mom})"
                ),
            });
        }

        let latent_desc = initial.desc().clone();
        let f32_desc = TensorDesc::new(latent_desc.shape.clone(), DType::F32, latent_desc.layout);

        let cond_bound = self.collect_bound_inputs("Request::sample", cond)?;
        let cond_descs: Vec<TensorDesc> = cond_bound.iter().map(Self::bound_input_desc).collect();
        let (cond_handles, cond_ephemeral) = self.materialize_bound_handles(&cond_bound)?;

        // Build coupled trajectory state: [latent, hist_0..hist_k, apg_mom?]
        let mut init_state_tensors = Vec::with_capacity(1 + hist_len + usize::from(has_apg_mom));
        init_state_tensors.push(initial);
        let init_hist = match sampler.history(self, &init_state_tensors[0]) {
            Ok(h) => h,
            Err(e) => {
                self.release_ephemeral(&cond_ephemeral);
                return Err(e);
            }
        };
        init_state_tensors.extend(init_hist);
        if has_apg_mom {
            match self.zeros(f32_desc.clone()) {
                Ok(z) => init_state_tensors.push(z),
                Err(e) => {
                    self.release_ephemeral(&cond_ephemeral);
                    return Err(e);
                }
            }
        }

        let mode = SingleStreamSampleMode {
            sampler,
            cond,
            predict,
            guidance_spec,
            hist_len,
            has_apg_mom,
            latent_desc,
            f32_desc,
        };
        self.run_sample_loop(
            &mode,
            init_state_tensors,
            start_step,
            resumable,
            cond_descs,
            cond_handles,
            cond_ephemeral,
        )
    }

    /// Execute a coupled multi-stream denoising loop strictly on device (`cr-475`).
    ///
    /// Generalizes [`Request::sample`] to `M >= 1` simultaneous latent streams (e.g. joint
    /// video + audio latents with independent per-stream Euler `dt` schedules and optional frozen
    /// auxiliary streams) while preserving:
    /// - Zero host readbacks and zero cross-stream pack/unpack copies between steps,
    /// - Regime-keyed recording cache (`Step::regime()`) and active-stream gating (`Step::stream_active(i)`),
    /// - VRAM-aware per-step tensor table pre-upload (`> 10 GiB`) or per-step streaming (`<= 10 GiB`),
    /// - Atomic multi-slot state commits, cancellation, progress, and `StepYieldGate` boundaries.
    pub fn sample_streams<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, Vec<Tensor<'r>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        let res = self
            .sample_streams_inner(streams, false, sampler, cond, predict)
            .and_then(|outcome| match outcome {
                SampleOutcome::Completed(ts) => Ok(ts),
                SampleOutcome::Paused { .. } => Err(AuthorError::InvalidOp {
                    op: "Request::sample_streams".into(),
                    detail: "non-resumable sample_streams unexpectedly paused".into(),
                }),
            });
        Pending::ready(res)
    }

    /// Resumable variant of [`Request::sample_streams`] that checks [`Request::check_yield_at_step`]
    /// at each step boundary (`global_step`, `global_total` from [`MultiStreamSampler::with_step_window`])
    /// and returns [`SampleOutcome::Paused`] with all live stream tensors when a clean pause is
    /// requested (`cr-497`).
    pub fn sample_streams_resumable<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> Pending<'r, SampleOutcome<'r, Vec<Tensor<'r>>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        let res = self.sample_streams_inner(streams, true, sampler, cond, predict);
        Pending::ready(res)
    }

    fn sample_streams_inner<C, F>(
        &mut self,
        streams: Vec<Tensor<'r>>,
        resumable: bool,
        sampler: &MultiStreamSampler,
        cond: &C,
        predict: F,
    ) -> AuthorResult<SampleOutcome<'r, Vec<Tensor<'r>>>>
    where
        C: Bindings<'r>,
        F: for<'g> Fn(
            &Ops<'g>,
            &[Value<'g>],
            &Step<'g>,
            C::Values<'g>,
        ) -> AuthorResult<Vec<Option<Value<'g>>>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        if streams.is_empty() || streams.len() != sampler.num_streams() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "expected {} initial stream tensors, got {}",
                    sampler.num_streams(),
                    streams.len()
                ),
            });
        }
        for t in &streams {
            self.check_tensor("Request::sample_streams", t)?;
        }
        let base = sampler.base();
        if sampler.num_steps() == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: "multi-stream sampler has 0 steps".into(),
            });
        }
        if base.requires_noise() && base.noise_stream().is_none() {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "stochastic sampler {:?} requires with_noise(NoiseStream); refusing implicit seed 0",
                    base.kind()
                ),
            });
        }

        let stream_descs: Vec<TensorDesc> = streams.iter().map(|t| t.desc().clone()).collect();
        let cond_bound = self.collect_bound_inputs("Request::sample_streams", cond)?;
        let cond_descs: Vec<TensorDesc> = cond_bound.iter().map(Self::bound_input_desc).collect();
        let (cond_handles, cond_ephemeral) = self.materialize_bound_handles(&cond_bound)?;

        let mode = MultiStreamSampleMode {
            sampler,
            cond,
            predict,
            stream_descs,
        };
        self.run_sample_loop(
            &mode,
            streams,
            0,
            resumable,
            cond_descs,
            cond_handles,
            cond_ephemeral,
        )
    }

    /// Unified device-resident sampling loop backing both [`Request::sample`] and
    /// [`Request::sample_streams`] (plus their resumable `cr-497` variants).
    #[allow(clippy::too_many_arguments)]
    fn run_sample_loop<M: SampleMode<'r>>(
        &mut self,
        mode: &M,
        init_state_tensors: Vec<Tensor<'r>>,
        start_step: usize,
        resumable: bool,
        cond_descs: Vec<TensorDesc>,
        cond_handles: Vec<u64>,
        cond_ephemeral: Vec<u64>,
    ) -> AuthorResult<SampleOutcome<'r, M::Output>> {
        let state_count = init_state_tensors.len();
        let mut state_slot_ids = Vec::with_capacity(state_count);
        for t in &init_state_tensors {
            let state_res = self.host.borrow_mut().create_state(t.handle_id());
            match state_res {
                Ok((sid, _, _)) => state_slot_ids.push(sid),
                Err(e) => {
                    let mut h = self.host.borrow_mut();
                    for sid in state_slot_ids {
                        h.drop_state(sid);
                    }
                    drop(h);
                    self.release_ephemeral(&cond_ephemeral);
                    return Err(e);
                }
            }
        }
        let mut cur_state_tensors = init_state_tensors;
        let mut state_version: u64 = 0;

        let mut scalar_cache: HashMap<u32, u64> = HashMap::new();
        let mut i64_cache: HashMap<i64, u64> = HashMap::new();
        let mut tensor_table_cache: HashMap<(String, usize), u64> = HashMap::new();
        let vram_budget = self.host.borrow_mut().memory_phase(MemoryPhase::Inspect).vram_budget_bytes;
        let preupload_tensor_tables = vram_budget == 0 || vram_budget > 10 * 1024 * 1024 * 1024;

        let base = mode.base_sampler();
        let guidance_spec = mode.guidance_spec();
        let has_apg_mom = mode.has_apg_mom();
        let steps = mode.build_steps();

        // Pre-upload all step scalars ONCE before step 0 so resident steps perform 0 B H2D.
        let mut pre_sigma_h = Vec::with_capacity(steps.len());
        let mut pre_sigma_next_h = Vec::with_capacity(steps.len());
        let mut pre_dt_h = Vec::with_capacity(steps.len());
        let mut pre_ts_h = Vec::with_capacity(steps.len());
        let mut pre_extra_h: Vec<Vec<u64>> = Vec::with_capacity(steps.len());
        let pre_res: AuthorResult<()> = (|| {
            for (step_pos, s) in steps.iter().enumerate() {
                pre_sigma_h.push(cached_scalar_f32(&self.host, &mut scalar_cache, s.sigma())?);
                pre_sigma_next_h.push(cached_scalar_f32(
                    &self.host,
                    &mut scalar_cache,
                    s.sigma_next(),
                )?);
                pre_dt_h.push(cached_scalar_f32(&self.host, &mut scalar_cache, s.dt())?);
                pre_ts_h.push(cached_scalar_f32(
                    &self.host,
                    &mut scalar_cache,
                    s.timestep(),
                )?);
                pre_extra_h.push(mode.preupload_extra_step_scalars(
                    &self.host,
                    &mut scalar_cache,
                    step_pos,
                )?);
            }
            Ok(())
        })();

        let mut recorded_cases: Vec<SampleRecordedCase> = Vec::new();
        let mut apg_seen_guided = has_apg_mom
            && steps[..start_step]
                .iter()
                .any(|s| guidance_spec.as_ref().is_some_and(|(_, interval)| interval.contains(s)));
        let mut paused_at: Option<(usize, usize)> = None;

        let mut loop_res: AuthorResult<()> = pre_res;
        if loop_res.is_ok() {
            loop_res = (|| -> AuthorResult<()> {
                let extra_scalars_len = mode.extra_step_scalars_len();
                let scalar_f32_desc = TensorDesc::contiguous(Vec::new(), DType::F32);
                for (step_pos, step_info) in steps.iter().enumerate().skip(start_step) {
                    self.check_cancelled()?;

                    let is_guided = guidance_spec
                        .as_ref()
                        .is_some_and(|(_, interval)| interval.contains(step_info));
                    let is_terminal = base.is_step_terminal(step_info);
                    let apg_first = has_apg_mom && is_guided && !apg_seen_guided;

                    let case_idx = if let Some(idx) = recorded_cases
                        .iter()
                        .position(|c| c.matches(step_info, is_guided, is_terminal, apg_first))
                    {
                        idx
                    } else {
                        let fixed = mode.fixed_input_descs(
                            state_count,
                            &scalar_f32_desc,
                            &cond_descs,
                        );
                        let descs: Vec<(&str, TensorDesc)> = fixed
                            .iter()
                            .map(|(n, d)| (n.as_str(), d.clone()))
                            .collect();

                        let mut captured_facts = StepFactReads::default();
                        let mut captured_auto_i64 = BTreeMap::<ValId, i64>::new();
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
                                    let (outs, facts, auto_i64) = mode.record_step_body(
                                        ops,
                                        vals,
                                        step_info,
                                        is_guided,
                                        is_terminal,
                                        apg_first,
                                        state_count,
                                    )?;
                                    captured_facts = facts;
                                    captured_auto_i64 = auto_i64;
                                    Ok(outs)
                                },
                            )?
                        };

                        mode.validate_outputs(&graph, state_count)?;

                        let matched_index = captured_facts.read_index.then_some(step_info.index());
                        let matched_regime =
                            captured_facts.read_regime.then_some(step_info.regime());
                        let matched_stream_active = (captured_facts.read_stream_active_mask != 0)
                            .then_some(
                                step_info.stream_active_mask()
                                    & captured_facts.read_stream_active_mask,
                            );
                        let matched_guided = captured_facts.read_guided.then_some(is_guided);
                        let matched_terminal = captured_facts.read_terminal.then_some(is_terminal);
                        let matched_zero_init = captured_facts
                            .read_zero_init
                            .map(|zi| step_info.index() < (zi as usize));
                        let matched_apg_first = has_apg_mom.then_some(apg_first);

                        let case = SampleRecordedCase {
                            graph,
                            facts: captured_facts,
                            auto_i64_inputs: captured_auto_i64,
                            matched_index,
                            matched_regime,
                            matched_stream_active,
                            matched_guided,
                            matched_terminal,
                            matched_zero_init,
                            matched_apg_first,
                        };

                        // Pre-upload any newly discovered auto_i64 and dynamic table/tensor rows
                        // ONLY for remaining steps that actually match this recorded case.
                        for &val in case.auto_i64_inputs.values() {
                            let _ = cached_scalar_i64(&self.host, &mut i64_cache, val)?;
                        }
                        let mut sim_apg_seen = apg_seen_guided;
                        let mut matching_steps: Vec<&StepInfo> = Vec::new();
                        for s in &steps[step_pos..] {
                            let s_guided = guidance_spec
                                .as_ref()
                                .is_some_and(|(_, interval)| interval.contains(s));
                            let s_terminal = base.is_step_terminal(s);
                            let s_apg_first = has_apg_mom && s_guided && !sim_apg_seen;
                            if has_apg_mom && s_guided {
                                sim_apg_seen = true;
                            }
                            if case.matches(s, s_guided, s_terminal, s_apg_first) {
                                matching_steps.push(s);
                            }
                        }
                        for dyn_in in &case.facts.dynamic_inputs {
                            match dyn_in {
                                DynamicStepInput::Table { name, .. } => {
                                    for s in &matching_steps {
                                        let val = resolve_sample_table(
                                            base,
                                            guidance_spec.as_ref().map(|(g, _)| *g),
                                            name,
                                            s.index(),
                                        )?;
                                        let _ =
                                            cached_scalar_f32(&self.host, &mut scalar_cache, val)?;
                                    }
                                }
                                DynamicStepInput::Tensor { name, .. } => {
                                    if preupload_tensor_tables {
                                        for s in &matching_steps {
                                            let key = (name.clone(), s.index());
                                            if !tensor_table_cache.contains_key(&key) {
                                                let ht = base
                                                    .resolve_tensor_table(name, s.index())?
                                                    .clone();
                                                let (hid, _, _) = self
                                                    .host
                                                    .borrow_mut()
                                                    .import_host_tensor(ht)?;
                                                tensor_table_cache.insert(key, hid);
                                            }
                                        }
                                    }
                                }
                                DynamicStepInput::Noise(_) => {}
                            }
                        }

                        recorded_cases.push(case);
                        recorded_cases.len() - 1
                    };

                    let first_cond = state_count + 4 + extra_scalars_len;
                    let case = &mut recorded_cases[case_idx];
                    let stay = self.inputs_in_place(&case.graph, first_cond, &cond_handles);
                    if stay != case.graph.in_place {
                        case.graph = case.graph.clone().with_in_place(stay).with_room_beside();
                    }
                    let case = &recorded_cases[case_idx];
                    let base_dynamic = first_cond + cond_handles.len();
                    let mut in_handles = Vec::with_capacity(case.graph.inputs.len());
                    {
                        let h = self.host.borrow();
                        for &sid in &state_slot_ids {
                            in_handles.push(h.state_handle(sid, state_version)?);
                        }
                    }
                    in_handles.push(pre_sigma_h[step_pos]);
                    in_handles.push(pre_sigma_next_h[step_pos]);
                    in_handles.push(pre_dt_h[step_pos]);
                    in_handles.push(pre_ts_h[step_pos]);
                    in_handles.extend_from_slice(&pre_extra_h[step_pos]);
                    in_handles.extend_from_slice(&cond_handles);

                    let dyn_by_val: HashMap<ValId, &DynamicStepInput> = case
                        .facts
                        .dynamic_inputs
                        .iter()
                        .map(|d| (d.val_id(), d))
                        .collect();
                    let mut step_ephemeral_handles = Vec::new();
                    let build_res: AuthorResult<()> = (|| {
                        for &vid in &case.graph.inputs[base_dynamic..] {
                            if let Some(&auto_v) = case.auto_i64_inputs.get(&vid) {
                                in_handles.push(cached_scalar_i64(
                                    &self.host,
                                    &mut i64_cache,
                                    auto_v,
                                )?);
                                continue;
                            }
                            let Some(&dyn_in) = dyn_by_val.get(&vid) else {
                                return Err(AuthorError::InvalidOp {
                                    op: mode.op_name().into(),
                                    detail: format!("unmatched dynamic sample graph input {vid:?}"),
                                });
                            };
                            match dyn_in {
                                DynamicStepInput::Table { name, .. } => {
                                    let val = resolve_sample_table(
                                        base,
                                        guidance_spec.as_ref().map(|(g, _)| *g),
                                        name,
                                        step_info.index(),
                                    )?;
                                    in_handles.push(cached_scalar_f32(
                                        &self.host,
                                        &mut scalar_cache,
                                        val,
                                    )?);
                                }
                                DynamicStepInput::Tensor { name, .. } => {
                                    let key = (name.clone(), step_info.index());
                                    let hid = if let Some(&existing) = tensor_table_cache.get(&key)
                                    {
                                        existing
                                    } else {
                                        let ht = base
                                            .resolve_tensor_table(name, step_info.index())?
                                            .clone();
                                        let (new_hid, _, _) =
                                            self.host.borrow_mut().import_host_tensor(ht)?;
                                        if preupload_tensor_tables {
                                            tensor_table_cache.insert(key, new_hid);
                                        } else {
                                            step_ephemeral_handles.push(new_hid);
                                        }
                                        new_hid
                                    };
                                    in_handles.push(hid);
                                }
                                DynamicStepInput::Noise(req) => {
                                    let noise_stream = base.noise_stream().ok_or_else(|| {
                                        AuthorError::InvalidOp {
                                            op: mode.op_name().into(),
                                            detail: "Step::noise requires with_noise(NoiseStream); refusing implicit seed 0".into(),
                                        }
                                    })?;
                                    let spec = noise_stream.step_spec(
                                        req.slot,
                                        step_info.schedule_index(),
                                        req.stage,
                                        &req.shape,
                                        req.dtype,
                                    );
                                    let (nhid, _, _) = self.host.borrow_mut().create_noise(&spec)?;
                                    step_ephemeral_handles.push(nhid);
                                    in_handles.push(nhid);
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(err) = build_res {
                        let mut h = self.host.borrow_mut();
                        for eh in step_ephemeral_handles {
                            h.release_handle(eh);
                        }
                        return Err(err);
                    }

                    let run_res = self
                        .host
                        .borrow_mut()
                        .run_graph_handles(&case.graph, &in_handles);
                    let outs = match run_res {
                        Ok(outs) => {
                            // Synchronize device compute completion per denoising step BEFORE
                            // releasing step ephemerals or emitting `on_progress` so resident
                            // CUDA Graph replays (e.g. MiniMax-H3 `nvfp4` fitting in 16 GiB
                            // VRAM without CPU-offload layer sync) report true per-step GPU
                            // completion and never trip `busy_without_progress_timeout`.
                            if let Err(err) = self.host.borrow_mut().sync_compute() {
                                let mut h = self.host.borrow_mut();
                                for eh in step_ephemeral_handles {
                                    h.release_handle(eh);
                                }
                                let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
                                h.abort_state_group(&state_slot_ids, &tentative_ids);
                                return Err(err);
                            }
                            let mut h = self.host.borrow_mut();
                            for eh in step_ephemeral_handles {
                                h.release_handle(eh);
                            }
                            outs
                        }
                        Err(err) => {
                            let mut h = self.host.borrow_mut();
                            for eh in step_ephemeral_handles {
                                h.release_handle(eh);
                            }
                            h.abort_state_group(&state_slot_ids, &[]);
                            return Err(err);
                        }
                    };

                    let tentative_ids: Vec<u64> = outs.iter().map(|r| r.0).collect();
                    let updates: Vec<(u64, u64, u64)> = state_slot_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &sid)| (sid, state_version, outs[i].0))
                        .collect();
                    let commit_res = self.host.borrow_mut().commit_state_group(&updates, None);
                    let new_versions = match commit_res {
                        Ok(vs) => vs,
                        Err(err) => {
                            self.host
                                .borrow_mut()
                                .abort_state_group(&state_slot_ids, &tentative_ids);
                            return Err(err);
                        }
                    };

                    cur_state_tensors = outs
                        .into_iter()
                        .map(|rec| self.wrap_tensor(rec, None))
                        .collect();
                    state_version = new_versions[0];
                    if has_apg_mom && is_guided {
                        apg_seen_guided = true;
                    }
                    self.host.borrow_mut().reclaim_dropped_handles();

                    let global_step = base.global_step_index(step_pos);
                    let global_total = base.global_total_steps();
                    if let Some(stage) = base.progress_stage() {
                        self.sampled(global_step.saturating_add(1), global_total, stage, resumable);
                    }
                    if resumable
                        && self.check_yield_at_step(global_step, global_total)?
                            == YieldCheck::YieldNow
                    {
                        paused_at = Some((global_step.saturating_add(1), global_total));
                        break;
                    }
                    let _ = self
                        .host
                        .borrow_mut()
                        .maybe_yield_step(global_step, global_total)?;
                }
                Ok(())
            })();
        }

        // Retire temporary writer slots, cached scalars/tensor rows, and conditioning ephemerals
        // while keeping the committed state tensor(s) alive.
        {
            let mut h = self.host.borrow_mut();
            for sid in state_slot_ids {
                h.drop_state(sid);
            }
            for (_, hid) in scalar_cache {
                h.release_handle(hid);
            }
            for (_, hid) in i64_cache {
                h.release_handle(hid);
            }
            for (_, hid) in tensor_table_cache {
                h.release_handle(hid);
            }
        }
        self.release_ephemeral(&cond_ephemeral);

        if let Err(err) = loop_res {
            drop(cur_state_tensors);
            self.host.borrow_mut().reclaim_dropped_handles();
            return Err(err);
        }
        if let Some((next_step, total_steps)) = paused_at {
            self.host.borrow_mut().reclaim_dropped_handles();
            return Ok(SampleOutcome::Paused {
                state_tensors: cur_state_tensors,
                next_step,
                total_steps,
            });
        }

        let completed = mode.finish_completed(cur_state_tensors)?;
        self.host.borrow_mut().reclaim_dropped_handles();
        Ok(SampleOutcome::Completed(completed))
    }

}

trait SampleMode<'r> {
    type Output;

    fn op_name(&self) -> &'static str;
    fn base_sampler(&self) -> &Sampler;
    fn guidance_spec(&self) -> Option<(Guidance, Interval)>;
    fn has_apg_mom(&self) -> bool;
    fn build_steps(&self) -> Vec<StepInfo>;
    fn extra_step_scalars_len(&self) -> usize;
    fn preupload_extra_step_scalars(
        &self,
        host: &SharedHost<'_>,
        scalar_cache: &mut HashMap<u32, u64>,
        step_pos: usize,
    ) -> AuthorResult<Vec<u64>>;
    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)>;
    #[allow(clippy::too_many_arguments)]
    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        is_guided: bool,
        is_terminal: bool,
        apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)>;
    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()>;
    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output>;
}

struct SingleStreamSampleMode<'m, C, F> {
    sampler: &'m Sampler,
    cond: &'m C,
    predict: F,
    guidance_spec: Option<(Guidance, Interval)>,
    hist_len: usize,
    has_apg_mom: bool,
    latent_desc: TensorDesc,
    f32_desc: TensorDesc,
}

impl<'r, 'm, C, F> SampleMode<'r> for SingleStreamSampleMode<'m, C, F>
where
    C: Conditioning<'r>,
    F: for<'g> Fn(&Ops<'g>, Value<'g>, &Step<'g>, C::Values<'g>) -> AuthorResult<C::Pred<'g>>,
{
    type Output = Tensor<'r>;

    fn op_name(&self) -> &'static str {
        "Request::sample"
    }

    fn base_sampler(&self) -> &Sampler {
        self.sampler
    }

    fn guidance_spec(&self) -> Option<(Guidance, Interval)> {
        self.guidance_spec.clone()
    }

    fn has_apg_mom(&self) -> bool {
        self.has_apg_mom
    }

    fn build_steps(&self) -> Vec<StepInfo> {
        self.sampler.steps().collect()
    }

    fn extra_step_scalars_len(&self) -> usize {
        0
    }

    fn preupload_extra_step_scalars(
        &self,
        _host: &SharedHost<'_>,
        _scalar_cache: &mut HashMap<u32, u64>,
        _step_pos: usize,
    ) -> AuthorResult<Vec<u64>> {
        Ok(Vec::new())
    }

    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)> {
        let mut out = Vec::with_capacity(state_count + 4 + cond_descs.len());
        out.push(("x".to_owned(), self.latent_desc.clone()));
        for hi in 0..self.hist_len {
            out.push((format!("hist_{hi}"), self.f32_desc.clone()));
        }
        if self.has_apg_mom {
            out.push(("apg_mom".to_owned(), self.f32_desc.clone()));
        }
        for name in ["sigma", "sigma_next", "dt", "timestep"] {
            out.push((name.to_owned(), scalar_f32_desc.clone()));
        }
        for (ci, cd) in cond_descs.iter().enumerate() {
            out.push((format!("cond_{ci}"), cd.clone()));
        }
        out
    }

    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        is_guided: bool,
        is_terminal: bool,
        apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)> {
        let base_step = state_count;
        let base_cond = base_step + 4;
        let x_val = vals[0];
        let hist_vals = &vals[1..1 + self.hist_len];
        let apg_in_val = self.has_apg_mom.then(|| vals[1 + self.hist_len]);
        let st = Step::for_sample_recording(
            step_info.clone(),
            vals[base_step],
            vals[base_step + 1],
            vals[base_step + 2],
            vals[base_step + 3],
            is_guided,
            is_terminal,
            ops.input_recorder(),
        );
        let guidance_for_rec = self.guidance_spec.as_ref().map(|(g, _)| *g);
        // APG momentum chains across multi-stage evaluations (e.g. Heun).
        let apg_cell = RefCell::new(if apg_first { None } else { apg_in_val });
        let (next_x, next_hist) = self.sampler.integrate_op(
            ops,
            &st,
            x_val,
            hist_vals,
            |stage_st, cur_x| {
                let mut stage_ctx = BindContext::new(
                    &vals[base_cond..],
                    Some(ops.input_recorder()),
                    None,
                );
                let stage_cond = self.cond.bind_values(&mut stage_ctx);
                let raw_pred = (self.predict)(ops, cur_x, stage_st, stage_cond)?;
                let preds = C::into_preds(raw_pred);
                let pred_val = match guidance_for_rec {
                    Some(g) => {
                        let prev_m = *apg_cell.borrow();
                        let (guided_v, next_m) = g.apply_op(ops, stage_st, preds, prev_m)?;
                        *apg_cell.borrow_mut() = next_m;
                        guided_v
                    }
                    None => {
                        if preds.uncond.is_some() {
                            return Err(AuthorError::InvalidOp {
                                op: "Request::sample".into(),
                                detail: "unguided conditioning returned an uncond prediction"
                                    .into(),
                            });
                        }
                        preds.cond
                    }
                };
                Ok(Prediction::from_kind(self.sampler.predicts(), pred_val))
            },
        )?;
        if next_hist.len() != self.hist_len {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "sampler returned {} history tensors, expected {}",
                    next_hist.len(),
                    self.hist_len
                ),
            });
        }
        let facts = st.facts_snapshot();
        let auto_i64 = ops.input_recorder().auto_i64_inputs();
        let mut outs = Vec::with_capacity(state_count);
        outs.push(next_x);
        outs.extend(next_hist);
        if let Some(fallback_m) = apg_in_val {
            let final_m = apg_cell.into_inner().unwrap_or(fallback_m);
            outs.push(final_m);
        }
        Ok((outs, facts, auto_i64))
    }

    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()> {
        if graph.outputs.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: format!(
                    "sample graph produced {} outputs, expected {state_count}",
                    graph.outputs.len()
                ),
            });
        }
        let out0_desc = graph.value_desc(graph.outputs[0]).ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::sample".into(),
            detail: "missing next latent descriptor".into(),
        })?;
        if *out0_desc != self.latent_desc {
            return Err(AuthorError::InvalidShape {
                op: "Request::sample".into(),
                detail: format!("sample output {out0_desc:?} != latent {:?}", self.latent_desc),
            });
        }
        Ok(())
    }

    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output> {
        cur_state_tensors
            .into_iter()
            .next()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::sample".into(),
                detail: "missing final denoised latent".into(),
            })
    }
}

struct MultiStreamSampleMode<'m, C, F> {
    sampler: &'m MultiStreamSampler,
    cond: &'m C,
    predict: F,
    stream_descs: Vec<TensorDesc>,
}

impl<'r, 'm, C, F> SampleMode<'r> for MultiStreamSampleMode<'m, C, F>
where
    C: Bindings<'r>,
    F: for<'g> Fn(
        &Ops<'g>,
        &[Value<'g>],
        &Step<'g>,
        C::Values<'g>,
    ) -> AuthorResult<Vec<Option<Value<'g>>>>,
{
    type Output = Vec<Tensor<'r>>;

    fn op_name(&self) -> &'static str {
        "Request::sample_streams"
    }

    fn base_sampler(&self) -> &Sampler {
        self.sampler.base()
    }

    fn guidance_spec(&self) -> Option<(Guidance, Interval)> {
        None
    }

    fn has_apg_mom(&self) -> bool {
        false
    }

    fn build_steps(&self) -> Vec<StepInfo> {
        self.sampler
            .base()
            .steps()
            .enumerate()
            .map(|(i, s)| s.with_stream_active_mask(self.sampler.stream_active_mask(i)))
            .collect()
    }

    fn extra_step_scalars_len(&self) -> usize {
        self.stream_descs.len()
    }

    fn preupload_extra_step_scalars(
        &self,
        host: &SharedHost<'_>,
        scalar_cache: &mut HashMap<u32, u64>,
        step_pos: usize,
    ) -> AuthorResult<Vec<u64>> {
        let mut per_stream = Vec::with_capacity(self.stream_descs.len());
        for sched in self.sampler.stream_schedules() {
            let dt_k = sched.dt_at(step_pos)?;
            per_stream.push(cached_scalar_f32(host, scalar_cache, dt_k)?);
        }
        Ok(per_stream)
    }

    fn fixed_input_descs(
        &self,
        state_count: usize,
        scalar_f32_desc: &TensorDesc,
        cond_descs: &[TensorDesc],
    ) -> Vec<(String, TensorDesc)> {
        let mut out = Vec::with_capacity(state_count + 4 + state_count + cond_descs.len());
        for (k, sd) in self.stream_descs.iter().enumerate() {
            out.push((format!("x_{k}"), sd.clone()));
        }
        for name in ["sigma", "sigma_next", "dt", "timestep"] {
            out.push((name.to_owned(), scalar_f32_desc.clone()));
        }
        for k in 0..state_count {
            out.push((format!("stream_dt_{k}"), scalar_f32_desc.clone()));
        }
        for (ci, cd) in cond_descs.iter().enumerate() {
            out.push((format!("cond_{ci}"), cd.clone()));
        }
        out
    }

    fn record_step_body<'g>(
        &self,
        ops: &Ops<'g>,
        vals: &[Value<'g>],
        step_info: &StepInfo,
        _is_guided: bool,
        is_terminal: bool,
        _apg_first: bool,
        state_count: usize,
    ) -> AuthorResult<(Vec<Value<'g>>, StepFactReads, BTreeMap<ValId, i64>)> {
        let base_step = state_count;
        let base_stream_dt = base_step + 4;
        let base_cond = base_stream_dt + state_count;
        let cur_xs = &vals[0..state_count];
        let dt_vals = &vals[base_stream_dt..base_stream_dt + state_count];
        let st = Step::for_sample_recording(
            step_info.clone(),
            vals[base_step],
            vals[base_step + 1],
            vals[base_step + 2],
            vals[base_step + 3],
            false,
            is_terminal,
            ops.input_recorder(),
        );
        let mut cond_ctx = BindContext::new(&vals[base_cond..], Some(ops.input_recorder()), None);
        let cond_vals = self.cond.bind_values(&mut cond_ctx);
        let preds = (self.predict)(ops, cur_xs, &st, cond_vals)?;
        if preds.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "predict returned {} stream predictions, expected {state_count}",
                    preds.len()
                ),
            });
        }
        let mut outs = Vec::with_capacity(state_count);
        for k in 0..state_count {
            outs.push(apply_stream_euler_update_op(
                ops, cur_xs[k], preds[k], dt_vals[k],
            )?);
        }
        let facts = st.facts_snapshot();
        let auto_i64 = ops.input_recorder().auto_i64_inputs();
        Ok((outs, facts, auto_i64))
    }

    fn validate_outputs(&self, graph: &OpGraph, state_count: usize) -> AuthorResult<()> {
        if graph.outputs.len() != state_count {
            return Err(AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!(
                    "sample_streams graph produced {} outputs, expected {state_count}",
                    graph.outputs.len()
                ),
            });
        }
        for (k, &out_vid) in graph.outputs.iter().enumerate() {
            let out_desc = graph.value_desc(out_vid).ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::sample_streams".into(),
                detail: format!("missing output descriptor for stream {k}"),
            })?;
            if *out_desc != self.stream_descs[k] {
                return Err(AuthorError::InvalidShape {
                    op: "Request::sample_streams".into(),
                    detail: format!(
                        "stream {k} output {out_desc:?} != initial {:?}",
                        self.stream_descs[k]
                    ),
                });
            }
        }
        Ok(())
    }

    fn finish_completed(&self, cur_state_tensors: Vec<Tensor<'r>>) -> AuthorResult<Self::Output> {
        Ok(cur_state_tensors)
    }
}


fn cached_scalar_f32(
    host: &SharedHost<'_>,
    cache: &mut HashMap<u32, u64>,
    value: f32,
) -> AuthorResult<u64> {
    let bits = value.to_bits();
    if let Some(&hid) = cache.get(&bits) {
        return Ok(hid);
    }
    let (hid, _, _) = host.borrow_mut().create_scalar_f32(value)?;
    cache.insert(bits, hid);
    Ok(hid)
}

fn cached_scalar_i64(
    host: &SharedHost<'_>,
    cache: &mut HashMap<i64, u64>,
    value: i64,
) -> AuthorResult<u64> {
    if let Some(&hid) = cache.get(&value) {
        return Ok(hid);
    }
    let (hid, _, _) = host.borrow_mut().create_scalar_i64(value)?;
    cache.insert(value, hid);
    Ok(hid)
}

fn resolve_sample_table(
    sampler: &Sampler,
    guidance: Option<Guidance>,
    name: &str,
    step_index: usize,
) -> AuthorResult<f32> {
    match (name, guidance) {
        (
            "__guidance_scale",
            Some(
                Guidance::Cfg { scale }
                | Guidance::CfgZeroStar { scale, .. }
                | Guidance::Apg { scale, .. },
            ),
        ) => Ok(scale),
        (
            "__guidance_scale_minus_1",
            Some(
                Guidance::Cfg { scale }
                | Guidance::CfgZeroStar { scale, .. }
                | Guidance::Apg { scale, .. },
            ),
        ) => Ok(scale - 1.0),
        ("__apg_momentum", Some(Guidance::Apg { momentum, .. })) => Ok(momentum),
        ("__apg_norm_threshold", Some(Guidance::Apg { norm_threshold, .. })) => Ok(norm_threshold),
        _ => sampler.resolve_table_value(name, step_index),
    }
}
