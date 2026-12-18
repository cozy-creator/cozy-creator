//! The order this machine offers its ready runs in (xs-047; Owner decision 2026-12-10):
//! warm-aware model affinity with bounded-starvation coalescing.
//!
//! - Non-job calls (a call sharing a GPU an ancestor holds, or on none) always come first in root
//!   order so orchestrators never deadlock.
//! - When starting a new turn on an idle GPU, prefer a ready job whose model is already resident
//!   on GPU (`warm`) so submitting `[B_1, A_2]` while `A` sits warm runs `A_2` first with zero
//!   eviction.
//! - While serving a model's turn, later arrivals for that same model coalesce into the turn so
//!   staggered mixed bursts (`A_1`, then `[B_1, A_2, C_1, B_2, D_1, A_3, C_2]`) minimize total
//!   model swaps (`A → B → C → D`, 3 swaps instead of 5–7).
//! - Strict starvation caps (`max_coalesce_batch = 4`, `max_starve_skips = 4`,
//!   `max_starve_age = 60s`) guarantee that no waiting job of another model can ever starve under
//!   a continuous stream of same-model arrivals or slow jobs.
use crate::{journal::Execution, sealed_vault::RunKey};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

/// Maximum consecutive jobs coalesced into a single model's turn while another model waits.
pub(crate) const DEFAULT_MAX_COALESCE_BATCH: usize = 4;
/// Maximum number of times younger jobs of other models may overtake a waiting job before it
/// forces a turn switch.
pub(crate) const DEFAULT_MAX_STARVE_SKIPS: usize = 4;
/// Maximum wall-clock wait duration before the oldest waiting job of another model forces a turn
/// switch (prevents starvation behind long video/diffusion jobs).
pub(crate) const DEFAULT_MAX_STARVE_AGE: Duration = Duration::from_secs(60);

/// One ready run participating in a machine-wide dispatch pass, tagged with its explicit vault
/// scope, root acceptance timestamp (for cross-scope seniority), and effective GPU width.
pub(crate) struct QueuedRun {
    pub(crate) scope: Option<String>,
    pub(crate) record: Execution,
    pub(crate) root_accepted_at_ms: u64,
    pub(crate) width: usize,
}

impl QueuedRun {
    pub(crate) fn key(&self) -> RunKey {
        RunKey::new(self.scope.clone(), &self.record.id)
    }

    pub(crate) fn order_key(&self) -> (u64, u64) {
        (self.root_accepted_at_ms, self.record.root_seq())
    }

    #[cfg(test)]
    fn unscoped(record: Execution) -> Self {
        let width = (record.invocation.degree as usize).max(1);
        let root_accepted_at_ms = record.accepted_at_ms;
        Self {
            scope: None,
            record,
            root_accepted_at_ms,
            width,
        }
    }
}

/// Maximum consecutive interactive overtakes while at least one background job waits before a
/// waiting background job is guaranteed the next slot (`cl-1414` SC-10, Owner decision 2026-12-18).
pub(crate) const DEFAULT_MAX_INTERACTIVE_CONSECUTIVE: usize = 4;
/// Maximum wall-clock wait duration before a waiting background job bypasses incoming interactive
/// requests (`cl-1414` SC-10, Owner decision 2026-12-18).
pub(crate) const DEFAULT_INTERACTIVE_STARVE_AGE: Duration = Duration::from_secs(120);

/// Whether `record` waits its turn as a job: a root, or a call on a GPU of its own (an orchestrator's, whose root holds none) in its
/// root's place, so a later run's call never goes ahead of an earlier run about to start (cl-1077). One sharing its family's GPU, or
/// on none, goes first.
pub(crate) fn job(record: &Execution) -> bool {
    record.invocation.parent.is_empty() || (record.invocation.degree > 0 && record.invocation.family.is_empty())
}

/// Whether `record` is a live user-blocked interactive request (`xs-262`, Owner decision 2026-12-17).
fn is_interactive(record: &Execution) -> bool {
    record.invocation.priority.is_interactive()
}

pub(crate) struct Queue {
    turn: Option<Turn>,
    /// Most recently started model and its consecutive served count (used so an unstarted cold
    /// turn yields back to a staggered warm arrival ONLY while within `max_coalesce_batch`).
    last_started: Option<(String, usize)>,
    /// Per-model consecutive warm-promoted starts while other models wait (used by multi-GPU
    /// `order_multi_gpu` so no single model monopolizes a warm GPU beyond `max_coalesce_batch`).
    per_model_served: HashMap<String, usize>,
    /// Each ready job's `((root_accepted_at_ms, root_seq), effective_width, model)` from the most
    /// recent `order` pass, keyed by scope-qualified `RunKey`.
    models: HashMap<RunKey, ((u64, u64), usize, String)>,
    /// How many times a younger job of another model started while this job was waiting.
    skips: HashMap<RunKey, usize>,
    /// First instant each currently waiting job was observed in the ready queue.
    waiting_since: HashMap<RunKey, Instant>,
    /// Waiting job keys tagged `RequestPriority::Interactive` from the most recent `order` pass.
    interactive_ids: HashSet<RunKey>,
    /// Consecutive interactive starts that overtook waiting background work (`cl-1414` SC-10).
    interactive_consecutive: usize,
    max_coalesce_batch: usize,
    max_starve_skips: usize,
    max_starve_age: Duration,
    max_interactive_consecutive: usize,
    interactive_starve_age: Duration,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            turn: None,
            last_started: None,
            per_model_served: HashMap::new(),
            models: HashMap::new(),
            skips: HashMap::new(),
            waiting_since: HashMap::new(),
            interactive_ids: HashSet::new(),
            interactive_consecutive: 0,
            max_coalesce_batch: DEFAULT_MAX_COALESCE_BATCH,
            max_starve_skips: DEFAULT_MAX_STARVE_SKIPS,
            max_starve_age: DEFAULT_MAX_STARVE_AGE,
            max_interactive_consecutive: DEFAULT_MAX_INTERACTIVE_CONSECUTIVE,
            interactive_starve_age: DEFAULT_INTERACTIVE_STARVE_AGE,
        }
    }
}

/// One model's active coalesced turn.
struct Turn {
    model: String,
    /// Number of jobs started in this turn.
    served: usize,
    started: bool,
    /// Set when this turn was chosen because the previous model hit the batch or starvation cap,
    /// so an unstarted cold turn will NOT yield back to the capped model.
    cap_rotated_from: Option<String>,
}

impl Queue {
    #[cfg(test)]
    fn with_caps(max_coalesce_batch: usize, max_starve_skips: usize, max_starve_age: Duration) -> Self {
        Self {
            max_coalesce_batch: max_coalesce_batch.max(1),
            max_starve_skips: max_starve_skips.max(1),
            max_starve_age,
            ..Self::default()
        }
    }

    /// `ready` (by root acceptance) in offer order; `warm` names constructions currently resident
    /// on GPU; `model` names a job's model.
    pub(crate) fn order_scoped(
        &mut self,
        ready: Vec<QueuedRun>,
        warm: &HashSet<String>,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        self.order_scoped_at(ready, warm, Instant::now(), model)
    }

    /// Per-GPU affinity-aware ordering for multi-GPU pods (`#4474`, `Codex §5/§6`):
    /// - When `gpu_count <= 1`, delegates directly to single-GPU [`Self::order_scoped`].
    /// - When `gpu_count > 1`, matches each currently free GPU `d` in `free_gpus` to a waiting
    ///   job whose model is already warm on `d` (`warm_by_gpu[d]`) before spreading distinct cold
    ///   models onto remaining cold free GPUs (strictly work-conserving, enforcing
    ///   `max_coalesce_batch` / `max_starve_skips` / `max_starve_age` even within a single pass).
    pub(crate) fn order_multi_gpu_scoped(
        &mut self,
        ready: Vec<QueuedRun>,
        gpu_count: usize,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        if gpu_count <= 1 {
            let warm: HashSet<String> = warm_by_gpu
                .values()
                .flat_map(|set| set.iter().cloned())
                .collect();
            return self.order_scoped(ready, &warm, model);
        }
        self.order_multi_gpu_scoped_at(ready, free_gpus, warm_by_gpu, Instant::now(), model)
    }

    #[cfg(test)]
    pub(crate) fn order(
        &mut self,
        ready: Vec<Execution>,
        warm: &HashSet<String>,
        mut model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        self.order_at(ready, warm, Instant::now(), |e| model(e))
    }

    #[cfg(test)]
    fn order_at(
        &mut self,
        ready: Vec<Execution>,
        warm: &HashSet<String>,
        now: Instant,
        mut model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        self.order_scoped_at(
            ready.into_iter().map(QueuedRun::unscoped).collect(),
            warm,
            now,
            |item| model(&item.record),
        )
        .into_iter()
        .map(|item| item.record)
        .collect()
    }

    #[cfg(test)]
    pub(crate) fn order_multi_gpu(
        &mut self,
        ready: Vec<Execution>,
        gpu_count: usize,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        mut model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        self.order_multi_gpu_scoped(
            ready.into_iter().map(QueuedRun::unscoped).collect(),
            gpu_count,
            free_gpus,
            warm_by_gpu,
            |item| model(&item.record),
        )
        .into_iter()
        .map(|item| item.record)
        .collect()
    }

    #[cfg(test)]
    fn order_multi_gpu_at(
        &mut self,
        ready: Vec<Execution>,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        now: Instant,
        mut model: impl FnMut(&Execution) -> String,
    ) -> Vec<Execution> {
        self.order_multi_gpu_scoped_at(
            ready.into_iter().map(QueuedRun::unscoped).collect(),
            free_gpus,
            warm_by_gpu,
            now,
            |item| model(&item.record),
        )
        .into_iter()
        .map(|item| item.record)
        .collect()
    }

    fn order_multi_gpu_scoped_at(
        &mut self,
        ready: Vec<QueuedRun>,
        free_gpus: &[usize],
        warm_by_gpu: &BTreeMap<usize, HashSet<String>>,
        now: Instant,
        mut model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        let mut non_jobs = Vec::new();
        let mut jobs = Vec::new();
        for item in ready {
            if job(&item.record) {
                jobs.push(item);
            } else {
                non_jobs.push(item);
            }
        }

        let mut models = HashMap::new();
        for item in &jobs {
            let key = item.key();
            let known = self
                .models
                .remove(&key)
                .filter(|(_, cached_w, _)| *cached_w == item.width)
                .map(|(_, _, m)| m)
                .unwrap_or_else(|| model(item));
            models.insert(key, (item.order_key(), item.width, known));
        }

        // Drop starvation bookkeeping for jobs no longer waiting in `ready`.
        self.skips.retain(|key, _| models.contains_key(key));
        self.waiting_since.retain(|key, _| models.contains_key(key));
        for key in models.keys() {
            self.waiting_since.entry(key.clone()).or_insert(now);
        }
        let waiting_models: HashSet<&str> = models.values().map(|(_, _, m)| m.as_str()).collect();
        self.per_model_served
            .retain(|m, _| waiting_models.contains(m.as_str()));

        let max_starve_skips = self.max_starve_skips;
        let max_starve_age = self.max_starve_age;
        let max_coalesce_batch = self.max_coalesce_batch;
        let waiting_since = &self.waiting_since;
        let is_starved = |key: &RunKey, skips_map: &HashMap<RunKey, usize>| -> bool {
            let skips = skips_map.get(key).copied().unwrap_or(0);
            let waited = waiting_since
                .get(key)
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since));
            skips >= max_starve_skips || waited >= max_starve_age
        };

        // Intra-pass hypothetical accounting (Codex §6): track skips and per-model consecutive
        // starts accumulated as jobs are chosen for free GPUs in THIS pass, so a single multi-GPU
        // pass never offers more than `max_starve_skips` / `max_coalesce_batch` overtakes ahead of
        // an older waiting job.
        let mut pass_skips = self.skips.clone();
        let mut pass_served = self.per_model_served.clone();
        let job_keys: Vec<RunKey> = jobs.iter().map(QueuedRun::key).collect();

        let record_hypothetical_start =
            |picked_idx: usize,
             picked: &[bool],
             pass_skips: &mut HashMap<RunKey, usize>,
             pass_served: &mut HashMap<String, usize>| {
                if is_interactive(&jobs[picked_idx].record) {
                    return;
                }
                let picked_key = &job_keys[picked_idx];
                let (picked_order, _, picked_model) = &models[picked_key];
                let mut other_model_waiting = false;
                for (i, other_key) in job_keys.iter().enumerate() {
                    if picked[i] || is_interactive(&jobs[i].record) {
                        continue;
                    }
                    let (other_order, _, other_model) = &models[other_key];
                    if other_model != picked_model {
                        other_model_waiting = true;
                        if *other_order < *picked_order {
                            let entry = pass_skips.entry(other_key.clone()).or_insert(0);
                            *entry = entry.saturating_add(1);
                        }
                    }
                }
                if other_model_waiting {
                    pass_served
                        .retain(|m, count| m == picked_model || *count < max_coalesce_batch);
                    let entry = pass_served.entry(picked_model.clone()).or_insert(0);
                    *entry = entry.saturating_add(1);
                } else {
                    pass_served.clear();
                }
                pass_skips.remove(picked_key);
            };

        let mut picked = vec![false; jobs.len()];
        let mut selected: Vec<usize> = Vec::new();
        let mut avail_gpus: Vec<usize> = free_gpus.to_vec();
        avail_gpus.sort_unstable();
        avail_gpus.dedup();
        let mut picked_models: HashSet<String> = HashSet::new();

        let consume_gpus = |avail: &mut Vec<usize>, need: usize, target_model: &str| {
            let take = need.min(avail.len());
            for _ in 0..take {
                let pos = avail
                    .iter()
                    .position(|d| warm_by_gpu.get(d).is_some_and(|w| w.contains(target_model)))
                    .or_else(|| {
                        avail
                            .iter()
                            .position(|d| warm_by_gpu.get(d).is_none_or(HashSet::is_empty))
                    })
                    .unwrap_or(avail.len() - 1);
                avail.remove(pos);
            }
        };

        // 0. Interactive priority with starvation cap (`cl-1414` SC-10, Owner decision 2026-12-18):
        //    live user-blocked interactive LLM/VLM calls admit ahead of queued background renders
        //    UNLESS a waiting background job has hit `max_interactive_consecutive` overtakes or
        //    `interactive_starve_age`, in which case the oldest starved background job takes the
        //    next slot ahead of interactive arrivals so background work always advances.
        let mut interactive_ids = HashSet::new();
        for (idx, item) in jobs.iter().enumerate() {
            if is_interactive(&item.record) {
                interactive_ids.insert(job_keys[idx].clone());
            }
        }
        let is_bg_interactive_starved = |key: &RunKey| -> bool {
            let waited = self
                .waiting_since
                .get(key)
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since));
            self.interactive_consecutive >= self.max_interactive_consecutive
                || waited >= self.interactive_starve_age
        };
        if let Some(bg_idx) = jobs.iter().enumerate().find_map(|(idx, item)| {
            (!is_interactive(&item.record) && is_bg_interactive_starved(&job_keys[idx]))
                .then_some(idx)
        }) {
            picked[bg_idx] = true;
            selected.push(bg_idx);
            let m = models[&job_keys[bg_idx]].2.clone();
            picked_models.insert(m.clone());
            let need = jobs[bg_idx].width.max(1);
            consume_gpus(&mut avail_gpus, need, &m);
        }

        let mut interactive_indices: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| (!picked[idx] && is_interactive(&item.record)).then_some(idx))
            .collect();
        interactive_indices.sort_by_key(|&idx| {
            let m = &models[&job_keys[idx]].2;
            let warm_on_free = avail_gpus
                .iter()
                .any(|d| warm_by_gpu.get(d).is_some_and(|w| w.contains(m)));
            !warm_on_free
        });
        for idx in interactive_indices {
            picked[idx] = true;
            selected.push(idx);
            let m = models[&job_keys[idx]].2.clone();
            picked_models.insert(m.clone());
            let need = jobs[idx].width.max(1);
            consume_gpus(&mut avail_gpus, need, &m);
        }

        // 1. Hard fairness floor: already-starved background jobs go next, ahead of warm promotions.
        for idx in 0..jobs.len() {
            if !picked[idx] && is_starved(&job_keys[idx], &pass_skips) {
                picked[idx] = true;
                selected.push(idx);
                let m = models[&job_keys[idx]].2.clone();
                picked_models.insert(m.clone());
                let need = jobs[idx].width.max(1);
                consume_gpus(&mut avail_gpus, need, &m);
                record_hypothetical_start(idx, &picked, &mut pass_skips, &mut pass_served);
            }
        }

        // 2. Per-GPU warm-affinity matching: match each currently free GPU `d` to an eligible
        //    waiting job whose model is warm on `d`, preventing GPU 1's warm model B from being
        //    evicted by a 2nd copy of model A while B waits. Promote any job that hits its skip
        //    budget within this pass ahead of further overtakes.
        while !avail_gpus.is_empty() {
            if let Some(starved_idx) = (0..jobs.len())
                .find(|&i| !picked[i] && is_starved(&job_keys[i], &pass_skips))
            {
                picked[starved_idx] = true;
                selected.push(starved_idx);
                let m = models[&job_keys[starved_idx]].2.clone();
                picked_models.insert(m.clone());
                let need = jobs[starved_idx].width.max(1);
                consume_gpus(&mut avail_gpus, need, &m);
                record_hypothetical_start(starved_idx, &picked, &mut pass_skips, &mut pass_served);
                continue;
            }

            let unpicked_other_models: HashSet<&str> = (0..jobs.len())
                .filter(|&i| !picked[i] && !is_interactive(&jobs[i].record))
                .map(|i| models[&job_keys[i]].2.as_str())
                .collect();
            let multiple_unpicked_models = unpicked_other_models.len() > 1;
            let model_eligible = |m: &str| -> bool {
                !multiple_unpicked_models
                    || pass_served.get(m).copied().unwrap_or(0) < max_coalesce_batch
            };

            let mut matched: Option<(usize, usize, usize)> = None;
            for (gpu_pos, &gpu) in avail_gpus.iter().enumerate() {
                let Some(warm_set) = warm_by_gpu.get(&gpu) else {
                    continue;
                };
                if let Some(idx) = jobs.iter().enumerate().find_map(|(i, item)| {
                    if picked[i] {
                        return None;
                    }
                    let need = item.width.max(1);
                    if need > avail_gpus.len() {
                        return None;
                    }
                    let m = &models[&job_keys[i]].2;
                    if warm_set.contains(m) && model_eligible(m) {
                        Some(i)
                    } else {
                        None
                    }
                }) {
                    let need = jobs[idx].width.max(1);
                    matched = Some((gpu_pos, idx, need));
                    break;
                }
            }
            let Some((gpu_pos, idx, need)) = matched else {
                break;
            };
            picked[idx] = true;
            selected.push(idx);
            let m = models[&job_keys[idx]].2.clone();
            picked_models.insert(m.clone());
            avail_gpus.remove(gpu_pos);
            if need > 1 {
                consume_gpus(&mut avail_gpus, need - 1, &m);
            }
            record_hypothetical_start(idx, &picked, &mut pass_skips, &mut pass_served);
        }

        // 3. Remaining cold/unmatched free GPUs (strictly work-conserving):
        //    First promote any job that hit its starvation budget, then prefer a model not already
        //    picked AND not warm on a currently busy GPU, then a model not already picked, then
        //    oldest remaining job so no free GPU ever sits idle.
        let free_set: HashSet<usize> = free_gpus.iter().copied().collect();
        let busy_warm_models: HashSet<&str> = warm_by_gpu
            .iter()
            .filter(|(gpu, _)| !free_set.contains(gpu))
            .flat_map(|(_, set)| set.iter().map(String::as_str))
            .collect();

        while !avail_gpus.is_empty() {
            if let Some(starved_idx) = (0..jobs.len())
                .find(|&i| !picked[i] && is_starved(&job_keys[i], &pass_skips))
            {
                picked[starved_idx] = true;
                selected.push(starved_idx);
                let m = models[&job_keys[starved_idx]].2.clone();
                picked_models.insert(m.clone());
                let need = jobs[starved_idx].width.max(1);
                consume_gpus(&mut avail_gpus, need, &m);
                record_hypothetical_start(starved_idx, &picked, &mut pass_skips, &mut pass_served);
                continue;
            }
            let avail_len = avail_gpus.len();
            let candidate = jobs
                .iter()
                .enumerate()
                .find_map(|(i, item)| {
                    if picked[i] || item.width.max(1) > avail_len {
                        return None;
                    }
                    let m = models[&job_keys[i]].2.as_str();
                    (!picked_models.contains(m) && !busy_warm_models.contains(m)).then_some(i)
                })
                .or_else(|| {
                    jobs.iter().enumerate().find_map(|(i, item)| {
                        if picked[i] || item.width.max(1) > avail_len {
                            return None;
                        }
                        let m = models[&job_keys[i]].2.as_str();
                        (!picked_models.contains(m)).then_some(i)
                    })
                })
                .or_else(|| {
                    jobs.iter().enumerate().find_map(|(i, item)| {
                        (!picked[i] && item.width.max(1) <= avail_len).then_some(i)
                    })
                });
            let Some(idx) = candidate else {
                break;
            };
            picked[idx] = true;
            selected.push(idx);
            let m = models[&job_keys[idx]].2.clone();
            picked_models.insert(m.clone());
            let need = jobs[idx].width.max(1);
            consume_gpus(&mut avail_gpus, need, &m);
            record_hypothetical_start(idx, &picked, &mut pass_skips, &mut pass_served);
        }

        // 4. Assemble final order: non-jobs -> selected free-GPU jobs -> remaining jobs in root order.
        let mut slots: Vec<Option<QueuedRun>> = jobs.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(non_jobs.len() + slots.len());
        out.extend(non_jobs);
        for idx in selected {
            if let Some(item) = slots[idx].take() {
                out.push(item);
            }
        }
        for item in slots.into_iter().flatten() {
            out.push(item);
        }
        self.models = models;
        self.interactive_ids = interactive_ids;
        out
    }

    fn order_scoped_at(
        &mut self,
        mut ready: Vec<QueuedRun>,
        warm: &HashSet<String>,
        now: Instant,
        mut model: impl FnMut(&QueuedRun) -> String,
    ) -> Vec<QueuedRun> {
        let mut models = HashMap::new();
        for item in ready.iter().filter(|item| job(&item.record)) {
            let key = item.key();
            let known = self
                .models
                .remove(&key)
                .filter(|(_, cached_w, _)| *cached_w == item.width)
                .map(|(_, _, m)| m)
                .unwrap_or_else(|| model(item));
            models.insert(key, (item.order_key(), item.width, known));
        }

        // Drop starvation bookkeeping for jobs no longer waiting in `ready`.
        self.skips.retain(|key, _| models.contains_key(key));
        self.waiting_since.retain(|key, _| models.contains_key(key));
        for key in models.keys() {
            self.waiting_since.entry(key.clone()).or_insert(now);
        }

        let roots: Vec<(RunKey, (u64, u64), &String)> = ready
            .iter()
            .filter(|item| !is_interactive(&item.record))
            .filter_map(|item| {
                let key = item.key();
                let (order, _, m) = models.get(&key)?;
                Some((key, *order, m))
            })
            .collect();

        let is_starved = |key: &RunKey| -> bool {
            let skips = self.skips.get(key).copied().unwrap_or(0);
            let waited = self
                .waiting_since
                .get(key)
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since));
            skips >= self.max_starve_skips || waited >= self.max_starve_age
        };

        let warm_eligible = |m: &str| -> bool {
            warm.contains(m)
                && self
                    .last_started
                    .as_ref()
                    .is_none_or(|(last_m, served)| last_m != m || *served < self.max_coalesce_batch)
        };

        let oldest_starved = roots
            .first()
            .is_some_and(|(oldest_key, _, _)| is_starved(oldest_key));

        let mut cap_rotated = false;
        let keep_turn = self.turn.as_ref().is_some_and(|turn| {
            let has_same = roots.iter().any(|(_, _, m)| *m == &turn.model);
            if !has_same {
                return false;
            }
            let oldest_other = roots.iter().find(|(_, _, m)| *m != &turn.model);
            match oldest_other {
                None => true,
                Some((other_key, _, _)) => {
                    if turn.served >= self.max_coalesce_batch || is_starved(other_key) {
                        cap_rotated = true;
                        return false;
                    }
                    // If this turn has not started yet, is NOT warm on GPU, and was NOT forced by
                    // a batch/starvation cap rotation, yield immediately if a staggered arrival
                    // matches a warm GPU model (e.g. `A1` running, `B1` arrives at t=2.00s, `A2`
                    // arrives at t=2.05s -> coalesce `A2` ahead of `B1`!).
                    if !turn.started
                        && turn.cap_rotated_from.is_none()
                        && !warm.contains(turn.model.as_str())
                        && !oldest_starved
                        && roots.iter().any(|(_, _, m)| warm_eligible(m.as_str()))
                    {
                        return false;
                    }
                    true
                }
            }
        });

        if !keep_turn {
            let previous = self.turn.take().map(|turn| turn.model);
            let next_model = if let Some((oldest_key, _, oldest_model)) = roots.first() {
                if is_starved(oldest_key) {
                    // Hard fairness floor: an overdue/starved oldest job always gets the next turn.
                    Some((*oldest_model).clone())
                } else if cap_rotated {
                    // Previous turn hit batch/starvation cap: MUST rotate to a different model.
                    roots
                        .iter()
                        .find(|(_, _, m)| Some(*m) != previous.as_ref() && warm_eligible(m.as_str()))
                        .or_else(|| roots.iter().find(|(_, _, m)| Some(*m) != previous.as_ref()))
                        .or(roots.first())
                        .map(|(_, _, m)| (*m).clone())
                } else {
                    // Idle/fresh turn or staggered warm arrival: prefer an eligible warm GPU model
                    // first; otherwise fall back to oldest non-previous (or oldest overall).
                    roots
                        .iter()
                        .find(|(_, _, m)| warm_eligible(m.as_str()))
                        .or_else(|| roots.iter().find(|(_, _, m)| Some(*m) != previous.as_ref()))
                        .or(roots.first())
                        .map(|(_, _, m)| (*m).clone())
                }
            } else {
                None
            };
            self.turn = next_model.map(|model| {
                // Resume consecutive `served` count when coalescing back onto the active warm
                // model so staggered arrivals can never evade `max_coalesce_batch`.
                let resumed_served = match &self.last_started {
                    Some((last_m, count)) if last_m == &model => *count,
                    _ => 0,
                };
                Turn {
                    model,
                    served: resumed_served,
                    started: false,
                    cap_rotated_from: cap_rotated.then(|| previous.unwrap_or_default()),
                }
            });
        }

        let interactive_ids: HashSet<RunKey> = ready
            .iter()
            .filter(|item| job(&item.record) && is_interactive(&item.record))
            .map(QueuedRun::key)
            .collect();
        let starved_bg_key: Option<RunKey> = roots
            .iter()
            .find(|(key, _, _)| {
                let waited = self
                    .waiting_since
                    .get(key)
                    .map_or(Duration::ZERO, |since| now.saturating_duration_since(*since));
                self.interactive_consecutive >= self.max_interactive_consecutive
                    || waited >= self.interactive_starve_age
            })
            .map(|(key, _, _)| (*key).clone());
        let turn_model = self.turn.as_ref().map(|t| t.model.as_str());
        ready.sort_by_key(|item| {
            let key = item.key();
            match models.get(&key) {
                None => (0u8, false),
                Some(_) if starved_bg_key.as_ref() == Some(&key) => (1u8, false),
                Some((_, _, m)) if is_interactive(&item.record) => {
                    (2u8, !warm.contains(m.as_str()))
                }
                Some((_, _, m)) if Some(m.as_str()) == turn_model => (3u8, false),
                Some(_) => (4u8, false),
            }
        });
        self.models = models;
        self.interactive_ids = interactive_ids;
        ready
    }

    /// Job `run` started: advance its turn counter and charge one skip against any older waiting
    /// job of a different model so starvation caps trigger deterministically.
    pub(crate) fn started_scoped(&mut self, run: &QueuedRun) {
        let key = run.key();
        if is_interactive(&run.record) {
            let bg_waiting = self
                .models
                .keys()
                .any(|other| other != &key && !self.interactive_ids.contains(other));
            if bg_waiting {
                self.interactive_consecutive = self.interactive_consecutive.saturating_add(1);
            } else {
                self.interactive_consecutive = 0;
            }
            self.models.remove(&key);
            self.interactive_ids.remove(&key);
            self.skips.remove(&key);
            self.waiting_since.remove(&key);
            return;
        }
        self.interactive_consecutive = 0;
        self.interactive_ids.remove(&key);
        let Some((started_order, _, started_model)) = self.models.get(&key).cloned() else {
            return;
        };
        match self.turn.as_mut() {
            Some(turn) if turn.model == started_model => {
                turn.started = true;
                turn.served = turn.served.saturating_add(1);
                turn.cap_rotated_from = None;
                self.last_started = Some((started_model.clone(), turn.served));
            }
            _ => {
                let next_count = match &self.last_started {
                    Some((last_m, count)) if last_m == &started_model => count.saturating_add(1),
                    _ => 1,
                };
                self.turn = Some(Turn {
                    model: started_model.clone(),
                    served: next_count,
                    started: true,
                    cap_rotated_from: None,
                });
                self.last_started = Some((started_model.clone(), next_count));
            }
        }
        // Charge one skip to every older waiting job of another model that `run` overtook.
        let mut other_model_waiting = false;
        for (other_key, (other_order, _, other_model)) in &self.models {
            if other_key != &key && other_model != &started_model {
                other_model_waiting = true;
                if *other_order < started_order {
                    let entry = self.skips.entry(other_key.clone()).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
            }
        }
        if other_model_waiting {
            // Models that had already hit `max_coalesce_batch` and yielded to `started_model`
            // reset their consecutive counter cleanly.
            self.per_model_served
                .retain(|m, count| m == &started_model || *count < self.max_coalesce_batch);
            let entry = self.per_model_served.entry(started_model).or_insert(0);
            *entry = entry.saturating_add(1);
        } else {
            self.per_model_served.clear();
        }
        self.models.remove(&key);
        self.skips.remove(&key);
        self.waiting_since.remove(&key);
    }

    #[cfg(test)]
    pub(crate) fn started(&mut self, run: &Execution) {
        self.started_scoped(&QueuedRun::unscoped(run.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{CallMemo, Execution, Invocation, State};

    fn make_exec(id: &str, invocation: Invocation) -> Execution {
        Execution {
            id: id.to_owned(),
            idempotency_key: String::new(),
            invocation,
            submission: None,
            state: State::Queued,
            revision: 0,
            accepted_at_ms: 0,
            finished_at_ms: 0,
            acceptance_boot_id: String::new(),
            revision_ceiling: 0,
            attempt: 0,
            waiting_reason: None,
            waiting: None,
            place: None,
            process: None,
            cancel_actor: None,
            canceled_before_acceptance: false,
            completed_units: 0,
            progress: None,
            progress_at_ms: 0,
            running_revision: 0,
            starting_at_ms: 0,
            started_at_ms: 0,
            executed_ms: 0,
            width: 0,
            fetched: None,
            needs: None,
            size: None,
            executor: None,
            result: None,
            pending_completion: None,
            failure: None,
            memo: CallMemo::default(),
        }
    }

    fn make_job(seq: u64, model: &str) -> Execution {
        let id = seq.to_string();
        make_exec(
            &id,
            Invocation {
                root: id.clone(),
                degree: 1,
                entrypoint: model.to_owned(),
                ..Invocation::default()
            },
        )
    }

    fn make_child_on_ancestor_gpu(id: &str, root_seq: u64) -> Execution {
        let root = root_seq.to_string();
        make_exec(
            id,
            Invocation {
                parent: root.clone(),
                root,
                family: "fam-1".to_owned(),
                degree: 1,
                entrypoint: "child".to_owned(),
                ..Invocation::default()
            },
        )
    }

    fn model_of(e: &Execution) -> String {
        e.invocation.entrypoint.clone()
    }

    #[test]
    fn warm_gpu_model_wins_idle_queue_to_avoid_unnecessary_eviction() {
        let mut q = Queue::default();
        let warm = HashSet::from(["A".to_owned()]);
        // Model A sits warm on GPU; [B_1 (seq 1), A_2 (seq 2)] arrive.
        let ready = vec![make_job(1, "B"), make_job(2, "A")];
        let ordered = q.order(ready, &warm, model_of);
        let ids: Vec<&str> = ordered.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["2", "1"], "warm model A (id=2) must run before cold B (id=1)");
    }

    #[test]
    fn staggered_mixed_burst_coalesces_to_minimum_three_swaps() {
        let mut q = Queue::default();
        let t0 = Instant::now();

        // t=0: A_1 (seq 1) starts on cold GPU.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // t=2s: while A_1 ran, mixed burst [B1(2), A2(3), C1(4), B2(5), D1(6), A3(7), C2(8)] arrived.
        let mut remaining = vec![
            make_job(2, "B"),
            make_job(3, "A"),
            make_job(4, "C"),
            make_job(5, "B"),
            make_job(6, "D"),
            make_job(7, "A"),
            make_job(8, "C"),
        ];
        let mut warm = HashSet::from(["A".to_owned()]);
        let mut executed = vec!["1".to_owned()];
        let mut executed_models = vec!["A".to_owned()];
        let t1 = t0 + Duration::from_secs(2);

        while !remaining.is_empty() {
            let ordered = q.order_at(remaining, &warm, t1, model_of);
            let next = ordered[0].clone();
            let next_model = model_of(&next);
            q.started(&next);
            executed.push(next.id.clone());
            executed_models.push(next_model.clone());
            warm = HashSet::from([next_model]);
            remaining = ordered.into_iter().skip(1).collect();
        }

        assert_eq!(executed, vec!["1", "3", "7", "2", "5", "4", "8", "6"]);
        let swaps = executed_models
            .windows(2)
            .filter(|w| w[0] != w[1])
            .count();
        assert_eq!(swaps, 3, "4 models must execute in exactly 3 swaps");
    }

    #[test]
    fn starvation_cap_forces_switch_under_continuous_same_model_stream() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();

        // A1 (1) starts, then B1 (2) waits while A2..A6 (3..7) arrive continuously.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        q.started(&r0[0]);

        let mut remaining = vec![
            make_job(2, "B"),
            make_job(3, "A"),
            make_job(4, "A"),
            make_job(5, "A"),
            make_job(6, "A"),
            make_job(7, "A"),
        ];
        let warm = HashSet::from(["A".to_owned()]);
        let mut order_run = vec!["1".to_owned()];

        for _ in 0..7 {
            if remaining.is_empty() {
                break;
            }
            let ordered = q.order_at(remaining, &warm, t0 + Duration::from_secs(1), model_of);
            let next = ordered[0].clone();
            q.started(&next);
            order_run.push(next.id.clone());
            remaining = ordered.into_iter().skip(1).collect();
        }

        let b_pos = order_run
            .iter()
            .position(|id| id == "2")
            .expect("B1 (id=2) must execute");
        assert_eq!(
            b_pos, 4,
            "after max_coalesce_batch=4 jobs of A (1,3,4,5), B1 (2) MUST run next; got {order_run:?}"
        );
    }

    #[test]
    fn age_starvation_cap_forces_switch_even_after_one_slow_job() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();

        // A1 (1) starts; B1 (2) and A2 (3) arrive at t0.
        let r0 = q.order_at(
            vec![make_job(1, "A"), make_job(2, "B"), make_job(3, "A")],
            &HashSet::new(),
            t0,
            model_of,
        );
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // 65 seconds later, A1 finishes; B1 (2) exceeded max_starve_age (60s) and MUST run before A2 (3).
        let ordered = q.order_at(
            vec![make_job(2, "B"), make_job(3, "A")],
            &HashSet::from(["A".to_owned()]),
            t0 + Duration::from_secs(65),
            model_of,
        );
        assert_eq!(
            ordered[0].id, "2",
            "B1 (id=2) waited 65s >= 60s cap and must not be overtaken by warm A2 (id=3)"
        );
    }

    #[test]
    fn ancestor_gpu_child_calls_always_precede_queued_jobs() {
        let mut q = Queue::default();
        let warm = HashSet::from(["A".to_owned()]);
        let ready = vec![
            make_job(1, "B"),
            make_job(2, "A"),
            make_child_on_ancestor_gpu("child1", 0),
        ];
        let ordered = q.order(ready, &warm, model_of);
        assert_eq!(ordered[0].id, "child1");
        assert_eq!(ordered[1].id, "2");
        assert_eq!(ordered[2].id, "1");
    }

    #[test]
    fn staggered_warm_arrival_preempts_unstarted_cold_turn_but_respects_batch_cap() {
        let mut q = Queue::with_caps(4, 4, Duration::from_secs(60));
        let t0 = Instant::now();
        let warm_a = HashSet::from(["A".to_owned()]);

        // t=0: A1 starts on GPU 0.
        let r0 = q.order_at(vec![make_job(1, "A")], &HashSet::new(), t0, model_of);
        assert_eq!(r0[0].id, "1");
        q.started(&r0[0]);

        // t=2.00s: B1 arrives first while A1 is still running -> `order` runs with only B1 ready.
        let r1 = q.order_at(vec![make_job(2, "B")], &warm_a, t0 + Duration::from_millis(2000), model_of);
        assert_eq!(r1[0].id, "2");
        // Note: B1 did NOT start (GPU 0 still busy running A1).

        // t=2.05s (50ms later): A2 arrives while A1 is still running -> unstarted cold turn B MUST
        // yield to warm model A so A2 runs before B1!
        let r2 = q.order_at(
            vec![make_job(2, "B"), make_job(3, "A")],
            &warm_a,
            t0 + Duration::from_millis(2050),
            model_of,
        );
        assert_eq!(
            r2[0].id, "3",
            "staggered warm arrival A2 (id=3) must coalesce ahead of unstarted cold B1 (id=2)"
        );
        q.started(&r2[0]);

        // Now run A3 and A4 (total consecutive A served = 4 == max_coalesce_batch).
        for seq in [4u64, 5] {
            let r = q.order_at(
                vec![make_job(2, "B"), make_job(seq, "A")],
                &warm_a,
                t0 + Duration::from_millis(2100 + seq * 10),
                model_of,
            );
            assert_eq!(r[0].id, seq.to_string());
            q.started(&r[0]);
        }

        // Next, B1 is alone for a dispatch tick, then A5 arrives 50ms later: because A already hit
        // max_coalesce_batch (4), A5 MUST NOT preempt B1!
        let _ = q.order_at(vec![make_job(2, "B")], &warm_a, t0 + Duration::from_millis(2300), model_of);
        let r_capped = q.order_at(
            vec![make_job(2, "B"), make_job(6, "A")],
            &warm_a,
            t0 + Duration::from_millis(2350),
            model_of,
        );
        assert_eq!(
            r_capped[0].id, "2",
            "after max_coalesce_batch=4 consecutive A runs, staggered A5 must NOT preempt B1"
        );
    }

    #[test]
    fn multi_gpu_preserves_per_gpu_affinity_without_thrashing() {
        // 2x H100: GPU 0 warm on Qwen-Image-2 (A), GPU 1 warm on MiniMax-H3 (B).
        // Burst [A1(1), B1(2), A2(3), B2(4)] must dispatch A1 -> GPU 0 and B1 -> GPU 1 first
        // (NOT [A1, A2, B1, B2] which evicts B from GPU 1!).
        let mut q = Queue::default();
        let warm_by_gpu = BTreeMap::from([
            (0usize, HashSet::from(["A".to_owned()])),
            (1usize, HashSet::from(["B".to_owned()])),
        ]);
        let ready = vec![
            make_job(1, "A"),
            make_job(2, "B"),
            make_job(3, "A"),
            make_job(4, "B"),
        ];
        let ordered = q.order_multi_gpu(ready, 2, &[0, 1], &warm_by_gpu, model_of);
        let ids: Vec<&str> = ordered.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["1", "2", "3", "4"],
            "free GPU 0 (A) and GPU 1 (B) must receive A1 and B1 with zero evictions"
        );
        q.started(&ordered[0]);
        q.started(&ordered[1]);

        // GPU 0 busy on A1, GPU 1 finishes B1 and is free (still warm on B):
        // Remaining queue [A2(3), B2(4)] MUST pick B2 for warm GPU 1 instead of putting A2 there!
        let wave2 = q.order_multi_gpu(
            vec![make_job(3, "A"), make_job(4, "B")],
            2,
            &[1],
            &warm_by_gpu,
            model_of,
        );
        let ids2: Vec<&str> = wave2.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids2,
            vec!["4", "3"],
            "free GPU 1 warm on B must run B2 ahead of A2 to avoid evicting B"
        );
    }

    #[test]
    fn multi_gpu_is_work_conserving_and_spreads_distinct_cold_models() {
        let mut q = Queue::default();
        let warm_by_gpu = BTreeMap::from([
            (0usize, HashSet::from(["A".to_owned()])),
            (1usize, HashSet::from(["B".to_owned()])),
        ]);
        // GPU 0 busy on A1, GPU 1 free (warm on B), only [A2, A3] waiting -> strictly work-conserving!
        let work_conserving = q.order_multi_gpu(
            vec![make_job(2, "A"), make_job(3, "A")],
            2,
            &[1],
            &warm_by_gpu,
            model_of,
        );
        assert_eq!(work_conserving[0].id, "2");

        // Both GPUs free & cold, queue = [A1(1), A2(2), B1(3)]: spread distinct models (A1, B1)
        // across GPU 0 and GPU 1 instead of loading two copies of A.
        let mut q_cold = Queue::default();
        let cold = q_cold.order_multi_gpu(
            vec![make_job(1, "A"), make_job(2, "A"), make_job(3, "B")],
            2,
            &[0, 1],
            &BTreeMap::new(),
            model_of,
        );
        let ids: Vec<&str> = cold.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["1", "3", "2"]);

        // GPU 0 busy (warm on A), GPU 1 free & cold, queue = [A2(2), C1(3)]:
        // put C1 on cold GPU 1 while GPU 0 keeps A warm for A2.
        let mut q_busy = Queue::default();
        let warm0 = BTreeMap::from([(0usize, HashSet::from(["A".to_owned()]))]);
        let spread = q_busy.order_multi_gpu(
            vec![make_job(2, "A"), make_job(3, "C")],
            2,
            &[1],
            &warm0,
            model_of,
        );
        let spread_ids: Vec<&str> = spread.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(spread_ids, vec!["3", "2"]);
    }

    #[test]
    fn multi_gpu_respects_starvation_caps_and_non_job_priority() {
        let mut q = Queue::with_caps(2, 3, Duration::from_secs(60));
        let t0 = Instant::now();
        let warm_by_gpu = BTreeMap::from([
            (0usize, HashSet::from(["A".to_owned()])),
            (1usize, HashSet::from(["B".to_owned()])),
        ]);

        // Non-job child on ancestor GPU always stays ahead of all jobs on multi-GPU too.
        let with_child = q.order_multi_gpu_at(
            vec![make_job(1, "C"), make_job(2, "A"), make_child_on_ancestor_gpu("child-1", 1)],
            &[0],
            &warm_by_gpu,
            t0,
            model_of,
        );
        assert_eq!(with_child[0].id, "child-1");
        assert_eq!(with_child[1].id, "2", "warm A runs ahead of cold C before cap");

        // Run A twice (reaching max_coalesce_batch = 2) while C(1) waits.
        q.started(&with_child[1]);
        let pass2 = q.order_multi_gpu_at(
            vec![make_job(1, "C"), make_job(3, "A")],
            &[0],
            &warm_by_gpu,
            t0 + Duration::from_secs(1),
            model_of,
        );
        assert_eq!(pass2[0].id, "3");
        q.started(&pass2[0]);

        // 3rd pass: A hit max_coalesce_batch = 2, so C(1) MUST run ahead of A(4)!
        let pass3 = q.order_multi_gpu_at(
            vec![make_job(1, "C"), make_job(4, "A")],
            &[0],
            &warm_by_gpu,
            t0 + Duration::from_secs(2),
            model_of,
        );
        assert_eq!(
            pass3[0].id, "1",
            "waiting cold job C must not starve past max_coalesce_batch on multi-GPU"
        );
    }

    fn make_interactive_job(seq: u64, model: &str) -> Execution {
        let mut exec = make_job(seq, model);
        exec.invocation.priority = api::machine::RequestPriority::Interactive;
        exec
    }

    #[test]
    fn interactive_requests_jump_ahead_of_queued_background_runs() {
        // Single-GPU: active background turn A, warm A2 + cold B1 queued, interactive VLM arrives.
        // Non-job family child stays first; interactive VLM beats both warm A2 and cold B1
        // without corrupting A's background coalescing turn.
        let mut q = Queue::default();
        let warm = HashSet::from(["A".to_owned()]);
        let ready = vec![
            make_job(1, "B"),
            make_job(2, "A"),
            make_interactive_job(3, "qwen4"),
            make_child_on_ancestor_gpu("child-1", 0),
        ];
        let ordered = q.order(ready, &warm, model_of);
        let ids: Vec<&str> = ordered.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["child-1", "3", "2", "1"]);
        q.started(&ordered[1]); // starting interactive must not disrupt background turn

        // Multi-GPU with 1 free GPU warm on B: interactive VLM still jumps ahead of warm B.
        let mut q_multi = Queue::default();
        let warm_by_gpu = BTreeMap::from([
            (0usize, HashSet::from(["A".to_owned()])),
            (1usize, HashSet::from(["B".to_owned()])),
        ]);
        let multi = q_multi.order_multi_gpu(
            vec![make_job(10, "A"), make_job(11, "B"), make_interactive_job(12, "qwen4")],
            2,
            &[1],
            &warm_by_gpu,
            model_of,
        );
        let multi_ids: Vec<&str> = multi.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(multi_ids[0], "12", "interactive request must lead multi-GPU dispatch");

        // Multi-GPU with 0 free GPUs (all busy): interactive VLM still leads for Tier 1 shared-GPU.
        let busy = q_multi.order_multi_gpu(
            vec![make_job(20, "A"), make_interactive_job(21, "qwen4")],
            2,
            &[],
            &warm_by_gpu,
            model_of,
        );
        assert_eq!(
            busy[0].id, "21",
            "interactive request must lead even when all GPUs are busy"
        );
    }

    #[test]
    fn two_interactive_jobs_same_pass_without_bg_do_not_increment_starvation_counter() {
        let mut q = Queue::default();
        let warm = HashSet::new();
        let ordered = q.order(
            vec![
                make_interactive_job(1, "qwen4"),
                make_interactive_job(2, "qwen4"),
            ],
            &warm,
            model_of,
        );
        q.started(&ordered[0]);
        assert_eq!(q.interactive_consecutive, 0);
        q.started(&ordered[1]);
        assert_eq!(
            q.interactive_consecutive, 0,
            "second interactive job starting in same pass must not treat first as waiting background"
        );
    }
}
