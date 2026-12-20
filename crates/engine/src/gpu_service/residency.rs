//! Typed GPU lane keys, authoritative model residency reconciliation, placement affinity,
//! warm-lane queries, and cross-executor idle retirement for [`Pool`].

use super::*;

/// Typed key for [`Pool::sessions`], [`Pool::lane_leaders`], and per-lane [`ExecutorModels`] maps:
/// an executor environment (`env`) pinned to the GPU lane starting at envelope index `start`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct SessionKey {
    pub(super) env: String,
    pub(super) start: usize,
}

impl SessionKey {
    pub(super) fn new(env: impl Into<String>, start: usize) -> Self {
        Self {
            env: env.into(),
            start,
        }
    }
}

impl std::fmt::Display for SessionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.start {
            0 => f.write_str(&self.env),
            start => write!(f, "{}@{start}", self.env),
        }
    }
}

/// Typed key for [`Pool::levels`]: a model `construction` (or `sidecar-llm:*` identifier)
/// resident on the GPU lane starting at envelope index `start`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ConstructionLaneKey {
    pub(super) construction: String,
    pub(super) start: usize,
}

impl ConstructionLaneKey {
    pub(super) fn new(construction: impl Into<String>, start: usize) -> Self {
        Self {
            construction: construction.into(),
            start,
        }
    }
}

impl std::fmt::Display for ConstructionLaneKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.start {
            0 => f.write_str(&self.construction),
            start => write!(f, "{}@{start}", self.construction),
        }
    }
}

/// Prefix used by `cozy-runtime` for runtime-owned `cozy-llama` sidecar checkpoints reported
/// through `Frame::resident_models` (`#4474`). Excluded from app `levels()` and job construction
/// warm sets while still reported in `StatusFrame::resident` and `gpu_affinity` `other_vram_lanes`.
pub(super) const SIDECAR_LLM_PREFIX: &str = "sidecar-llm:";

/// Per-construction residency record kept in [`Pool::levels`], tracking which GPU lane width the
/// owning executor holds so multi-GPU affinity can match exact lanes and avoid evicting other
/// resident models.
pub(super) struct ResidentLevel {
    pub(super) app: App,
    pub(super) level: Level,
    pub(super) owner: Birth,
    pub(super) width: usize,
    /// Checkpoint manifest digests (`sha256:<hex>`) held by this construction or runtime sidecar,
    /// enabling [`Pool::resident`] to report both active and idle GPU residency accurately (`#4474`).
    pub(super) manifests: Vec<String>,
}

struct LlmHostRamSnapshot {
    same_env_retained: u64,
    same_env_lease_id: Option<crate::scheduler::JobId>,
    reclaimable_idle_bytes: u64,
    reclaimable_idle_leased: u64,
    other_active_bytes: u64,
    same_lane_warm: bool,
    wait_lanes: Vec<usize>,
}

/// Build a [`crate::scheduler::allocation::GpuAffinity`] hint for `target` from a snapshot of resident
/// `(construction, lane, level)` entries across the machine's GPUs.
fn affinity_from_levels<'a>(
    target: &str,
    entries: impl IntoIterator<Item = (&'a str, std::ops::Range<usize>, Level)>,
) -> crate::scheduler::allocation::GpuAffinity {
    let mut affinity = crate::scheduler::allocation::GpuAffinity::default();
    for (construction, lane, level) in entries {
        if lane.is_empty() {
            continue;
        }
        if construction == target {
            match level {
                Level::Gpu => affinity.vram_lanes.push(lane),
                Level::Host => affinity.ram_lanes.push(lane),
                _ => {}
            }
        } else {
            match level {
                Level::Gpu => affinity.other_vram_lanes.push(lane),
                Level::Host => affinity.other_ram_lanes.push(lane),
                _ => {}
            }
        }
    }
    affinity
}

/// Rank candidate starting GPU indices for placing a `degree`-wide call:
/// 1. Target construction warm in GPU VRAM (exact lane, then overlap count),
/// 2. Avoid lanes holding a warm model in a conflicting executor family (e.g. don't evict
///    standalone `cozy-llama` on GPU 1 when GPU 0 hosts `cozy-runtime`, and vice versa),
/// 3. Target construction warm in host RAM (exact lane, then overlap count),
/// 4. Cold / empty GPUs (fewest GPUs holding other models in VRAM, then host RAM),
/// 5. Existing executor of the same environment, then most free VRAM room, then highest GPU index
///    when `affinity.prefer_high_gpu` (interactive LLM/VLM) else lowest GPU index.
pub(super) fn rank_placement_starts(
    starts: std::ops::Range<usize>,
    degree: usize,
    affinity: &crate::scheduler::allocation::GpuAffinity,
    hosts: &[usize],
    room: &BTreeMap<usize, u64>,
) -> Vec<usize> {
    let mut candidates: Vec<usize> = starts.collect();
    candidates.sort_by(|&a, &b| {
        let key = |start: usize| {
            let (
                exact_vram,
                vram_hits,
                no_conflict,
                exact_ram,
                ram_hits,
                other_vram,
                other_ram,
                gpu_tie,
            ) = affinity.score(start..start + degree);
            let same_env = hosts.contains(&start);
            let free_room = room.get(&start).copied().unwrap_or(0);
            (
                exact_vram,
                vram_hits,
                no_conflict,
                exact_ram,
                ram_hits,
                other_vram,
                other_ram,
                same_env,
                free_room,
                gpu_tie,
            )
        };
        key(b).cmp(&key(a))
    });
    candidates
}

/// Group per-construction loaded manifests by their exact residency `Level` for `StatusFrame::resident`
/// inside a unified multi-model `cozy-runtime` session (`#4301`).
fn resident_entries_for_loaded(
    loaded: &BTreeMap<String, Level>,
    loaded_manifests: &BTreeMap<String, Vec<String>>,
    gpus: &[u32],
) -> Vec<crate::api::v1::Resident> {
    let mut by_level: BTreeMap<Level, std::collections::BTreeSet<String>> = BTreeMap::new();
    for (construction, &level) in loaded {
        if level < Level::Host {
            continue;
        }
        let Some(manifests) = loaded_manifests.get(construction) else {
            continue;
        };
        if manifests.is_empty() {
            continue;
        }
        let entry = by_level.entry(level).or_default();
        for m in manifests {
            entry.insert(m.clone());
        }
    }
    by_level
        .into_iter()
        .filter(|(_, manifests)| !manifests.is_empty())
        .map(|(level, manifests)| crate::api::v1::Resident {
            checkpoints: manifests.into_iter().collect(),
            gpus: gpus.to_vec(),
            level: level.name().into(),
        })
        .collect()
}

impl Pool {
    /// Whether idle `candidate` belongs to a different GPU executor process overlapping `lane`
    /// (excluding sibling lanes attached to the same multi-lane `cozy-runtime` node daemon, which
    /// coordinate GPU residency in-process via `GpuMemoryAuthority`).
    fn is_conflicting_idle_executor(
        candidate: &Session,
        lane: &std::ops::Range<usize>,
        incoming_birth: &Birth,
        incoming_daemon: Option<&Birth>,
    ) -> bool {
        if candidate.degree == 0 || !candidate.lane().any(|device| lane.contains(&device)) {
            return false;
        }
        if candidate.executor.birth == *incoming_birth {
            return false;
        }
        if incoming_daemon.is_some_and(|daemon_birth| {
            candidate.executor.is_lane_attached() && candidate.executor.birth == *daemon_birth
        }) {
            return false;
        }
        true
    }

    /// Returns total usable VRAM bytes for GPU `index` from inventory (clamped by
    /// `gpu_memory_limit` when configured), or `None` when unknown.
    pub(super) fn gpu_total_bytes(&self, index: usize) -> Option<u64> {
        let device = self.devices.get(index)?;
        let inv = memory::row(&device.entry, &self.config.inventory)
            .map(|row| row.memory_bytes)
            .filter(|&bytes| bytes > 0);
        let limit = self.config.gpu_memory_limit.filter(|&bytes| bytes > 0);
        match (inv, limit) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Returns `true` when `session` currently owns any GPU-resident construction (either in
    /// `session.loaded` or in `self.levels`).
    pub(super) fn session_holds_gpu_vram(&self, session: &Session) -> bool {
        if session.loaded.values().any(|&level| level == Level::Gpu) {
            return true;
        }
        let levels = self.levels.lock().unwrap();
        levels
            .values()
            .any(|entry| entry.owner == session.executor.birth && entry.level == Level::Gpu)
    }

    /// Returns `true` when `session` currently retains any Host-RAM cached construction (either in
    /// `session.loaded` or in `self.levels`, e.g. `cozy-llama`'s `PinnedGgufHostCache` entries
    /// reported with `needs_load: true`).
    pub(super) fn session_holds_host_cache(&self, session: &Session) -> bool {
        if session.loaded.values().any(|&level| level == Level::Host) {
            return true;
        }
        let levels = self.levels.lock().unwrap();
        levels
            .values()
            .any(|entry| entry.owner == session.executor.birth && entry.level == Level::Host)
    }

    /// Retire every idle GPU executor in [`Self::sessions`] overlapping `incoming.lane()` that
    /// belongs to a different OS process / executor family (for example standalone `cozy-llm`
    /// holding 20–38 GiB of raw `cuMemAlloc_v2` VRAM before `cozy-runtime` runs, or an idle
    /// `cozy-runtime` lane before standalone `cozy-llm` runs).
    ///
    /// When `fail_on_error` is `false` (single-GPU / non-NCCL transition) and the conflicting idle
    /// executor is a standalone `cozy-llama` daemon, demote it in place via `Command::Map(Level::Ram)`
    /// whenever GPU VRAM headroom (covering its ~430 MiB idle CUDA context) and host RAM allow —
    /// preserving its `PinnedGgufHostCache` for fast PCIe swap-back instead of killing the PID.
    /// Falls back to process termination whenever VRAM/RAM is too tight or `Map(Level::Ram)` does
    /// not retain a host-RAM cache entry.
    ///
    /// Sibling idle lanes owned by the SAME multi-lane `cozy-runtime` node daemon stay alive
    /// untouched so in-process `GpuLaneScheduler` + `GpuMemoryAuthority` can demote them to
    /// shared Host RAM without process teardown or CUDA context destruction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn retire_conflicting_idle_executors(
        &self,
        engine: &Engine,
        id: &str,
        incoming: &Session,
        incoming_gpu_bytes: u64,
        host_available_bytes: u64,
        stage_message: &str,
        note_event: &str,
        fail_on_error: bool,
    ) -> io::Result<(usize, bool)> {
        if incoming.degree == 0 {
            return Ok((0, false));
        }
        let lane = incoming.lane();
        let incoming_daemon = incoming
            .executor
            .is_lane_attached()
            .then_some(&incoming.executor.birth);
        let mut retired_count = 0usize;
        let mut retired_lane_attached = false;
        let mut kept_demoted = std::collections::HashSet::<SessionKey>::new();
        loop {
            let popped = {
                let mut sessions = self.sessions.lock().unwrap();
                let key = sessions
                    .iter()
                    .find(|(key, session)| {
                        !kept_demoted.contains(*key)
                            && Self::is_conflicting_idle_executor(
                                session,
                                &lane,
                                &incoming.executor.birth,
                                incoming_daemon,
                            )
                    })
                    .map(|(key, _)| key.clone());
                key.and_then(|key| sessions.remove(&key).map(|session| (key, session)))
            };
            let Some((key, mut previous)) = popped else { break };

            // Standalone `cozy-llama`: prefer `Command::Map(Level::Ram)` over killing the PID when
            // GPU VRAM headroom (beyond `incoming_gpu_bytes` + idle CUDA context) and host RAM allow,
            // so `PinnedGgufHostCache` stays warm in host RAM across `cozy-runtime <-> cozy-llama` swaps.
            if !fail_on_error && previous.is_standalone_cozy_llama() {
                let mut min_gpu_total: Option<u64> = None;
                let mut all_known = true;
                for gpu in previous.lane().filter(|g| lane.contains(g)) {
                    match self.gpu_total_bytes(gpu) {
                        Some(total) => {
                            min_gpu_total = Some(match min_gpu_total {
                                Some(cur) => cur.min(total),
                                None => total,
                            });
                        }
                        None => {
                            all_known = false;
                            break;
                        }
                    }
                }
                let gpu_total = if all_known { min_gpu_total } else { None };
                if should_keep_demoted_cozy_llama(gpu_total, incoming_gpu_bytes, host_available_bytes) {
                    let holds_gpu = self.session_holds_gpu_vram(&previous);
                    let keep_alive = if !holds_gpu {
                        self.session_holds_host_cache(&previous)
                            && !self.stopped.load(Ordering::Acquire)
                            && previous.executor.idle()
                    } else {
                        if !id.is_empty() {
                            say(engine, id, stage_message);
                        }
                        let demote_reply = previous.executor.command(
                            &Command::Map(Map {
                                construction: "*".into(),
                                level: executor_api::Level::Ram,
                                request_id: String::new(),
                                entrypoint: String::new(),
                                payload: None,
                                build: Vec::new(),
                            }),
                            &mut device_executor::Baseline,
                        );
                        match demote_reply {
                            Ok(ref reply)
                                if reply.ok
                                    && reply.poisoned.is_empty()
                                    && !is_reply_cuda_poisoned(reply)
                                    && !self.stopped.load(Ordering::Acquire)
                                    && previous.executor.idle() =>
                            {
                                match reply.resident_models.as_deref() {
                                    Some(snapshot) => {
                                        let has_gpu = snapshot
                                            .iter()
                                            .any(|m| m.tier == executor_api::ResidencyTier::Gpu);
                                        let has_ram = snapshot
                                            .iter()
                                            .any(|m| m.tier == executor_api::ResidencyTier::Ram);
                                        if !has_gpu && has_ram {
                                            self.reconcile_resident_models(&mut previous, snapshot);
                                            true
                                        } else {
                                            false
                                        }
                                    }
                                    None => false,
                                }
                            }
                            Ok(ref reply) => {
                                tracing::info!(
                                    plan = %previous.env,
                                    pid = previous.executor.birth.pid,
                                    ok = reply.ok,
                                    code = %reply.code,
                                    "cross-executor cozy-llama Map(Level::Ram) declined; terminating PID"
                                );
                                false
                            }
                            Err(ref error) => {
                                tracing::warn!(
                                    plan = %previous.env,
                                    pid = previous.executor.birth.pid,
                                    "cross-executor cozy-llama Map(Level::Ram) failed ({error}); terminating PID"
                                );
                                false
                            }
                        }
                    };
                    if keep_alive {
                        let pid = previous.executor.birth.pid;
                        let plan = previous.env.clone();
                        let leftover = {
                            let mut sessions = self.sessions.lock().unwrap();
                            if !self.stopped.load(Ordering::Acquire) && !sessions.contains_key(&key) {
                                sessions.insert(key.clone(), previous);
                                None
                            } else {
                                Some(previous)
                            }
                        };
                        if let Some(stale) = leftover {
                            let lane_attached = stale.executor.is_lane_attached();
                            let birth = stale.executor.birth.clone();
                            let _ = self.terminate_session_executor(
                                stale.executor,
                                &format!("ending leftover demoted executor {plan}"),
                            );
                            self.retire_lane_session(&plan, stale.start, &birth, lane_attached);
                            self.idle_changed();
                            continue;
                        }
                        self.idle_changed();
                        if holds_gpu {
                            self.notes.note(serde_json::json!({
                                "event": "cross_executor_demoted_idle_to_ram",
                                "pid": pid,
                                "plan": plan,
                                "incoming": incoming.env,
                                "gpus": lane,
                            }));
                        }
                        kept_demoted.insert(key);
                        continue;
                    }
                }
            }

            if !id.is_empty() {
                say(engine, id, stage_message);
            }
            let (plan, start) = (previous.env.clone(), previous.start);
            let lane_attached = previous.executor.is_lane_attached();
            let birth = previous.executor.birth.clone();
            let pid = birth.pid;
            let ended = self.terminate_session_executor(
                previous.executor,
                &format!("cross-executor eviction of {plan}"),
            );
            self.retire_lane_session(&plan, start, &birth, lane_attached);
            self.idle_changed();
            if let Err(error) = ended {
                if fail_on_error {
                    return Err(group_memory_held(format!(
                        "an idle executor on the group's GPUs could not exit: {error}"
                    )));
                }
                tracing::warn!(
                    "cross-executor eviction: ending idle executor {plan} (pid {pid}): {error}"
                );
            }
            retired_count += 1;
            retired_lane_attached |= lane_attached;
            self.notes.note(serde_json::json!({
                "event": note_event,
                "pid": pid,
                "plan": plan,
                "incoming": incoming.env,
                "gpus": lane,
            }));
        }
        Ok((retired_count, retired_lane_attached))
    }

    /// The highest level an executor of `plan` holds, on any GPU.
    pub(super) fn level(&self, plan: &str) -> Option<Level> {
        let levels = self.levels.lock().unwrap();
        let of_plan = levels.iter().filter(|(key, _)| key.construction == plan);
        of_plan.map(|(_, entry)| entry.level).max()
    }

    /// The GPUs with an executor of `plan`'s environment now, by envelope index (a lane's first),
    /// each with whether it loaded `plan`'s construction; those that did first.
    /// Whether an executor holds `plan`'s construction loaded: its call reads no weights.
    pub(crate) fn loaded(&self, plan: &Plan) -> bool {
        self.hosting(plan).iter().any(|(_, loaded)| *loaded)
    }

    /// Record a construction's active `Level::Gpu` residency in [`Pool::levels`] as an invocation
    /// begins so [`Pool::resident`] includes checked-out active GPU sessions alongside idle ones
    /// (`#4474`). Deviceless (`degree == 0`) sessions never touch GPU residency.
    pub(super) fn record_active_gpu_level(&self, session: &Session, construction: &str) {
        if session.degree == 0 {
            return;
        }
        let width = session.degree as usize;
        let app = session
            .loaded_apps
            .get(construction)
            .cloned()
            .unwrap_or_else(|| (session.generation.clone(), session.application.clone()));
        let manifests = session
            .loaded_manifests
            .get(construction)
            .cloned()
            .unwrap_or_default();
        self.levels.lock().unwrap().insert(
            ConstructionLaneKey::new(construction, session.start),
            ResidentLevel {
                app,
                level: Level::Gpu,
                owner: session.executor.birth.clone(),
                width,
                manifests,
            },
        );
    }

    /// Reconcile `session.loaded`, [`Pool::levels`], and any idle sibling lanes owned by the same
    /// node-wide daemon against an authoritative [`executor_api::Frame::resident_models`] snapshot
    /// returned by `cozy-runtime` or `cozy-llama` (`#4474`).
    ///
    /// Preserves lock order (`self.sessions` -> `self.levels`, matching [`Self::keep_idle`]).
    pub(super) fn reconcile_resident_models(
        &self,
        session: &mut Session,
        snapshot: &[executor_api::ResidentModel],
    ) {
        let lane_attached = session.executor.is_lane_attached();
        let birth = session.executor.birth.clone();
        let lane = session.lane();
        let width = (session.degree as usize).max(1);
        let fallback_app = (session.generation.clone(), session.application.clone());
        let max_gpus = self.devices.len().max(session.start + width);

        let envelope_gpu = |local_gpu: u32| -> usize {
            if lane_attached {
                local_gpu as usize
            } else {
                session.start + local_gpu as usize
            }
        };

        let tier_rank = |t: executor_api::ResidencyTier| -> u8 {
            match t {
                executor_api::ResidencyTier::Cold => 0,
                executor_api::ResidencyTier::Ram => 1,
                executor_api::ResidencyTier::Gpu => 2,
            }
        };

        // Group authoritative entries by `(envelope_gpu, construction)`, preserving the highest
        // reported tier if duplicates occur.
        let mut by_gpu_construction: BTreeMap<
            (usize, String),
            (executor_api::ResidencyTier, Vec<String>, bool),
        > = BTreeMap::new();
        for item in snapshot {
            if item.construction.is_empty() {
                continue;
            }
            let gpu_idx = envelope_gpu(item.gpu);
            if max_gpus > 0 && gpu_idx >= max_gpus {
                continue;
            }
            let key = (gpu_idx, item.construction.clone());
            match by_gpu_construction.get(&key) {
                Some((existing_tier, _, _)) if tier_rank(*existing_tier) > tier_rank(item.tier) => {
                }
                _ => {
                    by_gpu_construction
                        .insert(key, (item.tier, item.checkpoints.clone(), item.needs_load));
                }
            }
        }

        // Lock order: `self.sessions` -> `self.levels` (identical to `keep_idle`).
        let mut sessions = self.sessions.lock().unwrap();
        let mut levels = self.levels.lock().unwrap();

        // 1. Reconcile constructions owned by THIS session's lane.
        let existing_constructions: Vec<String> = session.loaded.keys().cloned().collect();
        let existing_set: std::collections::HashSet<&str> =
            existing_constructions.iter().map(String::as_str).collect();
        for c in &existing_constructions {
            // For multi-GPU sessions, a construction spanning `lane` may be reported per GPU;
            // pick the highest tier reported across `lane`.
            let reported = lane
                .clone()
                .filter_map(|g| by_gpu_construction.get(&(g, c.clone())))
                .max_by_key(|(tier, _, _)| tier_rank(*tier))
                .cloned();
            let entry_key = ConstructionLaneKey::new(c, session.start);
            match reported {
                Some((executor_api::ResidencyTier::Gpu, checkpoints, _)) => {
                    session.loaded.insert(c.clone(), Level::Gpu);
                    let app = session
                        .loaded_apps
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| fallback_app.clone());
                    let manifests = if !checkpoints.is_empty() {
                        checkpoints
                    } else {
                        session.loaded_manifests.get(c).cloned().unwrap_or_default()
                    };
                    levels.insert(
                        entry_key,
                        ResidentLevel {
                            app,
                            level: Level::Gpu,
                            owner: birth.clone(),
                            width,
                            manifests,
                        },
                    );
                }
                Some((executor_api::ResidencyTier::Ram, checkpoints, needs_load)) => {
                    if needs_load {
                        session.loaded.remove(c);
                    } else {
                        session.loaded.insert(c.clone(), Level::Host);
                    }
                    let app = session
                        .loaded_apps
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| fallback_app.clone());
                    let manifests = if !checkpoints.is_empty() {
                        checkpoints
                    } else {
                        session.loaded_manifests.get(c).cloned().unwrap_or_default()
                    };
                    levels.insert(
                        entry_key,
                        ResidentLevel {
                            app,
                            level: Level::Host,
                            owner: birth.clone(),
                            width,
                            manifests,
                        },
                    );
                }
                Some((executor_api::ResidencyTier::Cold, _, needs_load)) => {
                    if needs_load {
                        session.loaded.remove(c);
                    } else {
                        // Construction metadata stays loaded in `cozy-runtime` (no re-Load
                        // needed), while weights are cold and absent from `Pool::levels`.
                        session.loaded.insert(c.clone(), Level::Imported);
                    }
                    if levels.get(&entry_key).is_some_and(|e| e.owner == birth) {
                        levels.remove(&entry_key);
                    }
                }
                None => {
                    session.loaded.remove(c);
                    if levels.get(&entry_key).is_some_and(|e| e.owner == birth) {
                        levels.remove(&entry_key);
                    }
                }
            }
        }

        // 2. Drop stale `sidecar-llm:*` entries owned by this birth, AND prune any ghost entries
        //    on `session.start` owned by `birth` (e.g. `cozy-llama` `needs_load` Host-RAM entries
        //    already removed from `session.loaded`) no longer reported at `Gpu`/`Ram` (`#4474`).
        levels.retain(|key, entry| {
            if entry.owner != birth {
                return true;
            }
            if key.construction.starts_with(SIDECAR_LLM_PREFIX) {
                return false;
            }
            if key.start == session.start {
                return lane.clone().any(|g| {
                    matches!(
                        by_gpu_construction.get(&(g, key.construction.clone())),
                        Some((
                            executor_api::ResidencyTier::Gpu | executor_api::ResidencyTier::Ram,
                            _,
                            _,
                        ))
                    )
                });
            }
            true
        });

        // 3. Apply `sidecar-llm:*` entries and cross-lane sibling updates owned by the same birth
        //    (e.g., sibling GPUs demoted to Host RAM by `quiesce_gpus_for_gang` or Tier-3 reclaim).
        for ((gpu_idx, c), (tier, checkpoints, needs_load)) in by_gpu_construction {
            if c.starts_with(SIDECAR_LLM_PREFIX) {
                let level = match tier {
                    executor_api::ResidencyTier::Gpu => Level::Gpu,
                    executor_api::ResidencyTier::Ram => Level::Host,
                    executor_api::ResidencyTier::Cold => continue,
                };
                if checkpoints.is_empty() {
                    continue;
                }
                levels.insert(
                    ConstructionLaneKey::new(&c, gpu_idx),
                    ResidentLevel {
                        app: (String::new(), String::new()),
                        level,
                        owner: birth.clone(),
                        width: 1,
                        manifests: checkpoints,
                    },
                );
                continue;
            }
            if existing_set.contains(c.as_str()) && lane.contains(&gpu_idx) {
                continue;
            }
            let sibling_key = ConstructionLaneKey::new(&c, gpu_idx);
            match tier {
                executor_api::ResidencyTier::Gpu => {
                    if let Some(entry) = levels.get_mut(&sibling_key) {
                        if entry.owner == birth {
                            entry.level = Level::Gpu;
                        }
                    }
                }
                executor_api::ResidencyTier::Ram => {
                    if let Some(entry) = levels.get_mut(&sibling_key) {
                        if entry.owner == birth {
                            entry.level = Level::Host;
                        }
                    }
                }
                executor_api::ResidencyTier::Cold => {
                    if levels.get(&sibling_key).is_some_and(|e| e.owner == birth) {
                        levels.remove(&sibling_key);
                    }
                }
            }
            // Keep idle sibling sessions of the same node daemon synchronized so returning or
            // re-checking them out never resurrects stale `Level::Gpu` residency.
            for sibling in sessions.values_mut() {
                if sibling.executor.birth != birth || sibling.start != gpu_idx {
                    continue;
                }
                if !sibling.loaded.contains_key(&c) {
                    continue;
                }
                match tier {
                    executor_api::ResidencyTier::Gpu => {
                        sibling.loaded.insert(c.clone(), Level::Gpu);
                    }
                    executor_api::ResidencyTier::Ram => {
                        if needs_load {
                            sibling.loaded.remove(&c);
                        } else {
                            sibling.loaded.insert(c.clone(), Level::Host);
                        }
                    }
                    executor_api::ResidencyTier::Cold => {
                        if needs_load {
                            sibling.loaded.remove(&c);
                        } else {
                            sibling.loaded.insert(c.clone(), Level::Imported);
                        }
                    }
                }
            }
        }
    }

    /// Each live executor's resident models (both active checked-out and idle GPUs, plus warm
    /// `cozy-llama` sidecars), grouped by `(gpus, level)` (`StatusFrame::resident`).
    ///
    /// Reads from [`Pool::levels`] (authoritatively reconciled against `cozy-runtime` /
    /// `cozy-llama` via `Frame::resident_models`) so active GPU sessions never vanish during
    /// execution and `"gpu"` vs `"host"` residency stays accurate (`#4474`).
    pub(crate) fn resident(&self) -> Vec<crate::api::v1::Resident> {
        let held = self.serving.held.lock().unwrap().clone();
        // Lock order: `self.sessions` -> `self.levels` (matching `keep_idle`).
        let sessions = self.sessions.lock().unwrap();
        let levels = self.levels.lock().unwrap();

        let mut grouped: BTreeMap<(Vec<u32>, Level), std::collections::BTreeSet<String>> =
            BTreeMap::new();
        for (key, entry) in levels.iter() {
            if entry.level < Level::Host || entry.manifests.is_empty() {
                continue;
            }
            let width = entry.width.max(1);
            let gpus: Vec<u32> = (key.start..key.start + width)
                .filter(|&device| device < self.devices.len())
                .map(|device| self.index(device))
                .collect();
            let slot = grouped.entry((gpus, entry.level)).or_default();
            for manifest in &entry.manifests {
                slot.insert(manifest.clone());
            }
        }

        // Legacy fallback for idle sessions without per-construction manifests (or tests that
        // populate idle `sessions` without `levels`).
        for session in sessions.values() {
            let gpus: Vec<u32> = session
                .lane()
                .filter(|&device| device < self.devices.len())
                .map(|device| self.index(device))
                .collect();
            if session.loaded_manifests.is_empty() {
                let Some(&level) = session.loaded.values().filter(|&&l| l >= Level::Host).max()
                else {
                    continue;
                };
                let Some(checkpoints) = held.get(&session.serving).filter(|m| !m.is_empty()) else {
                    continue;
                };
                let slot = grouped.entry((gpus, level)).or_default();
                for manifest in checkpoints {
                    slot.insert(manifest.clone());
                }
            } else {
                for entry in resident_entries_for_loaded(
                    &session.loaded,
                    &session.loaded_manifests,
                    &gpus,
                ) {
                    if let Some(level) = Level::named(&entry.level) {
                        let slot = grouped.entry((entry.gpus, level)).or_default();
                        for manifest in entry.checkpoints {
                            slot.insert(manifest);
                        }
                    }
                }
            }
        }

        grouped
            .into_iter()
            .filter(|(_, manifests)| !manifests.is_empty())
            .map(|((gpus, level), manifests)| crate::api::v1::Resident {
                checkpoints: manifests.into_iter().collect(),
                gpus,
                level: level.name().into(),
            })
            .collect()
    }

    /// Constructions currently warm on any GPU (active or idle at `Level::Gpu`), used by
    /// `Queue::order` to prefer already-warm models when starting a new turn.
    pub(crate) fn warm_gpu_constructions(&self) -> std::collections::HashSet<String> {
        self.levels
            .lock()
            .unwrap()
            .iter()
            .filter(|(key, entry)| {
                entry.level == Level::Gpu && !key.construction.starts_with(SIDECAR_LLM_PREFIX)
            })
            .map(|(key, _)| key.construction.clone())
            .collect()
    }

    /// Per-GPU warm constructions (`envelope_gpu -> {construction}`) currently resident at
    /// `Level::Gpu`, used by multi-GPU `Queue::order_multi_gpu` to preserve GPU model locality
    /// without thrashing sibling GPUs (`#4474`).
    pub(crate) fn warm_gpu_constructions_by_device(
        &self,
    ) -> BTreeMap<usize, std::collections::HashSet<String>> {
        let mut by_gpu: BTreeMap<usize, std::collections::HashSet<String>> = BTreeMap::new();
        for (key, entry) in self.levels.lock().unwrap().iter() {
            if entry.level != Level::Gpu {
                continue;
            }
            if key.construction.starts_with(SIDECAR_LLM_PREFIX) {
                continue;
            }
            let width = entry.width.max(1);
            for device in key.start..key.start + width {
                by_gpu
                    .entry(device)
                    .or_default()
                    .insert(key.construction.clone());
            }
        }
        by_gpu
    }

    /// Envelope indices of GPUs currently in service and free (unheld and idle), used by
    /// multi-GPU `Queue::order_multi_gpu` (`#4474`).
    pub(crate) fn free_gpu_devices(&self) -> Vec<usize> {
        self.allocations.free_devices()
    }

    /// Whether `native_executor` should prefer higher GPU indices (e.g. GPU `N-1`) on multi-GPU
    /// hosts when cold/tied (`Owner decision 2026-12-17`: keep interactive standalone `cozy-llama`
    /// prompt enhancers like `qwen4/ask` on a separate GPU from diffusion models that default to GPU 0).
    pub(super) fn prefer_high_gpu_for_executor(
        &self,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> bool {
        self.devices.len() > 1
            && matches!(
                native_executor,
                Some(crate::native_executor::NativeExecutor::Llm(_))
            )
    }

    /// GPU lanes currently holding a warm (`Level::Host` or `Level::Gpu`) model in a *conflicting*
    /// executor family (e.g. standalone `cozy-llama` when `plan` targets `cozy-runtime`, or
    /// `cozy-runtime` when `plan` targets standalone `cozy-llama`), excluding `plan.construction`
    /// itself and runtime-owned `sidecar-llm:*` entries.
    pub(super) fn conflicting_executor_lanes(
        &self,
        plan: &Plan,
        _native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> Vec<std::ops::Range<usize>> {
        let mut owners: std::collections::HashMap<(Birth, usize), (String, bool)> =
            std::collections::HashMap::new();
        {
            let leaders = self.leaders.lock().unwrap();
            for leader in leaders.values() {
                owners.insert(
                    (leader.birth.clone(), leader.start),
                    (leader.env.clone(), false),
                );
            }
        }
        {
            let lane_leaders = self.lane_leaders.lock().unwrap();
            for leader in lane_leaders.values() {
                owners.insert(
                    (leader.birth.clone(), leader.start),
                    (leader.env.clone(), true),
                );
            }
        }
        // Lock order: `self.sessions` -> `self.levels` (matching `keep_idle` and
        // `reconcile_resident_models`).
        let sessions = self.sessions.lock().unwrap();
        for session in sessions.values() {
            if session.degree == 0 {
                continue;
            }
            owners.insert(
                (session.executor.birth.clone(), session.start),
                (session.env.clone(), session.executor.is_lane_attached()),
            );
        }
        let levels = self.levels.lock().unwrap();
        let mut lanes: Vec<std::ops::Range<usize>> = Vec::new();
        for (key, entry) in levels.iter() {
            if entry.level < Level::Host {
                continue;
            }
            let construction = key.construction.as_str();
            let start = key.start;
            if construction == plan.construction || construction.starts_with(SIDECAR_LLM_PREFIX) {
                continue;
            }
            let Some((owner_env, _owner_lane_attached)) =
                owners.get(&(entry.owner.clone(), start))
            else {
                continue;
            };
            if *owner_env == plan.executor {
                continue;
            }
            let lane = start..start + entry.width.max(1);
            if !lanes.contains(&lane) {
                lanes.push(lane);
            }
        }
        lanes
    }

    /// Per-GPU warm affinity hint for `construction`, distinguishing VRAM (`Level::Gpu`) and host
    /// RAM (`Level::Host`) residency across all live GPU lanes.
    pub(crate) fn gpu_affinity(&self, construction: &str) -> crate::scheduler::allocation::GpuAffinity {
        let levels = self.levels.lock().unwrap();
        affinity_from_levels(
            construction,
            levels.iter().map(|(key, entry)| {
                let lane = key.start..key.start + entry.width.max(1);
                (key.construction.as_str(), lane, entry.level)
            }),
        )
    }

    /// Enriches [`Self::gpu_affinity`] with conflicting-executor awareness, multi-GPU high-index
    /// LLM placement preference, soonest-finish load-time estimates (`cold_load_ms`, `ram_load_ms`),
    /// and per-GPU active remaining time (`busy_remaining_ms`) on multi-GPU machines (`xs-262`).
    pub(crate) fn gpu_affinity_for_plan(
        &self,
        engine: &Engine,
        plan: &Plan,
        native_executor: Option<&crate::native_executor::NativeExecutor>,
    ) -> crate::scheduler::allocation::GpuAffinity {
        let mut affinity = self.gpu_affinity(&plan.construction);
        affinity.conflicting_executor_lanes =
            self.conflicting_executor_lanes(plan, native_executor);
        affinity.prefer_high_gpu = self.prefer_high_gpu_for_executor(native_executor);
        let model_bytes = plan_gpu_bytes(plan);
        affinity.cold_load_ms = estimate_load_ms(model_bytes, SOONEST_COLD_LOAD_BYTES_PER_SEC);
        affinity.ram_load_ms = estimate_load_ms(model_bytes, SOONEST_RAM_LOAD_BYTES_PER_SEC);
        if self.devices.len() > 1 && affinity.cold_load_ms > 0 {
            let now_ms = crate::machine::lifecycle::now_ms().max(0) as u64;
            let active_lanes: Vec<(RunKey, std::ops::Range<usize>)> = self
                .lanes
                .lock()
                .unwrap()
                .iter()
                .map(|(key, lane)| (key.clone(), lane.clone()))
                .collect();
            let mut unknown = std::collections::HashSet::<usize>::new();
            for (run_key, lane) in active_lanes {
                let rem = crate::sealed_vault::within_scope_opt(run_key.scope.as_deref(), || {
                    engine
                        .get(&run_key.id)
                        .ok()
                        .and_then(|rec| estimate_run_remaining_ms(engine, &rec, now_ms))
                });
                for d in lane {
                    match rem {
                        Some(ms) if !unknown.contains(&d) => {
                            affinity
                                .busy_remaining_ms
                                .entry(d)
                                .and_modify(|cur| *cur = (*cur).max(ms))
                                .or_insert(ms);
                        }
                        _ => {
                            unknown.insert(d);
                            affinity.busy_remaining_ms.remove(&d);
                        }
                    }
                }
            }
        }
        affinity
    }

    pub(super) fn hosting(&self, plan: &Plan) -> Vec<(usize, bool)> {
        let mut lanes: BTreeMap<usize, bool> = BTreeMap::new();
        for leader in self.leaders.lock().unwrap().values().filter(|leader| leader.env == plan.executor) {
            *lanes.entry(leader.start).or_default() |= leader.constructions.contains(&plan.construction);
        }
        for leader in self.lane_leaders.lock().unwrap().values().filter(|leader| leader.env == plan.executor) {
            *lanes.entry(leader.start).or_default() |= leader.constructions.contains(&plan.construction);
        }
        let mut hosts: Vec<(usize, bool)> = lanes.into_iter().collect();
        hosts.sort_by_key(|(start, loaded)| (!loaded, *start));
        hosts
    }

    /// Minimum working host-RAM overhead (2 GiB) reserved on top of a standalone `cozy-llama`
    /// checkpoint's stored weight bytes for GGUF staging, KV/context buffers, and `llama.cpp`
    /// runtime heap (`MG-1`, D2).
    const COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES: u64 = 2 * (1 << 30);

    /// Total CPU-resident encoded tensor bytes (e.g. Qwen4 PLE embedding tables) across `plan`'s
    /// eager slots, memoized by `plan.id` so placement stays O(1) with zero per-tick disk I/O.
    fn plan_llm_cpu_resident_bytes(&self, plan: &Plan) -> u64 {
        if plan.slots.is_empty() {
            return 0;
        }
        {
            let cache = self.llm_plan_cpu_bytes_cache.lock().unwrap();
            if let Some(&cached) = cache.get(&plan.id) {
                return cached;
            }
        }
        let compute = |eager_only: bool| -> u64 {
            plan.slots
                .iter()
                .filter(|s| !eager_only || !s.on_demand)
                .filter(|s| !s.binding.snapshot.is_empty())
                .map(|slot| {
                    let Ok((_, header)) =
                        crate::storage::structure(&self.store, &slot.binding.snapshot)
                    else {
                        return 0u64;
                    };
                    slot.binding
                        .components
                        .iter()
                        .filter_map(|name| header.component(name))
                        .flat_map(|comp| comp.tensors.iter())
                        .filter(|t| crate::precision::is_cpu_resident_tensor(&t.key))
                        .flat_map(|t| t.locations().into_iter().map(|(_, at)| at.length))
                        .sum::<u64>()
                })
                .sum()
        };
        let eager = compute(true);
        let total_cpu = if eager > 0 { eager } else { compute(false) };
        let mut cache = self.llm_plan_cpu_bytes_cache.lock().unwrap();
        if cache.len() >= 256 && !cache.contains_key(&plan.id) {
            cache.clear();
        }
        cache.insert(plan.id.clone(), total_cpu);
        total_cpu
    }

    /// Estimated host-RAM footprint (bytes) of an isolated standalone `cozy-llama` process
    /// serving `plan` (`NativeExecutor::Llm(_)`), including BOTH GPU-eligible weights staged in
    /// `PinnedGgufHostCache`/CPU-offload and CPU-resident PLE tables, plus 25% (min 2 GiB) runtime
    /// headroom (`MG-1`, D2). Returns `0` for non-`cozy-llama` executors and weightless plans.
    pub(super) fn plan_llm_host_ram_bytes(
        &self,
        plan: &Plan,
        native: Option<&crate::native_executor::NativeExecutor>,
    ) -> u64 {
        if !matches!(native, Some(crate::native_executor::NativeExecutor::Llm(_))) {
            return 0;
        }
        let total_weight_bytes =
            plan_gpu_bytes(plan).saturating_add(self.plan_llm_cpu_resident_bytes(plan));
        if total_weight_bytes == 0 {
            return 0;
        }
        let overhead = (total_weight_bytes / 4).max(Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES);
        total_weight_bytes.saturating_add(overhead)
    }

    /// Desired per-job host-RAM grant (bytes) for a non-LLM (`cozy-runtime` / Strassen) job.
    ///
    /// - Single-GPU node or full-node gang (`degree >= total_gpus`): requests up to the full
    ///   node host-RAM budget (still atomically bounded by `HostRamBudget::reserve_up_to`).
    /// - Multi-GPU node (`degree < total_gpus`):
    ///   - Weighted plans (`plan_gpu_bytes > 0`): requests estimated host staging + working-set
    ///     headroom (`weights + max(25%, 2 GiB)`), capped at `total_budget_bytes`.
    ///   - Weightless plans (`plan_gpu_bytes == 0`): requests a proportional lane share
    ///     (`total_budget_bytes * degree / total_gpus`) so concurrent multi-GPU Strassen workers
    ///     carve disjoint, non-overlapping slices without starving sibling GPUs.
    pub(super) fn plan_strassen_host_ram_bytes(&self, plan: &Plan) -> u64 {
        let total_budget = self.host_budget().total_budget_bytes();
        if total_budget == 0 {
            return 0;
        }
        let degree = plan.degree as u64;
        if degree == 0 {
            let weights = plan_gpu_bytes(plan);
            if weights == 0 {
                return 0;
            }
            let overhead = (weights / 4).max(Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES);
            return weights.saturating_add(overhead).min(total_budget);
        }
        let total_gpus = self.devices.len().max(1) as u64;
        if degree >= total_gpus {
            return total_budget;
        }
        let weights = plan_gpu_bytes(plan);
        if weights > 0 {
            let overhead = (weights / 4).max(Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES);
            weights.saturating_add(overhead).min(total_budget)
        } else {
            total_budget.saturating_mul(degree) / total_gpus
        }
    }

    /// Atomically carve an RAII per-job host-RAM grant for a Strassen (`cozy-runtime`) permit
    /// on lane `start`, returning `(grant, desired_total_bytes)`.
    ///
    /// When the exact same `(env, start)` lane already holds a retained idle host-RAM lease,
    /// reserves only the additional delta needed so active + retained leases never double-charge;
    /// `run_on` atomically absorbs the session's retained lease when taking the session out of
    /// `self.sessions`.
    pub(super) fn commit_strassen_host_grant(
        &self,
        start: usize,
        plan: &Plan,
    ) -> (crate::scheduler::host_budget::HostRamGrant, u64) {
        let desired = self.plan_strassen_host_ram_bytes(plan);
        let same_lane_retained = self
            .sessions
            .lock()
            .unwrap()
            .get(&SessionKey::new(&plan.executor, start))
            .and_then(|s| s.retained_host_lease.as_ref())
            .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes);
        let delta_desired = desired.saturating_sub(same_lane_retained);
        let grant = self.host_budget().grant_up_to(delta_desired);
        (grant, desired)
    }

    fn busy_gpu_lanes_excluding(&self, exclude_start: usize) -> Vec<usize> {
        let free: std::collections::HashSet<usize> =
            self.allocations.free_devices().into_iter().collect();
        let mut busy: Vec<usize> = (0..self.devices.len())
            .filter(|d| *d != exclude_start && !free.contains(d))
            .collect();
        if busy.is_empty() {
            busy.push(exclude_start);
        }
        busy
    }

    pub(super) fn host_available_bytes(&self) -> u64 {
        #[cfg(test)]
        if let Some(sim) = *self.test_host_available_bytes.lock().unwrap() {
            return sim;
        }
        u64::try_from(host_memory::read().available).unwrap_or(0)
    }

    /// Configure simulated `(total_host_ram_bytes, live_available_host_ram_bytes)` for
    /// deterministic multi-GPU host-RAM bounding tests (`HostRamBudget` receives the canonical
    /// D2 75% budget ceiling `total * 3 / 4`).
    #[cfg(test)]
    pub(super) fn set_simulated_host_ram_bytes(&self, total_bytes: u64, available_bytes: u64) {
        self.host_budget()
            .set_budget_bytes(total_bytes.saturating_mul(3) / 4);
        *self.test_host_available_bytes.lock().unwrap() = Some(available_bytes);
    }

    /// Whether an idle `session` in `self.sessions` (distinct from `(start, incoming_env)`) can be
    /// safely retired to reclaim its host-RAM lease for an LLM job on `start`.
    ///
    /// `owns_lane_exclusively` is `true` when the caller already holds an exclusive (non-shared)
    /// GPU permit on `start` (`commit_llm_host_lease(..., false)` and
    /// `retire_idle_cozy_llama_on_other_lanes(..., true)`), and `false` during pre-permit checks
    /// (`check_llm_host_ram_for_lane`) or Tier-1 shared-interactive co-tenancy alongside an active
    /// Strassen render.
    fn is_reclaimable_idle_for_llm(
        session: &Session,
        start: usize,
        incoming_env: Option<&str>,
        active: &BTreeMap<usize, ActiveLlmLane>,
        free_devices: &std::collections::HashSet<usize>,
        owns_lane_exclusively: bool,
    ) -> bool {
        if session.degree == 0 {
            return false;
        }
        if session.start == start {
            match incoming_env {
                Some(env) if session.env == env => return false,
                None => return false,
                Some(_) => {}
            }
        }
        if session.llm_host_bytes > 0 {
            if session.start == start {
                !active.get(&start).is_some_and(|e| e.env == session.env)
            } else {
                !active.contains_key(&session.start)
            }
        } else if session.retained_host_lease.is_some() {
            (session.start == start || !active.contains_key(&session.start))
                && session.lane().all(|d| {
                    (owns_lane_exclusively && d == start) || free_devices.contains(&d)
                })
        } else {
            false
        }
    }

    /// Compute consistent host-RAM residency and reclaimability accounting for an LLM candidate
    /// `(start, env)` under caller-held `sessions` and `active` locks.
    fn llm_host_ram_snapshot(
        &self,
        sessions: &BTreeMap<SessionKey, Session>,
        active: &BTreeMap<usize, ActiveLlmLane>,
        start: usize,
        env: &str,
        owns_lane_exclusively: bool,
    ) -> LlmHostRamSnapshot {
        let mut other_active_llm_bytes = 0u64;
        let mut matching_env_lanes = Vec::new();
        let mut other_env_lanes = Vec::new();
        for (&lane_start, entry) in active.iter() {
            if lane_start == start {
                continue;
            }
            other_active_llm_bytes = other_active_llm_bytes.saturating_add(entry.host_bytes);
            if entry.env == env {
                matching_env_lanes.push(lane_start);
            } else {
                other_env_lanes.push(lane_start);
            }
        }
        matching_env_lanes.extend(other_env_lanes);
        let (same_env_retained, same_env_lease_id) = sessions
            .get(&SessionKey::new(env, start))
            .and_then(|s| s.retained_host_lease.as_ref())
            .map_or((0, None), |lease| (lease.granted_bytes(), Some(lease.job_id())));
        let free_devices: std::collections::HashSet<usize> =
            self.allocations.free_devices().into_iter().collect();
        let mut reclaimable_idle_bytes = 0u64;
        let mut reclaimable_idle_leased = 0u64;
        for session in sessions.values() {
            if !Self::is_reclaimable_idle_for_llm(
                session,
                start,
                Some(env),
                active,
                &free_devices,
                owns_lane_exclusively,
            ) {
                continue;
            }
            let lease_bytes = session
                .retained_host_lease
                .as_ref()
                .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes);
            reclaimable_idle_bytes =
                reclaimable_idle_bytes.saturating_add(session.llm_host_bytes.max(lease_bytes));
            reclaimable_idle_leased = reclaimable_idle_leased.saturating_add(lease_bytes);
        }
        let total_budget_reserved = self.host_budget().reserved_bytes();
        let other_non_reclaimable = total_budget_reserved
            .saturating_sub(same_env_retained)
            .saturating_sub(reclaimable_idle_leased);
        let other_active_bytes = other_active_llm_bytes.max(other_non_reclaimable);
        let same_lane_warm = active.get(&start).is_some_and(|e| e.env == env)
            || sessions.contains_key(&SessionKey::new(env, start));
        LlmHostRamSnapshot {
            same_env_retained,
            same_env_lease_id,
            reclaimable_idle_bytes,
            reclaimable_idle_leased,
            other_active_bytes,
            same_lane_warm,
            wait_lanes: matching_env_lanes,
        }
    }

    /// Check whether admitting a standalone `cozy-llama` requiring `incoming_bytes` of host RAM
    /// onto GPU lane `start` fits within the single node-wide `HostRamBudget` (D2)
    /// and live host RAM headroom (`MG-1`).
    ///
    /// Accounts for BOTH active LLM leases and active/retained Strassen host-RAM grants so the
    /// sum of all outstanding grants + retained caches never exceeds `total_budget_bytes()`.
    pub(super) fn check_llm_host_ram_for_lane(
        &self,
        start: usize,
        env: &str,
        incoming_bytes: u64,
    ) -> Result<bool, Vec<usize>> {
        if incoming_bytes == 0 {
            return Ok(false);
        }
        // Lock order: `self.sessions` -> `self.active_llm_lanes` -> `self.allocations`/`self.host_budget`.
        let mut snap = {
            let sessions = self.sessions.lock().unwrap();
            let active = self.active_llm_lanes.lock().unwrap();
            self.llm_host_ram_snapshot(&sessions, &active, start, env, false)
        };

        let budget_cap = self.host_budget().total_budget_bytes();
        // Never deadlock the sole `cozy-llama` instance on a tight-RAM host when zero other
        // active or non-reclaimable host-RAM leases exist.
        if snap.other_active_bytes == 0 {
            let needs_retire_idle = snap.reclaimable_idle_bytes > 0
                && snap
                    .reclaimable_idle_bytes
                    .saturating_add(incoming_bytes)
                    > budget_cap;
            return Ok(needs_retire_idle);
        }

        let live_avail = self.host_available_bytes();
        let fits_budget = snap.other_active_bytes.saturating_add(incoming_bytes) <= budget_cap;
        let fits_live = snap.same_lane_warm || live_avail >= incoming_bytes;
        if !fits_budget || !fits_live {
            if snap.wait_lanes.is_empty() {
                snap.wait_lanes = self.busy_gpu_lanes_excluding(start);
            }
            return Err(snap.wait_lanes);
        }
        let needs_retire_idle = snap.reclaimable_idle_bytes > 0
            && snap
                .other_active_bytes
                .saturating_add(snap.reclaimable_idle_bytes)
                .saturating_add(incoming_bytes)
                > budget_cap;
        Ok(needs_retire_idle)
    }

    /// Retire conflicting or least-recently-used reclaimable idle sessions (same-lane
    /// different-env sessions first, then other-lane idle `cozy-llama` and idle retained-cache
    /// sessions) until `other_active + reclaimable_idle + needed_bytes <= budget_cap`.
    /// Runs on worker threads (before spawning/loading an LLM session) so `dispatch()` stays
    /// strictly non-blocking.
    ///
    /// Keeps each victim's `retained_host_lease` alive until its process has exited, then
    /// atomically transfers it into `receiving_grant` (when present) or releases it back to
    /// `HostRamBudget`.
    pub(super) fn retire_idle_cozy_llama_on_other_lanes(
        &self,
        exclude_start: usize,
        incoming_env: Option<&str>,
        needed_bytes: u64,
        owns_lane_exclusively: bool,
        mut receiving_grant: Option<&mut crate::scheduler::host_budget::HostRamGrant>,
        target_grant_bytes: u64,
    ) {
        let budget_cap = self.host_budget().total_budget_bytes();
        loop {
            let victim = {
                let mut sessions = self.sessions.lock().unwrap();
                let active = self.active_llm_lanes.lock().unwrap();
                let free_devices: std::collections::HashSet<usize> =
                    self.allocations.free_devices().into_iter().collect();
                let other_active_llm: u64 = active
                    .iter()
                    .filter(|&(&s, _)| s != exclude_start)
                    .map(|(_, e)| e.host_bytes)
                    .fold(0u64, u64::saturating_add);
                let mut reclaimable_idle = 0u64;
                let mut reclaimable_idle_leased = 0u64;
                for s in sessions.values() {
                    if !Self::is_reclaimable_idle_for_llm(
                        s,
                        exclude_start,
                        incoming_env,
                        &active,
                        &free_devices,
                        owns_lane_exclusively,
                    ) {
                        continue;
                    }
                    let lease_bytes = s
                        .retained_host_lease
                        .as_ref()
                        .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes);
                    reclaimable_idle =
                        reclaimable_idle.saturating_add(s.llm_host_bytes.max(lease_bytes));
                    reclaimable_idle_leased = reclaimable_idle_leased.saturating_add(lease_bytes);
                }
                let same_env_leased: u64 = sessions
                    .values()
                    .filter(|s| {
                        s.start == exclude_start
                            && incoming_env.is_none_or(|env| s.env == env)
                    })
                    .filter_map(|s| s.retained_host_lease.as_ref())
                    .map(crate::scheduler::host_budget::HostRamGrant::granted_bytes)
                    .fold(0u64, u64::saturating_add);
                let receiver_leased = receiving_grant
                    .as_deref()
                    .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes);
                let other_non_reclaimable = self
                    .host_budget()
                    .reserved_bytes()
                    .saturating_sub(receiver_leased)
                    .saturating_sub(same_env_leased)
                    .saturating_sub(reclaimable_idle_leased);
                let other_active = other_active_llm.max(other_non_reclaimable);
                if other_active
                    .saturating_add(reclaimable_idle)
                    .saturating_add(needed_bytes)
                    <= budget_cap
                {
                    break;
                }
                let victim_key = sessions
                    .iter()
                    .filter(|(_, s)| {
                        Self::is_reclaimable_idle_for_llm(
                            s,
                            exclude_start,
                            incoming_env,
                            &active,
                            &free_devices,
                            owns_lane_exclusively,
                        )
                    })
                    .min_by_key(|(_, s)| (s.start != exclude_start, s.llm_host_bytes == 0, s.used))
                    .map(|(k, _)| k.clone());
                victim_key.and_then(|k| sessions.remove(&k))
            };
            let Some(mut stale) = victim else { break };
            let lane_attached = stale.executor.is_lane_attached();
            let birth = stale.executor.birth.clone();
            let env = stale.env.clone();
            let stale_start = stale.start;
            let stale_lease = stale.retained_host_lease.take();
            let stale_lease_bytes = stale_lease
                .as_ref()
                .map_or(0, crate::scheduler::host_budget::HostRamGrant::granted_bytes);
            let freed_host_bytes = stale.llm_host_bytes.max(stale_lease_bytes);
            let _ = self.terminate_session_executor(
                stale.executor,
                &format!(
                    "retiring idle executor {env} on GPU {stale_start} for node host-RAM budget"
                ),
            );
            // Release or atomically transfer the victim's host-RAM lease ONLY AFTER the process exits.
            if let Some(lease) = stale_lease {
                if let Some(receiver) = receiving_grant.as_deref_mut() {
                    receiver.absorb(lease, target_grant_bytes, true);
                } else {
                    drop(lease);
                }
            }
            self.retire_lane_session(&env, stale_start, &birth, lane_attached);
            self.idle_changed();
            self.notes.note(serde_json::json!({
                "event": "host_budget_retired_idle_cozy_llama",
                "plan": env,
                "gpu": stale_start,
                "freed_host_bytes": freed_host_bytes,
                "incoming_gpu": exclude_start,
                "incoming_host_bytes": needed_bytes,
            }));
        }
        // If reclaimable idle sessions exited concurrently or held zero retained lease, top up
        // `receiving_grant` (bounded by available budget, or force-reserved if sole).
        if let Some(receiver) = receiving_grant.as_deref_mut() {
            if target_grant_bytes > 0 && receiver.granted_bytes() < target_grant_bytes {
                let _ = receiver.resize_up_to_or_force_sole(target_grant_bytes, true);
            }
        }
    }

    /// Atomically commit a node-wide `HostRamBudget` lease on `start` after its GPU permit has
    /// been acquired (re-checking against concurrent threads to eliminate TOCTOU races without
    /// blocking `dispatch()`).
    pub(super) fn commit_llm_host_lease(
        self: &Arc<Self>,
        start: usize,
        plan: &Plan,
        incoming_bytes: u64,
        shared_on_lane: bool,
    ) -> Result<(crate::scheduler::host_budget::HostRamGrant, ActiveLlmGuard), Vec<usize>> {
        let budget_cap = self.host_budget().total_budget_bytes();
        // Lock order: `self.sessions` -> `self.active_llm_lanes` -> `self.allocations`/`self.host_budget`.
        let wait_lanes = {
            let sessions = self.sessions.lock().unwrap();
            let mut active = self.active_llm_lanes.lock().unwrap();
            let snap = self.llm_host_ram_snapshot(
                &sessions,
                &active,
                start,
                &plan.executor,
                !shared_on_lane,
            );
            if snap.other_active_bytes > 0
                && snap.other_active_bytes.saturating_add(incoming_bytes) > budget_cap
            {
                snap.wait_lanes
            } else {
                let delta_needed = incoming_bytes.saturating_sub(snap.same_env_retained);
                let allow_force_sole =
                    snap.other_active_bytes == 0 && snap.reclaimable_idle_leased == 0;
                let grant = match self.host_budget().try_grant_exact_for_lane(
                    delta_needed,
                    allow_force_sole,
                    snap.same_env_lease_id,
                ) {
                    Some(grant) => Some(grant),
                    None if snap.reclaimable_idle_leased > 0
                        && (snap.other_active_bytes == 0
                            || self
                                .host_budget()
                                .available_bytes()
                                .saturating_add(snap.reclaimable_idle_leased)
                                >= delta_needed) =>
                    {
                        // Reserve the full currently-available slice without exceeding budget;
                        // `retire_idle_cozy_llama_on_other_lanes` will atomically transfer each
                        // retired idle session's lease into this grant before spawning the worker.
                        Some(self.host_budget().grant_up_to(delta_needed))
                    }
                    None => None,
                };
                if let Some(grant) = grant {
                    active
                        .entry(start)
                        .and_modify(|e| {
                            e.env = plan.executor.clone();
                            e.construction = plan.construction.clone();
                            e.host_bytes = e.host_bytes.max(incoming_bytes);
                            e.active_calls = e.active_calls.saturating_add(1);
                        })
                        .or_insert_with(|| ActiveLlmLane {
                            env: plan.executor.clone(),
                            construction: plan.construction.clone(),
                            host_bytes: incoming_bytes,
                            active_calls: 1,
                        });
                    return Ok((
                        grant,
                        ActiveLlmGuard {
                            pool: self.clone(),
                            start,
                        },
                    ));
                }
                snap.wait_lanes
            }
        };
        let wait_lanes = if wait_lanes.is_empty() {
            self.busy_gpu_lanes_excluding(start)
        } else {
            wait_lanes
        };
        Err(wait_lanes)
    }

    pub(super) fn release_active_llm_lane(&self, start: usize) {
        let mut active = self.active_llm_lanes.lock().unwrap();
        if let Some(entry) = active.get_mut(&start) {
            entry.active_calls = entry.active_calls.saturating_sub(1);
            if entry.active_calls == 0 {
                active.remove(&start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::gpu_affinity_tests::{
        fake_birth, make_pool, make_stub_session, resident, test_plan,
    };

    #[test]
    fn typed_lane_keys_preserve_at_names_and_distinct_start_indices() {
        // Names containing `@` (e.g. versioned org/model@v1) must never collide with start indices.
        let k0 = SessionKey::new("org/model@v1", 0);
        let k1 = SessionKey::new("org/model@v1", 1);
        let k2 = SessionKey::new("org/model@v1", 2);
        let k3 = SessionKey::new("org/model@v1", 3);
        assert_ne!(k0, k1);
        assert_ne!(k1, k2);
        assert_ne!(k2, k3);
        assert_eq!(k0.env, "org/model@v1");
        assert_eq!(k0.start, 0);
        assert_eq!(k2.start, 2);
        assert_eq!(k0.to_string(), "org/model@v1");
        assert_eq!(k2.to_string(), "org/model@v1@2");

        let c0 = ConstructionLaneKey::new("org/model@v1", 0);
        let c2 = ConstructionLaneKey::new("org/model@v1", 2);
        assert_ne!(c0, c2);
        assert_eq!(c0.construction, "org/model@v1");
        assert_eq!(c0.start, 0);
        assert_eq!(c2.start, 2);
    }

    #[test]
    fn resident_entries_report_distinct_levels_per_construction_in_unified_session() {
        let mut loaded = BTreeMap::new();
        loaded.insert("gpu-fibo2".into(), Level::Gpu);
        loaded.insert("gpu-krea2".into(), Level::Host);
        loaded.insert("gpu-flux2".into(), Level::Host);

        let mut manifests = BTreeMap::new();
        manifests.insert("gpu-fibo2".into(), vec!["sha256:fibo".into()]);
        manifests.insert("gpu-krea2".into(), vec!["sha256:krea".into()]);
        manifests.insert(
            "gpu-flux2".into(),
            vec!["sha256:flux".into(), "sha256:krea".into()],
        );

        let entries = resident_entries_for_loaded(&loaded, &manifests, &[0]);
        assert_eq!(entries.len(), 2);
        let gpu_entry = entries.iter().find(|e| e.level == Level::Gpu.name()).unwrap();
        let host_entry = entries.iter().find(|e| e.level == Level::Host.name()).unwrap();
        assert_eq!(gpu_entry.checkpoints, vec!["sha256:fibo"]);
        assert_eq!(gpu_entry.gpus, vec![0]);
        assert_eq!(host_entry.checkpoints, vec!["sha256:flux", "sha256:krea"]);
        assert_eq!(host_entry.gpus, vec![0]);
    }

    #[test]
    fn pool_gpu_affinity_and_place_prefer_vram_then_ram_then_cold() {
        let (_dir, pool) = make_pool("0,1");

        // GPU 0 holds Model A in VRAM, GPU 1 holds Model B in VRAM.
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(ConstructionLaneKey::new("model-a", 0), resident(Level::Gpu, 1, 1001));
            levels.insert(ConstructionLaneKey::new("model-b", 1), resident(Level::Gpu, 1, 1002));
        }

        // Model B affinity sees GPU 1 in VRAM and GPU 0 holding another model in VRAM.
        let aff_b = pool.gpu_affinity("model-b");
        assert_eq!(aff_b.vram_lanes, vec![1..2]);
        assert!(aff_b.ram_lanes.is_empty());
        assert_eq!(aff_b.other_vram_lanes, vec![0..1]);

        // Both registered-root lane binding and standalone Pool::place land Model B on GPU 1.
        let _hold_b = pool.allocations.register(RootKey::unscoped(10), 1);
        let mut claims = vec![None; 2];
        let (lane, _) = pool.allocations.lane_with_affinity(&RootKey::unscoped(10), &mut claims, &aff_b);
        assert_eq!(lane, crate::scheduler::allocation::Lane::Held { lane: 1..2, new: true });
        pool.allocations.release(&RootKey::unscoped(10));

        let plan_b = test_plan("model-b", "env-shared", 1);
        let (start, permit) = pool
            .place(&plan_b, (Some(&RootKey::unscoped(11)), None), None, &mut vec![None; 2])
            .expect("place model-b");
        assert_eq!(start, 1, "Model B must land on GPU 1 where it is warm in VRAM");
        drop(permit);

        // Work-conserving: while GPU 1 is busy with an active call, another Model B call
        // starts immediately on free GPU 0 rather than blocking.
        let busy_gpu1 = pool
            .allocations
            .call(Some(&RootKey::unscoped(99)), Some(&RunKey::unscoped("fam-99")), 1..2, &vec![None; 2])
            .expect("occupy gpu 1");
        let (fallback_start, fallback_permit) = pool
            .place(&plan_b, (Some(&RootKey::unscoped(12)), None), None, &mut vec![None; 2])
            .expect("work-conserving fallback to gpu 0");
        assert_eq!(fallback_start, 0);
        drop((fallback_permit, busy_gpu1));

        // Now GPU 0 holds Model A (VRAM) and GPU 1 is cold/empty.
        // Even if GPU 0 hosts the same executor env, a new Model C lands on cold GPU 1.
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.clear();
            levels.insert(ConstructionLaneKey::new("model-a", 0), resident(Level::Gpu, 1, 1001));
        }
        {
            pool.leaders.lock().unwrap().insert(
                1001,
                Leader {
                    private_project: None,
                    birth: fake_birth(1001),
                    env: "env-shared".into(),
                    constructions: std::collections::BTreeSet::from(["model-a".to_owned()]),
                    start: 0,
                    degree: 1,
                    lookahead: None,
                    prewarm: None,
                },
            );
        }
        let plan_c = test_plan("model-c", "env-shared", 1);
        let (start_c, permit_c) = pool
            .place(&plan_c, (Some(&RootKey::unscoped(13)), None), None, &mut vec![None; 2])
            .expect("place model-c");
        assert_eq!(start_c, 1, "Model C must pick cold GPU 1 to preserve Model A on GPU 0");
        drop(permit_c);

        // GPU 0 holds Model B in Host RAM, GPU 1 holds Model A in VRAM -> Model B picks GPU 0.
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.clear();
            levels.insert(ConstructionLaneKey::new("model-b", 0), resident(Level::Host, 1, 2001));
            levels.insert(ConstructionLaneKey::new("model-a", 1), resident(Level::Gpu, 1, 2002));
        }
        let (start_b_ram, permit_b_ram) = pool
            .place(&plan_b, (Some(&RootKey::unscoped(14)), None), None, &mut vec![None; 2])
            .expect("place model-b from ram");
        assert_eq!(start_b_ram, 0, "Model B must prefer host-RAM GPU 0 over evicting Model A on GPU 1");
        drop(permit_b_ram);

        pool.stop().expect("stop pool");
    }

    #[test]
    fn four_gpu_width_two_pool_affinity_and_placement() {
        let (_dir, pool) = make_pool("0,1,2,3");

        // GPUs 0..2 hold Model A (VRAM, width=2), GPUs 2..4 hold Model B (VRAM, width=2).
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(ConstructionLaneKey::new("model-a-2x", 0), resident(Level::Gpu, 2, 3001));
            levels.insert(ConstructionLaneKey::new("model-b-2x", 2), resident(Level::Gpu, 2, 3002));
        }

        let aff_b = pool.gpu_affinity("model-b-2x");
        assert_eq!(aff_b.vram_lanes, vec![2..4]);
        assert_eq!(aff_b.other_vram_lanes, vec![0..2]);

        let _hold_b = pool.allocations.register(RootKey::unscoped(20), 2);
        let mut claims = vec![None; 4];
        let (lane, _) = pool.allocations.lane_with_affinity(&RootKey::unscoped(20), &mut claims, &aff_b);
        assert_eq!(lane, crate::scheduler::allocation::Lane::Held { lane: 2..4, new: true });
        pool.allocations.release(&RootKey::unscoped(20));

        let plan_b = test_plan("model-b-2x", "env-2x", 2);
        let (start, permit) = pool
            .place(&plan_b, (Some(&RootKey::unscoped(21)), None), None, &mut vec![None; 4])
            .expect("place width-2 model-b");
        assert_eq!(start, 2, "width-2 Model B must land on warm contiguous lane 2..4");
        drop(permit);

        pool.stop().expect("stop pool");
    }

    #[test]
    fn rank_placement_starts_preserves_env_and_room_tiebreakers_on_cold_gpus() {
        let empty = crate::scheduler::allocation::GpuAffinity::default();
        // When both GPUs are equally cold, an idle executor of the same env wins.
        assert_eq!(rank_placement_starts(0..2, 1, &empty, &[1], &BTreeMap::new()), vec![1, 0]);
        // When neither hosts the env, the GPU with more free VRAM room wins (cl-1119).
        let room = BTreeMap::from([(0, 10_000), (1, 80_000)]);
        assert_eq!(rank_placement_starts(0..2, 1, &empty, &[], &room), vec![1, 0]);
        // When all else is equal, lowest GPU index wins.
        assert_eq!(rank_placement_starts(0..3, 1, &empty, &[], &BTreeMap::new()), vec![0, 1, 2]);
        // Interactive LLM (`prefer_high_gpu = true`) picks the highest cold GPU index first.
        let llm_cold = crate::scheduler::allocation::GpuAffinity {
            prefer_high_gpu: true,
            ..Default::default()
        };
        assert_eq!(rank_placement_starts(0..2, 1, &llm_cold, &[], &BTreeMap::new()), vec![1, 0]);
        assert_eq!(rank_placement_starts(0..3, 1, &llm_cold, &[], &BTreeMap::new()), vec![2, 1, 0]);
    }

    #[test]
    fn multi_gpu_qwen4_and_diffusion_stay_on_separate_gpus_without_flip_flopping() {
        let (_dir, pool) = make_pool("0,1");
        let llm_exec = crate::native_executor::NativeExecutor::Llm(std::path::PathBuf::from(
            "/usr/local/bin/cozy-llama",
        ));
        let strassen_exec = crate::native_executor::NativeExecutor::Strassen(
            std::path::PathBuf::from("/usr/local/bin/cozy-runtime"),
        );

        let plan_qwen4 = test_plan("qwen4-ask", "env-qwen4", 1);
        let plan_flux2 = test_plan("flux2-gen", "env-strassen-1", 1);
        let plan_zimage = test_plan("zimage-gen", "env-strassen-1", 1);

        // 1. Cold 2x H100 boot: `qwen4/ask` lands on GPU 1 while `flux2` lands on GPU 0.
        let (qwen_start, qwen_permit) = pool
            .place_with_executor(&plan_qwen4, (Some(&RootKey::unscoped(1)), None), None, Some(&llm_exec), &mut vec![None; 2])
            .expect("place cold qwen4");
        assert_eq!(qwen_start, 1, "cold standalone LLM must prefer highest GPU (GPU 1)");
        drop(qwen_permit);

        // Record `qwen4-ask` resident on GPU 1 in `levels` + `leaders`.
        pool.levels
            .lock()
            .unwrap()
            .insert(ConstructionLaneKey::new("qwen4-ask", 1), resident(Level::Gpu, 1, 5001));
        pool.leaders.lock().unwrap().insert(
            5001,
            Leader {
                private_project: None,
                birth: fake_birth(5001),
                env: "env-qwen4".into(),
                constructions: std::collections::BTreeSet::from(["qwen4-ask".to_owned()]),
                start: 1,
                degree: 1,
                lookahead: None,
                prewarm: None,
            },
        );

        // 2. First diffusion model `flux2` lands on GPU 0 (leaving `qwen4` untouched on GPU 1).
        let (flux_start, flux_permit) = pool
            .place_with_executor(&plan_flux2, (Some(&RootKey::unscoped(2)), None), None, Some(&strassen_exec), &mut vec![None; 2])
            .expect("place flux2");
        assert_eq!(flux_start, 0, "diffusion model must land on GPU 0 while qwen4 holds GPU 1");
        drop(flux_permit);

        // Record `flux2-gen` (VRAM) + demoted `sdxl-gen` (Host RAM) on GPU 0 in `cozy-runtime`.
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(ConstructionLaneKey::new("flux2-gen", 0), resident(Level::Gpu, 1, 6001));
            levels.insert(ConstructionLaneKey::new("sdxl-gen", 0), resident(Level::Host, 1, 6001));
        }
        pool.lane_leaders.lock().unwrap().insert(
            SessionKey::new("env-strassen-1", 0),
            Leader {
                private_project: None,
                birth: fake_birth(6001),
                env: "env-strassen-1".into(),
                constructions: std::collections::BTreeSet::from([
                    "flux2-gen".to_owned(),
                    "sdxl-gen".to_owned(),
                ]),
                start: 0,
                degree: 1,
                lookahead: None,
                prewarm: None,
            },
        );

        // 3. Second diffusion model `zimage` arrives: GPU 0 has `flux2` (VRAM) + `sdxl` (Host RAM),
        //    GPU 1 has `qwen4` (VRAM, conflicting standalone `cozy-llama`). `zimage` MUST stay on
        //    GPU 0 (same `cozy-runtime` executor) instead of evicting `qwen4` on GPU 1!
        let conflicts_zimage = pool.conflicting_executor_lanes(&plan_zimage, Some(&strassen_exec));
        assert_eq!(conflicts_zimage, vec![1..2]);
        let (zimage_start, zimage_permit) = pool
            .place_with_executor(&plan_zimage, (Some(&RootKey::unscoped(3)), None), None, Some(&strassen_exec), &mut vec![None; 2])
            .expect("place zimage");
        assert_eq!(
            zimage_start, 0,
            "new diffusion model must stay on cozy-runtime GPU 0 instead of evicting qwen4 on GPU 1"
        );
        drop(zimage_permit);

        // 4. Subsequent `qwen4/ask` hits warm GPU 1 every time.
        let (qwen_warm_start, qwen_warm_permit) = pool
            .place_with_executor(&plan_qwen4, (Some(&RootKey::unscoped(4)), None), None, Some(&llm_exec), &mut vec![None; 2])
            .expect("place warm qwen4");
        assert_eq!(qwen_warm_start, 1, "subsequent qwen4/ask must stay pinned to warm GPU 1");
        drop(qwen_warm_permit);

        // 5. Runtime-owned `sidecar-llm:*` on GPU 1 must NOT be treated as a conflicting
        //    `cozy-runtime` lane against `qwen4/ask`.
        pool.levels.lock().unwrap().insert(
            ConstructionLaneKey::new("sidecar-llm:sha256:te-qwen", 1),
            resident(Level::Gpu, 1, 6001),
        );
        let conflicts_qwen4 = pool.conflicting_executor_lanes(&plan_qwen4, Some(&llm_exec));
        assert_eq!(
            conflicts_qwen4,
            vec![0..1],
            "sidecar-llm on GPU 1 must not falsely flag GPU 1 as conflicting for qwen4"
        );

        pool.stop().expect("stop pool");
    }

    #[test]
    fn reconcile_resident_models_demotes_evicts_and_reports_active_gpu_sessions() {
        let (dir, pool) = make_pool("0,1");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");
        let mut session = make_stub_session(
            "env-strassen",
            0,
            1,
            BTreeMap::from([
                ("model-a".to_owned(), Level::Gpu),
                ("model-b".to_owned(), Level::Gpu),
                ("model-c".to_owned(), Level::Gpu),
            ]),
        );
        session
            .loaded_manifests
            .insert("model-a".into(), vec!["sha256:a".into()]);
        session
            .loaded_manifests
            .insert("model-b".into(), vec!["sha256:b".into()]);
        session
            .loaded_manifests
            .insert("model-c".into(), vec!["sha256:c".into()]);

        // Active checked-out session recorded before Invoke is immediately visible in `resident()`.
        pool.record_active_gpu_level(&session, "model-b");
        let active_resident = pool.resident();
        assert_eq!(active_resident.len(), 1);
        assert_eq!(active_resident[0].level, "gpu");
        assert_eq!(active_resident[0].gpus, vec![0]);
        assert_eq!(active_resident[0].checkpoints, vec!["sha256:b"]);

        // Runtime reports: model-b stayed on GPU, model-a demoted to Host RAM, model-c evicted Cold.
        let snapshot = vec![
            executor_api::ResidentModel {
                construction: "model-b".into(),
                gpu: 0,
                tier: executor_api::ResidencyTier::Gpu,
                checkpoints: vec![],
                needs_load: false,
            },
            executor_api::ResidentModel {
                construction: "model-a".into(),
                gpu: 0,
                tier: executor_api::ResidencyTier::Ram,
                checkpoints: vec![],
                needs_load: false,
            },
            executor_api::ResidentModel {
                construction: "model-c".into(),
                gpu: 0,
                tier: executor_api::ResidencyTier::Cold,
                checkpoints: vec![],
                needs_load: false,
            },
        ];
        pool.reconcile_resident_models(&mut session, &snapshot);

        assert_eq!(session.loaded.get("model-b"), Some(&Level::Gpu));
        assert_eq!(session.loaded.get("model-a"), Some(&Level::Host));
        // Evicted model-c stays in `session.loaded` at `Level::Imported` (no redundant Load),
        // but MUST NOT remain in `Pool::levels` or `StatusFrame::resident`.
        assert_eq!(session.loaded.get("model-c"), Some(&Level::Imported));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-c", 0)));
        assert_eq!(pool.gpu_affinity("model-b").vram_lanes, vec![0..1]);
        assert_eq!(pool.gpu_affinity("model-a").ram_lanes, vec![0..1]);
        assert!(pool.gpu_affinity("model-a").vram_lanes.is_empty());
        assert!(pool.gpu_affinity("model-c").vram_lanes.is_empty());
        assert!(pool.gpu_affinity("model-c").ram_lanes.is_empty());

        // Returning via `keep_idle` MUST NOT resurrect evicted `model-c` or demoted `model-a`!
        let disp = pool.keep_idle(&engine, session).expect("keep_idle");
        assert!(matches!(disp, Disposition::Cached));
        assert!(!pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("model-c", 0)));
        let res = pool.resident();
        let gpu_res = res.iter().find(|r| r.level == "gpu").expect("gpu resident");
        let host_res = res.iter().find(|r| r.level == "host").expect("host resident");
        assert_eq!(gpu_res.checkpoints, vec!["sha256:b"]);
        assert_eq!(host_res.checkpoints, vec!["sha256:a"]);
        assert!(!res.iter().any(|r| r.checkpoints.iter().any(|c| c == "sha256:c")));

        pool.stop().expect("stop pool");
    }

    #[test]
    fn reconcile_resident_models_handles_cozy_llama_needs_load_and_sidecar_checkpoints() {
        let (_dir, pool) = make_pool("0,1");
        let mut session = make_stub_session(
            "env-llm",
            1,
            1,
            BTreeMap::from([("vlm-qwen4".to_owned(), Level::Gpu)]),
        );
        session
            .loaded_manifests
            .insert("vlm-qwen4".into(), vec!["sha256:qwen4".into()]);

        // 1. Standalone `cozy-llama` on GPU 1 (`local gpu=0` -> envelope GPU 1) unloads into
        //    `pinned_host_cache` (`needs_load = true`, `tier = Ram`) plus a warm sidecar checkpoint.
        let snap1 = vec![
            executor_api::ResidentModel {
                construction: "vlm-qwen4".into(),
                gpu: 0,
                tier: executor_api::ResidencyTier::Ram,
                checkpoints: vec![],
                needs_load: true,
            },
            executor_api::ResidentModel {
                construction: "sidecar-llm:sha256:te-qwen".into(),
                gpu: 0,
                tier: executor_api::ResidencyTier::Gpu,
                checkpoints: vec!["sha256:te-qwen".into()],
                needs_load: false,
            },
        ];
        pool.reconcile_resident_models(&mut session, &snap1);

        // `needs_load = true` removes from `session.loaded` so Engine sends `Command::Load` next
        // time, while keeping `Level::Host` in `Pool::levels` and `StatusFrame::resident`!
        assert!(!session.loaded.contains_key("vlm-qwen4"));
        assert_eq!(pool.gpu_affinity("vlm-qwen4").ram_lanes, vec![1..2]);
        // Warm sidecar is reported in `resident()` at `"gpu"` on GPU 1, counts as
        // `other_vram_lanes` on GPU 1, and does NOT pollute `levels()` or `warm_gpu_constructions()`.
        let res = pool.resident();
        assert!(res.iter().any(|r| {
            r.level == "host" && r.gpus == vec![1] && r.checkpoints == vec!["sha256:qwen4"]
        }));
        assert!(res.iter().any(|r| {
            r.level == "gpu" && r.gpus == vec![1] && r.checkpoints == vec!["sha256:te-qwen"]
        }));
        assert!(pool.warm_gpu_constructions().is_empty());
        assert_eq!(pool.gpu_affinity("other-dit").other_vram_lanes, vec![1..2]);
        assert!(!pool.levels().contains_key(&(String::new(), String::new())));

        // 2. Subsequent reply without the sidecar or `vlm-qwen4` (after `ReclaimIdleLlmSidecar`
        //    and `pinned_host_cache` eviction) MUST prune BOTH the sidecar AND the ghost
        //    `needs_load` `Level::Host` entry from `Pool::levels` and `Pool::resident()`.
        pool.reconcile_resident_models(&mut session, &[]);
        assert!(
            !pool.levels.lock().unwrap().contains_key(&ConstructionLaneKey::new("vlm-qwen4", 1)),
            "evicted needs_load Host-RAM construction must be pruned from Pool::levels"
        );
        assert!(pool.gpu_affinity("vlm-qwen4").ram_lanes.is_empty());
        let res_after = pool.resident();
        assert!(!res_after
            .iter()
            .any(|r| r.checkpoints.iter().any(|c| c == "sha256:te-qwen")));
        assert!(
            !res_after
                .iter()
                .any(|r| r.checkpoints.iter().any(|c| c == "sha256:qwen4")),
            "evicted needs_load Host-RAM checkpoint must disappear from Pool::resident()"
        );

        pool.stop().expect("stop pool");
    }

    #[test]
    fn record_active_gpu_level_skips_deviceless_sessions() {
        let (_dir, pool) = make_pool("0,1");
        let mut deviceless = make_stub_session(
            "env-cpu",
            0,
            0,
            BTreeMap::from([("cpu-tool".to_owned(), Level::Host)]),
        );
        deviceless
            .loaded_manifests
            .insert("cpu-tool".into(), vec!["sha256:cpu".into()]);

        pool.record_active_gpu_level(&deviceless, "cpu-tool");
        assert!(
            pool.levels.lock().unwrap().is_empty(),
            "deviceless (degree == 0) invoke must not pollute GPU 0 in Pool::levels"
        );
        assert!(pool.warm_gpu_constructions_by_device().is_empty());
        assert!(pool.resident().is_empty());

        pool.stop().expect("stop pool");
    }

    #[test]
    fn warm_gpu_constructions_by_device_tracks_per_gpu_locality_and_excludes_sidecars() {
        let (_dir, pool) = make_pool("0,1");
        {
            let mut levels = pool.levels.lock().unwrap();
            levels.insert(ConstructionLaneKey::new("model-h3", 0), resident(Level::Gpu, 1, 1001));
            levels.insert(ConstructionLaneKey::new("model-qwen", 1), resident(Level::Gpu, 1, 1002));
            levels.insert(ConstructionLaneKey::new("model-flux-ram", 0), resident(Level::Host, 1, 1001));
            levels.insert(
                ConstructionLaneKey::new("sidecar-llm:sha256:te", 1),
                resident(Level::Gpu, 1, 1002),
            );
        }

        let by_gpu = pool.warm_gpu_constructions_by_device();
        assert_eq!(
            by_gpu.get(&0),
            Some(&std::collections::HashSet::from(["model-h3".to_owned()]))
        );
        assert_eq!(
            by_gpu.get(&1),
            Some(&std::collections::HashSet::from(["model-qwen".to_owned()]))
        );
        assert_eq!(pool.free_gpu_devices(), vec![0, 1]);

        pool.stop().expect("stop pool");
    }

    #[test]
    fn prepare_gpu_call_evicts_idle_cross_executor_on_overlapping_gpu_only() {
        let (dir, pool) = make_pool("0,1");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");

        // GPU 0 holds an idle standalone `cozy-llm` (`qwen4/ask`), GPU 1 holds an idle `cozy-llm`
        // (`qwen3.6/ask`). Both are non-Strassen isolated executors in `Pool::sessions`.
        let llm_gpu0 = make_stub_session(
            "env-qwen4-ask",
            0,
            1,
            BTreeMap::from([("qwen4-ask".to_owned(), Level::Gpu)]),
        );
        let llm_gpu0_birth = llm_gpu0.executor.birth.clone();
        let llm_gpu1 = make_stub_session(
            "env-qwen36-ask",
            1,
            1,
            BTreeMap::from([("qwen36-ask".to_owned(), Level::Gpu)]),
        );
        let llm_gpu1_birth = llm_gpu1.executor.birth.clone();

        assert!(matches!(
            pool.keep_idle(&engine, llm_gpu0).expect("cache llm gpu0"),
            Disposition::Cached
        ));
        assert!(matches!(
            pool.keep_idle(&engine, llm_gpu1).expect("cache llm gpu1"),
            Disposition::Cached
        ));
        assert_eq!(pool.sessions.lock().unwrap().len(), 2);

        // 1. Incoming single-GPU `cozy-runtime` (`hunyuan-image-3`) on GPU 0 proactively evicts
        //    GPU 0's idle `cozy-llm` process while leaving GPU 1's idle `cozy-llm` untouched.
        let incoming_strassen = make_stub_session(
            "env-strassen-unified",
            0,
            1,
            BTreeMap::from([("hunyuan-image-3".to_owned(), Level::Gpu)]),
        );
        let retired = pool
            .prepare_gpu_call(&engine, "", &incoming_strassen)
            .expect("prepare_gpu_call strassen on gpu 0");
        assert_eq!(retired, 1, "must retire conflicting idle cozy-llm on GPU 0");
        assert!(
            llm_gpu0_birth.ended().unwrap_or(false),
            "evicted standalone cozy-llm on GPU 0 must have exited cleanly"
        );
        assert!(
            !llm_gpu1_birth.ended().unwrap_or(true),
            "disjoint GPU 1 idle cozy-llm must remain alive"
        );
        {
            let sessions = pool.sessions.lock().unwrap();
            assert_eq!(sessions.len(), 1);
            assert!(sessions.contains_key(&SessionKey::new("env-qwen36-ask", 1)));
        }

        // 2. Return `cozy-runtime` idle on GPU 0, then verify reverse transition: incoming
        //    standalone `cozy-llm` on GPU 0 retires idle `cozy-runtime` on GPU 0 only.
        let strassen_birth = incoming_strassen.executor.birth.clone();
        assert!(matches!(
            pool.keep_idle(&engine, incoming_strassen)
                .expect("cache strassen gpu0"),
            Disposition::Cached
        ));
        let incoming_llm = make_stub_session(
            "env-qwen4-ask-2",
            0,
            1,
            BTreeMap::from([("qwen4-ask".to_owned(), Level::Gpu)]),
        );
        let retired_reverse = pool
            .prepare_gpu_call(&engine, "", &incoming_llm)
            .expect("prepare_gpu_call llm on gpu 0");
        assert_eq!(retired_reverse, 1);
        assert!(
            strassen_birth.ended().unwrap_or(false),
            "idle cozy-runtime on GPU 0 must exit when standalone cozy-llm takes GPU 0"
        );
        assert!(
            pool.sessions
                .lock()
                .unwrap()
                .contains_key(&SessionKey::new("env-qwen36-ask", 1)),
            "disjoint GPU 1 idle session must still stay cached"
        );

        drop(incoming_llm);
        pool.stop().expect("stop pool");
    }

    #[test]
    fn concurrent_qwen4_cozy_llama_serialized_on_65gb_host_and_reuses_warm_gpu() {
        // Reproduce live `MG-1` (`exusiai`): `2× 16 GiB GPU / 65 GB host RAM` with two concurrent
        // 23 GB `qwen4-35b-a3b` `cozy-llama` prompt-enhancement requests.
        const GIB: u64 = 1 << 30;
        let (dir, pool) = make_pool("0,1");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");
        pool.set_simulated_host_ram_bytes(65 * GIB, 58 * GIB);

        let llm_exec = crate::native_executor::NativeExecutor::Llm(std::path::PathBuf::from(
            "/usr/local/bin/cozy-llama",
        ));
        let strassen_exec = crate::native_executor::NativeExecutor::Strassen(
            std::path::PathBuf::from("/usr/local/bin/cozy-runtime"),
        );

        let mut plan_qwen4 = test_plan("qwen4-ask", "env-qwen4", 1);
        plan_qwen4.slots.push(PlanSlot {
            binding: executor_api::Binding {
                model_class: "CozyLlama".into(),
                snapshot: "sha256:qwen4-35b-a3b".into(),
                components: vec!["model".into()],
                ..Default::default()
            },
            lane: "q4_k_m".into(),
            precision: "q4_k_m".into(),
            selected_encoded_bytes: 23 * GIB,
            on_demand: false,
            placeable: vec![],
            adapted: None,
            view: None,
        });
        let plan_sdxl = test_plan("sdxl-base", "env-strassen", 1);

        let root1 = RootKey::unscoped(1);
        let root2 = RootKey::unscoped(2);
        let root_sdxl = RootKey::unscoped(3);

        // 1. First `qwen4` request lands on GPU 1 (`prefer_high_gpu`) and reserves host RAM
        //    in the single node-wide `HostRamBudget`.
        let mut claims1 = vec![None; 2];
        let (start1, permit1) = pool
            .place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&root1), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims1,
            )
            .expect("first 23 GiB qwen4 must be admitted on 65 GiB host");
        assert_eq!(start1, 1);
        assert!(
            pool.host_budget().reserved_bytes() >= 23 * GIB,
            "first qwen4 must reserve host RAM in HostRamBudget"
        );

        // 2. Second concurrent `qwen4` request arrives while GPU 1 is busy and GPU 0 is FREE:
        //    spawning a second 23 GiB `cozy-llama` on GPU 0 would OOM the 65 GiB host, so
        //    placement MUST defer (returning `None`), claim GPU 1 (to reuse warm qwen4), and
        //    leave GPU 0 unclaimed for diffusion work (`sdxl`)!
        let mut claims2 = vec![None; 2];
        let placed2 = pool.place_for_dispatch(
            &engine,
            &plan_qwen4,
            (Some(&root2), None),
            None,
            api::machine::RequestPriority::Interactive,
            Some(&llm_exec),
            &mut claims2,
        );
        assert!(
            placed2.is_none(),
            "second concurrent 23 GiB cozy-llama MUST NOT spawn on GPU 0 when 2×23 GiB exceeds 65 GiB host budget"
        );
        assert_eq!(
            claims2[1].as_ref(),
            Some(&root2),
            "waiting qwen4 must claim active LLM GPU 1 for warm reuse"
        );
        assert_eq!(
            claims2[0], None,
            "free GPU 0 must stay unclaimed so parallel sdxl renders can run there"
        );

        // 3. Unrelated `sdxl` (`cozy-runtime`) CAN run immediately on free GPU 0 while `qwen4`
        //    runs on GPU 1!
        let (sdxl_start, sdxl_permit) = pool
            .place_for_dispatch(
                &engine,
                &plan_sdxl,
                (Some(&root_sdxl), None),
                None,
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims2,
            )
            .expect("sdxl must still run on free GPU 0 while qwen4 runs on GPU 1");
        assert_eq!(sdxl_start, 0);

        // 4. First `qwen4` finishes loading/running on GPU 1 (leaving `qwen4-ask` warm on GPU 1)
        //    and releases its `Permit` -> its LLM host RAM reservation is immediately freed while
        //    concurrent `sdxl` retains its own non-overlapping Strassen grant.
        assert!(
            sdxl_permit.host_grant_bytes() > 0
                && permit1.host_grant_bytes() + sdxl_permit.host_grant_bytes()
                    <= pool.host_budget().total_budget_bytes(),
            "concurrent qwen4 + sdxl grants must not overlap or exceed node host budget"
        );
        pool.levels
            .lock()
            .unwrap()
            .insert(ConstructionLaneKey::new("qwen4-ask", 1), resident(Level::Gpu, 1, 9001));
        pool.leaders.lock().unwrap().insert(
            9001,
            Leader {
                private_project: None,
                birth: fake_birth(9001),
                env: "env-qwen4".into(),
                constructions: std::collections::BTreeSet::from(["qwen4-ask".to_owned()]),
                start: 1,
                degree: 1,
                lookahead: None,
                prewarm: None,
            },
        );
        drop(permit1);
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            sdxl_permit.host_grant_bytes(),
            "dropping LLM Permit must release its HostRamBudget reservation before waking waiters while keeping concurrent Strassen grant intact"
        );

        // 5. Waiting second `qwen4` now immediately reuses warm GPU 1 (zero duplicate spawn!).
        let mut claims_retry = vec![None; 2];
        let (start2, permit2) = pool
            .place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&root2), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_retry,
            )
            .expect("second qwen4 must run once first finishes on GPU 1");
        assert_eq!(start2, 1, "second qwen4 must reuse warm GPU 1");
        assert!(
            pool.host_budget().reserved_bytes() <= pool.host_budget().total_budget_bytes(),
            "reused qwen4 + active sdxl must stay within total host budget"
        );
        drop(permit2);
        drop(sdxl_permit);
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            0,
            "dropping all active permits must restore HostRamBudget to 0"
        );

        // 6. On a roomy 128 GiB host (`budget = 96 GiB`), two concurrent 23 GiB `cozy-llama`
        //    runs fit comfortably and CAN both be admitted across GPUs 1 and 0.
        pool.set_simulated_host_ram_bytes(128 * GIB, 110 * GIB);
        let mut claims_big = vec![None; 2];
        let (big1, big_p1) = pool
            .place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&RootKey::unscoped(10)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_big,
            )
            .expect("1st qwen4 on 128 GiB host");
        let (big2, big_p2) = pool
            .place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&RootKey::unscoped(11)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_big,
            )
            .expect("2nd concurrent qwen4 fits inside 128 GiB host budget");
        assert_ne!(big1, big2);
        drop(big_p1);
        drop(big_p2);

        // 7. On a tight 32 GiB host (`budget = 24 GiB`), the FIRST/sole 23 GiB `qwen4` must
        //    never deadlock even though its conservative host estimate exceeds 24 GiB, while a
        //    second concurrent one is still serialized.
        pool.set_simulated_host_ram_bytes(32 * GIB, 26 * GIB);
        let mut claims_tight = vec![None; 2];
        let (_t1, tp1) = pool
            .place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&RootKey::unscoped(20)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_tight,
            )
            .expect("sole qwen4 on 32 GiB host must never deadlock");
        assert!(
            pool.place_for_dispatch(
                &engine,
                &plan_qwen4,
                (Some(&RootKey::unscoped(21)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_tight,
            )
            .is_none(),
            "second concurrent qwen4 on 32 GiB host must still be serialized"
        );
        drop(tp1);

        // 8. Idle 23 GiB `cozy-llama` cached on GPU 1 is proactively retired before GPU 0 spawns
        //    a second `cozy-llama` on the 65 GiB host.
        pool.set_simulated_host_ram_bytes(65 * GIB, 58 * GIB);
        let mut idle_llm_gpu1 = make_stub_session(
            "env-qwen4",
            1,
            1,
            BTreeMap::from([("qwen4-ask".to_owned(), Level::Gpu)]),
        );
        idle_llm_gpu1.llm_host_bytes = pool.plan_llm_host_ram_bytes(&plan_qwen4, Some(&llm_exec));
        let idle_birth = idle_llm_gpu1.executor.birth.clone();
        assert!(matches!(
            pool.keep_idle(&engine, idle_llm_gpu1)
                .expect("cache idle qwen4 on gpu 1"),
            Disposition::Cached
        ));
        let needed = pool.plan_llm_host_ram_bytes(&plan_qwen4, Some(&llm_exec));
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            needed,
            "cached idle cozy-llama must keep its retained host RAM charged in HostRamBudget"
        );
        pool.retire_idle_cozy_llama_on_other_lanes(0, Some("env-qwen4"), needed, true, None, 0);
        assert!(
            idle_birth.ended().unwrap_or(false),
            "idle 23 GiB cozy-llama on GPU 1 must be retired before spawning on GPU 0 under 65 GiB host budget"
        );
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            0,
            "retiring idle cozy-llama must release its retained HostRamBudget lease"
        );
        assert!(
            !pool
                .sessions
                .lock()
                .unwrap()
                .contains_key(&SessionKey::new("env-qwen4", 1))
        );
        pool.stop().expect("stop pool");
    }

    #[test]
    fn atomic_strassen_and_llm_host_grants_never_overlap_and_charge_retained_caches() {
        const GIB: u64 = 1 << 30;
        let (dir, pool) = make_pool("0,1,2,3");
        let engine = Engine::open(&dir.path().join("exec"), pool.store.clone()).expect("engine");
        // 64 GiB host -> 48 GiB node-wide HostRamBudget ceiling.
        pool.set_simulated_host_ram_bytes(64 * GIB, 58 * GIB);
        let budget_cap = pool.host_budget().total_budget_bytes();
        assert_eq!(budget_cap, 48 * GIB);

        let strassen_exec = crate::native_executor::NativeExecutor::Strassen(
            std::path::PathBuf::from("/usr/local/bin/cozy-runtime"),
        );
        let llm_exec = crate::native_executor::NativeExecutor::Llm(
            std::path::PathBuf::from("/usr/local/bin/cozy-llama"),
        );

        let weighted_strassen = |name: &str, bytes: u64| {
            let mut plan = test_plan(name, "env-strassen", 1);
            plan.slots.push(PlanSlot {
                binding: executor_api::Binding {
                    model_class: "Flux2".into(),
                    snapshot: format!("sha256:{name}"),
                    components: vec!["transformer".into()],
                    ..Default::default()
                },
                lane: "q8".into(),
                precision: "q8".into(),
                selected_encoded_bytes: bytes,
                on_demand: false,
                placeable: vec![],
                adapted: None,
                view: None,
            });
            plan
        };
        let mut plan_llm = test_plan("llm-14g", "env-llm", 1);
        plan_llm.slots.push(PlanSlot {
            binding: executor_api::Binding {
                model_class: "CozyLlama".into(),
                snapshot: "sha256:llm-14g".into(),
                components: vec!["model".into()],
                ..Default::default()
            },
            lane: "q4_k_m".into(),
            precision: "q4_k_m".into(),
            selected_encoded_bytes: 16 * GIB,
            on_demand: false,
            placeable: vec![],
            adapted: None,
            view: None,
        });
        // 16 GiB weights + 25% overhead (4 GiB) = 20 GiB LLM host estimate.
        assert_eq!(pool.plan_llm_host_ram_bytes(&plan_llm, Some(&llm_exec)), 20 * GIB);

        // Two overlapping Strassen workers (12 GiB weights -> 15 GiB desired each).
        let plan_s1 = weighted_strassen("flux-a", 12 * GIB);
        let plan_s2 = weighted_strassen("flux-b", 12 * GIB);
        let plan_s3 = weighted_strassen("flux-c", 12 * GIB);
        let mut claims = vec![None; 4];

        let (g0, p1) = pool
            .place_for_dispatch(
                &engine,
                &plan_s1,
                (Some(&RootKey::unscoped(1)), None),
                None,
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims,
            )
            .expect("strassen 1 placed");
        let (g1, p2) = pool
            .place_for_dispatch(
                &engine,
                &plan_s2,
                (Some(&RootKey::unscoped(2)), None),
                None,
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims,
            )
            .expect("strassen 2 placed");
        assert_ne!(g0, g1);
        assert_eq!(p1.host_grant_bytes(), 15 * GIB);
        assert_eq!(p2.host_grant_bytes(), 15 * GIB);
        assert_eq!(pool.host_budget().reserved_bytes(), 30 * GIB);
        assert_eq!(pool.host_budget().available_bytes(), 18 * GIB);
        assert!(p1.host_grant_bytes() + p2.host_grant_bytes() <= budget_cap);

        // A 20 GiB LLM cannot overcommit the remaining 18 GiB while both Strassen workers run!
        let mut claims_llm_blocked = vec![None; 4];
        assert!(
            pool.place_for_dispatch(
                &engine,
                &plan_llm,
                (Some(&RootKey::unscoped(3)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_llm_blocked,
            )
            .is_none(),
            "LLM requiring 20 GiB must defer when 30 GiB is held by active Strassen workers on a 48 GiB budget"
        );

        // Release Strassen 2 (cancellation/completion) -> restores 15 GiB (available = 33 GiB).
        drop(p2);
        assert_eq!(pool.host_budget().reserved_bytes(), 15 * GIB);
        assert_eq!(pool.host_budget().available_bytes(), 33 * GIB);

        // Place the 20 GiB LLM alongside Strassen 1 (15 + 20 = 35 GiB, leaving 13 GiB).
        let mut claims_llm = vec![None; 4];
        let (g_llm, p_llm) = pool
            .place_for_dispatch(
                &engine,
                &plan_llm,
                (Some(&RootKey::unscoped(4)), None),
                None,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                &mut claims_llm,
            )
            .expect("20 GiB LLM fits alongside 15 GiB Strassen 1");
        assert_eq!(p_llm.host_grant_bytes(), 20 * GIB);
        assert_eq!(pool.host_budget().reserved_bytes(), 35 * GIB);
        assert_eq!(pool.host_budget().available_bytes(), 13 * GIB);

        // Strassen 2 desires 15 GiB, atomically receives the remaining 13 GiB (exhausting budget).
        let (g2, p2b) = pool
            .place_for_dispatch(
                &engine,
                &plan_s2,
                (Some(&RootKey::unscoped(5)), None),
                None,
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims_llm,
            )
            .expect("strassen 2b placed");
        assert_ne!(g2, g_llm);
        assert_eq!(p2b.host_grant_bytes(), 13 * GIB);
        assert_eq!(pool.host_budget().reserved_bytes(), 48 * GIB);
        assert_eq!(pool.host_budget().available_bytes(), 0);

        // Fourth worker (Strassen 3) is admitted on the remaining GPU with an explicit 0-byte grant!
        let (_g3, p3) = pool
            .place_for_dispatch(
                &engine,
                &plan_s3,
                (Some(&RootKey::unscoped(6)), None),
                None,
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims_llm,
            )
            .expect("strassen 3 placed with explicit zero host-RAM credit");
        assert_eq!(p3.host_grant_bytes(), 0);
        let total_outstanding =
            p1.host_grant_bytes() + p_llm.host_grant_bytes() + p2b.host_grant_bytes() + p3.host_grant_bytes();
        assert_eq!(total_outstanding, 48 * GIB);
        assert!(total_outstanding <= budget_cap);

        // Drop all active permits -> budget returns to 0.
        drop(p3);
        drop(p2b);
        drop(p_llm);
        drop(p1);
        assert_eq!(pool.host_budget().reserved_bytes(), 0);
        assert_eq!(pool.host_budget().available_bytes(), 48 * GIB);

        // Retained warm idle Strassen host cache stays charged until worker loss/reap!
        let mut warm_host_session = make_stub_session(
            "env-strassen",
            0,
            1,
            BTreeMap::from([("flux-a".to_owned(), Level::Host)]),
        );
        warm_host_session
            .loaded_host_bytes
            .insert("flux-a".to_owned(), 12 * GIB);
        warm_host_session.last_host_ram_credit_bytes = Some(15 * GIB);
        let worker_birth = warm_host_session.executor.birth.clone();
        assert!(matches!(
            pool.keep_idle(&engine, warm_host_session).expect("cache warm host strassen"),
            Disposition::Cached
        ));
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            12 * GIB,
            "retained Level::Host Strassen cache must stay charged in HostRamBudget while idle"
        );
        assert_eq!(pool.host_budget().available_bytes(), 36 * GIB);

        // Placing onto the same warm lane reserves only the delta (15 - 12 = 3 GiB, zero
        // double-charging); dropping the permit (cancel/abort before run_on) restores the delta
        // while keeping the idle session's 12 GiB retained lease charged.
        let mut claims_reuse = vec![None; 4];
        let (reuse_gpu, reuse_permit) = pool
            .place_for_dispatch(
                &engine,
                &plan_s1,
                (Some(&RootKey::unscoped(7)), None),
                Some(0..1),
                api::machine::RequestPriority::Background,
                Some(&strassen_exec),
                &mut claims_reuse,
            )
            .expect("reuse warm lane 0");
        assert_eq!(reuse_gpu, 0);
        assert_eq!(reuse_permit.host_grant_bytes(), 3 * GIB);
        assert_eq!(pool.host_budget().reserved_bytes(), 15 * GIB);
        drop(reuse_permit);
        assert_eq!(pool.host_budget().reserved_bytes(), 12 * GIB);

        // Simulate abrupt worker crash/loss -> reap() removes dead session and restores full 48 GiB.
        if let Some(exact) = Exact::open(&worker_birth).expect("open worker Exact handle") {
            exact.kill().expect("kill worker sleeper");
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !worker_birth.ended().unwrap_or(false) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        pool.reap();
        assert_eq!(
            pool.host_budget().reserved_bytes(),
            0,
            "reaping crashed/lost worker must immediately release its retained host-RAM lease"
        );
        assert_eq!(pool.host_budget().available_bytes(), 48 * GIB);
        pool.stop().expect("stop pool");
    }

    #[test]
    fn oversized_llm_never_deadlocks_without_active_siblings_and_still_defers_active_sibling() {
        // Reproduce live `washuu` P0 deadlock (32 GiB host -> 24 GiB budget, incoming 45 GiB
        // `qwen4/ask`): must proceed when idle (cold, warm same-env, idle different-env LLM,
        // idle Strassen on same or other GPU), while still deferring when a sibling GPU is active.
        const GIB: u64 = 1 << 30;
        let llm_exec = crate::native_executor::NativeExecutor::Llm(std::path::PathBuf::from(
            "/usr/local/bin/cozy-llama",
        ));
        let llm_plan = |name: &str, env: &str, weight_bytes: u64| {
            let mut plan = test_plan(name, env, 1);
            plan.slots.push(PlanSlot {
                binding: executor_api::Binding {
                    model_class: "CozyLlama".into(),
                    snapshot: format!("sha256:{name}"),
                    components: vec!["model".into()],
                    ..Default::default()
                },
                lane: "q4_k_m".into(),
                precision: "q4_k_m".into(),
                selected_encoded_bytes: weight_bytes,
                on_demand: false,
                placeable: vec![],
                adapted: None,
                view: None,
            });
            plan
        };
        let place_llm = |pool: &Arc<Pool>,
                         engine: &Engine,
                         plan: &Plan,
                         seq: u64,
                         lane: Option<std::ops::Range<usize>>,
                         claims: &mut Claims| {
            pool.place_for_dispatch(
                engine,
                plan,
                (Some(&RootKey::unscoped(seq)), None),
                lane,
                api::machine::RequestPriority::Interactive,
                Some(&llm_exec),
                claims,
            )
        };
        let plan_qwen4 = llm_plan("qwen4-ask", "env-qwen4", 36 * GIB);
        let plan_gemma4 = llm_plan("gemma4-ask", "env-gemma4", 10 * GIB);

        // --- Single-GPU tight-RAM host (`washuu`: 1 GPU, 24 GiB budget, 45 GiB incoming) ---
        let (dir1, pool1) = make_pool("0");
        let eng1 = Engine::open(&dir1.path().join("exec"), pool1.store.clone()).expect("engine");
        pool1.set_simulated_host_ram_bytes(32 * GIB, 20 * GIB);
        let qwen4_needed = pool1.plan_llm_host_ram_bytes(&plan_qwen4, Some(&llm_exec));
        assert_eq!(qwen4_needed, 45 * GIB);

        // 1. Cold GPU 0.
        let mut c = vec![None; 1];
        let (gpu, p) = place_llm(&pool1, &eng1, &plan_qwen4, 1, None, &mut c)
            .expect("cold oversized LLM must never deadlock");
        assert_eq!((gpu, p.host_grant_bytes(), pool1.host_budget().reserved_bytes()), (0, 45 * GIB, 45 * GIB));
        drop(p);

        // 2. Warm same-env `cozy-llama` holding `retained_host_lease` (12 GiB < 45 GiB).
        let mut warm = make_stub_session("env-qwen4", 0, 1, BTreeMap::from([("qwen4-ask".into(), Level::Gpu)]));
        warm.llm_host_bytes = 12 * GIB;
        assert!(matches!(pool1.keep_idle(&eng1, warm).unwrap(), Disposition::Cached));
        let mut c = vec![None; 1];
        let (gpu, mut p) = place_llm(&pool1, &eng1, &plan_qwen4, 2, None, &mut c)
            .expect("warm same-env retained lease must never deadlock oversized LLM");
        assert_eq!((gpu, p.host_grant_bytes(), pool1.host_budget().reserved_bytes()), (0, 33 * GIB, 45 * GIB));
        let mut reused = pool1.sessions.lock().unwrap().remove(&SessionKey::new("env-qwen4", 0)).unwrap();
        p.absorb_session_lease(reused.retained_host_lease.take().unwrap());
        assert_eq!((p.host_grant_bytes(), pool1.host_budget().reserved_bytes()), (45 * GIB, 45 * GIB));
        let _ = reused.executor.terminate();
        drop(p);
        assert_eq!(pool1.host_budget().reserved_bytes(), 0);

        // 3. Idle different-env `cozy-llama` on GPU 0 (exact `PRO-33` -> `PRO-34` reproduction).
        let mut other_llm = make_stub_session("env-gemma4", 0, 1, BTreeMap::from([("gemma4-ask".into(), Level::Gpu)]));
        other_llm.llm_host_bytes = 12 * GIB;
        let other_birth = other_llm.executor.birth.clone();
        assert!(matches!(pool1.keep_idle(&eng1, other_llm).unwrap(), Disposition::Cached));
        let mut c = vec![None; 1];
        let (gpu, mut p) = place_llm(&pool1, &eng1, &plan_qwen4, 3, None, &mut c)
            .expect("PRO-33 -> PRO-34 idle different-env cozy-llama on GPU 0 must never deadlock");
        assert_eq!(gpu, 0);
        pool1.retire_idle_cozy_llama_on_other_lanes(0, Some("env-qwen4"), qwen4_needed, true, p.host_grant.as_mut(), qwen4_needed);
        assert!(other_birth.ended().unwrap_or(false));
        assert_eq!((p.host_grant_bytes(), pool1.host_budget().reserved_bytes()), (45 * GIB, 45 * GIB));
        drop(p);

        // 4. Idle Strassen (`Level::Host`) session on GPU 0 holding retained lease.
        let mut idle_s = make_stub_session("env-strassen", 0, 1, BTreeMap::from([("flux-a".into(), Level::Host)]));
        idle_s.loaded_host_bytes.insert("flux-a".into(), 12 * GIB);
        idle_s.last_host_ram_credit_bytes = Some(15 * GIB);
        let s_birth = idle_s.executor.birth.clone();
        assert!(matches!(pool1.keep_idle(&eng1, idle_s).unwrap(), Disposition::Cached));
        let mut c = vec![None; 1];
        let (gpu, mut p) = place_llm(&pool1, &eng1, &plan_qwen4, 4, None, &mut c)
            .expect("idle Strassen Level::Host lease on GPU 0 must never deadlock");
        assert_eq!(gpu, 0);
        pool1.retire_idle_cozy_llama_on_other_lanes(0, Some("env-qwen4"), qwen4_needed, true, p.host_grant.as_mut(), qwen4_needed);
        assert!(s_birth.ended().unwrap_or(false));
        assert_eq!((p.host_grant_bytes(), pool1.host_budget().reserved_bytes()), (45 * GIB, 45 * GIB));
        drop(p);
        pool1.stop().expect("stop pool1");

        // --- Multi-GPU tight-RAM host: reclaim idle GPU 1, but defer active GPU 1 ---
        let (dir2, pool2) = make_pool("0,1");
        let eng2 = Engine::open(&dir2.path().join("exec"), pool2.store.clone()).expect("engine");
        pool2.set_simulated_host_ram_bytes(32 * GIB, 20 * GIB);

        // 5. Idle `cozy-llama` on GPU 1 (`reclaimable_idle > 0`) -> GPU 0 proceeds & retires GPU 1.
        let mut idle_gpu1 = make_stub_session("env-gemma4", 1, 1, BTreeMap::from([("gemma4-ask".into(), Level::Gpu)]));
        idle_gpu1.llm_host_bytes = 12 * GIB;
        let idle1_birth = idle_gpu1.executor.birth.clone();
        assert!(matches!(pool2.keep_idle(&eng2, idle_gpu1).unwrap(), Disposition::Cached));
        let mut c = vec![None; 2];
        let (gpu, mut p) = place_llm(&pool2, &eng2, &plan_qwen4, 10, Some(0..1), &mut c)
            .expect("idle cozy-llama on GPU 1 must be reclaimable for GPU 0");
        assert_eq!(gpu, 0);
        pool2.retire_idle_cozy_llama_on_other_lanes(0, Some("env-qwen4"), qwen4_needed, true, p.host_grant.as_mut(), qwen4_needed);
        assert!(idle1_birth.ended().unwrap_or(false));
        assert_eq!((p.host_grant_bytes(), pool2.host_budget().reserved_bytes()), (45 * GIB, 45 * GIB));
        drop(p);

        // 6. Idle Strassen caches on BOTH GPUs 0 & 1 (all GPUs idle) -> proceeds without deadlock.
        for g in 0..2 {
            let mut s = make_stub_session("env-strassen", g, 1, BTreeMap::from([("flux-a".into(), Level::Host)]));
            s.loaded_host_bytes.insert("flux-a".into(), 10 * GIB);
            s.last_host_ram_credit_bytes = Some(12 * GIB);
            assert!(matches!(pool2.keep_idle(&eng2, s).unwrap(), Disposition::Cached));
        }
        let mut c = vec![None; 2];
        let (gpu, mut p) = place_llm(&pool2, &eng2, &plan_qwen4, 11, None, &mut c)
            .expect("all-idle Strassen caches across 2 GPUs must not deadlock LLM");
        pool2.retire_idle_cozy_llama_on_other_lanes(gpu, Some("env-qwen4"), qwen4_needed, true, p.host_grant.as_mut(), qwen4_needed);
        assert_eq!((p.host_grant_bytes(), pool2.host_budget().reserved_bytes()), (45 * GIB, 45 * GIB));
        drop(p);

        // 7. GPU 1 actively executing another LLM (`other_active_bytes > 0`) -> MUST still defer.
        let mut c = vec![None; 2];
        let (g1, active_gemma) = place_llm(&pool2, &eng2, &plan_gemma4, 12, None, &mut c)
            .expect("active sibling LLM admitted on GPU 1");
        assert_eq!(g1, 1);
        let mut c_defer = vec![None; 2];
        assert!(
            place_llm(&pool2, &eng2, &plan_qwen4, 13, None, &mut c_defer).is_none(),
            "oversized LLM must defer while GPU 1 is actively executing another LLM"
        );
        assert_eq!(c_defer[1].as_ref(), Some(&RootKey::unscoped(13)));
        assert_eq!(c_defer[0], None);
        drop(active_gemma);
        assert_eq!(pool2.host_budget().reserved_bytes(), 0);
        pool2.stop().expect("stop pool2");
    }
}
