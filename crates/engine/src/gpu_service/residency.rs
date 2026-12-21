//! Authoritative model residency reconciliation feeding `Event::ResidencyReport` into
//! `Engine::NodeScheduler`, `StatusFrame::resident` projection, and `cozy-llama` host-RAM helpers.

use super::*;
use executor_api::{PhysicalGpuId, ResidencyTier, ResidentModel};

/// Typed key for [`Pool::levels`]: a model `construction` (or `sidecar-llm:*` identifier)
/// resident on physical GPU envelope index `start`.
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

/// Prefix used by `cozy-runtime` for runtime-owned `cozy-llama` sidecar checkpoints reported
/// through `Frame::resident_models` (`#4474`). Excluded from app `levels()` while still reported
/// in `StatusFrame::resident`.
pub(super) const SIDECAR_LLM_PREFIX: &str = "sidecar-llm:";

/// Per-construction residency record kept in [`Pool::levels`] for `StatusFrame::resident` and
/// `levels()` reporting (`#4474`).
pub(super) struct ResidentLevel {
    pub(super) app: App,
    pub(super) level: Level,
    pub(super) owner: Birth,
    pub(super) width: usize,
    pub(super) manifests: Vec<String>,
}

impl Pool {
    /// The highest residency level held for `plan` across all GPUs.
    pub(super) fn level(&self, plan: &str) -> Option<Level> {
        if self
            .scheduler
            .gpu_status_overlays()
            .values()
            .any(|ov| ov.warm_models.iter().any(|m| m == plan))
        {
            return Some(Level::Gpu);
        }
        self.levels
            .lock()
            .unwrap()
            .iter()
            .filter(|(key, _)| key.construction == plan)
            .map(|(_, entry)| entry.level)
            .max()
    }

    /// Whether any live GPU worker holds `plan`'s construction warm (`Level::Gpu` or `Level::Host`).
    pub(crate) fn loaded(&self, plan: &Plan) -> bool {
        self.level(&plan.construction)
            .is_some_and(|lvl| lvl >= Level::Host)
    }

    /// Record a construction's active `Level::Gpu` residency in [`Pool::levels`] as an invocation
    /// begins so [`Pool::resident`] includes active GPU runs (`#4474`).
    pub(super) fn record_active_gpu_level(
        &self,
        ordinal: usize,
        width: usize,
        construction: &str,
        app: App,
        owner: Birth,
        manifests: Vec<String>,
    ) {
        if width == 0 {
            return;
        }
        self.levels.lock().unwrap().insert(
            ConstructionLaneKey::new(construction, ordinal),
            ResidentLevel {
                app,
                level: Level::Gpu,
                owner,
                width,
                manifests,
            },
        );
    }

    /// Reconcile an authoritative [`executor_api::Frame::resident_models`] snapshot for one GPU
    /// worker (`gpu_ordinal`, `gpu_id`, `worker_incarnation`) into [`Pool::levels`] AND push an
    /// authoritative `Event::ResidencyReport` into [`NodeScheduler`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reconcile_resident_models(
        &self,
        gpu_ordinal: usize,
        gpu_id: &PhysicalGpuId,
        worker_incarnation: u64,
        owner: &Birth,
        fallback_app: &App,
        loaded: &mut BTreeMap<String, Level>,
        loaded_apps: &BTreeMap<String, App>,
        loaded_manifests: &BTreeMap<String, Vec<String>>,
        snapshot: &[ResidentModel],
    ) {
        let tier_rank = |t: ResidencyTier| -> u8 {
            match t {
                ResidencyTier::Cold => 0,
                ResidencyTier::Ram => 1,
                ResidencyTier::Gpu => 2,
            }
        };

        let mut by_construction: BTreeMap<String, (ResidencyTier, Vec<String>, bool)> =
            BTreeMap::new();
        for item in snapshot {
            if item.construction.is_empty() {
                continue;
            }
            match by_construction.get(&item.construction) {
                Some((existing_tier, _, _)) if tier_rank(*existing_tier) > tier_rank(item.tier) => {
                }
                _ => {
                    by_construction.insert(
                        item.construction.clone(),
                        (item.tier, item.checkpoints.clone(), item.needs_load),
                    );
                }
            }
        }

        let mut levels = self.levels.lock().unwrap();
        let existing_constructions: Vec<String> = loaded.keys().cloned().collect();
        for c in &existing_constructions {
            let entry_key = ConstructionLaneKey::new(c, gpu_ordinal);
            match by_construction.get(c) {
                Some((ResidencyTier::Gpu, checkpoints, _)) => {
                    loaded.insert(c.clone(), Level::Gpu);
                    let app = loaded_apps
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| fallback_app.clone());
                    let manifests = if !checkpoints.is_empty() {
                        checkpoints.clone()
                    } else {
                        loaded_manifests.get(c).cloned().unwrap_or_default()
                    };
                    levels.insert(
                        entry_key,
                        ResidentLevel {
                            app,
                            level: Level::Gpu,
                            owner: owner.clone(),
                            width: 1,
                            manifests,
                        },
                    );
                }
                Some((ResidencyTier::Ram, checkpoints, needs_load)) => {
                    if *needs_load {
                        loaded.remove(c);
                    } else {
                        loaded.insert(c.clone(), Level::Host);
                    }
                    let app = loaded_apps
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| fallback_app.clone());
                    let manifests = if !checkpoints.is_empty() {
                        checkpoints.clone()
                    } else {
                        loaded_manifests.get(c).cloned().unwrap_or_default()
                    };
                    levels.insert(
                        entry_key,
                        ResidentLevel {
                            app,
                            level: Level::Host,
                            owner: owner.clone(),
                            width: 1,
                            manifests,
                        },
                    );
                }
                Some((ResidencyTier::Cold, _, needs_load)) => {
                    if *needs_load {
                        loaded.remove(c);
                    } else {
                        loaded.insert(c.clone(), Level::Imported);
                    }
                    if levels.get(&entry_key).is_some_and(|e| e.owner == *owner) {
                        levels.remove(&entry_key);
                    }
                }
                None => {
                    loaded.remove(c);
                    if levels.get(&entry_key).is_some_and(|e| e.owner == *owner) {
                        levels.remove(&entry_key);
                    }
                }
            }
        }

        // Drop stale sidecar and ghost entries owned by this birth on `gpu_ordinal`.
        levels.retain(|key, entry| {
            if entry.owner != *owner {
                return true;
            }
            if key.construction.starts_with(SIDECAR_LLM_PREFIX) {
                return false;
            }
            if key.start == gpu_ordinal {
                return matches!(
                    by_construction.get(&key.construction),
                    Some((ResidencyTier::Gpu | ResidencyTier::Ram, _, _))
                );
            }
            true
        });

        // Record fresh runtime-owned sidecar-llm checkpoints.
        for (c, (tier, checkpoints, _)) in &by_construction {
            if !c.starts_with(SIDECAR_LLM_PREFIX) || checkpoints.is_empty() {
                continue;
            }
            let level = match tier {
                ResidencyTier::Gpu => Level::Gpu,
                ResidencyTier::Ram => Level::Host,
                ResidencyTier::Cold => continue,
            };
            levels.insert(
                ConstructionLaneKey::new(c, gpu_ordinal),
                ResidentLevel {
                    app: (String::new(), String::new()),
                    level,
                    owner: owner.clone(),
                    width: 1,
                    manifests: checkpoints.clone(),
                },
            );
        }
        drop(levels);
        for c in &existing_constructions {
            match by_construction.get(c) {
                Some((ResidencyTier::Gpu | ResidencyTier::Ram, _, _)) => {
                    self.ensure_resident_vram(gpu_ordinal, None, c, 0);
                }
                _ => self.remove_resident_vram_on(gpu_ordinal, None, c),
            }
        }

        // Update warm-model identity alone without fabricating or clobbering real VRAM/host
        // telemetry reported by permanent workers (`B4b`).
        let warm_models: Vec<String> = snapshot
            .iter()
            .filter(|m| {
                !m.construction.starts_with(SIDECAR_LLM_PREFIX)
                    && m.tier == ResidencyTier::Gpu
                    && !m.construction.is_empty()
            })
            .map(|m| m.construction.clone())
            .collect();
        self.scheduler
            .update_warm_models(gpu_id.clone(), worker_incarnation.max(1), warm_models);
    }

    /// Each live GPU's resident models (active, idle, and warm `cozy-llama` sidecars), grouped
    /// by `(gpus, level)` for `StatusFrame::resident` (`#4474`).
    pub(crate) fn resident(&self) -> Vec<crate::api::v1::Resident> {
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

    /// Minimum working host-RAM overhead (2 GiB) reserved on top of a standalone `cozy-llama`
    /// checkpoint's stored weight bytes for GGUF staging, KV/context buffers, and `llama.cpp`
    /// runtime heap (`MG-1`, D2).
    const COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES: u64 = 2 * (1 << 30);

    /// Total CPU-resident encoded tensor bytes (e.g. Qwen4 PLE embedding tables) across `plan`'s
    /// eager slots, memoized by `plan.id`.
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
    /// serving `plan` (`NativeExecutor::Llm(_)`), including BOTH GPU-eligible weights and
    /// CPU-resident PLE tables plus 25% (min 2 GiB) runtime headroom (`MG-1`, D2).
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

    /// Maximum optional per-rank host-RAM credit ceiling (bytes) for a Strassen (`cozy-runtime`)
    /// job (`Invoke.host_ram_credit_bytes`). Workers may cache evictable pinned host weights up
    /// to this ceiling when uncontended and trim back toward their committed floor under sharing.
    pub(super) fn plan_strassen_host_ram_credit_bytes(&self, plan: &Plan) -> u64 {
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
            return total_budget / degree.max(1);
        }
        let weights = plan_gpu_bytes(plan);
        if weights > 0 {
            let overhead = (weights / 4).max(Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES);
            weights.saturating_add(overhead).min(total_budget / degree.max(1))
        } else {
            total_budget / total_gpus
        }
    }

    /// Committed (non-reclaimable) per-rank host-RAM floor (bytes) for a Strassen job (`B1`).
    /// Separates real working/resume reservation from the full-width optional cache credit
    /// (`plan_strassen_host_ram_credit_bytes`) so a full-width gang leaves reclaimable headroom.
    pub(super) fn plan_strassen_host_ram_bytes(&self, plan: &Plan) -> u64 {
        let max_credit = self.plan_strassen_host_ram_credit_bytes(plan);
        if max_credit == 0 || plan.degree == 0 {
            return max_credit;
        }
        let weights = plan_gpu_bytes(plan);
        let floor = if weights > 0 {
            (weights / 4).clamp(512 << 20, Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES)
        } else {
            Self::COZY_LLAMA_MIN_HOST_OVERHEAD_BYTES
        };
        floor.min(max_credit / 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pool(devices: &str) -> (tempfile::TempDir, Arc<Pool>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::open(&dir.path().join("store")).expect("store");
        let cfg: GpuConfig = serde_json::from_value(serde_json::json!({ "devices": devices }))
            .expect("gpu config");
        let pool = Pool::new(&dir.path().join("pool"), cfg, store).expect("pool");
        (dir, pool)
    }

    #[test]
    fn reconcile_resident_models_updates_levels_status_and_scheduler_overlays() {
        let (_dir, pool) = test_pool("0,1");
        let gpu0 = pool.gpu_physical_ids()[0].clone();
        let owner = Birth {
            pid: 4242,
            boot_id: "test".into(),
            start_ticks: 1,
        };
        let app = ("gen-1".into(), "demo:app".into());
        let mut loaded = BTreeMap::from([
            ("model-a".to_owned(), Level::Gpu),
            ("model-b".to_owned(), Level::Gpu),
            ("model-c".to_owned(), Level::Gpu),
        ]);
        let loaded_apps = BTreeMap::new();
        let loaded_manifests = BTreeMap::from([
            ("model-a".to_owned(), vec!["sha256:a".to_owned()]),
            ("model-b".to_owned(), vec!["sha256:b".to_owned()]),
            ("model-c".to_owned(), vec!["sha256:c".to_owned()]),
        ]);

        let snapshot = vec![
            ResidentModel {
                construction: "model-b".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                checkpoints: vec![],
                needs_load: false,
            },
            ResidentModel {
                construction: "model-a".into(),
                gpu: 0,
                tier: ResidencyTier::Ram,
                checkpoints: vec![],
                needs_load: false,
            },
            ResidentModel {
                construction: "model-c".into(),
                gpu: 0,
                tier: ResidencyTier::Cold,
                checkpoints: vec![],
                needs_load: false,
            },
            ResidentModel {
                construction: "sidecar-llm:sha256:te".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                checkpoints: vec!["sha256:te".into()],
                needs_load: false,
            },
        ];

        pool.reconcile_resident_models(
            0,
            &gpu0,
            1,
            &owner,
            &app,
            &mut loaded,
            &loaded_apps,
            &loaded_manifests,
            &snapshot,
        );

        assert_eq!(loaded.get("model-b"), Some(&Level::Gpu));
        assert_eq!(loaded.get("model-a"), Some(&Level::Host));
        assert_eq!(loaded.get("model-c"), Some(&Level::Imported));

        let res = pool.resident();
        assert!(res.iter().any(|r| r.level == "gpu" && r.checkpoints.contains(&"sha256:b".to_owned())));
        assert!(res.iter().any(|r| r.level == "gpu" && r.checkpoints.contains(&"sha256:te".to_owned())));
        assert!(res.iter().any(|r| r.level == "host" && r.checkpoints.contains(&"sha256:a".to_owned())));
        assert!(!res.iter().any(|r| r.checkpoints.contains(&"sha256:c".to_owned())));

        // Verify Event::ResidencyReport reached NodeScheduler's live overlays.
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while Instant::now() < deadline {
            if pool
                .gpu_status_overlays()
                .get(&gpu0)
                .is_some_and(|o| o.warm_models == vec!["model-b".to_owned()])
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(
            pool.gpu_status_overlays()
                .get(&gpu0)
                .map(|o| o.warm_models.clone()),
            Some(vec!["model-b".to_owned()])
        );
        pool.stop().expect("stop pool");
    }
}
